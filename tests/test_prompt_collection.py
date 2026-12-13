"""Tier 1 unit tests for the Prompt payload collection side channel
(extractor.extract_image_bundle / extract_video_bundle).

Run directly; Pillow required (a ComfyUI core dependency), PyAV is faked via
extractor._import_av for the video cases.

    python3 tests/test_prompt_collection.py
"""

import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

import extractor  # noqa: E402


# ---------------------------------------------------------------------------
# PNG fixture builders
# ---------------------------------------------------------------------------

def png_chunk(ctype, data):
    return (struct.pack(">I", len(data)) + ctype + data
            + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF))


def base_png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()


def png_with_chunks(extra_chunks):
    """Base PNG with extra raw chunks inserted just before IEND."""
    raw = base_png_bytes()
    i = raw.rfind(b"IEND") - 4
    return raw[:i] + b"".join(extra_chunks) + raw[i:]


def write_png(self, name, data):
    path = os.path.join(self.tmpdir, name)
    with open(path, "wb") as fp:
        fp.write(data)
        return path


PROMPT_GRAPH = {
    "3": {"class_type": "CLIPTextEncode",
          "inputs": {"clip": ["1", 1], "text": "a photo of a cat"}},
    "4": {"class_type": "CLIPTextEncode",
          "inputs": {"clip": ["1", 1], "text": "blurry"}},
    "7": {"class_type": "KSampler",
          "inputs": {"positive": ["3", 0], "negative": ["4", 0]}},
}
PROMPT_JSON = json.dumps(PROMPT_GRAPH)


class BundleTestCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="magik_prompt_")

    def png(self, name, data):
        return write_png(self, name, data)

    def assert_metadata_identical(self, meta, path):
        # The bundle's metadata string must always equal the plain entry
        # point's (byte-for-byte): the Prompt channel never leaks into it.
        self.assertEqual(meta, extractor.extract_image(path))

    def warnings_of(self, meta):
        if meta == extractor.NO_METADATA:
            return []
        return [w["reason"] for w in json.loads(meta).get("warnings", [])]


class TestSmallChunks(BundleTestCase):
    def test_text_prompt_collected(self):
        path = self.png("p.png", png_with_chunks(
            [png_chunk(b"tEXt", b"prompt\x00" + PROMPT_JSON.encode("utf-8"))]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(list(info["payloads"]), ["prompt"])
        self.assertEqual(info["payloads"]["prompt"], PROMPT_JSON)
        self.assertEqual(info["notes"], [])
        # Metadata keeps exposing the payload under text, exactly as before
        # (JSON-valued text is stored as raw + parsed).
        self.assertEqual(json.loads(meta)["text"]["prompt"],
                         {"raw": PROMPT_JSON, "parsed": PROMPT_GRAPH})

    def test_ztxt_workflow_collected(self):
        data = (b"workflow\x00\x00"
                + zlib.compress(PROMPT_JSON.encode("utf-8")))
        path = self.png("w.png", png_with_chunks([png_chunk(b"zTXt", data)]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"]["workflow"], PROMPT_JSON)

    def test_itxt_prompt_collected(self):
        data = (b"prompt\x00"
                + b"\x00\x00"        # not compressed, no comp method
                + b"en\x00"          # language tag
                + b"\x00"            # translated keyword (empty)
                + PROMPT_JSON.encode("utf-8"))
        path = self.png("i.png", png_with_chunks([png_chunk(b"iTXt", data)]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"]["prompt"], PROMPT_JSON)

    def test_non_workflow_keyword_not_collected(self):
        path = self.png("n.png", png_with_chunks(
            [png_chunk(b"tEXt", b"author\x00magik")]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"], {})
        self.assertEqual(info["notes"], [])

    def test_no_png_no_payloads(self):
        buf = io.BytesIO()
        Image.new("RGB", (2, 2)).save(buf, format="JPEG")
        path = os.path.join(self.tmpdir, "p.jpg")
        with open(path, "wb") as fp:
            fp.write(buf.getvalue())
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"], {})


class TestOversizedChunks(BundleTestCase):
    """tEXt/zTXt chunks above MAX_INLINE_BYTES: the text section keeps the
    pre-1.2.0 "skipped" semantics byte-identically, while allowlisted
    workflow payloads are collected on the side channel."""

    def oversized_text(self, keyword, payload_len=1_300_000):
        payload = json.dumps({"d": "p" * payload_len}).encode("utf-8")
        assert len(keyword) + 1 + len(payload) > extractor.MAX_INLINE_BYTES
        return png_chunk(b"tEXt", keyword + b"\x00" + payload), payload

    def test_oversized_workflow_collected_and_metadata_unchanged(self):
        chunk, payload = self.oversized_text(b"workflow")
        path = self.png("big.png", png_with_chunks([chunk]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        # Metadata: chunk still reported skipped, NOT in text section.
        self.assertTrue(any("exceeds read limit and was skipped" in w
                            for w in self.warnings_of(meta)))
        self.assertNotIn("workflow", json.loads(meta).get("text", {}))
        # Prompt channel: payload collected intact.
        self.assertEqual(list(info["payloads"]), ["workflow"])
        self.assertEqual(info["payloads"]["workflow"], payload.decode("utf-8"))
        self.assertEqual(info["notes"], [])

    def test_oversized_ztxt_workflow_collected(self):
        # Pseudo-random payload keeps the COMPRESSED size above the inline
        # cap (sha256 chain expanded past 1 MiB), so the keyword-peek path
        # and the capped inflate path are both exercised.
        raw = b""
        seed = b"magik"
        while len(raw) < 1_300_000:
            seed = hashlib.sha256(seed).digest()
            raw += seed
        payload = json.dumps({"d": raw.hex()[:2_600_000]}).encode("utf-8")
        data = b"workflow\x00\x00" + zlib.compress(payload)
        assert len(data) > extractor.MAX_INLINE_BYTES
        path = self.png("bigz.png", png_with_chunks(
            [png_chunk(b"zTXt", data)]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"]["workflow"], payload.decode())
        self.assertEqual(info["notes"], [])

    def test_oversized_non_workflow_keyword_still_skipped(self):
        chunk, _payload = self.oversized_text(b"description")
        path = self.png("bignote.png", png_with_chunks([chunk]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"], {})
        self.assertEqual(info["notes"], [])
        self.assertTrue(any("exceeds read limit and was skipped" in w
                            for w in self.warnings_of(meta)))

    def test_oversized_beyond_workflow_cap_notes(self):
        payload_len = extractor.MAX_WORKFLOW_BYTES + 1024
        chunk, _payload = self.oversized_text(b"prompt", payload_len=payload_len)
        path = self.png("huge.png", png_with_chunks([chunk]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"], {})
        self.assertEqual([n["keyword"] for n in info["notes"]], ["prompt"])
        self.assertIn("workflow limit and was skipped", info["notes"][0]["note"])

    def test_truncated_oversized_payload_not_collected(self):
        declared = 1_300_000
        short = b"workflow\x00" + b"{}"  # way less than declared, no CRC
        chunk = (struct.pack(">I", declared) + b"tEXt" + short)
        path = self.png("trunc.png", png_with_chunks([chunk]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"], {})
        self.assertEqual([n["keyword"] for n in info["notes"]], ["workflow"])
        self.assertIn("truncated", info["notes"][0]["note"])
        self.assertTrue(any("exceeds read limit and was skipped" in w
                            for w in self.warnings_of(meta)))

    def test_duplicate_oversized_workflow_last_wins(self):
        a = json.dumps({"d": "a" * (1_300_000)}).encode("utf-8")
        b = json.dumps({"d": "b" * (1_300_000)}).encode("utf-8")
        path = self.png("dup.png", png_with_chunks([
            png_chunk(b"tEXt", b"workflow\x00" + a),
            png_chunk(b"tEXt", b"workflow\x00" + b),
        ]))
        meta, info = extractor.extract_image_bundle(path)
        self.assert_metadata_identical(meta, path)
        self.assertEqual(info["payloads"]["workflow"], b.decode())
        self.assertEqual([n["keyword"] for n in info["notes"]], ["workflow"])
        self.assertIn("last value wins", info["notes"][0]["note"])


# ---------------------------------------------------------------------------
# Video bundle (fake av injected; same harness as test_extractor.py)
# ---------------------------------------------------------------------------

class FakeContainer:
    def __init__(self, metadata, streams=()):
        self.metadata = metadata
        self.streams = streams

    def close(self):
        pass


class FakeAV:
    def __init__(self, container):
        self.container = container

    def open(self, target):
        return self.container


class TestVideoBundle(unittest.TestCase):
    def _patch(self, container):
        original = extractor._import_av
        extractor._import_av = lambda: FakeAV(container)
        self.addCleanup(setattr, extractor, "_import_av", original)

    def test_prompt_tag_collected_metadata_unchanged(self):
        meta_tags = {"title": "T", "prompt": PROMPT_JSON,
                     "workflow": '{"nodes": []}'}
        self._patch(FakeContainer(dict(meta_tags)))
        meta, info = extractor.extract_video_bundle("/tmp/x.mp4")
        self.assertEqual(meta, extractor.extract_video("/tmp/x.mp4"))
        self.assertEqual(info["payloads"], {"prompt": PROMPT_JSON,
                                            "workflow": '{"nodes": []}'})
        self.assertEqual(info["notes"], [])
        # Metadata still exposes the tags under video.container as before.
        self.assertEqual(json.loads(meta)["video"]["container"], meta_tags)

    def test_no_workflow_tags(self):
        self._patch(FakeContainer({"title": "T"}))
        meta, info = extractor.extract_video_bundle("/tmp/x.mp4")
        self.assertEqual(meta, extractor.extract_video("/tmp/x.mp4"))
        self.assertEqual(info["payloads"], {})
        self.assertEqual(info["notes"], [])

    def test_oversized_video_tag_notes_not_collected(self):
        huge = "x" * (extractor.MAX_WORKFLOW_BYTES + 1)
        self._patch(FakeContainer({"prompt": huge}))
        meta, info = extractor.extract_video_bundle("/tmp/x.mp4")
        self.assertEqual(meta, extractor.extract_video("/tmp/x.mp4"))
        self.assertEqual(info["payloads"], {})
        self.assertIn("workflow limit and was skipped",
                      info["notes"][0]["note"])

    def test_sentinel_still_possible_with_empty_container(self):
        self._patch(FakeContainer({}))
        meta, info = extractor.extract_video_bundle("/tmp/x.mp4")
        self.assertEqual(meta, extractor.NO_METADATA)
        self.assertEqual(info["payloads"], {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
