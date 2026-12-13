"""Tier 1 unit tests for extractor.py.

Run directly; no ComfyUI, torch, or PyAV required (video tests use a fake av
module injected into extractor._import_av). All fixtures are generated
dynamically in memory or in temporary files.

    python3 tests/test_extractor.py
"""

import base64
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import zlib
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

import extractor  # noqa: E402


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------

def _ifd_entry(tag, typ, count, value):
    return struct.pack("<HHI", tag, typ, count) + value


def build_exif_tiff():
    """Little-endian TIFF (raw EXIF payload) with nested Exif/GPS/Interop IFDs.

    IFD0: Make(271)='MAGIKTEST', Orientation(274)=1, 0x8769->sub, 0x8825->gps
    Exif sub-IFD: 0x9003 DateTimeOriginal, 0xA005 Interop ptr, 0x927C MakerNote
    GPS IFD: 0x0000 version bytes, 0x0002 'N'
    Interop IFD: 0x0001 InteropIndex='R98'
    Offsets are fixed by construction; layout is asserted via len().
    """
    make = b"MAGIKTEST\x00"            # 10 @62
    dt = b"2026:12:12 00:00:00\x00"    # 20 @72
    mn = b"MN\x00\x01\x02\x03"         # 6 @182
    ifd0 = struct.pack("<H", 4)
    ifd0 += _ifd_entry(0x010F, 2, 10, struct.pack("<I", 62))
    ifd0 += _ifd_entry(0x0112, 3, 1, struct.pack("<HH", 1, 0))
    ifd0 += _ifd_entry(0x8769, 4, 1, struct.pack("<I", 92))
    ifd0 += _ifd_entry(0x8825, 4, 1, struct.pack("<I", 134))
    ifd0 += struct.pack("<I", 0)
    sub = struct.pack("<H", 3)
    sub += _ifd_entry(0x9003, 2, 20, struct.pack("<I", 72))
    sub += _ifd_entry(0xA005, 4, 1, struct.pack("<I", 164))
    sub += _ifd_entry(0x927C, 7, 6, struct.pack("<I", 182))
    sub += struct.pack("<I", 0)
    gps = struct.pack("<H", 2)
    gps += _ifd_entry(0x0000, 1, 4, b"\x02\x03\x00\x00")
    gps += _ifd_entry(0x0001, 2, 2, b"N\x00\x00\x00")
    gps += struct.pack("<I", 0)
    itp = struct.pack("<H", 1)
    itp += _ifd_entry(0x0001, 2, 4, b"R98\x00")
    itp += struct.pack("<I", 0)
    tiff = b"II*\x00" + struct.pack("<I", 8) + ifd0 + make + dt + sub + gps + itp + mn
    assert len(tiff) == 188, len(tiff)
    return tiff


def png_chunk(tag, data):
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def png_insert(png_bytes, tag, data):
    """Insert a chunk just before IEND."""
    i = png_bytes.rfind(b"IEND") - 4
    assert i > 0
    return png_bytes[:i] + png_chunk(tag, data) + png_bytes[i:]


def png_bad_crc(png_bytes, tag, data):
    """Insert a well-formed chunk before IEND, then corrupt its CRC.

    Only the first CRC byte is altered; the length, type and payload stay
    valid, isolating CRC handling from the length/truncation paths.
    """
    i = png_bytes.rfind(b"IEND") - 4
    assert i > 0
    chunk = png_chunk(tag, data)
    bad = bytearray(png_bytes[:i] + chunk + png_bytes[i:])
    bad[i + len(chunk) - 4] ^= 0xFF  # first byte of the CRC field
    return bytes(bad)


def base_png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buf, "PNG")
    return buf.getvalue()


TIFF_XMP = b"<x:xmpmeta>xmp</x:xmpmeta>"
TIFF_ICC = b"ICCFAKE"


def build_full_tiff():
    """Minimal but structurally valid little-endian TIFF with descriptive tags.

    Includes ImageDescription, Make, XMP (tag 700), ICC (34675) and nested
    Exif/GPS/Interop IFDs. Pillow's TIFF save cannot round-trip a loaded
    Exif object (Pillow bug class), so the file is crafted byte-level.
    """
    tags = [
        (256, 3, 1, struct.pack("<HH", 4, 0)),
        (257, 3, 1, struct.pack("<HH", 4, 0)),
        (258, 3, 3, None),
        (259, 3, 1, struct.pack("<HH", 1, 0)),
        (262, 3, 1, struct.pack("<HH", 2, 0)),
        (270, 2, 5, None),          # ImageDescription 'desc\0'
        (271, 2, 10, None),         # Make
        (273, 4, 1, None),          # StripOffsets
        (274, 3, 1, struct.pack("<HH", 1, 0)),
        (277, 3, 1, struct.pack("<HH", 3, 0)),
        (278, 3, 1, struct.pack("<HH", 4, 0)),
        (279, 4, 1, struct.pack("<I", 48)),
        (284, 3, 1, struct.pack("<HH", 1, 0)),
        (700, 1, None, None),       # XMP UNDEFINED
        (34665, 4, 1, "exifsub"),
        (34675, 1, None, None),     # ICC UNDEFINED
        (34853, 4, 1, "gps"),
    ]
    bps = struct.pack("<HHH", 8, 8, 8)
    desc = b"desc\x00"
    strip = b"\x7f" * 48
    make = b"MAGIKTEST\x00"
    xmp = TIFF_XMP
    icc = TIFF_ICC
    dt = b"2026:12:12 00:00:00\x00"
    mn = b"MN\x00\x01\x02\x03"
    n = len(tags)
    heap0 = 8 + 2 + 12 * n + 4
    offs = {}
    cursor = heap0
    for name, item in [("bps", bps), ("desc", desc), ("strip", strip),
                       ("make", make), ("xmp", xmp), ("icc", icc)]:
        offs[name] = cursor
        cursor += len(item)
    offs["dt"] = cursor
    cursor += len(dt)
    offs["exifsub"] = cursor
    cursor += 42
    offs["gps"] = cursor
    cursor += 30
    offs["interop"] = cursor
    cursor += 18
    offs["mn"] = cursor
    sub = struct.pack("<H", 3)
    sub += _ifd_entry(0x9003, 2, 20, struct.pack("<I", offs["dt"]))
    sub += _ifd_entry(0xA005, 4, 1, struct.pack("<I", offs["interop"]))
    sub += _ifd_entry(0x927C, 7, 6, struct.pack("<I", offs["mn"]))
    sub += struct.pack("<I", 0)
    gps = struct.pack("<H", 2)
    gps += _ifd_entry(0x0000, 1, 4, b"\x02\x03\x00\x00")
    gps += _ifd_entry(0x0001, 2, 2, b"N\x00\x00\x00")
    gps += struct.pack("<I", 0)
    itp = struct.pack("<H", 1)
    itp += _ifd_entry(0x0001, 2, 4, b"R98\x00")
    itp += struct.pack("<I", 0)
    heap = bps + desc + strip + make + xmp + icc + dt + sub + gps + itp + mn
    ifd = struct.pack("<H", n)
    for (tag, typ, count, val) in tags:
        if count is None:
            count = {700: len(xmp), 34675: len(icc)}[tag]
        if val is None:
            key = {258: "bps", 270: "desc", 273: "strip", 271: "make",
                   700: "xmp", 34675: "icc"}[tag]
            val = struct.pack("<I", offs[key])
        elif val == "exifsub":
            val = struct.pack("<I", offs["exifsub"])
        elif val == "gps":
            val = struct.pack("<I", offs["gps"])
        ifd += _ifd_entry(tag, typ, count, val)
    ifd += struct.pack("<I", 0)
    return b"II*\x00" + struct.pack("<I", 8) + ifd + heap


def save_jpeg_bytes(**kw):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "JPEG", **kw)
    return buf.getvalue()


class TempFileMixin:
    """Helpers for writing fixture bytes to a real temp path."""

    def tmp_path(self, suffix):
        fd, path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        self.addCleanup(os.unlink, path)
        return path

    def write_tmp(self, data, suffix):
        path = self.tmp_path(suffix)
        with open(path, "wb") as fp:
            fp.write(data)
        return path


# ---------------------------------------------------------------------------
# PNG: eXIf vs tEXt 'exif' collision handling (both chunk orders)
# ---------------------------------------------------------------------------

class PngExifCollisionTests(unittest.TestCase, TempFileMixin):
    JUNK = b"NOT-EXIF-\xff\xfe"

    def test_underscore_prefixed_keys_are_plain_text(self):
        png = png_insert(base_png_bytes(), b"tEXt", b"_hidden\x00value")
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["text"]["_hidden"], "value")

    def test_large_file_extracted_without_full_read(self):
        # ~4 MiB of real pixel data plus a small eXIf chunk: metadata must be
        # found without decoding pixels (scanner seeks, PIL opens lazily).
        buf = io.BytesIO()
        Image.frombytes("RGB", (1024, 1024), os.urandom(3 * 1024 * 1024)).save(buf, "PNG")
        png = png_insert(buf.getvalue(), b"eXIf", build_exif_tiff())
        self.assertGreater(len(png), 3 * 1024 * 1024)
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["exif"]["Make"], "MAGIKTEST")

    def test_plain_png_sentinel(self):
        path = self.write_tmp(base_png_bytes(), ".png")
        self.assertEqual(extractor.extract_image(path), extractor.NO_METADATA)

    def test_eXIf_only(self):
        png = png_insert(base_png_bytes(), b"eXIf", build_exif_tiff())
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertNotIn("warnings", result)
        exif = result["exif"]
        self.assertEqual(exif["Make"], "MAGIKTEST")
        self.assertEqual(exif["Orientation"], 1)
        self.assertEqual(exif["Exif"]["DateTimeOriginal"], "2026:12:12 00:00:00")
        self.assertEqual(exif["GPSInfo"]["GPSLatitudeRef"], "N")
        self.assertEqual(exif["Exif"]["Interop"]["InteropIndex"], "R98")
        # MakerNote bytes contain control chars -> base64 envelope
        self.assertEqual(
            result["exif"]["Exif"]["MakerNote"],
            {"_encoding": "base64", "value": base64.b64encode(b"MN\x00\x01\x02\x03").decode()},
        )
        # pointer tags must not appear as raw values
        for key in list(exif):
            self.assertFalse(key.startswith("0x8769") or key.startswith("0x8825"))

    def test_text_exif_keyword_never_parsed(self):
        png = png_insert(base_png_bytes(), b"tEXt", b"exif\x00" + self.JUNK)
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertNotIn("exif", result)  # never parsed as EXIF
        self.assertEqual(
            result["text"]["exif"],
            {"_encoding": "base64", "value": base64.b64encode(self.JUNK).decode()},
        )

    def test_collision_eXIf_then_tEXt(self):
        png = png_insert(base_png_bytes(), b"eXIf", build_exif_tiff())
        png = png_insert(png, b"tEXt", b"exif\x00" + self.JUNK)
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        # eXIf recovered from the raw chunk despite shadowed info['exif']
        self.assertEqual(result["exif"]["Make"], "MAGIKTEST")
        self.assertEqual(result["text"]["exif"]["_encoding"], "base64")
        reasons = [w["reason"] for w in result["warnings"]]
        self.assertTrue(any("both an eXIf chunk" in r for r in reasons))

    def test_collision_tEXt_then_eXIf(self):
        png = png_insert(base_png_bytes(), b"tEXt", b"exif\x00" + self.JUNK)
        png = png_insert(png, b"eXIf", build_exif_tiff())
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["exif"]["Make"], "MAGIKTEST")
        self.assertEqual(result["text"]["exif"]["_encoding"], "base64")
        reasons = [w["reason"] for w in result["warnings"]]
        self.assertTrue(any("both an eXIf chunk" in r for r in reasons))

    def test_ztxt_exif_is_text_not_parsed(self):
        data = b"exif\x00\x00" + zlib.compress(b"ztxt exif value")
        png = png_insert(base_png_bytes(), b"zTXt", data)
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertNotIn("exif", result)
        self.assertEqual(result["text"]["exif"], "ztxt exif value")

    def test_itxt_exif_lang_fields(self):
        tkey = "test \u00e9".encode("utf-8")
        data = b"exif\x00" + b"\x00\x00" + b"en" + b"\x00" + tkey + b"\x00" + b"iTXt text"
        png = png_insert(base_png_bytes(), b"iTXt", data)
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertNotIn("exif", result)
        entry = result["text"]["exif"]
        self.assertEqual(entry["value"], "iTXt text")
        self.assertEqual(entry["_lang"], "en")
        self.assertEqual(entry["_translated_keyword"], "test \u00e9")

    def test_itxt_xmp_promoted_not_duplicated(self):
        xmp = b'<?xpacket begin="\xc3\xaf\xc2\xbb\xc2\xbf"?>'
        data = b"XML:com.adobe.xmp\x00" + b"\x00\x00" + b"\x00" + b"\x00" + xmp
        png = png_insert(base_png_bytes(), b"iTXt", data)
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertIn("xmp", result)
        self.assertNotIn("XML:com.adobe.xmp", result.get("text", {}))

    def test_comfyui_prompt_json_preserved_raw_and_parsed(self):
        payload = json.dumps({"nodes": []}, ensure_ascii=False)
        png = png_insert(base_png_bytes(), b"tEXt", "prompt\x00".encode("latin-1") + payload.encode("utf-8"))
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["text"]["prompt"], {"raw": payload, "parsed": {"nodes": []}})

    def test_corrupt_exif_payload_yields_warnings_not_sentinel(self):
        png = png_insert(base_png_bytes(), b"eXIf", b"NOT-A-TIFF-AT-ALL")
        out = extractor.extract_image(self.write_tmp(png, ".png"))
        self.assertNotEqual(out, extractor.NO_METADATA)
        result = json.loads(out)
        self.assertNotIn("exif", result)
        self.assertIn("warnings", result)

    def test_truncated_png_yields_warnings_json(self):
        # Policy: the file is openable and inspection succeeds; the eXIf
        # section alone is malformed -> warnings JSON, not the sentinel and
        # not an exception.
        png = png_insert(base_png_bytes(), b"eXIf", build_exif_tiff())
        path = self.write_tmp(png[: len(png) - 20], ".png")
        out = extractor.extract_image(path)
        self.assertNotEqual(out, extractor.NO_METADATA)
        result = json.loads(out)
        self.assertNotIn("exif", result)
        reasons = [w["reason"] for w in result["warnings"]]
        self.assertTrue(any("truncated eXIf chunk" in r for r in reasons))

    def test_png_iccp_and_text_xmp(self):
        iccp = b"profile\x00\x00" + zlib.compress(b"ICCDATA")
        png = png_insert(base_png_bytes(), b"iCCP", iccp)
        png = png_insert(png, b"tEXt", b"XML:com.adobe.xmp\x00<xmp-doc/>")
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["xmp"], "<xmp-doc/>")
        self.assertEqual(
            result["icc"],
            {"_encoding": "base64", "value": base64.b64encode(b"ICCDATA").decode()},
        )
        self.assertNotIn("XML:com.adobe.xmp", result.get("text", {}))

    def test_text_with_unicode_value(self):
        png = png_insert(base_png_bytes(), b"iTXt",
                         b"author\x00" + b"\x00\x00" + b"en" + b"\x00" + b"" + b"\x00"
                         + "caf\u00e9 \u4f50\u85e4".encode("utf-8"))
        out = extractor.extract_image(self.write_tmp(png, ".png"))
        self.assertIn("caf\u00e9 \u4f50\u85e4", out)  # ensure_ascii=False
        self.assertNotIn("\\u", out)

    def test_ztxt_nonlatin1_with_nul_envelope_is_lossless(self):
        # M-1: a zTXt value whose UTF-8 text contains non-latin-1 characters
        # and a trailing NUL (control char) must be base64-encoded from the
        # ORIGINAL decompressed bytes, never from a lossy latin-1 re-encoding.
        original = "caf\u00e9 \u4f50".encode("utf-8") + b"\x00"  # café 佐 + NUL
        data = b"note\x00\x00" + zlib.compress(original)
        png = png_insert(base_png_bytes(), b"zTXt", data)
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(
            result["text"]["note"],
            {"_encoding": "base64",
             "value": base64.b64encode(original).decode("ascii")},
        )
        self.assertNotIn("warnings", result)

    def test_duplicate_text_keyword_warns_last_wins(self):
        # M-3: same keyword twice -> deterministic last-wins + warning.
        png = png_insert(base_png_bytes(), b"tEXt", b"sig\x00first")
        png = png_insert(png, b"tEXt", b"sig\x00second")
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["text"]["sig"], "second")
        reasons = [w["reason"] for w in result["warnings"]]
        self.assertTrue(
            any("duplicate text keyword" in r and "sig" in r for r in reasons)
        )

    def test_duplicate_keyword_across_text_kinds_warns(self):
        # M-3: keyword collision across chunk kinds (tEXt vs iTXt).
        png = png_insert(base_png_bytes(), b"tEXt", b"sig\x00plain")
        png = png_insert(png, b"iTXt",
                         b"sig\x00" + b"\x00\x00" + b"en" + b"\x00" + b"" + b"\x00"
                         + b"translated")
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["text"]["sig"]["value"], "translated")
        reasons = [w["reason"] for w in result["warnings"]]
        self.assertTrue(
            any("duplicate text keyword" in r and "sig" in r for r in reasons)
        )

    def test_duplicate_xmp_chunks_warn_first_used(self):
        # M-3: two XML:com.adobe.xmp chunks -> first used, duplicates reported.
        png = png_insert(base_png_bytes(), b"tEXt", b"XML:com.adobe.xmp\x00<xmp-a/>")
        png = png_insert(png, b"tEXt", b"XML:com.adobe.xmp\x00<xmp-b/>")
        result = json.loads(extractor.extract_image(self.write_tmp(png, ".png")))
        self.assertEqual(result["xmp"], "<xmp-a/>")
        reasons = [w["reason"] for w in result["warnings"]]
        self.assertTrue(any("duplicate xmp chunks" in r for r in reasons))

    def test_corrupt_crc_chunk_warns_not_sentinel(self):
        # M-2: valid-but-CRC-corrupt chunk: metadata still recoverable, a
        # deterministic warning is emitted, never the sentinel.
        png = png_bad_crc(base_png_bytes(), b"tEXt", b"note\x00hello")
        out = extractor.extract_image(self.write_tmp(png, ".png"))
        self.assertNotEqual(out, extractor.NO_METADATA)
        result = json.loads(out)
        self.assertEqual(result["text"]["note"], "hello")
        self.assertEqual([w["section"] for w in result["warnings"]], ["png"])
        self.assertTrue(
            any("failed CRC validation" in w["reason"] for w in result["warnings"])
        )


# ---------------------------------------------------------------------------
# PNG chunk scanner edge cases
# ---------------------------------------------------------------------------

class PngScannerTests(unittest.TestCase):
    def _scan(self, data):
        return extractor._scan_png_chunks(io.BytesIO(data))

    def test_oversized_chunk_length_skipped(self):
        png = base_png_bytes()
        fake = struct.pack(">I", 0x00FFFFFF) + b"eXIf"
        result = self._scan(png + fake)
        self.assertIsNone(result["exif_payload"])
        self.assertTrue(result["exif_truncated"])
        self.assertTrue(any("exceeds parse limit" in w for w in result["warnings"]))

    def test_implausible_length_stops_scan(self):
        png = base_png_bytes()
        fake = struct.pack(">I", 0x7FFFFFFF) + b"IDAT"
        result = self._scan(png + fake)
        self.assertTrue(any("implausible chunk length" in w for w in result["warnings"]))

    def test_truncated_chunk_detected(self):
        png = base_png_bytes()
        i = png.rfind(b"IEND") - 4
        broken = png[:i] + struct.pack(">I", 500) + b"eXIf" + b"short"
        result = self._scan(broken)
        self.assertIsNone(result["exif_payload"])
        self.assertTrue(any("truncated eXIf" in w for w in result["warnings"]))

    def test_keyword_peek_bounded(self):
        # tEXt chunk with a long value: keyword stays bounded and correct.
        png = base_png_bytes()
        big_value = b"x" * 20000
        png = png_insert(png, b"tEXt", b"exif\x00" + big_value)
        result = self._scan(png)
        self.assertEqual([c["keyword"] for c in result["text_chunks"]], ["exif"])
        self.assertEqual(len(result["text_chunks"][0]["value"]), 20000)
        self.assertEqual(result["text_chunks"][0]["kind"], "tEXt")

    def test_oversized_text_chunk_skipped(self):
        # tEXt chunk above the inline limit: skipped with a warning, scan
        # continues (IEND still parsed, no exception).
        png = base_png_bytes()
        big = png_chunk(b"tEXt", b"note\x00" + b"x" * (extractor.MAX_INLINE_BYTES + 16))
        i = png.rfind(b"IEND") - 4
        png = png[:i] + big + png[i:]
        result = self._scan(png)
        self.assertEqual(result["text_chunks"], [])
        self.assertTrue(any("exceeds read limit" in w for w in result["warnings"]))

    def test_bad_crc_warns_and_payload_kept(self):
        # M-2: CRC mismatch must not fabricate or discard data; the payload
        # stays available and a deterministic warning is emitted.
        png = png_bad_crc(base_png_bytes(), b"eXIf", build_exif_tiff())
        result = self._scan(png)
        self.assertIsNotNone(result["exif_payload"])
        self.assertEqual(result["exif_payload"], build_exif_tiff())
        self.assertTrue(
            any("eXIf chunk failed CRC validation" in w for w in result["warnings"])
        )

    def test_missing_crc_bytes_detected(self):
        # A chunk whose CRC field is cut off at EOF is a truncation, not a
        # CRC mismatch.
        png = base_png_bytes()
        i = png.rfind(b"IEND") - 4
        chunk = png_chunk(b"tEXt", b"note\x00hello")
        broken = png[:i] + chunk[:-2]
        result = self._scan(broken)
        self.assertTrue(
            any("missing CRC" in w for w in result["warnings"])
        )

    def test_duplicate_iccp_first_kept_warns(self):
        # L-1: a second iCCP chunk is not silently discarded.
        png = png_insert(base_png_bytes(), b"iCCP", b"c1\x00\x00" + zlib.compress(b"ICCPROFILE1"))
        png = png_insert(png, b"iCCP", b"c2\x00\x00" + zlib.compress(b"ICCPROFILE2"))
        result = self._scan(png)
        self.assertEqual(result["icc_profile"], b"ICCPROFILE1")
        self.assertTrue(
            any("duplicate iCCP" in w for w in result["warnings"])
        )

    def _bomb(self):
        # Small compressed stream that inflates beyond the decompression cap.
        return zlib.compress(b"A" * (extractor.MAX_INLINE_BYTES + 4096))

    def test_ztxt_decompression_bomb_skipped(self):
        # M-4: truncated inflation must never be exposed as complete metadata.
        png = png_insert(base_png_bytes(), b"zTXt", b"note\x00\x00" + self._bomb())
        result = self._scan(png)
        self.assertEqual(result["text_chunks"], [])
        self.assertTrue(
            any("zTXt" in w and "decompressed beyond the byte limit" in w
                for w in result["warnings"])
        )

    def test_itxt_decompression_bomb_skipped(self):
        # M-4: same rule for compressed iTXt.
        data = b"note\x00" + b"\x01\x00" + b"en" + b"\x00" + b"" + b"\x00" + self._bomb()
        png = png_insert(base_png_bytes(), b"iTXt", data)
        result = self._scan(png)
        self.assertEqual(result["text_chunks"], [])
        self.assertTrue(
            any("iTXt" in w and "decompressed beyond the byte limit" in w
                for w in result["warnings"])
        )

    def test_iccp_decompression_bomb_skipped(self):
        # M-4: same rule for the iCCP profile.
        png = png_insert(base_png_bytes(), b"iCCP", b"profile\x00\x00" + self._bomb())
        result = self._scan(png)
        self.assertIsNone(result["icc_profile"])
        self.assertTrue(
            any("iCCP profile decompressed beyond the byte limit" in w
                for w in result["warnings"])
        )

    def test_collection_chunk_cap(self):
        # L-2: global cap on collected metadata chunks; stop collecting with
        # a deterministic warning once reached.
        png = base_png_bytes()
        n = extractor.MAX_METADATA_CHUNKS + 5
        for i in range(n):
            png = png_insert(png, b"tEXt", b"k%03d\x00v" % i)
        result = self._scan(png)
        self.assertEqual(len(result["text_chunks"]), extractor.MAX_METADATA_CHUNKS)
        self.assertTrue(
            any("collection limit reached" in w for w in result["warnings"])
        )


# ---------------------------------------------------------------------------
# EXIF recursive serializer safety
# ---------------------------------------------------------------------------

class ExifSerializerTests(unittest.TestCase):
    def _ser(self, value):
        warnings = []
        out = extractor._serialize_exif_value(value, 1, set(), warnings, "exif")
        return out, warnings

    def test_depth_limit(self):
        nested = 1
        for _ in range(extractor.MAX_DEPTH + 3):
            nested = [nested]
        out, warnings = self._ser(nested)
        self.assertTrue(warnings)
        self.assertTrue(any("depth" in w["reason"] for w in warnings))

    def test_circular_reference(self):
        d = {"a": 1}
        d["self"] = d
        out, warnings = self._ser(d)
        self.assertEqual(out["self"], {"_encoding": "circular"})
        self.assertTrue(any("circular" in w["reason"] for w in warnings))

    def test_repeated_but_acyclic_structures_ok(self):
        shared = [1, 2]
        out, warnings = self._ser([shared, shared])
        self.assertEqual(out, [[1, 2], [1, 2]])
        self.assertEqual(warnings, [])

    def test_tuples_become_lists(self):
        out, warnings = self._ser((1, 2, 3))
        self.assertEqual(out, [1, 2, 3])
        self.assertEqual(warnings, [])

    def test_bytes_ascii_with_nulls_stripped(self):
        out, warnings = self._ser(b"R98\x00")
        self.assertEqual(out, "R98")

    def test_bytes_control_chars_base64_envelope(self):
        out, warnings = self._ser(b"\x00\x01\x02")
        self.assertEqual(out["_encoding"], "base64")

    def test_bytes_non_utf8_base64_envelope(self):
        out, warnings = self._ser(b"caf\xe9 \xff")
        self.assertEqual(out["_encoding"], "base64")

    def test_oversized_bytes_skipped(self):
        big = b"\x00" * (extractor.MAX_INLINE_BYTES + 1)
        out, warnings = self._ser(big)
        self.assertIsNone(out)
        self.assertTrue(any("size limit" in w["reason"] for w in warnings))

    def test_ifd_rational_to_float(self):
        from PIL.TiffImagePlugin import IFDRational
        out, warnings = self._ser(IFDRational(1, 3))
        self.assertAlmostEqual(out, 1 / 3)
        self.assertEqual(warnings, [])

    def test_ifd_rational_zero_denominator(self):
        from PIL.TiffImagePlugin import IFDRational
        out, warnings = self._ser(IFDRational(0, 0))
        self.assertIsNone(out)
        self.assertTrue(any("rational" in w["reason"] for w in warnings))

    def test_non_finite_float(self):
        out, warnings = self._ser(float("nan"))
        self.assertIsNone(out)
        self.assertTrue(any("non-finite" in w["reason"] for w in warnings))

    def test_unknown_type_preserved(self):
        class Weird:
            pass
        out, warnings = self._ser(Weird())
        self.assertEqual(out["_type"], "Weird")
        self.assertTrue(any("unsupported value type" in w["reason"] for w in warnings))

    def test_output_is_json_safe(self):
        d = {"nan": float("nan"), "inf": float("inf")}
        warnings = []
        out = extractor._serialize_exif_value(d, 1, set(), warnings, "exif")
        json.dumps(out, ensure_ascii=False, allow_nan=False)  # must not raise

    def test_ifd_pointer_tags_never_surfaced_as_raw_values(self):
        from PIL import ExifTags

        class Root(dict):
            def get_ifd(self, tag):
                return {}

        warnings = []
        out = extractor._build_exif_section(Root({ExifTags.IFD.Exif: 92, 271: "M"}), warnings)
        self.assertEqual(out, {"Make": "M"})  # raw pointer offset dropped

    def test_ifd_entry_cap(self):
        class Root(dict):
            def items(self):
                return ((t, 1) for t in range(600))
        warnings = []
        out = extractor._build_exif_section(Root(), warnings)
        self.assertLessEqual(len(out), extractor.MAX_IFD_ENTRIES)
        self.assertTrue(any("truncated" in w["reason"] for w in warnings))

    def test_list_truncation_warning(self):
        # L-4: a list/tuple beyond the entry cap must warn, not truncate
        # silently.
        long_tuple = tuple(range(extractor.MAX_IFD_ENTRIES + 10))
        out, warnings = self._ser(long_tuple)
        self.assertEqual(len(out), extractor.MAX_IFD_ENTRIES)
        self.assertEqual(out[:3], [0, 1, 2])
        self.assertTrue(any("list truncated" in w["reason"] for w in warnings))

    def test_interop_guard_emulates_pillow_1230_keyerror(self):
        # C-1 regression: Pillow 12.3.0's Exif.get_ifd(Interop) does
        # self._ifds[Exif][0xA005] and raises KeyError when the Exif sub-IFD
        # has no Interop pointer (13.0 returns {}). The extractor must check
        # the pointer first: no call, no KeyError, no spurious warning, and
        # the other Exif entries must still be extracted.
        from PIL import ExifTags

        class Root(dict):
            def get_ifd(self, tag):
                if tag == ExifTags.IFD.Exif:
                    return {0x9003: "2026:12:12 00:00:00"}  # no 0xA005
                if tag == ExifTags.IFD.Interop:
                    raise KeyError(tag)  # Pillow 12.3.0 behaviour
                return {}

        warnings = []
        out = extractor._build_exif_section(Root({ExifTags.IFD.Exif: 92}), warnings)
        self.assertEqual(out["Exif"]["DateTimeOriginal"], "2026:12:12 00:00:00")
        self.assertNotIn("Interop", out["Exif"])
        self.assertEqual(warnings, [])


# ---------------------------------------------------------------------------
# Other image formats
# ---------------------------------------------------------------------------

class JpegGifWebpTiffBmpTests(unittest.TestCase, TempFileMixin):
    TIFF = None

    def test_jpeg_all_sections(self):
        data = save_jpeg_bytes(
            exif=b"Exif\x00\x00" + build_exif_tiff(),
            xmp=TIFF_XMP,
            icc_profile=TIFF_ICC,
            comment="caf\u00e9".encode("utf-8"),
        )
        result = json.loads(extractor.extract_image(self.write_tmp(data, ".jpg")))
        self.assertEqual(result["exif"]["Make"], "MAGIKTEST")
        self.assertEqual(result["xmp"], "<x:xmpmeta>xmp</x:xmpmeta>")
        self.assertEqual(result["icc"]["_encoding"], "base64")
        self.assertEqual(result["text"]["comment"], "caf\u00e9")

    def test_jpeg_empty_exif_section_is_omitted(self):
        data = save_jpeg_bytes(exif=b"Exif\x00\x00")
        path = self.write_tmp(data, ".jpg")
        self.assertEqual(extractor.extract_image(path), extractor.NO_METADATA)

    def test_jpeg_plain_sentinel_not_jfif(self):
        data = save_jpeg_bytes()
        path = self.write_tmp(data, ".jpeg")
        self.assertEqual(extractor.extract_image(path), extractor.NO_METADATA)

    def test_gif_comment_unicode(self):
        buf = io.BytesIO()
        Image.new("RGB", (4, 4)).convert("P").save(buf, "GIF", comment="caf\u00e9".encode("utf-8"))
        result = json.loads(extractor.extract_image(self.write_tmp(buf.getvalue(), ".gif")))
        self.assertEqual(result["text"]["comment"], "caf\u00e9")
        # 'version'/'background'/'loop'/'duration' are structural, not metadata
        self.assertNotIn("loop", result.get("text", {}))

    def test_webp_sections(self):
        buf = io.BytesIO()
        Image.new("RGB", (4, 4)).save(buf, "WEBP", exif=build_exif_tiff(), xmp=TIFF_XMP)
        result = json.loads(extractor.extract_image(self.write_tmp(buf.getvalue(), ".webp")))
        self.assertEqual(result["exif"]["Make"], "MAGIKTEST")
        self.assertEqual(result["xmp"], "<x:xmpmeta>xmp</x:xmpmeta>")

    def test_tiff_handcrafted_sections(self):
        path = self.write_tmp(build_full_tiff(), ".tif")
        result = json.loads(extractor.extract_image(path))
        self.assertEqual(result["exif"]["Make"], "MAGIKTEST")
        self.assertEqual(result["exif"]["ImageDescription"], "desc")
        self.assertEqual(result["exif"]["Exif"]["DateTimeOriginal"], "2026:12:12 00:00:00")
        self.assertEqual(result["exif"]["GPSInfo"]["GPSLatitudeRef"], "N")
        self.assertEqual(result["exif"]["Exif"]["Interop"]["InteropIndex"], "R98")
        self.assertEqual(result["xmp"], "<x:xmpmeta>xmp</x:xmpmeta>")
        self.assertEqual(result["icc"]["_encoding"], "base64")
        # structural tags must not leak into the exif section
        for key in ("ImageWidth", "BitsPerSample", "StripOffsets", "SamplesPerPixel"):
            self.assertNotIn(key, result["exif"])

    def test_bmp_sentinel(self):
        buf = io.BytesIO()
        Image.new("RGB", (4, 4)).save(buf, "BMP")
        path = self.write_tmp(buf.getvalue(), ".bmp")
        self.assertEqual(extractor.extract_image(path), extractor.NO_METADATA)


# ---------------------------------------------------------------------------
# Error / sentinel contract
# ---------------------------------------------------------------------------

class ContractTests(unittest.TestCase, TempFileMixin):
    def test_missing_file_raises_not_sentinel(self):
        missing = os.path.join(tempfile.gettempdir(), "definitely-missing-file.png")
        with self.assertRaises(extractor.MetadataExtractionError):
            extractor.extract_image(missing)

    def test_unsupported_extensions_rejected(self):
        for ext in (".heic", ".heif", ".mp4", ".xyz"):
            with self.subTest(ext=ext):
                with self.assertRaises(extractor.MetadataExtractionError):
                    extractor.extract_image("whatever" + ext)

    def test_allowlist_matches_documented_formats(self):
        self.assertEqual(
            extractor.SUPPORTED_IMAGE_EXTENSIONS,
            frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}),
        )

    def test_content_not_matching_extension_raises(self):
        path = self.write_tmp(b"not an image at all", ".png")
        with self.assertRaises(extractor.MetadataExtractionError):
            extractor.extract_image(path)

    def test_key_order_deterministic(self):
        data = save_jpeg_bytes(
            exif=b"Exif\x00\x00" + build_exif_tiff(), xmp=TIFF_XMP,
            icc_profile=TIFF_ICC, comment="hi",
        )
        out = extractor.extract_image(self.write_tmp(data, ".jpg"))
        pairs = json.loads(out, object_pairs_hook=lambda p: p)
        top_keys = [k for k, _ in pairs]
        order = [k for k in extractor.SECTION_ORDER if k in top_keys]
        self.assertEqual(top_keys, order)

    def test_extension_case_insensitive(self):
        png = png_insert(base_png_bytes(), b"eXIf", build_exif_tiff())
        path = self.write_tmp(png, ".PNG")
        result = json.loads(extractor.extract_image(path))
        self.assertEqual(result["exif"]["Make"], "MAGIKTEST")

    def test_no_nan_or_infinity_in_output(self):
        png = png_insert(base_png_bytes(), b"eXIf", build_exif_tiff())
        out = extractor.extract_image(self.write_tmp(png, ".png"))
        self.assertNotIn("NaN", out)
        self.assertNotIn("Infinity", out)

    def test_memory_error_propagates_not_converted(self):
        # L-3: resource failures must not be downgraded to
        # MetadataExtractionError (or warnings).
        path = self.write_tmp(base_png_bytes(), ".png")
        with mock.patch("extractor.Image.open", side_effect=MemoryError):
            with self.assertRaises(MemoryError):
                extractor.extract_image(path)

    def test_recursion_error_in_section_parsing_propagates(self):
        # L-3: RecursionError during metadata inspection must propagate
        # instead of becoming a MetadataExtractionError.
        path = self.write_tmp(png_insert(base_png_bytes(), b"eXIf", build_exif_tiff()), ".png")
        with mock.patch.object(extractor, "_extract_image_sections", side_effect=RecursionError):
            with self.assertRaises(RecursionError):
                extractor.extract_image(path)


# ---------------------------------------------------------------------------
# Video extraction (fake av injected; real av covered by Tier 2)
# ---------------------------------------------------------------------------

class FakeStream:
    def __init__(self, index, type_, metadata=None, fail=False):
        self.index = index
        self.type = type_
        self._metadata = metadata
        self._fail = fail

    @property
    def metadata(self):
        if self._fail:
            raise RuntimeError("stream metadata boom")
        return self._metadata


class FakeContainer:
    def __init__(self, metadata, streams):
        self.metadata = metadata
        self.streams = streams

    def close(self):
        pass


class FakeAV:
    def __init__(self, container=None, open_error=None):
        self.container = container
        self.open_error = open_error
        self.opened_with = []
        self.last_seek = None

    def open(self, target):
        self.opened_with.append(target)
        if self.open_error:
            raise self.open_error
        return self.container


class VideoTests(unittest.TestCase):
    def _patch(self, fake):
        original = extractor._import_av
        extractor._import_av = lambda: fake
        self.addCleanup(setattr, extractor, "_import_av", original)
        return fake

    def test_container_and_streams(self):
        streams = [
            FakeStream(0, "video", {"language": "eng", "vendor_id": "x"}),
            FakeStream(1, "audio", {}),            # valid but empty -> omitted
        ]
        fake = self._patch(FakeAV(FakeContainer({"title": "T"}, streams)))
        result = json.loads(extractor.extract_video("/tmp/does-not-matter.mp4"))
        self.assertEqual(fake.opened_with, ["/tmp/does-not-matter.mp4"])
        self.assertEqual(result["video"]["container"], {"title": "T"})
        self.assertEqual(
            result["video"]["streams"],
            [{"index": 0, "type": "video", "metadata": {"language": "eng", "vendor_id": "x"}}],
        )
        self.assertNotIn("warnings", result)

    def test_one_failing_stream_isolated(self):
        streams = [
            FakeStream(0, "video", {"language": "eng"}),
            FakeStream(1, "audio", fail=True),
            FakeStream(2, "subtitle", {"title": "subs"}),
        ]
        fake = self._patch(FakeAV(FakeContainer({"title": "T"}, streams)))
        result = json.loads(extractor.extract_video("/tmp/x.mp4"))
        self.assertEqual(result["video"]["container"], {"title": "T"})
        self.assertEqual([s["index"] for s in result["video"]["streams"]], [0, 2])
        warn_sections = [w["section"] for w in result["warnings"]]
        self.assertEqual(warn_sections, ["video.stream:1"])

    def test_container_metadata_failure_isolated(self):
        class BadMetaContainer:
            streams = []

            @property
            def metadata(self):
                raise RuntimeError("container metadata boom")

            def close(self):
                pass

        streams = [FakeStream(0, "video", {"language": "eng"})]
        BadMetaContainer.streams = streams
        self._patch(FakeAV(BadMetaContainer()))
        result = json.loads(extractor.extract_video("/tmp/x.mp4"))
        self.assertNotIn("container", result["video"])
        self.assertEqual(result["video"]["streams"][0]["index"], 0)
        self.assertEqual([w["section"] for w in result["warnings"]], ["video"])

    def test_open_failure_raises_not_sentinel(self):
        fake = self._patch(FakeAV(open_error=OSError("no such file or directory")))
        with self.assertRaises(extractor.MetadataExtractionError):
            extractor.extract_video("/tmp/missing.mp4")

    def test_bytesio_source_rewound(self):
        buf = io.BytesIO(b"fakematerial")
        buf.seek(5)
        fake = self._patch(FakeAV(FakeContainer({"k": "v"}, [])))
        result = json.loads(extractor.extract_video(buf))
        self.assertIs(fake.opened_with[0], buf)
        self.assertEqual(buf.tell(), 0)  # stream rewound before av.open
        self.assertEqual(result["video"]["container"], {"k": "v"})

    def test_no_metadata_sentinel(self):
        streams = [FakeStream(0, "video", None)]
        self._patch(FakeAV(FakeContainer({}, streams)))
        self.assertEqual(extractor.extract_video("/tmp/x.mp4"), extractor.NO_METADATA)

    def test_malformed_only_yields_warnings_json(self):
        streams = [FakeStream(1, "audio", fail=True)]
        self._patch(FakeAV(FakeContainer({}, streams)))
        out = extractor.extract_video("/tmp/x.mp4")
        self.assertNotEqual(out, extractor.NO_METADATA)
        result = json.loads(out)
        self.assertEqual([w["section"] for w in result["warnings"]], ["video.stream:1"])

    def test_invalid_source_type_raises(self):
        self._patch(FakeAV(FakeContainer({}, [])))
        with self.assertRaises(extractor.MetadataExtractionError):
            extractor.extract_video(12345)

    def test_recursion_error_on_open_propagates(self):
        # L-3: av.open failing with RecursionError must not be converted
        # into MetadataExtractionError.
        self._patch(FakeAV(open_error=RecursionError()))
        with self.assertRaises(RecursionError):
            extractor.extract_video("/tmp/x.mp4")

    def test_memory_error_in_stream_metadata_propagates(self):
        # L-3: per-stream isolation must not swallow MemoryError.
        class BoomStream:
            index = 3
            type = "video"

            @property
            def metadata(self):
                raise MemoryError()

        self._patch(FakeAV(FakeContainer({"title": "T"}, [BoomStream()])))
        with self.assertRaises(MemoryError):
            extractor.extract_video("/tmp/x.mp4")


if __name__ == "__main__":
    unittest.main(verbosity=2)
