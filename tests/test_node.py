"""Tier 2 tests for the Magik Metadata Extract ComfyUI node.

These run without a ComfyUI install and without PyAV: comfy_api,
comfy_api.latest and folder_paths are stubbed via sys.modules (same
conventions as comfyui-magik-duration/tests/test_parity.py and
comfyui-magik-load-image/tests/test_magik_load_image.py), and the pack
directory (its name contains hyphens, so it cannot be imported by name) is
loaded as a synthetic package.

Image extraction tests use the real extractor with dynamically generated
fixtures. Extension routing and video-socket tests monkeypatch the node
module's extract_image_bundle/extract_video_bundle, because PyAV is not
available in this sandbox.

    python3 tests/test_node.py
"""

import asyncio
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_NAME = "magik_metadata_extract_pkg"

_STUB_MODULES = ("comfy_api", "comfy_api.latest", "comfy_api.latest.io",
                 "folder_paths")


# ---------------------------------------------------------------------------
# ComfyUI stubs
# ---------------------------------------------------------------------------

def make_io_stub():
    """Minimal stand-in for comfy_api.latest (+ its io submodule), recording
    constructor args so tests can assert the declared schema."""
    latest = types.ModuleType("comfy_api.latest")
    io_stub = types.ModuleType("comfy_api.latest.io")

    class _Field:
        def __init__(self, id, **kwargs):
            self.id = id
            self.kwargs = kwargs

    class ComfyNode:
        pass

    class Schema:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class NodeOutput:
        def __init__(self, *outputs, **kwargs):
            self.outputs = outputs
            self.kwargs = kwargs

    class UploadType:
        image = "image_upload"
        video = "video_upload"
        audio = "audio_upload"
        model = "model_upload"

    class ComfyExtension:
        pass

    class _TypeNamespace:
        Input = _Field
        Output = _Field

    io_stub.ComfyNode = ComfyNode
    io_stub.Schema = Schema
    io_stub.NodeOutput = NodeOutput
    io_stub.UploadType = UploadType
    io_stub.Combo = _TypeNamespace()
    io_stub.Video = _TypeNamespace()
    io_stub.String = _TypeNamespace()

    latest.io = io_stub
    latest.ComfyExtension = ComfyExtension
    return latest


def make_folder_paths_stub(input_dir):
    fp = types.ModuleType("folder_paths")
    fp.input_directory = input_dir

    def get_input_directory():
        return fp.input_directory

    def get_annotated_filepath(name, default_dir=None):
        base = os.path.abspath(default_dir or get_input_directory())
        path = os.path.abspath(os.path.join(base, name))
        if path != base and not path.startswith(base + os.sep):
            raise ValueError("Invalid filepath: %s" % name)
        return path

    fp.get_input_directory = get_input_directory
    fp.get_annotated_filepath = get_annotated_filepath
    return fp


def install_stubs(input_dir):
    latest = make_io_stub()
    comfy_api = types.ModuleType("comfy_api")
    comfy_api.latest = latest
    sys.modules["comfy_api"] = comfy_api
    sys.modules["comfy_api.latest"] = latest
    sys.modules["comfy_api.latest.io"] = latest.io
    sys.modules["folder_paths"] = make_folder_paths_stub(input_dir)


def unload_package_modules():
    for name in list(sys.modules):
        if name == PKG_NAME or name.startswith(PKG_NAME + "."):
            del sys.modules[name]


def load_package():
    """Load the hyphen-named pack directory as a synthetic package."""
    unload_package_modules()
    init_path = os.path.join(PACK_DIR, "__init__.py")
    spec = importlib.util.spec_from_file_location(
        PKG_NAME, init_path, submodule_search_locations=[PACK_DIR]
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def write_png_with_text(path):
    from PIL import Image, PngImagePlugin

    im = Image.new("RGB", (4, 4), (10, 20, 30))
    info = PngImagePlugin.PngInfo()
    info.add_text("author", "magik")
    im.save(path, pnginfo=info)


def write_png_without_metadata(path):
    from PIL import Image

    Image.new("RGB", (4, 4), (10, 20, 30)).save(path)


# Minimal executed-API-graph payload (what SaveImage writes as tEXt prompt).
PROMPT_GRAPH = {
    "3": {"class_type": "CLIPTextEncode",
          "inputs": {"clip": ["1", 1], "text": "a photo of a cat"}},
    "4": {"class_type": "CLIPTextEncode",
          "inputs": {"clip": ["1", 1], "text": "blurry"}},
    "7": {"class_type": "KSampler",
          "inputs": {"model": ["2", 0], "positive": ["3", 0],
                     "negative": ["4", 0], "latent_image": ["5", 0]}},
}


def write_png_with_prompt(path):
    """PNG carrying a small tEXt 'prompt' chunk (valid API-format graph)."""
    import json as _json
    import struct
    import zlib
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(buf, format="PNG")
    raw = buf.getvalue()
    payload = b"prompt\x00" + _json.dumps(PROMPT_GRAPH).encode("utf-8")
    chunk = (struct.pack(">I", len(payload)) + b"tEXt" + payload
             + struct.pack(">I", zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF))
    i = raw.rfind(b"IEND") - 4
    with open(path, "wb") as fp:
        fp.write(raw[:i] + chunk + raw[i:])


# ---------------------------------------------------------------------------
# Base case
# ---------------------------------------------------------------------------

class NodeTestCase(unittest.TestCase):
    def setUp(self):
        self.input_dir = tempfile.mkdtemp(prefix="magik_mdx_input_")
        install_stubs(self.input_dir)
        self.pkg = load_package()
        self.node = self.pkg.MagikMetadataExtract
        self.node_mod = sys.modules[PKG_NAME + ".magik_metadata_extract"]

    def tearDown(self):
        unload_package_modules()
        for name in _STUB_MODULES:
            sys.modules.pop(name, None)
        shutil.rmtree(self.input_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

class TestRegistration(NodeTestCase):
    def test_entrypoint_returns_extension_with_the_node(self):
        extension = asyncio.run(self.pkg.comfy_entrypoint())
        nodes = asyncio.run(extension.get_node_list())
        self.assertEqual(nodes, [self.node])

    def test_v3_only_registration(self):
        # comfy_entrypoint is ignored when V1 mappings are also present;
        # the pack must not define them. WEB_DIRECTORY, by contrast, is
        # read before the V1/V3 branch (nodes.py) and must point at the
        # frontend picker.
        self.assertFalse(hasattr(self.pkg, "NODE_CLASS_MAPPINGS"))
        self.assertFalse(hasattr(self.pkg, "NODE_DISPLAY_NAME_MAPPINGS"))
        self.assertEqual(self.pkg.WEB_DIRECTORY, "./js")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

class TestSchema(NodeTestCase):
    def schema_kwargs(self):
        schema = self.node.define_schema()
        self.assertIsNotNone(schema)
        return schema.kwargs

    def test_identity(self):
        kw = self.schema_kwargs()
        self.assertEqual(kw["node_id"], "Magik.MetadataExtract")
        self.assertEqual(kw["display_name"], "Magik Metadata Extract")
        self.assertEqual(kw["category"], "Magik/IO")

    def test_two_string_outputs(self):
        kw = self.schema_kwargs()
        self.assertEqual(len(kw["outputs"]), 2)
        self.assertEqual(kw["outputs"][0].id, "metadata")
        self.assertEqual(kw["outputs"][0].kwargs["display_name"], "Metadata")
        self.assertEqual(kw["outputs"][1].id, "prompt")
        self.assertEqual(kw["outputs"][1].kwargs["display_name"], "Prompt")

    def test_file_input_is_required_string_default_empty(self):
        kw = self.schema_kwargs()
        self.assertEqual(len(kw["inputs"]), 3)
        file_input, video_input, _ = kw["inputs"]
        self.assertEqual(file_input.id, "source_file")
        self.assertEqual(file_input.kwargs["default"], "")
        self.assertFalse(file_input.kwargs.get("optional"))
        self.assertNotIn("upload", file_input.kwargs)

    def test_prompt_format_combo_defaults_to_json(self):
        kw = self.schema_kwargs()
        fmt_input = kw["inputs"][2]
        self.assertEqual(fmt_input.id, "prompt_format")
        self.assertEqual(fmt_input.kwargs["display_name"], "Prompt Format")
        self.assertEqual(list(fmt_input.kwargs["options"]),
                         ["json", "plain text"])
        self.assertEqual(fmt_input.kwargs["default"], "json")
        self.assertFalse(fmt_input.kwargs.get("optional"))

    def test_video_input_is_optional_socket(self):
        kw = self.schema_kwargs()
        video_input = kw["inputs"][1]
        self.assertEqual(video_input.id, "video")
        self.assertTrue(video_input.kwargs["optional"])


# ---------------------------------------------------------------------------
# Execute routing (extractors stubbed: file-extension routing + video socket)
# ---------------------------------------------------------------------------

class FakeVideo:
    def __init__(self, source):
        self.source = source

    def get_stream_source(self):
        return self.source


class TestExecuteRouting(NodeTestCase):
    # Bundle entry points are what the node calls now: (metadata, info).
    # An info without payloads must render the Prompt sentinel.
    EMPTY_INFO = {"payloads": {}, "notes": []}

    def patch_extractors(self):
        calls = {"video": [], "image": []}
        self.node_mod.extract_video_bundle = lambda source: (
            calls["video"].append(source)
            or ("VIDEO-RESULT", dict(self.EMPTY_INFO))
        )
        self.node_mod.extract_image_bundle = lambda path: (
            calls["image"].append(path)
            or ("IMAGE-RESULT", dict(self.EMPTY_INFO))
        )
        return calls

    def test_image_extension_routes_to_image_extractor(self):
        calls = self.patch_extractors()
        out = self.node.execute(source_file="a.png", video=None)
        self.assertEqual(out.outputs, ("IMAGE-RESULT", "No ComfyUI Workflow"))
        self.assertEqual(calls["image"], [os.path.join(self.input_dir, "a.png")])
        self.assertEqual(calls["video"], [])

    def test_video_extension_routes_to_video_extractor(self):
        calls = self.patch_extractors()
        out = self.node.execute(source_file="clip.mp4", video=None)
        self.assertEqual(out.outputs, ("VIDEO-RESULT", "No ComfyUI Workflow"))
        self.assertEqual(calls["video"], [os.path.join(self.input_dir, "clip.mp4")])
        self.assertEqual(calls["image"], [])

    def test_file_wins_over_connected_video(self):
        calls = self.patch_extractors()
        stream = object()
        out = self.node.execute(source_file="a.png", video=FakeVideo(stream))
        self.assertEqual(out.outputs, ("IMAGE-RESULT", "No ComfyUI Workflow"))
        self.assertEqual(calls["image"], [os.path.join(self.input_dir, "a.png")])
        self.assertEqual(calls["video"], [])

    def test_video_socket_used_when_file_empty(self):
        calls = self.patch_extractors()
        stream = object()
        out = self.node.execute(source_file="", video=FakeVideo(stream))
        self.assertEqual(out.outputs, ("VIDEO-RESULT", "No ComfyUI Workflow"))
        self.assertEqual(calls["video"], [stream])
        self.assertEqual(calls["image"], [])

    def test_subpath_resolves_within_input(self):
        calls = self.patch_extractors()
        self.node.execute(source_file="sub/a.png", video=None)
        self.assertEqual(
            calls["image"], [os.path.join(self.input_dir, "sub", "a.png")]
        )

    def test_traversal_source_raises(self):
        with self.assertRaises(ValueError):
            self.node.execute(source_file="../outside.png", video=None)

    def test_unsupported_extension_raises(self):
        with self.assertRaisesRegex(ValueError, "unsupported file type"):
            self.node.execute(source_file="notes.txt", video=None)

    def test_video_without_get_stream_source_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self.node.execute(source_file="", video=object())
        self.assertIn("get_stream_source", str(ctx.exception))

    def test_no_source_raises(self):
        with self.assertRaises(ValueError):
            self.node.execute(source_file="", video=None)
        with self.assertRaisesRegex(
            ValueError, "choose an image/video file"
        ):
            self.node.execute()

    def test_execute_without_video_kwarg(self):
        # The frontend omits unconnected optional inputs from the API
        # prompt, so the executor may call execute without the video
        # keyword; the signature default must absorb the omission.
        calls = self.patch_extractors()
        out = self.node.execute(source_file="a.png")
        self.assertEqual(out.outputs, ("IMAGE-RESULT", "No ComfyUI Workflow"))
        self.assertEqual(calls["video"], [])
        self.assertEqual(
            calls["image"], [os.path.join(self.input_dir, "a.png")]
        )


# ---------------------------------------------------------------------------
# Execute against the real extractor (image fixtures)
# ---------------------------------------------------------------------------

class TestExecuteRealExtraction(NodeTestCase):
    def run_file(self, name):
        return self.node.execute(source_file=name, video=None).outputs[0]

    def run_prompt(self, name, prompt_format="json"):
        return self.node.execute(
            source_file=name, video=None, prompt_format=prompt_format
        ).outputs[1]

    def test_png_with_text_returns_json(self):
        write_png_with_text(os.path.join(self.input_dir, "meta.png"))
        result = self.run_file("meta.png")
        data = json.loads(result)
        self.assertEqual(data["text"]["author"], "magik")

    def test_no_metadata_returns_exact_sentinel(self):
        write_png_without_metadata(os.path.join(self.input_dir, "clean.png"))
        self.assertEqual(self.run_file("clean.png"), "No Embedded Metadata")

    def test_output_identical_to_extractor(self):
        path = os.path.join(self.input_dir, "meta.png")
        write_png_with_text(path)
        extractor = sys.modules[PKG_NAME + ".extractor"]
        self.assertEqual(self.run_file("meta.png"), extractor.extract_image(path))

    def test_prompt_sentinel_without_payload(self):
        write_png_with_text(os.path.join(self.input_dir, "meta.png"))
        self.assertEqual(self.run_prompt("meta.png"), "No ComfyUI Workflow")
        self.assertEqual(self.run_prompt("meta.png", "plain text"),
                         "No ComfyUI Workflow")

    def test_prompt_resolves_embedded_graph(self):
        write_png_with_prompt(os.path.join(self.input_dir, "wf.png"))
        data = json.loads(self.run_prompt("wf.png"))
        self.assertEqual(data["source"], "prompt")
        self.assertEqual(data["notes"], [])
        self.assertEqual(data["samplers"], [{
            "node": "7",
            "class_type": "KSampler",
            "positive": ["a photo of a cat"],
            "negative": ["blurry"],
        }])
        # Metadata output keeps exposing the payload under text (1.1.0
        # behaviour unchanged): JSON-valued text is stored as raw + parsed.
        self.assertEqual(
            json.loads(self.run_file("wf.png"))["text"]["prompt"],
            {"raw": json.dumps(PROMPT_GRAPH), "parsed": PROMPT_GRAPH},
        )

    def test_prompt_plain_text_format(self):
        write_png_with_prompt(os.path.join(self.input_dir, "wf.png"))
        self.assertEqual(
            self.run_prompt("wf.png", "plain text"),
            "SAMPLER 7 (KSampler)\n"
            "POSITIVE:\n  a photo of a cat\n"
            "NEGATIVE:\n  blurry",
        )

    def test_prompt_invalid_format_raises(self):
        write_png_with_prompt(os.path.join(self.input_dir, "wf.png"))
        with self.assertRaisesRegex(ValueError, "prompt format"):
            self.run_prompt("wf.png", "yaml")

    def test_corrupt_file_raises_not_sentinel(self):
        with open(os.path.join(self.input_dir, "corrupt.png"), "wb") as fp:
            fp.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
        with self.assertRaises(ValueError):
            self.run_file("corrupt.png")

    def test_unsupported_extension_raises(self):
        with open(os.path.join(self.input_dir, "photo.heic"), "wb") as fp:
            fp.write(b"\x00\x00\x00\x18ftypheic")
        with self.assertRaises(ValueError) as ctx:
            self.run_file("photo.heic")
        self.assertIn("unsupported file type", str(ctx.exception))

    def test_missing_file_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self.run_file("ghost.png")
        self.assertIn("does not exist", str(ctx.exception))


# ---------------------------------------------------------------------------
# fingerprint_inputs
# ---------------------------------------------------------------------------

class TestFingerprint(NodeTestCase):
    def test_mtime_for_image_file(self):
        path = os.path.join(self.input_dir, "a.png")
        write_png_without_metadata(path)
        self.assertEqual(
            self.node.fingerprint_inputs(source_file="a.png", video=None),
            os.path.getmtime(path),
        )

    def test_mtime_for_video_file(self):
        path = os.path.join(self.input_dir, "a.mp4")
        with open(path, "wb") as fp:
            fp.write(b"\x00\x00\x00\x18ftypmp42")
        self.assertEqual(
            self.node.fingerprint_inputs(source_file="a.mp4", video=None),
            os.path.getmtime(path),
        )

    def test_none_for_empty_or_missing_file(self):
        self.assertIsNone(self.node.fingerprint_inputs(source_file=None, video=None))
        self.assertIsNone(self.node.fingerprint_inputs(source_file="", video=None))
        self.assertIsNone(
            self.node.fingerprint_inputs(source_file="ghost.png", video=None)
        )

    def test_fingerprint_without_video_kwarg(self):
        # Executor contract: unconnected optional inputs may be omitted
        # from the call; signature defaults must absorb the omission.
        path = os.path.join(self.input_dir, "a.png")
        write_png_without_metadata(path)
        self.assertEqual(
            self.node.fingerprint_inputs(source_file="a.png"),
            os.path.getmtime(path),
        )

    def test_none_for_traversal_attempt(self):
        self.assertIsNone(
            self.node.fingerprint_inputs(source_file="../outside.png", video=None)
        )


# ---------------------------------------------------------------------------
# Pack metadata
# ---------------------------------------------------------------------------

class TestPackMetadata(unittest.TestCase):
    def test_pyproject_declares_no_dependencies(self):
        # Pillow and av are ComfyUI core dependencies; the pack must not add any.
        with open(os.path.join(PACK_DIR, "pyproject.toml"), encoding="utf-8") as fp:
            text = fp.read()
        self.assertIn("dependencies = []", text)
        self.assertIn("Magik Metadata Extract", text)
        self.assertIn("PublisherId", text)
        self.assertIn('version = "1.2.0"', text)

    def test_no_torch_import_in_pack_modules(self):
        for name in ("magik_metadata_extract.py", "extractor.py",
                     "workflow_prompts.py", "__init__.py"):
            with open(os.path.join(PACK_DIR, name), encoding="utf-8") as fp:
                self.assertNotIn(
                    "import torch", fp.read(), "%s must not import torch" % name
                )

    def test_frontend_extension_present(self):
        js_path = os.path.join(PACK_DIR, "js", "magik_metadata_extract.js")
        self.assertTrue(os.path.isfile(js_path))
        with open(js_path, encoding="utf-8") as fp:
            text = fp.read()
        self.assertIn("Magik.MetadataExtract", text)
        self.assertIn("/upload/image", text)
        self.assertIn('WIDGET_ID = "source_file"', text)

    def test_extractor_defines_video_extensions(self):
        # The node routes video extensions to extract_video(); the allowlist
        # must live in extractor.py next to the image one.
        with open(os.path.join(PACK_DIR, "extractor.py"), encoding="utf-8") as fp:
            text = fp.read()
        self.assertIn("SUPPORTED_VIDEO_EXTENSIONS = frozenset(", text)
        for ext in ('".mp4"', '".webm"', '".mkv"', '".mov"'):
            self.assertIn(ext, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
