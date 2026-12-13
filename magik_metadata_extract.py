"""Magik Metadata Extract -- V3 ComfyUI node.

Extracts embedded metadata from the ORIGINAL input file (never from decoded
pixels) and returns it as a single STRING: either one JSON object or exactly
"No Embedded Metadata". The extraction contract lives in extractor.py; this
module only adapts ComfyUI inputs to that contract and returns the extractor's
string unchanged (no re-serialization).

Since 1.2.0 a second STRING output, "Prompt", returns the positive/negative
text conditioning recorded in the file's embedded ComfyUI prompt/workflow
payload (resolved by workflow_prompts.py, rendered as JSON or plain text per
the "Prompt Format" combo), or exactly "No ComfyUI Workflow" when the file
carries no such payload. Prompt resolution never affects the Metadata output.

Input routing (1.1.0+):
- source_file (String widget driven by js/magik_metadata_extract.js) when
  non-empty: the chosen file -- uploaded byte-for-byte into ComfyUI's input
  directory by the frontend -- is resolved with
  folder_paths.get_annotated_filepath() and routed by extension:
  image extensions -> extract_image_bundle(...)
  video extensions -> extract_video_bundle(...)
  anything else    -> ValueError (node error)
- video socket connected (and source_file empty)
  -> extract_video_bundle(video.get_stream_source())
- neither -> ValueError (node error)

A non-empty source_file takes precedence over a connected VIDEO socket: the
file picker is the node's primary source and its widget always carries the
last selection. When both are present the frontend draws a hint pointing at
the Clear-selection button. (1.0.0's combo picker had the opposite rule; the
widget value changed name/format in 1.1.0, so no old workflow relied on it.)
"""

import os

import folder_paths
from comfy_api.latest import io

from . import workflow_prompts
from .extractor import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
    extract_image_bundle,
    extract_video_bundle,
)
from .workflow_prompts import NO_PROMPT


def _video_stream_source(video):
    """Ask the VIDEO object for its source: a filesystem path (str) or a
    seekable binary stream (e.g. io.BytesIO), depending on its origin.

    The node never reads, seeks, or consumes the stream itself; extract_video()
    owns opening and rewinding it.
    """
    get_stream_source = getattr(video, "get_stream_source", None)
    if get_stream_source is None:
        raise ValueError(
            "Magik Metadata Extract: the connected VIDEO does not expose "
            "get_stream_source(), so its original file cannot be inspected."
        )
    return get_stream_source()


def _route_source_file(source_file):
    """Resolve a picker value against the input directory and route by
    extension. The extension lists are the extractor's own allowlists, so
    the routed parser can never drift from the implemented ones."""
    path = folder_paths.get_annotated_filepath(source_file)
    ext = os.path.splitext(source_file)[1].lower()
    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        return extract_image_bundle(path)
    if ext in SUPPORTED_VIDEO_EXTENSIONS:
        return extract_video_bundle(path)
    raise ValueError(
        "Magik Metadata Extract: unsupported file type %r. Supported images: "
        "%s; supported videos: %s."
        % (
            ext or "(no extension)",
            ", ".join(sorted(SUPPORTED_IMAGE_EXTENSIONS)),
            ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS)),
        )
    )


def _prompt_output(info, prompt_format):
    """Render the Prompt output from an extractor bundle's side channel.

    analyze() degrades any unresolvable payload to structured notes (it only
    returns None when no payload exists at all -> the NO_PROMPT sentinel);
    render() raises only for a corrupt prompt_format value.
    """
    result = workflow_prompts.analyze(
        info.get("payloads") or {}, info.get("notes") or ()
    )
    if result is None:
        return NO_PROMPT
    return workflow_prompts.render(result, prompt_format)


class MagikMetadataExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Magik.MetadataExtract",
            display_name="Magik Metadata Extract",
            category="Magik/IO",
            description=(
                "Returns the metadata embedded in the original image or video "
                "file as a JSON string (EXIF, PNG text chunks, XMP, ICC, "
                "ComfyUI prompt/workflow payloads, video container/stream "
                "metadata). Choose a file with the picker (from anywhere on "
                "the system; it is uploaded to the input directory) or "
                "connect a VIDEO source. Outputs exactly 'No Embedded "
                "Metadata' when the file inspects cleanly but contains none. "
                "The Prompt output additionally returns the positive/negative "
                "text conditioning from the file's embedded ComfyUI workflow "
                "(JSON or plain text per the Prompt Format input), or 'No "
                "ComfyUI Workflow' when the file carries no such payload."
            ),
            search_aliases=[
                "metadata", "exif", "png text", "xmp", "icc",
                "prompt", "workflow", "positive", "negative", "conditioning",
                "file info", "upload", "file",
            ],
            inputs=[
                io.String.Input(
                    "source_file",
                    display_name="Image / Video File",
                    default="",
                    tooltip=(
                        "Chosen with the Choose button or by dropping a file "
                        "onto the node: any image or video from your system. "
                        "The file is uploaded byte-for-byte into ComfyUI's "
                        "input directory and its ORIGINAL bytes are inspected "
                        "(no pixel decoding). Leave empty to use a connected "
                        "VIDEO source instead."
                    ),
                ),
                io.Video.Input(
                    "video",
                    optional=True,
                    tooltip=(
                        "Optional VIDEO source (e.g. from Load Video). Its "
                        "original file path or stream is inspected directly. "
                        "Used only when the File input above is empty."
                    ),
                ),
                io.Combo.Input(
                    "prompt_format",
                    display_name="Prompt Format",
                    options=list(workflow_prompts.PROMPT_FORMATS),
                    default="json",
                    tooltip=(
                        "How the Prompt output is rendered: 'json' returns "
                        "the structured per-sampler conditioning result; "
                        "'plain text' returns a readable POSITIVE/NEGATIVE "
                        "block. Applies only to files carrying an embedded "
                        "ComfyUI prompt/workflow payload."
                    ),
                ),
            ],
            outputs=[
                io.String.Output("metadata", display_name="Metadata"),
                io.String.Output("prompt", display_name="Prompt"),
            ],
        )

    @classmethod
    def execute(cls, source_file=None, video=None, prompt_format="json") -> io.NodeOutput:
        # The source_file String input is required with a "" default, so the
        # executor always passes it; the keyword defaults only guard direct
        # calls. A non-empty selection wins over a connected VIDEO socket
        # (the frontend shows a hint when both are present).
        if source_file:
            metadata, info = _route_source_file(source_file)
        elif video is not None:
            metadata, info = extract_video_bundle(_video_stream_source(video))
        else:
            raise ValueError(
                "Magik Metadata Extract: choose an image/video file with the "
                "picker, or connect a VIDEO source."
            )
        return io.NodeOutput(metadata, _prompt_output(info, prompt_format))

    @classmethod
    def fingerprint_inputs(cls, source_file=None, video=None, prompt_format="json"):
        # Mirrors execute's signature (the executor passes every input keyword);
        # prompt_format is deliberately NOT part of the fingerprint: a combo
        # change alters the node signature itself, which already invalidates
        # the cache. video is never a VIDEO object here: the executor omits
        # keywords for unconnected inputs, and during cache-is-changed
        # evaluation linked inputs are also supplied as None
        # (execution.get_input_data called with execution_list=None). No VIDEO
        # fingerprint is computed: never stat a hypothetical path or consume a
        # stream. Upstream video changes still invalidate this node's cache
        # because ComfyUI's node signature includes every ancestor's immediate
        # signature (comfy_execution/caching.py:get_node_signature), carrying
        # the producer's own fingerprint (e.g. LoadVideo's file mtime).
        if not source_file:
            return None
        try:
            return os.path.getmtime(
                folder_paths.get_annotated_filepath(source_file)
            )
        except (OSError, ValueError):
            # Missing/deleted/stale selection: return None so the node always
            # re-runs and execute() can report the real error.
            return None
