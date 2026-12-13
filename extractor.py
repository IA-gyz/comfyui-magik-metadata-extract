"""Core metadata extraction for Magik Metadata Extract.

This module is deliberately free of ComfyUI imports so it can be unit-tested
with the plain Python standard library plus Pillow.

Contract (approved design):
- ``extract_image(path)`` and ``extract_video(source)`` return either the
  exact sentinel string ``No Embedded Metadata`` or a JSON object string.
- ``extract_image_bundle`` / ``extract_video_bundle`` (1.2.0+) return the same
  metadata string plus a Prompt side channel (``{keyword: payload}`` for the
  embedded ComfyUI ``prompt``/``workflow`` payloads + collection notes), in
  the same single pass. The metadata string is byte-identical to the plain
  entry points.
- The JSON object (when metadata exists) has a deterministic key order:
  ``text``, ``exif``, ``xmp``, ``icc``, ``video``, ``warnings``.
- Sections with no useful metadata are omitted. A section that could not be
  decoded yields an entry in ``warnings`` and is otherwise skipped.
- A file that cannot be inspected at all raises ``MetadataExtractionError``;
  the sentinel is never used for "could not inspect".
- Metadata is never fabricated and no pixel data is ever decoded.
"""

from __future__ import annotations

import base64
import json
import math
import numbers
import os
import struct
import zlib

from PIL import ExifTags, Image

NO_METADATA = "No Embedded Metadata"

# Formats actually handled by the v1 image path (Pillow-based).
SUPPORTED_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
)

# Container extensions the node routes to extract_video(). PyAV opens by
# content, not extension; this list only drives node-side routing (and the
# frontend drop/pick filter mirrors it in js/magik_metadata_extract.js).
SUPPORTED_VIDEO_EXTENSIONS = frozenset(
    {
        ".mp4", ".webm", ".mkv", ".mov", ".avi", ".m4v",
        ".mpg", ".mpeg", ".wmv", ".flv", ".ts", ".ogv",
    }
)

SECTION_ORDER = ("text", "exif", "xmp", "icc", "video", "warnings")

# Safety limits.
MAX_INLINE_BYTES = 1 << 20      # 1 MiB: max raw bytes parsed/returned per item
MAX_DEPTH = 8                   # recursion depth limit for EXIF value walking
MAX_IFD_ENTRIES = 512           # entries kept per IFD/list before truncation warning
MAX_CHUNK_LENGTH = 1 << 27      # 128 MiB: plausible PNG chunk length guard
MAX_KEYWORD_PEEK = 256          # bytes peeked to read a PNG text keyword
MAX_METADATA_CHUNKS = 256       # global cap: PNG metadata chunks collected per file
MAX_SCANNED_METADATA_BYTES = 8 << 20  # global cap: collected metadata payload bytes
MAX_WORKFLOW_BYTES = 16 << 20   # max embedded ComfyUI prompt/workflow payload collected

# PNG tEXt/zTXt/iTXt keywords (and video container tags) that carry the
# embedded ComfyUI graph payloads (design docs/design-prompt-output.md).
WORKFLOW_PAYLOAD_KEYWORDS = frozenset({"prompt", "workflow"})

# Resource/process failures must never be downgraded to metadata warnings or
# MetadataExtractionError; the broad handlers below re-raise these.
_FATAL_EXCEPTIONS = (MemoryError, RecursionError)

# TIFF/PNG eXIf structural tags: ordinary container properties, not embedded
# descriptive metadata (per approved design section 1).
TIFF_STRUCTURAL_DENYLIST = frozenset(
    {
        256,   # ImageWidth
        257,   # ImageLength
        258,   # BitsPerSample
        259,   # Compression
        262,   # PhotometricInterpretation
        273,   # StripOffsets
        277,   # SamplesPerPixel
        278,   # RowsPerStrip
        279,   # StripByteCounts
        282,   # XResolution
        283,   # YResolution
        284,   # PlanarConfiguration
        296,   # ResolutionUnit
    }
)

_IFD_POINTER_TAGS = frozenset({ExifTags.IFD.Exif, ExifTags.IFD.GPSInfo})


class MetadataExtractionError(ValueError):
    """The source file could not be inspected (missing, unreadable, unsupported)."""


def _warn(warnings, section, reason):
    warnings.append({"section": section, "reason": str(reason)})


def _render(sections, warnings):
    """Render the deterministic JSON object, or the sentinel when nothing was found."""
    out = {}
    for key in SECTION_ORDER:
        if key == "warnings":
            continue
        value = sections.get(key)
        if value:  # omit empty/missing sections
            out[key] = value
    if warnings:
        out["warnings"] = list(warnings)
    if not out:
        return NO_METADATA
    return json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False)


# ---------------------------------------------------------------------------
# Byte / string helpers
# ---------------------------------------------------------------------------

def _b64_envelope(raw):
    return {"_encoding": "base64", "value": base64.b64encode(bytes(raw)).decode("ascii")}


def _has_control_chars(s):
    return any(
        (ord(ch) < 0x20 and ch not in "\t\n\r") or ch == "\x7f" for ch in s
    )


def _decode_text(raw, warnings, section):
    """Decode raw metadata bytes to text; utf-8, then cp1252, else base64 envelope."""
    if isinstance(raw, str):
        return _text_from_str(raw, warnings, section)
    raw = bytes(raw)
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            s = raw.decode("cp1252")
        except UnicodeDecodeError:
            _warn(warnings, section, "value could not be decoded as text; base64 envelope used")
            return _b64_envelope(raw)
    if _has_control_chars(s):
        return _b64_envelope(raw)
    return s


def _json_wrap_if_parsed(s):
    """Known JSON-valued text (ComfyUI prompt/workflow, etc.): keep raw + parsed."""
    try:
        parsed = json.loads(s)
    except (ValueError, TypeError):
        return s
    if isinstance(parsed, (dict, list)):
        return {"raw": s, "parsed": parsed}
    return s


def _text_from_str(s, warnings, section, raw=None):
    """Wrap decoded text; base64-envelope it when control chars are present.

    ``raw`` must be the ORIGINAL metadata bytes whenever the caller has them:
    the envelope is built from those bytes so invalid or non-text metadata is
    base64-encoded without alteration. A str-only source (no bytes available)
    is re-encoded as UTF-8, which preserves the characters even though it may
    not reproduce the original file bytes.
    """
    if _has_control_chars(s):
        if raw is None:
            raw = s.encode("utf-8", "surrogateescape")
        return _b64_envelope(raw)
    return _json_wrap_if_parsed(s)


# ---------------------------------------------------------------------------
# EXIF recursive serializer
# ---------------------------------------------------------------------------

def _tag_name(tag, name_map):
    name = name_map.get(tag)
    if name:
        return name
    return "0x%04X" % tag


def _serialize_exif_value(value, depth, seen, warnings, section):
    """Safe recursive serializer for nested IFD values.

    Handles: dict, tuple/list, bytes, str, int, float, IFDRational/Fraction,
    bool, None, unknown types. Enforces depth/cycle/size limits with warnings.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        _warn(warnings, section, "non-finite float replaced with null")
        return None
    if isinstance(value, numbers.Rational):
        # PIL.TiffImagePlugin.IFDRational and fractions.Fraction
        try:
            f = float(value)
        except (ZeroDivisionError, ValueError, OverflowError):
            _warn(warnings, section, "invalid rational value replaced with null")
            return None
        if math.isfinite(f):
            return f
        _warn(warnings, section, "non-finite rational replaced with null")
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) > MAX_INLINE_BYTES:
            _warn(warnings, section, "byte value exceeds size limit and was skipped")
            return None
        try:
            s = raw.decode("utf-8").rstrip("\x00")  # TIFF ASCII null terminators
        except UnicodeDecodeError:
            return _b64_envelope(raw)
        if _has_control_chars(s):
            return _b64_envelope(raw)
        return s
    if isinstance(value, (tuple, list, dict)):
        marker = id(value)
        if marker in seen:
            _warn(warnings, section, "circular reference detected")
            return {"_encoding": "circular"}
        if depth > MAX_DEPTH:
            _warn(warnings, section, "maximum nesting depth exceeded")
            return None
        seen = seen | {marker}
        if isinstance(value, dict):
            out = {}
            for i, (k, v) in enumerate(value.items()):
                if i >= MAX_IFD_ENTRIES:
                    _warn(warnings, section, "container truncated at %d entries" % MAX_IFD_ENTRIES)
                    break
                key = k if isinstance(k, str) else str(k)
                out[key] = _serialize_exif_value(v, depth + 1, seen, warnings, section)
            return out
        if len(value) > MAX_IFD_ENTRIES:
            _warn(warnings, section, "list truncated at %d entries" % MAX_IFD_ENTRIES)
        return [
            _serialize_exif_value(v, depth + 1, seen, warnings, section)
            for v in value[:MAX_IFD_ENTRIES]
        ]
    # Unknown type: preserve identity without fabricating.
    _warn(warnings, section, "unsupported value type %s" % type(value).__name__)
    return {"_type": type(value).__name__, "_raw": repr(value)[:200]}


def _walk_ifd(ifd, name_map, depth, seen, warnings, section, skip_tags=frozenset()):
    entries = {}
    for i, (tag, value) in enumerate(ifd.items()):
        if tag in skip_tags or tag in _IFD_POINTER_TAGS or tag in TIFF_STRUCTURAL_DENYLIST:
            continue
        if i >= MAX_IFD_ENTRIES:
            _warn(warnings, section, "IFD truncated at %d entries" % MAX_IFD_ENTRIES)
            break
        entries[_tag_name(tag, name_map)] = _serialize_exif_value(
            value, depth, seen, warnings, section
        )
    return entries


def _build_exif_section(root, warnings, skip_tags=frozenset(), section="exif"):
    """Serialize an Image.Exif root IFD plus nested Exif/GPS/Interop IFDs."""
    out = _walk_ifd(root, ExifTags.TAGS, 1, set(), warnings, section, skip_tags)
    for ptr, label, name_map in (
        (ExifTags.IFD.Exif, "Exif", ExifTags.TAGS),
        (ExifTags.IFD.GPSInfo, "GPSInfo", ExifTags.GPSTAGS),
    ):
        try:
            sub = root.get_ifd(ptr)
        except _FATAL_EXCEPTIONS:
            raise
        except Exception as exc:  # malformed sub-IFD must not sink the rest
            _warn(warnings, section, "sub-IFD %s could not be parsed: %s" % (label, exc))
            continue
        if not sub:
            continue
        skip = frozenset({ExifTags.IFD.Interop}) if ptr == ExifTags.IFD.Exif else frozenset()
        d = _walk_ifd(sub, name_map, 2, set(), warnings, section, skip)
        if ptr == ExifTags.IFD.Exif and ExifTags.IFD.Interop in sub:
            # Check the Interop pointer tag before dereferencing it:
            # Pillow 12.3.0's get_ifd(Interop) raises KeyError when the Exif
            # IFD has no 0xA005 entry (13.0 returns {}). Guarding keeps the
            # extraction identical across Pillow versions and avoids a
            # spurious warning on every image without an Interop pointer.
            try:
                itp = root.get_ifd(ExifTags.IFD.Interop)
            except _FATAL_EXCEPTIONS:
                raise
            except Exception as exc:
                _warn(warnings, section, "Interop IFD could not be parsed: %s" % exc)
                itp = None
            if itp:
                nested = _walk_ifd(itp, ExifTags.TAGS, 3, set(), warnings, section)
                if nested:
                    d["Interop"] = nested
        if d:
            out[label] = d
    return out


# ---------------------------------------------------------------------------
# PNG chunk scanner (stdlib only; validates lengths, avoids large allocations)
#
# PNG text/eXIf/iCCP chunks written by most encoders sit AFTER IDAT, which
# Pillow parses lazily: reading them via im.info/im.text forces a full pixel
# decode. Therefore PNG metadata comes from this scanner only.
# ---------------------------------------------------------------------------

def _decompress_deflate(raw, cap=MAX_INLINE_BYTES):
    """Decompress a zlib stream, capped at ``cap`` bytes (bomb guard)."""
    d = zlib.decompressobj()
    data = d.decompress(raw, cap)
    if d.unconsumed_tail or not d.eof:
        return data, True
    return data, False


_METADATA_CHUNK_TYPES = (b"eXIf", b"tEXt", b"zTXt", b"iTXt", b"iCCP")
_TEXT_CHUNK_TYPES = (b"tEXt", b"zTXt", b"iTXt")


def _prompt_note(result, keyword, note):
    result["prompt_payload_notes"].append({"keyword": keyword, "note": note})


def _decode_workflow_payload(ctype, body, keyword, result):
    """Decode a workflow payload body (after the keyword NUL) to str, or None
    with a prompt-channel note when it cannot be decoded completely."""
    if ctype == b"zTXt":
        # compression method (1 byte) \0 deflate stream
        _, _, compressed = body.partition(b"\x00")
        try:
            body, over = _decompress_deflate(compressed, MAX_WORKFLOW_BYTES)
        except zlib.error as exc:
            _prompt_note(result, keyword,
                         "zTXt '%s' could not be decompressed: %s" % (keyword, exc))
            return None
        if over:
            _prompt_note(result, keyword,
                         "zTXt '%s' decompressed beyond the workflow byte limit"
                         % keyword)
            return None
    elif ctype == b"iTXt":
        comp_flag = body[:1] == b"\x01"
        body = body[2:]
        _, _, body = body.partition(b"\x00")  # language tag
        _, _, body = body.partition(b"\x00")  # translated keyword
        if comp_flag:
            try:
                body, over = _decompress_deflate(body, MAX_WORKFLOW_BYTES)
            except zlib.error as exc:
                _prompt_note(result, keyword,
                             "iTXt '%s' could not be decompressed: %s" % (keyword, exc))
                return None
            if over:
                _prompt_note(result, keyword,
                             "iTXt '%s' decompressed beyond the workflow byte limit"
                             % keyword)
                return None
    return body.decode("utf-8", "replace")


def _collect_large_text_payload(fp, result, ctype, length):
    """Collect an oversized tEXt/zTXt/iTXt chunk when its keyword is a ComfyUI
    workflow payload keyword (prompt/workflow) and its size is within
    MAX_WORKFLOW_BYTES.

    The metadata sections keep treating the chunk as skipped: every outcome of
    this side channel is reported on result["prompt_payload_notes"] only, so
    the metadata output stays byte-identical to the pre-1.2.0 scanner. Leaves
    the file position exactly where the caller's blind seek would have.
    """
    head = fp.read(min(length, MAX_KEYWORD_PEEK))
    if not head:
        return  # truncated chunk: the old blind seek ended the scan silently
    keyword_b, sep, _ = head.partition(b"\x00")
    keyword = keyword_b.decode("latin-1", "replace")
    if sep and keyword in WORKFLOW_PAYLOAD_KEYWORDS:
        if length > MAX_WORKFLOW_BYTES:
            _prompt_note(result, keyword,
                         "%s '%s' payload of %d bytes exceeds the %d-byte "
                         "workflow limit and was skipped"
                         % (ctype.decode("ascii"), keyword, length,
                            MAX_WORKFLOW_BYTES))
            fp.seek(length - len(head) + 4, 1)
            return
        rest = fp.read(length - len(head))
        if len(rest) < length - len(head):
            _prompt_note(result, keyword,
                         "%s '%s' payload truncated; not collected"
                         % (ctype.decode("ascii"), keyword))
            return
        crc = fp.read(4)
        if len(crc) < 4:
            _prompt_note(result, keyword,
                         "%s '%s' payload truncated (missing CRC); not collected"
                         % (ctype.decode("ascii"), keyword))
            return
        data = head + rest
        if struct.unpack(">I", crc)[0] != zlib.crc32(ctype + data) & 0xFFFFFFFF:
            # CRC mismatch: keep the (possibly recoverable) payload; the note
            # stays on the prompt channel (the text section already reported
            # the chunk as skipped).
            _prompt_note(result, keyword,
                         "%s '%s' chunk failed CRC validation; payload kept"
                         % (ctype.decode("ascii"), keyword))
        _, _, body = data.partition(b"\x00")
        text = _decode_workflow_payload(ctype, body, keyword, result)
        if text is not None:
            if keyword in result["prompt_payloads"]:
                _prompt_note(result, keyword,
                             "duplicate %s payload: the last value wins" % keyword)
            result["prompt_payloads"][keyword] = text
        return
    # Not a workflow payload (or no keyword NUL within the peek): skip past it
    # exactly as the old blind seek did.
    fp.seek(length - len(head) + 4, 1)


def _scan_empty_result():
    return {
        "exif_payload": None,
        "exif_truncated": False,
        "text_chunks": [],
        "icc_profile": None,
        "warnings": [],
        # Prompt side channel (1.2.0): never affects the metadata sections.
        "prompt_payloads": {},
        "prompt_payload_notes": [],
    }


def _scan_png_chunks(fp):
    """Scan PNG chunks from a binary file object positioned at the signature.

    Returns dict: exif_payload (bytes|None), exif_truncated (bool),
    text_chunks (list of dicts: keyword, kind, value, lang, tkey),
    icc_profile (bytes|None), warnings (list of strings).

    Chunk lengths are validated against file boundaries and chunk CRCs are
    checked: a corrupt CRC never fabricates data, keeps the possibly
    recoverable payload, and always emits a deterministic warning. Collection
    is bounded by MAX_METADATA_CHUNKS/MAX_SCANNED_METADATA_BYTES; non-metadata
    chunks (IHDR/IDAT/...) are always skipped by seeking, never read.

    Also fills the prompt_payloads/prompt_payload_notes side channel: small
    tEXt/zTXt/iTXt chunks with an allowlisted keyword (prompt/workflow) are
    decoded there too, and oversized ones (keyword peeked before skipping) are
    collected up to MAX_WORKFLOW_BYTES without changing the metadata output.
    """
    result = _scan_empty_result()
    if fp.read(8) != b"\x89PNG\r\n\x1a\n":
        result["warnings"].append("invalid PNG signature")
        return result
    collected_chunks = 0
    collected_bytes = 0
    while True:
        header = fp.read(8)
        if not header:
            break  # clean end of chunk list
        if len(header) < 8:
            result["warnings"].append("truncated chunk header")
            break
        length = struct.unpack(">I", header[:4])[0]
        ctype = header[4:8]
        if length > MAX_CHUNK_LENGTH:
            result["warnings"].append("implausible chunk length %d; scanning stopped" % length)
            break
        if ctype in _METADATA_CHUNK_TYPES:
            if length > MAX_INLINE_BYTES:
                if ctype == b"eXIf":
                    result["exif_truncated"] = True
                    result["warnings"].append(
                        "eXIf chunk of %d bytes exceeds parse limit and was skipped" % length
                    )
                    fp.seek(length + 4, 1)
                    continue
                result["warnings"].append(
                    "%s chunk of %d bytes exceeds read limit and was skipped"
                    % (ctype.decode("ascii", "replace"), length)
                )
                # Prompt side channel: a large workflow payload is still
                # collected for the Prompt output; the metadata warning above
                # stays exactly as before.
                if ctype in _TEXT_CHUNK_TYPES:
                    _collect_large_text_payload(fp, result, ctype, length)
                else:
                    fp.seek(length + 4, 1)
                continue
            if (collected_chunks >= MAX_METADATA_CHUNKS
                    or collected_bytes + length > MAX_SCANNED_METADATA_BYTES):
                result["warnings"].append(
                    "PNG metadata collection limit reached; remaining metadata "
                    "chunks were skipped"
                )
                break
            data = fp.read(length)
            if len(data) < length:
                result["warnings"].append("truncated %s chunk" % ctype.decode("ascii"))
                break
            crc = fp.read(4)
            if len(crc) < 4:
                result["warnings"].append(
                    "truncated %s chunk (missing CRC)" % ctype.decode("ascii", "replace")
                )
                break
            if struct.unpack(">I", crc)[0] != zlib.crc32(ctype + data) & 0xFFFFFFFF:
                # CRC mismatch: keep the (possibly recoverable) payload but
                # always report it deterministically.
                result["warnings"].append(
                    "%s chunk failed CRC validation" % ctype.decode("ascii", "replace")
                )
            collected_chunks += 1
            collected_bytes += len(data)
            if ctype == b"eXIf":
                if result["exif_payload"] is None:
                    result["exif_payload"] = data
                else:
                    result["warnings"].append("duplicate eXIf chunk ignored")
            elif ctype == b"iCCP":
                # profile name \0 compression method \0 deflate stream
                _, _, compressed = data.partition(b"\x00")
                _, _, compressed = compressed.partition(b"\x00")
                try:
                    profile, over = _decompress_deflate(compressed)
                except zlib.error as exc:
                    result["warnings"].append("iCCP chunk could not be decompressed: %s" % exc)
                    profile, over = None, False
                if profile is not None and over:
                    # Never expose truncated decompressed data as if complete.
                    result["warnings"].append(
                        "iCCP profile decompressed beyond the byte limit; profile skipped"
                    )
                    profile = None
                if profile is not None:
                    if result["icc_profile"] is None:
                        result["icc_profile"] = profile
                    else:
                        result["warnings"].append(
                            "duplicate iCCP chunk ignored (first profile kept)"
                        )
            else:
                keyword, _, rest = data.partition(b"\x00")
                keyword = keyword.decode("latin-1", "replace")[:MAX_KEYWORD_PEEK]
                entry = {"keyword": keyword, "kind": ctype.decode("ascii"),
                         "value": rest, "lang": "", "tkey": ""}
                if ctype == b"zTXt":
                    # compression method (1 byte) \0 deflate stream
                    _, _, compressed = rest.partition(b"\x00")
                    try:
                        entry["value"], over = _decompress_deflate(compressed)
                    except zlib.error as exc:
                        result["warnings"].append("zTXt '%s' could not be decompressed: %s" % (keyword, exc))
                        continue
                    if over:
                        # Never expose truncated decompressed data as if complete.
                        result["warnings"].append(
                            "zTXt '%s' decompressed beyond the byte limit; chunk skipped" % keyword
                        )
                        continue
                elif ctype == b"iTXt":
                    comp_flag = rest[:1] == b"\x01"
                    rest = rest[2:]
                    lang, _, rest = rest.partition(b"\x00")
                    tkey, _, text = rest.partition(b"\x00")
                    if comp_flag:
                        try:
                            text, over = _decompress_deflate(text)
                        except zlib.error as exc:
                            result["warnings"].append("iTXt '%s' could not be decompressed: %s" % (keyword, exc))
                            continue
                        if over:
                            # Never expose truncated decompressed data as if complete.
                            result["warnings"].append(
                                "iTXt '%s' decompressed beyond the byte limit; chunk skipped" % keyword
                            )
                            continue
                    entry["lang"] = lang.decode("utf-8", "replace")
                    # PNG spec: the translated keyword is UTF-8 (latin-1 fallback).
                    try:
                        entry["tkey"] = tkey.decode("utf-8")
                    except UnicodeDecodeError:
                        entry["tkey"] = tkey.decode("latin-1", "replace")
                    entry["value"] = text
                result["text_chunks"].append(entry)
                if keyword in WORKFLOW_PAYLOAD_KEYWORDS:
                    # The same bytes flow to the Prompt side channel; the
                    # text section above is unchanged (duplicate keywords
                    # already follow the documented last-wins policy there).
                    result["prompt_payloads"][keyword] = (
                        entry["value"].decode("utf-8", "replace")
                    )
        else:
            # Non-metadata chunk (IHDR/IDAT/IEND/...): skip silently without
            # reading its payload.
            fp.seek(length + 4, 1)
    return result


# ---------------------------------------------------------------------------
# Image extraction
# ---------------------------------------------------------------------------

def _validate_image_path(source):
    path = os.fspath(source) if hasattr(source, "__fspath__") else source
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, str):
        raise MetadataExtractionError("image source must be a file path")
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise MetadataExtractionError(
            "unsupported image format: %s" % (ext or "(no extension)")
        )
    if not os.path.isfile(path):
        raise MetadataExtractionError("image file does not exist: %s" % path)
    return path


def _extract_image_core(source):
    """Shared body of extract_image()/extract_image_bundle().

    Returns (rendered_string, scan_result); the scan result's prompt channels
    feed the Prompt output without altering the metadata string.
    """
    path = _validate_image_path(source)
    try:
        im = Image.open(path)
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as exc:
        raise MetadataExtractionError("cannot open image file: %s" % exc) from exc
    try:
        return _extract_image_sections(im, path)
    except MetadataExtractionError:
        raise
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as exc:
        # Truncated/damaged files can fail lazily (e.g. during text-chunk
        # processing); that is an inspection failure, not a "no metadata" result.
        raise MetadataExtractionError("cannot inspect image file: %s" % exc) from exc
    finally:
        im.close()


def extract_image(source):
    """Extract embedded metadata from an image file.

    Returns the sentinel string or a JSON object string. Raises
    MetadataExtractionError when the file cannot be inspected.
    """
    rendered, _ = _extract_image_core(source)
    return rendered


def extract_image_bundle(source):
    """extract_image() plus the Prompt side channel, in ONE pass.

    Returns (metadata_string, info) where metadata_string is byte-identical
    to extract_image()'s result and info = {"payloads": {keyword: str} for
    the embedded ComfyUI prompt/workflow chunks, "notes": [dict]}.
    """
    rendered, scan = _extract_image_core(source)
    return rendered, {
        "payloads": dict(scan["prompt_payloads"]),
        "notes": list(scan["prompt_payload_notes"]),
    }


def _extract_image_sections(im, path):
    fmt = (im.format or "").upper()
    sections = {}
    warnings = []
    # Always a full scan dict; only meaningful for PNG.
    scan = _scan_empty_result()

    if fmt == "PNG":
        scan = _open_and_scan(path)
        for reason in scan["warnings"]:
            _warn(warnings, "png", reason)

    # ---- text section ----
    text = {}
    if fmt == "PNG":
        # Consumed from the scanner only: after IDAT, Pillow populates
        # im.info/im.text lazily (im.text even forces a pixel load()).
        for chunk in scan["text_chunks"]:
            keyword = chunk["keyword"]
            kind = chunk["kind"]
            value = chunk["value"]  # raw bytes (inflated for zTXt/iTXt)
            if keyword == "XML:com.adobe.xmp":
                continue  # exposed via the xmp section instead
            if keyword in text:
                # Deterministic last-wins policy: never silently discard the
                # earlier value, warn about the replacement.
                _warn(
                    warnings,
                    "text",
                    "duplicate text keyword %r: the last value wins" % keyword,
                )
            if kind == "tEXt" and keyword == "exif":
                # tEXt keyword 'exif': arbitrary bytes, never parsed as EXIF.
                text[keyword] = _b64_envelope(value)
            elif kind == "iTXt":
                entry = {"value": _decode_text(value, warnings, "text")}
                if chunk["lang"]:
                    entry["_lang"] = chunk["lang"]
                if chunk["tkey"]:
                    entry["_translated_keyword"] = chunk["tkey"]
                text[keyword] = entry
            elif kind == "zTXt":
                try:
                    s = value.decode("utf-8")
                except UnicodeDecodeError:
                    text[keyword] = _decode_text(value, warnings, "text")
                else:
                    # Pass the original (inflated) bytes so a control-char
                    # value is base64-encoded byte-for-byte, never via a
                    # lossy latin-1 re-encoding.
                    text[keyword] = _text_from_str(s, warnings, "text", raw=value)
            else:  # plain tEXt: PNG spec allows latin-1, prefer utf-8
                try:
                    s = value.decode("utf-8")
                except UnicodeDecodeError:
                    s = value.decode("latin-1")
                if _has_control_chars(s):
                    text[keyword] = _b64_envelope(value)
                else:
                    text[keyword] = _json_wrap_if_parsed(s)
    elif fmt in ("JPEG", "GIF"):
        comment = im.info.get("comment")
        if comment:
            text["comment"] = _decode_text(comment, warnings, "text")
    if text:
        sections["text"] = text

    # ---- exif section ----
    root = None
    if fmt == "PNG":
        if scan is not None and scan["exif_payload"] is not None:
            root = Image.Exif()
            try:
                root.load(scan["exif_payload"])
            except _FATAL_EXCEPTIONS:
                raise
            except Exception as exc:
                _warn(warnings, "exif", f"eXIf chunk could not be parsed: {exc}")
                root = None
            if root is not None and any(
                chunk["keyword"] == "exif" for chunk in scan["text_chunks"]
            ):
                _warn(
                    warnings,
                    "exif",
                    "both an eXIf chunk and text chunk(s) with keyword 'exif' are present",
                )
    elif fmt in ("JPEG", "WEBP"):
        exif_bytes = im.info.get("exif")
        if exif_bytes:
            root = Image.Exif()
            try:
                root.load(exif_bytes)
            except _FATAL_EXCEPTIONS:
                raise
            except Exception as exc:
                _warn(warnings, "exif", "EXIF payload could not be parsed: %s" % exc)
                root = None
    elif fmt == "TIFF":
        try:
            root = im.getexif()
        except _FATAL_EXCEPTIONS:
            raise
        except Exception as exc:
            _warn(warnings, "exif", "EXIF could not be read: %s" % exc)
            root = None
    if root is not None:
        skip = frozenset({700, 34675}) if fmt == "TIFF" else frozenset()
        exif_section = _build_exif_section(root, warnings, skip_tags=skip)
        if exif_section:
            sections["exif"] = exif_section

    # ---- xmp section ----
    if fmt == "PNG":
        xmp_chunks = [
            c for c in scan["text_chunks"] if c["keyword"] == "XML:com.adobe.xmp"
        ]
        if len(xmp_chunks) > 1:
            _warn(warnings, "xmp", "duplicate xmp chunks: the first value is used")
        if xmp_chunks:
            sections["xmp"] = _decode_text(xmp_chunks[0]["value"], warnings, "xmp")
    else:
        xmp_raw = im.info.get("xmp")
        if xmp_raw:
            sections["xmp"] = _decode_text(xmp_raw, warnings, "xmp")

    # ---- icc section ----
    if fmt == "PNG":
        if scan["icc_profile"] is not None:
            sections["icc"] = _b64_envelope(scan["icc_profile"])
    else:
        icc_raw = im.info.get("icc_profile")
        if icc_raw:
            sections["icc"] = _b64_envelope(icc_raw)

    return _render(sections, warnings), scan


def _open_and_scan(path):
    with open(path, "rb") as fp:
        return _scan_png_chunks(fp)


# ---------------------------------------------------------------------------
# Video extraction
# ---------------------------------------------------------------------------

def _import_av():
    import av  # PyAV: a core ComfyUI video dependency, not a new one
    return av


def _extract_video_core(source):
    """Shared body of extract_video()/extract_video_bundle().

    Returns (metadata_string, info) with the Prompt side channel collected
    from the container's prompt/workflow metadata tags.
    """
    try:
        av = _import_av()
    except ImportError as exc:
        raise MetadataExtractionError("PyAV (av) is not available") from exc

    if isinstance(source, (str, bytes, os.PathLike)):
        target = os.fspath(source)
    elif hasattr(source, "read"):
        try:
            source.seek(0)
        except _FATAL_EXCEPTIONS:
            raise
        except Exception:
            pass  # non-seekable stream: let av.open decide
        target = source
    else:
        raise MetadataExtractionError("video source must be a path or a binary stream")

    try:
        container = av.open(target)
    except _FATAL_EXCEPTIONS:
        raise
    except Exception as exc:
        raise MetadataExtractionError("cannot open video source: %s" % exc) from exc

    warnings = []
    video = {}
    payloads = {}
    prompt_notes = []
    try:
        try:
            container_meta = dict(container.metadata or {})
        except _FATAL_EXCEPTIONS:
            raise
        except Exception as exc:
            _warn(warnings, "video", "container metadata could not be read: %s" % exc)
            container_meta = {}
        if container_meta:
            video["container"] = container_meta

        # Prompt side channel: the same container tags SaveVideo writes
        # (already visible under video.container); collection never changes
        # the metadata sections.
        for keyword in ("prompt", "workflow"):
            value = container_meta.get(keyword)
            if value is None:
                continue
            text = str(value)
            size = len(text.encode("utf-8", "replace"))
            if size > MAX_WORKFLOW_BYTES:
                prompt_notes.append({
                    "keyword": keyword,
                    "note": "%s payload of %d bytes exceeds the %d-byte "
                            "workflow limit and was skipped"
                            % (keyword, size, MAX_WORKFLOW_BYTES),
                })
            else:
                payloads[keyword] = text

        streams_out = []
        try:
            stream_list = list(container.streams)
        except _FATAL_EXCEPTIONS:
            raise
        except Exception as exc:
            _warn(warnings, "video", "stream enumeration failed: %s" % exc)
            stream_list = []
        for i, stream in enumerate(stream_list):
            index = getattr(stream, "index", i)
            try:
                meta = dict(stream.metadata or {})
            except _FATAL_EXCEPTIONS:
                raise
            except Exception as exc:
                _warn(
                    warnings,
                    "video.stream:%s" % index,
                    "stream metadata could not be read: %s" % exc,
                )
                continue
            if not meta:
                continue
            streams_out.append(
                {
                    "index": index,
                    "type": str(getattr(stream, "type", "")),
                    "metadata": {str(k): str(v) for k, v in meta.items()},
                }
            )
        if streams_out:
            video["streams"] = streams_out
    finally:
        try:
            container.close()
        except _FATAL_EXCEPTIONS:
            raise
        except Exception:
            pass

    return (
        _render({"video": video} if video else {}, warnings),
        {"payloads": payloads, "notes": prompt_notes},
    )


def extract_video(source):
    """Extract container and stream metadata from a video source.

    ``source`` may be a filesystem path (str/bytes/PathLike) or a seekable
    binary stream (e.g. io.BytesIO). Streams are rewound to position 0 before
    opening; the stream position is intentionally not restored afterwards.
    Frames are never decoded.

    Approved scope: all PyAV container metadata and per-stream metadata are
    reported, including structural descriptors such as ``major_brand``,
    ``minor_version``, ``compatible_brands`` and stream ``handler_name``. These
    are genuine embedded container/stream fields written by the muxer (not
    pixel-derived guesses), so no video metadata denylist is applied.
    """
    rendered, _ = _extract_video_core(source)
    return rendered


def extract_video_bundle(source):
    """extract_video() plus the Prompt side channel, in ONE pass.

    Returns (metadata_string, info) exactly as extract_image_bundle(): the
    metadata string is byte-identical to extract_video()'s result.
    """
    return _extract_video_core(source)
