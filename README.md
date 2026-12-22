# Magik Metadata Extract

Standalone ComfyUI node pack containing **Magik Metadata Extract** under
**Magik / IO**. It reads the metadata embedded in the *original* input file
and returns it as a single STRING. Decoded pixels are never inspected and no
metadata is ever inferred or fabricated.

No Python dependencies beyond ComfyUI core (Pillow and PyAV/`av` are core
requirements). A small custom JavaScript frontend (bundled via
`WEB_DIRECTORY = "./js"`) provides the visual file picker; it uses only
ComfyUI's built-in `/upload/image` and `/view` endpoints.

## Installation

Extract `comfyui-magik-metadata-extract` into `ComfyUI/custom_nodes/`,
restart ComfyUI, and refresh the browser. Requires a ComfyUI version with the
V3 `comfy_entrypoint` node API (verified against ComfyUI 0.47.1).

## Node

**Magik Metadata Extract** (`Magik.MetadataExtract`)

| Input | Type | Notes |
|---|---|---|
| `source_file` | STRING (hidden widget driven by the frontend picker), required, default empty | The file chosen with the **Choose image / video...** button or dropped on the node — from anywhere on your system. The chosen file is uploaded byte-for-byte into ComfyUI's input directory; the widget stores its path there (e.g. `photo.png` or `sub/photo.png`). Routed by extension: image extensions → image extractor, video extensions → video extractor. |
| `video` | VIDEO, optional | Any VIDEO source (e.g. from **Load Video** or **Video Trim**). The node asks the video object for its original source (`get_stream_source()`): a file path or an in-memory stream. Used only when the File input above is empty. |
| `prompt_format` | COMBO, required, default `json` | Rendering of the `Prompt` output only: `json` (structured per-sampler result) or `plain text` (readable POSITIVE/NEGATIVE block). Never affects `Metadata`. |

| Output | Type | Notes |
|---|---|---|
| `Metadata` | STRING | One JSON object, or exactly `No Embedded Metadata`. |
| `Prompt` | STRING | The positive/negative text conditioning embedded in the file's ComfyUI `prompt`/`workflow` payload, rendered per `prompt_format`; or exactly `No ComfyUI Workflow` when the file carries no such payload. |

**The File input takes precedence:** when a file is selected *and* a VIDEO is
connected, the file is used; the node shows an amber hint
("VIDEO linked - the File input wins; clear it to use VIDEO") and the
**Clear selection** button releases the file so the VIDEO source is used.
(1.0.0 had the opposite rule; see Version history.)

If neither source is provided the node errors with a clear message.

## Supported sources

- **Images** (the picker and the extractor share one allowlist, so advertised
  formats cannot drift from parsed formats; HEIC/HEIF are **not** supported):
  `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.tif`, `.tiff`.
- **Videos** (routed by extension from the picker; any container PyAV can open
  without decoding frames): `.mp4`, `.webm`, `.mkv`, `.mov`, `.avi`, `.m4v`,
  `.mpg`, `.mpeg`, `.wmv`, `.flv`, `.ts`, `.ogv`. Via the VIDEO input, file-backed
  sources (Load Video, Video Trim) and generated/in-memory sources (Create
  Video) are also handled; streams are rewound and read as containers — frames
  are never decoded.

Any other extension is rejected by the frontend before upload, and by the
backend if a stale workflow carries it.

## Output contract

When metadata is present the node returns **one JSON object** (2-space
indented, non-ASCII preserved) with these sections, in this order, omitting
sections that carry nothing useful:

- `text` — textual metadata (PNG tEXt/zTXt/iTXt keywords, JPEG/GIF/TIFF text
  tags, including ComfyUI `prompt`/`workflow` payloads, which are also
  exposed parsed when they are valid JSON).
- `exif` — EXIF including nested IFDs; binary values are kept losslessly
  (UTF-8 text or a base64 envelope).
- `xmp` — XMP packets.
- `icc` — the embedded ICC profile inlined as a base64 envelope
  (`{"_encoding": "base64", "value": "..."}`), subject to a 1 MiB
  decompression limit; profiles beyond the limit are skipped and reported
  in `warnings`.
- `video` — PyAV metadata: `video.container` holds the container-level
  fields (e.g. `major_brand`, `compatible_brands`), and `video.streams` is
  a list with one entry per stream containing `index`, `type`, and
  `metadata` (all embedded container/stream fields, e.g. `handler_name`;
  a failing stream never suppresses the others and is reported in
  `warnings` with a `video.stream:<index>` label).
- `warnings` — malformed or partially decoded sections, duplicates, and
  truncation notices.

Sentinel and error semantics:

- `No Embedded Metadata` — returned **only** when inspection succeeded and the
  file genuinely contains no embedded metadata.
- Metadata exists but every section is malformed → a JSON object containing
  `warnings` (not the sentinel).
- Unsupported extension, missing/deleted/unreadable file, or a file that
  cannot be opened at all → node error (never the sentinel).

The node returns the extractor's string unchanged; it never re-serializes or
edits the JSON or the sentinel.

## Prompt output contract

When the file carries an embedded ComfyUI payload (a PNG `prompt`/`workflow`
text chunk, or `prompt`/`workflow` video container tags — both written by
SaveImage/SaveVideo), the `Prompt` output returns the conditioning text used
to generate it:

- `prompt_format=json` (default): one JSON object (2-space indented,
  non-ASCII preserved): `source` (`prompt` = the executed API graph,
  preferred; `workflow` = the UI graph fallback), `samplers` (one entry per
  sampler anchor — any node with linked `positive`/`negative` inputs —
  ordered by node id, each with `node`, `class_type`, `positive` and
  `negative` text lists), and `notes` (zeroed/cyclic/unresolved/skipped
  parts; truncation is never silent).
- `prompt_format=plain text`: `SAMPLER <node> (<class_type>)` blocks with
  `POSITIVE:` / `NEGATIVE:` labels and two-space-indented prompts, plus a
  `NOTES:` section when applicable; empty string when a payload resolves to
  nothing.
- No ComfyUI payload in the file → exactly `No ComfyUI Workflow` (in either
  format). An unparseable payload yields empty `samplers` plus a note — it
  never raises.
- Payloads up to 16 MiB are collected (larger ones are skipped and recorded
  in `notes`). The `Metadata` output is unaffected either way: payload chunks
  beyond the inline limit keep appearing as skipped in `warnings`, exactly as
  in 1.1.0.

## Usage

Add **Magik Metadata Extract**, then either:

1. Click **Choose image / video...** on the node (opens the native OS file
   picker — anywhere on your system), or drag one media file onto the node
   body. The node shows a live preview of the uploaded original, the file
   name, and (once a file is set) a **Clear selection** button; the Choose
   button relabels to **Change file...**.
2. Or connect a VIDEO (Load Video → …) to the `video` input and leave the
   File input empty.

Connect the `Metadata` STRING output to any text consumer (e.g. **Magik Text
Save**, a text preview, or a save/show node). There is no built-in widget that
renders the string. The `Prompt` output can feed text widgets/preview nodes
directly (`plain text` is the readable form).

## Source picker & upload semantics

Browsers cannot hand raw filesystem paths to a server, so the picker's chosen
file is **uploaded byte-for-byte** (no re-encoding) into ComfyUI's input
directory via the core `/upload/image` endpoint (`type=input`); the backend
then extracts metadata from *that file's original bytes* — the extraction
contract is unchanged.

- The same file (name + size + modified time) is uploaded once per session;
  the server also hash-dedups identical bytes, so picking the same file twice
  does not create copies.
- Uploads are subject to ComfyUI's `--max-upload-size` limit (default
  **100 MB**); larger files fail with an error shown on the node.
- The node cannot browse server-side paths: files must be reachable by the
  browser (local disk, or a remote ComfyUI's browser upload).

## Limitations

- HEIC/HEIF and other formats outside the allowlists are rejected with a clear
  error (the file is *not* uploaded when its extension is unsupported; a stale
  workflow value with an unsupported extension fails at execution time).
- GIF XMP metadata is not currently extracted: Pillow 12.3.0 does not expose
  GIF XMP packets through the metadata interface used by this node (other GIF
  metadata, e.g. the comment extension, is handled normally).
- The in-node video preview uses the browser's own codecs via `/view`; formats
  the browser cannot decode (often `.mkv`, `.mov`, `.avi`) simply show a
  placeholder — extraction itself is unaffected (PyAV handles the container).
- Selecting a file copies it into the input directory; deleting or editing the
  *original* file on your system does not affect the node (it reads the copy).
  Editing the uploaded copy in place is picked up through a modification-time
  fingerprint; VIDEO sources rely on upstream cache invalidation and are
  never consumed for fingerprinting.
- Video metadata reflects what the muxer embedded; a freshly generated video
  (e.g. from frames) usually yields `No Embedded Metadata` unless metadata
  was written on purpose. The `Prompt` output likewise reports only what the
  file actually carries: videos re-encoded or transformed in-graph may have
  lost the `prompt`/`workflow` tags, and lost payloads are not reconstructed.
- `Prompt` resolves conditioning from the executed API `prompt` payload when
  present (UI `workflow` graph as fallback). A1111-style `parameters` text is
  not a ComfyUI payload and is not parsed. Third-party conditioning nodes are
  followed transparently when they pass a `conditioning`-named input through;
  anything that cannot be resolved is reported in `notes` rather than guessed.
- Errors surface at execution time (there is no pre-run validation hook), so
  a stale/deleted selection fails with a node error when queued.

## Tests

Two tiers, runnable without a ComfyUI install:

```
python3 tests/test_extractor.py          # Tier 1: the extraction contract
python3 tests/test_prompt_collection.py  # Tier 1: Prompt payload collection
python3 tests/test_workflow_prompts.py   # Tier 1: conditioning resolution & rendering
python3 tests/test_node.py               # Tier 2: schema, routing, registration (stubbed ComfyUI)
```

Tier 3 validation (real browser: picker upload, drag & drop, preview render,
hidden-widget visibility) for the 1.1.0 frontend has **not been run yet**.
The 1.2.0 backend gates (S3-A through S3-G) **passed on 2026-12-13** against
the isolated ComfyUI 0.47.1 environment: registration + two-output schema
(including the `prompt_format` combo), real PyAV integration, the new
embedded-workflow Prompt fixtures T18–T25 (file route, VIDEO-socket route,
JSON/plain-text rendering, both sentinels, the >1 MiB oversized-payload path,
and file-over-socket payload precedence), and the five cache scenarios.

## Version history

- **1.2.1** — fix: SDXL prompt resolution. `CLIPTextEncodeSDXL` text is now
  read from UI-format `workflow` payloads (the two trailing string widgets
  `text_g`/`text_l` per ComfyUI's node schema; the previous name/position
  mapping never matched core, so SDXL text was silently dropped), and
  API-format payloads now include `text_l` alongside `text_g` (the resolver
  looked for a nonexistent `text_t`). An SDXL node whose text widgets cannot
  be resolved now adds a `notes` entry instead of resolving silently to
  nothing. The `Metadata` output is unchanged.
- **1.2.0** — additive: new second output **`Prompt`** (plus a `prompt_format`
  combo input, default `json`) returning the positive/negative conditioning
  text embedded in the file's ComfyUI `prompt`/`workflow` payload — API graph
  first, UI graph fallback — as structured JSON or a plain-text block, or
  exactly `No ComfyUI Workflow` when the file carries no payload. Payloads up
  to 16 MiB are collected in the same single extraction pass. The `Metadata`
  output (index 0) and the extraction contract are byte-identical to 1.1.0;
  saved 1.0/1.1 workflows keep working (the new socket is simply unconnected;
  the required `prompt_format` combo is filled with its default by the
  frontend when an old workflow is loaded — a raw API prompt must include it).
  Tier-3 backend gates (S3-A…S3-G, incl. the new T18–T25 Prompt cases) passed
  on 2026-12-13; real-browser Tier-3 for the frontend is still not run.
- **1.1.0** — **breaking change** to the file input: the old `image_file`
  combo picker is replaced by a JS frontend file picker. The new required
  `source_file` STRING widget (hidden, driven by the frontend) accepts any
  image *or video* file from anywhere on the system via the native picker or
  drag & drop, uploads it byte-for-byte to the input directory, and routes it
  by extension; the `video` VIDEO input is now used only when no file is
  selected (precedence flipped: the File input wins, with an on-node hint).
  Old `image_file` values are not carried over — re-pick the file in
  workflows saved with 1.0.0. Extraction contract and output are unchanged.
- **1.0.0** — initial release: `Magik.MetadataExtract` (V3 node), image-file
  combo picker, VIDEO input via `get_stream_source()`, deterministic JSON
  contract with the `No Embedded Metadata` sentinel.

## License

MIT — see `LICENSE`.
