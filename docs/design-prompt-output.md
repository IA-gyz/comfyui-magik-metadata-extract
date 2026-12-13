# Design — v1.2.0 "Prompt" output (ComfyUI conditioning extraction)

Status: **APPROVED (Rev 2)** — all §12 questions answered by the user; the
approved decisions (dual output format switchable by the "Prompt Format"
combo input) are folded into §3/§6 below.
Target pack: `comfyui-magik-metadata-extract` (v1.1.0 → v1.2.0).
Target ComfyUI: 0.47.1 core (facts below verified against the dev core source).

---

## 1. Purpose

Add a second STRING output, **labeled "Prompt"**, that returns the positive and
negative conditioning (text prompts) recorded in the file's **embedded ComfyUI
workflow/prompt payload**. It applies only to images/videos that carry such a
payload; everything else yields an explicit sentinel.

The node's existing "Metadata" output is unchanged (preserve-existing-behavior
rule). The new output is derived from the same single extraction pass — the
node never re-reads the file twice.

## 2. Verified grounding (0.47.1 dev core)

| Fact | Source |
|---|---|
| SaveImage embeds PNG tEXt `prompt` = `json.dumps(PROMPT)` (API-format graph) and, per `extra_pnginfo` key, tEXt `workflow` = `json.dumps(workflow)` | `nodes.py` L1710–1716 |
| Core SaveVideo writes `prompt` + `workflow` as **container metadata tags** (`Video.save_to(metadata=...)`) | `comfy_extras/nodes_video.py` L188–202 |
| isobmff (mp4/mov) keeps custom tags via movflags `use_metadata_tags`; remux path overlays caller tags over source tags | `comfy_api/latest/_input_impl/video_types.py` L96–97, L274–281 |
| SaveWEBM same pattern | `comfy_extras/nodes_video.py` L41–48 |
| `extract_video` already reads `container.metadata` into the `video` section (so tags are visible today) | pack `extractor.py` L725–732 |
| API-format payload anchors: `KSampler`/`KSamplerAdvanced` have `positive`/`negative` CONDITIONING inputs | `nodes.py` L1617–1618, L461–470, L944–957 |
| Conditioning graph nodes in core: `CLIPTextEncode` (input `text`), `ConditioningCombine`, `ConditioningAverage`, `ConditioningConcat`, `ConditioningZeroOut`, `ConditioningSetArea/Timestep/Mask...` | `nodes.py` L58+, L82–274, mappings L2102+ |
| V3 multi-output: `io.NodeOutput(*args)` + ordered `outputs=[...]` | `comfy_api/latest/_io.py` L2510–2520 |
| Pack PNG scanner **skips any metadata chunk > MAX_INLINE_BYTES (1 MiB) before its keyword is known** | pack `extractor.py` L366–378 |

Consequence: large `workflow` chunks (common in big UI graphs, often > 1 MiB)
are invisible to the current scanner, so payload collection needs a
keyword-aware oversized path (see §4).

## 3. Node interface change

```
inputs  += [
    io.Combo.Input("prompt_format", display_name="Prompt Format",
                   options=["json", "plain text"], default="json"),
]
outputs = [
    io.String.Output("metadata", display_name="Metadata"),   # index 0 — unchanged
    io.String.Output("prompt",   display_name="Prompt"),     # index 1 — new
]
```

- `prompt_format` (widget name `prompt_format`, label "Prompt Format") selects
  the Prompt output rendering only; Metadata is unaffected. A combo value
  outside the options raises (defensive; the executor cannot produce one).

- `execute` returns `io.NodeOutput(metadata_str, prompt_str)`.
- Inputs, routing, precedence (file wins over VIDEO socket), `fingerprint_inputs`
  and caching are unchanged.
- `description`/`search_aliases` extended ("prompt", "positive", "negative",
  "conditioning").
- No frontend change: `js/magik_metadata_extract.js` references no output
  sockets (verified by grep); the new socket appears automatically.

## 4. Payload collection (one pass per source)

New combined entry points in `extractor.py` (old `extract_image`/`extract_video`
stay as thin wrappers so Tier-1 contracts don't move):

- `extract_image_bundle(path) -> (metadata_str, prompt_payloads)`
- `extract_video_bundle(source) -> (metadata_str, prompt_payloads)`

`prompt_payloads` is a `{keyword: json_string}` dict with the allowed
workflow payload keys `{"prompt", "workflow"}`.

### 4.1 PNG (`_scan_png_chunks` extension)

Add an optional keyword-aware cap for oversized metadata text chunks:

- When a text chunk (tEXt/zTXt/iTXt) has `length > MAX_INLINE_BYTES`, peek the
  keyword first (≤ 80 bytes; PNG keywords are ≤ 79 chars).
- If keyword ∈ {"prompt","workflow"} and `length ≤ MAX_WORKFLOW_BYTES`
  (proposed **16 MiB**): read the payload (decompress for zTXt/iTXt under the
  same inflated-size guard) into `prompt_payloads`.
- **Metadata-section semantics stay exactly as today**: oversized chunks are
  still reported in `warnings` and NOT added to the `text` section. The
  Metadata output never grows to multi-MB (protects history/UI).
- New warnings only for the new failure mode: payload beyond 16 MiB or
  unde-compressible → `prompt payload too large/skipped`.
- Global caps unchanged otherwise; `prompt`+`workflow` payloads are exempt from
  `MAX_SCANNED_METADATA_BYTES` only in the dedicated oversized path.

### 4.2 Video

Read `container.metadata` keys `prompt`/`workflow` directly (already read today).
Same size guard applies to the extracted payload only; `video.container`
section behavior unchanged.

## 5. Conditioning resolution (new pure module `workflow_prompts.py`)

`resolve_prompts(payloads: dict[str, str]) -> str` — stdlib only (json), no
ComfyUI imports; fully unit-testable.

1. **Payload preference**: API-format `prompt` first (it is exactly the graph
   the server executed). If absent, fall back to UI-format `workflow`
   (`nodes[]`/`links[]`, `widgets_values[0]` for text nodes). Both recorded in
   output as `"source": "prompt" | "workflow"`.
2. **Anchors**: any node with an input named `positive` (and/or `negative`)
   whose value is a graph link. Core anchors: KSampler, KSamplerAdvanced; the
   rule stays type-agnostic so third-party samplers work.
   Deterministic anchor order: node-id as int (fallback: lexicographic).
3. **Backward walk** from each anchor's `positive`/`negative` link:
   - `CLIPTextEncode` → append `inputs["text"]` (may itself be a link to a
     string-producing node → follow it).
   - `ConditioningCombine/Concat` → walk `conditioning` then `conditioning2`
     / `conditioning_to`+`conditioning_from` (order preserved).
   - `ConditioningAverage` → walk both branches.
   - `ConditioningZeroOut` → record note `{"node": id, "note": "zeroed"}`
     (negative often means exactly this: an empty negative).
   - `ConditioningSetArea/Timestep/Mask/Strength/MultiBox...` → follow the
     `conditioning` input.
   - Unknown node type: if it has a `conditioning`-named link input, follow it;
     else record `{"node": id, "class_type": ..., "resolved": false}` in `notes`.
   - Visited set per branch (cycle guard), depth cap 32, ≤ 20 000 nodes visited
     per payload (truncation recorded in `notes`, never silent).
4. No anchors and no text found → still a structured result (see §6) with
   `"samplers": []`; only a **missing payload** yields the sentinel.

## 6. Output contract ("Prompt" STRING)

- Sentinel when neither `prompt` nor `workflow` payload is embedded:
  **`No ComfyUI Workflow`** (proposed constant `NO_PROMPT`).
- Otherwise deterministic JSON (`indent=2`, `ensure_ascii=False`,
  `allow_nan=False` — same rendering policy as Metadata):

```json
{
  "source": "prompt",
  "samplers": [
    {
      "node": "7",
      "class_type": "KSampler",
      "positive": ["a photo of a cat"],
      "negative": ["blurry", "low quality"]
    }
  ],
  "notes": [{"node": "8", "type": "ConditioningZeroOut", "note": "zeroed"}]
}
```

- Empty `negative` list is meaningful (nothing conditioned against, or zeroed).
- **Both formats are delivered, switched by the "Prompt Format" combo**
  (decision §12-1). The JSON above is `prompt_format="json"`.
- `prompt_format="plain text"` renders the same resolved result for direct
  reading/wiring into text widgets:

```
SAMPLER 7 (KSampler)
POSITIVE:
  a photo of a cat
NEGATIVE:
  blurry
  low quality

NOTES:
- node 8 (ConditioningZeroOut): zeroed
```

  Per-sampler block header `SAMPLER <node> (<class_type>)`, `POSITIVE:` /
  `NEGATIVE:` labels, two-space-indented texts, samplers separated by a blank
  line, single global `NOTES:` section of `- ` bullets (only when notes exist).
  Payload present but nothing resolved → `""`; payload absent → the sentinel
  in **both** formats.

## 7. Errors, caching, performance

- Unparseable payload JSON: the Metadata output is unaffected (payload remains
  visible under `text` as today); Prompt gets
  `{"source": ..., "samplers": [], "notes": [{"note": "payload not JSON"}]}`.
  Never raises — Prompt failure must not break the Metadata output.
- `fingerprint_inputs` unchanged (file mtime): both outputs cached together;
  a replaced file re-runs both.
- Cost: one extra `json.loads` of ≤ 16 MiB + O(graph) walk — one-shot, bounded,
  negligible next to the file I/O already performed.

## 8. Workflow compatibility & version

- Purely **additive**: output index 0 keeps its name/type/position; saved
  v1.0/v1.1 workflows keep working (unconnected new socket is ignored).
- `pyproject` `[tool.comfy]` + version: **1.1.0 → 1.2.0**.
- README: Outputs table + version-history entry ("Prompt output added;
  Tier-3 browser gates still not run").
- Known note: videos transformed in-graph (trim/re-encode) may lose container
  tags (`write_output_metadata` copies source tags only on some paths); the
  Prompt output reports what the file actually carries, it does not reconstruct
  lost payloads.

## 9. Packaging / re-gating impact (for the later implementation)

- New pack files (`docs/`, `workflow_prompts.py` if kept separate) and modified
  `extractor.py`, `magik_metadata_extract.py`, `README.md`, `pyproject.toml`,
  tests → **all H-pins change**; `run_tier3.sh` must be re-pinned before the
  next gate run.
- S3-C schema assertion must expect **2 outputs** (`Metadata`, `Prompt`).
- ZIP rebuild required at delivery (docs/ + new sources).

## 10. Test plan

**Tier-1 (`tests/test_workflow_prompts.py` + `tests/test_prompt_collection.py`
new):**
single KSampler graph; KSamplerAdvanced; Combine/Concat/Average multi-prompt
chains; ZeroOut negative; CLIPTextEncode text fed by a String node (link);
unknown conditioning node → `notes` entry; cycle guard; depth/visited caps;
API-payload preferred over UI-workflow; UI-workflow-only fallback; malformed
JSON → notes, no exception; `samplers: []` case.

**Tier-1 extractor (`test_prompt_collection.py` new; `test_extractor.py`
unchanged):** PNG with tEXt `prompt`/
`workflow` small; oversized `workflow` chunk (2 MiB) → Metadata output byte-
identical to today + payload available to Prompt path; oversized non-workflow
chunk → still skipped; > MAX_WORKFLOW_BYTES → note; zTXt `workflow` supported.

**Tier-2 (`test_node.py`):** schema outputs = ["Metadata","Prompt"] with
index 0 unchanged; execute returns 2-tuple (mocked extractors); sentinel
propagates.

**Tier-3 (S3-D/S3-E extensions, new fixtures):**
- `wf_prompt.png`: real SaveImage-style tEXt `prompt` (tiny API graph with
  CLIPTextEncode texts) → Prompt output contains both texts.
- `wf_large.png`: >1 MiB `workflow` chunk + `prompt` → Prompt resolves,
  Metadata unchanged (T-new).
- `wf_prompt.mp4`: mp4 written with PyAV `container.metadata["prompt"]` →
  via `source_file` **and** via VIDEO socket → Prompt output has the texts.
- No-payload fixtures (`png_text.png`, `mp4_meta.mp4`): Prompt ==
  `No ComfyUI Workflow` while Metadata output keeps current expectations.
- Precedence case: file with payload + VIDEO socket → file's payload wins
  (extends T12 pattern).

## 11. Out of scope (declared)

- A1111-style `parameters` chunk (not a ComfyUI payload).
- Reconstructing conditioning from partial/edited UI workflows that were never
  executed (API `prompt` chunk is the executed ground truth).
- Conditioning graphs from third-party custom conditioning nodes beyond the
  transparent passthrough rule.
- Frontend presentation of the Prompt socket (no JS work planned).

## 12. Decisions (approved 2026-12-13)

1. Output format: **both**, switchable with the "Prompt Format" combo input
   (`prompt_format`: `"json"` | `"plain text"`, default `"json"`). Spec in §3/§6.
2. Sentinel wording `No ComfyUI Workflow`: **accepted**.
3. `MAX_WORKFLOW_BYTES = 16 MiB`: **accepted**.
4. UI-`workflow`-graph fallback: **included** in v1.2.0.
5. Module split: **split** — resolution lives in the new `workflow_prompts.py`
   (stdlib-only); `extractor.py` only grows payload collection + bundle entry
   points.
