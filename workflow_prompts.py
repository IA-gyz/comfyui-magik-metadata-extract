"""Embedded ComfyUI prompt/workflow payload resolution for the Prompt output.

Stdlib-only (``json``): no ComfyUI imports and no file I/O. ``analyze()``
turns the payload strings collected by the extractor bundle entry points
into a deterministic, structured result (``source``/``samplers``/``notes``);
``render()`` serializes that result as JSON or plain text. Malformed or
unexpected payloads always degrade to structured ``notes`` -- this module
never raises on content it cannot resolve (the Metadata output must stay
independent of Prompt resolution).

Payload shapes are grounded in ComfyUI 0.47.1 core (SaveImage/SaveVideo
embed both): the API-format ``prompt`` graph (the executed ground truth,
preferred) and the UI-format ``workflow`` graph (``nodes[]``/``links[]``),
used only as a fallback when no ``prompt`` payload is present.
"""

from __future__ import annotations

import json

# Output sentinel when the file carries no ComfyUI prompt/workflow payload.
NO_PROMPT = "No ComfyUI Workflow"

# Accepted values of the node's "prompt format" input.
PROMPT_FORMATS = ("json", "plain text")

# Conditioning-walk safety limits (per payload).
MAX_WALK_DEPTH = 32
MAX_WALK_VISITED = 20000

# Any node with a link under one of these input names is treated as a
# sampler anchor (type-agnostic so third-party samplers work).
ANCHOR_KEYS = ("positive", "negative")

# Core conditioning-graph classes and their conditioning input names
# (branch order preserved in listed order).
_FORWARD_INPUTS = {
    "ConditioningCombine": ("conditioning", "conditioning2"),
    "ConditioningConcat": ("conditioning_to", "conditioning_from"),
    "ConditioningAverage": ("conditioning_to", "conditioning_from"),
}
# Transparent-passthrough keys tried on unknown classes.
_GENERIC_FORWARD_KEYS = ("conditioning", "conditioning_to", "conditioning2",
                         "conditioning_from")

# UI-format widgets_values are positional; for these classes the string
# widgets are mapped by name so the fallback walk can read literal prompts.
_UI_TEXT_WIDGETS = {
    "CLIPTextEncode": ("text",),
    "String": ("value",),
    "PrimitiveString": ("value",),
    "PrimitiveStringMultiline": ("value",),
}

# CLIPTextEncodeSDXL (ComfyUI 0.49.1 comfy_extras/nodes_clip_sdxl.py; the
# widget layout predates that) has schema order width, height, crop_w,
# crop_h, target_width, target_height, text_g, text_l -- "clip" is a link
# input and never appears in widgets_values. The text widgets are the
# trailing string entries, so they are picked out positionally among the
# strings; a name/position zip would pair names against the six leading
# integers and silently resolve nothing (the pre-1.2.1 defect).
_SDXL_TEXT_WIDGETS = ("text_g", "text_l")
# Literal input names checked (in order) when a CLIPTextEncode ``text``
# input is a link to a string-producing node (one hop, no recursion).
_STRING_SOURCE_KEYS = ("value", "string", "text")


class _Node:
    __slots__ = ("id", "class_type", "links", "literals")

    def __init__(self, nid, class_type, links, literals):
        self.id = nid
        self.class_type = class_type
        self.links = links        # input name -> (source node id, slot)
        self.literals = literals  # input/widget name -> literal value


def _is_link(value):
    # API-format link serialization: [source_node_id, output_index].
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], (str, int))
        and isinstance(value[1], int)
    )


def _graph_from_api(payload):
    graph = {}
    for nid, spec in payload.items():
        if not isinstance(spec, dict):
            continue
        links, literals = {}, {}
        inputs = spec.get("inputs")
        if isinstance(inputs, dict):
            for name, value in inputs.items():
                if _is_link(value):
                    links[str(name)] = (str(value[0]), int(value[1]))
                else:
                    literals[str(name)] = value
        graph[str(nid)] = _Node(str(nid), spec.get("class_type"), links,
                                literals)
    return graph


def _graph_from_ui(payload):
    links_map = {}
    for link in payload.get("links") or []:
        # UI link serialization: [link_id, src_node, src_slot, dst_node,
        # dst_slot, type].
        if isinstance(link, (list, tuple)) and len(link) >= 5:
            links_map[link[0]] = (str(link[1]), int(link[2]))
    graph = {}
    for spec in payload.get("nodes") or []:
        if not isinstance(spec, dict):
            continue
        nid = str(spec.get("id"))
        cls = spec.get("type")
        links = {}
        for entry in spec.get("inputs") or []:
            if not isinstance(entry, dict):
                continue
            link_id, name = entry.get("link"), entry.get("name")
            if link_id is not None and name is not None and link_id in links_map:
                links[str(name)] = links_map[link_id]
        literals = {}
        widgets = spec.get("widgets_values")
        if isinstance(widgets, list):
            if cls == "CLIPTextEncodeSDXL":
                strings = [v for v in widgets if isinstance(v, str)]
                if len(strings) >= 2:
                    literals[_SDXL_TEXT_WIDGETS[0]] = strings[-2]
                    literals[_SDXL_TEXT_WIDGETS[1]] = strings[-1]
            else:
                names = _UI_TEXT_WIDGETS.get(cls)
                if names:
                    for name, value in zip(names, widgets):
                        if isinstance(value, str):
                            literals[name] = value
        graph[nid] = _Node(nid, cls, links, literals)
    return graph


def _node_sort_key(nid):
    # Deterministic anchor order: node id as int, lexicographic fallback.
    try:
        return (0, int(nid), "")
    except (TypeError, ValueError):
        return (1, 0, str(nid))


class _WalkState:
    """Shared note sink + per-payload visited budget for the walk."""

    def __init__(self, notes):
        self.notes = notes
        self.visited_total = 0
        self.truncated_noted = False

    def branch(self, graph, start_id, out_texts):
        # Visited set per branch (cycle guard); budget per payload.
        self._go(graph, start_id, out_texts, set(), 1)

    def _go(self, graph, nid, out_texts, visited, depth):
        if self.visited_total >= MAX_WALK_VISITED:
            if not self.truncated_noted:
                self.notes.append({
                    "node": nid,
                    "note": "conditioning walk truncated after %d nodes"
                            % MAX_WALK_VISITED,
                })
                self.truncated_noted = True
            return
        self.visited_total += 1
        if depth > MAX_WALK_DEPTH:
            self.notes.append({
                "node": nid,
                "note": "conditioning chain truncated at depth %d"
                        % MAX_WALK_DEPTH,
            })
            return
        if nid in visited:
            self.notes.append({
                "node": nid,
                "type": "cycle-guard",
                "note": "already visited in this branch; stopped",
            })
            return
        visited.add(nid)
        node = graph.get(nid)
        if node is None:
            self.notes.append({"node": nid, "note": "link to unknown node"})
            return
        cls = node.class_type or ""
        if cls == "CLIPTextEncode":
            self._clip_text(graph, node, out_texts)
            return
        if cls == "CLIPTextEncodeSDXL":
            resolved = False
            for name in _SDXL_TEXT_WIDGETS:
                value = node.literals.get(name)
                if isinstance(value, str):
                    out_texts.append(value)
                    resolved = True
            if not resolved:
                # A known class with no readable text must not resolve to
                # silence (notes philosophy, design doc section 5.3; cf. the
                # zeroed note below).
                self.notes.append({"node": nid, "type": cls,
                                   "note": "no SDXL text widgets resolved"})
            return
        if cls == "ConditioningZeroOut":
            # Contributes no text; recording it keeps an empty negative list
            # interpretable (the graph asked for exactly that).
            self.notes.append({"node": nid, "type": cls, "note": "zeroed"})
            return
        keys = _FORWARD_INPUTS.get(cls)
        if keys is None:
            keys = tuple(k for k in _GENERIC_FORWARD_KEYS if k in node.links)
        if keys:
            for name in keys:
                if name in node.links:
                    self._go(graph, node.links[name][0], out_texts, visited,
                             depth + 1)
            return
        self.notes.append({"node": nid, "class_type": cls, "resolved": False})

    def _clip_text(self, graph, node, out_texts):
        if "text" in node.links:
            src = node.links["text"][0]
            text = self._string_literal(graph, src)
            if text is not None:
                out_texts.append(text)
            else:
                self.notes.append({
                    "node": node.id,
                    "class_type": "CLIPTextEncode",
                    "note": "text link target has no literal string value",
                })
            return
        value = node.literals.get("text")
        if isinstance(value, str):
            out_texts.append(value)
        elif value is None:
            self.notes.append({
                "node": node.id,
                "class_type": "CLIPTextEncode",
                "note": "no text value recorded",
            })
        else:
            self.notes.append({
                "node": node.id,
                "class_type": "CLIPTextEncode",
                "note": "text value is not a string",
            })

    def _string_literal(self, graph, nid):
        node = graph.get(nid)
        if node is None:
            return None
        for key in _STRING_SOURCE_KEYS:
            value = node.literals.get(key)
            if isinstance(value, str):
                return value
        return None


def analyze(payloads, collection_notes=()):
    """Resolve ``{keyword: payload string}`` into a structured result.

    Returns ``None`` when no prompt/workflow payload is present (the node
    then emits the NO_PROMPT sentinel). ``collection_notes`` are extractor-side
    notes (payloads skipped/truncated) merged into the result's notes.

    Result shape (JSON-safe, deterministic):
    ``{"source": "prompt"|"workflow", "samplers": [{node, class_type,
    positive, negative}], "notes": [...]}``.
    """
    if not payloads:
        return None
    if "prompt" in payloads:
        source, raw = "prompt", payloads["prompt"]
    elif "workflow" in payloads:
        source, raw = "workflow", payloads["workflow"]
    else:
        return None

    notes = [dict(note) for note in collection_notes]
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        notes.append({"payload": source, "note": "payload is not valid JSON"})
        return {"source": source, "samplers": [], "notes": notes}
    if not isinstance(parsed, dict):
        notes.append({"payload": source, "note": "payload is not a JSON object"})
        return {"source": source, "samplers": [], "notes": notes}

    if source == "prompt":
        graph = _graph_from_api(parsed)
    else:
        if not isinstance(parsed.get("nodes"), list):
            notes.append({
                "payload": source,
                "note": "workflow payload has no nodes list",
            })
            return {"source": source, "samplers": [], "notes": notes}
        graph = _graph_from_ui(parsed)

    samplers = []
    walk = _WalkState(notes)
    for nid in sorted(graph, key=_node_sort_key):
        node = graph[nid]
        if not any(key in node.links for key in ANCHOR_KEYS):
            continue
        entry = {
            "node": nid,
            "class_type": node.class_type,
            "positive": [],
            "negative": [],
        }
        for key in ANCHOR_KEYS:
            if key in node.links:
                walk.branch(graph, node.links[key][0], entry[key])
        samplers.append(entry)
    return {"source": source, "samplers": samplers, "notes": notes}


def render(result, prompt_format="json"):
    """Serialize an analyze() result in the requested format."""
    if prompt_format == "json":
        return json.dumps(result, ensure_ascii=False, indent=2,
                          allow_nan=False)
    if prompt_format == "plain text":
        return _render_plain(result)
    raise ValueError(
        "prompt format %r is not supported (expected 'json' or 'plain text')"
        % (prompt_format,)
    )


def _render_plain(result):
    blocks = []
    for sampler in result.get("samplers") or []:
        lines = [
            "SAMPLER %s (%s)" % (sampler.get("node", "?"),
                                 sampler.get("class_type") or "?")
        ]
        for label in ("positive", "negative"):
            lines.append("%s:" % label.upper())
            for text in sampler.get(label) or []:
                lines.append("  %s" % text)
        blocks.append("\n".join(lines))
    notes = result.get("notes") or []
    if notes:
        blocks.append(
            "\n".join(["NOTES:"] + ["- %s" % _note_line(n) for n in notes])
        )
    return "\n\n".join(blocks)


def _note_line(note):
    if not isinstance(note, dict):
        return str(note)
    text = note.get("note")
    node = note.get("node")
    cls = note.get("class_type") or note.get("type")
    if node is None:
        return text if text else json.dumps(note, ensure_ascii=False)
    if cls and text:
        return "node %s (%s): %s" % (node, cls, text)
    if text:
        return "node %s: %s" % (node, text)
    if cls:
        return "node %s (%s): could not resolve conditioning" % (node, cls)
    return json.dumps(note, ensure_ascii=False)
