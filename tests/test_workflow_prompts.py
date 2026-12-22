"""Tier 1 unit tests for workflow_prompts.py (Prompt output resolution).

Run directly; stdlib only (the module under test imports only json).

    python3 tests/test_workflow_prompts.py
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import workflow_prompts as wp  # noqa: E402


# ---------------------------------------------------------------------------
# Graph builders (API + UI payload shapes of ComfyUI 0.47.1)
# ---------------------------------------------------------------------------

def api_payload(nodes):
    """nodes: {node_id: spec} -> payload string for the API-format prompt."""
    return json.dumps(nodes)


def ui_payload(nodes, links):
    return json.dumps({"nodes": nodes, "links": links})


def clip(node_id, text):
    return {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1],
                                                       "text": text}}


def sampler(node_id, positive=None, negative=None, cls="KSampler"):
    inputs = {"model": ["2", 0], "latent_image": ["5", 0]}
    if positive is not None:
        inputs["positive"] = [positive, 0]
    if negative is not None:
        inputs["negative"] = [negative, 0]
    return {"class_type": cls, "inputs": inputs}


def analyze_api(nodes, collection_notes=()):
    return wp.analyze({"prompt": api_payload(nodes)}, collection_notes)


# ---------------------------------------------------------------------------
# analyze(): API-format resolution
# ---------------------------------------------------------------------------

class TestApiResolution(unittest.TestCase):
    def test_no_payload_returns_none(self):
        self.assertIsNone(wp.analyze({}))
        self.assertIsNone(wp.analyze({"parameters": "not a comfy payload"}))

    def test_single_ksampler(self):
        result = analyze_api({
            "3": clip("3", "a photo of a cat"),
            "4": clip("4", "blurry"),
            "7": sampler("7", positive="3", negative="4"),
        })
        self.assertEqual(result["source"], "prompt")
        self.assertEqual(result["notes"], [])
        self.assertEqual(result["samplers"], [{
            "node": "7",
            "class_type": "KSampler",
            "positive": ["a photo of a cat"],
            "negative": ["blurry"],
        }])

    def test_ksampler_advanced(self):
        result = analyze_api({
            "3": clip("3", "hi"),
            "4": clip("4", "lo"),
            "9": sampler("9", positive="3", negative="4",
                         cls="KSamplerAdvanced"),
        })
        self.assertEqual(result["samplers"][0]["class_type"],
                         "KSamplerAdvanced")
        self.assertEqual(result["samplers"][0]["positive"], ["hi"])

    def test_anchor_order_is_numeric_node_id(self):
        result = analyze_api({
            "3": clip("3", "a"),
            "10": sampler("10", positive="3"),
            "2": sampler("2", positive="3"),
        })
        self.assertEqual([s["node"] for s in result["samplers"]], ["2", "10"])

    def test_combine_order_preserved(self):
        result = analyze_api({
            "3": clip("3", "A"),
            "4": clip("4", "B"),
            "5": {"class_type": "ConditioningCombine",
                  "inputs": {"conditioning": ["3", 0],
                             "conditioning2": ["4", 0]}},
            "7": sampler("7", positive="5", negative="4"),
        })
        self.assertEqual(result["samplers"][0]["positive"], ["A", "B"])
        self.assertEqual(result["samplers"][0]["negative"], ["B"])

    def test_concat_order_preserved(self):
        result = analyze_api({
            "3": clip("3", "A"),
            "4": clip("4", "B"),
            "5": {"class_type": "ConditioningConcat",
                  "inputs": {"conditioning_to": ["3", 0],
                             "conditioning_from": ["4", 0]}},
            "7": sampler("7", positive="5"),
        })
        self.assertEqual(result["samplers"][0]["positive"], ["A", "B"])

    def test_average_walks_both_branches(self):
        result = analyze_api({
            "3": clip("3", "A"),
            "4": clip("4", "B"),
            "5": {"class_type": "ConditioningAverage",
                  "inputs": {"conditioning_to": ["3", 0],
                             "conditioning_from": ["4", 0],
                             "conditioning_factor": 0.5}},
            "7": sampler("7", positive="5"),
        })
        self.assertEqual(result["samplers"][0]["positive"], ["A", "B"])

    def test_zero_out_negative(self):
        result = analyze_api({
            "3": clip("3", "A"),
            "6": {"class_type": "ConditioningZeroOut",
                  "inputs": {"conditioning": ["3", 0]}},
            "7": sampler("7", positive="3", negative="6"),
        })
        self.assertEqual(result["samplers"][0]["negative"], [])
        self.assertEqual(result["notes"],
                         [{"node": "6", "type": "ConditioningZeroOut",
                           "note": "zeroed"}])

    def test_clip_text_encode_text_via_string_node_link(self):
        result = analyze_api({
            "3": {"class_type": "CLIPTextEncode",
                  "inputs": {"clip": ["1", 1], "text": ["8", 0]}},
            "8": {"class_type": "String", "inputs": {"value": "hello"}},
            "7": sampler("7", positive="3"),
        })
        self.assertEqual(result["samplers"][0]["positive"], ["hello"])
        self.assertEqual(result["notes"], [])

    def test_clip_text_encode_unresolvable_text_link_notes(self):
        result = analyze_api({
            "3": {"class_type": "CLIPTextEncode",
                  "inputs": {"clip": ["1", 1], "text": ["8", 0]}},
            "8": {"class_type": "MysteryNode", "inputs": {"x": 1}},
            "7": sampler("7", positive="3"),
        })
        self.assertEqual(result["samplers"][0]["positive"], [])
        self.assertEqual(
            [n.get("note") for n in result["notes"]],
            ["text link target has no literal string value"],
        )

    def test_unknown_conditioning_class_passthrough(self):
        result = analyze_api({
            "3": clip("3", "A"),
            "6": {"class_type": "ThirdPartyCondSet",
                  "inputs": {"conditioning": ["3", 0], "strength": 0.7}},
            "7": sampler("7", positive="6"),
        })
        self.assertEqual(result["samplers"][0]["positive"], ["A"])
        self.assertEqual(result["notes"], [])

    def test_unknown_class_without_conditioning_input_notes(self):
        result = analyze_api({
            "7": sampler("7", positive="8"),
            "8": {"class_type": "NotAConditioningNode",
                  "inputs": {"latent": ["9", 0]}},
        })
        self.assertEqual(result["samplers"][0]["positive"], [])
        self.assertEqual(result["notes"],
                         [{"node": "8", "class_type": "NotAConditioningNode",
                           "resolved": False}])

    def test_clip_text_encode_sdxl_literals(self):
        # Core input names per comfy_extras/nodes_clip_sdxl.py: clip is a
        # link input; the text widgets are text_g and text_l.
        result = analyze_api({
            "3": {"class_type": "CLIPTextEncodeSDXL",
                  "inputs": {"clip": ["1", 0], "text_g": "wide",
                             "text_l": "tall"}},
            "7": sampler("7", positive="3"),
        })
        self.assertEqual(result["samplers"][0]["positive"], ["wide", "tall"])

    def test_clip_text_encode_sdxl_text_l_on_negative_side(self):
        result = analyze_api({
            "3": {"class_type": "CLIPTextEncodeSDXL",
                  "inputs": {"clip": ["1", 0], "text_g": "wide",
                             "text_l": "tall"}},
            "7": sampler("7", negative="3"),
        })
        self.assertEqual(result["samplers"][0]["negative"], ["wide", "tall"])

    def test_cycle_guard_stops(self):
        result = analyze_api({
            "6": {"class_type": "LoopA", "inputs": {"conditioning": ["8", 0]}},
            "8": {"class_type": "LoopB", "inputs": {"conditioning": ["6", 0]}},
            "7": sampler("7", positive="6"),
        })
        # 7's positive -> 6 -> 8 -> 6 (already visited): stops with a note.
        self.assertEqual(result["samplers"][0]["node"], "7")
        cycle_notes = [n for n in result["notes"]
                       if n.get("type") == "cycle-guard"]
        self.assertEqual(len(cycle_notes), 1)
        self.assertEqual(cycle_notes[0]["node"], "6")

    def test_depth_cap(self):
        nodes = {"3": clip("3", "deep")}
        prev = "3"
        for i in range(wp.MAX_WALK_DEPTH + 8):
            nodes[str(100 + i)] = {"class_type": "SetX%d" % i,
                                   "inputs": {"conditioning": [prev, 0]}}
            prev = str(100 + i)
        nodes["7"] = sampler("7", positive=prev)
        result = analyze_api(nodes)
        depth_notes = [n for n in result["notes"]
                       if "truncated at depth" in n.get("note", "")]
        self.assertEqual(len(depth_notes), 1)

    def test_visited_cap(self):
        # A chain would hit the depth cap first; exercise the visited budget
        # with a patched (small) cap over a fan of independent short branches.
        original = wp.MAX_WALK_VISITED
        wp.MAX_WALK_VISITED = 5
        self.addCleanup(setattr, wp, "MAX_WALK_VISITED", original)
        nodes = {"3": clip("3", "many")}
        for i in range(10):
            nodes[str(100 + i)] = sampler(str(100 + i), positive="3")
        result = analyze_api(nodes)
        trunc_notes = [n for n in result["notes"]
                       if "truncated after" in n.get("note", "")]
        self.assertEqual(len(trunc_notes), 1)
        self.assertIn("5", trunc_notes[0]["note"])

    def test_anchor_with_literal_positive_is_not_an_anchor(self):
        # A node whose "positive" is not a link cannot be conditioning.
        result = analyze_api({
            "7": {"class_type": "Weird", "inputs": {"positive": "text"}},
        })
        self.assertEqual(result["samplers"], [])
        self.assertEqual(result["notes"], [])

    def test_link_to_unknown_node_notes(self):
        result = analyze_api({"7": sampler("7", positive="99")})
        self.assertEqual(result["samplers"][0]["positive"], [])
        self.assertEqual(result["notes"],
                         [{"node": "99", "note": "link to unknown node"}])


# ---------------------------------------------------------------------------
# analyze(): payload preference, UI fallback, malformed payloads
# ---------------------------------------------------------------------------

class TestPayloadSelection(unittest.TestCase):
    def test_api_prompt_preferred_over_ui_workflow(self):
        nodes = {"3": clip("3", "api-text"), "7": sampler("7", positive="3")}
        ui = ui_payload(
            [{"id": 3, "type": "CLIPTextEncode", "widgets_values": ["ui-text"],
              "inputs": [], "outputs": []},
             {"id": 7, "type": "KSampler", "inputs": [
                 {"name": "positive", "link": 1}], "widgets_values": [1]}],
            [[1, 3, 0, 7, 3, "CONDITIONING"]],
        )
        result = wp.analyze({"prompt": api_payload(nodes), "workflow": ui})
        self.assertEqual(result["source"], "prompt")
        self.assertEqual(result["samplers"][0]["positive"], ["api-text"])

    def test_ui_workflow_fallback(self):
        ui = ui_payload(
            [
                {"id": 3, "type": "CLIPTextEncode",
                 "widgets_values": ["a photo of a cat"], "inputs": [],
                 "outputs": [{"name": "CONDITIONING", "links": [1]}]},
                {"id": 4, "type": "CLIPTextEncode",
                 "widgets_values": ["blurry"], "inputs": [], "outputs": []},
                {"id": 7, "type": "KSampler", "widgets_values": [1, 2, 3],
                 "inputs": [{"name": "positive", "link": 1},
                            {"name": "negative", "link": 2}],
                 "outputs": []},
            ],
            [[1, 3, 0, 7, 3, "CONDITIONING"],
             [2, 4, 0, 7, 4, "CONDITIONING"]],
        )
        result = wp.analyze({"workflow": ui})
        self.assertEqual(result["source"], "workflow")
        self.assertEqual(result["samplers"], [{
            "node": "7",
            "class_type": "KSampler",
            "positive": ["a photo of a cat"],
            "negative": ["blurry"],
        }])

    def test_ui_text_link_to_string_widget(self):
        ui = ui_payload(
            [
                {"id": 3, "type": "CLIPTextEncode", "widgets_values": [None],
                 "inputs": [{"name": "text", "link": 9}], "outputs": []},
                {"id": 8, "type": "PrimitiveString",
                 "widgets_values": ["hello"], "inputs": [], "outputs": []},
                {"id": 7, "type": "KSampler",
                 "inputs": [{"name": "positive", "link": 1}],
                 "widgets_values": []},
            ],
            [[1, 3, 0, 7, 3, "CONDITIONING"], [9, 8, 0, 3, 1, "STRING"]],
        )
        result = wp.analyze({"workflow": ui})
        self.assertEqual(result["samplers"][0]["positive"], ["hello"])

    def test_ui_sdxl_widgets_values_trailing_strings(self):
        # CLIPTextEncodeSDXL widget order (nodes_clip_sdxl.py): six leading
        # integers, then text_g, text_l; "clip" is a link input and never
        # appears in widgets_values.
        ui = ui_payload(
            [
                {"id": 3, "type": "CLIPTextEncodeSDXL",
                 "widgets_values": [1024, 1024, 0, 0, 1024, 1024,
                                    "wide", "tall"],
                 "inputs": [{"name": "clip", "link": 9}], "outputs": []},
                {"id": 7, "type": "KSampler",
                 "inputs": [{"name": "positive", "link": 1},
                            {"name": "negative", "link": 2}],
                 "widgets_values": []},
            ],
            [[1, 3, 0, 7, 2, "CONDITIONING"],
             [2, 3, 0, 7, 3, "CONDITIONING"]],
        )
        result = wp.analyze({"workflow": ui})
        self.assertEqual(result["samplers"][0]["positive"], ["wide", "tall"])
        self.assertEqual(result["samplers"][0]["negative"], ["wide", "tall"])

    def test_ui_sdxl_without_text_widgets_notes(self):
        ui = ui_payload(
            [
                {"id": 3, "type": "CLIPTextEncodeSDXL",
                 "widgets_values": [1024, 1024, 0, 0, 1024, 1024],
                 "inputs": [], "outputs": []},
                {"id": 7, "type": "KSampler",
                 "inputs": [{"name": "positive", "link": 1}],
                 "widgets_values": []},
            ],
            [[1, 3, 0, 7, 2, "CONDITIONING"]],
        )
        result = wp.analyze({"workflow": ui})
        self.assertEqual(result["samplers"][0]["positive"], [])
        self.assertEqual(
            result["notes"],
            [{"node": "3", "type": "CLIPTextEncodeSDXL",
              "note": "no SDXL text widgets resolved"}],
        )

    def test_ui_sdxl_empty_string_texts_resolve_without_note(self):
        # Empty-string texts are legitimate values: resolved, no note.
        ui = ui_payload(
            [
                {"id": 3, "type": "CLIPTextEncodeSDXL",
                 "widgets_values": [1024, 1024, 0, 0, 1024, 1024, "", ""],
                 "inputs": [], "outputs": []},
                {"id": 7, "type": "KSampler",
                 "inputs": [{"name": "positive", "link": 1}],
                 "widgets_values": []},
            ],
            [[1, 3, 0, 7, 2, "CONDITIONING"]],
        )
        result = wp.analyze({"workflow": ui})
        self.assertEqual(result["samplers"][0]["positive"], ["", ""])
        self.assertEqual(result["notes"], [])

    def test_ui_workflow_without_nodes_list_notes(self):
        result = wp.analyze({"workflow": '{"nodes": 3}'})
        self.assertEqual(result["samplers"], [])
        self.assertEqual(
            [n.get("note") for n in result["notes"]],
            ["workflow payload has no nodes list"],
        )

    def test_malformed_json_degrades_to_notes(self):
        result = wp.analyze({"prompt": "{not json"})
        self.assertEqual(result["source"], "prompt")
        self.assertEqual(result["samplers"], [])
        self.assertEqual(
            [n.get("note") for n in result["notes"]],
            ["payload is not valid JSON"],
        )

    def test_non_object_payload_notes(self):
        result = wp.analyze({"prompt": "[1, 2]"})
        self.assertEqual(
            [n.get("note") for n in result["notes"]],
            ["payload is not a JSON object"],
        )

    def test_payload_without_anchor_empty_samplers(self):
        result = wp.analyze({"prompt": api_payload(
            {"3": clip("3", "no sampler here")})})
        self.assertEqual(result["source"], "prompt")
        self.assertEqual(result["samplers"], [])

    def test_collection_notes_merged_first(self):
        result = wp.analyze(
            {"prompt": api_payload({"3": clip("3", "A"),
                                    "7": sampler("7", positive="3")})},
            [{"keyword": "workflow", "note": "workflow chunk skipped"}],
        )
        self.assertEqual(result["notes"][0]["keyword"], "workflow")
        self.assertEqual(result["notes"][-1].get("keyword"), "workflow")

    def test_never_raises_on_any_shape(self):
        # Fuzz-ish: every payload shape must yield a JSON-serializable result
        # (or None), never an exception.
        for raw in ('""', "null", "3", "{}", '{"nodes": []}',
                    '{"7": 5}', '["x", ["y", 1]]', '{"7": {"inputs": 3}}'):
            result = wp.analyze({"prompt": raw})
            self.assertIsNotNone(result)
            json.dumps(result)  # must be JSON-safe


# ---------------------------------------------------------------------------
# render()
# ---------------------------------------------------------------------------

class TestRender(unittest.TestCase):
    RESULT = {
        "source": "prompt",
        "samplers": [
            {"node": "7", "class_type": "KSampler",
             "positive": ["a photo of a cat"],
             "negative": ["blurry", "low quality"]},
        ],
        "notes": [{"node": "8", "type": "ConditioningZeroOut",
                   "note": "zeroed"}],
    }

    def test_json_roundtrip_and_shape(self):
        out = wp.render(self.RESULT, "json")
        parsed = json.loads(out)
        self.assertEqual(parsed, self.RESULT)
        self.assertIn("\n  \"source\": \"prompt\",", out)  # indent=2

    def test_json_default_format(self):
        self.assertEqual(wp.render(self.RESULT),
                         json.dumps(self.RESULT, ensure_ascii=False,
                                    indent=2, allow_nan=False))

    def test_plain_text_exact(self):
        self.assertEqual(wp.render(self.RESULT, "plain text"),
                         "SAMPLER 7 (KSampler)\n"
                         "POSITIVE:\n"
                         "  a photo of a cat\n"
                         "NEGATIVE:\n"
                         "  blurry\n"
                         "  low quality\n"
                         "\n"
                         "NOTES:\n"
                         "- node 8 (ConditioningZeroOut): zeroed")

    def test_plain_text_multiple_samplers_separated(self):
        result = {"source": "prompt", "samplers": [
            {"node": "2", "class_type": "KSampler",
             "positive": ["A"], "negative": []},
            {"node": "7", "class_type": "KSampler",
             "positive": [], "negative": ["B"]},
        ], "notes": []}
        self.assertEqual(wp.render(result, "plain text"),
                         "SAMPLER 2 (KSampler)\nPOSITIVE:\n  A\nNEGATIVE:\n"
                         "\n"
                         "SAMPLER 7 (KSampler)\nPOSITIVE:\nNEGATIVE:\n  B")

    def test_plain_text_nothing_resolved_is_empty(self):
        self.assertEqual(
            wp.render({"source": "prompt", "samplers": [], "notes": []},
                      "plain text"),
            "",
        )

    def test_plain_text_note_line_shapes(self):
        result = {"source": "prompt", "samplers": [], "notes": [
            {"node": "8", "class_type": "Foo", "resolved": False},
            {"node": "9", "note": "already visited in this branch; stopped",
             "type": "cycle-guard"},
            {"keyword": "workflow", "note": "collection note"},
            {"payload": "prompt", "note": "payload is not valid JSON"},
        ]}
        self.assertEqual(
            wp.render(result, "plain text"),
            "NOTES:\n"
            "- node 8 (Foo): could not resolve conditioning\n"
            "- node 9 (cycle-guard): already visited in this branch; stopped\n"
            "- collection note\n"
            "- payload is not valid JSON",
        )

    def test_unknown_format_raises(self):
        for bad in ("", "JSON", "text", None):
            with self.assertRaises(ValueError):
                wp.render(self.RESULT, bad)

    def test_unicode_preserved_in_json(self):
        result = {"source": "prompt", "samplers": [
            {"node": "1", "class_type": "KSampler",
             "positive": ["café 日本語"], "negative": []}], "notes": []}
        self.assertIn("café 日本語", wp.render(result, "json"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
