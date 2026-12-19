"""Unit tests for the five generic workflow-injection hardening fixes.

These cover behavior of the Ideogram node family (PrimitiveStringMultiline,
Ideogram46MagicPrompt, PreviewAny-style temp outputs) without shipping any
Ideogram 4.6 template — they use minimal synthetic graphs so they stay valid
upstream regardless of which workflows are bundled.
"""

from __future__ import annotations

import pytest

import comfyui_client as cc


def _ideo46_graph():
    """Minimal Ideogram-4.6-style graph: string primitive -> magic prompt ->
    switch -> wired CLIPTextEncode, plus a RandomNoise."""
    return {
        "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "__PROMPT__"}},
        "6": {"class_type": "PrimitiveBoolean", "inputs": {"value": True}},
        "7": {
            "class_type": "Ideogram46MagicPrompt",
            "inputs": {
                "prompt": ["5", 0],
                "seed": 123,
                "width": ["60", 0],
                "height": ["60", 1],
            },
        },
        "8": {
            "class_type": "ComfySwitchNode",
            "inputs": {"switch": ["6", 0], "on_false": ["5", 0], "on_true": ["7", 0]},
        },
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": ["8", 0]}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": 456}},
    }


# --- (a) PrimitiveStringMultiline is a discoverable prompt node ------------ #
def test_infer_spec_discovers_primitive_string_multiline():
    spec = cc.infer_workflow_spec(_ideo46_graph())
    assert spec["prompt"] == ("5", "value")


def test_inject_writes_prompt_into_string_primitive():
    spec = cc.infer_workflow_spec(_ideo46_graph())
    out = cc.inject_workflow(
        _ideo46_graph(), prompt="a red fox", width=512, height=512, seed=1, spec=spec
    )
    assert out["5"]["inputs"]["value"] == "a red fox"


# --- (b) wired CLIPTextEncode is never an injection target ---------------- #
def test_infer_spec_fallback_skips_wired_clip_text_encode():
    # Every CLIPTextEncode in the Ideogram 4.6 family has its text wired from
    # a prompt-rewrite node; the fallback scan must not pick it. The graph has
    # no other injectable prompt source, so spec["prompt"] must be None.
    graph = {
        "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ["9", 0]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": ["8", 0]}},
    }
    spec = cc.infer_workflow_spec(graph)
    assert spec["prompt"] is None


def test_infer_spec_fallback_still_finds_literal_clip_text_encode():
    # Sanity: a plain unwired CLIPTextEncode remains discoverable via fallback.
    graph = {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "hi"}}}
    spec = cc.infer_workflow_spec(graph)
    assert spec["prompt"] == ("6", "text")


# --- (c) Ideogram46MagicPrompt seed is randomized -------------------------- #
def test_infer_spec_collects_magic_prompt_seed():
    spec = cc.infer_workflow_spec(_ideo46_graph())
    assert ("7", "seed") in spec["seed_fields"]
    assert ("11", "noise_seed") in spec["seed_fields"]


def test_inject_randomizes_magic_prompt_seed():
    spec = cc.infer_workflow_spec(_ideo46_graph())
    seeds = set()
    for _ in range(5):
        out = cc.inject_workflow(
            _ideo46_graph(), prompt="x", width=512, height=512, seed=None, spec=spec
        )
        seeds.add(out["7"]["inputs"]["seed"])
    # An explicit seed is written through unchanged:
    out = cc.inject_workflow(
        _ideo46_graph(), prompt="x", width=512, height=512, seed=99, spec=spec
    )
    assert out["7"]["inputs"]["seed"] == 99
    assert out["11"]["inputs"]["noise_seed"] == 99
    # Unspecified seed => randomized each call (5 draws, astronomically
    # unlikely to collide):
    assert len(seeds) == 5


def test_inject_does_not_clobber_wired_magic_prompt_seed():
    graph = {
        "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ""}},
        "7": {"class_type": "Ideogram46MagicPrompt", "inputs": {"seed": ["3", 0]}},
    }
    spec = {
        "prompt": ("5", "value"),
        "negative": None,
        "size_nodes": [],
        "seed_fields": [("7", "seed")],
        "base_size": 1024,
    }
    out = cc.inject_workflow(graph, prompt="x", width=512, height=512, seed=7, spec=spec)
    assert out["7"]["inputs"]["seed"] == ["3", 0]


# --- (d) first_output_image filters type == "output" ---------------------- #
def test_first_output_image_skips_temp_previews():
    # PreviewAny emits temp images into history; the real render is typed
    # "output" and may come from a later node.
    result = {
        "outputs": {
            "52": {"images": [{"filename": "preview.png", "subfolder": "", "type": "temp"}]},
            "18": {"images": [{"filename": "real.png", "subfolder": "", "type": "output"}]},
        }
    }
    assert cc.first_output_image(result) == ("real.png", "", "output")


def test_first_output_image_temp_only_raises():
    result = {
        "outputs": {"52": {"images": [{"filename": "preview.png", "subfolder": "", "type": "temp"}]}}
    }
    with pytest.raises(cc.ComfyUIError):
        cc.first_output_image(result)


def test_first_output_image_defaults_missing_type_to_output():
    # Backward compatibility: history entries without an explicit type were
    # always treated as output.
    result = {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "s"}]}}}
    assert cc.first_output_image(result) == ("out.png", "s", "output")


# --- (e) unknown requested model is a strict error ------------------------ #
def test_resolve_model_unknown_requested_raises(plugin):
    with pytest.raises(KeyError):
        plugin._resolve_model("no_such_workflow_exists")


def test_resolve_model_unknown_env_override_raises(plugin, monkeypatch):
    monkeypatch.setenv("COMFYUI_IMAGE_WORKFLOW", "bogus_workflow")
    with pytest.raises(KeyError):
        plugin._resolve_model()


def test_resolve_model_no_request_falls_back_to_default(plugin):
    model_id, _ = plugin._resolve_model()
    assert model_id == plugin.DEFAULT_MODEL


def test_generate_unknown_model_is_config_error(plugin):
    res = plugin.ComfyUIImageGenProvider().generate("a cat", "square", model="typo_model")
    assert res["success"] is False
    assert res["error_type"] == "config_error"
    assert "typo_model" in res["error"]
