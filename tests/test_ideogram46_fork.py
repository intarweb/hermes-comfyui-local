"""Fork tests: Ideogram 4.6 edit routing, capabilities, aspect presets,
placeholder injection, 48-bit seeds, and the bundled 4.6 templates."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import responses

import comfyui_client as cc

_WF_DIR = Path(__file__).resolve().parent.parent / "workflows"
_HOST = "http://comfy.test:8188"


def _load(name):
    return json.loads((_WF_DIR / name).read_text())


# --- bundled templates ----------------------------------------------------- #
def test_templates_ship_placeholders():
    edit = _load("ideogram46_edit.json")
    t2i = _load("ideogram46_t2i.json")
    assert cc.find_placeholders(edit) == {"prompt": ("5", "value"), "input_image": ("55", "image")}
    assert cc.find_placeholders(t2i)["prompt"] == ("5", "value")
    assert cc.find_placeholders(t2i)["input_image"] is None
    # no caption sidecar next to the edit template
    assert not (_WF_DIR / "ideogram46_edit.caption.txt").exists()


def test_edit_template_spec_infers_cleanly():
    spec = cc.infer_workflow_spec(_load("ideogram46_edit.json"))
    # PrimitiveStringMultiline is the prompt source; wired CLIPTextEncode is skipped.
    assert spec["prompt"] == ("5", "value")
    assert ("7", "seed") in spec["seed_fields"]      # Ideogram46MagicPrompt
    assert ("11", "noise_seed") in spec["seed_fields"]


# --- placeholder injection ------------------------------------------------- #
def test_inject_placeholders_prompt_and_image():
    wf = _load("ideogram46_edit.json")
    out = cc.inject_placeholders(wf, prompt="make it red", input_image="upl_1.png")
    assert out["5"]["inputs"]["value"] == "make it red"
    assert out["55"]["inputs"]["image"] == "upl_1.png"
    # original untouched
    assert wf["5"]["inputs"]["value"] == "__PROMPT__"


def test_inject_placeholders_missing_image_raises():
    wf = _load("ideogram46_edit.json")
    with pytest.raises(cc.ComfyUIError):
        cc.inject_placeholders(wf, prompt="x", input_image=None)


def test_inject_placeholders_no_placeholder_is_noop():
    wf = {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "hi"}}}
    out = cc.inject_placeholders(wf, prompt="x", input_image=None)
    assert out["6"]["inputs"]["text"] == "hi"


def test_placeholder_injection_does_not_clobber_wired_link():
    # A wired input is never a placeholder target: only the literal
    # __PROMPT__ value is replaced.
    wf = {
        "5": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": ["9", 0]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": "__PROMPT__"}},
    }
    out = cc.inject_placeholders(wf, prompt="hello")
    assert out["5"]["inputs"]["value"] == ["9", 0]   # link preserved
    assert out["9"]["inputs"]["text"] == "hello"


# --- ResolutionSelector aspect presets ------------------------------------- #
def test_has_resolution_selector():
    assert cc.has_resolution_selector(_load("ideogram46_t2i.json")) is True
    assert cc.has_resolution_selector(_load("ideogram46_edit.json")) is False


@pytest.mark.parametrize("aspect,expected", [
    ("portrait", "2:3 (Portrait Photo)"),
    ("landscape", "3:2 (Photo)"),
    ("square", "1:1 (Square)"),
])
def test_inject_aspect_preset(aspect, expected):
    wf = _load("ideogram46_t2i.json")
    out = cc.inject_aspect_preset(wf, aspect)
    assert out["16"]["inputs"]["aspect_ratio"] == expected
    # megapixels / multiple untouched
    assert out["16"]["inputs"]["megapixels"] == 2
    assert out["16"]["inputs"]["multiple"] == 32


def test_inject_aspect_preset_unknown_aspect_is_noop():
    wf = _load("ideogram46_t2i.json")
    out = cc.inject_aspect_preset(wf, "bogus")
    assert out["16"]["inputs"]["aspect_ratio"] == "2:3 (Portrait Photo)"


# --- 48-bit seeds ---------------------------------------------------------- #
def test_random_seed_48_bit_range():
    for _ in range(200):
        s = cc._random_seed()
        assert 0 <= s < 2**48


def test_inject_seed_48_bits_into_ideogram46():
    wf = _load("ideogram46_t2i.json")
    spec = cc.infer_workflow_spec(wf)
    out = cc.inject_workflow(wf, prompt="x", width=512, height=512, seed=(2**48 - 1), spec=spec)
    assert out["7"]["inputs"]["seed"] == 2**48 - 1
    assert out["11"]["inputs"]["noise_seed"] == 2**48 - 1


# --- prepare_input_image (Pillow) ------------------------------------------ #
def test_prepare_input_image_caps_and_grids(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    img = Image.new("RGB", (4000, 3000), (255, 0, 0))
    src = tmp_path / "big.png"
    img.save(src)
    out = cc.prepare_input_image(str(src))
    with Image.open(out) as capped:
        w, h = capped.size
        assert w % 32 == 0 and h % 32 == 0
        assert (w * h) <= 2.05e6  # ~2 MP (grid rounding margin)


def test_prepare_input_image_small_file_untouched(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    img = Image.new("RGB", (256, 256), (0, 128, 0))
    src = tmp_path / "small.png"
    img.save(src)
    out = cc.prepare_input_image(str(src))
    with Image.open(out) as fixed:
        assert fixed.size == (256, 256)


# --- upload_image ----------------------------------------------------------- #
def _tiny_png(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    p = tmp_path / "tiny.png"
    Image.new("RGB", (32, 32)).save(p)
    return str(p)


@responses.activate
def test_upload_image_posts_multipart(tmp_path):
    captured = {}

    def _cb(request):
        captured["body"] = request.body
        captured["ct"] = request.headers["Content-Type"]
        return (200, {}, json.dumps({"name": "uploaded_input.png"}))

    responses.add_callback(responses.POST, f"{_HOST}/upload/image", callback=_cb)
    name = cc.ComfyUIClient(_HOST).upload_image(_tiny_png(tmp_path))
    assert name == "uploaded_input.png"
    body = captured["body"]
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    assert 'name="image"' in body and "overwrite" in body


@responses.activate
def test_upload_image_raises_on_error(tmp_path):
    responses.add(responses.POST, f"{_HOST}/upload/image", body="boom", status=500)
    with pytest.raises(cc.ComfyUIError):
        cc.ComfyUIClient(_HOST).upload_image(_tiny_png(tmp_path))


# --- provider: capabilities + edit routing (HTTP mocked) -------------------- #
def test_capabilities_expose_edit_when_catalog_has_one(plugin):
    caps = plugin.ComfyUIImageGenProvider().capabilities()
    # The catalog ships ideogram46_edit (an __INPUT_IMAGE__ workflow), so the
    # provider advertises image modality even though the DEFAULT workflow is
    # text-only: the tool schema must expose image_url for edits to be callable.
    assert caps["modalities"] == ["text", "image"]
    assert caps["max_reference_images"] == 1


def test_capabilities_edit_workflow_accepts_image(plugin):
    caps = plugin.ComfyUIImageGenProvider().capabilities()
    # default workflow is z_image (t2i): the bundled edit template is reached
    # by explicit model request, verified below via generate(). Here we check
    # the dict shape only.
    assert set(caps) == {"modalities", "max_reference_images"}


@responses.activate
def test_generate_edit_uploads_and_injects_image(plugin, monkeypatch, tmp_path, cache_dir):
    monkeypatch.setenv("COMFYUI_HOST", _HOST)
    monkeypatch.setenv("COMFYUI_IMAGE_WORKFLOW", "ideogram46_edit")

    # tiny real PNG for the upload path (Pillow present)
    pytest.importorskip("PIL")
    from PIL import Image

    ref = tmp_path / "ref.png"
    Image.new("RGB", (256, 256), (30, 30, 220)).save(ref)

    uploaded = {}

    def _up_cb(request):
        uploaded["called"] = True
        return (200, {}, json.dumps({"name": "server_ref.png"}))

    responses.add_callback(responses.POST, f"{_HOST}/upload/image", callback=_up_cb)
    responses.add(responses.GET, f"{_HOST}/system_stats", json={"ok": 1}, status=200)

    submitted = {}

    def _prompt_cb(request):
        submitted["prompt"] = json.loads(request.body)["prompt"]
        return (200, {}, json.dumps({"prompt_id": "editpid01"}))

    responses.add_callback(responses.POST, f"{_HOST}/prompt", callback=_prompt_cb)
    responses.add(responses.GET, f"{_HOST}/history/editpid01", json={"editpid01": {
        "status": {"completed": True},
        "outputs": {
            "18": {"images": [{"filename": "edit.png", "subfolder": "", "type": "output"}]},
        },
    }}, status=200)
    responses.add(responses.GET, f"{_HOST}/view", body=b"edited-png", status=200)

    res = plugin.ComfyUIImageGenProvider().generate(
        "Change the shirt to a crimson red sweater", "square",
        image_url=str(ref),
    )

    assert res["success"] is True, res
    assert uploaded.get("called") is True
    wf = submitted["prompt"]
    assert wf["5"]["inputs"]["value"] == "Change the shirt to a crimson red sweater"
    assert wf["55"]["inputs"]["image"] == "server_ref.png"
    assert wf["7"]["inputs"]["seed"] != 424668019          # randomized
    assert wf["11"]["inputs"]["noise_seed"] != 6990173127286  # randomized
    # no size injection in edit mode: GetImageSize wiring untouched
    assert wf["15"]["inputs"]["width"] == ["60", 0]
    from pathlib import Path as P
    assert P(res["image"]).read_bytes() == b"edited-png"


@responses.activate
def test_generate_edit_without_image_url_is_validation_error(plugin, monkeypatch):
    monkeypatch.setenv("COMFYUI_IMAGE_WORKFLOW", "ideogram46_edit")
    monkeypatch.setattr(plugin.ComfyUIClient, "check_server", lambda self: True)
    res = plugin.ComfyUIImageGenProvider().generate("edit this", "square")
    assert res["success"] is False
    assert res["error_type"] == "validation_error"


@responses.activate
def test_generate_t2i_injects_aspect_preset(plugin, monkeypatch, cache_dir):
    monkeypatch.setenv("COMFYUI_HOST", _HOST)
    monkeypatch.setenv("COMFYUI_IMAGE_WORKFLOW", "ideogram46_t2i")

    responses.add(responses.GET, f"{_HOST}/system_stats", json={"ok": 1}, status=200)
    submitted = {}

    def _prompt_cb(request):
        submitted["prompt"] = json.loads(request.body)["prompt"]
        return (200, {}, json.dumps({"prompt_id": "t2ipid01"}))

    responses.add_callback(responses.POST, f"{_HOST}/prompt", callback=_prompt_cb)
    responses.add(responses.GET, f"{_HOST}/history/t2ipid01", json={"t2ipid01": {
        "status": {"completed": True},
        "outputs": {"18": {"images": [{"filename": "t2i.png", "type": "output"}]}},
    }}, status=200)
    responses.add(responses.GET, f"{_HOST}/view", body=b"t2i-png", status=200)

    res = plugin.ComfyUIImageGenProvider().generate("a cozy cabin logo", "landscape")

    assert res["success"] is True, res
    wf = submitted["prompt"]
    assert wf["5"]["inputs"]["value"] == "a cozy cabin logo"
    assert wf["16"]["inputs"]["aspect_ratio"] == "3:2 (Photo)"
    assert wf["16"]["inputs"]["megapixels"] == 2
    # no pixel width/height injection anywhere (selector drives the latent)
    assert wf["17"]["inputs"]["width"] == ["16", 0]
    assert wf["17"]["inputs"]["height"] == ["16", 1]


@responses.activate
def test_generate_edit_upload_failure_is_api_error(plugin, monkeypatch, tmp_path):
    monkeypatch.setenv("COMFYUI_HOST", _HOST)
    monkeypatch.setenv("COMFYUI_IMAGE_WORKFLOW", "ideogram46_edit")
    responses.add(responses.GET, f"{_HOST}/system_stats", json={"ok": 1}, status=200)
    responses.add(responses.POST, f"{_HOST}/upload/image", body="boom", status=500)
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"not-a-real-image")
    res = plugin.ComfyUIImageGenProvider().generate(
        "edit this", "square", image_url=str(ref)
    )
    # Pillow can't open garbage -> ComfyUIError from prepare path OR upload
    # 500 -> api_error either way. (PIL absent => raw upload also 500.)
    assert res["success"] is False
    assert res["error_type"] == "api_error"
