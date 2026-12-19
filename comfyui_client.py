"""Minimal ComfyUI REST client + API-format workflow injection.

Clean-room implementation of the ComfyUI HTTP dance (``POST /prompt`` ->
poll ``/history/{id}`` -> ``GET /view``) and the field-injection map for
API-format workflow graphs. No process autostart, no port discovery: the
configured host is used **verbatim** (see ``__init__._comfy_host``). This module
has no dependency on the Hermes runtime, so it is unit-testable on its own.
"""

from __future__ import annotations

import copy
import json
import logging
import mimetypes
import os
import random
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import requests

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://127.0.0.1:8188"
DEFAULT_TIMEOUT = 600.0

# Pillow is optional: it enables EXIF fix-up + the 2 MP / 32px cap on input
# images. Without it, input images upload untouched (same fallback as the
# reference bridge).
HAVE_PIL = False
try:
    from PIL import Image, ImageOps

    HAVE_PIL = True
except ImportError:  # pragma: no cover - depends on the host env
    Image = ImageOps = None  # type: ignore[assignment]


class ComfyUIError(RuntimeError):
    """Any failure talking to ComfyUI or preparing a workflow for it."""


def _random_seed() -> int:
    # 48 bits matches ComfyUI's own seed widgets and the Ideogram 4.6
    # reference bridge; a full 2^32 space is small enough to collide across
    # long sessions.
    return random.randint(0, 2**48 - 1)


def _is_link(value: Any) -> bool:
    """True if a node input is wired to another node: ``[<from_node_id>, <slot>]``."""
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)


# Literal placeholder values a template can carry so injection does not have
# to rely on node-class discovery. Placeholder targets take priority over
# class-based discovery (which remains the fallback).
PROMPT_PLACEHOLDER = "__PROMPT__"
INPUT_IMAGE_PLACEHOLDER = "__INPUT_IMAGE__"

# Hermes aspect name -> ComfyUI ResolutionSelector preset (Ideogram 4.6
# template family). megapixels/multiple inputs are never touched.
# NOTE: names must match the node's live option list exactly — the 4.6 fork
# exposes "3:2 (Photo)", not the upstream "3:2 (Landscape Photo)".
ASPECT_PRESETS = {
    "portrait": "2:3 (Portrait Photo)",
    "landscape": "3:2 (Photo)",
    "square": "1:1 (Square)",
}

MAX_INPUT_MEGAPIXELS = 2.0
INPUT_SIZE_GRID = 32


def find_placeholders(workflow: Dict[str, Any]) -> Dict[str, Optional[Tuple[str, str]]]:
    """Locate literal ``__PROMPT__`` / ``__INPUT_IMAGE__`` inputs in a workflow.

    Returns ``{"prompt": (node_id, field) | None, "input_image": ... | None}``.
    """
    prompt: Optional[Tuple[str, str]] = None
    input_image: Optional[Tuple[str, str]] = None
    for node_id, node in iter_nodes(workflow):
        for field, value in (node.get("inputs") or {}).items():
            if not isinstance(value, str):
                continue
            if prompt is None and value.strip() == PROMPT_PLACEHOLDER:
                prompt = (node_id, field)
            elif input_image is None and value.strip() == INPUT_IMAGE_PLACEHOLDER:
                input_image = (node_id, field)
    return {"prompt": prompt, "input_image": input_image}


def prepare_input_image(source: str) -> str:
    """Return a path ready to upload: EXIF-oriented, capped at 2 MP on a 32px grid.

    Ideogram 4.6 reference images must stay small and grid-aligned or the
    render degrades; EXIF orientation is applied first so phone photos land
    upright. Falls back to the untouched file when Pillow is unavailable.
    """
    src = Path(source)
    if not HAVE_PIL:
        return str(src)
    img = Image.open(src)
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    if (w * h) / 1e6 > MAX_INPUT_MEGAPIXELS:
        scale = (MAX_INPUT_MEGAPIXELS * 1e6 / (w * h)) ** 0.5
        w, h = int(w * scale), int(h * scale)
    w -= w % INPUT_SIZE_GRID
    h -= h % INPUT_SIZE_GRID
    if (w, h) != img.size:
        img = img.resize((w, h), Image.Resampling.LANCZOS)
    fd, tmp = tempfile.mkstemp(suffix=".png", prefix="comfyui_input_")
    os.close(fd)
    img.save(tmp, "PNG")
    img.close()
    return tmp


def strip_non_nodes(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of ``workflow`` containing only real nodes.

    ComfyUI's ``/prompt`` endpoint treats **every** top-level key as a node and
    rejects any that lacks a ``class_type`` (``"<id>: node missing class_type
    property"``). Workflow authors routinely add annotation keys such as
    ``_comment``; this drops any top-level entry whose value is not a dict
    containing ``class_type``. This is the single most common reason a
    hand-authored workflow fails to submit.
    """
    return {
        node_id: node
        for node_id, node in workflow.items()
        if isinstance(node, dict) and "class_type" in node
    }


def iter_nodes(workflow: Dict[str, Any]):
    """Yield ``(node_id, node)`` for every real node (skips ``_`` annotations)."""
    for node_id, node in workflow.items():
        if node_id.startswith("_") or not isinstance(node, dict):
            continue
        if "class_type" in node:
            yield node_id, node


# Node classes whose literal ``width``/``height`` inputs must track the output
# size. Latent creators set the canvas; Ideogram4Scheduler shapes its sigma
# schedule from the same dimensions, so it must match the latent or the
# render degrades.
SIZE_NODE_CLASSES = (
    "EmptyLatentImage",
    "EmptySD3LatentImage",
    "EmptyFlux2LatentImage",
    "Ideogram4Scheduler",
)

# Prompt encoders beyond plain CLIPTextEncode: class -> (prompt key, negative key).
# PrimitiveStringMultiline is the string-primitive the Ideogram 4.6 template
# family uses to hold the raw prompt (fed by wire into Ideogram46MagicPrompt /
# CLIPTextEncode), so it must be discoverable like any other prompt source.
PROMPT_NODE_CLASSES = {
    "CLIPTextEncode": ("text", None),
    "PrimitiveStringMultiline": ("value", None),
    "TextEncodeQwenImage21": ("prompt", "negative_prompt"),
}


def infer_workflow_spec(workflow: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort injection map for an API-format ComfyUI graph.

    Locates the positive/negative prompt text inputs, every size-bearing node,
    and every seed field so :func:`inject_workflow` knows where to write.
    """
    prompt_node: Optional[Tuple[str, str]] = None
    negative_node: Optional[Tuple[str, str]] = None
    size_nodes: List[Tuple[str, str, str]] = []
    seed_fields: List[Tuple[str, str]] = []
    base_size = 1024

    for node_id, node in iter_nodes(workflow):
        cls = node.get("class_type")
        inputs = node.get("inputs") or {}
        title = str((node.get("_meta") or {}).get("title") or "").lower()

        if cls in PROMPT_NODE_CLASSES:
            text_key, neg_key = PROMPT_NODE_CLASSES[cls]
            if not _is_link(inputs.get(text_key)):
                if "negative" in title and negative_node is None:
                    negative_node = (node_id, text_key)
                elif prompt_node is None and "negative" not in title:
                    prompt_node = (node_id, text_key)
                    if neg_key and negative_node is None:
                        negative_node = (node_id, neg_key)

        if cls in SIZE_NODE_CLASSES and not _is_link(inputs.get("width")):
            if not size_nodes:
                try:
                    base_size = int(inputs.get("width") or inputs.get("height") or base_size)
                except (TypeError, ValueError):
                    pass
            size_nodes.append((node_id, "width", "height"))

        if cls in ("KSampler", "KSamplerAdvanced") and "seed" in inputs:
            seed_fields.append((node_id, "seed"))
        if cls == "RandomNoise" and "noise_seed" in inputs:
            seed_fields.append((node_id, "noise_seed"))
        if cls == "Ideogram46MagicPrompt" and "seed" in inputs:
            seed_fields.append((node_id, "seed"))

    if prompt_node is None:
        for node_id, node in iter_nodes(workflow):
            if node.get("class_type") != "CLIPTextEncode":
                continue
            # The fallback must respect the same _is_link guard as the map
            # above: a CLIPTextEncode whose text is wired (e.g. fed from a
            # prompt-rewrite node) is not an injectable target.
            if _is_link((node.get("inputs") or {}).get("text")):
                continue
            prompt_node = (node_id, "text")
            break

    return {
        "prompt": prompt_node,
        "negative": negative_node,
        "latent": size_nodes[0] if size_nodes else None,
        "size_nodes": size_nodes,
        "seed_fields": seed_fields,
        "base_size": base_size,
    }


def inject_workflow(
    workflow: Dict[str, Any],
    *,
    prompt: str,
    width: int,
    height: int,
    seed: Optional[int] = None,
    spec: Dict[str, Any],
    negative_prompt: str = "",
) -> Dict[str, Any]:
    """Return a deep copy of ``workflow`` with prompt/size/seed injected per ``spec``."""
    wf = copy.deepcopy(workflow)

    prompt_target = spec.get("prompt")
    if not prompt_target:
        raise ComfyUIError("Workflow has no injectable prompt node (CLIPTextEncode)")
    prompt_node, prompt_field = prompt_target
    wf[prompt_node]["inputs"][prompt_field] = prompt

    negative_target = spec.get("negative")
    if negative_target and negative_prompt:
        neg_node, neg_field = negative_target
        wf[neg_node]["inputs"][neg_field] = negative_prompt

    size_nodes = spec.get("size_nodes") or ([spec["latent"]] if spec.get("latent") else [])
    for node_id, w_field, h_field in size_nodes:
        if node_id in wf:
            wf[node_id]["inputs"][w_field] = width
            wf[node_id]["inputs"][h_field] = height

    if seed is None:
        seed = _random_seed()
    for node_id, field in list(spec.get("seed_fields") or []):
        if node_id in wf and isinstance(wf[node_id], dict):
            inputs = wf[node_id].setdefault("inputs", {})
            # Never clobber a wired input (e.g. seed fed from another node).
            if field in inputs and not _is_link(inputs.get(field)):
                inputs[field] = seed
    return wf


def aspect_string(width: int, height: int) -> str:
    """Reduce a pixel size to the ``W:H`` ratio string caption models expect."""
    from math import gcd

    g = gcd(int(width), int(height)) or 1
    return f"{int(width) // g}:{int(height) // g}"


def caption_template_path(workflow_path: Path) -> Optional[Path]:
    """Sidecar ``<stem>.caption.txt`` next to a workflow, if present."""
    candidate = workflow_path.with_suffix(".caption.txt")
    return candidate if candidate.is_file() else None


def generate_caption(
    template: str,
    *,
    idea: str,
    ratio: str,
    base_url: str,
    model: str,
    api_key: str = "",
    extra_headers: Optional[Dict[str, str]] = None,
    timeout: float = 300.0,
) -> str:
    """Expand a plain prompt into a structured caption with an OpenAI-compatible LLM.

    ``template`` holds a system prompt, then a ``[USER]`` marker, then the user
    turn with ``{{ratio}}`` and ``{{original_prompt}}`` placeholders (the format
    of ComfyUI's Ideogram 4 caption template). The reply must be one JSON object;
    anything else raises, because a malformed caption renders as a blocked image.
    """
    system, marker, user = template.partition("[USER]")
    if not marker:
        system, user = template, "{{original_prompt}}"
    user = user.replace("{{ratio}}", ratio).replace("{{original_prompt}}", idea).strip()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    headers.update(extra_headers or {})
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system.strip()},
            {"role": "user", "content": user},
        ],
        "max_tokens": 2048,
        "temperature": 0.3,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = requests.post(
        f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=body, timeout=timeout
    )
    if resp.status_code >= 400:
        raise ComfyUIError(f"Caption LLM failed ({resp.status_code}): {resp.text[:300]}")
    try:
        text = resp.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ComfyUIError(f"Caption LLM returned an unexpected payload: {exc}") from exc
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(text)
    except ValueError as exc:
        raise ComfyUIError(f"Caption LLM did not return JSON: {text[:200]}") from exc
    if not isinstance(parsed, dict):
        raise ComfyUIError("Caption LLM returned JSON that is not an object")
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def first_output_image(result: Dict[str, Any]) -> Tuple[str, str, str]:
    """Return ``(filename, subfolder, type)`` of the first **output** image in a run.

    History entries can also carry ``temp`` images (preview nodes such as
    PreviewAny); those are never the render the caller asked for, so only
    entries typed ``output`` are considered.
    """
    outputs = result.get("outputs") if isinstance(result, dict) else None
    if not isinstance(outputs, dict):
        raise ComfyUIError("ComfyUI result missing outputs")
    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        images = node_output.get("images")
        if not isinstance(images, list) or not images:
            continue
        for first in images:
            if not isinstance(first, dict):
                continue
            if str(first.get("type") or "output") != "output":
                continue
            filename = str(first.get("filename") or "").strip()
            if filename:
                return (
                    filename,
                    str(first.get("subfolder") or ""),
                    "output",
                )
    raise ComfyUIError("ComfyUI outputs contained no images")


def aspect_to_size(aspect_ratio: str, base: int = 1024) -> Tuple[int, int]:
    """Map a Hermes aspect string (landscape/square/portrait) to width/height."""
    if aspect_ratio == "portrait":
        w, h = int(base * 0.75), base
    elif aspect_ratio == "landscape":
        w, h = base, int(base * 0.75)
    else:  # square (also the default fallback)
        w, h = base, base
    w = max(256, (w // 8) * 8)
    h = max(256, (h // 8) * 8)
    return w, h


class ComfyUIClient:
    """Thin synchronous client for a self-hosted ComfyUI server.

    The ``host`` is used exactly as given — this client never inspects
    ``/system_stats`` argv to "discover" a launch port, which can report an
    internal port (e.g. 18188) that isn't the reachable published one (8188).
    """

    def __init__(self, host: str, api_key: str = "", timeout: float = DEFAULT_TIMEOUT):
        self.host = (host or DEFAULT_HOST).rstrip("/")
        self.api_key = (api_key or "").strip()
        self.timeout = timeout
        self.client_id = uuid.uuid4().hex

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def check_server(self) -> bool:
        """True if the server answers ``GET /system_stats`` with 200."""
        try:
            resp = requests.get(f"{self.host}/system_stats", headers=self._headers(), timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def upload_image(self, image_path: str, *, overwrite: bool = True) -> str:
        """POST an input image to ``/upload/image`` and return its server-side name.

        The same name is what a LoadImage node's ``image`` input expects.
        Multipart fields follow the reference bridge: ``image`` + ``overwrite``.
        """
        path = Path(image_path)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            with path.open("rb") as fh:
                resp = requests.post(
                    f"{self.host}/upload/image",
                    files={"image": (path.name, fh, mime)},
                    data={"overwrite": "true" if overwrite else "false"},
                    timeout=120,
                )
        except requests.RequestException as exc:
            raise ComfyUIError(f"ComfyUI image upload failed: {exc}") from exc
        if resp.status_code >= 400:
            raise ComfyUIError(
                f"ComfyUI image upload failed ({resp.status_code}): {resp.text[:300]}"
            )
        try:
            name = resp.json()["name"]
        except (KeyError, ValueError) as exc:
            raise ComfyUIError(
                f"ComfyUI image upload returned unexpected payload: {resp.text[:300]}"
            ) from exc
        return str(name)

    def submit(self, workflow: Dict[str, Any]) -> str:
        """Queue a workflow and return its ``prompt_id``.

        Non-node top-level keys are stripped first (see :func:`strip_non_nodes`).
        """
        body = {"prompt": strip_non_nodes(workflow), "client_id": self.client_id}
        resp = requests.post(f"{self.host}/prompt", headers=self._headers(), json=body, timeout=60)
        if resp.status_code >= 400:
            raise ComfyUIError(
                f"ComfyUI prompt submit failed ({resp.status_code}): {resp.text[:500]}"
            )
        data = resp.json()
        if not isinstance(data, dict):
            raise ComfyUIError("ComfyUI prompt submit returned non-object JSON")
        node_errors = data.get("node_errors") or {}
        if node_errors:
            raise ComfyUIError(
                f"ComfyUI workflow validation failed: {json.dumps(node_errors)[:500]}"
            )
        prompt_id = data.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ComfyUIError("ComfyUI prompt submit missing prompt_id")
        return prompt_id

    def poll(self, prompt_id: str, *, poll_interval: float = 1.0) -> Dict[str, Any]:
        """Poll ``/history/{prompt_id}`` until the run completes; return its entry."""
        deadline = time.monotonic() + self.timeout
        interval = poll_interval
        while time.monotonic() < deadline:
            resp = requests.get(
                f"{self.host}/history/{prompt_id}", headers=self._headers(), timeout=30
            )
            if resp.status_code == 200:
                data = resp.json() if resp.content else {}
                entry = data.get(prompt_id) if isinstance(data, dict) else None
                if isinstance(entry, dict):
                    status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
                    if status.get("status_str") == "error":
                        raise ComfyUIError(f"ComfyUI execution error: {json.dumps(status)[:500]}")
                    if status.get("completed"):
                        return entry
            time.sleep(interval)
            interval = min(5.0, interval * 1.3)
        raise ComfyUIError(f"ComfyUI job {prompt_id} timed out after {int(self.timeout)}s")

    def download_image(
        self, filename: str, subfolder: str = "", file_type: str = "output"
    ) -> bytes:
        """Fetch raw image bytes from ``GET /view``."""
        params = urlencode({"filename": filename, "subfolder": subfolder, "type": file_type})
        resp = requests.get(
            f"{self.host}/view?{params}",
            headers=self._headers(),
            timeout=120,
            allow_redirects=True,
        )
        if resp.status_code >= 400:
            raise ComfyUIError(f"ComfyUI download failed ({resp.status_code}) for {filename}")
        return resp.content


def discover_workflows(plugin_workflow_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Return ``{workflow_id: metadata}`` from the bundled dir + the user dir.

    User workflows live in ``~/.hermes/image_gen/comfyui/workflows``; a user file
    whose stem collides with a bundled one is exposed as ``user-<stem>``.
    """
    catalog: Dict[str, Dict[str, Any]] = {}

    def _scan(directory: Path, *, source: str) -> None:
        if not directory.is_dir():
            return
        for path in sorted(directory.glob("*.json")):
            workflow_id = path.stem
            if workflow_id in catalog:
                workflow_id = f"{source}-{path.stem}"
            try:
                with path.open(encoding="utf-8") as fh:
                    data = json.load(fh)
                if not isinstance(data, dict):
                    continue
            except Exception:
                continue
            spec = infer_workflow_spec(data)
            # Surface placeholder targets in the spec so catalog consumers can
            # route on them (e.g. an __INPUT_IMAGE__ placeholder = edit graph).
            placeholders = find_placeholders(data)
            if placeholders.get("input_image"):
                spec["input_image"] = placeholders["input_image"]
            caption = caption_template_path(path)
            if caption:
                spec["caption_template"] = str(caption)
            catalog[workflow_id] = {
                "display": path.stem.replace("_", " ").title(),
                "workflow": path.name,
                "path": str(path),
                "source": source,
                "speed": "local",
                "strengths": f"ComfyUI workflow ({source})",
                **spec,
            }

    _scan(plugin_workflow_dir, source="bundled")
    _scan(user_workflow_dir(), source="user")
    return catalog


def user_workflow_dir() -> Path:
    return Path.home() / ".hermes" / "image_gen" / "comfyui" / "workflows"


def read_workflow(path: str) -> Dict[str, Any]:
    """Load a workflow JSON file into a dict."""
    with Path(path).open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ComfyUIError(f"workflow JSON must be an object: {path}")
    return data


def has_resolution_selector(workflow: Dict[str, Any]) -> bool:
    """True if the graph picks its canvas size via a ResolutionSelector node.

    Such workflows must not have width/height injected: the selector computes
    aligned dimensions itself and the downstream nodes read them over wires.
    """
    return any(
        node.get("class_type") == "ResolutionSelector"
        for node_id, node in iter_nodes(workflow)
    )


def inject_aspect_preset(
    workflow: Dict[str, Any], aspect: str, preset_map: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """Return a copy of ``workflow`` with ResolutionSelector aspect presets applied.

    ``aspect`` is a Hermes aspect name (portrait/landscape/square); the mapping
    to the selector's ``aspect_ratio`` input uses ``preset_map`` (defaults to
    :data:`ASPECT_PRESETS`, the Ideogram 4.6 presets). ``megapixels`` and
    ``multiple`` inputs are never touched.
    """
    wf = copy.deepcopy(workflow)
    presets = preset_map if preset_map is not None else ASPECT_PRESETS
    preset = presets.get(aspect)
    for node_id, node in iter_nodes(wf):
        if node.get("class_type") != "ResolutionSelector":
            continue
        inputs = node.setdefault("inputs", {})
        if not _is_link(inputs.get("aspect_ratio")) and preset:
            inputs["aspect_ratio"] = preset
    return wf


def inject_placeholders(
    workflow: Dict[str, Any],
    *,
    prompt: str,
    input_image: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a copy of ``workflow`` with ``__PROMPT__`` / ``__INPUT_IMAGE__`` filled.

    Placeholder injection never overwrites a wired input — only the literal
    placeholder is replaced, so links from prompt-rewrite / switch nodes are
    preserved. A ``__PROMPT__`` placeholder that is never replaced (missing
    prompt) raises.
    """
    wf = copy.deepcopy(workflow)
    placeholders = find_placeholders(wf)
    prompt_target = placeholders["prompt"]
    if prompt_target:
        wf[prompt_target[0]]["inputs"][prompt_target[1]] = prompt
    image_target = placeholders["input_image"]
    if image_target:
        if input_image is None:
            raise ComfyUIError(
                "Workflow expects an input image (__INPUT_IMAGE__) but none was provided"
            )
        wf[image_target[0]]["inputs"][image_target[1]] = input_image
    return wf


def apply_placeholders_to_spec(
    spec: Dict[str, Any], workflow: Dict[str, Any]
) -> Dict[str, Any]:
    """Return ``spec`` with placeholder-derived prompt/image targets applied.

    Placeholder targets take priority over class-based discovery; discovery
    results are kept as the fallback when a placeholder is absent.
    """
    placeholders = find_placeholders(workflow)
    spec = dict(spec)
    if placeholders["prompt"]:
        spec["prompt"] = placeholders["prompt"]
    if placeholders["input_image"]:
        spec["input_image"] = placeholders["input_image"]
    return spec
