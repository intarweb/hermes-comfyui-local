"""hermes-comfyui-local — a Hermes ``kind: backend`` image-gen provider for local ComfyUI.

Registers a single ComfyUI backend so Hermes's native ``image_generate`` tool
renders through a local ComfyUI server. This is a **backend provider only** — it
ships no agent tools, no ``pre_llm_call`` hook, no ``*_manage`` tools, and no
bundled skill. Those extra surfaces let the model drive ComfyUI by hand and go
off-rails; a backend provider keeps generation on the native tool path.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent.image_gen_provider import (
    DEFAULT_ASPECT_RATIO,
    ImageGenProvider,
    error_response,
    resolve_aspect_ratio,
    success_response,
)

# Hermes loads this plugin dir as a package, so `.comfyui_client` is the correct
# import. Fall back to a top-level import for tooling that imports this file
# outside a package context (e.g. a test collector).
try:
    from .comfyui_client import (
        ComfyUIClient,
        ComfyUIError,
        apply_placeholders_to_spec,
        aspect_to_size,
        discover_workflows,
        aspect_string,
        find_placeholders,
        first_output_image,
        generate_caption,
        has_resolution_selector,
        infer_workflow_spec,
        inject_aspect_preset,
        inject_placeholders,
        inject_workflow,
        prepare_input_image,
        read_workflow,
    )
except ImportError:  # pragma: no cover - exercised only outside a package context
    from comfyui_client import (
        ComfyUIClient,
        ComfyUIError,
        apply_placeholders_to_spec,
        aspect_to_size,
        discover_workflows,
        aspect_string,
        find_placeholders,
        first_output_image,
        generate_caption,
        has_resolution_selector,
        infer_workflow_spec,
        inject_aspect_preset,
        inject_placeholders,
        inject_workflow,
        prepare_input_image,
        read_workflow,
    )

logger = logging.getLogger(__name__)

# Z-Image Turbo is the default: 8 steps, ~7 s per 1024px image on an RTX 3090,
# and its int8 build fits well inside 24 GB.
DEFAULT_MODEL = "z_image_turbo_txt2img"

_PLUGIN_DIR = Path(__file__).resolve().parent
_WORKFLOW_DIR = _PLUGIN_DIR / "workflows"


# --------------------------------------------------------------------------- #
# Config resolution. Precedence: env > image_gen.comfyui.* (config.yaml) >
# default. The host is used verbatim — never probed/rewritten.
# --------------------------------------------------------------------------- #
def _load_comfy_config() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        section = cfg.get("image_gen") if isinstance(cfg, dict) else None
        if not isinstance(section, dict):
            return {}
        nested = section.get("comfyui")
        return nested if isinstance(nested, dict) else {}
    except Exception as exc:  # not inside a Hermes runtime, or no config yet
        logger.debug("Could not load image_gen.comfyui config: %s", exc)
        return {}


def _comfy_host() -> str:
    env = (os.environ.get("COMFYUI_HOST") or os.environ.get("COMFY_HOST") or "").strip()
    if env:
        return env.rstrip("/")
    host = str(_load_comfy_config().get("host") or "").strip()
    return host.rstrip("/") if host else "http://127.0.0.1:8188"


def _comfy_api_key() -> str:
    env = (os.environ.get("COMFYUI_API_KEY") or os.environ.get("COMFY_CLOUD_API_KEY") or "").strip()
    if env:
        return env
    return str(_load_comfy_config().get("api_key") or "")


def _caption_config() -> Dict[str, Any]:
    """LLM used to expand plain prompts for caption-driven workflows (Ideogram 4).

    Precedence: COMFYUI_CAPTION_{BASE_URL,MODEL,API_KEY} env >
    image_gen.comfyui.caption.* > OPENAI_API_KEY for the key.
    """
    cfg = _load_comfy_config().get("caption")
    cfg = cfg if isinstance(cfg, dict) else {}
    headers = cfg.get("headers") if isinstance(cfg.get("headers"), dict) else {}
    return {
        "base_url": (os.environ.get("COMFYUI_CAPTION_BASE_URL") or str(cfg.get("base_url") or "")).strip(),
        "model": (os.environ.get("COMFYUI_CAPTION_MODEL") or str(cfg.get("model") or "")).strip(),
        "api_key": (
            os.environ.get("COMFYUI_CAPTION_API_KEY")
            or str(cfg.get("api_key") or "")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip(),
        "headers": {str(k): str(v) for k, v in headers.items()},
    }


def _comfy_timeout() -> float:
    try:
        return float(_load_comfy_config().get("timeout", 600.0))
    except (TypeError, ValueError):
        return 600.0


def _workflow_catalog() -> Dict[str, Dict[str, Any]]:
    return discover_workflows(_WORKFLOW_DIR)


def _resolve_model(requested: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """Pick a workflow id + its spec. Precedence: requested > env > config > default.

    Raises ``KeyError`` when an **explicit** choice (the requested model, or an
    env/config override) names a workflow that does not exist. Falling back to
    the default behind the caller's back turns a typo into a silently wrong
    render, so the strict error is the correct behavior. Only when nothing was
    requested at all does the default apply.
    """
    catalog = _workflow_catalog()
    if not catalog:
        raise KeyError("no ComfyUI workflows found")

    explicit: List[str] = []
    if requested:
        explicit.append(requested.strip())
    env_override = (os.environ.get("COMFYUI_IMAGE_WORKFLOW") or "").strip()
    if env_override:
        explicit.append(env_override)
    cfg = _load_comfy_config()
    for key in ("model", "workflow"):
        val = cfg.get(key)
        if isinstance(val, str) and val.strip():
            explicit.append(val.strip())

    if explicit:
        for candidate in explicit:
            if candidate in catalog:
                return candidate, catalog[candidate]
            stem = Path(candidate).stem
            if stem in catalog:
                return stem, catalog[stem]
        raise KeyError(
            f"ComfyUI workflow not found: {explicit[0]!r} "
            f"(available: {', '.join(sorted(catalog))})"
        )

    if DEFAULT_MODEL in catalog:
        return DEFAULT_MODEL, catalog[DEFAULT_MODEL]
    first = next(iter(catalog))
    return first, catalog[first]


class ComfyUIImageGenProvider(ImageGenProvider):
    """Local ComfyUI text-to-image backend."""

    @property
    def name(self) -> str:
        return "comfyui"

    @property
    def display_name(self) -> str:
        return "ComfyUI (local)"

    def is_available(self) -> bool:
        return ComfyUIClient(_comfy_host(), _comfy_api_key(), timeout=5).check_server()

    def capabilities(self) -> Dict[str, Any]:
        """Modalities supported by the resolved workflow.

        Workflows that carry a ``__INPUT_IMAGE__`` placeholder accept exactly
        one reference image (the Ideogram 4.6 edit template); everything else
        is text-to-image only.
        """
        caps: Dict[str, Any] = {
            "modalities": ["text"],
            "max_reference_images": 0,
        }
        # Describe the PROVIDER, not just the default workflow: as long as
        # the catalog contains an edit workflow, the tool schema must expose
        # image_url so the agent can route edits (the generate() call picks
        # the edit template at resolve time).
        try:
            for model_id, spec in _workflow_catalog().items():
                workflow = read_workflow(str(spec.get("path")))
                if find_placeholders(workflow).get("input_image"):
                    caps["modalities"] = ["text", "image"]
                    caps["max_reference_images"] = 1
                    break
        except Exception:  # not resolvable -> plain text-to-image
            pass
        return caps

    def list_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": model_id,
                "display": meta.get("display", model_id),
                "speed": meta.get("speed", "local"),
                "strengths": meta.get("strengths", "ComfyUI workflow"),
                "price": "local",
            }
            for model_id, meta in _workflow_catalog().items()
        ]

    def default_model(self) -> Optional[str]:
        try:
            model_id, _ = _resolve_model()
            return model_id
        except KeyError:
            return None

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "ComfyUI (local)",
            "badge": "free · local",
            "tag": "Text-to-image via a local ComfyUI server (Z-Image Turbo, Krea 2, Qwen-Image 2.1, Ideogram 4, Flux, SDXL)",
            "env_vars": [
                {
                    "key": "COMFYUI_HOST",
                    "prompt": "ComfyUI server URL (default http://127.0.0.1:8188)",
                    "url": "https://github.com/comfyanonymous/ComfyUI",
                },
            ],
        }

    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        aspect = resolve_aspect_ratio(aspect_ratio)

        try:
            requested = str(kwargs.get("model")).strip() if kwargs.get("model") else None
            # Edit routing: an image reference without an explicit workflow
            # picks the bundled edit template when one exists in the catalog.
            if not requested and (kwargs.get("image_url") or kwargs.get("reference_image_urls")):
                edit_ids = [
                    mid for mid, spec in _workflow_catalog().items()
                    if spec.get("input_image")
                ]
                if edit_ids:
                    requested = sorted(edit_ids)[0]
            model_id, spec = _resolve_model(requested)
        except KeyError as exc:
            return error_response(
                error=str(exc),
                error_type="config_error",
                provider=self.name,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        if not prompt or not str(prompt).strip():
            return error_response(
                error="Prompt is required",
                error_type="validation_error",
                provider=self.name,
                model=model_id,
                prompt=prompt or "",
                aspect_ratio=aspect,
            )

        host = _comfy_host()
        client = ComfyUIClient(host, _comfy_api_key(), timeout=_comfy_timeout())
        if not client.check_server():
            return error_response(
                error=f"ComfyUI server not reachable at {host}",
                error_type="backend_unavailable",
                provider=self.name,
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        try:
            workflow = read_workflow(str(spec.get("path")))
        except Exception as exc:
            return error_response(
                error=f"Failed to load ComfyUI workflow: {exc}",
                error_type="config_error",
                provider=self.name,
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        # Re-infer if the cached spec lacks a prompt target (defensive), then
        # let literal __PROMPT__/__INPUT_IMAGE__ placeholders take priority
        # over class-based discovery (which remains the fallback).
        if not spec.get("prompt"):
            spec = {**spec, **infer_workflow_spec(workflow)}
        spec = apply_placeholders_to_spec(spec, workflow)
        is_edit = bool(spec.get("input_image"))
        if is_edit and not kwargs.get("image_url"):
            return error_response(
                error=(
                    f"Workflow {model_id} is an image-edit template: pass "
                    "image_url with a reference image"
                ),
                error_type="validation_error",
                provider=self.name,
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        # ResolutionSelector workflows compute their own canvas size; inject
        # the aspect preset instead of pixel width/height. Never inject size
        # in edit mode — the reference image fixes the dimensions.
        if has_resolution_selector(workflow) or is_edit:
            workflow = inject_aspect_preset(workflow, aspect)
        # width/height below are the aspect_to_size echo for the response
        # extras (the actual canvas comes from the selector / reference image).
        width, height = aspect_to_size(aspect, int(spec.get("base_size", 1024)))

        render_prompt = str(prompt).strip()
        if spec.get("caption_template"):
            cap = _caption_config()
            if not cap["base_url"] or not cap["model"]:
                return error_response(
                    error=(
                        f"Workflow {model_id} needs a caption LLM: set "
                        "image_gen.comfyui.caption.base_url and .model"
                    ),
                    error_type="config_error",
                    provider=self.name,
                    model=model_id,
                    prompt=prompt,
                    aspect_ratio=aspect,
                )
            try:
                render_prompt = generate_caption(
                    Path(spec["caption_template"]).read_text(encoding="utf-8"),
                    idea=render_prompt,
                    ratio=aspect_string(width, height),
                    base_url=cap["base_url"],
                    model=cap["model"],
                    api_key=cap["api_key"],
                    extra_headers=cap["headers"],
                )
            except Exception as exc:
                return error_response(
                    error=f"Caption generation failed: {exc}",
                    error_type="api_error",
                    provider=self.name,
                    model=model_id,
                    prompt=prompt,
                    aspect_ratio=aspect,
                )
        # Edit mode: prepare (EXIF-orient + 2 MP / 32px cap) and upload the
        # reference image, then fill the __INPUT_IMAGE__ placeholder with the
        # server-side name. Placeholder injection takes priority; class-based
        # discovery remains the fallback for prompt/image targets without
        # placeholders (handled by inject_workflow below).
        uploaded_name: Optional[str] = None
        if is_edit:
            image_source = str(kwargs.get("image_url") or "").strip()
            try:
                prepared_path = prepare_input_image(image_source)
                uploaded_name = client.upload_image(prepared_path)
            except (ComfyUIError, OSError, ValueError) as exc:
                return error_response(
                    error=f"Failed to upload reference image: {exc}",
                    error_type="api_error",
                    provider=self.name,
                    model=model_id,
                    prompt=prompt,
                    aspect_ratio=aspect,
                )
        try:
            # Placeholder pass first: __PROMPT__/__INPUT_IMAGE__ take priority
            # over class-based discovery. When the placeholder targets exist,
            # the class pass below rewrites the same value idempotently (same
            # node, same field); when they do not, the class pass is the only
            # writer. Either way, seeds always come from the class pass.
            prepared = inject_placeholders(
                workflow,
                prompt=render_prompt,
                input_image=uploaded_name,
            )
            class_spec = {k: v for k, v in spec.items() if k != "input_image"}
            prepared = inject_workflow(
                prepared,
                prompt=render_prompt,
                width=width,
                height=height,
                seed=kwargs.get("seed"),
                spec=class_spec,
                negative_prompt=str(kwargs.get("negative_prompt") or ""),
            )
        except Exception as exc:
            return error_response(
                error=f"Failed to prepare ComfyUI workflow: {exc}",
                error_type="validation_error",
                provider=self.name,
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        try:
            prompt_id = client.submit(prepared)
            result = client.poll(prompt_id)
            filename, subfolder, file_type = first_output_image(result)
            image_bytes = client.download_image(filename, subfolder=subfolder, file_type=file_type)
        except ComfyUIError as exc:
            return error_response(
                error=str(exc),
                error_type="api_error",
                provider=self.name,
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )
        except Exception as exc:
            return error_response(
                error=f"ComfyUI generation failed: {exc}",
                error_type="provider_error",
                provider=self.name,
                model=model_id,
                prompt=prompt,
                aspect_ratio=aspect,
            )

        # Save into Hermes's image cache and return the ABSOLUTE PATH. Hermes's
        # delivery layer emits a `MEDIA:<abs-path>` tag for local files, which
        # the webui renders inline; a markdown `![](path)` would show as raw text.
        # core exposes no bytes-level image saver, but provider_media.save_bytes
        # writes into the same cache/generated/images tree as save_b64_image.
        from agent import provider_media

        out_path = provider_media.save_bytes(
            f"{provider_media.GENERATED_SUBDIR}/images",
            image_bytes,
            prefix=f"comfyui_{model_id}_{prompt_id[:8]}",
            extension="png",
        )

        return success_response(
            image=str(out_path),
            model=model_id,
            prompt=prompt,
            aspect_ratio=aspect,
            provider=self.name,
            extra={
                "workflow": spec.get("workflow") or model_id,
                "comfy_prompt_id": prompt_id,
                "width": width,
                "height": height,
                "host": host,
            },
        )


def register(ctx) -> None:
    """Plugin entry point — called once at load time."""
    ctx.register_image_gen_provider(ComfyUIImageGenProvider())
