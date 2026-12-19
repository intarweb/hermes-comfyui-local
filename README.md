# hermes-comfyui-local

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) **image-gen backend
provider** for a local [ComfyUI](https://github.com/comfyanonymous/ComfyUI) server.
It registers a single `comfyui` backend so Hermes's native `image_generate` tool
renders through your own ComfyUI — no cloud image API, no per-image cost.

This is a **backend provider only**: no agent tools, no `pre_llm_call` hook, no
`*_manage` tools, no bundled skill. Image generation stays on the native tool
path, which keeps the model from trying to drive ComfyUI by hand.

## Install

Requires Hermes Agent 0.15.1+ and a reachable ComfyUI server.

```bash
curl -fsSL https://raw.githubusercontent.com/intarweb/hermes-comfyui-local/main/install.sh | bash
hermes gateway restart
```

Manual:

```bash
mkdir -p ~/.hermes/plugins/image_gen
git clone https://github.com/intarweb/hermes-comfyui-local.git \
  ~/.hermes/plugins/image_gen/comfyui-local
hermes plugins enable image_gen/comfyui-local
hermes gateway restart
```

## Configure

In `~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - image_gen/comfyui-local

image_gen:
  provider: comfyui          # select this backend
  comfyui:
    host: http://127.0.0.1:8188   # your ComfyUI server, used VERBATIM
    workflow: z_image_turbo_txt2img   # optional; default is z_image_turbo_txt2img
    api_key: ""                   # optional
    timeout: 600                  # seconds
    caption:                      # only needed for caption-driven workflows (Ideogram 4)
      base_url: http://bifrost:8080/v1   # any OpenAI-compatible endpoint
      model: vllm/main-model
      api_key: ${OPENAI_API_KEY}         # falls back to OPENAI_API_KEY
      headers:                           # optional extra request headers
        x-bf-passthrough-extra-params: "true"
```

Every field can be overridden by an environment variable (precedence:
**env > `image_gen.comfyui.*` > default**):

| var | meaning |
|---|---|
| `COMFYUI_HOST` (or `COMFY_HOST`) | ComfyUI server URL |
| `COMFYUI_API_KEY` (or `COMFY_CLOUD_API_KEY`) | optional API key (sent as `X-API-Key`) |
| `COMFYUI_IMAGE_WORKFLOW` | workflow id to use |
| `COMFYUI_CAPTION_BASE_URL` / `_MODEL` / `_API_KEY` | caption LLM for caption-driven workflows |

> **The host is used exactly as configured.** This plugin never inspects
> `/system_stats` argv to "discover" a launch port — ComfyUI may report an
> internal port (e.g. `18188`) there while only being reachable on the published
> port (`8188`), and trusting it sends requests to a dead port.

## Bundled workflows

Clean, comment-free API-format graphs in [`workflows/`](workflows):

| id | model | notes |
|---|---|---|
| `z_image_turbo_txt2img` | Z-Image Turbo (int8) | **default** · 8 steps, ~7 s/image on an RTX 3090 |
| `krea2_turbo_txt2img` | Krea 2 Turbo (int8) | photoreal, ~12 s · Krea 2 Community License |
| `qwen_image_2_1_txt2img` | Qwen-Image 2.1 (int8) | strong prompt adherence, ~18 s |
| `ideogram4_txt2img` | Ideogram 4 (int8) | best text/typography, ~40 s · needs `caption:` |
| `ideogram46_t2i` | Ideogram 4.6 Dev (int8) | text/typography + edits, magic prompt in-graph, ~30-45 s · no `caption:` needed |
| `ideogram46_edit` | Ideogram 4.6 Dev (int8) | image editing via `image_url` (EXIF-aware, 2 MP cap, snapback keeps untouched pixels) |
| `flux_dev_txt2img` | Flux Dev (`UNETLoader` + `flux1-dev`) | legacy |
| `sdxl_txt2img` | SDXL (`CheckpointLoaderSimple`) | needs an SDXL checkpoint |
| `sd15_txt2img` | SD 1.5 | smallest / fastest |

Model files are the Comfy-Org repackages (`Comfy-Org/z_image_turbo`, `Comfy-Org/Krea-2`,
`Comfy-Org/Qwen-Image-2.1`, `Comfy-Org/Ideogram-4`); Ideogram 4 reuses Qwen-Image 2.1's
`qwen3vl_8b_int8_convrot` text encoder and needs ComfyUI v0.36+.

**Caption-driven workflows.** Ideogram 4 renders from a structured JSON caption,
not free text; a thin prompt comes back as a "blocked" placeholder image. A
workflow with a sidecar `<stem>.caption.txt` (system prompt, a `[USER]` marker,
then `{{ratio}}` / `{{original_prompt}}` placeholders) is expanded through the
`caption:` LLM before submission. `ideogram4_txt2img.caption.txt` is ComfyUI's
official Ideogram 4 caption template (MIT, from `Comfy-Org/workflow_templates`).

Drop your own API-format workflows in
`~/.hermes/image_gen/comfyui/workflows/*.json` and select by filename stem. The
plugin discovers the prompt / negative / latent-size / seed nodes automatically
(`CLIPTextEncode`/`TextEncodeQwenImage21`, `EmptyLatentImage`/`EmptySD3LatentImage`/
`EmptyFlux2LatentImage`/`Ideogram4Scheduler`, `KSampler`/`RandomNoise`) and injects prompt, width/height, and seed at generate time.

### Authoring note

ComfyUI's `/prompt` treats every top-level key as a node and rejects any without
a `class_type` (`"node missing class_type property"`). This plugin strips such
keys (e.g. `_comment`) before submitting, so annotated workflows still run — but
the bundled ones ship comment-free regardless.

## How an image reaches you

`generate()` downloads the PNG to Hermes's image cache
(`$HERMES_HOME/cache/images/`) and returns its **absolute path**. Hermes's
delivery layer emits a `MEDIA:<abs-path>` tag for local files, which the webui and
platform adapters render as inline/native media.

## Development

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest -q            # unit tests mock ComfyUI HTTP + the Hermes runtime; no server needed
```

The ComfyUI HTTP client and workflow injection live in
[`comfyui_client.py`](comfyui_client.py) with no dependency on the Hermes
runtime, so they're testable in isolation; the provider wiring lives in
[`__init__.py`](__init__.py).
