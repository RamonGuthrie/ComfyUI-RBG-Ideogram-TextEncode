# ComfyUI-RBG-Ideogram-TextEncode

**The ease-of-use encoder for Ideogram 4.6 — a quality-of-life node that replaces the default multi-node encode chain and returns verified, budget-safe conditioning plus a matching empty latent.**

<img alt="RBG Ideogram 4.6 Text Encode — a quality-of-life ComfyUI node for Ideogram 4.6" src="docs/assets/readme/project-banner-light.svg#gh-light-mode-only" width="100%">
<img alt="RBG Ideogram 4.6 Text Encode — a quality-of-life ComfyUI node for Ideogram 4.6" src="docs/assets/readme/project-banner-dark.svg#gh-dark-mode-only" width="100%">

`RBGIdeogram46TextEncode` (display name **RBG Ideogram 4.6 Text Encode**, category `RBG Suite/Ideogram 4.6`) is built around ease of use. Instead of wiring a separate LoRA loader, Magic Prompt, a caption switch, CLIP Text Encode, reference-latent handling and latent setup, you connect your prompt, references and models to one node and get everything the sampler and scheduler need back. Under the hood it:

- sizes reference images against the model's 20,480-token reference budget,
- can expand a plain prompt into Ideogram JSON with the Magic Prompt LoRA,
- checks and repairs that JSON against Ideogram's caption rules before sampling,
- adds per-token prompt weighting without an extra node pack,
- and returns the resolved `width`, `height` and an empty latent for the canvas.

It lives in [RBG Suite](#related-nodes-and-licence) and needs only ComfyUI itself — no extra Python packages. **First time here?** Jump to [Quick start](#quick-start), or head to [Before and after](#before-and-after) to see what it replaces.

## Contents

- **Overview:** [Before and after](#before-and-after) · [What it does](#what-it-does) · [Key features](#key-features)
- **Get started:** [Requirements](#requirements) · [Installation](#installation) · [Quick start](#quick-start)
- **Reference:** [Prompt weighting](#prompt-weighting) · [Ideogram JSON captions](#ideogram-json-captions) · [Limits and behaviour](#limits-and-behaviour) · [Troubleshooting](#troubleshooting) · [Related nodes and licence](#related-nodes-and-licence)

## Before and after

The point of this node is quality of life: fewer nodes to wire, fewer settings to remember and less that can go wrong between typing a prompt and sampling. The two screenshots below are the author's Ideogram 4.6 image-edit workflow before and after swapping in the node.

> **23 → 19 nodes** in the workflow · **6 → 1** in the encode chain.  
> The prompt, input images, guider, sampler, scheduler and Snapback settings are the same in both; only the encoding chain changed.

**Before — default Ideogram 4.6 edit graph (Higher node count)**

![Default Ideogram 4.6 image-edit workflow with 23 nodes: a separate Magic prompt LoRA loader, Load CLIP, Ideogram 4.6 Magic Prompt, a caption switch, CLIP Text Encode, Set Reference Multi-Latent, reference resizing and the sampling group](docs/assets/readme/workflow-before.png)

**After — with RBG Ideogram 4.6 Text Encode (Lower node count)**

![Simplified Ideogram 4.6 image-edit workflow with 19 nodes: one RBG Ideogram 4.6 Text Encode node takes the CLIP, model, VAE, prompt and references and feeds the guider, scheduler, sampler, VAE Decode and Snapback](docs/assets/readme/workflow-after.png)

What changed inside the graph:

| In the default edit graph | With RBG Ideogram 4.6 Text Encode |
|---|---|
| Separate "Magic prompt LoRA (text encoder only)" loader wired onto the CLIP | The Magic Prompt LoRA is picked inside the node and applied only to a temporary CLIP clone, so the LoRA loader node disappears and your base CLIP stays clean. |
| `Ideogram 4.6 Magic Prompt`, a caption switch node and a separate boolean toggle in the input group | Magic Prompt is built in, with `on` / `off`, seed, `max_length`, `temperature`, `top_k` and `top_p` on the node. The boolean toggle and caption switch nodes are no longer needed. |
| `CLIP Text Encode (no LoRA)` | Encoding happens inside the node, after caption verification, prefix insertion and optional prompt weighting. |
| `Set Reference Multi-Latent` and manual reference resizing | Reference images plug straight into `image_1`, `image_2`, …; `reference resolution` sizes them and the node appends their latents to the conditioning. In the new graph `Resize Image/Mask` is bypassed. |
| Hand-set width and height on the scheduler plus a separate empty-latent node | `width`, `height` and `latent` are produced together from `canvas size` and wired straight to `Ideogram 4 Scheduler` and `Sampler Custom Advanced`. |
| `Preview as Text` to read the caption | Optional: wire `caption` and `info` to `Preview as Text` to see the final JSON and a one-line token/canvas/verdict report. |

## What it does

In a normal Ideogram 4.6 graph, the text encoder has to produce more than a conditioning tensor: the sampler also needs an empty latent of the right shape, the scheduler needs the same width and height, and the guidance path needs the model. This node returns all of that together, and keeps reference images, output canvas and caption in one place. The generated overview below distils the simplified flow; the real before/after graphs are shown [above](#before-and-after).

![Workflow overview: inputs feed the RBG Ideogram 4.6 Text Encode node, which feeds a Basic Guider and Ideogram 4 Scheduler, which feed sampling and decoding](docs/assets/readme/workflow-overview-light.svg#gh-light-mode-only)
![Workflow overview: inputs feed the RBG Ideogram 4.6 Text Encode node, which feeds a Basic Guider and Ideogram 4 Scheduler, which feed sampling and decoding](docs/assets/readme/workflow-overview-dark.svg#gh-dark-mode-only)

1. **Reference sizing** — every connected reference image is planned against the reference token budget and the model's resolution limits.
2. **Canvas resolution** — the output size is chosen independently of the reference images.
3. **Magic Prompt** — plain prompts can be expanded into Ideogram JSON using the Magic Prompt LoRA on a temporary CLIP clone.
4. **Caption verification** — the caption is checked against Ideogram's official rules and, optionally, repaired or annotated with lint hints.
5. **Prefix** — an optional trigger word is added after expansion and verification, so neither can alter it.
6. **Encoding** — the final caption is encoded with the base CLIP, with optional prompt weighting applied through a model patch.
7. **Outputs** — reference latents are appended to the conditioning, and an empty 128-channel latent is built at the resolved canvas size.

## Key features

- **One node instead of an encode chain** — replaces the separate LoRA loader, Magic Prompt, caption switch, CLIP Text Encode and Set Reference Multi-Latent setup. Returns `positive`, `model`, `latent`, `width` and `height` from one place, plus `caption` and `info` for inspection and `reference` for Snapback chains.
- **Built-in Magic Prompt** — expands plain prompts into structured Ideogram JSON. It uses the core `Ideogram 4.6 Magic Prompt` logic with the LoRA applied only to a temporary CLIP clone; your base CLIP is never modified and no separate text-encoder LoRA loader is needed. Already-JSON prompts are detected and skip expansion automatically.
- **Sturdier edit prompts** — when references are connected, the node asks the Magic Prompt for an edit caption and retries with the next seed (up to 3 attempts) if the LLM returns an unexpected shape, instead of failing the run.
- **JSON CaptionVerifier with auto-repair** — fixes broken JSON and structural details (key order, bounding boxes, colour palettes, stray keys), then reports whether Ideogram's own verifier would still raise, plus quality lint hints. It never invents content.
- **Token-budget-aware reference sizing** — four modes, including `auto-fit (token budget)` (the default), which proportionally fits all references into a configurable cap under the 20,480 hard limit, and `keep resolution (original pixels)`, which refuses to downscale and raises a clear error instead.
- **Decoupled output canvas** — match `image_1` at a target megapixel count or at its original size, pick from 24 curated presets from 1.0 to 4.2 MP, or type a custom width and height. The node snaps to the model's grid and enforces its limits for you.
- **Built-in prompt weighting** — `(word:1.5)`, `(word:0.5)`, `(word:-1)` in plain text and JSON captions, plus ComfyUI-style `((word))` and `[cat|fox]` blends in plain text. Weights are applied at the attention layers through a model patcher wrapper, matched per batch row.
- **Trigger word friendly** — the prefix is added last; for JSON captions it is placed inside `high_level_description` or `high_level_instruction` so the JSON stays valid.
- **Readable diagnostics** — the `info` output summarises reference and text token use, canvas size, Magic Prompt seed, weighting status and the caption verdict, so it can sit next to a `Preview as Text` node; warnings are also logged to the console.

## Requirements

| Requirement | Details | Example file from the edit workflow |
|---|---|---|
| ComfyUI | **v0.48.0 or newer**, with `comfy_extras/nodes_ideogram4.py` (the core Ideogram 4 scheduler, Magic Prompt and Snapback nodes). The source message names v0.48.0+ when Magic Prompt is used. | — |
| Python packages | None beyond what ComfyUI already ships. The node uses `torch` and ComfyUI's own modules only. | — |
| Base CLIP | Qwen3-VL-8B loaded with CLIP type `ideogram4`, **without** the Magic Prompt LoRA. Connect it to `clip`. | `qwen3vl_8b_int8_convrot.safetensors` in `models/text_encoders` |
| Diffusion model | An Ideogram 4 / 4.6 model. Connect it to `model`; it is required when prompt weighting has weighted markup to apply and is passed through unchanged otherwise. | `ideogram_4.6_int8_convrot.safetensors` in `models/diffusion_models` |
| VAE | Flux 2 VAE. Connect it to `vae`; it is **required whenever reference images are connected** and is used to encode them into reference latents. | `flux2-vae.safetensors` in `models/vae` (320.6 MB) |
| Magic Prompt LoRA | A Magic Prompt LoRA in `models/loras`, needed when Magic Prompt is on. The default option is chosen from LoRA files whose name contains both `magic_prompt` and `ideogram`. If set to `None`, Magic Prompt falls back to the base CLIP and logs a warning. | `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` |

> [!NOTE]
> Exact file names depend on which quantisation and repackaging of the Ideogram 4.6 models you use; the names on the right are the ones shown in the workflow screenshots above. No extra dependency file is required; the pack is pure Python using ComfyUI's V3 node API.

## 📥 Installation



1. Clone this repository into your ComfyUI `custom_nodes` directory, keeping the folder name `ComfyUI-RBG-Ideogram-TextEncode`:

   ```text
   git clone https://github.com/RamonGuthrie/ComfyUI-RBG-Ideogram-TextEncode.git
   ```

   Run the command from `ComfyUI/custom_nodes`.

2. Restart ComfyUI. There are no Python packages to install.
3. Add **RBG Ideogram 4.6 Text Encode** from the node menu. It is listed under **RBG Suite → Ideogram 4.6** and is also findable by searching `ideogram 4.6`, `ideogram text encode`, `magic prompt` or `caption verifier`.

If you use the rest of the RBG Suite, keep this folder alongside the other `ComfyUI-RBG-*` folders in `custom_nodes`; nothing else from the suite is required for this node to load.

## Quick start

![Four quick-start steps: install the node, load Ideogram 4.6 models, wire the outputs, run a first prompt](docs/assets/readme/quick-start-light.svg#gh-light-mode-only)
![Four quick-start steps: install the node, load Ideogram 4.6 models, wire the outputs, run a first prompt](docs/assets/readme/quick-start-dark.svg#gh-dark-mode-only)

### 1. Add the node and connect the basics

- Connect the base CLIP (type `ideogram4`) to `clip`.
- Connect your Ideogram 4.6 model to `model` and `flux2-vae.safetensors` to `vae`.
- Type a prompt into `prompt`. Leave **magic prompt** on, **canvas size** on `match image_1 (set MP)` and **caption verification** on `auto-repair & verify`.

### 2. Wire the outputs

```mermaid
flowchart LR
    CLIP["Load CLIP<br/>(type ideogram4)"] --> ENC["RBG Ideogram 4.6 Text Encode"]
    PROMPT["Prompt / edit instruction / JSON"] --> ENC
    MODEL["Ideogram 4.6 model"] --> ENC
    VAE["Flux 2 VAE"] --> ENC
    IMAGES["Reference images (optional)"] --> ENC

    ENC -- positive --> GUIDER["Basic Guider"]
    ENC -- model --> GUIDER
    ENC -- width, height --> SCHED["Ideogram 4 Scheduler"]
    ENC -- latent --> SAMPLER["Sampler Custom Advanced"]
    GUIDER --> SAMPLER
    SCHED -- sigmas --> SAMPLER
    SAMPLER --> DECODE["VAE Decode"]
    VAE --> DECODE
    DECODE --> OUT["Image"]
    DECODE -. optional .-> SNAP["Ideogram 4.6 Snapback"]
```

| Node | Socket | Connect from |
|---|---|---|
| **Basic Guider** | `model` | this node's `model` |
| **Basic Guider** | `conditioning` | this node's `positive` |
| **Ideogram 4 Scheduler** | `width`, `height` | this node's `width` and `height` |
| **Sampler Custom Advanced** | `latent_image` | this node's `latent` |
| **Sampler Custom Advanced** | `guider` | Basic Guider output |
| **Sampler Custom Advanced** | `sigmas` | Ideogram 4 Scheduler output |
| **Sampler Custom Advanced** | `noise`, `sampler` | e.g. `Random Noise` and `KSamplerSelect` |
| **VAE Decode** | `samples` | Sampler Custom Advanced `output` |
| **VAE Decode** | `vae` | your Flux 2 VAE loader |
| **Ideogram 4.6 Snapback** (optional) | `reference` | your original `LoadImage` (see note below) |

The core **Ideogram 4 Scheduler** tooltips list the Ideogram 4.6 values: `steps` 12, `mu` 1.25, `std` 2.25, `alpha` 0.25.

> [!NOTE]
> **Snapback:** the `reference` output is `image_1` exactly as the VAE saw it. Core Snapback resizes its output to this size; if you use the RBG Snapback node instead, wire your original `LoadImage` directly to it.

## Prompt weighting

Set `prompt_weight` to `on` and connect `model`. Weights are parsed from the caption, mapped onto real token positions, and applied during sampling by a wrapper attached to the model patcher: weights below 1.0 scale the attention value vectors, weights above 1.0 add a bias to the attention logits. `weight_strength` scales all of them together.

### Syntax

| Syntax | Works in | Effect |
|---|---|---|
| `(word:1.5)` | plain text and JSON | Emphasise "word". |
| `(word:0.5)` | plain text and JSON | De-emphasise "word". |
| `(word:-1)` | plain text and JSON | Negative weight inside the positive prompt. |
| `(word)` or `((word))` | plain text only | ComfyUI-style weighting. |
| `[cat\|fox]` | plain text only | Blend: expands into separate prompt branches, one per option. |
| `[cat\|fox:1.2]` | plain text only | Blend where a weight applies to an option. |
| `\(` and `\)` | plain text only | Literal brackets. |

### Mode differences

- **With `prompt_weight` off**, the caption is tokenised exactly as written — brackets are never interpreted.
- **In JSON captions**, only the explicit `(phrase:number)` form is markup; any other brackets stay literal text.
- **In plain-text prompts**, both explicit weights and ComfyUI-style markup are interpreted.

### Caveats

- `model` must be connected whenever weighted markup is present, otherwise the node stops with a clear error.
- `[a|b]` blends need **magic prompt off**. With Magic Prompt on, the node warns that blending requires it off. Each expansion multiplies the branches; more than 8 branches logs a warning because each branch adds a sampler pass.
- With Magic Prompt on, your weighted phrases are stripped before expansion and re-applied to the resulting caption afterwards. If Magic Prompt rewrites or omits a phrase, that weight is not applied and a warning names the phrase.
- If a phrase cannot be aligned to token positions, the weight is skipped and reported in `info` notes and the console — never silently.
- The patching mechanism identifies each prompt's context row by cosine similarity, so weighted and unweighted rows in the same batch keep their own weights.

## Ideogram JSON captions

The node understands two JSON caption shapes: text-to-image and edit. With `caption_verification` on `auto-repair & verify` (the default), a caption is checked, fixed where it can be fixed deterministically, and summarised in `info`; `verify only (warn)` reports without changing anything; `off` sends the caption untouched.

### Text-to-image caption

```json
{
  "high_level_description": "A red ceramic teapot on a white marble kitchen counter in soft morning light.",
  "style_description": {
    "aesthetics": "clean, minimal, calm",
    "lighting": "soft window light from the left",
    "photo": "50mm lens, shallow depth of field",
    "medium": "photograph",
    "color_palette": ["#B93A2B", "#F4F1EC", "#2E2A27"]
  },
  "compositional_deconstruction": {
    "background": "A bright kitchen with a white marble counter and a plain warm-grey wall.",
    "elements": [
      {
        "type": "obj",
        "bbox": [360, 280, 760, 680],
        "desc": "A red ceramic teapot, centred on the counter, with a short spout pointing left.",
        "color_palette": ["#B93A2B"]
      }
    ]
  }
}
```

- Top-level key order is `high_level_description`, `style_description`, `compositional_deconstruction`. `high_level_description` and `style_description` may be omitted; `compositional_deconstruction` is required.
- `style_description` uses either `photo` or `art_style`, never both. Both shapes are `aesthetics`, `lighting`, the medium field, then `medium`, then an optional `color_palette` (up to 16 colours). When a style block exists, all non-optional keys should be present.
- Each element is `type` (`obj` or `text`), optional `bbox`, optional `text` (for `text` elements), `desc`, optional `color_palette` (up to 5 colours).
- `bbox` values are integers `[ymin, xmin, ymax, xmax]` in a 0–1000 coordinate space.

### Edit caption

```json
{
  "instruction_caption": {
    "high_level_instruction": "Change the jacket in image 1 from blue to red while keeping everything else the same.",
    "content_change_instructions": [
      {
        "type": "object_reference:object_modify",
        "desc": "The jacket becomes bright red; its shape and the lighting on it stay unchanged."
      }
    ],
    "content_that_stay_the_same": [
      {
        "type": "background_reference",
        "desc": "The street background from image 1 stays unchanged."
      }
    ],
    "style_change_instructions": [],
    "style_that_stay_the_same": [
      {
        "type": "style_reference",
        "desc": "Keep the original photographic style and lighting."
      }
    ]
  }
}
```

The keys must appear in the order `high_level_instruction`, `content_change_instructions`, `content_that_stay_the_same`, `style_change_instructions`, `style_that_stay_the_same`. Every list entry is `{ "type": "...", "desc": "..." }`. The node knows the trained instruction types, such as `object_add`, `object_remove`, `text_reference:text_modify`, `background_removal`, `spot_change` and `general_edits`, and flags unknown ones.

### What `auto-repair & verify` can fix

Repairs are deterministic and never add creative content:

- **Broken JSON** — strips `<think>` blocks, markdown code fences and surrounding prose; fixes trailing commas, single quotes, Python literals (`True`, `False`, `None`), missing commas and a caption cut off mid-object.
- **Structure** — puts keys into canonical order, removes unexpected keys, wraps bare edit keys in `instruction_caption`, normalises `object`/`subject` to `obj`, promotes an `obj` element with non-empty `text` to `text`, drops empty or duplicate edit entries, and adds missing style fields as empty strings.
- **Bounding boxes** — scales values that look normalised (0–1) to 0–1000, clamps out-of-range values, rounds floats and swaps reversed coordinates.
- **Colour palettes** — uppercases and validates `#RRGGBB` values and trims to the maximum length.

After repair (or in verify-only mode) the node runs a port of Ideogram's official caption-verifier rules and reports anything that would still fail, followed by `Lint:` hints. Lint never changes the caption; it points out things such as hedging words, a missing `image N` reference, more than three changes in one edit, change and keep entries that describe the same thing, very short or very long descriptions, tiny or overlapping boxes, mixed boxed and unboxed layouts, and empty style fields.

## Limits and behaviour

| Limit | Value |
|---|---|
| Reference tokens per run | 20,480 hard limit; default `auto-fit` budget 16,384. One token = one 32×32 px tile. |
| Text tokens | 2,048; the node warns in `info` when the prompt exceeds it and trailing tokens may be truncated. |
| Canvas minimum side | 256 px |
| Canvas maximum side | 8,192 px |
| Canvas maximum area | 4096×4096 px (16.78 MP) |
| Aspect ratio | 6:1 either way |
| Reference grid | 32 px (snapped); exact-resolution mode is left untouched and may be trimmed by the VAE down to a multiple of 16 px |
| Output latent | 128 channels, downscale 16; output widths and heights are snapped to 16 px in original-size mode and 32 px otherwise |
| Reference slots | 32 (`image_1` … `image_32`) |
| Batch size | 1–64 |
| Canvas VRAM warning | Above 4.5 MP the node warns that the canvas may exceed 12–16 GB VRAM |

Behaviour worth knowing:

- **JSON input with Magic Prompt on:** expansion is skipped automatically and the JSON goes straight to verification.
- **Magic Prompt with `magic_prompt_lora = None`:** runs on the base CLIP and logs a warning; generation quality of the expansion is not guaranteed in that mode.
- **Edit Magic Prompt retries:** the node retries up to 3 seeds (`seed`, `seed + 1`, `seed + 2`) when the model answer lacks a recognisable edit instruction, then fails with a message including the last answer.
- **References with RGBA:** alpha is dropped without compositing, with a warning in `info`.
- **`keep resolution (original pixels)` plus `match image_1 (original size)`:** if `image_1` is not a multiple of 16 px, the canvas cannot match it exactly; the node notes this and suggests resizing back with Snapback.

> [!NOTE]
> **Workflow screenshots only:** the before/after screenshots in [Before and after](#before-and-after) come from the author's Ideogram 4.6 image-edit workflow during testing stage.

## Troubleshooting

- Reference images need a VAE. Connect your Flux 2 VAE to `vae`.
- Prompt weighting needs a model when weighted markup is present. Connect the Ideogram model or turn `prompt_weight` off.
- If Magic Prompt is unavailable, update ComfyUI to v0.48.0 or newer. You can also turn `magic_prompt` off.
- If Magic Prompt has no LoRA selected, choose one in `magic_prompt_lora`; it can also run with the base CLIP.
- If reference sizing or canvas limits are exceeded, use `auto-fit (token budget)` or choose a smaller canvas. See [Limits and behaviour](#limits-and-behaviour).

## Related nodes and licence

- **ComfyUI core:** `Ideogram4Scheduler`, `Ideogram46MagicPrompt` (wrapped internally when Magic Prompt is on) and `Ideogram46Snapback` in `comfy_extras/nodes_ideogram4.py`.
- **RBG Suite:** this node is part of the author's RBG Suite of ComfyUI custom nodes. `ComfyUI-RBG-Snapback` is the companion Snapback node referenced in the `reference` output tooltip.
- **Licence:** GPL-3.0-or-later, as declared by the `SPDX-License-Identifier` headers in `__init__.py`, `rbg_caption_tools.py` and `rbg_prompt_weight.py`.

---

*This README documents the behaviour implemented in `__init__.py`, `rbg_caption_tools.py` and `rbg_prompt_weight.py`. If the node and this page disagree, the source is the source of truth — please open an issue with the `info` output attached.*

[Back to top ↑](#comfyui-rbg-ideogram-textencode)
