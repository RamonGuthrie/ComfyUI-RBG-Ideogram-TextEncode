# SPDX-License-Identifier: GPL-3.0-or-later

import inspect
import json
import logging
import math
import os
import random
import re

import torch
from typing_extensions import override

import comfy.model_management
import comfy.patcher_extension
import comfy.sd
import comfy.utils
import folder_paths
import node_helpers
from comfy_api.latest import ComfyExtension, io

from . import rbg_caption_tools as ct
from . import rbg_prompt_weight as pw

IDEOGRAM46_MAX_REF_TOKENS = 20480
IDEOGRAM46_MAX_TEXT_TOKENS = 2048
IDEOGRAM46_MAX_AREA = 4096 * 4096
IDEOGRAM46_MAX_SIDE = 8192
IDEOGRAM46_MIN_SIDE = 256
IDEOGRAM46_MAX_RATIO = 6.0
IDEOGRAM46_GRID = 32
IDEOGRAM46_OUT_GRID = 16  # official output granularity (latent is /16)
_KEEP_RES = "keep resolution (original pixels)"
IDEOGRAM46_LATENT_CHANNELS = 128
IDEOGRAM46_LATENT_DOWNSCALE = 16
IDEOGRAM46_MAX_SLOTS = 32
IDEOGRAM46_BBOX_MAX = 1000
IDEOGRAM46_WARN_CANVAS_MP = 4.5
_MAX_SAFE_JS_SEED = (1 << 53) - 1

_WRAPPER_KEY = "rbg_ideogram46_prompt_weight"

_WEIGHT_SYNTAX_RE = pw.WEIGHT_SYNTAX_RE
_BLEND_SYNTAX_RE = pw.BLEND_SYNTAX_RE
_LORA_CACHE: dict = {"key": None, "sd": None}
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
_HEX6_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")

_I2I_KEYS = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)
_I2I_CONTENT_CHANGE_TYPES = {
    "object_reference:object_modify",
    "object_reference:object_move",
    "object_add",
    "object_remove",
    "character_reference:character_modify",
    "character_reference:character_move",
    "character_add",
    "character_remove",
    "text_reference:text_modify",
    "text_reference:text_move",
    "text_add",
    "text_remove",
    "style_reference",
    "perspective_shift",
    "spot_change",
    "background_variation",
    "color_palette",
    "layout_reference",
    "background_removal",
    "ui_change",
    "inpainting",
    "upscale",
    "resolution_changes",
    "aspect_ratio_changes",
    "general_edits",
}
_I2I_CONTENT_SAME_TYPES = {
    "object_reference:object_same",
    "character_reference:character_same",
    "text_reference:text_same",
    "background_reference",
    "layout_reference",
    "style_reference",
}
_I2I_STYLE_CHANGE_TYPES = {
    "style_reference",
    "style_transfer",
    "color_palette",
}
_I2I_STYLE_SAME_TYPES = {
    "style_reference",
    "color_palette",
}

_T2I_TOP_KEYS = ("high_level_description", "style_description", "compositional_deconstruction")
_T2I_PHOTO_STYLE_KEYS = ("aesthetics", "lighting", "photo", "medium", "color_palette")
_T2I_ART_STYLE_KEYS = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
_T2I_ELEMENT_TYPES = {"obj", "text"}

_ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "1:1 — 1024x1024 (1.0 MP)": (1024, 1024),
    "1:1 — 1408x1408 (2.0 MP)": (1408, 1408),
    "1:1 — 2048x2048 (4.2 MP)": (2048, 2048),
    "4:3 — 1152x896 (1.0 MP)": (1152, 896),
    "4:3 — 1664x1248 (2.1 MP)": (1664, 1248),
    "4:3 — 2304x1728 (4.0 MP)": (2304, 1728),
    "3:4 — 896x1152 (1.0 MP)": (896, 1152),
    "3:4 — 1248x1664 (2.1 MP)": (1248, 1664),
    "3:4 — 1728x2304 (4.0 MP)": (1728, 2304),
    "3:2 — 1248x832 (1.0 MP)": (1248, 832),
    "3:2 — 1728x1152 (2.0 MP)": (1728, 1152),
    "3:2 — 2496x1664 (4.2 MP)": (2496, 1664),
    "2:3 — 832x1248 (1.0 MP)": (832, 1248),
    "2:3 — 1152x1728 (2.0 MP)": (1152, 1728),
    "2:3 — 1664x2496 (4.2 MP)": (1664, 2496),
    "16:9 — 1344x768 (1.0 MP)": (1344, 768),
    "16:9 — 1920x1088 (2.1 MP)": (1920, 1088),
    "16:9 — 2560x1440 (3.7 MP)": (2560, 1440),
    "9:16 — 768x1344 (1.0 MP)": (768, 1344),
    "9:16 — 1088x1920 (2.1 MP)": (1088, 1920),
    "9:16 — 1440x2560 (3.7 MP)": (1440, 2560),
    "21:9 — 1536x672 (1.0 MP)": (1536, 672),
    "21:9 — 2176x928 (2.0 MP)": (2176, 928),
    "21:9 — 3072x1312 (4.0 MP)": (3072, 1312),
}


def _slot_index(name: str) -> int:
    match = re.search(r"(\d+)$", name)
    return int(match.group(1)) if match else 0


def _snap_nearest(value: int, grid: int = IDEOGRAM46_GRID, minimum: int = IDEOGRAM46_MIN_SIDE) -> int:
    return max(minimum, round(value / grid) * grid)


def _snap_floor(value: int, grid: int = IDEOGRAM46_GRID, minimum: int = IDEOGRAM46_MIN_SIDE) -> int:
    return max(minimum, (int(value) // grid) * grid)


def _clamp_size_to_spec(w: int, h: int, label: str, strict: bool = False) -> tuple[int, int]:
    ratio = max(w / h, h / w)
    if ratio > IDEOGRAM46_MAX_RATIO:
        raise ValueError(
            f"[RBGIdeogram46TextEncode] {label} aspect ratio {w}x{h} ({ratio:.2f}:1) exceeds "
            f"Ideogram 4.6 Dev's {IDEOGRAM46_MAX_RATIO:.0f}:1 limit."
        )

    if strict:
        if w < IDEOGRAM46_MIN_SIDE or h < IDEOGRAM46_MIN_SIDE:
            raise ValueError(
                f"[RBGIdeogram46TextEncode] {label} dimensions {w}x{h} are below "
                f"Ideogram 4.6 Dev's {IDEOGRAM46_MIN_SIDE} px minimum."
            )
        if max(w, h) > IDEOGRAM46_MAX_SIDE:
            raise ValueError(
                f"[RBGIdeogram46TextEncode] {label} side {max(w, h)} px exceeds "
                f"Ideogram 4.6 Dev's {IDEOGRAM46_MAX_SIDE} px limit."
            )
        if w * h > IDEOGRAM46_MAX_AREA:
            raise ValueError(
                f"[RBGIdeogram46TextEncode] {label} resolution {w}x{h} ({(w * h) / 1e6:.2f} MP) exceeds "
                f"Ideogram 4.6 Dev's 4096x4096 ({IDEOGRAM46_MAX_AREA:,} px / 16.78 MP) limit."
            )
        return w, h

    if max(w, h) > IDEOGRAM46_MAX_SIDE:
        scale = IDEOGRAM46_MAX_SIDE / max(w, h)
        w = _snap_floor(w * scale)
        h = _snap_floor(h * scale)

    if w * h > IDEOGRAM46_MAX_AREA:
        scale = math.sqrt(IDEOGRAM46_MAX_AREA / (w * h))
        w = _snap_floor(w * scale)
        h = _snap_floor(h * scale)

    return w, h


def _ref_tokens(w: int, h: int, exact: bool = False, vae_ratio: int = IDEOGRAM46_LATENT_DOWNSCALE) -> int:
    """Reference tokens for one image. Snapped refs: 1 token per 32x32 tile.
    exact=True (keep resolution): latent is floor(side/ratio) (VAE crops the remainder), then the model
    pads it to a 2x2 patch grid, so tokens = ceil(lw/2) * ceil(lh/2)."""
    if not exact:
        return (w // IDEOGRAM46_GRID) * (h // IDEOGRAM46_GRID)
    lw, lh = w // vae_ratio, h // vae_ratio
    return ((lw + 1) // 2) * ((lh + 1) // 2)


def _plan_reference_sizes(
    raw_sizes: list[tuple[int, int]],
    res_mode: str,
    ref_megapixels: float,
    max_ref_tokens: int,
    max_mp_per_ref: float,
) -> list[tuple[int, int]]:
    if not raw_sizes:
        return []

    if res_mode == _KEEP_RES:
        # Never resample: sizes stay exactly as loaded. Only validate; refuse instead of downscaling.
        for raw_w, raw_h in raw_sizes:
            label = f"Reference ({raw_w}x{raw_h})"
            if min(raw_w, raw_h) < IDEOGRAM46_LATENT_DOWNSCALE * 2:
                raise ValueError(
                    f"[RBGIdeogram46TextEncode] {label} is too small for 'keep resolution' "
                    f"(each side needs at least {IDEOGRAM46_LATENT_DOWNSCALE * 2} px)."
                )
            ratio = max(raw_w / raw_h, raw_h / raw_w)
            if ratio > IDEOGRAM46_MAX_RATIO:
                raise ValueError(
                    f"[RBGIdeogram46TextEncode] {label} aspect ratio ({ratio:.2f}:1) exceeds "
                    f"Ideogram 4.6 Dev's {IDEOGRAM46_MAX_RATIO:.0f}:1 limit; 'keep resolution' never crops or rescales."
                )
        total = sum(_ref_tokens(w, h, exact=True) for w, h in raw_sizes)
        if total > IDEOGRAM46_MAX_REF_TOKENS:
            raise ValueError(
                f"[RBGIdeogram46TextEncode] 'keep resolution' needs about {total:,} reference tokens "
                f"(limit {IDEOGRAM46_MAX_REF_TOKENS:,}; 1 token = 32x32 px). It never rescales, so use "
                "'auto-fit (token budget)' or 'resize (megapixels)', or send a smaller image."
            )
        return [(int(w), int(h)) for w, h in raw_sizes]

    planned: list[tuple[int, int]] = []
    for raw_w, raw_h in raw_sizes:
        if res_mode == "resize (megapixels)":
            scale = math.sqrt((ref_megapixels * 1024.0 * 1024.0) / (raw_w * raw_h))
            tw = _snap_nearest(round(raw_w * scale))
            th = _snap_nearest(round(raw_h * scale))
        elif res_mode == "auto-fit (token budget)":
            raw_mp = (raw_w * raw_h) / (1024.0 * 1024.0)
            if raw_mp > max_mp_per_ref:
                scale = math.sqrt(max_mp_per_ref / raw_mp)
                tw = _snap_nearest(round(raw_w * scale))
                th = _snap_nearest(round(raw_h * scale))
            else:
                tw = _snap_nearest(raw_w)
                th = _snap_nearest(raw_h)
        else:
            tw = _snap_nearest(raw_w)
            th = _snap_nearest(raw_h)

        tw, th = _clamp_size_to_spec(tw, th, f"Reference ({raw_w}x{raw_h})", strict=False)
        planned.append((tw, th))

    def _tokens(sz_list: list[tuple[int, int]]) -> int:
        return sum((w // IDEOGRAM46_GRID) * (h // IDEOGRAM46_GRID) for w, h in sz_list)

    if res_mode == "auto-fit (token budget)":
        budget = min(max_ref_tokens, IDEOGRAM46_MAX_REF_TOKENS)
        total = _tokens(planned)
        if total > budget:
            scale = math.sqrt(budget / total)
            planned = [(_snap_floor(w * scale), _snap_floor(h * scale)) for w, h in planned]
            while _tokens(planned) > budget:
                shrinkable = [
                    (idx, w * h)
                    for idx, (w, h) in enumerate(planned)
                    if w > IDEOGRAM46_MIN_SIDE and h > IDEOGRAM46_MIN_SIDE
                ]
                if not shrinkable:
                    break
                idx_max = max(shrinkable, key=lambda item: item[1])[0]
                cw, ch = planned[idx_max]
                if cw >= ch:
                    nw = max(IDEOGRAM46_MIN_SIDE, cw - IDEOGRAM46_GRID)
                    nh = max(IDEOGRAM46_MIN_SIDE, _snap_nearest(round(ch * (nw / cw))))
                else:
                    nh = max(IDEOGRAM46_MIN_SIDE, ch - IDEOGRAM46_GRID)
                    nw = max(IDEOGRAM46_MIN_SIDE, _snap_nearest(round(cw * (nh / ch))))
                planned[idx_max] = (nw, nh)

    total_tokens = _tokens(planned)
    if total_tokens > IDEOGRAM46_MAX_REF_TOKENS:
        raise ValueError(
            f"[RBGIdeogram46TextEncode] Reference images use {total_tokens:,} tokens, exceeding Ideogram 4.6 Dev's "
            f"{IDEOGRAM46_MAX_REF_TOKENS:,}-token limit (1 token = 32x32 px). "
            "Switch reference resolution to 'auto-fit (token budget)' or lower megapixels."
        )
    if res_mode == "auto-fit (token budget)" and total_tokens > max_ref_tokens:
        raise ValueError(
            f"[RBGIdeogram46TextEncode] Minimum reference sizes ({total_tokens:,} tokens) still exceed "
            f"max_ref_tokens={max_ref_tokens:,}. Reduce image count or raise max_ref_tokens."
        )

    return planned


def _resolve_output_size(
    canvas_size: dict,
    raw_ref0_size: tuple[int, int] | None,
) -> tuple[int, int]:
    mode = canvas_size.get("canvas_size", "match image_1 (set MP)")

    if mode == "preset":
        preset_name = canvas_size.get("aspect_preset", "1:1 — 1024x1024 (1.0 MP)")
        out_w, out_h = _ASPECT_PRESETS.get(preset_name, (1024, 1024))
    elif mode == "custom (width x height)":
        out_w = _snap_nearest(int(canvas_size.get("width", 1024)))
        out_h = _snap_nearest(int(canvas_size.get("height", 1024)))
    elif mode == "match image_1 (set MP)" and raw_ref0_size is not None:
        raw_w, raw_h = raw_ref0_size
        target_mp = float(canvas_size.get("output_megapixels", 2.0))
        scale = math.sqrt((target_mp * 1024.0 * 1024.0) / (raw_w * raw_h))
        out_w = _snap_nearest(round(raw_w * scale))
        out_h = _snap_nearest(round(raw_h * scale))
    elif mode == "match image_1 (original size)" and raw_ref0_size is not None:
        raw_w, raw_h = raw_ref0_size
        # Output latent is /16 (official output granularity), so snap to 16, not 32: closest possible to the original.
        out_w = _snap_nearest(raw_w, IDEOGRAM46_OUT_GRID, IDEOGRAM46_OUT_GRID)
        out_h = _snap_nearest(raw_h, IDEOGRAM46_OUT_GRID, IDEOGRAM46_OUT_GRID)
        return _clamp_size_to_spec(out_w, out_h, "Output canvas", strict=False)
    else:
        out_w, out_h = 1024, 1024

    return _clamp_size_to_spec(out_w, out_h, "Output canvas", strict=True)


def _prepare_reference_image(
    image: torch.Tensor,
    target_w: int,
    target_h: int,
    slot_label: str,
    warnings_out: list[str],
) -> torch.Tensor:
    if int(image.shape[-1]) == 4:
        msg = f"{slot_label} is RGBA; dropped alpha channel without compositing"
        warnings_out.append(msg)
        logging.warning("[RBGIdeogram46TextEncode] %s.", msg)

    img = image[:1, ..., :3]
    if int(img.shape[-1]) == 1:
        img = img.repeat(1, 1, 1, 3)

    h, w = int(img.shape[1]), int(img.shape[2])
    if (w, h) != (target_w, target_h):
        samples = img.movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, target_w, target_h, "lanczos", "disabled")
        img = samples.movedim(1, -1)
    return img


def _apply_prefix(caption: str, prefix: str) -> tuple[str, str]:
    """Add a trigger word / keyword prefix to the FINAL caption (after Magic Prompt and verification).
    Plain text: literal 'prefix, caption'. Ideogram JSON: prepended inside high_level_description (T2I) or
    high_level_instruction (edit) so the JSON stays valid. Returns (caption, note)."""
    prefix = " ".join(str(prefix or "").split())
    if not prefix:
        return caption, ""

    def _join(head: str, tail: str) -> str:
        tail = tail.strip()
        if not tail:
            return head
        return f"{head} {tail}" if head[-1] in ",.;:!?" else f"{head}, {tail}"

    if not _is_ideogram_json(caption):
        return _join(prefix, caption), ""

    cleaned, obj, _, err = _extract_json_candidate(caption)
    if err is not None or not isinstance(obj, dict):
        return _join(prefix, caption), "prefix added as plain text (caption JSON could not be parsed)"

    def _dump(o: dict) -> str:
        return json.dumps(o, separators=(",", ":"), ensure_ascii=False)

    ic = obj.get("instruction_caption")
    if isinstance(ic, dict):
        old = ic.get("high_level_instruction")
        new_ic = dict(ic)
        new_ic["high_level_instruction"] = _join(prefix, old if isinstance(old, str) else "")
        # keep the canonical key order (high_level_instruction first)
        ordered = {"high_level_instruction": new_ic.pop("high_level_instruction")}
        ordered.update(new_ic)
        return _dump({**{k: v for k, v in obj.items() if k != "instruction_caption"}, "instruction_caption": ordered}), ""
    if any(k in obj for k in _T2I_TOP_KEYS):
        old = obj.get("high_level_description")
        head = _join(prefix, old if isinstance(old, str) else "")
        ordered = {"high_level_description": head}
        ordered.update({k: v for k, v in obj.items() if k != "high_level_description"})
        return _dump(ordered), ""
    return _join(prefix, caption), "prefix added as plain text (unrecognised JSON layout)"


def _get_lora_options() -> tuple[list[str], str]:
    lora_files = list(folder_paths.get_filename_list("loras"))
    options = ["None"] + lora_files
    default = next(
        (name for name in lora_files if "magic_prompt" in name.lower() and "ideogram" in name.lower()),
        "None",
    )
    return options, default


def _extract_json_candidate(text: str) -> tuple[str, dict | None, bool, str | None]:
    """
    Strip <think> tags, markdown code fences, and leading/trailing LLM prose (e.g. '**Note:** ...')
    around a JSON object. Returns (cleaned_text, parsed_dict_or_none, had_surrounding_prose, error_msg).
    """
    stripped = _THINK_TAG_RE.sub("", text).strip()
    fence_match = _CODE_FENCE_RE.search(stripped)
    if fence_match and stripped.startswith("```"):
        stripped = fence_match.group(1).strip()

    first_brace = stripped.find("{")
    if first_brace < 0:
        return text, None, False, None

    decoder = json.JSONDecoder()
    try:
        obj, end_idx = decoder.raw_decode(stripped, first_brace)
    except json.JSONDecodeError as exc:
        if stripped.lstrip().startswith("{"):
            return stripped, None, False, f"Invalid JSON ({exc.msg} at pos {exc.pos})"
        return text, None, False, None

    if not isinstance(obj, dict):
        return text, None, False, None

    prefix = stripped[:first_brace].strip()
    suffix = stripped[end_idx:].strip()
    had_chatter = bool(prefix or suffix)

    # Ignore accidental inline {...} inside normal prose unless it actually looks like an Ideogram JSON caption
    is_ideogram_schema = (
        "instruction_caption" in obj
        or "high_level_instruction" in obj
        or any(k in obj for k in _T2I_TOP_KEYS)
    )
    if had_chatter and not is_ideogram_schema:
        return text, None, False, None

    return stripped[first_brace:end_idx], obj, had_chatter, None


def _is_ideogram_json(text: str) -> bool:
    _, obj, _, err = _extract_json_candidate(text)
    if err is not None or obj is None:
        return False
    return (
        "instruction_caption" in obj
        or "high_level_instruction" in obj
        or any(k in obj for k in _T2I_TOP_KEYS)
    )


def _normalize_hex_palette(
    raw_palette,
    max_colors: int,
    issues: list[str],
    context_label: str,
    repair: bool,
) -> list[str]:
    if not isinstance(raw_palette, list):
        issues.append(f"{context_label}: color_palette is not a list")
        return [] if repair else raw_palette

    out: list[str] = []
    for entry in raw_palette:
        s = str(entry).strip()
        m = _HEX6_RE.match(s)
        if m:
            norm = f"#{m.group(1).upper()}"
            if norm != s:
                issues.append(
                    f"{context_label}: normalized hex {s!r} -> {norm!r}"
                    if repair
                    else f"{context_label}: hex color {s!r} is not uppercase #RRGGBB"
                )
            out.append(norm if repair else s)
        else:
            issues.append(f"{context_label}: non-standard hex color {s!r}")
            out.append(s.upper() if (repair and s.startswith("#")) else s)

    if len(out) > max_colors:
        issues.append(
            f"{context_label}: trimmed color_palette from {len(out)} to {max_colors} colors"
            if repair
            else f"{context_label}: color_palette has {len(out)} colors (max {max_colors})"
        )
        if repair:
            out = out[:max_colors]
    return out


def _repair_i2i_instruction(inner: dict, issues: list[str], repair: bool) -> dict:
    repaired_inner: dict = {}
    extra_keys = [k for k in inner.keys() if k not in _I2I_KEYS]
    if extra_keys:
        issues.append(
            f"I2I: stripped unexpected key(s) {extra_keys}"
            if repair
            else f"I2I: unexpected key(s) {extra_keys}"
        )

    orig_order = [k for k in inner.keys() if k in _I2I_KEYS]
    expected_order = [k for k in _I2I_KEYS if k in orig_order]
    if orig_order != expected_order:
        issues.append(
            "I2I: reordered instruction_caption keys into canonical order"
            if repair
            else f"I2I: instruction_caption key order is {orig_order}, expected {expected_order}"
        )

    hl = inner.get("high_level_instruction", "")
    if "high_level_instruction" not in inner:
        issues.append("I2I: missing 'high_level_instruction'")
    repaired_inner["high_level_instruction"] = str(hl) if hl is not None else ""

    for list_key, allowed_types in (
        ("content_change_instructions", _I2I_CONTENT_CHANGE_TYPES),
        ("content_that_stay_the_same", _I2I_CONTENT_SAME_TYPES),
        ("style_change_instructions", _I2I_STYLE_CHANGE_TYPES),
        ("style_that_stay_the_same", _I2I_STYLE_SAME_TYPES),
    ):
        raw_items = inner.get(list_key)
        if raw_items is None:
            issues.append(f"I2I: missing '{list_key}'")
            repaired_inner[list_key] = []
            continue
        if not isinstance(raw_items, list):
            issues.append(f"I2I: '{list_key}' is not a list")
            raw_items = [raw_items] if isinstance(raw_items, dict) else []

        clean_items: list[dict] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                issues.append(f"I2I: non-object entry at {list_key}[{idx}]")
                continue
            item_type = str(item.get("type", "")).strip()
            item_desc = str(item.get("desc", "")).strip()
            stray = [k for k in item.keys() if k not in ("type", "desc")]
            if stray:
                issues.append(
                    f"I2I: stripped disallowed key(s) {stray} in {list_key}[{idx}]"
                    if repair
                    else f"I2I: disallowed key(s) {stray} in {list_key}[{idx}]"
                )
            elif list(item.keys()) != ["type", "desc"]:
                issues.append(
                    f"I2I: reordered keys in {list_key}[{idx}]"
                    if repair
                    else f"I2I: key order {list(item.keys())} != ['type', 'desc'] in {list_key}[{idx}]"
                )
            if item_type not in allowed_types:
                issues.append(f"I2I: untrained type {item_type!r} in {list_key}[{idx}]")
            if repair and not item_desc:
                issues.append(f"I2I: removed entry with empty desc at {list_key}[{idx}]")
                continue
            if repair and any(c["type"] == item_type and c["desc"].lower() == item_desc.lower() for c in clean_items):
                issues.append(f"I2I: removed duplicate entry at {list_key}[{idx}]")
                continue
            clean_items.append({"type": item_type, "desc": item_desc})

        repaired_inner[list_key] = clean_items

    return {"instruction_caption": repaired_inner}


def _repair_t2i_json(data: dict, issues: list[str], repair: bool) -> dict:
    repaired: dict = {}
    extra_top = [k for k in data.keys() if k not in _T2I_TOP_KEYS]
    if extra_top:
        issues.append(
            f"T2I: stripped unexpected top-level key(s) {extra_top}"
            if repair
            else f"T2I: unexpected top-level key(s) {extra_top}"
        )

    orig_top = [k for k in data.keys() if k in _T2I_TOP_KEYS]
    if orig_top != [k for k in _T2I_TOP_KEYS if k in orig_top]:
        issues.append(
            "T2I: reordered top-level keys"
            if repair
            else f"T2I: top-level key order {orig_top} is non-canonical"
        )

    # high_level_description is optional (only include if present)
    if "high_level_description" in data:
        repaired["high_level_description"] = str(data.get("high_level_description", ""))

    # style_description is optional (never fabricate an empty style block when omitted)
    if "style_description" in data:
        raw_style = data["style_description"]
        if not isinstance(raw_style, dict):
            issues.append("T2I: invalid 'style_description' (not an object)")
            if not repair:
                repaired["style_description"] = raw_style
        else:
            has_photo = "photo" in raw_style and str(raw_style.get("photo", "")).strip() != ""
            has_art = "art_style" in raw_style and str(raw_style.get("art_style", "")).strip() != ""
            if has_photo and has_art:
                issues.append(
                    "T2I: both 'photo' and 'art_style' present; kept 'photo' schema"
                    if repair
                    else "T2I: both 'photo' and 'art_style' present (mutually exclusive)"
                )
                style_keys = _T2I_PHOTO_STYLE_KEYS
            elif has_art or "art_style" in raw_style:
                style_keys = _T2I_ART_STYLE_KEYS
            else:
                style_keys = _T2I_PHOTO_STYLE_KEYS

            present_style = [k for k in raw_style.keys() if k in style_keys]
            expected_style = [k for k in style_keys if k in present_style]
            if present_style != expected_style:
                issues.append(
                    "T2I: reordered style_description keys"
                    if repair
                    else f"T2I: style_description key order {present_style} != {expected_style}"
                )

            extra_style = [k for k in raw_style.keys() if k not in style_keys]
            if extra_style:
                issues.append(
                    f"T2I: stripped unexpected style_description key(s) {extra_style}"
                    if repair
                    else f"T2I: unexpected style_description key(s) {extra_style}"
                )

            clean_style: dict = {}
            for k in style_keys:
                if k == "color_palette":
                    if "color_palette" in raw_style:
                        clean_style[k] = _normalize_hex_palette(
                            raw_style["color_palette"], 16, issues, "T2I style_description", repair
                        )
                else:
                    if k not in raw_style:
                        # Ideogram's verifier needs all of these keys whenever a style block exists.
                        # An empty string is not content; the Lint line tells you it is empty.
                        issues.append(
                            f"T2I: style_description had no '{k}'; added it empty so the block passes Ideogram's verifier"
                            if repair
                            else f"T2I: missing style_description.{k}"
                        )
                    clean_style[k] = str(raw_style.get(k, ""))
            repaired["style_description"] = clean_style

    # compositional_deconstruction is required
    raw_comp = data.get("compositional_deconstruction")
    if "compositional_deconstruction" not in data or not isinstance(raw_comp, dict):
        issues.append("T2I: missing or invalid 'compositional_deconstruction'")
        raw_comp = {}

    if [k for k in raw_comp.keys() if k in ("background", "elements")] != [
        k for k in ("background", "elements") if k in raw_comp
    ]:
        issues.append(
            "T2I: reordered compositional_deconstruction keys"
            if repair
            else "T2I: compositional_deconstruction key order should be ['background', 'elements']"
        )

    if "background" not in raw_comp:
        issues.append("T2I: missing compositional_deconstruction.background")
    if "elements" not in raw_comp:
        issues.append("T2I: missing compositional_deconstruction.elements")

    clean_comp: dict = {"background": str(raw_comp.get("background", ""))}
    raw_elems = raw_comp.get("elements", [])
    if not isinstance(raw_elems, list):
        issues.append("T2I: compositional_deconstruction.elements is not a list")
        raw_elems = []

    clean_elems: list[dict] = []
    for idx, elem in enumerate(raw_elems):
        if not isinstance(elem, dict):
            issues.append(f"T2I: non-object entry at elements[{idx}]")
            continue

        raw_type = str(elem.get("type", "obj")).strip()
        etype = raw_type
        if raw_type in ("object", "subject") and repair:
            etype = "obj"
            issues.append(f"T2I: normalized elements[{idx}].type {raw_type!r} -> 'obj'")
        elif etype not in _T2I_ELEMENT_TYPES:
            issues.append(f"T2I: untrained element type {raw_type!r} in elements[{idx}] (expected 'obj' or 'text')")

        if etype == "obj" and "text" in elem and str(elem.get("text", "")).strip():
            etype = "text"
            issues.append(
                f"T2I: elements[{idx}] was type 'obj' but has a 'text' field; changed type to 'text'"
                if repair
                else f"T2I: elements[{idx}] is type 'obj' but has a 'text' field (obj elements cannot carry text)"
            )
        ordered_elem: dict = {"type": etype if repair else raw_type}
        if "bbox" in elem:
            bbox = elem["bbox"]
            if isinstance(bbox, list) and len(bbox) == 4:
                try:
                    raw_nums = [float(v) for v in bbox]
                    looks_normalised = all(0.0 <= v <= 1.0 for v in raw_nums) and any(
                        not float(v).is_integer() for v in raw_nums
                    )
                    if looks_normalised and repair:
                        coords = [int(round(v * IDEOGRAM46_BBOX_MAX)) for v in raw_nums]
                        issues.append(
                            f"T2I: bbox {bbox} in elements[{idx}] looks normalised (0..1); "
                            f"scaled to 0..{IDEOGRAM46_BBOX_MAX} -> {coords}"
                        )
                        looks_normalised = False
                    elif looks_normalised:
                        issues.append(
                            f"T2I: bbox {bbox} in elements[{idx}] looks normalised (0..1); "
                            f"expected integers 0..{IDEOGRAM46_BBOX_MAX} (auto-repair would scale it)"
                        )
                        coords = list(bbox)
                    else:
                        coords = [int(round(max(0.0, min(float(IDEOGRAM46_BBOX_MAX), v)))) for v in raw_nums]
                        if any(v < 0.0 or v > float(IDEOGRAM46_BBOX_MAX) for v in raw_nums):
                            issues.append(
                                f"T2I: clamped out-of-range bbox in elements[{idx}] to 0..{IDEOGRAM46_BBOX_MAX}"
                                if repair
                                else f"T2I: bbox {bbox} out of 0..{IDEOGRAM46_BBOX_MAX} range in elements[{idx}]"
                            )
                        elif any(isinstance(v, float) for v in bbox):
                            issues.append(
                                f"T2I: rounded float bbox to 0..{IDEOGRAM46_BBOX_MAX} ints in elements[{idx}]"
                                if repair
                                else f"T2I: bbox {bbox} uses floats instead of 0..{IDEOGRAM46_BBOX_MAX} ints in elements[{idx}]"
                            )
                    if not looks_normalised and repair and (coords[0] > coords[2] or coords[1] > coords[3]):
                        y0, y1 = sorted((coords[0], coords[2]))
                        x0, x1 = sorted((coords[1], coords[3]))
                        issues.append(f"T2I: bbox {coords} in elements[{idx}] had min > max; swapped to [ymin, xmin, ymax, xmax]")
                        coords = [y0, x0, y1, x1]
                    ordered_elem["bbox"] = coords if (repair or looks_normalised) else bbox
                except (TypeError, ValueError):
                    issues.append(f"T2I: non-numeric bbox in elements[{idx}]")
                    ordered_elem["bbox"] = bbox
            else:
                issues.append(f"T2I: malformed bbox in elements[{idx}] (expected [y_min, x_min, y_max, x_max])")
                ordered_elem["bbox"] = bbox

        if etype == "text":
            ordered_elem["text"] = str(elem.get("text", ""))
        ordered_elem["desc"] = str(elem.get("desc", ""))
        if "color_palette" in elem:
            ordered_elem["color_palette"] = _normalize_hex_palette(
                elem["color_palette"], 5, issues, f"T2I elements[{idx}]", repair
            )

        if list(elem.keys()) != list(ordered_elem.keys()):
            issues.append(
                f"T2I: reordered keys in elements[{idx}]"
                if repair
                else f"T2I: key order {list(elem.keys())} != {list(ordered_elem.keys())} in elements[{idx}]"
            )
        clean_elems.append(ordered_elem)

    clean_comp["elements"] = clean_elems
    repaired["compositional_deconstruction"] = clean_comp
    return repaired


def _verify_and_repair_caption(caption: str, mode: str, n_refs: int | None = None) -> tuple[str, str, list[str]]:
    """
    off                   -> untouched.
    verify only           -> never changes the text. Reports structure problems, whether Ideogram's own
                             verifier would raise, and quality lint.
    auto-repair & verify  -> fixes broken JSON syntax and structure, then reports what is still wrong
                             and the lint. Never invents content.
    Returns (caption, status, notes). Lint notes start with 'Lint:'.
    """
    if mode == "off":
        return caption, "off", []

    repair = mode == "auto-repair & verify"
    json_slice, parsed, had_chatter, err = _extract_json_candidate(caption)
    issues: list[str] = []

    if err is not None:
        # Not parseable. Try the deterministic syntax repair (also in verify-only, to tell the user).
        fixed_obj, fix_notes = ct.repair_json_text(json_slice)
        if fixed_obj is None:
            return caption, "invalid JSON", [err]
        if not repair:
            return caption, "invalid JSON", [err, "auto-repair & verify can fix this: " + "; ".join(fix_notes)]
        parsed, json_slice, had_chatter = fixed_obj, caption, False
        issues.extend(fix_notes)
    elif parsed is None:
        return caption, "plain text", []

    if had_chatter:
        issues.append(
            "Stripped non-JSON text around caption object"
            if repair
            else "Caption contains non-JSON text outside JSON object"
        )

    if "instruction_caption" in parsed and isinstance(parsed["instruction_caption"], dict):
        if list(parsed.keys()) != ["instruction_caption"]:
            extra = [k for k in parsed.keys() if k != "instruction_caption"]
            issues.append(
                f"I2I: stripped top-level extra key(s) {extra}"
                if repair
                else f"I2I: unexpected top-level key(s) {extra}"
            )
        repaired = _repair_i2i_instruction(parsed["instruction_caption"], issues, repair=repair)
        schema_kind = "I2I JSON"
    elif "high_level_instruction" in parsed:
        issues.append(
            "I2I: wrapped bare instruction keys inside 'instruction_caption'"
            if repair
            else "I2I: bare instruction keys not wrapped inside 'instruction_caption'"
        )
        repaired = _repair_i2i_instruction(parsed, issues, repair=repair)
        schema_kind = "I2I JSON"
    elif any(k in parsed for k in _T2I_TOP_KEYS):
        repaired = _repair_t2i_json(parsed, issues, repair=repair)
        schema_kind = "T2I JSON"
    else:
        return caption, "custom JSON", []

    compact = json.dumps(repaired, separators=(",", ":"), ensure_ascii=False)
    final_obj = repaired if repair else parsed

    # Ground truth: would Ideogram's own verifier (which raises in the official pipeline) accept it?
    official = ct.official_warnings(final_obj, raw_text=None if repair else caption)
    notes = list(issues)
    if official:
        head = (
            f"Ideogram's official verifier would still report {len(official)} problem(s): "
            if repair
            else f"Ideogram's official verifier would report {len(official)} problem(s): "
        )
        notes.append(head + "; ".join(official[:3]) + (f"; +{len(official) - 3} more" if len(official) > 3 else ""))
    lint_notes = ["Lint: " + m for m in ct.lint(final_obj, n_refs=n_refs)]
    notes.extend(lint_notes)

    if repair:
        if compact != caption and not issues:
            issues.append("Normalized JSON spacing/formatting")
            notes.insert(0, issues[0])
        state = "repaired" if issues else "valid"
        if official:
            state += f", {len(official)} problem(s) remain"
        if lint_notes:
            state += f", {len(lint_notes)} lint"
        return compact, f"{schema_kind} ({state})", notes

    if not issues and not official:
        state = "valid" + (f", {len(lint_notes)} lint" if lint_notes else "")
    else:
        state = f"{len(issues) + (1 if official else 0)} issue(s)" + (f", {len(lint_notes)} lint" if lint_notes else "")
    return caption, f"{schema_kind} ({state})", notes


def _strip_inline_weights(text: str) -> tuple[str, list[tuple[str, str]]]:
    extracted: list[tuple[str, str]] = []

    def _replace(match: re.Match) -> str:
        phrase = match.group(1).strip()
        weight = match.group(2).strip()
        if phrase:
            extracted.append((phrase, weight))
        return phrase

    cleaned = _WEIGHT_SYNTAX_RE.sub(_replace, text)
    return cleaned, extracted


def _apply_weights_to_string(text: str, weights: list[tuple[str, str]], matched: set[str]) -> str:
    if not weights or not text:
        return text

    ordered = sorted(weights, key=lambda item: len(item[0]), reverse=True)
    lookup = {phrase.lower(): weight for phrase, weight in ordered}
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(p) for p, _ in ordered) + r")(?!\w)",
        flags=re.IGNORECASE,
    )

    def _wrap(match: re.Match) -> str:
        raw = match.group(1)
        key = raw.lower()
        matched.add(key)
        return f"({raw}:{lookup[key]})"

    return pattern.sub(_wrap, text)


def _reapply_weights_to_caption(caption: str, weights: list[tuple[str, str]]) -> str:
    if not weights:
        return caption

    matched: set[str] = set()
    try:
        parsed = json.loads(caption)
    except Exception:
        parsed = None

    if isinstance(parsed, (dict, list)):
        def _walk(node):
            if isinstance(node, dict):
                return {k: _walk(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_walk(v) for v in node]
            if isinstance(node, str):
                return _apply_weights_to_string(node, weights, matched)
            return node

        updated = json.dumps(_walk(parsed), separators=(",", ":"), ensure_ascii=False)
    else:
        updated = _apply_weights_to_string(caption, weights, matched)

    unmatched = [p for p, _ in weights if p.lower() not in matched]
    if unmatched:
        logging.warning(
            "[RBGIdeogram46TextEncode] Magic Prompt rewrote or omitted weighted phrase(s) %s; "
            "weights only apply to phrases present in the final caption (or set magic_prompt='off').",
            unmatched,
        )
    return updated


def _coerce_instruction(obj) -> dict | None:
    """Find the edit instruction dict in whatever shape the magic-prompt LLM produced:
    {"instruction_caption": {...}}, a flat {"high_level_instruction": ...}, or wrapped under another key."""
    if not isinstance(obj, dict):
        return None
    ic = obj.get("instruction_caption")
    if isinstance(ic, dict):
        return ic
    if "high_level_instruction" in obj:
        return obj
    for value in obj.values():
        if isinstance(value, dict) and ("high_level_instruction" in value or isinstance(value.get("instruction_caption"), dict)):
            return _coerce_instruction(value)
    return None


def _run_edit_magic_prompt(core, clip, prompt, seed, max_length, temperature, top_k, top_p, ref_images, attempts=3):
    """Edit-mode Magic Prompt that survives an LLM answer without 'instruction_caption'.
    Core's node raises KeyError there and the whole run dies; this accepts the other shapes the LLM
    produces and retries with the next seed before giving up with a readable error."""
    from utils.json_util import extract_first_json_object

    ratios = "\n".join(
        f"  image {i}: {core.magic_prompt_aspect_ratio(im.shape[2], im.shape[1])}" for i, im in enumerate(ref_images, start=1)
    )
    user_text = f"REFERENCE IMAGE ASPECT RATIOS:\n{ratios}\n\nUSER PROMPT:\n{prompt}"
    refs = [core.magic_prompt_reference(im) for im in ref_images]
    last = ""
    for attempt in range(attempts):
        tokens = clip.tokenize(user_text, images=refs, system_prompt=core.MAGIC_PROMPT_EDIT, min_length=1)
        out = clip.decode(
            clip.generate(
                tokens, do_sample=temperature > 0, max_length=max_length,
                temperature=temperature, top_k=top_k, top_p=top_p, seed=seed + attempt,
            )
        ).strip()
        last = out
        data = extract_first_json_object(out)
        instruction = _coerce_instruction(data)
        if instruction is not None:
            keys = core.INSTRUCTION_KEYS
            caption = {
                "instruction_caption": {
                    k: (
                        [{e: entry[e] for e in ("type", "desc") if e in entry} for entry in instruction[k] if isinstance(entry, dict)]
                        if isinstance(instruction[k], list)
                        else instruction[k]
                    )
                    for k in keys
                    if k in instruction
                }
            }
            if attempt:
                logging.warning("[RBGIdeogram46TextEncode] Magic Prompt gave a usable edit caption on retry %d (seed %d).", attempt + 1, seed + attempt)
            return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
        logging.warning(
            "[RBGIdeogram46TextEncode] Magic Prompt answer had no 'instruction_caption' (attempt %d/%d, seed %d): %s",
            attempt + 1, attempts, seed + attempt, out[:300].replace("\n", " "),
        )
    raise ValueError(
        "[RBGIdeogram46TextEncode] Magic Prompt did not return an edit caption after "
        f"{attempts} tries (seeds {seed}-{seed + attempts - 1}). Try another seed, a shorter or clearer edit "
        f"instruction, or Magic Prompt 'off' with your own JSON. Last answer: {last[:400]!r}"
    )


def _run_magic_prompt(
    clip,
    prompt: str,
    seed: int,
    max_length: int,
    temperature: float,
    top_k: int,
    top_p: float,
    width: int,
    height: int,
    ref_images: list[torch.Tensor],
) -> str:
    try:
        from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt
    except ImportError as exc:
        raise RuntimeError(
            "[RBGIdeogram46TextEncode] Requires ComfyUI v0.48.0+ with comfy_extras/nodes_ideogram4.py."
        ) from exc

    if ref_images:
        try:
            import comfy_extras.nodes_ideogram4 as core_mod

            for _name in ("magic_prompt_aspect_ratio", "magic_prompt_reference", "MAGIC_PROMPT_EDIT", "INSTRUCTION_KEYS"):
                getattr(core_mod, _name)
        except (ImportError, AttributeError):
            core_mod = None
        if core_mod is not None:
            return _run_edit_magic_prompt(
                core_mod, clip, prompt, seed, max_length, temperature, top_k, top_p, ref_images
            )

    mp_images = {f"image{i + 1}": img for i, img in enumerate(ref_images)}
    raw_kwargs = {
        "clip": clip,
        "prompt": prompt,
        "seed": seed,
        "max_length": max_length,
        "temperature": temperature,
        "top_k": top_k,
        "top_p": top_p,
        "width": width,
        "height": height,
        "images": mp_images if mp_images else None,
    }

    sig = inspect.signature(Ideogram46MagicPrompt.execute)
    accepts_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    call_kwargs = raw_kwargs if accepts_var_kwargs else {k: v for k, v in raw_kwargs.items() if k in sig.parameters}

    out = Ideogram46MagicPrompt.execute(**call_kwargs)
    if hasattr(out, "args"):
        return str(out.args[0])
    if hasattr(out, "result"):
        return str(out.result[0])
    return str(out[0])


class RBGIdeogram46TextEncode(io.ComfyNode):
    """Standalone V3 encoder for Ideogram 4.6 Dev with JSON CaptionVerifier, auto-fit budget, and prompt weighting."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        lora_options, default_lora = _get_lora_options()

        return io.Schema(
            node_id="RBGIdeogram46TextEncode",
            display_name="RBG Ideogram 4.6 Text Encode",
            category="RBG Suite/Ideogram 4.6",
            search_aliases=[
                "rbg ideogram 4.6",
                "ideogram 4.6",
                "ideogram text encode",
                "ideogram prompt weight",
                "magic prompt",
                "caption verifier",
            ],
            description=(
                "Standalone V3 text, Magic Prompt, multi-reference latent, empty-latent, "
                "JSON CaptionVerifier/repair, auto-fit token budget, and built-in prompt-weight "
                "encoder for Ideogram 4.6 Dev."
            ),
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip="Base Ideogram 4 CLIP (Qwen3-VL-8B loaded with type 'ideogram4', WITHOUT Magic Prompt LoRA).",
                ),
                io.Model.Input(
                    "model",
                    optional=True,
                    tooltip="Optional Ideogram 4 / 4.6 model. Required when Prompt Weighting is used with weighted markup; passed through otherwise.",
                ),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    tooltip="Flux 2 VAE (flux2-vae.safetensors). Required whenever reference images are connected.",
                ),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    dynamic_prompts=True,
                    default="",
                    tooltip=(
                        "Prompt, edit instruction, or Ideogram JSON. Cite references as 'image 1', 'image 2', etc. "
                        "With prompt_weight ON: (word:1.5) and (word:-1) work everywhere. In plain-text prompts "
                        "((word)) and [cat|fox] work too, and literal brackets need \\( \\). "
                        "In JSON captions only (word:1.5) is markup; other brackets stay as written. "
                        "With prompt_weight OFF the text is sent exactly as written."
                    ),
                ),
                io.DynamicCombo.Input(
                    "canvas_size",
                    display_name="canvas size",
                    options=[
                        io.DynamicCombo.Option(
                            "match image_1 (set MP)",
                            [
                                io.Float.Input(
                                    "output_megapixels",
                                    display_name="output megapixels",
                                    default=2.0,
                                    min=0.1,
                                    max=16.0,
                                    step=0.1,
                                    tooltip="Target output megapixels keeping image_1's aspect ratio (2-4 MP recommended for 4.6).",
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option("match image_1 (original size)", []),
                        io.DynamicCombo.Option(
                            "preset",
                            [
                                io.Combo.Input(
                                    "aspect_preset",
                                    display_name="aspect preset",
                                    options=list(_ASPECT_PRESETS.keys()),
                                    default="1:1 — 1024x1024 (1.0 MP)",
                                    tooltip="Curated 32px-aligned Ideogram 4.6 canvas presets.",
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option(
                            "custom (width x height)",
                            [
                                io.Int.Input("width", default=1024, min=256, max=8192, step=32),
                                io.Int.Input("height", default=1024, min=256, max=8192, step=32),
                            ],
                        ),
                    ],
                    tooltip="Decoupled from reference resolution: controls empty_latent and width/height outputs.",
                ),
                io.Int.Input(
                    "batch_size",
                    display_name="batch size",
                    default=1,
                    min=1,
                    max=64,
                    advanced=True,
                    tooltip="Batch size for the generated empty latent.",
                ),
                io.DynamicCombo.Input(
                    "ref_resolution",
                    display_name="reference resolution",
                    options=[
                        io.DynamicCombo.Option(
                            "auto-fit (token budget)",
                            [
                                io.Int.Input(
                                    "max_ref_tokens",
                                    display_name="max ref tokens",
                                    default=16384,
                                    min=1024,
                                    max=20480,
                                    step=1024,
                                    tooltip="Total reference token cap (20,480 hard limit; lower values leave extra VRAM headroom).",
                                ),
                                io.Float.Input(
                                    "max_mp_per_ref",
                                    display_name="max mp per ref",
                                    default=2.0,
                                    min=0.25,
                                    max=16.0,
                                    step=0.25,
                                    tooltip="Max megapixels per individual reference before proportionally fitting the total token budget.",
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option("keep (snap to 32px)", []),
                        io.DynamicCombo.Option(_KEEP_RES, []),
                        io.DynamicCombo.Option(
                            "resize (megapixels)",
                            [
                                io.Float.Input(
                                    "ref_megapixels",
                                    display_name="ref megapixels",
                                    default=2.0,
                                    min=0.1,
                                    max=16.0,
                                    step=0.1,
                                    tooltip="Fixed target megapixels per reference (aspect kept, 32px aligned).",
                                ),
                            ],
                        ),
                    ],
                    tooltip=(
                        "How reference images are sized before VAE encoding (independent of canvas size). "
                        "'keep resolution (original pixels)' sends the image to the VAE untouched: no rescale, no snap "
                        "(the VAE may trim up to 15 px at an edge if a side is not a multiple of 16). "
                        "It errors instead of downscaling if the 20,480-token limit is exceeded."
                    ),
                ),
                io.DynamicCombo.Input(
                    "magic_prompt",
                    display_name="magic prompt",
                    options=[
                        io.DynamicCombo.Option(
                            "on",
                            [
                                io.Combo.Input(
                                    "magic_prompt_lora",
                                    display_name="magic prompt lora",
                                    options=lora_options,
                                    default=default_lora,
                                    tooltip="Magic Prompt LoRA applied ONLY to a temporary CLIP clone during prompt expansion.",
                                ),
                                io.Int.Input(
                                    "seed",
                                    default=42,
                                    min=-1,
                                    max=_MAX_SAFE_JS_SEED,
                                    tooltip="Seed for Magic Prompt layout/caption generation (-1 = random seed when this node runs).",
                                ),
                                io.Int.Input(
                                    "max_length",
                                    display_name="max length",
                                    default=8192,
                                    min=64,
                                    max=32768,
                                    advanced=True,
                                ),
                                io.Float.Input(
                                    "temperature",
                                    default=0.7,
                                    min=0.0,
                                    max=2.0,
                                    step=0.01,
                                    advanced=True,
                                ),
                                io.Int.Input(
                                    "top_k",
                                    display_name="top k",
                                    default=20,
                                    min=0,
                                    max=1000,
                                    advanced=True,
                                ),
                                io.Float.Input(
                                    "top_p",
                                    display_name="top p",
                                    default=0.8,
                                    min=0.0,
                                    max=1.0,
                                    step=0.01,
                                    advanced=True,
                                ),
                            ],
                        ),
                        io.DynamicCombo.Option("off", []),
                    ],
                    tooltip="Expands plain prompts into structured Ideogram JSON. Automatically skipped if prompt is already JSON.",
                ),
                io.Combo.Input(
                    "caption_verification",
                    display_name="caption verification",
                    options=["auto-repair & verify", "verify only (warn)", "off"],
                    default="auto-repair & verify",
                    advanced=True,
                    tooltip=(
                        "auto-repair & verify: fixes broken JSON (trailing commas, single quotes, cut-off captions) and "
                        "structure (key order, boxes, colours, stray keys), then reports what is still wrong. "
                        "verify only: changes nothing, reports problems. "
                        "Both check Ideogram's official rules and add 'Lint:' hints (hedging, missing 'image N', "
                        "contradictions, tiny boxes). Never invents content."
                    ),
                ),
                io.DynamicCombo.Input(
                    "prompt_weight",
                    display_name="prompt weight",
                    options=[
                        io.DynamicCombo.Option("off", []),
                        io.DynamicCombo.Option(
                            "on",
                            [
                                io.Float.Input(
                                    "weight_strength",
                                    display_name="weight strength",
                                    default=1.0,
                                    min=0.0,
                                    max=4.0,
                                    step=0.05,
                                    tooltip="Global multiplier for (word:w) and [a|b] weights across all 34 layers. Lower (0.5-0.8) if images break up.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="Built-in per-token attention value scaling / emphasis (no external node packs required).",
                ),
                io.String.Input(
                    "prefix",
                    display_name="trigger word / prefix",
                    multiline=False,
                    default="",
                    tooltip=(
                        "Optional keyword or LoRA trigger word added to the START of the final prompt. "
                        "Magic Prompt never sees it and never changes it. Plain-text prompt: 'prefix, prompt'. "
                        "JSON prompt: added to the start of high_level_description (text-to-image) or "
                        "high_level_instruction (edit), so the JSON stays valid. Leave empty to skip."
                    ),
                ),
                # Keep Autogrow LAST for Nodes 2.0 / graphToPrompt() / bypass safety
                io.Autogrow.Input(
                    "images",
                    template=io.Autogrow.TemplateNames(
                        input=io.Image.Input(
                            "image",
                            tooltip="Reference image (image_1 = 'image 1', image_2 = 'image 2', ...).",
                        ),
                        names=[f"image_{i}" for i in range(1, IDEOGRAM46_MAX_SLOTS + 1)],
                        min=0,
                    ),
                    tooltip="Auto-growing reference slots (up to 32 slots, 20,480 total reference tokens max).",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Model.Output(
                    display_name="model",
                    tooltip="Weighted model (when prompt_weight is active) or passthrough model. Wire to BasicGuider.model.",
                ),
                io.Latent.Output(display_name="latent"),
                io.Int.Output(display_name="width", tooltip="Resolved output width (connect to Ideogram4Scheduler)."),
                io.Int.Output(display_name="height", tooltip="Resolved output height (connect to Ideogram4Scheduler)."),
                io.String.Output(display_name="caption", tooltip="Final prompt/JSON sent to the text encoder."),
                io.String.Output(display_name="info", tooltip="Token budget, canvas resolution, Magic Prompt status, and CaptionVerifier summary."),
                io.Image.Output(
                    display_name="reference",
                    tooltip=(
                        "RGB image_1 exactly as the VAE sees it: 32px-snapped Lanczos copy, or the untouched original with 'keep resolution' (None in T2I). "
                        "Note: core Snapback resizes output to this size; for RBG Snapback, wire your original LoadImage directly."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        prompt: str,
        canvas_size: dict,
        batch_size: int,
        ref_resolution: dict,
        magic_prompt: dict,
        caption_verification: str,
        prompt_weight: dict,
        prefix: str = "",
        model=None,
        vae=None,
        images: io.Autogrow.Type = None,
    ) -> io.NodeOutput:
        # 1. Collect raw reference images in numeric slot order
        raw_refs: list[tuple[str, torch.Tensor]] = []
        raw_sizes: list[tuple[int, int]] = []
        for slot_name, raw_img in sorted((images or {}).items(), key=lambda kv: _slot_index(kv[0])):
            if raw_img is None:
                continue
            for batch_index in range(raw_img.shape[0]):
                label = f"{slot_name}[{batch_index}]" if raw_img.shape[0] > 1 else slot_name
                image = raw_img[batch_index : batch_index + 1]
                raw_refs.append((label, image))
                raw_sizes.append((int(image.shape[2]), int(image.shape[1])))

        if raw_refs and vae is None:
            raise ValueError(
                "[RBGIdeogram46TextEncode] Reference images are connected, but 'vae' is not connected. "
                "Connect flux2-vae.safetensors to encode reference latents."
            )

        # 2. Plan & resize reference images within the 20,480-token budget
        res_mode = ref_resolution.get("ref_resolution", "auto-fit (token budget)")
        planned_sizes = _plan_reference_sizes(
            raw_sizes=raw_sizes,
            res_mode=res_mode,
            ref_megapixels=float(ref_resolution.get("ref_megapixels", 2.0)),
            max_ref_tokens=int(ref_resolution.get("max_ref_tokens", 16384)),
            max_mp_per_ref=float(ref_resolution.get("max_mp_per_ref", 2.0)),
        )

        input_warnings: list[str] = []
        processed_images = [
            _prepare_reference_image(raw_img, tw, th, slot_name, input_warnings)
            for (slot_name, raw_img), (tw, th) in zip(raw_refs, planned_sizes)
        ]
        keep_res = res_mode == _KEEP_RES
        vae_ratio = IDEOGRAM46_LATENT_DOWNSCALE
        if keep_res and vae is not None:
            try:
                vae_ratio = int(vae.spacial_compression_encode())
            except Exception:
                vae_ratio = IDEOGRAM46_LATENT_DOWNSCALE
        total_ref_tokens = sum(_ref_tokens(w, h, keep_res, vae_ratio) for w, h in planned_sizes)
        if keep_res:
            trimmed = [f"{w}x{h}" for w, h in planned_sizes if w % vae_ratio or h % vae_ratio]
            if trimmed:
                msg = (
                    f"keep resolution: {', '.join(trimmed)} not a multiple of {vae_ratio}; "
                    f"the VAE may trim up to {vae_ratio - 1} px from an edge (no rescale)"
                )
                input_warnings.append(msg)
                logging.info("[RBGIdeogram46TextEncode] %s.", msg)
            if canvas_size.get("canvas_size") == "match image_1 (original size)" and planned_sizes:
                cw, ch = planned_sizes[0]
                if cw % IDEOGRAM46_OUT_GRID or ch % IDEOGRAM46_OUT_GRID:
                    input_warnings.append(
                        f"canvas must be a multiple of {IDEOGRAM46_OUT_GRID} px, so image_1 ({cw}x{ch}) cannot be matched exactly; "
                        "use Snapback keep_edit_resolution to resize back"
                    )

        # 3. Resolve decoupled output canvas dimensions (strict 4096x4096 area & 6:1 check)
        out_w, out_h = _resolve_output_size(
            canvas_size=canvas_size,
            raw_ref0_size=raw_sizes[0] if raw_sizes else None,
        )
        out_mp = (out_w * out_h) / 1e6
        if out_mp > IDEOGRAM46_WARN_CANVAS_MP:
            msg = f"Large canvas {out_w}x{out_h} ({out_mp:.2f} MP) may exceed 12-16 GB VRAM"
            input_warnings.append(msg)
            logging.warning("[RBGIdeogram46TextEncode] %s.", msg)

        use_weight = prompt_weight.get("prompt_weight", "off") != "off"
        weight_strength = float(prompt_weight.get("weight_strength", 1.0))

        # 4. Magic Prompt expansion (automatically bypassed if prompt is already JSON)
        extracted_weights: list[tuple[str, str]] = []
        mp_status = ""
        input_is_json = _is_ideogram_json(prompt)

        if magic_prompt.get("magic_prompt") == "on" and input_is_json:
            mp_status = " | MP: skipped (JSON input)"
            logging.info("[RBGIdeogram46TextEncode] Skipped Magic Prompt because input prompt is already JSON.")
            final_caption, schema_status, schema_issues = _verify_and_repair_caption(
                prompt, mode=caption_verification
            , n_refs=len(processed_images))
        elif magic_prompt.get("magic_prompt") == "on":
            mp_prompt = prompt
            if use_weight:
                if _BLEND_SYNTAX_RE.search(prompt):
                    msg = "[a|b] blending requires magic_prompt='off'"
                    input_warnings.append(msg)
                    logging.warning("[RBGIdeogram46TextEncode] %s.", msg)
                mp_prompt, extracted_weights = _strip_inline_weights(prompt)

            lora_name = magic_prompt.get("magic_prompt_lora", "None")
            if lora_name and lora_name != "None":
                lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
                try:
                    lora_key = (lora_path, os.path.getmtime(lora_path))
                except OSError:
                    lora_key = (lora_path, None)
                if _LORA_CACHE["key"] != lora_key:
                    _LORA_CACHE["sd"] = None  # release the old one before loading the new one
                    _LORA_CACHE["sd"] = comfy.utils.load_torch_file(lora_path, safe_load=True)
                    _LORA_CACHE["key"] = lora_key
                lora_sd = _LORA_CACHE["sd"]
                _, mp_clip = comfy.sd.load_lora_for_models(None, clip, lora_sd, 0.0, 1.0)
            else:
                input_warnings.append("Magic Prompt ran with base CLIP (magic_prompt_lora='None')")
                logging.warning(
                    "[RBGIdeogram46TextEncode] Magic Prompt ON with magic_prompt_lora='None'; using base CLIP."
                )
                mp_clip = clip

            raw_seed = int(magic_prompt.get("seed", 42))
            actual_seed = random.randint(0, _MAX_SAFE_JS_SEED) if raw_seed < 0 else raw_seed
            mp_status = f" | MP Seed: {actual_seed}"

            raw_caption = _run_magic_prompt(
                clip=mp_clip,
                prompt=mp_prompt,
                seed=actual_seed,
                max_length=int(magic_prompt.get("max_length", 8192)),
                temperature=float(magic_prompt.get("temperature", 0.7)),
                top_k=int(magic_prompt.get("top_k", 20)),
                top_p=float(magic_prompt.get("top_p", 0.8)),
                width=out_w,
                height=out_h,
                ref_images=processed_images,
            )
            verified_caption, schema_status, schema_issues = _verify_and_repair_caption(
                raw_caption, mode=caption_verification
            , n_refs=len(processed_images))
            final_caption = (
                _reapply_weights_to_caption(verified_caption, extracted_weights)
                if use_weight and extracted_weights
                else verified_caption
            )
        else:
            final_caption, schema_status, schema_issues = _verify_and_repair_caption(
                prompt, mode=caption_verification
            , n_refs=len(processed_images))

        for issue in schema_issues:
            logging.warning("[RBGIdeogram46TextEncode] CaptionVerifier: %s", issue)

        # 4b. Trigger word / prefix: added AFTER Magic Prompt + verification so neither can touch it
        prefix_status = ""
        if prefix and prefix.strip():
            final_caption, prefix_note = _apply_prefix(final_caption, prefix)
            shown_prefix = " ".join(prefix.split())
            prefix_status = f" | Prefix: {shown_prefix[:40]}{'...' if len(shown_prefix) > 40 else ''}"
            if prefix_note:
                input_warnings.append(prefix_note)

        is_json_caption = _is_ideogram_json(final_caption)

        # 5. Encode text cleanly with base CLIP (and apply built-in attention weighting if active)
        out_model = model
        weight_status = ""
        if use_weight and pw.has_weight_markup(final_caption, is_json=is_json_caption):
            if model is None:
                raise ValueError(
                    "[RBGIdeogram46TextEncode] Prompt Weighting is enabled with weighted syntax, "
                    "so 'model' must be connected."
                )
            enc = pw.encode_weighted(
                clip=clip,
                model=model,
                text=final_caption,
                strength=weight_strength,
                is_json=is_json_caption,
                wrapper_key=_WRAPPER_KEY,
                tag="RBGIdeogram46TextEncode",
            )
            out_model, positive, text_tokens = enc.model, enc.conditioning, enc.max_tokens
            weight_status = f" | Weights: {enc.weighted_branches} weighted branch(es), strength={weight_strength:.2f}"
            if not enc.all_mapped:
                weight_status += " (some phrases NOT placed, see Notes)"
            input_warnings.extend(enc.notes)
        else:
            # No markup to apply: tokenize exactly as written (brackets are never touched).
            plain = pw.tokenize(clip, final_caption, markup=False)
            text_tokens = plain.token_count
            positive = clip.encode_from_tokens_scheduled(plain.tokens)
            if use_weight:
                weight_status = " | Weights: none matched"

        text_warn = ""
        if text_tokens > IDEOGRAM46_MAX_TEXT_TOKENS:
            text_warn = f" | WARNING: text exceeds {IDEOGRAM46_MAX_TEXT_TOKENS:,} tokens and may truncate"
            logging.warning(
                "[RBGIdeogram46TextEncode] Prompt uses %d tokens (> %d limit); trailing tokens may be truncated.",
                text_tokens,
                IDEOGRAM46_MAX_TEXT_TOKENS,
            )

        # 6. Append reference latents AFTER weighting (works on blended branches too)
        if processed_images:
            ref_latents = [vae.encode(img) for img in processed_images]
            positive = node_helpers.conditioning_set_values(
                positive, {"reference_latents": ref_latents}, append=True
            )

        # 7. Build empty 128-channel Flux2/Ideogram 4.6 latent
        empty_latent = {
            "samples": torch.zeros(
                [batch_size, IDEOGRAM46_LATENT_CHANNELS, out_h // IDEOGRAM46_LATENT_DOWNSCALE, out_w // IDEOGRAM46_LATENT_DOWNSCALE],
                device=comfy.model_management.intermediate_device(),
            )
        }

        ref_sizes_str = ", ".join(f"{w}x{h}" for w, h in planned_sizes) if planned_sizes else "none"
        all_notes = input_warnings + schema_issues
        shown = all_notes[:6]
        if len(all_notes) > 6:
            shown.append(f"+{len(all_notes) - 6} more (see console)")
        notes_str = f" | Notes: {'; '.join(shown)}" if shown else ""
        info = (
            f"Refs: {len(processed_images)} [{ref_sizes_str}] ({total_ref_tokens:,} / {IDEOGRAM46_MAX_REF_TOKENS:,} tokens) | "
            f"Canvas: {out_w}x{out_h} ({out_mp:.2f} MP) | "
            f"Text: {text_tokens:,} / {IDEOGRAM46_MAX_TEXT_TOKENS:,} tokens{mp_status}{prefix_status}{weight_status} | "
            f"Caption: {schema_status}{text_warn}{notes_str}"
        )

        ref_out = processed_images[0] if processed_images else None

        return io.NodeOutput(positive, out_model, empty_latent, out_w, out_h, final_caption, info, ref_out)


class RBGIdeogram46TextEncodeExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [RBGIdeogram46TextEncode]


async def comfy_entrypoint() -> RBGIdeogram46TextEncodeExtension:
    return RBGIdeogram46TextEncodeExtension()
