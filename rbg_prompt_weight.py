# SPDX-License-Identifier: GPL-3.0-or-later
"""
Shared per-token prompt weighting for RBG Suite text-encode nodes.

What it does
    * (word:1.5)  -> raises attention to those tokens (bias on the attention logits)
    * (word:0.5)  -> lowers them (value vectors scaled)
    * (word:-1)   -> negative weight in the positive prompt (value vectors scaled, sign flips)
    * [a|b]       -> blend of two prompts (plain-text prompts only)

Why it is a separate file
    Every node used to carry its own copy, and every copy broke in its own way.
    Keep ONE implementation here, give it a model adapter (the few arguments below),
    and run tests/test_prompt_weight.py before shipping a change.

Rules this module guarantees (each one is covered by a test)
    1. Weights OFF -> the text is tokenized exactly as written. Parentheses are never touched.
    2. JSON captions -> only the explicit form (phrase:number) is markup. Plain (x) and ((x)) stay literal.
    3. Plain-text prompts -> ComfyUI syntax: (x:w), (x), ((x)), and \\( \\) for literal brackets.
    4. Weights are mapped to token positions with the real tokenizer (character offsets).
       If that fails, the caller is told (mapped_ok=False) and a warning is logged. Never silent.
    5. The model wrapper picks the closest prompt entry per batch row. Prompts WITHOUT weights are
       registered too, so an unweighted prompt can never inherit another prompt's weights.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

import comfy.patcher_extension
import comfy.sd1_clip as sd1_clip

# (phrase:number), no nested brackets. Number may be negative.
WEIGHT_SYNTAX_RE = re.compile(r"\(([^()]+?):\s*([+-]?\d+(?:\.\d+)?)\)")
BLEND_SYNTAX_RE = re.compile(r"\[[^\[\]]*\|[^\[\]]*\]")

# Cosine similarity needed before a context row is treated as "this prompt's row".
# Identical tensors score ~1.0 even in bf16; the best-scoring entry wins, so this only has to
# reject unrelated prompts.
MATCH_COSINE = 0.995


# --------------------------------------------------------------------------- markup


# Text that must reach the model untouched in a JSON caption: the value of every "text" key (the words to
# render) and anything between escaped quotes inside a string, e.g. ... with text \"Menu (Day: 2)\" ...
_JSON_TEXT_VALUE_RE = re.compile(r'"text"\s*:\s*"((?:[^"\\]|\\.)*)"')
_JSON_ESCAPED_QUOTE_RE = re.compile(r'\\"(.*?)\\"')


def _protected_spans(text: str) -> list[tuple[int, int]]:
    spans = [m.span(1) for m in _JSON_TEXT_VALUE_RE.finditer(text)]
    spans += [m.span(1) for m in _JSON_ESCAPED_QUOTE_RE.finditer(text)]
    return spans


def _weight_matches(text: str, is_json: bool):
    """Weight markup matches. In a JSON caption, '(phrase: number)' inside text to be rendered is that text,
    not markup, so it is skipped."""
    matches = list(WEIGHT_SYNTAX_RE.finditer(text))
    if not is_json or not matches:
        return matches
    guard = _protected_spans(text)
    return [m for m in matches if not any(a <= m.start() and m.end() <= b for a, b in guard)]


def has_weight_markup(text: str, is_json: bool) -> bool:
    if _weight_matches(text, is_json):
        return True
    if is_json:
        return False
    return "((" in text or bool(BLEND_SYNTAX_RE.search(text))


def _parse_explicit(text: str) -> tuple[str, list[tuple[int, int, float]]]:
    """Only (phrase:number). Everything else, brackets included, stays exactly as written.
    Text to be rendered (a "text" value or a quoted string) is never read as markup."""
    parts: list[str] = []
    spans: list[tuple[int, int, float]] = []
    cursor = 0
    out_len = 0
    for m in _weight_matches(text, True):
        before = text[cursor:m.start()]
        parts.append(before)
        out_len += len(before)
        phrase = m.group(1)
        parts.append(phrase)
        w = float(m.group(2))
        if w != 1.0 and phrase:
            spans.append((out_len, out_len + len(phrase), w))
        out_len += len(phrase)
        cursor = m.end()
    parts.append(text[cursor:])
    return "".join(parts), spans


def _parse_comfy(text: str) -> tuple[str, list[tuple[int, int, float]]]:
    """ComfyUI syntax for plain-text prompts: (x:w), (x), ((x)), \\( \\)."""
    escaped = sd1_clip.escape_important(text)
    parts: list[str] = []
    spans: list[tuple[int, int, float]] = []
    cursor = 0
    for seg_text, w in sd1_clip.token_weights(escaped, 1.0):
        plain = sd1_clip.unescape_important(seg_text)
        if float(w) != 1.0 and plain:
            spans.append((cursor, cursor + len(plain), float(w)))
        cursor += len(plain)
        parts.append(plain)
    return "".join(parts), spans


def parse_markup(text: str, is_json: bool) -> tuple[str, list[tuple[int, int, float]]]:
    """Returns (clean_text, [(char_start, char_end, weight), ...]) over clean_text."""
    return _parse_explicit(text) if is_json else _parse_comfy(text)


def expand_blends(text: str, is_json: bool) -> list[str]:
    """[cat|fox] -> ['cat', 'fox'] (recursive). [cat|fox:1.2] -> weight applies to the option."""
    if is_json:
        return [text]
    match = BLEND_SYNTAX_RE.search(text)
    if not match:
        return [text]

    prefix = text[: match.start()]
    suffix = text[match.end():]
    expanded: list[str] = []
    for opt in match.group(0)[1:-1].split("|"):
        opt = opt.strip()
        colon = opt.rfind(":")
        if colon > 0:
            tail = opt[colon + 1:].strip()
            try:
                float(tail)
                opt = f"({opt[:colon].strip()}:{tail})"
            except ValueError:
                pass
        expanded.extend(expand_blends(f"{prefix}{opt}{suffix}", is_json=False))
    return expanded or [text]


# --------------------------------------------------------------------------- tokenizing


@dataclass
class WeightedPrompt:
    tokens: dict
    weights: list[float]          # one per flat token, template tokens included
    prefix_len: int               # template tokens before the user text
    token_count: int              # all tokens including template
    wanted_spans: int = 0         # how many weighted phrases the markup asked for
    mapped_ok: bool = True        # False -> some requested weights could not be placed
    notes: list[str] = field(default_factory=list)


def _flatten(tokens_dict: dict) -> list:
    key = next(iter(tokens_dict))
    return [item[0] for chunk in tokens_dict[key] for item in chunk]


def _template_affixes(clip) -> tuple[int, int]:
    empty = _flatten(clip.tokenize(""))
    probe = _flatten(clip.tokenize("__RBG_PROBE_9173__"))
    pre = 0
    while pre < len(empty) and pre < len(probe) and empty[pre] == probe[pre]:
        pre += 1
    suf = 0
    limit = min(len(empty) - pre, len(probe) - pre)
    while suf < limit and empty[-1 - suf] == probe[-1 - suf]:
        suf += 1
    return pre, suf


def _inner_hf_tokenizer(clip):
    tok = getattr(clip, "tokenizer", None)
    sub_name = getattr(tok, "clip", None) if tok is not None else None
    sub = getattr(tok, sub_name, None) if sub_name else None
    return getattr(sub, "tokenizer", None) if sub is not None else None


def tokenize(clip, text: str, *, markup: bool, is_json: bool = False) -> WeightedPrompt:
    """
    markup=False: tokenized exactly as written, all weights 1.0 (rule 1).
    markup=True : markup is parsed per rules 2 and 3 and stripped before encoding.
    """
    if not markup:
        tokens = clip.tokenize(text)
        ids = _flatten(tokens)
        return WeightedPrompt(tokens, [1.0] * len(ids), 0, len(ids))

    clean_text, spans = parse_markup(text, is_json)
    tokens = clip.tokenize(clean_text)
    ids = _flatten(tokens)
    prefix_len, suffix_len = _template_affixes(clip)
    user_ids = ids[prefix_len: len(ids) - suffix_len if suffix_len else len(ids)]
    weights = [1.0] * len(ids)
    wp = WeightedPrompt(tokens, weights, prefix_len, len(ids), wanted_spans=len(spans))
    if not spans:
        return wp

    placed = 0
    hf = _inner_hf_tokenizer(clip)
    if hf is not None and getattr(hf, "is_fast", False):
        try:
            enc = hf(clean_text, add_special_tokens=False, return_offsets_mapping=True)
            hf_ids = list(enc["input_ids"])
            offsets = list(enc["offset_mapping"])
            if hf_ids == list(user_ids) and len(offsets) == len(user_ids):
                hit = set()
                for i, (a, b) in enumerate(offsets):
                    if b <= a:
                        continue
                    for si, (s0, s1, w) in enumerate(spans):
                        if b > s0 and a < s1:
                            weights[prefix_len + i] = w
                            hit.add(si)
                placed = len(hit)
        except (KeyError, TypeError, ValueError, NotImplementedError):
            placed = 0

    if placed == 0:
        # Slow tokenizer or ids did not match: compare tokenized prefixes instead.
        hit = 0
        for s0, s1, w in spans:
            before = _flatten(clip.tokenize(clean_text[:s0]))
            after = _flatten(clip.tokenize(clean_text[:s1]))
            b_u = before[prefix_len: len(before) - suffix_len if suffix_len else len(before)]
            a_u = after[prefix_len: len(after) - suffix_len if suffix_len else len(after)]
            ta = 0
            while ta < len(b_u) and ta < len(user_ids) and b_u[ta] == user_ids[ta]:
                ta += 1
            tb = ta
            while tb < len(a_u) and tb < len(user_ids) and a_u[tb] == user_ids[tb]:
                tb += 1
            if tb > ta:
                for i in range(ta, tb):
                    weights[prefix_len + i] = w
                hit += 1
        placed = hit

    if placed < len(spans):
        wp.mapped_ok = False
        msg = f"{len(spans) - placed} of {len(spans)} weighted phrase(s) could not be placed on tokens"
        wp.notes.append(msg)
        logging.warning("[RBG prompt weight] %s; those weights are NOT applied.", msg)
    return wp


# --------------------------------------------------------------------------- model patch


def _align(weights: list[float], prefix_len: int, seq_len: int) -> list[float]:
    total = len(weights)
    if seq_len == total:
        return weights
    if seq_len < total:
        dropped = total - seq_len
        return weights[dropped:] if dropped <= prefix_len else weights[:seq_len]
    return weights + [1.0] * (seq_len - total)


def build_entry(cond: torch.Tensor, wp: WeightedPrompt, strength: float) -> dict:
    """
    One entry per prompt branch, weighted or not. Unweighted entries have empty position lists;
    they exist so the wrapper can tell "this row is the unweighted prompt" from "no match".
    """
    seq_len = int(cond.shape[1])
    w_list = _align(wp.weights, wp.prefix_len, seq_len)
    v_pos, v_fac, k_pos, k_bias = [], [], [], []
    for idx, w in enumerate(w_list):
        if w < 1.0:
            v_pos.append(idx)
            v_fac.append(1.0 + (w - 1.0) * strength)
        elif w > 1.0:
            k_pos.append(idx)
            k_bias.append((w - 1.0) * strength)

    probe_dim = min(128, int(cond.shape[2]))
    probe = cond[0, :, :probe_dim].detach().float().reshape(-1).cpu()
    return {
        "seq_len": seq_len,
        "probe_dim": probe_dim,
        "probe_vec": F.normalize(probe, dim=0),
        "v_pos": v_pos,
        "v_fac": v_fac,
        "k_pos": k_pos,
        "k_bias": k_bias,
    }


def _make_attn_override(weights: tuple, prev_override):
    rows_v_t, v_idx_t, v_fac_t, bias = weights

    def override(func, q, k, v, heads, mask=None, **kwargs):
        skip_reshape = bool(kwargs.get("skip_reshape", False)) or (v.ndim == 4)

        if v_idx_t is not None:
            v = v.clone()
            if skip_reshape:
                v[rows_v_t, :, v_idx_t, :] *= v_fac_t.view(-1, 1, 1).to(v.dtype)
            else:
                v[rows_v_t, v_idx_t] = v[rows_v_t, v_idx_t] * v_fac_t.to(v.dtype)

        if bias is not None:
            n_k = k.shape[-2] if skip_reshape else k.shape[1]
            if n_k >= bias.shape[-1]:
                m = bias if bias.shape[-1] == n_k else F.pad(bias, (0, n_k - bias.shape[-1]))
                m = m.to(device=q.device, dtype=q.dtype)
                if mask is not None:
                    if mask.dtype == torch.bool:
                        base = torch.where(
                            mask,
                            torch.zeros((), device=mask.device, dtype=q.dtype),
                            torch.tensor(torch.finfo(q.dtype).min, device=mask.device, dtype=q.dtype),
                        )
                    else:
                        base = mask.to(device=q.device, dtype=q.dtype)
                    merged = base + m
                else:
                    merged = m
                return func(q, k, v, heads, mask=merged, **kwargs)

        if prev_override is not None:
            return prev_override(func, q, k, v, heads, mask=mask, **kwargs)
        return func(q, k, v, heads, mask=mask, **kwargs)

    return override


def match_entry(context_row: torch.Tensor, entries: list[dict]) -> tuple[dict | None, float]:
    """Best entry of the same length by cosine similarity; None if nothing is close enough."""
    best, best_cos = None, -1.0
    for entry in entries:
        if entry["seq_len"] != int(context_row.shape[0]):
            continue
        d = entry["probe_dim"]
        vec = F.normalize(context_row[:, :d].detach().float().reshape(-1), dim=0)
        cos = float(torch.dot(vec, entry["probe_vec"].to(device=vec.device)).item())
        if cos > best_cos:
            best, best_cos = entry, cos
    if best is None or best_cos < MATCH_COSINE:
        return None, best_cos
    return best, best_cos


def patch_model(model, entries: list[dict], wrapper_key: str, tag: str):
    """Clone the model and (re)install the weighting wrapper. No weighted entry -> plain clone."""
    clone = model.clone()
    clone.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, wrapper_key)
    if not any(e["v_pos"] or e["k_pos"] for e in entries):
        return clone

    state = {"hit": False, "miss": False}

    def wrapper(executor, x, timesteps, context, attention_mask=None, transformer_options=None, **kwargs):
        to = dict(transformer_options or {})
        if context is not None and context.ndim == 3:
            batch, ctx_len, dev = int(context.shape[0]), int(context.shape[1]), context.device
            rows_v, v_idx, v_fac = [], [], []
            bias = None
            matched = weighted_rows = 0
            for b in range(batch):
                entry, _ = match_entry(context[b], entries)
                if entry is None:
                    continue
                matched += 1
                if not (entry["v_pos"] or entry["k_pos"]):
                    continue
                weighted_rows += 1
                for pos, fac in zip(entry["v_pos"], entry["v_fac"]):
                    rows_v.append(b)
                    v_idx.append(pos)
                    v_fac.append(fac)
                if entry["k_pos"]:
                    if bias is None:
                        bias = torch.zeros((batch, 1, 1, ctx_len), device=dev, dtype=torch.float32)
                    bias[b, 0, 0, torch.tensor(entry["k_pos"], device=dev, dtype=torch.long)] = torch.tensor(
                        entry["k_bias"], device=dev, dtype=torch.float32
                    )

            if weighted_rows:
                if not state["hit"]:
                    state["hit"] = True
                    logging.info("[%s] Prompt weights applied to %d of %d context row(s).", tag, weighted_rows, batch)
                to["optimized_attention_override"] = _make_attn_override(
                    (
                        torch.tensor(rows_v, device=dev, dtype=torch.long) if v_idx else None,
                        torch.tensor(v_idx, device=dev, dtype=torch.long) if v_idx else None,
                        torch.tensor(v_fac, device=dev, dtype=torch.float32)[:, None] if v_idx else None,
                        bias,
                    ),
                    to.get("optimized_attention_override"),
                )
            elif matched == 0 and not state["miss"] and any(e["seq_len"] == ctx_len for e in entries):
                state["miss"] = True
                logging.warning(
                    "[%s] Prompt weights did not match the context tensor (len=%d); weighting skipped.",
                    tag, ctx_len,
                )
        return executor(x, timesteps, context, attention_mask, to, **kwargs)

    clone.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, wrapper_key, wrapper)
    return clone


# --------------------------------------------------------------------------- one call for the node


@dataclass
class EncodeResult:
    model: object
    conditioning: list
    max_tokens: int
    weighted_branches: int
    all_mapped: bool
    notes: list[str]


def encode_weighted(clip, model, text: str, strength: float, is_json: bool, wrapper_key: str, tag: str) -> EncodeResult:
    """Encode `text` with markup stripped and weights applied through the model wrapper."""
    branches = expand_blends(text, is_json=is_json)
    notes: list[str] = []
    if len(branches) > 8:
        msg = f"[a|b] blend expanded to {len(branches)} branches; each adds a sampler pass"
        notes.append(msg)
        logging.warning("[%s] %s.", tag, msg)

    cond_all: list = []
    entries: list[dict] = []
    max_tokens = 0
    all_mapped = True
    for branch in branches:
        wp = tokenize(clip, branch, markup=True, is_json=is_json)
        max_tokens = max(max_tokens, wp.token_count)
        all_mapped = all_mapped and wp.mapped_ok
        notes.extend(wp.notes)
        for cond, meta in clip.encode_from_tokens_scheduled(wp.tokens):
            cond_all.append([cond, meta])
            entries.append(build_entry(cond, wp, strength))

    weighted = sum(1 for e in entries if e["v_pos"] or e["k_pos"])
    return EncodeResult(patch_model(model, entries, wrapper_key, tag), cond_all, max_tokens, weighted, all_mapped, notes)