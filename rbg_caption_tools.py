# SPDX-License-Identifier: GPL-3.0-or-later
"""
Caption tools for RBG Ideogram 4.6 Text Encode.

Three independent layers, from safest to most opinionated:

1. repair_json_text()   Fixes JSON that does not parse (trailing commas, single quotes, Python literals,
                        missing commas between objects, a caption cut off at max_length).
                        Deterministic. Never invents content.
2. official_warnings()  A port of the rules in Ideogram's own caption_verifier.py, so the node can say
                        "the official pipeline would raise on this". Tests compare it against the real
                        file on hundreds of mutated captions.
3. lint()               Quality hints (hedging, missing "image N", contradictions, tiny boxes ...).
                        Report only. Never changes the caption.
"""

from __future__ import annotations

import json
import re
from typing import Sequence

# --------------------------------------------------------------------------- 1. JSON repair

_LITERALS = {"True": "true", "False": "false", "None": "null"}


def _fix_pass(text: str) -> tuple[str, list[str], dict[str, int]]:
    """One string-aware scan. Returns (fixed_text, still_open_brackets, counted_notes)."""
    out: list[str] = []
    notes: dict[str, int] = {}
    stack: list[str] = []

    def note(key: str) -> None:
        notes[key] = notes.get(key, 0) + 1

    i, n = 0, len(text)
    last_sig = ""            # last significant output character outside strings
    while i < n:
        ch = text[i]

        if ch in "\"'":
            quote = ch
            if quote == "'":
                note("single-quoted strings")
            buf = ['"']
            i += 1
            closed = False
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    buf.append("'" if nxt == "'" and quote == "'" else c + nxt)
                    i += 2
                    continue
                if c == quote:
                    closed = True
                    i += 1
                    break
                buf.append('\\"' if (c == '"' and quote == "'") else c)
                i += 1
            if last_sig in ('"', "}", "]") or last_sig.isalnum() and last_sig != "":
                # a value ended and a new string starts with no comma
                if stack:
                    out.append(",")
                    note("missing commas")
            out.append("".join(buf))
            if closed:
                out.append('"')
            else:
                out.append('"')
                note("__cut_string")
            last_sig = '"'
            continue

        if ch in "{[":
            if last_sig in ("}", "]", '"') or (last_sig.isalnum() and last_sig):
                if stack:
                    out.append(",")
                    note("missing commas")
            stack.append("}" if ch == "{" else "]")
            out.append(ch)
            last_sig = ch
            i += 1
            continue

        if ch in "}]":
            if stack and stack[-1] == ch:
                stack.pop()
            elif stack:
                # mismatched closer: close what is open first
                while stack and stack[-1] != ch:
                    out.append(stack.pop())
                    note("__mismatch")
                if stack:
                    stack.pop()
            out.append(ch)
            last_sig = ch
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j >= n:
                note("__trailing_comma_at_end")
                i += 1
                continue
            if text[j] in "}]":
                note("trailing commas")
                i += 1
                continue
            if text[j] == ",":
                note("doubled commas")
                i += 1
                continue
            out.append(",")
            last_sig = ","
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            if word in _LITERALS:
                word = _LITERALS[word]
                note("Python literals (True/False/None)")
            if last_sig in ("}", "]", '"') and stack:
                out.append(",")
                note("missing commas")
            out.append(word)
            last_sig = word[-1]
            i = j
            continue

        if ch.isdigit() or ch == "-":
            j = i
            while j < n and (text[j].isdigit() or text[j] in "+-.eE"):
                j += 1
            if last_sig in ("}", "]", '"') and stack:
                out.append(",")
                note("missing commas")
            out.append(text[i:j])
            last_sig = "0"
            i = j
            continue

        out.append(ch)
        if not ch.isspace():
            last_sig = ch
        i += 1

    return "".join(out), stack, notes


def repair_json_text(raw: str) -> tuple[dict | None, list[str]]:
    """
    Try to turn almost-JSON into a dict. Returns (parsed_or_None, notes).
    The object is the first '{' to the end of the text; trailing chatter is the caller's business.
    """
    text = raw.strip().lstrip("﻿")
    start = text.find("{")
    if start < 0:
        return None, []
    text = text[start:]
    text = text.replace("“", '"').replace("”", '"') if _looks_smart_quoted(text) else text

    fixed, stack, notes = _fix_pass(text)
    msgs: list[str] = []
    for key, count in notes.items():
        if key.startswith("__"):
            continue
        msgs.append(f"{key} ({count})" if count > 1 else key)

    cut = False
    if notes.get("__cut_string") or stack or notes.get("__trailing_comma_at_end"):
        cut = True
        tail = fixed
        # remove a dangling key / separator left by the cut
        for _ in range(3):
            tail = re.sub(r",?\s*\"(?:[^\"\\]|\\.)*\"\s*:\s*$", "", tail)   # "key": with no value
            tail = re.sub(r",\s*$", "", tail)
            tail = re.sub(r":\s*$", "", tail)
            if stack and stack[-1] == "}" and re.search(r"[{,]\s*\"(?:[^\"\\]|\\.)*\"\s*$", tail):
                # a lone key with no colon inside an object
                tail = re.sub(r",?\s*\"(?:[^\"\\]|\\.)*\"\s*$", "", tail)
        fixed = tail + "".join(reversed(stack))

    try:
        obj, end = json.JSONDecoder(strict=False).raw_decode(fixed)
    except json.JSONDecodeError:
        return None, []
    if not isinstance(obj, dict):
        return None, []

    if cut:
        msgs.append(
            f"caption was cut off (closed {len(stack)} open bracket(s)); the last entry may be incomplete. "
            "Raise Magic Prompt max_length"
        )
    if not msgs:
        msgs.append("fixed minor JSON syntax (control characters or spacing)")
    return obj, ["Repaired JSON syntax: " + "; ".join(msgs)]


def _looks_smart_quoted(text: str) -> bool:
    return "“" in text and '"' not in text[:30]


# --------------------------------------------------------------------------- 2. official rules (port)

_T2I_TOP = frozenset({"high_level_description", "style_description", "compositional_deconstruction"})
_STYLE_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
_STYLE_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
_STYLE_KNOWN = frozenset({"aesthetics", "lighting", "photo", "art_style", "medium", "color_palette"})
_ELEM_OBJ = ("type", "bbox", "desc", "color_palette")
_ELEM_TEXT = ("type", "bbox", "text", "desc", "color_palette")
_ELEM_KNOWN = frozenset({"type", "bbox", "text", "desc", "color_palette"})
_IC_ORDER = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)
_NON_ASCII_ESC = re.compile(
    r"\\u(?:00[89a-fA-F][0-9a-fA-F]|0[1-9a-fA-F][0-9a-fA-F]{2}|[1-9a-fA-F][0-9a-fA-F]{3})"
)


def _order(obj: dict, expected: Sequence[str], path: str, w: list[str]) -> None:
    present = tuple(k for k in obj if k in expected)
    if present != tuple(expected):
        w.append(f"{path}: key order is {present}, expected {tuple(expected)}")
    extra = [k for k in obj if k not in expected]
    if extra:
        w.append(f"{path}: keys {extra} are not allowed in this context")


def _unknown(obj: dict, known, path: str, w: list[str]) -> None:
    unknown = [k for k in obj if k not in known]
    if unknown:
        w.append(f"{path}: unknown keys {unknown} (not in schema)")


def _palette(p, path: str, mx: int, w: list[str]) -> None:
    if not isinstance(p, list):
        w.append(f"{path}: expected a list")
        return
    if len(p) > mx:
        w.append(f"{path}: too many colors ({len(p)}), expected at most {mx}")
        return
    for i, c in enumerate(p):
        if not isinstance(c, str) or len(c) != 7 or c[0] != "#" or not all(x in "0123456789ABCDEF" for x in c[1:]):
            w.append(f"{path}[{i}]: '{c}' is not a valid #RRGGBB hex color")


def official_warnings(caption, raw_text: str | None = None) -> list[str]:
    """Same rules and same control flow as Ideogram's CaptionVerifier.verify (+ the ensure_ascii check)."""
    w: list[str] = []
    if raw_text is not None and _NON_ASCII_ESC.search(raw_text) and not any(ord(c) > 0x7F for c in raw_text):
        w.append("raw text: non-ASCII unicode escapes and no literal non-ASCII characters (ensure_ascii=True?)")

    if not isinstance(caption, dict):
        return w + [f"root: expected a JSON object (dict), got {type(caption).__name__}"]

    if "instruction_caption" in caption:
        _unknown(caption, frozenset({"instruction_caption"}), "root", w)
        ic = caption["instruction_caption"]
        if not isinstance(ic, dict):
            return w + ["instruction_caption: expected a dict"]
        missing = [k for k in _IC_ORDER if k not in ic]
        if missing:
            return w + [f"instruction_caption: keys {missing} must exist"]
        _order(ic, _IC_ORDER, "instruction_caption", w)
        if not isinstance(ic["high_level_instruction"], str):
            w.append("instruction_caption.high_level_instruction: expected a string")
        for key in _IC_ORDER[1:]:
            entries = ic[key]
            if not isinstance(entries, list):
                w.append(f"instruction_caption.{key}: expected a list")
                continue
            for i, e in enumerate(entries):
                path = f"instruction_caption.{key}[{i}]"
                if not isinstance(e, dict):
                    w.append(f"{path}: expected a dict")
                    continue
                miss = [k for k in ("type", "desc") if k not in e]
                if miss:
                    w.append(f"{path}: keys {miss} must exist")
                    continue
                _order(e, ("type", "desc"), path, w)
                for f in ("type", "desc"):
                    if not isinstance(e[f], str):
                        w.append(f"{path}.{f}: expected a string")
        return w

    _unknown(caption, _T2I_TOP, "root", w)
    if "high_level_description" in caption and not isinstance(caption["high_level_description"], str):
        w.append("high_level_description: expected a string")

    if "style_description" in caption:
        sd = caption["style_description"]
        if not isinstance(sd, dict):
            w.append("style_description: expected a dict")
        else:
            _unknown(sd, _STYLE_KNOWN, "style_description", w)
            has_p, has_a = "photo" in sd, "art_style" in sd
            if has_p and has_a:
                w.append("style_description: contains both 'photo' and 'art_style'; expected exactly one")
            elif not has_p and not has_a:
                w.append("style_description: expected one of 'photo' or 'art_style'")
            else:
                order = _STYLE_ART if has_a else _STYLE_PHOTO
                order = tuple(k for k in order if k != "color_palette" or "color_palette" in sd)
                _order(sd, order, "style_description", w)
                if "color_palette" in sd:
                    _palette(sd["color_palette"], "style_description.color_palette", 16, w)

    if "compositional_deconstruction" not in caption:
        w.append("root: 'compositional_deconstruction' must exist")
        return w
    cd = caption["compositional_deconstruction"]
    if not isinstance(cd, dict):
        return w + ["compositional_deconstruction: expected a dict"]
    if "background" not in cd:
        return w + ["compositional_deconstruction: 'background' must exist"]
    if not isinstance(cd["background"], str):
        return w + ["compositional_deconstruction.background: expected a string"]
    if "elements" not in cd:
        return w + ["compositional_deconstruction: 'elements' must exist"]
    _order(cd, ("background", "elements"), "compositional_deconstruction", w)
    elements = cd["elements"]
    if not isinstance(elements, list):
        return w + ["compositional_deconstruction.elements: expected a list"]
    for i, el in enumerate(elements):
        if not isinstance(el, dict):
            w.append(f"elements[{i}]: expected a dict")
            continue
        _unknown(el, _ELEM_KNOWN, f"elements[{i}]", w)
        if "type" not in el:
            w.append(f"elements[{i}]: 'type' must exist")
            continue
        if el.get("type") not in ("obj", "text"):
            w.append(f"elements[{i}]: 'type' must be one of obj/text")
            continue
        base = _ELEM_TEXT if el["type"] == "text" else _ELEM_OBJ
        order = tuple(k for k in base if k not in ("bbox", "color_palette") or k in el)
        _order(el, order, f"elements[{i}]", w)
        if "bbox" in el:
            b = el["bbox"]
            if not isinstance(b, list) or len(b) != 4:
                w.append(f"elements[{i}].bbox: expected [ymin, xmin, ymax, xmax]")
            elif not all(isinstance(v, int) for v in b):
                w.append(f"elements[{i}].bbox: all values must be int")
            else:
                if not all(0 <= v <= 1000 for v in b):
                    w.append(f"elements[{i}].bbox: values must be in [0, 1000], got {b}")
                if b[0] > b[2]:
                    w.append(f"elements[{i}].bbox: ymin ({b[0]}) > ymax ({b[2]})")
                if b[1] > b[3]:
                    w.append(f"elements[{i}].bbox: xmin ({b[1]}) > xmax ({b[3]})")
        if "color_palette" in el:
            _palette(el["color_palette"], f"elements[{i}].color_palette", 5, w)
    return w


# --------------------------------------------------------------------------- 3. lint (report only)

_HEDGE_RE = re.compile(r"\b(maybe|perhaps|possibly|probably|something like|or so|and/or|either)\b|\bor\b", re.I)
_IMAGE_REF_RE = re.compile(r"\bimage\s*(\d+)\b", re.I)
_STOP = frozenset("the a an of and or to in on at with from is are be it its this that for as by same keep stay".split())
_CHANGE_SUFFIX = ("_modify", "_move", "_add", "_remove")


def _words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and len(w) > 2}


def _jaccard(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    y0, x0 = max(a[0], b[0]), max(a[1], b[1])
    y1, x1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, y1 - y0) * max(0, x1 - x0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def lint(caption: dict, n_refs: int | None = None) -> list[str]:
    """Quality hints. Never raises on odd input; returns [] when the caption is not a dict."""
    if not isinstance(caption, dict):
        return []
    try:
        if isinstance(caption.get("instruction_caption"), dict):
            return _lint_edit(caption["instruction_caption"], n_refs)
        if "compositional_deconstruction" in caption:
            return _lint_t2i(caption)
    except (TypeError, ValueError, KeyError, AttributeError):
        return []
    return []


def _lint_edit(ic: dict, n_refs: int | None) -> list[str]:
    out: list[str] = []
    hl = ic.get("high_level_instruction")
    if not isinstance(hl, str) or not hl.strip():
        out.append("high_level_instruction is empty; write one sentence relating the output to the references")
    elif n_refs and not _IMAGE_REF_RE.search(hl):
        out.append("high_level_instruction never mentions 'image N'; relate the output to the reference images")

    lists = {k: ic.get(k) if isinstance(ic.get(k), list) else [] for k in _IC_ORDER[1:]}
    n_changes = len(lists["content_change_instructions"]) + len(lists["style_change_instructions"])
    if n_changes == 0:
        out.append("no change instructions at all; the model has nothing to change")
    elif n_changes > 3:
        out.append(f"{n_changes} separate changes in one caption; edits are most reliable one change at a time")

    seen: set[tuple[str, str, str]] = set()
    for key, items in lists.items():
        is_keep = "stay_the_same" in key
        for i, e in enumerate(items):
            if not isinstance(e, dict):
                continue
            t, d = str(e.get("type", "")), str(e.get("desc", ""))
            where = f"{key}[{i}]"
            dk = (key, t, d.strip().lower())
            if dk in seen:
                out.append(f"{where}: duplicate of an earlier entry")
            seen.add(dk)
            if len(d.strip()) < 10:
                out.append(f"{where}: description is very short ({len(d.strip())} chars)")
            if len(d) > 400:
                out.append(f"{where}: description is very long ({len(d)} chars); split or shorten")
            hedge = _HEDGE_RE.search(d)
            if hedge:
                out.append(f"{where}: hedging word '{hedge.group(0)}'; say one thing, not alternatives")
            nums = [int(x) for x in _IMAGE_REF_RE.findall(d)]
            if n_refs is not None and any(x < 1 or x > n_refs for x in nums):
                out.append(f"{where}: cites image {max(nums)} but only {n_refs} reference image(s) are connected")
            reference_like = ":" in t or t in ("background_reference", "layout_reference", "style_reference")
            if n_refs and n_refs >= 2 and reference_like and not nums:
                out.append(f"{where}: does not say which image it takes from ('image 1', 'image 2'...)")
            if not is_keep and (t.endswith("_same") or t == "background_reference"):
                out.append(f"{where}: type '{t}' means 'keep' but it is in a change list")
            if is_keep and t.endswith(_CHANGE_SUFFIX):
                out.append(f"{where}: type '{t}' means 'change' but it is in a keep list")
            if not is_keep and t.endswith("_remove") and n_refs and n_refs >= 2:
                out.append(f"{where}: '*_remove' is meant for single-reference edits")

    pairs = (
        ("content_change_instructions", "content_that_stay_the_same"),
        ("style_change_instructions", "style_that_stay_the_same"),
    )
    for ck, kk in pairs:
        for i, c in enumerate(lists[ck]):
            for j, k in enumerate(lists[kk]):
                if isinstance(c, dict) and isinstance(k, dict) and _jaccard(str(c.get("desc", "")), str(k.get("desc", ""))) >= 0.6:
                    out.append(f"{ck}[{i}] and {kk}[{j}] describe almost the same thing; one may contradict the other")
    return out


def _lint_t2i(cap: dict) -> list[str]:
    out: list[str] = []
    sd = cap.get("style_description")
    if isinstance(sd, dict):
        for k in ("aesthetics", "lighting", "medium"):
            if not str(sd.get(k, "")).strip():
                out.append(f"style_description.{k} is missing or empty")
        if "color_palette" in sd and sd["color_palette"] == []:
            out.append("style_description.color_palette is empty")

    cd = cap.get("compositional_deconstruction")
    if not isinstance(cd, dict):
        return out
    if not str(cd.get("background", "")).strip():
        out.append("compositional_deconstruction.background is empty")
    elems = cd.get("elements")
    if not isinstance(elems, list):
        return out
    if not elems:
        out.append("no elements; the layout is left entirely to the model")
    if len(elems) > 25:
        out.append(f"{len(elems)} elements; very long captions use many text tokens")

    with_box = [i for i, e in enumerate(elems) if isinstance(e, dict) and "bbox" in e]
    if with_box and len(with_box) < len(elems):
        out.append(f"boxes on only {len(with_box)} of {len(elems)} elements; mixed layouts are harder to follow")

    seen: set[tuple[str, str, str]] = set()
    boxes: list[tuple[int, str, list[int]]] = []
    for i, e in enumerate(elems):
        if not isinstance(e, dict):
            continue
        t, d = str(e.get("type", "")), str(e.get("desc", "")).strip()
        if not d:
            out.append(f"elements[{i}]: empty desc")
        # Two text elements may share one typography description; they differ by the words they render.
        key = (t, d.lower(), str(e.get("text", "")).strip().lower() if t == "text" else "")
        if key in seen and d:
            out.append(f"elements[{i}]: duplicate of an earlier element")
        seen.add(key)
        if t == "text" and not str(e.get("text", "")).strip():
            out.append(f"elements[{i}]: text element without any text")
        b = e.get("bbox")
        if isinstance(b, list) and len(b) == 4 and all(isinstance(v, int) for v in b):
            if b[0] == b[2] or b[1] == b[3]:
                out.append(f"elements[{i}]: zero-area box {b}")
            elif (b[2] - b[0]) < 20 or (b[3] - b[1]) < 20:
                out.append(f"elements[{i}]: very small box {b} (under 2% of the canvas on a side)")
            boxes.append((i, t, b))
    for a in range(len(boxes)):
        for c in range(a + 1, len(boxes)):
            if boxes[a][1] == boxes[c][1] and _iou(boxes[a][2], boxes[c][2]) > 0.85:
                out.append(f"elements[{boxes[a][0]}] and elements[{boxes[c][0]}]: almost identical boxes")
    return out