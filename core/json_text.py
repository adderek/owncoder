"""One reader for JSON that a model was asked to answer with.

Models wrap it in thoughts, fences, an introduction or a closing remark. A
dozen private parsers each coped with some of these; a remark with a brace in
it, or a <think> block, made most of them drop a good answer.
"""
from __future__ import annotations

import json
import re

_DECODER = json.JSONDecoder()
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_THINK_END_RE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)
_FENCE_RE = re.compile(r"```[a-zA-Z]*[ \t]*\r?\n?(.*?)```", re.DOTALL)


def _without_thoughts(text: str) -> str:
    text = _THINK_RE.sub("", text)
    # Some chat templates open the block themselves: only its end is left.
    ends = list(_THINK_END_RE.finditer(text))
    return text[ends[-1].end():] if ends else text


def _load(text: str):
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _values(text: str):
    """(length, value) of each JSON object or list in *text*, outermost first."""
    i = 0
    while True:
        starts = [p for p in (text.find("{", i), text.find("[", i)) if p >= 0]
        if not starts:
            return
        i = min(starts)
        try:
            value, end = _DECODER.raw_decode(text, i)
        except json.JSONDecodeError as exc:
            if exc.pos >= len(text.rstrip()) or exc.msg.startswith("Unterminated string"):
                return      # cut off: what follows are parts of it, not answers
            i += 1
            continue
        except RecursionError:
            return
        yield end - i, value
        i = i + 1 if value else end


def extract_json(text: str | None, kind: type | tuple[type, ...] = dict,
                 keys: tuple[str, ...] = ()):
    """The JSON value of type *kind* in a model's answer, or None.

    *keys*: an object counts only if it has one of them, so that an example, or
    one element of a list that was not asked for, is not taken for the answer.
    Of several candidates the longest wins, the later one if equal.
    """
    def fits(value) -> bool:
        if not isinstance(value, kind):
            return False
        return not (keys and isinstance(value, dict)) or any(k in value for k in keys)

    text = (text or "").strip()
    whole = _load(text)
    if fits(whole):
        return whole
    text = _without_thoughts(text).strip()
    for candidate in (text, *(m.group(1) for m in _FENCE_RE.finditer(text))):
        value = _load(candidate.strip())
        if fits(value):
            return value
    best, best_len = None, 0
    for length, value in _values(text):
        if length >= best_len and fits(value):
            best, best_len = value, length
    return best
