"""Small helpers shared by the parts of the web UI."""
from __future__ import annotations

import json
import re

from agent.ui import tool_summary as _tool_summary


# Rich style tags leak into slash-command output written for the terminal UIs
# ([bold]…[/bold]); the browser shows them literally. Strip style-word tags
# only — bracketed data like [embeddings] or [local] must survive.
_RICH_STYLE_WORDS = (
    "bold|dim|italic|underline|strike|blink|reverse|"
    "red|green|yellow|blue|cyan|magenta|white|black"
)
_RICH_TAG_RE = re.compile(
    rf"\[/?(?:{_RICH_STYLE_WORDS})(?:\s+(?:{_RICH_STYLE_WORDS}))*\]")


def _strip_rich(text: str) -> str:
    return _RICH_TAG_RE.sub("", text)


def _args_preview(args, limit: int = 200) -> str:
    """Human preview of a tool-call arguments payload.

    The turn engine hands the model's raw JSON string through; decode it so
    non-ASCII text shows as characters, not \\uXXXX escapes (parity with the
    terminal UI's preview).
    """
    try:
        parsed = json.loads(args) if isinstance(args, str) else (args or {})
    except Exception:
        return str(args)[:limit]
    if not isinstance(parsed, dict):
        return str(parsed)[:limit]
    return ", ".join(f"{k}={v!r}"[:80] for k, v in list(parsed.items())[:3])[:limit]


def _args_full(args, limit: int = 4000) -> str:
    """Full pretty-printed tool arguments for the expandable detail row."""
    try:
        parsed = json.loads(args) if isinstance(args, str) else args
        text = json.dumps(parsed, ensure_ascii=False, indent=2)
    except Exception:
        text = str(args)
    return text[:limit] + ("…" if len(text) > limit else "")


def _result_preview(result, limit: int = 4000) -> str:
    """What a tool returned, shortened for the browser.

    Tool output is unbounded — a read_file on a big file, a build log — and it
    is streamed to every connected client, so the live event carries a head
    slice. The whole thing stays in the session's tool_calls.jsonl side-log.
    """
    if result is None:
        return ""
    if not isinstance(result, str):
        try:
            result = json.dumps(result, ensure_ascii=False, indent=2)
        except Exception:
            result = str(result)
    # Tool results are usually JSON envelopes; unwrap the common ones so the
    # fold shows the output rather than a quoted blob of it.
    try:
        parsed = json.loads(result)
        if isinstance(parsed, dict):
            for key in ("output", "stdout", "content", "text", "result", "error"):
                if isinstance(parsed.get(key), str):
                    result = parsed[key]
                    break
            else:
                result = json.dumps(parsed, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return result[:limit] + ("…" if len(result) > limit else "")


def _rank_paths(paths: list[str], query: str, limit: int) -> list[str]:
    """Rank by where the query hits: basename first, then anywhere in the path.

    A subsequence fallback catches the way people actually type a path —
    "uihttp" for "agent/ui/http_loop.py" — without pulling in a fuzzy library.
    """
    q = (query or "").strip().lower()
    if not q:
        return sorted(paths)[:limit]
    base_hits, path_hits, fuzzy_hits = [], [], []
    for p in paths:
        low = p.lower()
        base = low.rsplit("/", 1)[-1]
        if base.startswith(q):
            base_hits.append(p)
        elif q in base:
            base_hits.append(p)
        elif q in low:
            path_hits.append(p)
        elif _subsequence(q, low):
            fuzzy_hits.append(p)
        if len(base_hits) >= limit:
            break
    # Shallower paths first *within* a tier — sorting across tiers would let a
    # loose subsequence match outrank a real basename hit.
    def _shallow(items):
        return sorted(items, key=lambda p: (len(p.split("/")), len(p)))

    ranked = _shallow(base_hits) + _shallow(path_hits) + _shallow(fuzzy_hits)
    return ranked[:limit]


def _subsequence(needle: str, hay: str) -> bool:
    it = iter(hay)
    return all(ch in it for ch in needle)


def _agent_of(server):
    """The local Agent behind a UI server, or None when it is a remote bridge."""
    return getattr(server, "_agent", None)


def _agent_config(server):
    a = _agent_of(server)
    return None if a is None else a.config


def _configure_tool_summary(server) -> None:
    """Point the fold summary builder at the live `[ui] tool_summary` config."""
    def _spec():
        cfg = _agent_config(server)
        return getattr(getattr(cfg, "ui", None), "tool_summary", None)
    _tool_summary.configure(_spec)
