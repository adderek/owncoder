"""HTTP UI mode — hosts a local web chat and tells the user to open a browser.

Stdlib-only (ThreadingHTTPServer + SSE), same pattern as cli/serve.py.
The HTTP handler threads never touch the agent directly: prompts are handed to
the asyncio loop via call_soon_threadsafe, and live events flow back to the
browser through per-client SSE queues.
"""
from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import json
import logging
import os
import queue
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING

from agent.ui import tool_summary as _tool_summary
from agent.security import host_git as _hg

if TYPE_CHECKING:
    from agent.core.agent import Agent
    from agent.ui_server import UIServerProtocol

logger = logging.getLogger(__name__)

_QUIT = object()

# Seconds the loop guard waits for a browser answer before it auto-stops.
_LOOP_GUARD_TIMEOUT = 120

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


def _png_icon(size: int, bg=(0x1c, 0x1f, 0x26), fg=(0x6a, 0xa6, 0xff)) -> bytes:
    """The favicon as a real PNG, rasterised here rather than shipped.

    Android takes the SVG in the manifest, but iOS only accepts PNG for a
    home-screen icon, and a LAN agent on a phone is exactly where "add to home
    screen" earns its keep. A rounded square with a dot is little enough to
    draw by hand: no image library, no binary blob in the tree.
    """
    import struct
    import zlib

    r = size * 0.22          # corner radius
    cx = cy = (size - 1) / 2
    rad = size * 0.25        # dot radius
    rows = bytearray()
    for y in range(size):
        rows.append(0)       # PNG filter type 0 for this scanline
        for x in range(size):
            # Rounded-rect mask: only the corner quadrants are curved.
            dx = max(r - x, x - (size - 1 - r), 0.0)
            dy = max(r - y, y - (size - 1 - r), 0.0)
            inside = (dx * dx + dy * dy) <= r * r
            if not inside:
                rows.extend((0, 0, 0, 0))
                continue
            if (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad:
                rows.extend((*fg, 255))
            else:
                rows.extend((*bg, 255))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)   # 8-bit RGBA
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
            + chunk(b"IEND", b""))


_ICON_CACHE: dict[int, bytes] = {}


def _icon_png(size: int) -> bytes:
    if size not in _ICON_CACHE:
        _ICON_CACHE[size] = _png_icon(size)
    return _ICON_CACHE[size]


_MANIFEST = json.dumps({
    "name": "owncoder",
    "short_name": "owncoder",
    "start_url": "/",
    "display": "standalone",
    "background_color": "#16181d",
    "theme_color": "#1e2128",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png",
         "purpose": "any maskable"},
    ],
})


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


def _classify_verdict(call_id) -> dict | None:
    """Action-classifier verdict for one tool call (hover badge), None if the
    call was not classified or the classifier is not in use."""
    try:
        from agent.classify.guard import pop_call_verdict
        return pop_call_verdict(call_id)
    except Exception:
        return None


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


def _tc_field(tc, *path):
    """Read a tool-call field whether it is a dict or an SDK object."""
    cur = tc
    for key in path:
        if cur is None:
            return None
        cur = cur.get(key) if isinstance(cur, dict) else getattr(cur, key, None)
    return cur


#: How much of two answers has to line up before they are called the same
#: round. Long enough that two different answers cannot collide, short enough
#: to survive the suffixes the turn engine appends to the QA record (the
#: "[verify still failing…]" note) but not to the stored message.
_ANSWER_MATCH_CHARS = 120


def _same_answer(message_text: str, qa_text: str) -> bool:
    a, b = message_text.strip(), qa_text.strip()
    if not a or not b:
        return False
    if a == b:
        return True
    n = min(len(a), len(b), _ANSWER_MATCH_CHARS)
    return n >= 40 and a[:n] == b[:n]


def _qa_times(q: dict, a: dict) -> tuple[int | None, int | None]:
    """(sent, answered) in epoch ms for one Q/A turn; None when unknown.

    Both records are written when the turn ends, so the send time is the
    answer time minus the round's wall-clock duration."""
    from datetime import datetime
    try:
        end = datetime.fromisoformat(a.get("timestamp") or q.get("timestamp") or "").timestamp()
    except ValueError:
        return None, None
    dur = float(a.get("duration") or 0.0) if a else 0.0
    return int((end - dur) * 1000), (int(end * 1000) if a else None)


def _attach_qa(sid: str, messages: list[dict]) -> None:
    """Fill the replayed transcript in from the session's Q/A log.

    The message array is the model's context, not the conversation: it holds
    no clock, and compaction folds early turns into one summary. The Q/A log
    keeps every turn verbatim with its time. From it each round gets:

    - its changeset, on the assistant message that ended it;
    - ``ts`` (epoch ms) on the user message and on that closing answer;
    - turns that compaction folded away, put back in front of the compaction
      card as plain user/assistant pairs.

    Matching is by text, scanning forward. The obvious mapping — the Nth user
    message is turn N — is wrong: compaction rewrites the message array and
    turn ids restart in every process. A turn whose message cannot be found
    gets nothing attached: better a missing file list than one on the wrong
    round.
    """
    try:
        from agent.memory.qa_log import read_history_sync
        records = list(read_history_sync(sid))
    except Exception:
        logger.debug("http ui: qa attach failed to read qa log", exc_info=True)
        return
    from agent.core.changeset import from_a_data, to_json

    a_cursor = q_cursor = 0
    first_found: int | None = None
    for n, (_tid, q, a) in enumerate(records):
        sent, answered = _qa_times(q, a)
        question = (q.get("content") or "").strip()
        if question:
            for i in range(q_cursor, len(messages)):
                entry = messages[i]
                if entry.get("role") == "user" and (entry.get("content") or "").strip() == question:
                    if sent is not None:
                        entry["ts"] = sent
                    q_cursor = i + 1
                    first_found = n if first_found is None else first_found
                    break
        content = (a.get("content") or "").strip()
        if not content:
            continue
        for i in range(a_cursor, len(messages)):
            entry = messages[i]
            if entry.get("role") != "assistant":
                continue
            if not _same_answer(entry.get("content") or "", content):
                continue
            cs = from_a_data(a)
            if cs:
                entry["changeset"] = to_json(cs)
            if answered is not None:
                entry["ts"] = answered
            a_cursor = i + 1
            first_found = n if first_found is None else first_found
            break

    # Turns before the first one still in the array are the folded ones —
    # only when a compaction card says something was folded. A gap later on
    # is a rewind the user asked for, and must stay gone.
    boundary = next((i for i, m in enumerate(messages) if m.get("role") == "compaction"), None)
    folded = records[:first_found if first_found is not None else len(records)]
    if boundary is None or not folded:
        return
    restored: list[dict] = []
    for _tid, q, a in folded:
        sent, answered = _qa_times(q, a)
        if q.get("content"):
            restored.append({"role": "user", "content": q["content"], "ts": sent})
        if a.get("content"):
            entry = {"role": "assistant", "content": a["content"], "ts": answered}
            cs = from_a_data(a)
            if cs:
                entry["changeset"] = to_json(cs)
            restored.append(entry)
    messages[boundary:boundary] = restored


def _attach_session_rollup(messages: list[dict], rollup: "dict | None") -> None:
    """Hang the session total on the last round that has a changeset.

    Only the last one: the rollup is the session as it stands now, and printed
    under an earlier round it would claim a total that was not true when that
    round ended.
    """
    if not rollup:
        return
    for entry in reversed(messages):
        if entry.get("changeset"):
            entry["changeset"]["rollup"] = rollup
            return


#: A collapsed tool round as history_ops writes it into the assistant message.
_EXEC_RE = re.compile(
    r'^[ \t]*\[tool\] (\w+)\((.*?)\) → (.*)$', re.M)
#: The same round as sessions written before the tag form was dropped store it
#: (history_ops._tool_summary_line explains why it was). Resumed sessions must
#: keep unfolding into tool bubbles, so both shapes are replayed.
_EXEC_RE_LEGACY = re.compile(
    r'<agent_exec tool="([^"]*)" args="([^"]*)">(.*?)</agent_exec>', re.S)


def _exec_blocks(content: str) -> list[re.Match]:
    """Collapsed-round matches in `content`, current and legacy form, in order.

    Both regexes expose the same three groups (tool, args, result), so callers
    treat a match from either identically.
    """
    blocks = list(_EXEC_RE.finditer(content)) + list(_EXEC_RE_LEGACY.finditer(content))
    blocks.sort(key=lambda m: m.start())
    return blocks

#: Injected context that the live view never showed — similar-session recall,
#: transient note blocks. Replaying them as user messages is how a resumed
#: session grew bubbles nobody ever typed.
_HIDDEN_MARKERS = ("_similar_sessions_marker", "_notes_marker")

#: Notes the turn writes into history as user messages. They are stored with
#: `_injected_kind`; the prefixes recognise sessions written before that, and
#: the two flag markers cover the notes that carry no prefix at all.
_INJECTED_PREFIXES = (
    ("[verify]", "verify"),
    ("[goal check]", "goal check"),
    ("[loop guard", "loop guard"),
    ("[mid-turn message from user]", "mid-turn message"),
    ("Your last tool call could not be executed:", "tool retry"),
)
_INJECTED_FLAGS = (("_confidence_guard", "confidence guard"), ("_nudged", "nudge"))


def _injected_kind(message: dict) -> str:
    """Where a stored user message actually came from, "" if from the user."""
    kind = message.get("_injected_kind")
    if kind:
        return str(kind)
    for flag, name in _INJECTED_FLAGS:
        if message.get(flag):
            return name
    content = (message.get("content") or "").lstrip()
    for prefix, name in _INJECTED_PREFIXES:
        if content.startswith(prefix):
            return name
    return ""


def _unescape_exec(text: str) -> str:
    return (text.replace("&quot;", '"').replace("&gt;", ">").replace("&lt;", "<"))


def _side_log_records(sid: str, filename: str = "tool_calls.jsonl") -> dict:
    """seq → side-log record for one session, or {} when unavailable."""
    if not sid:
        return {}
    try:
        from agent.memory.session import get_session_full_dir
        path = get_session_full_dir(sid) / filename
        if not path.exists():
            return {}
        records: dict = {}
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if isinstance(rec.get("seq"), int):
                    records[rec["seq"]] = rec
        return records
    except Exception:
        logger.debug("http ui: %s unreadable for %s", filename, sid, exc_info=True)
        return {}


_SID_RE = re.compile(r"^[\w:.+-]{1,80}$")


def _tokstats_record(sid: str, seq: int) -> dict | None:
    """One token-confidence record (core/token_stats.py) from a session's side-log."""
    if not sid or not _SID_RE.match(sid) or ".." in sid:
        return None
    try:
        from agent.core.token_stats import SIDE_LOG_FILE
        from agent.memory.session import get_session_full_dir
        from agent.security import vault
        path = get_session_full_dir(sid) / SIDE_LOG_FILE
        if not path.exists():
            return None
        for rec in vault.iter_jsonl(path):
            if isinstance(rec, dict) and rec.get("seq") == seq:
                return rec
    except Exception:
        logger.debug("http ui: tokstats unreadable for %s", sid, exc_info=True)
    return None


def _tokwatch_by_ref(sid: str) -> dict[int, list[dict]]:
    """tokstats seq → compact token_watch events (core/token_watch.py), so a
    replayed confidence fold can show its alert before its rows are fetched."""
    if not sid or not _SID_RE.match(sid) or ".." in sid:
        return {}
    out: dict[int, list[dict]] = {}
    try:
        from agent.core.token_watch import SIDE_LOG_FILE
        from agent.memory.session import get_session_full_dir
        from agent.security import vault
        path = get_session_full_dir(sid) / SIDE_LOG_FILE
        if not path.exists():
            return {}
        for rec in vault.iter_jsonl(path):
            ref = rec.get("tokstats_ref") if isinstance(rec, dict) else None
            if isinstance(ref, int):
                out[ref] = [{k: ev.get(k) for k in ("kind", "severity", "action", "detail")}
                            for ev in rec.get("events") or [] if isinstance(ev, dict)]
    except Exception:
        logger.debug("http ui: tokwatch unreadable for %s", sid, exc_info=True)
    return out


def _unfold_round(m: dict, records: dict, result_limit: int) -> list[dict] | None:
    """Turn a collapsed assistant message back into call/result messages.

    History is stored folded: a round's tool calls become `<agent_exec>` tags
    inside the assistant text, with the full arguments and output in the
    side-log. Replayed as-is that markup rendered as prose, so a resumed
    session showed none of the tool folds the live one had. Rebuilding the
    call/result pairs here means one replay path for both.

    Returns None when the message holds no collapsed round.
    """
    # Collapsed lines carry the harness source marker (`¶ [tool] …`); the
    # regexes anchor on `[tool]`, so match on the text a human would read.
    from agent.core import markers as _markers
    content = _markers.strip(m.get("content") or "")
    blocks = _exec_blocks(content)
    if not blocks:
        return None

    # exec tags and _tool_refs are written in the same order by the collapser,
    # so position i in one is position i in the other.
    refs = [r for r in (m.get("_tool_refs") or []) if isinstance(r, int)]
    out: list[dict] = []
    calls: list[dict] = []
    results: list[dict] = []

    def _flush() -> None:
        if not calls:
            return
        out.append({"role": "assistant", "content": "", "tool_calls": list(calls)})
        out.extend(results)
        calls.clear()
        results.clear()

    cursor = 0
    for i, block in enumerate(blocks):
        # Prose the model wrote before this run of calls. Kept in place rather
        # than hoisted: it is what the live view showed before the tool folds,
        # and the round's closing chunk has to stay last so _attach_qa
        # can match it to the QA log's answer for that turn.
        prose = content[cursor:block.start()].strip()
        cursor = block.end()
        if prose:
            _flush()
            out.append({"role": "assistant", "content": prose})
        rec = records.get(refs[i]) if i < len(refs) else None
        cid = str((rec or {}).get("tool_call_id") or "") or f"replay-{id(m)}-{i}"
        if rec is not None:
            raw_args = json.dumps(rec.get("arguments"), ensure_ascii=False)
            calls.append({"id": cid, "name": rec.get("tool") or block.group(1),
                          "args": _args_preview(raw_args),
                          "args_full": _args_full(raw_args),
                          "summary": _tool_summary.summary(
                              rec.get("tool") or block.group(1), rec.get("arguments"))})
            results.append({"role": "tool", "id": cid,
                            "content": _result_preview(rec.get("result"), result_limit),
                            "ok": _tool_ok(rec.get("result"))})
        else:
            # No side-log row (older session, or the log was pruned): the tag
            # itself still carries the shortened argument and result the
            # collapser kept, which beats showing the raw markup.
            preview = _unescape_exec(block.group(3))
            calls.append({"id": cid, "name": block.group(1),
                          "args": _unescape_exec(block.group(2)), "args_full": ""})
            results.append({"role": "tool", "id": cid, "content": preview,
                            "ok": not preview.startswith("ERROR:")})

    _flush()
    tail = content[cursor:].strip()
    if tail:
        out.append({"role": "assistant", "content": tail})
    return out


#: Reasoning is the longest thing a round stores and the least load-bearing:
#: enough of it to see how the model got there, not the whole trace.
_REASONING_LIMIT = 4000


def _attach_reasoning(message: dict, entries: list[dict],
                      reasoning_records: dict | None = None) -> None:
    """Carry the round's thinking into its first replayed entry.

    The live view streams reasoning into a "thinking…" fold, and history keeps
    it, but replay dropped it — so a reloaded turn lost the part that explains
    the rest of it. Compaction rewrites old messages and drops the inline copy,
    which is what ``_reasoning_ref`` into reasoning.jsonl is for.
    """
    if not entries:
        return
    text = message.get("_reasoning_content") or ""
    if not text and reasoning_records is not None:
        ref = message.get("_reasoning_ref")
        if isinstance(ref, int):
            text = (reasoning_records.get(ref) or {}).get("content") or ""
    if not text:
        return
    entries[0]["reasoning"] = (
        text[:_REASONING_LIMIT] + ("…" if len(text) > _REASONING_LIMIT else ""))


def _transcript(messages, result_limit: int = 2000, sid: str = "") -> list[dict]:
    """The conversation as the browser replays it, tool work included.

    A reload used to hand back questions and answers only, so every tool call
    and its output vanished the moment the page was refreshed — the evidence
    for an answer outlived by the answer. Results are shortened harder than
    in the live event: this is a whole session in one response.

    *sid* names the session whose side-log holds the full tool arguments and
    output for collapsed rounds; without it those rounds replay from the
    shortened text kept in the message itself.
    """
    from agent.core import markers as _markers
    records = _side_log_records(sid)
    reasoning_records = _side_log_records(sid, "reasoning.jsonl")
    watch = _tokwatch_by_ref(sid)
    out: list[dict] = []
    seen_tokstats: set[int] = set()

    def _watch_for(refs: list[int]) -> dict:
        return {str(r): watch[r] for r in refs if r in watch}

    def _tokstats_refs(m: dict) -> list[int]:
        from agent.core.history_ops import tokstats_refs
        new = [r for r in tokstats_refs(m) if r not in seen_tokstats]
        seen_tokstats.update(new)
        return new

    for m in messages:
        role = m.get("role")
        if role == "user":
            if any(m.get(k) for k in _HIDDEN_MARKERS):
                continue
            # A verify failure is not something the user said. Rendered as a
            # user message it both misattributed the text and took a full-width
            # bubble for a test log nobody wanted open.
            kind = _injected_kind(m)
            if kind:
                out.append({"role": "injected", "kind": kind,
                            "content": m.get("content") or ""})
            else:
                out.append({"role": "user", "content": m.get("content") or ""})
        elif role == "assistant":
            if m.get("_compaction_marker") or (
                    _markers.strip(m.get("content") or "").startswith("[SESSION SUMMARY")):
                # Not an answer: the boundary where older rounds were folded
                # into a summary. Replaying it as an assistant message made a
                # compacted session look like the agent had said this.
                out.append({"role": "compaction", "content": m.get("content") or ""})
                continue
            unfolded = _unfold_round(m, records, result_limit)
            if unfolded is not None:
                _attach_reasoning(m, unfolded, reasoning_records)
                refs = _tokstats_refs(m)
                if unfolded and refs:
                    unfolded[0]["tokstats_refs"] = refs
                    if _watch_for(refs):
                        unfolded[0]["tokwatch"] = _watch_for(refs)
                out.extend(unfolded)
                continue
            calls = []
            for tc in (m.get("tool_calls") or []):
                calls.append({
                    "id": _tc_field(tc, "id") or "",
                    "name": _tc_field(tc, "function", "name") or "",
                    "args": _args_preview(_tc_field(tc, "function", "arguments")),
                    "args_full": _args_full(_tc_field(tc, "function", "arguments")),
                    "summary": _tool_summary.summary(
                        _tc_field(tc, "function", "name") or "",
                        _tc_field(tc, "function", "arguments")),
                })
            entry = {"role": "assistant", "content": m.get("content") or ""}
            if calls:
                entry["tool_calls"] = calls
            refs = _tokstats_refs(m)
            if refs:
                entry["tokstats_refs"] = refs
                if _watch_for(refs):
                    entry["tokwatch"] = _watch_for(refs)
            if entry["content"] or calls:
                _attach_reasoning(m, [entry], reasoning_records)
                out.append(entry)
        elif role == "tool":
            out.append({
                "role": "tool",
                "id": m.get("tool_call_id") or "",
                "content": _result_preview(m.get("content"), result_limit),
                "ok": _tool_ok(m.get("content")),
            })
    # The source marker is for the model, not for the reader: the browser shows
    # these rows with their own styling already (see core/markers.py).
    for entry in out:
        if isinstance(entry.get("content"), str):
            entry["content"] = _markers.strip(entry["content"])
    return out


def _tool_ok(result) -> bool:
    """Same rule the turn engine uses: a JSON envelope with an "error" key."""
    try:
        parsed = json.loads(result or "")
    except Exception:
        return True
    return not (isinstance(parsed, dict) and "error" in parsed)


class _EventBus:
    """Thread-safe fan-out of JSON events to connected SSE clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []
        # Events published before the first browser connects (startup warnings
        # replayed through agent/ui_notice.py). Held for the first subscriber,
        # bounded because nothing guarantees a browser ever shows up.
        self._backlog: "collections.deque[dict]" = collections.deque(maxlen=50)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2000)
        with self._lock:
            self._clients.append(q)
            held = list(self._backlog)
            self._backlog.clear()
        for event in held:
            try:
                q.put_nowait(event)
            except queue.Full:
                break
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            try:
                self._clients.remove(q)
            except ValueError:
                pass

    def count(self) -> int:
        """Connected SSE clients (browser tabs) right now."""
        with self._lock:
            return len(self._clients)

    def publish(self, event: dict, *, hold: bool = False) -> None:
        with self._lock:
            clients = list(self._clients)
            if not clients and hold:
                self._backlog.append(event)
                return
        for q in clients:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>owncoder</title>
<link rel="icon" id="favicon" href="data:,">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="apple-touch-icon" href="/icon-192.png">
<meta name="theme-color" content="#1e2128">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<link rel="stylesheet" href="/static/app.css">
</head>
<body data-layout="center">
<div id="header">
  <button class="icon" id="lefttoggle" title="Sessions panel — Ctrl+B toggles, Alt+↑/↓ switches session" aria-label="Toggle sessions panel">☰</button>
  <b id="brand" data-hprio="0">owncoder</b>
  <button type="button" class="chip btn" id="model" data-hprio="3" title="Click to manage models"></button>
  <select class="chip btn unset" id="modepick" data-hprio="4" title="Work mode for this session — pick one" aria-label="Work mode" style="display:none"></select>
  <button type="button" class="chip btn" id="simplechip" data-hprio="3" title="Model choice: where · model · effort — click to change" aria-haspopup="menu" aria-expanded="false" style="display:none"></button>
  <button type="button" class="chip btn" id="session" data-hprio="2" title="Current session — click for the sessions panel"></button>
  <button type="button" class="chip btn" id="workdir" title="Project directory (session-scoped) — click to manage access"></button>
  <button type="button" class="chip btn" id="privchip" data-hprio="2" title="Session privacy mode — click for off-the-record options" aria-haspopup="menu" aria-expanded="false">▪ standard ▾</button>
  <div id="statuswrap" data-hprio="3"><span id="dot"></span><span id="status" role="status" aria-live="polite">idle</span></div>
  <button type="button" class="chip btn" id="layout" title="Cycle chat width: centered / wide / full">center</button>
  <button type="button" class="chip btn" id="cmdmenu" title="All commands, grouped — no need to know the names (Ctrl+K)">☰ commands</button>
  <button type="button" class="chip btn" id="viewchip" title="What the main panel is showing — click to go back to the conversation" style="display:none"></button>
  <button type="button" class="chip btn" id="condchip" title="Condensed Q/A view — one line per turn, click rows to expand">≣ Q/A</button>
  <button type="button" class="chip btn" id="iostats" title="Session totals: prompt in / completion out / est. USD cost (paid-tier only). Click for per-model split">↑0 ↓0</button>
  <button type="button" class="chip btn" id="bgchip" title="Background jobs running — click to review / kill" style="display:none">⚙0</button>
  <button type="button" class="chip btn" id="planchip" title="Active plan — click for the steps" style="display:none">◑</button>
  <button type="button" id="tokenwrap" data-hprio="2" title="Click for context buffer breakdown" aria-label="Context buffer usage — click for the breakdown"><div id="tokenbar"><div id="tokenfill"></div></div><span id="tokens"></span></button>
  <button type="button" class="chip btn" id="compact" title="Summarise the oldest messages to free context" style="display:none">⇘ compact</button>
  <button class="icon on" id="tokstatstoggle" title="Token confidence overlay: off — click to capture per-token logprobs (perplexity, entropy) for new model calls" aria-label="Toggle token confidence overlay">ppl</button>
  <button class="icon" id="notifytoggle" title="Notify me when the agent needs an answer or finishes" aria-label="Toggle desktop notifications">🔕</button>
  <button class="icon" id="themetoggle" title="Theme: dark (click to cycle)" aria-label="Cycle theme">◐</button>
  <button type="button" class="chip btn" id="editdone" title="Leave layout edit mode (Esc)">✓ done editing</button>
  <button class="icon" id="hdrmenu" title="More — header items that did not fit or were tucked away; layout editing" aria-label="More header items" aria-haspopup="menu" aria-expanded="false">⋯</button>
  <button class="icon" id="righttoggle" title="Details panel" aria-label="Toggle details panel">☰</button>
</div>
<!-- Header overflow menu. Holds header items that did not fit the bar (moved
     here automatically, back when there is room) and the ones tucked away in
     layout edit mode. The items are the real elements, moved — not copies. -->
<div id="hdrpanel" class="hidden" role="menu" aria-label="More header items">
  <button type="button" class="sbtn" id="editlayout" title="Edit layout: drag drawer sections by ⠿ (also between drawers); click a header item to tuck it into this menu or put it back">✎ edit layout</button>
  <div id="hdritems"></div>
  <div id="hdrempty" class="dim">nothing tucked away</div>
</div>
<!-- Command menu. The slash palette only helps someone who already knows the
     name; this is the same catalogue arranged by what each command is for. -->
<div id="cmdsheet" class="hidden" role="dialog" aria-modal="true" aria-label="Commands">
  <div id="cmdpanel">
    <div id="cmdhead">
      <input id="cmdfilter" placeholder="filter commands…" aria-label="Filter commands">
      <button class="sbtn" id="cmdclose" title="Close (Esc)">✕</button>
    </div>
    <div id="cmdlist">—</div>
  </div>
</div>
<div id="main">
<div id="backdrop"></div>
<aside id="left"><div class="aside-inner">
  <div class="ptitle">Sessions <button class="sbtn" id="sessnew" title="Start a fresh session">＋ new</button><button class="sbtn" id="sesscopyid" title="Copy the current session ID to the clipboard">⧉ id</button></div>
  <div class="dsec"><pre id="sessinfo">—</pre></div>
  <div class="foldzone" data-zone="left">
  <details id="sessfold" class="dfold">
    <summary class="dhead">recent sessions <span id="sesscount" class="chip"></span></summary>
    <input id="sessfilter" placeholder="search sessions — name, topic, tags…" class="sess-filter">
    <div class="sess-sortbar">
      <label for="sesssort">sort</label>
      <select id="sesssort" class="sess-sort" title="Order of the session list">
        <option value="updated">last activity</option>
        <option value="created">started</option>
        <option value="name">name</option>
        <option value="tag">kind &amp; tags</option>
        <option value="messages">size</option>
        <option value="relevance">best match</option>
      </select>
    </div>
    <div id="sesslist" class="sess-list">—</div>
  </details>
  <details id="accessfold" class="dfold">
    <summary class="dhead">access — allowed paths <span id="d-access" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="accessbody">—</div>
    <div class="acc-add">
      <input id="accpath" placeholder="/path or relative to project">
      <select id="accmode"><option value="ro">ro</option><option value="rw">rw</option></select>
      <button class="sbtn" id="accadd">add</button>
    </div>
  </details>
  <details id="remotefold" class="dfold">
    <summary class="dhead">remote — SSH hosts <span id="remotecount" class="chip"></span><span id="d-remote" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="remotebody">—</div>
  </details>
  <details id="usbfold" class="dfold">
    <summary class="dhead">usb — devices <span id="usbcount" class="chip"></span><span id="d-usb" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="usbbody">—</div>
  </details>
  <details id="planfold" class="dfold">
    <summary class="dhead">plan &amp; goal <span id="plancount" class="chip"></span><span id="d-plan" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="planbody">—</div>
  </details>
  <details id="trigfold" class="dfold">
    <summary class="dhead">schedules &amp; watches <span id="trigcount" class="chip"></span><span id="d-trig" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="trigbody">—</div>
  </details>
  <details id="todofold" class="dfold">
    <summary class="dhead">backlog <span id="todocount" class="chip"></span><span id="d-todo" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div class="todo-filters">
      <select id="todostatus" title="Filter by status"><option value="">open</option></select>
      <select id="todotype" title="Filter by type"><option value="">all types</option></select>
    </div>
    <div id="todobody">—</div>
    <div class="todo-add">
      <input id="todotitle" placeholder="new item…">
      <select id="todonewtype"></select>
      <select id="todopri" title="Priority"><option value="1">P1</option><option value="2">P2</option><option value="3" selected>P3</option><option value="4">P4</option><option value="5">P5</option></select>
      <button class="sbtn" id="todoadd">add</button>
    </div>
  </details>
  </div>
  <div class="placeholder">Attach files with the 📎 button by the message box.</div>
</div></aside>
<div class="resizer hidden" id="resize-left" title="Drag to resize; drag past the edge to close"></div>
<div id="center">
<!-- Task editor. Takes over the centre column instead of overlaying the chat:
     managing work and talking to the agent are different activities, and the
     description field is unusable at drawer width. -->
<div id="taskpane" class="hidden">
  <div id="taskbar">
    <button class="sbtn" id="taskback" title="Back to the conversation">← chat</button>
    <span id="taskid" class="dim"></span>
    <span id="tasksaved" class="dim"></span>
  </div>
  <input id="tasktitle" placeholder="Title">
  <textarea id="taskbody" placeholder="Description — what, why, how it will be checked."></textarea>
  <div id="taskmeta">
    <label>type <select id="tasktype"></select></label>
    <label>status <select id="taskstatus"></select></label>
    <label>priority <select id="taskpri"><option value="1">P1</option><option value="2">P2</option><option value="3">P3</option><option value="4">P4</option><option value="5">P5</option></select></label>
    <label>tags <input id="tasktags" placeholder="comma,separated"></label>
  </div>
  <div id="taskactions">
    <button class="sbtn" id="tasksave">Save</button>
    <span id="taskinfo" class="dim"></span>
  </div>
</div>
<!-- Memory browser. Same centre-column takeover as the task editor: reading
     what the agent remembers is its own activity, and a drawer is too narrow
     for a note body. -->
<div id="mempane" class="hidden">
  <div id="membar">
    <button class="sbtn" id="memback" title="Back to the conversation">← chat</button>
    <b>🧠 Memory &amp; indexes</b>
    <button class="sbtn" id="memunits" title="Navigate described code units: files, parent/children, calls, source">🧬 explore units</button>
    <input id="memsearch" placeholder="search this tier…">
  </div>
  <div id="memmain">
    <div id="memrail">—</div>
    <div id="memlist">—</div>
    <div id="memdetail" class="dim">Pick an entry to read it.</div>
  </div>
</div>
<!-- Code-unit explorer: the AI descriptions of code (any language, asm,
     binaries) navigated the way the code is — file, roll-up → parts, calls —
     with the code the description is about beside it. -->
<div id="unitpane" class="hidden">
  <div id="unitbar">
    <button class="sbtn" id="unitback" title="Back to the conversation">← chat</button>
    <b>🧬 Code units</b>
    <select id="unittier" title="Which unit store"></select>
    <input id="unitsearch" placeholder="search descriptions / names…">
    <label class="unit-sem" title="Search by meaning (embeds the query) instead of by words">
      <input type="checkbox" id="unitsem"> ≈ meaning</label>
    <select id="unitlevel" title="Level filter"><option value="">any level</option></select>
    <select id="unitstatus" title="Status filter"><option value="">any status</option>
      <option>described</option><option>grouped</option><option>pending</option>
      <option>stale</option></select>
    <select id="unitconf" title="Model confidence"><option value="">any confidence</option>
      <option>low</option><option>medium</option><option>high</option></select>
    <select id="unitreview" title="Reviewer state"><option value="">any review</option>
      <option value="wrong">✗ judged wrong</option><option value="ok">✓ judged right</option>
      <option value="human">✎ corrected</option></select>
  </div>
  <div id="unitmain">
    <div id="unitfilescol">
      <input id="unitfileq" placeholder="filter files…">
      <div id="unitfiles">—</div>
    </div>
    <div id="unittree">Pick a file, or search.</div>
    <div id="unitdetail" class="dim">Pick a unit to read its description.</div>
  </div>
</div>
<!-- Model setup editor: role pins, hand-ordered ladder, effort, named
     profiles. Drag model chips onto the ladder or a role slot; everything is a
     draft until "Apply to session". -->
<div id="setuppane" class="hidden">
  <div id="setupbar">
    <button class="sbtn" id="setupback" title="Back to the conversation">← chat</button>
    <b>🧩 Model setup</b>
    <span class="ms-prof">profile
      <select id="msprof"></select>
      <button class="sbtn" id="msload" title="Load the profile into the editor (Apply to use it)">load</button>
      <button class="sbtn" id="mssave" title="Save the editor contents as a named profile">save as…</button>
      <button class="sbtn" id="msdel" title="Delete the selected profile">delete</button>
    </span>
  </div>
  <div id="msnote" class="dim"></div>
  <div id="setupmain">
    <section class="ms-col"><h4>Models <span class="dim">drag →</span></h4>
      <div id="mspalette" class="ms-zone" data-zone="palette"></div></section>
    <section class="ms-col"><h4>Ladder <span class="dim">weak ↓ strong</span>
      <button class="sbtn" id="msauto" title="Forget the hand order — rank by model power">auto order</button></h4>
      <div id="msladder" class="ms-zone" data-zone="ladder"></div></section>
    <section class="ms-col"><h4>Role pins <span class="dim">drop a model on a role</span>
      <button class="sbtn" id="msunpin" title="Unpin every role">clear</button></h4>
      <div id="mspins"></div></section>
  </div>
  <div id="setupfoot">
    <span>effort <span id="mseffort" class="ms-seg"></span></span>
    <span id="msdirty" class="dim"></span>
    <button class="sbtn" id="msrevert">revert</button>
    <button class="sbtn ms-primary" id="msapply">Apply to session</button>
  </div>
</div>
<div id="log"></div>
<button id="jumpdown" class="hidden" title="Jump to latest">↓ new output</button>
<div id="turnnav" class="hidden">
  <button type="button" id="turnprev" title="Previous question ( [ )" aria-label="Previous question">↑</button>
  <button type="button" id="turnnext" title="Next question ( ] )" aria-label="Next question">↓</button>
</div>
<button type="button" id="tobottom" class="at-end" title="Scroll to bottom" aria-label="Scroll to bottom">⤓</button>
<div id="inputrow"><div class="row">
  <input type="file" id="attachfile" multiple style="display:none">
  <button class="icon" id="attach" title="Attach a file — saved under .agent/uploads, a reference is inserted into your message">📎</button>
  <button class="icon" id="mic" title="Dictate — press to record; a pause ends it">🎤</button>
  <select id="miclang" title="Dictation language — auto lets the model detect it" style="max-width:5.5em">
    <option value="">auto</option>
    <option value="pl">pl</option>
    <option value="en">en</option>
    <option value="de">de</option>
    <option value="es">es</option>
    <option value="fr">fr</option>
    <option value="uk">uk</option>
  </select>
  <textarea id="input" rows="1" placeholder="Message… (Enter to send, Shift+Enter for newline, / for commands)"></textarea>
  <button id="send" class="ctl" title="Send (Enter)">Send</button>
  <div class="ctlgroup" role="group" aria-label="Turn controls">
    <button id="continue" class="ctl inert" title="Nudge the agent to keep going (sends 'continue')" aria-label="Continue"><span class="ci">▶</span><span class="cl">Continue</span></button>
    <button id="heal" class="ctl" title="Something is going wrong? Have the agent stop and diagnose itself: root cause, fix, durable rule. Runs in this session." aria-label="Heal"><span class="ci">⚕</span><span class="cl">Heal</span></button>
    <button id="stop" class="ctl" title="Soft stop: finish current iteration, then stop" aria-label="Stop"><span class="ci">■</span><span class="cl">Stop</span></button>
    <button id="kill" class="ctl" title="Hard stop: abort the turn immediately (may leave the last exchange incomplete)" aria-label="Kill"><span class="ci">✕</span><span class="cl">Kill</span></button>
  </div>
</div></div>
</div>
<div class="resizer hidden" id="resize-right" title="Drag to resize; drag past the edge to close"></div>
<aside id="right"><div class="aside-inner">
  <div class="ptitle">Details</div>
  <div class="foldzone" data-zone="right">
  <details id="modelsfold" class="dfold" open>
    <summary class="dhead">Models <span id="d-models" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="modelsbody">—</div>
  </details>
  <details id="statsfold" class="dfold" open>
    <summary class="dhead">Session stats <span id="d-stats" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="statsbody">—</pre>
  </details>
  <details id="mcfold" class="dfold" open>
    <summary class="dhead">LLM calls this session <span id="d-mc" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="mcbody">—</pre>
  </details>
  <details id="ctxfold" class="dfold" open>
    <summary class="dhead">Context buffer <span id="d-ctx" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="ctxbody">—</pre>
  </details>
  <details id="memfold" class="dfold">
    <summary class="dhead">Memory &amp; indexes <span id="memcount" class="chip"></span><span id="d-mem" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <pre id="membody">—</pre>
    <button class="sbtn" id="memopen" title="Browse the stored entries in the main panel">open in main panel</button>
    <button class="sbtn" id="memdeep" title="Walk the project tree and report files the code index has not seen yet">check index freshness</button>
  </details>
  <details id="bgfold" class="dfold" open>
    <summary class="dhead">Background jobs <span id="d-bg" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="bgbody">—</div>
  </details>
  <details id="gitfold" class="dfold">
    <summary class="dhead">Git history <span id="d-git" class="dhead-refresh" title="Refresh">⟳</span></summary>
    <div id="gitsubwrap" class="gitsubwrap" hidden>
      <label for="gitsub">repo</label>
      <select id="gitsub"></select>
    </div>
    <div id="gitbody" class="gittree">—</div>
  </details>
  </div>
</div></aside>
</div>
<script src="/static/md.js" defer></script>
<script src="/static/app.js" defer></script>
</body>
</html>
"""

_STATIC_DIR = Path(__file__).parent / "static"
_STATIC_ASSETS = {
    "/static/app.css": ("text/css; charset=utf-8", (_STATIC_DIR / "app.css").read_bytes()),
    "/static/md.js": ("application/javascript; charset=utf-8", (_STATIC_DIR / "md.js").read_bytes()),
    "/static/app.js": ("application/javascript; charset=utf-8", (_STATIC_DIR / "app.js").read_bytes()),
}


class _HttpUI:
    """Shared state between the HTTP handler threads and the asyncio chat loop."""

    def __init__(self, server: "UIServerProtocol", session, loop: asyncio.AbstractEventLoop):
        self.server = server
        self.session = session
        self.loop = loop
        self.bus = _EventBus()
        # Pending "restore this session's model pins?" offer (see
        # _offer_model_restore); shown by the page from /api/state.
        self.model_restore: dict | None = None
        # Work mode (model-mode) picked in THIS session? False until the user
        # picks it from the header dropdown, /mode or /use where=…; the page
        # shows the dropdown empty and flashing until then. Reset per session.
        self.mode_chosen = False
        self.prompt_queue: asyncio.Queue = asyncio.Queue()
        self.busy = False
        self.chat_task: asyncio.Task | None = None
        self.loop_guard_fut: asyncio.Future | None = None
        # Pending permission prompt ([permissions] ask verdict). Same
        # future-over-SSE shape as the loop guard: the turn engine awaits it, so
        # no LLM calls burn while the human decides.
        self.permission_fut: asyncio.Future | None = None
        self.permission_options: list = []
        # Set when the agent ended its turn with ask_user/blocked/…: the next
        # submitted text is the answer and must start a fresh turn, never be
        # injected into whatever else may be running (background QA, delegate).
        self.pending_ask: str | None = None
        # /loop state: repeat one prompt in this session until stopped.
        from agent.core.prompt_loop import PromptLoop
        self.prompt_loop = PromptLoop()
        self.loop_requeue_task: asyncio.Task | None = None
        # Per-process token. Loopback is not a credential — any local process
        # can reach 127.0.0.1:port — so every request must also carry the token
        # printed at startup (see the banner in http_loop()).
        from agent.ui_server.auth import AuthState
        self.auth = AuthState()
        # Per-browser access approved by the operator (ui_server/client_auth.py);
        # None = only the startup token admits a browser. Set in http_loop().
        self.clients = None
        self.tls = False
        # [ui] http_allow_any_host: skip the Origin/Host allow-list (token still required).
        self.any_host = False
        # Bound port (0 until listening) — names this process in ui/live_sessions.
        self.port = 0
        # Session most recently active before this process started: the one a
        # restart interrupted. Marked at the top of the sessions drawer.
        self.last_session_id = ""

    def beacon(self) -> None:
        """Advertise this process's session and browser count (ui/live_sessions)."""
        if not self.port:
            return
        from agent.ui import live_sessions
        live_sessions.write(self.port, self.session.id if self.session else "",
                            self.bus.count())

    def submit(self, text: str) -> bool:
        """Called from handler threads. Returns True if injected mid-turn."""
        if text.startswith("/"):
            # A slash command is never model input — not even mid-turn.
            self.submit_slash(text)
            return False
        if self.pending_ask is not None:
            self.pending_ask = None
            # A turn blocked in notify ask (remote_answers + on_timeout=wait)
            # never ends on its own — the browser answer must resolve the
            # broker future or the session deadlocks with busy stuck on.
            if self._try_answer_ask(text):
                # Consumed in place — the blocked turn resumes with this
                # answer; show it as a normal user message.
                self.bus.publish({"type": "user", "text": text})
                self.bus.publish({"type": "state", "state": "busy"})
                return False
            self.loop.call_soon_threadsafe(self.prompt_queue.put_nowait, text)
            return False
        # `busy` also covers slash commands, where no turn is there to read it.
        if self.busy and self.chat_task is not None:
            self.server.inject(text)
            return True
        self.loop.call_soon_threadsafe(self.prompt_queue.put_nowait, text)
        return False

    def submit_slash(self, text: str) -> str:
        """Route a typed slash command; never injected into a running turn.

        Returns 'unknown' (rejected, nothing runs), 'live' (runs now beside
        the running turn — settings/read-only commands only), 'queued' (runs
        once the turn ends) or 'started'. Leaves pending_ask alone: the next
        plain text is still the answer.
        """
        parts = text.split(None, 1)
        cmd = parts[0].lower()
        if cmd not in _known_slash():
            self.bus.publish({"type": "sys", "error": True,
                              "text": f"unknown command {cmd} — /help for the list"})
            return "unknown"
        if self.busy and cmd in _LIVE_SLASH:
            arg = parts[1] if len(parts) > 1 else ""
            asyncio.run_coroutine_threadsafe(_run_live_slash(self, cmd, arg), self.loop)
            return "live"
        busy = self.busy
        self.loop.call_soon_threadsafe(self.prompt_queue.put_nowait, text)
        return "queued" if busy else "started"

    def _try_answer_ask(self, text: str) -> bool:
        """Resolve a broker-pending question from a handler thread.

        answer_ask touches an asyncio.Future, so it must run on the loop
        thread; wait briefly for the verdict."""
        answer_ask = getattr(self.server, "answer_ask", None)
        if answer_ask is None:
            return False
        import concurrent.futures
        done: concurrent.futures.Future = concurrent.futures.Future()

        def _do() -> None:
            try:
                done.set_result(bool(answer_ask(text)))
            except Exception as exc:
                done.set_exception(exc)

        self.loop.call_soon_threadsafe(_do)
        try:
            return done.result(timeout=5)
        except Exception:
            logger.exception("http ui: answer_ask bridge failed")
            return False

    def submit_to(self, sid: str, text: str) -> str:
        """Prompt aimed at a specific session (from the history preview).

        Same-session prompts follow the normal path. Another session's prompt
        is queued as a switch+run item: the main loop only picks it up between
        turns, so a running turn finishes first, then the agent switches and
        runs the prompt there. Returns 'started'|'injected'|'switching'|'queued'.
        """
        if self.session is not None and sid == self.session.id:
            return "injected" if self.submit(text) else "started"
        status = "queued" if self.busy else "switching"
        self.loop.call_soon_threadsafe(
            self.prompt_queue.put_nowait, {"sid": sid, "text": text})
        return status

    def voice_feed(self, payload: dict) -> dict:
        """Ingest one browser-recorded audio chunk (POST /api/voice).

        A browser cannot speak the notify relay protocol (that needs the e2e
        key), so it posts chunks over the already-authenticated HTTP channel
        and we hand them to the same SpeechIntake the relay feeds. ``feed`` is
        sync but schedules transcription with ``create_task``, so it must run
        on the loop thread — handler threads only marshal the call.
        """
        intake = getattr(self.server, "_intake", None)
        if intake is None:
            return {"ok": False,
                    "msg": "speech-to-text is off ([speech] enabled = false)"}
        uid = str(payload.get("id") or "").strip()
        if not uid:
            return {"ok": False, "msg": "missing utterance id"}
        wire = {
            "type": "voice",
            "id": uid,
            "seq": payload.get("seq", 0),
            "last": bool(payload.get("last")),
            "fmt": str(payload.get("fmt") or "wav"),
            "lang": str(payload.get("lang") or ""),
            "data": str(payload.get("data") or ""),
            "answer_to": str(payload.get("answer_to") or ""),
        }
        self.loop.call_soon_threadsafe(intake.feed, wire)
        return {"ok": True}

    def _stop_prompt_loop(self) -> None:
        """A /loop is session-bound — retire it when the session changes."""
        self.prompt_loop.stop()
        if self.loop_requeue_task is not None:
            self.loop_requeue_task.cancel()
            self.loop_requeue_task = None

    def switch_session(self, sid: str) -> str:
        """Swap the active session. Must run on the asyncio loop thread."""
        self._stop_prompt_loop()
        session, messages = self.server.load_session(sid)
        if session is None:
            raise ValueError(f"session '{sid}' not found")
        if self.session is not None:
            try:
                self._sync_grants()
                self.server.save_session(self.session)
            except Exception:
                logger.exception("http ui: save before switch failed")
        self.server.set_messages(messages)
        self.server.set_session_id(session.id)
        self.session = session
        self.mode_chosen = False
        self._offer_model_restore()
        self.beacon()
        try:
            from agent.security import path_grants
            from agent.security import policy as _sec_policy
            path_grants.apply_session(getattr(session, "path_grants", None))
            # A session boundary is a scratch boundary: the next session must
            # not inherit temp files it never created.
            _sec_policy.reset_scratch()
        except Exception:
            logger.exception("http ui: applying session grants failed")
        return session.id

    def start_new_session(self, mode: str | None = None) -> str:
        """Save the current session and start a fresh one. Must run on the
        asyncio loop thread.

        *mode* pins the privacy mode of the new session (see
        agent/security/vault.py); without it the current session's mode is
        inherited, which is what the plain "＋ new" button does.
        """
        self._stop_prompt_loop()
        from agent.memory.session import new_session
        cur_mode = "standard"
        if self.session is not None:
            cur_mode = getattr(self.session, "mode", "standard") or "standard"
            try:
                self._sync_grants()
                self.server.save_session(self.session)
            except Exception:
                logger.exception("http ui: save before new session failed")
        mode = mode or cur_mode
        session = new_session(mode=mode)
        if mode != cur_mode:
            agent_ = getattr(self.server, "_agent", None)
            if agent_ is not None:
                # Announce before anything of the new session can be written:
                # the persistence gate is what makes "off the record" true.
                agent_.set_session_mode(mode)
        self.server.reset_messages()
        self.server.set_session_id(session.id)
        self.session = session
        self.model_restore = None
        self.mode_chosen = False
        self.beacon()
        try:
            from agent.security import path_grants
            from agent.security import policy as _sec_policy
            path_grants.apply_session(getattr(session, "path_grants", None))
            # A session boundary is a scratch boundary: the next session must
            # not inherit temp files it never created.
            _sec_policy.reset_scratch()
        except Exception:
            logger.exception("http ui: applying session grants failed")
        return session.id

    def loop_guard_choice(self, choice: str) -> bool:
        """Resolve a pending loop-guard prompt from a handler thread."""
        fut = self.loop_guard_fut
        if fut is None:
            return False

        def _set() -> None:
            if not fut.done():
                fut.set_result(choice)

        self.loop.call_soon_threadsafe(_set)
        return True

    def permission_choice(self, choice: str) -> bool:
        """Resolve a pending permission prompt from a handler thread.

        An unknown choice is refused here rather than passed through: the
        permission engine treats anything it does not recognise as a denial, and
        a typo silently becoming "deny" would look like the agent misbehaving.
        """
        fut = self.permission_fut
        if fut is None or choice not in self.permission_options:
            return False

        def _set() -> None:
            if not fut.done():
                fut.set_result(choice)

        self.loop.call_soon_threadsafe(_set)
        return True

    def request_stop(self, mode: str = "soft") -> None:
        """soft: finish the current tool iteration, then stop.
        hard: cancel the running chat task outright (deadloop escape hatch)."""
        if mode == "hard":
            def _cancel() -> None:
                if self.chat_task is not None and not self.chat_task.done():
                    self.chat_task.cancel()
                    return
                # No chat task of our own — the work runs elsewhere (delegated
                # turn, background QA round). Set the stop flag and cancel any
                # background tasks so hard stop still has teeth.
                self.server.stop_after_iteration()
                cancel_bg = getattr(self.server, "cancel_background", None)
                if cancel_bg is not None:
                    try:
                        n = cancel_bg()
                        if n:
                            self.bus.publish({
                                "type": "sys",
                                "text": f"⛔ cancelled {n} background task(s)"})
                    except Exception:
                        logger.exception("http ui: cancel_background failed")
            self.loop.call_soon_threadsafe(_cancel)
        else:
            self.loop.call_soon_threadsafe(self.server.stop_after_iteration)

    def grants_info(self) -> dict:
        """Allowed paths of the active session — backs the Access panel."""
        from agent.security import path_grants
        return {
            "workdir": self.workdir(),
            "grants": [
                {"path": str(g.path), "mode": g.mode,
                 "origin": g.origin, "state": g.state,
                 "reason": getattr(g, "reason", "")}
                for g in path_grants.get_all()
            ],
            # Pre-approved allowance from the user config: a grant outside it
            # (or above its mode) is refused, so the panel needs to show it.
            "ceiling": [{"path": p, "mode": m}
                        for p, m in path_grants.ceiling()],
        }

    def grant_action(self, payload: dict) -> dict:
        """Access edits from the browser: add / remove / accept / reject.
        Results are snapshotted onto the session so they follow it."""
        from pathlib import Path as _P
        from agent.security import path_grants
        action = str(payload.get("action") or "")
        raw = str(payload.get("path") or "").strip()
        if not raw:
            return {"ok": False, "msg": "empty path"}

        def _do() -> tuple[bool, str]:
            if action == "add":
                p = _P(raw).expanduser()
                if not p.is_absolute():
                    p = _P(self.workdir()) / p
                p = p.resolve()
                if not p.exists():
                    return False, f"path does not exist: {p}"
                mode = "rw" if payload.get("mode") == "rw" else "ro"
                try:
                    path_grants.add_grant(p, mode)
                except path_grants.CeilingError as exc:
                    return False, str(exc)
                return True, f"granted {mode}: {p}"
            p = _P(raw)
            if action == "remove":
                ok = path_grants.remove_grant(p)
                return ok, "removed" if ok else "not found (or the default root grant)"
            if action == "accept":
                ok = path_grants.accept_grant(p)
                return ok, ("access granted" if ok else
                            "no such pending request (or it exceeds the "
                            "pre-approved ceiling)")
            if action == "reject":
                ok = path_grants.reject_grant(p)
                return ok, "request rejected" if ok else "no such pending request"
            return False, f"unknown action {action!r}"

        try:
            ok, msg = self._call_on_loop(_do)
            if ok and self.session is not None:
                def _persist() -> None:
                    self._sync_grants()
                    self.server.save_session(self.session)
                self._call_on_loop(_persist)
        except Exception as exc:
            logger.exception("http ui: grant action failed")
            return {"ok": False, "msg": f"failed: {exc}"}
        return {"ok": bool(ok), "msg": msg}

    def remote_info(self, check: str | None = None) -> dict:
        """[remote] SSH hosts — backs the Remote panel. Hosts come from the
        user config only; the panel can narrow (off, revoke) or answer the
        session prompt ahead (approve), never add hosts or pin keys."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"enabled": False, "hosts": [], "error": _NEEDS_LOCAL}
        from agent.tools.remote import hosts_info
        return hosts_info(cfg, check=check)

    def remote_action(self, payload: dict) -> dict:
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"ok": False, "msg": _NEEDS_LOCAL}
        action = str(payload.get("action") or "")
        name = str(payload.get("name") or "")
        if action == "check":
            info = self.remote_info(check=name)
            h = next((x for x in info["hosts"] if x["name"] == name), None)
            if h is None:
                return {"ok": False, "msg": f"no host {name!r}"}
            if h["problems"]:
                return {"ok": False, "msg": f"{name}: not ready — " + "; ".join(h["problems"])}
            res = h.get("check", "not checked")
            return {"ok": res == "ok",
                    "msg": f"{name}: connect OK" if res == "ok" else f"{name}: connect failed — {res}"}
        from agent.tools.remote import host_action
        ok, msg = host_action(cfg, action, name)
        return {"ok": ok, "msg": msg}

    def usb_info(self) -> dict:
        """[usb] panel: connected devices, which are shared, what is missing.
        Sharing itself is a config edit the user makes (the panel shows the
        text); the panel only re-reads the user's files."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"enabled": False, "devices": [], "error": _NEEDS_LOCAL}
        from agent.devices import usb
        return usb.info(cfg)

    def usb_snippet(self, sysname: str, name: str, desc: str, serial: bool) -> dict:
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"error": _NEEDS_LOCAL}
        from agent.devices import usb
        dev = next((d for d in usb.scan() if d["sysname"] == sysname), None)
        if dev is None:
            return {"error": f"device {sysname!r} is not connected"}
        return usb.snippet(dev, name, desc, cfg, serial=serial)

    def usb_action(self, payload: dict) -> dict:
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"ok": False, "msg": _NEEDS_LOCAL}
        if payload.get("action") != "reload":
            return {"ok": False, "msg": "unknown action"}
        from agent.devices import usb
        ok, msg = usb.reload_config(cfg)
        return {"ok": ok, "msg": msg}

    # ── backlog (.agent/ideas.db) ─────────────────────────────────────────
    # Same store as `agent todo` and /idea. Configured against the *session's*
    # working dir on every call: the browser can switch sessions across
    # projects, and a backlog panel showing another project's items would be
    # worse than no panel.

    def _todo_store(self):
        from agent import ideas as _ideas

        _ideas.configure(self.workdir(), self._agent_dir())
        return _ideas.get_store()

    def _agent_dir(self) -> str:
        cfg = _agent_config(self.server)
        return str(getattr(getattr(cfg, "tools", None), "agent_dir", ".agent") or ".agent")

    def todos_info(self, status: str = "", kind: str = "", limit: int = 100) -> dict:
        """Backlog rows for the Backlog panel, newest first."""
        from agent.ideas.store import IDEA_STATUSES, IDEA_TYPES

        store = self._todo_store()
        if store is None:
            return {"items": [], "error": "backlog unavailable", "workdir": self.workdir()}
        try:
            items = store.list(status=status or None, limit=max(1, min(int(limit), 500)))
            if kind:
                items = [i for i in items if i.get("type") == kind]
            return {
                "workdir": self.workdir(),
                "statuses": list(IDEA_STATUSES),
                "types": list(IDEA_TYPES),
                "open": store.count() - store.count("done") - store.count("rejected"),
                "total": store.count(),
                "items": items,
            }
        except Exception as exc:
            logger.exception("http ui: backlog listing failed")
            return {"items": [], "error": str(exc), "workdir": self.workdir()}

    def todo_info(self, idea_id: str) -> dict:
        """One backlog item, for the task editor."""
        from agent.ideas.store import IDEA_STATUSES, IDEA_TYPES

        store = self._todo_store()
        if store is None:
            return {"error": "backlog unavailable"}
        item = store.get(idea_id) if idea_id else None
        if item is None:
            return {"error": "no such item"}
        return {"item": item, "statuses": list(IDEA_STATUSES), "types": list(IDEA_TYPES)}

    def todo_action(self, payload: dict) -> dict:
        """Backlog edits from the browser: add / status / priority / delete-ish.

        Statuses are validated against the store's own list rather than trusted:
        an unknown status would be written straight through and the item would
        vanish from every filtered view.
        """
        from agent.ideas.store import IDEA_STATUSES, IDEA_TYPES

        store = self._todo_store()
        if store is None:
            return {"ok": False, "msg": "backlog unavailable"}
        action = str(payload.get("action") or "")
        try:
            if action == "add":
                title = str(payload.get("title") or "").strip()
                if not title:
                    return {"ok": False, "msg": "empty title"}
                kind = str(payload.get("type") or "idea")
                if kind not in IDEA_TYPES:
                    return {"ok": False, "msg": f"unknown type {kind!r}"}
                raw_tags = payload.get("tags") or []
                tags = ([t.strip() for t in raw_tags.split(",") if t.strip()]
                        if isinstance(raw_tags, str) else [str(t) for t in raw_tags])
                idea_id = store.add(
                    title=title[:200], body=str(payload.get("body") or ""),
                    type=kind, tags=tags, source="human",
                    priority=max(1, min(5, int(payload.get("priority") or 3))),
                )
                return {"ok": True, "id": idea_id, "msg": f"added {title[:60]}"}

            idea_id = str(payload.get("id") or "").strip()
            if not idea_id:
                return {"ok": False, "msg": "no item id"}
            if action == "status":
                status = str(payload.get("status") or "")
                if status not in IDEA_STATUSES:
                    return {"ok": False, "msg": f"unknown status {status!r}"}
                fields = {"status": status}
            elif action == "priority":
                fields = {"priority": max(1, min(5, int(payload.get("priority") or 3)))}
            elif action == "update":
                # Full edit from the task editor. Only the keys actually sent are
                # written, so an editor that does not know about a field cannot
                # blank it out.
                fields = {}
                if "title" in payload:
                    title = str(payload.get("title") or "").strip()
                    if not title:
                        return {"ok": False, "msg": "a task needs a title"}
                    fields["title"] = title[:200]
                if "body" in payload:
                    fields["body"] = str(payload.get("body") or "")
                if "type" in payload:
                    kind = str(payload.get("type") or "")
                    if kind not in IDEA_TYPES:
                        return {"ok": False, "msg": f"unknown type {kind!r}"}
                    fields["type"] = kind
                if "status" in payload:
                    status = str(payload.get("status") or "")
                    if status not in IDEA_STATUSES:
                        return {"ok": False, "msg": f"unknown status {status!r}"}
                    fields["status"] = status
                if "priority" in payload:
                    fields["priority"] = max(1, min(5, int(payload.get("priority") or 3)))
                if "tags" in payload:
                    raw_tags = payload.get("tags") or []
                    fields["tags"] = ([t.strip() for t in raw_tags.split(",") if t.strip()]
                                      if isinstance(raw_tags, str)
                                      else [str(t) for t in raw_tags])
                if not fields:
                    return {"ok": False, "msg": "nothing to update"}
            elif action == "reorder":
                if not store.reorder(idea_id,
                                     after=str(payload.get("after") or ""),
                                     before=str(payload.get("before") or "")):
                    return {"ok": False, "msg": "could not move that item"}
                return {"ok": True, "msg": "moved"}
            else:
                return {"ok": False, "msg": f"unknown action {action!r}"}
            if not store.update(idea_id, **fields):
                return {"ok": False, "msg": "no such item"}
            return {"ok": True, "msg": ", ".join(f"{k}={v}" for k, v in fields.items())}
        except Exception as exc:
            logger.exception("http ui: backlog action failed")
            return {"ok": False, "msg": f"failed: {exc}"}

    def workdir(self) -> str:
        """Project dir of the active session (falls back to the configured root)."""
        if self.session is not None and getattr(self.session, "working_dir", ""):
            return self.session.working_dir
        from agent.memory.session import get_working_dir
        return str(get_working_dir())

    def _sync_grants(self) -> None:
        """Snapshot the live path grants and model setup onto the session
        before it's saved."""
        if self.session is None:
            return
        try:
            from agent.security import path_grants
            self.session.path_grants = path_grants.session_snapshot()
            cfg = _agent_config(self.server)
            # An unanswered restore offer means the stored setup is still the
            # user's; overwriting it with the live one would answer for them.
            if cfg is not None and self.model_restore is None:
                from agent.core.model_profiles import capture
                self.session.model_setup = capture(cfg)
            if not getattr(self.session, "working_dir", ""):
                from agent.memory.session import get_working_dir
                self.session.working_dir = str(get_working_dir())
        except Exception:
            logger.debug("http ui: grant sync failed", exc_info=True)

    def state(self) -> dict:
        info = self.server.get_llm_info()
        messages = _transcript(
            self.server.get_messages(),
            sid=self.session.id if self.session is not None else "")
        # This payload rebuilds the whole view after a reconnect, so it replays
        # the transcript exactly as the preview pane does and needs the same
        # per-round file lists.
        if self.session is not None:
            _attach_qa(self.session.id, messages)
            _attach_session_rollup(messages, self.session_rollup())
        models = {}
        try:
            models = self.server.get_model_configs()
        except Exception:
            logger.debug("http ui: get_model_configs failed", exc_info=True)
        stats = {}
        try:
            stats = self.server.stats()
        except Exception:
            logger.debug("http ui: stats failed", exc_info=True)
        return {
            "model": info["model"],
            "ctx_window": info["ctx_window"],
            "vision": bool(info.get("vision")),
            "tokens": self.server.token_estimate(),
            "busy": self.busy,
            "workdir": self.workdir(),
            "session": self.session.id if self.session else "",
            "session_name": (
                (self.session.name or self.session.short_name or "")
                if self.session else ""),
            "mode": self.session_mode(),
            "vault_locked": self._vault_locked(),
            "messages": messages,
            "models": models,
            "fold_journal": self._fold_journal(),
            "token_stats": self.token_stats_info(),
            "simple": self.simple_info(),
            "modepick": self.mode_pick_info(),
            "model_restore": self.model_restore,
            "io": {"in": stats.get("input_tokens", 0),
                   "out": stats.get("output_tokens", 0),
                   "calls": stats.get("calls", 0),
                   "cost_usd": self._cost_usd()},
        }

    def session_mode(self) -> str:
        """Privacy mode of the live session — standard/incognito/private/vault.

        The vault gate is asked first: it is the process-wide truth every store
        obeys, so a mode entered anywhere (CLI flag, terminal /incognito) shows
        up here even though it never touched this session object.
        """
        try:
            from agent.security import vault as _vault
            m = _vault.mode()
            if m:
                return m
        except Exception:
            logger.debug("http ui: vault mode read failed", exc_info=True)
        if self.session is None:
            return "standard"
        return getattr(self.session, "mode", "standard") or "standard"

    def _vault_locked(self) -> bool:
        """True when vault mode is on but no key is held (nothing can persist)."""
        try:
            from agent.security import vault as _vault
            return _vault.mode() == "vault" and _vault.locked()
        except Exception:
            return False

    def session_rollup(self, cs=None) -> "dict | None":
        """Session totals for the changeset footer, or None when off/empty.

        *cs* is the round that just finished, folded in before the total is
        read; the accumulator (core.changeset.SessionRollup) seeds itself from
        the QA log, so a page opened against a resumed session shows the whole
        session and not just the rounds it watched arrive.
        """
        from agent.core.changeset import (
            SessionRollup, rollup_json, session_rollup_enabled)
        try:
            cfg = _agent_config(self.server)
            if cfg is not None and not session_rollup_enabled(cfg):
                return None
            sid = self.session.id if self.session else ""
            rollup = getattr(self, "_rollup", None)
            if rollup is None or rollup.session_id != sid:
                rollup = SessionRollup(sid)
                self._rollup = rollup
            rollup.add(cs)
            return rollup_json(rollup.changeset())
        except Exception:
            logger.debug("http ui: session rollup failed", exc_info=True)
            return None

    def changeset_event(self, cs) -> dict:
        """The `changeset` SSE frame for a finished round, rollup included."""
        from agent.core.changeset import to_json
        payload = {"type": "changeset", **to_json(cs)}
        rollup = self.session_rollup(cs)
        if rollup:
            payload["rollup"] = rollup
        return payload

    def simple_info(self) -> dict | None:
        """Simple where · model · effort view (core/simple_select.py); None when
        the agent is not local (a router-proxied backend owns its config)."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return None
        try:
            from agent.core import simple_select
            st = simple_select.state(cfg)
            st["label"] = simple_select.label(st)
            return st
        except Exception:
            logger.debug("http ui: simple state failed", exc_info=True)
            return None

    # Work modes offered by the header dropdown; /mode keeps the full list.
    MODE_PICK_CHOICES = ("private", "cloud", "paid-cloud")

    def mode_pick_info(self) -> dict | None:
        """Header work-mode dropdown: chosen yet? + each choice with the entry
        its default pool would start on. None when the agent is not local."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return None
        from agent.config.registry import mode_allows
        entries = cfg.model_entries or {}
        pool = (cfg.model_pools or {}).get("default") or []
        choices = []
        for m in self.MODE_PICK_CHOICES:
            first = next((n for n in pool if n in entries and mode_allows(entries[n], m)), "")
            choices.append({"mode": m, "first": first})
        return {"chosen": self.mode_chosen, "mode": cfg.agent.model_mode,
                "choices": choices}

    def publish_mode_pick(self, chosen: bool | None = None) -> None:
        if chosen is not None:
            self.mode_chosen = chosen
        info = self.mode_pick_info()
        if info is not None:
            self.bus.publish({"type": "modepick", **info})
        simple = self.simple_info()
        if simple is not None:
            self.bus.publish({"type": "simple", **simple})

    def token_stats_info(self) -> dict:
        """Whether per-token logprob capture is on, and why it may not apply."""
        cfg = _agent_config(self.server)
        ts = getattr(cfg, "token_stats", None)
        if ts is None:
            return {"enabled": False, "available": False}
        from agent.core import token_stats as _ts
        base = str(getattr(getattr(cfg, "llm", None), "base_url", "") or "")
        why = ""
        if ts.enabled:
            if ts.local_only and not _ts.is_private_endpoint(base):
                why = "active model is not a local/LAN endpoint ([token_stats] local_only)"
            elif any(base.rstrip("/") == u.rstrip("/") for u in _ts._unsupported):
                why = "this endpoint rejected logprobs (restart after upgrading the server)"
        return {"enabled": bool(ts.enabled), "available": True, "inactive_reason": why}

    def set_token_stats(self, enabled: bool) -> dict:
        """Runtime toggle (session only; [token_stats] enabled persists the default)."""
        cfg = _agent_config(self.server)
        ts = getattr(cfg, "token_stats", None)
        if ts is None:
            return {"error": "token_stats not available"}
        ts.enabled = bool(enabled)
        info = self.token_stats_info()
        self.bus.publish({"type": "token_stats", **info})
        return {"ok": True, **info}

    def _fold_journal(self) -> str:
        """When a round's work fold auto-collapses: "on_next_round" (the
        default — it stays open until the next round starts), "immediately"
        (on round end) or "never"."""
        cfg = _agent_config(self.server)
        mode = getattr(getattr(getattr(cfg, "ui", None), "changeset", None),
                       "fold_journal", "on_next_round")
        return mode if mode in ("on_next_round", "immediately", "never") else "on_next_round"

    def _cost_usd(self) -> float:
        try:
            cfg = _agent_config(self.server)
            if cfg is None:
                return 0.0
            from agent.metrics.model_calls import session_cost_usd
            return session_cost_usd(cfg)
        except Exception:
            return 0.0

    def context_info(self) -> dict:
        """Context/buffer usage detail — backs the token-bar click panel."""
        info = self.server.get_llm_info()
        out: dict = {
            "tokens": self.server.token_estimate(),
            "ctx": info["ctx_window"],
            "compaction_threshold": info.get("compaction_threshold"),
        }
        try:
            out["breakdown"] = self.server.context_breakdown()
        except Exception:
            out["breakdown"] = []
        try:
            cur, last = self.server.get_peak_tokens()
            out["peak"] = {"round": cur, "last_round": last}
        except Exception:
            pass
        return out

    def modelcalls_info(self) -> dict:
        """Session-wide LLM call log — backs the model-chip click panel."""
        try:
            from agent.metrics.model_calls import run_modelcalls_command
            return {"text": run_modelcalls_command("detail")}
        except Exception:
            logger.exception("http ui: modelcalls info failed")
            return {"text": "model call metrics unavailable"}

    def _call_on_loop(self, fn, *args):
        """Run *fn* on the asyncio loop thread and return its result.

        Model switching recreates the AsyncOpenAI client; keep such config
        mutations on the loop thread instead of HTTP handler threads.
        """
        fut: concurrent.futures.Future = concurrent.futures.Future()

        def _run() -> None:
            try:
                fut.set_result(fn(*args))
            except Exception as exc:  # surfaced to the HTTP caller
                fut.set_exception(exc)

        self.loop.call_soon_threadsafe(_run)
        return fut.result(timeout=30)

    def models_info(self) -> dict:
        """Structured entries/roles for the models management panel."""
        try:
            overview = getattr(self.server, "models_overview", None)
            return overview() if overview is not None else {}
        except Exception:
            logger.exception("http ui: models_overview failed")
            return {}

    _SETUP_ACTIONS = ("restore", "setup_apply", "profile_save",
                      "profile_delete", "profile_apply")

    def model_setup_info(self) -> dict:
        """Everything the profile/ladder editor draws: live setup, effective
        ladder, profiles with their compatibility against this config."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"error": "model profiles need a local agent"}
        from agent.core import model_profiles as mp
        from agent.core.model_tier import build_ladder
        from agent.config.model_probe import entry_available
        ladder = []
        for name, power in build_ladder(cfg, check_available=False):
            e = cfg.model_entries.get(name)
            ladder.append({"name": name, "power": round(power, 1),
                           "live": bool(e is not None and entry_available(e))})
        profiles = {}
        for name, setup in sorted(mp.load_profiles().items()):
            _r, problems = mp.resolve(cfg, setup)
            profiles[name] = {**setup, "problems": problems}
        at = cfg.auto_tier
        return {"current": mp.capture(cfg),
                "ladder": ladder,
                "ladder_custom": bool(getattr(at, "ladder_order", None)),
                "ladder_on": bool(at.enabled and at.ladder),
                "effort": at.effort, "efforts": list(mp.EFFORTS),
                "profiles": profiles,
                "restore": self.model_restore,
                **self.models_info()}

    def model_setup_action(self, action: str, payload: dict) -> dict:
        agent = _agent_of(self.server)
        if agent is None:
            return {"ok": False, "msg": "model profiles need a local agent"}
        from agent.core import model_profiles as mp
        name = str(payload.get("name") or "").strip()
        try:
            if action == "restore":
                offer, self.model_restore = self.model_restore, None
                if not offer:
                    return {"ok": False, "msg": "no model setup to restore"}
                if not payload.get("accept"):
                    return {"ok": True, "msg": "kept the current model setup"}
                lines = self._call_on_loop(mp.apply, agent, offer["setup"])
                msg = "restored session model setup:\n" + "\n".join(lines)
            elif action == "setup_apply":
                # Built from live entry names: nothing to fingerprint-check.
                setup = {k: v for k, v in (payload.get("setup") or {}).items()
                         if k != "entries"}
                lines = self._call_on_loop(mp.apply, agent, setup)
                msg = "\n".join(lines) or "model setup unchanged"
            elif action == "profile_apply":
                setup = mp.load_profiles().get(name)
                if setup is None:
                    return {"ok": False, "msg": f"no profile '{name}'"}
                lines = self._call_on_loop(mp.apply, agent, setup)
                msg = f"profile '{name}' applied:\n" + "\n".join(lines)
            elif action == "profile_save":
                if not name:
                    return {"ok": False, "msg": "profile name required"}
                setup = payload.get("setup")
                mp.save_profile(agent.config, name,
                                setup if isinstance(setup, dict) else mp.capture(agent.config))
                msg = f"profile '{name}' saved"
            else:  # profile_delete
                if not mp.delete_profile(name):
                    return {"ok": False, "msg": f"no profile '{name}'"}
                msg = f"profile '{name}' deleted"
        except Exception as exc:
            logger.exception("http ui: model setup action failed")
            return {"ok": False, "msg": f"failed: {exc}"}
        return {"ok": True, "msg": _strip_rich(msg)}

    def _offer_model_restore(self) -> None:
        """After a resume: offer the session's hand-made model setup back when
        it differs from what this process runs. Pins are process state, so a
        restart (or a switch from a session pinned differently) loses them."""
        self.model_restore = None
        cfg = _agent_config(self.server)
        setup = getattr(self.session, "model_setup", None)
        if cfg is None or not setup:
            return
        from agent.core import model_profiles as mp
        try:
            if mp.same(mp.capture(cfg), setup):
                return
            _r, problems = mp.resolve(cfg, setup)
            self.model_restore = {"setup": setup, "problems": problems}
        except Exception:
            logger.debug("http ui: model restore offer failed", exc_info=True)

    def model_action(self, payload: dict) -> dict:
        """Mutating model ops from the browser: use / release / toggle / mode."""
        action = str(payload.get("action") or "")
        if action in self._SETUP_ACTIONS:
            return self.model_setup_action(action, payload)
        try:
            if action == "use":
                entry = str(payload.get("entry") or "")
                role = str(payload.get("role") or "").strip()
                arg = f"{role}={entry}" if role and role != "default" else entry
                ok, msg = self._call_on_loop(self.server.set_model, arg)
            elif action == "release":
                role = str(payload.get("role") or "").strip()
                arg = f"{role}=auto" if role else "auto"
                ok, msg = self._call_on_loop(self.server.set_model, arg)
            elif action == "toggle":
                save = bool(payload.get("save"))
                setter = getattr(
                    self.server,
                    "save_model_entry_enabled" if save else "set_model_entry_enabled",
                    None)
                if setter is None:
                    return {"ok": False, "msg": "server does not support entry toggling"}
                ok, msg = self._call_on_loop(
                    setter, str(payload.get("entry") or ""),
                    bool(payload.get("enabled")))
            elif action == "simple":
                cfg = _agent_config(self.server)
                if cfg is None:
                    return {"ok": False, "msg": "simple selection needs a local agent"}
                from agent.core import simple_select
                arg = " ".join(f"{k}={payload[k]}" for k in ("where", "model", "effort")
                               if payload.get(k))
                msg = simple_select.run_use_command(cfg, arg)
                ok = not msg.startswith("unknown")
                self.publish_mode_pick(chosen=True if ok and payload.get("where") else None)
            elif action == "mode":
                setter = getattr(self.server, "set_model_mode", None)
                if setter is None:
                    return {"ok": False, "msg": "server does not support model-mode"}
                ok, msg = self._call_on_loop(setter, str(payload.get("mode") or ""))
                if ok and payload.get("mode") and not msg.startswith("unknown"):
                    self.publish_mode_pick(chosen=True)
            elif action in ("use_all", "release_all"):
                # Pin/release one entry across every role it can serve. The
                # role list is the registry matrix minus the embedding role,
                # so a model is never pinned as the embedder.
                entry = str(payload.get("entry") or "")
                info = self.models_info().get("roles") or []
                # Env-forced roles cannot be pinned or released; skip them so a
                # bulk action is not reported as partly failed for choices the
                # environment has already overruled.
                roles = [r.get("role") for r in info
                         if r.get("role") and r.get("role") != "embeddings"
                         and not r.get("env_locked")]
                if action == "release_all":
                    roles = [r for r in roles
                             if r in {x.get("role") for x in info
                                      if x.get("pinned") and x.get("entry") == entry}]
                if not roles:
                    return {"ok": False, "msg": "no applicable roles"}
                args = ([f"{r}=auto" for r in roles] if action == "release_all"
                        else [f"{r}={entry}" for r in roles])
                results = [self._call_on_loop(self.server.set_model, a) for a in args]
                good = sum(1 for r in results if r[0])
                ok = bool(results) and good == len(results)
                act_verb = "released from" if action == "release_all" else "pinned to"
                msg = f"{entry} {act_verb} {good}/{len(results)} roles"
                # Logged because a partial pin is silent otherwise: background
                # roles (compaction, namer) left unpinned fall back to the
                # summarizer pool, which looks like "pin ignored" in the log.
                failed = [a for a, r in zip(args, results) if not r[0]]
                logger.info("models: %s%s", msg,
                            f" — failed: {', '.join(failed)}" if failed else "")
            elif action == "toggle_bulk":
                save = bool(payload.get("save"))
                setter = getattr(
                    self.server,
                    "save_model_entry_enabled" if save else "set_model_entry_enabled",
                    None)
                if setter is None:
                    return {"ok": False, "msg": "server does not support entry toggling"}
                names = [str(n) for n in (payload.get("entries") or []) if n]
                enabled = bool(payload.get("enabled"))
                results = [self._call_on_loop(setter, n, enabled) for n in names]
                good = sum(1 for r in results if r[0])
                ok = bool(results) and good == len(results)
                msg = (f"{good}/{len(results)} entries "
                       f"{'enabled' if enabled else 'disabled'}"
                       if results else "no entries selected")
            else:
                return {"ok": False, "msg": f"unknown action {action!r}"}
        except Exception as exc:
            logger.exception("http ui: model action failed")
            return {"ok": False, "msg": f"failed: {exc}"}
        return {"ok": bool(ok), "msg": _strip_rich(str(msg))}

    _FILE_LIST_MAX = 4000     # what we are willing to walk / hold
    _FILE_HITS_MAX = 12       # what the completion popup can show

    def file_list(self, query: str = "") -> dict:
        """Project files, for the @-completion in the message box.

        git ls-files where possible: it is fast and it already knows what is
        ignored. The fallback walk skips the directories a checkout is mostly
        made of, because a node_modules crawl would be the slowest thing this
        server does.
        """
        import subprocess
        from pathlib import Path as _P

        root = _P(self.workdir())
        paths: list[str] = []
        try:
            out = subprocess.run(
                _hg.argv("ls-files", "--cached", "--others", "--exclude-standard"),
                cwd=str(root), capture_output=True, text=True, timeout=5,
                env=_hg.env(),
            )
            if out.returncode == 0:
                paths = [ln for ln in out.stdout.splitlines() if ln][:self._FILE_LIST_MAX]
        except Exception:
            logger.debug("http ui: git ls-files failed", exc_info=True)
        if not paths:
            skip = {".git", "node_modules", ".venv", "venv", "__pycache__",
                    ".mypy_cache", ".pytest_cache", "dist", "build", ".agent"}
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith(".")]
                for fn in filenames:
                    rel = os.path.relpath(os.path.join(dirpath, fn), root)
                    paths.append(rel)
                    if len(paths) >= self._FILE_LIST_MAX:
                        break
                if len(paths) >= self._FILE_LIST_MAX:
                    break
        return {"files": _rank_paths(paths, query, self._FILE_HITS_MAX),
                "root": str(root), "truncated": len(paths) >= self._FILE_LIST_MAX}

    def triggers_info(self) -> dict:
        """Scheduled jobs and file/url/cmd watches.

        These outlive the session that created them, which makes them exactly
        the state one forgets having configured — and /schedule and /watch
        printed them once and left nothing on screen.
        """
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"jobs": [], "watches": [], "error": "not available on a remote backend"}
        try:
            from agent.core.scheduler import list_jobs
            jobs = list_jobs(cfg)
        except Exception:
            logger.debug("http ui: list_jobs failed", exc_info=True)
            return {"jobs": [], "watches": []}
        out: dict[str, list] = {"jobs": [], "watches": []}
        for j in jobs:
            row = {
                "id": j.id,
                "name": j.name or j.id,
                "prompt": (j.prompt or "")[:160],
                "kind": j.kind,
                "spec": j.spec,
                "enabled": bool(j.enabled),
                "one_shot": bool(j.one_shot),
                "next_run": j.next_run,
                "last_run": j.last_run,
                "last_status": j.last_status,
            }
            if j.kind == "watch":
                row["watch_type"] = j.watch_type
                row["watch_target"] = j.watch_target
                out["watches"].append(row)
            else:
                out["jobs"].append(row)
        out["jobs"].sort(key=lambda r: (not r["enabled"], r["next_run"] or 0))
        out["watches"].sort(key=lambda r: (not r["enabled"], r["name"]))
        return out

    @staticmethod
    def _typed_user_indices(msgs: list[dict]) -> list[int]:
        """Positions of messages the USER actually typed.

        Nudges, verify notes and goal checks are stored with role "user" too, so
        a plain reverse scan for role == "user" lands on a harness note and
        would re-send its text as if it were a question.
        """
        return [i for i, m in enumerate(msgs)
                if m.get("role") == "user" and not m.get("_injected_kind")
                and not m.get("_nudged") and isinstance(m.get("content"), str)
                and m["content"].strip()]

    def drop_last_exchange(self) -> dict:
        """Remove the last user message and everything it produced.

        Regenerating means asking the same question against the same history —
        so the previous answer, and the tool calls it made, have to go first,
        or the model just reads its own reply and agrees with it.
        """
        out = self.rewind_to_user(1, "")
        if not out.get("ok"):
            out["msg"] = "nothing to regenerate"
        return out

    def rewind_to_user(self, from_end: int, text: str = "") -> dict:
        """Cut history back to just before the *from_end*-th typed user message
        (1 = the last one) and hand that message's text back for editing.

        This is how a hallucinated answer leaves the model's context for good:
        it and everything after it stop being part of the conversation. Files
        those turns changed stay changed — that is what /undo is for.
        """
        msgs = list(self.server.get_messages())
        typed = self._typed_user_indices(msgs)
        try:
            from_end = int(from_end)
        except (TypeError, ValueError):
            from_end = 0
        if from_end < 1 or from_end > len(typed):
            return {"ok": False, "msg": "that message is no longer in the model's context "
                                        "(compacted or already dropped) — reload the page"}
        cut = typed[-from_end]
        current = (msgs[cut].get("content") or "").strip()
        if text.strip() and text.strip() != current:
            return {"ok": False, "msg": "history changed since this page loaded — reload"}
        self.server.set_messages(msgs[:cut])
        return {"ok": True, "text": current, "dropped": len(msgs) - cut}

    _SEARCH_HITS_MAX = 50
    _SEARCH_SNIPPET = 160

    def search_session(self, query: str, sid: str = "") -> dict:
        """Find text anywhere in a session, including what the view dropped.

        Ctrl+F walks the DOM, so it can only see the rows the browser still
        holds — the log is capped at 600. This reads the transcript itself.
        """
        q = (query or "").strip()
        if not q:
            return {"hits": [], "query": ""}
        if sid and (self.session is None or sid != self.session.id):
            from agent.memory.session import load_session
            session, msgs = load_session(sid)
            if session is None:
                return {"error": f"session '{sid}' not found"}
        else:
            msgs = self.server.get_messages()
        low = q.lower()
        hits = []
        for i, m in enumerate(msgs):
            role = m.get("role")
            if role not in ("user", "assistant", "tool"):
                continue
            text = m.get("content") or ""
            if not isinstance(text, str):
                continue
            at = text.lower().find(low)
            if at < 0:
                continue
            half = max(0, self._SEARCH_SNIPPET // 2 - len(q) // 2)
            start = max(0, at - half)
            snippet = text[start:start + self._SEARCH_SNIPPET].replace("\n", " ")
            hits.append({
                "i": i,
                "role": role,
                "snippet": ("…" if start else "") + snippet +
                           ("…" if start + self._SEARCH_SNIPPET < len(text) else ""),
                "count": text.lower().count(low),
            })
            if len(hits) >= self._SEARCH_HITS_MAX:
                break
        return {"hits": hits, "query": q,
                "truncated": len(hits) >= self._SEARCH_HITS_MAX}

    def plan_info(self) -> dict:
        """The active plan and the session goal, structured.

        Both existed only as text behind /plan and /goal: the agent's current
        multi-step state was the one thing the browser could not show.
        """
        out: dict = {"goal": "", "plan": None}
        try:
            out["goal"] = self.server.get_goal() or ""
        except Exception:
            logger.debug("http ui: get_goal failed", exc_info=True)
        try:
            from agent.ui.slash_plan import _active_plan
            agent = _agent_of(self.server)
            plan = _active_plan(agent) if agent is not None else None
        except Exception:
            logger.debug("http ui: active plan lookup failed", exc_info=True)
            plan = None
        if plan is None:
            return out
        done, total = plan.progress()
        ready = {s.id for s in plan.ready_steps()}
        current = plan.current_step()
        out["plan"] = {
            "id": plan.id,
            "goal": plan.goal,
            "status": plan.status,
            "done": done,
            "total": total,
            "current": current.id if current else "",
            "steps": [
                {"id": s.id,
                 "description": s.description,
                 "status": s.status,
                 "ready": s.id in ready and s.status == "pending",
                 "deps": list(s.deps),
                 "assigned_to": s.assigned_to,
                 "notes": (s.notes or "")[:200]}
                for s in plan.steps
            ],
        }
        return out

    #: The drawer shows this many rows. The count beside the fold header is the
    #: whole matching set, which is the number worth knowing — "30" was just
    #: this constant read back.
    _SESSION_ROWS = 30

    def sessions_info(self, query: str = "", sort: str = "updated") -> dict:
        """Recent saved sessions — backs the left-drawer session list.

        With a query, this is the same search /resume runs: name, description,
        tags, summary and classification, ranked. The drawer filter used to be
        a substring match over the thirty names already loaded, which could not
        find a session by what was discussed in it.

        Returns the capped rows plus `total`: how many sessions match at all,
        so the header can say "12 of 293" instead of counting to the cap.
        """
        total = 0
        try:
            from agent.memory.session import SORT_KEYS, list_sessions, search_sessions
            if sort not in SORT_KEYS:
                sort = "updated"
            # Both paths already read every session file, so counting the whole
            # match set costs nothing beyond the slice that used to be taken.
            matches = (search_sessions(query, limit=None, sort=sort) if query.strip()
                       else list_sessions(sort=sort))
            # Pinned first, before the row cap cuts anything; sort is stable,
            # so each group keeps the requested order. The session a restart
            # interrupted goes above them all — it is the likeliest pick.
            last = self.last_session_id
            matches.sort(key=lambda s: (not (last and not query.strip() and s.get("id") == last),
                                        not s.get("pinned")))
            live: dict = {}
            try:
                from agent.ui import live_sessions
                for r in live_sessions.read():
                    clients = self.bus.count() if r.get("self") else int(r.get("clients") or 0)
                    live.setdefault(r.get("session") or "", []).append(
                        {"port": r.get("port"), "clients": clients, "self": bool(r.get("self"))})
            except Exception:
                logger.debug("http ui: live sessions read failed", exc_info=True)
            total = len(matches)
            sessions = [
                {"id": s.get("id", ""),
                 "name": s.get("name") or s.get("short_name") or s.get("id", ""),
                 "updated_at": s.get("updated_at") or "",
                 "created_at": s.get("created_at") or "",
                 "tags": list(s.get("tags") or []),
                 "classification": s.get("classification") or "",
                 "messages": s.get("message_count", 0),
                 "summary": (s.get("description") or s.get("summary") or "")[:160],
                 "hidden": bool(s.get("hidden", False)),
                 "pinned": bool(s.get("pinned", False)),
                 "status": s.get("status") or "",
                 "status_reason": s.get("status_reason") or "",
                 "last": bool(last) and s.get("id") == last,
                 "live": live.get(s.get("id") or "", [])}
                for s in matches[:self._SESSION_ROWS]
            ]
        except Exception:
            logger.debug("http ui: list_sessions failed", exc_info=True)
            sessions = []
        return {"sessions": sessions, "query": query, "sort": sort,
                "total": total, "shown": len(sessions),
                "current": self.session.id if self.session else ""}

    def history_info(self, sid: str) -> dict:
        """Read-only message history of a saved session — backs the preview
        pane opened by clicking a session in the left drawer. The current
        session is served from memory so the preview matches the live log."""
        if self.session is not None and sid == self.session.id:
            msgs = self.server.get_messages()
            name = getattr(self.session, "name", "") or sid
            workdir = self.workdir()
        else:
            from agent.memory.session import get_working_dir, load_session
            session, msgs = load_session(sid)
            if session is None:
                return {"error": f"session '{sid}' not found"}
            name = getattr(session, "name", "") or session.id
            workdir = getattr(session, "working_dir", "") or str(get_working_dir())
        messages = _transcript(msgs, sid=sid)
        _attach_qa(sid, messages)
        return {"id": sid, "name": name, "workdir": workdir, "messages": messages}

    def tokstats_info(self, sid: str, seq: str) -> dict:
        """Token-confidence rows for one model call — fetched lazily when the
        overlay is opened on a replayed message (whole-session payloads would
        be megabytes)."""
        if not sid and self.session is not None:
            sid = self.session.id
        try:
            n = int(seq)
        except (TypeError, ValueError):
            return {"error": "bad seq"}
        rec = _tokstats_record(sid, n)
        return rec if rec is not None else {"error": "not found"}

    def qa_info(self, sid: str = "") -> dict:
        """Condensed Q/A data — per-turn one-line summaries from the QA log,
        with full content for inline expansion. Backs the condensed view."""
        if not sid:
            if self.session is None:
                return {"error": "no active session"}
            sid = self.session.id
        name = ""
        if self.session is not None and sid == self.session.id:
            name = self.session.name or self.session.short_name or ""
        else:
            from agent.memory.session import load_session
            s, _ = load_session(sid)
            if s is None:
                return {"error": f"session '{sid}' not found"}
            name = s.name or s.short_name or ""
        from agent.memory.qa_log import read_history_sync
        from agent.core.changeset import from_a_data as _changeset_from_a_data
        turns = []
        for tid, q, a in read_history_sync(sid):
            # from_a_data reads the new "changeset" key when present and falls
            # back to the old "modified_files" list (which can hold either bare
            # path strings or {path, added, removed} dicts) — one parse instead
            # of reimplementing that fallback here.
            turns.append({
                "turn": tid,
                "q": q.get("content") or "",
                "qs": q.get("summary_q") or "",
                "a": a.get("content") or "",
                "as": a.get("summary_a") or "",
                "tools": len(a.get("tool_calls") or []),
                "files": [f.path for f in _changeset_from_a_data(a).files],
                "duration": a.get("duration") or 0,
            })
        return {"id": sid, "name": name, "turns": turns}

    def diff_info(self, file_path: str) -> dict:
        """`git diff` (working tree, falling back to staged) for one file —
        backs the click-to-expand diff view on a turn's modified-files list."""
        import subprocess
        path = (file_path or "").strip().lstrip("/")
        if not path or ".." in path.split("/"):
            return {"path": file_path, "diff": "", "error": "invalid path"}
        cwd = self.workdir()
        try:
            result = subprocess.run(
                _hg.argv("diff", "--", path), capture_output=True, text=True,
                timeout=5, cwd=cwd or None, env=_hg.env())
            out = result.stdout if result.returncode == 0 else ""
            if not out.strip():
                result = subprocess.run(
                    _hg.argv("diff", "--cached", "--", path), capture_output=True,
                    text=True, timeout=5, cwd=cwd or None, env=_hg.env())
                out = result.stdout if result.returncode == 0 else ""
            return {"path": path, "diff": out}
        except Exception as exc:
            return {"path": path, "diff": "", "error": str(exc)}

    def changeset_info(self, turn: str, file_path: str, sid: str = "") -> dict:
        """The stored diff for one file in one round — backs the click-to-expand
        rows under a turn's changeset tiers.

        Unlike diff_info this reads the persisted A-record via
        core.changeset.from_a_data, not the working tree: the diff for turn 3
        must not change just because turn 7 edited the same file again.
        """
        from agent.core.changeset import stored_diff
        try:
            turn_id = int(turn)
        except (TypeError, ValueError):
            return {"error": "invalid turn"}
        sid = sid or (self.session.id if self.session is not None else "")
        # The lookup itself lives in core/changeset.py: a remote UI asks for the
        # same diff over the relay, and one answer means one behaviour.
        return stored_diff(sid, turn_id, file_path)

    # --- git history panel -------------------------------------------------
    # One commit per record: fields NUL-separated, records terminated by 0x1e,
    # so a subject/body containing anything else survives intact. The raw
    # --graph view is kept alongside the structured list because it is still
    # the clearest rendering of merges.
    _GIT_LOG_FMT = (
        "--pretty=format:%H%x00%h%x00%an%x00%ai%x00%cn%x00%ci%x00%P%x00%s%x00%b%x1e")
    # Graph rows carry the ASCII lane prefix git drew, then \x1f, then the
    # fields \x1e-terminated. Edge-only lines ("|\\", "| |") have no \x1f, so
    # the caller can reproduce the exact --graph layout row by row.
    _GIT_GRAPH_FMT = "--pretty=format:%x1f%H%x1f%h%x1f%an%x1f%ad%x1f%s%x1e"

    @staticmethod
    def _parse_git_graph(raw: str) -> list:
        """Rows in --graph order: {prefix, hash, ...}; hash is None on lines
        that draw lanes but no commit."""
        rows = []
        for line in (raw or "").split("\n"):
            if "\x1f" not in line:
                if line.strip():
                    rows.append({"prefix": line, "hash": None})
                continue
            prefix, _, rest = line.partition("\x1f")
            f = rest.rstrip("\x1e\r").split("\x1f")
            if len(f) < 5:
                continue
            rows.append({"prefix": prefix, "hash": f[0],
                         "short": f[1], "author": f[2], "adate": f[3],
                         "subject": f[4]})
        return rows

    def _git_graph(self, cwd, n: int, all_branches: bool, sub: str = "") -> tuple:
        """(raw, rows, err) for the --graph view, optionally inside a subrepo."""
        args = ["git"]
        if sub:
            args += ["-C", sub]
        args += ["log", "--graph", f"-{n}"]
        if all_branches:
            args.append("--all")
        args.append(self._GIT_GRAPH_FMT)
        raw, err = self._git_run(args, cwd)
        return raw, self._parse_git_graph(raw), err

    @staticmethod
    def _git_run(args: list, cwd) -> tuple:
        """(stdout, stderr); never raises, so a broken git renders an error
        line instead of a 500."""
        import subprocess
        try:
            if args and args[0] == "git":
                args = _hg.argv(*args[1:])
            r = subprocess.run(
                args, capture_output=True, text=True, timeout=10, cwd=cwd or None,
                env=_hg.env())
            if r.returncode == 0:
                return r.stdout, ""
            return "", (r.stderr or "git failed").strip()
        except Exception as exc:
            return "", str(exc)

    @staticmethod
    def _parse_git_log(raw: str) -> list:
        """Split NUL/RS-separated `--pretty=format` output into commit dicts."""
        commits = []
        for rec in (raw or "").split("\x1e"):
            rec = rec.strip("\r\n")
            if not rec:
                continue
            f = rec.split("\x00")
            if len(f) < 9:
                continue
            commits.append({
                "hash": f[0], "short": f[1],
                "author": f[2], "adate": f[3],
                "committer": f[4], "cdate": f[5],
                "parents": f[6].split() if f[6] else [],
                "subject": f[7], "body": f[8],
            })
        return commits

    def _git_submodules(self, cwd) -> list:
        """Registered subrepos from .gitmodules. The path list doubles as the
        allow-list that keeps ?sub= from reaching arbitrary directories."""
        out, _ = self._git_run(
            ["git", "config", "--file", ".gitmodules", "--get-regexp",
             r"^submodule\..*\.path$"], cwd)
        subs = []
        for line in out.splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2:
                name = parts[0][len("submodule."):-len(".path")]
                subs.append({"name": name, "path": parts[1].strip()})
        return subs

    def git_log_info(self, n: int = 50, all_branches: bool = True,
                     sub: str = "") -> dict:
        """Structured git history for the UI: commits, the submodule list and
        the raw `--graph` rendering. `sub` drills into one subrepo's own log."""
        try:
            n = max(1, min(int(n), 500))
        except (TypeError, ValueError):
            n = 50
        cwd = self.workdir()
        subs = self._git_submodules(cwd)
        if sub:
            return self.git_submodule_log(sub, subs, n=n)
        args = ["git", "log", f"-{n}"]
        if all_branches:
            args.append("--all")
        out, err = self._git_run(args + [self._GIT_LOG_FMT], cwd)
        graph, rows, gerr = self._git_graph(cwd, n, all_branches)
        return {"commits": self._parse_git_log(out), "graph": graph,
                "graph_rows": rows, "submodules": subs,
                "error": err or gerr, "n": n, "sub": ""}

    def git_submodule_log(self, sub: str, subs: list, n: int = 50) -> dict:
        """History of one submodule (`git -C <sub> log`), no checkout needed.
        `sub` must be a registered submodule path — otherwise a crafted query
        string could steer `-C` anywhere on disk."""
        cwd = self.workdir()
        if sub not in [s["path"] for s in subs]:
            return {"commits": [], "graph": "", "submodules": subs,
                    "error": "unknown submodule", "n": n, "sub": sub}
        out, err = self._git_run(
            ["git", "-C", sub, "log", f"-{n}", self._GIT_LOG_FMT], cwd)
        graph, rows, gerr = self._git_graph(cwd, n, False, sub=sub)
        return {"commits": self._parse_git_log(out), "graph": graph,
                "graph_rows": rows, "submodules": subs,
                "error": err or gerr, "n": n, "sub": sub}

    # Attachments land on disk under this dir (relative to the session's
    # workdir); message content stays a plain string, so what the draft gets is
    # a text reference the agent's file tools can open. An *image* gets the
    # `[image: path]` marker instead, which core/vision.py expands into a real
    # multimodal block at the API boundary when the active model has vision —
    # and leaves as a readable path when it does not.
    _UPLOAD_DIR = ".agent/uploads"
    _UPLOAD_MAX_BYTES = 20 * 1024 * 1024

    def upload_file(self, filename: str, data_b64: str) -> dict:
        import base64
        import re
        import uuid
        from pathlib import Path as _P

        name = _P((filename or "file").strip()).name  # strip any directory components
        name = re.sub(r"[^A-Za-z0-9._-]", "_", name) or "file"
        if len(data_b64 or "") > self._UPLOAD_MAX_BYTES * 4 // 3 + 8:
            return {"ok": False, "msg": "file too large (20MB cap)"}
        try:
            raw = base64.b64decode(data_b64 or "", validate=True)
        except Exception:
            return {"ok": False, "msg": "bad base64 data"}
        if len(raw) > self._UPLOAD_MAX_BYTES:
            return {"ok": False, "msg": "file too large (20MB cap)"}
        dest_dir = _P(self.workdir()) / self._UPLOAD_DIR
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            stem, dot, ext = name.partition(".")
            unique = f"{stem}-{uuid.uuid4().hex[:8]}{dot}{ext}"
            dest = dest_dir / unique
            dest.write_bytes(raw)
        except Exception as exc:
            logger.exception("http ui: upload failed")
            return {"ok": False, "msg": f"save failed: {exc}"}
        rel = f"{self._UPLOAD_DIR}/{unique}"
        from agent.core.vision import IMAGE_EXTS
        is_image = dest.suffix.lower() in IMAGE_EXTS
        return {"ok": True, "path": rel, "bytes": len(raw),
                "kind": "image" if is_image else "file",
                "vision": bool(is_image and self._vision_on())}

    def _vision_on(self) -> bool:
        """Does the active model accept image blocks? (drives the upload notice)"""
        try:
            return bool(self.server.get_llm_info().get("vision"))
        except Exception:
            logger.debug("http ui: vision capability lookup failed", exc_info=True)
            return False

    def session_action(self, payload: dict) -> dict:
        """Session list ops from the browser: new / rename / hide / pin / status /
        autoname / switch."""
        action = str(payload.get("action") or "")
        sid = str(payload.get("id") or "")
        cur = self.session is not None and sid == self.session.id
        try:
            if action == "rename":
                new = str(payload.get("name") or "").strip()
                if not new:
                    return {"ok": False, "msg": "empty name"}
                from agent.memory.session import _sanitize_short_name
                short = _sanitize_short_name(new.replace(" ", "-").lower())
                if cur:
                    # Mutate the live object — a file round-trip would be
                    # clobbered by the next turn-end save of the stale copy.
                    def _do() -> None:
                        self.session.name = new
                        self.session.short_name = short
                        self.server.save_session(self.session)
                    self._call_on_loop(_do)
                else:
                    from agent.memory.session import update_session_fields
                    s, err = update_session_fields(sid, name=new, short_name=short)
                    if s is None:
                        return {"ok": False, "msg": err}
                return {"ok": True, "msg": f"renamed to '{new}'"}

            if action in ("hide", "pin"):
                on = bool(payload.get("hidden" if action == "hide" else "pinned", True))
                field_ = "hidden" if action == "hide" else "pinned"
                err = self._edit_session(sid, cur, lambda s: setattr(s, field_, on))
                if err:
                    return {"ok": False, "msg": err}
                word = {("hide", True): "hidden", ("hide", False): "unhidden",
                        ("pin", True): "pinned", ("pin", False): "unpinned"}[(action, on)]
                return {"ok": True, "msg": f"session {word}"}

            if action == "status":
                # Bookkeeping only (todo/completed/broken, "" reopens): stored
                # on the session file, never put into the model's context.
                from agent.memory.session import (
                    BROKEN_REASONS, SESSION_STATUSES, set_session_status)
                status = str(payload.get("status") or "").strip().lower()
                reason = str(payload.get("reason") or "").strip().lower()
                if status and status not in SESSION_STATUSES:
                    return {"ok": False, "msg": f"unknown status {status!r}"}
                if status == "broken" and reason and reason not in BROKEN_REASONS:
                    return {"ok": False, "msg": f"unknown reason {reason!r}"}
                err = self._edit_session(
                    sid, cur, lambda s: set_session_status(s, status, reason))
                if err:
                    return {"ok": False, "msg": err}
                label = status + (f" ({reason})" if status == "broken" and reason else "")
                return {"ok": True,
                        "msg": f"session marked {label}" if status else "session reopened"}

            if action == "autoname":
                fn = getattr(self.server, "autoname_session", None)
                if fn is None:
                    return {"ok": False, "msg": "auto-naming not supported by this server"}
                fut = asyncio.run_coroutine_threadsafe(fn(sid), self.loop)
                ok, msg = fut.result(timeout=120)
                if ok and cur:
                    # Sync the freshly generated metadata onto the live object.
                    def _reload() -> None:
                        from agent.memory.session import load_session
                        s2, _ = load_session(sid)
                        if s2 is not None:
                            for a in ("name", "short_name", "description",
                                      "summary", "tags", "classification"):
                                setattr(self.session, a, getattr(s2, a))
                    self._call_on_loop(_reload)
                return {"ok": bool(ok), "msg": str(msg)}

            if action == "new":
                if self.busy and not self._force_stop(payload):
                    return {"ok": False, "msg": "turn in progress — stop it before starting a new session",
                            "busy": True}
                mode = str(payload.get("mode") or "").strip().lower() or None
                if mode is not None:
                    from agent.security import vault as _vault
                    if mode not in _vault.MODES:
                        return {"ok": False, "msg": f"unknown session mode {mode!r}"}
                    # Vault needs a passphrase, and the browser is the one
                    # channel it must never travel; entering it stays a
                    # terminal action (an already-unlocked vault carries over).
                    if mode == "vault" and not _vault.encrypting():
                        return {"ok": False,
                                "msg": "vault mode is entered from the terminal "
                                       "(--vault or /vault) — the passphrase is "
                                       "never typed in the browser"}
                new_id = self._call_on_loop(self.start_new_session, mode)
                self.bus.publish({"type": "switched", "session": new_id})
                if mode is not None:
                    self.bus.publish({"type": "mode", "mode": mode})
                label = f" ({mode})" if mode else ""
                return {"ok": True, "msg": f"started new session {new_id}{label}"}

            if action == "switch":
                if self.busy and not self._force_stop(payload):
                    return {"ok": False, "msg": "turn in progress — stop it before switching",
                            "busy": True}
                if cur:
                    return {"ok": True, "msg": "already the active session"}

                new_id = self._call_on_loop(self.switch_session, sid)
                # All connected clients resync their view to the new session.
                self.bus.publish({"type": "switched", "session": new_id})
                return {"ok": True, "msg": f"switched to session {new_id}"}

            return {"ok": False, "msg": f"unknown action {action!r}"}
        except Exception as exc:
            logger.exception("http ui: session action failed")
            return {"ok": False, "msg": f"failed: {exc}"}

    def _edit_session(self, sid: str, cur: bool, fn) -> str:
        """Apply *fn(session)* to a session's metadata and persist it.
        Returns an error message, or "" on success.

        The live session is mutated in place — a file round-trip would be
        clobbered by the next turn-end save of the stale copy. Others are
        edited on disk without touching their last-activity time.
        """
        if cur:
            def _do() -> None:
                fn(self.session)
                self.server.save_session(self.session)
            self._call_on_loop(_do)
            return ""
        from agent.memory.session import load_session, save_session
        s, messages = load_session(sid)
        if s is None:
            return f"session '{sid}' not found"
        fn(s)
        save_session(s, messages, touch=False)
        return ""

    def _force_stop(self, payload: dict, timeout: float = 10.0) -> bool:
        """Hard-stop a running turn on behalf of new/switch, for a browser that
        asked to force it. Returns True once the turn is gone.

        An endpoint that dies mid-turn (a crashing remote model, a wedged
        backend) can leave the agent busy indefinitely, and every session
        action then refuses. The browser offers "kill the turn" rather than
        leaving the UI with no way out.
        """
        if not payload.get("force"):
            return False
        self.request_stop("hard")
        deadline = time.monotonic() + timeout
        while self.busy and time.monotonic() < deadline:
            time.sleep(0.1)
        return not self.busy

    def stats_info(self) -> dict:
        """Session stats — totals, per-model token split, output breakdown."""
        out: dict = {"stats": {}, "models": [], "output": [], "throughput": [],
                     "messages": 0, "cost_usd": 0.0}
        try:
            out["stats"] = self.server.stats()
        except Exception:
            logger.debug("http ui: stats failed", exc_info=True)
        try:
            from agent.metrics.model_calls import session_token_rows
            out["models"] = session_token_rows()
            out["cost_usd"] = self._cost_usd()
        except Exception:
            logger.debug("http ui: session_token_rows failed", exc_info=True)
        try:
            # Cross-session throughput per model entry, heaviest first.
            from agent.metrics.model_stats import load_stats, stats_for
            from agent.metrics.model_history import (
                known_entries, series, window_summary)
            snap = load_stats()
            names = list(snap) + [n for n in known_entries() if n not in snap]
            rows = []
            for name in names:
                row = dict(stats_for(name, snap), name=name)
                # 7 days in 24 buckets: enough to see a slow endpoint or a
                # regression without shipping every raw sample to the browser.
                row["series"] = series(name, hours=168, buckets=24)
                row["day"] = window_summary(name, hours=24)
                row["week"] = window_summary(name, hours=168)
                rows.append(row)
            rows.sort(key=lambda r: -(r.get("tokens_in", 0) + r.get("tokens_out", 0)
                                      + r.get("week", {}).get("calls", 0)))
            out["throughput"] = rows
        except Exception:
            logger.debug("http ui: model_stats failed", exc_info=True)
        try:
            out["output"] = self.server.output_breakdown()
        except Exception:
            logger.debug("http ui: output_breakdown failed", exc_info=True)
        try:
            out["messages"] = self.server.message_count()
        except Exception:
            pass
        return out

    # ── memory & indexes ──────────────────────────────────────────────────
    def memory_info(self, deep: bool = False) -> dict:
        """High-level view of every memory tier and index this project has.

        The shared overview (agent/memory/overview.py) also backs /memory in
        the terminal UIs, so the browser and the console can never drift.
        `deep` adds the index-freshness scan, which walks the project tree.
        """
        from agent.memory.overview import overview

        config = _agent_config(self.server)
        if config is None:
            return {"tiers": [], "notes": [], "skills": [],
                    "warnings": [_NEEDS_LOCAL]}
        sid = self.session.id if self.session else ""
        return overview(config, session_id=sid, mode=self.session_mode(), deep=deep)

    def _sid(self) -> str:
        return self.session.id if self.session else ""

    def memory_tiers(self) -> dict:
        """Left rail of the memory view: what can be browsed, and how much."""
        from agent.memory.browse import tiers
        config = _agent_config(self.server)
        if config is None:
            return {"tiers": [], "error": _NEEDS_LOCAL}
        return {"tiers": tiers(config, session_id=self._sid())}

    def memory_browse(self, tier: str, query: str = "", limit: int = 50) -> dict:
        from agent.memory.browse import browse
        config = _agent_config(self.server)
        if config is None:
            return {"items": [], "error": _NEEDS_LOCAL}
        return browse(config, tier, query, limit, session_id=self._sid())

    def memory_item(self, tier: str, item_id: str) -> dict:
        from agent.memory.browse import item
        config = _agent_config(self.server)
        if config is None:
            return {"error": _NEEDS_LOCAL}
        return item(config, tier, item_id, session_id=self._sid())

    def units_api(self, kind: str, q: dict) -> dict:
        """Code-unit explorer (agent/memory/units_explorer.py), read-only."""
        from agent.memory import units_explorer as ux
        config = _agent_config(self.server)
        if config is None:
            return {"error": _NEEDS_LOCAL}
        one = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
        num = lambda k, d, hi: max(0, min(hi, int(one(k)) if one(k).isdigit() else d))  # noqa: E731
        tier = one("tier", "unit")
        try:
            if kind == "summary":
                return ux.summary(config)
            if kind == "files":
                return ux.files(config, tier, one("q"), num("limit", 300, 2000))
            if kind == "list":
                if one("semantic") == "1" and one("q").strip():
                    return self._units_semantic(config, tier, one("q"))
                return ux.units(config, tier, path=one("path"), parent=one("parent"),
                                query=one("q"), level=one("level"), status=one("status"),
                                confidence=one("confidence"), review=one("review"),
                                offset=num("offset", 0, 10**9),
                                limit=max(1, num("limit", 100, 500)))
            if kind == "node":
                return ux.node(config, tier, one("id"))
            if kind == "pseudo":
                text = self._rea_pseudo(one("path"), one("addr"))
                return {"text": text} if text else {"error": "REA is not running or "
                                                    "has no pseudocode for this address"}
        except ValueError as exc:
            return {"error": str(exc)}
        return {"error": f"unknown units endpoint '{kind}'"}

    def _embedder(self):
        a = _agent_of(self.server)
        try:
            return a.data_provider.get_embedder() if a is not None else None
        except Exception:
            return None

    def _units_semantic(self, config, tier: str, query: str) -> dict:
        from agent.memory import units_review as ur
        emb = self._embedder()
        if emb is None:
            return {"items": [], "total": 0, "note": "no embedder configured — semantic "
                    "search needs [embeddings]"}
        try:
            vec = emb.embed_one(query)
        except Exception as exc:
            return {"items": [], "total": 0, "note": f"embedding the query failed: {exc}"}
        return ur.semantic(config, tier, vec)

    def _rea_pseudo(self, path: str, addr: str) -> str:
        """Pseudocode from a running REA server, for units stored without it."""
        config = _agent_config(self.server)
        if config is None or not path or not addr:
            return ""
        try:
            from agent.mcp import manager
            from agent.rag.rea_facts import ReaFacts
            server = manager.get_server(config.asm.rea_server)
            if server is None:
                return ""
            facts = ReaFacts(*server)
            facts.open(path)
            return facts.pseudocode(addr)
        except Exception:
            logger.debug("http ui: REA pseudocode fetch failed", exc_info=True)
            return ""

    def units_action(self, kind: str, payload: dict) -> dict:
        """Reviewer writes from the explorer (agent/memory/units_review.py)."""
        from agent.memory import units_review as ur
        config = _agent_config(self.server)
        if config is None:
            return {"error": _NEEDS_LOCAL}
        tier = str(payload.get("tier") or "unit")
        uid = str(payload.get("id") or "")
        try:
            if kind == "edit":
                return ur.edit(config, tier, uid, name=payload.get("name"),
                               description=payload.get("description"),
                               embedder=self._embedder())
            if kind == "review":
                return ur.review(config, tier, uid, payload.get("verdict") or None,
                                 str(payload.get("note") or ""))
            if kind == "redescribe":
                return ur.redescribe(config, tier, uid, embedder=self._embedder(),
                                     fetch_pseudo=self._rea_pseudo)
        except (ur.ReviewError, ValueError) as exc:
            return {"error": str(exc)}
        except Exception as exc:
            logger.warning("http ui: units %s failed", kind, exc_info=True)
            return {"error": f"{type(exc).__name__}: {exc}"}
        return {"error": f"unknown units action '{kind}'"}

    # ── on-demand heal ────────────────────────────────────────────────────
    def _heal_signals(self, focus: str = "") -> tuple[str, dict]:
        from agent.core.self_heal import heal_request
        config = _agent_config(self.server)
        try:
            messages = self.server.get_messages()
        except Exception:
            messages = []
        sid = self.session.id if self.session else ""
        return heal_request(config, sid, messages, focus)

    def heal_info(self) -> dict:
        """What a heal would work from — lets the browser show the evidence
        (and its size) before the user spends a turn on it."""
        from agent.core.self_heal import summary_line, format_evidence
        try:
            prompt, signals = self._heal_signals()
        except Exception:
            logger.debug("http ui: heal signal collection failed", exc_info=True)
            return {"ok": False, "summary": "signal collection failed",
                    "counts": {}, "suspects": [], "evidence": "", "busy": self.busy}
        return {
            "ok": True,
            "summary": summary_line(signals),
            "counts": signals.get("counts", {}),
            "suspects": signals.get("suspects", []),
            "evidence": format_evidence(signals),
            "prompt_chars": len(prompt),
            "busy": self.busy,
        }

    def heal_action(self, payload: dict) -> dict:
        """Run the introspection prompt in the *current* session.

        Deliberately the same submit path a typed prompt takes: the user stays
        on the session view and watches the diagnosis stream in, and a heal
        asked for mid-turn is injected into the running turn rather than
        queued behind the failure that prompted it.
        """
        from agent.core.self_heal import summary_line
        focus = str(payload.get("focus") or "")
        try:
            prompt, signals = self._heal_signals(focus)
        except Exception:
            logger.exception("http ui: heal failed")
            return {"ok": False, "msg": "heal failed to collect signals"}
        injected = self.submit(prompt)
        self.bus.publish({"type": "sys", "text": "self-heal: " + summary_line(signals)})
        return {"ok": True, "injected": injected,
                "summary": summary_line(signals),
                "counts": signals.get("counts", {})}


def _make_handler(ui: _HttpUI):
    def _clients():
        # Absent on test doubles and router-managed processes: token-only access.
        return getattr(ui, "clients", None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # silence per-request stderr noise
            # Query stripped: `/?token=…` must not reach agent.log (sandbox-readable).
            from agent.ui_server.auth import redact_query
            logger.debug("http ui: %s " + fmt, self.client_address[0],
                         *(redact_query(a) for a in args))

        def _check_auth(self) -> bool:
            """Origin/Host + per-process token on every request.

            Origin/Host is the DNS-rebinding guard; the token is the
            authorisation: loopback alone lets any local process in, so a
            request must additionally carry the token printed at startup,
            either as `?token=…` (the page load, which is then handed the
            cookie) or as the cookie on every later request. A router-proxied
            request is authorised by the project secret instead (s5).
            Returns True if the request is allowed, False if it should be rejected.
            """
            from agent.ui_server.auth import constant_time_compare, origin_host_error, validate_origin_host
            if not getattr(ui, "any_host", False) and not validate_origin_host(self):
                self._json(origin_host_error(self), 403)
                return False
            # Project secret (s5): if running under a router, reject unproxied requests.
            secret = os.environ.get("AGENT_PROJECT_SECRET", "")
            if secret:
                given = self.headers.get("X-Project-Secret", "")
                if not given or not constant_time_compare(given, secret):
                    self._json({"error": "forbidden — direct access blocked (use router)"}, 403)
                    return False
                return True
            if ui.auth.validate_cookie(self):
                return True
            if _clients() is not None:
                from agent.ui_server.auth import _extract_cookie
                from agent.ui_server.client_auth import COOKIE
                if _clients().validate(_extract_cookie(self, COOKIE) or "") is not None:
                    return True
            if ui.auth.validate_bootstrap(self):
                # Serve the response, and leave the cookie behind so the page's
                # fetch()/EventSource calls authorise without the URL.
                self._auth_cookie = ui.auth.session_cookie_header()
                return True
            if _clients() is not None and self.command == "GET" and \
                    self.path.split("?", 1)[0] in ("", "/", "/index.html"):
                # Unknown browser opening the page: ask the operator instead of a 403.
                from agent.ui_server.client_auth import WAIT_PAGE
                self._bytes(WAIT_PAGE.encode(), "text/html; charset=utf-8")
                return False
            self._json({"error": "forbidden — token required. Open the URL "
                                 "printed in the terminal at startup (it ends "
                                 "in /?token=…), or append ?token=… to this "
                                 "address."
                                 + (" Or open / to ask the operator for access."
                                    if _clients() is not None else "")}, 403)
            return False

        def _connect_api(self) -> bool:
            """Unauthenticated connect-request endpoints (Origin/Host still enforced).

            Returns True when the request was handled here.
            """
            path = self.path.split("?", 1)[0]
            if _clients() is None or path not in ("/api/connect", "/api/connect/status"):
                return False
            from agent.ui_server.auth import origin_host_error, validate_origin_host
            if not getattr(ui, "any_host", False) and not validate_origin_host(self):
                self._json(origin_host_error(self), 403)
                return True
            if os.environ.get("AGENT_PROJECT_SECRET", ""):
                return False   # router-managed: the router authenticates
            if path == "/api/connect" and self.command == "POST":
                p, claim, err = _clients().request(self.client_address[0],
                                                   self.headers.get("User-Agent", ""),
                                                   # Host only matters once any name is admitted.
                                                   self.headers.get("Host", "") if ui.any_host else "")
                self._json({"error": err} if err else
                           {"id": p.id, "code": p.code, "claim": claim}, 429 if err else 200)
                return True
            if path == "/api/connect/status" and self.command == "GET":
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                state, token, remember = _clients().status((q.get("id") or [""])[0],
                                                           (q.get("claim") or [""])[0])
                if token:
                    self._auth_cookie = _clients().cookie_header(token, remember, getattr(ui, 'tls', False))
                self._json({"state": state})
                return True
            return False

        def _emit_auth_cookie(self) -> None:
            """Hand over the token cookie after a ?token=… bootstrap."""
            hdr = getattr(self, "_auth_cookie", "")
            if hdr:
                self._auth_cookie = ""
                self.send_header("Set-Cookie", hdr)

        def _bytes(self, body: bytes, ctype: str, cache: str = "") -> None:
            # A browser that navigates away mid-response drops the socket; the
            # write then raises and the stdlib server dumps a traceback with
            # request locals in it. Nothing to do about it but note it.
            try:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                if cache:
                    self.send_header("Cache-Control", cache)
                self._emit_auth_cookie()
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                logger.debug("http ui: client dropped during response: %s", exc)

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self._emit_auth_cookie()
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                logger.debug("http ui: client dropped during response: %s", exc)

        def do_GET(self):
            if self._connect_api():
                return
            if not self._check_auth():
                return
            # The startup URL carries ?token=…, so match on the path alone.
            page_path = self.path.split("?", 1)[0]
            if page_path in ("", "/") or page_path.startswith("/index"):
                self._bytes(_PAGE.encode(), "text/html; charset=utf-8")
            elif self.path in _STATIC_ASSETS:
                content_type, body = _STATIC_ASSETS[self.path]
                self._bytes(body, content_type, cache="no-cache")
            elif self.path == "/api/state":
                self._json(ui.state())
            elif self.path == "/api/clients":
                self._json({"enabled": _clients() is not None, "clients": [
                    {"id": c.id, "ip": c.ip, "agent": c.agent, "remember": c.remember,
                     "last_seen": c.last_seen, "expires": c.expires}
                    for c in (_clients().clients() if _clients() else [])],
                    "pending": [p.public() for p in (_clients().pending() if _clients() else [])]})
            elif self.path == "/api/context":
                self._json(ui.context_info())
            elif self.path == "/api/modelcalls":
                self._json(ui.modelcalls_info())
            elif self.path == "/api/stats":
                self._json(ui.stats_info())
            elif self.path.startswith("/api/memory"):
                from urllib.parse import parse_qs, urlparse
                parsed = urlparse(self.path)
                q = parse_qs(parsed.query)
                one = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
                if parsed.path == "/api/memory/tiers":
                    self._json(ui.memory_tiers())
                elif parsed.path == "/api/memory/browse":
                    raw = one("limit", "50")
                    limit = int(raw) if raw.isdigit() else 50
                    self._json(ui.memory_browse(
                        one("tier", "note"), one("q"), max(1, min(500, limit))))
                elif parsed.path == "/api/memory/item":
                    self._json(ui.memory_item(one("tier", "note"), one("id")))
                else:
                    self._json(ui.memory_info(deep=one("deep", "0") == "1"))
            elif self.path.startswith("/api/units/"):
                from urllib.parse import parse_qs, urlparse
                parsed = urlparse(self.path)
                self._json(ui.units_api(parsed.path.removeprefix("/api/units/"),
                                        parse_qs(parsed.query)))
            elif self.path.startswith("/api/sessions"):
                from urllib.parse import parse_qs, urlparse
                _qs = parse_qs(urlparse(self.path).query)
                q = (_qs.get("q") or [""])[0]
                sort = (_qs.get("sort") or ["updated"])[0]
                self._json(ui.sessions_info(q, sort))
            elif self.path.startswith("/api/history"):
                from urllib.parse import parse_qs, urlparse
                sid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
                self._json(ui.history_info(sid))
            elif self.path.startswith("/api/tokstats"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                self._json(ui.tokstats_info((qs.get("id") or [""])[0],
                                            (qs.get("seq") or [""])[0]))
            elif self.path.startswith("/api/qa"):
                from urllib.parse import parse_qs, urlparse
                sid = (parse_qs(urlparse(self.path).query).get("id") or [""])[0]
                self._json(ui.qa_info(sid))
            elif self.path.startswith("/api/diff"):
                from urllib.parse import parse_qs, urlparse
                fp = (parse_qs(urlparse(self.path).query).get("file") or [""])[0]
                self._json(ui.diff_info(fp))
            elif self.path.startswith("/api/changeset"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                turn = (qs.get("turn") or [""])[0]
                fp = (qs.get("file") or [""])[0]
                sid = (qs.get("id") or [""])[0]
                self._json(ui.changeset_info(turn, fp, sid))
            elif self.path == "/manifest.webmanifest":
                self._bytes(_MANIFEST.encode(), "application/manifest+json")
            elif self.path in ("/icon-192.png", "/icon-512.png"):
                size = 512 if "512" in self.path else 192
                self._bytes(_icon_png(size), "image/png",
                            cache="public, max-age=86400")
            elif self.path.startswith("/api/search"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                self._json(ui.search_session((qs.get("q") or [""])[0],
                                             (qs.get("id") or [""])[0]))
            elif self.path.startswith("/api/files"):
                from urllib.parse import parse_qs, urlparse
                q = (parse_qs(urlparse(self.path).query).get("q") or [""])[0]
                self._json(ui.file_list(q))
            elif self.path == "/api/triggers":
                self._json(ui.triggers_info())
            elif self.path == "/api/plan":
                self._json(ui.plan_info())
            elif self.path == "/api/models":
                self._json(ui.models_info())
            elif self.path == "/api/model_setup":
                self._json(ui.model_setup_info())
            elif self.path == "/api/slash":
                self._json({"commands": _slash_catalog(),
                            "known": sorted(_known_slash())})
            elif self.path == "/api/heal":
                self._json(ui.heal_info())
            elif self.path == "/api/grants":
                self._json(ui.grants_info())
            elif self.path == "/api/remote":
                self._json(ui.remote_info())
            elif self.path == "/api/usb":
                self._json(ui.usb_info())
            elif self.path.startswith("/api/usb/snippet"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                g = lambda k: (q.get(k) or [""])[0]
                self._json(ui.usb_snippet(g("dev"), g("name"), g("desc"), g("serial") != "0"))
            elif self.path.startswith("/api/todos"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                self._json(ui.todos_info(status=(q.get("status") or [""])[0],
                                         kind=(q.get("type") or [""])[0],
                                         limit=int((q.get("limit") or ["100"])[0] or 100)))
            elif self.path.startswith("/api/todo"):
                from urllib.parse import parse_qs, urlparse
                q = parse_qs(urlparse(self.path).query)
                self._json(ui.todo_info((q.get("id") or [""])[0]))
            elif self.path == "/api/background":
                try:
                    self._json({"jobs": ui.server.background_info()})
                except Exception as exc:
                    self._json({"jobs": [], "error": str(exc)})
            elif self.path.startswith("/api/gitlog"):
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                n = (qs.get("n") or ["50"])[0]
                n = int(n) if str(n).isdigit() else 50
                all_b = (qs.get("all") or ["1"])[0] in ("1", "true", "yes")
                sub = (qs.get("sub") or [""])[0]
                self._json(ui.git_log_info(n=n, all_branches=all_b, sub=sub))
            elif self.path == "/api/events":
                self._sse()
            else:
                self._json({"error": "not found"}, 404)

        def _sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self._emit_auth_cookie()
            self.end_headers()
            q = ui.bus.subscribe()
            ui.beacon()
            ui.bus.publish({"type": "live"})
            try:
                while True:
                    try:
                        ev = q.get(timeout=15)
                        data = json.dumps(ev)
                    except queue.Empty:
                        data = None
                    try:
                        if data is None:
                            self.wfile.write(b": keepalive\n\n")
                        else:
                            self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break
            finally:
                ui.bus.unsubscribe(q)
                ui.beacon()
                ui.bus.publish({"type": "live"})

        def do_POST(self):
            if self._connect_api():
                return
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                self._json({"error": "bad json"}, 400)
                return
            if self.path == "/api/tokstats":
                self._json(ui.set_token_stats(bool(payload.get("enabled"))))
                return
            if self.path == "/api/connect/decide":
                if _clients() is None:
                    self._json({"error": "connection approval is off"}, 400)
                    return
                ok = _clients().decide(str(payload.get("id") or ""), bool(payload.get("allow")),
                                       bool(payload.get("remember")))
                if ok:
                    ui.bus.publish({"type": "connect_done", "id": str(payload.get("id") or "")})
                self._json({"ok": ok} if ok else {"error": "no such pending request (expired?)"})
                return
            if self.path == "/api/clients/revoke":
                ok = _clients() is not None and _clients().revoke(str(payload.get("id") or ""))
                self._json({"ok": bool(ok)})
                return
            if self.path.startswith("/api/units/"):
                self._json(ui.units_action(self.path.removeprefix("/api/units/"), payload))
                return
            if self.path == "/api/chat":
                text = str(payload.get("text") or "").strip()
                if not text:
                    self._json({"error": "empty"}, 400)
                    return
                sid = str(payload.get("session_id") or "")
                if text.startswith("/") and not sid:
                    self._json({"ok": True, "injected": False,
                                "slash": ui.submit_slash(text)})
                elif sid:
                    self._json({"ok": True, "status": ui.submit_to(sid, text)})
                else:
                    self._json({"ok": True, "injected": ui.submit(text)})
            elif self.path == "/api/stop":
                mode = str(payload.get("mode") or "soft").lower()
                ui.request_stop("hard" if mode == "hard" else "soft")
                self._json({"ok": True})
            elif self.path == "/api/loopguard":
                choice = str(payload.get("choice") or "stop")
                if choice not in ("continue", "stop", "kill"):
                    self._json({"ok": False, "msg": f"bad choice {choice!r}"}, 400)
                elif ui.loop_guard_choice(choice):
                    self._json({"ok": True})
                else:
                    self._json({"ok": False, "msg": "no loop-guard prompt pending"})
            elif self.path == "/api/permission":
                choice = str(payload.get("choice") or "")
                if ui.permission_choice(choice):
                    self._json({"ok": True})
                else:
                    self._json({"ok": False,
                                "msg": "no permission prompt pending, or unknown choice"}, 400)
            elif self.path == "/api/model":
                self._json(ui.model_action(payload))
            elif self.path == "/api/background":
                jid = payload.get("id")
                try:
                    ok = bool(jid is not None and ui.server.kill_background(int(jid)))
                except Exception:
                    ok = False
                self._json({"ok": ok} if ok else
                           {"ok": False, "msg": f"job {jid} not found or not killable"})
            elif self.path == "/api/session":
                self._json(ui.session_action(payload))
            elif self.path == "/api/regenerate":
                if ui.busy:
                    self._json({"ok": False, "msg": "a turn is running"})
                else:
                    self._json(ui.drop_last_exchange())
            elif self.path == "/api/rewind":
                if ui.busy:
                    self._json({"ok": False, "msg": "a turn is running"})
                else:
                    self._json(ui.rewind_to_user(payload.get("from_end"),
                                                 str(payload.get("text") or "")))
            elif self.path == "/api/upload":
                fname = str(payload.get("filename") or "")
                data = str(payload.get("data") or "")
                self._json(ui.upload_file(fname, data))
            elif self.path == "/api/voice":
                self._json(ui.voice_feed(payload))
            elif self.path == "/api/heal":
                self._json(ui.heal_action(payload))
            elif self.path == "/api/grants":
                self._json(ui.grant_action(payload))
            elif self.path == "/api/remote":
                self._json(ui.remote_action(payload))
            elif self.path == "/api/usb":
                self._json(ui.usb_action(payload))
            elif self.path == "/api/todo":
                self._json(ui.todo_action(payload))
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def _write_project_pidfile_if_enabled(agent, port: int) -> str | None:
    """Write a per-project pidfile (0600) so the multi-project router
    can discover this process.

    Enabled when AGENT_PROJECT_PIDFILE_DIR is set in the environment, or
    when the router is controlling this process (AGENT_ROUTER_MANAGED=1).
    Returns the pidfile path or None.
    """
    if not os.environ.get("AGENT_PROJECT_PIDFILE_DIR") and not os.environ.get("AGENT_ROUTER_MANAGED"):
        return None
    try:
        from agent.ui_server.router import _write_project_pidfile
        workdir = getattr(agent.config.tools, "working_dir", os.getcwd())
        pidfile_dir = os.environ.get("AGENT_PROJECT_PIDFILE_DIR")
        return _write_project_pidfile(workdir, port, pidfile_dir=pidfile_dir)
    except Exception:
        logger.debug("http ui: project pidfile write failed", exc_info=True)
        return None


def _own_ips() -> list[str]:
    """Non-loopback IP literals of this machine (LAN, docker, VPN)."""
    import ipaddress
    from agent.ui_server.tls import local_names
    out = []
    for name in local_names():
        try:
            ip = ipaddress.ip_address(name)
        except ValueError:
            continue
        if not ip.is_loopback:
            out.append(name)
    return out


def _bind_server(handler, host: str, port: int,
                 tls_cert: str = "", tls_key: str = "") -> ThreadingHTTPServer:
    """Bind requested port; walk forward a little if it's taken.

    With a cert+key the socket is wrapped for HTTPS. Browsers only expose
    ``navigator.mediaDevices`` in a secure context, so dictation from a phone
    over a LAN IP needs TLS (loopback is exempt).
    """
    from agent.ui_server.quiet_http import QuietThreadingHTTPServer
    from agent.ui_server.tls import DualProtocolServer, server_context

    ctx = server_context(tls_cert, tls_key) if (tls_cert and tls_key) else None

    last_exc: OSError | None = None
    for p in range(port, port + 20):
        try:
            if ctx is not None:
                # Same port answers plain http:// with a redirect to https://.
                httpd = DualProtocolServer((host, p), handler)
                httpd.ssl_context = ctx
            else:
                httpd = QuietThreadingHTTPServer((host, p), handler)
        except OSError as exc:
            last_exc = exc
            continue
        return httpd
    raise last_exc  # type: ignore[misc]


def _start_connect_approvers(ui, console) -> None:
    """Route connection requests to the operator: open browser tabs (SSE) and,
    when stdin is a terminal, a prompt in the agent's own console."""
    import sys

    def _to_browsers(p) -> None:
        ui.bus.publish({"type": "connect_request", **p.public()})

    ui.clients.on_request(_to_browsers)

    def _external(p, allow, remember) -> None:
        console.print((f"[green]✓ {p.ip} allowed from a shell"
                       f"{' and remembered' if remember else ' for this session'}[/green]")
                      if allow else f"[red]✗ {p.ip} denied from a shell[/red]")
        ui.bus.publish({"type": "connect_done", "id": p.id})

    ui.clients.on_external_decision(_external)
    try:
        interactive = sys.stdin is not None and sys.stdin.isatty()
    except (ValueError, OSError):
        interactive = False
    if not interactive:
        return

    def _prompt(p) -> None:
        # User-Agent comes from a browser nobody has approved yet: as console
        # markup it could restyle or rewrite the prompt the operator answers.
        from rich.markup import escape as _esc
        console.print(f"\n[bold yellow]⚠ Connection attempt[/bold yellow] from [bold]{p.ip}[/bold] "
                      f"— code [bold cyan]{p.code}[/bold cyan]"
                      + (f" via Host [bold]{_esc(p.host)}[/bold]" if p.host else "")
                      + f"\n  [dim]{_esc(p.agent or 'unknown browser')}[/dim]\n"
                      "  Allow? [bold]s[/bold] = this session · [bold]r[/bold] = remember "
                      f"{ui.clients.remember_days} days · [bold]d[/bold] = deny  (then Enter)")

    def _reader() -> None:
        # Answers apply to the oldest pending request; nothing else reads stdin
        # once the HTTP UI is up.
        while True:
            try:
                line = sys.stdin.readline()
            except (ValueError, OSError):
                return
            if not line:
                return
            ans = line.strip().lower()
            pend = ui.clients.pending()
            if not pend:
                if ans:
                    console.print("[dim]no connection request is waiting[/dim]")
                continue
            p = min(pend, key=lambda x: x.created)
            if ans in ("s", "a", "y", "yes", "r"):
                ui.clients.decide(p.id, True, remember=(ans == "r"))
                console.print(f"[green]✓ {p.ip} allowed"
                              f"{' and remembered' if ans == 'r' else ' for this session'}[/green]")
            elif ans in ("d", "n", "no"):
                ui.clients.decide(p.id, False)
                console.print(f"[red]✗ {p.ip} denied[/red]")
            else:
                _prompt(p)
                continue
            ui.bus.publish({"type": "connect_done", "id": p.id})

    ui.clients.on_request(_prompt)
    threading.Thread(target=_reader, daemon=True, name="http-ui-connect-approver").start()


def _auto_tls(cfg, host: str, extra_hosts: list[str]) -> tuple[str, str, str]:
    """Self-signed cert per [ui] http_tls_auto: "lan" (default — only when the
    UI is reachable beyond loopback), "always", or "off". Returns
    (cert, key, fingerprint), or empty strings for plain HTTP."""
    mode = str(getattr(cfg, "http_tls_auto", "lan") or "off").lower()
    loopback = host in ("127.0.0.1", "localhost", "::1")
    if mode == "off" or (mode == "lan" and loopback):
        return "", "", ""
    try:
        from agent.ui_server.tls import ensure_cert, local_names
        cert, key, fp = ensure_cert(local_names(extra_hosts))
        return str(cert), str(key), fp
    except ImportError:
        logger.warning("http ui: self-signed TLS needs the 'cryptography' package — serving plain HTTP")
    except Exception:
        logger.warning("http ui: could not create a self-signed certificate — serving plain HTTP",
                       exc_info=True)
    return "", "", ""


def _publish_usage(server, pub, cost_before: float = 0.0) -> None:
    """Post-turn usage summary — same numbers the terminal UI prints."""
    try:
        s = server.stats()
        parts: list[str] = []
        if s and s.get("calls", 0) > 0:
            parts = [f"↑{s['input_tokens']}", f"↓{s['output_tokens']}"]
            if s.get("in_tps"):
                parts.append(f"{s['in_tps']:.1f} in-tok/s")
            if s.get("out_tps"):
                parts.append(f"{s['out_tps']:.1f} out-tok/s")
            if s.get("reasoning_tokens"):
                parts.append(f"think {s['reasoning_tokens']}")
            if s.get("tool_tokens"):
                parts.append(f"tool {s['tool_tokens']}")
            try:
                cfg = _agent_config(server)
                if cfg is not None:
                    from agent.metrics.model_calls import session_cost_usd
                    delta = session_cost_usd(cfg) - cost_before
                    if delta > 0:
                        parts.append(f"Δ${delta:.3f}" if delta < 1 else f"Δ${delta:.2f}")
            except Exception:
                logger.debug("http ui: turn cost delta failed", exc_info=True)
        tiers = ""
        detail: list[dict] = []
        try:
            from agent.metrics import model_calls
            tiers = model_calls.format_line(model_calls.round_counts(),
                                            duration=model_calls.round_duration())
            detail = model_calls.round_detail()
        except Exception:
            pass
        if parts or tiers:
            pub({"type": "usage", "text": "  ".join(parts), "tiers": tiers,
                 "calls": detail})
    except Exception:
        logger.exception("http ui: usage summary failed")


# Commands below need the in-process agent (config, ideas, session mode);
# remote/protocol-only servers can't serve them.
_NEEDS_LOCAL = "not supported by this server (needs a local in-process agent)"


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


# Commands the browser cannot run: they act on the terminal itself (tabs,
# wrapping, the readline prompt) or end the process. `_handle_slash` still
# answers them with an explanation — they just have no business being offered
# as completions here.
_TERMINAL_ONLY = frozenset({
    "/a", "/q", "/sparse", "/wrap", "/round-summary", "/speech", "/exec",
    "/apply", "/quit",
})


#: Handled by _handle_slash but absent from the shared catalogue.
_EXTRA_SLASH = frozenset({"/stop", "/stats", "/clear"})

#: Safe to run while a turn is in flight: settings toggles and read-only
#: views. Anything touching history, sessions or the model is queued instead.
_LIVE_SLASH = frozenset({
    "/help", "/?", "/tokens", "/stop", "/stats", "/think",
    "/autonomy", "/auto", "/verbose", "/temp", "/temperature",
    "/maxtokens", "/max_tokens", "/maxiter", "/max_iter", "/unlimited", "/nomax",
    "/context", "/ctx", "/legend", "/modelcalls", "/mc", "/perf", "/timing",
    "/who", "/agents", "/tools", "/permissions", "/perms", "/tokwatch", "/paths",
    "/remote", "/fastweb",
})


def _known_slash() -> frozenset:
    """Every command name or alias the browser may send."""
    from agent.ui.slash import _SLASH_COMMANDS
    names = set(_EXTRA_SLASH)
    for primary, aliases, _desc, _arg in _SLASH_COMMANDS:
        names.add(primary)
        names.update(aliases)
    return frozenset(names)


async def _run_live_slash(ui: "_HttpUI", cmd: str, arg: str) -> None:
    """A mid-turn slash command; leaves ui.busy to the running turn."""
    try:
        await _handle_slash(ui, cmd, arg)
    except Exception as exc:
        ui.bus.publish({"type": "sys", "error": True, "text": f"command failed: {exc}"})


def _slash_catalog() -> list[dict]:
    """The slash commands worth completing in the browser.

    One source of truth with the terminal UI: the same table, minus what only
    makes sense at a terminal. See test_http_slash for the check that every
    entry is actually handled here.
    """
    from agent.ui.slash import (
        _GROUP_ORDER, _SLASH_COMMANDS, command_group, command_presets)

    out = []
    for primary, aliases, desc, takes_arg in _SLASH_COMMANDS:
        if primary in _TERMINAL_ONLY:
            continue
        group = command_group(primary)
        out.append({"name": primary, "aliases": list(aliases),
                    "desc": desc, "arg": bool(takes_arg),
                    "group": group,
                    "group_order": (_GROUP_ORDER.index(group)
                                    if group in _GROUP_ORDER else len(_GROUP_ORDER)),
                    "presets": command_presets(primary)})
    out.sort(key=lambda c: c["name"])
    return out


async def _run_analyze_asm(ui: "_HttpUI", cfg, arg: str, pub) -> None:
    """Assembly analysis from the browser.

    It used to be terminal-only because it is a long, chatty job: minutes of
    LLM calls with a progress line per window. The browser has the same two
    things the terminal has — a stream to write progress to and a way to say
    stop — so the only real work is throttling the stream and handing the
    interrupt flag a way in.
    """
    from agent.tools.analyze_asm import (
        ASM_USAGE, analyze_asm, get_interrupt_flag, parse_asm_args,
        set_ui_progress_cb)

    sub = (arg or "").strip().lower()
    if sub in ("on", "off"):
        # Enabling from here is session-scoped on purpose: it does not rewrite
        # the config file, so a flag flipped to try one file does not silently
        # become the project's setting.
        cfg.asm.enabled = (sub == "on")
        pub({"type": "sys", "text":
             f"assembly analysis {'enabled' if cfg.asm.enabled else 'disabled'} "
             "for this session — set asm_analysis.enabled in the config to persist"})
        return
    if sub in ("status", ""):
        state = "enabled" if cfg.asm.enabled else "disabled"
        pub({"type": "sys", "text":
             f"assembly analysis is {state}.\n{ASM_USAGE}\n"
             "  /analyze-asm on|off   toggle for this session\n"
             "  /analyze-asm stop     interrupt a running analysis"})
        return
    if sub == "stop":
        get_interrupt_flag().set()
        pub({"type": "sys", "text": "stopping after the current chunk — "
                                    "resume with --resume"})
        return

    kwargs, err = parse_asm_args(arg)
    if kwargs is None:
        pub({"type": "sys", "error": True, "text": err})
        return

    interrupt = get_interrupt_flag()
    interrupt.clear()
    pub({"type": "sys", "text": f"analysing {kwargs['path']}… "
                                "/analyze-asm stop to interrupt"})

    # The pipeline emits a line per window; forwarding every one would spend
    # the SSE stream on a progress bar nobody reads. One line a second keeps
    # the phase and the percentage current.
    last = [0.0]

    def _progress(msg: str) -> None:
        now = time.time()
        if now - last[0] < 1.0 and "complete" not in msg:
            return
        last[0] = now
        pub({"type": "sys", "text": msg})

    set_ui_progress_cb(_progress)
    try:
        result = await asyncio.to_thread(lambda: analyze_asm(**kwargs, _from_user=True))
    except Exception as exc:
        pub({"type": "sys", "error": True, "text": f"analyze-asm failed: {exc}"})
        return
    finally:
        set_ui_progress_cb(None)

    if "error" in result:
        pub({"type": "sys", "error": True, "text": result["error"]})
    else:
        pub({"type": "sys", "text": result.get("message", str(result))})


async def _handle_slash(ui: _HttpUI, cmd: str, arg: str) -> None:
    server = ui.server

    def pub(ev: dict) -> None:
        # Slash handlers reuse terminal-oriented helpers whose messages may
        # carry Rich style tags — strip them for the browser.
        if ev.get("type") == "sys" and isinstance(ev.get("text"), str):
            ev = {**ev, "text": _strip_rich(ev["text"])}
        ui.bus.publish(ev)

    def _apply(setter) -> None:
        ok, msg = setter(arg)
        pub({"type": "sys", "error": not ok, "text": msg})

    if cmd in ("/help", "/?"):
        pub({"type": "sys", "text":
             "conversation:\n"
             "  /tokens context usage      /compact summarise old   /reset drop history\n"
             "  /clear  clear screen       /stop stop after iter    /continue resume capped turn\n"
             "  /export [file] save chat as markdown   /export requirements [file] PRD draft from Q/A summaries\n"
             "sessions:\n"
             "  /save [name]  save/name session      /load <id> switch session\n"
             "  /sessions [N|all] list saved         /incognito | /private toggle mode\n"
             "  /vault [lock]     encrypted-at-rest mode (enter it from the terminal)\n"
             "models & tuning:\n"
             "  /model switch model        /models roles; enable|disable <entry>; reload\n"
             "  /mode model-mode tiers     /effort quick|smart|deep\n"
             "  /think reasoning level     /autonomy autonomy level\n"
             "  /temp temperature          /max_tokens output token cap\n"
             "  /maxiter tool iterations   /unlimited on|off unlimited iterations\n"
             "insight:\n"
             "  /stats session LLM stats   /context context breakdown\n"
             "  /modelcalls calls by tier  /output think/tool/reply split\n"
             "  /perf LLM vs tool time     /who agents on this worktree\n"
             "  /goal show/set goal        /bg list|kill background jobs\n"
             "  /loop [30s|5m] [xN] <prompt> repeat prompt in-session; /loop stop\n"
             "workspace:\n"
             "  /tools list tools          /skills list|show|rm skills\n"
             "  /commands project cmds     /mcp MCP server status\n"
             "  /memory tiers + indexes    /memory index|notes\n"
             "  /remote status|revoke|check  SSH lab hosts\n"
             "  /undo [file] restore snapshot   /checkpoint list|new|rollback\n"
             "  /plan …  /plans            /schedule jobs   /notify channels\n"
             "  /watch event triggers      /bg background jobs\n"
             "  /idea /ideas               /recoveries      /resummarize [--force]\n"
             "  /security scan|report|…    /credpool list|status|…\n"
             "  /analyze-asm <file> assembly analysis; on|off|stop\n"
             "terminal-only: /a /q /sparse /wrap /round-summary /speech /exec /apply /quit\n"
             "Anything else is sent to the agent."})
    elif cmd == "/tokens":
        info = server.get_llm_info()
        pub({"type": "sys",
             "text": f"tokens: {server.token_estimate():,} / {info['ctx_window']:,}"})
    elif cmd == "/compact":
        pub({"type": "sys", "text": "compacting…"})
        await server.compact_messages()
        pub({"type": "sys", "text": f"done — {server.token_estimate():,} tokens"})
        pub({"type": "tokens", "used": server.token_estimate(),
             "ctx": server.get_llm_info()["ctx_window"]})
    elif cmd == "/reset":
        server.reset_messages()
        pub({"type": "sys", "text": "history cleared"})
    elif cmd == "/stop":
        server.stop_after_iteration()
        pub({"type": "sys", "text": "stopping after current iteration…"})
    elif cmd == "/fastweb":
        _apply(server.set_fast_web)
    elif cmd == "/think":
        _apply(server.set_think_level)
    elif cmd in ("/autonomy", "/auto", "/verbose"):
        _apply(server.set_autonomy)
    elif cmd in ("/temp", "/temperature"):
        _apply(server.set_temperature)
    elif cmd in ("/maxtokens", "/max_tokens"):
        _apply(server.set_max_tokens)
    elif cmd in ("/maxiter", "/max_iter"):
        _apply(server.set_max_iter)
    elif cmd == "/model":
        _apply(server.set_model)
    elif cmd in ("/unlimited", "/nomax"):
        enabled = arg.strip().lower() not in ("off", "no", "false", "0")
        server.set_unlimited_mode(enabled)
        pub({"type": "sys", "text": f"unlimited iterations: {'on' if enabled else 'off'}"})
    elif cmd == "/goal":
        if arg:
            server.set_goal(None if arg.strip().lower() in ("off", "none", "clear") else arg)
        goal = server.get_goal()
        pub({"type": "sys", "text": f"goal: {goal}" if goal else "no goal set"})
    elif cmd in ("/bg", "/background"):
        from agent.ui.slash import _apply_bg
        ok, msg = _apply_bg(arg)
        pub({"type": "sys", "error": not ok, "text": msg})
    elif cmd == "/loop":
        from agent.core.prompt_loop import parse_loop_args
        action, params = parse_loop_args(arg)
        if action == "status":
            pub({"type": "sys", "text": ui.prompt_loop.status_line()})
        elif action == "stop":
            was = ui.prompt_loop.active
            ui.prompt_loop.stop()
            if ui.loop_requeue_task is not None:
                ui.loop_requeue_task.cancel()
                ui.loop_requeue_task = None
            pub({"type": "sys",
                 "text": f"loop stopped after {ui.prompt_loop.done} iteration(s)."
                         if was else "no loop running."})
        elif action == "error":
            pub({"type": "sys", "error": True, "text": params["msg"]})
        else:
            if ui.loop_requeue_task is not None:
                ui.loop_requeue_task.cancel()
                ui.loop_requeue_task = None
            ui.prompt_loop.start(params["prompt"], params["interval"], params["limit"])
            iv = f"every {int(params['interval'])}s" if params["interval"] else "back-to-back"
            lim = f", max {params['limit']}" if params["limit"] else ""
            pub({"type": "sys",
                 "text": f"loop started ({iv}{lim}): {params['prompt'][:120]}\n"
                         f"stop with /loop stop"})
            ui.prompt_queue.put_nowait({"loop": True, "text": params["prompt"]})
    elif cmd == "/stats":
        s = server.stats()
        text = "\n".join(f"{k}: {v}" for k, v in s.items()) or "no stats yet"
        pub({"type": "sys", "text": text})
    elif cmd in ("/context", "/ctx", "/legend"):
        rows = server.context_breakdown()
        text = "\n".join(
            "  ".join(f"{k}={v}" for k, v in r.items()) for r in rows
        ) or "no context data"
        pub({"type": "sys", "text": text})
    elif cmd in ("/modelcalls", "/mc"):
        from agent.metrics.model_calls import run_modelcalls_command
        pub({"type": "sys", "text": run_modelcalls_command(arg)})
    elif cmd == "/models":
        parts = arg.split()
        if parts and parts[0] == "reload":
            reloader = getattr(server, "reload_model_entries", None)
            if reloader is None:
                pub({"type": "sys", "error": True,
                     "text": "model reload not supported by this server"})
            else:
                include_project = len(parts) > 1 and parts[1] in ("project", "--project", "all")
                ok, msg = reloader(include_project)
                pub({"type": "sys", "error": not ok, "text": msg})
            return
        if len(parts) == 2 and parts[0] in ("enable", "disable"):
            setter = getattr(server, "set_model_entry_enabled", None)
            if setter is None:
                pub({"type": "sys", "error": True,
                     "text": "entry toggling not supported by this server"})
            else:
                ok, msg = setter(parts[1], parts[0] == "enable")
                pub({"type": "sys", "error": not ok, "text": msg})
            return
        cfgs = server.get_model_configs()
        lines = []
        for role, c in cfgs.items():
            avail = c.get("available")
            mark = "?" if avail is None else ("✓" if avail else "✗")
            lines.append(f"{role}: {mark} {c.get('model')}  {c.get('base_url', '')}"
                         f"  ctx={c.get('ctx_window', '-')}")
        lines.append("(/models enable|disable <entry> — toggle; add -save (e.g. disable-save) to persist; models panel in Details drawer)")
        lines.append("(/models reload — re-read [models] from config; 'reload project' also reads repo config layers)")
        pub({"type": "sys", "text": "\n".join(lines)})
    elif cmd == "/mode":
        setter = getattr(server, "set_model_mode", None)
        if setter is None:
            pub({"type": "sys", "error": True,
                 "text": "model-mode not supported by this server"})
        else:
            ok, msg = setter(arg)
            pub({"type": "sys", "error": not ok, "text": msg})
            if ok and arg.strip() and not msg.startswith("unknown"):
                ui.publish_mode_pick(chosen=True)
    elif cmd in ("/output", "/out"):
        scope = arg.strip().lower() or "session"
        if scope not in ("session", "last"):
            pub({"type": "sys", "error": True, "text": "usage: /output [session|last]"})
        else:
            breakdown = server.output_breakdown(scope=scope)
            total = sum(s["tokens"] for s in breakdown)
            lines = ["output breakdown — "
                     + ("cumulative session" if scope == "session" else "last turn")]
            for seg in breakdown:
                pct = (seg["tokens"] / total * 100) if total else 0
                lines.append(f"  {seg['label']:<10} {seg['tokens']:>7,}  ({pct:5.1f}%)")
            lines.append(f"  {'total':<10} {total:>7,}")
            pub({"type": "sys", "text": "\n".join(lines)})
    elif cmd in ("/perf", "/timing"):
        from agent.metrics.turn_metrics import run_perf_command, run_perf_all_command
        if arg.strip().lower() == "all":
            pub({"type": "sys", "text": run_perf_all_command()})
        else:
            agent_ = getattr(server, "_agent", None)
            side_log = getattr(agent_, "_side_log", None) if agent_ is not None else None
            pub({"type": "sys",
                 "text": run_perf_command(
                     getattr(side_log, "session_dir", None),
                     getattr(agent_, "_model_entry_name", None))})
    elif cmd in ("/who", "/agents"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent import coord
            pub({"type": "sys", "text": coord.summary(cfg.tools.working_dir)})
    elif cmd == "/tools":
        from agent.tools import get_schemas
        names = [s["function"]["name"] for s in get_schemas()]
        pub({"type": "sys", "text": "tools: " + "  ".join(names)})
    elif cmd == "/heal":
        # "why" shows the evidence without spending a turn on it.
        if arg.strip().lower() in ("why", "show", "status"):
            info = ui.heal_info()
            pub({"type": "sys", "text": info.get("summary", "") + "\n\n"
                 + (info.get("evidence") or "")})
        else:
            res = ui.heal_action({"focus": arg})
            pub({"type": "sys", "error": not res.get("ok"),
                 "text": res.get("summary") or res.get("msg") or ""})
    elif cmd == "/skills":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.skills import run_skills_command
            pub({"type": "sys", "text": run_skills_command(cfg, arg)})
    elif cmd in ("/commands", "/cmds"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.project_commands import list_commands_text
            pub({"type": "sys", "text": list_commands_text(cfg)})
    elif cmd in ("/checkpoint", "/cp"):
        from agent.core.checkpoint import run_checkpoint_command
        pub({"type": "sys", "text": run_checkpoint_command(arg)})
    elif cmd == "/undo":
        from agent.tools.files import undo_file, undo_candidates
        target = arg.strip()
        if not target:
            candidates = undo_candidates()
            pub({"type": "sys", "error": not candidates,
                 "text": ("undo candidates: " + ", ".join(candidates))
                         if candidates else "nothing to undo"})
        else:
            r = undo_file(target)
            pub({"type": "sys", "error": "error" in r,
                 "text": r.get("error") or f"restored {target}"})
    elif cmd in ("/schedule", "/sched"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.core.scheduler import run_schedule_command
            pub({"type": "sys", "text": run_schedule_command(cfg, arg)})
    elif cmd == "/watch":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.core.scheduler import run_watch_command
            pub({"type": "sys", "text": run_watch_command(cfg, arg)})
    elif cmd in ("/memory", "/mem"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.memory.overview import run_memory_command
            sid = ui.session.id if ui.session else ""
            pub({"type": "sys", "text": await asyncio.to_thread(
                run_memory_command, cfg, arg, sid, ui.session_mode())})
            # The text answer lands in the transcript for the record; the
            # browser also opens the browser view, which is what was wanted.
            pub({"type": "openview", "view": "memory"})
    elif cmd == "/mcp":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.mcp import run_mcp_command
            pub({"type": "sys", "text": await asyncio.to_thread(run_mcp_command, cfg, arg)})
    elif cmd == "/remote":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.tools.remote import run_remote_command
            pub({"type": "sys", "text": await asyncio.to_thread(run_remote_command, cfg, arg)})
    elif cmd == "/sandbox":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.security.sandbox_status import run_sandbox_command
            pub({"type": "sys", "text": await asyncio.to_thread(run_sandbox_command, cfg, arg)})
    elif cmd in ("/credpool", "/creds"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.security.credpool import run_credpool_command
            pub({"type": "sys",
                 "text": await asyncio.to_thread(run_credpool_command, cfg, arg)})

    elif cmd in ("/permissions", "/perms"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.security.permissions import run_permissions_command
            pub({"type": "sys",
                 "text": await asyncio.to_thread(run_permissions_command, cfg, arg)})
    elif cmd == "/classify":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.classify import run_classify_command
            pub({"type": "sys",
                 "text": await asyncio.to_thread(run_classify_command, cfg, arg)})
    elif cmd == "/tokwatch":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.core.token_watch_calib import run_tokwatch_command
            pub({"type": "sys",
                 "text": await asyncio.to_thread(
                     run_tokwatch_command, cfg, arg,
                     ui.session.id if ui.session is not None else "")})
    elif cmd == "/hooks":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.security.hook_trust import run_hooks_command
            pub({"type": "sys",
                 "text": await asyncio.to_thread(run_hooks_command, cfg, arg)})
    elif cmd == "/notify":
        _apply(server.set_notify)
    elif cmd == "/effort":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.core.model_tier import run_effort_command
            pub({"type": "sys", "text": run_effort_command(cfg, arg)})
    elif cmd == "/use":
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.core import simple_select
            text = await asyncio.to_thread(simple_select.run_use_command, cfg, arg)
            pub({"type": "sys", "text": text})
            # `/use local|cloud` (or an alias) is a work-mode pick; `auto` is not.
            toks = arg.lower().replace("=", " ").split()
            picked = any(simple_select._ALIASES.get(t, t) in ("local", "cloud") for t in toks)
            ui.publish_mode_pick(chosen=True if picked and not text.startswith("unknown") else None)
    elif cmd == "/plan":
        _apply(server.set_plan)
    elif cmd == "/plans":
        from agent.planning import list_plans
        plans = list_plans()
        if not plans:
            pub({"type": "sys", "text": "no plans"})
        else:
            lines = []
            for p in plans:
                done, total = p.progress()
                lines.append(f"{p.id} ({p.status}, {done}/{total}) {p.goal[:80]}")
            pub({"type": "sys", "text": "\n".join(lines)})
    elif cmd in ("/abort-plan", "/pause-plan", "/stash-plan"):
        ok, msg = server.set_plan(cmd.split("-")[0].lstrip("/"))
        pub({"type": "sys", "error": not ok, "text": msg})
    elif cmd == "/save":
        if ui.session is None:
            pub({"type": "sys", "error": True, "text": "no active session"})
        else:
            if arg.strip():
                from agent.memory.session import _sanitize_short_name
                ui.session.name = arg.strip()
                ui.session.short_name = _sanitize_short_name(arg.strip())
            ui._sync_grants()
            server.save_session(ui.session)
            label = ui.session.short_name or ui.session.id
            pub({"type": "sys", "text": f"saved session '{label}'"})
    elif cmd == "/sessions":
        from agent.memory.session import list_sessions
        a = arg.strip().lower()
        cap = None if a in ("all", "*") else (int(a) if a.isdigit() else 20)
        sessions = [s for s in list_sessions(oldest_first=True)
                    if s.get("message_count", 0) > 0]
        lines = []
        if cap is not None and len(sessions) > cap:
            lines.append(f"… {len(sessions) - cap} older hidden — /sessions all to show")
            sessions = sessions[-cap:]
        for s in sessions:
            label = s.get("short_name") or s["id"]
            name = f"  {s['name']}" if s.get("name") else ""
            lines.append(f"{label}{name}  {s['message_count']} msgs")
        pub({"type": "sys", "text": "\n".join(lines) or "no sessions found"})
    elif cmd in ("/load", "/resume", "/session"):
        if not arg.strip():
            pub({"type": "sys", "error": True,
                 "text": "usage: /load <session-id-or-short-name> "
                         "(or use the Sessions drawer, ☰ top-left)"})
        else:
            new_id = ui.switch_session(arg.strip())
            ui.bus.publish({"type": "switched", "session": new_id})
    elif cmd in ("/continue", "/c"):
        ui.prompt_queue.put_nowait("continue")
        pub({"type": "sys", "text": "continuing…"})
    elif cmd == "/export" and arg.split(None, 1)[:1] == ["requirements"]:
        # Requirements draft from the QA log: user intents (Q summaries) with
        # agent outcomes (A summaries) — PRD prep from a working session.
        if ui.session is None:
            pub({"type": "sys", "error": True, "text": "no active session"})
        else:
            from agent.memory.qa_log import read_history_sync
            rows = read_history_sync(ui.session.id)
            label = ui.session.short_name or ui.session.id
            lines = [f"# Requirements — {ui.session.name or label}", ""]
            n = missing = 0
            def _one_line(s: str, cap: int = 200) -> str:
                s = (s or "").strip()
                return s.splitlines()[0][:cap] if s else ""

            for tid, q, a in rows:
                req = _one_line(q.get("summary_q"))
                if not req:
                    req = " ".join((q.get("content") or "").split())[:200]
                    if q.get("content"):
                        missing += 1
                if not req:
                    continue
                n += 1
                lines.append(f"- **R{tid}** {req}")
                outcome = _one_line(a.get("summary_a"))
                if outcome:
                    lines.append(f"  - outcome: {outcome}")
            rest = arg.split(None, 1)[1].strip() if len(arg.split(None, 1)) > 1 else ""
            target = rest or f"{label}-requirements.md"
            Path(target).write_text("\n".join(lines) + "\n", encoding="utf-8")
            note = f" ({missing} unsummarized — /resummarize improves them)" if missing else ""
            pub({"type": "sys", "text": f"exported {n} requirements to {target}{note}"})
    elif cmd == "/export":
        import json as _json
        lines = []
        for m in server.get_messages():
            role = m.get("role", "?")
            if role == "system":
                continue
            content = m.get("content") or ""
            if isinstance(content, list):
                content = _json.dumps(content)
            if role == "user":
                lines.append(f"**You:** {content}\n")
            elif role == "assistant":
                tool_calls = m.get("tool_calls", [])
                if tool_calls:
                    names = ", ".join(tc["function"]["name"] for tc in tool_calls
                                      if isinstance(tc, dict))
                    lines.append(f"**Agent** *(tools: {names})*: {content}\n")
                else:
                    lines.append(f"**Agent:** {content}\n")
        label = ((ui.session.short_name or ui.session.id)
                 if ui.session else "session")
        target = arg.strip() or f"{label}.md"
        Path(target).write_text("\n---\n".join(lines), encoding="utf-8")
        pub({"type": "sys", "text": f"exported to {target} ({len(lines)} turns)"})
    elif cmd in ("/incognito", "/private"):
        agent_ = getattr(server, "_agent", None)
        if agent_ is None or ui.session is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            new_mode = "private" if cmd == "/private" else "incognito"
            cur = getattr(ui.session, "mode", "standard")
            target = "standard" if cur == new_mode else new_mode
            ui.session.mode = target
            agent_.set_session_mode(target)
            desc = {
                "standard": "session mode: standard (persistence on)",
                "incognito": "incognito: this session and its notes will NOT be saved",
                "private": "private: no persistence + non-local LLM endpoints refused",
            }[target]
            pub({"type": "sys", "text": desc})
            pub({"type": "mode", "mode": target})
    elif cmd == "/vault":
        # No passphrase prompt over HTTP: it would travel the browser channel
        # and land in the transcript. Vault mode is entered where the terminal
        # is, and once entered it applies to this UI too.
        from agent.security import vault as _vault
        if arg.strip() == "lock":
            _vault.lock()
            pub({"type": "sys", "text": "vault locked — sealed data unreadable "
                                        "until unlocked from the terminal"})
            pub({"type": "mode", "mode": "vault", "locked": True})
        else:
            pub({"type": "sys", "text": _vault.describe() + "\n"
                 "Start the agent with --vault (or use /vault in the terminal UI) "
                 "to enter vault mode; the passphrase is never entered in the browser."})
    elif cmd == "/idea":
        agent_ = getattr(server, "_agent", None)
        if agent_ is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.ui.slash_ideas import _apply_idea
            ok, msg = _apply_idea(agent_, arg)
            pub({"type": "sys", "error": not ok, "text": msg})
    elif cmd == "/ideas":
        agent_ = getattr(server, "_agent", None)
        if agent_ is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.ui.slash_ideas import _apply_ideas
            ok, msg = _apply_ideas(agent_, arg)
            pub({"type": "sys", "error": not ok, "text": msg})
    elif cmd == "/recoveries":
        from agent.planning import recovery
        recs = recovery.scan_pending()
        pub({"type": "sys",
             "text": "\n".join(f"{r.session_id}  {r.exception}" for r in recs)
                     or "no pending crash recoveries"})
    elif cmd == "/resummarize":
        cfg = _agent_config(server)
        if cfg is None or ui.session is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.summarizer import resummarize_session
            force = "--force" in (arg or "")
            pub({"type": "sys",
                 "text": f"re-summarizing {'all' if force else 'stale'} entries…"})
            updated, skipped = await resummarize_session(cfg, ui.session.id, force=force)
            pub({"type": "sys",
                 "text": f"re-summarized {updated} entr"
                         f"{'y' if updated == 1 else 'ies'}, {skipped} skipped"})
    elif cmd in ("/security", "/sec", "/audit"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            from agent.security.secaudit import run_security_command, _security_start_banner
            parts_ = arg.strip().split()
            sub = parts_[0].lower() if parts_ else ""
            if sub == "review":
                pub({"type": "sys", "text": _security_start_banner(cfg, parts_)})
                from agent.security.review import run_review_command
                rest = arg.strip()[len("review"):].strip()
                prog = lambda m: pub({"type": "sys", "text": m})  # noqa: E731
                out = await asyncio.to_thread(run_review_command, cfg, rest, prog)
            elif sub in ("triage", "verify", "full"):
                pub({"type": "sys", "text": _security_start_banner(cfg, parts_)})
                out = await asyncio.to_thread(run_security_command, cfg, arg)
            else:
                out = await asyncio.to_thread(run_security_command, cfg, arg)
            pub({"type": "sys", "text": out})
    elif cmd == "/paths":
        pub({"type": "sys",
             "text": "paths are managed in the Access panel (☰ left drawer)"})
    elif cmd in ("/analyze-asm", "/asm"):
        cfg = _agent_config(server)
        if cfg is None:
            pub({"type": "sys", "error": True, "text": _NEEDS_LOCAL})
        else:
            await _run_analyze_asm(ui, cfg, arg, pub)
    elif cmd in ("/a", "/q", "/sparse", "/wrap", "/round-summary", "/summary",
                 "/speech", "/exec", "/apply",
                 "/quit", "/exit", "/q!"):
        pub({"type": "sys", "error": True,
             "text": f"{cmd} is terminal-only — use the terminal UI for it"})
    else:
        pub({"type": "sys", "error": True,
             "text": f"unknown command {cmd} — /help for the list"})


async def http_loop(agent: "Agent", session=None, server: "UIServerProtocol | None" = None):
    from rich.console import Console
    from agent.ui_server import build_ui_server

    if server is None:
        server = build_ui_server(agent)
    console = Console()

    if session is not None:
        server.set_session_id(session.id)
    _start_notify = getattr(server, "start_notify", None)
    if _start_notify is not None:
        _start_notify()

    loop = asyncio.get_running_loop()
    ui = _HttpUI(server, session, loop)
    ui._offer_model_restore()
    _configure_tool_summary(server)
    # Route voice / remote-delegated prompts through the same queue as typed
    # ones (starts a turn when idle, injects mid-turn) — parity with the TUIs.
    _set_ext = getattr(server, "set_external_prompt_handler", None)
    if _set_ext is not None:
        _set_ext(ui.submit)

    # Push grant changes (e.g. the agent requesting access to a new path)
    # to every connected browser so the Access panel refreshes live.
    def _grants_notify() -> None:
        try:
            from agent.security import path_grants
            ui.bus.publish({"type": "grants_changed",
                            "pending": path_grants.has_pending()})
        except Exception:
            logger.debug("http ui: grants notify failed", exc_info=True)
    try:
        from agent.security import path_grants as _pg
        _pg.register_notify(_grants_notify)
    except Exception:
        _pg = None

    # Operator warnings raised deep in the stack (no sandbox, unreadable
    # project doc) would otherwise land on a terminal the browser user is not
    # watching. Mirror them into the chat instead.
    from agent import ui_notice

    def _notice(text: str, is_error: bool) -> None:
        ui.bus.publish({"type": "sys", "error": is_error, "text": text},
                       hold=True)

    ui_notice.register(_notice)

    cfg = agent.config.ui
    host = getattr(cfg, "http_host", "127.0.0.1")
    port = int(getattr(cfg, "http_port", 8180))
    # Publish the configured extra allow-list hosts so validate_origin_host
    # (which has no config access) accepts them, and router-spawned project
    # processes inherit it via the environment.
    _extra_hosts = [str(h) for h in (getattr(cfg, "allowed_hosts", None) or [])]
    # Bound to every interface: this machine's own IP literals are names a
    # browser legitimately types for it, so accept them without --allow-host.
    # Safe against DNS rebinding — that arrives under the attacker's hostname,
    # never under one of our IP literals — and the token is still required.
    _lan_ips = _own_ips() if host in ("0.0.0.0", "") else []
    _extra_hosts += [ip for ip in _lan_ips if ip not in _extra_hosts]
    if _extra_hosts:
        os.environ["AGENT_ALLOWED_HOSTS"] = ",".join(_extra_hosts)
    tls_cert = str(getattr(cfg, "http_tls_cert", "") or "")
    tls_key = str(getattr(cfg, "http_tls_key", "") or "")
    tls_fp = ""
    if not (tls_cert and tls_key):
        tls_cert, tls_key, tls_fp = _auto_tls(cfg, host, _extra_hosts)
    ui.tls = bool(tls_cert and tls_key)
    ui.any_host = bool(getattr(cfg, "http_allow_any_host", False))
    if getattr(cfg, "connect_approval", True):
        from agent.ui_server.client_auth import ClientRegistry
        ui.clients = ClientRegistry(remember_days=int(getattr(cfg, "connect_remember_days", 30)))
        _start_connect_approvers(ui, console)
    httpd = _bind_server(_make_handler(ui), host, port, tls_cert, tls_key)
    httpd.any_host = ui.any_host   # http→https redirect (DualProtocolServer)
    actual_port = httpd.server_address[1]
    ui.port = actual_port
    try:
        from agent.memory.session import list_sessions
        ui.last_session_id = (list_sessions(limit=1) or [{}])[0].get("id", "")
    except Exception:
        logger.debug("http ui: last session lookup failed", exc_info=True)
    from agent.ui import live_sessions
    _live_stop = threading.Event()

    def _live_heartbeat() -> None:
        while not _live_stop.wait(live_sessions.HEARTBEAT_S):
            ui.beacon()

    ui.beacon()
    threading.Thread(target=_live_heartbeat, daemon=True, name="http-ui-live").start()

    # Write a project pidfile so the router can discover this project process.
    _pidfile = _write_project_pidfile_if_enabled(agent, actual_port)
    threading.Thread(target=httpd.serve_forever, daemon=True, name="http-ui").start()

    shown_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    scheme = "https" if (tls_cert and tls_key) else "http"
    console.print(
        f"\n[bold green]HTTP UI running.[/bold green] "
        f"Open your browser at: "
        f"[bold]{scheme}://{shown_host}:{actual_port}/?token={ui.auth.token}[/bold]"
    )
    for _ip in _lan_ips:
        console.print(f"  [dim]LAN:[/dim] {scheme}://{_ip}:{actual_port}/?token={ui.auth.token}")
    console.print(
        "[dim]The token is the only credential for this UI (loopback included) "
        "and it changes on every start.[/dim]"
    )
    if tls_fp:
        console.print(f"[dim]Self-signed certificate — the browser warns once; accept it if the "
                      f"fingerprint matches:[/dim]\n[dim]SHA-256 {tls_fp}[/dim]")
    if host in ("0.0.0.0", ""):
        console.print(f"[yellow]Listening on all interfaces — reachable on your LAN.[/yellow]")
        if scheme == "http":
            console.print("[yellow]Plain HTTP: the token and your prompts cross the LAN unencrypted "
                          "([ui] http_tls_auto = \"lan\" needs the 'cryptography' package).[/yellow]")
    if ui.any_host:
        console.print("[yellow]Any Host/Origin accepted (--allow-any-host) — the token or an "
                      "approved browser is still required; check the Host on each approval.[/yellow]")
    console.print("[dim]Ctrl+C here to quit.[/dim]\n")

    pub = ui.bus.publish
    try:
        while True:
            item = await ui.prompt_queue.get()
            is_loop_turn = False
            if isinstance(item, dict) and item.get("loop"):
                # /loop iteration. Skip stale ones (loop stopped meanwhile).
                if not ui.prompt_loop.active:
                    continue
                is_loop_turn = True
                text = str(item.get("text") or "")
                item = text
            if isinstance(item, dict):
                # Cross-session prompt from the history preview: switch first,
                # then run the text as a normal turn in that session.
                sid = str(item.get("sid") or "")
                text = str(item.get("text") or "")
                if ui.session is None or sid != ui.session.id:
                    try:
                        new_id = ui.switch_session(sid)
                        pub({"type": "switched", "session": new_id})
                    except Exception as exc:
                        pub({"type": "sys", "error": True,
                             "text": f"queued prompt dropped — switch to "
                                     f"'{sid}' failed: {exc}"})
                        continue
            else:
                text = item
            if text.startswith("/"):
                parts = text.split(None, 1)
                # Long-running commands (compact, plan/QA runners) previously
                # gave no busy indication and no way to interrupt from the UI.
                ui.busy = True
                pub({"type": "state", "state": "busy"})
                try:
                    await _handle_slash(ui, parts[0].lower(), parts[1] if len(parts) > 1 else "")
                except Exception as exc:
                    pub({"type": "sys", "error": True, "text": f"command failed: {exc}"})
                finally:
                    ui.busy = False
                    pub({"type": "state", "state": "idle"})
                continue

            ui.busy = True
            pub({"type": "user", "text": text})
            pub({"type": "state", "state": "busy"})

            def _on_user_message() -> None:
                if ui.session is not None:
                    try:
                        server.save_session(ui.session)
                    except Exception:
                        logger.exception("http ui: mid-turn save_session failed")

            def _on_signal(sig) -> None:
                kind = getattr(sig, "kind", "")
                payload = str(getattr(sig, "payload", ""))[:500]
                # Always emit `signal` (transcript row; keeps stale tabs with
                # pre-askbox JS working), plus `ask` for question-kind signals
                # so current tabs pin an answer box above the input.
                pub({"type": "signal", "kind": kind, "payload": payload})
                if kind in ("ask_user", "blocked", "request_feedback",
                            "request_review"):
                    # The turn ends after this signal; the next submitted text
                    # is the user's answer (see _HttpUI.submit).
                    ui.pending_ask = payload
                    pub({"type": "ask", "kind": kind, "text": payload})

            from agent.security import permissions as _permissions

            async def _on_permission_ask(question: str, options: list) -> str:
                """Permission prompt over SSE. No answer = deny (fail closed)."""
                fut: asyncio.Future = loop.create_future()
                ui.permission_fut = fut
                ui.permission_options = list(options)
                timeout = _permissions.ask_timeout(_agent_config(ui.server))
                pub({"type": "permission", "question": question,
                     "options": list(options), "timeout": timeout})
                try:
                    choice = await asyncio.wait_for(fut, timeout=timeout)
                except asyncio.TimeoutError:
                    choice = ""
                finally:
                    ui.permission_fut = None
                    ui.permission_options = []
                pub({"type": "permission_done", "choice": choice})
                return choice

            try:
                _permissions.set_asker(_on_permission_ask)
            except Exception:
                logger.debug("http ui: permission asker not registered", exc_info=True)

            async def _on_loop_detected(summary: str, count: int) -> bool:
                # Interactive over SSE: the browser shows continue / soft stop /
                # hard kill buttons; no answer within the window = safe stop.
                # The turn engine awaits this, so no LLM calls burn meanwhile.
                fut: asyncio.Future = loop.create_future()
                ui.loop_guard_fut = fut
                pub({"type": "loopguard", "summary": summary, "count": count,
                     "timeout": _LOOP_GUARD_TIMEOUT})
                try:
                    choice = await asyncio.wait_for(fut, timeout=_LOOP_GUARD_TIMEOUT)
                except asyncio.TimeoutError:
                    choice = "stop"
                finally:
                    ui.loop_guard_fut = None
                pub({"type": "loopguard_done", "choice": choice})
                if choice == "continue":
                    return True
                if choice == "kill":
                    # Hard-cancel the running chat task; the main loop's
                    # CancelledError handler reports the abort.
                    ui.request_stop("hard")
                return False

            # Snapshot cost before the turn so the post-turn usage line can
            # show this turn's delta, not just the cumulative session total.
            cost_before = ui._cost_usd()

            # Run the turn as a task so /api/stop mode=hard can cancel it
            # outright (e.g. when the model deadloops).
            # Token confidence rows (off unless [token_stats] enabled) ride a
            # ContextVar the chat task inherits — see core/token_stats.py.
            from agent.core import token_stats as _token_stats
            _ts_token = _token_stats.sink.set(
                lambda rec: pub({"type": "tokstats", **rec}))
            chat_task = asyncio.ensure_future(server.chat(
                text,
                session_id=ui.session.id if ui.session else "",
                on_token=lambda tok: pub({"type": "token", "text": tok}),
                on_tool_call=lambda name, args: pub(
                    {"type": "tool_call", "name": name,
                     "args": _args_preview(args), "args_full": _args_full(args),
                     "summary": _tool_summary.summary(name, args)}),
                on_tool_result=lambda name, ok: pub(
                    {"type": "tool_result", "name": name, "ok": ok}),
                on_tool_record=lambda rec: pub(
                    {"type": "tool_io", "name": rec.get("tool", ""),
                     "id": rec.get("tool_call_id", ""),
                     "ok": bool(rec.get("ok")),
                     "ms": rec.get("duration_ms", 0),
                     "text": _result_preview(rec.get("result")),
                     "to_model": (_result_preview(rec.get("delivered"), 1500)
                                  if rec.get("delivered") and not rec.get("ok") else ""),
                     "classify": _classify_verdict(rec.get("tool_call_id"))}),
                on_phase=lambda label, detail="": pub(
                    {"type": "phase", "label": label, "detail": detail}),
                # Verify failures and the other notes the turn writes into
                # history: shown live so a reloaded session reads the same as
                # the one being watched, and labelled with where they came
                # from so they are not mistaken for something the user typed.
                on_injected_message=lambda kind, text: pub(
                    {"type": "injected", "kind": kind, "text": text}),
                on_reasoning=lambda tok: pub({"type": "reasoning", "text": tok}),
                on_progress=lambda done, limit: pub(
                    {"type": "progress", "done": done, "limit": limit}),
                on_user_message=_on_user_message,
                on_loop_detected=_on_loop_detected,
                on_signal=lambda sig, clean: _on_signal(sig),
                # Fired once at round end with the round's changeset — the
                # browser renders it directly instead of re-deriving the
                # changed-file list from tool-call arguments client-side.
                on_changeset=lambda cs: pub(ui.changeset_event(cs)),
                source="http",
            ))
            _token_stats.sink.reset(_ts_token)   # the task already holds its own copy
            ui.chat_task = chat_task
            try:
                response = await chat_task
                pub({"type": "response", "text": response})
                _publish_usage(server, pub, cost_before)
                # Sent as the turn was ending: run it now. After a stop or an
                # error it waits for the next prompt (Agent.chat delivers it).
                late = getattr(server, "take_injected", list)()
                if late:
                    ui.prompt_queue.put_nowait("\n\n".join(late))
                if is_loop_turn:
                    if ui.prompt_loop.record_iteration():
                        delay = ui.prompt_loop.interval

                        async def _requeue(d=delay) -> None:
                            if d:
                                await asyncio.sleep(d)
                            if ui.prompt_loop.active:
                                ui.prompt_queue.put_nowait(
                                    {"loop": True, "text": ui.prompt_loop.prompt})

                        ui.loop_requeue_task = asyncio.ensure_future(_requeue())
                        nxt = (f"next in {int(delay)}s" if delay else "next immediately")
                        pub({"type": "sys",
                             "text": f"↻ loop iteration {ui.prompt_loop.done} done — {nxt}"
                                     + (f" ({ui.prompt_loop.done}/{ui.prompt_loop.limit})"
                                        if ui.prompt_loop.limit else "")})
                    elif ui.prompt_loop.limit and ui.prompt_loop.done >= ui.prompt_loop.limit:
                        pub({"type": "sys",
                             "text": f"↻ loop finished: {ui.prompt_loop.done} iteration(s)."})
            except asyncio.CancelledError:
                if not chat_task.cancelled():
                    raise  # our own coroutine was cancelled (shutdown) — propagate
                pub({"type": "sys", "error": True,
                     "text": "⛔ hard stop — turn aborted; last exchange may be incomplete"})
                if ui.prompt_loop.active:
                    ui.prompt_loop.stop()
                    pub({"type": "sys", "text": "↻ loop stopped (turn aborted)."})
            except Exception as exc:
                if ui.prompt_loop.active:
                    ui.prompt_loop.stop()
                    pub({"type": "sys", "text": "↻ loop stopped (turn failed)."})
                # "No usable model" is an expected operational state (all endpoints
                # down / rate-limited, nothing self-hosted to fall back to), not a
                # crash. Surface it plainly with the models the user could enable,
                # skip the crash report, and offer a one-click retry.
                from agent.core.turn import NoUsableModelError
                if isinstance(exc, NoUsableModelError):
                    logger.warning("http ui: no usable model — %s", exc)
                    pub({"type": "sys", "error": True, "text": f"⚠ {exc}"})
                    cands = list(getattr(exc, "candidates", []) or [])
                    if cands:
                        pub({"type": "sys",
                             "text": "these models are disabled — enable one with "
                                     "/model <name> (or the ⚙ models panel), then retry: "
                                     + ", ".join(cands)})
                    if not is_loop_turn:
                        pub({"type": "retryable", "text": text,
                             "reason": "no usable model — retry after enabling one or "
                                       "bringing a local/LAN model back up"})
                else:
                    # One-line summary + crash file, mirroring the terminal UI's
                    # _handle_exception, instead of dumping the traceback inline.
                    path = None
                    try:
                        from agent.core.crash_report import write_crash_report
                        cfg = getattr(getattr(server, "_agent", None), "config", None)
                        if cfg is None:
                            inner = getattr(server, "_inner", None)
                            cfg = getattr(getattr(inner, "_agent", None), "config", None)
                        if cfg is not None:
                            path = write_crash_report(exc, cfg, context="http ui chat turn")
                    except Exception:
                        path = None
                    if path is not None:
                        logger.error("http ui: chat turn failed: %s: %s — full report: %s",
                                     type(exc).__name__, exc, path)
                        pub({"type": "sys", "error": True,
                             "text": f"error: {type(exc).__name__}: {exc} — full report: {path}"})
                    else:
                        logger.exception("http ui: chat turn failed")
                        pub({"type": "sys", "error": True, "text": f"error: {exc}"})
                    # The failed turn's user message was rolled back in Agent.chat,
                    # so re-submitting the same text is a clean retry (useful when a
                    # remote LLM was down / rate-limited). Offer it as a one-click
                    # button unless this was a /loop iteration.
                    if not is_loop_turn:
                        pub({"type": "retryable", "text": text,
                             "reason": f"{type(exc).__name__}: {str(exc)[:120]}"})
            finally:
                ui.chat_task = None
                ui.busy = False
                pub({"type": "tokens", "used": server.token_estimate(),
                     "ctx": server.get_llm_info()["ctx_window"]})
                try:
                    s = server.stats()
                    pub({"type": "stats", "in": s.get("input_tokens", 0),
                         "out": s.get("output_tokens", 0),
                         "calls": s.get("calls", 0),
                         "cost_usd": ui._cost_usd()})
                except Exception:
                    logger.debug("http ui: stats event failed", exc_info=True)
                pub({"type": "state", "state": "idle"})
                if ui.session is not None:
                    try:
                        ui._sync_grants()
                        server.save_session(ui.session)
                    except Exception:
                        logger.exception("http ui: save_session failed")
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        ui_notice.unregister(_notice)
        if _pg is not None:
            _pg.unregister_notify(_grants_notify)
        pub({"type": "sys", "text": "server shutting down"})
        httpd.shutdown()
        httpd.server_close()
        _live_stop.set()
        live_sessions.remove()
        # Clean up the project pidfile so the router drops this project.
        try:
            if _pidfile:
                os.unlink(_pidfile)
        except OSError:
            pass
        console.print("[dim]HTTP UI stopped.[/dim]")
    return ui.session
