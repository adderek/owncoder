"""Turning stored messages into what the browser shows."""
from __future__ import annotations

import json
import logging
import re

from agent.ui import tool_summary as _tool_summary
from agent.ui.http.util import _args_full, _args_preview, _result_preview

logger = logging.getLogger(__name__)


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
