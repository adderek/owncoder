from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from agent.security import vault


# ── Module-level configuration ───────────────────────────────────────────────

_session_dir: Path | None = None
_working_dir: Path | None = None


def configure(working_dir: str, agent_dir: str = ".agent") -> None:
    """Set the session directory based on the project's working_dir and agent_dir."""
    global _session_dir, _working_dir
    _working_dir = Path(working_dir).resolve()
    _session_dir = Path(working_dir) / agent_dir


def get_working_dir() -> Path:
    """Project root the session store was configured with."""
    if _working_dir is not None:
        return _working_dir
    return Path(".").resolve()


def _get_session_dir() -> Path:
    if _session_dir is not None:
        return _session_dir
    return Path(".agent")


# ── Session dataclass ────────────────────────────────────────────────────────


from enum import Enum, auto

@dataclass
class Session:
    id: str  # Basic ISO-8601 format, e.g. "20260414T222821.610Z"
    mode: str = "standard"  # "standard" | "incognito" | "private"
    short_name: str = ""  # ASCII-only, filesystem-safe identifier
    name: str = ""  # UTF-8 display name (not too long)
    description: str = ""  # Long-form description
    summary: str = ""  # Concise summary of the session
    tags: list[str] = field(default_factory=list)  # Short ASCII tags
    classification: str = ""  # Single category label (feature/bugfix/...)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    user_outcome: str | None = None   # "good" | "bad" | "ok" — set by user
    agent_outcome: str | None = None  # "good" | "bad" | "ok" — set by agent
    hidden: bool = False  # hidden from session lists (still on disk, still loadable)
    pinned: bool = False  # listed above unpinned sessions, whatever the sort
    # User bookkeeping, never sent to the model: "" (open) | one of
    # SESSION_STATUSES. status_reason qualifies "broken" (model/harness/other).
    status: str = ""
    status_reason: str = ""
    # Every status change, oldest first: {"status", "reason", "at", "prev"}.
    # Reopening sets status "" and records "reopened", so a session that was
    # completed and later resumed still shows when it was completed.
    status_history: list[dict] = field(default_factory=list)

    working_dir: str = ""  # project root this session belongs to
    # Session-scoped extra path grants: [{"path", "mode", "origin"}] — the
    # non-default entries of security.path_grants, restored on session switch.
    path_grants: list[dict] = field(default_factory=list)
    # Hand-made model pins/ladder/effort (core.model_profiles.capture). Pins
    # live in the process only; resume offers to restore this.
    model_setup: dict = field(default_factory=dict)

    # Path to the file this session was loaded from (not serialised)
    _file_path: Path | None = field(default=None, repr=False, compare=False)


# ── Preamble sidecar ──────────────────────────────────────────────────────────
# System messages at the start of every conversation are identical across saves.
# Store them once in a sidecar *system.json*; replace with a placeholder in
# session.json so repetitive tool schemas / system text don't bloat disk.


_PREAMBLE_PLACEHOLDER = {
    "role": "system",
    "content": "{system}",
    "_system_placeholder": True,
}
_PREAMBLE_FILENAME = "system.json"


def _extract_preamble(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split *messages* into (preamble, rest).

    Preamble = leading ``role=system`` messages that are NOT notes markers.
    """
    preamble: list[dict] = []
    rest = list(messages)
    while rest and rest[0].get("role") == "system" and not rest[0].get("_notes_marker"):
        preamble.append(rest.pop(0))
    return preamble, rest


def _write_preamble(session_dir: Path, preamble: list[dict]) -> None:
    """Write preamble to sidecar *system.json*."""
    vault.write_json(session_dir / _PREAMBLE_FILENAME, preamble)


def _read_preamble(session_dir: Path) -> list[dict] | None:
    """Read preamble from sidecar, returns None if missing."""
    data = vault.read_json(session_dir / _PREAMBLE_FILENAME)
    return data if isinstance(data, list) else None


def _needs_preamble_restore(messages: list[dict]) -> bool:
    """Check if the first message is a preamble placeholder."""
    return bool(messages and messages[0].get("_system_placeholder"))


# ── Internal helpers ─────────────────────────────────────────────────────────

_ASCII_SAFE = re.compile(r"[^a-zA-Z0-9._-]")


def _sanitize_short_name(short_name: str) -> str:
    """Strip non-ASCII-safe characters and truncate to 64 chars."""
    return _ASCII_SAFE.sub("", short_name)[:64]


def _parse_ts(session_id: str) -> datetime:
    """Parse session ID timestamp. Handles new (no-dash) and old (dash) formats.

    new_session() produces IDs like ``20260414T222821.610Z_c11c``.  The ``_hex``
    suffix is stripped before parsing.
    """
    # Strip the Z_<hex> suffix that new_session() appends
    ts_part = session_id.split("Z_")[0] + "Z" if "Z_" in session_id else session_id
    if "-" in ts_part:
        return datetime.fromisoformat(ts_part.replace("Z", "+00:00"))
    clean = ts_part.replace("Z", "")
    return datetime.strptime(clean, "%Y%m%dT%H%M%S.%f").replace(tzinfo=timezone.utc)


def _session_filename(session: Session) -> str:
    """Return relative path for a session (YYYY/MM/DD/TIMESTAMP/session.json)."""
    try:
        dt = _parse_ts(session.id)
    except Exception:
        dt = datetime.now(timezone.utc)
    return f"{dt.strftime('%Y/%m/%d')}/{session.id}/session.json"


def get_session_subpath(session_id: str) -> Path:
    """Return the YYYY/MM/DD/session_id subpath for a given session_id."""
    try:
        dt = _parse_ts(session_id)
        return Path(dt.strftime("%Y/%m/%d")) / session_id
    except Exception:
        return Path(datetime.now(timezone.utc).strftime("%Y/%m/%d")) / session_id


def get_session_full_dir(session_id: str) -> Path:
    """Return the absolute directory that holds ``session.json`` for this id.

    Side-log files (tool_calls.jsonl, …) live alongside session.json there.
    """
    return _get_session_dir() / get_session_subpath(session_id)


def _session_from_data(data: dict, file_path: Path | None = None) -> Session:
    s = Session(
        id=data.get("id", ""),
        mode=data.get("mode", "standard"),
        short_name=data.get("short_name", ""),
        name=data.get("name", ""),
        description=data.get("description", ""),
        summary=data.get("summary", ""),
        tags=list(data.get("tags") or []),
        classification=data.get("classification", ""),
        created_at=data.get("created_at", data.get("saved_at", time.time())),
        updated_at=data.get("updated_at", data.get("saved_at", time.time())),
        user_outcome=data.get("user_outcome"),
        agent_outcome=data.get("agent_outcome"),
        hidden=bool(data.get("hidden", False)),
        pinned=bool(data.get("pinned", False)),
        status=data.get("status", "") or "",
        status_reason=data.get("status_reason", "") or "",
        status_history=list(data.get("status_history") or []),
        working_dir=data.get("working_dir", ""),
        path_grants=list(data.get("path_grants") or []),
        model_setup=dict(data.get("model_setup") or {}),
    )
    s._file_path = file_path
    return s


def _session_to_data(session: Session, messages: list[dict]) -> dict:
    data: dict = {
        "id": session.id,
        "mode": session.mode,
        "short_name": session.short_name,
        "name": session.name,
        "description": session.description,
        "summary": session.summary,
        "tags": session.tags,
        "classification": session.classification,
        "created_at": session.created_at,
        "updated_at": session.updated_at,
        "messages": messages,
    }
    if session.user_outcome is not None:
        data["user_outcome"] = session.user_outcome
    if session.agent_outcome is not None:
        data["agent_outcome"] = session.agent_outcome
    if session.hidden:
        data["hidden"] = True
    if session.pinned:
        data["pinned"] = True
    if session.status:
        data["status"] = session.status
        if session.status_reason:
            data["status_reason"] = session.status_reason
    if session.status_history:
        data["status_history"] = session.status_history
    if session.working_dir:
        data["working_dir"] = session.working_dir
    if session.path_grants:
        data["path_grants"] = session.path_grants
    if session.model_setup:
        data["model_setup"] = session.model_setup
    return data


# ── Public API ───────────────────────────────────────────────────────────────


def new_session(
    short_name: str = "",
    name: str = "",
    description: str = "",
    summary: str = "",
    tags: list[str] | None = None,
    classification: str = "",
    mode: str = "standard",
) -> Session:
    """Create a new Session with a UTC ISO-8601 timestamp ID.

    *mode* is one of "standard" | "incognito" | "private". incognito sessions
    are never persisted; private sessions additionally require all LLM
    endpoints to be local (enforced per-turn by the agent).
    """
    now = datetime.now(timezone.utc)
    ms = now.microsecond // 1000
    # Use a filesystem-safe version of ISO-8601 (no colons, no dashes)
    import secrets

    session_id = now.strftime("%Y%m%dT%H%M%S.") + f"{ms:03d}Z_{secrets.token_hex(2)}"
    ts = now.timestamp()
    return Session(
        id=session_id,
        mode=mode,
        short_name=_sanitize_short_name(short_name),
        name=name,
        description=description,
        summary=summary,
        tags=list(tags) if tags else [],
        classification=classification,
        created_at=ts,
        updated_at=ts,
        working_dir=str(get_working_dir()),
    )


#: Roles that make a session worth keeping. System messages are the prompt the
#: agent was built with, not a conversation: a file holding only those describes
#: the configuration, which is on disk anyway.
_CONTENT_ROLES = ("user", "assistant", "tool")


def content_count(messages: list[dict]) -> int:
    """How many messages a person would call messages.

    Not `len(messages)`: the system prompt, the preamble placeholder and any
    injected rules all live in the same list, which is why an untouched session
    used to be listed as "1 msgs" with nothing in it.
    """
    return sum(1 for m in messages or []
               if isinstance(m, dict) and m.get("role") in _CONTENT_ROLES)


def has_content(messages: list[dict]) -> bool:
    return content_count(messages) > 0


def _locked_entry(path: Path) -> dict:
    """Placeholder row for a sealed session we hold no key for.

    Only what the filesystem already reveals is filled in — the directory name
    (a timestamp) and the mtime. Nothing is guessed about the contents.
    """
    session_id = path.parent.name
    return {
        "_mtime": _logical_mtime(path),
        "id": session_id,
        "short_name": "",
        "name": "🔒 locked (vault)",
        "description": "",
        "summary": "",
        "tags": [],
        "classification": "",
        "created_at": None,
        "updated_at": None,
        "message_count": 0,
        "hidden": False,
        "pinned": False,
        "status": "",
        "locked": True,
    }


def _logical_mtime(path: Path) -> float:
    """mtime of whichever shape of *path* is on disk (plain or sealed)."""
    for candidate in (path, vault.sealed_path(path)):
        try:
            return candidate.stat().st_mtime
        except OSError:
            continue
    return 0.0


def _restore_mtime(path: Path, mtime: float) -> None:
    """Set *path*'s (plain or sealed) mtime back to *mtime* after a rewrite."""
    import os
    for candidate in (path, vault.sealed_path(path)):
        try:
            os.utime(candidate, (mtime, mtime))
            return
        except OSError:
            continue


def _already_saved(session: "Session") -> bool:
    path = getattr(session, "_file_path", None)
    return bool(path is not None and vault.exists(path))


def save_session(session: Session, messages: list[dict], touch: bool = True) -> None:
    """Persist session and messages to disk.

    System preamble (repetitive tool rules, project context) is stripped into a
    sidecar *system.json* sibling to avoid bloating session.json on every save.

    Incognito and private sessions are never written to disk; vault sessions are
    written sealed. This is the single chokepoint all persistence paths (cli, UI,
    idle tasks) funnel through — see agent/security/vault.py.

    touch=False is for metadata edits (rename, hide, pin, status): updated_at
    and the file mtime are left as they were, so "last activity" ordering
    reflects conversation, not bookkeeping.
    """
    if not vault.persist_allowed() or session.mode in ("incognito", "private"):
        return
    if vault.locked():
        return

    # A session nobody said anything in is not a session. Starting the UI,
    # looking at it and quitting used to leave a session.json behind holding
    # nothing but the system prompt, and those accumulated at the top of every
    # "recent sessions" list, pushing real work out of view.
    #
    # Only skipped while the session has never been written: once a file exists
    # it stays, because at that point it holds something worth keeping and this
    # function is not in the business of deleting it.
    if not has_content(messages) and not _already_saved(session):
        return

    # Notes injections are transient context, re-injected fresh each turn.
    # Persisting them is harmful: loads strip the "_"-prefixed marker, after
    # which the note block is indistinguishable from a real user message and
    # accumulates across resumes.
    messages = [m for m in messages if not m.get("_notes_marker")]

    sdir = _get_session_dir()

    # Strip preamble; write sidecar; replace with placeholder in messages.
    preamble, stripped = _extract_preamble(messages)
    if preamble:
        stripped = [_PREAMBLE_PLACEHOLDER] + stripped

    old_mtime = _logical_mtime(session._file_path) if (
        not touch and session._file_path is not None) else 0.0
    if touch:
        session.updated_at = time.time()
    data = _session_to_data(session, stripped)

    # Determine file path
    renamed_from = None
    if session._file_path is not None:
        expected = sdir / _session_filename(session)
        if session._file_path != expected:
            renamed_from = session._file_path
        session._file_path = expected
    else:
        session._file_path = sdir / _session_filename(session)

    # vault.write_json seals the payload in vault mode and writes plain JSON
    # otherwise; either way the path here is the logical one.
    written = vault.write_json(session._file_path, data)
    # Only after the new file exists: a failed write must not cost the old one.
    if written and renamed_from is not None and vault.exists(renamed_from):
        vault.unlink(renamed_from)
    if old_mtime:
        _restore_mtime(session._file_path, old_mtime)

    # Write preamble sidecar once per session (overwrite — same content each time)
    if preamble:
        _write_preamble(session._file_path.parent, preamble)


def load_session(id_or_name: str) -> tuple[Session | None, list[dict]]:
    """Load a session by ID or short_name.

    Returns (session, messages).  If not found returns (None, []).
    Automatically restores system preamble from sidecar when present.
    """
    sdir = _get_session_dir()

    # Search all session files (recursively) for a matching id or short_name.
    # Match only session.json — other JSON under .agent (facts round-*.json,
    # system.json sidecars) are not sessions and would otherwise be misread.
    for p in sorted(
        vault.rglob(sdir, "session.json"), key=_logical_mtime, reverse=True
    ):
        try:
            data = vault.read_json(p)
            if not isinstance(data, dict):
                continue
            if data.get("id") == id_or_name or data.get("short_name") == id_or_name:
                session = _session_from_data(data, file_path=p)
                messages = data.get("messages", [])
                # Restore preamble from sidecar if placeholder detected
                if _needs_preamble_restore(messages):
                    preamble = _read_preamble(p.parent)
                    if preamble:
                        messages = preamble + messages[1:]
                return session, messages
        except Exception:
            pass

    return None, []


#: How the session list can be ordered. "updated" is the file's own mtime, so
#: it stays right for sessions written before updated_at existed; the rest read
#: the metadata. "tag" groups by classification, then tags, then name — the
#: question it answers is "what kind of session was this", not "when".
#: "relevance" only means anything with a query — search ranks by match score
#: and every other key re-orders those hits instead.
SORT_KEYS = ("updated", "created", "name", "tag", "messages", "relevance")


def _sort_key(sort: str):
    if sort == "created":
        return lambda s: (s.get("created_at") or s.get("updated_at") or 0, "")
    if sort == "name":
        return lambda s: (-1, (s.get("name") or s.get("short_name") or s.get("id") or "").lower())
    if sort == "messages":
        return lambda s: (s.get("message_count") or 0, "")
    if sort == "tag":
        return lambda s: (-1, ((s.get("classification") or "").lower(),
                               " ".join(s.get("tags") or []).lower(),
                               (s.get("name") or "").lower()))
    return lambda s: (s.get("_mtime") or 0, "")


def list_sessions(oldest_first: bool = False, limit: int | None = None,
                  include_empty: bool = False, sort: str = "updated") -> list[dict]:
    """Return summary dicts for all sessions.

    Newest-first by default (back-compat). Pass oldest_first=True for
    chronological order, and limit to cap the number returned (after ordering).
    *sort* picks what "newest" means — see SORT_KEYS; the name and tag orders
    are alphabetical, so oldest_first reverses them into Z→A.

    Sessions nobody said anything in are left out: they are files written by
    older versions (and by any path that saves before the first message), and a
    list of empty sessions is a list of nothing. They are still on disk and
    still loadable by id — `include_empty=True` shows them, and
    `agent sessions --prune-empty` deletes them.
    """
    sdir = _get_session_dir()
    sessions = []
    # Only session.json files are sessions; other JSON under .agent (facts
    # round-*.json, system.json sidecars) must not show up as phantom sessions.
    for p in vault.rglob(sdir, "session.json"):
        try:
            data = vault.read_json(p)
            if data is None and vault.sealed_path(p).exists():
                # Sealed and unreadable (vault locked, or a different vault).
                # Listed rather than hidden: "there is a session here you cannot
                # read" is the honest answer, and silently dropping it would make
                # a locked vault look like an empty history.
                sessions.append(_locked_entry(p))
                continue
            if not isinstance(data, dict):
                continue
            sessions.append(
                {
                    # The file's own clock, kept for ordering: sessions written
                    # before updated_at existed have nothing else to sort by.
                    "_mtime": _logical_mtime(p),
                    "id": data.get("id", p.stem),
                    "short_name": data.get("short_name", ""),
                    "name": data.get("name", p.stem),
                    "description": data.get("description", ""),
                    "summary": data.get("summary", ""),
                    "tags": data.get("tags", []),
                    "classification": data.get("classification", ""),
                    "created_at": data.get("created_at", data.get("saved_at")),
                    "updated_at": data.get("updated_at", data.get("saved_at")),
                    # Conversation only. Counting the system prompt is what made
                    # an empty session read as "1 msgs".
                    "message_count": content_count(data.get("messages", [])),
                    "hidden": bool(data.get("hidden", False)),
                    "pinned": bool(data.get("pinned", False)),
                    "status": data.get("status", "") or "",
                    "status_reason": data.get("status_reason", "") or "",
                }
            )
        except Exception:
            pass
    if not include_empty:
        # A locked entry's message count is unknowable without the passphrase,
        # so it is kept rather than filtered out as "empty".
        sessions = [s for s in sessions if s["message_count"] > 0 or s.get("locked")]
    sessions.sort(key=_sort_key(sort if sort in SORT_KEYS else "updated"),
                  reverse=not oldest_first)
    if limit is not None and limit >= 0:
        sessions = sessions[:limit]
    return sessions


def update_session_fields(id_or_name: str, **fields) -> "tuple[Session | None, str]":
    """Load a session by id/name, set *fields*, persist. Returns (session, error).

    Round-trips messages through load/save (preamble sidecar preserved).
    Meant for occasional metadata edits (rename, hide, pin) on non-active
    sessions; the session's last-activity time is left untouched.
    """
    session, messages = load_session(id_or_name)
    if session is None:
        return None, f"session '{id_or_name}' not found"
    for k, v in fields.items():
        setattr(session, k, v)
    save_session(session, messages, touch=False)
    return session, ""


#: Statuses a user can mark a session with. "" means open (the default).
SESSION_STATUSES = ("todo", "completed", "broken")
BROKEN_REASONS = ("model", "harness", "other")


def set_session_status(session: Session, status: str, reason: str = "",
                       now: float | None = None) -> str:
    """Set *session*'s status in memory, appending to status_history.

    status "" reopens: the current status is cleared and a "reopened" entry is
    recorded, keeping the earlier "completed" (or other) entry and its time.
    Returns an error string, or "" on success. The caller persists.
    """
    status = (status or "").strip().lower()
    reason = (reason or "").strip().lower()
    if status and status not in SESSION_STATUSES:
        return f"unknown status {status!r}"
    if status != "broken":
        reason = ""
    elif reason and reason not in BROKEN_REASONS:
        return f"unknown reason {reason!r}"
    prev = session.status or ""
    if status == prev and reason == (session.status_reason or ""):
        return ""
    if not status and not prev:
        return ""
    entry = {"status": status or "reopened",
             "at": time.time() if now is None else now,
             "prev": prev}
    if reason:
        entry["reason"] = reason
    session.status_history = list(session.status_history or []) + [entry]
    session.status = status
    session.status_reason = reason
    return ""


def search_sessions(query: str, limit: int | None = 20,
                    sort: str = "updated") -> list[dict]:
    """Substring search over session metadata, ranked by relevance.

    Matches name/short_name/description/tags/summary/classification.  Empty
    query returns the most-recent sessions (newest first).  For semantic search
    use the recall_sessions tool / MemoryStore instead.
    """
    all_sessions = list_sessions(sort=sort)
    q = (query or "").strip().lower()
    if not q:
        return all_sessions if limit is None else all_sessions[:limit]

    terms = q.split()
    scored: list[tuple[int, dict]] = []
    for s in all_sessions:
        hay_fields = [
            (s.get("name", "") or "").lower(),
            (s.get("short_name", "") or "").lower(),
            (s.get("description", "") or "").lower(),
            (s.get("summary", "") or "").lower(),
            (s.get("classification", "") or "").lower(),
            " ".join(s.get("tags", []) or []).lower(),
        ]
        haystack = " \n ".join(hay_fields)
        if not all(t in haystack for t in terms):
            continue
        score = 0
        for t in terms:
            # name / short_name hits rank highest, then tags, then body.
            if t in hay_fields[0] or t in hay_fields[1]:
                score += 10
            if t in hay_fields[5] or t in hay_fields[4]:
                score += 5
            score += haystack.count(t)
        scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    hits = [s for _score, s in scored]
    if sort in SORT_KEYS and sort != "relevance":
        hits.sort(key=_sort_key(sort), reverse=True)
    return hits if limit is None else hits[:limit]
