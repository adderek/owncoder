"""Sessions: list, search, switch, edit, history."""
from __future__ import annotations

import asyncio
import logging
import time

from agent.ui.http.transcript import _attach_qa, _tokstats_record, _transcript
from agent.ui.http.util import _agent_config

logger = logging.getLogger(__name__)


class SessionsMixin:
    """Part of _HttpUI; uses its attributes."""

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
        # The gate before anything of the loaded session is written, as in a
        # new session. A leftover "private" here dropped its turns silently.
        agent_ = getattr(self.server, "_agent", None)
        if agent_ is not None:
            from agent.ui.slash_shared import adopt_session_mode
            note = adopt_session_mode(agent_, session)
            if note:
                self.bus.publish({"type": "sys", "text": note})
                self.bus.publish({"type": "mode", "mode": self.session_mode()})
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
