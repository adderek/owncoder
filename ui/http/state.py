"""The object the HTTP threads and the chat loop share."""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from typing import TYPE_CHECKING

from agent.ui.http.access import AccessMixin
from agent.ui.http.bus import _EventBus
from agent.ui.http.knowledge import KnowledgeMixin
from agent.ui.http.models import ModelsMixin
from agent.ui.http.sessions import SessionsMixin
from agent.ui.http.slash import _LIVE_SLASH, _known_slash, _run_live_slash
from agent.ui.http.transcript import _attach_qa, _attach_session_rollup, _transcript
from agent.ui.http.workspace import WorkspaceMixin

if TYPE_CHECKING:
    from agent.ui_server import UIServerProtocol

logger = logging.getLogger(__name__)


class _HttpUI(SessionsMixin, AccessMixin, ModelsMixin, WorkspaceMixin, KnowledgeMixin):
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
        # Pending permission prompts ([permissions] ask verdict). Same
        # future-over-SSE shape as the loop guard: the turn engine awaits them,
        # so no LLM calls burn while the human decides.
        from agent.ui.permission_requests import PermissionRequests
        self.permissions = PermissionRequests(self.bus.publish)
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

    def workdir(self) -> str:
        """Project dir of the active session (falls back to the configured root)."""
        if self.session is not None and getattr(self.session, "working_dir", ""):
            return self.session.working_dir
        from agent.memory.session import get_working_dir
        return str(get_working_dir())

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
            "permissions": self.permissions.pending(),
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
