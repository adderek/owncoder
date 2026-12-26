"""HTTP UI mode — hosts a local web chat and tells the user to open a browser.

Stdlib-only (ThreadingHTTPServer + SSE), same pattern as cli/serve.py.
The HTTP handler threads never touch the agent directly: prompts are handed to
the asyncio loop via call_soon_threadsafe, and live events flow back to the
browser through per-client SSE queues.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import TYPE_CHECKING

from agent.ui import tool_summary as _tool_summary
from agent.ui.http.handler import _make_handler
from agent.ui.http.serve import (
    _auto_tls, _bind_server, _own_ips, _start_connect_approvers, _write_project_pidfile_if_enabled,
)
from agent.ui.http.slash import _handle_slash
from agent.ui.http.state import _HttpUI
from agent.ui.http.util import (
    _agent_config, _args_full, _args_preview, _configure_tool_summary, _result_preview,
)

if TYPE_CHECKING:
    from agent.core.agent import Agent
    from agent.ui_server import UIServerProtocol

logger = logging.getLogger(__name__)


_QUIT = object()

# Seconds the loop guard waits for a browser answer before it auto-stops.
_LOOP_GUARD_TIMEOUT = 120


def _classify_verdict(call_id) -> dict | None:
    """Action-classifier verdict for one tool call (hover badge), None if the
    call was not classified or the classifier is not in use."""
    try:
        from agent.classify.guard import pop_call_verdict
        return pop_call_verdict(call_id)
    except Exception:
        return None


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


def _shutting_down() -> bool:
    """Was the current task itself cancelled (Ctrl+C, server shutdown)?"""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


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
        console.print("[yellow]Listening on all interfaces — reachable on your LAN.[/yellow]")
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
            if _shutting_down():
                break       # Ctrl+C arrived while a turn swallowed the cancel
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
                return await ui.permissions.ask(
                    question, options, _permissions.ask_timeout(_agent_config(ui.server)))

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
                # Ctrl+C cancels this coroutine and, through the await, the turn
                # too: a cancelled turn alone does not mean "hard stop".
                if _shutting_down() or not chat_task.cancelled():
                    raise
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
