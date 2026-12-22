"""Slash-command handler mixin for CodeAgentApp.

Accesses self._t, self._wt, self._server, self._session, and helper methods
defined on CodeAgentApp (or ViewMixin): _write_sys, _begin_chat, etc.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from rich.markup import escape as _escape

from agent.ui.render import _render_context_report, _OUT_SEGMENT_COLORS

logger = logging.getLogger(__name__)


def _find_loop_guard_stop(messages: list[dict]) -> str | None:
    """Return the loop-guard stop note from the last assistant message, or None."""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            content = (m.get("content") or "").strip()
            from agent.core import markers
            return content if markers.strip(content).startswith("[loop guard:") else None
    return None


class SlashHandlerMixin:
    """Handles /command dispatch for the Textual app."""

    async def _run_slash(self, cmd: str, arg: str) -> None:
        t = self._t

        if cmd in ("/help", "/?"):
            from agent.ui.readline_loop import _make_help_text
            self._write_sys(_make_help_text(t))

        elif cmd == "/q":
            from textual.widgets import TabbedContent
            self.query_one(TabbedContent).active = "tab-q"

        elif cmd == "/a":
            from textual.widgets import TabbedContent
            self.query_one(TabbedContent).active = "tab-a"

        elif cmd == "/sparse":
            from textual.widgets import TabbedContent
            self.query_one(TabbedContent).active = "tab-sparse"

        elif cmd == "/paths":
            from textual.widgets import TabbedContent
            subcmd = arg.strip().split(None, 1)
            sub = subcmd[0].lower() if subcmd else ""
            rest = subcmd[1] if len(subcmd) > 1 else ""

            if not sub or sub == "show":
                self.query_one(TabbedContent).active = "tab-paths"
                try:
                    self._reload_paths_view()
                except Exception:
                    pass

            elif sub == "add":
                parts = rest.split()
                if not parts:
                    self._write_sys(
                        f"[{t.warning}]Usage: /paths add <path> [ro|rw][/{t.warning}]"
                    )
                else:
                    raw_path = parts[0]
                    mode = parts[1].lower() if len(parts) > 1 else "rw"
                    if mode not in ("ro", "rw"):
                        mode = "rw"
                    from agent.security import path_grants as _pg
                    from pathlib import Path as _Path
                    resolved = _Path(raw_path).resolve()
                    try:
                        _pg.add_grant(resolved, mode, origin="user")
                    except _pg.CeilingError as exc:
                        self._write_sys(f"[{t.warning}]⛔ {exc}[/{t.warning}]")
                    else:
                        self._write_sys(
                            f"[{t.success}]✓ Added path grant: {resolved} ({mode})[/{t.success}]"
                        )
                    self.query_one(TabbedContent).active = "tab-paths"
                    try:
                        self._reload_paths_view()
                    except Exception:
                        pass

            elif sub == "remove":
                if not rest.strip():
                    self._write_sys(
                        f"[{t.warning}]Usage: /paths remove <path>[/{t.warning}]"
                    )
                else:
                    from agent.security import path_grants as _pg
                    from pathlib import Path as _Path
                    resolved = _Path(rest.strip()).resolve()
                    ok = _pg.remove_grant(resolved)
                    if ok:
                        self._write_sys(f"[{t.success}]Removed grant: {resolved}[/{t.success}]")
                    else:
                        self._write_sys(f"[{t.warning}]No removable grant found for: {resolved}[/{t.warning}]")
                    try:
                        self._reload_paths_view()
                    except Exception:
                        pass

            elif sub == "check":
                # "Why can't I write this?" answered without a failed tool call:
                # the built-in rules, plus what the user pre-approved.
                if not rest.strip():
                    self._write_sys(
                        f"[{t.warning}]Usage: /paths check <path>[/{t.warning}]"
                    )
                else:
                    from agent.security import path_policy as _pp
                    from agent.security import path_grants as _pg
                    from pathlib import Path as _Path
                    resolved = _Path(rest.strip()).expanduser().resolve()
                    lines = [f"[bold]{resolved}[/bold]",
                             f"  rules:  {_pp.describe(resolved)}"]
                    g = _pg.grant_for(resolved)
                    lines.append(f"  grant:  {g.path} ({g.mode}, {g.origin})"
                                 if g else "  grant:  none — not accessible")
                    self._write_sys("\n".join(lines))

            elif sub == "list":
                from agent.security import path_grants as _pg
                grants = _pg.get_all()
                if not grants:
                    self._write_sys(f"[{t.text_dim}](no path grants)[/{t.text_dim}]")
                else:
                    lines = ["[bold]Path grants:[/bold]"]
                    for g in grants:
                        state = f"[{t.warning}]pending[/{t.warning}]" if g.state == "pending" else f"[{t.success}]granted[/{t.success}]"
                        lines.append(f"  {g.path}  [{t.text_dim}]{g.origin}[/{t.text_dim}]  {g.mode.upper()}  {state}")
                    self._write_sys("\n".join(lines))
                ceiling = _pg.ceiling()
                if ceiling:
                    self._write_sys("\n".join(
                        ["[bold]Pre-approved in the user config:[/bold]"]
                        + [f"  {p}  {m.upper()}" for p, m in ceiling]))
                else:
                    self._write_sys(
                        f"[{t.text_dim}](nothing pre-approved: only the project "
                        f"root is grantable — add [[security.grant_ceiling]] "
                        f"entries in ~/.config/agent/agent.yaml)[/{t.text_dim}]")

            else:
                self._write_sys(
                    f"[{t.warning}]Usage: /paths [show|add <path> [ro|rw]|"
                    f"remove <path>|check <path>|list][/{t.warning}]"
                )

        elif cmd == "/compact":
            before = self._server.token_estimate()
            self._write_sys(f"[{t.text_dim}]Compacting…[/{t.text_dim}]")
            try:
                await self._server.compact_messages()
                after = self._server.token_estimate()
                self._write_sys(f"[{t.success}]Compacted.[/{t.success}] {before} → {after} tokens")
            except Exception as e:
                self._write_sys(f"[{t.error}]Compact failed: {e}[/{t.error}]")
            self._refresh_token_bar()

        elif cmd in ("/continue", "/c"):
            self._begin_chat("continue")

        elif cmd in ("/bg", "/background"):
            from agent.ui.slash import _apply_bg
            ok, msg = _apply_bg(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/loop":
            from agent.core.prompt_loop import parse_loop_args, PromptLoop
            if not hasattr(self, "_prompt_loop"):
                self._prompt_loop = PromptLoop()
            action, params = parse_loop_args(arg)
            if action == "status":
                self._write_sys(f"[{t.text_dim}]{self._prompt_loop.status_line()}[/{t.text_dim}]")
            elif action == "stop":
                was = self._prompt_loop.active
                self._prompt_loop.stop()
                timer = getattr(self, "_loop_timer", None)
                if timer is not None:
                    timer.stop()
                    self._loop_timer = None
                self._write_sys(
                    f"[{t.success}]loop stopped after {self._prompt_loop.done} "
                    f"iteration(s).[/{t.success}]" if was
                    else f"[{t.warning}]no loop running.[/{t.warning}]")
            elif action == "error":
                self._write_sys(f"[{t.warning}]{params['msg']}[/{t.warning}]")
            else:
                self._prompt_loop.start(params["prompt"], params["interval"], params["limit"])
                iv = (f"every {int(params['interval'])}s" if params["interval"]
                      else "back-to-back")
                lim = f", max {params['limit']}" if params["limit"] else ""
                self._write_sys(
                    f"[{t.success}]loop started ({iv}{lim}): "
                    f"{params['prompt'][:100]} — /loop stop to end[/{t.success}]")
                self._begin_chat(params["prompt"])

        elif cmd == "/goal":
            from agent.ui.slash import _apply_goal
            ok, msg = _apply_goal(self._server._agent, arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/clear":
            self.query_one("#chat-log", self._wt.ConversationView).clear()
            self._chat_model_lines = {}
            self._switch_to_chat()

        elif cmd == "/tokens":
            used = self._server.token_estimate()
            info = self._server.get_llm_info()
            peak, last_peak = self._server.get_peak_tokens()
            self._write_sys(
                f"tokens: {used}/{info['ctx_window']}  "
                f"({self._server.message_count()} messages)  "
                f"peak: {peak}  prev-round peak: {last_peak}"
            )

        elif cmd in ("/context", "/ctx", "/legend"):
            self._write_sys(_render_context_report(self._server, t))
            self._refresh_token_bar()

        elif cmd in ("/output", "/out"):
            scope = (arg.strip().lower() or "session")
            if scope not in ("session", "last"):
                self._write_sys(f"[{t.warning}]Usage: /output [session|last][/{t.warning}]")
            else:
                breakdown = self._server.output_breakdown(scope)
                total = sum(s["tokens"] for s in breakdown)
                header = "Output breakdown — " + (
                    "cumulative session" if scope == "session" else "last turn"
                )
                self._write_sys(f"[bold]{header}[/bold]")
                for seg in breakdown:
                    tok = seg["tokens"]
                    pct = (tok / total * 100) if total else 0
                    color = _OUT_SEGMENT_COLORS.get(seg["label"], "white")
                    self._write_sys(
                        f"  [{color}]█[/{color}] {seg['label']:<10} {tok:>7,}  ({pct:5.1f}%)"
                    )
                self._write_sys(f"  {'total':<12} {total:>7,}")
                try:
                    out_bar = self.query_one("#output-breakdown", self._wt.OutputBreakdownBar)
                    out_bar.set_segments(
                        breakdown,
                        scope_label="out" if scope == "session" else "turn",
                    )
                except Exception:
                    pass

        elif cmd in ("/perf", "/timing"):
            from agent.metrics.turn_metrics import run_perf_command, run_perf_all_command
            if arg.strip().lower() == "all":
                self._write_sys(_escape(run_perf_all_command()))
            else:
                _sl = getattr(self._server._agent, "_side_log", None)
                _dir = getattr(_sl, "session_dir", None) if _sl is not None else None
                self._write_sys(_escape(run_perf_command(
                    _dir, getattr(self._server._agent, "_model_entry_name", None))))

        elif cmd in ("/modelcalls", "/mc"):
            from agent.metrics.model_calls import run_modelcalls_command
            self._write_sys(_escape(run_modelcalls_command(arg)))

        elif cmd in ("/who", "/agents"):
            from agent import coord as _coord
            _wd = self._server._agent.config.tools.working_dir
            self._write_sys(_escape(_coord.summary(_wd)))

        elif cmd == "/reset":
            self._server.reset_messages()
            self._write_sys(f"[{t.text_dim}]Conversation history cleared.[/{t.text_dim}]")

        elif cmd == "/tools":
            from agent.tools import get_schemas
            names = [s["function"]["name"] for s in get_schemas()]
            self._write_sys("Tools: " + "  ".join(names))

        elif cmd in ("/heal", "/introspect", "/diagnose"):
            from agent.core.self_heal import heal_request, summary_line, format_evidence
            _cfg = self._server._agent.config
            _sid = getattr(self._session, "id", "") if self._session else ""
            prompt, signals = heal_request(
                _cfg, _sid, self._server.get_messages(),
                "" if arg.strip().lower() in ("why", "show", "status") else arg)
            if arg.strip().lower() in ("why", "show", "status"):
                self._write_sys(_escape(summary_line(signals) + "\n\n"
                                        + format_evidence(signals)))
            else:
                self._write_sys(f"[{t.text_dim}]self-heal: "
                                f"{_escape(summary_line(signals))}[/{t.text_dim}]")
                # Same path voice/remote prompts take: starts or steers a turn
                # in this session, so the diagnosis lands in the transcript.
                self._server.submit_external_prompt(prompt, source="heal")

        elif cmd == "/skills":
            from agent.skills import run_skills_command
            self._write_sys(_escape(run_skills_command(self._server._agent.config, arg)))

        elif cmd in ("/commands", "/cmds"):
            from agent.project_commands import list_commands_text
            self._write_sys(_escape(list_commands_text(self._server._agent.config)))

        elif cmd in ("/checkpoint", "/cp"):
            from agent.core.checkpoint import run_checkpoint_command
            self._write_sys(_escape(run_checkpoint_command(arg)))

        elif cmd in ("/schedule", "/sched"):
            from agent.core.scheduler import run_schedule_command
            self._write_sys(_escape(run_schedule_command(self._server._agent.config, arg)))

        elif cmd == "/watch":
            from agent.core.scheduler import run_watch_command
            self._write_sys(_escape(run_watch_command(self._server._agent.config, arg)))

        elif cmd in ("/memory", "/mem"):
            from agent.memory.overview import run_memory_command
            _sid = getattr(self._session, "id", "") if self._session else ""
            _mode = getattr(self._session, "mode", "") if self._session else ""
            self._write_sys(_escape(run_memory_command(
                self._server._agent.config, arg, session_id=_sid, mode=_mode)))

        elif cmd == "/mcp":
            from agent.mcp import run_mcp_command
            self._write_sys(_escape(run_mcp_command(self._server._agent.config, arg)))

        elif cmd == "/remote":
            from agent.tools.remote import run_remote_command
            _cfg = self._server._agent.config
            self._write_sys(_escape(await asyncio.to_thread(run_remote_command, _cfg, arg)))

        elif cmd == "/sandbox":
            from agent.security.sandbox_status import run_sandbox_command
            self._write_sys(_escape(run_sandbox_command(self._server._agent.config, arg)))

        elif cmd == "/classify":
            from agent.classify import run_classify_command
            self._write_sys(_escape(run_classify_command(self._server._agent.config, arg)))

        elif cmd == "/tokwatch":
            from agent.core.token_watch_calib import run_tokwatch_command
            _sess = getattr(self, "_session", None)
            for line in run_tokwatch_command(self._server._agent.config, arg,
                                             _sess.id if _sess is not None else "").splitlines():
                self._write_sys(_escape(line))

        elif cmd == "/speech":
            from agent.speech import run_speech_command
            self._write_sys(_escape(run_speech_command(self._server._agent.config, arg)))

        elif cmd in ("/security", "/sec", "/audit"):
            import asyncio
            from agent.security.secaudit import run_security_command, _security_start_banner
            _cfg = self._server._agent.config
            _parts = arg.strip().split()
            _sub = _parts[0].lower() if _parts else ""
            _slow = _sub in ("review", "triage", "verify", "full")
            if _sub == "review":
                # Direct call with live per-window progress marshalled to the UI thread.
                self._write_sys(_escape(_security_start_banner(_cfg, _parts)))
                from agent.security.review import run_review_command
                _rest = arg.strip()[len("review"):].strip()
                _prog = lambda m: self.call_from_thread(self._write_sys, _escape(m))  # noqa: E731
                _out = await asyncio.to_thread(run_review_command, _cfg, _rest, _prog)
            elif _slow:
                self._write_sys(_escape(_security_start_banner(_cfg, _parts)))
                # Offload the blocking run so the banner paints and the UI stays
                # responsive during the long LLM/scan work.
                _out = await asyncio.to_thread(run_security_command, _cfg, arg)
            else:
                _out = run_security_command(_cfg, arg)
            self._write_sys(_escape(_out))

        elif cmd in ("/credpool", "/creds"):
            from agent.security.credpool import run_credpool_command
            self._write_sys(_escape(run_credpool_command(self._server._agent.config, arg)))

        elif cmd in ("/permissions", "/perms"):
            from agent.security.permissions import run_permissions_command
            self._write_sys(_escape(run_permissions_command(self._server._agent.config, arg)))

        elif cmd == "/hooks":
            from agent.security.hook_trust import run_hooks_command
            self._write_sys(_escape(run_hooks_command(self._server._agent.config, arg)))

        elif cmd == "/save":
            if arg.strip():
                from agent.memory.session import _sanitize_short_name
                self._session.short_name = _sanitize_short_name(arg.strip())
                self._session.name = arg.strip()
            self._server.save_session(self._session)
            label = self._session.short_name or self._session.id
            self._write_sys(f"[{t.text_dim}]Saved session '{label}'.[/{t.text_dim}]")

        elif cmd in ("/incognito", "/private"):
            new_mode = "private" if cmd == "/private" else "incognito"
            cur = getattr(self._session, "mode", "standard") if self._session else "standard"
            # Toggle off if already in the requested mode.
            target = "standard" if cur == new_mode else new_mode
            if self._session is not None:
                self._session.mode = target
            try:
                self._server._agent.set_session_mode(target)
            except Exception:
                pass
            if target == "standard":
                self._write_sys(f"[{t.text_dim}]Session mode: standard (persistence on).[/{t.text_dim}]")
            elif target == "incognito":
                self._write_sys(f"[{t.warning}]Incognito: this session and its notes will NOT be saved.[/{t.warning}]")
            else:
                self._write_sys(f"[{t.warning}]Private: no persistence + non-local LLM endpoints will be refused.[/{t.warning}]")

        elif cmd == "/vault":
            self._cmd_vault(arg.strip())

        elif cmd == "/load":
            if not arg.strip():
                self._write_sys(f"[{t.warning}]Usage: /load <session-id-or-short-name>[/{t.warning}]")
            else:
                loaded_session, loaded_msgs = self._server.load_session(arg.strip())
                if loaded_session is None:
                    self._write_sys(f"[{t.warning}]Session '{arg.strip()}' not found.[/{t.warning}]")
                else:
                    self._apply_loaded_session(loaded_session, loaded_msgs)

        elif cmd in ("/resume", "/session"):
            self._open_session_picker(arg.strip())

        elif cmd == "/sessions":
            from agent.memory.session import list_sessions
            import datetime
            cfg = self._server._agent.config
            default_cap = getattr(cfg.agent, "sessions_list_default", 20)
            a = arg.strip().lower()
            if a in ("all", "*"):
                cap = None
            elif a.isdigit():
                cap = int(a)
            else:
                cap = default_cap
            sessions = [s for s in list_sessions(oldest_first=True) if s.get("message_count", 0) > 0]
            if not sessions:
                self._write_sys(f"[{t.text_dim}]No sessions found.[/{t.text_dim}]")
            if cap is not None and len(sessions) > cap:
                hidden = len(sessions) - cap
                sessions = sessions[-cap:]
                self._write_sys(f"[{t.text_dim}]… {hidden} older session(s) hidden — /sessions all to show.[/{t.text_dim}]")
            for s in sessions:
                ts_val = s.get("updated_at") or s.get("created_at")
                try:
                    if isinstance(ts_val, (int, float)):
                        ts = datetime.datetime.fromtimestamp(ts_val).strftime("%Y-%m-%d %H:%M")
                    elif ts_val:
                        ts = datetime.datetime.fromisoformat(ts_val.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M")
                    else:
                        ts = "?"
                except Exception:
                    ts = "?"
                label = s.get("short_name") or s["id"]
                name_extra = (
                    f"  [{t.text_dim}]{s['name']}[/{t.text_dim}]" if s.get("name") else ""
                )
                cls = s.get("classification") or ""
                cls_extra = f"  [magenta]{cls}[/magenta]" if cls else ""
                self._write_sys(
                    f"  [{t.cmd_color}]{label}[/{t.cmd_color}]{name_extra}{cls_extra}"
                    f"  {s['message_count']} msgs  [{t.text_dim}]{ts}[/{t.text_dim}]"
                )

        elif cmd == "/undo":
            from agent.tools.files import undo_file, undo_candidates
            target = arg.strip()
            if not target:
                candidates = undo_candidates()
                if not candidates:
                    self._write_sys(f"[{t.warning}]Nothing to undo.[/{t.warning}]")
                else:
                    self._write_sys("Undo candidates: " + ", ".join(candidates))
            else:
                r = undo_file(target)
                if "error" in r:
                    self._write_sys(f"[{t.error}]{r['error']}[/{t.error}]")
                else:
                    self._write_sys(f"[{t.success}]Restored {target}[/{t.success}]")

        elif cmd == "/apply":
            from agent.core.history_ops import extract_last_code_block
            from agent.tools.files import write_file
            result = extract_last_code_block(self._server.get_messages())
            if not result:
                self._write_sys(f"[{t.warning}]No code block found in recent messages.[/{t.warning}]")
            else:
                fname, code = result
                target = arg.strip() or fname
                r = write_file(target, code)
                if "error" in r:
                    self._write_sys(f"[{t.error}]{r['error']}[/{t.error}]")
                else:
                    self._write_sys(f"[{t.success}]Written to {target}[/{t.success}] "
                                    f"[{t.text_dim}](/undo {target} to revert)[/{t.text_dim}]")

        elif cmd == "/exec":
            if not arg.strip():
                self._write_sys(f"[{t.warning}]Usage: /exec <command>[/{t.warning}]")
            else:
                from agent.tools.shell import run_shell_line
                self._write_sys(f"[{t.text_dim}]$ {arg.strip()}[/{t.text_dim}]")
                result = run_shell_line(arg.strip())
                if result.get("stdout"):
                    self._write_sys(result["stdout"].rstrip())
                if result.get("stderr"):
                    self._write_sys(f"[{t.warning}]{result['stderr'].rstrip()}[/{t.warning}]")
                rc = result.get("returncode", 0)
                if rc != 0:
                    self._write_sys(f"[{t.error}]exit code {rc}[/{t.error}]")
                elif result.get("error"):
                    self._write_sys(f"[{t.error}]{result['error']}[/{t.error}]")

        elif cmd == "/export":
            import json as _json
            lines = []
            for m in self._server.get_messages():
                role = m.get("role", "?")
                if role == "system":
                    continue
                content = m.get("content") or ""
                if isinstance(content, list):
                    content = _json.dumps(content)
                tool_calls = m.get("tool_calls", [])
                if role == "user":
                    lines.append(f"**You:** {content}\n")
                elif role == "assistant":
                    if tool_calls:
                        names = ", ".join(
                            tc["function"]["name"]
                            for tc in tool_calls
                            if isinstance(tc, dict)
                        )
                        lines.append(f"**Agent** *(tools: {names})*: {content}\n")
                    else:
                        lines.append(f"**Agent:** {content}\n")
            md_text = "\n---\n".join(lines)
            label = (
                (self._session.short_name or self._session.id)
                if self._session
                else "session"
            )
            target = arg.strip() or f"{label}.md"
            Path(target).write_text(md_text, encoding="utf-8")
            self._write_sys(
                f"[{t.text_dim}]Exported to {target} ({len(lines)} turns).[/{t.text_dim}]"
            )

        elif cmd in ("/analyze-asm", "/asm"):
            await self._run_analyze_asm(arg)

        elif cmd == "/fastweb":
            ok, msg = self._server.set_fast_web(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/think":
            ok, msg = self._server.set_think_level(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd in ("/autonomy", "/auto", "/verbose"):
            ok, msg = self._server.set_autonomy(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/mode":
            from agent.core.model_mode import run_mode_command
            msg = run_mode_command(self._server._agent.config, arg)
            for line in msg.splitlines():
                self._write_sys(_escape(line))

        elif cmd == "/use":
            from agent.core.simple_select import run_use_command
            for line in run_use_command(self._server._agent.config, arg).splitlines():
                self._write_sys(_escape(line))

        elif cmd == "/effort":
            from agent.core.model_tier import run_effort_command
            msg = run_effort_command(self._server._agent.config, arg)
            for line in msg.splitlines():
                self._write_sys(_escape(line))

        elif cmd in ("/temperature", "/temp"):
            ok, msg = self._server.set_temperature(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/notify":
            ok, msg = self._server.set_notify(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd in ("/max_tokens", "/maxtokens"):
            ok, msg = self._server.set_max_tokens(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd in ("/maxiter", "/max_iter"):
            ok, msg = self._server.set_max_iter(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/wrap":
            from agent.ui.prefs import load_prefs, save_prefs
            self._wrap_enabled = not self._wrap_enabled
            state = "enabled" if self._wrap_enabled else "disabled"
            _p = load_prefs()
            _p["chat_wrap"] = "wrap" if self._wrap_enabled else "nowrap"
            save_prefs(_p)
            self._write_sys(f"[{t.success}]Line wrapping {state}.[/{t.success}]")
            self.query_one("#chat-log", self._wt.ConversationView).clear()
            msgs = self._server.get_messages()
            self._reload_qa_views()
            if msgs:
                self._restore_chat_history(
                    msgs, qa_entries=getattr(self, "_last_qa_entries", None))

        elif cmd in ("/round-summary", "/summary"):
            from agent.ui.prefs import load_prefs, save_prefs
            self._round_summary_enabled = not self._round_summary_enabled
            state = "enabled" if self._round_summary_enabled else "disabled"
            p = load_prefs()
            p["round_summary"] = self._round_summary_enabled
            save_prefs(p)
            self._write_sys(f"[{t.success}]Round summary {state}.[/{t.success}]")

        elif cmd == "/model":
            if arg.strip() == "refresh":
                self._write_sys(f"[{t.text_dim}]Probing model endpoints…[/{t.text_dim}]")
                try:
                    result = await asyncio.to_thread(self._server.refresh_model_info)
                    updated = result.get("updated", {})
                    llm_ctx = result.get("llm_ctx", 0)
                    if updated:
                        parts = [
                            f"{k}={v // 1024}k" if v >= 1024 else f"{k}={v}"
                            for k, v in updated.items()
                            if k != "__emb__"
                        ]
                        if "__emb__" in updated:
                            v = updated["__emb__"]
                            parts.append(f"emb={v // 1024}k" if v >= 1024 else f"emb={v}")
                        self._write_sys(
                            f"[{t.success}]Refreshed ctx: {', '.join(parts)}"
                            f"  llm_ctx={llm_ctx // 1024}k[/{t.success}]"
                        )
                    else:
                        self._write_sys(f"[{t.text_dim}]No context sizes returned from endpoints.[/{t.text_dim}]")
                except Exception as e:
                    self._write_sys(f"[{t.error}]Refresh failed: {e}[/{t.error}]")
                self._refresh_token_bar()
            else:
                ok, msg = self._server.set_model(arg)
                color = t.success if ok else t.warning
                for line in msg.splitlines():
                    self._write_sys(f"[{color}]{line}[/{color}]")
                if ok:
                    self._refresh_token_bar()

        elif cmd == "/models":
            import asyncio
            from agent.ui.slash import _render_models_table, handle_models_toggle
            from rich.console import Console
            from io import StringIO
            cfg = self._server._agent.config

            toggled = handle_models_toggle(cfg, arg, self._server._agent)
            if toggled is not None:
                _ok, _msg = toggled
                from rich.markup import escape as _rich_escape
                self._write_sys(f"[{t.success if _ok else t.warning}]{_rich_escape(_msg)}[/]")
                if _ok:
                    self._refresh_token_bar()
                return
            if arg.strip() != "table":
                # Interactive modal: click a row (or Enter) to enable/disable
                # the entry for this session. '/models table' keeps the full
                # probe-and-print behavior.
                self.push_screen(self._wt.ModelsScreen(cfg))
                return

            def _render() -> str:
                # Probe runs off the UI thread — a dead endpoint must not freeze it.
                tbl = _render_models_table(cfg)
                buf = StringIO()
                Console(file=buf, highlight=False, width=300).print(tbl)
                return buf.getvalue().rstrip()

            self._write_sys(f"[{t.text_dim}]probing endpoints…[/{t.text_dim}]")
            out = await asyncio.to_thread(_render)
            self._write_sys(out)

        elif cmd == "/plan":
            ok, msg = self._server.set_plan(arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/plans":
            from agent.planning import list_plans
            plans = list_plans()
            if not plans:
                self._write_sys(f"[{t.text_dim}]No plans.[/{t.text_dim}]")
            else:
                for p in plans:
                    done, total = p.progress()
                    self._write_sys(
                        f"[{t.success}]{p.id}[/{t.success}] "
                        f"[dim]({p.status}, {done}/{total})[/dim] {p.goal[:80]}"
                    )

        elif cmd in ("/abort-plan", "/pause-plan", "/stash-plan"):
            sub_map = {
                "/abort-plan": "abort",
                "/pause-plan": "pause",
                "/stash-plan": "stash",
            }
            ok, msg = self._server.set_plan(sub_map[cmd])
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd in ("/quit", "/exit", "/q!"):
            self.action_quit()
            return

        elif cmd in ("/unlimited", "/nomax"):
            enabled = not self._server.is_unlimited_mode()
            self._server.set_unlimited_mode(enabled)
            if enabled:
                self._write_sys(f"[{t.success}]Unlimited iterations ON — Ctrl+C to stop after current iteration.[/{t.success}]")
            else:
                limit = getattr(self._server._agent.config.llm, "max_iterations", 10)
                self._write_sys(f"[{t.text_dim}]Unlimited iterations OFF — limit restored to {limit}.[/{t.text_dim}]")

        elif cmd == "/idea":
            from agent.ui.slash_ideas import _apply_idea
            ok, msg = _apply_idea(self._server._agent, arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/ideas":
            from agent.ui.slash_ideas import _apply_ideas
            ok, msg = _apply_ideas(self._server._agent, arg)
            color = t.success if ok else t.warning
            for line in msg.splitlines():
                self._write_sys(f"[{color}]{line}[/{color}]")

        elif cmd == "/recoveries":
            from agent.planning import recovery
            recs = recovery.scan_pending()
            if not recs:
                self._write_sys(f"[{t.text_dim}]No pending crash recoveries.[/{t.text_dim}]")
            else:
                for r in recs:
                    self._write_sys(
                        f"[{t.warning}]{r.session_id}[/{t.warning}] [dim]{r.exception}[/dim]"
                    )

        elif cmd == "/resummarize":
            if not self._session:
                self._write_sys(f"[{t.warning}]No active session.[/{t.warning}]")
            else:
                force = "--force" in (arg or "")
                sid = self._session.id
                self._write_sys(f"[{t.text_dim}]Re-summarizing {'all' if force else 'stale'} entries…[/{t.text_dim}]")

                async def _do_resummarize() -> None:
                    from agent.summarizer import resummarize_session
                    try:
                        updated, skipped = await resummarize_session(
                            self._server._agent.config, sid, force=force
                        )
                        self._write_sys(
                            f"[{t.success}]Re-summarized {updated} entr{'y' if updated == 1 else 'ies'},"
                            f" {skipped} skipped.[/{t.success}]"
                        )
                        self._reload_qa_views()
                    except Exception as exc:
                        self._write_sys(f"[{t.error}]resummarize failed: {exc}[/{t.error}]")

                self.run_worker(_do_resummarize(), exclusive=False, name="resummarize")

        else:
            self._write_sys(f"[{t.warning}]Unknown command '{cmd}'. Type /help.[/{t.warning}]")

    def _apply_loaded_session(self, loaded_session, loaded_msgs) -> None:
        """Swap the active session to a loaded one and refresh all views."""
        t = self._t
        self._server.set_messages(loaded_msgs)
        self._session = loaded_session
        try:
            self._server._agent.session = loaded_session
            self._server._agent.set_session_mode(getattr(loaded_session, "mode", "standard"))
        except Exception:
            pass
        label = loaded_session.name or loaded_session.short_name or loaded_session.id
        self._refresh_token_bar()
        self._reload_qa_views()
        self._restore_chat_history(
            loaded_msgs,
            resume_marker=True,
            qa_entries=getattr(self, "_last_qa_entries", None),
        )
        self._switch_to_chat()
        self._write_sys(
            f"[{t.text_dim}]Loaded session '{label}' "
            f"({len(loaded_msgs)} messages).[/{t.text_dim}]"
        )
        note = _find_loop_guard_stop(loaded_msgs)
        if note:
            self._write_sys(
                f"[{t.warning}]Note: session ended with loop-guard stop — "
                f"type a message to redirect (e.g. 're-read the file and retry').[/{t.warning}]"
            )
            self._write_sys(f"[{t.text_dim}]{note[:200]}[/{t.text_dim}]")

    def _cmd_vault(self, arg: str = "") -> None:
        """``/vault`` — turn encrypted persistence on, off, or lock it again.

        Switching *into* vault mode mid-session only affects what is written
        from here on: anything this session already wrote in the clear stays in
        the clear, and it says so rather than implying a retroactive sweep.
        """
        t = self._t
        from pathlib import Path
        from agent.security import vault

        agent_ = self._server._agent
        agent_dir = (Path(agent_.config.tools.working_dir)
                     / agent_.config.tools.agent_dir)
        cur = getattr(self._session, "mode", "standard") if self._session else "standard"

        if arg == "lock":
            vault.lock()
            self._write_sys(f"[{t.warning}]Vault locked — sealed data is unreadable "
                            f"until the passphrase is entered again.[/{t.warning}]")
            return

        if cur == "vault":
            self._set_session_mode("standard")
            vault.lock()
            self._write_sys(f"[{t.text_dim}]Session mode: standard (persistence in "
                            f"the clear).[/{t.text_dim}]")
            return

        first_time = not vault.header_path(agent_dir).exists()
        prompt = "Set a vault passphrase" if first_time else "Vault passphrase"

        def _on_passphrase(passphrase: str | None) -> None:
            if not passphrase:
                self._write_sys(f"[{t.text_dim}]Vault: cancelled — mode unchanged.[/{t.text_dim}]")
                return
            try:
                vault.set_mode("vault")
                vault.unlock(passphrase, agent_dir)
            except vault.VaultError as exc:
                vault.set_mode(cur)
                self._write_sys(f"[{t.error}]Vault: {exc}[/{t.error}]")
                return
            self._set_session_mode("vault")
            self._write_sys(
                f"[{t.warning}]Vault: session, logs, Q/A and facts are written "
                f"encrypted (AES-256-GCM) from here on. Files written earlier this "
                f"session stay in the clear, and databases already open keep their "
                f"current file until restart — start with [{t.cmd_color}]--vault"
                f"[/{t.cmd_color}] to seal a session end to end. Lose the "
                f"passphrase and the data is gone.[/{t.warning}]")

        try:
            self.push_screen(self._wt.PassphraseScreen(prompt, confirm=first_time),
                             _on_passphrase)
        except Exception as exc:
            self._write_sys(f"[{t.error}]Vault prompt failed: {exc}[/{t.error}]")

    def _set_session_mode(self, target: str) -> None:
        """Point both the session record and the agent at *target*."""
        if self._session is not None:
            self._session.mode = target
        try:
            self._server._agent.set_session_mode(target)
        except Exception:
            pass

    def _open_session_picker(self, initial_query: str = "") -> None:
        """Push the live session search/picker modal and load the chosen one."""
        t = self._t
        from agent.memory.session import search_sessions

        agent = self._server._agent
        embedder = getattr(agent, "embedder", None)
        semantic_available = embedder is not None

        def _semantic_search(query: str) -> list:
            """Rank past session summaries by embedding similarity."""
            try:
                from pathlib import Path
                from agent.memory.store import MemoryStore
                cfg = agent.config
                agent_dir = Path(cfg.tools.working_dir) / cfg.tools.agent_dir
                db_path = agent_dir / "memory.db"
                if not db_path.exists():
                    return search_sessions(query, limit=20)
                store = MemoryStore(db_path)
                emb = None
                try:
                    emb = embedder.embed_query(query[:2000]) if embedder else None
                except Exception:
                    emb = None
                hits = store.hybrid_search(query, embedding=emb, scope="session_summary", top_k=20)
                from agent.memory.session import list_sessions
                by_id = {s["id"]: s for s in list_sessions()}
                out: list = []
                seen: set = set()
                for h in hits:
                    sid = h.get("source", "")
                    if sid and sid in by_id and sid not in seen:
                        seen.add(sid)
                        out.append(by_id[sid])
                return out or search_sessions(query, limit=20)
            except Exception:
                return search_sessions(query, limit=20)

        def _search(query: str, semantic: bool) -> list:
            if semantic and semantic_available and query.strip():
                return _semantic_search(query)
            return [s for s in search_sessions(query, limit=20) if s.get("message_count", 0) > 0]

        def _on_pick(session_id) -> None:
            if not session_id:
                return
            loaded_session, loaded_msgs = self._server.load_session(session_id)
            if loaded_session is None:
                self._write_sys(f"[{t.warning}]Session '{session_id}' not found.[/{t.warning}]")
            else:
                self._apply_loaded_session(loaded_session, loaded_msgs)

        try:
            screen = self._wt.SessionPickerScreen(
                _search, initial_query=initial_query, semantic_available=semantic_available
            )
            self.push_screen(screen, _on_pick)
        except Exception as exc:
            self._write_sys(f"[{t.error}]Session picker failed: {exc}[/{t.error}]")

    async def _run_analyze_asm(self, arg: str) -> None:
        t = self._t
        from agent.tools.analyze_asm import (
            analyze_asm, get_interrupt_flag, parse_asm_args)

        kwargs, err = parse_asm_args(arg)
        if kwargs is None:
            self._write_sys(f"[{t.warning}]{err}[/{t.warning}]")
            return

        interrupt = get_interrupt_flag()
        interrupt.clear()
        self._write_sys(
            f"[{t.text_dim}]Analyzing {kwargs['path']}…  ESC to interrupt[/{t.text_dim}]")

        def _do_analyze():
            return analyze_asm(**kwargs, _from_user=True)

        loop = asyncio.get_event_loop()
        try:
            result = await loop.run_in_executor(None, _do_analyze)
        except Exception as e:
            self._write_sys(f"[{t.error}]analyze-asm error: {e}[/{t.error}]")
            return

        if "error" in result:
            self._write_sys(f"[{t.error}]{result['error']}[/{t.error}]")
        else:
            self._write_sys(f"[{t.success}]{result.get('message', str(result))}[/{t.success}]")
