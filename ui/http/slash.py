"""Slash commands typed in the browser."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import TYPE_CHECKING

from agent.ui.http.util import _agent_config, _agent_of, _strip_rich
from agent.ui.slash_shared import NEEDS_LOCAL as _NEEDS_LOCAL

if TYPE_CHECKING:
    from agent.ui.http.state import _HttpUI


# Commands the browser cannot run: they act on the terminal itself (tabs,
# wrapping, the readline prompt) or end the process. `_handle_slash` still
# answers them with an explanation — they just have no business being offered
# as completions here.
_TERMINAL_ONLY = frozenset({
    "/a", "/q", "/sparse", "/wrap", "/round-summary", "/exec",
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


def _after_shared_slash(ui: _HttpUI, cmd: str, arg: str, ok, msg: str, pub) -> None:
    """What the page itself has to follow up on after a shared command."""
    if ok is False:
        return
    if cmd in ("/memory", "/mem"):
        # The text answer lands in the transcript for the record; the
        # browser also opens the browser view, which is what was wanted.
        pub({"type": "openview", "view": "memory"})
    elif cmd in ("/incognito", "/private"):
        pub({"type": "mode", "mode": ui.session_mode()})
    elif cmd == "/mode":
        if arg.strip() and not msg.startswith("unknown"):
            ui.publish_mode_pick(chosen=True)
    elif cmd == "/use":
        # `/use local|cloud` (or an alias) is a work-mode pick; `auto` is not.
        from agent.core.simple_select import _ALIASES
        toks = arg.lower().replace("=", " ").split()
        picked = any(_ALIASES.get(t, t) in ("local", "cloud") for t in toks)
        ui.publish_mode_pick(chosen=True if picked and not msg.startswith("unknown") else None)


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

    from agent.ui.slash_shared import SHARED, SlashContext, run_shared_async
    if cmd in SHARED:
        ctx = SlashContext(server, _agent_of(server), ui.session)
        ok, msg = await run_shared_async(cmd, ctx, arg)
        pub({"type": "sys", "error": ok is False, "text": msg})
        _after_shared_slash(ui, cmd, arg, ok, msg, pub)
        return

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
             "  /model switch model        /models roles; enable|disable <entry>; reload; recommend [kind]\n"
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
             "terminal-only: /a /q /sparse /wrap /round-summary /exec /apply /quit\n"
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
    elif cmd == "/model":
        _apply(server.set_model)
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
        if parts and parts[0] == "recommend":
            from agent.ui.slash import handle_models_recommend
            local = _agent_of(server)
            ok, msg = ((False, _NEEDS_LOCAL) if local is None else
                       handle_models_recommend(local.config, " ".join(parts[1:])))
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
    elif cmd in ("/heal", "/introspect", "/diagnose"):
        # "why" shows the evidence without spending a turn on it.
        if arg.strip().lower() in ("why", "show", "status"):
            info = ui.heal_info()
            pub({"type": "sys", "text": info.get("summary", "") + "\n\n"
                 + (info.get("evidence") or "")})
        else:
            res = ui.heal_action({"focus": arg})
            pub({"type": "sys", "error": not res.get("ok"),
                 "text": res.get("summary") or res.get("msg") or ""})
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
                 "/exec", "/apply",
                 "/quit", "/exit", "/q!"):
        pub({"type": "sys", "error": True,
             "text": f"{cmd} is terminal-only — use the terminal UI for it"})
    else:
        pub({"type": "sys", "error": True,
             "text": f"unknown command {cmd} — /help for the list"})
