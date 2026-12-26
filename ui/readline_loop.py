"""Simple readline-based (non-Textual) interactive loop."""
from __future__ import annotations

import asyncio
import logging
import traceback
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape as _rich_escape

from agent.ui.render import _render_context_report, _delatex
from agent.ui.spinner import _run_spinner, _fmt_tps
from agent.ui.colors import _hex_to_ansi, readline_prompt

logger = logging.getLogger(__name__)


def _find_loop_guard_stop(messages: list[dict]) -> str | None:
    """Return the loop-guard stop note from the last assistant message, or None."""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            content = (m.get("content") or "").strip()
            from agent.core import markers
            return content if markers.strip(content).startswith("[loop guard:") else None
    return None

if TYPE_CHECKING:
    from agent.core.agent import Agent
    from agent.config import ThemeConfig
    from agent.core.changeset import Changeset, FileChange
    from agent.ui_server import UIServerProtocol


# ── Changeset display (readline UI) ──────────────────────────────────────────
#
# `core/changeset.py` builds *what* changed; everything here is *how it looks
# on a plain scrollback* — a readline terminal cannot fold, so a round's
# changeset either prints inline at its collected tier (below) or waits for
# `/changes` to pull it up one file at a time. Kept as small, pure,
# module-level functions (not nested in `simple_loop`) so they are testable
# without driving the whole interactive loop.

# Config toggles, the merge and the rollup wording all live in core/changeset.py
# — three UIs render them and must agree — and are re-exported here so callers
# (and tests) that already import them from the readline module keep working.
from agent.core.changeset import (  # noqa: E402
    changeset_enabled,
    merge_changesets,
    rollup_line,
    session_rollup,
    session_rollup_enabled,
)


def format_changeset_block(cs: "Changeset | None", theme, *, tier: str | None = None) -> list[str]:
    """Rich-markup lines for the end-of-round block, colored to match the rest
    of the readline UI: dim for the summary, warning color for a foreign-edit
    note. Empty when there is nothing to show."""
    from agent.core.changeset import render_text
    if not cs:
        return []
    out = []
    for line in render_text(cs, tier=tier):
        color = theme.warning if line.lstrip().startswith("!") else theme.text_dim
        out.append(f"[{color}]{_rich_escape(line)}[/{color}]")
    return out


def format_changeset_file_list(cs: "Changeset | None", theme) -> list[str]:
    """Numbered file rows (1-based) so ``/changes <n>`` can address one of them."""
    if not cs:
        return []
    lines = [f"[{theme.text_dim}]{_rich_escape(cs.headline())}[/{theme.text_dim}]"]
    for i, f in enumerate(cs.files, 1):
        mark = {"added": "+", "deleted": "-"}.get(f.status, "~")
        stat = "binary" if f.binary else f"+{f.added:,} -{f.removed:,}"
        row = f"  {i}. {mark} {f.path}  {stat}"
        lines.append(f"[{theme.text_dim}]{_rich_escape(row)}[/{theme.text_dim}]")
        note = f.note()
        if note:
            lines.append(f"[{theme.warning}]{_rich_escape('       ! ' + note)}[/{theme.warning}]")
    return lines


def format_changeset_file_diff(
    cs: "Changeset | None", index: int, spill_dir=None
) -> tuple[bool, list[str]]:
    """(ok, lines) for ``/changes <n>``. ``ok`` is False for an out-of-range or
    empty changeset; ``lines`` is then a single helpful message."""
    if not cs or not cs.files:
        return False, ["No changeset available yet — nothing changed last round."]
    if index < 1 or index > len(cs.files):
        return False, [f"No file #{index} — pick 1-{len(cs.files)} (see /changes)."]
    from agent.core.changeset import load_diff
    f = cs.files[index - 1]
    lines = [f"{f.path}  +{f.added} -{f.removed}"]
    note = f.note()
    if note:
        lines.append(f"! {note}")
    if f.binary:
        lines.append("(binary file, no diff)")
        return True, lines
    diff = load_diff(f, spill_dir)
    if diff is None:
        lines.append("(diff not available)")
    else:
        lines.extend(diff.rstrip("\n").splitlines())
    return True, lines


def changeset_spill_dir(session, cs: "Changeset | None"):
    """Where this round's oversized diffs were spilled, mirroring
    ``Agent._changeset_spill_dir`` (private to core/agent.py, so recomputed
    here rather than reached into)."""
    if session is None or cs is None:
        return None
    try:
        from agent.memory.session import get_session_full_dir
        return Path(get_session_full_dir(session.id)) / "changesets" / str(cs.turn_id)
    except Exception:
        return None


def _make_help_text(theme: "ThemeConfig") -> str:  # type: ignore[name-defined]
    c = theme.cmd_color
    return f"""
[bold]Slash commands[/bold]

  [{c}]/help[/{c}]               show this message
  [{c}]/compact[/{c}]            summarise old messages to free context space
  [{c}]/continue[/{c}] (or [{c}]continue[/{c}], Ctrl+R)  resume after iteration cap / truncation
  [{c}]/tokens[/{c}]             show token usage breakdown
  [{c}]/perf[/{c}]               session performance: LLM vs tool time + slowest tools
  [{c}]/modelcalls[/{c}] [{c}]/mc[/{c}]      model calls this session by cost tier; 'detail' adds role × model table
  [{c}]/who[/{c}]                 list other agents active on this worktree
  [{c}]/clear[/{c}]              clear the screen
  [{c}]/reset[/{c}]              drop conversation history (keep system prompt)
  [{c}]/save [name][/{c}]        save session under a name (default: current)
  [{c}]/load <name>[/{c}]        load a saved session into the current conversation
  [{c}]/resume [query][/{c}]     search past sessions and pick one to load
  [{c}]/sessions [N|all][/{c}]   list saved sessions (oldest→newest, default 20)
  [{c}]/tools[/{c}]              list available tools
  [{c}]/skills [show|history|rm <name>][/{c}]  manage saved skills
  [{c}]/commands[/{c}] ([{c}]/cmds[/{c}])       list project ':name' prompt-template commands
  [{c}]/checkpoint [new|rollback <id>][/{c}]  restore point across all files
  [{c}]/schedule[/{c}] [add <spec> :: <prompt> [:: <name>] | rm | on/off | runs | run]  cron-like scheduled jobs (alias [{c}]/sched[/{c}])
  [{c}]/watch[/{c}] [add <file|url|cmd|pid> <target> :: <prompt> [:: <name>] | rm | on/off]  event-triggered prompts
  [{c}]/credpool[/{c}] [list | add <service> <domain> <username> <password> | remove <service>]  authenticated internet accounts (alias [{c}]/creds[/{c}])
  [{c}]/memory[/{c}] [index | notes [n]]  memory tiers + index overview (alias [{c}]/mem[/{c}])
  [{c}]/mcp[/{c}]                MCP server status + tools
  [{c}]/remote[/{c}] [status | revoke [name] | check [name]]  SSH lab hosts
  [{c}]/speech[/{c}]             speech-to-text input status
  [{c}]/security[/{c}] [scan|diff|triage|selfaudit|report|baseline|airgap|integrity|weights|sbom|taint|evolve|knowledge|verify|full|review] [path]  local security audit
  [{c}]/exec <command>[/{c}]      run an OS command and show output
  [{c}]/changes [n|session][/{c}]  last round's changed files; n=diff for file n; session=running rollup
  [{c}]/apply [file][/{c}]       write last code block to file (bypass tool calling)
  [{c}]/undo [file][/{c}]        restore last pre-write snapshot of a file
  [{c}]/export [file][/{c}]      export conversation as markdown
  [{c}]/q[/{c}] · [{c}]/a[/{c}] · [{c}]/sparse[/{c}]    switch to Q / A / sparse tab  (click a line → jump to turn)
  [{c}]/analyze-asm <file>[/{c}]  LLM-driven assembly analysis and summarization
                       options: --resume  --force  --levels N
  [{c}]/think [level][/{c}]       thinking effort: off|low|normal|high|max ('-' resets)
  [{c}]/autonomy [level][/{c}]    autonomy: 0.0–1.0 (or %) or supervised|explain|balanced|brisk|autopilot ('-' resets)
  [{c}]/mode [name][/{c}]         model-mode: local-only|free-cloud|free-hybrid|paid-cloud|manual|any
  [{c}]/effort [level][/{c}]       per-turn model effort: quick|smart|deep (power ladder)
  [{c}]/temperature [v][/{c}]     sampling temperature 0.0–2.0 (alias [{c}]/temp[/{c}]; '-' resets)
  [{c}]/max_tokens [args][/{c}]   set tokens: <n> | out <n> | in <n> | default
  [{c}]/context[/{c}] ([{c}]/ctx[/{c}], [{c}]/legend[/{c}])  context breakdown grid + color/marker key
  [{c}]/unlimited[/{c}] ([{c}]/nomax[/{c}])  toggle unlimited iterations (no iter cap)
  [{c}]/goal [text | $cmd | clear][/{c}]  set completion goal; agent runs until achieved
  [{c}]/bg [kill <id>|kill all][/{c}]  list/kill background jobs (QA summary, compaction, sched)
  [{c}]/loop [30s|5m] [xN] <prompt>[/{c}]  repeat prompt in this session until /loop stop
                       Ctrl+C while running: stop after current iteration (Ctrl+C again = cancel)

[dim]Ctrl+D or Ctrl+Q to quit[/dim]
"""


def _token_bar(used: int, ctx: int, bar_len: int = 20) -> str:
    pct = used / ctx if ctx else 0
    # Clamp to the bar width so an over-budget context (used > ctx) doesn't
    # render more than bar_len blocks and a negative-length empty segment.
    filled = max(0, min(bar_len, int(pct * bar_len)))
    color = "red" if pct > 0.85 else ("yellow" if pct > 0.65 else "green")
    bar = f"[{color}]{'█' * filled}{'░' * (bar_len - filled)}[/]"
    return f"[dim]tokens {used}/{ctx}[/dim] {bar}"



async def simple_loop(agent: "Agent", session=None, server: "UIServerProtocol | None" = None):
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.markup import escape as _escape
    import readline  # enables arrow keys / history on Linux

    from agent.ui_server import build_ui_server
    if server is None:
        server = build_ui_server(agent)

    _ui_cfg = server.get_ui_config()
    _llm_cfg = server.get_llm_info()
    t = _ui_cfg["theme"]
    console = Console()

    if session is not None:
        server.set_session_id(session.id)

    # Open notify channels now (loop is running) so inbound answers/voice arrive
    # before the agent's first outbound notice.
    _start_notify = getattr(server, "start_notify", None)
    if _start_notify is not None:
        _start_notify()

    # Patched-tilix scrollback folds around each round (opt-in; see ui/term_folds.py).
    import sys as _sys
    _tilix_folds = bool(_ui_cfg.get("tilix_folds", False)) and _sys.stdout.isatty()
    _fold_seq = 0
    _open_fold: "str | None" = None

    prompt_esc = readline_prompt(_hex_to_ansi(t.prompt), ">") + " "
    console.print(
        f"[bold {t.agent_color}]local-code-agent[/bold {t.agent_color}]  [dim]{_llm_cfg['model']}  {_llm_cfg['ctx_window']} ctx[/dim]"
    )
    console.print(
        f"[{t.text_dim}]/help /compact /tokens /reset /tools /exec /apply /save /sessions  ·  Ctrl+D to quit[/{t.text_dim}]\n"
    )

    from agent.core.prompt_loop import PromptLoop
    p_loop = PromptLoop()
    loop_feed: str | None = None   # next /loop iteration's prompt

    _last_changeset = None          # core.changeset.Changeset for the last round
    _session_changesets: list = []  # every round's changeset so far, for /changes session

    while True:
        if loop_feed is not None:
            user_input = loop_feed
            loop_feed = None
            console.print(
                f"[{t.text_dim}]↻ loop iteration {p_loop.done + 1}: "
                f"{user_input[:80]}[/{t.text_dim}]"
            )
        else:
            try:
                user_input = input(prompt_esc).strip()
            except (EOFError, KeyboardInterrupt):
                pending = server.pending_background_count()
                if pending:
                    console.print(
                        f"\n[{t.warning}]Finishing {pending} summary task(s)… "
                        f"Ctrl+C again to force exit.[/{t.warning}]"
                    )
                    try:
                        await server.wait_background(timeout=30.0)
                    except KeyboardInterrupt:
                        server.cancel_background()
                console.print(f"[{t.text_dim}]Bye.[/{t.text_dim}]")
                break

        if not user_input:
            continue

        # ── Project commands (:name → prompt template) ──────────────────────
        if user_input.startswith(":"):
            from agent.project_commands import ProjectCommandLoader, list_commands_text

            _loader = ProjectCommandLoader(agent.config)
            _cparts = user_input[1:].split(None, 1)
            _cname = _cparts[0] if _cparts else ""
            _carg = _cparts[1] if len(_cparts) > 1 else ""
            if not _cname:
                console.print(list_commands_text(agent.config))
                continue
            _expanded = _loader.expand(_cname, _carg)
            if _expanded is None:
                console.print(f"[yellow]Unknown project command ':{_cname}'.[/yellow]")
                console.print(list_commands_text(agent.config))
                continue
            # Reassign and fall through to the normal-message path. The slash
            # branch below is `elif`, so an expanded template is never re-parsed
            # as a slash command even if its body begins with '/'.
            user_input = _expanded

        # ── Slash commands ──────────────────────────────────────────────────
        elif user_input.startswith("/"):
            parts = user_input.split(None, 1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd == "/help":
                console.print(_make_help_text(t))

            elif cmd == "/tokens":
                used = server.token_estimate()
                console.print(_token_bar(used, server.get_llm_info()["ctx_window"]))
                console.print(f"  [dim]{server.message_count()} messages in context[/dim]")

            elif cmd == "/compact":
                before = server.token_estimate()
                console.print("[dim]Compacting…[/dim]")
                try:
                    await server.compact_messages()
                    after = server.token_estimate()
                    console.print(
                        f"[green]Compacted.[/green] {before} → {after} tokens  "
                        f"({server.message_count()} messages)"
                    )
                except Exception as e:
                    console.print(f"[red]Compact failed: {e}[/red]")

            elif cmd == "/clear":
                console.clear()

            elif cmd == "/reset":
                server.reset_messages()
                console.print("[dim]Conversation history cleared.[/dim]")

            elif cmd == "/save":
                if session is not None:
                    if arg.strip():
                        from agent.memory.session import _sanitize_short_name
                        session.short_name = _sanitize_short_name(arg.strip())
                        session.name = arg.strip()
                    server.save_session(session)
                    label = session.short_name or session.id
                    console.print(f"[dim]Saved session '{label}'.[/dim]")
                else:
                    console.print("[yellow]No active session.[/yellow]")

            elif cmd == "/load":
                if not arg.strip():
                    console.print(
                        "[yellow]Usage: /load <session-id-or-short-name>[/yellow]"
                    )
                else:
                    loaded_session, loaded_msgs = server.load_session(arg.strip())
                    if loaded_session is None:
                        console.print(
                            f"[yellow]Session '{arg.strip()}' not found.[/yellow]"
                        )
                    else:
                        server.set_messages(loaded_msgs)
                        session = loaded_session
                        try:
                            agent.session = session
                        except Exception:
                            pass
                        label = session.short_name or session.id
                        console.print(
                            f"[dim]Loaded session '{label}' ({len(loaded_msgs)} messages).[/dim]"
                        )
                        visible = [m for m in loaded_msgs if m.get("role") in ("user", "assistant") and m.get("content")]
                        for m in visible[-4:]:
                            role_label = "You" if m["role"] == "user" else "Agent"
                            snippet = str(m["content"])[:120].replace("\n", " ")
                            console.print(f"[dim]  {role_label}: {snippet}[/dim]")
                        console.print("[dim]─── resumed ───[/dim]")
                        _loop_guard_note = _find_loop_guard_stop(loaded_msgs)
                        if _loop_guard_note:
                            console.print(
                                "[yellow]Note: session ended with loop-guard stop — "
                                "type a message to redirect (e.g. 're-read the file and retry').[/yellow]"
                            )
                            console.print(f"[dim]  {_loop_guard_note[:200]}[/dim]")

            elif cmd == "/sessions":
                from agent.memory.session import list_sessions
                import datetime

                default_cap = getattr(agent.config.agent, "sessions_list_default", 20)
                a = arg.strip().lower()
                if a in ("all", "*"):
                    cap = None
                elif a.isdigit():
                    cap = int(a)
                else:
                    cap = default_cap
                # Oldest → newest, capped (keep the most recent when limiting).
                rows = [s for s in list_sessions(oldest_first=True) if s.get("message_count", 0) > 0]
                if cap is not None and len(rows) > cap:
                    hidden = len(rows) - cap
                    rows = rows[-cap:]
                    console.print(f"[dim]… {hidden} older session(s) hidden — /sessions all to show.[/dim]")
                for s in rows:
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
                    name_part = (
                        f"  [dim]{s.get('name', '')}[/dim]" if s.get("name") else ""
                    )
                    cls = s.get("classification") or ""
                    cls_part = f"  [magenta]{cls}[/magenta]" if cls else ""
                    console.print(
                        f"  [cyan]{label}[/cyan]{name_part}{cls_part}  {s['message_count']} msgs  [dim]{ts}[/dim]"
                    )

            elif cmd in ("/resume", "/session"):
                from agent.memory.session import search_sessions
                import datetime

                results = search_sessions(arg.strip(), limit=20)
                results = [s for s in results if s.get("message_count", 0) > 0]
                if not results:
                    console.print("[yellow]No matching sessions.[/yellow]")
                else:
                    console.print(f"[dim]Matches for '{arg.strip()}':[/dim]" if arg.strip() else "[dim]Recent sessions:[/dim]")
                    for i, s in enumerate(results, 1):
                        label = s.get("name") or s.get("short_name") or s["id"]
                        cls = s.get("classification") or ""
                        cls_part = f" [magenta]{cls}[/magenta]" if cls else ""
                        console.print(f"  [cyan]{i:2}[/cyan]. {label}{cls_part}  [dim]{s['id']}  {s['message_count']} msgs[/dim]")
                    try:
                        pick = input("Load # (or id, blank to cancel): ").strip()
                    except (EOFError, KeyboardInterrupt):
                        pick = ""
                    if pick:
                        target = None
                        if pick.isdigit() and 1 <= int(pick) <= len(results):
                            target = results[int(pick) - 1]["id"]
                        else:
                            target = pick
                        loaded_session, loaded_msgs = server.load_session(target)
                        if loaded_session is None:
                            console.print(f"[yellow]Session '{target}' not found.[/yellow]")
                        else:
                            server.set_messages(loaded_msgs)
                            session = loaded_session
                            try:
                                agent.session = session
                            except Exception:
                                pass
                            label = session.name or session.short_name or session.id
                            console.print(f"[dim]Loaded session '{label}' ({len(loaded_msgs)} messages).[/dim]")

            elif cmd == "/tools":
                from agent.tools import get_schemas

                for schema in get_schemas():
                    fn = schema["function"]
                    console.print(
                        f"  [cyan]{fn['name']}[/cyan]  [dim]{fn.get('description', '')[:60]}[/dim]"
                    )

            elif cmd == "/skills":
                from agent.skills import run_skills_command
                console.print(run_skills_command(agent.config, arg))

            elif cmd in ("/commands", "/cmds"):
                from agent.project_commands import list_commands_text
                console.print(list_commands_text(agent.config))

            elif cmd in ("/checkpoint", "/cp"):
                from agent.core.checkpoint import run_checkpoint_command
                console.print(run_checkpoint_command(arg))

            elif cmd in ("/schedule", "/sched"):
                from agent.core.scheduler import run_schedule_command
                console.print(run_schedule_command(agent.config, arg))

            elif cmd == "/watch":
                from agent.core.scheduler import run_watch_command
                console.print(run_watch_command(agent.config, arg))

            elif cmd in ("/memory", "/mem"):
                from agent.memory.overview import run_memory_command
                console.print(run_memory_command(
                    agent.config, arg,
                    session_id=getattr(session, "id", "") if session else "",
                    mode=getattr(session, "mode", "") if session else ""))

            elif cmd == "/mcp":
                from agent.mcp import run_mcp_command
                console.print(run_mcp_command(agent.config, arg))

            elif cmd == "/remote":
                from agent.tools.remote import run_remote_command
                console.print(run_remote_command(agent.config, arg), markup=False)

            elif cmd == "/sandbox":
                from agent.security.sandbox_status import run_sandbox_command
                console.print(run_sandbox_command(agent.config, arg), markup=False)

            elif cmd == "/classify":
                from agent.classify import run_classify_command
                console.print(run_classify_command(agent.config, arg), markup=False)

            elif cmd == "/tokwatch":
                from agent.core.token_watch_calib import run_tokwatch_command
                console.print(run_tokwatch_command(agent.config, arg,
                                                   session.id if session is not None else ""),
                              markup=False)

            elif cmd == "/speech":
                from agent.speech import run_speech_command
                console.print(run_speech_command(agent.config, arg))

            elif cmd in ("/perf", "/timing"):
                from agent.metrics.turn_metrics import run_perf_command, run_perf_all_command
                if arg.strip().lower() == "all":
                    console.print(run_perf_all_command())
                else:
                    _sl = getattr(agent, "_side_log", None)
                    _dir = getattr(_sl, "session_dir", None) if _sl is not None else None
                    console.print(run_perf_command(
                        _dir, getattr(agent, "_model_entry_name", None)))

            elif cmd in ("/modelcalls", "/mc"):
                from agent.metrics.model_calls import run_modelcalls_command
                console.print(run_modelcalls_command(arg))

            elif cmd in ("/who", "/agents"):
                from agent import coord as _coord
                console.print(_coord.summary(agent.config.tools.working_dir))

            elif cmd in ("/security", "/sec", "/audit"):
                from agent.security.secaudit import run_security_command, _security_start_banner
                _parts = arg.strip().split()
                _sub = _parts[0].lower() if _parts else ""
                if _sub in ("review", "triage", "verify", "full"):
                    console.print(f"[dim]{_security_start_banner(agent.config, _parts)}[/dim]")
                if _sub == "review":
                    from agent.security.review import run_review_command
                    _rest = arg.strip()[len("review"):].strip()
                    console.print(run_review_command(
                        agent.config, _rest,
                        lambda m: console.print(f"[dim]{m}[/dim]")))
                else:
                    console.print(run_security_command(agent.config, arg))

            elif cmd in ("/credpool", "/creds"):
                from agent.security.credpool import run_credpool_command
                console.print(run_credpool_command(agent.config, arg))

            elif cmd in ("/permissions", "/perms"):
                from agent.security.permissions import run_permissions_command
                console.print(run_permissions_command(agent.config, arg))

            elif cmd == "/hooks":
                from agent.security.hook_trust import run_hooks_command
                console.print(run_hooks_command(agent.config, arg))

            elif cmd == "/models":
                from agent.ui.slash import _render_models_table, handle_models_toggle
                toggled = handle_models_toggle(agent.config, arg, agent)
                if toggled is not None:
                    ok, msg = toggled
                    from rich.markup import escape as _rich_escape
                    console.print(f"[{'green' if ok else 'yellow'}]{_rich_escape(msg)}[/]")
                else:
                    console.print(_render_models_table(agent.config))

            elif cmd == "/apply":
                from agent.core.history_ops import extract_last_code_block
                from agent.tools.files import write_file

                result = extract_last_code_block(server.get_messages())
                if not result:
                    console.print(
                        "[yellow]No code block found in recent messages.[/yellow]"
                    )
                else:
                    fname, code = result
                    target = arg.strip() or fname
                    console.print(f"[dim]Writing to {target}:[/dim]")
                    console.print(
                        f"[dim]{code[:200]}{'…' if len(code) > 200 else ''}[/dim]"
                    )
                    confirm = input("Apply? [Y/n]: ").strip().lower()
                    if confirm in ("", "y", "yes"):
                        r = write_file(target, code)
                        if "error" in r:
                            console.print(f"[red]{r['error']}[/red]")
                        else:
                            console.print(f"[green]Written to {target}[/green]")

            elif cmd == "/undo":
                from agent.tools.files import undo_file, undo_candidates

                target = arg.strip()
                if not target:
                    candidates = undo_candidates()
                    if not candidates:
                        console.print("[yellow]Nothing to undo.[/yellow]")
                    else:
                        console.print("Undo candidates: " + ", ".join(candidates))
                        console.print("[dim]Usage: /undo <file>[/dim]")
                else:
                    r = undo_file(target)
                    if "error" in r:
                        console.print(f"[red]{r['error']}[/red]")
                    else:
                        console.print(f"[green]Restored {target}[/green]")

            elif cmd == "/changes":
                if not changeset_enabled(agent.config):
                    console.print(
                        f"[{t.warning}]Changeset summaries are off "
                        f"(config.ui.changeset.enabled = false).[/{t.warning}]"
                    )
                else:
                    a = arg.strip()
                    if not a:
                        lines = format_changeset_file_list(_last_changeset, t)
                        if not lines:
                            hint = ("" if not _session_changesets
                                    else "  Use /changes session for the whole session.")
                            console.print(
                                f"[{t.text_dim}]Nothing changed in the last round.{hint}"
                                f"[/{t.text_dim}]")
                        else:
                            for line in lines:
                                console.print(line)
                    elif a.lower() == "session":
                        if not session_rollup_enabled(agent.config):
                            console.print(
                                f"[{t.warning}]Session rollup is off "
                                f"(config.ui.changeset.session_rollup = false).[/{t.warning}]"
                            )
                        else:
                            # QA log first, live rounds second: a resumed
                            # session then rolls up the whole session rather
                            # than only the rounds since it was reloaded.
                            sid = getattr(session, "id", "") if session else ""
                            rollup = session_rollup(sid, _session_changesets)
                            lines = format_changeset_file_list(rollup, t)
                            if not lines:
                                console.print(f"[{t.text_dim}]Nothing changed yet this session.[/{t.text_dim}]")
                            else:
                                for line in lines:
                                    console.print(line)
                    elif a.lstrip("-").isdigit():
                        ok, dlines = format_changeset_file_diff(
                            _last_changeset, int(a), changeset_spill_dir(session, _last_changeset)
                        )
                        if not ok:
                            console.print(f"[{t.warning}]{dlines[0]}[/{t.warning}]")
                        else:
                            for line in dlines:
                                console.print(f"[{t.text_dim}]{_escape(line)}[/{t.text_dim}]")
                    else:
                        console.print(f"[{t.warning}]Usage: /changes [n|session][/{t.warning}]")

            elif cmd == "/exec":
                if not arg.strip():
                    console.print("[yellow]Usage: /exec <command>[/yellow]")
                else:
                    from agent.tools.shell import run_shell_line

                    console.print(f"[dim]$ {arg.strip()}[/dim]")
                    result = run_shell_line(arg.strip())
                    if result.get("stdout"):
                        console.print(result["stdout"].rstrip())
                    if result.get("stderr"):
                        console.print(f"[yellow]{result['stderr'].rstrip()}[/yellow]")
                    rc = result.get("returncode", 0)
                    if rc != 0:
                        console.print(f"[red]exit code {rc}[/red]")
                    elif result.get("error"):
                        console.print(f"[red]{result['error']}[/red]")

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
                    # skip tool result messages (role == "tool")
                md_text = "\n---\n".join(lines)
                _session_label = (
                    (session.short_name or session.id) if session else "session"
                )
                target = arg.strip() or f"{_session_label}.md"
                Path(target).write_text(md_text, encoding="utf-8")
                console.print(f"[dim]Exported to {target} ({len(lines)} turns).[/dim]")

            elif cmd == "/analyze-asm":
                from agent.tools.analyze_asm import (
                    analyze_asm, get_interrupt_flag, parse_asm_args)

                kwargs, err = parse_asm_args(arg)
                if kwargs is None:
                    console.print(f"[yellow]{err}[/yellow]")
                else:
                    interrupt = get_interrupt_flag()
                    interrupt.clear()
                    console.print(
                        f"[dim]Analyzing {kwargs['path']}… (Ctrl+C to interrupt)[/dim]"
                    )
                    try:
                        loop = asyncio.get_event_loop()
                        result = await loop.run_in_executor(
                            None, lambda: analyze_asm(**kwargs, _from_user=True)
                        )
                        if "error" in result:
                            console.print(f"[red]{result['error']}[/red]")
                        else:
                            console.print(
                                f"[green]{result.get('message', str(result))}[/green]"
                            )
                    except KeyboardInterrupt:
                        interrupt.set()
                        console.print("[yellow]Interrupted.[/yellow]")
                    except Exception as e:
                        console.print(f"[red]analyze-asm error: {e}[/red]")

            elif cmd == "/fastweb":
                ok, msg = server.set_fast_web(arg)
                console.print(f"[{'green' if ok else 'yellow'}]{msg}[/]")

            elif cmd == "/think":
                ok, msg = server.set_think_level(arg)
                console.print(f"[{'green' if ok else 'yellow'}]{msg}[/]")

            elif cmd in ("/autonomy", "/auto", "/verbose"):
                ok, msg = server.set_autonomy(arg)
                console.print(f"[{'green' if ok else 'yellow'}]{msg}[/]")

            elif cmd == "/mode":
                from agent.core.model_mode import run_mode_command
                console.print(run_mode_command(agent.config, arg))

            elif cmd == "/use":
                from agent.core.simple_select import run_use_command
                console.print(run_use_command(agent.config, arg), markup=False)

            elif cmd == "/effort":
                from agent.core.model_tier import run_effort_command
                console.print(run_effort_command(agent.config, arg))

            elif cmd in ("/temperature", "/temp"):
                ok, msg = server.set_temperature(arg)
                console.print(f"[{'green' if ok else 'yellow'}]{msg}[/]")

            elif cmd == "/notify":
                ok, msg = server.set_notify(arg)
                console.print(f"[{'green' if ok else 'yellow'}]{msg}[/]")

            elif cmd in ("/max_tokens", "/maxtokens"):
                ok, msg = server.set_max_tokens(arg)
                console.print(f"[{'green' if ok else 'yellow'}]{msg}[/]")

            elif cmd == "/model":
                ok, msg = server.set_model(arg)
                for line in msg.splitlines():
                    console.print(f"[{'green' if ok else 'yellow'}]{line}[/]")

            elif cmd in ("/context", "/ctx", "/legend"):
                console.print(_render_context_report(server, t))

            elif cmd in ("/bg", "/background"):
                from agent.ui.slash import _apply_bg
                ok, msg = _apply_bg(arg)
                for line in msg.splitlines():
                    console.print(f"[{'green' if ok else 'yellow'}]{line}[/]")

            elif cmd == "/loop":
                from agent.core.prompt_loop import parse_loop_args
                action, params = parse_loop_args(arg)
                if action == "status":
                    console.print(f"[{t.text_dim}]{p_loop.status_line()}[/{t.text_dim}]")
                elif action == "stop":
                    was = p_loop.active
                    p_loop.stop()
                    loop_feed = None
                    console.print(
                        f"[green]loop stopped after {p_loop.done} iteration(s).[/green]"
                        if was else "[yellow]no loop running.[/yellow]")
                elif action == "error":
                    console.print(f"[yellow]{params['msg']}[/yellow]")
                else:
                    p_loop.start(params["prompt"], params["interval"], params["limit"])
                    iv = (f"every {int(params['interval'])}s" if params["interval"]
                          else "back-to-back")
                    lim = f", max {params['limit']}" if params["limit"] else ""
                    console.print(
                        f"[green]loop started ({iv}{lim}). Ctrl+C during wait or "
                        f"/loop stop to end.[/green]")
                    loop_feed = p_loop.prompt

            elif cmd == "/goal":
                from agent.ui.slash import _apply_goal
                ok, msg = _apply_goal(server._agent, arg)
                for line in msg.splitlines():
                    console.print(f"[{'green' if ok else 'yellow'}]{line}[/]")

            elif cmd == "/idea":
                from agent.ui.slash_ideas import _apply_idea
                ok, msg = _apply_idea(agent, arg)
                for line in msg.splitlines():
                    console.print(f"[{'green' if ok else 'yellow'}]{line}[/]")

            elif cmd == "/ideas":
                from agent.ui.slash_ideas import _apply_ideas
                ok, msg = _apply_ideas(agent, arg)
                for line in msg.splitlines():
                    console.print(f"[{'green' if ok else 'yellow'}]{line}[/]")

            elif cmd in ("/quit", "/exit", "/q!"):
                console.print(f"[{t.text_dim}]Bye.[/{t.text_dim}]")
                return

            else:
                console.print(
                    f"[yellow]Unknown command '{cmd}'. Type /help for a list.[/yellow]"
                )

            continue

        # ── Normal message ──────────────────────────────────────────────────
        import sys

        import os as _os
        import json as _json

        _bell_enabled = _ui_cfg.get("bell_on_input_request", True)
        _title_mode = _ui_cfg.get("terminal_title", "auto")
        _title_icon = _ui_cfg.get("terminal_title_icon", "🌟")
        _title_session_mode = _ui_cfg.get("terminal_title_session", "name")

        def _session_suffix() -> str:
            if _title_session_mode == "off" or session is None:
                return ""
            if _title_session_mode == "name":
                part = session.short_name or session.id
            elif _title_session_mode == "id":
                part = session.id
            else:
                part = f"{session.short_name} ({session.id})" if session.short_name else session.id
            return f" [{part}]"

        def _set_term_title(title: str) -> None:
            if _title_mode == "off":
                return
            sys.stdout.write(f"\033]0;{title}\007")
            sys.stdout.flush()

        _set_term_title(f"{_title_icon} agent — working{_session_suffix()}")

        if _tilix_folds:
            from agent.ui import term_folds
            if _open_fold is not None:
                # Previous round left open (e.g. Ctrl-C mid-turn) — close it.
                term_folds.fold_end(_open_fold, summary="interrupted", status="warning")
            _fold_seq += 1
            _open_fold = f"agent-turn-{_fold_seq}"
            term_folds.fold_start(_open_fold, title=user_input, group="agent-rounds")

        verbose = _os.environ.get("AGENT_VERBOSE", "").lower() in ("1", "true", "yes")

        tool_results: list[str] = []
        streaming_tokens: list[str] = []
        reasoning_active: list[bool] = [False]
        _spinner_status: list[str] = ["thinking…"]
        _spinner_stop = asyncio.Event()
        _spinner_task = asyncio.create_task(
            _run_spinner(_spinner_status, _spinner_stop, server=server)
        )

        def _clear_spinner() -> None:
            _spinner_stop.set()
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()

        def _args_preview(args_str: str) -> str:
            try:
                args = _json.loads(args_str) if isinstance(args_str, str) else (args_str or {})
                if not isinstance(args, dict):
                    return ""
                return ", ".join(
                    f"{k}={repr(v)[:40]}" for k, v in list(args.items())[:2]
                )
            except Exception:
                return ""

        def on_tool(name: str, args_str: str) -> None:
            _clear_spinner()
            if streaming_tokens:
                console.print()
                streaming_tokens.clear()
            if reasoning_active[0]:
                console.print()
                reasoning_active[0] = False
            preview = _args_preview(args_str)
            suffix = f"[{t.text_dim}]({_escape(preview)})[/{t.text_dim}]" if preview else ""
            from agent.ui.render import tool_icon as _ti
            console.print(f"  [{t.tool_color}]{_ti(name)} {_escape(name)}[/{t.tool_color}] {suffix}")
            tool_results.append(name)

        def on_tool_result(name: str, ok: bool) -> None:
            mark = f"[{t.success}]✓[/{t.success}]" if ok else f"[{t.error}]✗[/{t.error}]"
            console.print(f"    {mark} [{t.text_dim}]{name}[/{t.text_dim}]")

        def on_progress(done: int, limit: int) -> None:
            _spinner_status[0] = f"iter {done}/{limit}…"

        def on_injected_message(kind: str, text: str) -> None:
            """A note the turn wrote into history — shown here because the
            resumed session shows it, and a verify failure the user never saw
            makes a finished-looking turn a lie."""
            _clear_spinner()
            if streaming_tokens:
                console.print()
                streaming_tokens.clear()
            console.print(f"  [{t.text_dim}]⚙ {kind}[/{t.text_dim}]")
            for line in (text or "").splitlines() or [""]:
                console.print(f"  [{t.text_dim}]{line}[/{t.text_dim}]")

        def on_phase(label: str, detail: str = "") -> None:
            _clear_spinner()
            if streaming_tokens:
                console.print()
                streaming_tokens.clear()
            if reasoning_active[0]:
                console.print()
                reasoning_active[0] = False
            msg = f"  [{t.text_dim}]• {label}"
            if detail:
                msg += f": {detail}"
            msg += f"[/{t.text_dim}]"
            console.print(msg)
            _spinner_status[0] = f"{label}…"

        def on_reasoning(tok: str) -> None:
            if not verbose:
                return
            if not reasoning_active[0]:
                _clear_spinner()
                if streaming_tokens:
                    console.print()
                    streaming_tokens.clear()
                sys.stdout.write(f"\033[2m  ◦ ")
                reasoning_active[0] = True
            sys.stdout.write(tok)
            sys.stdout.flush()

        def on_token(token: str) -> None:
            if reasoning_active[0]:
                sys.stdout.write("\033[0m\n")
                sys.stdout.flush()
                reasoning_active[0] = False
            if not streaming_tokens:
                # First token — stop spinner and clear its line
                _spinner_stop.set()
                sys.stdout.write("\r\033[K")
                sys.stdout.flush()
            streaming_tokens.append(token)
            console.print(token, end="", highlight=False)

        def _on_user_message() -> None:
            if session is not None:
                server.save_session(session)

        # Parallel tool calls ask at the same time, and there is one terminal:
        # without the lock an answer could go to the other question.
        _ask_lock = asyncio.Lock()

        async def _on_permission_ask(question: str, options: list) -> str:
            async with _ask_lock:
                return await _ask_permission(question, options)

        async def _ask_permission(question: str, options: list) -> str:
            """Permission prompt — same pause-spinner/ask/resume idiom as the
            loop guard. Anything unparseable answers Deny: fail closed."""
            _spinner_stop.set()
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            for line in question.splitlines():
                console.print(f"[{t.warning}]{line}[/{t.warning}]")
            menu = "  ".join(f"[{i}] {o}" for i, o in enumerate(options, 1))
            console.print(f"  {menu}")
            loop = asyncio.get_running_loop()
            try:
                answer = await loop.run_in_executor(
                    None, lambda: input(f"  Choose [1-{len(options)}, default deny]: ").strip()
                )
            except (EOFError, KeyboardInterrupt):
                return "Deny"
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return options[int(answer) - 1]
            return "Deny"

        from agent.security import permissions as _permissions
        _permissions.set_asker(_on_permission_ask)

        async def _on_loop_detected(summary: str, count: int) -> bool:
            # Pause spinner output, ask user, resume.
            _spinner_stop.set()
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            console.print(
                f"[{t.warning}]⚠ loop guard: repeated tool calls ({summary}).[/{t.warning}]"
            )
            loop = asyncio.get_running_loop()
            try:
                answer = await loop.run_in_executor(
                    None, lambda: input("  Continue anyway? [y/N] ").strip().lower()
                )
            except (EOFError, KeyboardInterrupt):
                answer = ""
            return answer in ("y", "yes")

        try:
            response = await server.chat(
                user_input,
                session_id=session.id if session else "",
                on_tool_call=on_tool,
                on_tool_result=on_tool_result,
                on_token=on_token,
                on_user_message=_on_user_message,
                on_loop_detected=_on_loop_detected,
                on_progress=on_progress,
                on_phase=on_phase,
                on_injected_message=on_injected_message,
                on_reasoning=on_reasoning,
            )
        except Exception as e:
            logger.error("chat error: %s\n%s", e, traceback.format_exc())
            console.print(f"[{t.error}]Error: {e}[/{t.error}]")
            _set_term_title(f"{_title_icon} agent — error, waiting for input{_session_suffix()}")
            if _bell_enabled:
                sys.stdout.write("\007")
                sys.stdout.flush()
            if _open_fold is not None:
                from agent.ui import term_folds
                term_folds.fold_end(_open_fold, summary=f"error: {e}", status="error")
                _open_fold = None
            if p_loop.active:
                p_loop.stop()
                console.print(f"[{t.warning}]↻ loop stopped (turn failed).[/{t.warning}]")
            continue
        finally:
            _spinner_stop.set()
            await _spinner_task

        if session is not None:
            server.save_session(session)

        _set_term_title(f"{_title_icon} agent — waiting for input{_session_suffix()}")
        if _bell_enabled:
            sys.stdout.write("\007")
            sys.stdout.flush()

        # If streaming was active, the text is already printed; just add newline.
        # If no streaming occurred (tool-only turn), print the response normally.
        if streaming_tokens:
            console.print()  # end the streaming line
        elif response:
            console.print()
            console.print(Markdown(_delatex(response)))
        elif tool_results:
            console.print(
                f"[{t.text_dim}]Done. ({', '.join(tool_results)})[/{t.text_dim}]"
            )
        else:
            console.print(f"[{t.warning}]No response from model.[/{t.warning}]")

        # What the round changed — the readline UI's only file-change signal
        # (Textual/HTTP have their own file lists; this one has none without
        # this block). /changes drills further into it since plain scrollback
        # cannot fold.
        _last_changeset = getattr(agent, "last_changeset", None)
        if _last_changeset:
            _session_changesets.append(_last_changeset)
        if changeset_enabled(agent.config):
            for line in format_changeset_block(_last_changeset, t):
                console.print(line)

        # Post-turn usage summary (persists after the spinner clears).
        s = server.stats()
        if s and s.get("calls", 0) > 0:
            parts = [
                f"↑{s['input_tokens']}",
                f"↓{s['output_tokens']}",
            ]
            # Only shown when the endpoint actually reports cache hits — a
            # permanent "cache 0%" on a backend that never reports it would be
            # noise, not information.
            _cached = s.get("cached_input_tokens", 0)
            if _cached and s.get("input_tokens"):
                parts.append(f"cached {100 * _cached // s['input_tokens']}%")
            if s.get("in_tps"):
                parts.append(f"{_fmt_tps(s['in_tps'])} in-tok/s")
            if s.get("out_tps"):
                parts.append(f"{_fmt_tps(s['out_tps'])} out-tok/s")
            if s.get("reasoning_tokens"):
                parts.append(f"think {s['reasoning_tokens']}")
            if s.get("tool_tokens"):
                parts.append(f"tool {s['tool_tokens']}")
            console.print(f"[{t.text_dim}]{'  '.join(parts)}[/{t.text_dim}]")

        # Per-round model-call breakdown by cost tier (local/free/bundled/paid).
        _mc = ""
        try:
            from agent.metrics import model_calls
            _mc = model_calls.format_line(model_calls.round_counts(),
                                          duration=model_calls.round_duration())
            if _mc:
                console.print(f"[{t.text_dim}]{_mc}[/{t.text_dim}]")
        except Exception:
            pass

        if _ui_cfg["show_token_count"]:
            console.print(
                f"\n{_token_bar(server.token_estimate(), _llm_cfg['ctx_window'])}\n"
            )

        if _open_fold is not None:
            from agent.ui import term_folds
            _fold_summary = _last_changeset.headline() if _last_changeset else (_mc or "done")
            term_folds.fold_end(_open_fold, summary=_fold_summary, status="success")
            _open_fold = None

        # /loop continuation: count the iteration, wait the interval
        # (Ctrl+C = stop loop, not the app), then feed the prompt again.
        if p_loop.active:
            if p_loop.record_iteration():
                if p_loop.interval:
                    console.print(
                        f"[{t.text_dim}]↻ next loop iteration in "
                        f"{int(p_loop.interval)}s — Ctrl+C stops the loop[/{t.text_dim}]")
                    try:
                        await asyncio.sleep(p_loop.interval)
                    except (KeyboardInterrupt, asyncio.CancelledError):
                        p_loop.stop()
                        console.print(
                            f"[green]loop stopped after {p_loop.done} iteration(s).[/green]")
                if p_loop.active:
                    loop_feed = p_loop.prompt
            else:
                console.print(
                    f"[green]↻ loop finished: {p_loop.done} iteration(s).[/green]")

    return session
