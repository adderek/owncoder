"""Slash commands that work the same in every front end.

The full-screen terminal, the browser and the readline loop each had their own
copy of these, and the copies drifted: readline had no /incognito or /plan, the
browser did not know two aliases of /heal, /unlimited meant two things.

A handler gets ``(ctx, arg)`` and returns ``(ok, text)``. ``ok`` is None for a
report, which is plain text; True or False for a change that was or was not
made, whose text may carry Rich markup. The front end only shows it. What
needs a front end's own widgets stays there; tests/unit/test_slash_parity.py
checks that every command of the table is handled somewhere, or is excused.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

NEEDS_LOCAL = "not supported by this server (needs a local in-process agent)"

Result = tuple["bool | None", str]


@dataclass
class SlashContext:
    server: Any
    agent: Any = None      # None when the server is remote
    session: Any = None

    @property
    def config(self):
        return self.agent.config

    @property
    def session_id(self) -> str:
        return getattr(self.session, "id", "") or ""


SHARED: dict[str, Callable[[SlashContext, str], Result]] = {}
#: May take a while (network, processes, big files): run off the UI thread.
SLOW: set[str] = set()
_REMOTE_OK: set[str] = set()


def _command(*names: str, slow: bool = False, remote_ok: bool = False):
    def deco(fn):
        for n in names:
            SHARED[n] = fn
            if slow:
                SLOW.add(n)
            if remote_ok:
                _REMOTE_OK.add(n)
        return fn
    return deco


def run_shared(cmd: str, ctx: SlashContext, arg: str) -> Result:
    if ctx.agent is None and cmd not in _REMOTE_OK:
        return False, NEEDS_LOCAL
    return SHARED[cmd](ctx, arg)


async def run_shared_async(cmd: str, ctx: SlashContext, arg: str) -> Result:
    if cmd in SLOW:
        import asyncio
        return await asyncio.to_thread(run_shared, cmd, ctx, arg)
    return run_shared(cmd, ctx, arg)


# ── Settings the server knows ────────────────────────────────────────────────

def _setter(method: str, *names: str) -> None:
    def handler(ctx: SlashContext, arg: str) -> Result:
        fn = getattr(ctx.server, method, None)
        if fn is None:
            return False, NEEDS_LOCAL
        return fn(arg)
    _command(*names, remote_ok=True)(handler)


_setter("set_fast_web", "/fastweb")
_setter("set_think_level", "/think")
_setter("set_autonomy", "/autonomy", "/auto", "/verbose")
_setter("set_temperature", "/temperature", "/temp")
_setter("set_max_tokens", "/max_tokens", "/maxtokens")
_setter("set_max_iter", "/maxiter", "/max_iter")
_setter("set_notify", "/notify")
_setter("set_plan", "/plan")


@_command("/mode", remote_ok=True)
def _mode(ctx, arg):
    fn = getattr(ctx.server, "set_model_mode", None)
    if fn is None:
        return False, NEEDS_LOCAL
    ok, text = fn(arg)
    return (None if ok else False), text


@_command("/abort-plan", remote_ok=True)
def _abort_plan(ctx, arg):
    return ctx.server.set_plan("abort")


@_command("/pause-plan", remote_ok=True)
def _pause_plan(ctx, arg):
    return ctx.server.set_plan("pause")


@_command("/stash-plan", remote_ok=True)
def _stash_plan(ctx, arg):
    return ctx.server.set_plan("stash")


@_command("/unlimited", "/nomax", remote_ok=True)
def _unlimited(ctx, arg):
    word = arg.strip().lower()
    if word in ("on", "yes", "true", "1"):
        enabled = True
    elif word in ("off", "no", "false", "0"):
        enabled = False
    elif not word:
        enabled = not ctx.server.is_unlimited_mode()
    else:
        return False, "usage: /unlimited [on|off]"
    ctx.server.set_unlimited_mode(enabled)
    if enabled:
        return True, "Unlimited iterations ON — stop the turn by hand when it is enough."
    limit = getattr(ctx.config.llm, "max_iterations", None) if ctx.agent else None
    return True, "Unlimited iterations OFF" + (f" — limit restored to {limit}." if limit else ".")


@_command("/goal")
def _goal(ctx, arg):
    from agent.ui.slash import _apply_goal
    return _apply_goal(ctx.agent, arg)


@_command("/bg", "/background", remote_ok=True)
def _bg(ctx, arg):
    from agent.ui.slash import _apply_bg
    return _apply_bg(arg)


@_command("/idea")
def _idea(ctx, arg):
    from agent.ui.slash_ideas import _apply_idea
    return _apply_idea(ctx.agent, arg)


@_command("/ideas")
def _ideas(ctx, arg):
    from agent.ui.slash_ideas import _apply_ideas
    return _apply_ideas(ctx.agent, arg)


# ── Session mode ─────────────────────────────────────────────────────────────

_MODE_TEXT = {
    "standard": "Session mode: standard (persistence on).",
    "incognito": "Incognito: this session and its notes will NOT be saved.",
    "private": "Private: no persistence + non-local LLM endpoints will be refused.",
    "vault": "Session mode: vault (everything is written encrypted).",
}


def switch_session_mode(agent, session, target: str) -> tuple[bool, str]:
    """Point the persistence gate and *session* at *target*, or neither.

    The gate goes first: a session labelled private while the gate still
    writes is the one outcome that must never be announced as done.
    """
    before = getattr(agent, "_session_mode", None) or "standard"
    try:
        agent.set_session_mode(target)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("session mode %s failed", target, exc_info=True)
        try:
            agent.set_session_mode(before)
        except Exception:
            logging.getLogger(__name__).warning("back to %s failed", before, exc_info=True)
        return False, (f"Session mode NOT changed to {target}: {type(exc).__name__}: {exc}. "
                       f"Still {before}.")
    if session is not None:
        session.mode = target
    return True, _MODE_TEXT.get(target, f"Session mode: {target}")


def adopt_session_mode(agent, session) -> str:
    """After loading *session*: make the gate follow its mode. Text when that
    changed something or failed, else ""."""
    target = getattr(session, "mode", None) or "standard"
    if (getattr(agent, "_session_mode", None) or "standard") == target:
        return ""
    return switch_session_mode(agent, session, target)[1]


def _toggle_mode(ctx: SlashContext, wanted: str) -> Result:
    if ctx.session is None:
        return False, "No active session."
    current = getattr(ctx.session, "mode", None) or "standard"
    return switch_session_mode(ctx.agent, ctx.session,
                               "standard" if current == wanted else wanted)


@_command("/incognito")
def _incognito(ctx, arg):
    return _toggle_mode(ctx, "incognito")


@_command("/private")
def _private(ctx, arg):
    return _toggle_mode(ctx, "private")


# ── Reports and sub-command tools: plain text ────────────────────────────────

def _config_command(module: str, func: str, *names: str, slow: bool = False) -> None:
    """Commands of the form ``func(config, arg) -> text``."""
    def handler(ctx: SlashContext, arg: str) -> Result:
        import importlib
        return None, getattr(importlib.import_module(module), func)(ctx.config, arg)
    _command(*names, slow=slow)(handler)


_config_command("agent.skills", "run_skills_command", "/skills")
_config_command("agent.core.scheduler", "run_schedule_command", "/schedule", "/sched")
_config_command("agent.core.scheduler", "run_watch_command", "/watch")
_config_command("agent.core.model_tier", "run_effort_command", "/effort")
_config_command("agent.core.simple_select", "run_use_command", "/use", slow=True)
_config_command("agent.mcp", "run_mcp_command", "/mcp", slow=True)
_config_command("agent.tools.remote", "run_remote_command", "/remote", slow=True)
_config_command("agent.security.sandbox_status", "run_sandbox_command", "/sandbox", slow=True)
_config_command("agent.classify", "run_classify_command", "/classify", slow=True)
_config_command("agent.speech", "run_speech_command", "/speech")
_config_command("agent.security.credpool", "run_credpool_command", "/credpool", "/creds",
                slow=True)
_config_command("agent.security.permissions", "run_permissions_command",
                "/permissions", "/perms", slow=True)
_config_command("agent.security.hook_trust", "run_hooks_command", "/hooks", slow=True)


@_command("/tokwatch", slow=True)
def _tokwatch(ctx, arg):
    from agent.core.token_watch_calib import run_tokwatch_command
    return None, run_tokwatch_command(ctx.config, arg, ctx.session_id)


@_command("/memory", "/mem", slow=True)
def _memory(ctx, arg):
    from agent.memory.overview import run_memory_command
    from agent.security import vault
    return None, run_memory_command(ctx.config, arg, session_id=ctx.session_id,
                                    mode=vault.mode())


@_command("/commands", "/cmds")
def _commands(ctx, arg):
    from agent.project_commands import list_commands_text
    return None, list_commands_text(ctx.config)


@_command("/checkpoint", "/cp", remote_ok=True)
def _checkpoint(ctx, arg):
    from agent.core.checkpoint import run_checkpoint_command
    return None, run_checkpoint_command(arg)


@_command("/modelcalls", "/mc", remote_ok=True)
def _modelcalls(ctx, arg):
    from agent.metrics.model_calls import run_modelcalls_command
    return None, run_modelcalls_command(arg)


@_command("/perf", "/timing", remote_ok=True)
def _perf(ctx, arg):
    from agent.metrics.turn_metrics import run_perf_all_command, run_perf_command
    if arg.strip().lower() == "all":
        return None, run_perf_all_command()
    side_log = getattr(ctx.agent, "_side_log", None)
    return None, run_perf_command(getattr(side_log, "session_dir", None),
                                  getattr(ctx.agent, "_model_entry_name", None))


@_command("/who", "/agents")
def _who(ctx, arg):
    from agent import coord
    return None, coord.summary(ctx.config.tools.working_dir)


@_command("/plans", remote_ok=True)
def _plans(ctx, arg):
    from agent.planning import list_plans
    lines = []
    for p in list_plans():
        done, total = p.progress()
        lines.append(f"{p.id} ({p.status}, {done}/{total}) {p.goal[:80]}")
    return None, "\n".join(lines) or "No plans."


@_command("/recoveries", remote_ok=True)
def _recoveries(ctx, arg):
    from agent.planning import recovery
    return None, ("\n".join(f"{r.session_id}  {r.exception}" for r in recovery.scan_pending())
                  or "No pending crash recoveries.")


@_command("/tools", remote_ok=True)
def _tools(ctx, arg):
    from agent.tools import get_schemas, import_failures
    text = "Tools: " + "  ".join(s["function"]["name"] for s in get_schemas())
    failed = import_failures()
    if failed:
        text += "\n\nNot loaded:\n" + "\n".join(f"  {m}: {why}" for m, why in failed.items())
    return None, text
