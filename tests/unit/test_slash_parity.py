"""Every command of the shared table does something in every front end."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import agent.ui.readline_loop as readline_loop
from agent.config import Config
from agent.ui.http.slash import _TERMINAL_ONLY
from agent.ui.slash import _SLASH_COMMANDS
from agent.ui.slash_shared import (
    SHARED, SlashContext, adopt_session_mode, run_shared, switch_session_mode)

UI = Path(readline_loop.__file__).parent
ALIASES = {n: {p, *a} for p, a, _d, _t in _SLASH_COMMANDS for n in (p, *a)}
TABLE = set(ALIASES)

FRONT_ENDS = {
    "terminal": ("slash_mixin.py", "_run_slash", set()),
    # /clear is done by the page itself and never sent.
    "browser": ("http/slash.py", "_handle_slash", {"/clear"}),
    "readline": ("readline_loop.py", "simple_loop", set(readline_loop._FULLSCREEN_ONLY)),
}


def _branches(file: str, function: str) -> set[str]:
    """Commands compared with ``cmd`` in the dispatcher's own if/elif chain."""
    tree = ast.parse((UI / file).read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if getattr(n, "name", "") == function)
    return {c.value
            for n in ast.walk(fn)
            if isinstance(n, ast.Compare) and getattr(n.left, "id", "") == "cmd"
            for c in ast.walk(n.comparators[0])
            if isinstance(c, ast.Constant) and str(c.value).startswith("/")}


@pytest.mark.parametrize("front_end", FRONT_ENDS)
def test_every_command_and_alias_is_handled(front_end):
    file, function, excused = FRONT_ENDS[front_end]
    handled = _branches(file, function) | set(SHARED)
    assert TABLE - handled - excused == set()
    assert excused & handled == set(), "excused, but handled: drop it from the exceptions"


@pytest.mark.parametrize("front_end", FRONT_ENDS)
def test_no_front_end_keeps_its_own_copy_of_a_shared_command(front_end):
    file, function, _ = FRONT_ENDS[front_end]
    assert _branches(file, function) & set(SHARED) == set()


def test_shared_commands_and_exceptions_are_in_the_table():
    assert set(SHARED) <= TABLE
    assert readline_loop._FULLSCREEN_ONLY <= TABLE
    assert _TERMINAL_ONLY <= TABLE
    # An alias of an excused or shared command is excused or shared as well.
    for group in (set(SHARED), readline_loop._FULLSCREEN_ONLY):
        assert {n for c in group for n in ALIASES[c]} == group


def test_readline_help_names_only_what_readline_does():
    text = readline_loop._make_help_text(NS(cmd_color="x"))
    named = set(re.findall(r"\[x\](/[a-z_-]+)", text))
    assert named - TABLE == {"/changes"}


# ── Session mode ─────────────────────────────────────────────────────────────

class _Agent:
    def __init__(self, broken=()):
        self.config, self._session_mode, self.broken = Config(), "standard", broken

    def set_session_mode(self, mode):
        self._session_mode = mode
        if mode in self.broken:
            raise OSError("no")


@pytest.mark.parametrize("cmd", ["/incognito", "/private"])
def test_mode_commands_toggle(cmd):
    agent, session = _Agent(), NS(id="s", mode="standard")
    ctx = SlashContext(None, agent, session)
    assert run_shared(cmd, ctx, "")[0] is True
    assert session.mode == agent._session_mode == cmd[1:]
    run_shared(cmd, ctx, "")
    assert session.mode == agent._session_mode == "standard"


def test_a_mode_that_failed_is_not_announced():
    agent, session = _Agent(broken=("private",)), NS(id="s", mode="standard")
    ok, text = run_shared("/private", SlashContext(None, agent, session), "")
    assert ok is False and "NOT changed" in text and "OSError" in text
    assert session.mode == agent._session_mode == "standard"


def test_loading_a_session_moves_the_gate():
    agent = _Agent()
    switch_session_mode(agent, None, "private")
    note = adopt_session_mode(agent, NS(id="old", mode="standard"))
    assert agent._session_mode == "standard" and "persistence on" in note
    assert adopt_session_mode(agent, NS(id="old", mode="standard")) == ""


def test_browser_session_switch_moves_the_gate():
    from agent.ui.http.state import _HttpUI

    agent, order = _Agent(), []
    agent._session_mode = "private"
    loaded = NS(id="old", mode="standard", path_grants=None)
    ui = _HttpUI.__new__(_HttpUI)
    ui.server = NS(_agent=agent, load_session=lambda sid: (loaded, []),
                   set_messages=lambda m: None,
                   set_session_id=lambda s: order.append(agent._session_mode))
    ui.session = None
    ui.bus = NS(publish=lambda ev: None)
    ui._stop_prompt_loop = ui._offer_model_restore = ui.beacon = lambda *a: None
    ui.switch_session("old")
    assert order == ["standard"]


def _terminal(agent, session):
    from agent.ui.slash_mixin import SlashHandlerMixin

    app = SlashHandlerMixin()
    app.out = []
    app._t = NS(success="green", warning="yellow", error="red", text_dim="dim", cmd_color="cyan")
    app._server, app._session, app._write_sys = NS(_agent=agent), session, app.out.append
    return app


async def test_the_terminal_reports_a_failed_mode():
    session = NS(id="s", mode="standard")
    app = _terminal(_Agent(broken=("private",)), session)
    await app._run_slash("/private", "")
    assert "NOT changed" in app.out[0] and session.mode == "standard"


async def test_the_terminal_runs_slow_commands_off_its_thread(monkeypatch):
    """/remote raised UnboundLocalError: a later branch imported asyncio."""
    import threading

    import agent.tools.remote as remote
    monkeypatch.setattr(remote, "run_remote_command",
                        lambda cfg, arg: f"[{arg}] {threading.current_thread() is main}")
    main = threading.main_thread()
    app = _terminal(_Agent(), NS(id="s", mode="standard"))
    await app._run_slash("/remote", "status")
    assert "status] False" in app.out[0]


async def test_readline_runs_the_commands_it_lacked(monkeypatch, capsys):
    import builtins

    agent, session = _Agent(), NS(id="s", mode="standard", name="", short_name="x")
    agent.config.ui.bell_on_input_request = False
    server = NS(_agent=agent, get_ui_config=lambda: {"theme": agent.config.ui.theme},
                get_llm_info=lambda: {"model": "m", "ctx_window": 1}, set_session_id=lambda s: None,
                set_plan=lambda arg: (True, f"plan<{arg}>"),
                pending_background_count=lambda: 0)
    lines = iter(["/private", "/pause-plan", "/vault", "/nonsense", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda *_: next(lines))
    await readline_loop.simple_loop(agent, session, server)
    out = capsys.readouterr().out
    assert agent._session_mode == session.mode == "private"
    assert "plan<pause>" in out and "full-screen" in out and "Unknown command '/nonsense'" in out


def test_a_remote_server_says_so():
    ok, text = run_shared("/memory", SlashContext(NS()), "")
    assert ok is False and "local" in text


# ── Tool modules that do not import ──────────────────────────────────────────

def test_a_broken_tool_module_is_named(monkeypatch, caplog):
    import importlib
    import sys

    import agent.tools as tools
    real = importlib.import_module

    def broken(name, *a, **k):
        if name == "agent.tools.web_search":
            raise ImportError("no module named x")
        return real(name, *a, **k)

    monkeypatch.delitem(sys.modules, "agent.tools.web_search", raising=False)
    monkeypatch.setattr(importlib, "import_module", broken)
    monkeypatch.setattr(tools, "_import_failures", {})
    tools.load_all_tools(config=Config())
    assert "agent.tools.web_search" in tools.import_failures()
    assert any("web_search" in r.message and r.levelname == "WARNING" for r in caplog.records)
    _ok, text = run_shared("/tools", SlashContext(NS()), "")
    assert "Not loaded" in text and "agent.tools.web_search" in text


def test_every_core_tool_is_registered():
    from agent.core.tool_discovery import CORE_TOOLS
    from agent.tools import get_schemas, import_failures, load_all_tools
    c = Config()
    c.web_search.enabled = True
    load_all_tools(config=c)
    assert CORE_TOOLS - {s["function"]["name"] for s in get_schemas()} == set()
    assert import_failures() == {}
