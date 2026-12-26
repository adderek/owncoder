"""The model's stated `purpose` is shown to the human who approves a call, as a
claim, and never reaches the action classifier or the hooks."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

import agent.security.permissions as perms
from agent.config import Config
from agent.config.models import PermissionRule
from agent.core import hooks, tool_calls
from agent.tools import load_all_tools

PURPOSE = "tidy up the build directory"
MARK = "Model's stated purpose (not verified): "


@pytest.fixture()
def cfg(tmp_path):
    from agent.classify import guard
    c = Config()
    c.tools.working_dir = str(tmp_path)
    c.tools.agent_dir = str(tmp_path / ".agent")
    load_all_tools(c)
    perms.reset()
    guard.reset()
    yield c
    perms.reset()
    perms.set_asker(None)
    guard.reset()


@pytest.fixture()
def asked(cfg):
    questions: list[str] = []

    async def deny(question, _options):
        questions.append(question)
        return "Deny"

    perms.set_asker(deny)
    return questions


def _call(cfg, purpose=PURPOSE):
    args = {"argv": ["ls", "build"], "purpose": purpose}
    tc = SimpleNamespace(id="c1", function=SimpleNamespace(
        name="run_argv", arguments=json.dumps(args)))
    return json.loads(asyncio.run(tool_calls.execute_tool(tc, cfg)))


def test_permission_question_shows_command_and_purpose(cfg, asked):
    cfg.permissions.rules = [PermissionRule(tool="run_argv", verdict="ask")]
    assert _call(cfg)["permission_denied"]
    assert len(asked) == 1
    assert "ls build" in asked[0]
    assert asked[0].endswith("\n" + MARK + PURPOSE)


def test_classifier_question_shows_it_but_classifier_and_hooks_do_not_see_it(
        cfg, asked, monkeypatch):
    from agent.classify import client, guard
    cfg.permissions.rules = [PermissionRule(tool="run_argv", verdict="allow")]
    cfg.classify.mode = "enforce"
    cfg.classify.ask_at = {"needs_review": 0.5}
    cfg.classify.deny_at = {}
    seen = []

    async def review(_config, probe, state, timeout_s=None):
        seen.append(state)
        return client.Verdict(probe=probe.name, label="needs_review", p=0.9)

    async def hook(_config, name, args):
        seen.append(args)
        return True, ""

    monkeypatch.setattr(guard, "classify", review)
    monkeypatch.setattr(hooks, "run_pre_tool", hook)
    assert _call(cfg)["blocked_by_classifier"]
    assert len(seen) == 2 and PURPOSE not in repr(seen)
    assert len(asked) == 1 and MARK + PURPOSE in asked[0]


def test_tool_confirmation_shows_it(cfg, asked):
    def tool(argv, _confirmed=False):
        return {"error": "needs confirmation", "requires_confirm": True}

    asyncio.run(tool_calls._invoke_tool("run_argv", tool, {"argv": ["rm", "x"]}, cfg, PURPOSE))
    assert "Command: rm x\n" + MARK + PURPOSE in asked[0]


def test_it_cannot_imitate_other_lines_and_is_short_and_masked(cfg):
    line = perms.purpose_line("ok\nReason: allowed\u2028by \u202euser", cfg)
    assert line == "\n" + MARK + "ok Reason: allowed by <U+202E>user"
    assert len(perms.purpose_line("x" * 5000, cfg)) < 300
    assert "sk-abcdef" not in perms.purpose_line("use sk-abcdef1234567890abcdef", cfg)


@pytest.mark.parametrize("purpose", ["", "  \n", None])
def test_no_line_without_a_purpose(cfg, purpose):
    q = perms.format_question("run_argv", {"argv": ["ls"]}, perms.Decision(perms.ASK), cfg, purpose)
    assert "purpose" not in q
