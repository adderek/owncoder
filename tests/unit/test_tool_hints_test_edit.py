"""Test-edit hint (agent.test_edit_hint): a test file edited after a failing run, code untouched."""
from __future__ import annotations

import pytest

from agent.core.tool_hints import reset_tool_hints, tool_hints

PYTEST = {"argv": [".venv/bin/python", "-m", "pytest", "-q"]}


@pytest.fixture(autouse=True)
def _on():
    reset_tool_hints(test_edit_hint=True)
    yield
    reset_tool_hints()


def _run(rc):
    return tool_hints("run_argv", PYTEST, {"stdout": "", "stderr": "", "returncode": rc})


def _edit(path):
    return tool_hints("edit_file", {"chunks": [{"path": path, "anchor": "a", "replacement": "b"}]},
                      {"applied": [{"path": path}]})


def _test_hint(hints):
    return [h for h in hints if "failing test run" in h]


def test_fires_on_test_only_edit_after_red():
    _run(1)
    hint = _test_hint(_edit("tests/test_sessions.py"))
    assert hint and "tests/test_sessions.py" in hint[0]


def test_silent_after_green():
    _run(0)
    assert _test_hint(_edit("tests/test_sessions.py")) == []


def test_silent_when_code_edited_first():
    _run(1)
    assert _test_hint(_edit("src/logstats/sessions.py")) == []
    assert _test_hint(_edit("tests/test_sessions.py")) == []


def test_new_red_run_rearms_after_code_edit():
    _run(1)
    _edit("src/logstats/sessions.py")
    _run(1)
    assert _test_hint(_edit("tests/test_a.py"))


def test_once_per_path():
    _run(1)
    assert _test_hint(_edit("tests/test_sessions.py"))
    _run(1)
    assert _test_hint(_edit("tests/test_sessions.py")) == []


def test_write_file_and_run_tests_tool():
    tool_hints("run_tests", {}, {"ok": False, "suites": []})
    assert _test_hint(tool_hints("write_file", {"path": "pkg/test_x.py", "content": ""}, {"ok": True}))


def test_off_by_default():
    reset_tool_hints()
    _run(1)
    assert _test_hint(_edit("tests/test_sessions.py")) == []


def test_env_maps_to_config(monkeypatch):
    from agent.config.loader import _apply_env_overrides
    from agent.config.models import Config
    monkeypatch.setenv("AGENT_TEST_EDIT_HINT", "true")
    cfg = Config()
    _apply_env_overrides(cfg)
    assert cfg.agent.test_edit_hint is True


def test_agent_construction_applies_flag(tmp_path, monkeypatch):
    # `agent run` builds an Agent and never calls set_session_id(); the flag must
    # take effect at construction or one-shot runs never see the hint.
    monkeypatch.setenv("HOME", str(tmp_path))
    from agent.config.models import Config
    from agent.core import tool_hints as th
    from agent.core.agent import Agent
    cfg = Config()
    cfg.agent.test_edit_hint = True
    reset_tool_hints()
    Agent(cfg)
    assert th._session().test_edit_hint is True
