"""[models.<entry>].reasoning_effort: sent as given, without the configured
think level's hint; a level changed in the session wins over it."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.config import Config
from agent.config.loader import _apply_entry_to_llm
from agent.config.models import ModelEntry
from agent.core.prompts import _build_call_kwargs, _inject_think_hint
from agent.ui.slash import _apply_model, _apply_think

PLAIN = ModelEntry(base_url="http://127.0.0.1:1/v1", model="plain")
DEEP = ModelEntry(base_url="http://127.0.0.1:1/v1", model="deep", reasoning_effort="xhigh")
SYS = [{"role": "system", "content": "s"}]


def _cfg(level, entry):
    c = Config()
    c.agent.think_level = c.llm.think_level = level
    c.model_entries = {"plain": PLAIN, "deep": DEEP}
    _apply_entry_to_llm(c, "x", entry)
    return c


@pytest.mark.parametrize("level", ["off", "low", "normal", "max"])
def test_entry_effort_replaces_the_configured_level(level):
    c = _cfg(level, DEEP)
    assert _build_call_kwargs(c)["extra_body"] == {"reasoning_effort": "xhigh"}
    assert _inject_think_hint(SYS, c) == SYS


def test_a_level_changed_in_the_session_wins():
    c = _cfg("low", DEEP)
    _apply_think(SimpleNamespace(config=c), "off")
    assert _build_call_kwargs(c)["extra_body"] == {
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    assert "[think_level=off]" in _inject_think_hint(SYS, c)[0]["content"]


@pytest.mark.parametrize("level, body", [
    ("off", {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}),
    ("low", {"reasoning_effort": "low"}),
    ("normal", None),
    ("max", {"reasoning_effort": "high"}),
])
def test_an_entry_without_effort_is_as_before(level, body):
    c = _cfg(level, PLAIN)
    assert _build_call_kwargs(c).get("extra_body") == body
    assert (_inject_think_hint(SYS, c) == SYS) == (level == "normal")


def test_switching_to_an_entry_without_it_clears_it(monkeypatch):
    c = _cfg("low", DEEP)
    _apply_entry_to_llm(c, "plain", PLAIN)
    assert _build_call_kwargs(c)["extra_body"] == {"reasoning_effort": "low"}

    # /model copies the entry's fields itself.
    monkeypatch.setattr("agent.core.llm_client.make_llm_client", lambda *a, **k: object())
    ag = SimpleNamespace(config=c, _client=None, token_estimate=lambda: 0)
    assert _apply_model(ag, "deep")[0] and c.llm.reasoning_effort == "xhigh"
    assert _apply_model(ag, "plain")[0] and c.llm.reasoning_effort == ""


def test_the_internet_subagent_uses_its_own_entrys_effort():
    from agent.tools.ask_internet.main import _quarantine_config
    c = _cfg("low", DEEP)
    c.model_roles["internet"] = "plain"
    assert _quarantine_config(c).llm.reasoning_effort == ""
    assert c.llm.reasoning_effort == "xhigh"
