"""Repetition guard vs reasoning about code, and what a reasoning cut does to the turn.

models-test novel-lang-xl (2026-12-06): 9 of 16 sessions ended because the guard
cut the reasoning on runs like `mul 10 10 10 10 10 10` or `] ] ] ] ] ]`, the reply
came back empty, and run_turn ended the turn on it.
"""
import pytest

from agent.core.streaming import REASONING_CUT, _repetition_guard
from agent.tests.unit.test_side_log_and_guards import reset_file_tool_state  # noqa: F401  (fixture)
from agent.tests.unit.test_token_watch import _turn_cfg


@pytest.mark.parametrize("text", [
    "Large check: to-base (mul 10 10 10 10 10 10",
    "flatten [1 [2 [3 [4 [5 [6]]]]]] closes with ] ] ] ] ] ] here",
    'eval-rpn "2 2 2 2 2 2 2 2 + + + + + + + +"',
    "values 0, 0, 0, 0, 0, 0, 0, 0 then more",
])
def test_short_token_runs_in_reasoning_are_not_loops(text):
    assert not _repetition_guard(text)


@pytest.mark.parametrize("text", [
    "the " * 7,
    " ".join(["10"] * 40),
    " ".join(["]"] * 40),
])
def test_real_loops_still_caught(text):
    assert _repetition_guard(text)


async def _run_script(tmp_path, monkeypatch, script):
    """script = list of (finish_reason, content); returns (reply, msgs, n_calls, phases)."""
    from unittest.mock import MagicMock
    from agent.core import turn as turn_mod
    from agent.memory.side_log import SideLogWriter
    monkeypatch.chdir(tmp_path)
    steps = iter(script)
    n = [0]
    sent: list = []

    async def fake_stream(client, config, api_messages, tools, on_token, **kw):
        n[0] += 1
        sent.append([(m.get("role"), str(m.get("content"))[:80]) for m in api_messages])
        fr, content = next(steps)
        return fr, content, None, "thinking"

    monkeypatch.setattr(turn_mod, "_stream_response", fake_stream)
    phases: list = []
    reply, msgs = await turn_mod.run_turn(
        [{"role": "user", "content": "q"}], _turn_cfg(tmp_path), MagicMock(),
        on_token=lambda t: None, side_log=SideLogWriter(tmp_path / "_side"), turn_index=1,
        on_phase=lambda label, detail="": phases.append((label, detail)))
    return reply, msgs, n[0], phases, sent


async def test_reasoning_cut_reruns_instead_of_ending(tmp_path, monkeypatch, reset_file_tool_state):
    reply, msgs, n, phases, sent = await _run_script(tmp_path, monkeypatch, [
        (REASONING_CUT, ""),
        ("stop", "Fine answer."),
    ])
    assert reply == "Fine answer."
    assert n == 2
    assert any(p[0] == "reasoning_cut" for p in phases)
    assert any(m.get("_injected_kind") == "reasoning cut" for m in msgs)
    # The note follows an assistant placeholder, never another user message
    # (other harness notices, e.g. context usage, may come after it).
    i = next(i for i, (r, c) in enumerate(sent[1]) if "repeating itself" in c)
    assert sent[1][i - 1][0] == "assistant", sent[1]


async def test_reasoning_cut_reruns_are_bounded(tmp_path, monkeypatch, reset_file_tool_state):
    from agent.core.turn import _MAX_REASONING_CUTS
    script = [(REASONING_CUT, "")] * (_MAX_REASONING_CUTS + 1) + [("stop", "never reached")]
    reply, msgs, n, phases, _ = await _run_script(tmp_path, monkeypatch, script)
    assert n == _MAX_REASONING_CUTS + 1
    assert reply != "never reached"
