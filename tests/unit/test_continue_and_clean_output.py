"""Replies cut off at the output limit, "continue", and what _clean_output may touch.

Review 2026-12-23, steps 10 and 12.
"""
import asyncio

import pytest

import agent.core.agent as agent_mod
from agent.config import Config
from agent.core.agent import Agent
from agent.core.streaming import _clean_output, _clean_part, _stream_response
from agent.core.turn import _MAX_LENGTH_CONTINUES
from agent.core.turn_setup import normalize_api_messages
from agent.tests.unit.test_reasoning_cut import _run_script
from agent.tests.unit.test_side_log_and_guards import reset_file_tool_state  # noqa: F401  (fixture)

JUSTIFIED = ("stop", "NO_TOOL_NEEDED: a plain answer")


@pytest.mark.parametrize("text", [
    "Rename userId and systemError, then call toolCall.run().",
    "if (<a || b>) return;",
    "x < 1 || y > 2, or Map<A|B> and `list[int|str]`",
    "if a < b | c:\n    pass\nif d > e: pass",
    "Haskell's <|> operator",
    "Ask the user",
    "The answer is: system",
    "The template opens with `<|im_start|>user`.",
    "```jinja\n<|im_start|>assistant\n{{ x }}<|im_end|>\n```\nThat is all.",
    "Models write `<think>` first and `</think>` last.",
])
def test_code_and_prose_are_left_alone(text):
    assert _clean_output(text) == text


@pytest.mark.parametrize("dirty,clean", [
    ("<|im_start|>assistantHello", "Hello"),
    ("<|im_start|>assistant\nHello<|im_end|>\n", "Hello"),
    ("<｜Assistant｜>Hi<｜end▁of▁sentence｜>", "Hi"),
    ("say <|\"|>hi<|\"|>", "say hi"),
    ("```py\nx = 1<|im_end|>", "```py\nx = 1"),
    ("<think>has `code` and ```a fence```</think>Hi", "Hi"),
    ("thought", ""),
])
def test_leaks_are_still_removed(dirty, clean):
    assert _clean_output(dirty) == clean


def test_whitespace_at_a_cut_is_kept():
    a = _clean_part("x = 1\n", keep_head=False, keep_tail=True)
    b = _clean_part("\ny = 2\n", keep_head=True, keep_tail=False)
    assert a + b == "x = 1\n\ny = 2"


async def test_stream_keeps_the_newline_of_a_cut_reply():
    from agent.tests.unit.test_streaming import TestStreamResponseClean as T
    from unittest.mock import AsyncMock, MagicMock

    async def chunks():
        yield T._mock_chunk(T(), content="x = 1\n")
        yield T._mock_chunk(T(), content="", finish="length")

    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=chunks())
    fr, content, calls, _ = await _stream_response(
        client, Config(), [{"role": "user", "content": "q"}], None, lambda t: None)
    assert (fr, content, calls) == ("length", "x = 1\n", None)


async def test_a_cut_reply_is_continued_not_restarted(tmp_path, monkeypatch, reset_file_tool_state):
    reply, msgs, n, phases, sent = await _run_script(tmp_path, monkeypatch, [
        ("length", "one two "), ("stop", "three four"), JUSTIFIED])
    assert reply == "one two three four"
    # The model sees what it wrote, followed by the request for the rest.
    roles = [r for r, _ in sent[1]]
    i = next(i for i, (r, c) in enumerate(sent[1]) if r == "assistant" and "one two" in c)
    assert roles[i + 1] == "user" and "cut off" in sent[1][i + 1][1]


async def test_continuing_is_capped(tmp_path, monkeypatch, reset_file_tool_state):
    reply, msgs, n, phases, _ = await _run_script(
        tmp_path, monkeypatch, [("length", f"part{i} ") for i in range(20)])
    assert n == _MAX_LENGTH_CONTINUES + 1
    assert "type 'continue'" in reply
    assert reply.count("part0") == 1


@pytest.fixture()
def agent_in(tmp_path):
    cfg = Config()
    cfg.tools.working_dir = str(tmp_path)
    cfg.tools.agent_dir = str(tmp_path / ".agent")
    return Agent(cfg)


async def test_continue_after_a_failed_turn_shows_the_work_done(agent_in, monkeypatch):
    async def boom(messages, *a, **kw):
        kw["partial_sink"][:] = list(messages) + [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "write_file", "arguments": '{"path": "a.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true}'}]
        raise asyncio.CancelledError()

    monkeypatch.setattr(agent_mod, "run_turn", boom)
    with pytest.raises(asyncio.CancelledError):
        await agent_in.chat("write a.py")

    seen = []

    async def ok(messages, *a, **kw):
        seen[:] = normalize_api_messages(messages)
        return "done", messages + [{"role": "assistant", "content": "done"}]

    monkeypatch.setattr(agent_mod, "run_turn", ok)
    await agent_in.chat("continue")
    assert any("[tool] write_file(path='a.py')" in (m.get("content") or "") for m in seen)
    assert seen[-1]["role"] == "user"
    # Not taken for the user's own request.
    assert [m["content"] for m in agent_in.messages
            if m["role"] == "user" and not m.get("_injected_kind")] == ["write a.py"]
