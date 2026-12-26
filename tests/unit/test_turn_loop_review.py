"""Turn loop fixes of the 2026-12-23 review, steps 11 and 13-16."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

import agent.core.agent as agent_mod
from agent.config import Config
from agent.core import turn as turn_mod
from agent.core.agent import Agent
from agent.core.tool_calls import _parse_raw_tool_calls
from agent.core.turn_guards import flag_identical_repeats
from agent.tests.unit.test_side_log_and_guards import reset_file_tool_state  # noqa: F401  (fixture)
from agent.tests.unit.test_token_watch import _turn_cfg

NO_TOOL = "NO_TOOL_NEEDED: a plain answer"


def _sse(text):
    chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
             "choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                          "finish_reason": "stop"}]}
    return httpx.Response(200, headers={"content-type": "text/event-stream"},
                          content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


async def test_context_overflow_is_recovered_with_the_real_sdk(tmp_path, monkeypatch,
                                                               reset_file_tool_state):
    """The SDK unwraps {"error": ...}; the handler looked for it in the body."""
    monkeypatch.chdir(tmp_path)
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(400, json={"error": {
                "code": 400, "type": "exceed_context_size_error", "n_ctx": 30000,
                "message": "the request exceeds the available context size"}})
        return _sse("fine" if len(requests) == 2 else NO_TOOL)

    compacted = []

    async def fake_compact(messages, *a, **kw):
        compacted.append(len(messages))
        return messages

    monkeypatch.setattr(turn_mod, "compact", fake_compact)
    client = openai.AsyncOpenAI(
        base_url="http://test/v1", api_key="k", max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    cfg = _turn_cfg(tmp_path)
    cfg.llm.ctx_window = 32768
    reply, _ = await turn_mod.run_turn([{"role": "user", "content": "q"}], cfg, client,
                                       on_token=lambda t: None)
    assert reply == "fine"
    assert compacted and cfg.llm.ctx_window == 30000


# ── 13, 14 ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def agent_in(tmp_path):
    cfg = Config()
    cfg.tools.working_dir = str(tmp_path)
    cfg.tools.agent_dir = str(tmp_path / ".agent")
    cfg.token_limits.idle_compaction_seconds = 0
    return Agent(cfg)


async def _idle_compaction_during(agent, monkeypatch, meanwhile):
    """Run the idle compaction and call *meanwhile* while the model works on it."""
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_compact(messages, *a, **kw):
        started.set()
        await release.wait()
        return [{"role": "assistant", "content": "SUMMARY"}]

    async def no_idle_tasks(_agent):
        return 0

    monkeypatch.setattr("agent.memory.compactor.compact", slow_compact)
    monkeypatch.setattr("agent.core.idle_tasks.run_pending", no_idle_tasks)
    monkeypatch.setattr(agent, "token_estimate", lambda: 10**9)
    task = asyncio.create_task(agent._idle_compact_loop(0))
    await asyncio.wait_for(started.wait(), 5)
    await meanwhile()
    release.set()
    await asyncio.wait_for(task, 5)


async def test_idle_compaction_does_not_overwrite_a_failed_turn(agent_in, monkeypatch):
    async def boom(*a, **kw):
        raise RuntimeError("endpoint died")
    monkeypatch.setattr(agent_mod, "run_turn", boom)

    async def turn():
        with pytest.raises(RuntimeError):
            await agent_in.chat("NEW QUESTION")

    await _idle_compaction_during(agent_in, monkeypatch, turn)
    assert any(m["content"] == "NEW QUESTION" for m in agent_in.messages)


async def test_idle_compaction_does_not_undo_a_cleared_session(agent_in, monkeypatch):
    async def clear():
        agent_in.set_messages([{"role": "system", "content": "s"}])
    await _idle_compaction_during(agent_in, monkeypatch, clear)
    assert [m["content"] for m in agent_in.messages] == ["s"]


async def test_idle_compaction_still_works_when_nothing_happens(agent_in, monkeypatch):
    async def nothing():
        pass
    await _idle_compaction_during(agent_in, monkeypatch, nothing)
    assert [m["content"] for m in agent_in.messages] == ["SUMMARY"]


@pytest.mark.parametrize("late_on_call", [1, 2])
async def test_text_sent_during_the_final_answer_is_read(tmp_path, monkeypatch, late_on_call,
                                                         reset_file_tool_state):
    monkeypatch.chdir(tmp_path)
    queue: asyncio.Queue = asyncio.Queue()
    sent = []
    script = (["answer one", "answer two", NO_TOOL] if late_on_call == 1
              else ["answer one", NO_TOOL, "answer two", NO_TOOL])
    cfg = _turn_cfg(tmp_path)
    cfg.llm.narration_fallback = True   # asks each plain answer to justify itself

    async def fake_stream(client, config, api_messages, tools, on_token, **kw):
        sent.append([str(m.get("content")) for m in api_messages])
        if len(sent) == late_on_call:
            queue.put_nowait("and the tests?")
        return "stop", script[len(sent) - 1], None, ""

    monkeypatch.setattr(turn_mod, "_stream_response", fake_stream)
    reply, msgs = await turn_mod.run_turn(
        [{"role": "user", "content": "q"}], cfg, MagicMock(),
        on_token=lambda t: None, inject_queue=queue)
    assert len(sent) == len(script)
    assert queue.empty()
    assert any("and the tests?" in c for c in sent[-1])
    assert any("and the tests?" in str(m.get("content")) for m in msgs)
    assert reply == "answer one\n\nanswer two"


async def test_text_left_over_from_a_turn_reaches_the_next_one(agent_in, monkeypatch):
    seen = []

    async def ok(messages, *a, **kw):
        seen[:] = [m["content"] for m in messages if m["role"] == "user"]
        return "ok", messages + [{"role": "assistant", "content": "ok"}]

    monkeypatch.setattr(agent_mod, "run_turn", ok)
    agent_in.inject("typed too late")
    await agent_in.chat("next")
    assert "typed too late" in seen[0] and seen[1] == "next"
    assert agent_in.take_injected() == []


def test_http_text_sent_during_a_slash_command_is_queued_as_a_prompt():
    from agent.ui.http.state import _HttpUI
    ui = SimpleNamespace(pending_ask=None, busy=True, chat_task=None, server=MagicMock(),
                         loop=SimpleNamespace(call_soon_threadsafe=lambda f, *a: f(*a)),
                         prompt_queue=asyncio.Queue())
    assert _HttpUI.submit(ui, "hello") is False
    assert ui.prompt_queue.get_nowait() == "hello"
    ui.chat_task = object()
    assert _HttpUI.submit(ui, "hello") is True
    ui.server.inject.assert_called_once_with("hello")


# ── 15 ──────────────────────────────────────────────────────────────────────

def _bash(cmd):
    return SimpleNamespace(id="c", function=SimpleNamespace(
        name="run_shell", arguments=json.dumps({"cmd": cmd})))


def test_a_different_command_with_the_same_result_is_not_reported_as_aborted():
    from agent.core.attempt_ledger import SHELL_TOOLS
    tool = sorted(SHELL_TOOLS)[0]
    a, b = _bash("rm part1.txt"), _bash("rm part2.txt")
    a.function.name = b.function.name = tool
    res = json.dumps({"returncode": 0, "stdout": ""})
    _, _, prev = flag_identical_repeats([a], [res], {})
    out, repeated, prev = flag_identical_repeats([b], [res], prev)
    assert repeated == []
    got = json.loads(out[0])
    assert got["returncode"] == 0 and "error" not in got
    # The very same command still is.
    assert flag_identical_repeats([b], [res], prev)[1] == [tool]


CALL = '{"name": "run_argv", "arguments": {"argv": ["rm", "x"]}}'


@pytest.mark.parametrize("text,runs", [
    (f"A call looks like this:\n```json\n{CALL}\n```\nThe agent then runs it.", False),
    (f"The format is `{CALL}`, as the docs say.", False),
    (f"```json\n{CALL}\n```", True),
    (f"I'll remove it.\n```json\n{CALL}\n```", True),
    (f"Sure. {CALL}", True),
])
def test_json_quoted_as_an_example_is_not_run(text, runs):
    assert bool(_parse_raw_tool_calls(text)) is runs


async def test_a_job_that_cannot_start_is_recorded_and_the_rest_run(tmp_path, monkeypatch):
    from agent.core import scheduler
    cfg = Config()
    cfg.tools.working_dir = str(tmp_path)
    cfg.tools.agent_dir = str(tmp_path / ".agent")
    jobs = [scheduler.Job(id=i, spec="in 1s", prompt="p", kind="at") for i in ("a", "b")]
    configs, outcomes = [], []

    class BrokenAgent:
        def __init__(self, config, **kw):
            configs.append(config)
            raise RuntimeError("no such model entry")

    monkeypatch.setattr(agent_mod, "Agent", BrokenAgent)
    monkeypatch.setattr(scheduler, "claim_due", lambda c, k: jobs)
    monkeypatch.setattr(scheduler, "record_result",
                        lambda c, job_id, status, **kw: outcomes.append((job_id, status)))
    assert await scheduler.run_due_jobs_async(cfg) == 2
    assert [i for i, _ in outcomes] == ["a", "b"]
    assert all("no such model entry" in s for _, s in outcomes)
    assert all(c is not cfg for c in configs)


# ── 16 ──────────────────────────────────────────────────────────────────────

def _history(n):
    out = [{"role": "system", "content": "s"}, {"role": "user", "content": "the task"}]
    for i in range(n):
        out += [{"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c{i}", "type": "function",
                     "function": {"name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": f"RESULT-{i}- " + "word " * 380}]
    return out


def _compactor_cfg():
    cfg = Config()
    cfg.llm.ctx_window = 32768
    cfg.tools.release_reads = False
    return cfg


async def test_the_newest_calls_reach_stage_one_past_a_long_old_draft(tmp_path):
    from agent._tokens import count_tokens_approx
    from agent.memory.compactor import _analyze_transcript, _render_transcript
    from agent.memory.facts_store import FactsRound
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="draft"), finish_reason="stop")]))
    prev = FactsRound(round_id=1, timestamp="2026-01-01T00:00:00Z", from_turn=0, to_turn=5,
                      knowledge_draft="old " * 12000)
    cfg = _compactor_cfg()
    await _analyze_transcript(_render_transcript(_history(28)), prev, cfg, client)
    kw = client.chat.completions.create.call_args.kwargs
    user = kw["messages"][1]["content"]
    assert "RESULT-27-" in user and "RESULT-14-" in user
    assert "## Previous knowledge draft" in user
    assert count_tokens_approx(user) + kw["max_tokens"] <= cfg.llm.ctx_window


@pytest.mark.parametrize("stage1_works", [True, False])
async def test_a_failed_stage_two_keeps_the_work(tmp_path, stage1_works):
    from agent.memory.compactor import _count_tokens_approx, compact
    from agent.memory.facts_store import FactsStore
    calls = []

    async def create(**kw):
        calls.append(kw)
        if stage1_works and len(calls) == 1:
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="DRAFT: f3.py was fixed"), finish_reason="stop")])
        raise RuntimeError("503")

    client = MagicMock()
    client.chat.completions.create = create
    store = FactsStore("s", base_dir=tmp_path)
    history = _history(60)
    out = await compact(history, _compactor_cfg(), client, facts_store=store, turn_index=3)
    summary = next(m["content"] for m in out if m.get("_compaction_marker"))
    assert _count_tokens_approx(out) < _count_tokens_approx(history) / 2
    if stage1_works:
        assert "DRAFT: f3.py was fixed" in summary
        assert store.latest_round().knowledge_draft == "DRAFT: f3.py was fixed"
    else:
        assert "read_file" in summary and "RESULT-" in summary
        assert store.list_round_ids() == []
