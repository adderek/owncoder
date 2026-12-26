"""A scheduled job must not disturb the interactive session in its process."""
from __future__ import annotations

import asyncio

import pytest

from agent.config import Config
from agent.core import attempt_ledger, context_state, scheduler, tool_discovery, tool_hints
from agent.core.agent import Agent


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    c = Config()
    c.tools.working_dir = str(tmp_path)
    c.tools.agent_dir = str(tmp_path / ".agent")
    c.rag.db_path = str(tmp_path / "index.db")
    c.compile_prompts.auto_spawn = False
    tool_discovery.reset_active()
    context_state.reset()
    tool_hints.reset_tool_hints()
    yield c
    tool_discovery.reset_active()
    context_state.reset()
    tool_hints.reset_tool_hints()


def _busy_session():
    tool_discovery.activate(["blame"])
    context_state.publish(100, 1000, 2000)
    context_state.note_compaction()
    tool_hints.tool_hints("read_file", {"path": "a.py"}, {"ok": True})
    attempt_ledger.record("run_argv", {"argv": ["make"]}, {"returncode": 2})


def _seen():
    snap = context_state.current()
    return (tool_discovery.active_names(), snap and (snap.used, snap.compactions),
            tool_hints.read_count("a.py"),
            attempt_ledger.get("run_argv", {"argv": ["make"]}) is not None)


def test_a_job_has_its_own_session_state(config, monkeypatch):
    in_job = []

    async def chat(self, *a, **k):
        in_job.append(_seen())
        tool_discovery.activate(["job_only"])
        context_state.publish(9, 9, 9)
        await asyncio.to_thread(tool_hints.tool_hints, "read_file", {"path": "a.py"}, {"ok": True})
        in_job.append(tool_hints.read_count("a.py"))
        return "done"

    monkeypatch.setattr(Agent, "chat", chat)
    _busy_session()
    before = _seen()
    job = scheduler.add_job(config, "@daily", "p")
    assert asyncio.run(scheduler.execute_job(config, job)) == "done"
    assert in_job == [(frozenset(), None, 0, False), 1]
    assert _seen() == before == (frozenset({"blame"}), (100, 1), 1, True)


def test_a_job_leaves_the_tools_of_the_interactive_agent_alone(config, monkeypatch):
    from agent.data_provider import LocalDataProvider
    from agent.rag.store import VectorStore
    from agent.tools.search import main as search

    async def chat(self, *a, **k):
        return "done"

    monkeypatch.setattr(Agent, "chat", chat)
    Agent(config, data_provider=LocalDataProvider(store=VectorStore(config.rag), config=config))
    job = scheduler.add_job(config, "@daily", "p")
    asyncio.run(scheduler.execute_job(config, job))
    assert search._config is config
    assert search._data_provider.is_available()


async def test_a_tool_in_a_worker_thread_sees_the_job_state(config):
    from agent.core import session_scope
    from agent.core.tool_calls import _FakeToolCall, execute_tool
    from agent.tools import _registry, load_all_tools

    load_all_tools(config=config)
    _busy_session()
    _registry["_probe"] = lambda: {"active": sorted(tool_discovery.active_names())}
    try:
        with session_scope.isolated():
            tool_discovery.activate(["job_only"])
            result = await execute_tool(_FakeToolCall("_probe", {}), config)
        assert "job_only" in str(result) and "blame" not in str(result)
    finally:
        _registry.pop("_probe")
