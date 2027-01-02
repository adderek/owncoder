"""Workers and sub-agents stay inside the model-mode, whatever way they get a
model, and a worker's time limit fits the model it runs on."""
from __future__ import annotations

import asyncio
import json

import pytest

import agent.core.turn as turn_mod
from agent.config import Config, make_registry
from agent.config.models import ModelEntry
from agent.core import model_tier, turn_errors
from agent.core.llm_retry import role_candidates
from agent.core.model_control import set_model_enabled
from agent.tools.ask_internet.main import _quarantine_config
from agent.tools.explore import main as explore
from agent.tools.parallel import main as par
from agent.tools.review_changes.main import _pick_reviewer

NO_CLOUD = ("private", "lan-only", "local-only")


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.config.model_probe.entry_available", lambda *a, **k: True)
    monkeypatch.setattr("agent.config.model_probe.is_rate_limited", lambda *a, **k: False)
    c = Config()
    c.agent.model_mode = "private"
    c.tools.working_dir, c.tools.agent_dir = str(tmp_path), str(tmp_path / ".agent")
    c.model_entries = {
        "cloud": ModelEntry(base_url="https://api.example.com/v1", model="big", params_b=900.0,
                            tags=["fast"]),
        "desk": ModelEntry(base_url="http://localhost:9000/v1", model="mine", params_b=9.0),
        "lan": ModelEntry(base_url="http://192.168.1.9:9000/v1", model="mine-2", params_b=8.0),
    }
    c.model_roles = {"default": "desk"}
    c.llm.base_url, c.llm.model = "http://localhost:9000/v1", "mine"
    c.parallel.enabled = True
    return c


def _spawn(c, tasks, monkeypatch):
    """(results, entries a client was made for); the turn itself is a fake."""
    clients = []

    async def turn(messages, config=None, **_kw):
        await asyncio.sleep(0.01)
        return f"by {config.llm.model}", messages

    monkeypatch.setattr(turn_mod, "run_turn", turn)
    monkeypatch.setattr("agent.core.llm_client.make_llm_client",
                        lambda config, base_url="", api_key="": clients.append(base_url))
    par.setup(c)
    return json.loads(asyncio.run(par.spawn_agents(tasks)))["results"], clients


# ── spawn_agents: every way a task gets its model ────────────────────────────

def test_an_explicit_cloud_model_is_refused_and_the_rest_runs(cfg, monkeypatch):
    res, clients = _spawn(cfg, [{"task": "a", "model": "cloud"}, {"task": "b", "model": "lan"}],
                          monkeypatch)
    assert res[0]["output"] is None and res[0]["model"] == "cloud"
    assert "model-mode private" in res[0]["error"] and "/mode" in res[0]["error"]
    assert res[1]["output"] == "by mine-2" and clients == ["http://192.168.1.9:9000/v1"]


def test_an_explicit_disabled_model_is_refused(cfg, monkeypatch):
    set_model_enabled(cfg, "lan", False)
    res, clients = _spawn(cfg, [{"task": "a", "model": "lan"}], monkeypatch)
    assert "/models enable lan" in res[0]["error"] and clients == []


def test_an_explicit_model_runs_when_the_mode_allows_it(cfg, monkeypatch):
    cfg.agent.model_mode = "any"
    assert _spawn(cfg, [{"task": "a", "model": "cloud"}], monkeypatch)[0][0]["output"] == "by big"
    assert "unknown model entry" in _spawn(cfg, [{"task": "a", "model": "x"}], monkeypatch)[0][0]["error"]


def test_the_flat_worker_list_skips_what_the_mode_forbids(cfg, monkeypatch):
    cfg.parallel.workers = ["cloud", "lan"]
    res, _ = _spawn(cfg, [{"task": "a"}, {"task": "b"}], monkeypatch)
    assert [r["model"] for r in res] == ["lan", "lan"]
    cfg.parallel.workers = ["cloud"]
    res, clients = _spawn(cfg, [{"task": "a"}], monkeypatch)
    assert "model-mode private" in res[0]["error"] and clients == []


def test_the_decision_maker_never_falls_back_to_all_entries(cfg, monkeypatch):
    cfg.parallel.decision.enabled = True
    del cfg.model_entries["desk"], cfg.model_entries["lan"]
    res, clients = _spawn(cfg, [{"task": "a"}], monkeypatch)
    assert "model-mode private" in res[0]["error"] and clients == []


def test_the_decision_maker_skips_disabled_entries_and_stays_local_when_told(cfg, monkeypatch):
    cfg.parallel.decision.enabled = True
    set_model_enabled(cfg, "desk", False)
    assert _spawn(cfg, [{"task": "a"}], monkeypatch)[0][0]["model"] == "lan"
    set_model_enabled(cfg, "desk", True)
    cfg.agent.model_mode, cfg.runtime_local_only = "any", True
    cfg.model_pools = {"default": ["cloud", "lan", "desk"]}
    assert _spawn(cfg, [{"task": "a"}], monkeypatch)[0][0]["model"] == "desk"


def test_a_full_lane_never_spills_onto_the_cloud(cfg, monkeypatch):
    cfg.parallel.decision.enabled = True
    cfg.model_pools = {"default": ["desk", "cloud", "lan"]}
    cfg.parallel.groups = {n: {"models": [n], "max_concurrent": 1} for n in cfg.model_entries}
    res, _ = _spawn(cfg, [{"task": str(i)} for i in range(6)], monkeypatch)
    assert {r["model"] for r in res} == {"desk", "lan"}


# ── inside a worker's turn ───────────────────────────────────────────────────

@pytest.mark.parametrize("mode", NO_CLOUD)
def test_a_workers_failover_stays_on_own_hardware(cfg, monkeypatch, mode):
    cfg.agent.model_mode = mode
    cfg.failover.enabled = True
    w = par._worker_config(cfg, "lan")
    while turn_errors.try_failover(w) is not None and w.llm.model != "mine":
        pass
    assert w.llm.model in ("mine", "mine-2")
    del cfg.model_entries["desk"]
    w = par._worker_config(cfg, "lan")
    assert turn_errors.try_failover(w) is None and w.llm.model == "mine-2"


@pytest.mark.parametrize("ladder", [True, False])
@pytest.mark.parametrize("mode", NO_CLOUD)
def test_a_workers_escalation_stays_on_own_hardware(cfg, monkeypatch, mode, ladder):
    cfg.agent.model_mode = mode
    cfg.auto_tier.enabled, cfg.auto_tier.ladder = True, ladder
    cfg.auto_tier.strong_entry = "cloud"
    w = par._worker_config(cfg, "lan")
    model_tier.escalate_mid_turn(w)
    assert w.llm.model != "big"


def test_escalation_to_the_cloud_is_kept_where_the_mode_allows_it(cfg):
    cfg.agent.model_mode = "any"
    cfg.auto_tier.enabled, cfg.auto_tier.strong_entry = True, "cloud"
    w = par._worker_config(cfg, "lan")
    assert model_tier.escalate_mid_turn(w) is not None and w.llm.model == "big"


# ── other sub-agents and roles ───────────────────────────────────────────────

@pytest.mark.parametrize("mode, used", [("private", "mine"), ("any", "big")])
async def test_explore(cfg, monkeypatch, mode, used):
    async def turn(messages, config=None, **_kw):
        return config.llm.model, messages

    monkeypatch.setattr(turn_mod, "run_turn", turn)
    cfg.agent.model_mode = mode
    cfg.explore.enabled, cfg.explore.model = True, "cloud"
    explore.setup(cfg)
    assert (await explore.run_explore("where?"))["answer"] == used


@pytest.mark.parametrize("mode, used", [("private", "mine"), ("any", "big")])
def test_ask_internet(cfg, mode, used):
    cfg.agent.model_mode = mode
    cfg.model_roles["internet"] = "cloud"
    q = _quarantine_config(cfg)
    assert q.llm.model == used and q.runtime_quarantined and not cfg.runtime_quarantined


@pytest.mark.parametrize("mode", NO_CLOUD)
def test_review_changes(cfg, mode):
    cfg.agent.model_mode = mode
    assert _pick_reviewer(cfg)[0] != "cloud"


ROLES = ("judge", "background", "summarizer", "namer", "compaction", "review", "triage",
         "verify", "evolve", "commit")


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("mode", NO_CLOUD)
def test_a_role_pinned_to_the_cloud_is_served_at_home(cfg, mode, role):
    cfg.model_roles[role] = "cloud"
    cfg.agent.model_mode = mode
    names = [n for n, _ in role_candidates(cfg, role)]
    assert names and "cloud" not in names
    assert make_registry(cfg).role(role).model != "big"
    cfg.agent.model_mode = "any"
    assert role_candidates(cfg, role)[0][0] == "cloud"


def test_a_cloud_default_serves_roles_only_as_the_sessions_own_model(cfg):
    cfg.model_roles["default"] = "cloud"
    assert "cloud" not in [n for n, _ in role_candidates(cfg, "judge")]
    cfg.llm.base_url, cfg.llm.model = "https://api.example.com/v1", "big"   # pinned by the user
    assert role_candidates(cfg, "judge")[0][0] == "cloud"


def test_mode_still_answers_when_a_summarizer_pool_ended_in_the_cloud(cfg):
    from agent.core.model_mode import run_mode_command
    cfg.agent.model_mode = "any"
    cfg.model_pools["summarizer"] = ["cloud"]
    cfg.model_roles["summarizer"] = "cloud"
    assert "background/idle → desk" in run_mode_command(cfg, "private")


# ── the time limit ───────────────────────────────────────────────────────────

def _limits(c, tasks, monkeypatch):
    seen = {}

    async def worker(task, model_name, cfg, dp, timeout, excluded, **kw):
        seen[task] = timeout
        return {"model": model_name, "output": "", "error": None, "tokens": {}}

    monkeypatch.setattr(par, "_run_worker", worker)
    par.setup(c)
    asyncio.run(par.spawn_agents(tasks))
    return seen


def test_the_limit_is_the_larger_of_global_and_entry(cfg, monkeypatch):
    assert Config().parallel.worker_timeout_seconds == 600
    cfg.model_entries["lan"].worker_timeout_s = 1500
    cfg.model_entries["desk"].worker_timeout_s = 50
    tasks = [{"task": "slow", "model": "lan"}, {"task": "quick", "model": "desk"}]
    assert _limits(cfg, tasks, monkeypatch) == {"slow": 1500, "quick": 600}
    cfg.parallel.worker_timeout_seconds = 30            # the user's own value counts
    assert _limits(cfg, tasks, monkeypatch) == {"slow": 1500, "quick": 50}

    cfg.parallel.decision.enabled = True
    cfg.model_pools = {"default": ["lan"]}
    assert _limits(cfg, [{"task": "auto"}], monkeypatch) == {"auto": 1500}


def test_waiting_for_a_lane_does_not_use_up_the_limit(cfg, monkeypatch):
    async def turn(messages, **_kw):
        await asyncio.sleep(0.6)
        return "done", messages

    monkeypatch.setattr(turn_mod, "run_turn", turn)
    cfg.parallel.worker_timeout_seconds = 1
    cfg.parallel.groups = {"one": {"models": ["lan"], "max_concurrent": 1}}
    par.setup(cfg)
    out = json.loads(asyncio.run(par.spawn_agents([{"task": "t", "model": "lan"}] * 3)))
    assert [r["output"] for r in out["results"]] == ["done"] * 3    # 1.8 s in one lane


async def test_the_http_read_timeout_does_not_cut_a_long_worker(cfg, monkeypatch):
    seen = []

    async def turn(messages, config=None, **_kw):
        seen.append(config.llm.request_timeout)
        return "done", messages

    monkeypatch.setattr(turn_mod, "run_turn", turn)
    for limit in (1500, 60):
        await par._run_worker("t", "lan", cfg, None, limit, set())
    cfg.llm.request_timeout = 0                         # 0 = none set: leave it
    await par._run_worker("t", "lan", cfg, None, 1500, set())
    assert seen == [1500, 600, 0]
