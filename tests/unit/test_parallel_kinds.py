"""spawn_agents `kind`: the LLM names the kind of work, the harness picks the
model recommended for it in the user's data file, or says why it did not."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from agent._tokens import count_tokens_approx
from agent.config import Config, recommendations as rec
from agent.config.models import ModelEntry
from agent.core.model_control import set_model_enabled
from agent.core.prompts import _build_call_kwargs, _inject_think_hint
from agent.tools import get_schemas
from agent.tools.parallel import kinds, main as par

BOX = "http://192.168.1.9:9000/v1"
GPU = "http://192.168.1.9:9001/v1"


def _task(model, **kw):
    settings = kw.pop("settings", {})
    return {"title": "A title", "pick": [{"model": model, "settings": settings,
                                          "why": "secret reason", "confidence": "measured"}], **kw}


def _doc():
    return {
        "schema": 1, "default": "acme/base",
        "models": {
            "acme/base": {"npu_percent": 48, "owncoder_entry": "box-base"},
            "acme/slow": {"npu_percent": 96, "owncoder_entry": "box-slow", "worker_timeout_s": 900},
            "acme/mid": {"npu_percent": 90, "owncoder_entry": "box-mid"},
            "acme/cloud": {"owncoder_entry": "cloud"},
            "acme/emb": {"owncoder_entry": "emb"},
            "acme/gone": {"owncoder_entry": None},
        },
        "tasks": {
            "knots": _task("acme/slow", settings={"reasoning_effort": "xhigh", "max_tokens": 32000}),
            "sums": _task("acme/base"),
        },
    }


def _config(tmp_path, doc=None, mode="any"):
    c = Config()
    c.agent.model_mode = mode
    c.tools.working_dir, c.tools.agent_dir = str(tmp_path), str(tmp_path / ".agent")
    c.model_entries = {
        "gpu": ModelEntry(base_url=GPU, model="acme/gpu", agentic_index=50),
        "box-base": ModelEntry(base_url=BOX, model="acme/base", agentic_index=30),
        "box-slow": ModelEntry(base_url=BOX, model="acme/slow", agentic_index=20),
        "box-mid": ModelEntry(base_url=BOX, model="acme/mid", agentic_index=10),
        "cloud": ModelEntry(base_url="https://api.example.com/v1", model="acme/cloud"),
        "emb": ModelEntry(base_url=GPU, model="acme/emb", tags=["embeddings"]),
    }
    c.model_pools = {"default": ["gpu", "box-base"]}
    c.llm.base_url, c.llm.model = GPU, "acme/gpu"
    c.parallel.enabled = c.parallel.decision.enabled = True
    c.parallel.groups = {"gpu": {"models": ["gpu"], "max_concurrent": 1},
                         "box": {"models": ["box-base", "box-slow", "box-mid"], "max_concurrent": 1}}
    if doc is not None:
        p = tmp_path / "r.json"
        p.write_text(json.dumps(doc))
        c.recommendations.file = str(p)
    return c


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """No probes; the process-wide schema is put back after each test."""
    down: set = set()
    monkeypatch.setattr("agent.config.model_probe.entry_available",
                        lambda e, *a, **k: e.model not in down)
    monkeypatch.setattr(rec, "_cache", {})
    yield down
    par.setup(None)


def _schema() -> dict:
    return next(s for s in get_schemas() if s["function"]["name"] == "spawn_agents")


def _offered(config) -> list[str]:
    par.setup(config)
    props = _schema()["function"]["parameters"]["properties"]["tasks"]["items"]["properties"]
    return props.get("kind", {}).get("enum", [])


def _run(config, tasks, monkeypatch):
    """(results, log of (model, timeout, recommended?) in start order)."""
    log = []

    async def worker(task, model_name, cfg, dp, timeout, excluded, recommendation=None, **kw):
        log.append((model_name, timeout, recommendation is not None))
        await asyncio.sleep(0.005)
        return {"model": model_name, "output": task, "error": None, "tokens": {}}

    monkeypatch.setattr(par, "_run_worker", worker)
    par.setup(config)
    return json.loads(asyncio.run(par.spawn_agents(tasks)))["results"], log


# ── the schema ───────────────────────────────────────────────────────────────

def test_schema_is_untouched_without_a_usable_file(tmp_path):
    par.setup(None)
    before = json.dumps(_schema())
    assert '"kind"' not in before
    par.setup(_config(tmp_path))
    assert json.dumps(_schema()) == before

    assert _offered(_config(tmp_path, _doc())) == ["knots"]
    assert json.dumps(_schema()) != before
    for bad in ({**_doc(), "schema": 2}, {**_doc(), "tasks": {}}):
        par.setup(_config(tmp_path, bad))               # removes the stale enum
        assert json.dumps(_schema()) == before
    c = _config(tmp_path)
    c.recommendations.file = str(tmp_path / "missing.json")
    par.setup(c)
    assert json.dumps(_schema()) == before


def test_the_addition_is_short_and_carries_no_advice(tmp_path):
    par.setup(None)
    before = json.dumps(_schema())
    par.setup(_config(tmp_path, _doc()))
    after = json.dumps(_schema())
    assert count_tokens_approx(after) - count_tokens_approx(before) <= 60
    assert "secret reason" not in after and "A title" not in after and "acme/" not in after


@pytest.mark.parametrize("change", [
    lambda d, c: d["tasks"]["knots"]["pick"][0].update(model="acme/base"),       # the default
    lambda d, c: d["tasks"]["knots"]["pick"][0].update(confidence="untested"),
    lambda d, c: d["tasks"]["knots"].update(input="image"),
    lambda d, c: d["tasks"]["knots"]["pick"][0].update(model="acme/gone"),       # no entry
    lambda d, c: c.model_entries.pop("box-slow"),
    lambda d, c: setattr(c.model_entries["box-slow"], "model", "acme/slow-v2"),
])
def test_a_kind_that_does_not_qualify_is_not_offered(tmp_path, change):
    d = _doc()
    c = _config(tmp_path)
    change(d, c)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d))
    c.recommendations.file = str(p)
    assert _offered(c) == []
    assert kinds.choose(c, "knots")[1]


def test_text_input_is_offered(tmp_path):
    d = _doc()
    d["tasks"]["knots"]["input"] = "text"
    assert _offered(_config(tmp_path, d)) == ["knots"]


# ── which model a task gets ──────────────────────────────────────────────────

def test_precedence_model_then_kind_then_decision(tmp_path, monkeypatch):
    res, log = _run(_config(tmp_path, _doc()), [
        {"task": "a", "kind": "knots", "model": "gpu"},
        {"task": "b", "kind": "knots"},
        {"task": "c"},
    ], monkeypatch)
    assert [r["model"] for r in res] == ["gpu", "box-slow", "gpu"]
    assert res[0]["recommendation"] == {"kind": "knots", "applied": False,
                                        "reason": "the task names a model"}
    assert res[1]["recommendation"] == {"kind": "knots", "applied": True}
    assert "recommendation" not in res[2]


def test_only_a_recommended_worker_gets_the_longer_limit(tmp_path, monkeypatch):
    c = _config(tmp_path, _doc())
    _, log = _run(c, [{"task": "a", "kind": "knots"}, {"task": "b"}], monkeypatch)
    assert sorted(log) == [("box-slow", 900, True), ("gpu", 600, False)]
    c.parallel.worker_timeout_seconds = 2000
    _, log = _run(c, [{"task": "a", "kind": "knots"}], monkeypatch)
    assert log == [("box-slow", 2000, True)]


def test_without_a_file_a_kind_changes_nothing(tmp_path, monkeypatch):
    c = _config(tmp_path)
    plain = _run(c, [{"task": "a"}, {"task": "b"}], monkeypatch)
    assert _run(c, [{"task": "a", "kind": "knots"}, {"task": "b"}], monkeypatch) == plain


def test_a_file_changed_after_the_start_counts_at_the_next_call(tmp_path, monkeypatch):
    c = _config(tmp_path, _doc())
    assert _run(c, [{"task": "a", "kind": "knots"}], monkeypatch)[1][0][0] == "box-slow"
    d = _doc()
    d["tasks"]["knots"]["pick"][0]["model"] = "acme/mid"
    (tmp_path / "r.json").write_text(json.dumps(d))
    assert _run(c, [{"task": "a", "kind": "knots"}], monkeypatch)[1][0][0] == "box-mid"
    (tmp_path / "r.json").write_text("{")
    res, _ = _run(c, [{"task": "a", "kind": "knots"}], monkeypatch)
    assert (res[0]["model"], res[0]["recommendation"]["applied"]) == ("gpu", False)


def _cloud_pick(d, c):
    d["tasks"]["knots"]["pick"][0].update(model="acme/cloud")


def _paid_pick(d, c):
    _cloud_pick(d, c)
    c.model_entries["cloud"].cost_out_per_1k = 0.01
    c.model_entries["free"] = ModelEntry(base_url="https://free.example.com/v1", model="acme/free")
    c.llm.base_url, c.llm.model = "https://free.example.com/v1", "acme/free"


def _box_session(d, c):
    c.llm.base_url, c.llm.model = BOX, "acme/base"


def _local_session(d, c):
    c.runtime_local_only = True     # a --private session: the LAN is out too
    c.model_entries["here"] = ModelEntry(base_url="http://localhost:9000/v1", model="acme/here")


def _unknown_size(d, c):
    _box_session(d, c)
    del d["models"]["acme/slow"]["npu_percent"]


@pytest.mark.parametrize("change, reason", [
    (lambda d, c: set_model_enabled(c, "box-slow", False), "disabled"),
    (lambda d, c: setattr(c.agent, "model_mode", "cloud"), "not allowed in model-mode cloud"),
    (_local_session, "local-only"),
    (lambda d, c: d["tasks"]["knots"]["pick"][0].update(model="acme/emb"), "embedder"),
    (_cloud_pick, "not in the cloud"),
    (_paid_pick, "not paid"),
    (_box_session, "would unload the session's model"),
    (_unknown_size, "would unload the session's model"),
    (lambda d, c: d["tasks"]["knots"]["pick"][0].update(settings={"top_k": 1}), "top_k"),
    (lambda d, c: d["tasks"]["knots"]["pick"][0].update(settings={"max_tokens": "9"}), "max_tokens"),
    (lambda d, c: d["tasks"]["knots"]["pick"][0].update(settings={"enable_thinking": True}),
     "enable_thinking"),
    (lambda d, c: setattr(c.llm, "think_level", "off"), "changed to off in this session"),
])
def test_a_check_that_fails_runs_todays_choice_and_says_why(tmp_path, monkeypatch, change, reason):
    d = _doc()
    c = _config(tmp_path)
    change(d, c)
    today = _run(c, [{"task": "a"}], monkeypatch)[0][0]["model"]
    (tmp_path / "r.json").write_text(json.dumps(d))
    c.recommendations.file = str(tmp_path / "r.json")
    res, log = _run(c, [{"task": "a", "kind": "knots"}], monkeypatch)
    note = res[0]["recommendation"]
    assert note["applied"] is False and reason in note["reason"]
    assert today and log == [(today, 600, False)]


def test_an_unavailable_model_is_not_picked(tmp_path, monkeypatch, _offline):
    _offline.add("acme/slow")
    res, _ = _run(_config(tmp_path, _doc()), [{"task": "a", "kind": "knots"}], monkeypatch)
    assert res[0]["model"] == "gpu" and "not available" in res[0]["recommendation"]["reason"]


def test_an_unknown_kind_still_runs(tmp_path, monkeypatch):
    res, _ = _run(_config(tmp_path, _doc()), [{"task": "a", "kind": "zzz"}], monkeypatch)
    assert res[0]["output"] == "a" and res[0]["recommendation"]["reason"] == "unknown kind"


def test_swapping_is_allowed_by_the_user_or_when_both_fit(tmp_path):
    c = _config(tmp_path, _doc())
    _box_session(None, c)
    c.recommendations.allow_swap = True
    assert kinds.choose(c, "knots")[0].entry == "box-slow"
    d = _doc()
    d["models"]["acme/slow"]["npu_percent"] = 52
    c = _config(tmp_path, d)
    _box_session(None, c)
    assert kinds.choose(c, "knots")[0].entry == "box-slow"


def test_a_cloud_pick_is_fine_for_a_cloud_session(tmp_path):
    d = _doc()
    _cloud_pick(d, None)
    c = _config(tmp_path, d)
    c.llm.base_url, c.llm.model = "https://other.example.com/v1", "x"
    assert kinds.choose(c, "knots")[0].entry == "cloud"


# ── one device, several models ───────────────────────────────────────────────

def _loads(log):
    """Models on the box in start order, repeats of the same model dropped."""
    box = [m for m, *_ in log if m.startswith("box-")]
    return [m for i, m in enumerate(box) if i == 0 or box[i - 1] != m]


@pytest.mark.parametrize("grouped", [True, False])
def test_a_mixed_call_loads_each_model_once(tmp_path, monkeypatch, grouped):
    d = _doc()
    d["tasks"]["braids"] = _task("acme/mid")
    c = _config(tmp_path, d)
    if not grouped:
        c.parallel.groups = {}
    res, log = _run(c, [
        {"task": "1", "kind": "knots"}, {"task": "2", "kind": "braids"},
        {"task": "3", "model": "box-base"}, {"task": "4"}, {"task": "5", "kind": "knots"},
        {"task": "6", "kind": "braids"}, {"task": "7", "model": "box-base"}, {"task": "8"},
    ], monkeypatch)
    assert [r["output"] for r in res] == list("12345678")       # results stay in task order
    assert sorted(_loads(log)) == ["box-base", "box-mid", "box-slow"]
    assert res[3]["model"] == res[7]["model"] == "gpu"          # others leave the box alone


def test_other_tasks_use_the_box_only_when_nothing_else_is_up(tmp_path, monkeypatch, _offline):
    _offline.add("acme/gpu")
    res, log = _run(_config(tmp_path, _doc()), [
        {"task": "1"}, {"task": "2", "kind": "knots"}, {"task": "3"}, {"task": "4", "kind": "knots"},
    ], monkeypatch)
    assert [r["model"] for r in res] == ["box-base", "box-slow"] * 2
    assert len(_loads(log)) == 2


def test_the_flat_worker_list_avoids_the_device_too(tmp_path, monkeypatch):
    c = _config(tmp_path, _doc())
    c.parallel.decision.enabled = False
    c.parallel.workers = ["box-base", "gpu"]
    assert _run(c, [{"task": "1"}], monkeypatch)[0][0]["model"] == "box-base"
    res, _ = _run(c, [{"task": "1"}, {"task": "2", "kind": "knots"}], monkeypatch)
    assert [r["model"] for r in res] == ["gpu", "box-slow"]


# ── settings on the worker ───────────────────────────────────────────────────

def _worker(tmp_path, settings, level="low"):
    d = _doc()
    d["tasks"]["knots"]["pick"][0]["settings"] = settings
    c = _config(tmp_path, d)
    c.agent.think_level = c.llm.think_level = level
    before = copy.deepcopy(c.llm)
    r, why = kinds.choose(c, "knots")
    assert why == ""
    w = par._worker_config(c, r.entry)
    kinds.apply(w, r)
    assert c.llm == before and c.runtime_model_pinned is False      # the session is untouched
    return w


def test_recommended_settings_replace_the_configured_level(tmp_path):
    w = _worker(tmp_path, {"reasoning_effort": "xhigh", "max_tokens": 32000})
    kw = _build_call_kwargs(w)
    assert (kw["model"], kw["max_tokens"]) == ("acme/slow", 32000)
    assert kw["extra_body"] == {"reasoning_effort": "xhigh"}
    sys_msg = [{"role": "system", "content": "s"}]
    assert _inject_think_hint(sys_msg, w) == sys_msg
    assert w.runtime_model_pinned is True


def test_thinking_off(tmp_path):
    for level in ("low", "off"):
        kw = _build_call_kwargs(_worker(tmp_path, {"enable_thinking": False}, level))
        assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


async def test_run_worker_applies_the_recommendation(tmp_path, monkeypatch):
    import agent.core.turn as turn_mod
    seen = {}

    async def turn(messages, config=None, **_kw):
        seen.update(effort=config.llm.reasoning_effort, out=config.llm.max_output_tokens)
        return "done", messages

    monkeypatch.setattr(turn_mod, "run_turn", turn)
    c = _config(tmp_path, _doc())
    r, _ = kinds.choose(c, "knots")
    res = await par._run_worker("t", r.entry, c, None, 5, set(), recommendation=r)
    assert res["output"] == "done" and seen == {"effort": "xhigh", "out": 32000}
