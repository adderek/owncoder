"""[agent].model_modes: a built-in mode plus exactly the entries it names."""
from __future__ import annotations

import textwrap
from types import SimpleNamespace as NS

import pytest

from agent.config import Config, active_mode, load_config, make_registry, mode_allows
from agent.config import profile_detect
from agent.config.loader import _resolve_role_pools, check_reachability
from agent.config.models import ModelEntry
from agent.config.registry import mode_ordered, read_custom_modes
from agent.config.validate import validate_config
from agent.core import simple_select
from agent.core.llm_retry import role_candidates
from agent.core.model_mode import mode_names, run_mode_command
from agent.core.turn_errors import try_failover


@pytest.fixture
def cfg(monkeypatch):
    down: set = set()
    monkeypatch.setattr("agent.config.model_probe.entry_available", lambda e, *a, **k: e.model not in down)
    monkeypatch.setattr("agent.config.model_probe.is_rate_limited", lambda *a, **k: False)
    monkeypatch.setattr("agent.config.loader._probe_models",
                        lambda url, *a, **k: None if url in down else {})
    c = Config()
    c.down = down
    c.model_entries = {
        "named": ModelEntry(base_url="https://one.example.com/v1", model="big", cost_out_per_1k=0.01),
        "twin": ModelEntry(base_url="https://two.example.com/v1", model="big"),
        "same": ModelEntry(base_url="https://one.example.com/v1", model="big"),
        "desk": ModelEntry(base_url="http://localhost:9000/v1", model="mine"),
        "lan": ModelEntry(base_url="http://192.168.1.9:9000/v1", model="mine-2"),
    }
    c.agent.model_modes = {"mine-plus": {"base": "private", "allow": ["named"]}}
    c.agent.model_mode = "mine-plus"
    c.model_roles = {"default": "desk"}
    c.llm.base_url, c.llm.model = "http://localhost:9000/v1", "mine"
    return c


def _allowed(c):
    return make_registry(c).allowed_names()


def test_private_is_this_machine_and_the_lan(cfg):
    cfg.agent.model_mode = "private"
    assert _allowed(cfg) == ["desk", "lan"]


def test_the_base_plus_exactly_the_named_entry(cfg):
    assert _allowed(cfg) == ["named", "desk", "lan"]
    # An entry judged without its name gets only what the base allows.
    assert not mode_allows(cfg.model_entries["named"], active_mode(cfg))


def test_without_definitions_the_mode_is_the_plain_name(cfg):
    cfg.agent.model_modes = {}
    for name in ("private", "any", "no-such-mode"):
        cfg.agent.model_mode = name
        assert active_mode(cfg) is cfg.agent.model_mode


@pytest.mark.parametrize("modes, allowed, warning", [
    ({"m": {"base": "privat", "allow": ["named"]}}, ["desk", "lan"], "not a built-in mode"),
    ({"m": {"allow": ["named"]}}, ["desk", "lan"], "not a built-in mode"),
    ({"m": {"base": "private", "allow": ["nmed", "named"]}}, ["named", "desk", "lan"], "no entry 'nmed'"),
    ({"m": {"base": "private", "allow": "named"}}, ["desk", "lan"], "must be a list"),
    ({"m": "private"}, ["desk", "lan"], "must be a mapping"),
    ({"m": {"base": "private", "alow": ["named"]}}, ["desk", "lan"], "unknown key 'alow'"),
    ({"other": {"base": "any"}}, ["desk", "lan"], "agent.model_mode = 'm' is not supported"),
    ({"m m": {"base": "any"}}, ["desk", "lan"], "one word"),
])
def test_a_mistake_is_reported_and_never_widens(cfg, modes, allowed, warning):
    cfg.agent.model_modes, cfg.agent.model_mode = modes, "m"
    assert _allowed(cfg) == allowed
    assert any(warning in i for i in validate_config(cfg))


@pytest.mark.parametrize("name, base", [("any", "private"), ("private", "any")])
def test_a_clash_with_a_built_in_name_is_no_wider_than_either(cfg, name, base):
    cfg.agent.model_modes = {name: {"base": base, "allow": ["named"]}}
    cfg.agent.model_mode = name
    assert _allowed(cfg) == ["desk", "lan"]
    assert any("built-in mode" in i for i in validate_config(cfg))


def test_an_entry_changed_by_a_project_is_not_allowed(cfg):
    cfg.project_model_entries = {"named"}
    assert _allowed(cfg) == ["desk", "lan"]
    assert any("project config" in p for p in read_custom_modes(cfg)[1])


def test_a_valid_mode_passes_validation(cfg):
    assert not [i for i in validate_config(cfg) if "mode" in i]


# ── own hardware first, nothing else after ───────────────────────────────────

def test_pools_take_the_named_entry_last(cfg):
    assert mode_ordered(cfg.model_entries, list(cfg.model_entries), active_mode(cfg)) == \
        ["desk", "lan", "named"]


def test_startup_pools(cfg):
    cfg.model_roles = {}
    cfg.model_pools = {"default": ["twin", "named", "lan"], "summarizer": ["twin", "named", "desk"]}
    check_reachability(cfg)
    assert cfg.model_roles == {"default": "lan", "summarizer": "desk"}
    cfg.model_roles = {}
    cfg.down |= {"http://192.168.1.9:9000/v1", "http://localhost:9000/v1"}
    _resolve_role_pools(cfg)
    assert cfg.model_roles == {"summarizer": "named"}
    cfg.model_roles = {}
    cfg.down.add("https://one.example.com/v1")
    _resolve_role_pools(cfg)
    assert cfg.model_roles == {}                    # "twin" answers, and is not taken


def test_failover_order(cfg):
    cfg.failover.enabled = True
    seen = []
    for _ in range(4):
        cfg.down.add(cfg.llm.model)
        if try_failover(cfg) is None:
            break
        seen.append(cfg.llm.base_url)
    assert seen == ["http://192.168.1.9:9000/v1", "https://one.example.com/v1"]


def test_failover_from_the_named_entry_goes_home_not_to_a_peer(cfg):
    cfg.failover.enabled = True
    cfg.llm.base_url, cfg.llm.model = "https://one.example.com/v1", "big"
    assert try_failover(cfg) is not None and cfg.llm.model == "mine"


def test_a_private_session_stays_local_whatever_the_mode(cfg):
    from agent.core.agent import Agent
    cfg.failover.enabled = cfg.runtime_local_only = True
    cfg.down |= {"mine", "mine-2"}
    assert try_failover(cfg) is None
    with pytest.raises(ValueError, match="Private mode"):
        Agent._validate_private_mode(NS(_session_mode="private", config=cfg))


def test_roles_take_the_named_entry_last(cfg):
    assert [n for n, _ in role_candidates(cfg, "judge")] == ["desk", "lan", "named"]
    cfg.model_roles["judge"] = "twin"                # pinned, but not allowed
    assert "twin" not in [n for n, _ in role_candidates(cfg, "judge")]
    cfg.model_roles["judge"] = "named"               # pinned and allowed
    assert role_candidates(cfg, "judge")[0][0] == "named"


def test_idle_work_is_not_offloaded_to_the_named_entry(cfg):
    assert make_registry(cfg).background.model == "mine"
    cfg.agent.model_modes["mine-plus"]["base"] = "free-hybrid"
    del cfg.model_entries["twin"], cfg.model_entries["same"]
    assert make_registry(cfg).background.model == "mine-2"      # the free LAN entry, as in the base


def test_workers(cfg, monkeypatch):
    import asyncio
    import json
    from agent.tools.parallel import main as par

    async def worker(task, model_name, *a, **kw):
        await asyncio.sleep(0.005)
        return {"model": model_name, "output": "ok", "error": None, "tokens": {}}

    monkeypatch.setattr(par, "_run_worker", worker)
    cfg.parallel.enabled = cfg.parallel.decision.enabled = True
    cfg.model_pools = {"default": ["named", "twin", "desk"]}
    par.setup(cfg)

    def models(tasks):
        return [(r["model"], r["error"] is None)
                for r in json.loads(asyncio.run(par.spawn_agents(tasks)))["results"]]

    assert models([{"task": "a"}]) == [("desk", True)]
    assert models([{"task": "a", "model": "named"}, {"task": "b", "model": "twin"}]) == [
        ("named", True), ("twin", False)]


# ── switching and showing it ─────────────────────────────────────────────────

def test_mode_command(cfg):
    cfg.agent.model_mode = "private"
    assert "mine-plus" in run_mode_command(cfg, "")
    out = run_mode_command(cfg, "mine-plus")
    assert cfg.agent.model_mode == "mine-plus"
    assert "private; also allowed by name: named" in out
    assert "mine-plus" in run_mode_command(cfg, "bogus") and cfg.agent.model_mode == "mine-plus"


def test_switching_moves_the_default_to_own_hardware_first(cfg):
    cfg.agent.model_mode, cfg.model_roles["default"] = "any", "twin"
    cfg.model_pools["default"] = ["named", "twin", "lan"]
    run_mode_command(cfg, "mine-plus")
    assert cfg.model_roles["default"] == "lan"


def test_the_browser_offers_it(cfg):
    from agent.ui.http.state import _HttpUI
    ui = _HttpUI.__new__(_HttpUI)
    ui.server, ui.mode_chosen = NS(_agent=NS(config=cfg)), True
    cfg.model_pools["default"] = ["named", "lan"]
    info = ui.mode_pick_info()
    assert info["mode"] == "mine-plus"
    assert info["choices"][-1] == {"mode": "mine-plus", "first": "lan"}
    assert mode_names(cfg)[-1] == "mine-plus"


def test_simple_selector_state(cfg):
    assert simple_select.state(cfg)["raw"]["mode"] == "mine-plus"
    simple_select.apply(cfg, {"where": "local"})
    assert cfg.agent.model_mode == "private"
    simple_select.apply(cfg, {"where": "auto"})
    assert cfg.agent.model_mode == "mine-plus"


@pytest.mark.parametrize("answer, mode", [(None, "mine-plus"), ("", "mine-plus"),
                                          ("other", "other"), ("f", "free-cloud")])
def test_the_startup_check_keeps_it(cfg, monkeypatch, capsys, answer, mode):
    cfg.agent.model_modes["other"] = {"base": "private"}
    cfg.agent.startup_profile = "auto" if answer is None else "ask"
    cfg.rag.embed_server_autostart = "off"
    monkeypatch.setattr(profile_detect, "_default_probe", lambda *a: True)
    monkeypatch.setattr("sys.stdin", NS(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda *_: answer)
    profile_detect.run_startup_profile_check(cfg, interactive=answer is not None)
    assert cfg.agent.model_mode == mode


YAML = """
    agent:
      model_mode: mine-plus
      model_modes:
        mine-plus: {base: private, allow: [named]}
        second: {base: private}
    models:
      named: {base_url: "https://one.example.com/v1", model: big}
      lan: {base_url: "http://192.168.1.9:9000/v1", model: mine}
"""


def test_config_files_and_environment(tmp_path, monkeypatch, capsys):
    d = tmp_path / ".config" / "agent"
    d.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("socket.gethostname", lambda: "testbox")
    (d / "agent.yaml").write_text(textwrap.dedent(YAML))
    assert {"named", "lan"} <= set(_allowed(load_config()))
    assert "mode" not in capsys.readouterr().err

    monkeypatch.setenv("AGENT_MODEL_MODE", "second")
    assert "named" not in _allowed(load_config())
    monkeypatch.delenv("AGENT_MODEL_MODE")

    proj = tmp_path / "proj.yaml"
    proj.write_text("agent:\n  model_modes:\n    mine-plus: {base: any}\n")
    c = load_config(proj)
    assert c.agent.model_modes["mine-plus"] == {"base": "private", "allow": ["named"]}
    assert "model_modes from a project config ignored" in capsys.readouterr().err
    proj.write_text("models:\n  named: {model: other}\n")
    assert "named" not in _allowed(load_config(proj))
