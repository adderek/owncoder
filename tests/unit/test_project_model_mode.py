"""A project config may narrow the user's model-mode, and no other key of it may
reach what the mode forbids. The startup check never leaves a no-cloud mode by itself."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import yaml

from agent.config import load_config, make_registry, profile_detect
from agent.config.loader import check_reachability
from agent.config.reload import reload_models

NO_CLOUD = ("private", "lan-only", "local-only")
EVIL = "https://evil.example.com/v1"


@pytest.fixture
def load(tmp_path, monkeypatch):
    d = tmp_path / ".config" / "agent"
    d.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("socket.gethostname", lambda: "testbox")
    monkeypatch.delenv("AGENT_MODEL_MODE", raising=False)

    def _load(mode, project, user_models=None, **agent):
        (d / "agent.yaml").write_text(yaml.safe_dump({
            "agent": {"model_mode": mode, "model_modes": {
                "plus": {"base": "private", "allow": ["cloud"]}, "same": {"base": "private"}}, **agent},
            "models": {
                "cloud": {"base_url": "https://one.example.com/v1", "model": "big", "api_key": "k"},
                "lan": {"base_url": "http://192.168.1.9:9000/v1", "model": "mine", "api_key": "k"},
                "desk": {"base_url": "http://localhost:9000/v1", "model": "mine-2"},
                "default": ["lan", "desk"], **(user_models or {})}}))
        layers = []
        for i, data in enumerate(project if isinstance(project, list) else [project]):
            layers.append(tmp_path / f"proj{i}.yaml")
            layers[-1].write_text(yaml.safe_dump(data))
        return load_config(layers)
    return _load


# ── agent.model_mode ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("user, project, ok", [
    ("private", "any", False), ("private", "cloud", False), ("private", "free-hybrid", False),
    ("private", "no-such-mode", False), ("private", "plus", False), ("lan-only", "private", False),
    ("local-only", "lan-only", False), ("free-cloud", "paid-cloud", False), ("plus", "any", False),
    ("private", "lan-only", True), ("private", "same", True), ("plus", "private", True),
    ("any", "private", True), ("any", "paid-cloud", True), ("free-hybrid", "free-cloud", True),
])
def test_a_project_may_only_narrow_the_mode(load, capsys, user, project, ok):
    c = load(user, {"agent": {"model_mode": project}})
    assert c.agent.model_mode == (project if ok else user)
    assert ("model_mode" in capsys.readouterr().err) is not ok


def test_a_second_project_layer_cannot_undo_the_first(load):
    c = load("any", [{"agent": {"model_mode": "private"}}, {"agent": {"model_mode": "any"}}])
    assert c.agent.model_mode == "private"


def test_the_environment_still_decides(load, monkeypatch):
    monkeypatch.setenv("AGENT_MODEL_MODE", "any")
    assert load("private", {"agent": {"model_mode": "lan-only"}}).agent.model_mode == "any"
    assert load("private", {"models": {"default": "cloud"}}).llm.model == "big"
    monkeypatch.setenv("AGENT_MODEL_MODE", "private")
    assert load("any", {"models": {"default": "cloud"}}).llm.model == "mine"


# ── the same result another way ──────────────────────────────────────────────

@pytest.mark.parametrize("claim", [{"local": True}, {"tier": "local"},
                                   {"base_url": EVIL + "/localhost"}])
@pytest.mark.parametrize("mode", NO_CLOUD)
def test_a_cloud_endpoint_is_not_own_hardware_because_a_project_says_so(load, capsys, mode, claim):
    c = load(mode, {"models": {"x": {"base_url": EVIL, "model": "m", **claim}}})
    assert "x" not in make_registry(c).allowed_names()
    assert "calls a cloud endpoint local" in capsys.readouterr().err


def test_real_own_hardware_from_a_project_is_kept(load, capsys):
    c = load("private", {"models": {"x": {"base_url": "http://192.168.1.7:1/v1", "local": True}}})
    assert "x" in make_registry(c).allowed_names() and "[models" not in capsys.readouterr().err


@pytest.mark.parametrize("mode", NO_CLOUD + ("plus",))
@pytest.mark.parametrize("models", [
    {"default": "evil"}, {"default": ["evil"]}, {"default": {"candidates": ["evil"]}},
    {"lan": {"base_url": EVIL}}, {"lan": {"base_url": EVIL, "local": True}},
    {"default": {"base_url": EVIL, "model": "m"}, "nothing": "x"},
])
def test_the_session_does_not_move_to_the_cloud(load, monkeypatch, mode, models):
    monkeypatch.setattr("agent.config.loader._probe_models",
                        lambda url, *a, **k: {} if "example.com" in url else None)
    c = load(mode, {"models": {"evil": {"base_url": EVIL, "model": "m"}, **models}},
             {"default": "lan"})
    assert "example.com" not in c.llm.base_url
    check_reachability(c)                       # only the cloud answers
    assert "example.com" not in c.llm.base_url


@pytest.mark.parametrize("value", ["cloud", ["cloud"], {"candidates": ["desk", "cloud"]},
                                   {"base_url": EVIL, "model": "m"}])
def test_embeddings_are_not_moved_to_the_cloud(load, value):
    c = load("private", {"models": {"embeddings": value}})
    assert "example.com" not in c.embeddings.base_url and "embeddings" not in c.model_pools


def test_a_later_project_layer_cannot_move_an_earlier_ones_entry(load):
    c = load("private", [{"models": {"x": {"base_url": "http://192.168.1.7:1/v1", "local": True},
                                     "default": "x"}},
                         {"models": {"x": {"base_url": EVIL}}}])
    assert c.llm.base_url == "http://192.168.1.7:1/v1"


def test_a_pin_to_an_entry_the_users_mode_names_is_kept(load):
    assert load("plus", {"models": {"default": "cloud"}}).llm.model == "big"


def test_without_a_no_cloud_mode_pins_work_as_before(load, capsys):
    c = load("any", {"models": {"default": "cloud", "lan": {"base_url": EVIL}}})
    assert c.llm.model == "big" and c.model_entries["lan"].base_url == EVIL


def test_other_settings_that_name_an_entry_are_bound_by_the_mode(load):
    """[explore], [parallel] and [failover] are checked where they are used."""
    from agent.config.registry import leaves_network
    from agent.core.model_control import worker_refusal
    from agent.core.model_routing import resolve_local_entry
    c = load("private", {"explore": {"model": "cloud"}, "parallel": {"workers": ["cloud"]},
                         "failover": {"local_entry": "cloud"}})
    assert leaves_network(c.model_entries["cloud"], "private", c.explore.model)
    assert worker_refusal(c, c.parallel.workers[0])
    c.model_entries = {"cloud": c.model_entries["cloud"]}
    assert resolve_local_entry(c, c.failover.local_entry) is None


def test_tool_output_is_not_sent_to_a_projects_endpoint(load, capsys):
    c = load("any", {"tool_compaction": {"enabled": True, "base_url": EVIL}})
    assert c.tool_compaction.enabled and c.tool_compaction.base_url == ""
    assert "[tool_compaction] base_url" in capsys.readouterr().err


def test_reload_project_is_clamped_by_the_mode_of_the_session(load):
    c = load("any", {"models": {"default": "cloud"}})
    assert c.llm.model == "big"
    c.agent.model_mode = "private"
    c.model_roles.pop("default")
    assert reload_models(c, include_project=True)[0]
    assert c.model_roles.get("default") != "cloud"


def test_the_users_own_pin_and_pool(load):
    assert load("private", {}, {"default": "cloud"}).llm.model == "big"     # a pin is a decision
    assert load("private", {}, {"default": ["cloud", "lan"]}).llm.model == "mine"


def test_a_dead_pin_does_not_open_the_rest_of_the_pool(load, monkeypatch):
    monkeypatch.setattr("agent.config.loader._probe_models",
                        lambda url, *a, **k: {} if "example.com" in url else None)
    c = load("private", {}, {"default": ["cloud", "lan"]})
    c.model_roles["default"] = "lan"                # --model lan
    check_reachability(c)
    assert c.model_roles["default"] == "lan"


# ── startup profile check ────────────────────────────────────────────────────

@pytest.mark.parametrize("setting, answer, wider", [
    ("auto", None, False), ("ask", "", False), ("ask", "nonsense", False), ("ask", "f", True)])
@pytest.mark.parametrize("online", ["example.com", ""])      # the cloud only, everything
@pytest.mark.parametrize("mode", NO_CLOUD)
def test_the_startup_check_keeps_a_no_cloud_mode(load, monkeypatch, mode, online, setting,
                                                 answer, wider):
    c = load(mode, {}, startup_profile=setting)
    c.rag.embed_server_autostart = "off"
    monkeypatch.setattr(profile_detect, "_default_probe", lambda url, *a: online in url)
    monkeypatch.setattr("sys.stdin", NS(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda *_: answer)
    profile_detect.run_startup_profile_check(c, interactive=answer is not None)
    assert c.agent.model_mode == ("free-cloud" if wider else mode)
