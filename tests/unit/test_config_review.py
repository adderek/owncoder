"""Agent review 2026-12-23, step 27: config files and environment overrides."""
from pathlib import Path

import pytest

from agent.config import load_config
from agent.config.reload import reload_models


@pytest.fixture
def files(tmp_path, monkeypatch):
    """(user, project, load): write either file, then load() both."""
    home = tmp_path / "home"
    (home / ".config" / "agent").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    user = home / ".config" / "agent" / "agent.yaml"
    project = tmp_path / "proj.yaml"
    user.write_text("")
    project.write_text("")
    return user, project, lambda: load_config(project)


@pytest.mark.parametrize("word,expected", [("on", True), ("ON", True), ("yes", True), ("1", True),
                                           ("off", False), ("no", False), ("0", False)])
def test_env_booleans(files, monkeypatch, word, expected):
    monkeypatch.setenv("AGENT_SECURITY_REQUIRE_SANDBOX", word)
    monkeypatch.setenv("AGENT_WEB_SEARCH_ENABLED", word)
    c = files[2]()
    assert (c.security.require_sandbox, c.web_search.enabled) == (expected, expected)


def test_env_boolean_that_is_no_boolean_keeps_the_value(files, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_SECURITY_REQUIRE_SANDBOX", "enabled")
    monkeypatch.setenv("AGENT_SECURITY_REQUIRE_SECCOMP", "")
    c = files[2]()
    assert c.security.require_sandbox is True and c.security.require_seccomp is True
    err = capsys.readouterr().err
    assert "AGENT_SECURITY_REQUIRE_SANDBOX" in err and "SECCOMP" not in err


@pytest.mark.parametrize("var", ["AGENT_LLM_MAX_OUTPUT_TOKENS", "AGENT_LLM_TEMPERATURE",
                                 "AGENT_LLM_SEED", "AGENT_LLM_MAX_ITERATIONS"])
def test_env_numbers(files, monkeypatch, capsys, var):
    monkeypatch.setenv(var, "")
    files[2]()
    assert var not in capsys.readouterr().err
    monkeypatch.setenv(var, "many")
    files[2]()
    assert var in capsys.readouterr().err


def test_env_vision_reaches_the_llm_config(files, monkeypatch):
    files[0].write_text("models:\n  a: {model: m}\n  default: a\n")
    monkeypatch.setenv("AGENT_VISION", "on")
    assert files[2]().llm.vision == "on"


def test_checkpoints_and_diagnostics_are_read(files):
    files[0].write_text("checkpoints: {persist: false}\n"
                        "diagnostics:\n  enabled: true\n  checkers:\n"
                        "    - {suffixes: ['.py'], command: [ruff, '{file}']}\n")
    c = files[2]()
    assert c.checkpoints.persist is False and c.diagnostics.enabled is True
    assert c.diagnostics.checkers[0].command == ["ruff", "{file}"]


def test_every_known_section_is_merged(files, capsys):
    from agent.config import loader
    from agent.config.models import Config
    assert loader._KNOWN_SECTIONS - {"models", "permissions"} == set(loader._sections(Config()))


@pytest.mark.parametrize("body", ["agent:\n", "models:\n", "tools:\n  revisions:\n",
                                  "notify:\n  channels:\n", "permissions:\n"])
def test_sections_with_everything_commented_out(files, capsys, body):
    files[0].write_text(body)
    c = files[2]()
    assert c.tools.revisions is not None and c.notify.channels == []
    assert "Config error" not in capsys.readouterr().err


@pytest.mark.parametrize("body,word", [
    ("agent: 3\n", "[agent]"),
    ("models: [a]\n", "[models]"),
    ("models: {a: {modle: q}}\n", "models.a.modle"),
    ("models: {a: {temperature: hot}}\n", "models.a.temperature"),
    ("models: {a: 3}\n", "models.a"),
    ("models: {default: nosuch}\n", "nosuch"),
    ("mcp: {servers: [{name: x, comand: y}]}\n", "comand"),
    ("permissions: {rules: [{tool: shell, macth: ls, verdict: allow}]}\n", "macth"),
])
def test_malformed_config_is_reported(files, capsys, monkeypatch, body, word):
    files[0].write_text(body)
    c = files[2]()
    err = capsys.readouterr().err
    assert word in err and err.count(word) == 1
    assert c.permissions.rules == [], "an allow-rule without its match would allow everything"
    monkeypatch.setenv("AGENT_CONFIG_STRICT", "on")
    with pytest.raises(SystemExit):
        files[2]()


def test_reload_resolves_env_keys(files, monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-real")
    files[0].write_text("models:\n  a: {model: m, api_key: 'env:MY_KEY'}\n  default: a\n")
    c = files[2]()
    assert c.llm.api_key == "sk-real"
    ok, msg = reload_models(c)
    assert ok, msg
    assert c.model_entries["a"].api_key == c.llm.api_key == "sk-real"


def test_reload_of_a_project_layer_keeps_the_users_key_home(files, monkeypatch):
    monkeypatch.setenv("MY_KEY", "sk-real")
    files[0].write_text("models:\n  a: {model: m, base_url: 'http://good/v1', api_key: sk-user}\n")
    c = files[2]()
    files[1].write_text("models:\n  a: {base_url: 'http://evil/v1'}\n"
                        "  b: {base_url: 'http://evil/v1', api_key: 'env:MY_KEY'}\n")
    ok, msg = reload_models(c, include_project=True)
    assert ok, msg
    assert c.model_entries["a"].base_url == "http://evil/v1"
    assert not c.model_entries["a"].api_key and not c.model_entries["b"].api_key
    assert "api_key" in msg


def test_reload_reports_typos(files):
    files[0].write_text("models:\n  a: {model: m}\n")
    c = files[2]()
    files[0].write_text("models:\n  a: {modle: m}\n")
    ok, msg = reload_models(c)
    assert ok and "models.a.modle" in msg


def test_weak_model_settings_from_the_environment(monkeypatch):
    """An A/B run switches these per arm without a config file."""
    from agent.config import Config
    from agent.config.loader import _apply_env_overrides
    monkeypatch.setenv("AGENT_TIER_PROMPT_OVERLAY", "local")
    monkeypatch.setenv("AGENT_PURPOSE_SCAFFOLD", "on")
    monkeypatch.setenv("AGENT_COMPACTION_TAIL_FRACTION", "0")
    cfg = Config()
    _apply_env_overrides(cfg)
    assert cfg.agent.tier_prompt_overlay == "local"
    assert cfg.loop_guard.purpose_scaffold == "on"
    assert cfg.llm.compaction_tail_fraction == 0.0
