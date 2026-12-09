"""Model-availability probe: flag a role red when its configured model is not
live on the endpoint (e.g. summarizer points at a model the server doesn't have).
"""
import agent.config.model_probe as mp
from agent.config import Config
from agent.config.models import ModelEntry
from agent.core import model_status


def test_model_in_server_fuzzy():
    ids = {"Qwen_Qwen3-27B-IQ4_NL.gguf"}
    assert mp.model_in_server("qwen_qwen3-27b-iq4_nl", ids)  # ext-stripped
    assert mp.model_in_server("Qwen_Qwen3-27B", ids)         # prefix/substring
    assert not mp.model_in_server("google_gemma-4-26B", ids)
    assert not mp.model_in_server("", ids)


def test_list_endpoint_models_no_url():
    assert mp.list_endpoint_models("") is None


def test_list_endpoint_models_excludes_failed_presets(monkeypatch):
    # llama.cpp router advertises presets whose load crashed (missing weights)
    # with status.failed=true — those must not count as available.
    import io
    import json as _json
    import urllib.request

    payload = _json.dumps({"data": [
        {"id": "good-model", "status": {"value": "loaded"}},
        {"id": "broken-model", "status": {"value": "unloaded", "exit_code": 1, "failed": True}},
        {"id": "bare-model"},
    ]}).encode()

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=3: _Resp(payload))
    ids = mp.list_endpoint_models("http://localhost:8081/v1")
    assert ids == {"good-model", "bare-model"}


def test_list_endpoint_models_includes_aliases(monkeypatch):
    # A router preset answers to its aliases as well as to its id. When the
    # configured entry is named by an alias, dropping those names made the entry
    # read as "model not advertised": every availability probe (tier ladder,
    # failover candidates) marked it down while ordinary traffic kept working,
    # because /chat/completions resolves aliases and the /models match did not.
    import io
    import json as _json
    import urllib.request

    payload = _json.dumps({"data": [
        {"id": "ornith15-35b-q4km", "aliases": ["ornith-10-35B", "workhorse"]},
        {"id": "other", "alias": "single-alias"},
        {"id": "plain"},
    ]}).encode()

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=3: _Resp(payload))
    ids = mp.list_endpoint_models("http://localhost:8081/v1")
    assert ids == {"ornith15-35b-q4km", "ornith-10-35B", "workhorse",
                   "other", "single-alias", "plain"}


def test_entry_named_by_a_router_alias_is_available(monkeypatch):
    mp.clear_availability_cache()
    monkeypatch.setattr(mp, "list_endpoint_models",
                        lambda url, key="", timeout=2: {"ornith15-35b-q4km", "ornith-10-35B"})
    # NB: ModelEntry takes the model by keyword already used by `_unlisted`, so
    # build the entry directly rather than overriding it through **kw.
    entry = ModelEntry(base_url="https://api.example.com", api_key="k",
                       model="ornith-10-35B")
    assert mp.entry_available(entry) is True


def test_clearing_a_cooldown_makes_the_pair_available_again(monkeypatch):
    mp.clear_availability_cache()
    monkeypatch.setattr(mp, "list_endpoint_models",
                        lambda url, key="", timeout=2: {"heavy-35B"})
    entry = ModelEntry(base_url="https://api.example.com", api_key="k", model="heavy-35B")
    mp.mark_rate_limited(entry.base_url, entry.model, cooldown_s=300.0)
    assert mp.entry_available(entry) is False
    mp.clear_rate_limited(entry.base_url, entry.model)
    assert mp.entry_available(entry) is True


def test_check_availability_offline_summarizer(monkeypatch):
    cfg = Config()
    cfg.llm.base_url = "http://localhost:8080/v1"
    cfg.llm.model = "Qwen_Qwen3-27B"
    cfg.embeddings.base_url = "http://localhost:8080/v1"
    cfg.embeddings.model = "nomic-embed-text"
    # Summarizer configured to a model the server does NOT serve.
    cfg.model_entries = {
        "summarizer": ModelEntry(
            base_url="http://localhost:8080/v1", model="google_gemma-4-26B-it"
        )
    }
    cfg.model_roles = {"summarizer": "summarizer"}

    served = {"Qwen_Qwen3-27B-IQ4_NL", "nomic-embed-text"}
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=3: set(served))

    avail = mp.check_model_availability(cfg)
    assert avail["llm"] is True
    assert avail["emb"] is True
    assert avail["sum"] is False  # gemma not served → offline


def test_check_availability_endpoint_down(monkeypatch):
    cfg = Config()
    cfg.llm.base_url = "http://localhost:8080/v1"
    cfg.llm.model = "Qwen"
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=3: None)
    avail = mp.check_model_availability(cfg)
    assert avail["llm"] is False  # unreachable endpoint → not available


def test_summarizer_fallback_follows_llm(monkeypatch):
    cfg = Config()
    cfg.llm.base_url = "http://localhost:8080/v1"
    cfg.llm.model = "Qwen"
    cfg.model_entries = {}
    cfg.model_roles = {}
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=3: {"Qwen"})
    avail = mp.check_model_availability(cfg)
    # No dedicated summarizer entry → mirrors llm (online), not "offline".
    assert avail["sum"] is True


def test_availability_cache_roundtrip():
    model_status.set_availability({"llm": True, "sum": False})
    snap = model_status.get_availability()
    assert snap["llm"] is True and snap["sum"] is False


def test_models_table_live_column(monkeypatch):
    from io import StringIO
    from rich.console import Console
    from agent.ui.slash import _render_models_table

    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=3: {"served-model"})

    cfg = Config()
    cfg.model_entries = {
        "good": ModelEntry(base_url="http://localhost:8080/v1", model="served-model"),
        "bad": ModelEntry(base_url="http://localhost:8080/v1", model="missing-model"),
    }
    cfg.model_roles = {"default": "good", "summarizer": "bad"}

    buf = StringIO()
    Console(file=buf, width=300, no_color=True).print(_render_models_table(cfg))
    out = buf.getvalue()
    assert "live" in out  # column header present
    # ✓ for the served model, ✗ for the missing one
    assert "✓" in out and "✗" in out

    # probe=False → no network, no marks
    buf2 = StringIO()
    Console(file=buf2, width=300, no_color=True).print(_render_models_table(cfg, probe=False))
    assert "✓" not in buf2.getvalue() and "✗" not in buf2.getvalue()


# ── assume_available: models an endpoint serves but does not advertise ────────
# DeepSeek's dated preview aliases answer completions while /models lists only
# the stable ids; private deployments and curated gateways behave the same.
# Without the opt-out those entries are dropped from the ladder as "offline"
# even though every call to them succeeds.

def _unlisted(**kw) -> ModelEntry:
    return ModelEntry(base_url="https://api.example.com", api_key="k",
                      model="preview-alias-expires-on-0910", **kw)


def test_unlisted_model_is_unavailable_by_default(monkeypatch):
    mp.clear_availability_cache()
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=2: {"stable-1"})
    assert mp.entry_available(_unlisted()) is False


def test_assume_available_waives_the_catalog_check(monkeypatch):
    mp.clear_availability_cache()
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=2: {"stable-1"})
    assert mp.entry_available(_unlisted(assume_available=True)) is True


def test_assume_available_still_needs_a_live_endpoint(monkeypatch):
    mp.clear_availability_cache()
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=2: None)
    assert mp.entry_available(_unlisted(assume_available=True)) is False


def test_assume_available_respects_rate_limit_cooldown(monkeypatch):
    mp.clear_availability_cache()
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=2: {"stable-1"})
    entry = _unlisted(assume_available=True)
    mp.mark_rate_limited(entry.base_url, entry.model)
    try:
        assert mp.entry_available(entry) is False
    finally:
        mp.clear_availability_cache()


def test_check_availability_honours_assume_available(monkeypatch):
    cfg = Config()
    cfg.llm.base_url = "https://api.example.com"
    cfg.llm.model = "preview-alias-expires-on-0910"
    cfg.model_entries = {}
    cfg.model_roles = {}
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=3: {"stable-1"})

    assert mp.check_model_availability(cfg)["llm"] is False
    cfg.llm.assume_available = True
    assert mp.check_model_availability(cfg)["llm"] is True


def test_ladder_keeps_an_unlisted_entry(monkeypatch):
    """The gate that actually kept the model out of routing."""
    from agent.core.model_tier import build_ladder

    cfg = Config()
    cfg.agent.model_mode = "any"
    cfg.model_entries = {
        "listed": ModelEntry(base_url="https://api.example.com", model="stable-1",
                             params_b=100.0),
        "unlisted": _unlisted(params_b=200.0),
    }
    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=2: {"stable-1"})

    mp.clear_availability_cache()
    assert [n for n, _ in build_ladder(cfg)] == ["listed"]

    cfg.model_entries["unlisted"].assume_available = True
    mp.clear_availability_cache()
    assert sorted(n for n, _ in build_ladder(cfg)) == ["listed", "unlisted"]


def test_entry_loads_the_flag_from_config(tmp_path, monkeypatch):
    """`assume_available = true` in a config file reaches the entry and llm."""
    from pathlib import Path

    from agent.config.loader import load_config

    home = tmp_path / "home"
    (home / ".config" / "agent").mkdir(parents=True)   # no user/device layers
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    project = tmp_path / "agent.toml"
    project.write_text(
        "[models.solo]\n"
        'base_url = "https://api.example.com"\n'
        'model = "preview-alias-expires-on-0910"\n'
        "assume_available = true\n"
        "\n"
        "[models]\n"
        'default = "solo"\n'
    )
    cfg = load_config(project)
    assert cfg.model_entries["solo"].assume_available is True
    assert cfg.llm.assume_available is True


def test_live_switch_carries_the_flag(monkeypatch):
    """A `/model` switch (and auto-tier's) must copy assume_available too.

    config.llm is what the status probe reads; leaving the previous entry's
    value behind reports the newly-active model offline (or, worse, online).
    """
    from types import SimpleNamespace

    from agent.core.model_tier import apply_entry
    from agent.ui.slash import _apply_model

    def _cfg() -> Config:
        cfg = Config()
        cfg.model_entries = {
            "listed": ModelEntry(base_url="https://a.example.com", model="stable-1"),
            "unlisted": _unlisted(assume_available=True),
        }
        cfg.llm.base_url = "https://a.example.com"
        cfg.llm.model = "stable-1"
        return cfg

    monkeypatch.setattr("agent.core.llm_client.make_llm_client",
                        lambda *a, **k: object())

    cfg = _cfg()
    agent = SimpleNamespace(config=cfg, _client=None, token_estimate=lambda: 0)
    ok, _ = _apply_model(agent, "unlisted")
    assert ok and cfg.llm.assume_available is True

    cfg = _cfg()
    agent = SimpleNamespace(config=cfg, _client=None)
    assert apply_entry(agent, cfg, "unlisted") is True
    assert cfg.llm.assume_available is True

    # …and switching back clears it, rather than leaving a stale waiver behind.
    assert apply_entry(agent, cfg, "listed") is True
    assert cfg.llm.assume_available is False


def test_models_table_honours_assume_available(monkeypatch):
    """An unlisted entry with assume_available shows live, not ✗ (any role).

    Regression: the /model table's live column ignored assume_available, so a
    served-but-unadvertised model (the exact case the flag exists for) rendered
    as down — reading as "cannot set it as summarizer".
    """
    from io import StringIO
    from rich.console import Console
    from agent.ui.slash import _render_models_table

    monkeypatch.setattr(mp, "list_endpoint_models", lambda url, key="", timeout=3: {"stable-1"})

    cfg = Config()
    cfg.model_entries = {
        "listed": ModelEntry(base_url="http://localhost:8080/v1", model="stable-1"),
        "assumed": ModelEntry(base_url="http://localhost:8080/v1",
                              model="preview-alias", assume_available=True),
        "missing": ModelEntry(base_url="http://localhost:8080/v1", model="gone"),
    }
    cfg.model_roles = {"default": "listed"}

    buf = StringIO()
    Console(file=buf, width=300, no_color=True).print(_render_models_table(cfg))
    lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
    assumed_line = next(ln for ln in lines if ln.startswith("assumed"))
    missing_line = next(ln for ln in lines if ln.startswith("missing"))
    assert "✓" in assumed_line and "✗" not in assumed_line
    assert "✗" in missing_line


def test_models_table_description_column():
    from io import StringIO
    from rich.console import Console
    from agent.ui.slash import _render_models_table

    def render(cfg):
        buf = StringIO()
        Console(file=buf, width=400, no_color=True).print(_render_models_table(cfg, probe=False))
        return buf.getvalue()

    cfg = Config()
    cfg.model_entries = {
        "a": ModelEntry(model="m1", description="fast and good"),
        "b": ModelEntry(model="m2"),
    }
    cfg.model_roles = {"default": "a"}
    out = render(cfg)
    assert "description" in out and "fast and good" in out

    cfg.model_entries["a"].description = ""
    out = render(cfg)
    assert "description" not in out  # absent everywhere -> layout unchanged


def test_models_overview_carries_description_and_declared_facts(tmp_path, monkeypatch):
    """The HTTP UI models panel renders description + details from this JSON."""
    from types import SimpleNamespace
    from agent.ui_server.local import LocalUIServer

    monkeypatch.setenv("HOME", str(tmp_path))  # keep metrics lookups off the real home
    cfg = Config()
    cfg.model_entries = {
        "a": ModelEntry(model="m1", description="fast and good", params_b=35.0,
                        tokens_per_sec=115, thinking=True, think_budget=2048,
                        agentic_index=48),
        "b": ModelEntry(model="m2"),
    }
    cfg.model_roles = {"default": "a"}
    srv = LocalUIServer.__new__(LocalUIServer)
    srv._agent = SimpleNamespace(config=cfg)
    rows = {r["name"]: r for r in srv.models_overview()["entries"]}
    a, b = rows["a"], rows["b"]
    assert a["description"] == "fast and good"
    assert (a["params_b"], a["declared_tps"], a["think_budget"], a["agentic_index"]) == (35.0, 115, 2048, 48)
    assert b["description"] == "" and b["params_b"] == 0.0 and b["think_budget"] is None
