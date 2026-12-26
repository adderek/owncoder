"""Autouse guards shared by both pytest roots.

`agent/tests` and the superproject's `tests/` are separate conftest trees, and
conftests do not inherit sideways. The second one used to copy these by hand
and drifted: without the policy guard one of its tests left a stale project
root behind and 33 later tests failed. Both now do `from ..._guards import *`,
so a guard added here applies to every test.
"""
from __future__ import annotations

import pytest

__all__ = [
    "_cwd_is_not_the_repo",
    "_no_real_background_compile",
    "_security_policy_does_not_leak",
    "_fresh_probe_cache",
    "_isolated_token_watch_calibration",
    "_isolated_metrics",
]


@pytest.fixture(autouse=True)
def _cwd_is_not_the_repo(monkeypatch, tmp_path_factory):
    """`.agent/` defaults to the current directory, so any test with a plain
    Config() wrote audit rows, prompts and an index into the developer's own."""
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))


@pytest.fixture(autouse=True)
def _no_real_background_compile(monkeypatch):
    """Block prompt_compiler's real background compile thread in every test.

    prompt_compiler.load() spawns a daemon thread (_spawn_compile) that makes
    a live, bare OpenAI() call whenever config.compile_prompts.auto_spawn is
    True — the dataclass default. Any test that exercises a real
    turn/prompt-build path with a plain Config() (many do — not every test
    routes through the _test_helpers.cfg fixture, which explicitly sets
    auto_spawn=False) triggers this: an uncontrolled thread mutating
    prompt_compiler's process-global state and racing with whatever else is
    running, which is what caused test_prompt_compiler.py's intermittent
    A/B-count flakiness under full-suite load.

    Tests that want real spawn behavior patch pc._spawn_compile themselves
    (see _patch_compile_blocking in test_prompt_compiler.py), which takes
    precedence over this default no-op.
    """
    monkeypatch.setattr("agent.prompt_compiler._spawn_compile", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def _security_policy_does_not_leak(monkeypatch):
    """A test that calls policy.setup() must not decide the project root for
    whichever test runs next — results would depend on file order.

    Through monkeypatch, whose undo runs newest first: a test that patches
    `_policy` itself after setup() would otherwise put its own policy back
    after this fixture had cleaned up."""
    from agent.security import path_grants, policy
    monkeypatch.setattr(policy, "_policy", policy._policy)
    monkeypatch.setattr(path_grants, "_grants", list(path_grants._grants))


@pytest.fixture(autouse=True)
def _fresh_probe_cache():
    """Endpoint probe answers must not leak between tests.

    agent.config.probe_cache keeps them process-wide so a startup asks each
    server once. In a test run that means whichever test probed
    http://localhost:8080/v1 first decides what every later one sees, which is
    exactly the kind of ordering dependence that makes a suite flaky.
    """
    from agent.config import probe_cache
    probe_cache.invalidate()
    yield
    probe_cache.invalidate()


@pytest.fixture(autouse=True)
def _isolated_token_watch_calibration(monkeypatch, tmp_path_factory):
    """token_watch learns per-model profiles and writes diagnostics under
    ~/.config/agent; any test that streams with token_stats would otherwise
    write the developer's real files."""
    from agent.core import token_watch_calib
    d = tmp_path_factory.mktemp("twcal")
    monkeypatch.setattr(token_watch_calib, "base_dir", lambda: d)
    monkeypatch.setattr(token_watch_calib, "_legacy_path", lambda: d / "legacy.json")
    token_watch_calib.reset_cache()
    yield
    token_watch_calib.reset_cache()


@pytest.fixture(autouse=True)
def _isolated_metrics(monkeypatch, tmp_path_factory):
    """Reliability and throughput rows feed /models, /perf and the schema-weak
    prompt switch; test turns must not add to the developer's real ones."""
    from agent.metrics import model_history, model_reliability
    import threading
    d = tmp_path_factory.mktemp("metrics")
    monkeypatch.setattr(model_reliability, "_DB_PATH", d / "model_reliability.db")
    monkeypatch.setattr(model_history, "_DB_PATH", d / "model_throughput.db")
    # Connections and schema flags are cached per process: fresh ones, or the
    # first test's database would serve every later test.
    for mod in (model_reliability, model_history):
        monkeypatch.setattr(mod, "_local", threading.local())
        monkeypatch.setattr(mod, "_schema_ready", False)
    monkeypatch.setattr(model_reliability, "_db_ident", None)
