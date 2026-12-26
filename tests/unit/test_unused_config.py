"""Config keys must do something: one that is accepted and never read misleads
whoever sets it."""
import ast
import base64
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent
from agent.config import loader
from agent.config.models import Config, WebSearchConfig

ROOT = Path(agent.__file__).parent

# Scenario switches token_watch reads as getattr(cfg, kind).
_READ_BY_VARIABLE_NAME = {"derail", "collapse", "tool_doubt", "claim", "tail", "drift",
                          "no_probs", "session_drift", "regime_change"}


def _declared() -> dict[str, str]:
    tree = ast.parse((ROOT / "config" / "models.py").read_text(encoding="utf-8"))
    return {s.target.id: c.name for c in tree.body if isinstance(c, ast.ClassDef)
            for s in c.body if isinstance(s, ast.AnnAssign)}


def _read() -> set[str]:
    names: set[str] = set()
    for sub in ROOT.iterdir():
        if sub.name in ("tests", "node_modules") or sub.name.startswith("."):
            continue
        for p in ([sub] if sub.suffix == ".py" else sub.rglob("*.py") if sub.is_dir() else []):
            for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
                    names.add(n.attr)
                elif (isinstance(n, ast.Call) and getattr(n.func, "id", "") == "getattr"
                      and len(n.args) > 1 and isinstance(n.args[1], ast.Constant)):
                    names.add(n.args[1].value)
    return names


@pytest.mark.filterwarnings("ignore::SyntaxWarning")
def test_every_config_key_has_a_reader():
    # By name only: a key that shares its name with one in use is not caught.
    read = _read() | _READ_BY_VARIABLE_NAME
    assert {f"{cls}.{k}" for k, cls in _declared().items() if k not in read} == set()


@pytest.mark.parametrize("section, key", [
    ("ui", "syntax_highlight"), ("planning", "max_steps"),
    ("planning", "auto_commit_on_step_complete"), ("recovery", "keep_resolved_days"),
    ("token_watch", "drift_min_samples"), ("asm_analysis", "batch_size"),
])
def test_a_removed_key_is_named_as_removed(section, key, capsys, monkeypatch):
    monkeypatch.setattr(loader, "_problems", [])
    loader._merge_obj(loader._sections(Config())[section], {key: 1}, path=f"{section}.")
    err = capsys.readouterr().err
    assert f"{section}.{key}" in err and "removed" in err and "spelling" not in err


def test_max_result_chars_limits_a_fetched_page(monkeypatch):
    from agent.tools.web_search import main as ws
    cfg = Config()
    cfg.web_search = WebSearchConfig(enabled=True, max_result_chars=100, min_call_interval_s=0)
    monkeypatch.setattr(ws, "_config", cfg)
    monkeypatch.setattr(ws.query_gate, "gate_fetch",
                        lambda url: SimpleNamespace(url=url, pinned_ip="192.0.2.1"))
    monkeypatch.setattr(ws.http_executor, "fetch", lambda *a, **k: {
        "status_code": 200, "headers": {"content-type": "text/plain"},
        "body_base64": base64.b64encode(b"x" * 5000).decode()})
    out = ws.web_fetch("https://example.com/")
    assert out["truncated"] is True and out["full_text"].count("x") < 200
