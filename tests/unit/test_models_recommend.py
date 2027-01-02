"""/models recommend shows the recommendations file the same in all three UIs."""
from __future__ import annotations

import builtins
import datetime
import json
from types import SimpleNamespace as NS

import pytest

import agent.ui.readline_loop as readline_loop
from agent.config import Config, recommendations as rec
from agent.config.models import ModelEntry
from agent.tests.unit.test_slash_parity import _terminal
from agent.ui.http.slash import _handle_slash
from agent.ui.slash import handle_models_toggle

DOC = {
    "schema": 1, "updated": datetime.date.today().isoformat(), "default": "acme/base",
    "models": {"acme/base": {"owncoder_entry": "base"}, "acme/slow": {"owncoder_entry": None}},
    "tasks": {
        "knots": {"title": "Untying knots", "limits": "Short ropes only.",
                  "pick": [{"model": "acme/slow", "settings": {"max_tokens": 9}, "why": "most right",
                            "confidence": "measured"},
                           {"model": "acme/base", "why": "faster", "confidence": "weak"}],
                  "avoid": [{"model": "acme/base", "settings": {"reasoning_effort": "low"},
                             "why": "wrong\nanswers"}]},
        "sums": {"title": "Adding up", "pick": [{"model": "acme/base"}]},
    },
}


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(rec, "_cache", {})
    c = Config()
    c.ui.bell_on_input_request = False
    c.model_entries = {"base": ModelEntry(model="acme/base")}
    return c


def _use(cfg, tmp_path, content) -> None:
    p = tmp_path / "r.json"
    p.write_text(content if isinstance(content, str) else json.dumps(content))
    cfg.recommendations.file = str(p)


async def _terminal_says(cfg, arg, monkeypatch, capsys):
    app = _terminal(NS(config=cfg), NS(id="s", mode="standard"))
    app._refresh_token_bar = lambda: None
    await app._run_slash("/models", arg)
    return "\n".join(app.out)


async def _browser_says(cfg, arg, monkeypatch, capsys):
    out = []
    ui = NS(server=NS(_agent=NS(config=cfg)), session=None, bus=NS(publish=out.append))
    await _handle_slash(ui, "/models", arg)
    return "\n".join(e["text"] for e in out)


async def _readline_says(cfg, arg, monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "400")
    server = NS(_agent=NS(config=cfg), get_ui_config=lambda: {"theme": cfg.ui.theme},
                get_llm_info=lambda: {"model": "m", "ctx_window": 1}, set_session_id=lambda s: None,
                pending_background_count=lambda: 0)
    lines = iter([f"/models {arg}", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda *_: next(lines))
    await readline_loop.simple_loop(NS(config=cfg, _session_mode="standard"), None, server)
    return capsys.readouterr().out


@pytest.mark.parametrize("says", [_terminal_says, _browser_says, _readline_says])
async def test_a_good_a_bad_and_no_file(cfg, tmp_path, monkeypatch, capsys, says):
    assert "No recommendations" in await says(cfg, "recommend", monkeypatch, capsys)
    _use(cfg, tmp_path, DOC)
    text = await says(cfg, "recommend", monkeypatch, capsys)
    assert "knots — Untying knots: acme/slow → no entry · max_tokens=9 · measured" in text
    assert "sums — Adding up: acme/base → base" in text
    text = await says(cfg, "recommend knots", monkeypatch, capsys)
    assert "alternative: acme/base → base · weak" in text
    _use(cfg, tmp_path, "{")
    assert "cannot be used" in await says(cfg, "recommend", monkeypatch, capsys)


def test_one_kind_in_detail(cfg, tmp_path):
    _use(cfg, tmp_path, DOC)
    assert handle_models_toggle(cfg, "recommend knots") == (True, (
        "knots — Untying knots\n"
        "  pick: acme/slow → no entry · max_tokens=9 · measured\n"
        "    most right\n"
        "  alternative: acme/base → base · weak\n"
        "    faster\n"
        "  avoid: acme/base → base · reasoning_effort=low\n"
        "    wrong answers\n"
        "  limits: Short ropes only."))
    assert handle_models_toggle(cfg, "recommend zzz") == (
        False, "Unknown kind 'zzz'. Known: knots, sums")


@pytest.mark.parametrize("days, old", [(90, False), (91, True)])
def test_an_old_file_says_so(cfg, tmp_path, days, old):
    date = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
    _use(cfg, tmp_path, {**DOC, "updated": date})
    head = handle_models_toggle(cfg, "recommend")[1].splitlines()[0]
    assert date in head and ("older than 90 days" in head) is old
    _use(cfg, tmp_path, {**DOC, "updated": "soon"})
    assert "no date" in handle_models_toggle(cfg, "recommend")[1]


async def test_a_remote_server_has_no_local_config():
    out = []
    await _handle_slash(NS(server=NS(), session=None, bus=NS(publish=out.append)),
                        "/models", "recommend")
    assert out[0]["error"] and "local" in out[0]["text"]
