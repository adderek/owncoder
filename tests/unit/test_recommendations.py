"""The recommendations data file: [recommendations].file (config/recommendations.py)."""
from __future__ import annotations

import json
import logging
import os
import textwrap

import pytest

from agent.config import Config, load_config, recommendations as rec
from agent.config.models import ModelEntry


def doc(**over) -> dict:
    d = {
        "schema": 1, "updated": "2026-01-02", "default": "acme/base", "extra": "ignored",
        "models": {
            "acme/base": {"npu_percent": 40, "owncoder_entry": "box-base"},
            "acme/slow": {"npu_percent": 90, "owncoder_entry": "box-slow", "worker_timeout_s": 900},
        },
        "tasks": {
            "knots": {"title": "Knots", "pick": [{"model": "acme/slow", "confidence": "measured",
                                                  "settings": {"reasoning_effort": "high"}}]},
            "sums": {"title": "Sums", "pick": [{"model": "acme/base"}]},
        },
    }
    d.update(over)
    return d


ENTRIES = {"box-base": ModelEntry(model="acme/base"), "box-slow": ModelEntry(model="acme/slow"),
           "elsewhere": ModelEntry(model="acme/slow")}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(rec, "_cache", {})


def _write(path, data, mtime=None):
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    if mtime:
        os.utime(path, (mtime, mtime))
    return str(path)


def test_a_good_file_resolves_to_the_mapped_entry(tmp_path):
    d = rec.load(_write(tmp_path / "r.json", doc()))
    r = rec.resolve(d, "knots", ENTRIES)
    assert (r.model, r.entry, r.timeout_s) == ("acme/slow", "box-slow", 900)
    assert r.settings == {"reasoning_effort": "high"}
    assert rec.resolve(d, "nope", ENTRIES) is None
    assert rec.offered_kinds(d, ENTRIES) == ["knots"]


def test_home_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    _write(tmp_path / "r.json", doc())
    assert rec.load("~/r.json") is not None


@pytest.mark.parametrize("content", [
    "{broken", "[]", "\udcff", json.dumps(doc(schema=2)), json.dumps(doc(schema=True)),
    json.dumps(doc(tasks=[])), json.dumps(doc(models={"m": 1})), json.dumps(doc(default=None)),
    json.dumps(doc(tasks={"k": {"pick": []}})), json.dumps(doc(tasks={"k": {"pick": ["m"]}})),
    json.dumps(doc(tasks={"k": {"pick": [{"model": "m", "settings": 3}]}})),
    json.dumps(doc(models={"m": {"owncoder_entry": ["x"]}})),
    json.dumps(doc(tasks={"k": {"pick": [{"model": "m"}], "avoid": 1}})),
    "[" * 100_000, json.dumps(doc(pad="x" * rec.MAX_BYTES)),
])
def test_a_file_that_cannot_be_used_is_one_warning(tmp_path, caplog, content):
    p = tmp_path / "r.json"
    p.write_bytes(content.encode("utf-8", "surrogateescape"))
    with caplog.at_level(logging.WARNING):
        assert [rec.load(str(p)) for _ in range(3)] == [None] * 3
    assert len(caplog.records) == 1
    assert rec.read(str(p))[1]


def test_missing_directory_and_relative_path(tmp_path, caplog, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write(tmp_path / "r.json", doc())
    with caplog.at_level(logging.WARNING):
        for path in (str(tmp_path / "none.json"), str(tmp_path), "r.json"):
            assert rec.load(path) is None and rec.load(path) is None
    assert len(caplog.records) == 3
    assert rec.read("") == (None, "")           # off: nothing to report


def test_a_changed_file_is_read_again(tmp_path):
    p = tmp_path / "r.json"
    first = rec.load(_write(p, doc(), 1000))
    assert rec.load(str(p)) is first
    _write(p, doc(default="acme/slow"), 2000)
    assert rec.load(str(p))["default"] == "acme/slow"
    _write(p, "{", 3000)
    assert rec.load(str(p)) is None
    _write(p, doc(), 4000)
    assert rec.load(str(p)) == first


def test_an_entry_serving_another_model_does_not_count(tmp_path):
    d = rec.load(_write(tmp_path / "r.json", doc()))
    entries = {**ENTRIES, "box-slow": ModelEntry(model="acme/slow-v2")}
    assert rec.resolve(d, "knots", entries).entry is None
    assert rec.offered_kinds(d, entries) == []
    assert rec.resolve(d, "knots", {"elsewhere": ENTRIES["elsewhere"]}).entry is None


def test_kind_ids_are_checked_and_limited(tmp_path):
    good = {f"k{i}": {"pick": [{"model": "acme/slow"}]} for i in range(20)}
    bad = {k: {"pick": [{"model": "acme/slow"}]} for k in ("Bad", "a b", "x" * 41, "a\n", "")}
    d = rec.load(_write(tmp_path / "r.json", doc(tasks={**bad, **good})))
    assert list(d["tasks"]) == [f"k{i}" for i in range(12)]


@pytest.mark.parametrize("value, want", [(1800, 1800), (-5, 0), ("9", 0), (True, 0), (10 ** 30, 0)])
def test_worker_timeout_is_a_sane_number_or_ignored(tmp_path, value, want):
    d = doc()
    d["models"]["acme/slow"]["worker_timeout_s"] = value
    d = rec.load(_write(tmp_path / "r.json", d))
    assert rec.resolve(d, "knots", ENTRIES).timeout_s == want


# ── config section ───────────────────────────────────────────────────────────

def test_off_by_default():
    c = Config()
    assert (c.recommendations.file, c.recommendations.allow_swap) == ("", False)


def test_only_the_user_layer_sets_it(tmp_path, monkeypatch, capsys):
    d = tmp_path / ".config" / "agent"
    d.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("socket.gethostname", lambda: "testbox")
    (d / "agent.yaml").write_text("recommendations:\n  file: /home/me/r.json\n")
    proj = tmp_path / "proj.yaml"
    proj.write_text(textwrap.dedent("""
        recommendations:
          file: /clone/r.json
          allow_swap: true
    """))
    c = load_config(proj)
    assert (c.recommendations.file, c.recommendations.allow_swap) == ("/home/me/r.json", False)
    assert "[recommendations] allow_swap, file from a project config ignored" in capsys.readouterr().err
