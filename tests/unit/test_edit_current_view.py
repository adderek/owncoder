"""edit_file returns the post-edit text (`current`), so the model's copy stays fresh."""
from __future__ import annotations

import pytest

from agent.config import Config
from agent.tools.edit_file.core import edit_file
from agent.tools.files import setup as files_setup


@pytest.fixture
def work(tmp_path):
    cfg = Config()
    cfg.tools.working_dir = str(tmp_path)
    cfg.tools.agent_dir = str(tmp_path / ".agent")
    files_setup(cfg)
    return tmp_path


def test_small_file_returned_whole(work):
    (work / "u.py").write_text("# header\n# remove me\n\ndef f():\n    return 1\n")
    r = edit_file(path="u.py", anchor="# remove me\n", replacement="")
    assert r["ok"]
    cur = r["current"]["u.py"]
    assert cur.splitlines()[0] == "1:# header"
    assert "remove me" not in cur
    assert "4:    return 1" in cur


def test_big_file_returns_region_around_change_with_new_numbers(work):
    body = "".join(f"line {i}\n" for i in range(1, 401))
    (work / "big.py").write_text(body)
    r = edit_file(path="big.py", anchor="line 200\n", replacement="NEW A\nNEW B\n")
    cur = r["current"]["big.py"]
    assert "200:NEW A" in cur and "201:NEW B" in cur
    assert "197:line 197" in cur and "203:line 202" in cur, "context shifted by the insert"
    assert "1:line 1\n" not in cur and "line 1\n" not in cur.splitlines()[0]
    assert len(cur.splitlines()) < 12


def test_two_chunks_far_apart_both_shown(work):
    body = "".join(f"line {i}\n" for i in range(1, 401))
    (work / "big.py").write_text(body)
    r = edit_file(chunks=[
        {"path": "big.py", "anchor": "line 10\n", "replacement": "TEN\nTEN2\n"},
        {"path": "big.py", "anchor": "line 300\n", "replacement": "THREE HUNDRED\n"},
    ])
    cur = r["current"]["big.py"]
    assert "10:TEN" in cur and "11:TEN2" in cur
    assert "301:THREE HUNDRED" in cur, "second chunk renumbered after first insert"
    assert "\n...\n" in cur


def test_failed_edit_has_no_current(work):
    (work / "u.py").write_text("a = 1\n")
    r = edit_file(path="u.py", anchor="nope\n", replacement="x")
    assert "current" not in r


# ── edit_view = "region": only the changed part of a small file ──────────────

BODY = "".join(f"line {i}\n" for i in range(1, 101))


@pytest.fixture
def region(work):
    from agent.tools.files import paths
    paths._config.tools.edit_view = "region"
    return work


def test_region_is_the_default(work):
    assert Config().tools.edit_view == "region"
    (work / "s.py").write_text(BODY)
    assert "unchanged" in edit_file(path="s.py", anchor="line 50\n", replacement="NEW\n")["current"]["s.py"]


def test_whole_can_be_asked_for(work):
    from agent.tools.files import paths
    paths._config.tools.edit_view = "whole"
    (work / "s.py").write_text(BODY)
    cur = edit_file(path="s.py", anchor="line 50\n", replacement="NEW\n")["current"]["s.py"]
    assert len(cur.splitlines()) == 100 and "unchanged" not in cur


def test_region_shows_change_and_names_the_rest(region):
    (region / "s.py").write_text(BODY)
    cur = edit_file(path="s.py", anchor="line 50\n", replacement="NEW A\nNEW B\n")["current"]["s.py"]
    ls = cur.splitlines()
    assert ls[0] == "[lines 1-39 unchanged]" and ls[-1] == "[lines 62-101 unchanged]"
    assert ls[1] == "40:line 40" and "50:NEW A" in ls and "51:NEW B" in ls and ls[-2] == "61:line 60"


def test_region_whole_when_most_of_the_file_is_shown(region):
    (region / "s.py").write_text("".join(f"line {i}\n" for i in range(1, 31)))
    cur = edit_file(path="s.py", anchor="line 15\n", replacement="NEW\n")["current"]["s.py"]
    assert len(cur.splitlines()) == 30 and "unchanged" not in cur


def test_region_whole_after_syntax_error(region):
    (region / "s.py").write_text("".join(f"x{i} = {i}\n" for i in range(1, 101)))
    r = edit_file(path="s.py", anchor="x50 = 50\n", replacement="x50 = (\n")
    assert "syntax error" in r["error"]
    assert len(r["current"]["s.py"].splitlines()) == 100


def test_region_whole_after_skipped_chunk(region, monkeypatch):
    from agent.tools.rules import get_rules
    monkeypatch.setattr(get_rules().config.edit, "on_chunk_fail", "skip")
    (region / "s.py").write_text(BODY)
    r = edit_file(chunks=[{"path": "s.py", "anchor": "line 50\n", "replacement": "NEW\n"},
                          {"path": "s.py", "anchor": "nope\n", "replacement": "x"}])
    assert r["skipped"] and len(r["current"]["s.py"].splitlines()) == 100


def test_region_emptied_file(region):
    (region / "s.txt").write_text("only\n")
    assert edit_file(path="s.txt", anchor="only\n", replacement="")["current"]["s.txt"] == ""


def test_region_snapshot_note_does_not_call_a_part_the_file(region, monkeypatch):
    from agent.core import preload
    monkeypatch.setattr(preload, "_snapshot_root", region.resolve())
    monkeypatch.setattr(preload, "_snapshot", {"s.py": "x", "t.py": "x"})
    monkeypatch.setattr(preload, "_noted", set())
    (region / "s.py").write_text(BODY)
    (region / "t.py").write_text("a\nb\n")
    part = edit_file(path="s.py", anchor="line 50\n", replacement="NEW\n")["note"]
    assert "is the file now" not in part and "newest `current`" in part
    assert "is the file now" in edit_file(path="t.py", anchor="a\n", replacement="c\n")["note"]


def test_env_switch(monkeypatch, tmp_path):
    from agent.config import load_config
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AGENT_TOOLS_EDIT_VIEW", "whole")
    assert load_config().tools.edit_view == "whole"


@pytest.fixture
def two_models(work, monkeypatch):
    """Active: "a" (no edit_view of its own); "b" asks for the region."""
    from types import SimpleNamespace
    from agent.config.models import ModelEntry
    from agent.tools.files import paths
    monkeypatch.delenv("AGENT_TOOLS_EDIT_VIEW", raising=False)
    monkeypatch.setattr("agent.core.llm_client.make_llm_client", lambda *a, **k: object())
    cfg = paths._config
    cfg.tools.edit_view = "whole"
    cfg.model_entries = {"a": ModelEntry(base_url="http://x/v1", model="m-a"),
                         "b": ModelEntry(base_url="http://x/v1", model="m-b", edit_view="region")}
    cfg.llm.base_url, cfg.llm.model = "http://x/v1", "m-a"

    def is_region() -> bool:
        (work / "s.py").write_text(BODY)
        return "unchanged" in edit_file(path="s.py", anchor="line 50\n", replacement="NEW\n")["current"]["s.py"]
    return SimpleNamespace(config=cfg, _client=None, token_estimate=lambda: 0, is_region=is_region)


def test_entry_view_follows_the_model_switch(two_models):
    from agent.core.model_tier import apply_entry
    from agent.ui.slash import _apply_model
    assert not two_models.is_region()
    assert _apply_model(two_models, "b")[0] and two_models.is_region()
    assert _apply_model(two_models, "a")[0] and not two_models.is_region()
    assert apply_entry(two_models, two_models.config, "b") and two_models.is_region()


def test_entry_view_overrides_tools_and_env_overrides_both(two_models, monkeypatch):
    cfg = two_models.config
    cfg.tools.edit_view = "region"
    assert two_models.is_region()                       # entry says nothing: inherited
    cfg.model_entries["a"].edit_view = "whole"
    assert not two_models.is_region()
    monkeypatch.setenv("AGENT_TOOLS_EDIT_VIEW", "region")
    assert two_models.is_region()


def test_region_random_edits_never_hide_a_change(region):
    """Shown lines are the file's, shown + unchanged cover it exactly once, and
    everything called unchanged is in the old file, in the same order."""
    import random
    import re
    rnd = random.Random(7)
    seen_part = 0
    for _ in range(600):
        n = rnd.randint(1, 180)
        seps = ["\n"] * 30 + ["\n\n", "\x0c\n", "\x0b", "\u2028"]
        old = "".join(f"w{i}{rnd.choice(seps)}" for i in range(n))
        if rnd.random() < .3:
            old = old.rstrip("\n")
        words = sorted(rnd.sample(range(n), min(n, rnd.randint(1, 4))))
        chunks = []
        for w in words:
            m = re.search(rf"\bw{w}\b(\n?)", old)
            rep = "".join(f"N{w}_{k}\n" for k in range(rnd.randint(0, 5)))
            chunks.append({"path": "r.txt", "anchor": m[0] if old.count(m[0]) == 1 else None,
                           "replacement": rep if m[1] else rep.rstrip("\n")})
        chunks = [c for c in chunks if c["anchor"]]
        if not chunks:
            continue
        rnd.shuffle(chunks)
        with open(region / "r.txt", "w", newline="", encoding="utf-8") as f:
            f.write(old)
        r = edit_file(chunks=chunks)
        assert r.get("ok"), r
        new = (region / "r.txt").read_text(encoding="utf-8").splitlines()
        at, hidden, part = 0, [], False
        for l in r["current"]["r.txt"].split("\n") if new else []:
            g = re.fullmatch(r"\[lines? (\d+)(?:-(\d+))? unchanged\]", l)
            if g:
                a, b = int(g[1]), int(g[2] or g[1])
                assert a == at + 1
                hidden += new[a - 1:b]
                at, part = b, True
            else:
                num, text = l.split(":", 1)
                assert int(num) == at + 1 and new[at] == text
                at += 1
        assert at == len(new)
        seen_part += part
        it = iter(old.splitlines())
        assert all(any(h == o for o in it) for h in hidden)
        assert not any(h.startswith("N") for h in hidden)
    assert seen_part > 150
