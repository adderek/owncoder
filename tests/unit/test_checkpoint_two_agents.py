"""Several agent processes with checkpoints in one project."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]

_AGENT = """
import sys
from agent.config import Config
from agent.core import checkpoint as ck
from agent.tools.files import setup, write_file
c = Config()
c.tools.working_dir = sys.argv[1]
c.tools.agent_dir = sys.argv[1] + "/.agent"
c.checkpoints.persist = True
c.checkpoints.auto_interval = 0
setup(c)
print("ready", flush=True)
for line in sys.stdin:
    print(repr(eval(line)), flush=True)
"""


class Agent:
    def __init__(self, root):
        self.p = subprocess.Popen(
            [sys.executable, "-c", _AGENT, str(root)], text=True, cwd="/",
            env={**os.environ, "PYTHONPATH": str(REPO)},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert self.p.stdout.readline() == "ready\n"

    def __call__(self, expr):
        self.p.stdin.write(expr + "\n")
        self.p.stdin.flush()
        return eval(self.p.stdout.readline())

    def write(self, name, text):
        assert "error" not in self(f"write_file({name!r}, {text!r})")

    def checkpoint(self, label=""):
        return self(f"ck.create_checkpoint({label!r}).id")

    def rollback(self, cid):
        return self(f"ck.rollback_to({cid!r})")

    def labels(self):
        return self("[c.label for c in ck.list_checkpoints()]")

    def kill(self):
        self.p.kill()
        self.p.communicate()


@pytest.fixture
def start(tmp_path):
    started = []

    def go():
        started.append(Agent(tmp_path))
        return started[-1]
    yield go
    for a in started:
        a.kill()


def test_ids_are_unique_and_none_is_lost(start, tmp_path):
    a, b = start(), start()
    ids = [a.checkpoint("a1"), b.checkpoint("b1"), a.checkpoint("a2"), b.checkpoint()]
    assert len(set(ids)) == 4
    a.kill()
    b.kill()
    assert start().labels() == ["a1", "b1", "a2", ids[3]]


def test_running_agents_checkpoint_cannot_be_rolled_back(start, tmp_path):
    a = start()
    a.write("a", "0")
    cid = a.checkpoint("a")
    a.write("a", "1")
    c = start()
    assert c.labels() == []
    assert "error" in c.rollback(cid)
    assert (tmp_path / "a").read_text() == "1"
    assert a.rollback(cid)["restored"] == ["a"]


def test_rollback_of_a_dead_agents_point_leaves_running_ones_alone(start, tmp_path):
    a, b = start(), start()
    a.write("a", "0")
    cid = a.checkpoint("a")
    a.write("a", "1")
    b.write("b", "0")
    b.write("b", "1")
    a.kill()
    c = start()
    assert c.rollback(cid)["restored"] == ["a"]
    assert (tmp_path / "a").read_text() == "0" and (tmp_path / "b").read_text() == "1"


def test_only_one_agent_takes_over_a_dead_ones_work(start, tmp_path):
    a = start()
    a.write("a", "0")
    cid = a.checkpoint("a")
    a.write("a", "1")
    a.kill()
    c, d = start(), start()
    assert c.labels() == ["a"] and d.labels() == []
    c.rollback(cid)
    c.write("a", "2")
    assert "error" in d.rollback(cid)
    assert (tmp_path / "a").read_text() == "2"


def test_edits_of_two_dead_agents_keep_their_order(start, tmp_path):
    """Each used to count from 1: a point set late by one had a lower number
    than early edits of the other, and those were reverted with it."""
    a, b = start(), start()
    for i in range(3):
        a.write("a", str(i))
    cid = b.checkpoint("b")
    b.write("b", "0")
    a.kill()
    b.kill()
    res = start().rollback(cid)
    assert res["deleted"] == ["b"] and res["restored"] == []
    assert (tmp_path / "a").read_text() == "2"


def test_numbers_are_not_reused_after_a_rollback(start):
    a = start()
    first = a.checkpoint()
    a.write("a", "0")
    later = a.checkpoint()
    a.rollback(first)
    a.kill()
    assert start().checkpoint() not in (first, later)


def test_store_from_before_the_counters(start, tmp_path):
    a = start()
    a.write("a", "0")
    old = a.checkpoint("old")
    a.write("a", "1")
    a.kill()
    store = tmp_path / ".agent/checkpoints"
    (store / "counters.json").unlink()
    for name in ("journal.jsonl", "checkpoints.json"):
        text = (store / name).read_text()
        (store / name).write_text(text.replace('"writer"', '"was"'))
    b = start()
    assert b.labels() == ["old"] and b.checkpoint() != old
    assert b.rollback(old)["restored"] == ["a"]
