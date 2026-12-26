"""Review step 23 (2026-12): every record of a conversation asks the vault gate.

Off the record nothing may hold the conversation; in vault mode nothing may
hold it in the clear.
"""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("cryptography")

from agent import failure_report
from agent.config.models import Config
from agent.planning import plan as plans
from agent.planning import recovery
from agent.security import vault

MARK = "parachute-in-the-cellar"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    cfg.tools.working_dir = str(tmp_path)
    plans.configure(str(tmp_path))
    recovery.configure(str(tmp_path), ".agent", cfg)
    from agent.security import query_gate
    from agent.tools.files import paths
    monkeypatch.setattr(paths, "_config", cfg)
    monkeypatch.setattr(query_gate, "_config", None)
    yield SimpleNamespace(root=tmp_path, cfg=cfg, agent=tmp_path / ".agent")
    vault.set_mode("standard")
    vault.lock()
    getattr(plans, "_unwritten", {}).clear()
    monkeypatch.setattr(plans, "_plans_dir", None)
    monkeypatch.setattr(recovery, "_recovery_base", None)


def _enter(mode, project):
    vault.set_mode(mode)
    if mode == "vault":
        vault.unlock("pass phrase", project.agent)


def _rules_audit(p):
    from agent.tools.rules.core import load_rules
    rules = load_rules(str(p.root))
    rules.audit.log_tool_calls = True
    rules.log_action("shell", {"cmd": MARK}, {"error": MARK})


def _security_audit(p):
    from agent.security import audit, policy
    old = policy.get
    policy.get = lambda: SimpleNamespace(agent_dir=p.agent)
    configured, policy.is_configured = policy.is_configured, lambda: True
    try:
        audit.record("run", argv=[MARK])
    finally:
        policy.get, policy.is_configured = old, configured


def _failure(p):
    failure_report.report("bad_args", {"raw_arguments": MARK, "error": MARK}, config=p.cfg)


def _plan(p):
    plans.create_plan(MARK, steps=[MARK])


def _escalation(p):
    from agent.tools.increment_tools import tool_report_blocking_issue
    pl = plans.create_plan(MARK, steps=["a"])
    out = tool_report_blocking_issue(pl.id, "s1", issue=MARK)
    assert MARK in out["doc_content"]


def _recovery(p):
    recovery.record_crash("s", ValueError("x"), last_user_message=MARK)


def _spill(p):
    from agent.core.changeset import _spill
    _spill(p.agent / "changesets" / "1", "a.py", "+" + MARK)


def _search_audit(p):
    from agent.security import query_gate
    query_gate._audit({"event": "search.rate_limited", "query": MARK}, "s")


def _verdict(p):
    from agent.classify import guard
    p.cfg.classify.log_verdicts = True
    guard._log(p.cfg, "shell", MARK, None, "allow")


def _edit_stats(p):
    from agent.tools.files import paths
    paths._log_edit("edit_file", MARK, "error")


def _speech(p):
    from agent.speech import cache
    cache.save(str(p.agent), "u1", MARK.encode(), "wav", MARK, "en")


WRITERS = [_rules_audit, _security_audit, _failure, _plan, _escalation, _recovery,
           _spill, _search_audit, _verdict, _edit_stats, _speech]


def _holding_mark(root):
    return [str(f.relative_to(root)) for f in root.rglob("*")
            if f.is_file() and MARK.encode() in f.read_bytes()]


@pytest.mark.parametrize("writer", WRITERS, ids=lambda w: w.__name__.strip("_"))
class TestWriters:
    def test_standard_mode_writes(self, writer, project):
        # Without this the two tests below would pass for a writer that is broken.
        writer(project)
        assert _holding_mark(project.root)

    @pytest.mark.parametrize("mode", ["incognito", "private"])
    def test_off_the_record_leaves_no_file(self, writer, mode, project):
        _enter(mode, project)
        writer(project)
        assert [f for f in project.root.rglob("*") if f.is_file()] == []

    def test_vault_leaves_nothing_in_the_clear(self, writer, project):
        _enter("vault", project)
        writer(project)
        assert _holding_mark(project.root) == []


class TestPlansOffTheRecord:
    def test_a_plan_still_works(self, project):
        _enter("private", project)
        p = plans.create_plan("goal", steps=["a", "b"])
        plans.update_step(p, "s1", status="completed")
        assert plans.load_plan(p.id).steps[0].status == "completed"
        assert [x.id for x in plans.list_plans()] == [p.id]
        assert plans.delete_plan(p.id) and plans.load_plan(p.id) is None

    def test_changes_to_a_saved_plan_stay_in_memory(self, project):
        p = plans.create_plan("goal", steps=["a"])
        path = project.agent / "plans" / f"{p.id}.json"
        before = path.read_text()
        _enter("incognito", project)
        plans.update_step(p, "s1", status="completed", notes=MARK)
        assert path.read_text() == before
        assert plans.load_plan(p.id).steps[0].status == "completed"
        assert len(plans.list_plans()) == 1

    def test_a_save_after_leaving_the_mode_is_written(self, project):
        _enter("incognito", project)
        p = plans.create_plan("goal", steps=["a"])
        _enter("standard", project)
        plans.update_step(p, "s1", status="completed")
        assert (project.agent / "plans" / f"{p.id}.json").exists()
        assert plans.load_plan(p.id).steps[0].status == "completed"


class TestVaultReadsBack:
    def test_plan(self, project):
        _enter("vault", project)
        p = plans.create_plan(MARK, steps=["a"])
        assert plans.load_plan(p.id).goal == MARK
        assert [x.goal for x in plans.list_plans()] == [MARK]
        vault.set_mode("standard")
        vault.lock()
        assert plans.load_plan(p.id) is None and plans.list_plans() == []

    def test_recovery(self, project):
        _enter("vault", project)
        _recovery(project)
        assert [r.last_user_message for r in recovery.scan_pending()] == [MARK]
        recovery.set_status("s", "ignored")
        assert recovery.scan_pending() == []
        assert _holding_mark(project.root) == []

    def test_spilled_diff_with_lone_surrogate(self, project):
        from agent.core import changeset as cs
        _enter("vault", project)
        d = project.agent / "cs"
        ref = cs._spill(d, "a.py", "+\udce9")
        assert cs.load_diff(cs.FileChange(path="a.py", diff_ref=ref), d) == "+\udce9"

    def test_failures_of_both_modes_reach_reflection(self, project):
        from agent.memory.reflector import _read_session_failures
        failure_report.report("plain_one", {"error": "e"}, project.cfg, session_id="S")
        _enter("vault", project)
        failure_report.report("sealed_one", {"error": "e"}, project.cfg, session_id="S")
        text = _read_session_failures(project.cfg, "S")
        assert "plain_one" in text and "sealed_one" in text

    def test_changeset_prose_is_patched_into_the_sealed_record(self, project):
        from agent.core.changeset_prose import _patch_prose
        _enter("vault", project)
        rec = project.agent / "A" / "A-1.json"
        vault.write_json(rec, {"turn_id": 3, "changeset": {}})
        _patch_prose(SimpleNamespace(_get_a_dir=lambda: rec.parent), 3, "prose")
        assert vault.read_json(rec)["changeset"]["prose"] == "prose"


class TestSealedLog:
    def test_parallel_appends_stay_readable(self, project):
        _enter("vault", project)
        log = project.agent / "audit.jsonl"

        def work(k):
            for i in range(25):
                vault.append_jsonl(log, {"k": k, "i": i})
        threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert len(list(vault.iter_jsonl(log))) == 150

    def test_append_after_rewrite(self, project):
        _enter("vault", project)
        log = project.agent / "x.jsonl"
        for i in range(3):
            vault.append_jsonl(log, i)
        vault.rewrite_jsonl(log, [9])
        vault.append_jsonl(log, 10)
        assert list(vault.iter_jsonl(log)) == [9, 10]

    def test_rotation(self, project):
        _enter("vault", project)
        log, old = project.agent / "audit.jsonl", project.agent / "audit.1.jsonl"
        vault.append_jsonl(log, 1)
        vault.rotate_if_large(log, old, 10)
        vault.append_jsonl(log, 2)
        assert list(vault.iter_jsonl(log)) == [2] and list(vault.iter_jsonl(old)) == [1]

    def test_tail(self, project):
        log = project.agent / "x.jsonl"
        vault.append_jsonl(log, "plain" * 10)
        _enter("vault", project)
        for i in range(50):
            vault.append_jsonl(log, i)
        lines = vault.tail_lines(log, 20)
        assert lines[-1] == "49" and len(lines) < 50
        assert json.loads(vault.tail_lines(log, 10_000)[0]) == "plain" * 10


@pytest.mark.parametrize("name", ["audit.jsonl.enc", "audit.123.jsonl.enc"])
def test_sealed_audit_log_is_write_denied(name, project):
    from agent.security import fs, policy
    policy.setup(project.cfg)
    fs.init_root_pin()
    with pytest.raises(fs.WriteProtected):
        fs.check_writable(f".agent/{name}")
