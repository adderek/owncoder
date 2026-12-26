"""Review 2026-12-26-agent-review-rest, step 11: the parts of core/ nobody had read."""
from __future__ import annotations

import asyncio
import json
import types

import pytest

from agent.config.models import Config, HookConfig, ModelEntry
from agent.core import checkpoint, checkpoint_store


def _entry(url, model, **kw):
    return ModelEntry(base_url=url, model=model, **kw)


# ── checkpoints ──────────────────────────────────────────────────────────────

@pytest.fixture
def project(tmp_path):
    from agent.tools import files
    cfg = Config()
    cfg.tools.working_dir = str(tmp_path)
    cfg.tools.agent_dir = ".agent"
    cfg.checkpoints.persist = True
    files.setup(cfg)
    checkpoint.setup(cfg)
    yield tmp_path, cfg
    checkpoint.reset()


def _edit(root, name, new):
    """What an edit tool does: write, then journal the text from before."""
    f = root / name
    before = f.read_bytes().decode() if f.exists() else None
    f.write_bytes(new.encode())
    checkpoint.journal_record(name, before, checkpoint.sha_text(new))


def test_crlf_file_survives_restart_and_rollback(project):
    root, cfg = project
    (root / "a.txt").write_bytes(b"one\r\ntwo\r\n")
    cp = checkpoint.create_checkpoint("before")
    _edit(root, "a.txt", "changed\r\n")
    checkpoint.setup(cfg)                       # a new process
    checkpoint.setup(cfg)                       # prune of the first start must keep the blob
    res = checkpoint.rollback_to(cp.id)
    assert (root / "a.txt").read_bytes() == b"one\r\ntwo\r\n"
    assert res["restored"] == ["a.txt"]


def test_failed_rollback_of_a_file_can_be_repeated(project, monkeypatch):
    root, cfg = project
    (root / "a.txt").write_text("a0")
    (root / "b.txt").write_text("b0")
    cp = checkpoint.create_checkpoint("before")
    _edit(root, "a.txt", "a1")
    _edit(root, "b.txt", "b1")
    from agent.tools.files import paths
    real = paths._write_text

    def failing(fpath, content):
        if fpath.name == "a.txt":
            raise OSError("disk full")
        real(fpath, content)

    monkeypatch.setattr(paths, "_write_text", failing)
    assert checkpoint.rollback_to(cp.id)["errors"]
    monkeypatch.setattr(paths, "_write_text", real)
    checkpoint.setup(cfg)
    checkpoint.rollback_to(cp.id)
    assert (root / "a.txt").read_text() == "a0"
    assert (root / "b.txt").read_text() == "b0"


def test_rollback_keeps_the_journal_of_another_agent(project):
    root, cfg = project
    cp = checkpoint.create_checkpoint("before")
    _edit(root, "mine.txt", "x")
    checkpoint_store.append_entry(cfg, {
        "seq": 1, "path": "theirs.txt", "ts": 9e9, "actor": "other-1"}, "their old text")
    checkpoint.rollback_to(cp.id)
    journal, _ = checkpoint_store.load(cfg)
    assert [(e["path"], e["before"]) for e in journal] == [("theirs.txt", "their old text")]


def test_rollback_keeps_a_copy_of_changes_it_did_not_record(project):
    root, cfg = project
    (root / "a.txt").write_text("v0")
    (root / "b.txt").write_text("v0")
    cp = checkpoint.create_checkpoint("before")
    _edit(root, "a.txt", "v1")
    _edit(root, "b.txt", "v1")
    (root / "a.txt").write_text("v1 and the user's own work")
    res = checkpoint.rollback_to(cp.id)
    assert (root / "a.txt").read_text() == "v0"
    assert list(res["changed_elsewhere"]) == ["a.txt"]
    with open(res["changed_elsewhere"]["a.txt"]) as f:
        assert f.read() == "v1 and the user's own work"
    assert "a.txt" in checkpoint.describe_changed(res)


def test_recreated_file_is_journalled_as_created(project):
    root, cfg = project
    from agent.tools.files.write import write_file
    write_file("a.txt", "v0", _confirmed=True)
    write_file("a.txt", "v1", _confirmed=True)
    (root / "a.txt").unlink()
    cp = checkpoint.create_checkpoint("gone")
    write_file("a.txt", "v2", _confirmed=True)
    checkpoint.rollback_to(cp.id)
    assert not (root / "a.txt").exists()


# ── what leaves the machine ──────────────────────────────────────────────────

def test_key_of_the_active_model_is_not_sent_to_another_endpoint():
    from agent.core.llm_client import make_llm_client
    cfg = Config()
    cfg.llm.base_url, cfg.llm.api_key = "https://cloud.example/v1", "sk-main"
    client = make_llm_client(cfg, base_url="http://other.example/v1", api_key="")
    assert client.api_key != "sk-main"
    assert make_llm_client(cfg).api_key == "sk-main"
    assert make_llm_client(cfg, base_url=cfg.llm.base_url).api_key == "sk-main"


SECRET = "ghp_" + "a1B2c3D4e5" * 3 + "f6G7h8"


def test_secret_in_tool_arguments_is_masked_before_a_remote_send():
    from agent.core import model_routing
    cfg = Config()
    cfg.privacy.enabled, cfg.privacy.strategy = True, "redact"
    cfg.llm.base_url = "https://cloud.example/v1"
    args = json.dumps({"path": "x", "content": f'token = "{SECRET}"'})
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": None, "reasoning_content": f"use {SECRET}",
             "tool_calls": [{"id": "1", "type": "function",
                             "function": {"name": "write_file", "arguments": args}}]}]
    out = model_routing.route_privacy(cfg, msgs)
    assert out["action"] == "redact"
    assert SECRET not in json.dumps(out["messages"])
    sent = json.loads(out["messages"][1]["tool_calls"][0]["function"]["arguments"])
    assert sent["path"] == "x"
    assert SECRET in msgs[1]["tool_calls"][0]["function"]["arguments"]   # history untouched


def test_token_watch_log_is_silent_off_the_record(tmp_path, monkeypatch):
    from agent.core import token_watch_diag as diag
    from agent.security import vault
    monkeypatch.setattr(diag, "diag_dir", lambda: tmp_path / "diag")
    monkeypatch.setattr(diag, "enabled", True)
    monkeypatch.setattr(vault, "persist_allowed", lambda: False)
    diag.log({"type": "call", "events": [{"kind": "claim", "text": "said in private"}]})
    assert not list((tmp_path / "diag").glob("*")) if (tmp_path / "diag").exists() else True
    monkeypatch.setattr(vault, "persist_allowed", lambda: True)
    monkeypatch.setattr(vault, "encrypting", lambda: True)
    diag.log({"type": "call", "events": [{"kind": "claim", "text": "said in private"}]})
    logged = "".join(f.read_text() for f in (tmp_path / "diag").glob("*"))
    assert '"claim"' in logged
    assert "said in private" not in logged


# ── hooks and core rules ─────────────────────────────────────────────────────

def test_pre_turn_hook_runs_whatever_its_tools_say(monkeypatch):
    from agent.core import hooks
    cfg = Config()
    cfg.hooks.entries = [HookConfig(event="pre_turn", tools=["edit_file"], command="false",
                                    block=True, origin="user")]

    async def run(h, env, cwd, network=False):
        return 1, "no"

    monkeypatch.setattr(hooks, "_run", run)
    allowed, _ = asyncio.run(hooks.run_pre_turn(cfg, "hello"))
    assert allowed is False


def test_pre_turn_hook_knows_when_the_prompt_was_cut(monkeypatch):
    from agent.core import hooks
    cfg = Config()
    cfg.hooks.entries = [HookConfig(event="pre_turn", command="x", block=True, origin="user")]
    seen = []

    async def run(h, env, cwd, network=False):
        seen.append(env)
        return 0, ""

    monkeypatch.setattr(hooks, "_run", run)
    asyncio.run(hooks.run_pre_turn(cfg, "a" * 9000 + "ACME"))
    asyncio.run(hooks.run_pre_turn(cfg, "é" * 200_000))
    assert seen[0]["USER_PROMPT"].endswith("ACME") and "USER_PROMPT_TRUNCATED" not in seen[0]
    assert seen[1]["USER_PROMPT_TRUNCATED"] == "1"
    assert len(seen[1]["USER_PROMPT"].encode()) < 128 * 1024


def test_unreadable_project_core_does_not_remove_the_shipped_rules(tmp_path):
    from agent.core import core_rules
    cfg = Config()
    cfg.tools.working_dir = str(tmp_path)
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "core.md").write_bytes(b"caf\xe9 rule\n")
    shipped = core_rules._strip_comments(core_rules.CORE_PATH.read_text(encoding="utf-8"))
    assert shipped and shipped in core_rules.load_core(cfg)


# ── model switches ───────────────────────────────────────────────────────────

def _two_models():
    cfg = Config()
    cfg.model_entries = {
        "a": _entry("https://a.example/v1", "a", vision="on", cache_breakpoints="anthropic",
                    max_output_tokens=9000, cache_ttl=300, seed=7),
        "b": _entry("http://localhost:1/v1", "b", vision="off", max_output_tokens=1000,
                    ctx_window=8000, cache_ttl=0),
    }
    from agent.config.loader import _apply_entry_to_llm
    _apply_entry_to_llm(cfg, "a", cfg.model_entries["a"])
    return cfg


def _check_is_b(cfg):
    assert cfg.llm.model == "b"
    assert cfg.llm.vision == "off"
    assert cfg.llm.cache_breakpoints == "off"
    assert cfg.llm.max_output_tokens == 1000
    assert cfg.llm.cache_ttl == 0
    assert cfg.llm.seed is None


def test_failover_takes_every_setting_of_the_new_entry():
    from agent.core.model_routing import switch_to_entry
    cfg = _two_models()
    assert switch_to_entry(cfg, "b") is not None
    _check_is_b(cfg)


def test_auto_tier_takes_every_setting_of_the_new_entry():
    from agent.core.model_tier import apply_entry
    cfg = _two_models()
    assert apply_entry(types.SimpleNamespace(_client=None), cfg, "b")
    _check_is_b(cfg)


def test_escalation_takes_every_setting_of_the_new_entry():
    from agent.core.model_tier import escalate_mid_turn
    cfg = _two_models()
    cfg.auto_tier.enabled, cfg.auto_tier.ladder = True, False
    cfg.auto_tier.strong_entry = "b"
    assert escalate_mid_turn(cfg) is not None
    _check_is_b(cfg)


def test_rejected_request_does_not_cool_the_endpoint_down(monkeypatch):
    import httpx
    from openai import BadRequestError
    from agent.config import model_probe
    from agent.core import llm_retry
    cfg = Config()
    entry = _entry("http://localhost:1/v1", "m")
    monkeypatch.setattr(llm_retry, "role_candidates", lambda *a, **k: [("m", entry)])
    marked = []
    monkeypatch.setattr(model_probe, "mark_rate_limited", lambda *a, **k: marked.append(a))
    resp = httpx.Response(400, request=httpx.Request("POST", "http://localhost:1/v1"))

    class Client:
        def __init__(self):
            self.chat = types.SimpleNamespace(completions=self)

        async def create(self, **kw):
            raise BadRequestError("prompt too long", response=resp, body=None)

        async def close(self):
            pass

    monkeypatch.setattr("agent.core.llm_client.make_llm_client", lambda *a, **k: Client())
    with pytest.raises(BadRequestError):
        asyncio.run(llm_retry.call_role_with_failover(cfg, "summarizer", messages=[]))
    assert marked == []


def test_unreadable_profiles_file_is_not_overwritten(tmp_path, monkeypatch):
    from agent.core import model_profiles
    f = tmp_path / "model_profiles.json"
    monkeypatch.setattr(model_profiles, "profiles_path", lambda: f)
    broken = '{"profiles": {"work": {"pins": {}},}}'
    f.write_text(broken)
    model_profiles.save_profile(Config(), "new", {})
    assert "new" in model_profiles.load_profiles()
    assert any(p.read_text() == broken for p in tmp_path.iterdir())
    f.write_text('{"profiles": ["x"]}')
    assert model_profiles.load_profiles() == {}


# ── what the model and the user are told ─────────────────────────────────────

def test_ledger_still_learns_when_full():
    from agent.core import attempt_ledger as al
    al.reset()
    for i in range(al._MAX_ENTRIES):
        al.record("read_file", {"path": f"f{chr(97 + i % 26)}{i}"}, "{}")
    for _ in range(3):
        entry = al.record("read_file", {"path": "new"}, "{}")
    al.reset()
    assert entry.count == 3


def test_diagnostics_see_edit_file_chunks_and_only_edits(monkeypatch):
    from agent.core import diagnostics
    cfg = Config()
    cfg.diagnostics.enabled = True

    async def check(path, config):
        return [f"{path}: bad"]

    monkeypatch.setattr(diagnostics, "check_path", check)

    def call(name, args):
        return types.SimpleNamespace(
            function=types.SimpleNamespace(name=name, arguments=json.dumps(args)))

    calls = [call("edit_file", {"chunks": [{"path": "a.py"}, {"path": "b.py"}]}),
             call("read_file", {"path": "c.py"})]
    out = asyncio.run(diagnostics.annotate(calls, ['{"ok": true}', '{"content": "x"}'], cfg))
    assert "a.py: bad" in out[0] and "b.py: bad" in out[0]
    assert "_diagnostics" not in out[1]


def test_diff_counts_comment_lines_and_ends_lines():
    from agent.core.changeset import _unified
    diff, added, removed = _unified("q.sql", "-- old\nx", "++ new\ny", 3)
    assert (added, removed) == (2, 2)
    assert "-x\n" in diff and "+y\n" in diff


def test_rounds_of_a_resumed_session_are_all_counted(monkeypatch):
    from agent.core import changeset as c

    def rnd(turn, path, added):
        return c.Changeset(turn_id=turn, files=[c.FileChange(path=path, added=added)])

    # Turn ids start at 1 again in every process.
    log = [rnd(1, "a", 1), rnd(1, "b", 2)]
    monkeypatch.setattr(c, "session_changesets", lambda sid: list(log))
    live = [rnd(1, "b", 2), rnd(1, "c", 4)]          # the first is in the log already
    assert c.session_rollup("s", live).total_added == 7
    roll = c.SessionRollup("s")
    for cs in live:
        roll.add(cs)
    assert roll.changeset().total_added == 7


def test_loop_prompt_keeps_its_lines():
    from agent.core.prompt_loop import parse_loop_args
    action, p = parse_loop_args("5m x3 first line\n\n    indented  code")
    assert (action, p["interval"], p["limit"]) == ("start", 300.0, 3)
    assert p["prompt"] == "first line\n\n    indented  code"


# ── idle naming ──────────────────────────────────────────────────────────────

def test_backfill_keeps_what_another_process_saved(monkeypatch):
    from agent.core import idle_tasks
    from agent.memory import session as ms, session_namer as sn
    disk = {"messages": ["1", "2"]}
    saved = {}
    monkeypatch.setattr(ms, "list_sessions", lambda oldest_first=False: [{"id": "s", "message_count": 2}])
    monkeypatch.setattr(ms, "load_session",
                        lambda sid: (types.SimpleNamespace(id=sid, name=""), list(disk["messages"])))
    monkeypatch.setattr(ms, "save_session",
                        lambda s, m, **kw: saved.update(messages=m, name=s.name, **kw))
    monkeypatch.setattr(sn, "needs_meta", lambda s: not s.name)

    async def meta(session, messages, config):
        disk["messages"].append("3")                  # the other process, meanwhile
        return {"name": "n"}

    monkeypatch.setattr(sn, "generate_session_meta", meta)
    monkeypatch.setattr(sn, "apply_meta", lambda s, m: bool(setattr(s, "name", m["name"]) or True))
    assert asyncio.run(idle_tasks._action_backfill(types.SimpleNamespace(config=Config(), session=None)))
    assert saved["messages"] == ["1", "2", "3"] and saved["name"] == "n"
    assert saved["touch"] is False                    # naming is not activity


def test_backfill_asks_the_model_once_per_sweep(monkeypatch):
    from agent.core import idle_tasks
    from agent.memory import session as ms, session_namer as sn
    asked = []
    monkeypatch.setattr(ms, "list_sessions", lambda oldest_first=False: [
        {"id": s, "message_count": 2} for s in ("x1", "x2", "x3")])
    monkeypatch.setattr(ms, "load_session", lambda sid: (types.SimpleNamespace(id=sid), []))
    monkeypatch.setattr(sn, "needs_meta", lambda s: True)

    async def meta(session, messages, config):
        asked.append(session.id)
        return None                                   # model down

    monkeypatch.setattr(sn, "generate_session_meta", meta)
    agent = types.SimpleNamespace(config=Config(), session=None)
    asyncio.run(idle_tasks._action_backfill(agent))
    assert asked == ["x1"]
    asyncio.run(idle_tasks._action_backfill(agent))
    assert asked == ["x1", "x2"]                      # one that fails does not block the rest
