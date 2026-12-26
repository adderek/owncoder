"""Review 2026-12-26-agent-review-rest: security/review.py, ipc/, model_probe."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import types
from unittest.mock import patch

import pytest

from agent.security import review, vault

ONE = '[{"line": 1, "severity": "high", "class": "overflow", "detail": "bug"}]'


# ── /security review ─────────────────────────────────────────────────────────

def _cfg(root):
    return types.SimpleNamespace(
        tools=types.SimpleNamespace(working_dir=str(root), agent_dir=".agent"),
        security=types.SimpleNamespace(airgap=False),
    )


@pytest.fixture
def model(monkeypatch):
    """Replace the model: set .answer(system, user) -> text | Exception | (text, finish)."""
    m = types.SimpleNamespace(answer=lambda system, user: "[]", asked=[])

    async def call(config, role, *, messages, **kw):
        system, user = messages[0]["content"], messages[1]["content"]
        m.asked.append(user)
        out = m.answer(system, user)
        if isinstance(out, Exception):
            raise out
        text, finish = out if isinstance(out, tuple) else (out, "stop")
        choice = types.SimpleNamespace(
            message=types.SimpleNamespace(content=text), finish_reason=finish)
        return types.SimpleNamespace(choices=[choice]), "m", None

    monkeypatch.setattr("agent.core.llm_retry.call_role_with_failover", call)
    entry = types.SimpleNamespace(base_url="http://localhost:1/v1", api_key="", model="m")
    monkeypatch.setattr("agent.config.make_registry",
                        lambda c: types.SimpleNamespace(default=entry, role=lambda *a, **k: entry))
    return m


def _is_judge(system):
    return system == review._CRITIQUE_SYSTEM


def test_failed_calls_are_not_reported_as_clean(tmp_path, model):
    (tmp_path / "a.c").write_text("int x;\n")
    model.answer = lambda s, u: ConnectionError("refused")
    out = review.run_review_command(_cfg(tmp_path), "")
    assert "No vulnerabilities reported" not in out
    assert "refused" in out
    # ... and the file is still to be read.
    model.answer = lambda s, u: ONE if not _is_judge(s) else "[]"
    assert "overflow" in review.run_review_command(_cfg(tmp_path), "")


@pytest.mark.parametrize("answer", [
    ('[{"line": 1, "severity": "high", "class": "over', "length"),
    "I could not analyse this file.",
    "",
])
def test_unreadable_answer_is_not_reported_as_clean(tmp_path, model, answer):
    (tmp_path / "a.c").write_text("int x;\n")
    model.answer = lambda s, u: answer
    out = review.run_review_command(_cfg(tmp_path), "")
    assert "No vulnerabilities reported" not in out
    assert "already reviewed" not in review.run_review_command(_cfg(tmp_path), "")


def test_cut_off_answer_keeps_its_complete_findings(tmp_path, model):
    (tmp_path / "a.c").write_text("int x;\n")
    cut = ONE[:-1] + ', {"line": 2, "severity": "lo'
    model.answer = lambda s, u: "[]" if _is_judge(s) else (cut, "length")
    out = review.run_review_command(_cfg(tmp_path), "")
    assert "overflow" in out
    assert "already reviewed" not in review.run_review_command(_cfg(tmp_path), "")


def test_edit_during_review_is_read_next_time(tmp_path, model):
    src = tmp_path / "a.c"
    src.write_text("int x;\n")

    def answer(s, u):
        src.write_text("int changed;\n")
        os.utime(src, (2_000_000_000, 2_000_000_000))
        return "[]"
    model.answer = answer
    review.run_review_command(_cfg(tmp_path), "")
    model.asked.clear()
    review.run_review_command(_cfg(tmp_path), "")
    assert any("int changed" in u for u in model.asked)


def test_quick_second_edit_is_noticed(tmp_path, model):
    src = tmp_path / "a.c"
    src.write_text("int x;\n")
    os.utime(src, ns=(10**18, 10**18))
    review.run_review_command(_cfg(tmp_path), "")
    src.write_text("int y;\n")
    os.utime(src, ns=(10**18 + 5 * 10**8, 10**18 + 5 * 10**8))
    model.asked.clear()
    review.run_review_command(_cfg(tmp_path), "")
    assert any("int y" in u for u in model.asked)


def test_part_above_the_window_cap_is_read_next(tmp_path, model, monkeypatch):
    monkeypatch.setattr(review, "_MAX_WINDOWS", 2)
    monkeypatch.setattr(review, "_WINDOW_LINES", 10)
    monkeypatch.setattr(review, "_OVERLAP", 0)
    (tmp_path / "big.c").write_text("".join(f"L{i};\n" for i in range(50)))
    (tmp_path / "small.c").write_text("tiny;\n")
    for _ in range(3):
        review.run_review_command(_cfg(tmp_path), "")
    seen = "\n".join(model.asked)
    assert all(f": L{i};" in seen for i in range(50))
    assert "tiny;" in seen
    assert len(model.asked) == 6        # nothing was read twice
    assert "already reviewed" in review.run_review_command(_cfg(tmp_path), "")


def test_line_as_text_and_mixed_lines(tmp_path, model):
    (tmp_path / "a.c").write_text("memcpy(d, s, n);\nfree(p);\nfree(p);\n")
    found = json.dumps([
        {"line": "1", "severity": "high", "class": "overflow", "detail": "a"},
        {"line": "L2-3", "severity": "high", "class": "double-free", "detail": "b"},
        {"line": [3], "severity": "high", "class": "uaf", "detail": "c"},
        {"line": 3, "severity": "high", "class": "x|y\nz", "detail": "d"},
    ])
    judged = []

    def answer(s, u):
        if _is_judge(s):
            judged.append(u)
            return "[]"
        return found
    model.answer = answer
    out = review.run_review_command(_cfg(tmp_path), str(tmp_path))
    assert all(c in out for c in ("overflow", "double-free", "uaf"))
    assert "memcpy(d, s, n);" in judged[0]
    rows = [ln for ln in out.splitlines() if ln.startswith("| high")]
    assert len(rows) == 4 and all(r.count("|") == 6 for r in rows)


def test_verdict_with_text_index_and_null_reason(tmp_path, model):
    (tmp_path / "a.c").write_text("int x;\nint y;\n")
    found = json.dumps([{"line": 1, "class": "aaa", "detail": "d"},
                        {"line": 2, "class": "bbb", "detail": "d"}])
    verdicts = '[{"i": "0", "verdict": "drop", "reason": null}, {"i": [1]}, {"i": 1, "verdict": "keep"}]'
    model.answer = lambda s, u: verdicts if _is_judge(s) else found
    out = review.run_review_command(_cfg(tmp_path), str(tmp_path))
    assert "reported issues: 1" in out and "1 dropped by self-critique" in out


def test_critique_judges_every_finding(tmp_path, model):
    (tmp_path / "a.c").write_text("int x;\n" * 100)
    found = json.dumps([{"line": i, "class": "c", "detail": "d"} for i in range(1, 91)])

    def answer(s, u):
        if not _is_judge(s):
            return found
        items = json.loads(u.split("```json\n")[1].split("\n```")[0])
        return json.dumps([{"i": it["i"], "verdict": "drop", "reason": "r"} for it in items])
    model.answer = answer
    out = review.run_review_command(_cfg(tmp_path), str(tmp_path))
    assert "reported issues: 0" in out and "90 dropped" in out


def test_failed_critique_is_reported(tmp_path, model):
    (tmp_path / "a.c").write_text("int x;\n")
    model.answer = lambda s, u: ConnectionError("judge down") if _is_judge(s) else ONE
    out = review.run_review_command(_cfg(tmp_path), str(tmp_path))
    assert "overflow" in out and "judge down" in out


def test_symlink_out_of_the_tree_is_not_sent(tmp_path, model):
    secret = tmp_path / "home" / "secret.py"
    secret.parent.mkdir()
    secret.write_text("TOKEN = 'hunter2'\n")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.c").write_text("int x;\n")
    (repo / "conf.py").symlink_to(secret)
    review.run_review_command(_cfg(repo), "")
    assert model.asked and not any("hunter2" in u for u in model.asked)


def test_blank_files_cost_no_call(tmp_path, model):
    (tmp_path / "__init__.py").write_text("\n")
    assert "all blank" in review.run_review_command(_cfg(tmp_path), ".")
    (tmp_path / "a.c").write_text("int x;\n")
    review.run_review_command(_cfg(tmp_path), "")
    assert len(model.asked) == 1
    assert "already reviewed" in review.run_review_command(_cfg(tmp_path), "")


def test_pods_directory_is_skipped(tmp_path):
    (tmp_path / "Pods").mkdir()
    (tmp_path / "Pods" / "a.m").write_text("x\n")
    assert review._select_files(str(tmp_path)) == []


@pytest.mark.parametrize("mode", ["incognito", "private"])
def test_nothing_is_written_off_the_record(tmp_path, model, mode):
    (tmp_path / "a.c").write_text("int x;\n")
    model.answer = lambda s, u: "[]" if _is_judge(s) else ONE
    vault.set_mode(mode)
    try:
        assert "overflow" in review.run_review_command(_cfg(tmp_path), ".")
        out = review.run_review_command(_cfg(tmp_path), "confirm .")
    finally:
        vault.set_mode("standard")
    assert not (tmp_path / ".agent").exists()
    assert "off the record" in out


def test_new_and_fixed_compare_one_target(tmp_path, model):
    for d in ("one", "two"):
        (tmp_path / d).mkdir()
        (tmp_path / d / f"{d}.c").write_text("int x;\n")
    model.answer = lambda s, u: "[]" if _is_judge(s) else ONE
    cfg = _cfg(tmp_path)
    review.run_review_command(cfg, "one")
    assert "+1 new, -0 fixed" in review.run_review_command(cfg, "two")


def test_failed_run_does_not_call_findings_fixed(tmp_path, model):
    (tmp_path / "a.c").write_text("int x;\n")
    model.answer = lambda s, u: "[]" if _is_judge(s) else ONE
    cfg = _cfg(tmp_path)
    review.run_review_command(cfg, ".")
    model.answer = lambda s, u: ConnectionError("refused")
    assert "-1 fixed" not in review.run_review_command(cfg, ".")
    model.answer = lambda s, u: "[]"
    assert "-1 fixed" in review.run_review_command(cfg, ".")


@pytest.mark.parametrize("text", ["[]", "null", '{"findings": 3}', '{"findings": [1]}', "{"])
def test_damaged_state_files_do_not_stop_a_review(tmp_path, model, text):
    (tmp_path / "a.c").write_text("int x;\n")
    d = tmp_path / ".agent" / "security"
    (d / "review_history").mkdir(parents=True)
    (d / "review_state.json").write_text(text)
    (d / "review_history" / "latest.json").write_text(text)
    assert "LLM vulnerability review" in review.run_review_command(_cfg(tmp_path), "")
    assert "LLM vulnerability review" in review.run_review_command(_cfg(tmp_path), ".")


def test_confirm_does_not_take_findings_of_an_older_run(tmp_path, model, monkeypatch):
    (tmp_path / "a.c").write_text("int x;\n")
    (tmp_path / "docs").mkdir()
    model.answer = lambda s, u: "[]" if _is_judge(s) else ONE
    cfg = _cfg(tmp_path)
    review.run_review_command(cfg, ".")
    monkeypatch.setattr("agent.security.verify._generate_sync",
                        lambda *a: pytest.fail("confirmed a finding of another run"))
    assert "No source files" in review.run_review_command(cfg, "confirm docs")


def test_confirm_of_one_file(tmp_path, model, monkeypatch):
    src = tmp_path / "mod.py"
    src.write_text("def f(): pass  # HERE\n")
    model.answer = lambda s, u: "[]" if _is_judge(s) else ONE
    asked = {}

    async def generate(config, finding, target):
        from agent.security import verify
        asked["excerpt"] = verify._excerpt(target, finding.path, finding.line)
        return "def test_x():\n    assert True\n"

    def run_test(target, path):
        asked["cwd"] = target
        return 0, ""
    monkeypatch.setattr("agent.security.verify._generate", generate)
    monkeypatch.setattr("agent.security.verify._run_test", run_test)
    review.run_review_command(_cfg(tmp_path), "confirm mod.py")
    assert "HERE" in asked["excerpt"]
    assert os.path.isdir(asked["cwd"])


def test_confirm_reports_a_failed_generation(tmp_path, model, monkeypatch):
    (tmp_path / "a.c").write_text("int x;\n")
    model.answer = lambda s, u: "[]" if _is_judge(s) else ONE
    monkeypatch.setattr("agent.security.verify._generate_sync",
                        lambda *a: "# verify generation failed: refused")
    out = review.run_review_command(_cfg(tmp_path), "confirm .")
    assert "generation failed: refused" in out
    assert not list((tmp_path / ".agent").rglob("test_poc_*.py"))


@pytest.mark.parametrize("arg", ["review", "review deep", "review confirm .", "review ensemble sub"])
def test_banner_counts_what_will_be_read(tmp_path, arg):
    from agent.security.secaudit import _security_start_banner
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.c").write_text("int x;\n")
    assert "reading 1 source file(s)" in _security_start_banner(_cfg(tmp_path), arg.split())


def test_evolve_takes_confidence_in_words(tmp_path, monkeypatch):
    from agent.security import evolve
    monkeypatch.setattr(evolve, "_own_findings_material", lambda c: "x")

    async def distill(config, material):
        return [{"title": "a", "confidence": "high"}, {"title": "b", "confidence": 0.9}]
    monkeypatch.setattr(evolve, "_distill", distill)
    assert "2 candidate" in evolve.run_evolve_command(_cfg(tmp_path), "")


# ── ipc ──────────────────────────────────────────────────────────────────────

def _ipc(monkeypatch, turn, **kw):
    from agent.ipc.controller import run_turn_ipc
    monkeypatch.setattr("agent.core.turn.run_turn", turn)
    return run_turn_ipc([], None, None, **kw)


async def test_turn_cancelled_from_inside_does_not_hang(monkeypatch):
    async def turn(**kw):
        raise asyncio.CancelledError
    task = asyncio.ensure_future(_ipc(monkeypatch, turn))
    done, _ = await asyncio.wait([task], timeout=2)
    if not done:
        task.cancel()
    assert done and task.cancelled()


async def test_events_of_a_stopped_turn_reach_the_callbacks(monkeypatch):
    started = asyncio.Event()

    async def turn(**kw):
        try:
            started.set()
            await asyncio.sleep(60)
        finally:
            kw["on_usage"]({"output": 7})
    usage = []
    task = asyncio.ensure_future(_ipc(monkeypatch, turn, on_usage=usage.append))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert usage == [{"output": 7}]


async def test_no_token_callback_means_no_streaming(monkeypatch):
    seen = {}

    async def turn(**kw):
        seen.update(kw)
        return "ok", []
    await _ipc(monkeypatch, turn)
    assert seen["on_token"] is None
    await _ipc(monkeypatch, turn, on_token=lambda t: None)
    assert seen["on_token"] is not None


def test_frame_survives_half_an_emoji():
    from agent.ipc import TokenEvent, decode_event, encode_event
    frame = encode_event(TokenEvent("zażółć \ud83d"))
    frame.encode("utf-8")
    assert decode_event(frame).token == "zażółć \ud83d"
    assert "zażółć" in encode_event(TokenEvent("zażółć"))


async def test_failed_turn_reaches_the_remote_client():
    from agent.ui_server.remote_bridge import RemoteBridge
    frames = []

    class Inner:
        fail = True

        async def chat(self, text, session_id, on_token=None, **kw):
            if self.fail:
                on_token("half")
                raise RuntimeError("model gone: /home/me/secret")
            on_token("fresh")
            return "fresh"
    inner = Inner()
    bridge = RemoteBridge(inner, lambda f: frames.append(json.loads(f)))
    with pytest.raises(RuntimeError):
        await bridge.chat("q")
    assert [f["type"] for f in frames] == ["token", "error"]
    assert "model gone" in frames[1]["error"]["message"]
    assert not frames[1]["error"]["traceback"]
    frames.clear()
    inner.fail = False
    await bridge.chat("q")
    assert frames[0]["token"] == "fresh"


async def test_stopped_turn_ends_for_the_remote_client():
    from agent.ui_server.remote_bridge import RemoteBridge
    frames = []

    class Inner:
        async def chat(self, text, session_id, on_token=None, **kw):
            on_token("half")
            raise asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await RemoteBridge(Inner(), lambda f: frames.append(json.loads(f))).chat("q")
    assert [f["type"] for f in frames] == ["token", "turn_end"]


def test_view_model_survives_a_null_usage():
    from agent.ui_server.view_model import ViewModel
    vm = ViewModel()
    vm.apply_frame({"v": 1, "type": "usage", "data": None})
    vm.apply_frame({"v": 1, "type": "usage", "data": {"input": None, "output": 3}})
    assert vm.status.output_tokens == 3


# ── model_probe ──────────────────────────────────────────────────────────────

URL = "http://gpu:1/v1"


def _config(**entries):
    from agent.config.models import Config, ModelEntry
    c = Config()
    c.model_entries = {n: ModelEntry(**{"base_url": URL, **e}) for n, e in entries.items()}
    c.embeddings.base_url = ""
    return c


@pytest.fixture
def server():
    """Serve GETs from .pages {url suffix: json}; .asked collects the URLs."""
    s = types.SimpleNamespace(pages={}, asked=[], keys=[])

    class Resp:
        def __init__(self, data):
            self.data = data

        def read(self, *a):
            return json.dumps(self.data).encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        s.asked.append(url)
        s.keys.append(req.get_header("Authorization"))
        for suffix, data in s.pages.items():
            if url.endswith(suffix):
                return Resp(data)
        raise OSError("refused")
    with patch("urllib.request.urlopen", urlopen):
        yield s


PROPS = {"default_generation_settings": {"n_ctx": 32768}, "model_path": "/m/x.gguf"}
PRESET = {"id": "qwen-27b-preset", "aliases": ["qwen3.6"],
          "status": {"value": "unloaded", "args": ["llama-server", "--ctx-size", "65536"]}}


def test_props_context_size_where_llama_server_puts_it(server):
    from agent.config.model_probe import enrich_model_entries, refresh_ctx_windows
    server.pages = {"/models": {"data": [{"id": "x", "meta": {"n_ctx_train": 262144}}]},
                    "/props": PROPS}
    c = _config(a={"model": "x"})
    enrich_model_entries(c)
    assert c.model_entries["a"].ctx_window == 32768
    c.model_entries["a"].ctx_window = 1
    assert refresh_ctx_windows(c) == {"a": 32768}


def test_router_preset_found_by_its_alias(server):
    from agent.config import model_probe as mp
    server.pages = {"/models": {"data": [{"id": "other", "context_length": 5}, PRESET]},
                    "/props": {"default_generation_settings": {"n_ctx": 0}}}
    c = _config(a={"model": "qwen3.6"})
    mp.enrich_model_entries(c)
    assert c.model_entries["a"].ctx_window == 65536
    c.model_entries["a"].ctx_window = 1
    assert mp.refresh_ctx_windows(c) == {"a": 65536}
    assert mp._probe_ctx_single(URL, "", "qwen3.6", 1) == 65536


def test_exact_name_wins_over_an_earlier_substring(server):
    from agent.config import model_probe as mp
    server.pages = {"/models": {"data": [{"id": "Qwen3-embed", "context_length": 512},
                                         {"id": "Qwen3.gguf", "context_length": 40960}]}}
    c = _config(a={"model": "qwen3"})
    mp.enrich_model_entries(c)
    assert c.model_entries["a"].ctx_window == 40960
    assert mp.refresh_ctx_windows(c) == {"a": 40960}
    assert mp._probe_ctx_single(URL, "", "qwen3", 1) == 40960


def test_one_odd_endpoint_does_not_stop_the_others(server):
    from agent.config.model_probe import enrich_model_entries, refresh_ctx_windows
    server.pages = {"odd:1/v1/models": {"data": [{"id": 7, "meta": 3}, {"id": "x", "meta": 3, "pricing": "free"}]},
                    "gpu:1/v1/models": {"data": [{"id": "y", "n_ctx": 4096}]}}
    c = _config(a={"model": "x", "base_url": "http://odd:1/v1"}, b={"model": "y"})
    enrich_model_entries(c)
    assert c.model_entries["b"].ctx_window == 4096
    assert refresh_ctx_windows(c) == {"b": 4096}


def test_negative_price_is_not_a_price(server):
    from agent.config.model_probe import enrich_model_entries
    server.pages = {"/models": {"data": [{"id": "auto", "context_length": 9,
                                          "pricing": {"prompt": "-1", "completion": "-1"}}]}}
    c = _config(a={"model": "auto"})
    enrich_model_entries(c)
    assert c.model_entries["a"].cost_in_per_1k == 0


def test_price_mismatch_is_reported(server, caplog):
    from agent.config.model_probe import enrich_model_entries
    server.pages = {"/models": {"data": [{"id": "x", "pricing": {"prompt": "0.00001"}}]}}
    with caplog.at_level(logging.WARNING):
        enrich_model_entries(_config(a={"model": "x", "cost_in_per_1k": 0.001}))
    assert "cost_in_per_1k" in caplog.text


def test_key_of_any_entry_on_the_endpoint(server):
    from agent.config.model_probe import refresh_ctx_windows
    server.pages = {"/models": {"data": [{"id": "x", "n_ctx": 5}]}}
    refresh_ctx_windows(_config(a={"model": "x", "api_key": ""}, b={"model": "x", "api_key": "k"}))
    assert server.keys[0] == "Bearer k"


def test_air_gap_asks_only_this_machine(server):
    from agent.config.model_probe import enrich_model_entries, refresh_ctx_windows
    c = _config(a={"model": "x", "base_url": "https://cloud.example/v1", "api_key": "k"},
                b={"model": "x", "base_url": "http://localhost:1/v1"})
    c.embeddings.base_url = "https://cloud.example/v1"
    c.security.airgap = True
    enrich_model_entries(c)
    refresh_ctx_windows(c)
    assert server.asked and not any("cloud" in u for u in server.asked)


@pytest.fixture
def cooldowns(monkeypatch):
    from agent.config import model_probe as mp
    for name in ("_RL_COOLDOWN", "_PROBE_BACKOFF", "_PROBE_LAST_ATTEMPT"):
        monkeypatch.setattr(mp, name, {})
    return mp


async def _failed_probe(mp, monkeypatch, exc):
    async def create(**kw):
        raise exc

    async def close():
        pass
    client = types.SimpleNamespace(close=close, chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=create)))
    monkeypatch.setattr("agent.core.llm_client.make_llm_client", lambda *a, **k: client)
    entry = types.SimpleNamespace(base_url=URL, api_key="", model="m")
    await mp._run_recovery_probe(None, entry, (URL, "m"))


async def test_failed_recovery_probe_keeps_a_longer_cooldown(cooldowns, monkeypatch):
    mp = cooldowns
    mp.mark_rate_limited(URL, "m", 7200)
    before = mp._RL_COOLDOWN[(URL, "m")]
    await _failed_probe(mp, monkeypatch, ConnectionError("x"))
    assert mp._RL_COOLDOWN[(URL, "m")] == before


async def test_probe_the_server_answers_with_400_does_not_extend(cooldowns, monkeypatch):
    mp = cooldowns
    mp.mark_rate_limited(URL, "m", 5)
    before = mp._RL_COOLDOWN[(URL, "m")]
    exc = RuntimeError("max_tokens not supported")
    exc.status_code = 400
    await _failed_probe(mp, monkeypatch, exc)
    assert mp._RL_COOLDOWN[(URL, "m")] == before
