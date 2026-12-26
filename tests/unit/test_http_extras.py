"""Tests for the HTTP-mode polish/sidecar additions:
agent/metrics/model_calls.session_cost_usd, agent/ui/http_state._HttpUI.diff_info,
agent/ui/http_sidecar._SidecarServer.chat fanout."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as N

import pytest

from agent.ui.http import state as http_state
from agent.metrics import model_calls as mc


@pytest.fixture(autouse=True)
def _reset():
    mc.run_modelcalls_command("reset")
    mc.reset_round()
    yield
    mc.run_modelcalls_command("reset")
    mc.reset_round()


# ---------------------------------------------------------------------------
# session_cost_usd
# ---------------------------------------------------------------------------

def _entry(**kw):
    base = dict(cost_in_per_1k=0.0, cost_out_per_1k=0.0)
    base.update(kw)
    return N(**base)


def test_session_cost_usd_sums_priced_models():
    mc.record("paid", role="main", model="gpt-x", in_tokens=10_000, out_tokens=2_000)
    cfg = N(model_entries={"gpt-x": _entry(cost_in_per_1k=0.005, cost_out_per_1k=0.015)})
    assert mc.session_cost_usd(cfg) == pytest.approx(10_000 / 1000 * 0.005 + 2_000 / 1000 * 0.015)


def test_session_cost_usd_zero_for_unpriced_or_local_models():
    mc.record("local", role="main", model="llama-local", in_tokens=5_000, out_tokens=1_000)
    cfg = N(model_entries={"llama-local": _entry()})  # 0.0 pricing
    assert mc.session_cost_usd(cfg) == 0.0


def test_session_cost_usd_skips_unknown_model():
    mc.record("paid", role="main", model="mystery-model", in_tokens=1_000, out_tokens=1_000)
    cfg = N(model_entries={})  # entry not registered
    assert mc.session_cost_usd(cfg) == 0.0


# ---------------------------------------------------------------------------
# _HttpUI.diff_info — path-traversal guard
# ---------------------------------------------------------------------------

def _make_http_ui():
    from agent.ui.http.state import _HttpUI

    class _FakeServer:
        def get_ui_config(self, session_id=""):
            return {}

    loop = asyncio.new_event_loop()
    try:
        return _HttpUI(_FakeServer(), None, loop)
    finally:
        loop.close()


def test_diff_info_rejects_path_traversal():
    ui = _make_http_ui()
    for bad in ("../etc/passwd", "a/../../b", "..", ""):
        result = ui.diff_info(bad)
        assert result["diff"] == ""
        assert result.get("error") == "invalid path"


def test_diff_info_accepts_plain_relative_path(tmp_path, monkeypatch):
    ui = _make_http_ui()
    monkeypatch.setattr(ui, "workdir", lambda: str(tmp_path))
    # No git repo at tmp_path — git exits non-zero, diff comes back empty,
    # but the call must not raise and must not report the path as invalid.
    result = ui.diff_info("some/file.py")
    assert result["path"] == "some/file.py"
    assert "error" not in result or result.get("error") != "invalid path"


# ---------------------------------------------------------------------------
# _HttpUI.upload_file — attachment save + sanitization
# ---------------------------------------------------------------------------

def test_upload_file_sanitizes_name_and_saves_content(tmp_path):
    import base64

    ui = _make_http_ui()
    ui.workdir = lambda: str(tmp_path)
    data = base64.b64encode(b"payload bytes").decode()
    result = ui.upload_file("../../etc/evil name.png", data)
    assert result["ok"] is True
    assert ".." not in result["path"]
    saved = tmp_path / result["path"]
    assert saved.exists()
    assert saved.read_bytes() == b"payload bytes"
    assert saved.parent == tmp_path / ".agent" / "uploads"


def test_upload_file_rejects_oversize():
    import base64

    ui = _make_http_ui()
    big = base64.b64encode(b"x" * (21 * 1024 * 1024)).decode()
    result = ui.upload_file("big.bin", big)
    assert result["ok"] is False


def test_upload_file_rejects_bad_base64():
    ui = _make_http_ui()
    result = ui.upload_file("f.txt", "not-base64!!")
    assert result["ok"] is False


# ---------------------------------------------------------------------------
# _SidecarServer.chat — event fanout + busy tracking
# ---------------------------------------------------------------------------

class _FakeInner:
    def __init__(self):
        self.injected = []

    async def chat(self, text, session_id="", on_token=None, on_tool_call=None,
                    on_tool_result=None, on_usage=None, on_progress=None,
                    on_loop_detected=None, on_phase=None, on_injected_message=None,
                    on_reasoning=None,
                    on_context_size=None, on_user_message=None, on_signal=None,
                    source="terminal"):
        if on_token:
            on_token("hel")
            on_token("lo")
        if on_tool_call:
            on_tool_call("read_file", '{"path": "x.py"}')
        if on_tool_result:
            on_tool_result("read_file", True)
        return "hello"

    def token_estimate(self, session_id=""):
        return 99

    def get_llm_info(self, session_id=""):
        return {"model": "m", "ctx_window": 1000, "compaction_threshold": 0.75}

    def inject(self, text, session_id=""):
        self.injected.append(text)


async def test_sidecar_server_fanouts_events_and_tracks_busy():
    from agent.ui.http_sidecar import _SidecarServer

    inner = _FakeInner()
    wrapped = _SidecarServer(inner)
    q = wrapped.bus.subscribe()

    assert wrapped.busy is False
    seen_tokens = []
    busy_during = []

    def _on_token(t):
        seen_tokens.append(t)
        busy_during.append(wrapped.busy)

    response = await wrapped.chat("hi", on_token=_on_token)
    assert response == "hello"
    assert wrapped.busy is False
    assert busy_during == [True, True]  # busy for the whole in-flight turn

    # Caller's own callback still fires alongside the bus mirror.
    assert seen_tokens == ["hel", "lo"]

    events = []
    while not q.empty():
        events.append(q.get_nowait())
    types = [e["type"] for e in events]
    assert types[0] == "user"
    assert "token" in types
    assert "tool_call" in types
    assert "tool_result" in types
    assert "response" in types
    assert types[-1] == "state" and events[-1]["state"] == "idle"


async def test_sidecar_server_delegates_unknown_attrs_to_inner():
    from agent.ui.http_sidecar import _SidecarServer

    inner = _FakeInner()
    wrapped = _SidecarServer(inner)
    wrapped.inject("nudge")
    assert inner.injected == ["nudge"]
    assert wrapped.token_estimate() == 99


# ---------------------------------------------------------------------------
# sidecar permission prompts
#
# Before this, the sidecar served no way to answer one: an `ask` verdict with no
# registered asker fails closed, so every prompt raised while the sidecar was
# the only usable surface became a denial the user never made.
# ---------------------------------------------------------------------------

def _perm_events(wrapped, q):
    out = []
    while not q.empty():
        out.append(q.get_nowait())
    return [e for e in out if e["type"].startswith("permission")]


async def test_permission_prompt_is_published_and_answered():
    from agent.ui.http_sidecar import _SidecarServer

    wrapped = _SidecarServer(_FakeInner())
    q = wrapped.bus.subscribe()
    task = asyncio.create_task(wrapped.ask_permission("run rm -rf?", ["allow", "deny"]))
    await asyncio.sleep(0)          # let the asker publish and start waiting

    published = _perm_events(wrapped, q)
    assert published[0]["type"] == "permission"
    assert published[0]["question"] == "run rm -rf?"
    assert published[0]["options"] == ["allow", "deny"]
    assert published[0]["timeout"] > 0

    # …answered the way the HTTP handler thread does it.
    assert await asyncio.to_thread(
        wrapped.permissions.answer, published[0]["id"], "allow") is True
    assert await asyncio.wait_for(task, timeout=2) == "allow"
    done = _perm_events(wrapped, q)
    assert done[-1] == {"type": "permission_done", "id": published[0]["id"], "choice": "allow"}


async def test_an_unknown_choice_is_refused_rather_than_becoming_a_denial():
    from agent.ui.http_sidecar import _SidecarServer

    wrapped = _SidecarServer(_FakeInner())
    task = asyncio.create_task(wrapped.ask_permission("q", ["allow", "deny"]))
    await asyncio.sleep(0)
    rid = wrapped.permissions.pending()[0]["id"]
    assert wrapped.permissions.answer(rid, "allo") is False       # typo
    assert wrapped.permissions.answer(rid, "") is False
    assert not task.done()
    wrapped.permissions.answer(rid, "deny")
    assert await asyncio.wait_for(task, timeout=2) == "deny"


def test_answering_when_nothing_is_pending_is_refused():
    from agent.ui.http_sidecar import _SidecarServer

    wrapped = _SidecarServer(_FakeInner())
    assert wrapped.permissions.answer("", "allow") is False


async def test_no_answer_within_the_window_fails_closed():
    from agent.ui.http_sidecar import _SidecarServer

    inner = _FakeInner()
    inner._agent = N(config=N(permissions=N(ask_timeout_s=0.05)))
    wrapped = _SidecarServer(inner)
    assert await wrapped.ask_permission("q", ["allow"]) == ""
    assert wrapped.permissions.pending() == []        # state cleared for the next prompt


async def test_the_timeout_comes_from_the_permissions_config():
    from agent.ui.http_sidecar import _SidecarServer

    inner = _FakeInner()
    inner._agent = N(config=N(permissions=N(ask_timeout_s=42.0)))
    wrapped = _SidecarServer(inner)
    q = wrapped.bus.subscribe()
    task = asyncio.create_task(wrapped.ask_permission("q", ["allow"]))
    await asyncio.sleep(0)
    assert _perm_events(wrapped, q)[0]["timeout"] == 42.0
    wrapped.permissions.answer(wrapped.permissions.pending()[0]["id"], "allow")
    await asyncio.wait_for(task, timeout=2)


class TestSidecarAskerRegistration:
    """The sidecar must not take the prompt away from a UI that can show it."""

    @pytest.fixture(autouse=True)
    def _clean_asker(self):
        from agent.security import permissions as p
        p.set_asker(None)
        yield
        p.set_asker(None)

    def test_it_registers_when_nothing_else_can_ask(self):
        from agent.security import permissions as p
        from agent.ui.http_sidecar import _SidecarServer, register_permission_asker

        wrapped = _SidecarServer(_FakeInner())
        assert register_permission_asker(wrapped) is True
        assert p.has_asker() is True

    def test_it_yields_to_an_asker_that_is_already_registered(self):
        """The textual UI owns interactive prompts; two surfaces racing for the
        same future would leave one of them hung."""
        from agent.security import permissions as p
        from agent.ui.http_sidecar import _SidecarServer, register_permission_asker

        async def _primary(question, options):
            return "allow"

        p.set_asker(_primary)
        wrapped = _SidecarServer(_FakeInner())
        assert register_permission_asker(wrapped) is False

    def test_starting_the_sidecar_registers_it(self):
        from agent.security import permissions as p
        from agent.ui.http_sidecar import start_http_sidecar

        wrapped, httpd = start_http_sidecar(_FakeInner(), "127.0.0.1", 0)
        try:
            assert p.has_asker() is True
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_the_page_can_answer_a_prompt():
    """Server-side plumbing is useless if the page ignores the event."""
    from agent.ui.http_sidecar import _SIDECAR_PAGE

    assert "'permission'" in _SIDECAR_PAGE
    assert "/api/permission" in _SIDECAR_PAGE
    assert "permission_done" in _SIDECAR_PAGE
    assert "denies in" in _SIDECAR_PAGE          # the countdown says it fails closed


class TestSidecarWritesNeedToken:
    """TODO-4 item 5: loopback admits every local process — a sandboxed job
    with network on could approve the agent's own permission prompts."""

    @pytest.fixture
    def sidecar(self):
        from agent.security import permissions as p
        from agent.ui.http_sidecar import start_http_sidecar
        wrapped, httpd = start_http_sidecar(_FakeInner(), "127.0.0.1", 0)
        try:
            yield wrapped, httpd.server_address[1]
        finally:
            httpd.shutdown()
            httpd.server_close()
            p.set_asker(None)

    @staticmethod
    def _post(port, path, headers=None):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("POST", path, body=b'{"choice": "allow"}',
                  headers={"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        r.read()
        c.close()
        return r.status

    def test_permission_without_token_is_refused(self, sidecar):
        _, port = sidecar
        assert self._post(port, "/api/permission") == 403
        assert self._post(port, "/api/chat") == 403

    def test_header_token_is_accepted(self, sidecar):
        wrapped, port = sidecar
        # 400 = authorised, no prompt pending
        assert self._post(port, "/api/permission",
                          {"X-Owncoder-Auth": wrapped.auth.token}) == 400

    def test_bootstrap_page_sets_cookie(self, sidecar):
        import http.client
        wrapped, port = sidecar
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", f"/?token={wrapped.auth.token}")
        r = c.getresponse()
        r.read()
        assert r.status == 200
        cookie = r.getheader("Set-Cookie", "")
        assert wrapped.auth.token in cookie
        c.close()
        assert self._post(port, "/api/permission",
                          {"Cookie": cookie.split(";")[0]}) == 400


def test_access_log_drops_the_query_string():
    """TODO-4 item 4: agent.log is readable inside the sandbox."""
    from agent.ui_server.auth import redact_query
    line = redact_query("GET /?token=s3cret&x=1 HTTP/1.1")
    assert "s3cret" not in line and line == "GET /?… HTTP/1.1"
    assert redact_query(200) == 200
