"""Review steps 18, 21 and 22 (2026-12): config keys in tool output, what a
relay client may do, and who may read the chunk browser."""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from agent.config.models import Config, MCPServerConfig, ModelEntry, NotifyChannelConfig
from agent.security.redaction import redact


# ── 18: keys held by the config ─────────────────────────────────────────────

def _key_fields(obj, path=()):
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if dataclasses.is_dataclass(value):
            yield from _key_fields(value, path + (f.name,))
        elif f.name.endswith("api_key"):
            yield path + (f.name,)


@pytest.mark.parametrize("path", list(_key_fields(Config())), ids=".".join)
def test_every_api_key_in_the_config_is_masked(path):
    # Walks the real Config, so a new section with a key fails here.
    cfg = Config()
    obj = cfg
    for name in path[:-1]:
        obj = getattr(obj, name)
    setattr(obj, path[-1], "plain-looking-value")
    assert "plain-looking-value" not in redact("x plain-looking-value y", cfg)


def test_model_entry_keys_are_masked():
    cfg = Config()
    cfg.model_entries = {"a": ModelEntry(api_key="entry-credential-1")}
    assert "entry-credential-1" not in redact("got entry-credential-1", cfg)


def test_mcp_credentials_are_masked_and_other_values_kept():
    cfg = Config()
    cfg.mcp.servers = [MCPServerConfig(
        env={"GH_TOKEN": "env-credential-1", "DATA_DIR": "/srv/project/data"},
        headers={"Authorization": "Bearer header-credential-1", "Accept": "application/json"})]
    out = redact("env-credential-1 header-credential-1 /srv/project/data application/json", cfg)
    assert "credential-1" not in out
    assert "/srv/project/data application/json" in out


def test_a_key_that_contains_another_is_masked_whole():
    cfg = Config()
    cfg.llm.api_key = "shared-prefix"
    cfg.model_entries = {"a": ModelEntry(api_key="shared-prefix-and-tail")}
    assert "tail" not in redact("shared-prefix-and-tail", cfg)


@pytest.mark.parametrize("dummy", ["not-needed", "lm-studio", "env:MY_MODEL_KEY"])
def test_a_key_that_is_no_secret_is_left_alone(dummy):
    cfg = Config()
    cfg.model_entries = {"a": ModelEntry(api_key=dummy)}
    assert redact(f"text {dummy} text", cfg) == f"text {dummy} text"


# ── 21: remote actions ──────────────────────────────────────────────────────

@pytest.mark.parametrize("actions, allowed", [
    ([], set()), (None, set()), (["chat"], {"chat"}),
])
def test_remote_actions_list_is_what_is_allowed(actions, allowed, tmp_path, monkeypatch):
    from agent import ui_server
    from agent.ui_server import control_frames
    seen = {}
    real = control_frames.ControlDispatcher.__init__

    def spy(self, *a, **kw):
        seen.update(kw)
        real(self, *a, **kw)
    monkeypatch.setattr(control_frames.ControlDispatcher, "__init__", spy)
    from agent.coord import peer
    monkeypatch.setattr(peer, "set_link", lambda *a, **k: None)
    (tmp_path / "token").write_text("t")
    cfg = Config()
    cfg.ui_server.remote = True
    cfg.ui_server.relay_url = "ws://127.0.0.1:1"
    cfg.ui_server.relay_token_file = str(tmp_path / "token")
    cfg.ui_server.remote_actions = actions
    ui_server.build_ui_server(SimpleNamespace(config=cfg))
    assert seen["allowed_actions"] == allowed


# ── 21: replayed frames ─────────────────────────────────────────────────────

class _WS:
    def __init__(self, frames):
        self.frames = frames

    async def __aiter__(self):
        for f in self.frames:
            yield json.dumps(f)


CHAT = {"v": 1, "type": "control", "action": "chat", "text": "deploy"}
VOICE = {"type": "voice", "id": "u1", "seq": 0, "last": True, "data": ""}


def _old_client_envelope(secret, message):
    """An envelope as clients sent it before messages carried the time."""
    import os
    from agent.notify import crypto
    nonce = os.urandom(12)
    ct = crypto.E2EBox(secret)._aead.encrypt(nonce, json.dumps(message).encode(), crypto._AAD)
    return {"type": "enc", "v": 1, "n": base64.b64encode(nonce).decode(),
            "c": base64.b64encode(ct).decode()}


class TestReplay:
    @pytest.fixture(autouse=True)
    def _crypto(self):
        pytest.importorskip("cryptography")

    def _link(self, *envelopes, box=None):
        from agent.notify.crypto import E2EBox
        from agent.ui_server.relay_link import RelayLink
        got = []
        link = RelayLink("ws://x", "t", on_frame=got.append, e2e=box or E2EBox("k"))
        asyncio.run(link._pump_in(_WS(envelopes)))
        return got

    def _channel(self, *envelopes):
        from agent.notify.channels import RelayChannel
        from agent.notify.crypto import E2EBox
        got = []
        ch = RelayChannel(NotifyChannelConfig(name="me"), "t", on_answer=got.append,
                          on_voice=got.append, e2e=E2EBox("k"))
        asyncio.run(ch._pump_in(_WS(envelopes)))
        return got

    def _seal(self, message):
        from agent.notify.crypto import E2EBox
        return E2EBox("k").encrypt(message)

    def test_a_control_frame_acts_once(self):
        env = self._seal(CHAT)
        assert self._link(env, env, env) == [CHAT]

    def test_a_voice_frame_acts_once(self):
        env = self._seal(VOICE)
        assert self._channel(env, env) == [VOICE]

    def test_the_same_text_sent_twice_acts_twice(self):
        assert self._link(self._seal(CHAT), self._seal(CHAT)) == [CHAT, CHAT]

    def test_respelled_nonce_is_the_same_nonce(self):
        env = self._seal(CHAT)
        assert self._link(env, {**env, "n": env["n"][:4] + "\n" + env["n"][4:]}) == [CHAT]

    @pytest.mark.parametrize("age, taken", [(0, True), (200, True), (400, False), (-400, False)])
    def test_only_a_fresh_frame_is_taken(self, age, taken, monkeypatch):
        import time
        from agent.notify import crypto
        now = time.time()
        box = crypto.E2EBox("k")
        box._started = now - 10_000
        monkeypatch.setattr(crypto, "time", SimpleNamespace(time=lambda: now - age))
        env = crypto.E2EBox("k").encrypt(CHAT)
        monkeypatch.setattr(crypto, "time", SimpleNamespace(time=lambda: now))
        assert bool(self._link(env, box=box)) is taken

    def test_a_frame_from_before_a_restart_is_refused(self, monkeypatch):
        import time
        from agent.notify import crypto
        now = time.time()
        monkeypatch.setattr(crypto, "time", SimpleNamespace(time=lambda: now - 60))
        env = crypto.E2EBox("k").encrypt(CHAT)
        monkeypatch.setattr(crypto, "time", SimpleNamespace(time=lambda: now))
        assert self._link(env) == []

    def test_an_old_client_can_answer_and_update_but_not_instruct(self):
        answer = {"type": "answer", "id": "q", "choice": "yes"}
        assert self._channel(_old_client_envelope("k", answer)) == [answer]
        assert self._channel(_old_client_envelope("k", VOICE)) == []
        assert self._link(_old_client_envelope("k", CHAT)) == []

    def test_a_voice_frame_for_another_agent_is_refused(self):
        assert self._channel(self._seal({**VOICE, "to": "other"})) == []
        assert self._channel(self._seal({**VOICE, "to": "me"})) == [{**VOICE, "to": "me"}]


# ── 22: chunk browser ───────────────────────────────────────────────────────

@pytest.fixture
def browser(tmp_path):
    from agent.cli.serve import _make_handler
    (tmp_path / "a.txt").write_text("project text")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(":memory:", ":memory:", str(tmp_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(path, **headers):
        con = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=5)
        con.request("GET", path, headers=headers)
        r = con.getresponse()
        out = r.status, r.read().decode()
        con.close()
        return out
    yield get
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("path", ["/", "/api/content?path=a.txt", "/api/tree"])
@pytest.mark.parametrize("host", ["evil.example", "evil.example:8765", "127.evil.example"])
def test_a_foreign_host_reads_nothing(browser, host, path):
    status, body = browser(path, Host=host)
    assert status == 403 and "project text" not in body


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765"])
def test_the_local_browser_still_works(browser, host):
    assert browser("/api/content?path=a.txt", Host=host) == (200, '{"content": "project text"}')
