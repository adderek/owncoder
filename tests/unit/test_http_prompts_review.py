"""Review step 20, on a real http_loop: parallel permission prompts, Ctrl+C, and
writes from a page on another port (docs/req/2026-12-23-agent-review.md)."""
from __future__ import annotations

import asyncio
import http.client
import json
import types

import pytest

from agent.config import Config
from agent.security import permissions as perms
from agent.ui.http_loop import http_loop

OPTIONS = ["Allow once", "Deny"]


class _Server:
    """Just enough of UIServerProtocol for one turn."""

    def __init__(self, turn):
        cfg = Config()
        cfg.ui.http_host, cfg.ui.http_port = "127.0.0.1", 0
        cfg.permissions.ask_timeout_s = 5.0
        self._agent = types.SimpleNamespace(config=cfg)
        self._turn = turn
        self.ui = None

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: {}

    def set_external_prompt_handler(self, submit):
        self.ui = submit.__self__

    def get_llm_info(self):
        return {"model": "m", "ctx_window": 1}

    def get_messages(self):
        return []

    def token_estimate(self):
        return 1

    def take_injected(self):
        return []

    async def chat(self, _text, **_k):
        return await self._turn(self._agent.config)


class _Running:
    def __init__(self, server, task):
        self.server, self.ui, self.task = server, server.ui, task
        self.events = server.ui.bus.subscribe()

    async def event(self, kind):
        while True:
            ev = await asyncio.to_thread(self.events.get, True, 5)
            if ev["type"] == kind:
                return ev

    def request(self, method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.ui.port, timeout=5)
        try:
            c.request(method, path, json.dumps(body) if body is not None else None,
                      {"Cookie": f"owncoder_auth={self.ui.auth.token}", **headers})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    async def post(self, path, body, **headers):
        return await asyncio.to_thread(self.request, "POST", path, body, **headers)


@pytest.fixture()
async def start(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    tasks = []

    async def _start(turn):
        server = _Server(turn)
        task = asyncio.create_task(http_loop(server._agent, None, server))
        tasks.append(task)
        for _ in range(500):
            if server.ui is not None and server.ui.port:
                return _Running(server, task)
            await asyncio.sleep(0.01)
        raise AssertionError("http_loop did not start")

    yield _start
    for t in tasks:
        for _ in range(3):      # the old loop took the first cancel for a hard stop
            t.cancel()
            await asyncio.wait([t], timeout=1)
    perms.set_asker(None)


async def test_parallel_prompts_are_answered_one_by_one(start):
    answers = {}

    async def turn(cfg):
        async def ask(q):
            try:
                answers[q] = await perms._ask(q, OPTIONS, cfg)
            except asyncio.TimeoutError:
                answers[q] = "timeout"
        await asyncio.gather(ask("Q1"), ask("Q2"))
        return "done"

    run = await start(turn)
    run.ui.submit("go")
    first, second = await run.event("permission"), await run.event("permission")
    assert (first["question"], second["question"]) == ("Q1", "Q2")

    # A page loaded now still finds both.
    _, state = await asyncio.to_thread(run.request, "GET", "/api/state")
    assert [p["question"] for p in state.get("permissions", [])] == ["Q1", "Q2"]

    status, _ = await run.post("/api/permission", {"id": second.get("id"), "choice": "Deny"})
    assert status == 200
    # Late click on the answered prompt, and a client that names none.
    for body in ({"id": second.get("id"), "choice": "Allow once"}, {"choice": "Allow once"}):
        assert (await run.post("/api/permission", body))[0] == 400
    status, _ = await run.post("/api/permission", {"id": first.get("id"), "choice": "Allow once"})
    assert status == 200
    await run.event("response")
    assert answers == {"Q1": "Allow once", "Q2": "Deny"}


async def test_hard_stop_takes_the_prompt_down_and_keeps_serving(start):
    async def turn(cfg):
        return await perms._ask("Q1", OPTIONS, cfg)

    run = await start(turn)
    run.ui.submit("go")
    asked = await run.event("permission")
    run.ui.request_stop("hard")
    done = await run.event("permission_done")
    assert done == {"type": "permission_done", "id": asked["id"], "choice": ""}
    await asyncio.sleep(0.1)
    assert not run.task.done()


@pytest.mark.parametrize("swallows", [False, True])
async def test_one_ctrl_c_during_a_turn_quits(start, swallows):
    running = asyncio.Event()

    async def turn(_cfg):
        running.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            if not swallows:
                raise
        return "partial"

    run = await start(turn)
    run.ui.submit("go")
    await asyncio.wait_for(running.wait(), 5)
    run.task.cancel()               # what asyncio.run does on the first SIGINT
    await asyncio.wait([run.task], timeout=3)
    assert run.task.done()


class TestOtherPort:
    @pytest.fixture()
    async def run(self, start):
        async def turn(_cfg):
            return "x"
        return await start(turn)

    @pytest.mark.parametrize("origin", [
        "http://127.0.0.1:3000", "http://localhost:3000", "http://127.0.0.1", "null",
    ])
    @pytest.mark.parametrize("any_host", [False, True])
    async def test_write_is_refused(self, run, origin, any_host):
        run.ui.any_host = any_host
        status, body = await run.post("/api/stop", {}, Origin=origin)
        assert status == 403 and "Origin" in body["error"]

    async def test_own_page_and_non_browser_clients_can_write(self, run):
        own = f"http://127.0.0.1:{run.ui.port}"
        assert (await run.post("/api/stop", {}, Origin=own))[0] == 200
        assert (await run.post("/api/stop", {}))[0] == 200

    async def test_reading_is_unchanged(self, run):
        status, _ = await asyncio.to_thread(
            run.request, "GET", "/api/state", None, Origin="http://127.0.0.1:3000")
        assert status == 200


@pytest.mark.parametrize("origin,host,foreign", [
    ("https://box.lan", "box.lan", False),
    ("https://box.lan:443", "box.lan", False),
    ("https://box.lan:8443", "box.lan:8443", False),
    ("https://box.lan:8443", "box.lan", True),
    ("http://box.lan:3000", "box.lan:8180", True),
    ("http://[::1]:3000", "[::1]:8180", True),
    ("http://[::1]:8180", "[::1]:8180", False),
    ("https://agent.example", "127.0.0.1:8180", False),     # proxy that rewrites Host
])
def test_origin_and_host_ports(origin, host, foreign):
    from agent.ui_server.auth import foreign_origin_write
    h = types.SimpleNamespace(command="POST", headers={"Origin": origin, "Host": host})
    assert foreign_origin_write(h) is foreign


async def test_sidecar_refuses_the_other_port_and_unknown_ids():
    from agent.ui.http_sidecar import start_http_sidecar
    server = _Server(None)
    wrapped, httpd = start_http_sidecar(server, "127.0.0.1", 0)
    port = httpd.server_address[1]

    def post(body, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("POST", "/api/permission", json.dumps(body),
                  {"X-Owncoder-Auth": wrapped.auth.token, **headers})
        status = c.getresponse().status
        c.close()
        return status

    try:
        ask = asyncio.create_task(wrapped.ask_permission("Q1", OPTIONS))
        await asyncio.sleep(0)
        assert await asyncio.to_thread(post, {"choice": "Allow once"}) == 400
        rid = wrapped.permissions.pending()[0]["id"]
        good = {"id": rid, "choice": "Allow once"}
        assert await asyncio.to_thread(
            lambda: post(good, Origin="http://127.0.0.1:3000")) == 403
        assert await asyncio.to_thread(post, good) == 200
        assert await asyncio.wait_for(ask, 2) == "Allow once"
    finally:
        httpd.shutdown()
        httpd.server_close()
        perms.set_asker(None)
