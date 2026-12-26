"""The HTTP UI answers permission prompts.

The readline UI registered a permission asker in S2; the HTTP UI did not, so an
`ask` verdict there resolved to deny and the whole rule set was unusable in the
browser (and in anything built on it, like the VS Code client). This pins the
future-over-SSE handshake: publish a prompt, resolve it from a handler thread,
fail closed on timeout or an unknown choice.
"""
from __future__ import annotations

import asyncio

import pytest

from agent.ui.http.state import _HttpUI


class _FakeServer:
    def get_ui_config(self, session_id=""):
        return {}


def _ui(loop):
    return _HttpUI(_FakeServer(), None, loop)


async def _raise_prompt(ui, options):
    """→ (the waiting ask, its id)."""
    q = ui.bus.subscribe()
    task = asyncio.create_task(ui.permissions.ask("q", options, 5.0))
    await asyncio.sleep(0)
    return task, q.get_nowait()["id"]


class TestPermissionChoice:
    async def test_no_pending_prompt_is_refused(self):
        assert _ui(asyncio.get_running_loop()).permissions.answer("x", "Allow once") is False

    async def test_unknown_choice_is_refused(self):
        """The engine treats anything unrecognised as a denial, so a typo must be
        rejected loudly here rather than silently becoming a deny."""
        ui = _ui(asyncio.get_running_loop())
        task, rid = await _raise_prompt(ui, ["Allow once", "Deny"])
        assert ui.permissions.answer(rid, "allow once") is False   # wrong case
        assert ui.permissions.answer(rid, "Whatever") is False
        assert not task.done()
        assert ui.permissions.answer(rid, "Allow once") is True
        assert await asyncio.wait_for(task, timeout=1) == "Allow once"

    async def test_resolution_works_from_another_thread(self):
        """Handlers run on HTTP threads, not the agent's event loop."""
        ui = _ui(asyncio.get_running_loop())
        task, rid = await _raise_prompt(ui, ["Deny for session"])
        assert await asyncio.to_thread(ui.permissions.answer, rid, "Deny for session")
        assert await asyncio.wait_for(task, timeout=2) == "Deny for session"

    async def test_an_answered_prompt_cannot_be_answered_again(self):
        ui = _ui(asyncio.get_running_loop())
        task, rid = await _raise_prompt(ui, ["Allow once", "Deny"])
        assert ui.permissions.answer(rid, "Deny") is True
        assert ui.permissions.answer(rid, "Allow once") is False    # second tab
        assert await asyncio.wait_for(task, timeout=1) == "Deny"


class TestAskerIntegration:
    """The engine side of the handshake: whatever the browser answers must map
    onto a verdict, and silence must deny."""

    def _config(self, tmp_path, timeout):
        from agent.config import Config
        from agent.config.models import PermissionRule

        cfg = Config()
        cfg.tools.working_dir = str(tmp_path)
        cfg.tools.agent_dir = str(tmp_path / ".agent")
        cfg.permissions.ask_timeout_s = timeout
        cfg.permissions.rules = [PermissionRule(tool="run_argv", verdict="ask")]
        return cfg

    @pytest.fixture(autouse=True)
    def _clean(self):
        import agent.security.permissions as perms
        perms.reset()
        perms.set_asker(None)
        yield
        perms.reset()
        perms.set_asker(None)

    def test_browser_answer_becomes_an_allow(self, tmp_path):
        import agent.security.permissions as perms

        async def scenario():
            cfg = self._config(tmp_path, 5.0)

            async def asker(_question, options):
                return options[0]      # Allow once

            perms.set_asker(asker)
            return await perms.check("run_argv", {"argv": ["ls"]}, cfg)

        assert asyncio.run(scenario()).allowed

    def test_no_answer_denies(self, tmp_path):
        import agent.security.permissions as perms

        async def scenario():
            cfg = self._config(tmp_path, 0.05)

            async def asker(_question, _options):
                await asyncio.sleep(5)       # nobody is watching the browser
                return "Allow once"

            perms.set_asker(asker)
            return await perms.check("run_argv", {"argv": ["ls"]}, cfg)

        assert not asyncio.run(scenario()).allowed

    def test_timed_out_prompt_returns_empty_string_not_an_option(self, tmp_path):
        """What the HTTP asker returns on timeout must not accidentally match an
        option — an empty answer is the fail-closed path."""
        import agent.security.permissions as perms

        assert "" not in perms._ASK_OPTIONS
