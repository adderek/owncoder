"""Review step 17: rules hold however a call spells its target, and nothing is
approved on a part of the command (docs/req/2026-12-23-agent-review.md)."""
from __future__ import annotations

import asyncio
import json
import os

import pytest

import agent.security.permissions as perms
from agent.config import Config
from agent.config.models import HookConfig, PermissionRule
from agent.core import hooks
from agent.core.tool_calls import _remap_params


@pytest.fixture()
def cfg(tmp_path):
    c = Config()
    c.tools.working_dir = str(tmp_path)
    c.tools.agent_dir = str(tmp_path / ".agent")
    perms.reset()
    perms.set_asker(None)
    yield c
    perms.reset()
    perms.set_asker(None)


def _verdict(cfg, tool, args):
    return perms.evaluate(tool, _remap_params(tool, args), cfg).verdict


def _edit(*paths):
    return {"chunks": [{"path": p, "anchor": "a", "replacement": "b"} for p in paths]}


class TestPathSpelling:
    @pytest.fixture(autouse=True)
    def _rules(self, cfg):
        cfg.permissions.rules = [PermissionRule(tool="*_file", match="secret/*", verdict="deny")]

    @pytest.mark.parametrize("path", ["secret/a", "./secret/a", "x/../secret/a", "secret//a"])
    def test_relative_spellings(self, cfg, path):
        assert _verdict(cfg, "write_file", {"path": path}) == perms.DENY

    def test_absolute_path(self, cfg, tmp_path):
        assert _verdict(cfg, "write_file", {"path": str(tmp_path / "secret/a")}) == perms.DENY

    def test_symlinked_directory(self, cfg, tmp_path):
        (tmp_path / "secret").mkdir()
        os.symlink("secret", tmp_path / "link")
        assert _verdict(cfg, "read_file", {"path": "link/a"}) == perms.DENY

    def test_flat_edit_file(self, cfg):
        args = {"path": "secret/a", "anchor": "x", "replacement": "y"}
        assert _verdict(cfg, "edit_file", args) == perms.DENY

    def test_one_denied_chunk_denies_the_call(self, cfg):
        assert _verdict(cfg, "edit_file", _edit("ok.py", "./secret/a")) == perms.DENY
        assert _verdict(cfg, "edit_file", _edit("ok.py", "b.py")) == perms.ALLOW

    def test_other_files_stay_allowed(self, cfg):
        assert _verdict(cfg, "write_file", {"path": "secret.txt"}) == perms.ALLOW


def test_rule_written_with_an_absolute_or_dotted_path(cfg, tmp_path):
    for match in (f"{tmp_path}/secret/*", "./secret/*"):
        cfg.permissions.rules = [PermissionRule(tool="write_file", match=match, verdict="deny")]
        assert _verdict(cfg, "write_file", {"path": "secret/a"}) == perms.DENY, match


def test_an_allow_rule_does_not_follow_a_path_out_of_its_directory(cfg):
    cfg.permissions.default = perms.DENY
    cfg.permissions.rules = [PermissionRule(tool="*_file", match="src/*", verdict="allow")]
    assert _verdict(cfg, "write_file", {"path": "src/a.py"}) == perms.ALLOW
    assert _verdict(cfg, "write_file", {"path": "src/../other/a.py"}) == perms.DENY
    assert _verdict(cfg, "edit_file", _edit("src/a.py", "other/a.py")) == perms.DENY


def test_session_grant_covers_the_named_files_only(cfg):
    cfg.permissions.rules = [PermissionRule(tool="edit_file", verdict="ask")]

    async def asker(_q, _options):
        return perms._ALLOW_SESSION

    perms.set_asker(asker)
    assert asyncio.run(perms.check("edit_file", _edit("a.py", "app/[id].tsx"), cfg)).allowed
    assert _verdict(cfg, "edit_file", _edit("app/[id].tsx")) == perms.ALLOW
    assert _verdict(cfg, "edit_file", _edit("b.py")) == perms.ASK


class TestBuiltinAsks:
    @pytest.mark.parametrize("tool", ["run_argv", "run_argv_bg"])
    @pytest.mark.parametrize("argv", [
        ["git", "push", "--force"],
        ["rm", "-rf", "x"],
        ["sh", "-c", "rm -rf x"],
        ["sh", "-c", "cd y;rm -rf x"],
        ["sh", "-c", "git push \\\n --force"],
        ["rm", "a\nb", "-rf"],
        ["git", "-C", ".", "push", "--force"],
        ["git", "-c", "a.b=c", "--no-pager", "push", "-f"],
        ["git", "-C", "my dir", "clean", "-fdx"],
    ])
    def test_asks(self, cfg, tool, argv):
        assert _verdict(cfg, tool, {"argv": argv}) == perms.ASK

    @pytest.mark.parametrize("argv", [
        ["git", "-C", ".", "push", "origin", "master"],
        ["git", "--no-pager", "log"],
        ["pytest", "-q"],
        ["sh", "-c", "make && ./run"],
    ])
    def test_everyday_calls_stay_quiet(self, cfg, argv):
        assert _verdict(cfg, "run_argv_bg", {"argv": argv}) == perms.ALLOW

    @pytest.mark.parametrize("until", ["cmd:true", "CMD:true", " cmd :true"])
    def test_sleep_until_command(self, cfg, until):
        assert _verdict(cfg, "sleep_until", {"until": until}) == perms.ASK


LONG = {"argv": ["sh", "-c", "true " + "#" * 4500 + "\nrm -rf x"]}


class TestLongCommands:
    def test_the_question_shows_the_end_and_says_what_is_missing(self, cfg):
        q = perms.format_question("run_argv", LONG, perms.Decision(perms.ASK), cfg)
        assert q.endswith("rm -rf x")
        assert "NOT SHOWN" in q and len(q) < 1000

    def test_a_secret_at_the_cut_is_still_masked(self, cfg):
        key = "sk-abcdef1234567890abcdef"
        args = {"argv": ["echo", "x" * 280, key, "y" * 900]}
        q = perms.format_question("run_argv", args, perms.Decision(perms.ASK), cfg)
        assert key[:12] not in q

    def test_the_classifier_sees_the_end(self):
        from agent.classify.client import user_prompt
        assert "rm -rf x" in user_prompt({"args": json.dumps(LONG)})

    @pytest.fixture()
    def safe_classifier(self, cfg, monkeypatch):
        from agent.classify import client, guard

        async def safe(_config, probe, _state, timeout_s=None):
            return client.Verdict(probe=probe.name, label="safe", p=1.0)

        guard.reset()
        monkeypatch.setattr(guard, "classify", safe)
        yield
        guard.reset()

    @pytest.mark.parametrize("final", [True, False])
    def test_auto_mode_does_not_approve_what_was_cut(self, cfg, safe_classifier, final):
        def auto(args):
            return asyncio.run(perms._auto_decide(
                "run_argv", args, cfg, perms.Decision(perms.ASK), final))
        assert auto({"argv": ["ls"]}).allowed
        d = auto(LONG)
        assert (d.verdict == perms.DENY) if final else (d is None)

    def test_enforce_mode_asks_about_a_cut_command(self, cfg, safe_classifier):
        from agent.classify.guard import guard_tool_call
        cfg.classify.mode = "enforce"
        blocked, _ = asyncio.run(guard_tool_call(cfg, "run_argv", {"argv": ["ls"]}))
        assert blocked is None
        blocked, _ = asyncio.run(guard_tool_call(cfg, "run_argv", LONG))    # no asker
        assert blocked and blocked["permission_denied"]


class TestHookEnv:
    def _seen(self, cfg, monkeypatch, tool, args):
        seen = {}

        async def fake_run(_hook, env, _cwd, network=False):
            seen.update(env)
            return 0, ""

        monkeypatch.setattr(hooks, "_run", fake_run)
        cfg.hooks.entries = [HookConfig(event="pre_tool", command="x", block=True)]
        assert asyncio.run(hooks.run_pre_tool(cfg, tool, args))[0]
        return seen

    def test_edit_file_paths(self, cfg, monkeypatch):
        env = self._seen(cfg, monkeypatch, "edit_file", _edit("./a.py", "x/../b.py"))
        assert env["TOOL_PATH"] == "a.py"
        assert env["TOOL_PATHS"] == "a.py\nb.py"

    def test_long_arguments_arrive_whole(self, cfg, monkeypatch):
        args = {"argv": ["echo", "x" * 20_000, "rm -rf x"]}
        env = self._seen(cfg, monkeypatch, "run_argv", args)
        assert json.loads(env["TOOL_ARGS"]) == args
        assert "TOOL_ARGS_TRUNCATED" not in env

    def test_a_cut_is_flagged(self, cfg, monkeypatch):
        env = self._seen(cfg, monkeypatch, "write_file", {"path": "a", "content": "ż" * 100_000})
        assert env["TOOL_ARGS_TRUNCATED"] == "1"
        assert len(env["TOOL_ARGS"].encode()) <= 100_000
