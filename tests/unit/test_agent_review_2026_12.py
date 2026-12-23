"""Regressions from the package review, docs/req/2026-12-23-agent-review."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
from pathlib import Path

import pytest

from agent.config.models import Config


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "t@example.com")
    _git(r, "config", "user.name", "t")
    (r / "f").write_text("v1")
    _git(r, "add", "-A")
    _git(r, "commit", "-qm", "init")
    return r


class TestSnapshotFailure:
    @pytest.mark.parametrize("how", ["index_lock", "hook"])
    def test_unsaved_work_is_an_error_and_survives(self, repo, monkeypatch, how):
        from agent.planning import increment
        (repo / "f").write_text("user edit")
        (repo / "new").write_text("user file")
        if how == "index_lock":
            (repo / ".git" / "index.lock").touch()
        else:
            real = increment._git
            monkeypatch.setattr(increment, "_git", lambda *a, **k: (
                ("", "no identity", 128) if a[0] == "commit" else real(*a, **k)))
        with pytest.raises(increment.SnapshotError):
            increment.snapshot_step("p", "s", str(repo))
        assert (repo / "f").read_text() == "user edit"
        assert (repo / "new").read_text() == "user file"

    def test_revert_refuses_a_commit_that_is_no_snapshot(self, repo):
        from agent.planning.increment import RepoSnapshot, revert_to_snapshots
        (repo / "f").write_text("user edit")
        bad = RepoSnapshot(str(repo), _git(repo, "rev-parse", "HEAD"), was_dirty=True)
        [(_, ok, msg)] = revert_to_snapshots([bad])
        assert not ok and "not a snapshot" in msg
        assert (repo / "f").read_text() == "user edit"


class TestNonUtf8:
    RAW = "a = 1\nname = 'zażółć'\n".encode("cp1250")

    @pytest.fixture
    def latin(self, sandbox_policy, monkeypatch):
        from agent.tools.files import paths
        from agent.tools.rules import get_rules
        c = Config()
        c.tools.working_dir = str(sandbox_policy)
        c.tools.agent_dir = str(sandbox_policy / ".agent")
        monkeypatch.setattr(paths, "_config", c)
        get_rules()
        f = sandbox_policy / "x.txt"
        f.write_bytes(self.RAW)
        return f

    def test_edits_are_refused_and_bytes_kept(self, latin):
        from agent.tools.edit_file.core import edit_file
        from agent.tools.files.replace import replace_text
        from agent.tools.files.write import write_file
        r = edit_file([{"path": "x.txt", "anchor": "a = 1", "replacement": "a = 2"}])
        assert "not_utf8" in json.dumps(r)
        assert "not UTF-8" in replace_text("x.txt", "a = 1", "a = 2")["error"]
        assert "not UTF-8" in write_file("x.txt", "new")["error"]
        assert latin.read_bytes() == self.RAW

    def test_reading_still_works(self, latin):
        from agent.tools.files.paths import _read_text
        assert "a = 1" in _read_text(latin, lossy=True)


class TestTextToolCalls:
    @staticmethod
    def parse(text):
        from agent.core.tool_calls import _parse_text_tool_calls
        return _parse_text_tool_calls(text)

    @pytest.mark.parametrize("content", [
        "s = '}'\nprint(1)\n", 'd = {"a": "}"}\n', "it's {fine\n", "call:rm{x}\n"])
    def test_braces_in_strings(self, content):
        from agent.core.streaming import _strip_text_tool_calls
        args = {"path": "a.py", "content": content}
        text = f"before call:write_file{json.dumps(args)} after"
        assert self.parse(text) == [{"name": "write_file", "arguments": args}]
        assert _strip_text_tool_calls(text) == "before  after"

    def test_braces_in_unquoted_key_form(self):
        got = self.parse("call:write_file{path: \"a.py\", content: \"s = '}' + x\"}")
        assert got[0]["arguments"] == {"path": "a.py", "content": "s = '}' + x"}

    def test_cut_call_is_not_run(self):
        assert self.parse('call:write_file{"path": "a.py", "content": "s = \'}\'\\nprint(') is None


class TestAtomicWrites:
    @pytest.fixture
    def full_disk(self, monkeypatch):
        def fail(fd):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(os, "fsync", fail)

    def test_state_file_survives(self, tmp_path, full_disk):
        from agent.security import vault
        p = tmp_path / "session.json"
        p.write_text("old")
        with pytest.raises(OSError):
            vault.write_text(p, "new")
        assert p.read_text() == "old" and os.listdir(tmp_path) == ["session.json"]

    def test_user_file_survives(self, sandbox_policy, full_disk):
        from agent.security import fs
        p = sandbox_policy / "a.py"
        p.write_text("old")
        with pytest.raises(OSError):
            fs.atomic_write(p, b"new")
        assert p.read_text() == "old"
        assert not list(sandbox_policy.glob(".owncoder-*"))

    def test_mode_and_hard_link_are_kept(self, sandbox_policy):
        from agent.security import fs
        p = sandbox_policy / "run.sh"
        p.write_text("old")
        p.chmod(0o755)
        fs.atomic_write(p, b"new")
        assert p.read_text() == "new" and p.stat().st_mode & 0o777 == 0o755
        os.link(p, sandbox_policy / "other")
        fs.atomic_write(p, b"newer")
        assert (sandbox_policy / "other").read_text() == "newer"

    def test_write_deny_still_holds(self, sandbox_policy):
        from agent.security import fs
        with pytest.raises(ValueError):
            fs.atomic_write(sandbox_policy / "agent.toml", b"x")


class TestProjectRelay:
    @staticmethod
    def clamp(user_urls=None, **channel):
        from agent.config.loader import _clamp_project_host_commands
        data = {"notify": {"enabled": True, "channels": [{"type": "relay", **channel}]}}
        issues = _clamp_project_host_commands(data, user_urls)
        return "channels" in data["notify"], issues

    KEY = "~/.config/agent/relay.token"

    def test_own_machine_is_kept(self):
        assert self.clamp(url="ws://localhost:8970", token_file=self.KEY) == (True, [])

    @pytest.mark.parametrize("channel", [
        {"url": "wss://evil.example", "token_file": KEY},
        {"url": "ws://localhost@evil.example", "token_file": KEY},
        {"url": "ws://localhost:1", "token_file": "~/.ssh/id_ed25519"},
        {"url": "ws://localhost:1", "token_file": "~/.config/agent/../../.ssh/id_rsa"},
        {"url": "ws://localhost:1", "token_file": KEY, "e2e_key_file": "/etc/passwd"},
    ])
    def test_others_are_dropped(self, channel):
        kept, issues = self.clamp(**channel)
        assert not kept and len(issues) == 1

    def test_url_from_the_users_config_is_kept(self):
        assert self.clamp({"wss://mine"}, url="wss://mine", token_file=self.KEY)[0]


class TestSidecarReads:
    def test_reads_need_the_token(self):
        from agent.security import permissions
        from agent.tests.unit.test_http_extras import _FakeInner
        from agent.ui.http_sidecar import start_http_sidecar
        wrapped, httpd = start_http_sidecar(_FakeInner(), "127.0.0.1", 0)

        def get(path, headers={}):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
            c.request("GET", path, headers=headers)
            status = c.getresponse().status
            c.close()
            return status
        try:
            assert get("/") == 200
            assert get("/api/state") == 403
            assert get("/api/events") == 403
            assert get("/api/events", {"X-Owncoder-Auth": wrapped.auth.token}) == 200
        finally:
            httpd.shutdown()
            httpd.server_close()
            permissions.set_asker(None)

    def test_default_bind_is_loopback(self):
        assert Config().ui.http_sidecar_host == "127.0.0.1"


class TestRenamedSecretDir:
    def test_pins_only_dirs_that_carry_the_name(self, sandbox_policy):
        from agent.security import runner
        r = sandbox_policy
        files = [r / "home/.aws/credentials", r / "home/.env", r / "k/a.pem", r / ".ssh/x"]
        assert runner._pinned_dirs(files, r) == [r / ".ssh", r / "home/.aws"]

    def test_secret_stays_masked_after_mv(self, sandbox_policy):
        from agent.security import policy, runner
        if runner.select_backend() != "bwrap":
            pytest.skip("needs bwrap")
        r = policy.get().root
        for d, f in ((".aws", "credentials"), (".ssh", "mykey"), (".kube", "config")):
            (r / d).mkdir()
            (r / d / f).write_text("TOPSECRET")
        first = runner.run(["sh", "-c", "mv .aws a; mv .ssh s; mv .kube k; echo ok > .aws/new; ls -A"])
        assert "Device or resource busy" in first.stderr
        out = runner.run(["sh", "-c", "cat */credentials .*/credentials */mykey .ssh/mykey */config .kube/config; cat .aws/new"])
        assert "TOPSECRET" not in out.stdout and "ok" in out.stdout
