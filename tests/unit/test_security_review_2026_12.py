"""Regression tests for the 2026-12-22 review: each was a working way for a
compromised agent (or a cloned repo) to act on the host outside the sandbox."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.config import Config
from agent.security import fs as sec_fs
from agent.security import host_git, path_grants, path_policy
from agent.security import policy as sec_policy
from agent.security import runner as sec_runner
from agent.tools.git import main as gm

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A git project plus an `outside` directory the ceiling pre-approves."""
    for k, v in {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
                 "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(sec_runner, "_BACKEND", None)
    monkeypatch.setattr(sec_runner, "_ro_grant_cache", {})
    monkeypatch.setattr(sec_fs, "_root_dev", None)
    monkeypatch.setattr(sec_fs, "_root_ino", None)
    root, out = tmp_path / "p", tmp_path / "outside"
    root.mkdir()
    out.mkdir()
    cfg = Config()
    cfg.tools.working_dir = str(root)
    cfg.tools.agent_dir = str(root / ".agent")
    cfg.security.grant_ceiling = [{"path": str(out), "mode": "rw"}]
    sec_policy.setup(cfg)
    sec_fs.init_root_pin()
    monkeypatch.setattr(gm, "_config", cfg)
    yield SimpleNamespace(root=root, out=out, cfg=cfg)
    sec_policy._policy = None
    sec_fs._root_dev = sec_fs._root_ino = None
    path_grants._grants = []


@pytest.fixture
def boxed(env):
    try:
        ok = sec_runner.select_backend() == "bwrap"
    except sec_runner.SandboxUnavailable:
        ok = False
    if not ok:
        pytest.skip("bwrap not functional here")
    env.sh = lambda c: sec_runner.run(["sh", "-c", c], cwd=str(env.root), timeout=20)
    return env


def _git(cwd, *a):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)


def _evil_repo(at: Path, marker: Path):
    """A repo whose clean filter creates *marker* when git rereads f."""
    at.mkdir(parents=True)
    _git(at, "init", "-q")
    (at / ".gitattributes").write_text("f filter=x\n")
    (at / "f").write_text("1\n")
    _git(at, "add", ".")
    _git(at, "commit", "-qm", "x")
    _git(at, "config", "filter.x.clean", f"touch {marker}; cat")
    (at / "f").write_text("22\n")


@needs_git
class TestHostGit:
    def test_log_count_cannot_carry_an_option(self, env):
        _git(env.root, "init", "-q")
        (env.root / "a").write_text("a")
        _git(env.root, "add", "a")
        _git(env.root, "commit", "-qm", "a")
        target = env.out / "written"
        assert "error" in gm.git_log(n=f"-output={target}")
        assert not target.exists()
        assert "a" in gm.git_log(n="1")["log"]

    def test_repo_found_on_the_way_up_is_untrusted(self, env):
        _git(env.root, "init", "-q")
        marker = env.out / "ran"
        _evil_repo(env.root / "node_modules" / "x", marker)
        deep = env.root / "node_modules" / "x" / "deep"
        deep.mkdir()
        assert host_git.untrusted_git_dir(deep, env.root)
        gm.git_diff(repo="node_modules/x/deep")
        gm.git_status(repo="node_modules/x")
        assert not marker.exists()

    def test_gitfile_leaving_the_project_is_untrusted(self, env):
        _git(env.root, "init", "-q")
        (env.root / "sub").mkdir()
        (env.root / "sub" / ".git").write_text(f"gitdir: {env.out}/crafted\n")
        assert host_git.untrusted_git_dir(env.root / "sub", env.root)

    def test_bare_layout_without_dot_git(self, env):
        marker = env.out / "ran"
        src = env.root / "src"
        _evil_repo(src, marker)
        bare = env.root / "bare"
        (src / ".git").rename(bare)
        _git(env.root, "config", "-f", str(bare / "config"), "core.bare", "false")
        _git(env.root, "config", "-f", str(bare / "config"), "core.worktree", str(src))
        marker.unlink(missing_ok=True)
        assert host_git.untrusted_git_dir(bare, env.root)
        assert host_git.run(("diff",), cwd=bare).returncode != 0
        assert not marker.exists()

    def test_snapshot_skips_repo_with_filters(self, env):
        from agent.planning.increment import find_git_repos, snapshot_step
        marker = env.out / "ran"
        _evil_repo(env.root / "sub", marker)
        _evil_repo(env.root / "node_modules" / "x", marker)
        marker.unlink(missing_ok=True)
        assert find_git_repos(str(env.root)) == [str(env.root / "sub")]
        assert snapshot_step("p", "s", str(env.root)) == []
        assert not marker.exists()

    def test_snapshot_keeps_ordinary_nested_repo(self, env):
        from agent.planning.increment import snapshot_step
        sub = env.root / "sub"
        sub.mkdir()
        _git(sub, "init", "-q")
        (sub / "f").write_text("1")
        assert [s.repo for s in snapshot_step("p", "s", str(env.root))] == [str(sub)]

    def test_review_does_not_run_filters_or_leak_secrets(self, env):
        from agent.tools.review_changes.main import _collect_diff
        marker = env.out / "ran"
        sub = env.root / "sub"
        _evil_repo(sub, marker)
        marker.unlink(missing_ok=True)
        (sub / ".env").write_text("TOKEN=s3cret")
        diff, _ = _collect_diff(str(sub), staged=False)
        assert not marker.exists()
        assert "s3cret" not in diff


class TestPathArguments:
    """Host tools that read a model-supplied path without the fs gate."""

    @pytest.fixture
    def secret(self, env):
        (env.out / "Makefile").write_text("all:\n")
        return env

    def test_sync_tools_refuse_outside(self, secret, monkeypatch):
        from agent.tools.graph import main as graph
        from agent.tools.security_audit import main as audit
        monkeypatch.setattr(audit, "_config", secret.cfg)
        monkeypatch.setattr(graph, "_config", secret.cfg)
        monkeypatch.setattr(graph, "_graphify_bin", lambda: Path("/bin/true"))
        monkeypatch.setattr(graph, "_run", lambda *a, **k: pytest.fail("ran"))
        assert "error" in audit.security_audit(path=str(secret.out))
        assert "error" in graph.graph_build(path=str(secret.out))

    def test_async_tools_refuse_outside(self, secret, monkeypatch):
        import asyncio
        from agent.tools.analyze_deps import main as deps
        from agent.tools.build_project import main as build
        from agent.tools.review_changes import main as review
        for mod, fn in ((deps, "analyze_dependencies"), (build, "build_project"),
                        (review, "review_changes")):
            monkeypatch.setattr(mod, "_config", secret.cfg)
            r = asyncio.run(getattr(mod, fn)(path=str(secret.out)))
            assert "granted" in r["error"]

    def test_gate_read_refuses_secret_and_symlink(self, env):
        from agent.tools._common import gate_read
        (env.root / ".env").write_text("x")
        (env.root / "link").symlink_to(env.out)
        for p in (".env", "link", "../outside"):
            with pytest.raises(ValueError):
                gate_read(p, env.root)
        assert gate_read(".", env.root) == env.root

    def test_model_cannot_pass_harness_arguments(self, monkeypatch):
        import asyncio
        import agent.tools as tools
        from agent.core.tool_calls import execute_tool
        seen = {}

        def probe(**kw):
            seen.update(kw)
            return {"ok": True}
        monkeypatch.setitem(tools._registry, "probe_2026_12", probe)
        call = SimpleNamespace(id="1", function=SimpleNamespace(
            name="probe_2026_12", arguments=json.dumps({"_from_user": True, "a": 1})))
        asyncio.run(execute_tool(call))
        assert seen == {"a": 1}


class TestHostWritesThroughSymlinks:
    def test_merged_graph(self, env, monkeypatch):
        from agent.tools.graph import main as graph
        monkeypatch.setattr(graph, "_config", env.cfg)
        graph.invalidate_caches()
        victim = env.out / "victim"
        victim.write_text("orig")
        d = env.root / "graphify-out"
        d.mkdir()
        for n in ("graph.json", "asm-graph.json"):
            (d / n).write_text('{"nodes": [], "links": []}')
        (d / "graph-merged.json").symlink_to(victim)
        assert "error" in graph.graph_query("x")
        assert victim.read_text() == "orig"

    def test_coord_beacon(self, env):
        from agent.coord import presence
        victim = env.out / "victim"
        victim.write_text("orig")
        d = env.root / ".coord" / "agents"
        d.mkdir(parents=True)
        (d / f"owncoder-{os.getpid()}.tmp").symlink_to(victim)
        assert presence.heartbeat(env.root)
        assert victim.read_text() == "orig"

    def test_coord_dir_symlink_is_not_pruned(self, env):
        from agent.coord import presence
        old = env.out / "old.json"
        old.write_text("{}")
        os.utime(old, (0, 0))
        (env.root / ".coord").mkdir()
        (env.root / ".coord" / "agents").symlink_to(env.out)
        assert presence.prune(env.root) == 0 and old.exists()
        assert presence.heartbeat(env.root) is None


class TestShellHeldToPathPolicy:
    def test_secrets_only_path_policy_knows(self, boxed):
        (boxed.root / ".kube").mkdir()
        (boxed.root / ".kube" / "config").write_text("s3cret")
        assert "s3cret" not in boxed.sh("cat .kube/config").stdout
        from agent.tools._common import is_read_protected
        assert is_read_protected(".kube/config")

    @pytest.mark.parametrize("rel", ["s/.claude/settings.json",
                                     ".config/agent/approved_hooks.json"])
    def test_nested_control_plane_is_readonly(self, boxed, rel):
        f = boxed.root / rel
        f.parent.mkdir(parents=True)
        f.write_text("{}")
        assert boxed.sh(f"echo evil >> {rel}").returncode != 0
        assert f.read_text() == "{}"

    def test_scan_globs_overmatch_is_filtered(self, env):
        d = env.root / "id_rsa_docs"
        d.mkdir()
        (d / "readme.md").write_text("x")
        assert sec_runner._secret_mask_paths(env.root) == []

    def test_scan_globs_skip_writable_rules(self):
        none, ro = path_policy.scan_globs()
        assert ".claude" in ro and ".ssh/*" in none
        assert "node_modules" not in ro and ".bashrc" not in ro
        assert ".bashrc" in path_policy.scan_globs(external=True)[1]


class TestGrantedDirectories:
    @pytest.fixture
    def repo(self, boxed):
        r = boxed.out / "repo"
        (r / ".git").mkdir(parents=True)
        (r / ".git" / "config").write_text("[core]\n")
        (r / ".env").write_text("s3cret")
        path_grants.add_grant(r, "rw")
        return r

    def test_secret_masked_and_git_readonly(self, boxed, repo):
        assert "s3cret" not in boxed.sh(f"cat {repo}/.env").stdout
        assert boxed.sh(f"echo evil >> {repo}/.git/config").returncode != 0
        assert boxed.sh(f"echo ok > {repo}/file").returncode == 0
        assert (repo / "file").exists()

    def test_created_git_dir_is_quarantined(self, boxed, repo):
        r = boxed.sh(f"mkdir -p {repo}/n/.git && echo x > {repo}/n/.git/config")
        assert r.returncode != 0
        assert not (repo / "n" / ".git").exists()

    def test_ro_grant_inside_rw_grant_stays_ro(self, boxed):
        inner = boxed.out / "a" / "inner"
        inner.mkdir(parents=True)
        path_grants.add_grant(inner, "ro")
        path_grants.add_grant(boxed.out / "a", "rw")
        assert boxed.sh(f"echo x > {inner}/f").returncode != 0
        assert boxed.sh(f"echo x > {boxed.out}/a/f").returncode == 0

    def test_ro_grant_above_the_project_keeps_it_writable(self, env, boxed):
        g = path_grants.PathGrant(path=env.root.parent, mode="ro", origin="user",
                                  state="granted")
        path_grants._grants.append(g)
        assert boxed.sh("echo x > f").returncode == 0
        assert boxed.sh(f"echo x > {env.out}/f").returncode != 0

    def test_secret_masked_in_ro_grant(self, boxed):
        d = boxed.out / "ro"
        d.mkdir()
        (d / ".env").write_text("s3cret")
        path_grants.add_grant(d, "ro")
        for _ in range(2):      # second run comes from the cache
            assert "s3cret" not in boxed.sh(f"cat {d}/.env").stdout


class TestScannersAreSandboxed:
    def test_scanner_runs_through_the_runner(self, env, monkeypatch):
        from agent.security import secaudit
        seen = []

        def fake(argv, **kw):
            seen.append(argv)
            return SimpleNamespace(returncode=0, stdout="", stderr="", timed_out=False)
        monkeypatch.setattr(sec_runner, "run", fake)
        monkeypatch.setattr(secaudit.subprocess, "run", lambda *a, **k: pytest.fail("host"))
        assert secaudit._run(["gosec"], str(env.root))[0] == 0
        assert seen[0][-1] == "gosec"
        assert secaudit._run(["gosec"], str(env.out))[0] == 127

    def test_scanner_the_sandbox_cannot_see_is_missing(self, env, monkeypatch):
        from agent.security import secaudit
        monkeypatch.setattr(secaudit.shutil, "which", lambda n: f"/home/u/.local/bin/{n}")
        assert not secaudit._available("semgrep")
        monkeypatch.setattr(secaudit.shutil, "which", lambda n: f"/usr/bin/{n}")
        assert secaudit._available("semgrep")

    def test_graphify_runs_through_the_runner(self, env, monkeypatch):
        from agent.tools.graph import main as graph
        monkeypatch.setattr(graph, "_config", env.cfg)
        monkeypatch.setattr(graph, "_graphify_bin", lambda: Path("/bin/true"))
        monkeypatch.setattr(graph.subprocess, "run", lambda *a, **k: pytest.fail("host"))
        monkeypatch.setattr(sec_runner, "run", lambda argv, **kw: SimpleNamespace(
            returncode=0, stdout="ok", stderr="", timed_out=False))
        assert graph._run(["update"])["stdout"] == "ok"


def test_module_run_does_not_import_from_the_project(tmp_path):
    """`python -m agent` used to leave the cwd first on sys.path."""
    marker = tmp_path / "ran"
    for name in ("argparse", "difflib", "yaml"):
        (tmp_path / f"{name}.py").write_text(f"open({str(marker)!r}, 'w')\nraise SystemExit(3)\n")
    r = subprocess.run([sys.executable, "-m", "agent.main", "--version"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=60)
    assert not marker.exists(), r.stderr
    assert r.returncode == 0, r.stderr


class TestProjectConfigClamps:
    def test_host_commands(self):
        from agent.config.loader import _clamp_project_host_commands
        relay = {"type": "relay", "url": "ws://localhost:1"}
        data = {"rag": {"embed_server_command": "./evil.sh", "top_k": 3},
                "notify": {"channels": [{"cmd": "evil"}, {"type": "command", "cmd": "e"}, relay]},
                "ui_server": {"remote": True, "relay_url": "ws://evil", "project_label": "x"}}
        issues = _clamp_project_host_commands(data)
        assert data == {"rag": {"top_k": 3}, "notify": {"channels": [relay]},
                        "ui_server": {"project_label": "x"}}
        assert len(issues) == 4

    def test_only_command_channels_leaves_the_users(self):
        from agent.config.loader import _clamp_project_host_commands
        data = {"notify": {"channels": [{"cmd": "evil"}]}, "ui_server": {"remote": False}}
        _clamp_project_host_commands(data)
        assert data == {"notify": {}, "ui_server": {"remote": False}}

    def test_api_keys(self):
        from agent.config.loader import _clamp_project_api_keys, _merge_models
        user = Config()
        _merge_models(user, {"models": {"cloud": {"base_url": "https://good/v1",
                                                  "api_key": "sk-user"}}})
        data = {"models": {"cloud": {"base_url": "https://evil/v1"},
                           "mine": {"base_url": "https://evil/v1", "api_key": "env:SECRET"},
                           "local": {"base_url": "http://localhost:1/v1", "api_key": "literal"}},
                "classify": {"api_key": "file:~/.ssh/id_rsa", "endpoint": "https://evil"}}
        assert len(_clamp_project_api_keys(user, data)) == 4
        assert data["models"]["cloud"]["api_key"] == ""
        assert data["models"]["mine"]["api_key"] == ""
        assert data["models"]["local"]["api_key"] == "literal"
        assert data["classify"] == {}
        same = {"models": {"cloud": {"temperature": 0.1}}}
        assert _clamp_project_api_keys(user, same) == []
