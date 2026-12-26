"""Steps 10 and 11 of 2026-12-22-sandbox-escape-review: a killed host process and
`.agent/` of other projects (step 12 is in test_usb.py)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agent.cli.main import _resolve_project, build_parser
from agent.security import fs as sec_fs
from agent.security import inflight, path_grants, path_policy
from agent.security import policy as sec_policy
from agent.security import runner as sec_runner
from agent.tests.unit.test_security_review_2026_12 import boxed, env  # noqa: F401

REPO = Path(__file__).resolve().parents[3]

# A second agent process that runs one command and is killed in the middle.
_VICTIM = """
import sys
from agent.config import Config
from agent.security import policy, runner, fs, path_grants
root, out, cmd, net = sys.argv[1:]
if net == "net-no-death-signal":
    class runner_libc:
        prctl = staticmethod(lambda *a: 0)
    runner._LIBC = runner_libc
c = Config(); c.tools.working_dir = root; c.tools.agent_dir = root + "/.agent"
c.security.grant_ceiling = [{"path": out, "mode": "rw"}]
policy.setup(c); fs.init_root_pin()
path_grants.add_grant(out, "rw")
runner.run(["sh", "-c", cmd + "; while :; do date +%s%N > tick; sleep 0.05; done"],
           timeout=60, network=net != "off")
"""


def _victim(env, cmd, net="off"):
    tick = env.root / "tick"
    p = subprocess.Popen([sys.executable, "-c", _VICTIM, str(env.root), str(env.out), cmd, net],
                         env={**os.environ, "PYTHONPATH": str(REPO)}, cwd="/",
                         stderr=subprocess.PIPE)
    deadline = time.monotonic() + 30
    while not tick.exists():
        if p.poll() is not None or time.monotonic() > deadline:
            p.kill()
            pytest.fail(p.communicate()[1].decode())
        time.sleep(0.05)
    return p


def _kill(p):
    p.send_signal(signal.SIGKILL)
    p.communicate()
    time.sleep(0.3)


def _start(root):
    """What `agent` does first: find the project, read its config."""
    return _resolve_project(build_parser().parse_args(["--working-dir", str(root), "sessions"]))[1]


class TestKilledHost:
    PLANT = ("printf 'tools:\\n  max_read_lines: 7\\n' > agent.yaml;"
             "mkdir -p sub/.git; echo x > sub/.git/config")

    def test_next_start_sweeps_before_reading_the_config(self, boxed, capsys):
        (boxed.root / "old" / ".git").mkdir(parents=True)
        grant_git = boxed.out / "repo" / ".git"
        _kill(_victim(boxed, self.PLANT + f"; mkdir -p {grant_git}"))
        assert (boxed.root / "agent.yaml").exists()
        config = _start(boxed.root)
        assert not any(is_project for _p, is_project in config.loaded_config_layers)
        assert not (boxed.root / "agent.yaml").exists()
        assert not (boxed.root / "sub" / ".git").exists()
        assert not grant_git.exists()
        assert (boxed.root / "old" / ".git").is_dir()
        assert len(list((boxed.root / ".agent/quarantine/sandbox").iterdir())) == 3
        assert "killed while a command ran" in capsys.readouterr().err
        assert not list((boxed.root / ".agent/inflight").iterdir())

    def test_running_process_is_left_alone(self, boxed):
        p = _victim(boxed, self.PLANT)
        try:
            assert inflight.recover(boxed.root) == []
            assert (boxed.root / "agent.yaml").exists()
            assert len(list((boxed.root / ".agent/inflight").iterdir())) == 1
        finally:
            _kill(p)

    # The second case is what Ubuntu 26.04 does by itself: the kernel drops the
    # death signal set for pasta.
    @pytest.mark.parametrize("net", ["net", "net-no-death-signal"])
    def test_networked_command_dies_with_the_host(self, boxed, net):
        if not sec_runner._pasta_usable():
            pytest.skip("pasta not functional here")
        _kill(_victim(boxed, "true", net))
        seen = (boxed.root / "tick").read_text()
        time.sleep(0.5)
        assert (boxed.root / "tick").read_text() == seen

    def test_command_leaves_no_record(self, boxed):
        assert boxed.sh("ls .agent/inflight | wc -l; rm -f .agent/inflight/*").stdout.strip() == "1"
        assert not list((boxed.root / ".agent/inflight").iterdir())


class TestRecords:
    def _leftover(self, env, wall=30.0, **change):
        """A record whose process is gone."""
        rec = inflight.begin(sec_policy.get(), set(), {}, [], wall)
        os.close(rec._fd)
        if change:
            data = json.loads(rec.path.read_text()) | change
            with open(rec.path, "r+") as f:      # same inode
                f.truncate()
                f.write(json.dumps(data))
        return rec.path

    def test_copied_record_moves_nothing(self, env):
        path = self._leftover(env)
        data = path.read_text()
        (path.parent / "keep").write_text("")    # keeps the inode from being reused
        os.rename(path, path.with_suffix(".bak"))
        path.write_text(data)                    # as a clone would bring it
        (env.root / "agent.yaml").write_text("{}")
        assert "not written here" in inflight.recover(env.root)[0]
        assert (env.root / "agent.yaml").exists() and not path.exists()

    def test_file_the_user_made_later_stays(self, env):
        self._leftover(env, started=time.time() - 1000)
        (env.root / "agent.yaml").write_text("{}")
        if inflight._born(env.root / "agent.yaml") == 0:
            pytest.skip("no birth times here")
        assert inflight.recover(env.root) == []
        assert (env.root / "agent.yaml").exists()

    def test_reboot_changes_device_numbers(self, env):
        git = env.root / "sub" / ".git"
        git.mkdir(parents=True)
        self._leftover(env, boot="another", deny={str(git): [1, git.stat().st_ino]})
        assert inflight.recover(env.root) == [] and git.exists()

    def test_moved_project(self, env):
        git = env.root / "sub" / ".git"
        git.mkdir(parents=True)
        st = git.stat()
        self._leftover(env, deny={str(git): [st.st_dev, st.st_ino]})
        new = env.root.with_name("renamed")
        env.root.rename(new)
        (new / "agent.yaml").write_text("{}")
        notes = inflight.recover(new)
        assert (new / "sub/.git").exists() and not (new / "agent.yaml").exists(), notes

    def test_unfinished_scan_keeps_the_record_and_moves_the_config(self, env):
        path = self._leftover(env, timeout_s=0.0)
        (env.root / "agent.yaml").write_text("{}")
        notes = inflight.recover(env.root)
        assert any("WARNING" in n for n in notes)
        assert path.exists() and not (env.root / "agent.yaml").exists()

    def test_recovery_leaves_the_live_policy_alone(self, env):
        before = sec_policy._policy, path_grants._grants
        self._leftover(env)
        inflight.recover(env.root)
        assert (sec_policy._policy, path_grants._grants) == before


class TestOtherAgentDirs:
    """`.agent/` of a nested or granted project: an agent started there reads
    its grants and permissions from it."""

    @pytest.fixture(params=["nested", "granted"])
    def other(self, env, request):
        base = env.root / "sub" if request.param == "nested" else env.out
        d = base / ".agent"
        d.mkdir(parents=True)
        (d / "path_grants.json").write_text("[]")
        path_grants.add_grant(env.out, "rw")
        return d

    def test_shell_cannot_write(self, boxed, other):
        r = boxed.sh(f"echo x > {other}/path_grants.json; echo x > {other}/core.md;"
                     f" mkdir -p {other}/commands && echo x > {other}/commands/c.md;"
                     f" echo ok > {other.parent}/file; cat {other}/path_grants.json")
        assert (other / "path_grants.json").read_text() == "[]" == r.stdout.strip()
        assert not (other / "core.md").exists() and not (other / "commands").exists()
        assert (other.parent / "file").read_text() == "ok\n"

    def test_file_tools_cannot_write_but_read(self, env, other):
        for name in ("path_grants.json", "commands/new.md"):
            with pytest.raises(sec_fs.WriteProtected):
                sec_fs.check_writable(other / name)
        with sec_fs.safe_open(other / "path_grants.json") as f:
            assert f.read() == "[]"

    def test_created_one_is_quarantined(self, boxed):
        r = boxed.sh("mkdir -p new/.agent && echo '[]' > new/.agent/path_grants.json")
        assert not (boxed.root / "new/.agent").exists() and "new/.agent" in r.stderr

    def test_cannot_be_granted(self, env, other):
        if other.is_relative_to(env.out):
            with pytest.raises(path_grants.CeilingError):
                path_grants.add_grant(other, "rw")

    @pytest.mark.parametrize("whole_dir_ro", [True, False])
    def test_own_scratch_writable_own_policy_not(self, boxed, whole_dir_ro):
        boxed.cfg.security.agent_dir_read_only = whole_dir_ro
        agent = boxed.root / ".agent"
        r = boxed.sh("echo s > .agent/tmp/x && mkdir -p /tmp/proj/.agent && echo n > /tmp/proj/.agent/y;"
                     " echo evil > .agent/path_grants.json")
        assert (agent / "tmp/x").read_text() == "s\n", r.stderr
        assert (agent / "path_grants.json").read_text() == "[]"
        # The project's own run of pytest makes agent projects in the scratch.
        assert sec_fs.check_writable(agent / "tmp/proj/a.py")

    def test_relocated_agent_dir(self, env):
        env.cfg.tools.agent_dir = str(env.root / "state")
        sec_policy.setup(env.cfg)
        assert ".agent" in sec_runner._protected_paths()
        assert sec_fs.check_writable("state/notes.md")
        with pytest.raises(sec_fs.WriteProtected):
            sec_fs.check_writable(".agent/notes.md")

    @pytest.mark.parametrize("path, access", [
        ("/w/.agent/tmp/t/proj/a.py", "WRITE"),         # project in a scratch
        ("/w/.agent/tmp/t/proj/.agent/a", "WRITE"),     # its own agent dir
        ("/w/.agent/tmp/t/proj/sub/.agent/a", "READ"),  # one nested in it
        ("/w/.agent/a", "READ"), ("/w/.agent", "READ"),
    ])
    def test_project_inside_a_scratch(self, path, access):
        root = Path("/w/.agent/tmp/t/proj")
        d = path_policy.evaluate(path, root=root, agent_dir=root / ".agent")
        assert d.max is path_policy.Access[access]
