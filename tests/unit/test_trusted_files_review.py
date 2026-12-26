"""Review step 19: file tools cannot write what later sessions trust, listing
stays inside, and a read-only ceiling holds (docs/req/2026-12-23-agent-review.md)."""
from __future__ import annotations

import os

import pytest

from agent.config import Config
from agent.security import fs, path_grants, policy
from agent.tools.files.read import list_files


@pytest.fixture()
def project(tmp_path):
    def setup(agent_dir=".agent"):
        root = tmp_path / "proj"
        root.mkdir(exist_ok=True)
        c = Config()
        c.tools.working_dir = str(root)
        c.tools.agent_dir = agent_dir
        policy.setup(c)
        fs.init_root_pin()
        from agent.tools.files import paths
        paths._config = c
        return root
    from agent.tools.files import paths
    before = paths._config
    yield setup
    paths._config = before


@pytest.mark.parametrize("path", [
    "context/always/user", "context/always/system", "integrity.json", "integrity.key",
])
@pytest.mark.parametrize("agent_dir", [".agent", "state/agent"])
def test_trusted_state_is_write_denied(project, agent_dir, path):
    project(agent_dir)
    with pytest.raises(fs.WriteProtected):
        fs.check_writable(f"{agent_dir}/{path}")


def test_audit_baseline_is_write_denied(project):
    project()
    with pytest.raises(fs.WriteProtected):
        fs.check_writable(".agent/security/baseline.json")


def test_the_directories_exist_for_the_sandbox_to_bind(project):
    root = project()
    assert (root / ".agent/context/always").is_dir()
    assert (root / ".agent/security").is_dir()


class TestListFiles:
    @pytest.fixture()
    def root(self, project, tmp_path):
        root = project()
        (tmp_path / "outside").mkdir()
        (tmp_path / "outside" / "private.txt").write_text("x\n")
        (root / "src").mkdir()
        (root / "src" / "a.py").write_text("x\n")
        os.symlink(tmp_path / "outside", root / "link")
        os.symlink(tmp_path / "outside" / "private.txt", root / "file_link.txt")
        return root

    @pytest.mark.parametrize("pattern", ["../outside/*", "src/../../outside/*", "/etc/host*"])
    def test_pattern_cannot_leave(self, root, pattern):
        assert "error" in list_files(pattern=pattern)

    @pytest.mark.parametrize("pattern", ["link/*", "*.txt"])
    def test_symlinks_are_not_followed_out(self, root, pattern):
        assert list_files(pattern=pattern)["files"] == []

    def test_ordinary_listing(self, root):
        assert [f["path"] for f in list_files(pattern="**/*.py")["files"]] == ["src/a.py"]


@pytest.mark.parametrize("order", [1, -1])
def test_read_only_ceiling_wins_in_any_order(project, tmp_path, order):
    project()
    prod = tmp_path / "out" / "prod"
    prod.mkdir(parents=True)
    entries = [{"path": str(tmp_path / "out"), "mode": "rw"}, {"path": str(prod), "mode": "ro"}]
    path_grants._load_ceiling(entries[::order])
    with pytest.raises(path_grants.CeilingError, match="read-only"):
        path_grants.add_grant(prod, "rw")
    assert path_grants.add_grant(prod, "ro").mode == "ro"
    assert path_grants.add_grant(tmp_path / "out", "rw").mode == "rw"
