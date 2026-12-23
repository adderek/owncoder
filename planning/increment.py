"""Git-based snapshot/revert for incremental plan step execution.

Discovers all git repos under working_dir (including submodules), commits
a snapshot before a step begins, and reverts on failure.
"""
from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from agent.security import host_git as _hg

logger = logging.getLogger(__name__)

_SNAP_PREFIX = "owncoder-snap: "


class SnapshotError(RuntimeError):
    """Uncommitted work could not be saved, so the step must not start."""


@dataclass
class RepoSnapshot:
    repo: str       # absolute path to repo root
    sha: str        # HEAD SHA after snapshot (or current HEAD if clean)
    was_dirty: bool # True = we made a snapshot commit; False = tree was clean

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RepoSnapshot":
        return cls(repo=d["repo"], sha=d["sha"], was_dirty=d.get("was_dirty", False))


def find_git_repos(working_dir: str, max_depth: int = 4) -> list[str]:
    """Return sorted list of git repo roots under working_dir (inclusive).

    Handles normal repos (.git dir) and submodules (.git file).
    """
    from agent.security import path_policy
    base = Path(working_dir).resolve()
    found: set[str] = set()
    # Dependency trees and agent state are no repos to snapshot, and the
    # sandbox's post-command sweep does not look for planted ones in them.
    skip = path_policy.hidden_dir_names()

    def _walk(path: Path, depth: int) -> None:
        if (path / ".git").exists():
            found.add(str(path))
        if depth <= 0:
            return
        try:
            for child in sorted(path.iterdir()):
                if child.is_dir() and not child.is_symlink() and child.name not in skip:
                    _walk(child, depth - 1)
        except PermissionError:
            pass

    _walk(base, max_depth)
    return sorted(found)


def _git(*args: str, cwd: str, timeout: float = 30.0) -> tuple[str, str, int]:
    # Bound the call and disable interactive credential prompts so a snapshot
    # step can never hang the plan on a stuck git process.
    try:
        r = _hg.run(args, cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "", f"git timed out after {timeout:.0f}s: git {' '.join(args)}", 124
    return r.stdout, r.stderr, r.returncode


def _git_available() -> bool:
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True, timeout=10)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def _unsafe(repo: str, root: str | None = None) -> bool:
    """add/commit/reset/clean run on the host, so a nested repo whose own
    config runs filters or points at another work tree is not touched."""
    if root is None:
        from agent.security import policy
        if not policy.is_configured():
            return False
        root = str(policy.get().root)
    r, base = Path(repo).resolve(), Path(root).resolve()
    return r != base and _hg.untrusted_git_dir(r, base) and _hg.config_may_execute(r)


def snapshot_step(plan_id: str, step_id: str, working_dir: str) -> list[RepoSnapshot]:
    """Snapshot all git repos under working_dir. Returns one RepoSnapshot per repo.

    Dirty repos get a commit; clean repos record current HEAD (no commit made).
    Returns [] if git unavailable or no repos found. Raises SnapshotError when a
    dirty repo could not be committed: a later revert runs `reset --hard` and
    `clean`, which would destroy exactly the work that was not saved.
    """
    if not _git_available():
        return []
    repos = find_git_repos(working_dir)
    if not repos:
        return []

    msg = f"{_SNAP_PREFIX}{plan_id}:{step_id}"
    result: list[RepoSnapshot] = []

    for repo in repos:
        if _unsafe(repo, working_dir):
            logger.warning("snapshot: skipping %s — its git config may run commands", repo)
            continue
        status_out, err, rc = _git("status", "--porcelain", cwd=repo)
        if rc != 0:
            raise SnapshotError(f"{repo}: git status failed: {err.strip()}")
        committed = False
        if status_out.strip():
            before = _head(repo)
            for args in (("add", "-A"), ("commit", "-m", msg)):
                out, err, rc = _git(*args, cwd=repo)
                if rc != 0:
                    break
            committed = rc == 0 and _head(repo) != before
            # A submodule with changes of its own stays dirty in the parent
            # after `add -A` and has nothing to commit there; it is snapshotted
            # as its own repo. Anything else left over is unsaved work.
            if not committed and _unsaved_changes(repo):
                raise SnapshotError(
                    f"{repo}: could not commit the uncommitted changes: "
                    f"{(err or out).strip()[:300]}")
        sha = _head(repo)
        if sha:
            result.append(RepoSnapshot(repo=repo, sha=sha, was_dirty=committed))

    return result


def _head(repo: str) -> str:
    out, _, rc = _git("rev-parse", "--verify", "-q", "HEAD", cwd=repo)
    return out.strip() if rc == 0 else ""


def _unsaved_changes(repo: str) -> bool:
    out, _, rc = _git("status", "--porcelain", "--ignore-submodules=dirty", cwd=repo)
    return rc != 0 or bool(out.strip())


def revert_to_snapshots(snapshots: list[RepoSnapshot]) -> list[tuple[str, bool, str]]:
    """Revert repos that were snapshotted (was_dirty=True) to their snapshot SHA.

    Returns list of (repo_path, ok, message).
    """
    results: list[tuple[str, bool, str]] = []
    for snap in snapshots:
        if not snap.was_dirty:
            continue
        if _unsafe(snap.repo):
            results.append((snap.repo, False, "refused: git config may run commands"))
            continue
        try:
            # Plans saved before snapshot failures were detected may name a
            # commit that is not a snapshot; resetting to it loses user work.
            subject, _, rc0 = _git("log", "-1", "--format=%s", snap.sha, cwd=snap.repo)
            if rc0 != 0 or not subject.startswith(_SNAP_PREFIX):
                results.append((snap.repo, False,
                                f"refused: {snap.sha[:12]} is not a snapshot commit"))
                continue
            out1, err1, rc1 = _git("reset", "--hard", snap.sha, cwd=snap.repo)
            out2, err2, rc2 = _git("clean", "-fd", cwd=snap.repo)
            ok = rc1 == 0 and rc2 == 0
            msg = " | ".join(filter(None, [out1.strip(), err1.strip(), out2.strip(), err2.strip()]))
            results.append((snap.repo, ok, msg))
        except Exception as exc:
            results.append((snap.repo, False, str(exc)))
    return results


def squash_snapshot(repo: str, message: str) -> tuple[bool, str]:
    """Squash the snapshot commit: git reset --soft HEAD~1 + git commit -m message."""
    if _unsafe(repo):
        return False, "refused: git config may run commands"
    try:
        _, err1, rc1 = _git("reset", "--soft", "HEAD~1", cwd=repo)
        if rc1 != 0:
            return False, err1.strip()
        out2, err2, rc2 = _git("commit", "-m", message, cwd=repo)
        return rc2 == 0, (out2 + err2).strip()
    except Exception as exc:
        return False, str(exc)
