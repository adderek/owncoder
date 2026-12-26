"""Sandboxed commands in flight, on disk — so quarantine survives a killed host.

runner.run() snapshots the protected paths before a command and quarantines the
ones it created or replaced. Killed in between (SIGKILL, closed terminal, a
background thread cut off at exit), the host never swept, and the next start
read a planted `agent.yaml` as the project config. The snapshot is therefore
also written to `<root>/.agent/inflight/` and removed after the sweep; a record
nobody holds is swept by `recover()` before the project config is loaded.

* Alive or dead is the record's flock: it ends with the process, also across
  pid namespaces, and a reused pid cannot fake it.
* `<root>/.agent`, not `tools.agent_dir`: at recovery the config that could
  relocate it is not loaded yet, and `.agent` is what marks a project.
* A record names its own inode. One that came with a clone, a copy or a backup
  does not match and is dropped: it would describe other inodes, and a cloned
  repo could use it to have the host move the user's files.

Not covered: power loss (no fsync per command), and a command that was still
running after a suspend longer than its time limit (see `ours` in _sweep).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import subprocess
import time
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

DIRNAME = "inflight"
_SLACK_S = 60.0                 # start-up of the command, clock granularity
_unaudited: list[str] = []


class Record:
    def __init__(self, path: Path, fd: int):
        self.path, self._fd = path, fd

    def clear(self) -> None:
        try:
            self.path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("inflight: cannot remove %s: %s", self.path, e)
        os.close(self._fd)


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def _rules_id() -> str:
    from . import path_policy
    return hashlib.sha256(repr(path_policy.RULES).encode()).hexdigest()[:16]


def begin(pol, guarded: set[str], deny: dict[Path, tuple[int, int]], grants: list,
          wall: float) -> Record | None:
    """Record one command's before-state. None (with a warning) when it cannot
    be written: the command then runs with the in-process sweep only."""
    from . import audit
    if _unaudited:
        audit.record("run.recovered", notes=list(_unaudited))
        _unaudited.clear()
    home = pol.root / ".agent"
    d = (home if home.is_dir() else pol.agent_dir) / DIRNAME
    path = d / f"{os.getpid()}-{uuid.uuid4().hex[:12]}.json"
    tmp = path.with_suffix(".tmp")
    fd = None
    try:
        d.mkdir(parents=True, exist_ok=True)
        if d.is_symlink():
            raise OSError(f"{d} is a symlink")
        fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = json.dumps({
            "ino": os.fstat(fd).st_ino,
            "boot": _boot_id(),
            "rules": _rules_id(),
            "started": time.time(),
            "wall": wall,
            "root": str(pol.root),
            "agent_dir": str(pol.agent_dir),
            "guarded": sorted(guarded),
            "deny": {str(p): ident for p, ident in deny.items()},
            "grants": [[str(g.path), g.mode] for g in grants],
            "write_deny": pol.cfg.write_deny_globs,
            "extra_write_deny": list(pol.extra_write_deny),
            "timeout_s": pol.cfg.mask_scan_timeout_s,
            "max_matches": pol.cfg.mask_scan_max_matches,
        }).encode()
        with os.fdopen(os.dup(fd), "wb") as f:
            f.write(data)
        os.rename(tmp, path)        # recover() never sees a half-written record
        return Record(path, fd)
    except OSError as e:
        logger.warning("inflight: no record for this command, a crash during it "
                       "would leave its files unchecked: %s", e)
        if fd is not None:
            os.close(fd)
            tmp.unlink(missing_ok=True)
        return None


def recover(root: Path) -> list[str]:
    """Sweep what commands of dead host processes left in *root*; return notes
    for the user. Runs before the project config is read."""
    root = Path(root).resolve()
    d = root / ".agent" / DIRNAME
    if d.is_symlink() or not d.is_dir():
        return []
    notes: list[str] = []
    for path in sorted(d.glob("*.json")):
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError:
            continue                # cleared meanwhile, or not a plain file
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not path.exists():
                continue            # another start swept it first
            rec = _parse(fd)
            if rec is None:
                notes.append(f"[sandbox] ignored {path}: not written here")
            else:
                found = len(notes)
                try:
                    _sweep(root, rec, notes)
                finally:
                    if len(notes) > found:
                        notes.insert(found, "[sandbox] an agent process was killed while a "
                                            "command ran; checked what that command left:")
            path.unlink(missing_ok=True)
        except BlockingIOError:
            continue                # its process is still running
        except Exception as e:      # the record stays for the next start
            logger.warning("inflight: %s", path, exc_info=True)
            notes.append(f"[sandbox] WARNING: files left by an interrupted command "
                         f"could not be checked ({path}): {e}")
        finally:
            os.close(fd)
    _unaudited.extend(notes)
    return notes


def _parse(fd: int) -> dict | None:
    try:
        with os.fdopen(os.dup(fd), "rb") as f:
            rec = json.loads(f.read())
        return rec if rec["ino"] == os.fstat(fd).st_ino else None
    except (ValueError, KeyError, TypeError):
        return None


def _born(p: Path) -> float:
    """Birth time; 0 when unknown. os.stat has none before Python 3.15."""
    try:
        r = subprocess.run(["stat", "-c", "%W", "--", str(p)], capture_output=True, timeout=5)
        return float(r.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def _sweep(root: Path, rec: dict, notes: list[str]) -> None:
    from agent.config.models import SecurityConfig

    from . import path_grants, policy, runner

    old_root = Path(rec["root"])

    def here(p: str) -> Path:       # the project may have been moved since
        q = Path(p)
        return root / q.relative_to(old_root) if q.is_relative_to(old_root) else q

    same_boot = rec["boot"] == _boot_id()
    before: dict[Path, tuple[int, int]] = {}
    for p, (dev, ino) in rec["deny"].items():
        q = here(p)
        if not same_boot:           # device numbers may change over a reboot
            try:
                dev = os.lstat(q).st_dev
            except OSError:
                continue
        before[q] = (dev, ino)

    ended = rec["started"] + rec["wall"] + _SLACK_S
    same_rules = rec["rules"] == _rules_id()

    def ours(p: Path) -> bool:
        """Could the command have made *p*? Not what the user added later, nor
        an old file that only today's rules protect."""
        if _born(p) > ended:
            return False
        return same_rules or os.lstat(p).st_ctime >= rec["started"]

    cfg = SecurityConfig(write_deny_globs=rec["write_deny"],
                         mask_scan_timeout_s=rec["timeout_s"],
                         mask_scan_max_matches=rec["max_matches"])
    saved = policy._policy, path_grants._grants
    policy._policy = policy.Policy(root=root, agent_dir=here(rec["agent_dir"]), cfg=cfg,
                                   extra_write_deny=rec["extra_write_deny"])
    path_grants._grants = [
        path_grants.PathGrant(path=Path(p), mode=m, origin="user", state="granted")
        for p, m in rec["grants"]]
    try:
        # Not audited here: whether the audit log may be written (incognito) or
        # must be sealed (vault) is in the config, which is not loaded yet.
        # The root config names first: they need no walk that could fail.
        notes += runner._sweep_created(root, set(rec["guarded"]), ours)
        notes += runner._sweep_replaced(root, before, ours)
    finally:
        policy._policy, path_grants._grants = saved
