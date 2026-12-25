from __future__ import annotations

import functools
import json
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.config import Config

_config: "Config | None" = None
_undo_stack: dict[str, str] = {}


def setup(config: "Config") -> None:
    global _config
    _config = config
    # New tools-layer session → reset the in-memory edit journal, then restore
    # whatever a previous process persisted (no-op when [checkpoints] persist
    # is off, which leaves the old memory-only behavior).
    try:
        from agent.core.checkpoint import setup as _ckpt_setup
        _ckpt_setup(config)
    except Exception:
        pass
    # expect_rev enforcement level + a fresh (never durable) handle registry.
    try:
        from agent.core import revisions as _revisions
        _revisions.setup(config)
    except Exception:
        logging.debug("revisions: setup failed; expect_rev stays off", exc_info=True)
    # Keep the security harness synchronised with the working directory the
    # tools layer is using. Without this, a second setup() (common in tests
    # that iterate through tmp_paths) leaves the security policy pinned to
    # a stale root.
    try:
        from agent.security import policy as _sec_policy, fs as _sec_fs
        _sec_policy.setup(config)
        _sec_fs._root_dev = None
        _sec_fs._root_ino = None
        _sec_fs.init_root_pin()
    except Exception as e:
        logging.warning("Failed to initialize security policy: %s", e)


class PathAccessDenied(ValueError):
    """The security gate refused a path: an expected policy outcome, not a
    tool crash. Callers log it without a traceback."""


def _working_dir() -> Path:
    if _config:
        return Path(_config.tools.working_dir).resolve()
    return Path.cwd()


def _rel_path(fpath: Path) -> str:
    """*fpath* relative to the working dir, for the rules checks.

    A path grant can put a resolved path outside the root; that one stays
    absolute (``pol.root / abs`` is the abs path, so the security checks
    still see the real location) instead of ``relative_to`` raising.
    """
    try:
        return str(fpath.relative_to(_working_dir()))
    except ValueError:
        return str(fpath)


def _resolve(path: str) -> Path:
    """Resolve *path* inside the working directory, rejecting escapes and
    symlink traversal. Delegates to the security.fs gate when the security
    harness is initialized; otherwise falls back to a minimal local check
    for tests that stand up a bare ToolsConfig.
    """
    try:
        from agent.security import policy as _sec_policy, fs as _sec_fs
        # Only defer to security if files._config is set — otherwise the
        # tools layer is mid-reset (e.g. in a test fixture) and the pinned
        # security root may point at a stale tmp_path.
        if _config is not None and _sec_policy.is_configured():
            try:
                return _sec_fs.safe_resolve(path)
            except _sec_fs.PathEscape:
                # Gate is live and says no. Surface it here: falling through to
                # the local check below would report the same rejection without
                # the one thing that fixes it — the path is outside the project
                # root and needs a grant (request_path_access / `/paths add`).
                raise PathAccessDenied(
                    f"path escapes working directory: {path!r} — outside the "
                    f"project root and no path grant covers it. For temporary "
                    f"files write under $AGENT_TMP instead (no grant needed). "
                    f"Otherwise ask the user to grant it (request_path_access, "
                    f"or /paths add <path> ro|rw — rw for writes)."
                ) from None
    except ImportError:
        pass
    except ValueError:
        raise
    except Exception:
        pass
    import os as _os
    p = Path(path)
    if not p.is_absolute():
        p = _working_dir() / p
    base = _working_dir().resolve()
    # Reject any existing symlink component along the literal requested
    # path before calling resolve() — otherwise a symlink inside the root
    # that points outside would silently pass the _within check below.
    parts: list[str] = []
    for part in p.parts:
        if part == "..":
            if parts:
                parts.pop()
            continue
        if part == ".":
            continue
        parts.append(part)
    base_parts = list(base.parts)
    if parts[: len(base_parts)] != base_parts:
        raise ValueError(f"Path escapes working directory: {path!r}")
    cur = Path(*base_parts)
    for part in parts[len(base_parts):]:
        cur = cur / part
        if not _os.path.lexists(cur):
            break
        if _os.path.islink(cur):
            raise ValueError(f"Symlink traversal denied: {cur}")
    resolved = p.resolve()
    if resolved != base and not str(resolved).startswith(str(base) + "/"):
        raise ValueError(f"Path escapes working directory: {path!r}")
    return resolved


def _gated() -> bool:
    """True when the security harness is live for the files layer — the same
    condition _resolve uses to defer to security.fs."""
    try:
        from agent.security import policy as _sec_policy
    except ImportError:
        return False
    return _config is not None and _sec_policy.is_configured()


class NotUtf8Error(ValueError):
    """A file that cannot be edited as text without damaging it."""


def _read_text(fpath: Path, *, lossy: bool = False) -> str:
    """Text of *fpath*. The edit tools write the whole string back, so a file
    that is not valid UTF-8 raises instead of having its other bytes replaced
    by U+FFFD; *lossy* is for display only.

    Reads through security.fs.safe_open (fd walk, O_NOFOLLOW on
    every component): a path checked by _resolve can be swapped for a symlink
    by a concurrent sandboxed command before a plain open() follows it."""
    if _gated():
        from agent.security import fs as _sec_fs
        with _sec_fs.safe_open(fpath, "rb") as f:
            raw = f.read()
    else:
        raw = fpath.read_bytes()
    if lossy:
        return raw.decode("utf-8", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise NotUtf8Error(
            f"{fpath.name} is not UTF-8 (byte 0x{raw[e.start]:02x} at offset {e.start}); "
            "editing it as text would damage it. Nothing was changed. Convert it first "
            "(e.g. iconv) if the user agrees, or edit the bytes with a script.") from None


# The calls of one model turn run in parallel threads, and so do sub-agents. Every
# file-changing tool reads, computes and writes back, so two of them on one file
# would each start from the same text and the later write would drop the other
# edit while both report ok. One lock for all files: edits are short, and a single
# edit_file call can touch several files.
_edit_lock = threading.RLock()


def one_edit_at_a_time(fn):
    """Decorator for tools that read a file, change it and write it back."""
    @functools.wraps(fn)
    def locked(*args, **kwargs):
        with _edit_lock:
            return fn(*args, **kwargs)
    return locked


def _write_text(fpath: Path, content: str) -> None:
    """Replace *fpath* in one step through security.fs.atomic_write, which
    re-applies the write-deny gate at the moment of the write."""
    if _gated():
        from agent.security import fs as _sec_fs
        _sec_fs.atomic_write(fpath, content.encode("utf-8"))
        return
    from agent._atomic import write_text_atomic
    write_text_atomic(fpath, content)


def _disk_path(path: str) -> str:
    """Where *path* actually lives: a literal ``/tmp/...`` was written into the
    scratch (security.fs maps it), so journal and re-read it there — otherwise
    the changeset reads the host /tmp, finds nothing and reports a foreign
    delete, and a rollback would write into the host /tmp."""
    if not _gated():
        return path
    try:
        from agent.security import policy as _sec_policy
        return str(_sec_policy.get().map_tmp(Path(path)))
    except Exception:
        return path


def _post_write_stats(path: str) -> dict:
    """Read the just-written file once for everything downstream needs.

    Returns {} when the file cannot be read (deleted, unreadable, a directory);
    callers must treat a missing ``after_sha`` as *unknown*, not as unchanged.
    """
    try:
        fpath = _working_dir() / path if not Path(path).is_absolute() else Path(path)
        if not fpath.is_file():
            return {}
        raw = fpath.read_bytes()
    except OSError:
        return {}
    stats: dict = {"size_bytes": len(raw), "lines": raw.count(b"\n") + (
        1 if raw and not raw.endswith(b"\n") else 0)}
    try:
        from agent.core.checkpoint import sha_text
        # Hash the text as the tools layer sees it, matching how pre-images are
        # hashed — so one edit's after_sha equals the next edit's before_sha.
        stats["after_sha"] = sha_text(raw.decode("utf-8", errors="replace"))
    except Exception:
        pass
    return stats


def _log_edit(tool: str, path: str, outcome: str, expect_rev: str | None = None,
              **extra) -> None:
    single = outcome == "ok" and path not in ("<multi>",)
    disk = _disk_path(path) if single else path
    stats = _post_write_stats(disk) if single else {}
    # Journal successful single-file edits for checkpoint/rollback. The undo
    # stack holds this edit's pre-image (None → file was created).
    if single:
        try:
            from agent.core.checkpoint import journal_record
            from agent.core.revisions import journal_note
            journal_record(disk, _undo_stack.get(path), stats.get("after_sha"),
                           pinned=journal_note(expect_rev))
        except Exception:
            pass
    try:
        agent_dir = Path(_config.tools.agent_dir) if _config else Path(".agent")
        if not agent_dir.is_absolute():
            agent_dir = _working_dir() / agent_dir
        agent_dir.mkdir(parents=True, exist_ok=True)
        rec: dict = {"ts": time.time(), "tool": tool, "path": path, "outcome": outcome, **extra}
        for key in ("size_bytes", "lines"):
            if key in stats:
                rec[key] = stats[key]
        with (agent_dir / "edit_stats.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass
