"""Host-side reads of files that lie in a tree the sandbox can write.

For code that opens what it found by walking the project or by a stored path —
indexer, review, graph, test detection — instead of taking a path from the
model (that is fs.safe_open). A sandboxed command can leave there

* a symlink to any host file: a plain open() follows it, and the text ends up in
  the index, a prompt or an embedding request;
* a FIFO: a plain open() waits for a writer and never returns.

So: the real file must lie in the tree (or a granted path), every directory is
opened without following links, and only a regular file is read. Everything else
raises PermissionError, which callers handle with the OSError they expect.
"""
from __future__ import annotations

import fnmatch
import os
import stat
from pathlib import Path
from typing import BinaryIO

from . import fs, path_grants, path_policy, policy


def _under(p: Path, base: Path) -> bool:
    return p == base or base in p.parents


def _refuse(path, why: str) -> PermissionError:
    return PermissionError(f"not read: {path} {why}")


def _secret(real: Path, base: Path, grant) -> bool:
    if grant is not None:
        return (fs._policy_decision(real, grant).max < path_policy.Access.READ
                or fs._is_read_protected(fs._guard_base(real, grant), real))
    if path_policy.evaluate(real, root=base,
                            agent_dir=base / ".agent").max < path_policy.Access.READ:
        return True
    if policy.is_configured():
        return fs._is_read_protected(base, real)
    rel = str(real.relative_to(base))
    return any(fnmatch.fnmatch(real.name, g) or fnmatch.fnmatch(rel, g)
               for g in fs._DEFAULT_READ_DENY_GLOBS)


def open_file(path: str | os.PathLike, base: str | os.PathLike | None = None,
              *, secrets: bool = False) -> BinaryIO:
    """Open *path* for reading bytes.

    *base*: the tree it was found in. Default: the project when *path* is in it,
    else its own directory. *secrets*: do not refuse keys and the like — for
    scanners that look for them.
    """
    p = Path(os.path.abspath(path))
    configured = policy.is_configured()
    if base is not None:
        tree = Path(base).resolve()
    elif configured and _under(p, policy.get().root):
        tree = policy.get().root
    else:
        tree = p.parent.resolve()
    real = Path(os.path.realpath(p))
    grant = path_grants.grant_for(real) if configured else None
    if _under(real, tree):
        anchor = tree
    elif grant is not None:
        anchor = grant.path
    else:
        raise _refuse(path, f"leads outside {tree}")
    if not secrets and _secret(real, anchor, grant):
        raise _refuse(path, "is a secret file")
    try:
        fd = fs._open_beneath(anchor, real, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                              | os.O_CLOEXEC, 0)
    except fs.SymlinkDenied as e:       # swapped since realpath
        raise _refuse(path, str(e)) from e
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise _refuse(path, "is not a regular file")
    return os.fdopen(fd, "rb")


def read_bytes(path, base=None, *, secrets: bool = False) -> bytes:
    with open_file(path, base, secrets=secrets) as f:
        return f.read()


def read_text(path, base=None, *, errors: str = "replace", secrets: bool = False) -> str:
    """UTF-8 text with universal newlines, as Path.read_text gives it."""
    text = read_bytes(path, base, secrets=secrets).decode("utf-8", errors=errors)
    return text.replace("\r\n", "\n").replace("\r", "\n")
