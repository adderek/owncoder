"""Replace a file's content in one step.

Writing in place truncates first: a crash, a kill or a full disk in between
leaves the file empty or cut, and the old content is gone. Here the old file
stays complete until the new one is on disk.

Files the agent's *tools* write go through security.fs.atomic_write instead,
which adds the path gate.
"""
from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path


def write_bytes_atomic(path: Path | str, data: bytes, mode: int | None = None) -> None:
    """Write *data* to *path* via a temp file in the same directory + rename.

    *mode* sets the permissions; by default an existing file keeps its own and
    a new one gets what a plain open() would give.
    """
    # Follow a symlinked file as a plain write would, rather than replacing it.
    target = Path(os.path.realpath(path))
    if mode is None:
        try:
            mode = stat.S_IMODE(target.stat().st_mode)
        except OSError:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name[:40]}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(), mode)
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_text_atomic(path: Path | str, text: str, mode: int | None = None) -> None:
    write_bytes_atomic(path, text.encode("utf-8"), mode)
