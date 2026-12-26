"""On-disk backing for core.checkpoint — survives a process restart.

The edit journal used to live only in memory, so the checkpoint you took before
a risky refactor was gone the moment the agent crashed — precisely when rollback
matters most. This persists it under ``.agent/checkpoints/``:

    journal.jsonl        one line per recorded edit: {seq, path, blob, ts}
    checkpoints.json     the checkpoint markers
    counters.json        last seq and checkpoint number given out, to any agent
    writers/<id>         held by flock while the agent process <id> runs
    blobs/ab/cdef…       pre-image contents, content-addressed by sha256
    overwritten/<time>/  text a rollback replaced that no recorded edit had written

Content addressing matters because the journal holds a *copy of the file before
each edit*: ten edits to one large file would otherwise be ten copies. Identical
pre-images collapse to one blob.

Concurrency: several agents may work in one project and share these files. Every
write takes an exclusive ``flock`` first, matching how core/gpu_lock.py coordinates
across processes, and a trim removes named entries from what is on disk then, so it
does not drop what another agent has appended since. Sequence and checkpoint
numbers come from one counter, and each record names its writer. load() returns
only what is this process's own or was left by a process that is gone, and takes
the latter over: an edit or checkpoint belongs to one running agent at a time,
so a rollback cannot revert the work of another.

The directory is in the built-in write-deny globs: the agent's own file tools
must not be able to edit the record of what it changed.
"""
from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from agent.security import vault

if TYPE_CHECKING:
    from agent.config import Config

logger = logging.getLogger(__name__)

_DIRNAME = "checkpoints"
_JOURNAL = "journal.jsonl"
_CHECKPOINTS = "checkpoints.json"
_LOCK = ".lock"
_BLOBS = "blobs"
_OVERWRITTEN = "overwritten"
_COUNTERS = "counters.json"
_WRITERS = "writers"

# This process as a writer. Not the pid: that is reused, and two containers
# sharing the project can have the same one.
_me = uuid.uuid4().hex
_registered: dict[Path, int] = {}       # store directory -> fd holding our lock


def enabled(config: "Config | None") -> bool:
    """Whether the journal is backed by disk at all.

    Off in incognito/private: the pre-image blobs are copies of the files the
    session touched, which is exactly the trail those modes exist to not leave.
    core/checkpoint.py keeps its in-memory journal either way, so rollback still
    works within the session — it just does not survive a restart."""
    if config is None or not vault.persist_allowed():
        return False
    return bool(getattr(getattr(config, "checkpoints", None), "persist", False))


def root(config: "Config") -> Path:
    agent_dir = Path(config.tools.agent_dir)
    if not agent_dir.is_absolute():
        agent_dir = Path(config.tools.working_dir) / agent_dir
    return agent_dir / _DIRNAME


@contextmanager
def _exclusive(directory: Path):
    """flock the store for a rewrite. Released on close *or* process death."""
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / _LOCK
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _forget_registration() -> None:
    """In a forked child: it is another writer, and must not hold the parent's lock."""
    global _me
    _me = uuid.uuid4().hex
    for fd in _registered.values():
        os.close(fd)
    _registered.clear()


os.register_at_fork(after_in_child=_forget_registration)


def _register(directory: Path) -> str:
    """Our writer id, with its lock held. Call under _exclusive."""
    path = directory / _WRITERS / _me
    if directory not in _registered or not path.exists():
        path.parent.mkdir(exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = _registered.pop(directory, None)
        if old is not None:
            os.close(old)
        _registered[directory] = fd
    return _me


def _running(directory: Path) -> set[str]:
    """Writers whose process is alive, except us. Call under _exclusive."""
    out: set[str] = set()
    base = directory / _WRITERS
    for path in base.iterdir() if base.is_dir() else ():
        if path.name == _me:
            continue
        fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path.unlink()
        except BlockingIOError:
            out.add(path.name)
        finally:
            os.close(fd)
    return out


def _next(directory: Path, name: str, at_least: int = 0, step: int = 1) -> int:
    """Advance the shared counter *name* and return it. Call under _exclusive."""
    counters = vault.read_json(directory / _COUNTERS)
    if not isinstance(counters, dict):      # a store from before the counters
        checkpoints = _load_checkpoints(directory)
        counters = {
            "seq": max([int(r.get("seq") or 0) for r in _records(directory)]
                       + [int(c.get("seq") or 0) for c in checkpoints], default=0),
            "checkpoint": max((int(c["id"][2:]) for c in checkpoints
                               if str(c["id"]).startswith("cp") and str(c["id"])[2:].isdigit()),
                              default=0),
        }
    value = max(int(counters.get(name) or 0) + step, at_least)
    if value != counters.get(name):
        counters[name] = value
        vault.write_json(directory / _COUNTERS, counters)
    return value


def _blob_path(directory: Path, digest: str) -> Path:
    return directory / _BLOBS / digest[:2] / digest[2:]


def write_blob(directory: Path, content: str) -> str:
    """Store *content*, returning its digest. Writing an existing blob is a no-op."""
    digest = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
    path = _blob_path(directory, digest)
    if not vault.exists(path):
        vault.write_text(path, content)
    return digest


def read_blob(directory: Path, digest: str) -> str | None:
    try:
        content = vault.read_text(_blob_path(directory, digest))
    except UnicodeDecodeError:
        content = None
    if content is None:
        logger.warning("checkpoints: pre-image blob %s is missing", digest[:12])
    return content


def _record(directory: Path, entry: dict, before: str | None) -> dict:
    """One journal line. ``blob`` is the pre-image digest and doubles as
    ``before_sha``; ``actor``/``after_sha`` are omitted when unset so old
    readers and old files stay shape-compatible."""
    record = {"seq": entry["seq"], "path": entry["path"], "ts": entry.get("ts") or time.time()}
    record["blob"] = write_blob(directory, before) if before is not None else None
    for key in ("actor", "after_sha", "pinned", "writer"):
        if entry.get(key) is not None:
            record[key] = entry[key]
    return record


def append_entry(config: "Config", entry: dict, before: str | None) -> int:
    """Persist one journal entry and return its seq, which is not entry["seq"]
    when other agents have written since. Never raises — journaling is best-effort."""
    try:
        directory = root(config)
        with _exclusive(directory):       # a prune must not delete the blob in between
            entry = {"writer": _register(directory), **entry,
                     "seq": _next(directory, "seq", at_least=entry["seq"])}
            vault.append_jsonl(directory / _JOURNAL, _record(directory, entry, before))
    except Exception:
        logger.exception("checkpoints: failed to persist journal entry")
    return entry["seq"]


def add_checkpoint(config: "Config", checkpoint: dict) -> dict:
    """Persist a new checkpoint. Returns it with the id and seq it got: the id
    is one no agent has used here. Unchanged when it could not be stored."""
    try:
        directory = root(config)
        with _exclusive(directory):
            new = {**checkpoint, "writer": _register(directory),
                   "id": f"cp{_next(directory, 'checkpoint', at_least=int(checkpoint['id'][2:]))}",
                   "seq": _next(directory, "seq", at_least=checkpoint["seq"], step=0)}
            if checkpoint["label"] == checkpoint["id"]:
                new["label"] = new["id"]
            vault.write_json(directory / _CHECKPOINTS,
                             {"checkpoints": [*_load_checkpoints(directory), new]})
        return new
    except Exception:
        logger.exception("checkpoints: failed to persist checkpoint")
        return checkpoint


def drop_checkpoints(config: "Config", ids: list[str]) -> None:
    try:
        directory = root(config)
        with _exclusive(directory):
            vault.write_json(directory / _CHECKPOINTS, {"checkpoints": [
                c for c in _load_checkpoints(directory) if c["id"] not in ids]})
    except Exception:
        logger.exception("checkpoints: failed to drop checkpoints")


def _take_over(directory: Path) -> None:
    """Make what dead agents left ours. Call under _exclusive."""
    running = _running(directory)

    def adopt(items: list[dict]) -> bool:
        orphans = [i for i in items if i.get("writer") != _me and i.get("writer") not in running]
        for item in orphans:
            item["writer"] = _me
        return bool(orphans)

    records, checkpoints = _records(directory), _load_checkpoints(directory)
    if adopt(records):
        _register(directory)
        vault.rewrite_jsonl(directory / _JOURNAL, records)
    if adopt(checkpoints):
        _register(directory)
        vault.write_json(directory / _CHECKPOINTS, {"checkpoints": checkpoints})


def load(config: "Config") -> tuple[list[dict], list[dict]]:
    """(journal, checkpoints) of this process as plain dicts, including what
    agents that are gone left. Corrupt state is dropped, not fatal.

    Journal entries whose pre-image blob has gone missing are dropped: an entry
    that cannot be restored is worse than absent, because it would make a
    rollback report success while silently skipping a file.
    """
    directory = root(config)
    if not directory.is_dir() or vault.locked():
        return [], []
    with _exclusive(directory):
        _take_over(directory)
        records = _records(directory)
        checkpoints = [c for c in _load_checkpoints(directory) if c.get("writer") == _me]
    journal: list[dict] = []
    for record in records:
        if record.get("writer") != _me or "seq" not in record or "path" not in record:
            continue
        digest = record.get("blob")
        if digest is None:
            before = None
        else:
            before = read_blob(directory, str(digest))
            if before is None:
                continue
        journal.append({
            "seq": int(record["seq"]), "path": str(record["path"]),
            "before": before, "ts": record.get("ts"),
            # Absent on lines written before these fields existed: unknown
            # actor / unknown post-state, which downstream must not read as
            # "me" or "unchanged".
            "actor": record.get("actor"),
            "before_sha": record.get("blob"),
            "after_sha": record.get("after_sha"),
            "pinned": record.get("pinned"),
        })
    journal.sort(key=lambda e: e["seq"])

    return journal, checkpoints


def _load_checkpoints(directory: Path) -> list[dict]:
    raw = vault.read_json(directory / _CHECKPOINTS)
    entries = raw.get("checkpoints", []) if isinstance(raw, dict) else (raw or [])
    return [item for item in entries if isinstance(item, dict) and item.get("id")]


def _key(record: dict) -> tuple:
    """What names one entry. Not seq alone: entries from before the shared counter
    can have the same."""
    return record.get("seq"), record.get("actor"), record.get("path"), record.get("ts")


def _records(directory: Path) -> list[dict]:
    return [r for r in vault.iter_jsonl(directory / _JOURNAL) if isinstance(r, dict)]


def drop_entries(config: "Config", entries: list[dict]) -> None:
    """Remove *entries* from the journal — used after a rollback trims it."""
    try:
        directory = root(config)
        gone = {_key(e) for e in entries}
        with _exclusive(directory):
            vault.rewrite_jsonl(directory / _JOURNAL,
                                [r for r in _records(directory) if _key(r) not in gone])
    except Exception:
        logger.exception("checkpoints: failed to trim journal")


def save_overwritten(config: "Config | None", path: str, raw: bytes, stamp: str) -> str | None:
    """Keep the text a rollback is about to replace. Returns where, None when not kept."""
    if not enabled(config):
        return None
    try:
        name = hashlib.sha256(path.encode("utf-8", "surrogatepass")).hexdigest()[:8]
        target = root(config) / _OVERWRITTEN / stamp / f"{name}-{Path(path).name}"
        text = raw.decode("utf-8", "surrogateescape")
        return str(target) if vault.write_text(target, text, errors="surrogateescape") else None
    except Exception:
        logger.exception("checkpoints: failed to keep the replaced text of %s", path)
        return None


def _prune_overwritten(directory: Path, cutoff: float) -> None:
    base = directory / _OVERWRITTEN
    for d in base.iterdir() if base.is_dir() else ():
        try:
            if d.is_dir() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d)
        except OSError:
            logger.debug("checkpoints: could not remove %s", d, exc_info=True)


def prune(config: "Config") -> dict:
    """Drop entries older than the age cap, then delete unreferenced blobs.

    Returns a summary. Pruning is bounded work over the journal and the blob
    tree, so it is cheap enough to run at session start.
    """
    cfg = getattr(config, "checkpoints", None)
    max_age_days = float(getattr(cfg, "max_age_days", 7) or 0)
    directory = root(config)
    if not directory.is_dir() or vault.locked():
        return {"dropped": 0, "blobs_deleted": 0}

    dropped = deleted = 0
    with _exclusive(directory):
        records = _records(directory)
        if max_age_days > 0:
            cutoff = time.time() - max_age_days * 86400
            _prune_overwritten(directory, cutoff)
            kept = [r for r in records if float(r.get("ts") or 0) >= cutoff]
            dropped = len(records) - len(kept)
            if dropped:
                # A checkpoint whose journal window is gone can no longer roll
                # anything back; drop it rather than leave a marker that lies.
                oldest_seq = min((int(r.get("seq") or 0) for r in kept), default=None)
                checkpoints = [c for c in _load_checkpoints(directory)
                               if oldest_seq is not None and int(c.get("seq", 0)) >= oldest_seq - 1]
                records = kept
                vault.rewrite_jsonl(directory / _JOURNAL, records)
                vault.write_json(directory / _CHECKPOINTS, {"checkpoints": checkpoints})

        referenced = {str(r["blob"]) for r in records if r.get("blob")}
        blobs_dir = directory / _BLOBS
        for shard in list(blobs_dir.iterdir()) if blobs_dir.is_dir() else ():
            if not shard.is_dir():
                continue
            for blob in shard.iterdir():
                name = blob.name
                if name.endswith(vault.ENC_SUFFIX):
                    name = name[: -len(vault.ENC_SUFFIX)]
                if shard.name + name not in referenced:
                    try:
                        blob.unlink()
                        deleted += 1
                    except OSError:
                        pass
            try:
                shard.rmdir()      # only succeeds once the shard is empty
            except OSError:
                pass
    return {"dropped": dropped, "blobs_deleted": deleted}
