"""Append-only audit log for every sandboxed tool call."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from . import policy, vault


_MAX_BYTES = 64 * 1024 * 1024


def _audit_path() -> Path:
    return policy.get().agent_dir / "audit.jsonl"


def _rotate_if_large(path: Path) -> None:
    try:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        vault.rotate_if_large(path, path.with_suffix(f".{stamp}.jsonl"), _MAX_BYTES)
    except OSError:
        pass


def _sha256(b: bytes | str | None) -> str | None:
    if b is None:
        return None
    if isinstance(b, str):
        b = b.encode("utf-8", errors="replace")
    return hashlib.sha256(b).hexdigest()


def record(event: str, **fields: Any) -> None:
    """Append one JSON line to the audit log. Best-effort; never raises.

    Off the record (incognito, private) nothing is written: a record names the
    commands and paths of the conversation. Vault mode seals the log."""
    if not policy.is_configured():
        return
    try:
        path = _audit_path()
        _rotate_if_large(path)
        rec = {"ts": time.time(), "event": event, "pid": os.getpid(), **fields}
        # Never store raw stdout/stderr (can contain secrets from files the
        # agent read). Accept bytes-or-str under stdout_blob / stderr_blob
        # keys and hash them.
        for k in ("stdout_blob", "stderr_blob"):
            if k in rec:
                rec[k.replace("_blob", "_sha256")] = _sha256(rec.pop(k))
        vault.append_line(path, json.dumps(rec, default=str))
    except Exception as e:
        # Audit failures must not break the agent.
        import logging
        logging.getLogger(__name__).warning("audit.record failed: %s", e, exc_info=True)
