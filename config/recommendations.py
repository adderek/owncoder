"""Which model is recommended for which kind of task, read from a data file.

``[recommendations].file`` names a JSON file (schema 1) that is maintained
outside this repository; no model name, kind or advice is known to the code.
Pure: no config access, no network. ``spawn_agents`` offers kinds of work from
it (tools/parallel/kinds.py), ``/models recommend`` shows it to the user.
"""
from __future__ import annotations

import json
import logging
import os
import re
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.config.models import ModelEntry

logger = logging.getLogger(__name__)

SCHEMA = 1
MAX_BYTES = 256 * 1024
MAX_KINDS = 12
_MAX_TIMEOUT_S = 86_400
_KIND_RE = re.compile(r"[a-z0-9-]{1,40}")

# path -> ((mtime_ns, size) or None when it cannot be read, document, problem)
_cache: dict[str, tuple[tuple | None, dict | None, str]] = {}


@dataclass(frozen=True)
class Recommendation:
    """The first pick for one kind of task."""
    kind: str
    model: str
    entry: str | None       # None: the model has no matching [models] entry
    settings: dict
    timeout_s: int          # 0 = the file sets none


def load(path: str) -> dict | None:
    """The document at *path*, or None when it cannot be used."""
    return read(path)[0]


def read(path: str) -> tuple[dict | None, str]:
    """(document, "") or (None, why). Read again only when the file changed; a
    file that cannot be used is logged once per version."""
    if not path:
        return None, ""
    full = os.path.expanduser(path)
    sig = None
    try:
        if not os.path.isabs(full):     # else a repository could supply it
            raise ValueError("the path must be absolute")
        st = os.stat(full)
        sig = (st.st_mtime_ns, st.st_size)
        hit = _cache.get(full)
        if hit is not None and hit[0] == sig:
            return hit[1], hit[2]
        doc, problem = _parse(full, st), ""
    except (OSError, ValueError, RecursionError) as exc:
        doc, problem = None, str(exc) or type(exc).__name__
    hit = _cache.get(full)
    if problem and (hit is None or (hit[0], hit[2]) != (sig, problem)):
        logger.warning("recommendations: %s not used: %s", full, problem)
    _cache[full] = (sig, doc, problem)
    return doc, problem


def _parse(full: str, st: os.stat_result) -> dict:
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not a regular file")
    with open(full, "rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"larger than {MAX_BYTES // 1024} KB")
    doc = json.loads(raw.decode("utf-8"))
    _check(doc)
    kinds = [k for k in doc["tasks"] if _KIND_RE.fullmatch(k)][:MAX_KINDS]
    return {**doc, "tasks": {k: doc["tasks"][k] for k in kinds}}


def _check(doc) -> None:
    """Raise ValueError unless the parts that are used have the right shape."""
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(what)

    need(isinstance(doc, dict), "the top level must be an object")
    need(type(doc.get("schema")) is int and doc["schema"] == SCHEMA,
         f"schema {doc.get('schema')!r} is not supported (expected {SCHEMA})")
    need(isinstance(doc.get("default"), str), "default must name a model")
    need(isinstance(doc.get("models"), dict), "models must be an object")
    need(isinstance(doc.get("tasks"), dict), "tasks must be an object")
    for mid, m in doc["models"].items():
        need(isinstance(m, dict), f"models.{mid} must be an object")
        need(isinstance(m.get("owncoder_entry"), (str, type(None))),
             f"models.{mid}.owncoder_entry must be a name or null")
    for kind, t in doc["tasks"].items():
        need(isinstance(t, dict), f"tasks.{kind} must be an object")
        need(isinstance(t.get("pick"), list) and bool(t["pick"]),
             f"tasks.{kind}.pick must be a list with at least one model")
        for item in [*t["pick"], *_avoid(t)]:
            need(isinstance(item, dict) and isinstance(item.get("model"), str),
                 f"tasks.{kind}: every item needs a model")
            need(isinstance(item.get("settings", {}), dict),
                 f"tasks.{kind}: settings must be an object")


def _avoid(task: dict) -> list:
    items = task.get("avoid") or []
    if not isinstance(items, list):
        raise ValueError("avoid must be a list")
    return items


def entry_for(doc: dict, model: str, entries: "dict[str, ModelEntry]") -> str | None:
    """Name of the [models] entry *model* is mapped to in the file, if that entry
    really serves it. Never by model id alone: another provider may have the same id."""
    name = doc["models"].get(model, {}).get("owncoder_entry")
    entry = entries.get(name) if name else None
    return name if entry is not None and entry.model == model else None


def npu_percent(doc: dict, model: str) -> float | None:
    """Share of the device memory *model* takes; None when the file does not say."""
    v = doc["models"].get(model, {}).get("npu_percent")
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def resolve(doc: dict, kind: str, entries: "dict[str, ModelEntry]") -> Recommendation | None:
    """The first pick for *kind*; None when the file does not know the kind."""
    task = doc["tasks"].get(kind)
    if task is None:
        return None
    pick = task["pick"][0]
    t = doc["models"].get(pick["model"], {}).get("worker_timeout_s")
    return Recommendation(
        kind=kind, model=pick["model"], entry=entry_for(doc, pick["model"], entries),
        settings=pick.get("settings", {}),
        timeout_s=t if type(t) is int and 0 < t <= _MAX_TIMEOUT_S else 0)


def not_offered(doc: dict, kind: str, entries: "dict[str, ModelEntry]") -> str:
    """Why *kind* is not offered to the LLM; "" when it is."""
    rec = resolve(doc, kind, entries)
    if rec is None:
        return "unknown kind"
    task = doc["tasks"][kind]
    if rec.model == doc["default"]:
        # The file may cover one device only: its default must not pull work from others.
        return "the recommended model is the default one"
    if task["pick"][0].get("confidence") == "untested":
        return "the recommendation is untested"
    if task.get("input") not in (None, "text"):
        return "workers get text only"
    if rec.entry is None:
        return "the recommended model is not configured"
    return ""


def offered_kinds(doc: dict, entries: "dict[str, ModelEntry]") -> list[str]:
    return [k for k in doc["tasks"] if not not_offered(doc, k, entries)]
