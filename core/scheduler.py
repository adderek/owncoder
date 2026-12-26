"""Scheduled jobs — cron-like and delayed execution for the agent.

Jobs are prompts the agent runs unattended: a daily press summary, a periodic
indicator check, a one-shot "in 20m" follow-up, or introspection that should
happen "when nothing else is going on". Each run executes in a *fresh* Agent
with its own session (``sched-<name>``) so scheduled work never pollutes the
user's conversation.

Three trigger paths share one job store:
- the in-process ticker thread (long-running ``agent chat``),
- the ``agent cron run`` CLI (external crontab / systemd-timer),
- the idle-task sweep (kind ``idle`` jobs only).

The store is ``<agent_dir>/schedule/jobs.json`` guarded by ``fcntl.flock`` —
claiming a due job (advancing ``next_run`` under the lock) is what prevents a
ticker and an external cron from double-running the same job.

Schedule spec grammar (parse_spec):
- ``at 2026-07-03T07:00``  or  ``at 2026-07-03 07:00``   one-shot, local time
- ``in 20m`` / ``in 2h`` / ``in 90s`` / ``in 1d``         one-shot delay
- ``every 30m`` / ``every 6h`` / ``every 1d``             recurring interval
- ``0 7 * * *``                                           5-field cron, local time
- ``@hourly`` / ``@daily`` / ``@midnight`` / ``@weekly``  cron shorthands
- ``idle``                                                one-shot at next idle sweep
"""
from __future__ import annotations

import asyncio
import copy
import fcntl
import json
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from agent.config import Config
    from agent.core.agent import Agent

logger = logging.getLogger(__name__)

_CRON_ALIASES = {
    "@hourly": "0 * * * *",
    "@daily": "0 7 * * *",
    "@midnight": "0 0 * * *",
    "@weekly": "0 7 * * 1",
}

_DURATION_RE = re.compile(r"^(\d+)\s*(s|m|h|d)$")
_DUR_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

# How far ahead _cron_next searches before giving up (guards bad specs like
# "0 0 31 2 *" that never match).
_CRON_HORIZON_DAYS = 366 * 4


@dataclass
class Job:
    id: str = ""
    name: str = ""
    prompt: str = ""
    spec: str = ""            # original schedule text, reparsed to advance cron
    kind: str = "at"          # "cron" | "every" | "at" | "idle" | "watch"
    interval: float = 0.0     # seconds, kind == "every"
    next_run: float = 0.0     # epoch seconds; 0 for kind == "idle"/"watch"
    one_shot: bool = False    # disable after first run
    watch_type: str = ""      # kind == "watch": file | url | cmd | pid
    watch_target: str = ""    # path / url / shell command / pid
    watch_state: str = ""     # last observed signal (mtime/hash/edge); "" = no baseline
    # Watch access never exceeds the parent (the agent config polling it):
    # net=True inherits the parent's network access, False drops it. The
    # effective value is re-derived every poll, so it can fall, never rise.
    net: bool = True
    watch_note: str = ""      # why the last poll was blocked/unmet; "" = fine
    enabled: bool = True
    created_at: float = 0.0
    last_run: float = 0.0     # epoch seconds of last claim
    last_status: str = ""     # "" | "ok" | "error: …"
    last_session: str = ""    # session id of the last run
    last_result: str = ""     # first chars of the last reply


def _parse_duration(text: str) -> float | None:
    m = _DURATION_RE.match(text.strip().lower())
    if not m:
        return None
    return int(m.group(1)) * _DUR_SECONDS[m.group(2)]


def _parse_at(text: str) -> float | None:
    """Parse a local datetime; date-only means midnight, time-only means today
    (or tomorrow when the time already passed)."""
    text = text.strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            t = datetime.strptime(text, fmt).time()
        except ValueError:
            continue
        candidate = datetime.now().replace(
            hour=t.hour, minute=t.minute, second=t.second, microsecond=0
        )
        if candidate.timestamp() <= time.time():
            candidate += timedelta(days=1)
        return candidate.timestamp()
    return None


def _parse_cron_field(field_text: str, lo: int, hi: int) -> set[int] | None:
    """One cron field → set of matching ints, or None on syntax error."""
    values: set[int] = set()
    for part in field_text.split(","):
        part = part.strip()
        step = 1
        if "/" in part:
            part, _, step_s = part.partition("/")
            if not step_s.isdigit() or int(step_s) < 1:
                return None
            step = int(step_s)
        if part in ("*", ""):
            lo2, hi2 = lo, hi
        elif "-" in part:
            a, _, b = part.partition("-")
            if not (a.isdigit() and b.isdigit()):
                return None
            lo2, hi2 = int(a), int(b)
        elif part.isdigit():
            lo2 = hi2 = int(part)
        else:
            return None
        if lo2 < lo or hi2 > hi or lo2 > hi2:
            return None
        values.update(range(lo2, hi2 + 1, step))
    return values


def _parse_cron(spec: str) -> list[set[int]] | None:
    """5-field cron → [minutes, hours, days-of-month, months, days-of-week]."""
    fields = spec.split()
    if len(fields) != 5:
        return None
    bounds = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
    parsed = []
    for text, (lo, hi) in zip(fields, bounds):
        vals = _parse_cron_field(text, lo, hi)
        if vals is None:
            return None
        parsed.append(vals)
    # cron allows both 0 and 7 for Sunday
    if 7 in parsed[4]:
        parsed[4].add(0)
    return parsed


def _cron_next(fields: list[set[int]], after: float) -> float:
    """Next epoch time strictly after *after* matching the cron fields (local)."""
    minutes, hours, doms, months, dows = fields
    t = datetime.fromtimestamp(after).replace(second=0, microsecond=0) + timedelta(minutes=1)
    end = t + timedelta(days=_CRON_HORIZON_DAYS)
    while t < end:
        if t.month not in months:
            # jump to the 1st of the next month
            t = (t.replace(day=1) + timedelta(days=32)).replace(
                day=1, hour=0, minute=0
            )
            continue
        # standard cron: day matches if dom OR dow matches (when both restricted)
        dom_restricted = doms != set(range(1, 32))
        dow_restricted = dows != set(range(0, 8))
        cron_dow = (t.weekday() + 1) % 7  # Monday=0 → cron Sunday=0
        if dom_restricted and dow_restricted:
            day_ok = t.day in doms or cron_dow in dows
        else:
            day_ok = t.day in doms and cron_dow in dows
        if not day_ok:
            t = (t + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if t.hour not in hours:
            t = (t + timedelta(hours=1)).replace(minute=0)
            continue
        if t.minute not in minutes:
            t += timedelta(minutes=1)
            continue
        return t.timestamp()
    raise ValueError("cron spec never matches within the search horizon")


def parse_spec(spec: str, now: float | None = None) -> tuple[str, float, float, bool]:
    """Parse a schedule spec → (kind, next_run, interval, one_shot).

    Raises ValueError with a user-readable message on bad specs.
    """
    if now is None:
        now = time.time()
    text = spec.strip()
    low = text.lower()

    if low == "idle":
        return "idle", 0.0, 0.0, True

    if low in _CRON_ALIASES:
        text = _CRON_ALIASES[low]
        low = text

    if low.startswith("in "):
        secs = _parse_duration(text[3:])
        if secs is None:
            raise ValueError(f"bad delay {text[3:]!r} — use e.g. 'in 20m', 'in 2h'")
        return "at", now + secs, 0.0, True

    if low.startswith("at "):
        ts = _parse_at(text[3:])
        if ts is None:
            raise ValueError(
                f"bad time {text[3:]!r} — use 'at 2026-07-03T07:00' or 'at 07:00'"
            )
        return "at", ts, 0.0, True

    if low.startswith("every "):
        secs = _parse_duration(text[6:])
        if secs is None:
            raise ValueError(f"bad interval {text[6:]!r} — use e.g. 'every 30m'")
        return "every", now + secs, float(secs), False

    fields = _parse_cron(text)
    if fields is not None:
        return "cron", _cron_next(fields, now), 0.0, False

    raise ValueError(
        f"cannot parse schedule {spec!r} — use 'in 20m', 'at 07:00', "
        "'every 6h', a 5-field cron ('0 7 * * *'), '@daily', or 'idle'"
    )


# ── Store ────────────────────────────────────────────────────────────────────


def _schedule_dir(config: "Config") -> Path:
    agent_dir = Path(config.tools.agent_dir)
    if not agent_dir.is_absolute():
        agent_dir = Path(config.tools.working_dir) / agent_dir
    d = agent_dir / "schedule"
    d.mkdir(parents=True, exist_ok=True)
    return d


class _locked_jobs:
    """Context manager: flock the store, yield the job list, save on change."""

    def __init__(self, config: "Config"):
        self._dir = _schedule_dir(config)
        self._path = self._dir / "jobs.json"
        self._lock_fh = None
        self.jobs: list[Job] = []
        self.dirty = False

    def __enter__(self) -> "_locked_jobs":
        self._lock_fh = open(self._dir / ".lock", "w")
        fcntl.flock(self._lock_fh, fcntl.LOCK_EX)
        self.jobs = _read_jobs(self._path)
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.dirty and exc_type is None:
                tmp = self._path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(
                    {"jobs": [asdict(j) for j in self.jobs]}, indent=2
                ), encoding="utf-8")
                tmp.replace(self._path)
        finally:
            fcntl.flock(self._lock_fh, fcntl.LOCK_UN)
            self._lock_fh.close()
        return False


def _read_jobs(path: Path) -> list[Job]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("scheduler: unreadable %s — treating as empty", path)
        return []
    jobs = []
    known = {f.name for f in Job.__dataclass_fields__.values()}
    for item in data.get("jobs", []):
        if isinstance(item, dict):
            jobs.append(Job(**{k: v for k, v in item.items() if k in known}))
    return jobs


def _find(jobs: list[Job], id_or_name: str) -> Job | None:
    for j in jobs:
        if j.id == id_or_name or (j.name and j.name == id_or_name):
            return j
    return None


def add_job(config: "Config", spec: str, prompt: str, name: str = "") -> Job:
    """Validate the spec and persist a new job. Raises ValueError on bad input."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("empty prompt — the job needs something to do")
    kind, next_run, interval, one_shot = parse_spec(spec)
    name = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-")[:40]
    job = Job(
        id=secrets.token_hex(3),
        name=name,
        prompt=prompt,
        spec=spec.strip(),
        kind=kind,
        interval=interval,
        next_run=next_run,
        one_shot=one_shot,
        created_at=time.time(),
    )
    with _locked_jobs(config) as store:
        if name and _find(store.jobs, name) is not None:
            raise ValueError(f"a job named {name!r} already exists")
        store.jobs.append(job)
        store.dirty = True
    return job


_WATCH_TYPES = ("file", "url", "cmd", "pid")


def add_watch(config: "Config", watch_type: str, target: str, prompt: str,
              name: str = "", one_shot: bool = False,
              net: bool | None = None) -> Job:
    """Persist an event watch. Raises ValueError on bad input.

    watch_type: file (path mtime change) | url (body hash change) |
                cmd (shell exit becomes 0) | pid (process exits).
    net: None = inherit the parent's network access, False = none, True =
         require it (refused when the parent has none — never more access).
    """
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("empty prompt — the watch needs something to do")
    watch_type = watch_type.strip().lower()
    if watch_type not in _WATCH_TYPES:
        raise ValueError(f"watch type must be one of {', '.join(_WATCH_TYPES)}")
    if not target.strip():
        raise ValueError("empty watch target")
    if net is True and not _parent_net(config):
        raise ValueError("a watch cannot have more access than its parent: "
                         + _parent_net_why(config))
    probe = Job(kind="watch", watch_type=watch_type,
                watch_target=target.strip(), net=net is not False)
    refusal = _watch_refusal(probe, config)
    if refusal:
        raise ValueError(refusal)
    name = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-")[:40]
    job = Job(
        id=secrets.token_hex(3),
        name=name,
        prompt=prompt,
        spec=f"watch {watch_type}:{target.strip()}",
        kind="watch",
        watch_type=watch_type,
        watch_target=target.strip(),
        net=net is not False,
        one_shot=one_shot or watch_type == "pid",  # a dead pid won't come back
        created_at=time.time(),
    )
    with _locked_jobs(config) as store:
        if name and _find(store.jobs, name) is not None:
            raise ValueError(f"a job named {name!r} already exists")
        store.jobs.append(job)
        store.dirty = True
    return job


def _parent_net(config: "Config | None") -> bool:
    """Network access of the parent: the sandboxed shell's policy."""
    from agent.security import airgap
    sec = getattr(config, "security", None) if config is not None else None
    return getattr(sec, "network", "off") == "on" and not airgap.is_enabled(config)


def _parent_net_why(config: "Config | None") -> str:
    from agent.security import airgap
    if airgap.is_enabled(config):
        return "air-gap is on"
    return "security.network is not 'on'"


def _watch_net(job: Job, config: "Config | None") -> bool:
    """Effective network access: the watch's own flag capped by the parent."""
    return job.net and _parent_net(config)


def _watch_refusal(job: Job, config: "Config | None") -> str | None:
    """Why *job* may not poll its target now, or None when allowed.

    A watch acts for the agent while nobody is looking, so it gets the
    parent's access or less: file targets pass the file tools' read gate, cmd
    runs in the shell sandbox (see _watch_signal), url targets are http(s)
    and reach a remote host only with network access. Local urls are allowed
    like the local LLM endpoint is.
    """
    t, target = job.watch_type, job.watch_target
    if t == "file":
        from agent.security import fs, policy
        if not policy.is_configured():
            return "blocked: security policy not configured"
        try:
            fs.check_readable(target)
        except Exception as exc:
            return f"blocked: file tools cannot read target ({exc})"
        return None
    if t == "url":
        from urllib.parse import urlparse
        from agent.security import airgap
        if urlparse(target).scheme not in ("http", "https"):
            return "blocked: url watch target must be http(s)"
        if airgap.is_local_url(target):
            return None
        if not job.net:
            return "blocked: remote url but watch has no network (--no-net)"
        if not _parent_net(config):
            return f"blocked: remote url needs network; {_parent_net_why(config)}"
    return None


def _watch_poll(job: Job, config: "Config | None" = None) -> tuple[str, str]:
    """Poll a watch. Returns (signal, note).

    signal: current observable signal; "" = indeterminate (never fires).
    note:   why the watch is blocked or unmet, for /watch list; "" = fine.
    """
    t, target = job.watch_type, job.watch_target
    refusal = _watch_refusal(job, config)
    if refusal:
        return "", refusal
    try:
        if t == "file":
            import os
            st = os.stat(target)
            return f"{st.st_mtime_ns}:{st.st_size}", ""
        if t == "pid":
            import os
            try:
                os.kill(int(target), 0)
                return "alive", ""
            except (ProcessLookupError, ValueError):
                return "dead", ""
            except PermissionError:
                return "alive", ""  # exists, not ours to signal
        if t == "cmd":
            # Same sandbox as the shell tool: bwrap/firejail + seccomp, scrubbed
            # env, rlimits, cwd confined to the project root.
            from agent.security import runner
            net = _watch_net(job, config)
            res = runner.run(["sh", "-c", target], timeout=30, network=net)
            if res.timed_out:
                return "", "timed out after 30s"
            if res.returncode == 0:
                return "met", ""
            why = "" if net else (
                "; no network (--no-net)" if not job.net
                else f"; no network: {_parent_net_why(config)}")
            return "unmet", f"exit {res.returncode}{why}"
        if t == "url":
            import hashlib
            import urllib.request
            with urllib.request.urlopen(target, timeout=20) as resp:
                body = resp.read()
            return hashlib.sha256(body).hexdigest(), ""
    except Exception as exc:
        logger.debug("watch %s signal failed: %s", job.id, exc)
        return "", f"error: {exc}"[:200]
    return "", ""


def _watch_signal(job: Job, config: "Config | None" = None) -> str:
    """Current observable signal for a watch. Empty string = indeterminate."""
    return _watch_poll(job, config)[0]


def _watch_should_fire(watch_type: str, prev: str, cur: str) -> bool:
    """Decide whether a signal transition triggers the watch.

    file/url: fire on any change once a baseline exists.
    cmd:      fire on the edge into success (unmet/none → met).
    pid:      fire on the edge into death (alive/none → dead).
    """
    if not cur:
        return False
    if watch_type in ("file", "url"):
        return prev != "" and cur != prev
    if watch_type == "cmd":
        return cur == "met" and prev != "met"
    if watch_type == "pid":
        return cur == "dead" and prev != "dead"
    return False


def remove_job(config: "Config", id_or_name: str) -> bool:
    with _locked_jobs(config) as store:
        job = _find(store.jobs, id_or_name)
        if job is None:
            return False
        store.jobs.remove(job)
        store.dirty = True
        return True


def set_enabled(config: "Config", id_or_name: str, enabled: bool) -> bool:
    with _locked_jobs(config) as store:
        job = _find(store.jobs, id_or_name)
        if job is None:
            return False
        job.enabled = enabled
        if enabled and job.kind in ("cron", "every"):
            # recompute so a long-disabled job doesn't fire immediately
            _, job.next_run, _, _ = parse_spec(job.spec)
        store.dirty = True
        return True


def list_jobs(config: "Config") -> list[Job]:
    return _read_jobs(_schedule_dir(config) / "jobs.json")


def has_due_jobs(config: "Config", kinds: tuple[str, ...], now: float | None = None) -> bool:
    """Cheap lock-free peek used by the ticker before spinning up a claim."""
    now = time.time() if now is None else now
    return any(_is_due(j, kinds, now) for j in list_jobs(config))


def _is_due(job: Job, kinds: tuple[str, ...], now: float) -> bool:
    if not job.enabled or job.kind not in kinds:
        return False
    if job.kind == "idle":
        return True
    return 0 < job.next_run <= now


def claim_due(config: "Config", kinds: tuple[str, ...], now: float | None = None) -> list[Job]:
    """Atomically claim due jobs: advance/disable them in the store and return
    copies for execution. Two concurrent claimers cannot get the same job."""
    now = time.time() if now is None else now
    claimed: list[Job] = []
    with _locked_jobs(config) as store:
        for job in store.jobs:
            if not _is_due(job, kinds, now):
                continue
            job.last_run = now
            job.last_status = "running"
            if job.kind == "every":
                job.next_run = now + job.interval
            elif job.kind == "cron":
                try:
                    fields = _parse_cron(_CRON_ALIASES.get(job.spec.lower(), job.spec))
                    job.next_run = _cron_next(fields, now)
                except Exception:
                    job.enabled = False
                    job.last_status = "error: cron spec no longer parses"
                    continue
            else:  # "at" / "idle" — one-shot
                job.enabled = False
            store.dirty = True
            claimed.append(Job(**asdict(job)))
    return claimed


def record_result(config: "Config", job_id: str, status: str,
                  session_id: str = "", result: str = "") -> None:
    with _locked_jobs(config) as store:
        job = _find(store.jobs, job_id)
        if job is None:
            return
        job.last_status = status
        job.last_session = session_id
        job.last_result = result[:400]
        store.dirty = True
    try:
        entry = {
            "ts": time.time(),
            "job": job_id,
            "name": job.name,
            "status": status,
            "session": session_id,
            "result": result[:400],
        }
        with open(_schedule_dir(config) / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        logger.debug("scheduler: runs log append failed", exc_info=True)


def unseen_results(config: "Config", limit: int = 10) -> list[dict]:
    """Run records appended since the last call (delivery cursor in runs.seen).

    Backs result delivery into the interactive session: the agent injects
    these as context on the next turn instead of letting them rot in
    sched-<name> sessions. First call initializes the cursor to 'now' so
    historical runs are not dumped wholesale."""
    path = _schedule_dir(config) / "runs.jsonl"
    cur = _schedule_dir(config) / "runs.seen"
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    if not cur.exists():
        try:
            cur.write_text(str(len(lines)), encoding="utf-8")
        except Exception:
            pass
        return []
    try:
        seen = int(cur.read_text(encoding="utf-8").strip() or 0)
    except Exception:
        seen = 0
    if seen > len(lines):   # runs.jsonl truncated/rotated
        seen = 0
    new = lines[seen:]
    if not new:
        return []
    try:
        cur.write_text(str(len(lines)), encoding="utf-8")
    except Exception:
        pass
    out: list[dict] = []
    for line in new:
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out[-limit:]


def recent_runs(config: "Config", limit: int = 20) -> list[dict]:
    path = _schedule_dir(config) / "runs.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


# ── Execution ────────────────────────────────────────────────────────────────


async def execute_job(config: "Config", job: Job) -> str:
    """Run one job in a fresh Agent with its own session. Returns the reply.

    Never raises for a failed job: it was already claimed (a one-shot is
    disabled by then), so the outcome has to be recorded, and the jobs claimed
    with it still have to run.
    """
    reply, session_id = "", ""
    try:
        reply, status, session_id = await _run_job(config, job)
    except Exception as exc:
        logger.warning("scheduler: job %s (%s) could not run: %s", job.id, job.name, exc,
                       exc_info=True)
        status = f"error: {type(exc).__name__}: {exc}"[:200]
    record_result(config, job.id, status, session_id=session_id, result=reply)
    return reply


async def _run_job(config: "Config", job: Job) -> tuple[str, str, str]:
    """(reply, status, session id) of one run."""
    from agent.core.session_scope import isolated
    with isolated():
        return await _run_job_isolated(config, job)


async def _run_job_isolated(config: "Config", job: Job) -> tuple[str, str, str]:
    from agent.core.agent import Agent
    from agent.data_provider import LocalDataProvider
    from agent.memory.session import new_session, save_session
    from agent.tools import tools_loaded

    from agent.core import background
    bg_id = background.register_external(
        f"sched:{job.name or job.id} ({job.spec})", "scheduler")
    try:
        # Its own copy: tiering and failover write to config.llm, and the user
        # may start a turn in the interactive agent while this one runs.
        config = copy.deepcopy(config)
        # Setting the tools up again would point the interactive agent's tools
        # at this copy and at a provider without an index.
        agent = Agent(config, data_provider=LocalDataProvider(config=config),
                      share_tools=tools_loaded())
        session = new_session(
            short_name=f"sched-{job.name or job.id}",
            description=f"scheduled run of {job.spec!r}",
            tags=["scheduled"],
        )
        agent.session = session
        session_id = session.id
        try:
            reply = await agent.chat(job.prompt, source="scheduler")
            status = "ok"
        except Exception as exc:
            logger.warning("scheduler: job %s (%s) failed: %s", job.id, job.name, exc)
            reply = ""
            status = f"error: {exc}"[:200]
        try:
            # Give post-turn background work (QA summary etc.) a moment, then save.
            await agent.wait_background(timeout=30)
            save_session(session, agent.messages)
        except Exception:
            logger.debug("scheduler: session save failed", exc_info=True)
    finally:
        background.unregister(bg_id)
    return reply, status, session_id


async def run_due_jobs_async(config: "Config",
                             kinds: tuple[str, ...] = ("cron", "every", "at"),
                             on_progress: Callable[[str], None] | None = None) -> int:
    """Claim and execute all due jobs sequentially. Returns count executed."""
    jobs = claim_due(config, kinds)
    for job in jobs:
        label = job.name or job.id
        if on_progress:
            on_progress(f"scheduler: running job '{label}' ({job.spec})")
        await execute_job(config, job)
        if on_progress:
            on_progress(f"scheduler: job '{label}' done")
    return len(jobs)


def run_due_jobs(config: "Config",
                 kinds: tuple[str, ...] = ("cron", "every", "at"),
                 on_progress: Callable[[str], None] | None = None) -> int:
    """Sync wrapper — safe to call from a plain thread (owns its event loop)."""
    return asyncio.run(run_due_jobs_async(config, kinds, on_progress))


def has_watches(config: "Config") -> bool:
    return any(j.kind == "watch" and j.enabled for j in list_jobs(config))


def claim_fired_watches(config: "Config") -> list[Job]:
    """Poll every enabled watch, persist new signals, and claim those whose
    signal transition should fire. Returns copies to execute."""
    fired: list[Job] = []
    with _locked_jobs(config) as store:
        for job in store.jobs:
            if job.kind != "watch" or not job.enabled:
                continue
            cur, note = _watch_poll(job, config)
            if note != job.watch_note:
                if note.startswith("blocked"):
                    logger.warning("watch %s (%s): %s", job.id,
                                   job.name or job.spec, note)
                job.watch_note = note
                store.dirty = True
            if cur == "":
                continue  # indeterminate (target missing / net error) — retry next tick
            prev = job.watch_state
            if _watch_should_fire(job.watch_type, prev, cur):
                job.last_run = time.time()
                job.last_status = "running"
                job.watch_state = cur
                if job.one_shot:
                    job.enabled = False
                store.dirty = True
                fired.append(Job(**asdict(job)))
            elif cur != prev:
                job.watch_state = cur   # advance baseline without firing
                store.dirty = True
    return fired


async def run_watches_async(config: "Config",
                            on_progress: Callable[[str], None] | None = None) -> int:
    """Poll watches; execute the prompt of each that fired. Returns count fired."""
    fired = claim_fired_watches(config)
    for job in fired:
        label = job.name or job.id
        if on_progress:
            on_progress(f"watch: '{label}' fired ({job.spec})")
        await execute_job(config, job)
        if on_progress:
            on_progress(f"watch: '{label}' done")
    return len(fired)


def run_watches(config: "Config",
                on_progress: Callable[[str], None] | None = None) -> int:
    """Sync wrapper — owns its event loop; safe from a plain thread."""
    return asyncio.run(run_watches_async(config, on_progress))


# ── In-process ticker ────────────────────────────────────────────────────────


def _warn_blocked_watches(config: "Config") -> None:
    """Once per process: name every enabled watch the current access rules
    block, so a watch never stops firing without a trace."""
    try:
        for j in list_jobs(config):
            if j.kind != "watch" or not j.enabled:
                continue
            why = _watch_refusal(j, config)
            if why:
                logger.warning("watch %s (%s) will not fire: %s",
                               j.id, j.name or j.spec, why)
    except Exception:
        logger.debug("watch access check failed", exc_info=True)


def start_ticker(config: "Config", agent: "Agent | None" = None) -> threading.Event:
    """Start the scheduler ticker in a daemon thread; returns its stop event.

    The ticker defers to the interactive agent: it skips a beat while a turn is
    running (``agent._turn_busy``) or too soon after one (``min_quiet_seconds``),
    so scheduled work never competes with the user for the local model.
    """
    stop = threading.Event()
    tick = max(5.0, float(getattr(config.scheduler, "tick_seconds", 60)))
    quiet = float(getattr(config.scheduler, "min_quiet_seconds", 30))

    def _busy() -> bool:
        """True while the interactive agent should not be competed with."""
        if agent is None:
            return False
        if getattr(agent, "_turn_busy", False):
            return True
        last = getattr(agent, "_last_turn_time", 0.0)
        return bool(last and (time.monotonic() - last) < quiet)

    def _loop() -> None:
        while not stop.wait(tick):
            try:
                if not has_due_jobs(config, ("cron", "every", "at")):
                    continue
                if _busy():
                    continue
                run_due_jobs(config)
            except Exception:
                logger.warning("scheduler: ticker sweep failed", exc_info=True)

    threading.Thread(target=_loop, daemon=True, name="scheduler-ticker").start()

    # Watches poll on a faster cadence than timed jobs. Detection is deferred
    # while the agent is busy (same as timed jobs), so a transition is caught on
    # the next free tick rather than racing the user for the local model.
    if getattr(config.scheduler, "watch_enabled", True):
        _warn_blocked_watches(config)
        wtick = max(5.0, float(getattr(config.scheduler, "watch_tick_seconds", 15)))

        def _watch_loop() -> None:
            while not stop.wait(wtick):
                try:
                    if not has_watches(config) or _busy():
                        continue
                    run_watches(config)
                except Exception:
                    logger.warning("scheduler: watch sweep failed", exc_info=True)

        threading.Thread(target=_watch_loop, daemon=True,
                         name="scheduler-watcher").start()
    return stop


# ── Idle-sweep hook (kind == "idle" jobs) ────────────────────────────────────


async def _action_scheduled_idle(agent: "Agent") -> bool:
    config = getattr(agent, "config", None)
    if config is None or not getattr(config.scheduler, "enabled", True):
        return False
    if not has_due_jobs(config, ("idle",)):
        return False
    return await run_due_jobs_async(config, kinds=("idle",)) > 0


def register_idle_hook() -> None:
    from agent.core.idle_tasks import register_idle_action
    register_idle_action("scheduled-idle", _action_scheduled_idle)


# ── Shared slash-command handler ─────────────────────────────────────────────


def _fmt_ts(ts: float) -> str:
    if not ts:
        return "—"
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


def run_schedule_command(config: "Config", arg: str) -> str:
    """Text handler for /schedule in the UIs. See schedule_command."""
    return schedule_command(config, arg)[1]


def schedule_command(config: "Config", arg: str) -> tuple[bool, str]:
    """(done, text) of a /schedule subcommand; the cron CLI turns the first
    into its exit code.

    Subcommands: (list) | add <spec> :: <prompt> [:: <name>] | rm <id|name> |
    on/off <id|name> | runs | run
    """
    parts = arg.strip().split(None, 1)
    sub = parts[0].lower() if parts else "list"
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in ("", "list", "ls"):
        jobs = [j for j in list_jobs(config) if j.kind != "watch"]
        if not jobs:
            return True, ("No scheduled jobs.\n"
                    "Add one: /schedule add <spec> :: <prompt> [:: <name>]\n"
                    "Specs: 'in 20m', 'at 07:00', 'every 6h', '0 7 * * *', '@daily', 'idle'")
        lines = [f"Scheduled jobs ({len(jobs)}):"]
        for j in jobs:
            state = "on " if j.enabled else "OFF"
            when = "next idle" if j.kind == "idle" else _fmt_ts(j.next_run)
            lines.append(
                f"  {j.id} {state} {j.name or '-':<16} {j.spec:<16} next: {when}"
                + (f"  last: {j.last_status} {_fmt_ts(j.last_run)}" if j.last_run else "")
            )
            lines.append(f"      {j.prompt[:100]}")
        return True, "\n".join(lines)

    if sub == "add":
        pieces = [p.strip() for p in rest.split("::")]
        if len(pieces) < 2 or not pieces[0] or not pieces[1]:
            return False, ("Usage: /schedule add <spec> :: <prompt> [:: <name>]\n"
                    "e.g.   /schedule add @daily :: gather a press summary :: press")
        name = pieces[2] if len(pieces) > 2 else ""
        try:
            job = add_job(config, pieces[0], pieces[1], name=name)
        except ValueError as exc:
            return False, f"Cannot add job: {exc}"
        when = "next idle sweep" if job.kind == "idle" else _fmt_ts(job.next_run)
        return True, f"Scheduled job {job.id} ({job.name or job.spec}) — next run: {when}"

    if sub in ("rm", "delete", "del", "cancel"):
        if not rest:
            return False, "Usage: /schedule rm <id|name>"
        if not remove_job(config, rest):
            return False, f"No job '{rest}'."
        return True, f"Removed job {rest}."

    if sub in ("on", "enable", "off", "disable"):
        on = sub in ("on", "enable")
        if not rest:
            return False, f"Usage: /schedule {'on' if on else 'off'} <id|name>"
        if not set_enabled(config, rest, on):
            return False, f"No job '{rest}'."
        return True, f"Job {rest} {'enabled' if on else 'disabled'}."

    if sub == "runs":
        runs = recent_runs(config)
        if not runs:
            return True, "No scheduled runs yet."
        lines = ["Recent scheduled runs:"]
        for r in runs:
            lines.append(
                f"  {_fmt_ts(r.get('ts', 0))} {r.get('name') or r.get('job')}: "
                f"{r.get('status')}  session={r.get('session', '')[:24]}"
            )
            if r.get("result"):
                lines.append(f"      {r['result'][:120]}")
        return True, "\n".join(lines)

    if sub == "run":
        kinds = ("cron", "every", "at", "idle")
        if not has_due_jobs(config, kinds):
            return True, "No jobs due."

        def _bg() -> None:
            try:
                run_due_jobs(config, kinds)
            except Exception:
                logger.warning("scheduler: /schedule run failed", exc_info=True)

        threading.Thread(target=_bg, daemon=True, name="schedule-run").start()
        return True, "Running due job(s) in the background — check /schedule runs."

    return False, ("Unknown subcommand. Use: list | add <spec> :: <prompt> [:: <name>] | "
            "rm <id|name> | on/off <id|name> | runs | run")


_WATCH_USAGE = (
    "Usage: /watch add [--no-net|--net] <type> <target> :: <prompt> [:: <name>]\n"
    "  types: file <path> | url <url> | cmd <shell> | pid <pid>\n"
    "  file/url fire on change; cmd fires when it starts exiting 0;\n"
    "  pid fires when the process dies (one-shot).\n"
    "  Access = this agent's or less: file targets must be readable by the\n"
    "  file tools, cmd runs in the shell sandbox. Network is inherited from\n"
    "  security.network; --no-net drops it, --net fails if the parent lacks it.\n"
    "  e.g. /watch add file ./build.log :: summarize the new build errors\n"
    "       /watch add cmd 'test -f /tmp/done' :: the job finished, verify output :: done\n"
    "Also: /watch [list] | rm <id|name> | on/off <id|name>"
)


def run_watch_command(config: "Config", arg: str) -> str:
    """Text handler for /watch, shared by all UIs. Watches live in the same job
    store as scheduled jobs (kind == 'watch')."""
    parts = arg.strip().split(None, 1)
    sub = parts[0].lower() if parts else "list"
    rest = parts[1].strip() if len(parts) > 1 else ""

    if sub in ("", "list", "ls"):
        watches = [j for j in list_jobs(config) if j.kind == "watch"]
        if not watches:
            return "No watches.\n" + _WATCH_USAGE
        lines = [f"Watches ({len(watches)}):"]
        for j in watches:
            state = "on " if j.enabled else "OFF"
            base = j.watch_state or "(no baseline yet)"
            net = ("" if j.watch_type not in ("url", "cmd")
                   else "net:off" if not j.net
                   else f"net:inherit({'on' if _parent_net(config) else 'off'})")
            lines.append(
                f"  {j.id} {state} {j.name or '-':<14} {j.watch_type}:{j.watch_target}"
                + (f"  {net}" if net else "")
                + (f"  last: {j.last_status} {_fmt_ts(j.last_run)}" if j.last_run else ""))
            lines.append(f"      → {j.prompt[:90]}   [{base[:24]}]")
            if j.watch_note:
                lines.append(f"      ! {j.watch_note[:160]}")
        return "\n".join(lines)

    if sub == "add":
        net: bool | None = None
        while rest.startswith("--"):
            flag, _, rest = rest.partition(" ")
            rest = rest.strip()
            if flag == "--net":
                net = True
            elif flag == "--no-net":
                net = False
            else:
                return f"Unknown flag {flag}\n{_WATCH_USAGE}"
        wparts = rest.split(None, 1)
        if len(wparts) < 2:
            return _WATCH_USAGE
        wtype = wparts[0].lower()
        tail = wparts[1]
        pieces = [p.strip() for p in tail.split("::")]
        if len(pieces) < 2 or not pieces[0] or not pieces[1]:
            return _WATCH_USAGE
        target, prompt = pieces[0], pieces[1]
        name = pieces[2] if len(pieces) > 2 else ""
        try:
            job = add_watch(config, wtype, target, prompt, name=name, net=net)
        except ValueError as exc:
            return f"Cannot add watch: {exc}\n{_WATCH_USAGE}"
        return (f"Watching {job.watch_type}:{job.watch_target} "
                f"(id {job.id}{', ' + job.name if job.name else ''}). "
                f"Fires the prompt in a fresh session; result is delivered on your next turn.")

    if sub in ("rm", "delete", "del", "cancel"):
        if not rest:
            return "Usage: /watch rm <id|name>"
        return f"Removed watch {rest}." if remove_job(config, rest) else f"No watch '{rest}'."

    if sub in ("on", "enable"):
        return (f"Watch {rest} enabled." if rest and set_enabled(config, rest, True)
                else f"No watch '{rest}'." if rest else "Usage: /watch on <id|name>")

    if sub in ("off", "disable"):
        return (f"Watch {rest} disabled." if rest and set_enabled(config, rest, False)
                else f"No watch '{rest}'." if rest else "Usage: /watch off <id|name>")

    return "Unknown subcommand.\n" + _WATCH_USAGE
