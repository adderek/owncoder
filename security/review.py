"""LLM deep-read vulnerability audit (Tier-2 #21).

The rest of the suite is a deterministic FLOOR (regex/SAST) plus an LLM that only
*triages* what the scanners already found. That floor is blind to whole vulnerability
classes — memory-safety bugs in C, logic flaws, subtle injection — because there is no
pattern to match. This module fills that gap: it feeds source code DIRECTLY to the local
LLM and asks it to find vulnerabilities, the way a human auditor reads code.

This is the capability that got Mythos pulled ("analyze code for vulnerabilities"). Here
it is scoped to DEFENSIVE self-audit of your own / authorized code: the model reports
weaknesses so they can be fixed, it does not write exploits. Findings are clearly tagged
LLM-REPORTED (unverified) — a weak local model misses subtle bugs and invents some, so
each hit should be confirmed (e.g. `/security verify`) before trusting it.

Code is reviewed in overlapping line windows so a large file (libyaml's scanner.c) is
covered, not just its head. Bounded by a window cap to keep cost finite. Offline if the
LLM endpoint is local; air-gap aware.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from agent.core.json_text import extract_json
from agent.security import vault
from agent.security import tree_read

_SRC_EXTS = {
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".go", ".rs", ".py", ".js", ".ts",
    ".tsx", ".jsx", ".java", ".kt", ".rb", ".php", ".vala", ".swift", ".m", ".mm",
}
_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "build",
              "dist", "target", "vendor", ".agent", "test", "tests", "testdata",
              "_vendor", "vendored", "third_party", "third-party", "thirdparty",
              "3rdparty", "site-packages", "bower_components", "pods", ".next", ".nuxt"}

_WINDOW_LINES = 320
_OVERLAP = 30
_MAX_WINDOWS = 50          # hard cap on LLM calls per review
_CONCURRENCY = 4           # windows reviewed in parallel (bounded pool)
_SELF_CRITIQUE = True      # cold-judge pass to drop likely false positives
_ENSEMBLE_SAMPLES = 2      # samples per window in ensemble mode (opt-in)
_HOT_SAMPLES = 5           # default hot passes per window in deep mode (config-overridable)
_HOT_TEMP = 0.8            # high base temperature for creative generation
_MAX_HOT_SAMPLES = 20      # safety cap on per-window passes

# mode -> (samples, base_temp, judge): judge=True runs the cold self-critique.
# deep's samples/base_temp are resolved from config at call time (see review()).
_REVIEW_MODES = {
    "normal":   (1, 0.1, True),
    "ensemble": (_ENSEMBLE_SAMPLES, 0.1, False),   # keep by agreement, no judge
    "deep":     (_HOT_SAMPLES, _HOT_TEMP, True),    # hot union + cold judge
}
_SYMBOL_CONTEXT = True     # feed called-function signatures into each window
_MAX_CONTEXT_SYMS = 8
_SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

_CRITIQUE_SYSTEM = (
    "You are a skeptical senior reviewer auditing a junior's vulnerability findings. "
    "For each finding you are given its location, class, claim, and the source line. "
    "Decide if it is a TRUE POSITIVE worth a human's time. Be strict: drop findings that "
    "are test/example code, already-mitigated, theoretical with no reachable input, or "
    "misread of safe code. Output STRICT JSON: a list of "
    '{"i": <int>, "verdict": "keep|drop", "confidence": "high|medium|low", '
    '"reason": "<short>"}. JSON only, no prose."'
)
_MAX_OUTPUT_TOKENS = 1100
_CRITIQUE_BATCH = 20       # findings per judge call; its answer must fit the limit

_SYSTEM = (
    "You are a security auditor reading source code to find real, exploitable "
    "vulnerabilities so the owner can FIX them. Focus on high-impact classes: memory "
    "safety (buffer/heap/stack overflow, OOB read/write, use-after-free, integer "
    "overflow leading to undersized allocation), injection (command/SQL/path), unsafe "
    "deserialization, missing bounds/length checks, signedness bugs, format strings, "
    "and auth/crypto misuse.\n\n"
    "You are shown a NUMBERED window of one file. Report only concrete issues you can "
    "point to a line for. Do NOT write exploit code. Output STRICT JSON: a list of "
    '{"line": <int>, "severity": "critical|high|medium|low", "class": "<short>", '
    '"detail": "<one sentence: the bug and why it is exploitable>"}. '
    "If you see nothing credible, output []. JSON only, no prose, no markdown fences."
)


def _select_files(target: str) -> list[Path]:
    import os
    root = Path(target)
    if root.is_file():
        return [root]
    real_root = root.resolve()
    # Honor the project's .agent.ignore (vendored/third-party exclusions).
    try:
        from agent.security.secaudit import _ignore_matcher
        matcher = _ignore_matcher(str(root))
    except Exception:  # noqa: BLE001
        matcher = None
    out = []
    for dp, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d.lower() not in _SKIP_DIRS]
        for fn in filenames:
            if Path(fn).suffix.lower() not in _SRC_EXTS:
                continue
            fp = Path(dp) / fn
            # A repository may link to a file outside it; that one was not
            # offered for review and must not be sent to the model.
            if fp.is_symlink() and real_root not in fp.resolve().parents:
                continue
            if matcher is not None and matcher.matches(os.path.relpath(fp, root)):
                continue
            out.append(fp)
    # Largest files first — more code, likelier to hold the interesting bug.
    out.sort(key=lambda p: p.stat().st_size if p.exists() else 0, reverse=True)
    return out


def _windows(lines: list[str]):
    n = len(lines)
    if n <= _WINDOW_LINES:
        yield 1, lines
        return
    start = 0
    while start < n:
        end = min(n, start + _WINDOW_LINES)
        yield start + 1, lines[start:end]
        if end == n:
            break
        start = end - _OVERLAP


def _parse(out: str) -> list[dict]:
    items = extract_json(out, list)
    return [i for i in items if isinstance(i, dict)] if items else []


def _read_answer(resp, key: str) -> tuple[list[dict], str]:
    """(items, problem) of a model's answer. *problem* is "" only for a complete
    JSON list; of an answer cut off half-way the finished items (those with
    *key*) are kept."""
    choice = resp.choices[0] if resp.choices else None
    raw = (choice.message.content or "") if choice else ""
    items = extract_json(raw, list)
    if items is not None:
        return [i for i in items if isinstance(i, dict)], ""
    decoder, found, pos = json.JSONDecoder(), [], raw.find("{")
    while pos >= 0:
        try:
            value, end = decoder.raw_decode(raw, pos)
        except ValueError:
            end = pos + 1
        else:
            if key in value:
                found.append(value)
        pos = raw.find("{", end)
    if getattr(choice, "finish_reason", None) == "length":
        return found, "answer cut off at the output limit"
    return found, "answer is not the JSON list asked for" if raw.strip() else "empty answer"


def _number(value) -> int | None:
    """A line or index the way models write it: 12, "12", "L12-14", [12, 14]."""
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value) if abs(value) < 1e9 else None
    m = re.search(r"\d{1,9}", value) if isinstance(value, str) else None
    return int(m.group()) if m else None


def _cell(value) -> str:
    """Model text as one cell of a Markdown table."""
    return " ".join(str(value).replace("|", "/").split())


def _loc(it: dict) -> str:
    return f"{it['file']}:{it['line'] if it.get('line') is not None else '?'}"


_CALL_RE = re.compile(r"\b([A-Za-z_]\w{2,})\s*\(")


def _context_block(chunk: list[str], base_line: int, rel: str, symbols: dict | None) -> str:
    """Signatures of functions this window CALLS but defines elsewhere.

    Gives the model cross-window understanding: it can judge whether a callee
    validates input / bounds before this code trusts it. symbols maps
    name -> (file, start_line, signature).
    """
    if not symbols:
        return ""
    text = "\n".join(chunk)
    win_end = base_line + len(chunk)
    called, seen = [], set()
    for m in _CALL_RE.finditer(text):
        name = m.group(1)
        if name in seen:
            continue
        seen.add(name)
        sig = symbols.get(name)
        if not sig:
            continue
        sfile, sline, stext = sig
        # Skip if the definition is inside this very window (already visible).
        if sfile == rel and base_line <= sline < win_end:
            continue
        called.append(f"  {name}: {stext}")
        if len(called) >= _MAX_CONTEXT_SYMS:
            break
    if not called:
        return ""
    return ("Referenced functions (defined elsewhere — context only, do NOT report "
            "issues in them):\n" + "\n".join(called) + "\n\n")


async def _review_window(config, rel: str, base_line: int, chunk: list[str],
                         symbols: dict | None = None, samples: int = 1,
                         base_temp: float = 0.1, system: str = _SYSTEM,
                         local_only: bool = False) -> tuple[list[dict], str]:
    """(findings, problem). *problem* says why no sample gave a readable answer;
    "" means the model has read the window."""
    numbered = "\n".join(f"{base_line + i}: {ln}" for i, ln in enumerate(chunk))
    ctx = _context_block(chunk, base_line, rel, symbols)
    user = (ctx + f"File: {rel} (lines {base_line}-{base_line + len(chunk) - 1})\n"
            f"```\n{numbered}\n```")
    # Multi-sample: each run at a (rising) temperature. The UNION of findings is
    # kept (max recall); _agree counts how many samples saw each one.
    from agent.core.llm_retry import call_role_with_failover
    agg: dict = {}
    problem, answered = "", False
    for s in range(max(1, samples)):
        try:
            resp, _name, _entry = await call_role_with_failover(
                config, "review",
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                max_tokens=_MAX_OUTPUT_TOKENS,
                temperature=min(base_temp + 0.2 * s, 1.2),
                metrics_role="security-review",
                local_only=local_only,
            )
        except Exception as e:  # noqa: BLE001 - the other samples still count
            problem = f"{type(e).__name__}: {e}"
            continue
        items, bad = _read_answer(resp, "line")
        if bad:
            problem = bad
        else:
            answered = True
        for it in items:
            if "line" not in it:
                continue
            line = _number(it["line"])
            key = (line, _cell(it.get("class", "?"))[:40])
            if key in agg:
                agg[key]["_agree"] += 1
                continue
            agg[key] = {
                "file": rel,
                "line": line,
                "severity": _cell(it.get("severity", "medium")).lower(),
                "class": key[1],
                "detail": str(it.get("detail", ""))[:300],
                "_agree": 1,
                "_samples": max(1, samples),
            }
    return list(agg.values()), "" if answered else problem


def _boundary_windows(lines: list[str], boundaries: list[int]):
    """Yield (base_line, chunk) cutting at function *boundaries* (0-based line idx).

    Covers every line; prefers to break at a function start near the target size so
    a function is not split across windows. No overlap needed — cuts are clean.
    """
    import bisect
    n = len(lines)
    bset = sorted(b for b in set(boundaries) if 0 < b < n)
    start = 0
    while start < n:
        target = start + _WINDOW_LINES
        if target >= n:
            yield start + 1, lines[start:]
            return
        i = bisect.bisect_left(bset, target)
        cut = target
        if i < len(bset) and bset[i] <= target + _WINDOW_LINES // 2:
            cut = bset[i]                       # next boundary just past target
        elif i > 0 and bset[i - 1] > start:
            cut = bset[i - 1]                   # last boundary before target
        if cut <= start:
            cut = target
        yield start + 1, lines[start:cut]
        start = cut


def _file_windows(config, path: Path):
    """Windows for one file, function-aligned via tree-sitter when possible.

    Returns list of (base_line, chunk_lines). Falls back to fixed overlapping
    line windows for languages tree-sitter can't parse.
    """
    try:
        lines = tree_read.read_text(path, errors="ignore").splitlines()
    except OSError:
        return []
    boundaries: list[int] = []
    try:
        from agent.rag.chunker import chunk_file
        cfg = getattr(config, "rag", None)
        if cfg is not None:
            chunks = chunk_file(str(path), cfg) or []
            boundaries = [c["start_line"] - 1 for c in chunks if c.get("start_line")]
    except Exception:  # noqa: BLE001 - tree-sitter missing/unparseable
        boundaries = []
    windows = _boundary_windows(lines, boundaries) if boundaries else _windows(lines)
    return [(bl, chunk) for bl, chunk in windows if any(ln.strip() for ln in chunk)]


def _signature(path: Path) -> str:
    st = path.stat()
    return f"{st.st_mtime_ns}:{st.st_size}"


def _window_id(base_line: int, chunk: list[str]) -> str:
    return f"{base_line}+{len(chunk)}"


@dataclass
class _Plan:
    """What one review will read."""
    files: list[Path] = field(default_factory=list)     # with something to read
    skipped: int = 0                                    # unchanged since last time
    tasks: list[tuple] = field(default_factory=list)    # (file, base_line, chunk)
    signatures: dict[Path, str] = field(default_factory=dict)
    windows: dict[Path, list[str]] = field(default_factory=dict)   # all of a file
    truncated: bool = False
    unreadable: list[Path] = field(default_factory=list)


def _plan(config, target: str, incremental: bool) -> _Plan:
    plan = _Plan()
    state = _load_state(config) if incremental else {}
    for f in _select_files(target):
        try:
            # Taken before reading: an edit made while the model is busy then
            # shows as a change next time.
            sig = _signature(f)
            with tree_read.open_file(f):
                pass
        except OSError:
            plan.files.append(f)
            plan.unreadable.append(f)
            continue
        known = _file_state(state, f, sig)
        if known.get("complete"):
            plan.skipped += 1
            continue
        plan.files.append(f)
        if len(plan.tasks) > _MAX_WINDOWS:
            continue
        plan.signatures[f] = sig
        done = set(known.get("read", []))
        windows = _file_windows(config, f)
        if not windows:         # blank file
            plan.files.pop()
            plan.skipped += 1
            continue
        plan.windows[f] = [_window_id(*w) for w in windows]
        plan.tasks += [(f, *w) for w in windows if _window_id(*w) not in done]
    plan.truncated = len(plan.tasks) > _MAX_WINDOWS
    del plan.tasks[_MAX_WINDOWS:]
    return plan


def estimate(config, target: str, incremental: bool = False) -> tuple[int, int]:
    """Cheap pre-scan (no LLM): (source file count, windows that will be sent).

    Windows are capped at _MAX_WINDOWS — the returned count reflects what will
    actually run, so the UI banner is honest.
    """
    plan = _plan(config, target, incremental)
    return len(plan.files), len(plan.tasks)


def estimate_command(config, arg: str) -> tuple[int, int] | None:
    """estimate() for the arguments of `/security review`; None if it reads nothing."""
    cmd = _parse_command(arg)
    if cmd.verb in ("clear", "history"):
        return None
    target, err = _resolve_target(config, cmd.path)
    return None if err else estimate(config, str(target), cmd.incremental)


def _state_path(config) -> Path:
    root = Path(getattr(getattr(config, "tools", None), "working_dir", ".") or ".").resolve()
    ad = Path(getattr(getattr(config, "tools", None), "agent_dir", ".agent") or ".agent")
    base = ad if ad.is_absolute() else root / ad
    return base / "security" / "review_state.json"


def _load_state(config) -> dict:
    state = vault.read_json(_state_path(config))
    return state if isinstance(state, dict) else {}


def _file_state(state: dict, path: Path, signature: str) -> dict:
    """What is known about *path* as it is now; {} if it changed. Entries of older
    versions have no signature: they also marked files whose model call failed."""
    entry = state.get(str(path.resolve()))
    if isinstance(entry, dict) and entry.get("signature") == signature:
        return entry
    return {}


def _save_state(config, plan: _Plan, read: dict[Path, set[str]]) -> None:
    """Record the windows a model has *read*, file by file."""
    import time as _t
    state = _load_state(config)
    for f, windows in read.items():
        sig = plan.signatures[f]
        done = windows | set(_file_state(state, f, sig).get("read", []))
        state[str(f.resolve())] = {
            "signature": sig,
            "read": sorted(done),
            "complete": done >= set(plan.windows[f]),
            "reviewed_at": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime()),
        }
    vault.write_json(_state_path(config), state, indent=0)


def _history_dir(config) -> Path:
    return _state_path(config).parent / "review_history"


def _latest_path(config) -> Path:
    return _history_dir(config) / "latest.json"


def _fkey(it: dict) -> str:
    return f"{it.get('file')}:{it.get('line')}:{it.get('class')}"


def _load_latest(config, target: str | None = None) -> list[dict]:
    """Findings of the latest full review; of *target* only, if given."""
    data = vault.read_json(_latest_path(config))
    if not isinstance(data, dict) or (target is not None and data.get("target") != target):
        return []
    found = data.get("findings")
    return [x for x in found if isinstance(x, dict)] if isinstance(found, list) else []


def _persist_findings(config, target: str, findings: list[dict],
                      unread: frozenset[str] | set[str] = frozenset()) -> tuple[int, int]:
    """Save findings as latest + timestamped history. Returns (new, fixed) vs prior.

    *unread*: files this run did not read to the end. Their earlier findings
    stay in `latest`; nobody has seen that they are gone.
    """
    import time as _t
    now = {_fkey(x) for x in findings}
    prev = {_fkey(x): x for x in _load_latest(config, target)}
    kept = [x for k, x in prev.items() if k not in now and x.get("file") in unread]
    new = len(now - prev.keys())
    fixed = len(prev.keys() - now) - len(kept)
    d = _history_dir(config)
    stamp = _t.strftime("%Y%m%dT%H%M%SZ", _t.gmtime())
    payload = {"reviewed_at": stamp, "target": target, "findings": findings}
    vault.write_json(d / f"review-{stamp}.json", payload)
    vault.write_json(_latest_path(config), {**payload, "findings": findings + kept})
    return new, fixed


def clear_history(config) -> str:
    """Delete review history + incremental state. For re-testing the same bugs."""
    import shutil
    removed = []
    d = _history_dir(config)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)
        removed.append("review_history/")
    sp = _state_path(config)
    for p in (sp, vault.sealed_path(sp)):
        if p.exists():
            p.unlink()
            removed.append(p.name)
    if not removed:
        return "Nothing to clear (no review history or state)."
    return ("Cleared: " + ", ".join(removed) +
            ". Next review starts fresh (full, no new/fixed diff).")


def _collect_symbols(config, files, base) -> dict:
    """Map function/method name -> (rel_file, start_line, signature) across the project.

    Used to give each review window the signatures of callees defined elsewhere.
    Tree-sitter only; silently empty if unavailable.
    """
    syms: dict = {}
    try:
        from agent.rag.chunker import chunk_file
        cfg = getattr(config, "rag", None)
        if cfg is None:
            return syms
        for f in files:
            rel = str(f.relative_to(base)) if base in f.parents or base == f.parent else str(f)
            for c in chunk_file(str(f), cfg) or []:
                name = c.get("name")
                if not name or name in syms:
                    continue
                if "function" not in (c.get("node_type") or "") and "method" not in (c.get("node_type") or ""):
                    continue
                sig = next((ln.strip() for ln in (c.get("content") or "").splitlines() if ln.strip()), "")
                syms[name] = (rel, c.get("start_line", 0), sig[:160])
    except Exception:  # noqa: BLE001
        pass
    return syms


def _dedupe_sort(findings: list[dict]) -> list[dict]:
    seen, uniq = set(), []
    for it in findings:
        k = (it["file"], it["line"], it["class"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(it)
    uniq.sort(key=lambda x: (_SEV_ORDER.get(x["severity"], 9), x["file"], x["line"] or 0))
    return uniq


async def _self_critique(config, findings: list[dict], base,
                         local_only: bool = False) -> tuple[dict, str]:
    """LLM passes judging each finding keep/drop: ({index: verdict-dict}, problem)."""
    from agent.core.llm_retry import call_role_with_failover
    items = []
    for i, it in enumerate(findings):
        src = ""
        try:
            fp = (base / it["file"]) if not Path(it["file"]).is_absolute() else Path(it["file"])
            lines = tree_read.read_text(fp, errors="ignore").splitlines()
            ln = it.get("line") or 0
            if 0 < ln <= len(lines):
                src = lines[ln - 1].strip()[:200]
        except OSError:
            pass
        items.append({"i": i, "loc": _loc(it),
                      "class": it.get("class"), "claim": it.get("detail"), "src": src})
    out: dict = {}
    problem = ""
    for start in range(0, len(items), _CRITIQUE_BATCH):
        batch = items[start:start + _CRITIQUE_BATCH]
        user = "Findings to judge:\n```json\n" + json.dumps(batch, indent=0) + "\n```"
        try:
            resp, _name, _entry = await call_role_with_failover(
                config, "review",
                messages=[{"role": "system", "content": _CRITIQUE_SYSTEM},
                          {"role": "user", "content": user}],
                max_tokens=1200, temperature=0.1,
                metrics_role="security-critique",
                local_only=local_only,
            )
        except Exception as e:  # noqa: BLE001 - optional pass, never abort
            problem = f"{type(e).__name__}: {e}"
            continue
        verdicts, bad = _read_answer(resp, "i")
        problem = bad or problem
        for v in verdicts:
            i = _number(v.get("i"))
            if i is not None and start <= i < start + len(batch):
                out[i] = v
    return out, problem


async def review(config, target: str, **kw) -> str:
    """Deep-read audit of *target* (file or dir). Returns Markdown. Never raises.

    incremental: read only what no model has read since it last changed (state in
    .agent/security/review_state.json). on_progress(msg): optional per-window callback.
    """
    return (await _review(config, target, **kw))[0]


async def _review(config, target: str, *, incremental: bool = False, on_progress=None,
                  mode: str = "normal", hot_samples: int | None = None) -> tuple[str, list[dict]]:
    """(Markdown, findings) — see review()."""
    import asyncio
    from contextlib import asynccontextmanager
    from agent.config import make_registry
    from agent.security import airgap

    # Drive the bottom 'sec' status indicator while the model works. Guarded:
    # importing agent.core pulls modules that need a real openai; fall back to a
    # no-op so review still runs if that import chain is unavailable.
    try:
        from agent.core.model_status import track_async as _track
    except Exception:  # noqa: BLE001
        @asynccontextmanager
        async def _track(role, endpoint=None):  # type: ignore
            yield

    def _emit(msg: str) -> None:
        if on_progress:
            try:
                on_progress(msg)
            except Exception:  # noqa: BLE001
                pass

    try:
        entry = make_registry(config).role("review")
    except Exception as e:  # noqa: BLE001
        return f"(review unavailable: {e})", []
    airgapped = airgap.is_enabled(config)
    if airgapped and not airgap.is_local_url(entry.base_url):
        return "# air-gap: refused — LLM endpoint is non-local", []
    try:
        from agent.core.model_status import provider_label as _plabel
        _ep = _plabel(entry.base_url)
    except Exception:  # noqa: BLE001
        _ep = None

    plan = _plan(config, target, incremental)
    files = plan.files
    if not files and not plan.skipped:
        return f"No source files under {target} (exts: {', '.join(sorted(_SRC_EXTS))}).", []
    if not files and not incremental:
        return f"Nothing to read under {target}: {plan.skipped} source file(s), all blank.", []
    if not files:
        return (f"Incremental review: all {plan.skipped} source file(s) already reviewed "
                f"since last run. Nothing changed. (Use `/security review .` to force.)"), []

    root = Path(target)
    base = root if root.is_dir() else root.parent

    def _rel(f: Path) -> str:
        return str(f.relative_to(base)) if base in f.parents else str(f)

    # Windows are reviewed concurrently with a bounded pool — a local model
    # serves a few requests at once, so this is much faster than strictly
    # sequential calls without overwhelming the endpoint.
    planned = len(plan.tasks)

    # Carry forward learned lessons (self-evolution): inject the trusted KB into
    # the review system prompt so the model applies what it has learned.
    try:
        from agent.security.knowledge import load_for_prompt
        sys_prompt = _SYSTEM + load_for_prompt(config)
    except Exception:  # noqa: BLE001
        sys_prompt = _SYSTEM

    samples, base_temp, judge = _REVIEW_MODES.get(mode, _REVIEW_MODES["normal"])
    if mode == "deep":
        sec = getattr(config, "security", None)
        if hot_samples is None:
            hot_samples = getattr(sec, "review_hot_samples", _HOT_SAMPLES)
        samples = max(2, min(int(hot_samples), _MAX_HOT_SAMPLES))
        base_temp = getattr(sec, "review_hot_temp", _HOT_TEMP)
    symbols = _collect_symbols(config, files, base) if _SYMBOL_CONTEXT else {}

    findings: list[dict] = []
    sem = asyncio.Semaphore(_CONCURRENCY)
    done = {"n": 0}

    async def _do(task) -> tuple[list[dict], str]:
        f, bl, chunk = task
        async with sem:
            done["n"] += 1
            _emit(f"[{done['n']}/{planned}] {_rel(f)}:{bl}  ({len(findings)} issue(s) so far)")
            try:
                async with _track("sec", _ep):
                    found, problem = await _review_window(
                        config, _rel(f), bl, chunk, symbols,
                        samples=samples, base_temp=base_temp, system=sys_prompt,
                        local_only=airgapped)
            except Exception as e:  # noqa: BLE001 - one bad window must not abort the run
                return [], f"{type(e).__name__}: {e}"
            findings.extend(found)
            return found, problem

    filtered: list[dict] = []
    results = await asyncio.gather(*[_do(t) for t in plan.tasks])
    problems = [f"{_rel(f)}: cannot be opened" for f in plan.unreadable]
    read: dict[Path, set[str]] = {}
    for (f, bl, chunk), (_found, problem) in zip(plan.tasks, results):
        if problem:
            problems.append(f"{_rel(f)}:{bl}: {_cell(problem)[:200]}")
        else:
            read.setdefault(f, set()).add(_window_id(bl, chunk))
    uniq = _dedupe_sort(findings)
    if mode == "ensemble":
        # Confidence from cross-sample agreement; a finding seen in every
        # sample is high-confidence, a one-off is likely a hallucination.
        for it in uniq:
            ag, sm = it.get("_agree", 1), it.get("_samples", 1)
            it["confidence"] = "high" if ag >= sm and sm > 1 else ("medium" if ag > 1 else "low")
    # Cold-judge pass: a low-temperature model critiques the (hot, high-recall)
    # findings to drop likely false positives. Kept findings get a confidence;
    # dropped ones move to a separate section, not deleted.
    judge_problem = ""
    if uniq and _SELF_CRITIQUE and judge:
        _emit(f"self-critique pass over {len(uniq)} finding(s)…")
        async with _track("sec", _ep):
            verdicts, judge_problem = await _self_critique(
                config, uniq, base, local_only=airgapped)
        kept = []
        for i, it in enumerate(uniq):
            v = verdicts.get(i, {})
            it["confidence"] = _cell(v.get("confidence") or "unrated")
            if v.get("verdict") == "drop":
                it["dropped_reason"] = _cell(v.get("reason") or "")[:200]
                filtered.append(it)
            else:
                kept.append(it)
        uniq = kept

    _save_state(config, plan, read)

    # Persist + diff against the previous review (full runs only; incremental
    # sees a subset so its diff would be misleading).
    delta = ""
    if not incremental:
        unread = {_rel(f) for f in files
                  if f not in plan.windows or not read.get(f, set()) >= set(plan.windows[f])}
        n_new, n_fixed = _persist_findings(config, str(root.resolve()), uniq, unread)
        if n_new or n_fixed:
            delta = f"  (since last review: +{n_new} new, -{n_fixed} fixed/gone)"

    mode_note = {"deep": f"  [deep: hot-explore ×{samples} @ T{base_temp} + cold judge]",
                 "ensemble": "  [ensemble: agreement confidence]"}.get(mode, "")
    lines_out = [
        f"# LLM vulnerability review — {Path(target).resolve()}{mode_note}",
        f"- files reviewed: {len(read)}/{len(files)}  windows: {planned}"
        + ("  (window cap hit — not all code seen; `/security review` without "
           "arguments continues)" if plan.truncated else ""),
        f"- reported issues: {len(uniq)}{delta}"
        + (f"  ({len(filtered)} dropped by self-critique)" if filtered else ""),
        "",
        "> **LLM-REPORTED, UNVERIFIED.** A local model misses real bugs and invents "
        "some. Treat as leads, not facts — confirm each with code review or "
        "`/security verify`. This complements the deterministic scan; it does not "
        "replace it.",
        "",
    ]
    if problems:
        lines_out += [f"**Not read: {len(problems)} part(s) of the code.** No model answer "
                      "that could be used:"]
        lines_out += [f"- {p}" for p in problems[:5]]
        lines_out += [f"- … and {len(problems) - 5} more"] if len(problems) > 5 else []
        lines_out.append("")
    if judge_problem:
        lines_out += [f"_Self-critique incomplete ({_cell(judge_problem)[:200]}): findings "
                      "marked `unrated` were not judged._", ""]
    if not uniq and not filtered:
        if problems and not read:
            lines_out.append("No result: the model has read none of the code.")
        elif problems:
            lines_out.append("Nothing reported in the parts that were read (NOT proof of safety).")
        else:
            lines_out.append("No vulnerabilities reported by the model (NOT proof of safety).")
        return "\n".join(lines_out), uniq
    if uniq:
        lines_out += ["| sev | conf | class | location | detail |", "|---|---|---|---|---|"]
        for it in uniq:
            loc, detail = _cell(_loc(it)), _cell(it["detail"])
            lines_out.append(f"| {it['severity']} | {it.get('confidence', '—')} | "
                             f"{it['class']} | {loc} | {detail} |")
    else:
        lines_out.append("No findings survived self-critique (all flagged as likely false positives).")
    if filtered:
        lines_out += ["", f"<details><summary>{len(filtered)} dropped by self-critique "
                      "(likely false positives)</summary>", ""]
        for it in filtered:
            lines_out.append(f"- {_loc(it)} {it['class']} — {it.get('dropped_reason', '')}")
        lines_out += ["", "</details>"]
    return "\n".join(lines_out), uniq


_CONFIRM_CAP = 10


def _confirm_findings(config, target: str, findings: list[dict], on_progress=None) -> str:
    """For each review finding, generate + run a sandboxed PoC (reuses verify.py).

    Keeps reproduced PoCs as regression tests. Best for Python targets; for C/Go a
    pytest PoC usually can't exercise the code, so those come back 'inconclusive'.
    Caller must NOT be on a running event loop (verify uses asyncio.run internally).
    """
    from agent.security import verify, secaudit

    if not verify.may_save_poc():
        return "\n_(auto-confirm skipped: " + verify.POC_NOT_SAVED + ")_"
    if not Path(target).is_dir():       # findings name files relative to a directory
        target = str(Path(target).parent)
    subset = findings[:_CONFIRM_CAP]
    reproduced, other = [], []
    for i, it in enumerate(subset):
        f = secaudit.Finding(
            detector="llm-review", rule_id=str(it.get("class", "?")),
            severity=str(it.get("severity", "medium")), path=str(it.get("file", "?")),
            line=it.get("line"), message=str(it.get("detail", "")),
        )
        if on_progress:
            on_progress(f"confirming {i + 1}/{len(subset)}: {f.path}:{f.line}")
        code = verify._generate_sync(config, f, target)
        if not code or code.startswith(verify.NO_POC):
            why = _cell(code.lstrip("# "))[:200] if code else "empty answer"
            other.append((it, f"inconclusive (no PoC: {why})", None))
            continue
        d = verify.poc_dir(config)
        d.mkdir(parents=True, exist_ok=True)
        tp = d / f"test_poc_{verify._slug(f)}.py"
        tp.write_text(code)
        rc, _ = verify._run_test(target, tp)
        if rc == 0:
            reproduced.append((it, tp))
        elif rc == 1:
            other.append((it, "not reproduced (fixed/false-positive)", tp))
        else:
            other.append((it, "inconclusive", tp))

    lines = ["", "## Auto-confirm (PoC per finding)",
             f"- confirmed (PoC reproduces): {len(reproduced)} / {len(subset)} checked"
             + (f"  (capped at {_CONFIRM_CAP})" if len(findings) > _CONFIRM_CAP else ""),
             ""]
    if reproduced:
        lines.append("**Confirmed vulnerabilities (regression tests saved):**")
        for it, tp in reproduced:
            lines.append(f"- [{it.get('severity')}] {it.get('file')}:{it.get('line')} "
                         f"{it.get('class')} → `{tp.name}`")
    if other:
        lines.append("")
        lines.append("**Unconfirmed:**")
        for it, status, _tp in other:
            lines.append(f"- {it.get('file')}:{it.get('line')} {it.get('class')} — {status}")
    lines.append("")
    lines.append("_PoC tests live in .agent/security/poc/. Re-run anytime with "
                 "`/security verify run`. Note: pytest PoCs mainly fit Python targets._")
    return "\n".join(lines)


def _resolve_target(config, arg: str):
    """Resolve a review target, confined to granted paths. Returns (path, error).

    Empty / '.' → project working_dir. Relative → resolved against working_dir.
    Anything outside a path grant (default = project root) is refused, so the agent
    cannot be pointed at '/' or arbitrary trees without explicit acceptance.
    """
    import os
    workdir = Path(getattr(getattr(config, "tools", None), "working_dir", ".") or ".").resolve()
    raw = arg.strip()
    if raw in ("", "."):
        return workdir, None
    p = Path(os.path.expanduser(raw))
    if not p.is_absolute():
        p = workdir / p
    try:
        p = p.resolve()
    except OSError:
        return None, f"bad path: {raw}"
    if not p.exists():
        return None, f"path not found: {raw}"
    # The project root (working_dir) and anything under it is always allowed —
    # that IS the project. Only paths OUTSIDE it need an explicit path grant.
    if p == workdir or workdir in p.parents:
        return p, None
    try:
        from agent.security import policy, path_grants
        if policy.is_configured() and path_grants.grant_for(p) is None:
            return None, (f"'{p}' is outside the project and not granted.\n"
                          f"Grant read access first:  /paths add {p} ro")
    except Exception:  # noqa: BLE001 - policy not set up (e.g. tests): allow
        pass
    return p, None


@dataclass
class _Command:
    verb: str = "review"            # review | confirm | history | clear
    path: str = ""
    mode: str = "normal"
    hot_samples: int | None = None
    incremental: bool = False


def _parse_command(arg: str) -> _Command:
    """Arguments of `/security review`."""
    arg = arg.strip()
    head, _, rest = arg.partition(" ")
    head, rest = head.lower(), rest.strip()
    if arg.lower() in ("clear", "history"):
        return _Command(verb=arg.lower())
    if head == "confirm":
        return _Command(verb="confirm", path=rest)
    if head == "ensemble":
        return _Command(path=rest, mode="ensemble")
    if head in ("deep", "hot"):
        # Optional inline sample count: "deep 8 [path]".
        first, _, after = rest.partition(" ")
        if first.isdigit():
            return _Command(path=after.strip(), mode="deep", hot_samples=int(first))
        return _Command(path=rest, mode="deep")
    return _Command(path=arg, incremental=arg == "")


def run_review_command(config, arg: str, on_progress=None) -> str:
    """Sync handler for `/security review [<path>]` (safe from a running event loop).

    No arg → incremental review of the project (only code not read since it changed).
    '.' or a path → full review of that location (confined to granted paths).
    """
    import asyncio

    cmd = _parse_command(arg)
    if cmd.verb == "clear":
        return clear_history(config)
    if cmd.verb == "history":
        d = _history_dir(config)
        runs = sorted(d.glob("review-*.json*")) if d.is_dir() else []
        if not runs:
            return "No review history. Run /security review first."
        return "Review history:\n" + "\n".join(f"  {r.name}" for r in runs) + \
               f"\n({len(runs)} run(s); /security review clear to wipe)"

    target, err = _resolve_target(config, cmd.path)
    if err:
        return f"Error: {err}"
    md, findings = asyncio.run(_review(
        config, str(target), incremental=cmd.incremental, on_progress=on_progress,
        mode=cmd.mode, hot_samples=cmd.hot_samples))
    if cmd.verb != "confirm":
        return md
    if not findings:
        return md + "\n\n_(no findings to confirm)_"
    return md + "\n" + _confirm_findings(config, str(target), findings, on_progress)
