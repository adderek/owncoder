"""Just-in-time tool-routing hints.

The system prompt states which tool answers which question, but it is read once
per session and competes with everything else in context. A hint attached to a
tool *result* arrives at the moment the model is choosing its next call, which
is when the routing decision is actually made.

Each rule fires at most once per session (per key where a key applies), carries
one short line, and never changes the result itself.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent.core.session_scope import state


@dataclass
class _Session:
    """What this session did so far. Reset via reset_tool_hints() on its start."""
    read_counts: dict[str, int] = field(default_factory=dict)
    # Compaction count at the time each path was last read.
    read_compactions: dict[str, int] = field(default_factory=dict)
    fired: set[str] = field(default_factory=set)
    grep_calls: int = 0
    shell_nav_calls: int = 0
    # Test-edit hint (agent.test_edit_hint): off unless reset_tool_hints() turns it on.
    test_edit_hint: bool = False
    tests_red: bool = False              # the last test run failed
    code_edited_since_red: bool = False  # a non-test file changed after that failure


def _session() -> _Session:
    return state("tool_hints", _Session)


# read_file calls on one path before the "you are hunting, not reading" hint.
_READ_HINT_THRESHOLD = 3
# Lines above which rewriting a whole existing file is worth questioning.
_REWRITE_HINT_MIN_LINES = 200
# grep_code calls in a session before the "you are still locating" hint. The
# routing hints used to point only away from the index (search_code had two
# rules sending the model to grep, grep had one sending it back), which is the
# asymmetry behind ~3x more grep_code calls than search_code in practice.
_GREP_CALLS_BEFORE_INDEX_HINT = 3
# Distinct files in one grep result above which ranking beats raw matching.
_GREP_WIDE_FILES = 8

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
# Two or more plain words, no regex metacharacters: prose typed into grep. The
# model cannot quote this text verbatim from the file — it is describing an
# idea, which is what the index is for.
_CONCEPT_PATTERN_RE = re.compile(r"^[A-Za-z][A-Za-z_]*(?:\s+[A-Za-z][A-Za-z_]*)+$")
# "def foo", "class Foo", "function foo(" — a structural question typed as text.
_STRUCTURAL_PATTERN_RE = re.compile(
    r"^\s*(?:def|class|function|func|fn|interface|struct)\s+\w+", re.IGNORECASE
)


# Shell commands that only inspect files — what read_file/grep_code/list_files
# do with bounded output and the index behind them.
_SHELL_NAV_CMDS = frozenset({"cat", "head", "tail", "sed", "grep", "egrep", "rg",
                             "find", "ls", "nl", "awk", "wc", "less", "more"})
# run_argv file-inspection calls before the first hint, then between repeats.
# Repeats because a weak model loses the first hint to compaction.
_SHELL_NAV_EVERY = 10
# A call already made this many times session-wide gets its earlier outcomes.
_ATTEMPT_REPEAT_HINT = 3


_MUTATING = ("edit_file", "write_file", "patch_file", "replace_text", "replace_symbol", "undo_file")
_TEST_RUNNERS = ("pytest", "unittest", "nose2", "tox", "nox")


def reset_tool_hints(test_edit_hint: bool = False) -> None:
    """Clear per-session state (session start, tests)."""
    s = _session()
    s.__init__(test_edit_hint=bool(test_edit_hint))
    from agent.core import attempt_ledger
    attempt_ledger.reset()


def _is_test_path(path: str) -> bool:
    p = path.replace("\\", "/")
    base = p.rsplit("/", 1)[-1]
    return ("/tests/" in f"/{p}" or base.startswith("test_") or base.endswith("_test.py")
            or base == "conftest.py")


def _is_test_run(tool_name: str, args: dict) -> bool:
    if tool_name == "run_tests":
        return True
    if tool_name != "run_argv":
        return False
    words = " ".join(str(a) for a in (args.get("argv") or []))
    return any(r in words for r in _TEST_RUNNERS)


def _mutated_paths(tool_name: str, args: dict) -> list[str]:
    if tool_name == "edit_file":
        chunks = args.get("chunks")
        if isinstance(chunks, list):
            return [str(c.get("path")) for c in chunks if isinstance(c, dict) and c.get("path")]
    p = args.get("path") or args.get("file")
    return [str(p)] if p else []


def _test_edit_hints(tool_name: str, args: dict, result: dict) -> list[str]:
    """Test file edited after a red run with no code touched since. The edit is right
    when the test was wrong and hides a bug when the code was; ask which, once per path."""
    s = _session()
    if _is_test_run(tool_name, args):
        if tool_name == "run_tests":
            s.tests_red = result.get("ok") is False
        else:
            s.tests_red = result.get("returncode") not in (0, None)
        s.code_edited_since_red = False
        return []
    if tool_name not in _MUTATING:
        return []
    out = []
    for path in _mutated_paths(tool_name, args):
        if not _is_test_path(path):
            s.code_edited_since_red = True
        elif s.tests_red and not s.code_edited_since_red and _once(f"test-edit:{path}"):
            out.append(
                f"[tool-hint] {path} edited after a failing test run, code untouched. Check the "
                "spec: which side is wrong? If the test's expectation was wrong, fix the expected "
                "value and keep the failing case. Do not change its inputs until it no longer "
                "tells right behaviour from wrong; if the code was wrong, fix the code."
            )
    return out


def _shell_nav_command(args: dict) -> str:
    """The file-inspection command a shell call starts with, or ""."""
    from agent.core.attempt_ledger import shell_text
    words = shell_text(args).split()
    while words and "=" in words[0] and not words[0].startswith("-"):
        words = words[1:]   # leading VAR=value assignments
    if not words:
        return ""
    cmd = words[0].rsplit("/", 1)[-1]
    return cmd if cmd in _SHELL_NAV_CMDS else ""


def attempt_hint(entry) -> str:
    """Reminder that this exact action was already run, with its outcomes."""
    from agent.core.attempt_ledger import describe, outcome_repeated
    if entry is None or entry.count < _ATTEMPT_REPEAT_HINT or not outcome_repeated(entry):
        return ""
    return (
        f"[tool-hint] Already tried this session: {describe(entry)}. Repeating it will "
        "not change the result — act on it or try something different."
    )


def _compacted_since_read(path: str) -> bool:
    """True if compaction ran after this path was last read, so its content is
    no longer in context even though the model saw it earlier."""
    try:
        from agent.core import context_state
    except Exception:
        return False
    snap = context_state.current()
    if snap is None or not snap.compactions:
        return False
    return _session().read_compactions.get(path, -1) < snap.compactions


def _stamp_read(path: str) -> None:
    try:
        from agent.core import context_state
        snap = context_state.current()
    except Exception:
        return
    _session().read_compactions[path] = snap.compactions if snap else 0


def read_count(path: str) -> int:
    """How many times read_file has served *path* this session."""
    return _session().read_counts.get(path, 0)


def _once(key: str) -> bool:
    if key in _session().fired:
        return False
    _session().fired.add(key)
    return True


def _distinct_files(result: dict) -> int:
    """How many separate files a search result touches."""
    rows = result.get("results")
    if not isinstance(rows, list):
        return 0
    return len({r.get("path") for r in rows if isinstance(r, dict) and r.get("path")})


def _is_empty(result: dict) -> bool:
    if result.get("count") == 0:
        return True
    for field in ("results", "matches", "hits", "nodes"):
        if field in result:
            return not result[field]
    return False


def tool_hints(tool_name: str, args: dict, result: dict) -> list[str]:
    """Routing hints for a completed call. Advisory only; never raises."""
    if not isinstance(result, dict) or result.get("error"):
        return []
    hints: list[str] = []
    s = _session()

    if tool_name == "read_file":
        path = str(args.get("path") or "")
        if path:
            already_read = s.read_counts.get(path, 0) > 0
            s.read_counts[path] = s.read_counts.get(path, 0) + 1
            n = s.read_counts[path]
            stale = already_read and _compacted_since_read(path)
            _stamp_read(path)
            if stale and _once(f"recompact:{path}"):
                hints.append(
                    f"[tool-hint] {path} was read before and elided by compaction. Reading it "
                    f"whole again will be elided again — that is a loop. Read only the range you "
                    f"need, or call find_symbol to get the line directly."
                )
            if n >= _READ_HINT_THRESHOLD and _once(f"read:{path}"):
                hints.append(
                    f"[tool-hint] read_file called {n}× on {path}. If you are hunting for a symbol, "
                    f"grep_code(pattern='<name>', path='{path}') returns the line directly; "
                    f"the outline in a truncated read lists the landmarks."
                )

    elif tool_name == "search_code":
        query = str(args.get("query") or "").strip()
        if query and _IDENTIFIER_RE.match(query) and _once("search:identifier"):
            hints.append(
                "[tool-hint] That query is an exact identifier. search_code is fuzzy and can "
                "miss it; grep_code matches exact text, find_symbol gives definition + callers."
            )
        elif _is_empty(result) and _once("search:empty"):
            hints.append(
                "[tool-hint] No index hits. This does not mean the code is absent — the index "
                "may not cover it. Confirm with grep_code before concluding anything."
            )

    elif tool_name == "grep_code":
        s.grep_calls += 1
        pattern = str(args.get("pattern") or "")
        if _STRUCTURAL_PATTERN_RE.match(pattern) and _once("grep:structural"):
            hints.append(
                "[tool-hint] Looking for a definition. find_symbol('X') answers "
                "'where is X defined, who calls it' in one call; "
                "grep only finds text that happens to match."
            )
        elif _is_empty(result) and _once("grep:empty"):
            hints.append(
                "[tool-hint] No matches. Try a shorter pattern or fixed_string=true before "
                "widening the search by hand — and search_code for a concept rather than a name."
            )
        elif _CONCEPT_PATTERN_RE.match(pattern.strip()) and _once("grep:concept"):
            hints.append(
                "[tool-hint] That pattern is a description, not text you are quoting from the "
                "file. grep matches literal characters only; search_code matches meaning and "
                "is the better first call for a question phrased this way."
            )
        elif _distinct_files(result) > _GREP_WIDE_FILES and _once("grep:wide"):
            hints.append(
                f"[tool-hint] Matches spread over {_distinct_files(result)} files — grep returns "
                "them unranked. search_code ranks by relevance; find_symbol('X') if you are "
                "chasing one symbol's definition or callers."
            )
        elif s.grep_calls >= _GREP_CALLS_BEFORE_INDEX_HINT and _once("grep:repeat"):
            hints.append(
                f"[tool-hint] {s.grep_calls} grep_code calls this session. If you are still "
                "locating code rather than confirming known text, search_code and find_symbol "
                "answer 'where is X' in one call."
            )

    elif tool_name == "run_argv":
        cmd = _shell_nav_command(args)
        if cmd:
            s.shell_nav_calls += 1
            if s.shell_nav_calls % _SHELL_NAV_EVERY == 1:
                hints.append(
                    f"[tool-hint] `{cmd}` through the shell returns unbounded output that "
                    "fills context. read_file (line ranges, outline), grep_code (exact text) "
                    "and list_files do the same with bounded output; search_code/find_symbol "
                    "use the index."
                )

    elif tool_name == "write_file":
        path = str(args.get("path") or "")
        existing = result.get("existing_lines")
        if existing is None:
            existing = (result.get("replaced_lines") or 0)
        if path and existing and existing >= _REWRITE_HINT_MIN_LINES and _once(f"rewrite:{path}"):
            hints.append(
                f"[tool-hint] Rewrote {path} whole ({existing} lines). edit_file changes just the "
                f"affected region, so unrelated parts of the file cannot be lost in a rewrite."
            )

    if s.test_edit_hint:
        hints.extend(_test_edit_hints(tool_name, args, result))
    return hints
