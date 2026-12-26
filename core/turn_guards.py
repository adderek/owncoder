"""Mid-turn progress guards: repeated-read auto-advance, repeated-edit hints,
and the loop-guard stop note.

These are the parts of the turn loop that watch *tool results* for signs the
model has stopped making progress and rewrite the result to unstick it. They are
pure functions over one tool call and the turn's counter dicts (which they mutate
in place), so they can be tested without running a turn.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager

logger = logging.getLogger(__name__)

from agent.core import markers


# Tool names that mutate files on disk — a successful call marks the turn
# "dirty" for the post-edit verify hook (see run_turn / VerifyConfig).
MUTATING_TOOLS = {"edit_file", "write_file", "patch_file", "replace_text", "replace_symbol", "undo_file"}


def loop_guard_stop_note(summary: str, triggered: list[tuple[str, str, int, str]]) -> str:
    """Build a tool-specific recovery message for loop-guard stops that persists in history."""
    tool_names = {n for n, _, _, _ in triggered}
    parts: list[str] = [f"[loop guard: stopped after repeated tool calls ({summary})."]

    if "edit_file" in tool_names:
        paths = []
        for n, _, _, args_json in triggered:
            if n == "edit_file":
                try:
                    p = json.loads(args_json).get("path", "")
                    if p and p not in paths:
                        paths.append(p)
                except Exception:
                    pass
        if paths:
            parts.append(f" The anchor used for {', '.join(paths)} was not found repeatedly.")
            parts.append(" To recover: re-read the file to get current content and correct anchors, then retry the edit.")
        else:
            parts.append(" edit_file anchor was not found repeatedly. Re-read the target file for fresh anchors before retrying.")

    if "read_file" in tool_names:
        parts.append(" The same file range was read repeatedly without progress. Use search_files to locate the target or specify a different start_line/end_line range.")

    shell_hits = [(n, a) for n, sig, _, a in triggered if "~" in sig.split(":", 1)[0]]
    if shell_hits:
        from . import attempt_ledger
        lines = []
        for n, a in shell_hits:
            entry = attempt_ledger.get(n, a)
            if entry is not None:
                lines.append(attempt_ledger.describe(entry))
        parts.append(" The same shell command was re-run with only quoting/numbers/spacing changed")
        if lines:
            parts.append(": " + " | ".join(lines))
        parts.append(". Its result will not change. To inspect files use read_file/grep_code"
                     " (bounded, indexed); otherwise act on the result you have or say what blocks you.")

    if not tool_names & {"edit_file", "read_file"} and not shell_hits:
        parts.append(" Redirect: describe what you are trying to accomplish or ask the user for guidance.")

    parts.append("]")
    return "".join(parts)


def _file_fingerprint(path: str) -> tuple[int, int] | None:
    """(mtime_ns, size) of *path* as the file tools resolve it; None if unknown."""
    try:
        from agent.tools.files import _resolve
        st = _resolve(path).stat()
        return st.st_mtime_ns, st.st_size
    except Exception:
        return None


def patch_read_file_result(tc, result: str, read_path_counts: dict,
                           warn_threshold: int, stop_threshold: int,
                           read_advance: dict | None = None) -> tuple[str, str | None]:
    """Track repeated read_file of the same range; auto-advance, warn, then stop.

    Mutates *read_path_counts* (and *read_advance*) in place. On a repeated read of
    the same range the identical window is replaced with the *next* slice of the
    file so an instruction-ignoring model is forced to make progress instead of
    re-reading the same head. Returns (result, stop_note): stop_note is non-None
    only at the hard ceiling, when even auto-advance failed to unstick the model.
    """
    try:
        a = json.loads(tc.function.arguments or "{}")
        rpath = str(a.get("path", ""))
        if not rpath:
            return result, None
        # Key on (path, start_line, end_line) so reading different sections of
        # the same large file doesn't trigger the guard, and on the file's
        # fingerprint so a re-read after ANY change (edit_file, write_file, a
        # sed in the shell) counts as new. The edit-side reset alone missed
        # chunk-form edits and whatever the compactor had turned into prose.
        fp = _file_fingerprint(rpath)
        stale = [k for k in read_path_counts
                 if isinstance(k, tuple) and len(k) == 4 and k[0] == rpath and k[3] != fp]
        if stale:
            for k in stale:
                del read_path_counts[k]
            if read_advance is not None:
                read_advance.pop(rpath, None)
        rkey = (rpath, a.get("start_line"), a.get("end_line"), fp)
        read_path_counts[rkey] = read_path_counts.get(rkey, 0) + 1
        count = read_path_counts[rkey]

        # Auto-advance: the model re-read the SAME range without acting on it.
        # Serving the identical window again just feeds the loop, so return the
        # NEXT lines of the file instead. read_file already advertises
        # "start_line=N for more"; this enforces it behaviourally.
        auto_advanced = False
        if read_advance is not None and count >= 2:
            try:
                from agent.tools.files.read import read_file as _rf, READ_WINDOW_LINES
                try:
                    total = int(json.loads(result).get("metadata", {}).get("total_lines") or 0)
                except Exception:
                    total = 0
                win = READ_WINDOW_LINES
                # The advance cursor is keyed per path (not per range like the
                # counts): once a file is stuck, every repeat pages forward
                # regardless of which range the model keeps asking for.
                nxt = read_advance.get(rpath)
                if nxt is None:
                    sl, el = a.get("start_line"), a.get("end_line")
                    base_end = el if el else ((sl + win - 1) if sl else win)
                    nxt = (base_end or win) + 1
                if total and nxt > total:
                    note = (
                        f"[loop guard: all {total} lines of '{rpath}' have now been shown "
                        f"across {count} reads. Stop re-reading — make your change with "
                        f"edit_file, or use search_files for a specific anchor.]"
                    )
                    result = json.dumps({"content": markers.mark(note), "end_of_file": True,
                                         "metadata": {"total_lines": total}})
                    auto_advanced = True
                else:
                    adv = _rf(rpath, start_line=nxt, end_line=nxt + win - 1)
                    if isinstance(adv, dict) and not adv.get("error"):
                        adv["_auto_advanced"] = markers.mark(
                            f"[loop-guard] You re-read '{rpath}' without acting, so this is the "
                            f"NEXT block (lines {nxt}+) — the offset advances on each repeat. "
                            f"Use search_files or edit_file once you have the anchor; do not "
                            f"re-request the same range."
                        )
                        read_advance[rpath] = nxt + win
                        result = json.dumps(adv)
                        auto_advanced = True
            except Exception:
                pass

        if count >= stop_threshold:
            logger.warning("loop_guard: read_file path '%s' range %s-%s count %d >= stop threshold",
                           rpath, a.get("start_line"), a.get("end_line"), count)
            return result, markers.mark(
                f"[loop guard: '{rpath}' same range read {count}× this turn without progress. "
                f"Stop re-reading — use search_files to find a specific anchor, "
                f"or report what you need and ask the user for guidance.]"
            )
        # When auto-advance replaced the result it already carries its own
        # note about a *different* range — adding the "same range read N×"
        # warning on top would contradict it and confuse weak models.
        if count >= warn_threshold and not auto_advanced:
            try:
                r_parsed = json.loads(result)
            except Exception:
                r_parsed = {}
            if isinstance(r_parsed, dict):
                r_parsed["_loop_warning"] = (
                    f"[loop-guard] '{rpath}' same range read {count}× this turn. "
                    "If previous reads didn't give you the anchor, use search_files or "
                    "specify start_line/end_line to target a different section. "
                    "Do not re-read the same range again."
                )
                result = json.dumps(r_parsed)
    except Exception:
        pass
    return result, None


def patch_edit_file_result(tc, result: str, read_path_counts: dict,
                           edit_file_fails: dict, fail_threshold: int,
                           read_advance: dict | None = None) -> str:
    """On successful edit clear that file's read counters; on repeated
    anchor_not_found inject a structure hint. Mutates both count dicts in place."""
    try:
        e_parsed = json.loads(result)
        if not isinstance(e_parsed, dict):
            return result
        a = json.loads(tc.function.arguments or "{}")
        e_path = str(a.get("path", "") or "")
        if not e_parsed.get("error"):
            # Successful edit — drop read-path counters for this file so reads
            # after the edit don't accumulate against the guard, and reset the
            # auto-advance offset so a fresh read starts at the top of the file.
            if e_path:
                for k in [k for k in read_path_counts if k[0] == e_path]:
                    del read_path_counts[k]
                if read_advance is not None:
                    read_advance.pop(e_path, None)
            return result
        if e_parsed.get("error") == "atomic_rollback":
            # Self-check failures (anchor_sha256, expect_added/removed) are the
            # model's own bookkeeping, not the edit: observed three identical
            # retries against the same complaint. After a repeat, say plainly
            # that those fields are optional.
            for e_chunk in e_parsed.get("errors", []):
                if not isinstance(e_chunk, dict):
                    continue
                if e_chunk.get("kind") not in ("delta_exceeds_tolerance", "anchor_sha_mismatch",
                                               "bad_input"):
                    continue
                fail_key = f"{e_path}:selfcheck"
                edit_file_fails[fail_key] = edit_file_fails.get(fail_key, 0) + 1
                if edit_file_fails[fail_key] >= 2:
                    e_parsed["_error_hint"] = markers.mark(
                        "[edit guard] The edit was refused by an OPTIONAL self-check field "
                        f"({e_chunk.get('kind')}), {edit_file_fails[fail_key]}× now — the anchor "
                        "and replacement were never checked. Resend the same chunk WITHOUT "
                        "anchor_sha256, expect_added and expect_removed."
                    )
                    result = json.dumps(e_parsed)
                break
            for e_chunk in e_parsed.get("errors", []):
                if isinstance(e_chunk, dict) and e_chunk.get("kind") == "anchor_not_found":
                    fail_key = f"{e_path}:{e_chunk.get('chunk_index', 0)}"
                    edit_file_fails[fail_key] = edit_file_fails.get(fail_key, 0) + 1
                    if edit_file_fails[fail_key] >= fail_threshold:
                        structure = e_chunk.get("file_structure") or []
                        def_names = [s["name"] for s in structure if s["kind"] == "def"]
                        class_names = [s["name"] for s in structure if s["kind"] == "class"]
                        hint_parts = []
                        if class_names:
                            hint_parts.append(f"classes: {', '.join(class_names[:5])}")
                        if def_names:
                            hint_parts.append(f"methods: {', '.join(def_names[:10])}")
                        hint = (
                            f"[loop-guard] The anchor you used is not in this file "
                            f"({edit_file_fails[fail_key]}×). "
                        )
                        if hint_parts:
                            hint += "File has " + "; ".join(hint_parts) + ". "
                        hint += "Search the file with search_files or read different sections to find the right anchor."
                        e_parsed["_error_hint"] = markers.mark(hint)
                        result = json.dumps(e_parsed)
                    break  # only process first anchor_not_found per call
    except Exception:
        pass
    return result


def observe_tool_calls(loop_detector, tool_calls) -> list[tuple[str, str, int, str]]:
    """Feed a batch of tool calls to the loop detector.

    Returns the list of (tool_name, signature, count, arguments_json) entries that
    tripped either the per-signature repeat threshold or the per-name call cap.
    Empty list means the batch looks like progress.
    """
    from . import attempt_ledger
    from .loop_detector import LoopDetector

    triggered: list[tuple[str, str, int, str]] = []
    for tc in tool_calls:
        sig = LoopDetector.signature(tc.function.name, tc.function.arguments)
        cnt = loop_detector.observe(sig)
        exact_hit = loop_detector.triggered(sig, cnt)
        if exact_hit:
            triggered.append((tc.function.name, sig, cnt, tc.function.arguments or "{}"))
        near = LoopDetector.near_signature(tc.function.name, tc.function.arguments)
        if near is not None and loop_detector.near_threshold:
            near_cnt = loop_detector.observe_near(near)
            # Only once it has been answering the same thing: paging through
            # a file is the same normalized command with different output.
            if (not exact_hit and loop_detector.triggered(near, near_cnt)
                    and attempt_ledger.outcome_repeated(
                        attempt_ledger.get(tc.function.name, tc.function.arguments))):
                triggered.append((tc.function.name, near, near_cnt, tc.function.arguments or "{}"))
        name_cnt = loop_detector.observe_name(tc.function.name)
        if loop_detector.name_capped(tc.function.name, name_cnt):
            triggered.append((tc.function.name, f"name:{tc.function.name}", name_cnt, tc.function.arguments or "{}"))
    return triggered


#: Result fields that differ between runs of the same command without saying
#: anything new — comparing them would hide a repeat.
_VOLATILE_RESULT_FIELDS = ("duration_ms", "_hints")


def _result_key(result: str) -> str:
    """*result* with timing fields dropped, for same-result comparison."""
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        return result
    if not isinstance(parsed, dict) or not any(f in parsed for f in _VOLATILE_RESULT_FIELDS):
        return result
    for f in _VOLATILE_RESULT_FIELDS:
        parsed.pop(f, None)
    return json.dumps(parsed, sort_keys=True)


def flag_identical_repeats(tool_calls, results: list[str],
                           previous: dict[str, str]) -> tuple[list[str], list[str], dict[str, str]]:
    """Turn a call that repeats the previous round verbatim into an error.

    A call whose name, arguments AND result all equal a call from the previous
    round is the signature of an MoE router re-picking the same expert: the model
    re-emits what it just did, and handing it the same result again reinforces
    the choice until the turn deadloops. So the second identical call does not get
    its result back — it gets an error saying the repeat was aborted, which is new
    input the model must react to.

    *previous* maps call signature -> result key of the prior round. Returns
    ``(results, repeated_tool_names, this_round)``; pass *this_round* as
    *previous* next time. Only a result that differs breaks the chain, so a poll
    whose output changed (a build finishing) is never flagged.

    Edits need no exemption: a model edits and then tests in separate rounds, so
    a test re-run is compared against the edit round, never the earlier test.
    """
    from .loop_detector import LoopDetector

    out: list[str] = []
    repeated: list[str] = []
    this_round: dict[str, str] = {}
    for tc, result in zip(tool_calls, results):
        name = tc.function.name
        sig = LoopDetector.signature(name, tc.function.arguments)
        near = LoopDetector.near_signature(name, tc.function.arguments)
        key = _result_key(result)
        this_round[sig] = key
        if near:
            this_round[near] = key
        near_repeat = bool(near) and previous.get(near) == key
        if previous.get(sig) == key or (near_repeat and _failed(result)):
            repeated.append(name)
            how = ("the same arguments" if previous.get(sig) == key
                   else "the same command, spelled differently,")
            out.append(json.dumps({
                "error": (
                    f"identical call aborted: {name} was just called with {how} "
                    "and returned the same result. Repeating it cannot give "
                    "new information. Do something different — change the arguments, "
                    "use another tool, act on the result you already have, or tell the "
                    "user what is blocking you."
                ),
                "tool": name,
                "error_type": "IdenticalRepeat",
            }))
        elif near_repeat:
            # Differs only in numbers or quoting. A failing one is the same probe
            # re-spelled (above); one that worked can be `rm part2.txt` after
            # `rm part1.txt`, and calling that aborted would be false.
            out.append(_with_note(result, "a near-identical command returned the same result "
                                          "in the previous round"))
        else:
            out.append(result)
    return out, repeated, this_round


def _failed(result: str) -> bool:
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        return False
    return isinstance(parsed, dict) and bool(parsed.get("error") or parsed.get("returncode"))


def _with_note(result: str, note: str) -> str:
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        return json.dumps({**parsed, "note": note}) if "note" not in parsed else result
    return f"{result}\n[{note}]"


@contextmanager
def temperature_override(config, temperature: float | None, allow_lower: bool = False):
    """Sample one request at *temperature* if it is higher than the configured one
    (or any different value with *allow_lower* — token_watch cools a derailed call).

    Restores the previous value afterwards unless something else (model routing,
    failover) replaced it meanwhile — that newer value wins.
    """
    old = config.llm.temperature
    if temperature is None or (temperature <= float(old or 0.0) and not allow_lower):
        yield
        return
    config.llm.temperature = temperature
    try:
        yield
    finally:
        if config.llm.temperature == temperature:
            config.llm.temperature = old
