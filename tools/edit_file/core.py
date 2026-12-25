from __future__ import annotations

import shlex
from pathlib import Path

from agent.tools.files.paths import one_edit_at_a_time
from agent.tools.rules import get_rules
from .validator import _ValidatedChunk, _validate_chunk
from .schema import _build_schema, _register_edit_file  # noqa: F401

_POST_CHECK_OUTPUT_CAP = 2000


def _run_post_check(cmd_template: str, fpath: Path, timeout: int) -> dict:
    """Run the configured post-edit check for a single file.

    Substitutes {file} with the absolute path, clips combined output to
    _POST_CHECK_OUTPUT_CAP chars. Never raises — timeout/launch failure are
    reported as part of the result, not propagated (a broken check command
    must not fail the edit that already succeeded). Runs in the shell-tool
    sandbox: the checker reads the agent-written file and project config.
    """
    from agent.security import runner
    cmd = cmd_template.replace("{file}", str(fpath))
    try:
        args = shlex.split(cmd)
    except ValueError as e:
        return {"error": f"post_check_cmd parse error: {e}"}
    if not args:
        return {"error": "post_check_cmd is empty"}
    try:
        proc = runner.run(args, timeout=timeout,
                          network=runner.config_network(get_rules().config))
    except (OSError, ValueError, runner.SandboxUnavailable) as e:
        return {"error": f"post_check failed to launch: {e}"}
    if proc.timed_out:
        return {"error": f"post_check timed out after {timeout}s"}
    output = (proc.stdout or "") + (proc.stderr or "")
    if len(output) > _POST_CHECK_OUTPUT_CAP:
        output = output[:_POST_CHECK_OUTPUT_CAP] + "\n…[clipped]…"
    return {"exit_code": proc.returncode, "output": output.strip()}


_CURRENT_CONTEXT_LINES = 3


def _current_view(content: str, vs: list, context: int = _CURRENT_CONTEXT_LINES) -> str:
    """Numbered text of the file AFTER the edit: whole when small, else the
    lines around each applied chunk.

    Without it the only full copy of the file in context is one from before the
    edit — an earlier read or the session-start snapshot — and the next anchor
    gets quoted from that (eval add-function: 13 edits alternating between old
    and new text).
    """
    from agent.tools.files.read import _read_limits, _window
    lines = content.splitlines()
    max_lines, max_chars = _read_limits()[:2]
    if len(lines) <= max_lines and len(content) <= max_chars:
        return _window(lines, 0, len(lines), max_chars)[1]

    spans: list[tuple[int, int]] = []
    delta = 0
    for v in sorted(vs, key=lambda c: c.start):
        first = content.count("\n", 0, v.start + delta)          # 0-based line
        rep = v.replacement
        n = max(1, rep.count("\n") + (0 if not rep or rep.endswith("\n") else 1))
        spans.append((max(0, first - context), min(len(lines), first + n + context)))
        delta += len(rep) - (v.end - v.start)
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    parts: list[str] = []
    budget = max_chars
    for s, e in merged:
        if budget <= 0:
            break
        text = _window(lines, s, e, budget)[1]
        parts.append(text)
        budget -= len(text)
    return "\n...\n".join(parts)


@one_edit_at_a_time
def edit_file(
    chunks: list[dict] | None = None,
    path: str | None = None,
    anchor: str | None = None,
    replacement: str | None = None,
    match_mode: str | None = None,
    on_chunk_fail: str | None = None,
    expect_rev: str | None = None,
) -> dict:
    from agent.tools.files import _resolve, _log_edit, _undo_stack
    from agent.tools.files.paths import _write_text

    rules = get_rules()
    ec = rules.config.edit

    # Accept flat path+anchor+replacement as alternative to chunks
    if not chunks and path and anchor and replacement is not None:
        chunks = [{"path": path, "anchor": anchor, "replacement": replacement}]

    # Detect empty/missing args — models often call edit_file({}) for new files
    if not isinstance(chunks, list) or not chunks:
        return {
            "error": "empty_args",
            "hint": "edit_file modifies EXISTING files. To CREATE a new file use write_file(path, content). "
                    "edit_file requires one or more anchored edits: "
                    "chunks=[{'path': '...', 'anchor': '...', 'replacement': '...'}] "
                    "or flat path + anchor + replacement.",
        }
    
    # A top-level expect_rev is the default for chunks that do not carry one:
    # the common case is several chunks in one file, all pinned to one revision.
    if expect_rev is not None:
        for ch in chunks:
            if isinstance(ch, dict):
                ch.setdefault("expect_rev", expect_rev)

    # Apply top-level range_hint into chunks that lack one.
    # (path and replacement are now explicit params, handled by the flat-args path above)
    # range_hint is left for a future signature expansion.
    top_range_hint = None  # placeholder for future kwargs.pop("range_hint", None)

    attempted_paths = list(
        set(ch.get("path") for ch in chunks if isinstance(ch, dict) and "path" in ch)
    )

    match_override = match_mode if ec.match == "model" else None
    fail_mode = on_chunk_fail if ec.on_chunk_fail == "model" else None
    fail_mode = (fail_mode or ec.on_chunk_fail or "abort").lower()
    if fail_mode not in ("abort", "skip"):
        fail_mode = "abort"

    file_cache: dict[str, tuple[Path, str]] = {}
    validated: list[_ValidatedChunk] = []
    errors: list[dict] = []

    for i, ch in enumerate(chunks):
        if not isinstance(ch, dict):
            errors.append({"chunk_index": i, "kind": "bad_input", "detail": "chunk must be an object"})
            continue
        v, e = _validate_chunk(i, ch, file_cache, _resolve, ec, match_override)
        if e is not None:
            errors.append(e)
        else:
            validated.append(v)  # type: ignore[arg-type]

    by_file: dict[str, list[_ValidatedChunk]] = {}
    for v in validated:
        by_file.setdefault(v.path, []).append(v)
    overlap_indices: set[int] = set()
    for path, vs in by_file.items():
        vs_sorted = sorted(vs, key=lambda c: c.start)
        # Compare each chunk against the last *kept* chunk's end, not merely its
        # immediate predecessor: a wide chunk A can overlap a later chunk C while
        # a small chunk B between them (B.end < C.start) does not — comparing
        # only adjacent pairs would drop B and silently apply A and C with
        # overlapping ranges (corruption in skip mode).
        last_kept: _ValidatedChunk | None = None
        for c in vs_sorted:
            if last_kept is not None and c.start < last_kept.end:
                errors.append({
                    "chunk_index": c.chunk_index,
                    "kind": "chunks_overlap",
                    "detail": f"chunk {c.chunk_index} overlaps chunk {last_kept.chunk_index} in {path}",
                    "overlaps_with": last_kept.chunk_index,
                })
                overlap_indices.add(c.chunk_index)
            else:
                last_kept = c
    if overlap_indices:
        validated = [v for v in validated if v.chunk_index not in overlap_indices]

    if errors and fail_mode == "abort":
        _log_edit("edit_file", "<multi>", "atomic_rollback", chunk_count=len(chunks), paths=attempted_paths, error_kinds=[e["kind"] for e in errors])
        return {"error": "atomic_rollback", "errors": errors}

    applied: list[dict] = []
    post_checks: dict[str, dict] = {}
    current: dict[str, str] = {}
    syntax_errors: dict[str, str] = {}
    by_file2: dict[str, list[_ValidatedChunk]] = {}
    for v in validated:
        by_file2.setdefault(v.path, []).append(v)

    for path, vs in by_file2.items():
        vs_sorted = sorted(vs, key=lambda c: c.start, reverse=True)
        fpath = vs_sorted[0].fpath
        content = vs_sorted[0].original
        _undo_stack[path] = content
        for v in vs_sorted:
            content = content[: v.start] + v.replacement + content[v.end :]
            entry: dict = {"path": path, "chunk_index": v.chunk_index, "removed_lines": v.removed_lines, "added_lines": v.added_lines}
            if v.auto_unescaped:
                entry["auto_unescaped"] = True
            applied.append(entry)
        size_ok, size_msg = rules.check_write_size(content)
        if not size_ok:
            errors.append({"chunk_index": vs[0].chunk_index, "kind": "write_size_exceeded", "detail": size_msg or "write size limit exceeded", "path": path})
            applied = [a for a in applied if a["path"] != path]
            del _undo_stack[path]
            continue
        if rules.config.dry_run:
            continue
        _write_text(fpath, content)
        try:
            current[path] = _current_view(content, vs)
        except Exception:
            pass
        # Same check write_file makes. Without it an edit that broke the
        # indentation reported ok and the agent learned of it only from pytest.
        # Only an error this edit introduced: a file that did not parse before
        # is not the edit's fault, and flagging it would fail every step of a fix.
        if fpath.suffix == ".py":
            import ast
            try:
                ast.parse(vs_sorted[0].original)
            except SyntaxError:
                pass
            else:
                try:
                    ast.parse(content)
                except SyntaxError as e:
                    syntax_errors[path] = str(e)
        _log_edit("edit_file", path, "ok",
                  expect_rev=next((c.get("expect_rev") for c in chunks
                                   if isinstance(c, dict) and c.get("path") == path
                                   and c.get("expect_rev")), None))
        if ec.post_check_cmd:
            post_checks[path] = _run_post_check(ec.post_check_cmd, fpath, ec.post_check_timeout)

    outcome = "ok" if not errors else "skip_partial"
    if errors:
        _log_edit("edit_file", "<multi>", outcome, chunk_count=len(chunks), paths=attempted_paths, applied=len(applied), error_kinds=[e["kind"] for e in errors])

    result: dict = {"ok": True, "applied": applied}
    if errors:
        result["skipped"] = errors
        result["outcome"] = "skip_partial"
    if rules.config.dry_run:
        result["dry_run"] = True
    if post_checks:
        result["post_check"] = post_checks
    if current:
        # The file as it is now — quote the next anchor from here.
        result["current"] = current
    if syntax_errors:
        # Applied and written, so `applied`/`current` stay: the broken lines are
        # what the agent needs to see to fix them.
        del result["ok"]
        result["error"] = "File edited but has syntax error: " + "; ".join(
            f"{p}: {e}" for p, e in syntax_errors.items()) + ". Use undo_file to revert."
    try:
        from agent.core.preload import mark_edited
        notes = [n for n in (mark_edited(p) for p in sorted({a["path"] for a in applied})) if n]
        if notes:
            result["note"] = " ".join(notes)
    except Exception:
        pass
    return result
