from __future__ import annotations

from agent.security import runner
from agent.tools.rules import get_rules
from .paths import one_edit_at_a_time, _resolve, _rel_path, _working_dir, _undo_stack, _log_edit, NotUtf8Error, _read_text, _write_text


# Original and diff arrive on stdin, one after the other: the sandbox does not see
# the host's temp files. -u: unified only, else GNU patch also accepts ed scripts.
_PATCH_SH = (
    'd=$(mktemp -d) || exit 2; trap \'rm -rf "$d"\' EXIT; '
    'head -c "$1" >"$d/old" && cat >"$d/diff" || exit 2; '
    'patch -u -s -r - -o "$d/new" "$d/old" "$d/diff" >/dev/null || exit 1; '
    'cat "$d/new"'
)


def _apply_unified_diff(original: str, patch: str) -> str:
    size = len(original.encode("utf-8"))
    r = runner.run_helper(["sh", "-c", _PATCH_SH, "patch", str(size)],
                          stdin=original + patch, timeout=15)
    if r.timed_out:
        raise RuntimeError("patch timed out")
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "patch dry-run failed")
    return r.stdout


@one_edit_at_a_time
def patch_file(path: str, unified_diff: str, expect_rev: str | None = None) -> dict:
    from agent.core import revisions

    fpath = _resolve(path)

    rules = get_rules()
    rel = _rel_path(fpath)
    allowed, msg = rules.check_write(rel)
    if not allowed:
        return {"error": msg or f"Cannot write to: {path}"}
    lines_ok, lines_msg = rules.check_patch_lines(unified_diff)
    if not lines_ok:
        return {"error": lines_msg}
    if rules.config.dry_run:
        return {"dry_run": True, "path": path, "would_patch": f"{unified_diff.count(chr(10)) + 1} lines"}

    if not fpath.exists():
        return {"error": f"File not found: {path}"}

    try:
        original = _read_text(fpath)
    except NotUtf8Error as e:
        return {"error": str(e), "path": path}
    # Hash what we are about to patch, not a second read of the same file.
    rev_error = revisions.check(path, fpath, expect_rev, content=original)
    if rev_error is not None:
        _log_edit("patch_file", path, "rev_mismatch", expect_rev=expect_rev)
        return rev_error
    _undo_stack[path] = original

    try:
        patched = _apply_unified_diff(original, unified_diff)
    except Exception as e:
        error_msg = str(e)
        if "patch dry-run failed" in error_msg:
            error_msg = "The provided unified diff does not match the file content (dry-run failed). Check your hunk headers, line numbers, and context lines."
        elif "malformed patch" in error_msg:
            error_msg = "The provided diff is malformed. Ensure it is a valid unified diff with correct hunk headers (@@ -L,C +L,C @@)."
        return {"error": f"Patch failed: {error_msg}"}

    _write_text(fpath, patched)
    _log_edit("patch_file", path, "ok", expect_rev=expect_rev)
    return {"ok": path}
