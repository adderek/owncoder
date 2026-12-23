from __future__ import annotations

import hashlib
import re
import logging
import re
from dataclasses import dataclass
from pathlib import Path

_HEX64_RE = re.compile(r"[0-9a-f]{64}")

from .matcher import (
    _count_lines, _find_exact, _find_loose_v2, _find_near_misses,
    _range_to_offsets, _candidate, _MAX_CANDIDATES,
)

logger = logging.getLogger(__name__)

_UNESCAPE_MAP = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


def _looks_double_escaped(s: str) -> bool:
    return "\\n" in s and "\n" not in s


def _unescape_model_json(s: str) -> str:
    return re.sub(r"\\([ntr\"\\])", lambda m: _UNESCAPE_MAP[m.group(1)], s)


def _structural_index(text: str, max_entries: int = 20, filename: str | None = None) -> list[dict]:
    """File outline: definitions and section banners with line numbers."""
    from agent.tools.files.outline import outline
    return outline(text, max_entries=max_entries, filename=filename)


def _adjust_replacement_indent(
    replacement: str, match_offset: int, original: str, anchor: str,
) -> tuple[str, bool]:
    """Auto-adjust replacement continuation-line indentation when anchor
    matched inside leading whitespace (substring match).

    E.g. anchor='class Foo:' matching inside '    class Foo:' (offset 4)
    means replacement's '\\n    def bar():' should become '\\n        def bar():'
    to preserve correct nesting.

    Returns (adjusted_replacement, was_adjusted).
    """
    if match_offset == 0:
        return replacement, False
    # The anchor's leading indentation is the whitespace between the start of its
    # line and the match — NOT the whole file prefix (original[:match_offset]),
    # which both made this never fire for real matches and, for an anchor near
    # the top of the file, injected the file's leading newlines into every
    # continuation line.
    line_start = original.rfind("\n", 0, match_offset) + 1
    prefix = original[line_start:match_offset]
    # Only adjust if the anchor began partway into a line's leading whitespace.
    if prefix and not prefix.strip():
        indent = prefix
        # Find every newline in replacement and increase indentation after it
        parts = replacement.split("\n")
        if len(parts) <= 1:
            return replacement, False
        # Don't adjust the first line (it's at the match position)
        adjusted = [parts[0]]
        for line in parts[1:]:
            # Add the leading indent before whatever whitespace is already there
            if line.strip():
                # Preserve any existing whitespace + add context indent
                adjusted.append(indent + line)
            else:
                adjusted.append(line)
        result = "\n".join(adjusted)
        if result != replacement:
            logger.info(
                "edit_file: auto-adjusted replacement indentation (+%d spaces) "
                "for %d continuation lines (anchor matched inside leading whitespace)",
                len(indent), len(parts) - 1,
            )
            return result, True
    return replacement, False


@dataclass
class _ValidatedChunk:
    chunk_index: int
    path: str
    fpath: Path
    original: str
    start: int
    end: int
    replacement: str
    removed_lines: int
    added_lines: int
    auto_unescaped: bool = False
    indent_adjusted: bool = False


def _validate_chunk(
    idx: int,
    chunk: dict,
    file_cache: dict[str, tuple[Path, str]],
    resolve_fn,
    edit_cfg,
    match_override: str | None,
) -> tuple[_ValidatedChunk | None, dict | None]:
    from agent.tools.rules import get_rules

    def err(kind: str, detail: str, **extra) -> dict:
        return {"chunk_index": idx, "kind": kind, "detail": detail, **extra}

    for field_name in ("path", "anchor", "replacement"):
        if field_name not in chunk:
            return None, err("bad_input", f"missing required field: {field_name}")

    path = chunk["path"]
    anchor = chunk["anchor"]
    replacement = chunk["replacement"]

    if (
        not isinstance(path, str)
        or not isinstance(anchor, str)
        or not isinstance(replacement, str)
    ):
        return None, err("bad_input", "path/anchor/replacement must be strings")
    if not anchor:
        return None, err("bad_input", "anchor must be non-empty")

    try:
        fpath = resolve_fn(path)
    except ValueError as e:
        return None, err("bad_input", str(e))

    rules = get_rules()
    from agent.tools.files.paths import _rel_path
    rel = _rel_path(fpath)

    allowed, msg = rules.check_write(rel)
    if not allowed:
        return None, err("readonly", msg or f"cannot write: {path}")

    if not fpath.exists():
        return None, err("file_not_found", f"file does not exist: {path}")

    if path in file_cache:
        _, original = file_cache[path]
    else:
        from agent.tools.files.paths import NotUtf8Error, _read_text
        try:
            original = _read_text(fpath)
        except NotUtf8Error as e:
            return None, err("not_utf8", str(e))
        file_cache[path] = (fpath, original)

    # The pin is checked against the very bytes this chunk is validated against,
    # so a mismatch is refused before any chunk of this call is applied.
    from agent.core import revisions
    rev_error = revisions.check(path, fpath, chunk.get("expect_rev"), content=original)
    if rev_error is not None:
        return None, err("rev_mismatch", rev_error["error"],
                         **{k: v for k, v in rev_error.items()
                            if k not in ("error", "kind", "path")})

    total_lines = original.count("\n") + (0 if original.endswith("\n") else 1)
    if not original:
        total_lines = 0

    anchor_lines = _count_lines(anchor)
    repl_lines = _count_lines(replacement)
    cap = edit_cfg.max_chunk_lines
    if cap > 0 and (anchor_lines > cap or repl_lines > cap):
        return None, err(
            "chunk_too_large",
            f"anchor={anchor_lines} replacement={repl_lines} lines exceeds max_chunk_lines={cap}",
            anchor_lines=anchor_lines,
            replacement_lines=repl_lines,
            limit=cap,
        )
    frac = edit_cfg.max_file_fraction
    if frac > 0 and total_lines >= 20:
        if anchor_lines / total_lines > frac:
            return None, err(
                "fraction_exceeded",
                f"anchor spans {anchor_lines}/{total_lines} lines (> {frac:.0%}); refusing whole-file replace",
                anchor_lines=anchor_lines,
                total_lines=total_lines,
                limit=frac,
            )

    sha = chunk.get("anchor_sha256")
    if sha:
        # Optional self-check. A weak model fills it with whatever the schema
        # looked like to it ("sha256:placeholder" was observed) and then retries
        # the same call: say what to do, not only what is wrong.
        given = str(sha).strip().lower()
        if given.startswith("sha256:"):
            given = given[7:]
        actual = hashlib.sha256(anchor.encode("utf-8")).hexdigest()
        if not _HEX64_RE.fullmatch(given):
            return None, err("bad_input",
                             f"anchor_sha256={sha!r} is not a 64-character hex sha256",
                             fix="omit anchor_sha256 (it is an optional self-check) and retry",
                             actual=actual)
        if actual != given:
            return None, err("anchor_sha_mismatch",
                             "anchor_sha256 does not match the anchor you provided",
                             expected=given, actual=actual,
                             fix="omit anchor_sha256, or re-read the file and hash the exact "
                                 "anchor text you are sending")

    tol = max(0, edit_cfg.line_delta_tolerance)
    if "expect_removed" in chunk and chunk["expect_removed"] is not None:
        try:
            exp = int(chunk["expect_removed"])
        except (TypeError, ValueError):
            return None, err("bad_input", "expect_removed must be int")
        if abs(exp - anchor_lines) > tol:
            return None, err("delta_exceeds_tolerance",
                             f"expect_removed={exp} but anchor has {anchor_lines} lines (tolerance ±{tol})",
                             expected=exp, actual=anchor_lines, tolerance=tol,
                             fix=f"the anchor and replacement themselves were not checked — set "
                                 f"expect_removed={anchor_lines} or omit it, and resend the same chunk")
    if "expect_added" in chunk and chunk["expect_added"] is not None:
        try:
            exp = int(chunk["expect_added"])
        except (TypeError, ValueError):
            return None, err("bad_input", "expect_added must be int")
        if abs(exp - repl_lines) > tol:
            return None, err("delta_exceeds_tolerance",
                             f"expect_added={exp} but replacement has {repl_lines} lines (tolerance ±{tol})",
                             expected=exp, actual=repl_lines, tolerance=tol,
                             fix=f"the anchor and replacement themselves were not checked — set "
                                 f"expect_added={repl_lines} or omit it, and resend the same chunk")

    lo, hi = 0, len(original)
    if chunk.get("range_hint") is not None:
        rh = chunk["range_hint"]
        if (
            not isinstance(rh, (list, tuple))
            or len(rh) != 2
            or not all(isinstance(x, int) for x in rh)
        ):
            return None, err("range_hint_invalid", "range_hint must be [int, int]")
        sl, el = rh
        if sl < 1 or el < sl or el > max(total_lines, 1):
            return None, err("range_hint_invalid", f"range_hint [{sl}, {el}] invalid for file with {total_lines} lines", total_lines=total_lines)
        lo, hi = _range_to_offsets(original, sl, el)

    mode = (match_override or edit_cfg.match or "exact").lower()
    if mode == "model":
        mode = "exact"

    spans = _find_exact(original, anchor, lo, hi)
    match_mode = "exact"
    if not spans and mode == "loose":
        spans = _find_loose_v2(original, anchor, lo, hi)
        match_mode = "loose"

    auto_unescaped = False
    if not spans and _looks_double_escaped(anchor):
        unescaped_anchor = _unescape_model_json(anchor)
        unescaped_replacement = _unescape_model_json(replacement)
        unescaped_spans = _find_exact(original, unescaped_anchor, lo, hi)
        if not unescaped_spans and mode == "loose":
            unescaped_spans = _find_loose_v2(original, unescaped_anchor, lo, hi)
        if unescaped_spans:
            logger.warning(
                "edit_file: auto-unescaped double-encoded anchor in %s (chunk %d); "
                "model likely emitted literal \\\\n instead of newlines",
                path, idx,
            )
            anchor = unescaped_anchor
            replacement = unescaped_replacement
            anchor_lines = _count_lines(anchor)
            repl_lines = _count_lines(replacement)
            spans = unescaped_spans
            match_mode = "exact"
            auto_unescaped = True

    if not spans:
        fuzzy = _find_loose_v2(original, anchor, lo, hi)
        near_miss = False
        if not fuzzy:
            # Typo'd / lightly-drifted anchor: report the closest real text so
            # the next call can quote it, instead of a blind re-read.
            fuzzy = _find_near_misses(original, anchor, lo, hi)
            near_miss = bool(fuzzy)
        candidates = [_candidate(original, s, e, i) for i, (s, e) in enumerate(fuzzy[:_MAX_CANDIDATES])] if fuzzy else []
        structure = _structural_index(original, filename=path)
        detail = (
            "anchor not present in file (exact search%s). Re-read the file and re-quote."
            % (" + loose fallback" if mode == "loose" else "")
        )
        try:
            from agent.core.preload import stale_hint
            detail += stale_hint(path, original)
        except Exception:
            pass
        if near_miss:
            detail += (
                " Similar text exists — see fuzzy_candidates and re-quote one of them exactly."
            )
        if not candidates and structure:
            detail += " File contains: " + ", ".join(
                f"{s['kind']} {s['name']} (line {s['line']})" for s in structure if s['kind'] != '...'
            )
            if len(structure) > 15:
                detail += " Use search_files('def ', path='...') to find the right method."
        return None, err(
            "anchor_not_found",
            detail,
            fuzzy_candidates=candidates,
            file_structure=structure,
        )
    if len(spans) > 1:
        cands = [_candidate(original, s, e, i) for i, (s, e) in enumerate(spans[:_MAX_CANDIDATES])]
        return None, err("anchor_ambiguous", f"anchor matched {len(spans)} locations; add range_hint or extend anchor for uniqueness", match_count=len(spans), candidates=cands)

    s, e = spans[0]
    replacement, indent_adjusted = _adjust_replacement_indent(replacement, s, original, anchor)
    if indent_adjusted:
        repl_lines = _count_lines(replacement)
    return _ValidatedChunk(
        chunk_index=idx,
        path=path,
        fpath=fpath,
        original=original,
        start=s,
        end=e,
        replacement=replacement,
        removed_lines=anchor_lines,
        added_lines=repl_lines,
        auto_unescaped=auto_unescaped,
        indent_adjusted=indent_adjusted,
    ), None
