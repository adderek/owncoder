"""Widget and message class factory for the Textual TUI.

All classes capture ``t`` (theme) and ``_escape`` from the enclosing scope via
the builder function, so they cannot be module-level.  Call
``build_widget_classes(t)`` once inside ``_build_textual_app`` and
destructure the returned namespace.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from agent.security import host_git as _hg

if TYPE_CHECKING:
    pass


# ── module-level widgets (no theme dependency) ────────────────────────────────

def _build_spinner_widget():
    from textual.widgets import Static

    class SpinnerWidget(Static):
        """Single-character animated spinner. Replaces Textual's LoadingIndicator.

        Characters may be 1 or 2 columns wide; always rendered with a trailing
        space so the next character is not partially overwritten.
        """

        def __init__(self, frames: list[str], **kwargs):
            super().__init__("", **kwargs)
            self._frames = frames if frames else ["⠋"]
            self._idx = 0

        def on_mount(self) -> None:
            self.set_interval(0.1, self._tick)

        def _tick(self) -> None:
            frame = self._frames[self._idx % len(self._frames)]
            self._idx += 1
            self.update(f"{frame} ")

    return SpinnerWidget


try:
    SpinnerWidget = _build_spinner_widget()
except Exception:
    SpinnerWidget = None  # type: ignore[assignment,misc]


def build_widget_classes(t) -> SimpleNamespace:
    """Return a SimpleNamespace of all widget/message classes.

    ``t`` is the theme object whose attributes are Rich color/style strings.
    Classes reference it by closure so the theme is baked in at construction time.
    """
    from textual.widgets import Static, RichLog, TextArea
    from textual.message import Message
    from rich.markup import escape as _escape
    from rich.markdown import Markdown

    def _short_model(name: str, maxlen: int = 22) -> str:
        """Trim provider prefixes / long ids for the compact status bar.

        "Qwen/Qwen2.5-Coder-32B" → "Qwen2.5-Coder-32B"; over-long tails clipped.
        """
        if not name:
            return "?"
        short = name.rsplit("/", 1)[-1]
        return short[: maxlen - 1] + "…" if len(short) > maxlen else short

    from agent.ui.textual_markup import escape as _tesc
    from agent.ui.textual_events import build_event_classes
    from agent.ui.render import (
        _CTX_SEGMENT_COLORS, _CTX_SEGMENT_LABELS,
        _OUT_SEGMENT_COLORS, _OUT_SEGMENT_LABELS,
        _labeled_bar_segment,
        _delatex,
    )
    from agent.ui.slash import _match_commands

    # Build event classes first so JumpToTurn is available to view mixins below.
    _events = build_event_classes()
    JumpToTurn = _events.JumpToTurn
    ExpandTurn = _events.ExpandTurn

    # ── helpers ───────────────────────────────────────────────────────────────

    def _one_line(text: str, limit: int = 160, wrap: bool = False) -> str:
        text = (text or "").strip()
        if not wrap:
            text = text.replace("\n", " ")
            if len(text) > limit:
                text = text[: limit - 1] + "…"
        return text

    def _side_log(session_dir, name: str) -> list[dict]:
        """Records of a session's side log, sealed (vault mode) or not."""
        from pathlib import Path
        from agent.security import vault
        return [r for r in vault.iter_jsonl(Path(session_dir) / name) if isinstance(r, dict)]

    def _dedup_files(a_data: dict) -> list:
        """Files changed in this turn, as core.changeset.FileChange objects.

        Reads through changeset.from_a_data, which prefers the record's own
        ``changeset`` key (exact per-file diff, foreign-edit flags) and falls
        back to the legacy ``modified_files`` list (old sessions have only
        that) — deduping by path itself. Both the turn-detail render and its
        click handler must call this and get the SAME order so button
        indices stay aligned, which from_a_data already guarantees."""
        from agent.core.changeset import from_a_data
        return from_a_data(a_data or {}).files

    # ── bars ─────────────────────────────────────────────────────────────────

    class TokenBar(Static):
        """Full-width context-usage bar.

        Renders current usage as filled blocks. Overlays two markers:
          * compaction threshold (where auto-compaction fires)
          * peak usage observed in the most recent agent round
        """

        def __init__(self, ctx_window: int, compact_frac: float = 0.75, **kwargs):
            super().__init__("", **kwargs)
            self._ctx = ctx_window
            self._compact_frac = compact_frac
            self._used = 0
            self._peak = 0

        def update_tokens(self, used: int, peak: int = 0, compact_frac: float | None = None, ctx_window: int | None = None) -> None:
            self._used = used
            self._peak = peak
            if compact_frac is not None:
                self._compact_frac = compact_frac
            if ctx_window is not None:
                self._ctx = ctx_window
            self._redraw()

        def on_resize(self, _event) -> None:
            self._redraw()

        def on_mouse_move(self, event) -> None:
            self.tooltip = self._tooltip_at(event.x)

        def _bar_geometry(self) -> tuple[int, int, int]:
            """Return (label_len, bar_start, bar_len) for current width."""
            ctx = max(1, self._ctx)
            used = max(0, self._used)
            width = int(getattr(self.size, "width", 0) or 0)
            if width < 20:
                width = 80
            label = f"tokens: {used:,}/{ctx:,}"
            bar_len = max(10, width - len(label) - 2)
            return len(label), len(label) + 1, bar_len

        def hover_data_at(self, x_fraction: float) -> dict:
            """Return structured hover data for x_fraction in [0,1]. HTML-UI ready."""
            ctx = max(1, self._ctx)
            used = max(0, self._used)
            peak = max(0, self._peak)
            compact_frac = max(0.0, min(1.0, self._compact_frac))
            compact_tokens = int(compact_frac * ctx)
            _, bar_start_col, bar_len = self._bar_geometry()
            # x_fraction maps to bar position after label
            bar_frac = x_fraction  # caller maps raw x to fraction
            peak_frac = min(1.0, peak / ctx) if peak > 0 else -1.0
            compact_bar_frac = compact_frac
            peak_tol = 1.5 / max(1, bar_len)
            compact_tol = 1.5 / max(1, bar_len)
            if peak_frac >= 0 and abs(bar_frac - peak_frac) <= peak_tol:
                return {"type": "marker", "name": "peak", "tokens": peak,
                        "pct": peak / ctx * 100, "label": f"Peak this round: {peak:,} ({peak/ctx*100:.1f}%)"}
            if abs(bar_frac - compact_bar_frac) <= compact_tol:
                return {"type": "marker", "name": "compaction_threshold",
                        "tokens": compact_tokens, "pct": compact_frac * 100,
                        "label": f"Compaction threshold: {compact_frac*100:.0f}% ({compact_tokens:,} tokens)"}
            if bar_frac <= used / ctx:
                free = ctx - used
                return {"type": "fill", "tokens": used, "pct": used / ctx * 100,
                        "free": free, "label": f"Used: {used:,} / {ctx:,}  ({used/ctx*100:.1f}%)  free: {free:,}"}
            free = ctx - used
            return {"type": "empty", "tokens": free, "pct": free / ctx * 100,
                    "label": f"Free: {free:,} ({free/ctx*100:.1f}%)  used: {used:,}/{ctx:,}"}

        def _tooltip_at(self, x: int) -> str:
            _, bar_start, bar_len = self._bar_geometry()
            bar_x = x - bar_start
            bar_frac = max(0.0, min(1.0, bar_x / max(1, bar_len)))
            return self.hover_data_at(bar_frac)["label"]

        def _redraw(self) -> None:
            ctx = max(1, self._ctx)
            used = max(0, self._used)
            peak = max(0, self._peak)
            width = int(getattr(self.size, "width", 0) or 0)
            if width < 20:
                width = 80
            label = f"tokens: {used:,}/{ctx:,}"
            bar_len = max(10, width - len(label) - 2)
            used_frac = min(1.0, used / ctx)
            peak_frac = min(1.0, peak / ctx) if peak > 0 else 0.0
            compact_frac = max(0.0, min(1.0, self._compact_frac))
            used_cells = int(round(used_frac * bar_len))
            peak_cell = int(round(peak_frac * bar_len)) if peak_frac > 0 else -1
            compact_cell = int(round(compact_frac * bar_len))
            if peak_cell >= bar_len:
                peak_cell = bar_len - 1
            if compact_cell >= bar_len:
                compact_cell = bar_len - 1
            if used_frac > 0.85:
                fill_rgb = "rgb(198,40,40)"
            elif used_frac > 0.65:
                fill_rgb = "rgb(249,168,37)"
            else:
                fill_rgb = "rgb(56,142,60)"
            empty_rgb = "rgb(30,30,30)"
            peak_rgb  = "rgb(186,85,211)"
            thresh_rgb = "rgb(198,40,40)"
            parts = []
            for i in range(bar_len):
                is_filled = i < used_cells
                bg = fill_rgb if is_filled else empty_rgb
                if i == peak_cell and peak_cell >= 0:
                    parts.append(f"[bold {peak_rgb} on {bg}]▕[/]")
                elif i == compact_cell:
                    parts.append(f"[bold {thresh_rgb} on {bg}]🞀[/]")
                elif is_filled:
                    parts.append(f"[{fill_rgb} on {fill_rgb}]█[/]")
                else:
                    parts.append(f"[rgb(70,70,70) on {empty_rgb}] [/]")
            self.update(f"{label} {''.join(parts)}")

    class ContextBreakdownBar(Static):
        """One-line segmented bar showing how the context window is filled."""

        def __init__(self, ctx_window: int, **kwargs):
            super().__init__("", **kwargs)
            self._ctx = ctx_window
            self._segments: list[dict] = []

        def set_segments(self, segments: list[dict], ctx_window: int | None = None) -> None:
            self._segments = list(segments)
            if ctx_window is not None:
                self._ctx = ctx_window
            self._redraw()

        def on_resize(self, _event) -> None:
            self._redraw()

        def on_mouse_move(self, event) -> None:
            self.tooltip = self._tooltip_at(event.x)

        def hover_data_at(self, x_fraction: float) -> dict:
            """Return structured hover data for x_fraction in [0,1]. HTML-UI ready."""
            ctx = max(1, self._ctx)
            total_used = sum(max(0, s.get("tokens", 0)) for s in self._segments)
            if total_used <= 0:
                return {"type": "empty", "label": f"Context empty  (window: {ctx:,})"}
            cumulative = 0.0
            for seg in self._segments:
                tok = max(0, seg.get("tokens", 0))
                seg_frac = tok / total_used
                cumulative += seg_frac
                if x_fraction <= cumulative:
                    pct = tok / ctx * 100
                    return {"type": "segment", "label_key": seg["label"],
                            "tokens": tok, "pct": pct,
                            "label": f"{seg['label']}: {tok:,} ({pct:.1f}% of ctx)"}
            free = ctx - total_used
            return {"type": "free", "tokens": free, "pct": free / ctx * 100,
                    "label": f"Free: {free:,} ({free/ctx*100:.1f}%)"}

        def _tooltip_at(self, x: int) -> str:
            ctx = max(1, self._ctx)
            total_used = sum(max(0, s.get("tokens", 0)) for s in self._segments)
            width = int(getattr(self.size, "width", 0) or 0)
            if width < 20:
                width = 80
            label = f"ctx: {total_used:,}/{ctx:,}"
            bar_start = len(label) + 1
            bar_len = max(10, width - len(label) - 2)
            bar_x = x - bar_start
            bar_frac = max(0.0, min(1.0, bar_x / max(1, bar_len)))
            return self.hover_data_at(bar_frac)["label"]

        def _redraw(self) -> None:
            ctx = max(1, self._ctx)
            width = int(getattr(self.size, "width", 0) or 0)
            if width < 20:
                width = 80
            total_used = sum(max(0, s.get("tokens", 0)) for s in self._segments)
            label = f"ctx: {total_used:,}/{ctx:,}"
            bar_len = max(10, width - len(label) - 2)

            if total_used <= 0:
                self.update(f"{label} [dim]{'░' * bar_len}[/dim]")
                return

            cells = []
            remaining = bar_len
            for seg in self._segments:
                tok = max(0, seg.get("tokens", 0))
                raw = tok / total_used * bar_len
                n = int(raw)
                if tok > 0 and n == 0 and remaining > 0:
                    n = 1
                if n > remaining:
                    n = remaining
                remaining -= n
                cells.append(n)

            parts = []
            for seg, n in zip(self._segments, cells):
                if n <= 0:
                    continue
                color = _CTX_SEGMENT_COLORS.get(seg["label"], "rgb(128,128,128)")
                short = _CTX_SEGMENT_LABELS.get(seg["label"], seg["label"])
                parts.append(_labeled_bar_segment(short, n, color))
            if remaining > 0:
                parts.append(f"[dim]{'░' * remaining}[/dim]")
            self.update(f"{label} {''.join(parts)}")

    class OutputBreakdownBar(Static):
        """One-line segmented bar showing how model output tokens were spent."""

        def __init__(self, **kwargs):
            super().__init__("", **kwargs)
            self._segments: list[dict] = []
            self._scope_label = "out"

        def set_segments(self, segments: list[dict], scope_label: str = "out") -> None:
            self._segments = list(segments)
            self._scope_label = scope_label
            self._redraw()

        def on_resize(self, _event) -> None:
            self._redraw()

        def on_mouse_move(self, event) -> None:
            self.tooltip = self._tooltip_at(event.x)

        def hover_data_at(self, x_fraction: float) -> dict:
            """Return structured hover data for x_fraction in [0,1]. HTML-UI ready."""
            total = sum(max(0, s.get("tokens", 0)) for s in self._segments)
            if total <= 0:
                return {"type": "empty", "label": "No output yet"}
            cumulative = 0.0
            for seg in self._segments:
                tok = max(0, seg.get("tokens", 0))
                cumulative += tok / total
                if x_fraction <= cumulative:
                    pct = tok / total * 100
                    return {"type": "segment", "label_key": seg["label"],
                            "tokens": tok, "pct": pct,
                            "label": f"{seg['label']}: {tok:,} ({pct:.1f}%)"}
            return {"type": "empty", "label": "No output"}

        def _tooltip_at(self, x: int) -> str:
            total = sum(max(0, s.get("tokens", 0)) for s in self._segments)
            width = int(getattr(self.size, "width", 0) or 0)
            if width < 20:
                width = 80
            label = f"{self._scope_label}: {total:,}"
            bar_start = len(label) + 1
            bar_len = max(10, width - len(label) - 2)
            bar_x = x - bar_start
            bar_frac = max(0.0, min(1.0, bar_x / max(1, bar_len)))
            return self.hover_data_at(bar_frac)["label"]

        def _redraw(self) -> None:
            width = int(getattr(self.size, "width", 0) or 0)
            if width < 20:
                width = 80
            total = sum(max(0, s.get("tokens", 0)) for s in self._segments)
            label = f"{self._scope_label}: {total:,}"
            bar_len = max(10, width - len(label) - 2)
            if total <= 0:
                self.update(f"{label} [dim]{'░' * bar_len}[/dim]")
                return

            cells = []
            remaining = bar_len
            for seg in self._segments:
                tok = max(0, seg.get("tokens", 0))
                raw = tok / total * bar_len
                n = int(raw)
                if tok > 0 and n == 0 and remaining > 0:
                    n = 1
                if n > remaining:
                    n = remaining
                remaining -= n
                cells.append(n)

            parts = []
            for seg, n in zip(self._segments, cells):
                if n <= 0:
                    continue
                color = _OUT_SEGMENT_COLORS.get(seg["label"], "rgb(128,128,128)")
                short = _OUT_SEGMENT_LABELS.get(seg["label"], seg["label"])
                parts.append(_labeled_bar_segment(short, n, color))
            if remaining > 0:
                parts.append(f"[dim]{'░' * remaining}[/dim]")
            self.update(f"{label} {''.join(parts)}")

    # ── log views ─────────────────────────────────────────────────────────────

    class ConversationView(RichLog):
        """Live chat log — user ↔ agent turns. Click any line to expand that turn."""

        def on_mouse_move(self, event) -> None:
            # Hover feedback: name what a click on this line would open.
            line_idx = int(self.scroll_offset.y) + int(event.y)
            if line_idx in getattr(self.app, "_chat_model_lines", {}):
                tip = "Click: model-call detail for this round"
            elif line_idx in getattr(self.app, "_chat_changeset_lines", {}):
                tip = "Click: file list for this round"
            elif line_idx in getattr(self.app, "_chat_file_lines", {}):
                tip = "Click: diff for this file"
            else:
                line_map = getattr(self.app, "_chat_line_to_ordinal", [])
                if 0 <= line_idx < len(line_map) and line_map[line_idx] >= 0:
                    folded = getattr(self.app, "_chat_folded", set())
                    tip = ("Click: unfold this turn"
                           if line_map[line_idx] in folded
                           else "Click: fold this turn")
                else:
                    tip = None
            if tip != self.tooltip:
                self.tooltip = tip

        def on_leave(self, event) -> None:
            self.tooltip = None

        def on_click(self, event) -> None:
            line_idx = int(self.scroll_offset.y) + int(event.y)

            # "count" tier headline → the file list, which itself unfolds to
            # a diff per file (ChangesetFilesScreen → FileDiffScreen).
            changeset_lines = getattr(self.app, "_chat_changeset_lines", {})
            if line_idx in changeset_lines:
                self.app.push_screen(
                    self.app._wt.ChangesetFilesScreen(changeset_lines[line_idx])
                )
                return

            # Check if this line is a clickable file diff entry.
            file_lines = getattr(self.app, "_chat_file_lines", {})
            if line_idx in file_lines:
                self.app.push_screen(
                    self.app._wt.FileDiffScreen(file_lines[line_idx])
                )
                return

            # Round model-call line ("models: N calls (…)") → per-call detail.
            model_lines = getattr(self.app, "_chat_model_lines", {})
            if line_idx in model_lines:
                self.app.push_screen(
                    self.app._wt.ModelCallsScreen(model_lines[line_idx])
                )
                return

            # Turn line → toggle fold/unfold in place. Lines past the rendered
            # map (live streamed output) are left alone — they are already full.
            qa_data = getattr(self.app, "_chat_qa_data", [])
            line_to_ordinal = getattr(self.app, "_chat_line_to_ordinal", [])
            if not qa_data or not (0 <= line_idx < len(line_to_ordinal)):
                return
            ordinal = line_to_ordinal[line_idx]
            if 0 <= ordinal < len(qa_data):
                self.app._toggle_chat_fold(ordinal)

    class SysView(RichLog):
        """System log — commands, session info, help output."""

    class _QALineTrackingMixin:
        """Mixin providing click-to-expand behavior shared by Q/A/Sparse views."""

        def _reset_line_map(self) -> None:
            self._entry_count: int = 0
            self._qa_entries: list[tuple] = []

        def _write_line(self, ordinal: int, markup: str) -> None:
            """Write markup that knows its entry. A counter of written lines does
            not do: one entry takes several rows when it wraps, and a view that
            has not been shown yet draws its entries later."""
            from rich.style import Style
            from rich.text import Text
            text = Text.from_markup(markup)
            text.stylize(Style(meta={"qa_ordinal": ordinal}))
            self.write(text)

        def _ordinal_at(self, line_idx: int) -> int | None:
            if not 0 <= line_idx < len(self.lines):
                return None
            for segment in self.lines[line_idx]:
                if segment.style is not None and "qa_ordinal" in segment.style.meta:
                    return segment.style.meta["qa_ordinal"]
            return None

        def _store_entries(self, entries: list) -> None:
            self._qa_entries = list(entries)

        def _append_entry(self, entry: tuple) -> int:
            """Append one QA entry and return its ordinal, self-initializing the
            store. add_turn must not fetch _qa_entries via getattr-with-default
            and append to it: when load_history hasn't run yet (a fresh live
            session) that mutates a throwaway list, the entry is lost, and
            click-to-expand silently degrades to jump-only."""
            if not hasattr(self, "_qa_entries"):
                self._qa_entries = []
            ordinal = getattr(self, "_entry_count", len(self._qa_entries))
            self._qa_entries.append(entry)
            self._entry_count = ordinal + 1
            return ordinal

        def on_click(self, event) -> None:
            ordinal = self._ordinal_at(int(self.scroll_offset.y) + int(event.y))
            if ordinal is None:
                return
            entries = getattr(self, "_qa_entries", [])
            if 0 <= ordinal < len(entries):
                _, q_data, a_data = entries[ordinal]
                self.post_message(ExpandTurn(ordinal, q_data or {}, a_data or {}))
            else:
                self.post_message(JumpToTurn(ordinal))

    class QView(_QALineTrackingMixin, RichLog):
        """View for user questions: one line per turn."""

        def load_history(self, entries: "list[tuple[int, dict, dict]]") -> None:
            self.clear()
            self._reset_line_map()
            self._store_entries(entries)
            for ordinal, (tid, q, _a) in enumerate(entries):
                self._write_entry(ordinal, tid, q)
            self._entry_count = len(entries)

        def add_turn(self, turn_id: int, q_data: dict, a_data: dict) -> None:
            ordinal = self._append_entry((turn_id, q_data, a_data))
            self._write_entry(ordinal, turn_id, q_data)

        def _write_entry(self, ordinal: int, turn_id: int, q: dict) -> None:
            if not q:
                return
            text = q.get("summary_q") or q.get("content") or ""
            self._write_line(
                ordinal,
                f"[{t.text_dim}]{turn_id:>3}[/{t.text_dim}] [bold {t.user_color}]Q:[/bold {t.user_color}] {_escape(_one_line(text, wrap=self.app._wrap_enabled))}"
            )

    class AView(_QALineTrackingMixin, RichLog):
        """View for agent answers: one line per turn."""

        def load_history(self, entries: "list[tuple[int, dict, dict]]") -> None:
            self.clear()
            self._reset_line_map()
            self._store_entries(entries)
            for ordinal, (tid, _q, a) in enumerate(entries):
                self._write_entry(ordinal, tid, a)
            self._entry_count = len(entries)

        def add_turn(self, turn_id: int, q_data: dict, a_data: dict) -> None:
            ordinal = self._append_entry((turn_id, q_data, a_data))
            self._write_entry(ordinal, turn_id, a_data)

        def _write_entry(self, ordinal: int, turn_id: int, a: dict) -> None:
            if not a:
                return
            text = a.get("summary_a") or a.get("content") or ""
            self._write_line(
                ordinal,
                f"[{t.text_dim}]{turn_id:>3}[/{t.text_dim}] [bold {t.agent_color}]A:[/bold {t.agent_color}] {_escape(_one_line(text, wrap=self.app._wrap_enabled))}"
            )

    class SparseView(_QALineTrackingMixin, RichLog):
        """Condensed dialogue: Q and A interleaved by turn_id."""

        def load_history(self, entries: "list[tuple[int, dict, dict]]") -> None:
            self.clear()
            self._reset_line_map()
            self._store_entries(entries)
            for ordinal, (tid, q, a) in enumerate(entries):
                self._write_entry(ordinal, tid, q, a)
            self._entry_count = len(entries)

        def add_turn(self, turn_id: int, q_data: dict, a_data: dict) -> None:
            ordinal = self._append_entry((turn_id, q_data, a_data))
            self._write_entry(ordinal, turn_id, q_data, a_data)

        def _write_entry(self, ordinal: int, turn_id: int, q: dict, a: dict) -> None:
            tag = f"[{t.text_dim}]{turn_id:>3}[/{t.text_dim}]"
            q_text = (q or {}).get("summary_q") or (q or {}).get("content") or ""
            a_text = (a or {}).get("summary_a") or (a or {}).get("content") or ""
            if q_text:
                self._write_line(
                    ordinal,
                    f"{tag} [bold {t.user_color}][User][/bold {t.user_color}] {_escape(_one_line(q_text, wrap=self.app._wrap_enabled))}"
                )
            if a_text:
                self._write_line(
                    ordinal,
                    f"    [bold {t.agent_color}][Agent][/bold {t.agent_color}] {_escape(_one_line(a_text, wrap=self.app._wrap_enabled))}"
                )

    # ── utility panels ────────────────────────────────────────────────────────

    class ContextPanel(Static):
        def set_context(self, text: str) -> None:
            self.update(text)

    class GitStatusBar(Static):
        def set_status(self, text: str) -> None:
            self.update(text)

    class QSummaryView(RichLog):
        """AI-generated session-level summary of all user questions."""

        def set_loading(self) -> None:
            self.clear()
            self.write(f"[{t.text_dim}]Summarizing questions…[/{t.text_dim}]")

        def set_summary(self, text: str) -> None:
            self.clear()
            if text:
                self.write(Markdown(text))
            else:
                self.write(f"[{t.text_dim}]No questions to summarize yet.[/{t.text_dim}]")

    class ASummaryView(RichLog):
        """AI-generated session-level summary of all agent responses."""

        def set_loading(self) -> None:
            self.clear()
            self.write(f"[{t.text_dim}]Summarizing responses…[/{t.text_dim}]")

        def set_summary(self, text: str) -> None:
            self.clear()
            if text:
                self.write(Markdown(text))
            else:
                self.write(f"[{t.text_dim}]No responses to summarize yet.[/{t.text_dim}]")

    _MODEL_STATUS_ROLES = [("llm", "main"), ("emb", "emb"), ("sum", "sum"), ("sec", "sec"), ("name", "name")]

    from textual.screen import ModalScreen
    from textual.widgets import Button
    from textual.containers import Vertical

    class ModelConfigScreen(ModalScreen):
        """Modal popup showing config for all model roles."""

        CSS = """
        ModelConfigScreen {
            align: center middle;
        }
        #model-config-dialog {
            width: 60;
            height: auto;
            max-height: 90%;
            border: solid $primary;
            background: $surface;
            padding: 1 2;
        }
        #model-config-body {
            height: auto;
            max-height: 22;
            overflow-y: auto;
            margin-bottom: 1;
        }
        #model-config-close {
            margin-top: 1;
            width: 100%;
        }
        #model-config-refresh {
            margin-top: 1;
            width: 100%;
        }
        """

        def __init__(self, configs: dict, server=None) -> None:
            super().__init__()
            self._configs = configs
            self._server = server

        def _build_body(self) -> str:
            lines = []
            role_labels = [("llm", "LLM  (main)"), ("emb", "Embed"), ("sum", "Summarizer")]
            for role, heading in role_labels:
                cfg = self._configs.get(role, {})
                avail = cfg.get("available")
                if avail is True:
                    badge = "  [rgb(56,142,60)]● online[/]"
                elif avail is False:
                    badge = "  [rgb(198,40,40)]● OFFLINE — model not on endpoint[/]"
                else:
                    badge = ""  # not probed / unknown
                lines.append(f"[bold]{heading}[/bold]{badge}")
                for k, v in cfg.items():
                    if k == "available":
                        continue
                    lines.append(f"  [{t.text_dim}]{k}[/{t.text_dim}]  {_tesc(str(v))}")
                lines.append("")
            return "\n".join(lines).rstrip()

        def compose(self):
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Static
            with Vertical(id="model-config-dialog"):
                with ScrollableContainer(id="model-config-body"):
                    yield Static(self._build_body(), id="model-config-body-text", markup=True)
                if self._server is not None:
                    yield Button("Refresh ctx sizes", id="model-config-refresh")
                yield Button("Close  [ESC]", id="model-config-close")

        async def on_button_pressed(self, event) -> None:
            if event.button.id == "model-config-refresh" and self._server is not None:
                import asyncio
                event.button.disabled = True
                event.button.label = "Refreshing…"
                try:
                    await asyncio.to_thread(self._server.refresh_model_info)
                    self._configs = self._server.get_model_configs()
                    self.query_one("#model-config-body-text").update(self._build_body())
                    event.button.label = "Refresh ctx sizes"
                except Exception:
                    event.button.label = "Refresh failed"
                finally:
                    event.button.disabled = False
                return
            self.dismiss()

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class ModelsScreen(ModalScreen):
        """Modal listing all model entries; click a row (or press Enter) to
        enable/disable that entry for the session."""

        CSS = """
        ModelsScreen { align: center middle; }
        #models-dialog {
            width: 110; height: auto; max-height: 90%;
            border: solid $primary; background: $surface; padding: 1 2;
        }
        #models-table { height: auto; max-height: 24; }
        #models-hint { margin-top: 1; color: $text-muted; }
        """

        def __init__(self, config) -> None:
            super().__init__()
            self._config = config

        def _status(self, name: str, e) -> str:
            from agent.core.model_control import entry_status
            st = entry_status(self._config, name, e)
            return {"off": "OFF", "cool": "cooldown"}.get(st, "on")

        def compose(self):
            from textual.containers import Vertical
            from textual.widgets import DataTable, Static
            with Vertical(id="models-dialog"):
                yield Static("[bold]Model entries[/bold] — click a row to enable/disable (session only)")
                dt = DataTable(id="models-table", cursor_type="row")
                yield dt
                yield Static("Esc closes.  'off' entries are skipped by tier ladder + failover.", id="models-hint")

        def on_mount(self) -> None:
            from agent.config.registry import entry_tier
            dt = self.query_one("#models-table")
            from agent.core.model_control import short_description
            entries = getattr(self._config, "model_entries", None) or {}
            _show_desc = any(short_description(x) for x in entries.values())
            dt.add_columns("state", "name", "tier", "model", "ctx", "out",
                           *(["description"] if _show_desc else []))
            for name in sorted(entries):
                e = entries[name]
                if getattr(e, "dimensions", 0):  # embeddings — not toggleable chat entries
                    continue
                dt.add_row(
                    self._status(name, e), name, entry_tier(e),
                    getattr(e, "model", "") or "—",
                    f"{e.ctx_window // 1024}k" if e.ctx_window >= 1024 else str(e.ctx_window),
                    f"{e.max_output_tokens // 1024}k" if e.max_output_tokens >= 1024 else str(e.max_output_tokens),
                    *([short_description(e)] if _show_desc else []),
                    key=name,
                )

        def on_data_table_row_selected(self, event) -> None:
            from agent.core.model_control import set_model_enabled, is_disabled
            name = event.row_key.value
            if not name:
                return
            entries = getattr(self._config, "model_entries", None) or {}
            e = entries.get(name)
            if e is None:
                return
            enable = is_disabled(self._config, name)
            set_model_enabled(self._config, name, enable)
            dt = self.query_one("#models-table")
            try:
                dt.update_cell(event.row_key, dt.ordered_columns[0].key, self._status(name, e))
            except Exception:
                pass

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class SessionPickerScreen(ModalScreen):
        """Live session search/picker. Filters as the user types.

        ``search_fn(query, semantic) -> list[dict]`` supplies matches (each dict
        has at least id/name/short_name/classification/message_count). Dismisses
        with the chosen session id, or None on cancel.
        """

        CSS = """
        SessionPickerScreen {
            align: center middle;
        }
        #session-picker-dialog {
            width: 84;
            height: auto;
            max-height: 90%;
            border: solid $primary;
            background: $surface;
            padding: 1 2;
        }
        #session-picker-input {
            margin-bottom: 1;
        }
        #session-picker-list {
            height: auto;
            max-height: 20;
            overflow-y: auto;
        }
        #session-picker-hint {
            margin-top: 1;
        }
        """

        def __init__(self, search_fn, initial_query: str = "", semantic_available: bool = False) -> None:
            super().__init__()
            self._search_fn = search_fn
            self._initial_query = initial_query
            self._semantic = False
            self._semantic_available = semantic_available
            self._matches: list = []

        def compose(self):
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Input, ListView, Static
            with Vertical(id="session-picker-dialog"):
                yield Input(
                    value=self._initial_query,
                    placeholder="search sessions (name / tags / description)…",
                    id="session-picker-input",
                )
                with ScrollableContainer(id="session-picker-list-wrap"):
                    yield ListView(id="session-picker-list")
                hint = "Enter load · Esc cancel"
                if self._semantic_available:
                    hint += " · Ctrl+T substring/semantic"
                yield Static(hint, id="session-picker-hint", markup=True)

        def on_mount(self) -> None:
            self._refresh(self._initial_query)
            try:
                self.query_one("#session-picker-input").focus()
            except Exception:
                pass

        def _refresh(self, query: str) -> None:
            from textual.widgets import ListView, ListItem, Label
            try:
                self._matches = self._search_fn(query, self._semantic) or []
            except Exception:
                self._matches = []
            lv = self.query_one("#session-picker-list", ListView)
            lv.clear()
            for s in self._matches:
                label = s.get("name") or s.get("short_name") or s.get("id", "")
                cls = s.get("classification") or ""
                cls_part = f" [magenta]{cls}[/magenta]" if cls else ""
                meta = f"  [{t.text_dim}]{s.get('id','')}  {s.get('message_count',0)} msgs[/{t.text_dim}]"
                lv.append(ListItem(Label(f"{_tesc(label)}{cls_part}{meta}", markup=True)))
            if self._matches:
                lv.index = 0

        def on_input_changed(self, event) -> None:
            self._refresh(event.value)

        def on_input_submitted(self, event) -> None:
            self._pick_current()

        def on_list_view_selected(self, event) -> None:
            self._pick_current()

        def _pick_current(self) -> None:
            from textual.widgets import ListView
            lv = self.query_one("#session-picker-list", ListView)
            idx = lv.index if lv.index is not None else 0
            if 0 <= idx < len(self._matches):
                self.dismiss(self._matches[idx].get("id"))
            else:
                self.dismiss(None)

        def on_key(self, event) -> None:
            if event.key == "escape":
                self.dismiss(None)
            elif event.key in ("up", "down"):       # the focus is in the input
                from textual.widgets import ListView
                lv = self.query_one("#session-picker-list", ListView)
                if not lv.has_focus:
                    event.stop()
                    lv.action_cursor_up() if event.key == "up" else lv.action_cursor_down()
            elif event.key == "ctrl+t" and self._semantic_available:
                self._semantic = not self._semantic
                mode = "semantic" if self._semantic else "substring"
                try:
                    self.query_one("#session-picker-hint").update(
                        f"Enter load · Esc cancel · Ctrl+T → now {mode}"
                    )
                except Exception:
                    pass
                self._refresh(self.query_one("#session-picker-input").value)

    class PassphraseScreen(ModalScreen):
        """Passphrase prompt for vault mode (agent/security/vault.py).

        Dismisses with the passphrase, or None on cancel. Input is masked and
        never echoed into the transcript — which is why ``/vault`` does not take
        the passphrase as a command argument.
        """

        CSS = """
        PassphraseScreen {
            align: center middle;
        }
        #vault-dialog {
            width: 64;
            height: auto;
            border: solid $warning;
            background: $surface;
            padding: 1 2;
        }
        #vault-input {
            margin-top: 1;
        }
        #vault-hint {
            margin-top: 1;
        }
        """

        def __init__(self, prompt: str, confirm: bool = False) -> None:
            super().__init__()
            self._prompt = prompt
            self._confirm = confirm
            self._first: str | None = None

        def compose(self):
            from textual.widgets import Input, Static
            with Vertical(id="vault-dialog"):
                yield Static(f"[{t.warning}]🔐 {_tesc(self._prompt)}[/{t.warning}]",
                             id="vault-question", markup=True)
                yield Input(password=True, id="vault-input")
                hint = "Enter confirm · Esc cancel"
                if self._confirm:
                    hint = "New vault — you will be asked to repeat it. " + hint
                yield Static(f"[{t.text_dim}]{hint}[/{t.text_dim}]",
                             id="vault-hint", markup=True)

        def on_mount(self) -> None:
            try:
                self.query_one("#vault-input").focus()
            except Exception:
                pass

        def on_input_submitted(self, event) -> None:
            value = event.value
            event.input.value = ""
            if self._confirm and self._first is None:
                self._first = value
                self.query_one("#vault-question").update(
                    f"[{t.warning}]🔐 Repeat the passphrase[/{t.warning}]")
                return
            if self._confirm and value != self._first:
                self.query_one("#vault-hint").update(
                    f"[{t.error}]Passphrases did not match — start again.[/{t.error}]")
                self._first = None
                self.query_one("#vault-question").update(
                    f"[{t.warning}]🔐 {_tesc(self._prompt)}[/{t.warning}]")
                return
            self.dismiss(value)

        def on_key(self, event) -> None:
            if event.key == "escape":
                event.stop()
                self.dismiss(None)


    class PermissionScreen(ModalScreen):
        """Blocking permission prompt for a `[permissions]` ask verdict.

        The held tool call has NOT run: it runs only if this dismisses with an
        allow answer. Dismissing with "" therefore means deny, and that is what
        every exit that is not a deliberate choice does — Esc, the countdown
        expiring, or the screen being torn down. Fail closed, in other words:
        the one wrong behaviour here would be treating "no answer" as consent.
        """

        CSS = """
        PermissionScreen {
            align: center middle;
        }
        #perm-dialog {
            width: 78;
            height: auto;
            max-height: 90%;
            border: solid $warning;
            background: $surface;
            padding: 1 2;
        }
        #perm-question {
            margin-bottom: 1;
        }
        #perm-options {
            height: auto;
        }
        #perm-hint {
            margin-top: 1;
        }
        """

        def __init__(self, question: str, options: list[str],
                     timeout: float | None = 300.0) -> None:
            super().__init__()
            self._question = question
            self._options = list(options)
            # None = no deadline (ask_timeout_s <= 0, or the user chose Wait).
            self._timeout = None if timeout is None else max(1.0, float(timeout))
            self._remaining = self._timeout
            self._answered = False
            self._last_key = 0.0

        # A digit counts as an answer only after this long without a key: whoever
        # is typing when the prompt appears has not read it.
        KEY_QUIET_S = 0.5

        def compose(self):
            from textual.widgets import Static
            with Vertical(id="perm-dialog"):
                yield Static(
                    f"[{t.warning}]🔒 permission required[/{t.warning}]\n\n"
                    + _tesc(self._question),
                    id="perm-question",
                    markup=True,
                )
                yield Static(self._render_options(), id="perm-options", markup=True)
                yield Static(self._render_hint(), id="perm-hint", markup=True)

        def _render_options(self) -> str:
            rows = []
            for i, option in enumerate(self._options, start=1):
                rows.append(f"  [{t.cmd_color}]{i}[/{t.cmd_color}]  {_tesc(option)}")
            return "\n".join(rows)

        def _render_hint(self) -> str:
            deadline = ("no timeout" if self._remaining is None
                        else f"denies in {int(self._remaining)}s")
            return (f"[{t.text_dim}]press 1–{len(self._options)} to choose · "
                    f"Esc denies · {deadline}[/{t.text_dim}]")

        def on_mount(self) -> None:
            self._last_key = time.monotonic()
            if self._remaining is not None:
                self.set_interval(1.0, self._tick)

        def _tick(self) -> None:
            self._remaining -= 1.0
            if self._remaining <= 0:
                self._answer("")
                return
            try:
                self.query_one("#perm-hint").update(self._render_hint())
            except Exception:
                pass

        def _answer(self, choice: str) -> None:
            # Guard against a second dismiss: a keypress landing in the same
            # frame as the countdown expiry would otherwise resolve twice.
            if self._answered:
                return
            self._answered = True
            self.dismiss(choice)

        def cancel(self) -> None:
            """Take the prompt down without an answer, i.e. deny. Idempotent."""
            self._answer("")

        def on_key(self, event) -> None:
            if event.key == "escape":
                event.stop()
                self._answer("")
                return
            now = time.monotonic()
            typing = now - self._last_key < self.KEY_QUIET_S
            self._last_key = now
            if typing:
                return
            if event.key.isdigit():
                idx = int(event.key) - 1
                if 0 <= idx < len(self._options):
                    event.stop()
                    self._answer(self._options[idx])

    class WorkersScreen(ModalScreen):
        """Modal showing parallel worker status. Auto-refreshes while workers run."""

        CSS = """
        WorkersScreen {
            align: center middle;
        }
        #workers-dialog {
            width: 72;
            height: auto;
            max-height: 36;
            border: solid $primary;
            background: $surface;
            padding: 1 2;
        }
        #workers-close {
            margin-top: 1;
            width: 100%;
        }
        """

        def compose(self):
            from textual.containers import Vertical
            from textual.widgets import Static
            with Vertical(id="workers-dialog"):
                yield Static("", id="workers-body", markup=True)
                yield Button("Close  [ESC]", id="workers-close")

        def on_mount(self) -> None:
            self.set_interval(0.25, self._refresh)
            self._refresh()

        def _refresh(self) -> None:
            from agent.core.model_status import get_workers
            workers = get_workers()
            if not workers:
                body = f"[{t.text_dim}]No parallel workers recorded.[/{t.text_dim}]"
            else:
                lines = [f"[bold]Parallel workers[/bold]  [{t.text_dim}](most recent first)[/{t.text_dim}]\n"]
                status_color = {
                    "running": "rgb(232,128,26)",
                    "done": "rgb(56,142,60)",
                    "error": "rgb(198,40,40)",
                }
                status_icon = {"running": "●", "done": "✓", "error": "✗"}
                for w in workers:
                    sc = status_color.get(w["status"], t.text_dim)
                    ic = status_icon.get(w["status"], "?")
                    elapsed = f"{w['elapsed']}s"
                    lines.append(
                        f"[{sc}]{ic}[/{sc}] [{t.text_dim}]#{w['id']}[/{t.text_dim}]"
                        f"  [bold]{_tesc(w['model'])}[/bold]"
                        f"  [{t.text_dim}]{elapsed}[/{t.text_dim}]"
                    )
                    lines.append(f"   [{t.text_dim}]{_tesc(w['task'])}[/{t.text_dim}]")
                    if w["error"]:
                        lines.append(f"   [rgb(198,40,40)]{_tesc(w['error'])}[/]")
                    lines.append("")
                body = "\n".join(lines).rstrip()
            try:
                self.query_one("#workers-body").update(body)
            except Exception:
                pass

        def on_button_pressed(self, event) -> None:
            self.dismiss()

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class TurnDetailScreen(ModalScreen):
        """Modal showing full Q+A content for a clicked turn."""

        CSS = """
        TurnDetailScreen {
            align: center middle;
        }
        #turn-detail-dialog {
            width: 90%;
            max-width: 120;
            height: auto;
            max-height: 80%;
            border: solid $primary;
            background: $surface;
            padding: 1 2;
        }
        #turn-detail-q {
            margin-bottom: 1;
            max-height: 15;
            overflow-y: auto;
        }
        #turn-detail-a {
            margin-bottom: 1;
            max-height: 25;
            overflow-y: auto;
        }
        #turn-detail-close {
            margin-top: 1;
            width: 100%;
        }
        .tool-call-btn {
            width: 100%;
            margin-bottom: 0;
        }
        """

        def __init__(self, ordinal: int, q_data: dict, a_data: dict, session_dir=None) -> None:
            super().__init__()
            self._ordinal = ordinal
            self._q_data = q_data
            self._a_data = a_data
            self._session_dir = session_dir

        def compose(self):
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Static
            from rich.markdown import Markdown as _Md

            q_content = self._q_data.get("content", "") or ""
            a_content = self._a_data.get("content", "") or ""
            tid = self._q_data.get("turn_id") or self._a_data.get("turn_id") or (self._ordinal + 1)

            tools = self._a_data.get("tool_calls") or []
            # Normalize: stored as strings (names) or dicts; extract name only for dedup.
            tool_names = list(dict.fromkeys(
                (n if isinstance(n, str) else n.get("name", "?")) for n in tools
            ))
            files = _dedup_files(self._a_data)

            with Vertical(id="turn-detail-dialog"):
                yield Static(
                    f"[bold {t.user_color}]Turn {tid} — Q[/bold {t.user_color}]",
                    markup=True,
                )
                with ScrollableContainer(id="turn-detail-q"):
                    yield Static(_Md(q_content.strip()) if q_content else f"[{t.text_dim}](empty)[/{t.text_dim}]", id="turn-q-body", markup=not bool(q_content))
                yield Static(
                    f"[bold {t.agent_color}]A[/bold {t.agent_color}]",
                    markup=True,
                )
                with ScrollableContainer(id="turn-detail-a"):
                    a_display = _delatex(a_content.strip()) if a_content else ""
                    yield Static(_Md(a_display) if a_display else f"[{t.text_dim}](empty)[/{t.text_dim}]", id="turn-a-body", markup=not bool(a_display))
                if tool_names or files:
                    from agent.ui.render import tool_icon as _ti
                    if tool_names:
                        yield Static(f"[{t.text_dim}]Tools (click for details):[/{t.text_dim}]", markup=True)
                        for idx, name in enumerate(tool_names):
                            yield Button(
                                f"{_ti(name)} {_tesc(name)}",
                                id=f"tool-btn-{idx}",
                                classes="tool-call-btn",
                            )
                    if files:
                        yield Static(f"[{t.text_dim}]Files (click for diff):[/{t.text_dim}]", markup=True)
                        for fidx, fc in enumerate(files):
                            stat = f" +{fc.added}/-{fc.removed}" if (fc.added or fc.removed) else ""
                            yield Button(
                                f"📄 {_tesc(fc.path)}{stat}",
                                id=f"file-btn-{fidx}",
                                classes="tool-call-btn",
                            )
                            note = fc.note()
                            if note:
                                yield Static(f"[{t.warning}]⚠ {_tesc(note)}[/{t.warning}]", markup=True)
                if self._has_reasoning():
                    yield Static(f"[{t.text_dim}]Reasoning:[/{t.text_dim}]", markup=True)
                    yield Button("🧠 thinking", id="reasoning-btn", classes="tool-call-btn")
                yield Button("Close  [ESC]", id="turn-detail-close")

        def _turn_id(self) -> int:
            return self._q_data.get("turn_id") or self._a_data.get("turn_id") or (self._ordinal + 1)

        def _has_reasoning(self) -> bool:
            if self._session_dir is None:
                return False
            tid = self._turn_id()
            return any(rec.get("turn") == tid and rec.get("content")
                       for rec in _side_log(self._session_dir, "reasoning.jsonl"))

        def on_button_pressed(self, event) -> None:
            btn_id = event.button.id or ""
            if btn_id == "turn-detail-close":
                self.dismiss()
                return
            if btn_id == "reasoning-btn":
                self.app.push_screen(ReasoningDetailScreen(self._turn_id(), self._session_dir))
                return
            if btn_id.startswith("tool-btn-"):
                idx = int(btn_id[len("tool-btn-"):])
                tools = self._a_data.get("tool_calls") or []
                tool_names = list(dict.fromkeys(
                    (n if isinstance(n, str) else n.get("name", "?")) for n in tools
                ))
                if idx < len(tool_names):
                    tool_name = tool_names[idx]
                    tid = self._q_data.get("turn_id") or self._a_data.get("turn_id") or (self._ordinal + 1)
                    self.app.push_screen(ToolCallDetailScreen(tool_name, tid, self._session_dir))
            if btn_id.startswith("file-btn-"):
                idx = int(btn_id[len("file-btn-"):])
                files = _dedup_files(self._a_data)
                if idx < len(files):
                    from agent.ui.event_mixin import changeset_file_dict
                    turn_id = self._a_data.get("turn_id") or 0
                    entry = changeset_file_dict(files[idx], turn_id)
                    self.app.push_screen(FileDiffScreen(entry))

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class ToolCallDetailScreen(ModalScreen):
        """Modal showing arguments and result for a single tool call."""

        CSS = """
        ToolCallDetailScreen {
            align: center middle;
        }
        #tc-detail-dialog {
            width: 90%;
            max-width: 120;
            height: 85%;
            border: solid $accent;
            background: $surface;
            padding: 1 2;
        }
        #tc-detail-body {
            height: 1fr;
            overflow-y: auto;
        }
        .tc-detail-block {
            height: auto;
            margin-bottom: 1;
        }
        #tc-detail-close {
            width: 100%;
            dock: bottom;
        }
        """

        def __init__(self, tool_name: str, turn_id: int, session_dir=None) -> None:
            super().__init__()
            self._tool_name = tool_name
            self._turn_id = turn_id
            self._session_dir = session_dir

        def _load_records(self) -> list[dict]:
            if self._session_dir is None:
                return []
            records = []
            seen_ids: set = set()
            for rec in _side_log(self._session_dir, "tool_calls.jsonl"):
                if rec.get("tool") != self._tool_name or rec.get("turn") != self._turn_id:
                    continue
                # Same call may be logged twice (live exec + history
                # compaction). Keep the first row per tool_call_id.
                cid = rec.get("tool_call_id")
                if cid is not None:
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                records.append(rec)
            return records

        def compose(self):
            import json as _json
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Static

            records = self._load_records()

            with Vertical(id="tc-detail-dialog"):
                from agent.ui.render import tool_icon as _ti
                yield Static(
                    f"[bold]{_ti(self._tool_name)} {_tesc(self._tool_name)}[/bold]  [dim](turn {self._turn_id})[/dim]",
                    markup=True,
                )
                # Single outer scroller holds every call; the Back button is docked
                # to the dialog bottom so it stays reachable no matter how many
                # calls there are. (markup=False on tool I/O: it is arbitrary text
                # that may contain [..] / <tags> — parsing it as Rich markup raises
                # MarkupError and crashes the app.)
                with ScrollableContainer(id="tc-detail-body"):
                    if not records:
                        yield Static("[dim]No side-log records found for this tool call.[/dim]", markup=True)
                    else:
                        for i, rec in enumerate(records):
                            if len(records) > 1:
                                yield Static(f"[dim]— call {i+1}/{len(records)} —[/dim]", markup=True)
                            args = rec.get("arguments", {})
                            args_str = _json.dumps(args, indent=2, ensure_ascii=False) if args else "(none)"
                            yield Static("[bold]Arguments:[/bold]", markup=True)
                            yield Static(args_str, markup=False, classes="tc-detail-block")
                            result_raw = rec.get("result", "")
                            if isinstance(result_raw, (dict, list)):
                                # Already-parsed structured result: pretty-print directly.
                                result_str = _json.dumps(result_raw, indent=2, ensure_ascii=False)
                            else:
                                try:
                                    result_parsed = _json.loads(result_raw)
                                    result_str = _json.dumps(result_parsed, indent=2, ensure_ascii=False)
                                except Exception:
                                    result_str = result_raw if isinstance(result_raw, str) else str(result_raw)
                            if not result_str:
                                result_str = "(empty)"
                            yield Static("[bold]Result:[/bold]", markup=True)
                            if len(result_str) > 4000:
                                result_str = (result_str[:4000]
                                              + f"\n… {len(result_str) - 4000:,} more characters")
                            yield Static(result_str, markup=False, classes="tc-detail-block")
                yield Button("Back  [ESC]", id="tc-detail-close")

        def on_button_pressed(self, event) -> None:
            self.dismiss()

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class ReasoningDetailScreen(ModalScreen):
        """Modal showing the full model reasoning (thinking) for a turn."""

        CSS = """
        ReasoningDetailScreen {
            align: center middle;
        }
        #rsn-detail-dialog {
            width: 90%;
            max-width: 120;
            height: 85%;
            border: solid $accent;
            background: $surface;
            padding: 1 2;
        }
        #rsn-detail-body {
            height: 1fr;
            overflow-y: auto;
        }
        .rsn-detail-block {
            height: auto;
            margin-bottom: 1;
        }
        #rsn-detail-close {
            width: 100%;
            dock: bottom;
        }
        """

        def __init__(self, turn_id: int, session_dir=None) -> None:
            super().__init__()
            self._turn_id = turn_id
            self._session_dir = session_dir

        def _load_reasoning(self) -> list[str]:
            if self._session_dir is None:
                return []
            return [rec["content"] for rec in _side_log(self._session_dir, "reasoning.jsonl")
                    if rec.get("turn") == self._turn_id and rec.get("content")]

        def compose(self):
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Static

            parts = self._load_reasoning()
            with Vertical(id="rsn-detail-dialog"):
                yield Static(
                    f"[bold]🧠 thinking[/bold]  [dim](turn {self._turn_id})[/dim]",
                    markup=True,
                )
                with ScrollableContainer(id="rsn-detail-body"):
                    if not parts:
                        yield Static("[dim]No reasoning recorded for this turn.[/dim]", markup=True)
                    else:
                        for i, text in enumerate(parts):
                            if len(parts) > 1:
                                yield Static(f"[dim]— block {i+1}/{len(parts)} —[/dim]", markup=True)
                            # markup=False: reasoning is arbitrary text that may
                            # contain [..] / <tags> which would raise MarkupError.
                            yield Static(text, markup=False, classes="rsn-detail-block")
                yield Button("Back  [ESC]", id="rsn-detail-close")

        def on_button_pressed(self, event) -> None:
            self.dismiss()

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class FileDiffScreen(ModalScreen):
        """Modal showing the diff for one changed file.

        *entry* is a plain dict — see event_mixin.changeset_file_dict — carrying
        the exact diff the changeset captured for this round (or a diff_ref to
        a spilled one). Only a legacy record with no captured diff at all (an
        old session's bare ``modified_files`` list) falls back to running
        ``git diff``, which is best-effort and may show more than this round.
        """

        CSS = """
        FileDiffScreen {
            align: center middle;
        }
        #diff-dialog {
            width: 90%;
            max-width: 120;
            height: auto;
            max-height: 80%;
            border: solid $accent;
            background: $surface;
            padding: 1 2;
        }
        #diff-body {
            max-height: 35;
            overflow-y: auto;
            margin-bottom: 1;
        }
        #diff-close {
            width: 100%;
        }
        """

        def __init__(self, entry: dict) -> None:
            super().__init__()
            self._entry = entry or {}

        def _get_diff(self) -> str:
            diff = self._entry.get("diff")
            if diff:
                return diff
            diff_ref = self._entry.get("diff_ref")
            if diff_ref:
                text = self._load_spilled(diff_ref)
                if text:
                    return text
            import subprocess
            path = self._entry.get("path", "")
            try:
                result = subprocess.run(
                    _hg.argv("diff", "--", path),
                    capture_output=True, text=True, timeout=5, env=_hg.env(),
                )
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout
                # Try staged diff too
                result = subprocess.run(
                    _hg.argv("diff", "--cached", "--", path),
                    capture_output=True, text=True, timeout=5, env=_hg.env(),
                )
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout
            except Exception:
                pass
            return f"No diff available for {path}"

        def _load_spilled(self, diff_ref: str) -> "str | None":
            session = getattr(self.app, "_session", None)
            if session is None:
                return None
            try:
                from agent.core.changeset import load_diff, FileChange
                from agent.memory.session import get_session_full_dir
                turn_id = self._entry.get("turn_id") or 0
                spill_dir = get_session_full_dir(session.id) / "changesets" / str(turn_id)
                fake = FileChange(path=self._entry.get("path", ""), diff_ref=diff_ref)
                return load_diff(fake, spill_dir)
            except Exception:
                return None

        def compose(self):
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Static

            path = self._entry.get("path", "")
            added = self._entry.get("added", 0) or 0
            removed = self._entry.get("removed", 0) or 0
            note = self._entry.get("note", "") or ""
            diff_text = self._get_diff()
            stat = ""
            if added or removed:
                stat = f"  [{t.success}]+{added}[/{t.success}] [{t.error}]-{removed}[/{t.error}]"

            with Vertical(id="diff-dialog"):
                yield Static(
                    f"[bold]📄 {_tesc(path)}[/bold]{stat}",
                    markup=True,
                )
                if note:
                    yield Static(f"[{t.warning}]⚠ {_tesc(note)}[/{t.warning}]", markup=True)
                with ScrollableContainer(id="diff-body"):
                    yield Static(diff_text, markup=False)
                yield Button("Close  [ESC]", id="diff-close")

        def on_button_pressed(self, event) -> None:
            self.dismiss()

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class ChangesetFilesScreen(ModalScreen):
        """Modal file list for a round's changeset.

        This is the ``count`` tier's unfold target: the chat log shows only
        the headline, a click here opens this list, and clicking a file here
        opens its diff (FileDiffScreen) — the same two-step disclosure the
        ``list`` tier's rows give directly.
        """

        CSS = """
        ChangesetFilesScreen {
            align: center middle;
        }
        #cs-files-dialog {
            width: 90%;
            max-width: 100;
            height: auto;
            max-height: 80%;
            border: solid $accent;
            background: $surface;
            padding: 1 2;
        }
        #cs-files-body {
            max-height: 30;
            overflow-y: auto;
            margin-bottom: 1;
        }
        #cs-files-close {
            width: 100%;
        }
        """

        def __init__(self, cs) -> None:
            super().__init__()
            self._cs = cs

        def compose(self):
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Static

            with Vertical(id="cs-files-dialog"):
                yield Static(f"[bold]{_tesc(self._cs.headline())}[/bold]", markup=True)
                with ScrollableContainer(id="cs-files-body"):
                    for idx, fc in enumerate(self._cs.files):
                        stat = f" +{fc.added}/-{fc.removed}" if (fc.added or fc.removed) else ""
                        yield Button(
                            f"📄 {_tesc(fc.path)}{stat}",
                            id=f"cs-file-btn-{idx}",
                            classes="tool-call-btn",
                        )
                        note = fc.note()
                        if note:
                            yield Static(f"[{t.warning}]⚠ {_tesc(note)}[/{t.warning}]", markup=True)
                yield Button("Close  [ESC]", id="cs-files-close")

        def on_button_pressed(self, event) -> None:
            btn_id = event.button.id or ""
            if btn_id == "cs-files-close":
                self.dismiss()
                return
            if btn_id.startswith("cs-file-btn-"):
                idx = int(btn_id[len("cs-file-btn-"):])
                if 0 <= idx < len(self._cs.files):
                    from agent.ui.event_mixin import changeset_file_dict
                    entry = changeset_file_dict(self._cs.files[idx], self._cs.turn_id)
                    self.app.push_screen(FileDiffScreen(entry))

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class ModelCallsScreen(ModalScreen):
        """Modal showing which model handled each LLM call in one round."""

        CSS = """
        ModelCallsScreen {
            align: center middle;
        }
        #mc-dialog {
            width: 90%;
            max-width: 100;
            height: auto;
            max-height: 80%;
            border: solid $accent;
            background: $surface;
            padding: 1 2;
        }
        #mc-body {
            max-height: 30;
            overflow-y: auto;
            margin-bottom: 1;
        }
        #mc-close {
            width: 100%;
        }
        """

        def __init__(self, calls: "list[dict] | dict") -> None:
            super().__init__()
            # Accepts either the raw round_detail list or a payload dict
            # {"calls": [...], "duration": seconds}.
            if isinstance(calls, dict):
                self._calls = list(calls.get("calls") or [])
                self._duration = calls.get("duration")
                self._stats = dict(calls.get("stats") or {})
            else:
                self._calls = list(calls or [])
                self._duration = None
                self._stats = {}

        def _render_table(self) -> str:
            from collections import Counter
            grouped: Counter = Counter(
                (c.get("role", "?"), c.get("model", "?"), c.get("tier", "?"))
                for c in self._calls
            )
            items = sorted(grouped.items(), key=lambda kv: (-kv[1], kv[0]))
            rw = max(len("role"), max(len(k[0]) for k, _ in items))
            mw = max(len("model"), max(len(k[1]) for k, _ in items))
            tw = max(len("tier"), max(len(k[2]) for k, _ in items))
            lines = [
                f"[bold]{'role':<{rw}}  {'model':<{mw}}  {'tier':<{tw}}  calls[/bold]"
            ]
            for (role, model, tier), n in items:
                lines.append(
                    f"{_tesc(role):<{rw}}  {_tesc(model):<{mw}}  "
                    f"[{t.text_dim}]{tier:<{tw}}[/{t.text_dim}]  ×{n}"
                )
            return "\n".join(lines)

        def _render_timeline(self) -> str:
            """Per-call dispatch order with seconds-from-round-start offsets."""
            calls = [c for c in self._calls if c.get("t") is not None]
            if not calls:
                return ""
            rw = max(len(c.get("role", "?")) for c in calls)
            lines = [f"\n[bold]timeline[/bold] [{t.text_dim}](dispatch offset from round start)[/{t.text_dim}]"]
            for c in calls:
                lines.append(
                    f"[{t.text_dim}]+{c['t']:>7.1f}s[/{t.text_dim}]  "
                    f"{_tesc(c.get('role', '?')):<{rw}}  "
                    f"{_tesc(c.get('model', '?'))}"
                    f"  [{t.text_dim}]{c.get('tier', '?')}[/{t.text_dim}]"
                )
            return "\n".join(lines)

        def _render_stats(self) -> str:
            """Session token totals — cumulative, not just this round."""
            s = self._stats
            if not s or not s.get("calls"):
                return ""
            parts = [f"↑{s.get('input_tokens', 0):,}",
                     f"↓{s.get('output_tokens', 0):,}"]
            if s.get("in_tps"):
                parts.append(f"{s['in_tps']:.0f} in-tok/s")
            if s.get("out_tps"):
                parts.append(f"{s['out_tps']:.0f} out-tok/s")
            if s.get("reasoning_tokens"):
                parts.append(f"think {s['reasoning_tokens']:,}")
            if s.get("tool_tokens"):
                parts.append(f"tool {s['tool_tokens']:,}")
            return (f"\n\n[bold]session totals[/bold]  "
                    f"[{t.text_dim}]{'  '.join(parts)}[/{t.text_dim}]")

        def compose(self):
            from textual.containers import Vertical, ScrollableContainer
            from textual.widgets import Static

            n = len(self._calls)
            header = (
                f"[bold]🧠 model calls this round[/bold]"
                f"  [{t.text_dim}]{n} call{'s' if n != 1 else ''}[/{t.text_dim}]"
            )
            if self._duration:
                from agent.metrics.model_calls import format_duration
                header += (f"  [{t.text_dim}]│ round took "
                           f"{format_duration(self._duration)}[/{t.text_dim}]")
            with Vertical(id="mc-dialog"):
                yield Static(header, markup=True)
                with ScrollableContainer(id="mc-body"):
                    body = (self._render_table() + self._render_timeline()
                            + self._render_stats()
                            if self._calls
                            else f"[{t.text_dim}]no calls recorded[/{t.text_dim}]")
                    yield Static(body, markup=True)
                yield Button("Close  [ESC]", id="mc-close")

        def on_button_pressed(self, event) -> None:
            self.dismiss()

        def on_key(self, event) -> None:
            if event.key in ("escape", "q"):
                self.dismiss()

    class EffortChip(Static):
        """Clickable per-turn effort selector: quick → smart → deep (cycles on click).

        Mirrors the copilot/chatgpt-style effort dropdown: quick pins turns to
        the weakest live model, deep to the strongest, smart lets the tier
        algorithm predict per turn. Backed by ``/effort`` (auto_tier ladder).
        """

        _ICONS = {"quick": "⚡", "smart": "✨", "deep": "🧠"}

        def _config(self):
            server = getattr(self.app, "_server", None)
            agent = getattr(server, "_agent", None) if server is not None else None
            return getattr(agent, "config", None)

        def _label(self) -> str:
            cfg = self._config()
            at = getattr(cfg, "auto_tier", None) if cfg is not None else None
            if at is None or not (at.enabled and getattr(at, "ladder", False)):
                return f"[{t.text_dim}]effort:off[/{t.text_dim}]"
            eff = (getattr(at, "effort", "smart") or "smart").lower()
            return f"{self._ICONS.get(eff, '')}{eff}"

        def on_mount(self) -> None:
            self.tooltip = ("Per-turn model effort — click to cycle "
                            "quick (weakest live model) / smart (auto) / deep (strongest)")
            self.update(self._label())
            # Keep in sync when the level is changed via /effort instead of a click.
            self.set_interval(2.0, lambda: self.update(self._label()))

        def on_click(self, event) -> None:
            cfg = self._config()
            if cfg is None:
                return
            from agent.core.model_tier import run_effort_command, _EFFORT_LEVELS
            at = getattr(cfg, "auto_tier", None)
            cur = (getattr(at, "effort", "smart") or "smart").lower() if at else "smart"
            if at is None or not (at.enabled and getattr(at, "ladder", False)):
                nxt = "smart"  # first click turns the ladder on in smart mode
            else:
                order = list(_EFFORT_LEVELS)
                nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "smart"
            msg = run_effort_command(cfg, nxt)
            self.update(self._label())
            writer = getattr(self.app, "_write_sys", None)
            if writer is not None:
                writer(_escape(msg))

    class ModelStatusBar(Static):
        """Compact inline indicator of model request states (idle/running).

        Each role chip (llm/emb/sum/sec/name) is a markup link — hovering
        highlights it, clicking any chip opens the model config popup
        immediately (availability refresh stays on the popup's button)."""

        DEFAULT_CSS = """
        ModelStatusBar {
            link-style: none;
            link-color-hover: $text;
            link-background-hover: $primary 40%;
            link-style-hover: bold;
        }
        """

        def on_mount(self) -> None:
            self.set_interval(0.5, self._refresh)
            # Re-probe availability periodically (endpoints may come/go).
            self.set_interval(30.0, self._probe_availability)
            self.tooltip = "Click to view model config / worker status"
            # "auto" (default) | "always" | "off" — how to show the live model breakdown.
            self._show_active_models = "auto"
            try:
                server = getattr(self.app, "_server", None)
                if server is not None:
                    self._show_active_models = server.get_ui_config().get(
                        "show_active_models", "auto")
            except Exception:
                pass
            self._probe_availability()

        def _probe_availability(self) -> None:
            server = getattr(self.app, "_server", None)
            if server is None or not hasattr(server, "probe_model_availability"):
                return
            # Off the UI thread — a /models GET can block on a dead endpoint.
            try:
                self.run_worker(
                    lambda: server.probe_model_availability(),
                    thread=True,
                    exclusive=True,
                    group="model-availability",
                )
            except Exception:
                pass

        def _refresh(self) -> None:
            from agent.core.model_status import get_counts, get_availability, get_endpoint_counts
            counts = get_counts()
            avail = get_availability()
            parts = []
            for label, role in _MODEL_STATUS_ROLES:
                n = counts.get(role, 0)
                # Offline (configured model missing on its endpoint) → red, takes
                # priority over idle/running so the user can spot it at a glance.
                if avail.get(label) is False:
                    chip = f"[rgb(198,40,40)]{label}:✗[/]"
                elif n > 1:
                    # >1 concurrent call (parallel fan-out) → show the count.
                    chip = f"[rgb(56,142,60)]{label}:{n}[/]"
                elif n > 0:
                    chip = f"[rgb(56,142,60)]{label}:●[/]"
                else:
                    chip = f"[dim]{label}:○[/dim]"
                # Wrap in an action link: precise click target + hover highlight.
                parts.append(f"[@click=show_role('{label}')]{chip}[/]")
            worker_count = get_counts().get("workers", 0)
            if worker_count > 0:
                parts.append(
                    f"[@click=show_workers][rgb(232,128,26)]agents:{worker_count}●[/][/]")
            # Endpoint split — how many requests overlap on each backend right now.
            # Only shown when >1 endpoint is active at once, or any cloud traffic
            # is in flight, so a plain local-only turn stays uncluttered.
            eps = get_endpoint_counts()
            if eps and (len(eps) > 1 or any(k != "local" for k in eps)):
                ep_parts = []
                for label in sorted(eps, key=lambda k: (k != "local", k)):
                    color = "rgb(120,144,156)" if label == "local" else "rgb(124,77,255)"
                    ep_parts.append(f"[{color}]{label}:{eps[label]}[/]")
                parts.append("[dim]│[/dim] " + " ".join(ep_parts))
            # Live model breakdown — exactly which models, and how many of each,
            # are in flight right now (covers main turn + parallel workers +
            # ask_internet / delegate subagents, which all stream through here).
            mode = getattr(self, "_show_active_models", "auto")
            if mode != "off":
                from agent.core.model_status import get_model_counts
                models = get_model_counts()
                # "auto" stays quiet on a plain single-model turn; show once there
                # are multiple models or any subagent fan-out in flight.
                if mode == "always" or len(models) > 1 or worker_count > 0:
                    if models:
                        mparts = [
                            f"{_tesc(_short_model(name))}×{n}" if n > 1 else _tesc(_short_model(name))
                            for name, n in sorted(models.items(), key=lambda kv: (-kv[1], kv[0]))
                        ]
                        parts.append(
                            "[dim]│[/dim] [rgb(124,77,255)]" + " ".join(mparts) + "[/]")
            self.update("  ".join(parts))

        def _open_config(self) -> None:
            """Open the config popup immediately — no blocking availability
            refresh first (that caused seconds of delay, and queued clicks
            then opened several popups). Refresh lives on the popup button."""
            # One modal at a time: ignore clicks while ours is already up.
            if isinstance(self.app.screen, (ModelConfigScreen, WorkersScreen)):
                return
            server = getattr(self.app, "_server", None)
            try:
                configs = server.get_model_configs() if server else {}
            except Exception:
                configs = {}
            self.app.push_screen(ModelConfigScreen(configs, server=server))

        def action_show_role(self, label: str) -> None:
            """A role chip (llm/emb/…) was clicked."""
            self._open_config()

        def action_show_workers(self) -> None:
            from agent.core.model_status import get_workers
            if isinstance(self.app.screen, (ModelConfigScreen, WorkersScreen)):
                return
            if get_workers():
                self.app.push_screen(WorkersScreen())
            else:
                self._open_config()

        def on_click(self, event) -> None:
            # Clicks on a chip link are handled by the action broker; this
            # fallback covers the gaps between chips.
            try:
                if event.style.meta.get("@click"):
                    return
            except Exception:
                pass
            from agent.core.model_status import get_workers
            if get_workers():
                self.action_show_workers()
            else:
                self._open_config()

    class HintBar(Static):
        """Contextual hints shown during history navigation."""

    class CompletionBar(RichLog):
        """Inline completion list shown while the user types a /command.

        RichLog scroll view: shows the full match list (CSS max-height caps
        the height) and keeps the selected row in view.
        """

        def __init__(self, renderable="", **kwargs):
            # Accept (and ignore) the positional renderable so compose() can
            # construct it like the Static-based widgets alongside it.
            kwargs.setdefault("auto_scroll", False)
            super().__init__(**kwargs)

        def set_completions(
            self,
            matches: "list[tuple[str, str, bool]]",
            selected_idx: int,
        ) -> None:
            self.clear()
            if not matches:
                self.remove_class("visible")
                return
            for i, (cmd, desc, _) in enumerate(matches):
                marker = "▸" if i == selected_idx else " "
                if i == selected_idx:
                    cmd_part = f"[bold {t.cmd_color}]{cmd}[/bold {t.cmd_color}]"
                else:
                    cmd_part = f"[{t.cmd_color}]{cmd}[/{t.cmd_color}]"
                desc_esc = desc.replace("[", "\\[")  # backslash illegal inside f-string expr on py<3.12
                self.write(
                    f" {marker} {cmd_part:<20} [{t.text_dim}]{desc_esc}[/{t.text_dim}]"
                )
            self.add_class("visible")
            self.call_after_refresh(self._scroll_selected_into_view, selected_idx)

        def _scroll_selected_into_view(self, selected_idx: int) -> None:
            viewport = self.scrollable_content_region.height
            if viewport <= 0:
                return
            top = int(self.scroll_offset.y)
            if selected_idx < top:
                self.scroll_to(y=selected_idx, animate=False)
            elif selected_idx >= top + viewport:
                self.scroll_to(y=selected_idx - viewport + 1, animate=False)

    # ── prompt input ──────────────────────────────────────────────────────────

    class PromptInput(TextArea):
        """Multi-line input.

        Keys:
          Enter                                     → submit
          Shift+Enter / Alt+Enter / Ctrl+J          → insert newline
          Up/Down on empty buffer                   → browse history
          ESC                                       → cancel browse / clear completions
        """

        class Submitted(Message):
            def __init__(self, area: "PromptInput", value: str) -> None:
                super().__init__()
                self.area = area
                self.value = value

        class HistorySubmitted(Message):
            """User confirmed editing a past message. remove_count interactions will be rolled back."""

            def __init__(
                self, area: "PromptInput", value: str, remove_count: int
            ) -> None:
                super().__init__()
                self.area = area
                self.value = value
                self.remove_count = remove_count

        class HintChanged(Message):
            def __init__(self, text: str) -> None:
                super().__init__()
                self.text = text

        class CompletionChanged(Message):
            def __init__(
                self,
                matches: "list[tuple[str, str, bool]]",
                selected_idx: int,
            ) -> None:
                super().__init__()
                self.matches = matches
                self.selected_idx = selected_idx

        _HISTORY_PREFS_KEY = "input_history"
        _MAX_SAVED_HISTORY = 200

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._history: list[str] = []
            self._off_record: set[str] = set()      # typed while nothing may be kept
            self._mode: str = "normal"  # "normal" | "browsing" | "editing"
            self._history_idx: int | None = None
            self._edit_source_idx: int | None = None
            self._saved_text: str = ""
            self._comp_matches: list[tuple[str, str, bool]] = []
            self._comp_idx: int = -1  # -1 = no item highlighted
            self._comp_suppress_update: bool = False

        def on_mount(self) -> None:
            try:
                from agent.ui.prefs import load_prefs
                saved = load_prefs().get(self._HISTORY_PREFS_KEY, [])
                if isinstance(saved, list):
                    self._history = [str(h) for h in saved if h]
            except Exception:
                pass

        @staticmethod
        def _may_save() -> bool:
            # The file is not sealed, so in vault mode nothing goes there either.
            from agent.security import vault
            return vault.persist_allowed() and not vault.encrypting()

        def on_unmount(self) -> None:
            if not self._may_save():
                return
            try:
                from agent.ui.prefs import load_prefs, save_prefs
                prefs = load_prefs()
                saved = prefs.get(self._HISTORY_PREFS_KEY, [])
                mine = [h for h in self._history if h not in self._off_record]
                # Another session in this directory may have saved since.
                known = set(self._history) | self._off_record
                other = [h for h in saved if h not in known] if isinstance(saved, list) else []
                prefs[self._HISTORY_PREFS_KEY] = (other + mine)[-self._MAX_SAVED_HISTORY:]
                save_prefs(prefs)
            except Exception:
                pass

        def add_to_history(self, text: str) -> None:
            if not self._may_save():
                if text not in self._history:
                    self._off_record.add(text)
            else:
                self._off_record.discard(text)
            self._history = [h for h in self._history if h != text]
            self._history.append(text)

        def _remove_count_for(self, idx: int) -> int:
            """How many prompts of this conversation go when history[idx] is sent
            again. The history also has prompts of earlier sessions, and a
            repeated one only once, so its positions say nothing about that."""
            from agent.ui.typed_history import turns_since
            try:
                return turns_since(self.app._server.get_messages(), self._history[idx])
            except Exception:
                return 0

        @staticmethod
        def _removal_hint(rc: int) -> str:
            if not rc:
                return "  [dim](sent as a new message)[/dim]"
            return f"  [dim](removes {rc} interaction{'s' if rc != 1 else ''})[/dim]"

        def _enter_browsing(self, idx: int) -> None:
            self._mode = "browsing"
            self._history_idx = idx
            self.load_text(self._history[idx])
            self.move_cursor(self.document.end)
            rc = self._remove_count_for(idx)
            rc_str = self._removal_hint(rc)
            self.post_message(
                self.HintChanged(
                    f"[bold]↑↓[/bold] navigate  [bold]ENTER[/bold]=edit&retry  [bold]ESC[/bold]=cancel{rc_str}"
                )
            )

        def _exit_browsing(self) -> None:
            self._mode = "normal"
            self._history_idx = None
            self.load_text(self._saved_text)
            self._saved_text = ""
            self.move_cursor(self.document.end)
            self.post_message(self.HintChanged(""))

        def _enter_editing(self) -> None:
            self._mode = "editing"
            self._edit_source_idx = self._history_idx
            rc = self._remove_count_for(self._edit_source_idx)
            rc_str = self._removal_hint(rc)
            self.post_message(
                self.HintChanged(
                    f"[bold]ENTER[/bold]=retry  [bold]ESC[/bold]=cancel{rc_str}"
                )
            )

        def _post_completion(self) -> None:
            self.post_message(
                PromptInput.CompletionChanged(self._comp_matches, self._comp_idx)
            )

        def _clear_completions(self) -> None:
            self._comp_matches = []
            self._comp_idx = -1
            self._post_completion()

        def _fill_completion(self) -> None:
            """Replace input text with the currently selected (or first) completion."""
            if not self._comp_matches:
                return
            idx = max(self._comp_idx, 0)
            cmd, _, takes_arg = self._comp_matches[idx]
            filled = cmd + (" " if takes_arg else "")
            self._comp_suppress_update = True
            self.load_text(filled)
            self.move_cursor(self.document.end)

        def on_text_area_changed(self, _event) -> None:
            if self._comp_suppress_update:
                self._comp_suppress_update = False
                return
            if self._mode != "normal":
                return
            text = self.text
            if text.startswith("/"):
                text_parts = text.split()
                cmd_part = text_parts[0] if text_parts else text
                self._comp_matches = _match_commands(cmd_part)
            elif text.startswith(":"):
                text_parts = text.split()
                cmd_part = text_parts[0] if text_parts else text
                self._comp_matches = []
                try:
                    from agent.project_commands import ProjectCommandLoader

                    cfg = self.app._server._agent.config
                    self._comp_matches = ProjectCommandLoader(cfg).match(cmd_part)
                except Exception:
                    pass
            else:
                self._comp_matches = []
            self._comp_idx = -1
            self._post_completion()

        def _on_key(self, event) -> None:
            if self._mode == "normal":
                if self._comp_matches:
                    if event.key == "tab":
                        event.prevent_default()
                        # A single match means "accept": fill it and dismiss the
                        # dropdown so the input stops intercepting keys (otherwise
                        # tab/arrows/enter keep being swallowed and the box looks
                        # frozen). Multiple matches: cycle through them.
                        if len(self._comp_matches) == 1:
                            self._comp_idx = 0
                            self._fill_completion()
                            self._clear_completions()
                        else:
                            self._comp_idx = (self._comp_idx + 1) % len(self._comp_matches)
                            self._fill_completion()
                            self._post_completion()
                        return
                    if event.key == "down":
                        event.prevent_default()
                        self._comp_idx = (self._comp_idx + 1) % len(self._comp_matches)
                        self._post_completion()
                        return
                    if event.key == "up":
                        event.prevent_default()
                        self._comp_idx = (self._comp_idx - 1) % len(self._comp_matches)
                        self._post_completion()
                        return
                    if event.key == "escape":
                        event.prevent_default()
                        self._clear_completions()
                        return

                if event.key == "up" and not self.text.strip():
                    event.prevent_default()
                    if self._history:
                        self._saved_text = self.text
                        self._enter_browsing(len(self._history) - 1)
                    return
                if event.key in ("shift+enter", "alt+enter", "ctrl+j", "ctrl+enter"):
                    event.prevent_default()
                    self._clear_completions()
                    self.insert("\n")
                    return
                if event.key == "enter":
                    event.prevent_default()
                    text = self.text.strip()
                    if (self._comp_matches and self._comp_idx >= 0
                            and text != self._comp_matches[self._comp_idx][0]):
                        # Highlighted with the arrows: take it, do not send "/mo".
                        self._fill_completion()
                        self._clear_completions()
                        return
                    if text:
                        self._clear_completions()
                        self.post_message(PromptInput.Submitted(self, text))
                        self.clear()

            elif self._mode == "browsing":
                if event.key == "up":
                    event.prevent_default()
                    if self._history_idx is not None and self._history_idx > 0:
                        self._enter_browsing(self._history_idx - 1)
                elif event.key == "down":
                    event.prevent_default()
                    if self._history_idx is not None:
                        if self._history_idx < len(self._history) - 1:
                            self._enter_browsing(self._history_idx + 1)
                        else:
                            self._exit_browsing()
                elif event.key == "escape":
                    event.prevent_default()
                    self._exit_browsing()
                elif event.key == "enter":
                    event.prevent_default()
                    self._enter_editing()
                else:
                    self._exit_browsing()

            elif self._mode == "editing":
                if event.key == "escape":
                    event.prevent_default()
                    self._mode = "browsing"
                    if self._edit_source_idx is not None:
                        self._enter_browsing(self._edit_source_idx)
                elif event.key in ("shift+enter", "alt+enter", "ctrl+j", "ctrl+enter"):
                    event.prevent_default()
                    self.insert("\n")
                elif event.key == "enter":
                    event.prevent_default()
                    text = self.text.strip()
                    if text:
                        rc = self._remove_count_for(self._edit_source_idx)
                        self.post_message(PromptInput.HistorySubmitted(self, text, rc))
                        self._mode = "normal"
                        self._history_idx = None
                        self._edit_source_idx = None
                        self.clear()
                        self.post_message(self.HintChanged(""))

    # ── paths view ────────────────────────────────────────────────────────────

    class PathGrantRow(Static):
        """One row per PathGrant in the paths tab."""

        DEFAULT_CSS = "PathGrantRow { height: auto; }"

        class Accepted(Message):
            def __init__(self, path) -> None:
                super().__init__()
                self.path = path

        class Rejected(Message):
            def __init__(self, path) -> None:
                super().__init__()
                self.path = path

        def __init__(self, grant, **kwargs) -> None:
            super().__init__(**kwargs)
            self._grant = grant

        def compose(self):
            from textual.containers import Horizontal as _H
            from textual.widgets import Button as _Btn
            g = self._grant
            mode_color = t.success if g.mode == "rw" else t.warning
            origin_colors = {
                "default": t.text_dim,
                "user": t.success,
                "agent": t.warning,
            }
            oc = origin_colors.get(g.origin, t.text_dim)
            state_icon = "⚠ " if g.state == "pending" else "  "
            label = (
                f"{state_icon}[bold]{_tesc(str(g.path))}[/bold]"
                f"  [{oc}]{g.origin}[/{oc}]"
                f"  [{mode_color}]{g.mode.upper()}[/{mode_color}]"
            )
            if g.state == "pending":
                label += f"  [{t.warning}]{_tesc('[pending]')}[/{t.warning}]"
            with _H(classes="grant-row"):
                yield Static(label, markup=True, classes="grant-path-label")
                if g.state == "pending":
                    yield _Btn("Accept", id="grant-accept", variant="success", classes="grant-btn")
                    yield _Btn("Reject", id="grant-reject", variant="error", classes="grant-btn")

        def on_button_pressed(self, event) -> None:
            bid = event.button.id or ""
            path = self._grant.path
            if bid == "grant-accept":
                self.post_message(PathGrantRow.Accepted(path))
                event.stop()
            elif bid == "grant-reject":
                self.post_message(PathGrantRow.Rejected(path))
                event.stop()

    class PathsView(Static):
        """Paths tab: list of accessible paths with Accept/Reject for pending."""

        DEFAULT_CSS = "PathsView { height: 1fr; }"

        class AddPathClicked(Message):
            pass

        def compose(self):
            from textual.containers import VerticalScroll as _VS, Horizontal as _H
            from textual.widgets import Button as _Btn
            yield Static(
                f"[bold]Accessible Paths[/bold]  [{t.text_dim}]— paths the agent can read/write[/{t.text_dim}]",
                markup=True,
                id="paths-header",
            )
            yield _VS(id="paths-rows")
            with _H(id="paths-actions-row"):
                yield _Btn("+ Add path", id="btn-add-path", classes="add-path-btn")

        def refresh_grants(self) -> None:
            from agent.security import path_grants as _pg
            try:
                rows = self.query_one("#paths-rows")
            except Exception:
                return
            for child in list(rows.children):
                child.remove()
            grants = _pg.get_all()
            if not grants:
                rows.mount(Static(f"[{t.text_dim}](no grants)[/{t.text_dim}]", markup=True))
            for g in grants:
                rows.mount(PathGrantRow(g))

        def on_button_pressed(self, event) -> None:
            if (event.button.id or "") == "btn-add-path":
                self.post_message(PathsView.AddPathClicked())
                event.stop()

    # ── async event messages ──────────────────────────────────────────────────

    ToolCallEvent = _events.ToolCallEvent
    ToolResultEvent = _events.ToolResultEvent
    TokenStreamEvent = _events.TokenStreamEvent
    IterationProgressEvent = _events.IterationProgressEvent
    PhaseEvent = _events.PhaseEvent
    InjectedMessageEvent = _events.InjectedMessageEvent
    ReasoningTokenEvent = _events.ReasoningTokenEvent
    ContextSizeEvent = _events.ContextSizeEvent

    # ── placeholder text ──────────────────────────────────────────────────────

    _PLACEHOLDER_Q = (
        "[bold]Q — User questions[/bold]\n\n"
        "[dim]Placeholder.[/dim] Will show the conversation rephrased as a single\n"
        "concise statement representing the user's intent or question per turn.\n\n"
        "[dim]Useful for reviewing what was actually asked without re-reading full turns.[/dim]"
    )
    _PLACEHOLDER_A = (
        "[bold]A — Agent answers[/bold]\n\n"
        "[dim]Placeholder.[/dim] Will show agent responses summarized into a single\n"
        "actionable statement or conclusion per turn.\n\n"
        "[dim]Useful for extracting decisions or outcomes from long agentic runs.[/dim]"
    )
    _PLACEHOLDER_SPARSE = (
        "[bold]sparse — Condensed dialogue[/bold]\n\n"
        "[dim]Placeholder.[/dim] Will show the full conversation with each entry\n"
        "shortened to its essential content, preserving the dialogue structure.\n\n"
        "[dim]Useful for skimming long sessions without losing the back-and-forth shape.[/dim]"
    )

    return SimpleNamespace(
        _one_line=_one_line,
        TokenBar=TokenBar,
        ContextBreakdownBar=ContextBreakdownBar,
        OutputBreakdownBar=OutputBreakdownBar,
        ConversationView=ConversationView,
        SysView=SysView,
        JumpToTurn=JumpToTurn,
        ExpandTurn=ExpandTurn,
        TurnDetailScreen=TurnDetailScreen,
        SessionPickerScreen=SessionPickerScreen,
        PermissionScreen=PermissionScreen,
        PassphraseScreen=PassphraseScreen,
        ToolCallDetailScreen=ToolCallDetailScreen,
        FileDiffScreen=FileDiffScreen,
        ChangesetFilesScreen=ChangesetFilesScreen,
        ModelCallsScreen=ModelCallsScreen,
        ModelsScreen=ModelsScreen,
        EffortChip=EffortChip,
        _QALineTrackingMixin=_QALineTrackingMixin,
        QView=QView,
        AView=AView,
        QSummaryView=QSummaryView,
        ASummaryView=ASummaryView,
        SparseView=SparseView,
        ContextPanel=ContextPanel,
        GitStatusBar=GitStatusBar,
        ModelStatusBar=ModelStatusBar,
        HintBar=HintBar,
        CompletionBar=CompletionBar,
        PromptInput=PromptInput,
        ToolCallEvent=ToolCallEvent,
        ToolResultEvent=ToolResultEvent,
        TokenStreamEvent=TokenStreamEvent,
        IterationProgressEvent=IterationProgressEvent,
        PhaseEvent=PhaseEvent,
        InjectedMessageEvent=InjectedMessageEvent,
        ReasoningTokenEvent=ReasoningTokenEvent,
        ContextSizeEvent=ContextSizeEvent,
        _PLACEHOLDER_Q=_PLACEHOLDER_Q,
        _PLACEHOLDER_A=_PLACEHOLDER_A,
        _PLACEHOLDER_SPARSE=_PLACEHOLDER_SPARSE,
        PathGrantRow=PathGrantRow,
        PathsView=PathsView,
    )
