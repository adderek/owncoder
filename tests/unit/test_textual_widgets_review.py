"""Review 2026-12-26-agent-review-rest, step 10: ui/textual_widgets.py."""
from __future__ import annotations

import asyncio
import json
import types
from pathlib import Path

import pytest
from textual.app import App

from agent.config.models import ThemeConfig
from agent.security import vault
from agent.ui import prefs
from agent.ui.textual_widgets import build_widget_classes

_w = build_widget_classes(ThemeConfig())
ODD = "rm -rf [A-Z]* [$HOME] [ERROR] x[0] \\"


class _Server:
    def __init__(self, *messages):
        self.messages = [{"role": r, "content": c, **kw} for r, c, kw in messages]

    def get_messages(self):
        return self.messages


class _App(App):
    _wrap_enabled = True
    _wt = _w

    def __init__(self, *widgets, server=None):
        super().__init__()
        self._widgets = widgets
        self._server = server or _Server()
        self.got = []

    def compose(self):
        yield from self._widgets

    def on_prompt_input_history_submitted(self, event):
        self.got.append((event.value, event.remove_count))

    def on_prompt_input_submitted(self, event):
        self.got.append(event.value)

    def on_expand_turn(self, event):
        self.got.append(event.q_data["content"])


def _run(app, steps, size=(100, 40)):
    async def go():
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await steps(pilot)
    asyncio.run(go())


def _shown(widget) -> str:
    return widget.render().plain if hasattr(widget.render(), "plain") else str(widget.render())


def _texts(screen) -> str:
    from textual.widgets import Button, Static
    out = [str(w.label) for w in screen.query(Button)]
    out += [_shown(w) for w in screen.query(Static) if not isinstance(w, Button)]
    return "\n".join(out)


# ── text is shown as it is ───────────────────────────────────────────────────

def test_permission_prompt_shows_the_whole_command():
    app = _App()

    async def steps(pilot):
        app.push_screen(_w.PermissionScreen(f"run: {ODD}", [f"Allow {ODD}", "Deny"], None))
        await pilot.pause()
        text = _texts(app.screen)
        assert f"run: {ODD}" in text and f"Allow {ODD}" in text
    _run(app, steps)


def test_turn_detail_shows_odd_names():
    app = _App()

    async def steps(pilot):
        app.push_screen(_w.TurnDetailScreen(
            0, {"content": "q"},
            {"content": "a", "tool_calls": ["tool[X]", "[/bold]"],
             "modified_files": [{"path": "app/[Slug]/[/x].py", "added": 1, "removed": 0}]}))
        await pilot.pause()
        text = _texts(app.screen)
        assert "tool[X]" in text and "[/bold]" in text and "app/[Slug]/[/x].py" in text
    _run(app, steps)


def test_completion_shows_upper_case_brackets():
    bar = _w.CompletionBar(markup=True)
    app = _App(bar)

    async def steps(pilot):
        bar.styles.height = 5
        bar.set_completions([("/x", "do [PATH] or [name]", True)], 0)
        await pilot.pause()
        assert "do [PATH] or [name]" in bar.lines[0].text
    _run(app, steps)


def test_pending_grant_says_so_and_takes_any_path():
    grants = [types.SimpleNamespace(path=Path(p), mode="ro", origin="agent", state="pending")
              for p in ("/home/me/c++ (stary)/zażółć@1", "/tmp/[X]")]
    rows = [_w.PathGrantRow(g) for g in grants]
    app = _App(*rows)

    async def steps(pilot):
        text = _texts(app.screen)
        assert text.count("[pending]") == 2 and "/tmp/[X]" in text and "zażółć@1" in text
    _run(app, steps)


def test_missing_diff_is_plain_text():
    app = _App()

    async def steps(pilot):
        app.push_screen(_w.FileDiffScreen({"path": "nope.py"}))
        await pilot.pause()
        text = _texts(app.screen)
        assert "No diff available for nope.py" in text and "[dim]" not in text
    _run(app, steps)


# ── tool detail ──────────────────────────────────────────────────────────────

def test_long_result_says_that_it_is_cut(tmp_path):
    (tmp_path / "tool_calls.jsonl").write_text(json.dumps(
        {"tool": "t", "turn": 1, "result": "x" * 5000}) + "\n")
    app = _App()

    async def steps(pilot):
        app.push_screen(_w.ToolCallDetailScreen("t", 1, tmp_path))
        await pilot.pause()
        assert "1,000 more characters" in _texts(app.screen)
    _run(app, steps)


def test_details_of_a_sealed_session(tmp_path):
    pytest.importorskip("cryptography")
    vault.set_mode("vault")
    try:
        vault.unlock("pw", tmp_path)
        vault.append_jsonl(tmp_path / "tool_calls.jsonl", {"tool": "t", "turn": 1, "result": "r"})
        vault.append_jsonl(tmp_path / "reasoning.jsonl", {"turn": 1, "content": "why"})
        assert len(_w.ToolCallDetailScreen("t", 1, tmp_path)._load_records()) == 1
        assert _w.TurnDetailScreen(0, {"turn_id": 1}, {}, tmp_path)._has_reasoning()
    finally:
        vault.lock()
        vault.set_mode("standard")


# ── clicks ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("view,offset", [("QView", 0), ("AView", 0), ("SparseView", 1)])
def test_click_below_a_long_entry_opens_the_right_turn(view, offset):
    log = getattr(_w, view)(markup=True, wrap=True)
    app = _App(log)
    long = "word " * 60 + "\nsecond\nthird"

    async def steps(pilot):
        log.load_history([(1, {"content": long}, {"content": long}),
                          (2, {"content": "two"}, {"content": "two"})])
        await pilot.pause()
        row = next(i for i, ln in enumerate(log.lines) if "two" in ln.text)
        await pilot.click(log, offset=(30, row))
        await pilot.click(log, offset=(30, 2))
        await pilot.pause()
        assert app.got == ["two", long]
    _run(app, steps)


# ── permission keys ──────────────────────────────────────────────────────────

def test_typing_when_the_prompt_appears_is_not_consent():
    app = _App()
    answers = []

    async def steps(pilot):
        app.push_screen(_w.PermissionScreen("rm", ["Allow", "Deny"], None), answers.append)
        await pilot.pause()
        for key in "s1 a1":
            await pilot.press("space" if key == " " else key)
        assert answers == []
        await pilot.pause(0.6)
        await pilot.press("1")
        await pilot.pause()
        assert answers == ["Allow"]
    _run(app, steps)


def test_escape_denies_at_once():
    app = _App()
    answers = []

    async def steps(pilot):
        app.push_screen(_w.PermissionScreen("rm", ["Allow"], None), answers.append)
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert answers == [""]
    _run(app, steps)


# ── prompt history ───────────────────────────────────────────────────────────

def _prompt(history):
    p = _w.PromptInput()
    p_history = list(history)

    def fill():
        p._history = list(p_history)
    return p, fill


async def _edit_entry(pilot, ups):
    for _ in range(ups):
        await pilot.press("up")
    await pilot.press("enter")
    await pilot.press("enter")
    await pilot.pause()


def test_prompt_of_an_earlier_session_removes_nothing():
    p, fill = _prompt(["old one", "old two", "now"])
    app = _App(p, server=_Server(("user", "now", {}), ("assistant", "a", {})))

    async def steps(pilot):
        fill()
        p.focus()
        await _edit_entry(pilot, 2)
        assert app.got == [("old two", 0)]
    _run(app, steps)


def test_notes_and_repeated_prompts_are_counted_right():
    p, fill = _prompt(["first", "again"])
    app = _App(p, server=_Server(
        ("user", "first", {}), ("assistant", "a", {}),
        ("user", "note", {"_injected_kind": "verify"}), ("assistant", "a", {}),
        ("user", "again", {}), ("assistant", "a", {}),
        ("user", "again", {}), ("assistant", "a", {})))

    async def steps(pilot):
        fill()
        p.focus()
        await _edit_entry(pilot, 2)
        assert app.got == [("first", 3)]
    _run(app, steps)


def test_cut_keeps_what_was_before_the_prompt():
    from agent.ui.typed_history import cut_last
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "one"},
            {"role": "assistant", "content": "a"}, {"role": "user", "content": "two"},
            {"role": "user", "content": "n", "_injected_kind": "x"}]
    assert cut_last(msgs, 0) == msgs
    assert cut_last(msgs, 1) == msgs[:3]
    assert cut_last(msgs, 2) == msgs[:1]


@pytest.mark.parametrize("mode", ["incognito", "private"])
def test_prompts_are_not_saved_off_the_record(mode):
    p = _w.PromptInput()

    async def steps(pilot):
        p.add_to_history("secret plan")
    vault.set_mode(mode)
    try:
        _run(_App(p), steps)
    finally:
        vault.set_mode("standard")
    assert not prefs.get_prefs_path().exists()


def test_prompts_typed_off_the_record_are_not_saved_later():
    p = _w.PromptInput()

    async def steps(pilot):
        p.add_to_history("open")
        vault.set_mode("incognito")
        p.add_to_history("secret plan")
        vault.set_mode("standard")
    try:
        _run(_App(p), steps)
    finally:
        vault.set_mode("standard")
    assert prefs.load_prefs()["input_history"] == ["open"]


def test_two_sessions_do_not_drop_each_others_prompts():
    p = _w.PromptInput()

    async def steps(pilot):
        p.add_to_history("mine")
        prefs.save_prefs({"input_history": ["theirs"], "chat_wrap": "wrap"})
    _run(_App(p), steps)
    assert prefs.load_prefs() == {"input_history": ["theirs", "mine"], "chat_wrap": "wrap"}


# ── completion and session picker ────────────────────────────────────────────

def test_enter_takes_the_highlighted_command():
    p = _w.PromptInput()
    app = _App(p)

    async def steps(pilot):
        p.focus()
        await pilot.press("slash", "m", "o")
        await pilot.pause()
        want = p._comp_matches[1][0]
        await pilot.press("down", "down", "enter")
        await pilot.pause()
        assert app.got == [] and p.text.strip() == want
        await pilot.press("enter")
        await pilot.pause()
        assert app.got == [want]
    _run(app, steps)


def test_session_picker_takes_the_row_the_user_sees():
    names = ["alpha", "alphabet", "beta", "alpine"]

    def search(query, semantic):
        return [{"id": n, "name": n} for n in names if query in n]
    app = _App()
    got = []

    async def steps(pilot):
        app.push_screen(_w.SessionPickerScreen(search), got.append)
        await pilot.pause()
        await pilot.press("a", "l", "p")
        await pilot.press("enter")
        await pilot.pause()
        assert got == ["alpha"]
    _run(app, steps)


def test_session_picker_row_can_be_chosen_with_the_arrows():
    def search(query, semantic):
        return [{"id": n, "name": n} for n in ("one", "two")]
    app = _App()
    got = []

    async def steps(pilot):
        app.push_screen(_w.SessionPickerScreen(search), got.append)
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()
        assert got == ["two"]
    _run(app, steps)
