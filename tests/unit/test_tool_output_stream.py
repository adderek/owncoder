"""Tool results reach the UI, not just the fact that a tool ran.

The turn engine had the result text in hand and told the UIs only the name
and a boolean, so "⚙ read_file ✓" was all a reader ever got.
"""
import inspect
import json
from pathlib import Path

import pytest

from agent.tests._test_helpers import web_source
from agent.ui.http.util import _result_preview

APP_JS = (Path(__file__).resolve().parents[2] / "ui" / "static" / "app.js"
          ).read_text(encoding="utf-8")
UI = Path(__file__).resolve().parents[2] / "ui"


class TestCallbackPlumbing:
    @pytest.mark.parametrize("mod,fn", [
        ("agent.core.turn", "run_turn"),
        ("agent.core.agent", None),
        ("agent.ui_server.local", None),
        ("agent.ui_server.remote_bridge", None),
        ("agent.ui_server.protocol", None),
    ])
    def test_every_layer_accepts_it(self, mod, fn):
        import importlib
        m = importlib.import_module(mod)
        src = inspect.getsource(m)
        assert "on_tool_record" in src, mod

    def test_it_is_optional_everywhere(self):
        """Existing UIs pass none of it and must keep working."""
        import agent.core.turn as turn
        sig = inspect.signature(turn.run_turn)
        assert sig.parameters["on_tool_record"].default is None

    async def test_the_record_is_the_side_log_row_and_a_failing_callback_is_harmless(
            self, monkeypatch, tmp_path):
        """One shape, so a reader of either sees the same fields."""
        import json
        from types import SimpleNamespace as NS

        import agent.core.turn as turn
        from agent.config import Config
        from agent.memory.side_log import SideLogWriter

        call = NS(id="c1", function=NS(name="list_files", arguments='{"path": "."}'))
        answers = [NS(content=None, tool_calls=[call]), NS(content="done", tool_calls=None)]

        async def create(**kw):
            return NS(choices=[NS(message=answers.pop(0), finish_reason="stop")], usage=None)

        async def execute(tc, config=None):
            return '{"files": []}'

        records = []

        def on_tool_record(rec):
            records.append(rec)
            raise RuntimeError("broken UI")

        monkeypatch.setattr(turn, "execute_tool", execute)
        cfg = Config()
        cfg.llm.narration_fallback = False
        reply, _ = await turn.run_turn(
            [{"role": "user", "content": "go"}], cfg,
            NS(chat=NS(completions=NS(create=create))),
            on_tool_record=on_tool_record, side_log=SideLogWriter(tmp_path), turn_index=3)
        assert reply == "done"
        row = json.loads((tmp_path / "tool_calls.jsonl").read_text().splitlines()[0])
        assert len(records) == 1 and records[0].items() <= row.items()
        assert {"turn", "tool_call_id", "tool", "arguments", "result", "ok",
                "duration_ms"} <= set(records[0])


class TestParallelMode:
    """The IPC boundary carries it too, or it would silently vanish there."""

    def test_the_record_survives_the_wire(self):
        from agent.ipc.messages import ToolRecordEvent, event_from_wire

        rec = {"turn": 3, "tool_call_id": "c1", "tool": "bash",
               "arguments": {"cmd": "ls"}, "result": "a\nb", "ok": True,
               "duration_ms": 12.5}
        back = event_from_wire(ToolRecordEvent(rec).to_wire())
        assert isinstance(back, ToolRecordEvent)
        assert back.record == rec

    def test_the_controller_forwards_it(self):
        src = inspect.getsource(__import__("agent.ipc.controller", fromlist=["x"]))
        assert "_safe_call(on_tool_record, event.record)" in src

    def test_the_worker_sends_it(self):
        src = inspect.getsource(__import__("agent.ipc.agent_worker", fromlist=["x"]))
        assert "on_tool_record=_on_tool_record" in src


class TestPreview:
    def test_it_unwraps_the_common_envelopes(self):
        assert _result_preview(json.dumps({"output": "hello"})) == "hello"
        assert _result_preview(json.dumps({"stdout": "out"})) == "out"
        assert _result_preview(json.dumps({"error": "nope"})) == "nope"

    def test_an_unrecognised_envelope_is_shown_as_json(self):
        assert _result_preview(json.dumps({"rows": 3})) == '{\n  "rows": 3\n}'

    def test_plain_text_passes_through(self):
        assert _result_preview("just text") == "just text"

    def test_it_is_capped(self):
        """Tool output is unbounded and goes to every connected client."""
        out = _result_preview("x" * 9000)
        assert len(out) == 4001 and out.endswith("…")

    def test_nothing_is_not_a_crash(self):
        assert _result_preview(None) == ""


class TestHttpEvent:
    def test_the_event_is_published(self):
        src = web_source()
        i = src.index("on_tool_record=lambda rec:")
        block = src[i:i + 400]
        assert '"type": "tool_io"' in block
        assert "_result_preview(rec.get(\"result\"))" in block

    def test_the_browser_attaches_it_to_the_right_fold(self):
        i = APP_JS.index("ev.type === 'tool_io'")
        assert "toolOutput(ev.name" in APP_JS[i:i + 120]

    def test_folds_awaiting_their_text_are_bounded(self):
        """A backend that never sends it must not leak elements."""
        i = APP_JS.index("function toolResult(")
        assert "if (q.length > 20) q.shift();" in APP_JS[i:i + 600]

    def test_output_is_inserted_as_text_not_html(self):
        i = APP_JS.index("function toolOutput(")
        body = APP_JS[i:APP_JS.index("\n}", i)]
        assert "body.textContent = text;" in body
        assert "innerHTML" not in body
