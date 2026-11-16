"""Token estimate counts replayed reasoning; broken tool-call JSON never reaches the wire."""
import json

from agent.core.turn_setup import normalize_api_messages
from agent.memory.compactor import _count_tokens_approx


def test_estimate_counts_stored_reasoning():
    base = [{"role": "assistant", "content": "ok"}]
    with_r = [{"role": "assistant", "content": "ok", "_reasoning_content": "think " * 2000}]
    assert _count_tokens_approx(with_r) - _count_tokens_approx(base) >= 1500


def test_estimate_counts_wire_reasoning():
    m = [{"role": "assistant", "content": "", "reasoning_content": "step " * 1000}]
    assert _count_tokens_approx(m) >= 800


def test_estimate_matches_wire_copy():
    hist = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "x", "_reasoning_content": "because " * 500},
            {"role": "user", "content": "next"}]
    assert abs(_count_tokens_approx(hist) - _count_tokens_approx(normalize_api_messages(hist))) < 5


def _call(args):
    return {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": args}}


def test_broken_tool_arguments_replaced():
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [_call('{"path": "a", "content": "unterminated')]},
            {"role": "tool", "tool_call_id": "c1", "content": "error: missing field"}]
    out = normalize_api_messages(msgs)
    args = out[1]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(args) == {}


def test_valid_tool_arguments_untouched():
    good = json.dumps({"path": "a", "content": "b"})
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [_call(good)]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    assert normalize_api_messages(msgs)[1]["tool_calls"][0]["function"]["arguments"] == good
