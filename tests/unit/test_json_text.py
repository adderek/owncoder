"""Reading a model's JSON answer, and every place that does it."""
from __future__ import annotations

import json
import time

import pytest

GOOD = {"purpose": "adds", "notes": [1]}
J = json.dumps(GOOD)


@pytest.mark.parametrize("text", [
    J,
    f"```json\n{J}\n```",
    f"Here you go:\n```\n{J}\n```\nAnything else?",
    f"<think>maybe {{\"purpose\": \"wrong, and longer than the real answer is\"}}</think>\n{J}",
    f"I think {{this}} fits.</think>{J}",
    f"The set {{a, b}} is meant. {J} Use {{}} for none.",
    f"{J}\n\nNote: `{{x}}` is a placeholder.",
])
def test_finds_the_answer(text):
    from agent.core.json_text import extract_json
    assert extract_json(text) == GOOD


def test_kind_keys_and_nothing():
    from agent.core.json_text import extract_json
    assert extract_json("ids: [\"a\", \"b\"] ok", list) == ["a", "b"]
    assert extract_json('{"findings": [{"line": 1}]}', list) == [{"line": 1}]
    assert extract_json('[{"line": 1}]', keys=("findings",)) is None
    for nothing in (None, "", "no json", "{broken", "{" * 5000, "[" * 5000):
        assert extract_json(nothing) is None
    # Text about thoughts inside the answer is part of the answer.
    assert extract_json('{"a": "<think>x</think>"}') == {"a": "<think>x</think>"}


def test_a_part_of_a_cut_off_object_is_not_the_answer():
    from agent.core.json_text import extract_json
    assert extract_json('{"purpose": "x", "apis": {"a": 1}, "behaviour": "reads the fi') is None


def test_long_text_is_quick():
    from agent.core.json_text import extract_json
    t = time.monotonic()
    extract_json("{ x [ y " * 20000)
    assert time.monotonic() - t < 2


THINK = "<think>Is {it}? [yes]</think>\n"
TAIL = "\nHope {that} helps [1]."


def _wrapped(value):
    return THINK + json.dumps(value) + TAIL


def test_every_reader_copes_with_thoughts_and_remarks():
    from agent.memory.compactor import _parse_compaction_output
    from agent.memory.reflector import _parse_rules
    from agent.memory.session_namer import _coerce_meta
    from agent.memory.skill_distiller import _parse_skills
    from agent.rag.judge import _parse as judge
    from agent.security.review import _parse as findings
    from agent.tools.ask_internet.main import _coerce
    from agent.tools.review_changes.main import _parse_review

    assert _parse_rules(_wrapped({"rules": [{"r": 1}]})) == [{"r": 1}]
    assert _parse_rules(_wrapped([{"r": 1}])) == [{"r": 1}]
    assert _parse_skills(_wrapped({"skills": [{"s": 1}]})) == [{"s": 1}]
    assert _coerce_meta(_wrapped({"name": "Fix", "summary": "s"}))["name"] == "Fix"
    assert judge(_wrapped({"changed": False, "reason": "same"}))["reason"] == "same"
    assert findings(_wrapped([{"line": 3}, {"line": 4}])) == [{"line": 3}, {"line": 4}]
    assert _coerce(_wrapped({"answer": "42", "sources": ["u"]}))["answer"] == "42"
    assert _parse_review(_wrapped({"findings": [{"a": 1}]}))["findings"] == [{"a": 1}]
    assert _parse_compaction_output("<facts>```json\n{\"a\": 1}\n```</facts>")[0] == {"a": 1}


def test_a_bare_list_of_findings_is_not_a_clean_review():
    from agent.tools.review_changes.main import _parse_review
    assert _parse_review('[{"severity": "high", "summary": "broken"}]') is None
