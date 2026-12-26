"""Which messages of a conversation the user typed, and cutting back to one.

Nudges, verify notes and goal checks are stored with role "user" too, so
counting role == "user" lands on a harness note.
"""
from __future__ import annotations


def typed_user_indices(msgs: list[dict]) -> list[int]:
    """Positions of messages the USER actually typed."""
    return [i for i, m in enumerate(msgs)
            if m.get("role") == "user" and not m.get("_injected_kind")
            and not m.get("_nudged") and isinstance(m.get("content"), str)
            and m["content"].strip()]


def turns_since(msgs: list[dict], text: str) -> int:
    """How many typed messages there are from the last one that says *text* to
    the end; 0 if this conversation has none."""
    typed = typed_user_indices(msgs)
    for n, i in enumerate(reversed(typed), start=1):
        if msgs[i]["content"].strip() == text.strip():
            return n
    return 0


def cut_last(msgs: list[dict], turns: int) -> list[dict]:
    """*msgs* without the last *turns* typed messages and all that followed them."""
    typed = typed_user_indices(msgs)
    if turns < 1 or not typed:
        return list(msgs)
    return list(msgs[:typed[-min(turns, len(typed))]])
