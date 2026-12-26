"""Module state that belongs to one agent session, not to the process.

Some modules keep notes about "the session": which tools find_tools switched
on, how full the context is, which hints were given, what was already tried.
A scheduled job runs a second agent in the same process, and with plain module
globals it reset those notes under the user's session and wrote its own there.

Such a module asks ``state(key, factory)`` for its object on every use. Code
inside ``isolated()`` gets objects of its own; all other code shares one set.
The scope is a ContextVar, so it follows tasks, and threads started with
``asyncio.to_thread`` or a copied context.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, TypeVar

T = TypeVar("T")

_process: dict[str, object] = {}
_scope: ContextVar[dict[str, object] | None] = ContextVar("session_scope", default=None)


def state(key: str, factory: Callable[[], T]) -> T:
    """The current session's object for *key*, made by *factory* on first use."""
    scope = _scope.get()
    if scope is None:
        scope = _process
    if key not in scope:
        scope.setdefault(key, factory())
    return scope[key]  # type: ignore[return-value]


@contextmanager
def isolated():
    """Run the body, and what it starts, with session state of its own."""
    token = _scope.set({})
    try:
        yield
    finally:
        _scope.reset(token)
