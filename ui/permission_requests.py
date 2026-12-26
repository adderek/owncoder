"""Permission prompts waiting for an answer over HTTP (full UI and sidecar).

One turn can raise several at once: a batch of tool calls runs in parallel and
each call asks for itself. Every prompt therefore has an id, and an answer
without the right id is refused: a late click, or a second tab, must not approve
a different command that happens to offer the same options.
"""
from __future__ import annotations

import asyncio
import secrets
import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class _Request:
    question: str
    options: list
    timeout: float | None
    deadline: float | None      # time.monotonic()
    fut: asyncio.Future


class PermissionRequests:
    """`ask` runs on the agent's event loop; `answer` and `pending` are called
    from HTTP handler threads."""

    def __init__(self, publish: Callable[[dict], None]) -> None:
        self._publish = publish
        self._requests: dict[str, _Request] = {}

    async def ask(self, question: str, options: list, timeout: float | None) -> str:
        """Publish the prompt and wait. "" = no answer, which denies."""
        rid = secrets.token_hex(8)
        req = _Request(question, list(options), timeout,
                       None if timeout is None else time.monotonic() + timeout,
                       asyncio.get_running_loop().create_future())
        self._requests[rid] = req
        choice = ""
        try:
            self._publish(self._event(rid, req, timeout))
            choice = await asyncio.wait_for(req.fut, timeout=timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            # Also when the turn is aborted: the pages must drop their box.
            self._requests.pop(rid, None)
            self._publish({"type": "permission_done", "id": rid, "choice": choice})
        return choice

    def answer(self, rid: str, choice: str) -> bool:
        """False when *rid* is not waiting (any more) or *choice* is not one of
        its options: the permission engine reads an unknown answer as a denial,
        and a typo turned into "deny" would look like the agent misbehaving."""
        req = self._requests.get(rid)
        if req is None or choice not in req.options:
            return False
        if self._requests.pop(rid, None) is None:
            return False            # another tab answered first

        def _set() -> None:
            if not req.fut.done():
                req.fut.set_result(choice)

        req.fut.get_loop().call_soon_threadsafe(_set)
        return True

    def pending(self) -> list[dict]:
        """The waiting prompts as events, `timeout` = seconds left. For a page
        that loads (or reconnects) after they were published."""
        now = time.monotonic()
        return [self._event(rid, r, None if r.deadline is None else max(0.0, r.deadline - now))
                for rid, r in list(self._requests.items())]

    @staticmethod
    def _event(rid: str, req: _Request, timeout: float | None) -> dict:
        return {"type": "permission", "id": rid, "question": req.question,
                "options": list(req.options), "timeout": timeout}
