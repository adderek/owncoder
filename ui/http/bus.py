"""Events from the agent to every open browser tab."""
from __future__ import annotations

import collections
import queue
import threading


class _EventBus:
    """Thread-safe fan-out of JSON events to connected SSE clients."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: list[queue.Queue] = []
        # Events published before the first browser connects (startup warnings
        # replayed through agent/ui_notice.py). Held for the first subscriber,
        # bounded because nothing guarantees a browser ever shows up.
        self._backlog: "collections.deque[dict]" = collections.deque(maxlen=50)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2000)
        with self._lock:
            self._clients.append(q)
            held = list(self._backlog)
            self._backlog.clear()
        for event in held:
            try:
                q.put_nowait(event)
            except queue.Full:
                break
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            try:
                self._clients.remove(q)
            except ValueError:
                pass

    def count(self) -> int:
        """Connected SSE clients (browser tabs) right now."""
        with self._lock:
            return len(self._clients)

    def publish(self, event: dict, *, hold: bool = False) -> None:
        with self._lock:
            clients = list(self._clients)
            if not clients and hold:
                self._backlog.append(event)
                return
        for q in clients:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass
