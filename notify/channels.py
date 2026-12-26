"""Notification channel implementations.

Capability tiers (what the endpoint can send back):
  display — nothing (read-only)
  choices — pick one of the offered options
  chat    — options + free text

CommandChannel: outbound only, pipe to shell command stdin.
RelayChannel: bidirectional websocket to a relay server (relay_server.py) —
incoming answers go to the broker via the on_answer callback.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

from agent.config.models import NotifyChannelConfig
from agent.notify.messages import NOTIFY_PROTOCOL_VERSION, Notice, Question

logger = logging.getLogger(__name__)

CAPABILITIES = ("display", "choices", "chat")
SEND_TIMEOUT_S = 10
RELAY_QUEUE_MAX = 1000
RELAY_BACKOFF_MAX_S = 60
# Cap inbound frames from a hostile/compromised relay. Must hold the largest
# legitimate frame: a chunked `voice` audio frame is base64 → JSON → e2e-encrypt
# → base64 again (~1.8x the raw chunk), so a ~40 KB audio chunk lands near 72 KB.
# 256 KB matches the relay server's own max_msg_bytes and leaves headroom; still
# bounded so a malicious relay can't exhaust memory.
RELAY_MAX_FRAME_BYTES = 256 * 1024

# Frames the relay itself broadcasts to every peer. They carry no user content,
# are never encrypted, and belong to no single consumer — so a client must skip
# them rather than judge them as peer traffic. ``presence`` in particular has a
# ``v`` field holding a roster revision counter, which readers have mistaken for
# a protocol version.
_RELAY_CONTROL_TYPES = frozenset({"presence", "hello"})


@runtime_checkable
class Channel(Protocol):
    name: str
    capability: str

    async def send(self, msg: "Notice | Question") -> bool:
        """Deliver message. Returns False on failure (logged, never raises)."""
        ...


class CommandChannel:
    """Pipe each message to a shell command's stdin.

    Covers ntfy/signal-cli/IRC bots via small adapter commands. The message
    is written to stdin — never interpolated into the command line — so
    message content cannot inject shell syntax. The command itself comes
    from the user's config and runs with the user's own privileges.
    """

    capability = "display"  # outbound only; cannot return answers

    def __init__(self, cfg: NotifyChannelConfig) -> None:
        self.cmd = cfg.cmd
        self.format = cfg.format
        self.name = cfg.name or f"command({cfg.cmd.split()[0] if cfg.cmd else '?'})"

    async def send(self, msg: "Notice | Question") -> bool:
        payload = json.dumps(msg.to_wire()) if self.format == "json" else msg.render_text()
        try:
            proc = await asyncio.create_subprocess_shell(
                self.cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await asyncio.wait_for(
                    proc.communicate((payload + "\n").encode()), timeout=SEND_TIMEOUT_S
                )
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
                logger.warning("notify channel %s: send timed out", self.name)
                return False
            except BaseException:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
                raise
            if proc.returncode != 0:
                logger.warning(
                    "notify channel %s: exit %s: %s",
                    self.name, proc.returncode, (stderr or b"").decode(errors="replace")[:200],
                )
                return False
            return True
        except OSError as exc:
            logger.warning("notify channel %s: %s", self.name, exc)
            return False


class RelayChannel:
    """Persistent websocket to a relay server (see relay_server.py).

    Outbound-only connection from the agent's machine (no listening port).
    Messages queue locally and a background task pumps them out, reconnecting
    with exponential backoff; the same task feeds incoming answer messages to
    on_answer (NotifyBroker validation). Queue overflow drops the oldest
    message with a warning — notifications are best-effort, never backpressure
    on the agent loop.
    """

    def __init__(self, cfg: NotifyChannelConfig, token: str, on_answer=None, e2e=None,
                 on_voice=None, on_update=None) -> None:
        self.url = cfg.url
        self.capability = cfg.capability
        self.name = cfg.name or f"relay({cfg.url})"
        self._token = token
        self._on_answer = on_answer
        self._on_voice = on_voice  # speech intake feed; None when speech disabled
        self._on_update = on_update  # update_query handler; None when no apk dir
        self._e2e = e2e  # E2EBox | None; when set, payloads encrypted both ways
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=RELAY_QUEUE_MAX)
        self._task: asyncio.Task | None = None

    async def send(self, msg: "Notice | Question") -> bool:
        return await self.send_raw(msg.to_wire())

    async def send_raw(self, wire_dict: dict) -> bool:
        """Queue an already-built wire dict (e2e-encrypted if enabled).

        Used by the update responder to push update_offer/update_chunk frames
        that are not Notice/Question messages."""
        self._ensure_task()
        if self._e2e is not None:
            wire_dict = self._e2e.encrypt(wire_dict)
        wire = json.dumps(wire_dict)
        while True:
            try:
                self._queue.put_nowait(wire)
                return True
            except asyncio.QueueFull:
                try:
                    self._queue.get_nowait()
                    logger.warning("notify channel %s: queue full — dropped oldest message", self.name)
                except asyncio.QueueEmpty:
                    pass

    def connect(self) -> None:
        """Start the connection proactively (without waiting for a first send).

        Needed for inbound delivery: answers and voice frames only arrive once
        the websocket is up, but the agent may receive before it ever sends a
        notice. Safe to call repeatedly; no-op once connected."""
        self._ensure_task()

    def _ensure_task(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._run())

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    async def _run(self) -> None:
        import websockets
        backoff = 1
        while True:
            try:
                # max_size caps inbound frames: a hostile/compromised relay can
                # only ever feed us tiny answer envelopes, so bound memory and
                # parse cost rather than accept the 1 MiB websockets default.
                async with websockets.connect(self.url, max_size=RELAY_MAX_FRAME_BYTES) as ws:
                    await ws.send(json.dumps({
                        "type": "hello", "role": "agent", "v": NOTIFY_PROTOCOL_VERSION,
                        "token": self._token, "name": self.name,
                    }))
                    backoff = 1
                    pumps = (
                        asyncio.create_task(self._pump_out(ws)),
                        asyncio.create_task(self._pump_in(ws)),
                    )
                    try:
                        done, _ = await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
                        for t in done:
                            t.result()  # surface the pump's exception to the reconnect loop
                    finally:
                        # Both pumps must die before reconnect — a surviving
                        # _pump_out would become a duplicate queue consumer.
                        for t in pumps:
                            t.cancel()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("notify channel %s: %s — reconnecting in %ss", self.name, exc, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, RELAY_BACKOFF_MAX_S)

    async def _pump_out(self, ws) -> None:
        while True:
            await ws.send(await self._queue.get())

    async def _pump_in(self, ws) -> None:
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            if self._on_answer is None and self._on_voice is None and self._on_update is None:
                continue
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(data, dict):
                continue
            # Relay housekeeping, not peer traffic: the roster is broadcast to
            # everyone and carries no user content, so it is never encrypted and
            # must not be mistaken for a plaintext message below.
            if data.get("type") in _RELAY_CONTROL_TYPES:
                continue
            if self._e2e is not None:
                # E2E mode: only encrypted envelopes accepted — a plaintext
                # message here is a downgrade attempt or misconfigured client.
                if data.get("type") != "enc":
                    logger.warning("notify channel %s: plaintext message dropped (e2e enabled)", self.name)
                    continue
                # An answer is single-use (question ids in the broker) and an
                # update query only asks: an old client keeps both, so it can
                # still fetch the build that stamps its messages.
                inner, why = self._e2e.receive(data, unstamped_ok=("answer", "update_query"))
                if inner is None:
                    logger.warning("notify channel %s: envelope dropped: %s", self.name, why)
                    continue
                bound_to = inner.get("to")
                if bound_to is not None and bound_to != self.name:
                    logger.warning("notify channel %s: message addressed to %r (relay redirect?) — dropped",
                                   self.name, bound_to)
                    continue
                data = inner
            msg_type = data.get("type")
            if msg_type == "answer" and self._on_answer is not None:
                self._on_answer(data)
            elif msg_type == "voice" and self._on_voice is not None:
                self._on_voice(data)
            elif msg_type == "update_query" and self._on_update is not None:
                # Stream the offer/chunks on a task so the inbound pump keeps
                # reading (and the reconnect logic still sees pump liveness).
                asyncio.get_running_loop().create_task(self._on_update(self, data))


def _read_relay_token(cfg: NotifyChannelConfig) -> "str | None":
    if not cfg.token_file:
        return None
    try:
        return Path(cfg.token_file).expanduser().read_text(encoding="utf-8").strip() or None
    except OSError as exc:
        logger.warning("notify: cannot read token_file %s: %s", cfg.token_file, exc)
        return None


def build_channel(
    cfg: NotifyChannelConfig,
    on_answer: "Callable[[dict], None] | None" = None,
    on_voice: "Callable[[dict], None] | None" = None,
) -> "Channel | None":  # noqa: C901 — dispatch over channel types
    """Build channel from config entry. Returns None (with log) on bad config —
    a misconfigured channel must not prevent agent startup."""
    if cfg.capability not in CAPABILITIES:
        logger.warning("notify: unknown capability %r — skipping channel", cfg.capability)
        return None
    if cfg.type == "command":
        if not cfg.cmd:
            logger.warning("notify: command channel without cmd — skipping")
            return None
        if cfg.capability != "display":
            logger.warning(
                "notify: command channel is outbound-only; capability %r downgraded to display",
                cfg.capability,
            )
        return CommandChannel(cfg)
    if cfg.type == "relay":
        if not cfg.url:
            logger.warning("notify: relay channel without url — skipping")
            return None
        token = _read_relay_token(cfg)
        if token is None:
            logger.warning("notify: relay channel needs a readable token_file — skipping")
            return None
        try:
            import websockets  # noqa: F401
        except ImportError:
            logger.warning("notify: websockets not installed (pip install 'local-code-agent[notify]') — skipping relay")
            return None
        e2e = None
        if cfg.e2e_key_file:
            from agent.notify.crypto import load_box
            e2e = load_box(cfg.e2e_key_file)
            if e2e is None:
                # Fail closed: e2e was requested — never fall back to plaintext.
                logger.warning("notify: e2e key unavailable — skipping relay channel %s", cfg.url)
                return None
        on_update = None
        if cfg.update_apk_dir:
            from agent.notify.updater import UpdateResponder
            on_update = UpdateResponder(cfg.update_apk_dir).handle
        return RelayChannel(cfg, token, on_answer, e2e=e2e, on_voice=on_voice,
                            on_update=on_update)
    logger.warning("notify: unknown channel type %r — skipping", cfg.type)
    return None
