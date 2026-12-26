"""agent.ui_server — abstraction layer between user interfaces and the backend.

Phase 1: LocalUIServer wraps Agent in-process.
Later: transport-backed UIServer enabling remote/multi-UI/multi-agent access.

build_ui_server() returns a LocalUIServer, optionally wrapped in a RemoteBridge
that publishes the session's event stream to a relay and accepts control frames
(config.ui_server.remote). The local TUI keeps rendering in parallel.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from .protocol import UIServerProtocol
from .local import LocalUIServer

if TYPE_CHECKING:
    from agent.core.agent import Agent

logger = logging.getLogger(__name__)

__all__ = ["UIServerProtocol", "LocalUIServer", "build_ui_server"]


def build_ui_server(agent: "Agent") -> Any:
    """LocalUIServer, wrapped for remote streaming when configured.

    Falls back to a plain LocalUIServer on any misconfiguration (missing url /
    token / e2e key) — a broken remote setup must never block the local UI.
    """
    inner = LocalUIServer(agent)
    cfg = getattr(agent.config, "ui_server", None)
    if cfg is None or not getattr(cfg, "remote", False):
        return inner
    if not cfg.relay_url:
        logger.warning("ui_server.remote set but relay_url empty — local only")
        return inner

    token = ""
    if cfg.relay_token_file:
        try:
            from pathlib import Path
            token = Path(cfg.relay_token_file).expanduser().read_text(encoding="utf-8").strip()
        except OSError as exc:
            logger.warning("ui_server: cannot read relay_token_file %s: %s — local only",
                           cfg.relay_token_file, exc)
            return inner
    if not token:
        logger.warning("ui_server.remote needs a readable relay_token_file — local only")
        return inner

    e2e = None
    if cfg.e2e_key_file:
        from agent.notify.crypto import load_box
        e2e = load_box(cfg.e2e_key_file)
        if e2e is None:
            # Fail closed: e2e requested but key unavailable — do not stream plaintext.
            logger.warning("ui_server: e2e key unavailable — remote UI disabled (local only)")
            return inner

    try:
        from .relay_link import RelayLink
        from .remote_bridge import RemoteBridge
        from .control_frames import ControlDispatcher
    except ImportError as exc:
        logger.warning("ui_server: remote deps unavailable (%s) — local only", exc)
        return inner

    # Inbound control (inject/stop/answer/set) applies to the inner server.
    # Remote-initiated chat (a remote client or a delegating peer agent) is routed
    # through the same external-prompt path as voice: it starts a turn when idle
    # or queues via inject when busy — never a concurrent second turn.
    def _on_remote_chat(text: str, frm: str = "") -> None:
        # Tag a peer-delegated request with its origin so the agent (and its
        # policy) can see it came from another agent and avoid bouncing it back.
        prompt = f"[delegated by {frm}] {text}" if frm else text
        inner.submit_external_prompt(prompt, source="remote")

    # A changeset event carries metadata only (no diff text — see
    # ipc/messages.ChangesetEvent), so a client that wants one file's diff asks
    # for it here. Same source as the local /api/changeset: the round's stored
    # diff, not the working tree.
    def _on_changeset_diff(turn: int, path: str) -> None:
        from agent.core.changeset import stored_diff
        from agent.ipc.messages import ChangesetDiffEvent
        from agent.ipc.wire import encode_event
        try:
            info = stored_diff(getattr(bridge, "session_id", ""), turn, path)
            link.send_frame(encode_event(ChangesetDiffEvent(
                turn_id=turn, path=path,
                diff=info.get("diff", ""), status=info.get("status", ""),
                binary=bool(info.get("binary")),
                truncated=bool(info.get("truncated")),
                error=info.get("error", ""),
            )))
        except Exception:
            logger.debug("ui_server: changeset diff request failed", exc_info=True)

    # Restrict what a remote client token can do (config.ui_server.remote_actions).
    # Defaults exclude `set`, so a lost phone cannot rewrite the agent's model,
    # autonomy or plan; the local UI is unaffected (it does not use the relay).
    # An empty list allows nothing; only None would mean "every action".
    allowed = set(cfg.remote_actions or ())
    dispatcher = ControlDispatcher(inner, on_chat=_on_remote_chat,
                                   on_changeset_diff=_on_changeset_diff,
                                   allowed_actions=allowed)
    link = RelayLink(cfg.relay_url, token, name=cfg.name,
                     on_frame=dispatcher.handle, e2e=e2e)
    if getattr(cfg, "expose_project", False):
        _announce_project(link, agent, cfg)
    # Expose the link for agent→agent delegation (the `delegate` tool reaches it).
    try:
        from agent.coord import peer
        peer.set_link(link, cfg.name)
    except Exception:  # pragma: no cover - delegation is best-effort
        logger.debug("ui_server: peer link registration failed", exc_info=True)
    logger.info("ui_server: remote streaming to %s", cfg.relay_url)
    # Bound after the dispatcher on purpose: _on_changeset_diff closes over
    # `bridge` to read the session a turn last ran under, and only runs once a
    # frame arrives — long after this returns.
    bridge = RemoteBridge(inner, link.send_frame)
    return bridge


def _announce_project(link, agent: "Agent", cfg) -> None:
    """Publish this agent's working dir as a relay project (opt-in, §4.4).

    Best-effort: a failure here must never break remote streaming, so the link
    stays up and the project simply does not appear in the roster.
    """
    try:
        from .registry import load_host_id, project_id, workdir_hash

        workdir = getattr(getattr(agent.config, "tools", None), "working_dir", ".")
        host_id = load_host_id()
        link.set_project(
            project_id(workdir, host_id),
            cfg.project_label or cfg.name,
            workdir_hash(workdir, host_id),
        )
    except Exception:  # pragma: no cover - announcement is best-effort
        logger.debug("ui_server: project announcement failed", exc_info=True)
