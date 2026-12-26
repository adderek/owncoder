"""What the agent may reach: path grants, remote hosts, USB devices."""
from __future__ import annotations

import logging

from agent.ui.http.util import _agent_config
from agent.ui.slash_shared import NEEDS_LOCAL as _NEEDS_LOCAL

logger = logging.getLogger(__name__)


class AccessMixin:
    """Part of _HttpUI; uses its attributes."""

    def grants_info(self) -> dict:
        """Allowed paths of the active session — backs the Access panel."""
        from agent.security import path_grants
        return {
            "workdir": self.workdir(),
            "grants": [
                {"path": str(g.path), "mode": g.mode,
                 "origin": g.origin, "state": g.state,
                 "reason": getattr(g, "reason", "")}
                for g in path_grants.get_all()
            ],
            # Pre-approved allowance from the user config: a grant outside it
            # (or above its mode) is refused, so the panel needs to show it.
            "ceiling": [{"path": p, "mode": m}
                        for p, m in path_grants.ceiling()],
        }

    def grant_action(self, payload: dict) -> dict:
        """Access edits from the browser: add / remove / accept / reject.
        Results are snapshotted onto the session so they follow it."""
        from pathlib import Path as _P
        from agent.security import path_grants
        action = str(payload.get("action") or "")
        raw = str(payload.get("path") or "").strip()
        if not raw:
            return {"ok": False, "msg": "empty path"}

        def _do() -> tuple[bool, str]:
            if action == "add":
                p = _P(raw).expanduser()
                if not p.is_absolute():
                    p = _P(self.workdir()) / p
                p = p.resolve()
                if not p.exists():
                    return False, f"path does not exist: {p}"
                mode = "rw" if payload.get("mode") == "rw" else "ro"
                try:
                    path_grants.add_grant(p, mode)
                except path_grants.CeilingError as exc:
                    return False, str(exc)
                return True, f"granted {mode}: {p}"
            p = _P(raw)
            if action == "remove":
                ok = path_grants.remove_grant(p)
                return ok, "removed" if ok else "not found (or the default root grant)"
            if action == "accept":
                ok = path_grants.accept_grant(p)
                return ok, ("access granted" if ok else
                            "no such pending request (or it exceeds the "
                            "pre-approved ceiling)")
            if action == "reject":
                ok = path_grants.reject_grant(p)
                return ok, "request rejected" if ok else "no such pending request"
            return False, f"unknown action {action!r}"

        try:
            ok, msg = self._call_on_loop(_do)
            if ok and self.session is not None:
                def _persist() -> None:
                    self._sync_grants()
                    self.server.save_session(self.session)
                self._call_on_loop(_persist)
        except Exception as exc:
            logger.exception("http ui: grant action failed")
            return {"ok": False, "msg": f"failed: {exc}"}
        return {"ok": bool(ok), "msg": msg}

    def remote_info(self, check: str | None = None) -> dict:
        """[remote] SSH hosts — backs the Remote panel. Hosts come from the
        user config only; the panel can narrow (off, revoke) or answer the
        session prompt ahead (approve), never add hosts or pin keys."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"enabled": False, "hosts": [], "error": _NEEDS_LOCAL}
        from agent.tools.remote import hosts_info
        return hosts_info(cfg, check=check)

    def remote_action(self, payload: dict) -> dict:
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"ok": False, "msg": _NEEDS_LOCAL}
        action = str(payload.get("action") or "")
        name = str(payload.get("name") or "")
        if action == "check":
            info = self.remote_info(check=name)
            h = next((x for x in info["hosts"] if x["name"] == name), None)
            if h is None:
                return {"ok": False, "msg": f"no host {name!r}"}
            if h["problems"]:
                return {"ok": False, "msg": f"{name}: not ready — " + "; ".join(h["problems"])}
            res = h.get("check", "not checked")
            return {"ok": res == "ok",
                    "msg": f"{name}: connect OK" if res == "ok" else f"{name}: connect failed — {res}"}
        from agent.tools.remote import host_action
        ok, msg = host_action(cfg, action, name)
        return {"ok": ok, "msg": msg}

    def usb_info(self) -> dict:
        """[usb] panel: connected devices, which are shared, what is missing.
        Sharing itself is a config edit the user makes (the panel shows the
        text); the panel only re-reads the user's files."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"enabled": False, "devices": [], "error": _NEEDS_LOCAL}
        from agent.devices import usb
        return usb.info(cfg)

    def usb_snippet(self, sysname: str, name: str, desc: str, serial: bool) -> dict:
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"error": _NEEDS_LOCAL}
        from agent.devices import usb
        dev = next((d for d in usb.scan() if d["sysname"] == sysname), None)
        if dev is None:
            return {"error": f"device {sysname!r} is not connected"}
        return usb.snippet(dev, name, desc, cfg, serial=serial)

    def usb_action(self, payload: dict) -> dict:
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"ok": False, "msg": _NEEDS_LOCAL}
        if payload.get("action") != "reload":
            return {"ok": False, "msg": "unknown action"}
        from agent.devices import usb
        ok, msg = usb.reload_config(cfg)
        return {"ok": ok, "msg": msg}

    def _sync_grants(self) -> None:
        """Snapshot the live path grants and model setup onto the session
        before it's saved."""
        if self.session is None:
            return
        try:
            from agent.security import path_grants
            self.session.path_grants = path_grants.session_snapshot()
            cfg = _agent_config(self.server)
            # An unanswered restore offer means the stored setup is still the
            # user's; overwriting it with the live one would answer for them.
            if cfg is not None and self.model_restore is None:
                from agent.core.model_profiles import capture
                self.session.model_setup = capture(cfg)
            if not getattr(self.session, "working_dir", ""):
                from agent.memory.session import get_working_dir
                self.session.working_dir = str(get_working_dir())
        except Exception:
            logger.debug("http ui: grant sync failed", exc_info=True)
