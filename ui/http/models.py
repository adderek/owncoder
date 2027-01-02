"""Models, modes, token and cost figures."""
from __future__ import annotations

import logging

from agent.ui.http.util import _agent_config, _agent_of, _strip_rich

logger = logging.getLogger(__name__)


class ModelsMixin:
    """Part of _HttpUI; uses its attributes."""

    def simple_info(self) -> dict | None:
        """Simple where · model · effort view (core/simple_select.py); None when
        the agent is not local (a router-proxied backend owns its config)."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return None
        try:
            from agent.core import simple_select
            st = simple_select.state(cfg)
            st["label"] = simple_select.label(st)
            return st
        except Exception:
            logger.debug("http ui: simple state failed", exc_info=True)
            return None

    # Work modes offered by the header dropdown; /mode keeps the full list.
    MODE_PICK_CHOICES = ("private", "cloud", "paid-cloud")

    def mode_pick_info(self) -> dict | None:
        """Header work-mode dropdown: chosen yet? + each choice with the entry
        its default pool would start on. None when the agent is not local."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return None
        from agent.config.registry import (
            CustomMode, mode_allows, mode_ordered, read_custom_modes)
        entries = cfg.model_entries or {}
        pool = (cfg.model_pools or {}).get("default") or []
        choices = []
        for m in (*self.MODE_PICK_CHOICES, *read_custom_modes(cfg)[0].values()):
            if isinstance(m, CustomMode) and m.name in self.MODE_PICK_CHOICES:
                continue
            first = next((n for n in mode_ordered(entries, pool, m)
                          if n in entries and mode_allows(entries[n], m, n)), "")
            choices.append({"mode": str(m), "first": first})
        return {"chosen": self.mode_chosen, "mode": cfg.agent.model_mode,
                "choices": choices}

    def publish_mode_pick(self, chosen: bool | None = None) -> None:
        if chosen is not None:
            self.mode_chosen = chosen
        info = self.mode_pick_info()
        if info is not None:
            self.bus.publish({"type": "modepick", **info})
        simple = self.simple_info()
        if simple is not None:
            self.bus.publish({"type": "simple", **simple})

    def token_stats_info(self) -> dict:
        """Whether per-token logprob capture is on, and why it may not apply."""
        cfg = _agent_config(self.server)
        ts = getattr(cfg, "token_stats", None)
        if ts is None:
            return {"enabled": False, "available": False}
        from agent.core import token_stats as _ts
        base = str(getattr(getattr(cfg, "llm", None), "base_url", "") or "")
        why = ""
        if ts.enabled:
            if ts.local_only and not _ts.is_private_endpoint(base):
                why = "active model is not a local/LAN endpoint ([token_stats] local_only)"
            elif any(base.rstrip("/") == u.rstrip("/") for u in _ts._unsupported):
                why = "this endpoint rejected logprobs (restart after upgrading the server)"
        return {"enabled": bool(ts.enabled), "available": True, "inactive_reason": why}

    def set_token_stats(self, enabled: bool) -> dict:
        """Runtime toggle (session only; [token_stats] enabled persists the default)."""
        cfg = _agent_config(self.server)
        ts = getattr(cfg, "token_stats", None)
        if ts is None:
            return {"error": "token_stats not available"}
        ts.enabled = bool(enabled)
        info = self.token_stats_info()
        self.bus.publish({"type": "token_stats", **info})
        return {"ok": True, **info}

    def _cost_usd(self) -> float:
        try:
            cfg = _agent_config(self.server)
            if cfg is None:
                return 0.0
            from agent.metrics.model_calls import session_cost_usd
            return session_cost_usd(cfg)
        except Exception:
            return 0.0

    def context_info(self) -> dict:
        """Context/buffer usage detail — backs the token-bar click panel."""
        info = self.server.get_llm_info()
        out: dict = {
            "tokens": self.server.token_estimate(),
            "ctx": info["ctx_window"],
            "compaction_threshold": info.get("compaction_threshold"),
        }
        try:
            out["breakdown"] = self.server.context_breakdown()
        except Exception:
            out["breakdown"] = []
        try:
            cur, last = self.server.get_peak_tokens()
            out["peak"] = {"round": cur, "last_round": last}
        except Exception:
            pass
        return out

    def modelcalls_info(self) -> dict:
        """Session-wide LLM call log — backs the model-chip click panel."""
        try:
            from agent.metrics.model_calls import run_modelcalls_command
            return {"text": run_modelcalls_command("detail")}
        except Exception:
            logger.exception("http ui: modelcalls info failed")
            return {"text": "model call metrics unavailable"}

    def models_info(self) -> dict:
        """Structured entries/roles for the models management panel."""
        try:
            overview = getattr(self.server, "models_overview", None)
            return overview() if overview is not None else {}
        except Exception:
            logger.exception("http ui: models_overview failed")
            return {}

    _SETUP_ACTIONS = ("restore", "setup_apply", "profile_save",
                      "profile_delete", "profile_apply")

    def model_setup_info(self) -> dict:
        """Everything the profile/ladder editor draws: live setup, effective
        ladder, profiles with their compatibility against this config."""
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"error": "model profiles need a local agent"}
        from agent.core import model_profiles as mp
        from agent.core.model_tier import build_ladder
        from agent.config.model_probe import entry_available
        ladder = []
        for name, power in build_ladder(cfg, check_available=False):
            e = cfg.model_entries.get(name)
            ladder.append({"name": name, "power": round(power, 1),
                           "live": bool(e is not None and entry_available(e))})
        profiles = {}
        for name, setup in sorted(mp.load_profiles().items()):
            _r, problems = mp.resolve(cfg, setup)
            profiles[name] = {**setup, "problems": problems}
        at = cfg.auto_tier
        return {"current": mp.capture(cfg),
                "ladder": ladder,
                "ladder_custom": bool(getattr(at, "ladder_order", None)),
                "ladder_on": bool(at.enabled and at.ladder),
                "effort": at.effort, "efforts": list(mp.EFFORTS),
                "profiles": profiles,
                "restore": self.model_restore,
                **self.models_info()}

    def model_setup_action(self, action: str, payload: dict) -> dict:
        agent = _agent_of(self.server)
        if agent is None:
            return {"ok": False, "msg": "model profiles need a local agent"}
        from agent.core import model_profiles as mp
        name = str(payload.get("name") or "").strip()
        try:
            if action == "restore":
                offer, self.model_restore = self.model_restore, None
                if not offer:
                    return {"ok": False, "msg": "no model setup to restore"}
                if not payload.get("accept"):
                    return {"ok": True, "msg": "kept the current model setup"}
                lines = self._call_on_loop(mp.apply, agent, offer["setup"])
                msg = "restored session model setup:\n" + "\n".join(lines)
            elif action == "setup_apply":
                # Built from live entry names: nothing to fingerprint-check.
                setup = {k: v for k, v in (payload.get("setup") or {}).items()
                         if k != "entries"}
                lines = self._call_on_loop(mp.apply, agent, setup)
                msg = "\n".join(lines) or "model setup unchanged"
            elif action == "profile_apply":
                setup = mp.load_profiles().get(name)
                if setup is None:
                    return {"ok": False, "msg": f"no profile '{name}'"}
                lines = self._call_on_loop(mp.apply, agent, setup)
                msg = f"profile '{name}' applied:\n" + "\n".join(lines)
            elif action == "profile_save":
                if not name:
                    return {"ok": False, "msg": "profile name required"}
                setup = payload.get("setup")
                mp.save_profile(agent.config, name,
                                setup if isinstance(setup, dict) else mp.capture(agent.config))
                msg = f"profile '{name}' saved"
            else:  # profile_delete
                if not mp.delete_profile(name):
                    return {"ok": False, "msg": f"no profile '{name}'"}
                msg = f"profile '{name}' deleted"
        except Exception as exc:
            logger.exception("http ui: model setup action failed")
            return {"ok": False, "msg": f"failed: {exc}"}
        return {"ok": True, "msg": _strip_rich(msg)}

    def _offer_model_restore(self) -> None:
        """After a resume: offer the session's hand-made model setup back when
        it differs from what this process runs. Pins are process state, so a
        restart (or a switch from a session pinned differently) loses them."""
        self.model_restore = None
        cfg = _agent_config(self.server)
        setup = getattr(self.session, "model_setup", None)
        if cfg is None or not setup:
            return
        from agent.core import model_profiles as mp
        try:
            if mp.same(mp.capture(cfg), setup):
                return
            _r, problems = mp.resolve(cfg, setup)
            self.model_restore = {"setup": setup, "problems": problems}
        except Exception:
            logger.debug("http ui: model restore offer failed", exc_info=True)

    def model_action(self, payload: dict) -> dict:
        """Mutating model ops from the browser: use / release / toggle / mode."""
        action = str(payload.get("action") or "")
        if action in self._SETUP_ACTIONS:
            return self.model_setup_action(action, payload)
        try:
            if action == "use":
                entry = str(payload.get("entry") or "")
                role = str(payload.get("role") or "").strip()
                arg = f"{role}={entry}" if role and role != "default" else entry
                ok, msg = self._call_on_loop(self.server.set_model, arg)
            elif action == "release":
                role = str(payload.get("role") or "").strip()
                arg = f"{role}=auto" if role else "auto"
                ok, msg = self._call_on_loop(self.server.set_model, arg)
            elif action == "toggle":
                save = bool(payload.get("save"))
                setter = getattr(
                    self.server,
                    "save_model_entry_enabled" if save else "set_model_entry_enabled",
                    None)
                if setter is None:
                    return {"ok": False, "msg": "server does not support entry toggling"}
                ok, msg = self._call_on_loop(
                    setter, str(payload.get("entry") or ""),
                    bool(payload.get("enabled")))
            elif action == "simple":
                cfg = _agent_config(self.server)
                if cfg is None:
                    return {"ok": False, "msg": "simple selection needs a local agent"}
                from agent.core import simple_select
                arg = " ".join(f"{k}={payload[k]}" for k in ("where", "model", "effort")
                               if payload.get(k))
                msg = simple_select.run_use_command(cfg, arg)
                ok = not msg.startswith("unknown")
                self.publish_mode_pick(chosen=True if ok and payload.get("where") else None)
            elif action == "mode":
                setter = getattr(self.server, "set_model_mode", None)
                if setter is None:
                    return {"ok": False, "msg": "server does not support model-mode"}
                ok, msg = self._call_on_loop(setter, str(payload.get("mode") or ""))
                if ok and payload.get("mode") and not msg.startswith("unknown"):
                    self.publish_mode_pick(chosen=True)
            elif action in ("use_all", "release_all"):
                # Pin/release one entry across every role it can serve. The
                # role list is the registry matrix minus the embedding role,
                # so a model is never pinned as the embedder.
                entry = str(payload.get("entry") or "")
                info = self.models_info().get("roles") or []
                # Env-forced roles cannot be pinned or released; skip them so a
                # bulk action is not reported as partly failed for choices the
                # environment has already overruled.
                roles = [r.get("role") for r in info
                         if r.get("role") and r.get("role") != "embeddings"
                         and not r.get("env_locked")]
                if action == "release_all":
                    roles = [r for r in roles
                             if r in {x.get("role") for x in info
                                      if x.get("pinned") and x.get("entry") == entry}]
                if not roles:
                    return {"ok": False, "msg": "no applicable roles"}
                args = ([f"{r}=auto" for r in roles] if action == "release_all"
                        else [f"{r}={entry}" for r in roles])
                results = [self._call_on_loop(self.server.set_model, a) for a in args]
                good = sum(1 for r in results if r[0])
                ok = bool(results) and good == len(results)
                act_verb = "released from" if action == "release_all" else "pinned to"
                msg = f"{entry} {act_verb} {good}/{len(results)} roles"
                # Logged because a partial pin is silent otherwise: background
                # roles (compaction, namer) left unpinned fall back to the
                # summarizer pool, which looks like "pin ignored" in the log.
                failed = [a for a, r in zip(args, results) if not r[0]]
                logger.info("models: %s%s", msg,
                            f" — failed: {', '.join(failed)}" if failed else "")
            elif action == "toggle_bulk":
                save = bool(payload.get("save"))
                setter = getattr(
                    self.server,
                    "save_model_entry_enabled" if save else "set_model_entry_enabled",
                    None)
                if setter is None:
                    return {"ok": False, "msg": "server does not support entry toggling"}
                names = [str(n) for n in (payload.get("entries") or []) if n]
                enabled = bool(payload.get("enabled"))
                results = [self._call_on_loop(setter, n, enabled) for n in names]
                good = sum(1 for r in results if r[0])
                ok = bool(results) and good == len(results)
                msg = (f"{good}/{len(results)} entries "
                       f"{'enabled' if enabled else 'disabled'}"
                       if results else "no entries selected")
            else:
                return {"ok": False, "msg": f"unknown action {action!r}"}
        except Exception as exc:
            logger.exception("http ui: model action failed")
            return {"ok": False, "msg": f"failed: {exc}"}
        return {"ok": bool(ok), "msg": _strip_rich(str(msg))}

    def _vision_on(self) -> bool:
        """Does the active model accept image blocks? (drives the upload notice)"""
        try:
            return bool(self.server.get_llm_info().get("vision"))
        except Exception:
            logger.debug("http ui: vision capability lookup failed", exc_info=True)
            return False

    def stats_info(self) -> dict:
        """Session stats — totals, per-model token split, output breakdown."""
        out: dict = {"stats": {}, "models": [], "output": [], "throughput": [],
                     "messages": 0, "cost_usd": 0.0}
        try:
            out["stats"] = self.server.stats()
        except Exception:
            logger.debug("http ui: stats failed", exc_info=True)
        try:
            from agent.metrics.model_calls import session_token_rows
            out["models"] = session_token_rows()
            out["cost_usd"] = self._cost_usd()
        except Exception:
            logger.debug("http ui: session_token_rows failed", exc_info=True)
        try:
            # Cross-session throughput per model entry, heaviest first.
            from agent.metrics.model_stats import load_stats, stats_for
            from agent.metrics.model_history import (
                known_entries, series, window_summary)
            snap = load_stats()
            names = list(snap) + [n for n in known_entries() if n not in snap]
            rows = []
            for name in names:
                row = dict(stats_for(name, snap), name=name)
                # 7 days in 24 buckets: enough to see a slow endpoint or a
                # regression without shipping every raw sample to the browser.
                row["series"] = series(name, hours=168, buckets=24)
                row["day"] = window_summary(name, hours=24)
                row["week"] = window_summary(name, hours=168)
                rows.append(row)
            rows.sort(key=lambda r: -(r.get("tokens_in", 0) + r.get("tokens_out", 0)
                                      + r.get("week", {}).get("calls", 0)))
            out["throughput"] = rows
        except Exception:
            logger.debug("http ui: model_stats failed", exc_info=True)
        try:
            out["output"] = self.server.output_breakdown()
        except Exception:
            logger.debug("http ui: output_breakdown failed", exc_info=True)
        try:
            out["messages"] = self.server.message_count()
        except Exception:
            pass
        return out
