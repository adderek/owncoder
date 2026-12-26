"""Memory tiers, code units and self-diagnosis."""
from __future__ import annotations

import logging

from agent.ui.http.util import _agent_config, _agent_of
from agent.ui.slash_shared import NEEDS_LOCAL as _NEEDS_LOCAL

logger = logging.getLogger(__name__)


class KnowledgeMixin:
    """Part of _HttpUI; uses its attributes."""

    # ── memory & indexes ──────────────────────────────────────────────────
    def memory_info(self, deep: bool = False) -> dict:
        """High-level view of every memory tier and index this project has.

        The shared overview (agent/memory/overview.py) also backs /memory in
        the terminal UIs, so the browser and the console can never drift.
        `deep` adds the index-freshness scan, which walks the project tree.
        """
        from agent.memory.overview import overview

        config = _agent_config(self.server)
        if config is None:
            return {"tiers": [], "notes": [], "skills": [],
                    "warnings": [_NEEDS_LOCAL]}
        sid = self.session.id if self.session else ""
        return overview(config, session_id=sid, mode=self.session_mode(), deep=deep)

    def _sid(self) -> str:
        return self.session.id if self.session else ""

    def memory_tiers(self) -> dict:
        """Left rail of the memory view: what can be browsed, and how much."""
        from agent.memory.browse import tiers
        config = _agent_config(self.server)
        if config is None:
            return {"tiers": [], "error": _NEEDS_LOCAL}
        return {"tiers": tiers(config, session_id=self._sid())}

    def memory_browse(self, tier: str, query: str = "", limit: int = 50) -> dict:
        from agent.memory.browse import browse
        config = _agent_config(self.server)
        if config is None:
            return {"items": [], "error": _NEEDS_LOCAL}
        return browse(config, tier, query, limit, session_id=self._sid())

    def memory_item(self, tier: str, item_id: str) -> dict:
        from agent.memory.browse import item
        config = _agent_config(self.server)
        if config is None:
            return {"error": _NEEDS_LOCAL}
        return item(config, tier, item_id, session_id=self._sid())

    def units_api(self, kind: str, q: dict) -> dict:
        """Code-unit explorer (agent/memory/units_explorer.py), read-only."""
        from agent.memory import units_explorer as ux
        config = _agent_config(self.server)
        if config is None:
            return {"error": _NEEDS_LOCAL}
        one = lambda k, d="": (q.get(k) or [d])[0]  # noqa: E731
        num = lambda k, d, hi: max(0, min(hi, int(one(k)) if one(k).isdigit() else d))  # noqa: E731
        tier = one("tier", "unit")
        try:
            if kind == "summary":
                return ux.summary(config)
            if kind == "files":
                return ux.files(config, tier, one("q"), num("limit", 300, 2000))
            if kind == "list":
                if one("semantic") == "1" and one("q").strip():
                    return self._units_semantic(config, tier, one("q"))
                return ux.units(config, tier, path=one("path"), parent=one("parent"),
                                query=one("q"), level=one("level"), status=one("status"),
                                confidence=one("confidence"), review=one("review"),
                                offset=num("offset", 0, 10**9),
                                limit=max(1, num("limit", 100, 500)))
            if kind == "node":
                return ux.node(config, tier, one("id"))
            if kind == "pseudo":
                text = self._rea_pseudo(one("path"), one("addr"))
                return {"text": text} if text else {"error": "REA is not running or "
                                                    "has no pseudocode for this address"}
        except ValueError as exc:
            return {"error": str(exc)}
        return {"error": f"unknown units endpoint '{kind}'"}

    def _embedder(self):
        a = _agent_of(self.server)
        try:
            return a.data_provider.get_embedder() if a is not None else None
        except Exception:
            return None

    def _units_semantic(self, config, tier: str, query: str) -> dict:
        from agent.memory import units_review as ur
        emb = self._embedder()
        if emb is None:
            return {"items": [], "total": 0, "note": "no embedder configured — semantic "
                    "search needs [embeddings]"}
        try:
            vec = emb.embed_one(query)
        except Exception as exc:
            return {"items": [], "total": 0, "note": f"embedding the query failed: {exc}"}
        return ur.semantic(config, tier, vec)

    def _rea_pseudo(self, path: str, addr: str) -> str:
        """Pseudocode from a running REA server, for units stored without it."""
        config = _agent_config(self.server)
        if config is None or not path or not addr:
            return ""
        try:
            from agent.mcp import manager
            from agent.rag.rea_facts import ReaFacts
            server = manager.get_server(config.asm.rea_server)
            if server is None:
                return ""
            facts = ReaFacts(*server)
            facts.open(path)
            return facts.pseudocode(addr)
        except Exception:
            logger.debug("http ui: REA pseudocode fetch failed", exc_info=True)
            return ""

    def units_action(self, kind: str, payload: dict) -> dict:
        """Reviewer writes from the explorer (agent/memory/units_review.py)."""
        from agent.memory import units_review as ur
        config = _agent_config(self.server)
        if config is None:
            return {"error": _NEEDS_LOCAL}
        tier = str(payload.get("tier") or "unit")
        uid = str(payload.get("id") or "")
        try:
            if kind == "edit":
                return ur.edit(config, tier, uid, name=payload.get("name"),
                               description=payload.get("description"),
                               embedder=self._embedder())
            if kind == "review":
                return ur.review(config, tier, uid, payload.get("verdict") or None,
                                 str(payload.get("note") or ""))
            if kind == "redescribe":
                return ur.redescribe(config, tier, uid, embedder=self._embedder(),
                                     fetch_pseudo=self._rea_pseudo)
        except (ur.ReviewError, ValueError) as exc:
            return {"error": str(exc)}
        except Exception as exc:
            logger.warning("http ui: units %s failed", kind, exc_info=True)
            return {"error": f"{type(exc).__name__}: {exc}"}
        return {"error": f"unknown units action '{kind}'"}

    # ── on-demand heal ────────────────────────────────────────────────────
    def _heal_signals(self, focus: str = "") -> tuple[str, dict]:
        from agent.core.self_heal import heal_request
        config = _agent_config(self.server)
        try:
            messages = self.server.get_messages()
        except Exception:
            messages = []
        sid = self.session.id if self.session else ""
        return heal_request(config, sid, messages, focus)

    def heal_info(self) -> dict:
        """What a heal would work from — lets the browser show the evidence
        (and its size) before the user spends a turn on it."""
        from agent.core.self_heal import summary_line, format_evidence
        try:
            prompt, signals = self._heal_signals()
        except Exception:
            logger.debug("http ui: heal signal collection failed", exc_info=True)
            return {"ok": False, "summary": "signal collection failed",
                    "counts": {}, "suspects": [], "evidence": "", "busy": self.busy}
        return {
            "ok": True,
            "summary": summary_line(signals),
            "counts": signals.get("counts", {}),
            "suspects": signals.get("suspects", []),
            "evidence": format_evidence(signals),
            "prompt_chars": len(prompt),
            "busy": self.busy,
        }

    def heal_action(self, payload: dict) -> dict:
        """Run the introspection prompt in the *current* session.

        Deliberately the same submit path a typed prompt takes: the user stays
        on the session view and watches the diagnosis stream in, and a heal
        asked for mid-turn is injected into the running turn rather than
        queued behind the failure that prompted it.
        """
        from agent.core.self_heal import summary_line
        focus = str(payload.get("focus") or "")
        try:
            prompt, signals = self._heal_signals(focus)
        except Exception:
            logger.exception("http ui: heal failed")
            return {"ok": False, "msg": "heal failed to collect signals"}
        injected = self.submit(prompt)
        self.bus.publish({"type": "sys", "text": "self-heal: " + summary_line(signals)})
        return {"ok": True, "injected": injected,
                "summary": summary_line(signals),
                "counts": signals.get("counts", {})}
