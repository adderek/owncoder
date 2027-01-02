"""Endpoint routing helpers: remote→local failover and per-turn privacy routing.

Both serve the only two reasons a local model exists in a remote-default setup:
availability (keep working when the remote endpoint is down) and privacy (keep
secrets off the wire). Every route these helpers take is *toward* local, never
away — so they can never weaken privacy or push work onto a remote the operator
did not already configure as the active endpoint.

Mutation shape mirrors ``model_tier.escalate_mid_turn``: point ``config.llm`` at
a new entry and return a fresh ``AsyncOpenAI`` client for the caller (run_turn)
to reassign. ``agent._client`` is intentionally left alone.
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from agent.config import Config

logger = logging.getLogger(__name__)


def is_remote_endpoint(config: "Config") -> bool:
    """True if the active LLM endpoint is not local (loopback / no base_url)."""
    from agent.security.airgap import is_local_url
    try:
        return not is_local_url(config.llm.base_url)
    except Exception:
        return bool(config.llm.base_url)


def is_active_default_pinned(config: "Config") -> bool:
    """True when the active entry was hand-picked this session (/model <entry>
    or a role pin), rather than left to auto-tier.

    A pin is a deliberate user choice, so an automatic switch off it is a policy
    decision (see FailoverConfig.pinned_policy) and not a repair. Kept separate
    from the failover helpers so callers can consult it before switching.
    """
    if bool(getattr(config, "runtime_model_pinned", False)):
        return True
    pins = getattr(config, "session_role_pins", None)
    return bool(pins) and "default" in pins


def resolve_local_entry(config: "Config", preferred: str = "", allow_paid: bool = True) -> Optional[str]:
    """Name of a self-hosted model entry to degrade to, or None if none is live.

    Prefers a loopback ("local") endpoint, then a LAN ("remote", private-IP)
    endpoint — both are the operator's own hardware, so degrading to either
    never sends data to a third-party cloud. When the turn is pinned local-only
    (``config.runtime_local_only`` — private session mode) LAN entries are
    excluded so a private turn cannot leave the loopback interface.

    *allow_paid* False also drops entries whose COST tier is "paid" (a LAN box
    can front a paid upstream), so a turn that must not spend money stops rather
    than silently switching to one.

    Availability is probed: a configured-but-down box (the exact case that made
    the crash surface) is skipped instead of being switched to blindly.
    """
    from agent.core.model_control import is_disabled
    # loader.entry_tier classifies by *location* (local=loopback / remote=LAN /
    # cloud), which is what a degrade needs — not the cost tier that
    # agent.config.entry_tier returns (a LAN box is "free" there, not "remote").
    from agent.config.loader import entry_tier
    from agent.config.model_probe import entry_available
    from agent.config.registry import entry_tier as cost_tier
    entries = config.model_entries or {}
    local_only = bool(getattr(config, "runtime_local_only", False))
    allowed_tiers = ("local",) if local_only else ("local", "remote")

    def _usable(name: str, e) -> bool:
        return (entry_tier(e) in allowed_tiers
                and (allow_paid or cost_tier(e) != "paid")
                and not is_disabled(config, name)
                and entry_available(e))

    if preferred and preferred in entries and _usable(preferred, entries[preferred]):
        return preferred
    # Two passes so a live loopback endpoint always wins over a live LAN one.
    for want in allowed_tiers:
        for name, e in entries.items():
            if (entry_tier(e) == want and (allow_paid or cost_tier(e) != "paid")
                    and not is_disabled(config, name) and entry_available(e)):
                return name
    return None


def switch_to_entry(config: "Config", entry_name: str):
    """Point ``config.llm`` at *entry_name*; return a fresh client, or None if the
    entry is unknown or already active."""
    e = (config.model_entries or {}).get(entry_name)
    if e is None:
        return None
    target_model = e.model or config.llm.model
    if config.llm.base_url == e.base_url and config.llm.model == target_model:
        return None  # already active
    from agent.config.loader import _apply_entry_to_llm
    _apply_entry_to_llm(config, entry_name, e)
    from agent.core.llm_client import make_llm_client
    return make_llm_client(config, base_url=e.base_url, api_key=e.api_key)


# ── Remote → local failover ───────────────────────────────────────────────────

def failover_to_local(config: "Config", allow_paid: bool = True):
    """Degrade a dead remote endpoint to a local model for the rest of the turn.

    *allow_paid* False keeps cost-tier "paid" entries out of the candidates.
    Returns a fresh local client, or None if failover is disabled, the endpoint
    is already local, or no local entry is configured.
    """
    cfg = getattr(config, "failover", None)
    if cfg is None or not cfg.enabled:
        return None
    if not is_remote_endpoint(config):
        return None
    name = resolve_local_entry(config, getattr(cfg, "local_entry", ""),
                               allow_paid=allow_paid)
    if not name:
        logger.warning("failover: no local model entry configured — cannot degrade offline")
        return None
    client = switch_to_entry(config, name)
    if client is not None:
        logger.warning("failover: remote unreachable — degraded to local entry '%s'", name)
    return client


def failover_to_alternative(config: "Config", allow_paid: bool = True):
    """Rescue a turn whose *local* endpoint is failing — e.g. a router that
    accepts the request but 500s because the preset's weights are missing.

    Switches to another live local-tier entry (failover.local_entry first).
    Stays within this module's invariant — never routes toward remote — so a
    turn that privacy routing pinned to local can never leak through failover.

    *allow_paid* False keeps cost-tier "paid" entries out of the candidates.
    Returns a fresh client, or None if failover is disabled or no other live
    local entry exists. Entries on failure cooldown (mark_rate_limited) are
    skipped, so the entry that just failed is never picked again this window.
    """
    cfg = getattr(config, "failover", None)
    if cfg is None or not cfg.enabled:
        return None
    from agent.config.loader import entry_tier  # location tier (local/remote/cloud)
    from agent.config.model_probe import entry_available
    from agent.config.registry import entry_tier as cost_tier
    from agent.core.model_control import is_disabled
    entries = config.model_entries or {}
    local_only = bool(getattr(config, "runtime_local_only", False))
    allowed_tiers = ("local",) if local_only else ("local", "remote")
    preferred = getattr(cfg, "local_entry", "") or ""
    ordered = [preferred] if preferred in entries else []
    ordered += [n for n in entries if n not in ordered]
    active = (config.llm.base_url, config.llm.model)
    for name in ordered:
        e = entries[name]
        if entry_tier(e) not in allowed_tiers or is_disabled(config, name):
            continue
        if not allow_paid and cost_tier(e) == "paid":
            continue
        if (e.base_url, e.model or config.llm.model) == active:
            continue
        if not entry_available(e):
            continue
        client = switch_to_entry(config, name)
        if client is not None:
            logger.warning("failover: local endpoint failing — switched to entry '%s'", name)
            return client
    return None


def failover_to_peer(config: "Config", allow_paid: bool = True):
    """Rescue a failing *cloud* endpoint by switching to another live cloud
    entry allowed under the current model-mode — e.g. free provider A hits its
    daily 429 cap, so the turn continues on free provider B instead of
    immediately degrading to local.

    Preserves this module's privacy invariant: only runs when the active
    endpoint is already remote (the payload was already leaving the machine)
    and never when the turn is pinned local (``runtime_local_only``), so it can
    never route a local-pinned turn toward a cloud.

    Candidate order: same cost tier as the active entry first, then the other
    mode-allowed cloud tiers. Skips disabled entries and (base_url, model)
    pairs on rate-limit/failure cooldown (mark_rate_limited), so the entry
    that just failed is never re-picked within its cooldown window.

    *allow_paid* False drops the "paid" cost tier from the candidate set, so a
    pinned turn that must not spend money stops (callers surface the no-model
    state) rather than drifting onto a paid endpoint.

    Returns a fresh client, or None if failover is disabled or no live peer
    exists (callers then degrade to local as before).
    """
    cfg = getattr(config, "failover", None)
    if cfg is None or not cfg.enabled:
        return None
    if not is_remote_endpoint(config):
        return None
    if bool(getattr(config, "runtime_local_only", False)):
        return None
    from agent.config.registry import MODE_TIERS, active_mode, entry_tier, mode_bases
    from agent.config.loader import entry_tier as location_tier
    from agent.config.model_probe import entry_available
    from agent.core.model_control import is_disabled
    entries = config.model_entries or {}
    # Tiers of the base: entries a custom mode names come last (failover_to_named).
    allowed = set.intersection(*(MODE_TIERS.get(b, MODE_TIERS["any"])
                                 for b in mode_bases(active_mode(config)))) - {"local"}
    if not allow_paid:
        allowed = allowed - {"paid"}
    if not allowed:
        return None
    active = (config.llm.base_url, config.llm.model)
    active_entry = next(
        (e for e in entries.values()
         if (e.base_url, e.model or config.llm.model) == active),
        None,
    )
    # A LAN ("remote" location) endpoint is the operator's own hardware; its
    # payload never reached a third-party cloud, so peer failover must not
    # push it to one. Only genuine cloud endpoints may fail over cloud→cloud.
    if active_entry is None or location_tier(active_entry) != "cloud":
        return None
    active_tier = entry_tier(active_entry)

    def _candidates():
        # Same tier as the failing entry first — a free-tier turn stays free.
        if active_tier in allowed:
            yield from ((n, e) for n, e in entries.items()
                        if entry_tier(e) == active_tier)
        yield from ((n, e) for n, e in entries.items()
                    if entry_tier(e) in allowed and entry_tier(e) != active_tier)

    for name, e in _candidates():
        if is_disabled(config, name):
            continue
        if (e.base_url, e.model or config.llm.model) == active:
            continue
        if not entry_available(e):
            continue
        client = switch_to_entry(config, name)
        if client is not None:
            logger.warning("failover: cloud endpoint failing — switched to peer entry '%s' (%s)",
                           name, entry_tier(e))
            return client
    return None


def failover_to_named(config: "Config", allow_paid: bool = True):
    """Last step: a live entry that the user's own mode allows by name.

    The one failover that may go from own hardware to a cloud endpoint, and only
    to entries listed in ``agent.model_modes.<mode>.allow``. Never in a private
    (local-only) session. Returns a fresh client or None.
    """
    cfg = getattr(config, "failover", None)
    if cfg is None or not cfg.enabled or getattr(config, "runtime_local_only", False):
        return None
    from agent.config.model_probe import entry_available
    from agent.config.registry import active_mode, entry_tier, named_only
    from agent.core.model_control import is_disabled
    mode = active_mode(config)
    for name, e in (config.model_entries or {}).items():
        if (not named_only(e, mode, name) or is_disabled(config, name)
                or (not allow_paid and entry_tier(e) == "paid")
                or not entry_available(e)):
            continue
        client = switch_to_entry(config, name)
        if client is not None:
            logger.warning("failover: no own endpoint left — switched to '%s', "
                           "which model-mode %s allows by name", name, mode)
            return client
    return None


# ── Per-turn privacy routing ──────────────────────────────────────────────────

def _redact_value(value, config: "Config"):
    """*value* with every string in it masked; the same object when nothing was."""
    from agent.security.redaction import redact
    if isinstance(value, str):
        masked = redact(value, config) if value else value
        return value if masked == value else masked
    if isinstance(value, dict):
        out = {k: _redact_value(v, config) for k, v in value.items()}
        return out if any(out[k] is not value[k] for k in value) else value
    if isinstance(value, list):
        items = [_redact_value(v, config) for v in value]
        return items if any(a is not b for a, b in zip(items, value)) else value
    return value


def _redact_arguments(raw, config: "Config"):
    """Tool-call arguments, masked inside the JSON so that it stays valid."""
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return _redact_value(raw, config)
    masked = _redact_value(parsed, config)
    return raw if masked is parsed else json.dumps(masked, ensure_ascii=False)


def _redact_message(m: dict, config: "Config") -> dict:
    """Masked copy of one message, *m* itself when it holds no secret."""
    new: dict = {}
    c = m.get("content")
    if isinstance(c, str):
        new["content"] = _redact_value(c, config)
    elif isinstance(c, list):
        # Text parts only: an image is base64 and must not be altered.
        parts = [{**p, "text": _redact_value(p["text"], config)}
                 if isinstance(p, dict) and isinstance(p.get("text"), str) else p for p in c]
        new["content"] = c if parts == c else parts
    for key in ("reasoning_content", "reasoning"):
        if isinstance(m.get(key), str):
            new[key] = _redact_value(m[key], config)
    if isinstance(m.get("tool_calls"), list):
        calls = []
        for tc in m["tool_calls"]:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                args = _redact_arguments(fn.get("arguments"), config)
                if args is not fn.get("arguments"):
                    tc = {**tc, "function": {**fn, "arguments": args}}
            calls.append(tc)
        new["tool_calls"] = m["tool_calls"] if calls == m["tool_calls"] else calls
    return {**m, **new} if any(new[k] is not m[k] for k in new) else m


def payload_has_secret(config: "Config", api_messages: list[dict]) -> bool:
    """True if any message carries a secret/credential shape: its text, its
    reasoning or the arguments of its tool calls."""
    return any(_redact_message(m, config) is not m for m in api_messages)


def redact_api_messages(config: "Config", api_messages: list[dict]) -> tuple[list[dict], int]:
    """Return a redacted copy of *api_messages* (originals untouched) + the count
    of messages that had something masked."""
    out = [_redact_message(m, config) for m in api_messages]
    return out, sum(1 for a, b in zip(out, api_messages) if a is not b)


def route_privacy(config: "Config", api_messages: list[dict]) -> dict:
    """Decide how an outbound payload should be handled given the privacy policy.

    Returns a dict with ``action`` one of:
      "send"   — payload safe / policy off; ``messages`` carries the (possibly
                 unchanged) payload to send.
      "redact" — ``messages`` is the masked wire copy; ``n`` masked messages.
      "switch" — route to local instead; ``entry`` is the local entry name.
      "block"  — refuse; ``reason`` explains why.
    """
    cfg = getattr(config, "privacy", None)
    if cfg is None or not cfg.enabled:
        return {"action": "send", "messages": api_messages}
    # Local endpoint: nothing leaves the machine, so policy does not apply.
    if not is_remote_endpoint(config):
        return {"action": "send", "messages": api_messages}
    if not payload_has_secret(config, api_messages):
        return {"action": "send", "messages": api_messages}

    strat = (getattr(cfg, "strategy", "redact") or "redact").lower()
    if strat == "force-local":
        name = resolve_local_entry(config, getattr(cfg, "local_entry", ""))
        if name:
            return {"action": "switch", "entry": name}
        return {"action": "block",
                "reason": "privacy: secret in payload but no local model configured to route to"}
    if strat == "block":
        return {"action": "block",
                "reason": "privacy: refused — outbound payload to a remote endpoint contains a secret/credential"}
    # default: redact then send remote
    masked, n = redact_api_messages(config, api_messages)
    return {"action": "redact", "messages": masked, "n": n}
