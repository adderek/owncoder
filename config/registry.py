"""Model registry — named endpoints with tag-based lookup."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .models import Config, ModelEntry


# Which cost tiers each model-mode permits for automatic selection.
# "manual" allows all tiers but disables the free-cloud auto-preference in
# `background` — only explicit role pins (the user's matrix) are used.
# "lan-only" is the one LOCATION-based mode: it selects on the endpoint host
# (private-IP LAN box), not on cost, so its cost-tier set is empty and
# `mode_allows` special-cases it. The empty set is also what keeps cloud→cloud
# peer failover (model_routing.failover_to_peer) off in this mode.
# "private" and "cloud" are the location modes behind the simple selector
# (core/simple_select.py): private = this machine + own LAN (nothing leaves the
# network; empty set → no cloud peer failover), cloud = third-party endpoints.
MODE_TIERS: dict[str, set[str]] = {
    "local-only": {"local"},
    "lan-only": set(),
    "private": set(),
    "cloud": {"free", "bundled", "paid"},
    "free-cloud": {"free"},
    "free-hybrid": {"local", "free"},
    "paid-cloud": {"paid", "bundled"},
    "manual": {"local", "free", "bundled", "paid"},
    "any": {"local", "free", "bundled", "paid"},
}

# Per-purpose roles consulted by the agent, with fallback chains. A role with no
# explicit [models]/`/model role=` pin resolves down its chain to "default".
# background/namer/compaction additionally inherit the free-cloud auto-offload
# in ModelRegistry.background.
ROLE_FALLBACKS: dict[str, tuple[str, ...]] = {
    "summarizer":  ("default",),
    "background":  ("summarizer", "default"),
    "namer":       ("background", "summarizer", "default"),
    "compaction":  ("background", "summarizer", "default"),
    "review":      ("default",),
    "triage":      ("default",),
    "verify":      ("default",),
    "evolve":      ("default",),
    "commit":      ("summarizer", "default"),
    "judge":       ("verify", "default"),
}

# Roles whose unpinned default is the free-cloud-offloading background picker.
_OFFLOAD_ROLES = ("background", "namer", "compaction")

_LOCAL_HOST_HINTS = ("localhost", "127.0.0.1", "::1", "0.0.0.0", ".local")


def entry_tier(entry: "ModelEntry") -> str:
    """Classify a model entry into a cost tier: local | free | bundled | paid.

    Explicit ``entry.tier`` wins (set ``tier="bundled"`` for a cloud model
    covered by a flat subscription — billed but not metered per-token).
    Otherwise auto-derive: local flag or a localhost base_url → "local"; any
    non-zero per-token cost → "paid"; everything else (a reachable cloud
    endpoint with no declared price) → "free". "bundled" is never auto-derived.
    """
    tier = getattr(entry, "tier", None)
    if tier:
        return tier
    bu = (getattr(entry, "base_url", "") or "").lower()
    if getattr(entry, "local", False) or not bu or any(h in bu for h in _LOCAL_HOST_HINTS):
        return "local"
    if getattr(entry, "cost_in_per_1k", 0.0) > 0.0 or getattr(entry, "cost_out_per_1k", 0.0) > 0.0:
        return "paid"
    return "free"


def is_lan_entry(entry: "ModelEntry") -> bool:
    """True when *entry* lives on a private-IP LAN host (own hardware, not cloud).

    Location, not cost: ``loader.entry_tier`` classifies the endpoint host as
    local / remote (LAN) / cloud. Imported lazily — loader imports this module.
    """
    try:
        from agent.config.loader import entry_tier as location_tier
    except Exception:
        return False
    return location_tier(entry) == "remote"


@dataclass(frozen=True)
class CustomMode:
    """A mode from [agent].model_modes: what every base allows, plus exactly the
    entries named in *allow*. Two bases only when the name clashes with a
    built-in mode: then it is never wider than either."""
    name: str
    bases: tuple[str, ...]
    allow: frozenset = frozenset()

    def __str__(self) -> str:
        return self.name


def read_custom_modes(config: "Config") -> tuple[dict[str, CustomMode], list[str]]:
    """({name: mode}, problems) from [agent].model_modes. A mistake never makes a
    mode wider than its base; a base that is not known counts as "private"."""
    defs = getattr(getattr(config, "agent", None), "model_modes", None)
    modes: dict[str, CustomMode] = {}
    problems: list[str] = []
    for raw, spec in (defs.items() if isinstance(defs, dict) else ()):
        name, where = str(raw).strip().lower(), f"agent.model_modes.{raw}"
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            problems.append(f"{where}: a mode name is one word of letters, digits, '-' and '_'")
            continue
        if not isinstance(spec, dict):
            problems.append(f"{where} must be a mapping with base and allow — used as base: private")
            spec = {"base": "private"}
        for key in sorted(str(k) for k in spec if k not in ("base", "allow")):
            problems.append(f"{where}: unknown key {key!r} — it is ignored")
        base, allow = spec.get("base"), spec.get("allow") or []
        if not isinstance(base, str) or base not in MODE_TIERS:
            problems.append(f"{where}: base {base!r} is not a built-in mode — "
                            "used as base: private without the allowed entries")
            base, allow = "private", []
        if not isinstance(allow, list):
            problems.append(f"{where}: allow must be a list of entry names — it is ignored")
            allow = []
        named = set()
        for entry in allow:
            if not isinstance(entry, str) or entry not in config.model_entries:
                problems.append(f"{where}: allow names no entry {entry!r} in [models] — it is ignored")
            elif entry in config.project_model_entries:
                problems.append(f"{where}: entry {entry!r} is changed by a project config — "
                                "it is not allowed here")
            else:
                named.add(entry)
        bases = (base,)
        if name in MODE_TIERS:
            problems.append(f"{where}: {name!r} is a built-in mode — the allowed entries are "
                            "ignored and only what both modes allow is used; choose another name")
            bases, named = (base, name), set()
        modes[name] = CustomMode(name, bases, frozenset(named))
    return modes, problems


def active_mode(config: "Config") -> "str | CustomMode":
    """The model-mode in force, with the definition of a custom one. With
    [agent].model_modes set, a name nobody defined means "private"."""
    agent = getattr(config, "agent", None)
    name = getattr(agent, "model_mode", "") or "any"
    if not getattr(agent, "model_modes", None):
        return name
    custom = read_custom_modes(config)[0].get(str(name).lower())
    if custom is None and name not in MODE_TIERS:
        custom = CustomMode(str(name), ("private",))
    return custom or name


def mode_bases(mode: "str | CustomMode") -> tuple[str, ...]:
    return mode.bases if isinstance(mode, CustomMode) else (mode,)


def named_only(entry: "ModelEntry", mode: "str | CustomMode", name: str) -> bool:
    """True when a custom mode allows *entry* only because it names it. Automatic
    choices take such an entry after the ones the base allows."""
    return (isinstance(mode, CustomMode) and name in mode.allow
            and not all(mode_allows(entry, b) for b in mode.bases))


def leaves_network(entry: "ModelEntry", mode: "str | CustomMode", name: str) -> bool:
    """True when *mode* promises no cloud and *entry* is a cloud one it does not name."""
    return (promises_no_cloud(mode)
            and not mode_allows(entry, "private")
            and not (isinstance(mode, CustomMode) and name in mode.allow))


def mode_allows(entry: "ModelEntry", mode: "str | CustomMode", name: str = "") -> bool:
    """True if *entry* is usable under *mode* (unknown mode → permissive).

    *name* is the entry's name in [models]; a custom mode allows entries by it
    (never by model id: another provider may serve the same model).

    ``lan-only`` matches on endpoint location (own LAN box) rather than cost
    tier; every other mode matches on ``entry_tier``.
    """
    if isinstance(mode, CustomMode):
        return name in mode.allow or all(mode_allows(entry, b) for b in mode.bases)
    if mode == "lan-only":
        return is_lan_entry(entry)
    if mode in ("private", "cloud"):
        try:
            from agent.config.loader import entry_tier as location_tier
            loc = location_tier(entry)
        except Exception:
            return mode == "cloud"
        private = loc != "cloud" or entry_tier(entry) == "local"   # local=True flag counts
        return private if mode == "private" else not private
    return entry_tier(entry) in MODE_TIERS.get(mode, MODE_TIERS["any"])


# Modes promising that nothing leaves the network. Their pool walks may fall
# back between own endpoints (lan-only → localhost) but never onto the cloud:
# a session nobody can serve is better than one silently sent to a third party.
NO_CLOUD_MODES = frozenset({"private", "lan-only", "local-only"})


def promises_no_cloud(mode: "str | CustomMode") -> bool:
    return any(b in NO_CLOUD_MODES for b in mode_bases(mode))


def mode_narrows(config: "Config", new: str) -> bool:
    """True when mode *new* allows nothing that the mode of *config* forbids:
    neither among the configured entries nor for any kind of endpoint."""
    from .models import ModelEntry
    now = active_mode(config)
    want = read_custom_modes(config)[0].get(new.lower(), new)
    cloud = "https://api.example.com/v1"
    kinds = [ModelEntry(base_url=url, tier=tier)
             for url in ("http://localhost:1/v1", "http://192.168.0.1:1/v1", cloud)
             for tier in ("", "local", "free", "bundled", "paid")]
    return all(mode_allows(e, now, n)
               for n, e in [("", e) for e in kinds] + list(config.model_entries.items())
               if mode_allows(e, want, n))


def mode_ordered(entries: dict, names: list, mode: "str | CustomMode") -> list:
    """*names* with the ones *mode* allows first, then the last-resort tail.

    Under a NO_CLOUD_MODES mode the tail drops cloud entries. Names missing
    from *entries* (legacy keys) are kept; the caller probes what they mean.
    """
    preferred = [n for n in names if n in entries and mode_allows(entries[n], mode, n)]
    preferred.sort(key=lambda n: named_only(entries[n], mode, n))
    rest = [n for n in names if n not in preferred]
    if promises_no_cloud(mode):
        rest = [n for n in rest if n not in entries or mode_allows(entries[n], "private")]
    return preferred + rest


def model_power(entry: "ModelEntry") -> float:
    """Comparable capability score for ranking entries weakest → strongest.

    Declared benchmark indices win (OpenRouter-style 0–100 scale:
    ``intelligence_index`` / ``coding_index`` / ``agentic_index`` — the max is
    used). Otherwise ``params_b`` is mapped onto a rough index-equivalent
    (12·ln(B+1): 9B→27.6, 27B→40, 70B→51, 235B→65) so configs mixing rated and
    size-only entries still order sensibly. Extended-thinking support adds +5.
    Returns 0.0 when nothing is declared — such entries sort weakest.
    """
    import math
    base = max(
        getattr(entry, "intelligence_index", 0.0) or 0.0,
        getattr(entry, "coding_index", 0.0) or 0.0,
        getattr(entry, "agentic_index", 0.0) or 0.0,
    )
    if base <= 0.0:
        params = getattr(entry, "params_b", 0.0) or 0.0
        if params > 0.0:
            base = 12.0 * math.log(params + 1.0)
    if base <= 0.0:
        return 0.0
    if getattr(entry, "thinking", False):
        base += 5.0
    return base


class ModelRegistry:
    """Thin wrapper around the `model_entries` dict from Config."""

    def __init__(
        self,
        entries: dict[str, "ModelEntry"],
        roles: dict[str, str] | None = None,
        pools: dict[str, list[str]] | None = None,
        mode: "str | CustomMode" = "any",
    ) -> None:
        self._entries = entries
        self._roles: dict[str, str] = roles or {}
        self._pools: dict[str, list[str]] = pools or {}
        self.mode = mode

    # ── Mode-based filtering ───────────────────────────────────────────────

    def allowed_names(self) -> list[str]:
        """Entry names permitted under the active model-mode."""
        return [n for n, e in self._entries.items() if mode_allows(e, self.mode, n)]

    @property
    def background(self) -> "ModelEntry":
        """Model for idle/background work (auto-naming, summaries, compaction).

        Order: explicit ``background`` role → a free cloud model under the
        current mode (offloads idle work off the local/main path) → summarizer.
        """
        entry = self.for_role("background")
        if entry is not None:
            return entry
        # "manual" mode honors explicit pins only — no auto free-cloud offload.
        # Offload goes by the base: entries a custom mode names are not for idle work.
        bases = mode_bases(self.mode)
        if all(b in ("free-cloud", "free-hybrid", "any") for b in bases):
            # Prefer a free cloud model so idle work does not compete with the
            # main thread for the local model. Tag "background" wins, else any free.
            allowed = [(n, e) for n, e in self._entries.items()
                       if all(mode_allows(e, b) for b in bases)]
            tagged = [e for _, e in allowed if "background" in e.tags and entry_tier(e) == "free"]
            if tagged:
                return tagged[0]
            free = [e for _, e in sorted(allowed) if entry_tier(e) == "free"]
            if free:
                return free[0]
        return self.summarizer

    # ── Role-based access ──────────────────────────────────────────────────

    def for_role(self, role: str) -> "ModelEntry | None":
        """Return entry for a named role, or None if unset.

        A pin on a cloud entry counts as unset while the mode promises no cloud.
        """
        name = self._roles.get(role) or role
        entry = self._entries.get(name)
        if (entry is not None and role not in ("default", "embeddings")
                and leaves_network(entry, self.mode, name)):
            return None
        return entry

    def role(self, name: str) -> "ModelEntry":
        """Resolve a per-purpose role to a concrete entry (never None).

        Explicit pin wins. Unpinned background/namer/compaction inherit the
        free-cloud auto-offload picker; other roles walk ``ROLE_FALLBACKS`` to
        ``default``. This is the matrix lookup used by call sites so a
        ``/model role=<entry>`` pin actually takes effect.
        """
        entry = self.for_role(name)
        if entry is not None:
            return entry
        if name in _OFFLOAD_ROLES:
            return self.background
        for fb in ROLE_FALLBACKS.get(name, ()):
            entry = self.for_role(fb)
            if entry is not None:
                return entry
        return self.default

    def matrix(self) -> dict[str, tuple[str, str]]:
        """Return {role: (entry_name, tier)} resolved for every known role.

        Used by ``/model`` to render the purpose→model matrix.
        """
        rev = {id(e): n for n, e in self._entries.items()}
        roles = ["default", "summarizer", "embeddings", *ROLE_FALLBACKS]
        seen: list[str] = []
        for r in roles:
            if r not in seen:
                seen.append(r)
        out: dict[str, tuple[str, str]] = {}
        for r in seen:
            if r == "embeddings":
                e = self.for_role("embeddings")
                if e is None:
                    continue
            else:
                e = self.role(r)
            out[r] = (rev.get(id(e), "?"), entry_tier(e))
        return out

    # ── Required entries ───────────────────────────────────────────────────

    @property
    def default(self) -> "ModelEntry":
        name = self._roles.get("default", "default")
        return self._entries[name]

    @property
    def embeddings(self) -> "ModelEntry":
        name = self._roles.get("embeddings", "embeddings")
        return self._entries[name]

    @property
    def summarizer(self) -> "ModelEntry":
        """Return the configured summarizer entry.

        If a pool is configured and no candidate was resolved (all unreachable),
        raises RuntimeError instead of silently falling back to the default model.
        """
        entry = self.for_role("summarizer")
        if entry is not None:
            return entry
        if "summarizer" in self._pools and not self._roles.get("summarizer"):
            candidates = self._pools["summarizer"]
            raise RuntimeError(
                f"No summarizer available: all candidates unreachable {candidates}"
            )
        return self.default

    # ── Lookup ─────────────────────────────────────────────────────────────

    def get(self, name: str) -> "ModelEntry | None":
        return self._entries.get(name)

    def resolve(self, name: str, fallback: str = "default") -> "ModelEntry":
        """Return named entry or fallback (never None)."""
        return self._entries.get(name) or self._entries[fallback]

    def find(self, tags: list[str]) -> list[tuple[str, "ModelEntry"]]:
        """Return [(name, entry)] where entry has ALL requested tags."""
        tag_set = set(tags)
        return [
            (name, entry)
            for name, entry in self._entries.items()
            if tag_set.issubset(set(entry.tags))
        ]

    def names(self) -> list[str]:
        return list(self._entries.keys())

    def __repr__(self) -> str:
        return (
            f"ModelRegistry({list(self._entries)}, roles={self._roles}, "
            f"pools={self._pools}, mode={self.mode!r})"
        )
