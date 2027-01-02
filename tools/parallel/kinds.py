"""Kinds of work for spawn_agents: the LLM names the kind, the harness picks the
model recommended for it in [recommendations].file (config/recommendations.py).

A recommendation is applied whole (model, settings, time limit) or not at all;
then the task runs on today's choice and the result says why.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from agent.config.recommendations import (
    Recommendation, load, not_offered, npu_percent, offered_kinds, resolve)

if TYPE_CHECKING:
    from agent.config import Config, ModelEntry

_DESCRIPTION = "Kind of work that has a recommended model. Set only on a clear match."


def update_schema(config: "Config | None") -> None:
    """Offer the kinds that qualify as an optional enum of a spawn_agents task.

    The schema is shared in the process, so an enum left by an earlier session
    is removed first."""
    from agent.tools import get_schemas
    props = next(s for s in get_schemas() if s["function"]["name"] == "spawn_agents")[
        "function"]["parameters"]["properties"]["tasks"]["items"]["properties"]
    props.pop("kind", None)
    doc = load(config.recommendations.file) if config is not None else None
    kinds = offered_kinds(doc, config.model_entries) if doc else []
    if kinds:
        props["kind"] = {"type": "string", "enum": kinds, "description": _DESCRIPTION}


def choose_all(config: "Config", tasks: list[dict]) -> dict[int, tuple[Recommendation | None, dict]]:
    """Task index -> (recommendation to apply or None, note for the result), for
    the tasks that name a kind. May probe endpoints: call it off the event loop."""
    if not config.recommendations.file:
        return {}
    chosen: dict = {}
    out: dict[int, tuple[Recommendation | None, dict]] = {}
    for i, item in enumerate(tasks):
        kind = item.get("kind")
        if not kind:
            continue
        kind = str(kind)
        if item.get("model"):
            rec, why = None, "the task names a model"
        else:
            if kind not in chosen:
                chosen[kind] = choose(config, kind)
            rec, why = chosen[kind]
        out[i] = (rec, {"kind": kind, "applied": rec is not None, **({"reason": why} if why else {})})
    return out


def choose(config: "Config", kind: str) -> tuple[Recommendation | None, str]:
    """(recommendation, "") or (None, why it is not applied)."""
    doc = load(config.recommendations.file)
    if doc is None:
        return None, "the recommendations file cannot be used"
    why = not_offered(doc, kind, config.model_entries)
    if why:
        return None, why
    rec = resolve(doc, kind, config.model_entries)
    entry = config.model_entries[rec.entry]
    why = (_forbidden(config, rec.entry, entry) or _would_swap(config, doc, entry)
           or _settings_problem(config, rec.settings))
    if not why:
        from agent.config.model_probe import entry_available
        if not entry_available(entry):
            why = "the recommended model is not available"
    return (None, why) if why else (rec, "")


def _forbidden(config: "Config", name: str, entry: "ModelEntry") -> str:
    from agent.config.models import ModelEntry
    from agent.config.registry import entry_tier, mode_allows
    from agent.core.model_control import worker_refusal
    if "embeddings" in (entry.tags or []) or entry.dimensions:
        return "the recommended model is an embedder"
    why = worker_refusal(config, name)
    if why:
        return why
    llm = config.llm
    session = next((e for e in config.model_entries.values()
                    if (e.base_url, e.model) == (llm.base_url, llm.model)),
                   ModelEntry(base_url=llm.base_url, model=llm.model))
    if mode_allows(entry, "cloud") and not mode_allows(session, "cloud"):
        return "a cloud model, and the session's model is not in the cloud"
    if entry_tier(entry) == "paid" and entry_tier(session) != "paid":
        return "a paid model, and the session's model is not paid"
    return ""


def _would_swap(config: "Config", doc: dict, entry: "ModelEntry") -> str:
    llm = config.llm
    if (config.recommendations.allow_swap or entry.model == llm.model
            or entry.base_url.rstrip("/") != (llm.base_url or "").rstrip("/")):
        return ""
    both = (npu_percent(doc, entry.model), npu_percent(doc, llm.model))
    if None not in both and sum(both) <= 100:
        return ""
    return "would unload the session's model"


def _settings_problem(config: "Config", settings: dict) -> str:
    """Why *settings* cannot be applied as they are; "" when they can."""
    for key, value in settings.items():
        ok = {"max_tokens": type(value) is int and value > 0,
              "reasoning_effort": isinstance(value, str) and bool(value),
              "enable_thinking": value is False}.get(key, False)
        if not ok:
            return f"setting {key} = {value!r} is not supported"
    off, effort = "enable_thinking" in settings, "reasoning_effort" in settings
    if off and effort:
        return "settings enable_thinking and reasoning_effort contradict each other"
    level = config.llm.think_level
    if (off or effort) and level != config.agent.think_level and not (off and level == "off"):
        return f"the think level was changed to {level} in this session"
    return ""


def apply(wcfg: "Config", rec: Recommendation) -> None:
    """Put the recommended settings on a worker's own config copy."""
    llm = wcfg.llm
    if "max_tokens" in rec.settings:
        llm.max_output_tokens = rec.settings["max_tokens"]
    if "reasoning_effort" in rec.settings:
        llm.reasoning_effort = rec.settings["reasoning_effort"]
    if "enable_thinking" in rec.settings:
        llm.think_level, llm.reasoning_effort = "off", ""
    wcfg.runtime_model_pinned = True    # the auto-tier ladder must not replace the model
