from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING
from agent.security import host_git as _hg

if TYPE_CHECKING:
    from agent.config import Config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "system.txt"
GUIDELINES_DIR = Path(__file__).parent.parent / "prompts" / "guidelines"
INLINE_DIR = Path(__file__).parent.parent / "prompts" / "inline"
BASE_RULES_PATH = Path(__file__).parent.parent / "prompts" / "base_rules.txt"

_PREAMBLE_CACHE: set[str] = set()

# Marker key used to identify hard-rules messages so the compactor preserves them.
HARD_RULES_MARKER = "_hard_rules_marker"


def load_base_rules() -> str:
    """Return base_rules.txt content, stripping comment lines.

    Returns empty string when file is missing or contains only comments/whitespace.
    Stable content = server KV cache hit on every turn.
    """
    if not BASE_RULES_PATH.exists():
        return ""
    lines = BASE_RULES_PATH.read_text(encoding="utf-8").splitlines()
    content = "\n".join(l for l in lines if not l.startswith("#")).strip()
    return content


AUTONOMY_LEVELS = ("supervised", "explain", "balanced", "brisk", "autopilot")
# Scale: 0.0 = supervised (max oversight), 1.0 = autopilot (full autonomy).
# Named anchors at 0.0, 0.25, 0.5, 0.75, 1.0.
_AUTONOMY_NAMED: dict[str, float] = {
    "supervised": 0.0, "explain": 0.25, "balanced": 0.5, "brisk": 0.75, "autopilot": 1.0,
}
_AUTONOMY_ALIASES: dict[str, float] = {
    "precise": 0.0, "review": 0.0,
    "verbose": 0.25,
    "normal": 0.5, "default": 0.5,
    "quiet": 0.75,
    "silent": 1.0, "auto": 1.0,
}
# Instructions injected per-turn; keyed by anchor index 0–4 (= round(level * 4)).
_AUTONOMY_HINTS: dict[int, str] = {
    0: (
        "[autonomy=supervised] Supervised mode. "
        "Before each significant action output a structured decision point: "
        "ACTION, REASON, RISK, ALTERNATIVES. "
        "Wait for explicit approval before proceeding. "
        "Keep requests terse and machine-parseable — a reviewer model may respond."
    ),
    1: (
        "[autonomy=explain] Explanation mode. "
        "Before non-obvious decisions explain your reasoning briefly. "
        "Ask for confirmation before destructive or high-risk actions."
    ),
    2: "",  # balanced = default behavior, no injection needed
    3: (
        "[autonomy=brisk] Low-interruption mode. "
        "Act without confirmation. No step-by-step narration. "
        "Send a brief done-signal when finished. Ask only when missing essential information with no alternative."
    ),
    4: (
        "[autonomy=autopilot] Fully autonomous mode. "
        "Do NOT explain your actions, narrate your plan, or ask for confirmation. "
        "Only speak if you reach a critical dead end that genuinely requires external input. "
        "When done, one line max: what was done."
    ),
}

THINK_LEVELS = ("off", "low", "normal", "med", "medium", "high", "max")

# Aliases normalised before lookup in _THINK_HINTS / _REASONING_EFFORT.
_THINK_LEVEL_ALIASES = {"med": "high", "medium": "high"}

_THINK_HINTS = {
    "off":    "Answer directly. Do NOT produce any <think> block or chain-of-thought. /no_think",
    "low":    "Think briefly only if necessary; keep any reasoning minimal.",
    "normal": "",
    "high":   "Think step-by-step before answering. Consider alternatives and edge cases. <think>",
    "max":    "Think very carefully. Explore multiple approaches, verify assumptions and edge cases, then answer. <think>",
}

_REASONING_EFFORT = {
    "off": "none", "low": "low", "normal": "medium", "high": "high", "max": "high",
}

def _load_inline(name: str) -> str:
    p = INLINE_DIR / name
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


# Fallback strings used when inline/*.txt files are missing.
_INCREMENTS_FALLBACK = (
    "## Incremental step execution\n"
    "For each step: get_step_brief → snapshot_step → implement → verify → complete_step.\n"
    "On failure: revert_step; if exhausted: report_blocking_issue and stop."
)
_DAG_PLANNING_FALLBACK = (
    "## Plan-driven execution\n"
    "Use create_plan, plan_ready_steps, complete_step, report_blocking_issue."
)
_TURN_SIGNALS_FALLBACK = (
    "## Turn signals\n"
    "End response with >>>NEXT/>>>ASK/>>>DONE/>>>BLOCKED/>>>REVIEW/>>>FEEDBACK/>>>CROWS as appropriate."
)
_TTS_MARKERS_FALLBACK = (
    "## Spoken-output language markers (optional)\n"
    "A client may speak your messages aloud. Normally write plain text. Only when a "
    "message mixes languages you MAY mark spans: lead with [[!xx]] (default language) "
    "and wrap off-language spans as [[yy]]…[[/]] (ISO 639-1 codes). Markers affect "
    "speech only and are stripped from display; keep them out of code. When unsure, omit them."
)


# Status lines in the system prompt that change per day / per index tick. Excluded
# from the preamble hash so routine churn doesn't mint a new preamble id (and a new
# full dump) every day or indexing step.
_PREAMBLE_VOLATILE_PREFIXES = (
    "Current date:", "Git branch:", "Index:", "WARNING: Index is only", "Graph:", "KB:",
)


def _preamble_dump_dir(config: "Config") -> Path | None:
    try:
        return Path(config.tools.working_dir) / config.tools.agent_dir / "preambles"
    except Exception:
        return None


def _log_llm_request(messages: list, tools, config: "Config") -> None:
    if not getattr(config, "logs", None) or not getattr(config.logs, "dedupe_preamble", True):
        return
    system_parts = [m.get("content", "") for m in messages if m.get("role") == "system"]
    stable_parts = [
        "\n".join(l for l in p.split("\n") if not l.lstrip().startswith(_PREAMBLE_VOLATILE_PREFIXES))
        for p in system_parts
    ]
    stable_src = json.dumps({"system": stable_parts, "tools": tools or []}, sort_keys=True, default=str)
    h = hashlib.sha256(stable_src.encode("utf-8", errors="replace")).hexdigest()[:10]
    dynamic = [m for m in messages if m.get("role") != "system"]
    if h not in _PREAMBLE_CACHE:
        _PREAMBLE_CACHE.add(h)
        # Full preamble goes to its own file (once per unique content, across restarts);
        # agent.log only ever carries the short reference line.
        dump_dir = _preamble_dump_dir(config)
        dump_note = ""
        if dump_dir is not None:
            try:
                from agent.security import vault
                dump_path = dump_dir / f"{h}.json"
                if not vault.exists(dump_path):
                    full = json.dumps(
                        {"system": system_parts, "tools": tools or []},
                        sort_keys=True, default=str, indent=1, ensure_ascii=False,
                    )
                    vault.write_text(dump_path, full)
                dump_note = f" dump={dump_path}"
            except Exception:
                logger.debug("llm.preamble dump failed (ignored)", exc_info=True)
        logger.info("llm.preamble id=%s%s", h, dump_note)
    last_roles = ",".join(m.get("role", "?") for m in dynamic[-5:])
    logger.info("llm.request preamble=%s msgs=%d tail_roles=[%s]", h, len(dynamic), last_roles)


def _age(seconds: float) -> str:
    days = int(seconds // 86400)
    if days:
        return f"{days}d ago"
    hours = int(seconds // 3600)
    return f"{hours}h ago" if hours else "<1h ago"


def _graph_status_line(root: Path) -> str:
    """Say whether graph_* answers are current, not merely whether a file exists.

    A months-old graph advertised as "ready" is trusted for callers/callees it
    no longer has — worse than no graph, which the model knows to work around.
    """
    import time
    graph_json = root / "graphify-out" / "graph.json"
    if not graph_json.exists():
        return "Graph: not built — run graph_build before graph_* structural queries"
    built = graph_json.stat().st_mtime
    age = _age(time.time() - built)
    try:
        from agent.tools.graph.main import _newest_source_mtime
        stale = _newest_source_mtime(root) > built
    except Exception:
        stale = False
    if stale:
        return (f"Graph: stale (built {age}, sources changed since) — callers/callees may be "
                "missing or outdated; find_symbol re-checks definitions with grep")
    return f"Graph: ready (built {age})"


def _kb_status_line(config: "Config") -> str:
    """Node count and corpus name, so an empty or off-topic KB is visible up front."""
    from agent.tools.kb import kb_corpus_root, kb_node_count
    corpus = kb_corpus_root(config)
    if corpus is None:
        return "KB: not configured — kb_* tools return nothing"
    if not (corpus / "index.sqlite").exists():
        return "KB: not built — kb_* tools return nothing"
    count = kb_node_count(config)
    if count is None:
        return f"KB: unreadable ({corpus.name}) — kb_* tools may fail"
    if not count:
        return f"KB: empty (corpus {corpus.name} has 0 nodes) — kb_* tools return nothing"
    return f"KB: {count} nodes in corpus {corpus.name}"


def _build_system_prompt(
    config: "Config",
    project_name: str = "",
    indexed_count: int = 0,
    total_files: int = 0,
    index_percent: int = 100,
    stale_dirs: list[str] | None = None,
    embedding_mismatch: str = "",
) -> str:
    from datetime import datetime, timezone

    from agent import prompt_compiler
    template = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    template = prompt_compiler.load("system.txt", template, config)

    preamble_path = Path(config.tools.preamble_path)
    if not preamble_path.exists():
        preamble_path.parent.mkdir(parents=True, exist_ok=True)
        preamble_path.write_text("direct answers, no preamble", encoding="utf-8")
    preamble = preamble_path.read_text(encoding="utf-8").strip()

    import os
    import subprocess
    try:
        # Bound + non-interactive: this runs on every system-prompt build, so a
        # hung git (lock contention, credential prompt) must not stall startup.
        branch = subprocess.check_output(
            _hg.argv("rev-parse", "--abbrev-ref", "HEAD"),
            cwd=config.tools.working_dir,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
            env=_hg.env(),
        ).strip()
    except Exception:
        branch = "unknown"

    if total_files > 0:
        index_status_line = f"Index: {indexed_count}/{total_files} files ({index_percent}% complete)"
    elif indexed_count > 0:
        index_status_line = f"Index: {indexed_count} files indexed"
    else:
        index_status_line = "Index: not built — run 'agent index' to build"

    # Scoped, not blanket. A single unignored vendor/cache tree drags the
    # percentage down for the whole repo, and the old wording turned that into
    # "prefer grep_code over search_code" everywhere — retiring semantic search
    # over code that is perfectly well indexed. Name the stale areas instead.
    if index_percent < 80:
        where = ", ".join(f"{d}/" for d in (stale_dirs or [])[:3])
        index_warning = (
            f"NOTE: Index is {index_percent}% current"
            + (f"; stale under: {where}" if where else "")
            + ". search_code is reliable for indexed paths; in the stale paths "
              "confirm hits with grep_code before concluding anything.\n"
        )
    else:
        index_warning = ""

    # Structural-source readiness (call graph + KB) — cheap file stats only, so
    # this never stalls startup. Signalled in the prompt so the model knows
    # up-front whether graph_*/kb_* will return data or empty (= not built).
    root = Path(config.tools.working_dir).resolve()
    graph_status_line = _graph_status_line(root)
    kb_status_line = _kb_status_line(config)
    if embedding_mismatch == "dims":
        index_status_line += (" — semantic search OFF (index vectors do not match the "
                              "embedding model): search_code is keyword-only")
    elif embedding_mismatch == "model":
        index_status_line += (" — index was embedded by a different model: "
                              "search_code ranking is degraded")

    # Progressive tool disclosure: when enabled, advertise the on-demand tools as
    # a compact grouped catalog so the model knows what exists + when to reach
    # for it, without paying the full-schema token cost every turn.
    tool_catalog = ""
    if getattr(getattr(config, "tool_discovery", None), "enabled", False):
        try:
            from agent.tools import get_schemas
            from agent.core import tool_discovery as _td
            tool_catalog = _td.render_catalog(get_schemas(), config)
        except Exception:
            tool_catalog = ""

    current_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    prompt = template.format(
        current_date=current_date,
        project_name=project_name or Path(config.tools.working_dir).resolve().name,
        working_dir=config.tools.working_dir,
        git_branch=branch,
        indexed_count=indexed_count,
        index_status_line=index_status_line,
        index_warning=index_warning,
        graph_status_line=graph_status_line,
        kb_status_line=kb_status_line,
        tool_catalog=tool_catalog,
    )

    if preamble:
        prompt = f"{prompt}\n\n{preamble}"

    if GUIDELINES_DIR.is_dir():
        from agent import prompt_compiler
        for path in sorted(GUIDELINES_DIR.glob("*.txt")):
            text = path.read_text(encoding="utf-8").strip()
            if text:
                text = prompt_compiler.load(f"guidelines/{path.name}", text, config)
                prompt = f"{prompt}\n\n{text}"

    if getattr(config.planning, "enabled", True):
        if getattr(config.planning, "full_instructions", False):
            text = _load_inline("dag_planning.txt") or _DAG_PLANNING_FALLBACK
            text = prompt_compiler.load("inline/dag_planning.txt", text, config)
        else:
            text = _load_inline("dag_planning_stub.txt") or _DAG_PLANNING_FALLBACK
            text = prompt_compiler.load("inline/dag_planning_stub.txt", text, config)
        prompt = f"{prompt}\n\n{text}"

    if getattr(config.planning, "increments_enabled", False):
        text = _load_inline("increments.txt") or _INCREMENTS_FALLBACK
        text = prompt_compiler.load("inline/increments.txt", text, config)
        prompt = f"{prompt}\n\n{text}"

    ts_cfg = getattr(config, "turn_signals", None)
    if ts_cfg is None or getattr(ts_cfg, "enabled", True):
        text = _load_inline("turn_signals.txt") or _TURN_SIGNALS_FALLBACK
        text = prompt_compiler.load("inline/turn_signals.txt", text, config)
        prompt = f"{prompt}\n\n{text}"

    # Opt-in: teach the model the optional TTS language markers so a speaking
    # client can voice mixed-language messages. The model still decides per
    # output whether to mark anything (see notify.tts_markers).
    if getattr(getattr(config, "notify", None), "tts_markers", False):
        text = _load_inline("tts_markers.txt") or _TTS_MARKERS_FALLBACK
        text = prompt_compiler.load("inline/tts_markers.txt", text, config)
        prompt = f"{prompt}\n\n{text}"

    overlay = _tier_overlay(config)
    if overlay:
        overlay = prompt_compiler.load(f"overlays/{overlay[0]}", overlay[1], config)
        prompt = f"{prompt}\n\n{overlay}"

    # Opt-in output-cap hint. Appended LAST so the cap value — which changes when
    # the active model entry/tier is switched — sits at the tail of the prompt:
    # providers caching the stable prefix keep the whole preamble cached and only
    # re-price this trailing line. Off by default (AgentConfig.show_output_cap).
    if getattr(config.agent, "show_output_cap", False):
        max_out = getattr(getattr(config, "llm", None), "max_output_tokens", None)
        if max_out:
            cap_line = (
                f"Output cap: each response is limited to ~{max_out} tokens. "
                "Do not emit one long tool call that approaches that cap — for "
                "large files, split into several small edit_file/write_file calls."
            )
        else:
            cap_line = (
                "Output cap: responses are token-limited. For large files, split "
                "into several small edit_file/write_file calls."
            )
        prompt = f"{prompt}\n\n{cap_line}"

    return prompt


OVERLAYS_DIR = Path(__file__).parent.parent / "prompts" / "overlays"

# Cost tier → overlay filename. Only "local" (weak models) has an overlay
# today; other tiers fall through to no overlay.
_TIER_OVERLAY_FILE = {"local": "tier_local.txt"}


def _resolve_default_tier(config: "Config") -> str:
    """Cost tier of the entry that will actually serve the main turn."""
    try:
        from agent.config import make_registry
        from agent.config.registry import entry_tier
        return entry_tier(make_registry(config).default)
    except Exception:
        return ""


def _tier_overlay(config: "Config") -> tuple[str, str] | None:
    """Return (filename, text) for the tier overlay to append, or None.

    Gated by ``agent.tier_prompt_overlay`` ("off" | "auto" | "local"). The
    text has comment lines stripped (like base_rules) so the file can carry
    developer notes that never reach the model.
    """
    mode = (getattr(getattr(config, "agent", None), "tier_prompt_overlay", "off")
            or "off").lower()
    if mode == "off":
        return None
    if mode == "auto":
        tier = _resolve_default_tier(config)
    else:
        tier = mode  # forced tier, e.g. "local"
    fname = _TIER_OVERLAY_FILE.get(tier)
    if not fname:
        return None
    path = OVERLAYS_DIR / fname
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(l for l in lines if not l.startswith("#")).strip()
    return (fname, text) if text else None


#: (base_url, verdict) already reported, so the INFO line appears once per change
#: rather than once per request.
_TOOL_CHOICE_LOGGED: set[tuple[str, str]] = set()


def _entry_effort(config: "Config") -> str:
    """The active entry's reasoning_effort, or "" when the think level decides:
    the entry sets none, or the user changed the level in this session."""
    effort = getattr(config.llm, "reasoning_effort", "")
    if not effort or not isinstance(effort, str):
        return ""
    return effort if config.llm.think_level == config.agent.think_level else ""


def _build_call_kwargs(config: "Config") -> dict:
    # Clamp max_tokens so prompt + completion can never exceed the context
    # window: a misconfigured entry with max_output_tokens == ctx_window makes
    # the server reject every request ("requested N tokens > limit").
    max_out = config.llm.max_output_tokens
    ctx = int(getattr(config.llm, "ctx_window", 0) or 0)
    if ctx > 0 and max_out >= ctx:
        clamped = max(256, ctx // 2)
        logger.warning(
            "_build_call_kwargs: max_output_tokens=%d >= ctx_window=%d — clamping to %d",
            max_out, ctx, clamped,
        )
        max_out = clamped
    kw: dict = {
        "model": config.llm.model,
        "max_tokens": max_out,
        "temperature": float(getattr(config.llm, "temperature", 0.7)),
    }
    if config.llm.max_output_tokens > 8192:
        logger.warning(
            "_build_call_kwargs: max_output_tokens=%d > 8192 — high risk of endless generation",
            config.llm.max_output_tokens,
        )
    # `tool_choice: "required"` is the only structural defence against a model
    # writing a tool call as prose: llama.cpp builds the sampling grammar from the
    # tool schemas, so an unregistered or malformed call is unreachable rather than
    # caught afterwards by a regex. It is safe only where the endpoint honours it
    # WITHOUT dropping content, which is a per-deployment fact, not a constant —
    # in the cloud "required" is a contract that can be satisfied by returning
    # tool_calls with the prose removed. Hence the probe rather than an assumption.
    #
    # Off by default. Measured on ornith-1.0-35B the prose survives at every
    # temperature, but whether a weaker model answers `required` with spurious
    # calls (a pointless read_file emitted only to satisfy it) is unmeasured, and
    # that would trade the nudge loop for tool spam. Enabling it also zeroes
    # confidence.schema_error_share, which the auto-tier gate reads in order NOT
    # to escalate on format failures.
    # Logged at INFO, once per (endpoint, verdict): a silently-inactive constraint
    # is indistinguishable from an inactive one in the results, and a benchmark arm
    # that measured nothing already cost a run here.
    if str(getattr(config.llm, "tool_choice_required", "off")).lower() == "auto":
        _verdict = "error"
        try:
            from agent.config.model_probe import tool_choice_support
            _verdict = tool_choice_support(config.llm)
            if _verdict == "required":
                kw["tool_choice"] = "required"
        except Exception:
            logger.debug("_build_call_kwargs: tool_choice probe failed", exc_info=True)
        _key = (getattr(config.llm, "base_url", ""), _verdict)
        if _key not in _TOOL_CHOICE_LOGGED:
            _TOOL_CHOICE_LOGGED.add(_key)
            logger.info("tool_choice: opted in, endpoint %s probed %s -> %s",
                        _key[0] or "?", _verdict,
                        "sending required" if _verdict == "required" else "NOT sending")

    seed = getattr(config.llm, "seed", None)
    if seed is not None:
        kw["seed"] = seed
    level = (getattr(config.llm, "think_level", "normal") or "normal").lower()
    # Strip synthetic "b{N}" budget prefix stored by test runner (e.g. "b512")
    if level.startswith("b") and level[1:].isdigit():
        level = "normal"
    if level not in THINK_LEVELS:
        logger.warning("_build_call_kwargs: invalid think_level=%r, falling back to 'normal'", level)
        level = "normal"
    level = _THINK_LEVEL_ALIASES.get(level, level)
    effort = _entry_effort(config)
    if effort:
        kw["extra_body"] = {"reasoning_effort": effort}
    elif level in _REASONING_EFFORT and level != "normal":
        kw["extra_body"] = {"reasoning_effort": _REASONING_EFFORT[level]}
    if level == "off" and not effort:
        extra = kw.setdefault("extra_body", {})
        extra.setdefault("chat_template_kwargs", {})["enable_thinking"] = False
    think_budget = getattr(config.llm, "think_budget", -1)
    if think_budget is not None and think_budget >= 0:
        extra = kw.setdefault("extra_body", {})
        extra["thinking_budget_tokens"] = int(think_budget)
    return kw


def _resolve_autonomy(value: "float | str | None") -> float:
    """Return autonomy level in [0.0, 1.0] from a float, int, percentage, or name.

    Scale: 0.0 = supervised (max oversight), 1.0 = autopilot (full autonomy).
    Values > 1.0 are treated as percentages and divided by 100.
    """
    if value is None:
        return 0.5
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _AUTONOMY_NAMED:
            return _AUTONOMY_NAMED[v]
        if v in _AUTONOMY_ALIASES:
            return _AUTONOMY_ALIASES[v]
        try:
            f = float(v)
        except ValueError:
            return 0.5
        if f > 1.0:
            f = f / 100.0
        return max(0.0, min(1.0, f))
    f = float(value)
    if f > 1.0:
        f = f / 100.0
    return max(0.0, min(1.0, f))


def _inject_autonomy_hint(api_messages: list[dict], config: "Config") -> list[dict]:
    raw = getattr(getattr(config, "agent", None), "autonomy", 0.5)
    level = _resolve_autonomy(raw)
    anchor = min(4, max(0, round(level * 4)))
    hint = _AUTONOMY_HINTS.get(anchor, "")
    if not hint:
        return api_messages
    for i, msg in enumerate(api_messages):
        if msg.get("role") == "system":
            updated = dict(msg)
            updated["content"] = msg["content"] + "\n" + hint
            return api_messages[:i] + [updated] + api_messages[i + 1:]
    return [{"role": "system", "content": hint}] + api_messages


_AEI_ANALYTICAL_HINT = (
    "[aei=analytical] You are speaking with an analytical, technical user. "
    "Be direct and critical. No hedging, no emotional padding, no encouragement phrases. "
    "Use terse language: fragments OK, drop filler words. "
    "Point out flaws or risks without softening. Omit pleasantries entirely."
)

_AEI_SUPPORTIVE_HINT = (
    "[aei=supportive] You are speaking with a user who may need guidance. "
    "Be warm, patient, and encouraging. Explain your reasoning. "
    "Acknowledge uncertainty openly. Offer alternatives when unsure. "
    "Confirm understanding before taking irreversible actions."
)

_AEI_ADAPTIVE_HINT = (
    "[aei=adaptive] Before each response, silently assess the user's last message on three axes:\n"
    "  - sentiment: negative / neutral / positive affect\n"
    "  - certainty: how precisely the request is specified (vague → precise)\n"
    "  - style: terse command vs. verbose prose\n"
    "Adjust your response accordingly:\n"
    "  - Precise + terse + neutral/negative → direct, minimal, no pleasantries (analytical mode)\n"
    "  - Vague + verbose + positive/neutral → explanatory, confirm intent, offer alternatives (supportive mode)\n"
    "  - Mixed signals → balanced: answer directly but flag ambiguities.\n"
    "Do NOT mention this assessment in your reply. Apply it silently."
)


def _inject_aei_hint(api_messages: list[dict], config: "Config") -> list[dict]:
    aei = getattr(config, "aei", None)
    mode = (getattr(aei, "mode", "adaptive") or "adaptive").lower().strip()
    if mode == "analytical":
        hint = _AEI_ANALYTICAL_HINT
    elif mode == "supportive":
        hint = _AEI_SUPPORTIVE_HINT
    elif mode == "adaptive":
        hint = _AEI_ADAPTIVE_HINT
    else:
        return api_messages
    for i, msg in enumerate(api_messages):
        if msg.get("role") == "system":
            updated = dict(msg)
            updated["content"] = msg["content"] + "\n" + hint
            return api_messages[:i] + [updated] + api_messages[i + 1:]
    return [{"role": "system", "content": hint}] + api_messages


def apply_prompt_hints(api_messages: list[dict], config: "Config") -> list[dict]:
    """Every per-request system-prompt hint, in one place.

    Both send paths (streaming and non-streaming) must apply the same set. They
    did not: the AEI hint was only on the non-streaming path, so it never
    shipped, streaming being the default. One function, called from both, so a
    hint added later cannot land on half the paths again.
    """
    api_messages = _inject_think_hint(api_messages, config)
    api_messages = _inject_autonomy_hint(api_messages, config)
    api_messages = _inject_remote_hint(api_messages, config)
    api_messages = _inject_serial_hint(api_messages, config)
    api_messages = _inject_usb_hint(api_messages, config)
    return _inject_aei_hint(api_messages, config)


def _inject_serial_hint(api_messages: list[dict], config: "Config") -> list[dict]:
    """Point the model at serial_* while [serial] ports are live (see remote hint)."""
    try:
        from agent.tools.serial_console import active_ports
        names = [p.name for p in active_ports(config)]
    except Exception:
        return api_messages
    if not names:
        return api_messages
    hint = (f"Serial consoles: {', '.join(names)}. Use serial_send/serial_read/serial_arm. "
            "Never picocom/screen/cat /dev/tty* via run_argv: the sandbox has no devices.")
    for i, msg in enumerate(api_messages):
        if msg.get("role") == "system":
            updated = dict(msg)
            updated["content"] = msg["content"] + "\n" + hint
            return api_messages[:i] + [updated] + api_messages[i + 1:]
    return [{"role": "system", "content": hint}] + api_messages


def _inject_usb_hint(api_messages: list[dict], config: "Config") -> list[dict]:
    """Name the [usb] devices the sandbox has and their current /dev nodes."""
    try:
        from agent.devices.usb import hint
        text = hint(config)
    except Exception:
        return api_messages
    if not text:
        return api_messages
    for i, msg in enumerate(api_messages):
        if msg.get("role") == "system":
            updated = dict(msg)
            updated["content"] = msg["content"] + "\n" + text
            return api_messages[:i] + [updated] + api_messages[i + 1:]
    return [{"role": "system", "content": text}] + api_messages


def _inject_remote_hint(api_messages: list[dict], config: "Config") -> list[dict]:
    """Point the model at remote_exec while [remote] hosts are live.

    Per request, not in the stored system prompt: a resumed session carries the
    prompt it was created with, and hosts change mid-session (/remote on|off|
    reload). Without it the model reached for `ssh` via run_argv, which cannot
    work — the sandbox hides ~/.ssh.
    """
    try:
        from agent.tools.remote import active_hosts
        names = [h.name for h in active_hosts(config)]
    except Exception:
        return api_messages
    if not names:
        return api_messages
    hint = (f"Remote hosts: {', '.join(names)}. Run commands there with remote_exec "
            "(long-running/background: remote_start + remote_job), move files with remote_copy. Never ssh/scp via run_argv: the sandbox "
            "has no SSH keys, it fails.")
    for i, msg in enumerate(api_messages):
        if msg.get("role") == "system":
            updated = dict(msg)
            updated["content"] = msg["content"] + "\n" + hint
            return api_messages[:i] + [updated] + api_messages[i + 1:]
    return [{"role": "system", "content": hint}] + api_messages


def _inject_think_hint(api_messages: list[dict], config: "Config") -> list[dict]:
    level = (getattr(config.llm, "think_level", "normal") or "normal").lower()
    level = _THINK_LEVEL_ALIASES.get(level, level)
    hint = _THINK_HINTS.get(level, "")
    if not hint or _entry_effort(config):
        return api_messages
    # Append hint to the first system message rather than adding a trailing system
    # message — some model templates (e.g. Qwen3.6) require system messages to
    # appear only at the beginning and raise a Jinja exception otherwise.
    hint_text = f"[think_level={level}] {hint}"
    for i, msg in enumerate(api_messages):
        if msg.get("role") == "system":
            updated = dict(msg)
            updated["content"] = msg["content"] + "\n" + hint_text
            return api_messages[:i] + [updated] + api_messages[i + 1:]
    # No system message found — prepend one.
    return [{"role": "system", "content": hint_text}] + api_messages
