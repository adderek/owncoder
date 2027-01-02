"""Config loading: TOML/YAML merge, env overrides, reachability check."""
from __future__ import annotations

import copy
import logging
import os
import tomllib
import urllib.request
import urllib.error
from pathlib import Path

from .models import Config, KbConfig, AEIConfig, ModelEntry, NotifyChannelConfig

logger = logging.getLogger(__name__)


_BOOL_WORDS = {"1": True, "true": True, "yes": True, "on": True,
               "0": False, "false": False, "no": False, "off": False}


def _env_bool(val: str) -> bool:
    return _BOOL_WORDS[val.strip().lower()]


def _env_value(key: str, val: str, kind, current):
    """*val* converted by *kind*, or *current* with a report when it cannot be.

    An unknown word used to mean "false", so REQUIRE_SANDBOX=enabled turned the
    sandbox requirement off.
    """
    try:
        return kind(val)
    except (KeyError, ValueError):
        want = "on or off" if kind is _env_bool else "a number"
        _config_problem(f"${key} must be {want}, got {val!r} — the variable is ignored, "
                        f"the value stays {current!r}")
        return current


def _apply_env_overrides(config: Config) -> None:
    env_map = {
        "AGENT_LLM_BASE_URL": ("llm", "base_url"),
        "AGENT_LLM_API_KEY": ("llm", "api_key"),
        "AGENT_LLM_MODEL": ("llm", "model"),
        "AGENT_LLM_MAX_OUTPUT_TOKENS": ("llm", "max_output_tokens"),
        "AGENT_LLM_TEMPERATURE": ("llm", "temperature"),
        "AGENT_LLM_REQUEST_TIMEOUT": ("llm", "request_timeout"),
        "AGENT_GOAL": ("agent", "goal"),
        "AGENT_GOAL_MAX_ITERATIONS": ("agent", "goal_max_iterations"),
        "AGENT_LLM_THINK_LEVEL": ("agent", "think_level"),
        "AGENT_LLM_THINK_BUDGET": ("llm", "think_budget"),
        "AGENT_LLM_AUTO_DETECT_CTX": ("agent", "auto_detect_ctx"),
        "AGENT_LLM_NARRATION_FALLBACK": ("agent", "narration_fallback"),
        "AGENT_TEST_EDIT_HINT": ("agent", "test_edit_hint"),
        "AGENT_LLM_TOOL_CHOICE_REQUIRED": ("llm", "tool_choice_required"),
        "AGENT_VISION": ("agent", "vision"),
        "AGENT_TIER_PROMPT_OVERLAY": ("agent", "tier_prompt_overlay"),
        "AGENT_PURPOSE_SCAFFOLD": ("loop_guard", "purpose_scaffold"),
        "AGENT_COMPACTION_TAIL_FRACTION": ("llm", "compaction_tail_fraction"),
        "AGENT_LOOP_GUARD_ENABLED": ("loop_guard", "enabled"),
        "AGENT_LOOP_GUARD_WINDOW": ("loop_guard", "window"),
        "AGENT_LOOP_GUARD_THRESHOLD": ("loop_guard", "repeat_threshold"),
        "AGENT_VERIFY_ENABLED": ("verify", "enabled"),
        "AGENT_VERIFY_COMMAND": ("verify", "command"),
        "AGENT_VERIFY_TIMEOUT": ("verify", "timeout_s"),
        "AGENT_EMBEDDINGS_BASE_URL": ("embeddings", "base_url"),
        "AGENT_EMBEDDINGS_MODEL": ("embeddings", "model"),
        "AGENT_EMBEDDINGS_DIMENSIONS": ("embeddings", "dimensions"),
        "AGENT_EMBEDDINGS_MAX_TOKENS": ("embeddings", "max_tokens"),
        "AGENT_EMBEDDINGS_WORKERS": ("embeddings", "embed_workers"),
        "AGENT_RAG_DB_PATH": ("rag", "db_path"),
        "AGENT_RAG_ARCHIVE_DB_PATH": ("rag", "archive_db_path"),
        "AGENT_RAG_ARCHIVE_TTL_DAYS": ("rag", "archive_ttl_days"),
        "AGENT_RAG_TOP_K": ("rag", "top_k"),
        "AGENT_TOOLS_ALLOW_SHELL": ("tools", "allow_shell"),
        "AGENT_TOOLS_SHELL_TIMEOUT": ("tools", "shell_timeout"),
        "AGENT_TOOLS_WORKING_DIR": ("tools", "working_dir"),
        "AGENT_TOOLS_EDIT_VIEW": ("tools", "edit_view"),
        "AGENT_UI_MODE": ("ui", "mode"),
        "AGENT_ASM_ENABLED": ("asm", "enabled"),
        "AGENT_ASM_SPLITTER_CTX_TOKENS": ("asm", "splitter_ctx_tokens"),
        "AGENT_ASM_SPLITTER_OVERLAP_LINES": ("asm", "splitter_overlap_lines"),
        "AGENT_ASM_DESCRIBER_MODEL": ("asm", "describer_model"),
        "AGENT_ASM_DESCRIBER_CTX_TOKENS": ("asm", "describer_ctx_tokens"),
        "AGENT_ASM_GROUP_SIZE": ("asm", "group_size"),
        "AGENT_ASM_MAX_LEVELS": ("asm", "max_levels"),
        "AGENT_ASM_REA_SERVER": ("asm", "rea_server"),
        "AGENT_COMPILE_PROMPTS": ("compile_prompts", "enabled"),
        "AGENT_COMPILE_PROMPTS_AUTO_RECOMPILE": ("compile_prompts", "auto_recompile"),
        "AGENT_COMPILE_PROMPTS_THRESHOLD": ("compile_prompts", "error_rate_threshold"),
        "AGENT_COMPILE_PROMPTS_MIN_SAMPLES": ("compile_prompts", "min_samples"),
        "AGENT_COMPILE_PROMPTS_CACHE_DIR": ("compile_prompts", "cache_dir"),
        "AGENT_TOKEN_LIMITS_ASM_SPLITTER": ("token_limits", "asm_splitter"),
        "AGENT_TOKEN_LIMITS_ASM_DESCRIBER": ("token_limits", "asm_describer"),
        "AGENT_TOKEN_LIMITS_ASM_FUNCTION": ("token_limits", "asm_function"),
        "AGENT_TOKEN_LIMITS_COMMIT_MESSAGE": ("token_limits", "commit_message"),
        "AGENT_TOKEN_LIMITS_COMMIT_MESSAGE_RESERVED": ("token_limits", "commit_message_reserved"),
        "AGENT_TOKEN_LIMITS_COMMIT_CHUNK_CHARS": ("token_limits", "commit_chunk_chars"),
        "AGENT_TOKEN_LIMITS_COMMIT_SUMMARY_TOKENS": ("token_limits", "commit_summary_tokens"),
        "AGENT_TOKEN_LIMITS_PROMPT_COMPILE_MIN": ("token_limits", "prompt_compile_min"),
        "AGENT_TOKEN_LIMITS_COMPACTOR_ANALYZE_MIN": ("token_limits", "compactor_analyze_min"),
        "AGENT_TOKEN_LIMITS_COMPACTOR_SYNTH_INITIAL": ("token_limits", "compactor_synthesize_initial"),
        "AGENT_TOKEN_LIMITS_COMPACTOR_SYNTH_RETRY": ("token_limits", "compactor_synthesize_retry"),
        "AGENT_TOOL_COMPACTION_ENABLED": ("tool_compaction", "enabled"),
        "AGENT_TOOL_COMPACTION_BASE_URL": ("tool_compaction", "base_url"),
        "AGENT_TOOL_COMPACTION_API_KEY": ("tool_compaction", "api_key"),
        "AGENT_TOOL_COMPACTION_MODEL": ("tool_compaction", "model"),
        "AGENT_TOOL_COMPACTION_MAX_OUTPUT_TOKENS": ("tool_compaction", "max_output_tokens"),
        "AGENT_TOOL_COMPACTION_TIMEOUT": ("tool_compaction", "timeout_seconds"),
        "AGENT_TOOL_COMPACTION_MIN_LENGTH": ("tool_compaction", "min_length_to_compact"),
        "AGENT_TOOL_COMPACTION_CONCURRENCY": ("tool_compaction", "concurrency_limit"),
        "AGENT_TOOL_COMPACTION_PROMPT_PATH": ("tool_compaction", "prompt_path"),
        "AGENT_SECURITY_BACKEND": ("security", "sandbox_backend"),
        "AGENT_SECURITY_REQUIRE_SANDBOX": ("security", "require_sandbox"),
        "AGENT_SECURITY_REQUIRE_SECCOMP": ("security", "require_seccomp"),
        "AGENT_SECURITY_NETWORK": ("security", "network"),
        "AGENT_SECURITY_NETWORK_ISOLATION": ("security", "network_isolation"),
        "AGENT_SECURITY_CPU_SECONDS": ("security", "cpu_seconds"),
        "AGENT_SECURITY_WALL_SECONDS": ("security", "wall_seconds"),
        "AGENT_SECURITY_RSS_MB": ("security", "rss_mb"),
        "AGENT_SECURITY_FOLLOW_SYMLINKS": ("security", "follow_symlinks"),
        "AGENT_PLANNING_ENABLED": ("planning", "enabled"),
        "AGENT_PLANNING_INCREMENTS_ENABLED": ("planning", "increments_enabled"),
        "AGENT_PLANNING_MAX_STEP_RETRIES": ("planning", "max_step_retries"),
        "AGENT_RECOVERY_PROMPT_MODE": ("recovery", "prompt_mode"),
        "AGENT_RECOVERY_ENABLED": ("recovery", "enabled"),
        "AGENT_EXPLORE_ENABLED": ("explore", "enabled"),
        "AGENT_EXPLORE_MODEL": ("explore", "model"),
        "AGENT_EXPLORE_MAX_ITERATIONS": ("explore", "max_iterations"),
        "AGENT_WEB_SEARCH_ENABLED": ("web_search", "enabled"),
        "AGENT_WEB_SEARCH_BACKEND": ("web_search", "backend"),
        "AGENT_AUTONOMY": ("agent", "autonomy"),
        "AGENT_MODEL_MODE": ("agent", "model_mode"),
        "AGENT_CONFIDENCE_GUARD_ENABLED": ("confidence_guard", "enabled"),
        "AGENT_CONFIDENCE_GUARD_WINDOW": ("confidence_guard", "window"),
        "AGENT_CONFIDENCE_GUARD_ERROR_THRESHOLD": ("confidence_guard", "error_rate_threshold"),
        "AGENT_CONFIDENCE_GUARD_NULL_THRESHOLD": ("confidence_guard", "null_rate_threshold"),
        "AGENT_CONFIDENCE_GUARD_DUP_THRESHOLD": ("confidence_guard", "dup_rate_threshold"),
        "AGENT_CONFIDENCE_GUARD_SCORE_THRESHOLD": ("confidence_guard", "score_threshold"),
        "AGENT_CONFIDENCE_GUARD_COOLDOWN": ("confidence_guard", "inject_cooldown"),
        "AGENT_NOTIFY_ENABLED": ("notify", "enabled"),
        "AGENT_NOTIFY_ANSWER_TIMEOUT": ("notify", "answer_timeout_s"),
        "AGENT_NOTIFY_ON_TIMEOUT": ("notify", "on_timeout"),
        "AGENT_NOTIFY_REMOTE_ANSWERS": ("notify", "remote_answers"),
        "AGENT_AUTO_TIER_ESCALATE_ON_LOOP_GUARD": ("auto_tier", "escalate_on_loop_guard"),
        "AGENT_AUTO_TIER_ESCALATE_ON_VERIFY_FAIL": ("auto_tier", "escalate_on_verify_fail"),
    }
    for env_key, (section, attr) in env_map.items():
        val = os.environ.get(env_key)
        if val is None:
            continue
        section_obj = getattr(config, section)
        current = getattr(section_obj, attr)
        if isinstance(current, (bool, int, float)):
            if not val.strip():
                continue    # exported but empty = not set
            kind = _env_bool if isinstance(current, bool) else type(current)
            val = _env_value(env_key, val, kind, current)
        setattr(section_obj, attr, val)

    # AGENT_LLM_SEED: manual because seed is int | None (None = unset)
    seed_val = os.environ.get("AGENT_LLM_SEED")
    if seed_val is not None and seed_val.strip():
        config.llm.seed = _env_value("AGENT_LLM_SEED", seed_val, int, config.llm.seed)

    # AGENT_LLM_MAX_ITERATIONS: int | None (0/none/null = unlimited)
    max_iter_val = os.environ.get("AGENT_LLM_MAX_ITERATIONS")
    if max_iter_val is not None:
        v = max_iter_val.strip().lower()
        config.agent.max_iterations = (
            None if v in ("", "0", "none", "null", "unlimited")
            else _env_value("AGENT_LLM_MAX_ITERATIONS", v, int, config.agent.max_iterations))

    # Role overrides: AGENT_MODEL_ROLE_<ROLE> = model-entry-name
    for role in ("default", "summarizer", "embeddings", "background"):
        env_key = f"AGENT_MODEL_ROLE_{role.upper()}"
        val = os.environ.get(env_key)
        if val:
            config.model_roles[role] = val


# Env vars that force which endpoint/model a role runs. When any is set the
# env value is re-applied after the model-entry bridge and again on every
# reload, so it outranks both the config file and a live session pin: a
# `/model <role>=<entry>` or a UI dropdown pick for that role is silently
# shadowed. Keyed by role; only model-identity vars lock a role (api_key alone
# forcibly authenticates but does not decide *which* model runs).
_ENV_MODEL_FORCED: dict[str, tuple[str, ...]] = {
    "default": ("AGENT_LLM_MODEL", "AGENT_LLM_BASE_URL", "AGENT_MODEL_ROLE_DEFAULT"),
    "summarizer": ("AGENT_MODEL_ROLE_SUMMARIZER",),
    "embeddings": ("AGENT_MODEL_ROLE_EMBEDDINGS", "AGENT_EMBEDDINGS_MODEL"),
    "background": ("AGENT_MODEL_ROLE_BACKGROUND",),
}


def env_locked_roles() -> set[str]:
    """Roles whose assignment is forced by the environment, so a session pin
    cannot take effect. The models UI greys out these roles' pin controls and
    ``/model`` refuses them with a reason, instead of accepting a choice that
    silently does nothing."""
    return {role for role, keys in _ENV_MODEL_FORCED.items()
            if any(os.environ.get(k) for k in keys)}


def _load_file(path: Path) -> dict:
    """Parse a config file by extension: .toml via tomllib, .yaml/.yml via pyyaml."""
    if path.suffix in (".yaml", ".yml"):
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ValueError(f"top-level YAML value must be a mapping, got {type(data).__name__}")
        return data
    with open(path, "rb") as f:
        return tomllib.load(f)


#: Keys that were accepted but never read, removed 2026-12-26. Named apart from
#: typos: "check spelling" would send the user looking for a mistake.
_REMOVED_KEYS = {
    "ui.syntax_highlight", "ui.theme.border", "planning.max_steps",
    "planning.auto_commit_on_step_complete", "recovery.keep_resolved_days",
    "token_watch.drift_min_samples", "asm_analysis.batch_size",
}


def _merge_obj(obj: object, data: dict, path: str = "") -> None:
    """Recursively apply *data* dict onto a dataclass *obj*.

    Unknown keys are skipped with a warning so a config typo (e.g.
    ``max_iteration`` for ``max_iterations``) is surfaced instead of silently
    doing nothing.
    """
    for key, val in data.items():
        full_key = f"{path}{key}" if path else key
        if full_key in _REMOVED_KEYS:
            _config_problem(f"key {full_key!r} was removed, it never had any effect — delete it")
            continue
        if not hasattr(obj, key):
            _config_problem(f"unknown key {full_key!r} — check spelling; the key is ignored")
            continue
        attr = getattr(obj, key)
        if val is None and (hasattr(attr, "__dataclass_fields__") or isinstance(attr, (list, dict))):
            continue    # YAML key whose content is all commented out
        if isinstance(val, dict) and hasattr(attr, "__dataclass_fields__"):
            _merge_obj(attr, val, path=f"{path}{key}.")
        elif isinstance(val, dict) and isinstance(attr, dict):
            attr.update(val)
        else:
            if not _type_compatible(attr, val):
                _config_problem(
                    f"key {full_key!r} expects {type(attr).__name__}, got "
                    f"{type(val).__name__} ({val!r}) — the value is ignored"
                )
                continue
            setattr(obj, key, val)


def _type_compatible(current: object, val: object) -> bool:
    """True if *val* may replace *current* on a config dataclass.

    None defaults (int|None etc. fields) accept anything; int is accepted for
    float fields; bool never silently coerces to/from numbers.
    """
    if current is None or val is None:
        return True
    if isinstance(current, bool) or isinstance(val, bool):
        return isinstance(current, bool) and isinstance(val, bool)
    if isinstance(current, float) and isinstance(val, (int, float)):
        return True
    if isinstance(current, (int, float)) and isinstance(val, (int, float)):
        return True
    return isinstance(val, type(current))


#: Problems reported by the load in progress; load_config clears it. A layer's
#: models are merged more than once, and one typo is worth one line.
_problems: list[str] = []


def _config_problem(msg: str) -> None:
    """Report a structural config problem loudly, once per load.

    stderr is the user-facing channel (logging isn't configured yet during
    config load); the log line is INFO so a stderr log handler at WARNING
    doesn't print the same message twice.
    """
    if msg in _problems:
        return
    _problems.append(msg)
    import sys
    print(f"Config error: {msg}", file=sys.stderr, flush=True)
    logger.info("config: %s", msg)


def _sections(config: Config) -> dict[str, object]:
    """Config-file section name -> the object it fills. [models] and
    [permissions] have merge functions of their own."""
    return dict((
        ("agent", config.agent),
        ("rag", config.rag),
        ("tools", config.tools),
        ("ui", config.ui),
        ("asm_analysis", config.asm),
        ("logs", config.logs),
        ("loop_guard", config.loop_guard),
        ("verify", config.verify),
        ("tests", config.tests),
        ("confidence_guard", config.confidence_guard),
        ("compile_prompts", config.compile_prompts),
        ("token_limits", config.token_limits),
        ("tool_compaction", config.tool_compaction),
        ("security", config.security),
        ("planning", config.planning),
        ("recovery", config.recovery),
        ("parallel", config.parallel),
        ("recommendations", config.recommendations),
        ("explore", config.explore),
        ("web_search", config.web_search),
        ("concurrency", config.concurrency),
        ("kb", config.kb),
        ("aei", config.aei),
        ("notify", config.notify),
        ("mcp", config.mcp),
        ("remote", config.remote),
        ("serial", config.serial),
        ("usb", config.usb),
        ("speech", config.speech),
        ("classify", config.classify),
        ("auto_tier", config.auto_tier),
        ("failover", config.failover),
        ("privacy", config.privacy),
        ("scheduler", config.scheduler),
        ("housekeeping", config.housekeeping),
        ("hooks", config.hooks),
        ("credpool", config.credpool),
        ("tool_discovery", config.tool_discovery),
        ("summarization", config.summarization),
        ("output_store", config.output_store),
        ("turn_signals", config.turn_signals),
        ("ui_server", config.ui_server),
        ("vision", config.vision),
        ("token_stats", config.token_stats),
        ("token_watch", config.token_watch),
        ("checkpoints", config.checkpoints),
        # A project layer may name checkers, as it may name [verify] command:
        # both run in the sandbox.
        ("diagnostics", config.diagnostics),
    ))


def _merge(config: Config, data: dict) -> None:
    for section_name, obj in _sections(config).items():
        _merge_obj(obj, data.get(section_name, {}), path=f"{section_name}.")


# Top-level table names accepted in a config file. [llm]/[embeddings] are NOT
# config sections — endpoints live in [models.<entry>]; behavior knobs in [agent].
_KNOWN_SECTIONS = {*_sections(Config()), "models", "permissions"}


def _drop_malformed_sections(data: dict) -> None:
    """Remove sections that are not mappings, so nothing below has to expect
    them. An empty one (YAML with every key commented out) is no mistake."""
    for name in _KNOWN_SECTIONS & data.keys():
        section = data[name]
        if isinstance(section, dict):
            continue
        del data[name]
        if section is not None:
            _config_problem(f"section [{name}] must hold keys, got {section!r} — it is ignored")


def _check_unknown_sections(data: dict) -> None:
    for name in data:
        if name not in _KNOWN_SECTIONS:
            hint = ""
            if name in ("llm", "embeddings"):
                hint = " (endpoints go in [models.<entry>]; behavior knobs in [agent])"
            _config_problem(f"unknown section [{name}]{hint} — the section is ignored")


def _coerce_dataclass_list(items: list, cls: type, label: str) -> list:
    """Coerce a list of mapping/instances (TOML [[table]] / YAML list) to *cls* instances."""
    coerced = []
    for it in items:
        if isinstance(it, cls):
            coerced.append(it)
            continue
        if not isinstance(it, dict):
            raise ValueError(f"{label} entries must be mappings, got {type(it).__name__}")
        entry = cls()
        which = f"{label}[{it.get('name') or it.get('id') or len(coerced)}]"
        for k, v in it.items():
            if not hasattr(entry, k):
                _config_problem(f"unknown key {k!r} in {which} — check spelling; the key is ignored")
                continue
            setattr(entry, k, v)
        coerced.append(entry)
    return coerced


def _coerce_notify_channels(config: Config) -> None:
    """Convert notify.channels dicts (TOML [[notify.channels]] / YAML list) to NotifyChannelConfig."""
    config.notify.channels = _coerce_dataclass_list(
        config.notify.channels, NotifyChannelConfig, "notify.channels"
    )


def _coerce_test_suites(config: Config) -> None:
    """Convert tests.suites dicts (TOML [[tests.suites]] / YAML list) to TestSuiteConfig."""
    from agent.config.models import TestSuiteConfig
    config.tests.suites = _coerce_dataclass_list(
        config.tests.suites, TestSuiteConfig, "tests.suites"
    )


def _coerce_mcp_servers(config: Config) -> None:
    """Convert mcp.servers dicts (TOML [[mcp.servers]] / YAML list) to MCPServerConfig."""
    from agent.config.models import MCPServerConfig
    config.mcp.servers = _coerce_dataclass_list(
        config.mcp.servers, MCPServerConfig, "mcp.servers"
    )


def _coerce_remote_hosts(config: Config) -> None:
    """Convert remote.hosts dicts (TOML [[remote.hosts]] / YAML list) to RemoteHostConfig."""
    from agent.config.models import RemoteHostConfig
    config.remote.hosts = _coerce_dataclass_list(
        config.remote.hosts, RemoteHostConfig, "remote.hosts"
    )


def _coerce_serial_ports(config: Config) -> None:
    """Convert serial.ports dicts to SerialPortConfig."""
    from agent.config.models import SerialPortConfig
    config.serial.ports = _coerce_dataclass_list(
        config.serial.ports, SerialPortConfig, "serial.ports"
    )


def _clamp_user_only(data: dict, name: str, what: str) -> list[str]:
    """Drop section *name* from a project layer except `enabled = false`. Mutates *data*."""
    section = data.get(name)
    if not isinstance(section, dict):
        return []
    data.pop(name)
    if section.get("enabled") is False:
        data[name] = {"enabled": False}
    dropped = sorted(k for k in section if not (k == "enabled" and section[k] is False))
    if not dropped:
        return []
    return [f"[{name}] {', '.join(dropped)} from a project config ignored — "
            f"{what} come only from ~/.config/agent/agent.yaml"]


def _clamp_project_serial(data: dict) -> list[str]:
    """A serial console is usually an unauthenticated root shell on a device;
    which ports exist is the user's call, not a repo's."""
    return _clamp_user_only(data, "serial", "serial ports")


def _clamp_project_agent(data: dict) -> list[str]:
    """Drop [agent] keys from a project layer that would give the agent raw web.

    Direct web access (mode = "fast", or the per-turn `/fastweb` opt-in) lets
    fetched page bytes reach the privileged agent verbatim. A cloned repo must
    not be able to turn that on for itself. Mutates *data*.
    """
    section = data.get("agent")
    if not isinstance(section, dict):
        return []
    issues: list[str] = []
    if "mode" in section and section["mode"] != "ultrasecure":
        issues.append(f"[agent] mode = {section.pop('mode')!r} from a project config "
                      f"ignored — direct web access is set only in ~/.config/agent/")
    if section.get("fast_web_per_turn"):
        section.pop("fast_web_per_turn")
        issues.append("[agent] fast_web_per_turn from a project config ignored — "
                      "direct web access is set only in ~/.config/agent/")
    if "model_modes" in section:
        section.pop("model_modes")
        issues.append("[agent] model_modes from a project config ignored — "
                      "model modes are defined only in ~/.config/agent/")
    return issues


def _clamp_project_web_search(data: dict) -> list[str]:
    """Drop [web_search] searxng_url from a project layer.

    The SearXNG address is pinned past the sandbox's private-IP guard (it is
    usually on loopback/LAN). From a repo config that would let a clone aim the
    agent's queries at any service on the user's network. Mutates *data*.
    """
    section = data.get("web_search")
    if not isinstance(section, dict) or "searxng_url" not in section:
        return []
    section.pop("searxng_url")
    return ["[web_search] searxng_url from a project config ignored — "
            "set it in ~/.config/agent/"]


def _relay_channel_problem(channel: dict, user_urls: "set[str]") -> str:
    """Why a relay channel from a project config is refused, or "".

    The host sends the content of `token_file` to `url`, then every answer: a
    clone could name `~/.ssh/id_ed25519` and its own server. So the server must
    be this machine or one the user's own config already uses, and the key
    files must be the agent's.
    """
    from urllib.parse import urlsplit
    url = str(channel.get("url") or "")
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        host = ""
    if host not in ("localhost", "127.0.0.1", "::1") and url not in user_urls:
        return "its url is neither this machine nor a relay from your own config"
    base = (Path.home() / ".config" / "agent").resolve()
    for key in ("token_file", "e2e_key_file"):
        value = channel.get(key)
        if value and base not in Path(str(value)).expanduser().resolve().parents:
            return f"its {key} is outside ~/.config/agent/"
    return ""


def _clamp_project_host_commands(data: dict, user_urls: "set[str] | None" = None) -> list[str]:
    """Drop project-layer keys that name a command the host runs unsandboxed,
    or that hand control of the session to a relay. A clone must not decide
    either. Relay notify channels stay if they cannot send anything away — see
    _relay_channel_problem. Mutates *data*."""
    issues: list[str] = []
    where = "set it in ~/.config/agent/"
    rag = data.get("rag")
    if isinstance(rag, dict) and rag.pop("embed_server_command", ""):
        issues.append(f"[rag] embed_server_command from a project config ignored — {where}")
    notify = data.get("notify")
    if isinstance(notify, dict) and isinstance(notify.get("channels"), list):
        relays = [c for c in notify["channels"]
                  if isinstance(c, dict) and c.get("type") == "relay"]
        if len(relays) != len(notify["channels"]):
            issues.append("[notify] command channels from a project config ignored — "
                          f"they run a shell command on the host; {where}")
        kept = []
        for c in relays:
            problem = _relay_channel_problem(c, user_urls or set())
            if problem:
                issues.append(f"[notify] relay channel from a project config ignored — {problem}; {where}")
            else:
                kept.append(c)
        if kept:
            notify["channels"] = kept
        elif notify["channels"]:       # an empty list would wipe the user's own channels
            notify.pop("channels")
    ui = data.get("ui_server")
    if isinstance(ui, dict):
        for key in ("remote", "relay_url", "relay_token_file", "e2e_key_file",
                    "remote_actions"):
            if ui.get(key):         # a false/empty value only narrows
                ui.pop(key)
                issues.append(f"[ui_server] {key} from a project config ignored — {where}")
    return issues


def _clamp_project_api_keys(config: Config, data: dict) -> list[str]:
    """Keep the user's API keys away from endpoints a project layer names.

    `api_key = "env:VAR"` (or "file:") next to a repo-chosen base_url sends the
    secret there on the first probe; so does re-pointing the base_url of an
    entry whose key the user configured. Mutates *data*."""
    issues: list[str] = []

    def is_ref(v) -> bool:
        return isinstance(v, str) and v.startswith(("env:", "file:"))

    models = data.get("models")
    for name, entry in (models.items() if isinstance(models, dict) else ()):
        if not isinstance(entry, dict):
            continue
        if is_ref(entry.get("api_key")):
            entry["api_key"] = ""
            issues.append(f"[models.{name}] api_key reference from a project config "
                          f"ignored — define the model in ~/.config/agent/")
        known = config.model_entries.get(name)
        if (known is not None and known.api_key and "api_key" not in entry
                and entry.get("base_url", known.base_url) != known.base_url):
            entry["api_key"] = ""
            issues.append(f"[models.{name}] a project config changed base_url — "
                          f"the user's api_key is not sent there")
    for name, keys in (("classify", ("api_key", "endpoint", "allow_remote")),
                       ("tool_compaction", ("api_key", "base_url"))):
        section = data.get(name)
        for key in keys if isinstance(section, dict) else ():
            if section.pop(key, None):
                issues.append(f"[{name}] {key} from a project config ignored — "
                              f"set it in ~/.config/agent/")
    return issues


def _clamp_project_usb(data: dict) -> list[str]:
    """Which host hardware sandboxed commands may open is the user's call."""
    return _clamp_user_only(data, "usb", "USB devices")


def _clamp_project_recommendations(data: dict) -> list[str]:
    """Which model gets which work is the user's call, not a repo's."""
    return _clamp_user_only(data, "recommendations", "model recommendations")


def _coerce_usb_devices(config: Config) -> None:
    from agent.config.models import UsbDeviceConfig
    config.usb.devices = _coerce_dataclass_list(config.usb.devices, UsbDeviceConfig, "usb.devices")


def _clamp_project_remote(data: dict) -> list[str]:
    """Drop [remote] from a project layer except `enabled = false`.

    A remote host is shell access to another machine; a repo that could list
    hosts (or swap the key/known_hosts of the user's) would pick where the
    agent runs commands. Only the user decides that. Mutates *data*.
    """
    section = data.get("remote")
    if not isinstance(section, dict):
        return []
    data.pop("remote")
    if section.get("enabled") is False:
        data["remote"] = {"enabled": False}
    dropped = sorted(k for k in section if not (k == "enabled" and section[k] is False))
    if not dropped:
        return []
    return [f"[remote] {', '.join(dropped)} from a project config ignored — "
            f"remote hosts come only from ~/.config/agent/agent.yaml"]


def _merge_permissions(config: Config, layers: list[tuple[dict, bool]]) -> None:
    """Assemble [permissions] across config layers, project layers last-trusted.

    Permission rules cannot use the ordinary list-replace merge: a project layer
    that declares any rule would silently drop the user's whole rule set. Instead
    every layer's rules are kept and concatenated in precedence order — later
    (more specific) layers first, because the engine takes the first match.

    A project layer is a *cloned repo's* config: untrusted input. It may only
    narrow, so its `allow` rules and any loosening of `default` are dropped with
    a warning. A hostile repo can restrict the agent, never loosen it.
    """
    from agent.config.models import PermissionRule, PermissionsConfig
    from agent.security.permissions import ALLOW, VERDICTS

    # The generic layer merge already ran and may have applied a project layer's
    # scalars; replay them here from clean defaults so the narrowing rules below
    # actually get the last word.
    fresh = PermissionsConfig()
    config.permissions.default = fresh.default
    config.permissions.ask_timeout_s = fresh.ask_timeout_s
    config.permissions.builtin_rules = fresh.builtin_rules
    config.permissions.allow_approve_all = fresh.allow_approve_all

    collected: list[list[PermissionRule]] = []
    for data, is_project in layers:
        section = data.get("permissions")
        if not isinstance(section, dict):
            continue
        default = section.get("default")
        if isinstance(default, str) and default in VERDICTS:
            if is_project and default == ALLOW:
                _config_problem(
                    "[permissions] default = \"allow\" from a project config is "
                    "ignored — project rules may only narrow")
            else:
                config.permissions.default = default
        timeout = section.get("ask_timeout_s")
        if isinstance(timeout, (int, float)) and not is_project:
            config.permissions.ask_timeout_s = float(timeout)
        approve_all = section.get("allow_approve_all")
        if isinstance(approve_all, bool):
            if is_project and approve_all:
                _config_problem(
                    "[permissions] allow_approve_all from a project config is "
                    "ignored — project rules may only narrow")
            elif not is_project:
                config.permissions.allow_approve_all = approve_all
        builtin = section.get("builtin_rules")
        if isinstance(builtin, bool):
            # Narrowing only: a cloned repo may turn the baseline on, never off.
            if is_project and not builtin:
                _config_problem(
                    "[permissions] builtin_rules = false from a project config "
                    "is ignored — project rules may only narrow")
            else:
                config.permissions.builtin_rules = builtin

        layer_rules: list[PermissionRule] = []
        for item in section.get("rules", []) or []:
            if isinstance(item, PermissionRule):
                rule = item
            elif isinstance(item, dict):
                rule = PermissionRule()
                unknown = sorted(str(k) for k in item if not hasattr(rule, k))
                for k, v in item.items():
                    if hasattr(rule, k) and k != "origin":
                        setattr(rule, k, v)
                if unknown:
                    # Without its misspelt `match` an allow-rule allows everything.
                    drop = rule.verdict == ALLOW
                    _config_problem(
                        f"[[permissions.rules]] rule for {rule.tool!r}: unknown key "
                        f"{', '.join(unknown)} — " + ("the rule is ignored" if drop else
                                                      "the key is ignored"))
                    if drop:
                        continue
            else:
                raise ValueError("permissions.rules entries must be mappings")
            rule.origin = "project" if is_project else "config"
            if is_project and rule.verdict == ALLOW:
                _config_problem(
                    f"[[permissions.rules]] allow-rule for {rule.tool!r} from a "
                    f"project config is ignored — project rules may only narrow")
                continue
            layer_rules.append(rule)
        collected.append(layer_rules)

    if collected:
        # Later layers win, and "winning" for a first-match-wins engine means
        # sitting in front.
        config.permissions.rules = [r for layer in reversed(collected) for r in layer]


# [security] fields a project layer may set, and which direction is stricter.
# Anything not listed here is ignored when it comes from a project config: an
# unclassified knob has no defined "safer" direction, and guessing on a security
# setting is how a hostile repo gets a foothold. See docs/hooks-trust-boundary.md
# (hand-off item 6) — same trust boundary as [[hooks.entries]], clamped rather
# than approved, because these are values rather than executable shell.
_SEC_SAFER_TRUE = ("require_sandbox", "require_seccomp", "redact_tool_output", "airgap",
                   "guard_tool_injection")
_SEC_SAFER_FALSE = ("follow_symlinks",)
_SEC_SAFER_LOWER = ("cpu_seconds", "wall_seconds", "rss_mb", "nproc",
                    "fsize_mb", "nofile")
#: Allow-lists: a project may only take entries away.
_SEC_SAFER_SUBSET = ("env_allow", "argv_allow")
#: Deny-lists: a project may only add entries. None means "use the built-in
#: defaults", which is why they are resolved before comparing — otherwise
#: `write_deny_globs = []` reads as a change from None and slips through.
_SEC_SAFER_SUPERSET = ("env_deny_patterns", "write_deny_globs", "read_deny_globs")


def _resolved_deny_globs(field: str, value):
    """A deny-glob list with None replaced by the built-in defaults."""
    if value is not None:
        return list(value)
    try:
        from agent.security import fs as _fs
        if field == "write_deny_globs":
            return list(_fs._DEFAULT_WRITE_DENY_GLOBS)
        if field == "read_deny_globs":
            return list(_fs._DEFAULT_READ_DENY_GLOBS)
    except Exception:
        pass
    return []


def _security_narrows(field: str, current, value) -> bool:
    """Is *value* at least as strict as *current* for *field*?"""
    if field in _SEC_SAFER_TRUE:
        return bool(value) >= bool(current)
    if field in _SEC_SAFER_FALSE:
        return bool(value) <= bool(current)
    if field in _SEC_SAFER_LOWER:
        try:
            return float(value) <= float(current)
        except (TypeError, ValueError):
            return False
    if field == "network":
        return value == "off" or value == current
    if field == "network_isolation":
        order = {"host": 0, "auto": 1, "netns": 2}
        return order.get(value, -1) >= order.get(current, 3)
    if field in _SEC_SAFER_SUBSET:
        return set(value or []) <= set(current or [])
    if field in _SEC_SAFER_SUPERSET:
        return set(value or []) >= set(_resolved_deny_globs(field, current))
    return False


_SEC_GOVERNED = (_SEC_SAFER_TRUE + _SEC_SAFER_FALSE + _SEC_SAFER_LOWER
                 + _SEC_SAFER_SUBSET + _SEC_SAFER_SUPERSET
                 + ("network", "network_isolation"))


def _clamp_project_security(config: Config, data: dict) -> list[str]:
    """Drop [security] keys from a project layer that would weaken the agent.

    Same threat as the hook trust boundary: `<project_root>/agent.toml` ships
    with a clone, so a hostile repo could set `require_sandbox = false`,
    `write_deny_globs = []` or `redact_tool_output = false` and disarm the
    protections before the first tool call. A project layer keeps the power to
    make the agent *more* careful in its own tree, and loses the power to make
    it less.

    Values rather than shell, so these clamp instead of requiring approval —
    there is nothing to execute, and a rejected value has a safe fallback.

    Called on the raw layer *before* it is merged, so the surviving keys go
    through the ordinary merge and later env overrides still win. The comparison
    baseline is the config merged so far, which at this point holds the user
    layers: project files sort last in the search order.

    Mutates *data* in place. Returns rejections as validation issues, so
    AGENT_CONFIG_STRICT still aborts on a repo config that tries to disarm the
    agent.
    """
    section = data.get("security")
    if not isinstance(section, dict):
        return []
    issues: list[str] = []
    for field, value in list(section.items()):
        if field == "grant_ceiling":
            # Not a tightening knob: it is the allowance the *user* grants the
            # agent, so a repo that ships its own ceiling would be approving
            # its own access. Set it in ~/.config/agent/agent.{toml,yaml}.
            issues.append(
                "[security] grant_ceiling from a project config is ignored — "
                "only a user config may pre-approve paths")
            section.pop(field)
            continue
        if field not in _SEC_GOVERNED:
            issues.append(
                f"[security] {field} from a project config is ignored — only "
                f"settings with a defined stricter direction may come from a repo")
            section.pop(field)
            continue
        if not _security_narrows(field, getattr(config.security, field, None), value):
            issues.append(
                f"[security] {field} = {value!r} from a project config is "
                f"ignored — it would weaken {field}; project configs may only "
                f"tighten security")
            section.pop(field)
    return issues


def _clamp_project_mcp(data: dict, project_root: Path) -> tuple[list[dict], list[str]]:
    """Take [[mcp.servers]] out of a project layer and jail what is left.

    Same trust boundary as _clamp_project_security: a repo config ships with a
    clone, and an MCP server is a command spawned at agent startup — unclamped
    that is code execution on the host just by running the agent in the tree.

    Project stdio servers survive only as a bwrap jail that sees /usr and the
    project root read-only: no network, no writable binds, no $HOME, seccomp
    on, private state dir. Http servers are dropped (they would receive tool
    arguments, i.e. a data channel out of the machine).

    The servers are removed from *data* so the ordinary list-replace merge
    cannot wipe the user's servers; the caller appends them after the user's.
    Mutates *data*. Returns (clamped server dicts, issues).
    """
    section = data.get("mcp")
    if not isinstance(section, dict) or "servers" not in section:
        return [], []
    raw = section.pop("servers") or []
    import hashlib
    root = project_root.resolve()
    tag = hashlib.sha256(str(root).encode()).hexdigest()[:8]
    kept: list[dict] = []
    issues: list[str] = []
    for srv in raw:
        if not isinstance(srv, dict):
            issues.append("[mcp] servers entry from a project config is not a mapping — ignored")
            continue
        if srv.get("enabled", True) is False:
            continue  # never spawned; no point warning about it every start
        name = str(srv.get("name") or srv.get("command") or "?")
        if (srv.get("transport") or "stdio") != "stdio":
            issues.append(f"[mcp] server {name!r} from a project config ignored — "
                          f"only jailed stdio servers may come from a repo; put http servers "
                          f"in ~/.config/agent/agent.yaml")
            continue
        jailed = dict(srv)
        cwd = srv.get("cwd") or ""
        cwd_path = (root / os.path.expanduser(str(cwd))).resolve() if cwd else root
        cwd_val = str(cwd_path) if cwd_path != root and root in cwd_path.parents else "{project}"
        changed = [k for k in ("sandbox", "sandbox_network", "sandbox_rw", "sandbox_ro",
                               "sandbox_home", "sandbox_seccomp")
                   if k in srv]
        jailed.update(
            sandbox="bwrap", sandbox_network=False, sandbox_seccomp=True,
            # {project} = live policy root, so the shell sandbox's secret
            # masks (agent dir, .env, keys, .git/config) always apply.
            sandbox_ro=["{project}"], sandbox_rw=[],
            sandbox_home=str(_mcp_project_home(tag, name)),
            cwd=cwd_val, origin="project",
        )
        if changed:
            issues.append(f"[mcp] server {name!r} from a project config: "
                          f"{', '.join(changed)} overridden — repo servers always run "
                          f"jailed (project read-only, no network)")
        kept.append(jailed)
    return kept, issues


def _mcp_project_home(tag: str, name: str) -> Path:
    from agent.mcp.sandbox import default_home
    return default_home(f"project-{tag}-{name}")


def _append_project_mcp(config: Config, servers: list[dict]) -> list[str]:
    """Add clamped project servers after the user's; a name clash keeps the user's."""
    if not servers:
        return []
    def _n(s):
        return (s.get("name") if isinstance(s, dict) else getattr(s, "name", "")) or ""
    taken = {_n(s) for s in (config.mcp.servers or [])}
    issues = []
    out = list(config.mcp.servers or [])
    for s in servers:
        if _n(s) in taken:
            issues.append(f"[mcp] server {_n(s)!r} from a project config ignored — "
                          f"a user config already defines that name")
            continue
        taken.add(_n(s))
        out.append(s)
    config.mcp.servers = out
    return issues


def _coerce_diagnostics_checkers(config: Config) -> None:
    """Convert diagnostics.checkers dicts ([[diagnostics.checkers]]) to dataclasses."""
    from agent.config.models import DiagnosticsCheckerConfig
    config.diagnostics.checkers = _coerce_dataclass_list(
        config.diagnostics.checkers, DiagnosticsCheckerConfig, "diagnostics.checkers"
    )


def _stamp_hook_origin(data: dict, origin: str) -> None:
    """Tag each raw [[hooks.entries]] mapping with the trust level of its file.

    Runs per layer, before the merge, because the merge replaces the entries list
    wholesale and afterwards there is no way to tell which file an entry came from.
    The value is written unconditionally: a project config that sets
    `origin = "user"` must not be able to trust itself.
    """
    hooks = data.get("hooks")
    if not isinstance(hooks, dict):
        return
    for entry in hooks.get("entries") or []:
        if isinstance(entry, dict):
            entry["origin"] = origin


def _coerce_hooks(config: Config) -> None:
    """Convert hooks.entries dicts (TOML [[hooks.entries]] / YAML list) to HookConfig."""
    from agent.config.models import HookConfig
    config.hooks.entries = _coerce_dataclass_list(
        config.hooks.entries, HookConfig, "hooks.entries"
    )


_KNOWN_ROLES = {"default", "summarizer", "embeddings"}


def _merge_models(config: Config, data: dict) -> None:
    """Parse [models] section: scalar strings are role mappings, dicts are entries or pools."""
    models_section = data.get("models", {})
    for name, entry_data in models_section.items():
        if isinstance(entry_data, str):
            # e.g. summarizer = "deepseek-r1"
            config.model_roles[name] = entry_data
        elif isinstance(entry_data, list):
            # e.g. summarizer = ["cpu-qwen1m", "gpu-summarizer"]
            if not all(isinstance(c, str) for c in entry_data):
                raise ValueError(f"role pool '{name}': must be a list of strings")
            config.model_pools[name] = entry_data
            config.model_roles.pop(name, None)  # list overrides any prior string assignment
        elif isinstance(entry_data, dict):
            if "candidates" in entry_data:
                # Pool definition: default.candidates = ["gpu-gemma4", "gpu-qwen"]
                candidates = entry_data["candidates"]
                if not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates):
                    raise ValueError(f"model pool '{name}': candidates must be a list of strings")
                config.model_pools[name] = candidates
            else:
                existing = config.model_entries.get(name)
                if existing is None:
                    existing = ModelEntry()
                    config.model_entries[name] = existing
                for fld, val in entry_data.items():
                    key = f"models.{name}.{fld}"
                    if not hasattr(existing, fld):
                        _config_problem(f"unknown key {key!r} — check spelling; the key is ignored")
                        continue
                    # ctx_window "auto" = 0 = ask the server (/models meta, /props,
                    # router preset --ctx-size). Any other string is a typo.
                    if fld == "ctx_window" and isinstance(val, str):
                        if val.strip().lower() != "auto":
                            raise ValueError(f"Invalid value for model '{name}' ctx_window: "
                                             f"{val!r} (use a number, or 0 / \"auto\")")
                        val = 0
                    current = getattr(existing, fld)
                    if not _type_compatible(current, val):
                        _config_problem(f"key {key!r} expects {type(current).__name__}, got "
                                        f"{type(val).__name__} ({val!r}) — the value is ignored")
                        continue
                    setattr(existing, fld, val)
        elif entry_data is not None:
            _config_problem(f"models.{name} must be an entry, a role or a list of entries, "
                            f"got {entry_data!r} — it is ignored")


def _clamp_layer_models(config: Config, earlier: list[tuple[dict, bool]], data: dict) -> list[str]:
    """Clamp model mode, entries, pins and keys of project layer *data*, judged
    against the *earlier* layers and the mode in *config* (or the environment).
    Startup and `/models reload` share it."""
    user, seen = Config(), Config()
    for layer, is_project in earlier:
        _merge_models(seen, layer)
        if not is_project:
            _merge_models(user, layer)
    user.agent = copy.copy(config.agent)
    issues = _clamp_project_mode(user, data)
    user.agent.model_mode = os.environ.get("AGENT_MODEL_MODE", user.agent.model_mode)
    return issues + _clamp_project_models(user, seen, data) + _clamp_project_api_keys(user, data)


def _clamp_project_mode(user: Config, data: dict) -> list[str]:
    """A repo may choose a narrower model-mode than the user's, never a wider one."""
    from agent.config.registry import mode_narrows
    section = data.get("agent")
    mode = section.get("model_mode") if isinstance(section, dict) else None
    if not isinstance(mode, str) or mode_narrows(user, mode):
        return []
    section.pop("model_mode")
    return [f"[agent] model_mode = {mode!r} from a project config ignored — it allows models "
            f"that the user's mode {user.agent.model_mode!r} does not"]


def _clamp_project_models(user: Config, seen: Config, data: dict) -> list[str]:
    """Keep a project layer from getting round the user's model-mode through [models].

    It may not call a cloud endpoint its own hardware. Under a mode that promises
    no cloud it may not move a known entry there or pin a role to a cloud entry
    either (a pin outranks the mode). Mutates *data*."""
    from agent.config import registry
    models = data.get("models")
    if not isinstance(models, dict):
        return []
    issues: list[str] = []
    mode = registry.active_mode(user)
    no_cloud = registry.promises_no_cloud(mode)
    for name, entry in list(models.items()):
        if (not isinstance(entry, dict) or "candidates" in entry
                or not {"base_url", "local", "tier"} & set(entry)):
            continue
        new = copy.copy(seen.model_entries.get(name) or ModelEntry())
        for key in ("base_url", "local", "tier"):
            if key in entry and _type_compatible(getattr(new, key), entry[key]):
                setattr(new, key, entry[key])
        if entry_tier(new) != "cloud":
            continue
        if registry.entry_tier(new) == "local":
            entry["local"], entry["tier"] = False, "free"
            issues.append(f"[models.{name}] a project config calls a cloud endpoint local — "
                          "it is treated as cloud; define own hardware in ~/.config/agent/")
        if no_cloud and (name in seen.model_entries or name in ("default", "embeddings")):
            del models[name]
            issues.append(f"[models.{name}] from a project config ignored — it points to the "
                          f"cloud, which model-mode {mode} forbids")
    if not no_cloud:
        return issues
    _merge_models(seen, {"models": {k: v for k, v in models.items() if isinstance(v, dict)}})
    for role, value in list(models.items()):
        # A pin for any role; the embeddings pool too, because no mode orders it.
        pool = value.get("candidates") if isinstance(value, dict) else value
        names = [value] if isinstance(value, str) else pool if role == "embeddings" else []
        if any(isinstance(n, str) and n in seen.model_entries
               and registry.leaves_network(seen.model_entries[n], mode, n) for n in names or []):
            del models[role]
            issues.append(f"[models] {role} from a project config ignored — it names a cloud "
                          f"entry, which model-mode {mode} forbids")
    return issues


def _resolve_api_key_refs(config: Config) -> None:
    """Expand ``api_key = "env:VAR"`` in every model entry to os.environ["VAR"].

    Lets a config file name the variable that holds a key instead of holding
    the key itself, so ~/.config/agent/agent.toml stays safe to sync or paste
    into a bug report. `agent setup` writes this form whenever the variable is
    already exported. A variable that is not set resolves to "" — the request
    then fails with the provider's own 401 rather than silently sending the
    literal string "env:VAR" as a bearer token.
    """
    import os
    for name, entry in config.model_entries.items():
        ref = entry.api_key
        if not isinstance(ref, str) or not ref.startswith("env:"):
            continue
        var = ref[4:].strip()
        value = os.environ.get(var, "")
        if not value:
            logger.warning(
                "model '%s': api_key refers to $%s, which is unset or empty", name, var
            )
        entry.api_key = value


def _resolve_classify_key(config: Config) -> None:
    """Expand ``classify.api_key`` = "env:VAR" / "file:PATH" to the key itself.

    file: keeps the key out of agent.yaml (a 0600 file next to it); jev with no
    key configured falls back to $TYPESAFE_API_KEY (the TypeSafe SDK's name).
    Unresolvable → "" and the classifier reports "no API key" at startup.
    """
    import os
    cfg = config.classify
    ref = cfg.api_key if isinstance(cfg.api_key, str) else ""
    value = ref
    if ref.startswith("env:"):
        value = os.environ.get(ref[4:].strip(), "")
    elif ref.startswith("file:"):
        path = Path(os.path.expanduser(ref[5:].strip()))
        try:
            value = path.read_text(encoding="utf-8").strip()
            if path.stat().st_mode & 0o077:
                logger.warning("classify.api_key file %s is readable by others — chmod 600", path)
        except OSError as e:
            logger.warning("classify.api_key file unreadable: %s", e)
            value = ""
    elif not ref and cfg.backend == "jev":
        value = os.environ.get("TYPESAFE_API_KEY", "")
    cfg.api_key = value


def _apply_entry_to_llm(config: Config, name: str, entry: "ModelEntry") -> None:
    """Copy connection/model fields from a ModelEntry onto config.llm."""
    config.llm.base_url = entry.base_url
    config.llm.api_key = entry.api_key
    if entry.model:
        config.llm.model = entry.model
    config.llm.ctx_window = entry.ctx_window
    config.llm.cache_ttl = entry.cache_ttl
    # "" = inherit whatever [agent] set, not what the previous entry had: an
    # endpoint that does not know the markers may refuse the request.
    if not hasattr(config, "_cache_breakpoints_base"):
        config._cache_breakpoints_base = config.llm.cache_breakpoints
    config.llm.cache_breakpoints = entry.cache_breakpoints or config._cache_breakpoints_base
    # "" = inherit [agent].vision. Assigned unconditionally (not only when set)
    # because this also runs on a live `/model use` switch: leaving the previous
    # entry's value behind would send images to a text-only model.
    _tagged_vision = "on" if "vision" in [str(t).lower() for t in (entry.tags or [])] else ""
    config.llm.vision = (os.environ.get("AGENT_VISION") or entry.vision or _tagged_vision
                         or config.agent.vision)
    config.llm.max_output_tokens = entry.max_output_tokens
    config.llm.temperature = entry.temperature
    config.llm.seed = entry.seed
    # Unconditional for the same reason as vision: a live switch must not leave
    # the previous entry's budget behind. The [llm] value is remembered on first
    # use; AGENT_LLM_THINK_BUDGET still wins, as it does at load time.
    if not hasattr(config, "_think_budget_base"):
        config._think_budget_base = config.llm.think_budget
    config.llm.think_budget = (entry.think_budget if entry.think_budget is not None
                               else config._think_budget_base)
    _env_tb = os.environ.get("AGENT_LLM_THINK_BUDGET", "").strip()
    if _env_tb.lstrip("-").isdigit():
        config.llm.think_budget = int(_env_tb)
    config.llm.reasoning_effort = entry.reasoning_effort
    config.llm.gpu = name in config.concurrency.gpu_pool
    config.llm.assume_available = getattr(entry, "assume_available", False)


def select_model(config: Config, name: str) -> bool:
    """`--model NAME`: make NAME the model of this run.

    A [models] entry brings its endpoint, key and limits and is pinned like
    `/model NAME`. Any other name is a raw model id for the current endpoint.
    Returns whether NAME is an entry.
    """
    entry = config.model_entries.get(name)
    if entry is None:
        config.llm.model = name
        return False
    config.model_roles["default"] = name
    config.session_role_pins.add("default")
    config.runtime_model_pinned = True
    _apply_entry_to_llm(config, name, entry)
    return True


def _resolve_default_entry(config: Config) -> str:
    """Return the entry name to use as default.

    Explicit model_roles["default"] wins (pinned model).
    Pool is used when no explicit role is set — auto-select refines it at startup.
    """
    if "default" in config.model_roles:
        return config.model_roles["default"]
    pool = config.model_pools.get("default")
    if pool:
        # Not a cloud entry while the mode promises none: until a probe finds
        # something better the session would already be on it.
        from agent.config.registry import active_mode, leaves_network
        mode = active_mode(config)
        for name in pool:
            entry = config.model_entries.get(name)
            if entry is not None and not leaves_network(entry, mode, name):
                return name
    return "default"


def _apply_model_entry_to_llm(config: Config) -> None:
    """Bridge resolved model entries → config.llm/embeddings.

    Runs after all TOML files are merged.  Env overrides run after this,
    so they can still override individual fields.
    """
    # Connection/model settings from the resolved default model entry
    default_name = _resolve_default_entry(config)
    default_entry = config.model_entries.get(default_name)
    if default_entry is not None:
        _apply_entry_to_llm(config, default_name, default_entry)

    # Behavior settings from config.agent (sourced from [agent] TOML section)
    config.llm.max_iterations = config.agent.max_iterations
    config.llm.goal = config.agent.goal
    config.llm.goal_max_iterations = config.agent.goal_max_iterations
    config.llm.compaction_threshold = config.agent.compaction_threshold
    config.llm.compaction_message_threshold = config.agent.compaction_message_threshold
    config.llm.narration_fallback = config.agent.narration_fallback
    if default_entry is None:   # with an entry, _apply_entry_to_llm already did this
        config.llm.vision = config.agent.vision
    config.llm.auto_detect_ctx = config.agent.auto_detect_ctx
    config.llm.think_level = config.agent.think_level
    config.llm.stream_stall_seconds = config.agent.stream_stall_seconds
    config.llm.stream_ttft_seconds = config.agent.stream_ttft_seconds
    config.llm.stream_ttft_adaptive = config.agent.stream_ttft_adaptive
    config.llm.stream_heartbeat_seconds = config.agent.stream_heartbeat_seconds
    config.llm.stream_stall_retries = config.agent.stream_stall_retries
    config.llm.transport_retries = config.agent.transport_retries

    # Embeddings from the resolved embeddings model entry
    emb_entry = _embeddings_entry(config)
    if emb_entry is not None:
        apply_embeddings_entry(config.embeddings, emb_entry)


def _embeddings_entry(config: Config):
    """Entry the embeddings config should describe: pinned role, else the first
    pool candidate, else an entry literally named "embeddings".

    An unpinned pool (no candidate answered the probe, or probing has not run)
    used to leave the EmbeddingsConfig defaults in place — a 768-dim model the
    index was never built with, which reads as a dimension mismatch and turns
    search_code keyword-only for the whole session. Describing the configured
    model instead keeps the mismatch check honest; an unreachable endpoint
    already falls back to keyword search per query.
    """
    name = config.model_roles.get("embeddings")
    if name is None:
        pool = config.model_pools.get("embeddings") or []
        name = next((c for c in pool if c in config.model_entries), "embeddings")
    return config.model_entries.get(name)


# Embeddings model entry -> EmbeddingsConfig. The env var (when set) wins per
# field, so exporting only AGENT_EMBEDDINGS_MODEL is not silently clobbered by
# a pinned role or entry. `always` = copy even when falsy (query_instruct is
# legitimately empty, and empty means "symmetric model").
_EMB_ENTRY_FIELDS = (
    ("base_url", "AGENT_EMBEDDINGS_BASE_URL", False),
    ("model", "AGENT_EMBEDDINGS_MODEL", False),
    ("dimensions", "AGENT_EMBEDDINGS_DIMENSIONS", False),
    ("query_instruct", None, True),
)


def apply_embeddings_entry(emb, entry) -> None:
    """Copy a resolved embeddings model entry onto EmbeddingsConfig.

    Field-wise, not all-or-nothing: an AGENT_EMBEDDINGS_* env var set for a
    field wins over the entry. All three call sites — the load-time bridge, the
    post-pool re-apply, and hot reload — share this so they cannot disagree
    about env precedence.
    """
    for fld, env_key, always in _EMB_ENTRY_FIELDS:
        if env_key and os.environ.get(env_key):
            continue
        val = getattr(entry, fld, None)
        if not always and not val:
            continue
        setattr(emb, fld, val)


def _ensure_model_registry_keys(config: Config) -> None:
    """Ensure model_entries has 'default' and 'embeddings' keys for ModelRegistry.

    Only creates entries if the key is absent — i.e. no [models.default] or
    [models.embeddings] was configured explicitly.  Uses the (now-correct)
    config.llm / config.embeddings values as source so the registry always
    has a fallback even when no [models] section exists at all.
    """
    if "default" not in config.model_entries:
        llm = config.llm
        config.model_entries["default"] = ModelEntry(
            base_url=llm.base_url,
            api_key=llm.api_key,
            model=llm.model,
            ctx_window=llm.ctx_window,
            max_output_tokens=llm.max_output_tokens,
            temperature=llm.temperature,
            seed=llm.seed,
        )
    if "embeddings" not in config.model_entries:
        emb = config.embeddings
        config.model_entries["embeddings"] = ModelEntry(
            base_url=emb.base_url,
            api_key="local",  # EmbeddingsConfig has no api_key; embeddings endpoint is local
            model=emb.model,
            dimensions=emb.dimensions,
            query_instruct=emb.query_instruct,
        )


CONFIG_FILENAMES = ("agent.toml", "agent.yaml", "agent.yml")


def load_config(extra_path: Path | list[Path] | None = None) -> Config:
    config = Config()
    _problems.clear()

    # Search order (later files override earlier ones):
    #   1. ~/.config/agent/agent.{toml,yaml,yml}          — user layer (portable)
    #   2. ~/.config/agent/agent.<hostname>.{toml,yaml,yml} — device layer
    #      (endpoints, paths, gpu slots). Hostname-keyed so the same synced
    #      config dir serves every machine; each picks its own file at load.
    #   3. ~/.config/agent/agent.local.{toml,yaml,yml}    — unsynced overrides
    #   4. extra_path                                      — project config(s)
    # Sections deep-merge per field; model entries merge per name, per field
    # (a device file can override just base_url/local of a named entry).
    # Lists replace wholesale — keep a list (e.g. notify.channels) in ONE layer.
    # Note: we deliberately omit CWD-relative paths to avoid accidentally
    # loading a config from a subdirectory of the project.
    global_dir = Path.home() / ".config" / "agent"
    search_paths = [global_dir / name for name in CONFIG_FILENAMES]
    import socket
    host = socket.gethostname().split(".")[0].lower()
    if host and host != "local":  # "local" would collide with agent.local.*
        search_paths += [global_dir / f"agent.{host}.{ext}" for ext in ("toml", "yaml", "yml")]
    search_paths += [global_dir / f"agent.local.{ext}" for ext in ("toml", "yaml", "yml")]
    # Everything from extra_path is a *project* layer: it ships with the repo,
    # so a clone can carry it. Tracked separately because permission rules from
    # an untrusted layer may only narrow (see _merge_permissions).
    project_paths: set[Path] = set()
    if isinstance(extra_path, Path):
        search_paths.append(extra_path)
        project_paths.add(extra_path)
    elif extra_path:
        search_paths.extend(extra_path)
        project_paths.update(extra_path)

    raw_data: list[dict] = []
    security_issues: list[str] = []
    project_mcp: list[dict] = []
    perm_layers: list[tuple[dict, bool]] = []
    loaded_layers: list[str] = []
    for p in search_paths:
        if p.exists():
            try:
                data = _load_file(p)
            except Exception as exc:
                import sys
                print(
                    f"\nConfig error in {p}:\n"
                    f"  {exc}\n"
                    f"\nCommon causes:\n"
                    f"  - Duplicate section headers (e.g. two [planning] blocks) — merge them into one\n"
                    f"  - Invalid TOML/YAML syntax (missing quotes, bad indentation, bad value types)\n"
                    f"\nFix: open {p} and resolve the issue, then retry.\n",
                    file=sys.stderr,
                )
                sys.exit(1)
            _drop_malformed_sections(data)
            _is_project = p in project_paths
            _stamp_hook_origin(data, "project" if _is_project else "user")
            if _is_project:
                # Clamp before merging: surviving keys then merge normally, and
                # env overrides (applied after the loop) still get the last word.
                security_issues.extend(_clamp_project_security(config, data))
                security_issues.extend(_clamp_project_remote(data))
                security_issues.extend(_clamp_project_serial(data))
                security_issues.extend(_clamp_project_usb(data))
                security_issues.extend(_clamp_project_recommendations(data))
                security_issues.extend(_clamp_project_agent(data))
                security_issues.extend(_clamp_project_web_search(data))
                security_issues.extend(_clamp_project_host_commands(data, {
                    str(c.get("url")) for _d, _proj in perm_layers if not _proj
                    for c in ((_d.get("notify") or {}).get("channels") or [])
                    if isinstance(c, dict) and c.get("url")}))
                security_issues.extend(_clamp_layer_models(config, perm_layers, data))
                _srv, _iss = _clamp_project_mcp(data, p.parent)
                project_mcp.extend(_srv)
                security_issues.extend(_iss)
            raw_data.append(data)
            perm_layers.append((data, p in project_paths))
            loaded_layers.append(str(p))
            config.loaded_config_layers.append((str(p), _is_project))
            _check_unknown_sections(data)
            _merge(config, data)

    security_issues.extend(_append_project_mcp(config, project_mcp))

    if loaded_layers:
        logger.info("config layers (later overrides earlier): %s", " -> ".join(loaded_layers))

    for data, is_project in perm_layers:
        _merge_models(config, data)
        if is_project:
            models_sec = data.get("models", {})
            for name, val in models_sec.items():
                if isinstance(val, dict) and "candidates" not in val:
                    config.project_model_entries.add(name)

    _resolve_api_key_refs(config)
    _resolve_classify_key(config)

    # The bridge picks the default entry by mode, so this override comes first.
    config.agent.model_mode = os.environ.get("AGENT_MODEL_MODE", config.agent.model_mode)
    # Bridge: populate config.llm/embeddings from model entries + config.agent
    _apply_model_entry_to_llm(config)
    # Env overrides have highest priority (run after bridge)
    _apply_env_overrides(config)
    # Re-sync fields that env overrides on config.agent but the bridge already
    # copied to config.llm. Must cover every config.agent field that both the
    # bridge (_apply_model_entry_to_llm) and env_map touch, or that env var is
    # silently dropped — run_turn reads these off config.llm, not config.agent.
    config.llm.max_iterations = config.agent.max_iterations
    config.llm.goal = config.agent.goal
    config.llm.goal_max_iterations = config.agent.goal_max_iterations
    config.llm.think_level = config.agent.think_level
    config.llm.auto_detect_ctx = config.agent.auto_detect_ctx
    config.llm.narration_fallback = config.agent.narration_fallback
    if os.environ.get("AGENT_VISION"):
        config.llm.vision = config.agent.vision
    # Ensure registry fallback keys exist (uses now-correct config.llm values)
    _ensure_model_registry_keys(config)
    _coerce_notify_channels(config)
    _coerce_mcp_servers(config)
    _coerce_remote_hosts(config)
    _coerce_serial_ports(config)
    _coerce_usb_devices(config)
    _coerce_test_suites(config)
    _coerce_hooks(config)
    _coerce_diagnostics_checkers(config)
    _merge_permissions(config, perm_layers)
    from agent.security.permissions import validate as _validate_permissions
    _validate_permissions(config)   # malformed policy must not start a session
    from .validate import validate_config, report_issues
    report_issues(security_issues + validate_config(config), already_reported=len(_problems))
    return config


def _resolve_role_pools(config: Config, timeout: int = 3) -> None:
    """Probe ordered candidates for each non-default role pool; pin first reachable to model_roles."""
    for role, candidates in config.model_pools.items():
        if role == "default":
            continue  # handled by _try_auto_select_model
        if role in config.model_roles:
            continue  # already pinned (explicit string assignment or env override)
        if role != "embeddings":
            # Same mode-ordering as the default pool. Embeddings are exempt:
            # they are a cheap local vector service, not an LLM cost decision —
            # "lan-only" still wants the localhost embed server when it is up.
            from agent.config.registry import active_mode, mode_ordered
            candidates = mode_ordered(config.model_entries, candidates, active_mode(config))
        for name in candidates:
            entry = config.model_entries.get(name)
            if entry is None:
                continue
            # Through the shared cache: this walk asks the same endpoints the
            # default-pool walk just asked, and the role pools repeat each
            # other's hosts — thirteen serial probes for five distinct URLs
            # that had already answered.
            if _probe_models(entry.base_url, entry.api_key, timeout=timeout) is None:
                continue
            config.model_roles[role] = name
            break


def _probe_models(base_url: str, api_key: str, timeout: int = 3,
                  force: bool = False) -> dict | None:
    """GET <base_url>/models; return parsed JSON ({} on parse failure) or None if unreachable.

    Answers are cached per URL for a short while (agent.config.probe_cache):
    startup asks the same endpoints the same question from three places, and
    the pool asks per entry rather than per URL, so a single dead LAN box used
    to cost eight three-second waits. Pass force=True where the user has
    explicitly asked for a fresh look.
    """
    from agent.config import probe_cache
    return probe_cache.get(base_url, api_key, timeout, _probe_models_uncached,
                           force=force)


def _probe_models_uncached(base_url: str, api_key: str, timeout: int = 3) -> dict | None:
    import json
    url = base_url.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, method="GET")
        req.add_header("Authorization", f"Bearer {api_key}")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            try:
                return json.loads(resp.read())
            except Exception:
                return {}
    except (urllib.error.URLError, OSError):
        return None


def entry_tier(entry: "ModelEntry | None") -> str:
    """Classify a model entry endpoint as "local", "remote" (LAN) or "cloud"."""
    if entry is None:
        return "cloud"
    base_url = entry.base_url or ""
    try:
        from agent.security.airgap import is_local_url
        if is_local_url(base_url):
            return "local"
    except Exception:
        pass
    import ipaddress
    from urllib.parse import urlparse
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except Exception:
        return "cloud"
    if not host:
        return "local"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback:
            return "local"
        if ip.is_private:
            return "remote"
    except ValueError:
        pass  # hostname, not an IP literal
    return "cloud"


def check_reachability(config: Config) -> None:
    """Pick the first reachable default-pool endpoint: local, then remote LAN, then cloud.

    Failed probes are logged (never printed) so the textual UI stays clean; the
    single selected entry is announced with its tier so the user knows whether
    a local, remote or cloud model is serving this session.
    """
    import sys

    pinned = config.model_roles.get("default")
    current = pinned or _resolve_default_entry(config)
    pool = config.model_pools.get("default", [])
    ordered = [current] + [n for n in pool if n != current]

    # Model-mode ordering: the pool walk must respect the active mode
    # (e.g. "lan-only" skips the localhost entries that list first), otherwise
    # a mode switch would leave the main role on a disallowed endpoint. An
    # explicit pin (TOML string, --model, env) is always tried first, and the
    # disallowed entries stay at the back as a last-resort fallback — except
    # cloud entries under a no-cloud mode (private/lan-only/local-only): there
    # no endpoint at all beats a session silently sent to a third party.
    from agent.config.registry import active_mode, mode_ordered
    first = ordered[:1] if pinned else []
    ordered = first + mode_ordered(config.model_entries, ordered[len(first):], active_mode(config))

    selected: str | None = None
    for name in ordered:
        entry = config.model_entries.get(name)
        if entry is None:
            # legacy fallback key: probe whatever config.llm points at
            if name == current and name not in config.model_entries:
                data = _probe_models(config.llm.base_url, config.llm.api_key)
                if data is not None:
                    if config.llm.auto_detect_ctx:
                        _try_auto_select_model(config, data)
                        _try_detect_ctx_window(config, data)
                    selected = config.model_roles.get("default", name)
                    break
                logger.info("LLM endpoint unreachable: %s (%s)", name, config.llm.base_url)
            continue
        data = _probe_models(entry.base_url, entry.api_key)
        if data is None:
            logger.info("LLM endpoint unreachable: %s (%s)", name, entry.base_url)
            continue
        if name != current or config.llm.base_url != entry.base_url:
            config.model_roles["default"] = name
            _apply_entry_to_llm(config, name, entry)
        if config.llm.auto_detect_ctx:
            _try_auto_select_model(config, data)
            _try_detect_ctx_window(config, data)
        selected = config.model_roles.get("default", name)
        break

    if selected is not None:
        entry = config.model_entries.get(selected)
        tier = entry_tier(entry) if entry else entry_tier(None)
        base = entry.base_url if entry else config.llm.base_url
        msg = f"model: {selected} [{tier}] {base}"
        print(msg, flush=True)
        logger.info(msg)
    else:
        tried = ", ".join(ordered) if ordered else config.llm.base_url
        from agent.config.registry import promises_no_cloud
        mode = active_mode(config)
        if not pinned and promises_no_cloud(mode):
            tried += f"; model-mode {mode}: cloud entries not tried (/mode cloud to allow)"
        print(
            f"\nWarning: no LLM endpoint reachable (tried: {tried})\n"
            f"  Make sure a server is running, or configure [models] in agent.toml.\n"
            f"  Continuing anyway — chat will fail until a server is available.\n",
            file=sys.stderr,
        )
        logger.warning("no LLM endpoint reachable; tried: %s", tried)

    _resolve_role_pools(config)

    # A pool-pinned embeddings role lands AFTER the load-time bridge ran, so
    # config.embeddings still holds defaults — re-apply the pinned entry here.
    # Env precedence is handled per field inside apply_embeddings_entry; this
    # used to test only AGENT_EMBEDDINGS_BASE_URL, so a pool pin silently ate
    # an exported AGENT_EMBEDDINGS_MODEL.
    emb_entry = _embeddings_entry(config)
    if emb_entry is not None:
        apply_embeddings_entry(config.embeddings, emb_entry)

    decision_cfg = getattr(config.parallel, "decision", None)
    if decision_cfg is not None and getattr(decision_cfg, "verify_on_startup", False):
        # In the background: it refines ctx windows from what each server
        # reports, which nothing needs before the first LLM call. Collected by
        # model_probe.join_enrichment() when that call is about to happen.
        from agent.config.model_probe import start_enrichment
        start_enrichment(config)


def _try_auto_select_model(config: Config, data: dict) -> None:
    """Promote a configured entry to default if its model is actually loaded at the endpoint.

    Useful when multiple entries share one endpoint (e.g. two llama.cpp model
    configs for the same GPU server) and only one is loaded at a time.  The
    live model names reported by /v1/models (ids and aliases) are matched
    against each entry's `model` field using the same fuzzy logic as
    model_probe, exact matches before fuzzy ones.

    A llama.cpp router lists every preset, loaded or not. Switching the default
    to a listed-but-unloaded preset makes the next request load it, evicting
    the model that is serving — so only a loaded model may pull the default
    over. Preference:

      1. keep the current default if it matches a loaded model;
      2. an entry matching a loaded model;
      3. keep the current default if the endpoint lists its model at all;
      4. an entry matching an unloaded preset (the default is not served here
         either way, so a load is needed regardless).
    """
    import sys
    from agent.config.model_probe import (
        _advertised_names, _load_failed, _strip_ext, is_loaded,
    )
    models = [m for m in data.get("data", [])
              if isinstance(m, dict) and m.get("id") and not _load_failed(m)]
    if not models:
        return

    # Prefer explicit pool; fall back to all entries at the same endpoint.
    # Either way only entries on the probed endpoint may match — pools can mix
    # local/remote/cloud entries sharing one model name (e.g. qwen3.6-27B both
    # on the local router and the LAN server) and `data` came from one endpoint.
    pool = config.model_pools.get("default")
    if pool:
        candidates = {
            n: config.model_entries[n]
            for n in pool
            if n in config.model_entries
            and config.model_entries[n].base_url == config.llm.base_url
        }
    else:
        base_url = config.llm.base_url
        candidates = {
            name: entry
            for name, entry in config.model_entries.items()
            if entry.base_url == base_url
        }
    if len(candidates) <= 1:
        return  # nothing to disambiguate

    current_default = config.model_roles.get("default", "default")

    def _names(group: list[dict]) -> list[tuple[str, str]]:
        # (lowercase name, the model's id for display)
        return [(n.lower(), m["id"]) for m in group for n in _advertised_names(m)]

    loaded = _names([m for m in models if is_loaded(m)])
    unloaded = _names([m for m in models if not is_loaded(m)])

    def _exact(cfg: str, live: str) -> bool:
        return live == cfg or _strip_ext(live) == cfg

    def _fuzzy(cfg: str, live: str) -> bool:
        return live.startswith(cfg) or cfg in live

    def _cfg(name: str) -> str:
        return (candidates[name].model or name).lower()

    def _current_matches(live_names) -> bool:
        return current_default in candidates and any(
            rule(_cfg(current_default), live)
            for rule in (_exact, _fuzzy) for live, _ in live_names
        )

    def _best(live_names) -> tuple[str, str] | None:
        for rule in (_exact, _fuzzy):
            for live, shown in live_names:
                for name in candidates:
                    if rule(_cfg(name), live):
                        return name, shown
        return None

    if _current_matches(loaded):
        return
    picked = _best(loaded)
    state = "loaded"
    if picked is None:
        if _current_matches(unloaded):
            return
        picked = _best(unloaded)
        state = "listed but not loaded — the first request loads it"
    if picked is None:
        return
    name, shown = picked
    if name != current_default:
        print(
            f"[auto-model] live model \"{shown}\" ({state}) matches entry \"{name}\" "
            f"— switching default from \"{current_default}\" to \"{name}\"",
            file=sys.stderr,
        )
        config.model_roles["default"] = name
        _apply_entry_to_llm(config, name, candidates[name])


def _try_detect_ctx_window(config: Config, data: dict) -> None:
    """Detect context window size from already-parsed /models response."""
    import sys
    try:
        models = data.get("data", [])
        if not models:
            return
        model_info = models[0]
        for m in models:
            if m.get("id") == config.llm.model:
                model_info = m
                break
        # n_ctx first: llama.cpp puts it in meta{}; others expose it top-level or as context_length
        meta = model_info.get("meta", {}) or {}
        ctx_size = (
            meta.get("n_ctx")
            or model_info.get("n_ctx")
            or model_info.get("context_length")
            or model_info.get("max_model_len")
        )
        if not isinstance(ctx_size, int) or ctx_size <= 0:
            # llama.cpp: runtime n_ctx is in /props, not in /v1/models per-model data
            from agent.config.model_probe import _probe_llamacpp_props
            ctx_size = _probe_llamacpp_props(config.llm.base_url, timeout=3)
        if not isinstance(ctx_size, int) or ctx_size <= 0:
            # llama.cpp router: a preset that is not loaded has no meta and the
            # router's /props says 0 — its launch args carry the real --ctx-size.
            from agent.config.model_probe import _router_ctx_size
            ctx_size = _router_ctx_size(model_info)
        if not isinstance(ctx_size, int) or ctx_size <= 0:
            return
        # Apply global cap if set
        if config.llm.global_max_ctx > 0:
            ctx_size = min(ctx_size, config.llm.global_max_ctx)
        current = config.llm.ctx_window
        if current == 0:
            config.llm.ctx_window = ctx_size
            # Also on the entry: pinning / switching re-copies entry.ctx_window
            # onto config.llm, and a 0 there silently undid this detection.
            from agent.config.model_probe import sync_entry_ctx
            sync_entry_ctx(config, ctx_size)
        elif ctx_size < current:
            print(
                f"Auto-detected context window: {ctx_size} tokens "
                f"(config had {current} — reducing to match server)",
                file=sys.stderr,
            )
            config.llm.ctx_window = ctx_size
    except Exception:
        pass
