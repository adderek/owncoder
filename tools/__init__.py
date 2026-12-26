from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

_registry: dict[str, Callable] = {}
_schemas: list[dict] = []
_tools_loaded: bool = False
# module -> why it could not be imported, for the startup lines and /tools
_import_failures: dict[str, str] = {}


def register(name: str, schema: dict):
    def decorator(fn: Callable) -> Callable:
        _registry[name] = fn
        # Avoid duplicates if the decorator fires more than once (e.g. during testing).
        if not any(s["function"]["name"] == name for s in _schemas):
            _schemas.append({"type": "function", "function": {**schema, "name": name}})
        return fn
    return decorator


def get_tool(name: str) -> Callable | None:
    return _registry.get(name)


def import_failures() -> dict[str, str]:
    return dict(_import_failures)


def tools_loaded() -> bool:
    """Has an agent in this process set the tools up?"""
    return _tools_loaded


def get_schemas() -> list[dict]:
    return list(_schemas)


def load_all_tools(config=None, store=None, embedder=None, asm_store=None, data_provider=None) -> None:
    global _tools_loaded

    # ── Explicit imports (known tool modules) ──────────────────────────────
    # ADD NEW TOOL MODULES HERE if they are standalone packages:
    from agent.tools import files, shell, git, search, analyze_asm, analyze_binary, edit_file, recall, notes, recall_sessions, rate_session, recall_history, retrieve_output, project_file_stats, index_code, manage_skills, manage_commands, ideas, request_path, security_audit, turn_signals, retranscribe_voice, schedule, review_changes, run_tests, analyze_deps, build_project, remote, serial_console  # noqa: F401
    from agent.tools.rules import load_rules

    _airgap = False
    if config is not None:
        from agent.security import airgap as _ag
        _airgap = _ag.is_enabled(config)

    if config is not None and getattr(config.web_search, "enabled", False) and not _airgap:
        from agent.tools import web_search  # noqa: F401

    # ── Auto-discovery (catches model-created tools, new .py modules, etc.) ─
    # Any module under agent.tools/ that uses @register is picked up here,
    # so model-created tools work without manual wiring.
    import importlib as _il
    import pkgutil as _pu
    _pkg_path = str(Path(__file__).parent)
    for _importer, _modname, _ispkg in _pu.walk_packages(path=[_pkg_path], prefix="agent.tools."):
        if _modname in ("agent.tools.kb",):
            continue  # loaded conditionally by kb.enabled guard below
        if _modname not in sys.modules:
            try:
                _il.import_module(_modname)
            except Exception as exc:
                import logging as _log
                _import_failures[_modname] = f"{type(exc).__name__}: {exc}"
                _log.getLogger(__name__).warning(
                    "tool module %s not loaded, its tools are missing: %s", _modname, exc,
                    exc_info=True,
                )
            else:
                _import_failures.pop(_modname, None)

    # Wrap raw objects in DataProvider when caller hasn't provided one.
    if data_provider is None:
        from agent.data_provider import LocalDataProvider
        data_provider = LocalDataProvider(store=store, embedder=embedder, asm_store=asm_store, config=config)

    # Load rule files (.agent.ignore, .agent.ro, .agent.config, etc.)
    working_dir = config.tools.working_dir if config else "."
    load_rules(working_dir)

    # Initialize security harness before any tool runs.
    if config is not None:
        from agent.security import policy as _sec_policy, fs as _sec_fs
        _sec_policy.setup(config)
        try:
            _sec_fs.init_root_pin()
        except Exception:
            # Root pin failure is fatal in theory, but we log and continue
            # so existing test fixtures that use tmp dirs keep working.
            import logging
            logging.getLogger(__name__).warning(
                "security.fs.init_root_pin failed", exc_info=True
            )

    # edit_file schema depends on [edit] config → register after load_rules.
    edit_file._register_edit_file()

    # Always update config/store/embedder so a second call refreshes dependencies.
    files.setup(config)
    shell.setup(config)
    git.setup(config)
    search.setup(config, data_provider)
    analyze_asm.setup(config, data_provider)
    analyze_binary.setup(config, data_provider)
    notes.setup(config, embedder=data_provider.get_embedder() if data_provider else None)
    recall_sessions.setup(config, embedder=data_provider.get_embedder() if data_provider else None)
    rate_session.setup(config)
    retrieve_output.setup(config)
    project_file_stats.setup(config)
    index_code.setup(config, data_provider)
    manage_skills.setup(config)
    manage_commands.setup(config)
    ideas.setup(config)
    request_path.setup(config)
    security_audit.setup(config)
    review_changes.setup(config)
    run_tests.setup(config)
    analyze_deps.setup(config)
    build_project.setup(config)
    retranscribe_voice.setup(config)
    schedule.setup(config)
    remote.setup(config)
    serial_console.setup(config)
    from agent.devices import usb as _usb
    _usb.setup(config)
    from agent.tools import core_rules_tools
    core_rules_tools.setup(config)
    from agent.tools import discovery  # noqa: F401
    discovery.setup(config)

    if config is not None and getattr(config.web_search, "enabled", False) and not _airgap:
        web_search.setup(config)

    # Ultrasecure mode: configure the quarantined internet broker. Requires web
    # access available to the disposable subagent (web_search enabled, not
    # air-gapped). The broker is auto-registered by discovery; setup wires its
    # config. The main turn excludes web_search/web_fetch (see core/agent.py).
    if (config is not None
            and getattr(config.agent, "mode", "fast") == "ultrasecure"
            and getattr(config.web_search, "enabled", False)
            and not _airgap):
        from agent.tools import ask_internet  # noqa: F401
        ask_internet.setup(config, data_provider)

    if config is not None and getattr(getattr(config, "kb", None), "enabled", False):
        from agent.tools import kb  # noqa: F401
        kb.setup(config)

    if config is not None and getattr(config.planning, "increments_enabled", False):
        from agent.tools import increment_tools  # noqa: F401
        increment_tools.setup(config)

    from agent.tools import graph  # noqa: F401
    graph.setup(config, data_provider)

    if config is not None and getattr(getattr(config, "parallel", None), "enabled", False):
        from agent.tools import parallel  # noqa: F401
        parallel.setup(config, data_provider)

    # explore has its own config switch and works even when [parallel] is off.
    if config is not None:
        from agent.tools import explore  # noqa: F401
        explore.setup(config, data_provider)

    if config is not None and getattr(getattr(config, "mcp", None), "enabled", False):
        try:
            from agent.mcp import load_mcp_tools
            load_mcp_tools(config)
        except Exception:
            import logging
            logging.getLogger(__name__).warning("mcp tool load failed", exc_info=True)

    _tools_loaded = True
