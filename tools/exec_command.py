#!/usr/bin/env python3
"""Execute system commands via the security harness.

The `agent exec` CLI shells commands on the user's behalf. Everything goes
through :mod:`agent.security.runner` so the CLI entry point is bounded by
the same sandbox, env scrub, and rlimits as the LLM-facing tools.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import List, Optional

from agent.security import policy as _policy, fs as _fs, runner as _runner


def _ensure_policy(config) -> None:
    _policy.setup(config)
    _fs._root_dev = None
    _fs._root_ino = None
    _fs.init_root_pin()


def execute_command(
    command: List[str],
    working_dir: Optional[str] = None,
    config=None,
) -> tuple[int, str, str]:
    """Run *command* inside the configured sandbox.

    Returns ``(returncode, stdout, stderr)``. When *config* is omitted the
    caller is expected to have initialised the security policy already.
    """
    if config is not None:
        _ensure_policy(config)
    if not _policy.is_configured():
        return (1, "", "security harness not initialized")

    cwd = Path(working_dir).resolve() if working_dir else _policy.get().root
    try:
        result = _runner.run(list(command), cwd=cwd)
    except _runner.SandboxUnavailable as e:
        return (1, "", str(e))
    except FileNotFoundError as e:
        return (1, "", str(e))
    except Exception as e:
        return (1, "", f"{type(e).__name__}: {e}")
    return (result.returncode, result.stdout, result.stderr)


def handle_exec_command(args, config) -> int:
    """Handle the `agent exec` subcommand; returns the command's exit code.

    The command's streams go where they belong, unchanged; our own messages go
    to stderr.
    """
    import sys

    try:
        command_parts = shlex.split(args.prompt or "")
    except ValueError as e:
        print(f"Invalid command: {e}", file=sys.stderr)
        return 2
    if not command_parts:
        print("No command provided.", file=sys.stderr)
        return 2

    return_code, stdout, stderr = execute_command(command_parts, config=config)
    sys.stdout.write(stdout or "")
    sys.stdout.flush()
    sys.stderr.write(stderr or "")
    if return_code:
        if stderr and not stderr.endswith("\n"):
            sys.stderr.write("\n")
        print(f"Command failed with exit code {return_code}", file=sys.stderr)
    # Killed by a signal: the shell's convention, not a negative number.
    return return_code if return_code >= 0 else 128 - return_code
