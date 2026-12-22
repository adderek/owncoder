"""Exit 1 unless the full sandbox works here: bwrap, seccomp and pasta.

For CI: the tests of all three skip themselves where they are missing.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.config import Config  # noqa: E402
from agent.security import policy, runner, seccomp_filter  # noqa: E402

with tempfile.TemporaryDirectory() as root:
    cfg = Config()
    cfg.tools.working_dir = root
    cfg.tools.agent_dir = root + "/.agent"
    policy.setup(cfg)
    fd = seccomp_filter.build_filter_fd()
    if fd is not None:
        os.close(fd)
    checks = {
        "bwrap": runner.select_backend() == "bwrap",
        "seccomp": fd is not None,
        "pasta": runner._pasta_usable(),
        "sandboxed command": runner.run(["true"]).returncode == 0,
        "networked command": runner.run(["true"], network=True).returncode == 0,
    }
for label, ok in checks.items():
    print(f"{'ok  ' if ok else 'FAIL'}  {label}")
sys.exit(0 if all(checks.values()) else 1)
