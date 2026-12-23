"""Top-level conftest for agent unit tests."""
import os

import pytest

# OpenBLAS (numpy) sizes its per-thread arenas from the CPU count. Under the
# agent's sandbox RLIMIT_AS that allocation fails and the interpreter aborts
# with "OpenBLAS error: Memory allocation still failed after 10 retries",
# taking the whole pytest process with it (test_asm_store, test_reflector,
# anything importing numpy). One thread is enough for these tests and makes
# the import deterministic. Must be set before numpy is first imported, which
# is why it lives at the top of conftest rather than in a fixture.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from agent.tests._guards import *  # noqa: E402,F401,F403  (after the env setup)
from agent.tests._test_helpers import cfg as cfg  # noqa: E402


@pytest.fixture
def sandbox_policy(tmp_path, monkeypatch):
    """Configured security policy rooted at tmp_path, for code that runs
    commands through security.runner (hooks, cmd watches)."""
    from agent.config.models import Config
    from agent.security import fs as sec_fs, path_grants, policy
    monkeypatch.setattr(sec_fs, "_root_dev", None)
    monkeypatch.setattr(sec_fs, "_root_ino", None)
    c = Config()
    c.tools.working_dir = str(tmp_path)
    c.tools.agent_dir = str(tmp_path / ".agent")
    c.security.require_sandbox = False  # allow "none" backend in CI
    policy.setup(c)
    sec_fs.init_root_pin()
    yield tmp_path
    path_grants._ceiling = []
    path_grants._reported_drops.clear()
    policy._policy = None
    sec_fs._root_dev = None
    sec_fs._root_ino = None
