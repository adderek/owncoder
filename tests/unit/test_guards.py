"""The shared guards keep tests away from the developer's own files."""
from pathlib import Path


def test_a_plain_config_does_not_point_into_the_repo():
    from agent.config import Config
    c = Config()
    state = (Path(c.tools.working_dir) / c.tools.agent_dir).resolve()
    repo = Path(__file__).resolve().parents[2]
    assert repo not in state.parents and repo.parent not in state.parents
