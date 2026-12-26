"""Agent review 2026-12-23, step 28: exit codes, plain output, `-m NAME`, install.ps1."""
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agent.config import Config
from agent.config.models import ModelEntry


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    c = Config()
    c.tools.working_dir = str(tmp_path)
    c.tools.agent_dir = ".agent"
    c.security.require_sandbox = False
    return c


# ── agent run ─────────────────────────────────────────────────────────────────

def test_run_prints_the_answer_as_it_is(monkeypatch, capsys, config):
    from agent.cli import run
    answer = "x = arr[i] + d[key]  [/etc/hosts] :x:\n\ttabbed " + "w" * 200

    class _Agent:
        def __init__(self, *a, **k): pass
        async def chat(self, *a, **k): return answer
        def token_estimate(self): return 1

    monkeypatch.setattr("agent.core.agent.Agent", _Agent)
    monkeypatch.setattr("agent.cli.warmup.join", lambda *a, **k: None)
    try:
        run.cmd_run(NS(prompt="q", prompt_text="q", json=False), config)
    except SystemExit as e:
        assert not e.code
    assert answer + "\n" in capsys.readouterr().out


# ── agent exec / cron / embed ─────────────────────────────────────────────────

def test_exec_passes_streams_and_exit_code_on(monkeypatch, capsys, config):
    from agent.tools import exec_command as ec
    monkeypatch.setattr(ec, "execute_command", lambda cmd, config=None: (3, "[i]out\n", "[b]err"))
    assert ec.handle_exec_command(NS(prompt="x"), config) == 3
    out, err = capsys.readouterr()
    assert out == "[i]out\n" and "[b]err" in err
    monkeypatch.setattr(ec, "execute_command", lambda cmd, config=None: (0, "o", "warning"))
    assert ec.handle_exec_command(NS(prompt="x"), config) == 0
    assert capsys.readouterr().err == "warning"
    monkeypatch.setattr(ec, "execute_command", lambda cmd, config=None: (-9, "", ""))
    assert ec.handle_exec_command(NS(prompt="x"), config) == 137
    assert ec.handle_exec_command(NS(prompt="'"), config) == 2


def test_main_returns_the_exit_codes(tmp_path):
    """Real processes: main() sets up module state the other tests would inherit."""
    (tmp_path / "home").mkdir()
    project = tmp_path / "proj"
    (project / ".agent").mkdir(parents=True)
    (project / "agent.toml").write_text("")
    package = Path(__file__).resolve().parents[2]
    env = {**os.environ, "HOME": str(tmp_path / "home"), "PYTHONPATH": str(package.parent)}
    code = "from agent.cli.main import main; main()"
    procs = [subprocess.Popen([sys.executable, "-c", code, *argv], cwd=project, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for argv in (["exec", "false"], ["cron", "rm", "nope"], ["embed", "--start"], ["cron"])]
    outs = [p.communicate(timeout=60)[0] for p in procs]
    assert [bool(p.returncode) for p in procs] == [True, True, True, False], outs
    assert "nope" in outs[1] and "launcher" in outs[2]


def test_cron_exit_codes(monkeypatch, capsys, config):
    from agent.cli.cron import cmd_cron
    from agent.core import scheduler

    def run(action, **kw):
        return cmd_cron(NS(cron_action=action, **kw), config)

    assert run("add", spec="garbage spec", prompt="x") == 1
    assert run("add", spec="@daily", prompt="do [it]", name="press") == 0
    assert run("list") == 0
    assert "do [it]" in capsys.readouterr().out
    assert run("disable", job="press") == 0 and run("disable", job="nope") == 1
    assert run("run", job="nope") == 1

    status = {"now": "error: boom"}

    async def fake(cfg, job):
        return "reply [i]", status["now"], "s"

    monkeypatch.setattr(scheduler, "_run_job", fake)
    assert run("run", job="press") == 1
    assert "boom" in capsys.readouterr().out
    status["now"] = "ok"
    assert run("run", job="press") == 0
    assert "reply [i]" in capsys.readouterr().out
    assert run("rm", job="press") == 0 and run("rm", job="press") == 1


# ── agent commit ──────────────────────────────────────────────────────────────

def _repo(tmp_path, content=b"text\n", hook=""):
    repo = tmp_path / "repo"
    repo.mkdir()
    for a in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *a], cwd=repo, check=True)
    (repo / "f.txt").write_bytes(content)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    if hook:
        h = repo / ".git" / "hooks" / "pre-commit"
        h.write_text("#!/bin/sh\n" + hook)
        h.chmod(0o755)
    return repo


def _commit(monkeypatch, config, repo, *flags, answer="feat: x"):
    """(exit code, [(url, model) asked]) of `agent commit`."""
    from agent.cli import commit
    from agent.cli.main import build_parser
    from agent.config import loader
    asked = []

    def client(cfg, base_url="", api_key="", **k):
        async def create(**kw):
            asked.append((base_url, kw["model"]))
            if answer is None:
                raise OSError("down")

            async def gen():
                yield NS(choices=[NS(delta=NS(content=answer, reasoning_content=None))], usage=None)
            return gen()
        return NS(chat=NS(completions=NS(create=create)))

    monkeypatch.setattr("agent.core.llm_client.make_llm_client", client)
    monkeypatch.setattr("agent.metrics.model_calls.record_entry_name", lambda *a, **k: None)
    monkeypatch.setattr("agent.metrics.model_stats.update_stats", lambda *a, **k: None)
    monkeypatch.setattr(commit, "_save_problem_report", lambda *a, **k: None)
    args = build_parser().parse_args(["commit", str(repo), *flags])
    if args.model:          # what main() does
        if hasattr(loader, "select_model"):
            loader.select_model(config, args.model)
        else:
            config.llm.model = args.model
    try:
        commit.cmd_commit(args, config)
    except SystemExit as e:
        return e.code or 0, asked
    return 0, asked


def test_commit_exit_codes(monkeypatch, tmp_path, config):
    assert _commit(monkeypatch, config, tmp_path / "nowhere", "-y")[0] == 1
    (tmp_path / "plain").mkdir()
    assert _commit(monkeypatch, config, tmp_path / "plain", "-y")[0] == 1
    repo = _repo(tmp_path)
    assert _commit(monkeypatch, config, repo, "-y", answer=None)[0] == 1
    assert _commit(monkeypatch, config, repo, "-y", answer="")[0] == 1
    assert _commit(monkeypatch, config, repo, "--print")[0] == 0
    assert _commit(monkeypatch, config, repo, "-y")[0] == 0
    assert _commit(monkeypatch, config, repo, "-y")[0] == 1, "nothing staged any more"


def test_commit_refused_by_a_hook(monkeypatch, tmp_path, capsys, config):
    repo = _repo(tmp_path, hook="echo 'bad [style]'; exit 1\n")
    assert _commit(monkeypatch, config, repo, "-y")[0] == 1
    assert "bad [style]" in capsys.readouterr().out


def test_commit_with_a_hook_that_never_ends(monkeypatch, tmp_path, capsys, config):
    monkeypatch.setattr("agent.cli.commit._COMMIT_TIMEOUT_S", 0.3, raising=False)
    repo = _repo(tmp_path, hook="exec sleep 2\n")
    assert _commit(monkeypatch, config, repo, "-y")[0] == 1
    assert "hooks" in capsys.readouterr().out


def test_commit_of_a_latin1_file(monkeypatch, tmp_path, config):
    assert _commit(monkeypatch, config, _repo(tmp_path, "zażółć\n".encode("iso8859-2")), "-y")[0] == 0


def test_commit_dash_m_uses_the_named_entry_first(monkeypatch, tmp_path, config):
    config.model_entries.update(
        a=ModelEntry(base_url="http://a/v1", model="model-a"),
        b=ModelEntry(base_url="http://b/v1", model="model-b"),
        s=ModelEntry(base_url="http://s/v1", model="model-s"))
    config.model_roles.update(default="a", summarizer="s", commit="s")
    repo = _repo(tmp_path)
    assert _commit(monkeypatch, config, repo, "-m", "b", "--print") == (0, [("http://b/v1", "model-b")])
    asked = _commit(monkeypatch, config, repo, "-m", "raw-id", "--print")[1]
    assert asked == [("http://b/v1", "raw-id")], "a raw id goes to the current endpoint"


# ── install.ps1 ───────────────────────────────────────────────────────────────

def _ps1() -> str:
    return (Path(__file__).resolve().parents[2] / "install.ps1").read_text(encoding="utf-8")


@pytest.mark.parametrize("have", [[], ["curl"], ["curl", "git", "rg", "bwrap", "pasta"]])
def test_installer_finds_every_missing_package(tmp_path, have):
    snippet = re.search(r"\$FindMissing = '([^']*)'", _ps1()).group(1)
    assert '"' not in snippet
    for name in [*have, "grep"]:
        p = tmp_path / name
        p.write_text("#!/bin/sh\nexit 0\n")
        p.chmod(0o755)
    out = subprocess.run(["/bin/bash", "-c", snippet.replace(":/sbin:/usr/sbin", "")], text=True,
                         env={"PATH": str(tmp_path)}, stdout=subprocess.PIPE).stdout.split()
    package = {"curl": "curl", "git": "git", "rg": "ripgrep", "bwrap": "bubblewrap", "pasta": "passt"}
    assert out == [pkg for cmd, pkg in package.items() if cmd not in have]


def test_installer_notices_a_failed_download(tmp_path):
    line = re.search(r'bash -lc "(.*\| sh)"', _ps1()).group(1)
    line = line.replace("$InstallUrl", "file:///nonexistent")
    assert subprocess.run(["bash", "-c", line], capture_output=True).returncode != 0
