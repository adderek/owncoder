"""Does an *installed* owncoder work the way a new user gets it?

    python tests/smoke_install.py /path/to/bin/owncoder

Runs one real turn of the installed program against the scripted model: it has
to start, call a shell tool in the real sandbox, keep the host's loopback out
of reach of a networked command, and print the answer. Stdlib only, so nothing
from a dev environment can stand in for a missing runtime dependency.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _mock_llm import MockLLM  # noqa: E402

ANSWER = "smoke test finished"


def main(owncoder: str) -> int:
    with tempfile.TemporaryDirectory() as tmp, MockLLM([]) as mock:
        port = mock._srv.server_address[1]
        home, proj = Path(tmp, "home"), Path(tmp, "proj")
        cfg = home / ".config" / "agent"
        cfg.mkdir(parents=True)
        proj.mkdir()
        (cfg / "agent.toml").write_text(
            f'[models.default]\nbase_url = "http://127.0.0.1:{port}/v1"\nmodel = "mock-model"\n'
            '[security]\nnetwork = "on"\n')
        probe = ("import socket; s = socket.socket(); s.settimeout(3); "
                 f"print('loopback', s.connect_ex(('127.0.0.1', {port})) == 0)")
        mock.scenario[:] = [        # set here: the probe needs the port
            {"tool_calls": [{"name": "run_argv", "arguments": {
                "argv": ["sh", "-c", "echo in-sandbox > made.txt; ls -a " + str(home)]}}]},
            {"tool_calls": [{"name": "run_argv", "arguments": {
                "argv": ["python3", "-c", probe], "network": True}}]},
            {"content": ANSWER},
        ]
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("AGENT_", "XDG_", "PYTHON", "VIRTUAL_ENV"))}
        env["HOME"] = str(home)

        def cli(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run([owncoder, *args], cwd=proj, env=env, timeout=120,
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True)

        init = cli("init", "--skip-index")
        r = cli("run", "do the smoke test")
        results = [m["content"] for q in mock.requests for m in q["messages"]
                   if m.get("role") == "tool"]
        seen = json.dumps(results)
        checks = {
            "init works": init.returncode == 0,
            "exits cleanly": r.returncode == 0,
            "prints the model's answer": ANSWER in r.stdout,
            "ran the command in bwrap": "bwrap" in seen and (proj / "made.txt").is_file(),
            "sandbox hides the home directory": bool(results) and ".config" not in results[0],
            "networked command ran": "loopback" in seen and "Network refused" not in seen,
            "host loopback is out of reach": "loopback False" in seen,
        }
    for label, ok in checks.items():
        print(f"{'ok  ' if ok else 'FAIL'}  {label}")
    if all(checks.values()):
        return 0
    print(f"\n--- exit {r.returncode}\n--- stdout\n{(init.stdout + r.stdout)[-3000:]}\n--- stderr\n"
          f"{(init.stderr + r.stderr)[-3000:]}\n--- tool results\n{seen[-3000:]}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
