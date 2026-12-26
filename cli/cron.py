from __future__ import annotations

"""`agent cron` — run/manage scheduled jobs from an external scheduler.

Point a crontab or systemd-timer at the project and let it fire due jobs:

    */5 * * * *  cd /home/user/src/assistant && agent cron run

`run` claims due jobs under the store flock, so it coexists safely with a
long-running `agent chat` ticker on the same project.
"""


def cmd_cron(args, config) -> int:
    """Returns the exit code: 1 when the request could not be done or a job
    that ran here failed, so the crontab calling this can tell."""
    import time

    from rich.console import Console
    from agent.core import scheduler

    console = Console()
    action = getattr(args, "cron_action", None) or "list"

    def failures_since(start: float) -> list[dict]:
        return [r for r in scheduler.recent_runs(config, limit=1000)
                if r.get("ts", 0) >= start and str(r.get("status", "")).startswith("error")]

    def report(failed: list[dict]) -> int:
        for r in failed:
            console.print(f"{r.get('name') or r.get('job')}: {r.get('status')}",
                          style="red", markup=False)
        return 1 if failed else 0

    if action == "run":
        start = time.time()
        if getattr(args, "job", None):
            # Force one job now, regardless of its next_run.
            jobs = scheduler.list_jobs(config)
            job = next((j for j in jobs if j.id == args.job or j.name == args.job), None)
            if job is None:
                console.print(f"No job '{args.job}'.", style="red", markup=False)
                return 1
            import asyncio
            console.print(f"Running job '{job.name or job.id}' now…", markup=False)
            reply = asyncio.run(scheduler.execute_job(config, job))
            print(reply or "(no reply)")
            return report([r for r in failures_since(start) if r.get("job") == job.id])
        n = scheduler.run_due_jobs(
            config,
            kinds=("cron", "every", "at", "idle"),
            on_progress=lambda msg: console.print(msg, style="dim", markup=False),
        )
        console.print(f"Ran {n} due job(s)." if n else "No jobs due.")
        return report(failures_since(start)) if n else 0

    if action == "add":
        command = ("add " + args.spec + " :: " + args.prompt
                   + (f" :: {args.name}" if getattr(args, "name", None) else ""))
    elif action == "rm":
        command = f"rm {args.job}"
    elif action in ("enable", "disable"):
        command = f"{'on' if action == 'enable' else 'off'} {args.job}"
    else:
        command = "runs" if action == "runs" else "list"
    ok, text = scheduler.schedule_command(config, command)
    print(text)
    return 0 if ok else 1
