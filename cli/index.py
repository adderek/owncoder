from __future__ import annotations

from pathlib import Path


def _run_summarization_loop(console, code_store, worker) -> None:
    """Drive the BgWorker until queue empty, showing rich per-level progress."""
    import time as _time
    from rich.progress import (
        Progress, SpinnerColumn, BarColumn, MofNCompleteColumn,
        TimeElapsedColumn, TimeRemainingColumn, TextColumn,
    )

    initial_stats = code_store.stats()
    initial_by_status = initial_stats.get("by_status", {})
    total_units = initial_stats.get("total", 1)
    initial_described = initial_by_status.get("described", 0)
    work_total = total_units - initial_described

    prev_desc_calls = 0
    prev_time = _time.monotonic()
    rate_str = ""

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("{task.fields[rate]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task(
            "Summarizing…", total=max(work_total, 1), rate="",
        )

        try:
            while worker.is_alive():
                _time.sleep(2)

                stats = code_store.stats()
                by_status = stats.get("by_status", {})
                pending = by_status.get("pending", 0)
                stale = by_status.get("stale", 0)
                described = by_status.get("described", 0)
                if pending == 0 and stale == 0:
                    progress.update(task, completed=max(work_total, 1))
                    break

                now = _time.monotonic()
                dt = now - prev_time
                delta = worker.describe_calls - prev_desc_calls
                prev_desc_calls = worker.describe_calls
                prev_time = now
                if dt > 0 and delta > 0:
                    rate_str = f"[dim]{delta / dt:.1f}/s[/dim]"

                done = max(0, described - initial_described)

                by_level = code_store.stats_by_level()
                level_parts = []
                for lvl, st in sorted(by_level.items()):
                    lvl_pending = st.get("pending", 0) + st.get("stale", 0)
                    if lvl_pending == 0:
                        continue
                    lvl_done = st.get("described", 0)
                    lvl_total = sum(st.values())
                    label = "leaf" if lvl == 0 else f"L{lvl}"
                    level_parts.append(f"{label} {lvl_done}/{lvl_total}")

                dedup = worker.dedup_count
                dedup_tag = f"  [cyan]{dedup} deduped[/cyan]" if dedup else ""
                desc = "Summarizing…"
                if level_parts:
                    desc = f"Summarizing [{' | '.join(level_parts)}]"

                progress.update(
                    task,
                    completed=done,
                    description=desc + dedup_tag,
                    rate=rate_str,
                )
        except KeyboardInterrupt:
            pass

    worker.stop()
    final = code_store.stats().get("by_status", {})
    deduped = worker.dedup_count
    dedup_tag = f"  [cyan]{deduped} deduped[/cyan]" if deduped else ""
    console.print(f"  Summarization: {final}{dedup_tag}")


def _open_archive(config):
    from agent.rag.archive import ArchiveStore
    return ArchiveStore(config.rag.archive_db_path)


def _make_bg_worker(config, code_store, embedder):
    """Build a BgWorker from config. Returns None if summarization disabled."""
    if not config.summarization.enabled:
        return None
    from openai import OpenAI
    from agent.rag.describer import Describer
    from agent.rag.judge import Judge
    from agent.rag.bg_worker import BgWorker

    scfg = config.summarization
    model = scfg.describer_model or config.llm.model
    client = OpenAI(base_url=config.llm.base_url, api_key=config.llm.api_key)
    describer = Describer(client, model=model, ctx_tokens=scfg.ctx_tokens, max_output_tokens=scfg.max_output_tokens)
    judge = Judge(client, model=model, store=code_store)
    return BgWorker(store=code_store, describer=describer, judge=judge, embedder=embedder,
                    working_dir=config.tools.working_dir)


def _run_indexing(config, console, root: str | None = None, languages=None, exclude=None, force: bool = False) -> dict:
    """Run indexing and return stats. Creates .initialized marker on success."""
    from agent.rag.indexer import index_directory, pending_files
    from agent.rag.store import VectorStore
    from agent.rag.embedder import Embedder
    from agent.rag.code_store import CodeStore
    from rich.progress import Progress, SpinnerColumn, BarColumn, MofNCompleteColumn, TimeElapsedColumn, TimeRemainingColumn, TextColumn

    working_dir = config.tools.working_dir
    index_root = root or working_dir
    _agent_dir = Path(working_dir) / config.tools.agent_dir
    _in_progress = _agent_dir / ".init_in_progress"
    _initialized = _agent_dir / ".initialized"

    if _in_progress.exists() and not _initialized.exists():
        console.print("[yellow]Warning: previous indexing was interrupted. Re-running.[/yellow]")
    _in_progress.touch()

    store = VectorStore(config.rag)
    embedder = Embedder(config.embeddings)
    code_store = CodeStore(config.summarization.db_path,
                           file_rollups=config.summarization.file_rollups)

    rel_root = Path(index_root).relative_to(working_dir) if index_root != working_dir else None
    label = str(rel_root) if rel_root else Path(working_dir).resolve().name
    console.print(f"[bold]Indexing[/bold] {label}")
    if languages:
        console.print(f"Languages: {', '.join(languages)}")
    workers = config.embeddings.embed_workers
    if workers > 1:
        console.print(f"[dim]Embedding workers: {workers}[/dim]")

    pre = pending_files(root=index_root, store=store, languages=languages, exclude=exclude or [], cfg=config.rag)
    total_to_index = pre["pending"] if not force else pre["total"]

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("Indexing…", total=max(total_to_index, 1))
        _dedup_totals = {"same": 0, "cross": 0}

        def progress_cb(path: str, chunk_count: int, dedup: dict | None = None) -> None:
            if dedup:
                _dedup_totals["same"] += dedup.get("dedup_same", 0)
                _dedup_totals["cross"] += dedup.get("dedup_cross", 0)
            saved = _dedup_totals["same"] + _dedup_totals["cross"]
            dedup_tag = f" [cyan]({saved} deduped)[/cyan]" if saved else ""
            progress.advance(task)
            progress.update(task, description=f"[dim]{Path(path).name}[/dim]{dedup_tag}")

        stats = index_directory(
            root=index_root,
            store=store,
            embedder=embedder,
            cfg=config.rag,
            languages=languages,
            exclude=exclude or [],
            force=force,
            progress_cb=progress_cb,
            code_store=code_store,
        )

    dedup_parts = []
    if stats.get("dedup_same", 0):
        dedup_parts.append(f"{stats['dedup_same']} same-file")
    if stats.get("dedup_cross", 0):
        dedup_parts.append(f"{stats['dedup_cross']} cross-file")
    dedup_str = f", [cyan]{' + '.join(dedup_parts)} chunks deduped[/cyan]" if dedup_parts else ""
    console.print(
        f"[green]Done.[/green] Indexed {stats['indexed']} files, "
        f"skipped {stats['skipped']}, "
        f"created {stats['chunks']} chunks{dedup_str}."
    )
    try:
        _in_progress.unlink(missing_ok=True)
        _initialized.touch()
    except Exception:
        pass

    if config.summarization.enabled and stats["indexed"] > 0:
        pending = code_store.stats().get("by_status", {}).get("pending", 0)
        if pending:
            depth = code_store.max_level()
            rounds_hint = f", ~{depth + 1} rollup round(s)" if depth > 0 else ""
            console.print(f"  {pending} chunks queued for summarization{rounds_hint} (running in background…)")
            worker = _make_bg_worker(config, code_store, embedder)
            if worker:
                worker.start()
                console.print("  [dim]Press Ctrl+C to stop early (queue persists).[/dim]")
                _run_summarization_loop(console, code_store, worker)

    store.close()
    return stats


def cmd_init(args, config):
    from agent.tools.rules import load_rules
    from rich.console import Console

    console = Console()

    working_dir = config.tools.working_dir
    _agent_dir = Path(working_dir) / config.tools.agent_dir
    _agent_dir.mkdir(parents=True, exist_ok=True)
    _configured = _agent_dir / ".configured"

    load_rules(working_dir)
    _configured.touch()

    # Create the protected paths now, so the sandbox has something to bind
    # read-only over each of them from the first command onwards. A path that
    # does not exist is not covered by the overlay, and whatever a command
    # writes there is read back as real state at the next startup. Sessions
    # refuse to start when this set is incomplete — see security/preflight.py.
    from agent.security import preflight as _preflight
    _created = _preflight.ensure(config)
    _still_missing = _preflight.verify(config)

    console.print(f"[green]Initialized[/green] {Path(working_dir).resolve()}")
    console.print("  Config dir: [bold].agent/[/bold]")
    if _created:
        console.print(f"  Protected paths: [bold]{len(_created)}[/bold] created")
    if _still_missing:
        console.print("[red]  Could not create:[/red] "
                      + ", ".join(str(p) for p in _still_missing))
        console.print("  [red]Sessions will refuse to start until this is fixed.[/red]")

    skip_index = getattr(args, "skip_index", False)
    index_path = getattr(args, "path", None)
    languages = args.languages.split(",") if args.languages else None
    exclude = args.exclude.split(",") if args.exclude else []

    if skip_index:
        console.print("  Skipping indexing. Run [bold]agent init[/bold] or [bold]agent index --update[/bold] to index later.")
        if getattr(args, "watch", False):
            _watch_and_reindex(config, console, languages=languages, exclude=exclude)
        return

    # Ask whether to index (unless path explicitly given, then confirm subtree intent).
    if index_path:
        target_root = str(Path(working_dir) / index_path)
        console.print(f"\n  Index path: [bold]{index_path}[/bold]")
        try:
            choice = input("  Index this path now? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "n"
        if choice in ("", "y", "yes"):
            _run_indexing(config, console, root=target_root, languages=languages, exclude=exclude, force=getattr(args, "force", False))
        else:
            console.print("  Skipped. Run [bold]agent index --update[/bold] to index later.")
    else:
        console.print("\n[bold]Index project now?[/bold]")
        console.print("  [cyan]w[/cyan]  Whole project")
        console.print("  [cyan]p[/cyan]  Specific path (subtree only)")
        console.print("  [cyan]s[/cyan]  Skip — use grep/read tools, index later")
        try:
            choice = input("  [w/p/s]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "s"

        if choice in ("w", "whole", ""):
            _run_indexing(config, console, languages=languages, exclude=exclude, force=getattr(args, "force", False))
        elif choice in ("p", "path"):
            try:
                index_path = input("  Path to index (relative to project root): ").strip()
            except (EOFError, KeyboardInterrupt):
                index_path = ""
            if index_path:
                target_root = str(Path(working_dir) / index_path)
                _run_indexing(config, console, root=target_root, languages=languages, exclude=exclude, force=getattr(args, "force", False))
            else:
                console.print("  No path given. Skipping.")
        else:
            console.print("  Skipped. Run [bold]agent index --update[/bold] to index later.")
            console.print("  [dim]Tip: agent works without indexing — uses grep/read/shell tools.[/dim]")

    if getattr(args, "watch", False):
        _watch_and_reindex(config, console, languages=languages, exclude=exclude)


def _watch_and_reindex(config, console, languages=None, exclude=None):
    """Foreground/daemon watch: the same gated, incremental maintainer the chat runs.

    Standalone there is no agent turn to wait for, but the load, endpoint-safety
    and single-writer gates still apply — a chat session in the same project and
    this daemon never index at once.
    """
    import time
    from agent.rag.maintainer import IndexMaintainer

    def _report(result: dict) -> None:
        if result.get("skipped"):
            console.print(f"[yellow]Index pass skipped: {result['skipped']}[/yellow]")
        elif result.get("keyword_only"):
            console.print(f"[yellow]Keyword-only pass ({result['keyword_only']}): "
                          f"{result.get('indexed', 0)} file(s) updated without vectors — "
                          "filled once a matching embedder is reachable[/yellow]")
        elif result.get("indexed") or result.get("pruned") or result.get("fts_repaired"):
            console.print(
                f"[green]Re-indexed {result.get('indexed', 0)} file(s)[/green]"
                f" [dim]({result.get('chunks', 0)} chunks, {result.get('pruned', 0)} pruned,"
                f" fts repaired {result.get('fts_repaired', 0)})[/dim]"
            )

    maintainer = IndexMaintainer(config, languages=languages, exclude=exclude, on_pass=_report)
    maintainer.start()
    console.print(f"[dim]Watching {config.tools.working_dir} for changes. Ctrl+C to stop.[/dim]")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        maintainer.stop()


def cmd_index_update(args, config):
    from agent.rag.indexer import index_directory, prune_index
    from agent.rag.store import VectorStore
    from agent.rag.embedder import Embedder
    from agent.tools.rules import load_rules
    from rich.console import Console

    console = Console()

    # index_directory() filters through get_rules(), which returns a PERMISSIVE
    # DEFAULT until someone calls load_rules() — and only cmd_init and
    # cmd_index_stats ever did. So `--stats` honoured .agent.ignore while
    # `--update`, dispatched straight here from cli/main.py, did not: on
    # models-test's fixture, stats said "14 files on disk" and update indexed 27,
    # the extra 13 being the harness's own runs/ artifacts and .pytest_cache.
    # 65% of that index was other runs' audit logs and solution diffs, i.e. the
    # previous run's answer retrievable via search_code.
    load_rules(config.tools.working_dir)

    store = VectorStore(config.rag)
    embedder = Embedder(config.embeddings)
    archive = _open_archive(config)

    # No `git diff --name-only HEAD` shortcut here any more. It asked the wrong
    # question: git reports what moved since HEAD, which says nothing about what
    # reached the INDEX. Two ways it was wrong, both silent —
    #   * clean tree, empty index -> "up to date" over zero chunks, exit 0;
    #   * clean tree, COMMITTED change -> the new content never gets embedded,
    #     so the index keeps describing the previous state of the file.
    # index_directory() already skips unchanged files by mtime and then by
    # content checksum, which is the same saving computed from the right input,
    # so the shortcut bought only a directory walk and cost correctness.
    from agent.rag.chunker import CHUNKER_VERSION
    code_store = None
    if config.summarization.enabled:
        from agent.rag.code_store import CodeStore
        code_store = CodeStore(config.summarization.db_path,
                               file_rollups=config.summarization.file_rollups)
    outdated = len(store.outdated_paths(CHUNKER_VERSION))
    if outdated:
        console.print(f"{outdated} files were split into chunks by an older version — redoing them. "
                      "[dim]Summaries of unchanged chunks are kept.[/dim]")
    stats = index_directory(root=config.tools.working_dir, store=store, embedder=embedder, cfg=config.rag,
                            code_store=code_store, rechunk_outdated=True)
    emb_summary = ""
    if embedder.call_count > 0:
        emb_summary = f"  [dim]emb: {embedder.call_count} vecs @ {embedder.rate:.1f}/s ({embedder.endpoint})[/dim]"
    console.print(f"Updated: {stats['indexed']} files re-indexed, {stats['skipped']} unchanged.{emb_summary}")
    if not store.embedding_mismatch(config.embeddings.model, config.embeddings.dimensions):
        from agent.rag.indexer import embed_missing, embed_missing_memory
        gap = embed_missing(store, embedder)
        if gap["missing"]:
            console.print(f"Embedded {gap['embedded']} of {gap['missing']} chunks that had no vector"
                          + (f" ({gap['failed']} left — embedder failed)" if gap["failed"] else ""))
        notes = embed_missing_memory(config, embedder)
        if notes:
            console.print(f"Embedded {notes} memory entries that had no vector")

    # Resume any pending summarization left over from an interrupted run.
    if code_store is not None:
        by_status = code_store.stats().get("by_status", {})
        pending = by_status.get("pending", 0) + by_status.get("stale", 0)
        if pending:
            depth = code_store.max_level()
            rounds_hint = f", ~{depth + 1} rollup round(s)" if depth > 0 else ""
            console.print(f"  {pending} chunks pending summarization{rounds_hint} (resuming…)")
            worker = _make_bg_worker(config, code_store, embedder)
            if worker:
                worker.start()
                console.print("  [dim]Press Ctrl+C to stop early (queue persists).[/dim]")
                _run_summarization_loop(console, code_store, worker)

    pruned = prune_index(config.tools.working_dir, store, archive, reason="stale")
    if pruned["archived"]:
        console.print(f"Archived {pruned['archived']} chunks from {len(pruned['paths'])} file(s):")
        for p in pruned["paths"]:
            console.print(f"  [dim]- {p}[/dim]")

    purged = archive.purge_expired(config.rag.archive_ttl_days)
    if purged:
        console.print(f"Purged {purged} expired archived chunks (ttl={config.rag.archive_ttl_days}d).")

    store.close()
    archive.close()


def cmd_index_reembed(args, config):
    """Re-apply embeddings to every stored chunk, and nothing else.

    No re-chunking, no summarization, no disk walk: the chunks already in the
    index are the input. That makes this the run to use after an embedding
    model or endpoint change, where `agent init --force` would re-parse the
    whole tree and then re-summarize it for identical text.

    `--helpers gpu0,gpu1` starts temporary launcher instances that share the
    work with the configured endpoint (default: rag.reembed_helpers).
    """
    from agent.rag import embed_server
    from agent.rag.mismatch import run_reembed
    from agent.rag.store import VectorStore
    from rich.console import Console

    console = Console()
    raw = getattr(args, "helpers", None)
    try:
        helpers = (embed_server.parse_helpers(raw) if raw is not None
                   else list(config.rag.reembed_helpers or []))
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise SystemExit(2)

    store = VectorStore(config.rag)
    total = store.stats()["chunks"]
    if not total:
        console.print("Index holds no chunks — nothing to re-embed.")
        store.close()
        return

    console.print(
        f"Re-embedding [bold]{total}[/bold] chunks with "
        f"[bold]{config.embeddings.model}[/bold] "
        f"([dim]{config.embeddings.dimensions} dims @ {config.embeddings.base_url}[/dim])"
    )
    console.print("  [dim]Chunk text and summaries are untouched.[/dim]")

    result = run_reembed(store, config, console, helpers)
    if result["aborted"]:
        console.print("[red]Aborted — the index was left untouched.[/red]")
    else:
        console.print(
            f"Re-embedded {result['embedded']}/{result['chunks']} chunks "
            f"in {result['elapsed'] / 60:.1f} min."
            + (f"  [yellow]{result['failed']} failed (no vector) — "
               f"`agent index --update` retries them.[/yellow]" if result["failed"] else "")
        )
        from agent.rag.embedder import Embedder
        from agent.rag.indexer import embed_missing_memory
        notes = embed_missing_memory(config, Embedder(config.embeddings))
        if notes:
            console.print(f"Embedded {notes} memory entries that had no vector")
    store.close()
    if result["aborted"]:
        raise SystemExit(1)


def cmd_index_prune(args, config):
    from agent.rag.indexer import prune_index
    from agent.rag.store import VectorStore
    from agent.tools.rules import load_rules
    from rich.console import Console

    console = Console()

    # Same omission as cmd_index_update: prune's whole job is "archive chunks
    # that are missing or NOW MATCH .agent.ignore", which it cannot do while the
    # rules are an unloaded permissive default.
    load_rules(config.tools.working_dir)
    store = VectorStore(config.rag)
    archive = _open_archive(config)

    pruned = prune_index(config.tools.working_dir, store, archive, reason="prune")
    if pruned["paths"]:
        console.print(f"Archived {pruned['archived']} chunks; removed {len(pruned['paths'])} "
                      f"stale path(s):")
        for p in pruned["paths"]:
            console.print(f"  [dim]- {p}[/dim]")
    else:
        console.print("Index is clean — nothing to archive.")

    ttl = getattr(args, "archive_ttl", None)
    if ttl is None:
        ttl = config.rag.archive_ttl_days
    purged = archive.purge_expired(ttl)
    if purged:
        console.print(f"Purged {purged} expired archived chunks (ttl={ttl}d).")

    store.close()
    archive.close()


def cmd_index_restore(args, config):
    from agent.rag.indexer import restore_paths
    from agent.rag.store import VectorStore
    from rich.console import Console

    console = Console()
    store = VectorStore(config.rag)
    archive = _open_archive(config)
    res = restore_paths(store, archive, [args.restore])
    if res["restored"]:
        console.print(f"Restored {res['restored']} chunks for:")
        for p in res["paths"]:
            console.print(f"  [green]+ {p}[/green]")
    else:
        console.print(f"No archived chunks found for path: {args.restore}")
    store.close()
    archive.close()


def cmd_index_purge_archive(args, config):
    from rich.console import Console
    console = Console()
    archive = _open_archive(config)
    ttl = getattr(args, "archive_ttl", None)
    if ttl is None:
        ttl = config.rag.archive_ttl_days
    purged = archive.purge_expired(ttl)
    console.print(f"Purged {purged} expired archived chunks (ttl={ttl}d).")
    archive.close()


def _daemon_pid_file(config) -> Path:
    return Path(config.tools.working_dir) / config.tools.agent_dir / "index-daemon.pid"


def _daemon_log_file(config) -> Path:
    return Path(config.tools.working_dir) / config.tools.agent_dir / "index-daemon.log"


def _read_daemon_pid(config) -> int | None:
    pid_file = _daemon_pid_file(config)
    if not pid_file.exists():
        return None
    try:
        return int(pid_file.read_text().strip())
    except Exception:
        return None


def _daemon_running(pid: int) -> bool:
    import os
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Process exists but we can't signal it — still running.
        return True


def cmd_index_daemon_start(args, config):
    import sys
    import subprocess
    from rich.console import Console

    console = Console()
    pid_file = _daemon_pid_file(config)
    log_file = _daemon_log_file(config)

    existing_pid = _read_daemon_pid(config)
    if existing_pid is not None:
        if _daemon_running(existing_pid):
            console.print(f"[yellow]Daemon already running (pid {existing_pid}).[/yellow]")
            console.print(f"  Log: {log_file}")
            return
        # Stale PID — clean it up.
        pid_file.unlink(missing_ok=True)

    # -P: the daemon's cwd is the project; without it `-m` puts that first on
    # sys.path and a project file named like any module runs on the host.
    cmd = [sys.executable, "-P", "-m", "agent.main", "index", "--watch"]
    if getattr(args, "languages", None):
        cmd += ["--languages", args.languages]

    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "a") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=config.tools.working_dir,
            stdout=log_fh,
            stderr=log_fh,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid))
    console.print(f"[green]Index daemon started[/green] (pid {proc.pid})")
    console.print(f"  Log:  {log_file}")
    console.print(f"  Stop: agent index --stop")
    console.print(f"  [dim]Note: only one writer should index at a time.[/dim]")


def cmd_index_daemon_stop(args, config):
    import os
    from rich.console import Console

    console = Console()
    pid_file = _daemon_pid_file(config)
    pid = _read_daemon_pid(config)

    if pid is None:
        console.print("No daemon PID file found — daemon not running.")
        return

    if not _daemon_running(pid):
        console.print(f"[yellow]Daemon (pid {pid}) not running. Removing stale PID file.[/yellow]")
        pid_file.unlink(missing_ok=True)
        return

    try:
        os.kill(pid, 15)  # SIGTERM
    except ProcessLookupError:
        console.print(f"[yellow]Daemon (pid {pid}) already gone.[/yellow]")
    except Exception as e:
        console.print(f"[red]Failed to stop daemon: {e}[/red]")
        return

    # Wait up to 5 seconds for it to exit.
    import time
    for _ in range(10):
        time.sleep(0.5)
        if not _daemon_running(pid):
            break

    pid_file.unlink(missing_ok=True)
    console.print(f"[green]Index daemon stopped[/green] (pid {pid})")


def _daemon_watch_entry(config, languages=None, exclude=None):
    """Entry point for the detached daemon process.

    Installs a SIGTERM handler so the watchdog loop shuts down cleanly,
    writes the PID file, then delegates to _watch_and_reindex().
    """
    import os
    import signal
    from rich.console import Console

    pid_file = _daemon_pid_file(config)
    pid_file.write_text(str(os.getpid()))

    # Convert SIGTERM to KeyboardInterrupt so the watchdog loop catches it.
    def _sigterm(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sigterm)

    console = Console(stderr=True)
    try:
        _watch_and_reindex(config, console, languages=languages, exclude=exclude)
    finally:
        pid_file.unlink(missing_ok=True)


def cmd_index_stats(args, config):
    from agent.rag.store import VectorStore
    from agent.rag.indexer import pending_files
    from agent.tools.rules import load_rules
    from rich.console import Console
    import datetime as _dt

    store = VectorStore(config.rag)
    stats = store.stats()

    load_rules(config.tools.working_dir)
    pending = pending_files(root=config.tools.working_dir, store=store, cfg=config.rag)
    store.close()

    archive = _open_archive(config)
    astats = archive.stats()
    archive.close()

    console = Console()
    console.print("[bold]Index stats:[/bold]")
    console.print(f"  Files indexed: {stats['files']} / {pending['total']} on disk")
    if pending['pending']:
        console.print(f"  [yellow]Pending:  {pending['pending']} file(s) not yet indexed[/yellow]")
        if getattr(args, "list_pending", False):
            for p in pending["paths"]:
                console.print(f"    [dim]- {p}[/dim]")
    else:
        console.print("  [green]Index is up to date.[/green]")
    console.print(f"  Chunks: {stats['chunks']}")
    idx_model = stats.get("embedding_model")
    if idx_model:
        cur_model = config.embeddings.model
        if cur_model and cur_model != idx_model:
            console.print(
                f"  [yellow]Embedder: {idx_model} (index) ≠ {cur_model} (config) — "
                f"re-apply embeddings with `agent index --reembed`[/yellow]"
            )
        else:
            console.print(f"  Embedder: {idx_model}")
    console.print(f"  DB:     {config.rag.db_path}")
    console.print("[bold]Archive stats:[/bold]")
    console.print(f"  Files:  {astats['files']}")
    console.print(f"  Chunks: {astats['chunks']}")
    console.print(f"  DB:     {config.rag.archive_db_path}")
    console.print(f"  TTL:    {config.rag.archive_ttl_days} days" + (" (disabled)" if config.rag.archive_ttl_days <= 0 else ""))
    oldest = astats.get("oldest_archived_at")
    if oldest:
        ts = _dt.datetime.fromtimestamp(oldest).isoformat(timespec="seconds")
        console.print(f"  Oldest: {ts}")

    daemon_pid = _read_daemon_pid(config)
    if daemon_pid is not None and _daemon_running(daemon_pid):
        console.print(f"[bold]Daemon:[/bold] [green]running[/green] (pid {daemon_pid})")
        console.print(f"  Log: {_daemon_log_file(config)}")
    else:
        if daemon_pid is not None:
            _daemon_pid_file(config).unlink(missing_ok=True)
        console.print("[bold]Daemon:[/bold] not running  (start with [bold]agent index --daemon[/bold])")


def cmd_index_check(args, config) -> int:
    """`agent index --check [--fix]` — exit 0 clean, 1 defects remain."""
    from agent.rag import health
    from agent.rag.store import VectorStore
    from agent.tools.rules import load_rules

    load_rules(config.tools.working_dir)
    store = VectorStore(config.rag)
    try:
        model = getattr(config.embeddings, "model", "") or ""
        h = health.check(store, config.tools.working_dir, embed_model=model, files=True, cfg=config.rag)
        print(health.summary(h))
        if getattr(args, "fix", False) and h["defects"]:
            archive = _open_archive(config)
            try:
                done = health.fix(store, config.tools.working_dir, archive)
            finally:
                archive.close()
            parts = ", ".join(f"{k}={v}" for k, v in done.items() if v)
            print("fixed: " + (parts or "nothing"))
            h = health.check(store, config.tools.working_dir, embed_model=model, cfg=config.rag)
            for d in h["defects"]:
                print(f"still: {d}")
        return 1 if h["defects"] else 0
    finally:
        store.close()
