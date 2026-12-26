"""Sandboxed command runner.

Prefers bubblewrap (bwrap) on Linux. Falls back to firejail when bwrap is
absent. Both backends provide:

* filesystem view bounded by the project root (read-only host system),
* no network by default (toggleable per-call),
* scrubbed environment,
* resource limits (rlimit) applied in the child via a preexec hook.

Host exec ("none") is allowed only when ``security.require_sandbox`` is
False. It bypasses isolation entirely — use only on dev machines that
can't install a backend.
"""
from __future__ import annotations

import ctypes
import errno
import fnmatch
import logging
import os
import resource
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import audit, inflight, mask_scan, policy, seccomp_filter

logger = logging.getLogger(__name__)


class SandboxUnavailable(RuntimeError):
    """No suitable sandbox backend is installed."""


class NetworkRefused(SandboxUnavailable):
    """The command asked for network and cannot get an isolated one."""


class SeccompUnavailable(SandboxUnavailable):
    """bwrap works but the syscall filter for it cannot be built."""


class SandboxMaskIncomplete(SandboxUnavailable):
    """The secret-mask / write-deny scan could not cover the whole tree.

    Subclasses SandboxUnavailable so every caller that already refuses to run
    without isolation refuses this too: a partial scan means some `.env` is
    readable by the shell, or some policy file writable by it, with no visible
    sign that the protection stopped applying.
    """


@dataclass
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    duration_ms: int
    backend: str
    timed_out: bool = False

    def as_dict(self) -> dict:
        return {
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "duration_ms": self.duration_ms,
            "backend": self.backend,
            "timed_out": self.timed_out,
        }


_BACKEND: str | None = None
_DEGRADED_WARNING_SHOWN: bool = False


def _probe_backend(name: str) -> bool:
    """Run a trivial command through *name* to confirm it actually works here.

    Bwrap/firejail can be installed yet unusable (nested sandbox, kernel
    without unprivileged userns, AppArmor policy). Probe once per process.
    """
    try:
        if name == "bwrap":
            argv = [
                "bwrap", "--die-with-parent", "--unshare-user",
                "--unshare-pid", "--unshare-net",
                "--ro-bind", "/usr", "/usr",
                "--symlink", "usr/bin", "/bin",
                "--symlink", "usr/lib", "/lib",
                "--symlink", "usr/lib64", "/lib64",
                "--", "/bin/true",
            ]
        elif name == "firejail":
            argv = ["firejail", "--quiet", "--noprofile", "--net=none", "--", "/bin/true"]
        else:
            # Unknown name: nothing is run, so nothing is confirmed. Returning
            # True here let a bogus security.sandbox_backend value (any binary
            # on PATH, e.g. "sh") pass select_backend() and fall through to
            # run()'s host-exec branch — silently bypassing require_sandbox.
            return False
        r = subprocess.run(argv, capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


def select_backend() -> str:
    """Return the sandbox backend to use, honoring config preference and
    availability. Memoized after first call.
    """
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    pref = policy.get().cfg.sandbox_backend
    if pref == "none":
        _BACKEND = "none"
        return _BACKEND
    candidates = ["bwrap", "firejail"] if pref == "auto" else [pref]
    for c in candidates:
        if not shutil.which(c):
            continue
        if _probe_backend(c):
            _BACKEND = c
            if c == "firejail":
                logger.warning(
                    "Sandbox backend: firejail selected. "
                    "Note: curated seccomp blocklist (_BLOCKED_SYSCALLS) is NOT applied "
                    "on the firejail path — firejail uses its own generic seccomp filter. "
                    "Prefer bwrap for full syscall coverage."
                )
            return _BACKEND
        logger.warning("Sandbox backend %s present but non-functional here", c)
    if policy.get().cfg.require_sandbox:
        raise SandboxUnavailable(
            f"No sandbox backend available (tried {candidates}). "
            "Install bubblewrap or firejail, or set "
            "security.require_sandbox=false to allow host exec."
        )
    _BACKEND = "none"
    _warn_degraded(candidates)
    return _BACKEND


# ── network namespace for network=True (TODO-4 item 6) ────────────────────
# Without --unshare-net a networked command shares the host namespace: every
# 127.0.0.1 service (the HTTP UI, CUPS, dev servers), the host's own LAN-IP
# listeners and abstract unix sockets (X11 → keystroke injection) are in
# reach. pasta gives the command its own namespace with NATed outbound access
# instead. Measured here: internet + LAN gateway reachable; 127.0.0.1:8888,
# :631, own-IP :22 and the X11 abstract socket refused; ~150 ms per command.
_PASTA_DNS = "169.254.1.53"     # forwarded to the host's first nameserver
_PASTA_OK: bool | None = None
_PASTA_WARNED = False
_PASTA_PROBLEM = ""             # why the probe failed, for the refusal text
_REFUSALS_SHOWN: set[str] = set()
_RESOLV_CONF: Path | None = None


def visible_binary(name: str) -> bool:
    """Installed, and visible where it will run: the sandbox mounts /usr, the
    project and the agent's interpreter, not ~/.local/bin."""
    found = shutil.which(name)
    if not found:
        return False
    if not policy.is_configured():
        return True
    root = policy.get().root
    visible = [Path("/usr"), Path("/bin"), root, *map(Path, _interpreter_paths(root))]
    return any(v in Path(found).parents for v in visible)


def run_helper(argv: list[str], *, timeout: int, stdin: str | None = None) -> RunResult:
    """Run a helper program (rg, patch) on project data for a host-side tool: in
    the sandbox, or directly when no security policy is set up (library use)."""
    if policy.is_configured():
        return run(argv, timeout=timeout, stdin=stdin)
    try:
        p = subprocess.run(argv, timeout=timeout, capture_output=True,
                           **({"input": stdin.encode("utf-8")} if stdin is not None
                              else {"stdin": subprocess.DEVNULL}))
    except subprocess.TimeoutExpired:
        return RunResult(-signal.SIGKILL, "", "", timeout * 1000, "none", timed_out=True)
    return RunResult(p.returncode, p.stdout.decode("utf-8", "replace"),
                     p.stderr.decode("utf-8", "replace"), 0, "none")


def _pasta_argv(host_ports: tuple[int, ...] = ()) -> list[str]:
    """*host_ports*: TCP ports on the namespace's loopback forwarded to the
    host's loopback — only for operator-configured endpoints (a local
    SearXNG), never for anything the model chose."""
    out_tcp = [a for p in host_ports for a in ("-T", str(int(p)))] or ["-T", "none"]
    return ["pasta", "--config-net", "--quiet",
            # gateway address is the real gateway, not the host's loopback
            "--no-map-gw",
            # no inbound forwarding; outbound to the host only as listed
            "-t", "none", "-u", "none", *out_tcp, "-U", "none",
            "--dns-forward", _PASTA_DNS]


# A networked command must not outlive a killed host. bwrap dies with its parent,
# but that is pasta, and pasta's own death signal cannot be relied on: the kernel
# drops it when the process changes credentials, which depends on the pasta build
# and the distribution's AppArmor profile (seen on Ubuntu 26.04). So a shell leads
# the process group and holds the read end of a pipe whose only write end is in
# the host process; end of file there means the host is gone.
_LIFELINE_SH = (
    # By number from here on: dash gives a background command /dev/null as stdin and
    # takes one-digit descriptors only.
    'exec 4<"/proc/self/fd/$1" 3<&0; shift; '
    '"$@" <&3 3<&- 4<&- & cmd=$!; '
    '{ read -r _ <&4; kill -KILL -$$; } 3<&- >/dev/null 2>&1 & dog=$!; '
    'exec 3<&- 4<&-; wait $cmd; rc=$?; kill -KILL $dog; exit $rc'
)


def _with_lifeline(argv: list[str], fd: int) -> list[str]:
    return ["/bin/sh", "-c", _LIFELINE_SH, "sandbox", str(fd), *argv]


def _pasta_usable() -> bool:
    global _PASTA_OK, _PASTA_PROBLEM
    if _PASTA_OK is None:
        if not shutil.which("pasta"):
            return False        # not cached: installing it needs no restart
        _PASTA_OK = False
        try:
            r = subprocess.run(_pasta_argv() + ["--", "/bin/true"],
                               capture_output=True, timeout=10)
            _PASTA_OK = r.returncode == 0
            if not _PASTA_OK:
                _PASTA_PROBLEM = (r.stderr.decode("utf-8", "replace").strip()[:200]
                                  or f"exit code {r.returncode}")
        except Exception as e:
            _PASTA_PROBLEM = str(e)[:200]
        if not _PASTA_OK:
            logger.warning("pasta present but not functional: %s", _PASTA_PROBLEM)
    return _PASTA_OK


def network_refusal(backend: str | None = None) -> str | None:
    """Why a networked command would be refused now, and who can change that;
    None when it would run."""
    if not policy.is_configured():
        return None
    mode = getattr(policy.get().cfg, "network_isolation", "netns")
    if mode in ("auto", "host"):
        return None
    if backend is None:
        try:
            backend = select_backend()
        except SandboxUnavailable:
            return None         # nothing runs at all; that error says so itself
    if backend == "bwrap":
        if _pasta_usable():
            return None
        if shutil.which("pasta"):
            why = f"`pasta` is installed but does not work here: {_PASTA_PROBLEM}"
            fix = "fix `pasta`, then restart the agent"
        else:
            why = "the program `pasta` is not installed"
            fix = ("install the package `passt` (Debian/Ubuntu: sudo apt install passt | "
                   "Fedora: sudo dnf install passt | Arch: sudo pacman -S passt); "
                   "no restart needed")
    elif backend == "firejail":
        why = "the firejail backend cannot isolate the network"
        fix = "install the packages `bubblewrap` and `passt`, then restart the agent"
    else:
        return None             # backend "none": the user turned isolation off
    return (
        "Network refused: this command asked for network access, but " + why + ". "
        "Without it the command would share the host's network and reach services on "
        "127.0.0.1, so it was not run. Commands that do not ask for network still work.\n"
        "Who can change this: only the user of this machine, outside the agent. Either "
        + fix + "; or accept the shared host network by setting "
        "security.network_isolation = \"host\" in the user config (~/.config/agent/) and "
        "restarting the agent. The agent cannot change it and a project config cannot loosen "
        "it: do not retry or work around it, tell the user.")


def _seccomp_required() -> bool:
    """require_sandbox = false already accepts running with no sandbox at all."""
    cfg = policy.get().cfg
    return bool(getattr(cfg, "require_seccomp", True) and getattr(cfg, "require_sandbox", True))


def _seccomp_refusal() -> str:
    return (
        f"Command refused: the sandbox cannot filter system calls — {seccomp_filter.problem}. "
        "Without the filter a command could reach kernel interfaces that sandbox escapes are "
        "built on, so nothing was run. This applies to every sandboxed command, web tools "
        "included.\n"
        "Who can change this: only the user of this machine, outside the agent. Either "
        "install or update libseccomp (Debian/Ubuntu: sudo apt install libseccomp2 | "
        "Fedora: sudo dnf install libseccomp | Arch: sudo pacman -S libseccomp); no restart "
        "needed; or accept running without the filter by setting "
        "security.require_seccomp = false in the user config (~/.config/agent/) and "
        "restarting the agent. The agent cannot change it and a project config cannot loosen "
        "it: do not retry or work around it, tell the user.")


def _seccomp_fd() -> int | None:
    """Compiled syscall filter for bwrap; None only where the user accepted
    running without one."""
    fd = seccomp_filter.build_filter_fd()
    if fd is None and _seccomp_required():
        refusal = _seccomp_refusal()
        audit.record("run.seccomp_refused", problem=seccomp_filter.problem)
        _tell_user("seccomp", refusal)
        raise SeccompUnavailable(refusal)
    return fd


def _tell_user(kind: str, text: str) -> None:
    """Once per kind and process, on the user's screen: the model may not
    relay it."""
    if kind in _REFUSALS_SHOWN:
        return
    _REFUSALS_SHOWN.add(kind)
    from agent import ui_notice
    ui_notice.emit(text)


def _netns_resolv_conf() -> Path:
    """Host-private resolv.conf pointing at pasta's DNS forward address.

    The host one usually names 127.0.0.53 (systemd-resolved), which inside the
    namespace is the namespace's own, empty loopback.
    """
    global _RESOLV_CONF
    if _RESOLV_CONF is None or not _RESOLV_CONF.is_file():
        import tempfile
        fd, path = tempfile.mkstemp(prefix="agent-resolv-", suffix=".conf")
        with os.fdopen(fd, "w") as f:
            f.write(f"nameserver {_PASTA_DNS}\n")
        _RESOLV_CONF = Path(path)
    return _RESOLV_CONF


def _use_netns(network: bool, backend: str) -> bool:
    """Whether this networked bwrap command gets its own namespace via pasta."""
    global _PASTA_WARNED
    if not network:
        return False
    refusal = network_refusal(backend)
    if refusal is not None:
        audit.record("run.network_refused", backend=backend)
        _tell_user("network", refusal)
        raise NetworkRefused(refusal)
    if (backend != "bwrap"
            or getattr(policy.get().cfg, "network_isolation", "netns") == "host"):
        return False
    if _pasta_usable():
        return True
    if not _PASTA_WARNED:
        _PASTA_WARNED = True
        logger.warning(
            "sandbox: network=on shares the HOST network namespace (no pasta): "
            "host loopback services and abstract sockets are reachable. Install "
            "passt, or set security.network_isolation = \"host\" to silence this.")
    return False


def _warn_degraded(tried: list[str]) -> None:
    global _DEGRADED_WARNING_SHOWN
    if _DEGRADED_WARNING_SHOWN:
        return
    _DEGRADED_WARNING_SHOWN = True
    # Goes to the active UI (browser included) and the log; falls back to
    # stderr when no UI is attached. See agent/ui_notice.py.
    from agent import ui_notice
    ui_notice.emit(
        "WARNING: No sandbox backend found (tried: " + ", ".join(tried) + ").\n"
        "  Running on HOST with no filesystem isolation (require_sandbox=false).\n"
        "  Install bubblewrap (bwrap) or firejail for full sandboxing.\n"
        "  To re-enable the safety default, remove require_sandbox override from\n"
        "    agent.toml [security] (default is require_sandbox = true).",
        error=True,
    )


_LIBC = ctypes.CDLL(None)       # before any fork: preexec_fn must not import
_PR_SET_PDEATHSIG = 1


def _rlimit_preexec(sandbox_backend: str = "none", cpu_seconds: int | None = None) -> None:
    cfg = policy.get().cfg
    # Wall-clock is enforced by the parent (SIGKILL after timeout).
    # CPU limit via rlimit; hit it and the kernel sends SIGKILL.
    cpu = cpu_seconds or cfg.cpu_seconds
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    except (ValueError, OSError):
        pass
    try:
        # RLIMIT_DATA (heap/anonymous memory), not RLIMIT_AS (address space):
        # V8 reserves >1 GB of *virtual* memory for its code range at startup,
        # so an AS cap killed every node/npx call with "Failed to reserve
        # virtual memory for CodeRange" no matter how little it really used.
        # Measured at 1 GB: node runs, a 2 GB allocation is still refused and a
        # node heap bomb still dies.
        mem = cfg.rss_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_DATA, (mem, mem))
    except (ValueError, OSError):
        pass
    # RLIMIT_NPROC is per-UID, not per-process: applying it to the sandbox
    # launcher (bwrap/firejail) counts ALL processes of the user, so
    # unshare(CLONE_NEWPID) returns EAGAIN and the sandbox never starts.
    # The sandboxed child is already bounded by its own PID namespace and
    # cgroup. Only limit nproc for host exec.
    if sandbox_backend == "none":
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (cfg.nproc, cfg.nproc))
        except (ValueError, OSError):
            pass
    try:
        fsize = cfg.fsize_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (cfg.nofile, cfg.nofile))
    except (ValueError, OSError):
        pass
    # Die with the host process. bwrap does (--die-with-parent), but its parent
    # is pasta for a networked command, and pasta outlived a killed host with
    # the whole sandbox still running under it.
    _LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    # Detach from the parent's controlling terminal so stray input doesn't
    # reach the child and Ctrl-C at the TUI can't be hijacked.
    try:
        os.setsid()
    except OSError:
        pass


# Paths (root-relative) to mount read-only inside the sandbox so a hostile
# agent cannot overwrite them via shell argv even when root is writable.
def _protected_paths() -> tuple[str, ...]:
    """Root-relative paths bound read-only inside the sandbox.

    Read from `path_policy`, not restated here: a shell that can overwrite a
    file the fs gate refuses to write is the same hole either way, and two
    hand-maintained lists is how that hole opens.
    """
    from . import path_policy
    pol = policy.get()
    # `.agent` is on the list as another project's directory; our own has its
    # own bind (_agent_dir_ro) with the scratch writable on top.
    return tuple(n for n in path_policy.project_readonly_names()
                 if pol.root / n != pol.agent_dir)


def _guarded_root_names(root: Path) -> set[str]:
    """Which _protected_paths() names exist at *root* right now.

    The read-only bind for these is `--ro-bind-try`: a name that does not exist
    has no mountpoint, so the sandboxed shell can create it — `agent.yaml`
    (project config: MCP servers, hooks, `$goal` run on the host), `.agent.config`
    (`[edit] post_check_cmd` runs on the host), `.claude/settings.json` (another
    agent's hooks), `.git/config`. Snapshot before, sweep after (_sweep_created).
    """
    return {n for n in _protected_paths() if os.path.lexists(root / n)}


def _sweep_created(root: Path, before: set[str], ours=None) -> list[str]:
    """Quarantine protected root names a command created; return notes.

    *ours*: set by inflight.recover, which sweeps for a process that died in the
    middle of a command — a predicate for paths that command can have made.

    Moved, not deleted, to `<agent_dir>/quarantine/sandbox/` — the sandbox
    cannot write there (the agent dir is read-only inside it), and a user who
    really meant it can move the file back.
    """
    notes: list[str] = []
    created = [n for n in _protected_paths()
               if n not in before and os.path.lexists(root / n)
               and (ours is None or ours(root / n))]
    if not created:
        return notes
    qdir = policy.get().agent_dir / "quarantine" / "sandbox"
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for n in created:
        src = root / n
        dst = qdir / f"{stamp}-{os.getpid()}-{n.lstrip('.') or n}"
        try:
            qdir.mkdir(parents=True, exist_ok=True)
            os.rename(src, dst)
            notes.append(f"[sandbox] refused: command created protected path {n!r} "
                         f"— moved to {dst}")
        except OSError as e:
            notes.append(f"[sandbox] WARNING: command created protected path {n!r} "
                         f"and it could not be quarantined: {e}")
        if ours is None:        # recover() reports the notes itself
            logger.warning("sandbox: command created protected %s — %s", src, notes[-1])
            audit.record("run.protected_created", path=str(src), note=notes[-1])
    return notes


def _deny_snapshot(paths: list[Path]) -> dict[Path, tuple[int, int]]:
    """(st_dev, st_ino) per write-deny path — identity, not content."""
    out: dict[Path, tuple[int, int]] = {}
    for p in paths:
        try:
            st = os.lstat(p)
        except OSError:
            continue
        out[p] = (st.st_dev, st.st_ino)
    return out


def _sweep_replaced(root: Path, before: dict[Path, tuple[int, int]], ours=None) -> list[str]:
    """Quarantine write-deny paths a command created or replaced anywhere in
    the tree; return notes.

    A read-only bind sticks to the dentry, not the path: renaming a parent
    (`mv sub sub_old && git init sub`) leaves the bind on `sub_old/.git` and a
    fresh, writable `sub/.git` at the old path — whose config a plain host
    `git status` in the superproject then executes (core.fsmonitor). Walks the
    write-deny set again after the command; any match that is new, or whose
    inode changed, goes to quarantine. _sweep_created covers the root names.
    """
    try:
        after = _deny_snapshot(_write_deny_paths(root) + _grant_overlays(root)[0])
    except Exception as e:     # incomplete scan, unreadable tree
        if ours is not None:
            raise               # recover() keeps the record for another try
        logger.warning("sandbox: post-command write-deny sweep failed: %s", e)
        return [f"[sandbox] WARNING: post-command sweep of protected paths failed: {e}"]
    # The agent dir is written by the host itself while the command runs
    # (audit log, session record), and is a mountpoint inside the sandbox, so
    # it cannot be renamed away from its bind. Its contents are not swept.
    agent_dir = policy.get().agent_dir
    suspect = sorted(p for p, ident in after.items()
                     if before.get(p) != ident and not _under_root(p, agent_dir)
                     and (ours is None or ours(p)))
    # A nested hit under a quarantined directory moves with it.
    suspect = [p for p in suspect if not any(q in p.parents for q in suspect)]
    notes: list[str] = []
    if not suspect:
        return notes
    qdir = policy.get().agent_dir / "quarantine" / "sandbox"
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for i, src in enumerate(suspect):
        rel = os.path.relpath(src, root)
        dst = qdir / f"{stamp}-{os.getpid()}-{i}-{rel.replace(os.sep, '__').lstrip('._')}"
        try:
            qdir.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(src, dst)
            except OSError as e:
                if e.errno != errno.EXDEV:      # a grant on another filesystem
                    raise
                shutil.move(src, dst)
            notes.append(f"[sandbox] refused: command created or replaced protected "
                         f"path {rel!r} — moved to {dst}")
        except OSError as e:
            notes.append(f"[sandbox] WARNING: command created or replaced protected "
                         f"path {rel!r} and it could not be quarantined: {e}")
        if ours is None:
            logger.warning("sandbox: %s", notes[-1])
            audit.record("run.protected_replaced", path=str(src), note=notes[-1])
    return notes


def _own_interpreter_under_root(root: Path) -> Path | None:
    """The running interpreter's prefix when it lives inside the project.

    Self-hosting: the agent runs from `<root>/.venv`. That tree is covered by
    the read-write root bind, so a sandboxed command could drop a `.pth` into
    site-packages or replace `bin/python` — code the host runs at the next
    start. Bound read-only on top of the root bind.
    """
    prefix = Path(sys.prefix).resolve()
    if prefix != root and root in prefix.parents and prefix.is_dir():
        return prefix
    return None


def _truncated(partial, root: Path, globs: list[str], why: str):
    """Handle a scan that ran out of budget before covering the tree.

    The limits bound how long this walk can take — it runs for every command
    — and how many binds bwrap can take, but a truncated walk silently stops
    masking the secrets and stops binding the policy files read-only, and
    nothing downstream can tell that from "the tree really has no more
    matches". A shell command is not worth running under a protection that
    quietly lapsed.

    Default: fail closed. Users with large trees can opt in to fail-open via
    `mask_scan_fail_open = true`, which returns partial results with a
    warning instead of refusing the command.
    """
    if policy.get().cfg.mask_scan_fail_open:
        logger.warning(
            "sandbox: scan incomplete under %s — %s past that point were not "
            "masked or made read-only (files matching %s). "
            "Command running with partial protection "
            "(security.mask_scan_fail_open is on).",
            root, why, ", ".join(globs),
        )
        return partial
    raise SandboxMaskIncomplete(
        f"Sandbox protection incomplete: the path-glob {why} under {root}, so "
        f"files matching {', '.join(globs)} past that point were not masked or "
        "made read-only. Refusing to run a command with the protection half "
        "applied. Fix by raising security.mask_scan_timeout_s or "
        "security.mask_scan_max_matches (at most "
        f"{mask_scan.MAX_MATCHES_CEILING}: bwrap's argument limit), trimming the "
        "tree (.git/.venv/node_modules/__pycache__ are already skipped), "
        "narrowing security.read_deny_globs / write_deny_globs, or set "
        "security.mask_scan_fail_open = true to accept the gap. /sandbox shows "
        "what the last scan cost."
    )


# Pruned elsewhere (indexer, grep) but walked here: build output is small and
# is exactly where a copied `.env` lands — `cat build/.env` read it unmasked
# while the fs gate refused the same file. Dependency trees (.venv,
# node_modules) stay pruned: tens of thousands of files per command, and not
# where the user's own secrets live.
_WALKED_DESPITE_PRUNE = frozenset({"build", "dist", "graphify-out"})


def _scan(root: Path, sets: dict[str, tuple[list[str], list[Path]]],
          match_absolute: bool = False) -> dict[str, list[Path]]:
    """Walk *root* once for every glob set — see mask_scan.scan.

    The limits are read from the live config on every call, never captured,
    so changing them at runtime applies to the next command.
    """
    pol = policy.get()
    cfg = pol.cfg
    # The agent directory is pruned as "large and churns" — except when the
    # whole-directory read-only bind is off, because then the only thing
    # keeping a shell out of `path_grants.json` is a per-file bind, and a
    # pruned directory produces no per-file binds.
    pruned = set(mask_scan.prune_dirs()) - _WALKED_DESPITE_PRUNE
    if _agent_dir_ro(pol, root) is None:
        pruned.discard(pol.agent_dir.name)
    result = mask_scan.scan(
        root, sets, prune=pruned,
        # write-deny binds whole directories too: a nested `.git` holds a
        # config that git (the user's, or host git tools) executes from.
        dir_sets={"write_deny"},
        timeout_s=mask_scan.effective_timeout(
            getattr(cfg, "mask_scan_timeout_s", mask_scan.DEFAULT_TIMEOUT_S)),
        max_matches=mask_scan.effective_max_matches(
            getattr(cfg, "mask_scan_max_matches", mask_scan.DEFAULT_MAX_MATCHES)),
        match_absolute=match_absolute,
        # `.agent` matches as another project's directory. Ours must be walked:
        # with the whole-directory bind off, its files are bound one by one.
        never_match={str(pol.agent_dir)},
    )
    if result.stats.incomplete:
        globs = [g for set_globs, _ in sets.values() for g in set_globs]
        _truncated(result.matches, root, globs, result.stats.incomplete)
    return result.matches


def _policy_forbids(p: Path, access) -> bool:
    """True when path_policy gives *p* less than *access*, unless a grant
    names *p* itself — the same exception the fs gate makes."""
    from . import path_grants, path_policy
    exact = next((path_policy.mode_to_access(g.mode) for g in path_grants.get_all()
                  if g.state == "granted" and g.path == p), None)
    return path_policy.max_access(p, exact_ceiling=exact).max < access


def _confirm(matched: list[Path], root: Path, configured: list[str], access) -> list[Path]:
    """Matches of a configured glob, plus those path_policy confirms."""
    def hit(p: Path) -> bool:
        rel = str(p.relative_to(root))
        return any(fnmatch.fnmatch(p.name, g) or fnmatch.fnmatch(rel, g)
                   for g in configured)
    return [p for p in matched if hit(p) or _policy_forbids(p, access)]


# Secret masks of read-only grants: {(path, globs): (scanned at, matches)}.
# The sandbox cannot change such a tree, and toolchains (~/.rustup) are large.
_RO_GRANT_TTL_S = 60.0
_ro_grant_cache: dict[tuple, tuple[float, list[Path]]] = {}


def _external_grants(root: Path) -> list:
    """Granted paths outside *root*, outermost first: a later bind covers an
    earlier one, so the most specific grant has to come last — as it wins in
    path_grants.grant_for."""
    from . import path_grants
    return sorted((g for g in path_grants.get_all()
                   if g.state == "granted" and not _under_root(g.path, root)),
                  key=lambda g: len(g.path.parts))


def _grant_overlays(root: Path) -> tuple[list[Path], list[Path]]:
    """(write-deny paths, secret masks) inside granted directories.

    A grant says "you may work here", not "its secrets and git hooks are fair
    game": the fs gate judges a granted path by the same rules as the project,
    so the shell must be too. Otherwise a rw grant of another checkout is host
    code execution through its `.git/config`.
    """
    from . import fs as _fs
    from . import path_policy as _pp
    cfg = policy.get().cfg
    none, ro = _pp.scan_globs(external=True)
    secret = _fs._DEFAULT_READ_DENY_GLOBS if cfg.read_deny_globs is None else cfg.read_deny_globs
    wdeny = _fs._DEFAULT_WRITE_DENY_GLOBS if cfg.write_deny_globs is None else cfg.write_deny_globs
    # The interpreter is bound read-only over any grant; masking its bundled
    # CA file (*.pem) would only break TLS.
    skip = [root, *map(Path, _interpreter_paths(root))]
    deny: list[Path] = []
    masks: list[Path] = []
    seen: list = []
    for g in _external_grants(root):
        if not g.path.is_dir():
            continue
        if any(s.mode == g.mode and _under_root(g.path, s.path) for s in seen):
            continue            # covered by the walk of the outer grant
        seen.append(g)
        key = (g.path, tuple(secret))
        cached = _ro_grant_cache.get(key)
        if g.mode == "ro" and cached and time.monotonic() - cached[0] < _RO_GRANT_TTL_S:
            masks += cached[1]
            continue
        sets = {"secret": ([*secret, *none], skip)}
        if g.mode == "rw" and wdeny:
            sets["write_deny"] = ([*wdeny, *ro], skip)
        found = _scan(g.path, sets, match_absolute=True)
        m = [p for p in _confirm(found["secret"], g.path, secret, _pp.Access.LIST)
             # the public CA bundle matches *.pem; without it a granted
             # toolchain's TLS stops working
             if p.parts[-2:] != ("certifi", "cacert.pem")]
        if g.mode == "ro":
            _ro_grant_cache[key] = (time.monotonic(), m)
        masks += m
        deny += _confirm(found.get("write_deny", []), g.path, wdeny, _pp.Access.WRITE)
    return list(dict.fromkeys(deny)), list(dict.fromkeys(masks))


def _is_secret_path(p: Path, base: Path) -> bool:
    """Would *p* be masked, judged by its name alone (it need not exist)?"""
    from . import fs as _fs
    from . import path_policy as _pp
    globs = policy.get().cfg.read_deny_globs
    if globs is None:
        globs = _fs._DEFAULT_READ_DENY_GLOBS
    rel = str(p.relative_to(base))
    return (any(fnmatch.fnmatch(p.name, g) or fnmatch.fnmatch(rel, g) for g in globs)
            or _pp.max_access(p).max < _pp.Access.LIST)


def _pinned_dirs(secrets: list[Path], root: Path) -> list[Path]:
    """Directories whose name is what makes a file in them a secret.

    `.aws/credentials` is masked because of where it lies: after `mv .aws x`
    the next command's scan no longer recognises `x/credentials` and shows it.
    Mounting such a directory onto itself makes the kernel refuse to rename or
    remove it (EBUSY). Only writable places need it.
    """
    grants = _external_grants(root)
    named: dict[tuple[Path, str], bool] = {}
    out: dict[Path, None] = {}
    for p in secrets:
        if _under_root(p, root):
            base = root
        else:
            grant = next((g for g in reversed(grants) if _under_root(p, g.path)), None)
            if grant is None or grant.mode != "rw" or grant.path == p:
                continue
            base = grant.path
        if (base, p.name) not in named:
            named[base, p.name] = _is_secret_path(base / "_" / p.name, base)
        if named[base, p.name]:
            continue            # recognised by its own name wherever it goes
        parts = p.relative_to(base).parts
        for i in range(len(parts) - 1):
            moved = base.joinpath(*parts[:i], "_", *parts[i + 1:])
            if not _is_secret_path(moved, base):
                out[base.joinpath(*parts[:i + 1])] = None
    return sorted(out, key=lambda d: len(d.parts))


def _all_overlays(root: Path) -> tuple[list[Path], list[Path]]:
    """Project and grant overlays for one command."""
    deny, masks = _sandbox_overlays(root)
    g_deny, g_masks = _grant_overlays(root)
    return deny + g_deny, masks + g_masks


def _sandbox_overlays(root: Path) -> tuple[list[Path], list[Path]]:
    """(write-deny paths, secret masks) for one command, from a single walk.

    Each used to walk the whole tree on its own, doubling the per-command cost.
    """
    plan = _write_deny_plan(root)
    sets = {"secret": _secret_mask_spec()}
    if plan is not None:
        sets["write_deny"] = (plan.file_globs, plan.skip_dirs)
    found = _scan(root, sets)
    deny = _write_deny_finish(plan, found["write_deny"], root) if plan is not None else []
    return deny, _confirm_secrets(found["secret"], root)


def _secret_mask_spec() -> tuple[list[str], list[Path]]:
    """(read-deny globs, directories not to walk) for the secret masks."""
    from . import fs as _fs

    pol = policy.get()
    globs = pol.cfg.read_deny_globs
    if globs is None:
        globs = _fs._DEFAULT_READ_DENY_GLOBS
    # The agent's own directory is not walked: it is app state, not project
    # secrets, and it holds the scratch that the sandbox mounts as /tmp. A few
    # test runs' tmp dirs there (plus one directory per session) pushed this
    # walk past its old 50 000-file cap, and then every command was refused.
    from . import path_policy
    return list(dict.fromkeys([*globs, *path_policy.scan_globs()[0]])), [pol.agent_dir]


def _confirm_secrets(matched: list[Path], root: Path) -> list[Path]:
    from . import fs as _fs
    from . import path_policy
    globs = policy.get().cfg.read_deny_globs
    if globs is None:
        globs = _fs._DEFAULT_READ_DENY_GLOBS
    return _confirm(matched, root, globs, path_policy.Access.LIST)


def _secret_mask_paths(root: Path) -> list[Path]:
    """Return concrete files under *root* matching the read-deny secret globs.

    The fs gate (fs._is_read_protected) blocks the agent's *Python* file tools
    from reading these, but the sandbox bind-mounts the project root read-write,
    so a shell `cat .env` would otherwise bypass that protection. We mask each
    matching file with /dev/null inside the sandbox to close the gap.
    """
    return _confirm_secrets(_scan(root, {"secret": _secret_mask_spec()})["secret"], root)


def _write_deny_paths(root: Path) -> list[Path]:
    """Concrete existing paths matching the fs gate's write-deny globs.

    See _write_deny_plan. A command gets these from _sandbox_overlays instead,
    which shares one walk with the secret masks.
    """
    plan = _write_deny_plan(root)
    if plan is None:
        return []
    found = _scan(root, {"write_deny": (plan.file_globs, plan.skip_dirs)})
    return _write_deny_finish(plan, found["write_deny"], root)


@dataclass
class _WriteDenyPlan:
    """The part of the write-deny set that is known without walking the tree."""
    dirs: list[Path]          # directory binds: `prefix/**` globs, `.agent/`
    file_globs: list[str]     # still to be matched by the walk
    skip_dirs: list[Path]     # subtrees a directory bind already covers
    covered: list[Path]
    configured: list[str]     # globs from the config, vs. those of path_policy
    protected: set[Path]
    scratch: Path


def _write_deny_plan(root: Path) -> "_WriteDenyPlan | None":
    """Concrete existing paths matching the fs gate's write-deny globs.

    The fs gate refuses writes to these, but only for the agent's *Python* file
    tools: the sandbox bind-mounts the project root read-write, so a shell write
    (`echo > .agent/path_grants.json`) bypasses the gate. We overlay each matching
    path read-only inside the sandbox so shell writes cannot rewrite the policy
    that binds the agent (grants, permissions, core prompt).

    A `prefix/**` glob collapses to one read-only bind of the directory: binding
    every checkpoint blob individually would blow up the bwrap argv. Paths already
    bound via _protected_paths() are skipped to avoid a duplicate mount target.
    """
    from . import fs as _fs

    pol = policy.get()
    globs = pol.cfg.write_deny_globs
    if globs is None:
        globs = _fs._DEFAULT_WRITE_DENY_GLOBS
    if not globs:
        return None
    # Same merge as the fs gate, or the shell keeps the write the gate refuses.
    globs = list(globs) + list(getattr(pol, "extra_write_deny", []))

    protected = {root / rel for rel in _protected_paths()}
    scratch = policy.get().scratch_dir()
    out: list[Path] = []
    file_globs: list[str] = []
    for g in globs:
        if g.endswith("/**"):
            base = root / g[:-3]
            # A missing directory used to be left unbound, which let the shell
            # create it and fill it: `.agent/compiled_prompts/` is read back as
            # the system prompt, `.agent/checkpoints/` as the record of edits.
            # security.preflight creates the whole set at startup (and refuses
            # to start when it cannot); this repeats it per command so a
            # directory deleted mid-session does not reopen the hole. "*" in
            # the prefix can't be created, so those fall through to the walk.
            # Only under the agent's own directory: `.git/**` and `.claude/**`
            # are in the deny set too, and materialising an empty `.git` would
            # break git for the user. Same rule as security.preflight.
            if (not base.exists() and "*" not in g[:-3]
                    and _under_root(base, pol.agent_dir)):
                try:
                    base.mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    logger.warning("write-deny: cannot create %s: %s", base, e)
            if base.is_dir():
                if base not in protected:
                    out.append(base)
            else:
                file_globs.append(g)
        else:
            file_globs.append(g)

    configured = list(file_globs)
    from . import path_policy
    file_globs += [g for g in path_policy.scan_globs()[1] if g not in configured]

    covered = [p for p in out]
    # `.agent/` is bound read-only as a whole when agent_dir_read_only is on
    # (_agent_dir_ro), which already covers every path under it — present or
    # not. Walking it again per file is not just redundant: one session
    # directory per run, each holding its own `memory.db` plus -wal/-shm, puts
    # the tree past the match cap within a few hundred sessions and _truncated
    # then refuses to run any command at all. Prune the subtree instead.
    skip_dirs: list[Path] = []
    ro_agent = _agent_dir_ro(pol, root)
    if ro_agent is not None:
        skip_dirs.append(ro_agent)
        covered.append(ro_agent)
        if ro_agent not in out:
            out.append(ro_agent)
    return _WriteDenyPlan(out, file_globs, skip_dirs, covered, configured, protected, scratch)


def _write_deny_finish(plan: _WriteDenyPlan, matched: list[Path], root: Path) -> list[Path]:
    """The plan's directory binds plus the walked matches they do not cover."""
    out = list(plan.dirs)
    from . import path_policy
    for p in _confirm(matched, root, plan.configured, path_policy.Access.WRITE):
        if p in plan.protected or any(d == p or d in p.parents for d in plan.covered):
            continue
        # Scratch is exempt for the same reason the fs gate exempts it
        # (fs._under_scratch): a temp file named agent.toml is not policy.
        if p == plan.scratch or plan.scratch in p.parents:
            continue
        out.append(p)
    return out


def write_protected_in_sandbox(path: Path, root: Path) -> bool:
    """True when *path* is read-only inside the sandbox.

    Coverage, not membership: `_write_deny_paths` returns a directory wherever
    one bind covers a whole subtree (`.agent/` itself when
    agent_dir_read_only is on, `.agent/checkpoints/` otherwise), so asking
    whether a particular file is protected means asking about its ancestors
    too.
    """
    path = Path(path)
    return any(
        d == path or d in path.parents for d in _write_deny_paths(root)
    )


def _interpreter_paths(root: Path) -> list[str]:
    """Dirs the sandbox must expose so a non-/usr Python can be exec'd.

    Tools (web_fetch, web_search) run ``sys.executable`` inside the sandbox.
    With a uv-managed or venv interpreter that binary lives outside both /usr
    and the project root, so bwrap failed with
    ``execvp ...: No such file or directory``.

    The whole symlink chain matters, not just the final target: a venv's
    ``bin/python`` points at a versioned-alias dir (``cpython-3.11-...`` ->
    ``cpython-3.11.15-...``) and the alias path must exist inside the sandbox
    too, or exec fails on the unresolvable hop. Paths under the project root
    are skipped — the rw root bind already covers them and a read-only
    re-bind would break writes.

    The paths returned are *outside* the root by design (the venv / base Python
    live there) and are bound read-only, so the sandbox can run the interpreter
    without gaining write access. The values come from sys.executable /
    sys.prefix — the trusted runtime, not attacker-controlled input — and /usr
    is already excluded below.
    """
    cands: set[str] = {sys.prefix, sys.base_prefix}
    hop = Path(sys.executable)
    for _ in range(16):
        cands.add(str(hop.parent.parent))
        if not hop.is_symlink():
            break
        target = Path(os.readlink(hop))
        hop = target if target.is_absolute() else (hop.parent / target)
    cands.add(str(Path(sys.executable).resolve().parent.parent))

    out: list[str] = []
    for c in sorted(cands):
        if not c or c == "/usr" or c.startswith("/usr/"):
            continue
        cp = Path(c)
        if cp == root or root in cp.parents:
            # Inside the project — already covered by the rw root bind.
            continue
        if cp.parent == cp or cp in root.parents:
            # "/" or an ancestor of the project root. Binding it read-only
            # would expose the whole host tree (or a parent dir) inside the
            # sandbox; secrets outside the project are not masked. Refuse.
            continue
        if not cp.exists():
            continue
        out.append(c)
    return out


def _interpreter_aliases(root: Path) -> list[tuple[str, str]]:
    """Symlinked dirs among `_interpreter_paths`, as (path, link text).

    bwrap follows a symlink *source*, but refuses a mount whose *destination*
    is already a symlink inside the sandbox ("Can't mount on symlink
    destination"). A read-only grant of the parent (e.g.
    ``~/.local/share/uv/python``) makes uv's alias dir exactly that, so every
    command failed. Only the real dir is bound; the alias is recreated with
    ``--symlink`` using the host link text, which bwrap accepts even when the
    identical link already exists via the grant.
    """
    out: list[tuple[str, str]] = []
    for c in _interpreter_paths(root):
        cp = Path(c)
        if cp.is_symlink():
            out.append((c, os.readlink(cp)))
    return out


def _under_root(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def _under_tmp(p: Path) -> bool:
    tmp = Path("/tmp")
    return p == tmp or tmp in p.parents


def _agent_dir_ro(pol, root: Path) -> Path | None:
    """The agent directory, when it should be bound read-only as a whole.

    Binding the individual protected files is not enough: a bind needs a
    mountpoint, so a file that does not exist yet — a `-wal`/`-shm` sidecar
    sqlite has just removed, a sealed `memory.db.enc`, tomorrow's state file —
    is the shell's to create. A read-only bind of the *directory* covers every
    path under it, present or not, because nothing can be created inside a
    read-only mount. The scratch is re-bound read-write on top; it is the one
    place under `.agent/` a command is meant to write.

    The host process is unaffected — the bind exists only inside the sandbox
    namespace — so the stores keep writing sqlite normally.
    """
    if not getattr(pol.cfg, "agent_dir_read_only", True):
        return None
    agent_dir = pol.agent_dir
    if not agent_dir.is_dir() or not _under_root(agent_dir, root):
        return None        # outside the sandbox view: nothing to bind
    return agent_dir


def _bwrap_argv(argv: list[str], *, cwd: Path, network: bool, seccomp_fd: int | None = None,
                overlays: tuple[list[Path], list[Path]] | None = None,
                netns: bool = False) -> list[str]:
    pol = policy.get()
    root = pol.root
    # /tmp: either the project scratch (persists across commands, visible to the
    # file tools) or a fresh tmpfs per command. Every run_argv is its own bwrap
    # process, so a tmpfs /tmp is discarded the moment the command ends — which
    # is why a model that stages a file in /tmp finds it gone on the next call.
    # A project that itself lives under /tmp is the exception: either mount over
    # /tmp would hide the project root, so it is set up before the root bind and
    # left as a plain tmpfs there.
    # A scratch that ensure_scratch cannot vouch for (a planted symlink: bwrap
    # would mount its target, not the scratch) is the other exception.
    scratch = pol.ensure_scratch()
    if (getattr(pol.cfg, "scratch_bind_tmp", True)
            and not _under_tmp(root) and scratch is not None):
        tmp_op = ["--bind", str(scratch), "/tmp"]
    else:
        tmp_op = ["--tmpfs", "/tmp"]
    a = [
        "bwrap",
        "--die-with-parent",
        # --new-session starts a new session keyring and detaches the controlling
        # terminal, which blocks TIOCSTI terminal-injection out of the sandbox.
        # It is a hardening flag, not an escape vector — keep it.
        "--new-session",
        "--unshare-user",
        "--unshare-ipc",
        "--unshare-pid",
        "--unshare-uts",
        "--unshare-cgroup-try",
        "--cap-drop", "ALL",
        # --proc mounts a fresh /proc for the new PID namespace (it shows only the
        # sandboxed processes, never the host's) and --dev mounts a minimal
        # private /dev (null/zero/full/random/urandom/tty only — never /dev/mem).
        # Both are required: without /proc the interpreter cannot start, without
        # /dev most programs fail on the first open of /dev/null.
        "--proc", "/proc",
        "--dev", "/dev",
        *tmp_op,
        "--tmpfs", "/run",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
        "--ro-bind-try", "/etc/ssl", "/etc/ssl",
        "--ro-bind-try", "/etc/ca-certificates", "/etc/ca-certificates",
        *(["--ro-bind", str(_netns_resolv_conf()), "/etc/resolv.conf"] if netns
          else ["--ro-bind-try", "/etc/resolv.conf", "/etc/resolv.conf"]),
        # User/name resolution: without passwd+group inside the jail, getpwuid()
        # fails, so `whoami` errors and OpenSSH aborts pre-connect with
        # "No user exists for uid N". hosts+nsswitch keep name lookups sane.
        # All world-readable; the MCP jail already binds the same set
        # (mcp/sandbox.py _ETC_FILES).
        "--ro-bind-try", "/etc/passwd", "/etc/passwd",
        "--ro-bind-try", "/etc/group", "/etc/group",
        "--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf",
        "--ro-bind-try", "/etc/hosts", "/etc/hosts",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/sbin", "/sbin",
        "--bind", str(root), str(root),
        "--chdir", str(cwd),
    ]
    # Bind external path grants into the sandbox. Grants inside the project
    # root are already visible (the root bind covers them); only external
    # grants need an explicit mount. ro grants get --ro-bind, rw get --bind.
    # Best-effort per grant, but never silent: a grant that vanishes from the
    # sandbox without a trace looks like a sandbox bug to the user.
    try:
        grants = _external_grants(root)
    except Exception:
        logger.warning("sandbox: path grants unreadable; none bound", exc_info=True)
        grants = []
    for g in grants:
        try:
            gp = g.path
            if not gp.exists():
                continue  # bwrap needs a real mountpoint
            if g.mode == "rw" and gp.is_char_device():
                # --bind mounts nodev: a granted /dev/video0 would be EACCES.
                a += ["--dev-bind", str(gp), str(gp)]
            elif g.mode == "rw":
                a += ["--bind", str(gp), str(gp)]
            else:
                a += ["--ro-bind", str(gp), str(gp)]
            if gp in root.parents:
                # That bind just covered the project; put it back on top.
                a += ["--bind", str(root), str(root)]
        except Exception:
            logger.warning("sandbox: grant %r not bound", getattr(g, "path", g),
                           exc_info=True)
    # [usb] devices: their current /dev nodes, looked up per command (replug
    # renumbers them). Same best-effort rule as grants.
    try:
        from agent.devices import usb as _usb
        for p in _usb.shared_nodes():
            a += ["--dev-bind", p, p]
    except Exception:
        logger.warning("usb: sandbox binds skipped", exc_info=True)
    deny_paths, secret_paths = overlays if overlays is not None else _all_overlays(root)
    # Before every read-only bind below, which must stay on top.
    pinned = _pinned_dirs(secret_paths, root)
    for p in pinned:
        a += ["--bind", str(p), str(p)]
    # Real dirs only, re-bound read-only even under a grant (an rw grant must
    # not make the interpreter writable); symlinked aliases are recreated as
    # links — mounting onto one fails (see _interpreter_aliases).
    aliases = _interpreter_aliases(root)
    alias_paths = {p for p, _ in aliases}
    for p in _interpreter_paths(root):
        if p not in alias_paths:
            a += ["--ro-bind-try", p, p]
    for p, link in aliases:
        a += ["--symlink", link, p]
    own = _own_interpreter_under_root(root)
    if own is not None:
        a += ["--ro-bind", str(own), str(own)]
    # Layer read-only overlays over sensitive paths. --ro-bind-try skips missing
    # paths; run() sweeps any the command creates (_sweep_created).
    for rel in _protected_paths():
        p = root / rel
        a += ["--ro-bind-try", str(p), str(p)]
    # The agent's own directory as one read-only mount, so nothing inside can
    # be written *or created* — see _agent_dir_ro. The scratch goes back on top
    # read-write.
    ro_agent = _agent_dir_ro(pol, root)
    if ro_agent is not None:
        a += ["--ro-bind", str(ro_agent), str(ro_agent)]
        if scratch is not None and _under_root(scratch, ro_agent):
            a += ["--bind", str(scratch), str(scratch)]
    # Overlay the fs gate's write-deny paths read-only: a shell write would
    # otherwise bypass the gate and rewrite grants/permissions/core. Paths are
    # concrete and exist (matched by walk), so a plain --ro-bind is safe here.
    # Anything under the read-only agent directory is already covered.
    for p in deny_paths:
        if ro_agent is not None and _under_root(p, ro_agent):
            continue
        a += ["--ro-bind", str(p), str(p)]
    # Mask secret files (.env, keys, .ssh/*) with /dev/null so a shell read
    # can't exfiltrate what the fs gate already denies the Python file tools.
    for p in secret_paths:
        a += ["--ro-bind", "/dev/null", str(p)]
    if not network:
        a += ["--unshare-net"]
    if seccomp_fd is not None:
        a += ["--add-seccomp-fd", str(seccomp_fd)]
    a += ["--"] + argv
    if len(a) > mask_scan.BWRAP_MAX_ARGS:
        # bwrap would fail with "Exceeded maximum number of arguments"; say why.
        raise SandboxUnavailable(
            f"bwrap command line has {len(a)} arguments; bubblewrap refuses more "
            f"than {mask_scan.BWRAP_MAX_ARGS}. This tree needs "
            f"{len(deny_paths) + len(secret_paths) + len(pinned)} masks/read-only binds and the "
            f"command itself has {len(argv)} arguments. Lower "
            "security.mask_scan_max_matches, narrow read_deny_globs / "
            "write_deny_globs, or shorten the command."
        )
    return a


def _firejail_argv(argv: list[str], *, cwd: Path, network: bool,
                   overlays: tuple[list[Path], list[Path]] | None = None) -> list[str]:
    pol = policy.get()
    # --seccomp enables firejail's built-in default syscall blacklist.
    # This is NOT the curated _BLOCKED_SYSCALLS from seccomp_filter.py (bwrap-only).
    # See seccomp_filter.py module docstring for the asymmetry explanation.
    a = [
        "firejail",
        "--quiet",
        "--noprofile",
        # No scratch bind here: firejail's --bind is root-only, so /tmp stays
        # private and per-command under this backend. $TMPDIR/$AGENT_TMP still
        # point at the project scratch (policy.env_for_child), which is the
        # path the prompt tells the model to use.
        "--private-tmp",
        "--private-dev",
        "--caps.drop=all",
        "--nonewprivs",
        "--seccomp",
        f"--whitelist={pol.root}",
        f"--chdir={cwd}",
    ]
    for p in _interpreter_paths(pol.root):
        a += [f"--whitelist={p}", f"--read-only={p}"]
    own = _own_interpreter_under_root(pol.root)
    if own is not None:
        a += [f"--read-only={own}"]
    # Mark the same sensitive paths read-only inside firejail.
    for rel in _protected_paths():
        p = pol.root / rel
        if p.exists():
            a += [f"--read-only={p}"]
    # Same overlay as bwrap: the agent directory read-only as a whole, with the
    # scratch back read-write, then whatever is left outside it.
    ro_agent = _agent_dir_ro(pol, pol.root)
    if ro_agent is not None:
        a += [f"--read-only={ro_agent}"]
        scratch = pol.ensure_scratch()
        if scratch is not None and _under_root(scratch, ro_agent):
            a += [f"--read-write={scratch}"]
    # Same write-deny overlay as bwrap — see _write_deny_paths.
    deny_paths, secret_paths = overlays if overlays is not None else _all_overlays(pol.root)
    for p in deny_paths:
        if ro_agent is not None and _under_root(p, ro_agent):
            continue
        a += [f"--read-only={p}"]
    # Mask secret files (.env, keys, .ssh/*) so shell reads can't bypass the
    # fs gate's read-deny protection. --blacklist makes the path inaccessible.
    for p in secret_paths:
        a += [f"--blacklist={p}"]
    # A mount keeps the directory from being renamed; firejail as a normal user
    # can only make it a read-only one.
    for p in _pinned_dirs(secret_paths, pol.root):
        a += [f"--read-only={p}"]
    if not network:
        a += ["--net=none"]
    a += ["--"] + argv
    return a


def config_network(config) -> bool:
    """Whether a command that did not itself ask for network (hook, [verify],
    lint, scanner) gets it: security.network is "on" for *config* (None → off).

    When the network would be refused these run offline instead of failing —
    most never needed it, and a refused blocking hook would deny every tool.
    """
    sec = getattr(config, "security", None) if config is not None else None
    return getattr(sec, "network", "off") == "on" and _network_or_offline()


def _network_or_offline() -> bool:
    refusal = network_refusal()
    if refusal is None:
        return True
    _tell_user("network", "Hooks, checks and scanners run without network. " + refusal)
    return False


def policy_network() -> bool:
    """config_network for the active sandbox policy."""
    return (policy.is_configured()
            and getattr(policy.get().cfg, "network", "off") == "on"
            and _network_or_offline())


def run_shell(cmd: str, **kw) -> RunResult:
    """`sh -c cmd` inside the sandbox — for config-declared commands ([verify],
    `$goal`, hooks) that would otherwise run on the host. Raises
    SandboxUnavailable when require_sandbox is on and no backend works."""
    return run(["sh", "-c", cmd], **kw)


def run(
    argv: list[str],
    *,
    cwd: str | os.PathLike | None = None,
    network: bool = False,
    timeout: int | None = None,
    stdin: bytes | str | None = None,
    on_spawn=None,
    extra_env: dict[str, str] | None = None,
    cpu_seconds: int | None = None,
    host_ports: tuple[int, ...] = (),
) -> RunResult:
    """Run *argv* (list, not shell string) inside the configured sandbox.

    extra_env: variables added after the env scrub (caller-supplied context,
    e.g. hook TOOL_ARGS). Not filtered — never pass host secrets here.

    cpu_seconds: per-call RLIMIT_CPU override for long, config-declared
    commands (the [verify] test run); default security.cpu_seconds.

    host_ports: host-loopback TCP ports reachable from a networked command
    in its own namespace (see _use_netns). Operator-configured only.

    on_spawn(proc): optional callback invoked with the live Popen right after
    launch — lets a background caller capture the process so it can terminate
    the whole group (os.killpg(proc.pid, …)) before the wall timeout.
    """
    if not argv:
        raise ValueError("argv must be non-empty")
    pol = policy.get()
    cwd_path = Path(cwd).resolve() if cwd else pol.root
    # Reject cwd outside the project root.
    try:
        cwd_path.relative_to(pol.root)
    except ValueError:
        if cwd_path != pol.root:
            raise ValueError(f"cwd escapes project root: {cwd_path}")
    backend = select_backend()
    netns = _use_netns(network, backend)
    seccomp_fd: int | None = None
    # One walk feeds both the binds and the before-snapshot for _sweep_replaced.
    if backend in ("bwrap", "firejail"):
        overlays = _all_overlays(pol.root)
        deny_before = _deny_snapshot(overlays[0])
    else:
        overlays = None
        deny_before = _deny_snapshot(_write_deny_paths(pol.root)
                                     + _grant_overlays(pol.root)[0])
    seccomp_file: str | None = None
    if backend == "bwrap" and netns:
        # pasta closes inherited fds, so the filter cannot ride in as one: it
        # goes through a host-private file that a shell inside pasta reopens
        # as fd 9 for bwrap.
        fd = _seccomp_fd()
        sc_arg = None
        if fd is not None:
            import tempfile
            with os.fdopen(fd, "rb") as rf:
                prog = rf.read()
            tfd, seccomp_file = tempfile.mkstemp(prefix="agent-seccomp-", suffix=".bpf")
            with os.fdopen(tfd, "wb") as wf:
                wf.write(prog)
            sc_arg = 9
        inner = _bwrap_argv(list(argv), cwd=cwd_path, network=network, seccomp_fd=sc_arg,
                            overlays=overlays, netns=True)
        wrapped = _pasta_argv(tuple(host_ports)) + ["--"]
        if seccomp_file is not None:
            wrapped += ["/bin/sh", "-c", 'exec "$@" 9<"$0"', seccomp_file]
        wrapped += inner
    elif backend == "bwrap":
        seccomp_fd = _seccomp_fd()
        wrapped = _bwrap_argv(list(argv), cwd=cwd_path, network=network, seccomp_fd=seccomp_fd,
                              overlays=overlays)
    elif backend == "firejail":
        wrapped = _firejail_argv(list(argv), cwd=cwd_path, network=network, overlays=overlays)
    else:
        wrapped = list(argv)
    wall = timeout or pol.cfg.wall_seconds
    env = pol.env_for_child(dict(os.environ))
    if extra_env:
        env.update(extra_env)
    stdin_bytes: bytes | None
    if isinstance(stdin, str):
        stdin_bytes = stdin.encode("utf-8")
    else:
        stdin_bytes = stdin

    audit.record(
        "run.start",
        backend=backend,
        argv=list(argv),
        cwd=str(cwd_path),
        network=network,
        netns=netns,
        wall_s=wall,
        seccomp=seccomp_fd is not None or seccomp_file is not None,
    )
    start = time.monotonic()
    timed_out = False
    pass_fds = (seccomp_fd,) if seccomp_fd is not None else ()
    lifeline: tuple[int, int] | None = None
    if netns:
        lifeline = os.pipe()            # both ends close-on-exec
        wrapped = _with_lifeline(wrapped, lifeline[0])
        pass_fds += (lifeline[0],)
    guarded_before = _guarded_root_names(pol.root)
    record = inflight.begin(pol, guarded_before, deny_before,
                            _external_grants(pol.root), wall)
    swept: list[str] = []
    try:
        proc = subprocess.Popen(
            wrapped,
            cwd=cwd_path if backend == "none" else None,
            env=env,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=lambda: _rlimit_preexec(backend, cpu_seconds),
            close_fds=True,
            pass_fds=pass_fds,
            # Put the child in its own session/process group so the timeout path
            # below can SIGKILL the *whole* tree via os.killpg(proc.pid, ...).
            # Without this the child stays in the parent's group, killpg(pid)
            # finds no such group (ProcessLookupError) and the proc.kill()
            # fallback leaves grandchildren (e.g. a shell's subprocesses) alive.
            start_new_session=True,
        )
        # Close seccomp_fd BEFORE on_spawn: the callback might capture the fd
        # and keep it alive past the command's lifetime, leaking the seccomp
        # filter to unrelated processes. We must close it ourselves.
        if seccomp_fd is not None:
            os.close(seccomp_fd)
            seccomp_fd = None
        if on_spawn is not None:
            try:
                on_spawn(proc)
            except Exception:
                pass
        try:
            out_b, err_b = proc.communicate(input=stdin_bytes, timeout=wall)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            out_b, err_b = proc.communicate()
            rc = -signal.SIGKILL
    except Exception as e:
        if seccomp_fd is not None:
            os.close(seccomp_fd)
        if isinstance(e, FileNotFoundError):
            audit.record("run.error", backend=backend, argv=list(argv), error=str(e))
        raise
    finally:
        for fd in lifeline or ():
            os.close(fd)
        if seccomp_file is not None:
            try:
                os.unlink(seccomp_file)
            except OSError:
                pass
        swept = _sweep_created(pol.root, guarded_before)
        swept += _sweep_replaced(pol.root, deny_before)
        if record is not None:
            record.clear()
    duration_ms = int((time.monotonic() - start) * 1000)
    stdout = (out_b or b"").decode("utf-8", errors="replace")
    stderr = (err_b or b"").decode("utf-8", errors="replace")
    if swept:
        stderr = (stderr + "\n" if stderr else "") + "\n".join(swept)
        if rc == 0:
            rc = 1
    audit.record(
        "run.end",
        backend=backend,
        argv=list(argv),
        returncode=rc,
        duration_ms=duration_ms,
        timed_out=timed_out,
        stdout_blob=stdout,
        stderr_blob=stderr,
    )
    return RunResult(
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        duration_ms=duration_ms,
        backend=backend,
        timed_out=timed_out,
    )
