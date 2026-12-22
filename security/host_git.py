"""Hardened git for calls the agent process makes on the host.

The sandbox can replace a submodule (or any directory) with a fresh repo whose
`.git/config` it wrote: a read-only bind sticks to the dentry, so
`mv sub sub_old && git init sub` works inside it. A plain host `git status` at
the superproject then descends into that repo and runs its `core.fsmonitor`;
`git log` runs `gpg.program` when `log.showSignature` is on; hooks run on
commit. Every host git call goes through here so none of that config executes.

`-c` settings reach submodule children via GIT_CONFIG_PARAMETERS, and status /
diff additionally stop at the submodule's HEAD (`--ignore-submodules=dirty`):
the gitlink change stays visible, the work tree inside is never scanned.
"""
from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

PREFIX: tuple[str, ...] = (
    "--no-pager",
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=/dev/null",
    # A directory with HEAD/objects/refs/config is a repository to git even
    # without `.git`; the sandbox can lay one out anywhere in the tree.
    "-c", "safe.bareRepository=explicit",
    "-c", "log.showSignature=false",
    "-c", "status.submoduleSummary=false",
    "-c", "diff.submodule=short",
)
# Same as PREFIX minus the hooks override — only for an explicit user commit
# (`agent commit`), where the user's own pre-commit hooks are expected to run.
PREFIX_WITH_HOOKS: tuple[str, ...] = (
    "--no-pager",
    "-c", "core.fsmonitor=false",
    "-c", "safe.bareRepository=explicit",
    "-c", "log.showSignature=false",
    "-c", "status.submoduleSummary=false",
    "-c", "diff.submodule=short",
)

_GLOBAL_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
_SUBMODULE_STOP = {"status", "diff"}
_DIFF_SAFE = {"diff", "log", "show"}


def _subcommand_index(args: Sequence[str]) -> int | None:
    i = 0
    while i < len(args):
        a = args[i]
        if a in _GLOBAL_WITH_VALUE:
            i += 2
            continue
        if a.startswith("-"):
            i += 1
            continue
        return i
    return None


def argv(*args: str, hooks: bool = False) -> list[str]:
    """Full argv: `git`, the hardening prefix, *args* with per-subcommand
    guards inserted right after the subcommand."""
    out = list(args)
    i = _subcommand_index(out)
    if i is not None:
        sub = out[i]
        extra: list[str] = []
        if sub in _SUBMODULE_STOP:
            extra.append("--ignore-submodules=dirty")
        if sub in _DIFF_SAFE:
            extra += ["--no-ext-diff", "--no-textconv"]
        out[i + 1:i + 1] = extra
    return ["git", *(PREFIX_WITH_HOOKS if hooks else PREFIX), *out]


def env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment: no credential prompt, no optional index.lock."""
    e = dict(os.environ if base is None else base)
    e["GIT_TERMINAL_PROMPT"] = "0"
    e["GIT_OPTIONAL_LOCKS"] = "0"
    return e


def run(args: Sequence[str], *, cwd=None, timeout: float = 30.0,
        hooks: bool = False, capture_output: bool = True, text: bool = True,
        **kw) -> subprocess.CompletedProcess:
    """subprocess.run(argv(*args)) with the hardened env. Raises like
    subprocess.run (TimeoutExpired, OSError)."""
    return subprocess.run(
        argv(*args, hooks=hooks), cwd=cwd, timeout=timeout, env=env(),
        capture_output=capture_output, text=text, **kw)


def _gitdir(dotgit: Path) -> Path | None:
    """The git dir a `.git` entry names, resolved. None when unreadable."""
    if dotgit.is_dir():
        return dotgit.resolve()
    try:
        line = dotgit.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not line.startswith("gitdir:"):
        return None
    return (dotgit.parent / line[len("gitdir:"):].strip()).resolve()


def untrusted_git_dir(target: Path, root: Path) -> bool:
    """True when git started in *target* may read a config the agent wrote.

    Only the root `.git` (and what lives under it, e.g. submodule dirs in
    `.git/modules/`) was there before the agent and is read-only in the
    sandbox. Any other repository — `sub/.git` made by `git init` in a
    command, a gitfile pointing anywhere else, a bare layout, one found on
    the way up from *target* — carries a config the agent may have chosen:
    filter drivers, gpg.program, core.worktree.
    """
    target, root = Path(target).resolve(), Path(root).resolve()
    if target != root and root not in target.parents:
        return True
    for d in (target, *target.parents):
        if d == root:
            return False    # the root's own `.git`, or an enclosing repo
        dotgit = d / ".git"
        if dotgit.exists() or dotgit.is_symlink():
            gitdir = _gitdir(dotgit)
            trusted = _gitdir(root / ".git")
            return (gitdir is None or trusted is None
                    or (gitdir != trusted and trusted not in gitdir.parents))
        if (d / "HEAD").exists() and (d / "objects").exists() and (d / "refs").exists():
            return True
    return False


# Local-config keys that make `add`/`commit`/`reset` run a program or act on
# another directory. hooks and fsmonitor are already off via PREFIX.
_EXEC_KEYS = r"^(filter\..*|core\.worktree|gpg\..*|commit\.gpgsign|include\..*|includeif\..*|extensions\.worktreeconfig)$"


def config_may_execute(repo: str | Path) -> bool:
    """True when *repo*'s local config sets any of _EXEC_KEYS, or cannot be
    read. `git config` itself runs nothing."""
    try:
        r = run(("config", "--local", "--name-only", "--get-regexp", _EXEC_KEYS),
                cwd=repo, timeout=10)
    except (subprocess.SubprocessError, OSError):
        return True
    return r.returncode != 1        # 1 = no such key
