"""Small shared helpers for tool modules.

Tool modules each hold their own module-global ``_config`` (set via ``setup``);
this centralizes config-derived values they all need so the config path lives in
one place.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path


def working_dir(config) -> str:
    """Project working directory from config, or '.' when config is unset."""
    return config.tools.working_dir if config else "."


def read_deny_globs() -> list[str]:
    """Secret-file globs that must never be surfaced to the model.

    read_file refuses these; any other tool that exposes file contents
    (grep_code, git_blame, git_diff, …) must filter them too or it becomes a
    secret-exfiltration side channel. Uses the configured policy globs when the
    security harness is up, else the built-in defaults.
    """
    try:
        from agent.security import policy as _pol
        if _pol.is_configured():
            g = _pol.get().cfg.read_deny_globs
            if g is not None:
                return g
    except Exception:
        pass
    try:
        from agent.security.fs import _DEFAULT_READ_DENY_GLOBS
        return list(_DEFAULT_READ_DENY_GLOBS)
    except Exception:
        return []


def is_path_allowed(resolved: Path, root: str | Path) -> bool:
    """True if *resolved* is under *root*, or covered by a path grant.

    Tools that confine themselves with a plain ``Path.relative_to(root)``
    (grep_code) would otherwise ignore the grants the user approved with
    ``/paths add`` / ``request_path_access``, so a path the file tools can
    read stays unsearchable. Only consults grants while the security policy
    is up — outside it the registry is not the authority for any root.
    """
    root = Path(root).resolve()
    if resolved == root:
        return True
    try:
        resolved.relative_to(root)
        return True
    except ValueError:
        pass
    try:
        from agent.security import policy as _pol, path_grants as _pg
        if _pol.is_configured():
            return _pg.grant_for(resolved) is not None
    except Exception:
        pass
    return False


def gate_read(path: str, root: str | Path) -> Path:
    """Resolve a model-supplied *path* for host code that reads it directly.

    Raises ValueError unless read_file could read it: inside the project or a
    grant, no symlink on the way, not a secret. Relative paths start at *root*.
    Without a security policy only the resolution happens.
    """
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path(root) / p
    from agent.security import policy as _pol
    if not _pol.is_configured():
        return p.resolve()
    from agent.security import fs as _fs
    return _fs.check_readable(p)


def _policy_hides(rel: str) -> bool:
    """True when the built-in rules give *rel* no access at all (path_policy
    knows secrets the globs do not: ~/.kube/config, ~/.gnupg, ...)."""
    try:
        from agent.security import policy as _pol, path_grants as _pg, path_policy as _pp
        if not _pol.is_configured():
            return False
        p = _pol.get().root / rel       # an absolute *rel* replaces the root
        if _pp.evaluate(p).max is not _pp.Access.NONE:
            return False
        g = _pg.grant_for(p)
        return g is None or g.path != p
    except Exception:
        return False


def is_read_protected(rel: str, deny_globs: list[str] | None = None) -> bool:
    """True if *rel* (a path relative to the working dir) matches a secret glob."""
    if _policy_hides(rel):
        return True
    if deny_globs is None:
        deny_globs = read_deny_globs()
    if not deny_globs:
        return False
    name = Path(rel).name
    return any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(name, g) for g in deny_globs)
