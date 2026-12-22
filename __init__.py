"""local-code-agent — CLI tool for AI-assisted coding workflows."""
import sys as _sys

# `python -m agent…` puts the cwd — the project, writable by the agent — first
# on sys.path, so a project file named `difflib.py` would be imported into this
# unsandboxed process by the next lazy import. While the package of a `-m` run
# is being located, argv[0] is "-m" and path[0] is that entry; submodules of
# `agent` are found through agent.__path__ and do not need it. The console
# script is unaffected (its path[0] is the venv's bin/).
if (_sys.argv and _sys.argv[0] == "-m" and _sys.path
        and not getattr(_sys.flags, "safe_path", False)):
    del _sys.path[0]
