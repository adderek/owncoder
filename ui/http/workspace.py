"""The project: files, uploads, to-dos, plan, triggers, git, diffs."""
from __future__ import annotations

import logging
import os
import re

from agent.security import host_git as _hg
from agent.ui.http.util import _agent_config, _agent_of, _rank_paths

logger = logging.getLogger(__name__)


class WorkspaceMixin:
    """Part of _HttpUI; uses its attributes."""

    # ── backlog (.agent/ideas.db) ─────────────────────────────────────────
    # Same store as `agent todo` and /idea. Configured against the *session's*
    # working dir on every call: the browser can switch sessions across
    # projects, and a backlog panel showing another project's items would be
    # worse than no panel.

    def _todo_store(self):
        from agent import ideas as _ideas

        _ideas.configure(self.workdir(), self._agent_dir())
        return _ideas.get_store()

    def _agent_dir(self) -> str:
        cfg = _agent_config(self.server)
        return str(getattr(getattr(cfg, "tools", None), "agent_dir", ".agent") or ".agent")

    def todos_info(self, status: str = "", kind: str = "", limit: int = 100) -> dict:
        """Backlog rows for the Backlog panel, newest first."""
        from agent.ideas.store import IDEA_STATUSES, IDEA_TYPES

        store = self._todo_store()
        if store is None:
            return {"items": [], "error": "backlog unavailable", "workdir": self.workdir()}
        try:
            items = store.list(status=status or None, limit=max(1, min(int(limit), 500)))
            if kind:
                items = [i for i in items if i.get("type") == kind]
            return {
                "workdir": self.workdir(),
                "statuses": list(IDEA_STATUSES),
                "types": list(IDEA_TYPES),
                "open": store.count() - store.count("done") - store.count("rejected"),
                "total": store.count(),
                "items": items,
            }
        except Exception as exc:
            logger.exception("http ui: backlog listing failed")
            return {"items": [], "error": str(exc), "workdir": self.workdir()}

    def todo_info(self, idea_id: str) -> dict:
        """One backlog item, for the task editor."""
        from agent.ideas.store import IDEA_STATUSES, IDEA_TYPES

        store = self._todo_store()
        if store is None:
            return {"error": "backlog unavailable"}
        item = store.get(idea_id) if idea_id else None
        if item is None:
            return {"error": "no such item"}
        return {"item": item, "statuses": list(IDEA_STATUSES), "types": list(IDEA_TYPES)}

    def todo_action(self, payload: dict) -> dict:
        """Backlog edits from the browser: add / status / priority / delete-ish.

        Statuses are validated against the store's own list rather than trusted:
        an unknown status would be written straight through and the item would
        vanish from every filtered view.
        """
        from agent.ideas.store import IDEA_STATUSES, IDEA_TYPES

        store = self._todo_store()
        if store is None:
            return {"ok": False, "msg": "backlog unavailable"}
        action = str(payload.get("action") or "")
        try:
            if action == "add":
                title = str(payload.get("title") or "").strip()
                if not title:
                    return {"ok": False, "msg": "empty title"}
                kind = str(payload.get("type") or "idea")
                if kind not in IDEA_TYPES:
                    return {"ok": False, "msg": f"unknown type {kind!r}"}
                raw_tags = payload.get("tags") or []
                tags = ([t.strip() for t in raw_tags.split(",") if t.strip()]
                        if isinstance(raw_tags, str) else [str(t) for t in raw_tags])
                idea_id = store.add(
                    title=title[:200], body=str(payload.get("body") or ""),
                    type=kind, tags=tags, source="human",
                    priority=max(1, min(5, int(payload.get("priority") or 3))),
                )
                return {"ok": True, "id": idea_id, "msg": f"added {title[:60]}"}

            idea_id = str(payload.get("id") or "").strip()
            if not idea_id:
                return {"ok": False, "msg": "no item id"}
            if action == "status":
                status = str(payload.get("status") or "")
                if status not in IDEA_STATUSES:
                    return {"ok": False, "msg": f"unknown status {status!r}"}
                fields = {"status": status}
            elif action == "priority":
                fields = {"priority": max(1, min(5, int(payload.get("priority") or 3)))}
            elif action == "update":
                # Full edit from the task editor. Only the keys actually sent are
                # written, so an editor that does not know about a field cannot
                # blank it out.
                fields = {}
                if "title" in payload:
                    title = str(payload.get("title") or "").strip()
                    if not title:
                        return {"ok": False, "msg": "a task needs a title"}
                    fields["title"] = title[:200]
                if "body" in payload:
                    fields["body"] = str(payload.get("body") or "")
                if "type" in payload:
                    kind = str(payload.get("type") or "")
                    if kind not in IDEA_TYPES:
                        return {"ok": False, "msg": f"unknown type {kind!r}"}
                    fields["type"] = kind
                if "status" in payload:
                    status = str(payload.get("status") or "")
                    if status not in IDEA_STATUSES:
                        return {"ok": False, "msg": f"unknown status {status!r}"}
                    fields["status"] = status
                if "priority" in payload:
                    fields["priority"] = max(1, min(5, int(payload.get("priority") or 3)))
                if "tags" in payload:
                    raw_tags = payload.get("tags") or []
                    fields["tags"] = ([t.strip() for t in raw_tags.split(",") if t.strip()]
                                      if isinstance(raw_tags, str)
                                      else [str(t) for t in raw_tags])
                if not fields:
                    return {"ok": False, "msg": "nothing to update"}
            elif action == "reorder":
                if not store.reorder(idea_id,
                                     after=str(payload.get("after") or ""),
                                     before=str(payload.get("before") or "")):
                    return {"ok": False, "msg": "could not move that item"}
                return {"ok": True, "msg": "moved"}
            else:
                return {"ok": False, "msg": f"unknown action {action!r}"}
            if not store.update(idea_id, **fields):
                return {"ok": False, "msg": "no such item"}
            return {"ok": True, "msg": ", ".join(f"{k}={v}" for k, v in fields.items())}
        except Exception as exc:
            logger.exception("http ui: backlog action failed")
            return {"ok": False, "msg": f"failed: {exc}"}

    def changeset_event(self, cs) -> dict:
        """The `changeset` SSE frame for a finished round, rollup included."""
        from agent.core.changeset import to_json
        payload = {"type": "changeset", **to_json(cs)}
        rollup = self.session_rollup(cs)
        if rollup:
            payload["rollup"] = rollup
        return payload

    def _fold_journal(self) -> str:
        """When a round's work fold auto-collapses: "on_next_round" (the
        default — it stays open until the next round starts), "immediately"
        (on round end) or "never"."""
        cfg = _agent_config(self.server)
        mode = getattr(getattr(getattr(cfg, "ui", None), "changeset", None),
                       "fold_journal", "on_next_round")
        return mode if mode in ("on_next_round", "immediately", "never") else "on_next_round"

    _FILE_LIST_MAX = 4000     # what we are willing to walk / hold

    _FILE_HITS_MAX = 12       # what the completion popup can show

    def file_list(self, query: str = "") -> dict:
        """Project files, for the @-completion in the message box.

        git ls-files where possible: it is fast and it already knows what is
        ignored. The fallback walk skips the directories a checkout is mostly
        made of, because a node_modules crawl would be the slowest thing this
        server does.
        """
        import subprocess
        from pathlib import Path as _P

        root = _P(self.workdir())
        paths: list[str] = []
        try:
            out = subprocess.run(
                _hg.argv("ls-files", "--cached", "--others", "--exclude-standard"),
                cwd=str(root), capture_output=True, text=True, timeout=5,
                env=_hg.env(),
            )
            if out.returncode == 0:
                paths = [ln for ln in out.stdout.splitlines() if ln][:self._FILE_LIST_MAX]
        except Exception:
            logger.debug("http ui: git ls-files failed", exc_info=True)
        if not paths:
            skip = {".git", "node_modules", ".venv", "venv", "__pycache__",
                    ".mypy_cache", ".pytest_cache", "dist", "build", ".agent"}
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in skip and not d.startswith(".")]
                for fn in filenames:
                    rel = os.path.relpath(os.path.join(dirpath, fn), root)
                    paths.append(rel)
                    if len(paths) >= self._FILE_LIST_MAX:
                        break
                if len(paths) >= self._FILE_LIST_MAX:
                    break
        return {"files": _rank_paths(paths, query, self._FILE_HITS_MAX),
                "root": str(root), "truncated": len(paths) >= self._FILE_LIST_MAX}

    def triggers_info(self) -> dict:
        """Scheduled jobs and file/url/cmd watches.

        These outlive the session that created them, which makes them exactly
        the state one forgets having configured — and /schedule and /watch
        printed them once and left nothing on screen.
        """
        cfg = _agent_config(self.server)
        if cfg is None:
            return {"jobs": [], "watches": [], "error": "not available on a remote backend"}
        try:
            from agent.core.scheduler import list_jobs
            jobs = list_jobs(cfg)
        except Exception:
            logger.debug("http ui: list_jobs failed", exc_info=True)
            return {"jobs": [], "watches": []}
        out: dict[str, list] = {"jobs": [], "watches": []}
        for j in jobs:
            row = {
                "id": j.id,
                "name": j.name or j.id,
                "prompt": (j.prompt or "")[:160],
                "kind": j.kind,
                "spec": j.spec,
                "enabled": bool(j.enabled),
                "one_shot": bool(j.one_shot),
                "next_run": j.next_run,
                "last_run": j.last_run,
                "last_status": j.last_status,
            }
            if j.kind == "watch":
                row["watch_type"] = j.watch_type
                row["watch_target"] = j.watch_target
                out["watches"].append(row)
            else:
                out["jobs"].append(row)
        out["jobs"].sort(key=lambda r: (not r["enabled"], r["next_run"] or 0))
        out["watches"].sort(key=lambda r: (not r["enabled"], r["name"]))
        return out

    def plan_info(self) -> dict:
        """The active plan and the session goal, structured.

        Both existed only as text behind /plan and /goal: the agent's current
        multi-step state was the one thing the browser could not show.
        """
        out: dict = {"goal": "", "plan": None}
        try:
            out["goal"] = self.server.get_goal() or ""
        except Exception:
            logger.debug("http ui: get_goal failed", exc_info=True)
        try:
            from agent.ui.slash_plan import _active_plan
            agent = _agent_of(self.server)
            plan = _active_plan(agent) if agent is not None else None
        except Exception:
            logger.debug("http ui: active plan lookup failed", exc_info=True)
            plan = None
        if plan is None:
            return out
        done, total = plan.progress()
        ready = {s.id for s in plan.ready_steps()}
        current = plan.current_step()
        out["plan"] = {
            "id": plan.id,
            "goal": plan.goal,
            "status": plan.status,
            "done": done,
            "total": total,
            "current": current.id if current else "",
            "steps": [
                {"id": s.id,
                 "description": s.description,
                 "status": s.status,
                 "ready": s.id in ready and s.status == "pending",
                 "deps": list(s.deps),
                 "assigned_to": s.assigned_to,
                 "notes": (s.notes or "")[:200]}
                for s in plan.steps
            ],
        }
        return out

    def diff_info(self, file_path: str) -> dict:
        """`git diff` (working tree, falling back to staged) for one file —
        backs the click-to-expand diff view on a turn's modified-files list."""
        import subprocess
        path = (file_path or "").strip().lstrip("/")
        if not path or ".." in path.split("/"):
            return {"path": file_path, "diff": "", "error": "invalid path"}
        cwd = self.workdir()
        try:
            result = subprocess.run(
                _hg.argv("diff", "--", path), capture_output=True, text=True,
                timeout=5, cwd=cwd or None, env=_hg.env())
            out = result.stdout if result.returncode == 0 else ""
            if not out.strip():
                result = subprocess.run(
                    _hg.argv("diff", "--cached", "--", path), capture_output=True,
                    text=True, timeout=5, cwd=cwd or None, env=_hg.env())
                out = result.stdout if result.returncode == 0 else ""
            return {"path": path, "diff": out}
        except Exception as exc:
            return {"path": path, "diff": "", "error": str(exc)}

    def changeset_info(self, turn: str, file_path: str, sid: str = "") -> dict:
        """The stored diff for one file in one round — backs the click-to-expand
        rows under a turn's changeset tiers.

        Unlike diff_info this reads the persisted A-record via
        core.changeset.from_a_data, not the working tree: the diff for turn 3
        must not change just because turn 7 edited the same file again.
        """
        from agent.core.changeset import stored_diff
        try:
            turn_id = int(turn)
        except (TypeError, ValueError):
            return {"error": "invalid turn"}
        sid = sid or (self.session.id if self.session is not None else "")
        # The lookup itself lives in core/changeset.py: a remote UI asks for the
        # same diff over the relay, and one answer means one behaviour.
        return stored_diff(sid, turn_id, file_path)

    # --- git history panel -------------------------------------------------
    # One commit per record: fields NUL-separated, records terminated by 0x1e,
    # so a subject/body containing anything else survives intact. The raw
    # --graph view is kept alongside the structured list because it is still
    # the clearest rendering of merges.
    _GIT_LOG_FMT = (
        "--pretty=format:%H%x00%h%x00%an%x00%ai%x00%cn%x00%ci%x00%P%x00%s%x00%b%x1e")

    # Graph rows carry the ASCII lane prefix git drew, then \x1f, then the
    # fields \x1e-terminated. Edge-only lines ("|\\", "| |") have no \x1f, so
    # the caller can reproduce the exact --graph layout row by row.
    _GIT_GRAPH_FMT = "--pretty=format:%x1f%H%x1f%h%x1f%an%x1f%ad%x1f%s%x1e"

    @staticmethod
    def _parse_git_graph(raw: str) -> list:
        """Rows in --graph order: {prefix, hash, ...}; hash is None on lines
        that draw lanes but no commit."""
        rows = []
        for line in (raw or "").split("\n"):
            if "\x1f" not in line:
                if line.strip():
                    rows.append({"prefix": line, "hash": None})
                continue
            prefix, _, rest = line.partition("\x1f")
            f = rest.rstrip("\x1e\r").split("\x1f")
            if len(f) < 5:
                continue
            rows.append({"prefix": prefix, "hash": f[0],
                         "short": f[1], "author": f[2], "adate": f[3],
                         "subject": f[4]})
        return rows

    def _git_graph(self, cwd, n: int, all_branches: bool, sub: str = "") -> tuple:
        """(raw, rows, err) for the --graph view, optionally inside a subrepo."""
        args = ["git"]
        if sub:
            args += ["-C", sub]
        args += ["log", "--graph", f"-{n}"]
        if all_branches:
            args.append("--all")
        args.append(self._GIT_GRAPH_FMT)
        raw, err = self._git_run(args, cwd)
        return raw, self._parse_git_graph(raw), err

    @staticmethod
    def _git_run(args: list, cwd) -> tuple:
        """(stdout, stderr); never raises, so a broken git renders an error
        line instead of a 500."""
        import subprocess
        try:
            if args and args[0] == "git":
                args = _hg.argv(*args[1:])
            r = subprocess.run(
                args, capture_output=True, text=True, timeout=10, cwd=cwd or None,
                env=_hg.env())
            if r.returncode == 0:
                return r.stdout, ""
            return "", (r.stderr or "git failed").strip()
        except Exception as exc:
            return "", str(exc)

    @staticmethod
    def _parse_git_log(raw: str) -> list:
        """Split NUL/RS-separated `--pretty=format` output into commit dicts."""
        commits = []
        for rec in (raw or "").split("\x1e"):
            rec = rec.strip("\r\n")
            if not rec:
                continue
            f = rec.split("\x00")
            if len(f) < 9:
                continue
            commits.append({
                "hash": f[0], "short": f[1],
                "author": f[2], "adate": f[3],
                "committer": f[4], "cdate": f[5],
                "parents": f[6].split() if f[6] else [],
                "subject": f[7], "body": f[8],
            })
        return commits

    def _git_submodules(self, cwd) -> list:
        """Registered subrepos from .gitmodules. The path list doubles as the
        allow-list that keeps ?sub= from reaching arbitrary directories."""
        out, _ = self._git_run(
            ["git", "config", "--file", ".gitmodules", "--get-regexp",
             r"^submodule\..*\.path$"], cwd)
        subs = []
        for line in out.splitlines():
            parts = line.split(None, 1)
            if len(parts) == 2:
                name = parts[0][len("submodule."):-len(".path")]
                subs.append({"name": name, "path": parts[1].strip()})
        return subs

    def git_log_info(self, n: int = 50, all_branches: bool = True,
                     sub: str = "") -> dict:
        """Structured git history for the UI: commits, the submodule list and
        the raw `--graph` rendering. `sub` drills into one subrepo's own log."""
        try:
            n = max(1, min(int(n), 500))
        except (TypeError, ValueError):
            n = 50
        cwd = self.workdir()
        subs = self._git_submodules(cwd)
        if sub:
            return self.git_submodule_log(sub, subs, n=n)
        args = ["git", "log", f"-{n}"]
        if all_branches:
            args.append("--all")
        out, err = self._git_run(args + [self._GIT_LOG_FMT], cwd)
        graph, rows, gerr = self._git_graph(cwd, n, all_branches)
        return {"commits": self._parse_git_log(out), "graph": graph,
                "graph_rows": rows, "submodules": subs,
                "error": err or gerr, "n": n, "sub": ""}

    def git_submodule_log(self, sub: str, subs: list, n: int = 50) -> dict:
        """History of one submodule (`git -C <sub> log`), no checkout needed.
        `sub` must be a registered submodule path — otherwise a crafted query
        string could steer `-C` anywhere on disk."""
        cwd = self.workdir()
        if sub not in [s["path"] for s in subs]:
            return {"commits": [], "graph": "", "submodules": subs,
                    "error": "unknown submodule", "n": n, "sub": sub}
        out, err = self._git_run(
            ["git", "-C", sub, "log", f"-{n}", self._GIT_LOG_FMT], cwd)
        graph, rows, gerr = self._git_graph(cwd, n, False, sub=sub)
        return {"commits": self._parse_git_log(out), "graph": graph,
                "graph_rows": rows, "submodules": subs,
                "error": err or gerr, "n": n, "sub": sub}

    # Attachments land on disk under this dir (relative to the session's
    # workdir); message content stays a plain string, so what the draft gets is
    # a text reference the agent's file tools can open. An *image* gets the
    # `[image: path]` marker instead, which core/vision.py expands into a real
    # multimodal block at the API boundary when the active model has vision —
    # and leaves as a readable path when it does not.
    _UPLOAD_DIR = ".agent/uploads"

    _UPLOAD_MAX_BYTES = 20 * 1024 * 1024

    def upload_file(self, filename: str, data_b64: str) -> dict:
        import base64
        import uuid
        from pathlib import Path as _P

        name = _P((filename or "file").strip()).name  # strip any directory components
        name = re.sub(r"[^A-Za-z0-9._-]", "_", name) or "file"
        if len(data_b64 or "") > self._UPLOAD_MAX_BYTES * 4 // 3 + 8:
            return {"ok": False, "msg": "file too large (20MB cap)"}
        try:
            raw = base64.b64decode(data_b64 or "", validate=True)
        except Exception:
            return {"ok": False, "msg": "bad base64 data"}
        if len(raw) > self._UPLOAD_MAX_BYTES:
            return {"ok": False, "msg": "file too large (20MB cap)"}
        dest_dir = _P(self.workdir()) / self._UPLOAD_DIR
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            stem, dot, ext = name.partition(".")
            unique = f"{stem}-{uuid.uuid4().hex[:8]}{dot}{ext}"
            dest = dest_dir / unique
            dest.write_bytes(raw)
        except Exception as exc:
            logger.exception("http ui: upload failed")
            return {"ok": False, "msg": f"save failed: {exc}"}
        rel = f"{self._UPLOAD_DIR}/{unique}"
        from agent.core.vision import IMAGE_EXTS
        is_image = dest.suffix.lower() in IMAGE_EXTS
        return {"ok": True, "path": rel, "bytes": len(raw),
                "kind": "image" if is_image else "file",
                "vision": bool(is_image and self._vision_on())}
