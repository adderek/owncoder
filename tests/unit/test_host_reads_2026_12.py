"""2026-12-26-host-helpers-sandbox: rg and patch run in the sandbox, and host code
that opens project files neither follows a planted link nor waits on a FIFO."""
from __future__ import annotations

import os
import shutil
import threading

import pytest

from agent import context
from agent.rag import chunker, indexer
from agent.rag.store import VectorStore
from agent.security import path_grants, secaudit
from agent.security import runner as sec_runner
from agent.tests.unit.test_security_review_2026_12 import boxed, env  # noqa: F401
from agent.tools import files
from agent.tools.analyze_deps import main as deps
from agent.tools.files.patch import _apply_unified_diff
from agent.tools.graph import main as graph
from agent.tools.run_tests import main as run_tests
from agent.tools.search import grep

LEAK = "MARKER_LEAK"


def _in_time(fn, limit=5):
    """fn()'s result or exception; fails instead of hanging the suite."""
    box = []

    def go():
        try:
            box.append(fn())
        except Exception as e:  # noqa: BLE001
            box.append(e)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(limit)
    if t.is_alive():
        pytest.fail("blocked")
    return box[0]


@pytest.fixture
def tree(env):
    (env.out / "secret.py").write_text(f"def {LEAK}():\n    return 1\n")
    (env.root / "ok.py").write_text("def ok():\n    return 1\n")
    for m in (files, grep, graph):
        m.setup(env.cfg)
    return env


class TestLinks:
    def test_index_takes_nothing_from_outside(self, tree):
        (tree.root / "leak.py").symlink_to(tree.out / "secret.py")
        (tree.root / "same.py").symlink_to("ok.py")
        tree.cfg.rag.db_path = str(tree.out / "i.db")
        store = VectorStore(tree.cfg.rag)

        class Embedder:
            def embed(self, texts):
                return [None] * len(texts)
        indexer.index_directory(str(tree.root), store, Embedder(), tree.cfg.rag)
        rows = store._conn().execute("SELECT path, content FROM chunks").fetchall()
        assert LEAK not in repr([tuple(r) for r in rows])
        assert {r[0] for r in rows} >= {"ok.py", "same.py"}     # a link inside is fine

    def test_project_doc_from_outside_is_reported_not_sent(self, tree):
        (tree.root / "AGENT.md").symlink_to(tree.out / "secret.py")
        text, warning = context.load_project_doc(tree.cfg)
        assert text is None and "outside" in warning

    def test_detection_and_graph(self, tree):
        (tree.out / "Makefile").write_text("test:\n\ttrue\n")
        (tree.root / "Makefile").symlink_to(tree.out / "Makefile")
        assert run_tests._detect_convention(str(tree.root)) is None
        (tree.out / "graph.json").write_text('{"nodes": [{"id": "x"}]}')
        (tree.root / "graphify-out").mkdir()
        (tree.root / "graphify-out/graph.json").symlink_to(tree.out / "graph.json")
        graph.invalidate_caches()
        assert not (graph._load_graph() or {}).get("nodes")

    def test_secret_scanner_still_reads_secret_files(self, tree):
        (tree.root / ".env").write_text("KEY=" + "AKIA" + "Q3EGRZ7PLMXW2NVB" + "\n")
        assert secaudit._scan_secrets(str(tree.root), [".env"])


class TestFifo:
    @pytest.fixture(autouse=True)
    def pipe(self, tree):
        os.mkfifo(tree.root / "pipe.py")
        self.path = str(tree.root / "pipe.py")

    def test_write_file(self):
        assert "regular file" in repr(_in_time(lambda: files.write_file("pipe.py", "x = 1\n")))

    def test_edit_file(self):
        from agent.tools.edit_file.core import edit_file
        r = _in_time(lambda: edit_file(path="pipe.py", anchor="a", replacement="b"))
        assert "regular file" in repr(r)

    def test_grep(self):
        assert "not a file" in _in_time(lambda: grep.grep_code("x", path="pipe.py"))["error"]

    def test_indexer(self, tree):
        assert _in_time(lambda: chunker.chunk_file(self.path, tree.cfg.rag)) == []
        assert _in_time(lambda: indexer._fast_file_checksum(self.path)) is None

    def test_import_scan(self, tree):
        (tree.root / "b.py").write_text("import json\n")
        assert _in_time(lambda: deps._collect_imports(str(tree.root))) == {"json"}


class TestHelpersInSandbox:
    def test_directory_swapped_after_the_check(self, boxed, monkeypatch):
        """What a background command does while grep_code starts."""
        grep.setup(boxed.cfg)
        other = boxed.root.parent / "elsewhere"
        other.mkdir()
        (other / "a.py").write_text(LEAK)
        (boxed.root / "d").mkdir()
        allowed = grep._is_path_allowed

        def swap(path, root):
            ok = allowed(path, root)
            shutil.rmtree(boxed.root / "d")
            (boxed.root / "d").symlink_to(other)
            return ok
        monkeypatch.setattr(grep, "_is_path_allowed", swap)
        assert LEAK not in repr(grep.grep_code("MARKER", path="d").get("results"))

    def test_grep_finds_project_and_grant(self, boxed):
        grep.setup(boxed.cfg)
        (boxed.root / "a.py").write_text("NEEDLE = 1\n")
        (boxed.out / "b.py").write_text("NEEDLE = 2\n")
        path_grants.add_grant(str(boxed.out), "rw")
        assert grep.grep_code("NEEDLE", context_lines=1)["results"][0]["context"] == "1> NEEDLE = 1"
        assert grep.grep_code("NEEDLE", path=str(boxed.out))["count"] == 1

    def test_grep_without_a_sandbox_says_so(self, boxed, monkeypatch):
        def refuse(*a, **k):
            raise sec_runner.SandboxUnavailable("no backend")
        grep.setup(boxed.cfg)
        monkeypatch.setattr(sec_runner, "run", refuse)
        assert "no backend" in grep.grep_code("x")["error"]

    def test_bad_pattern_is_an_error(self, boxed):
        grep.setup(boxed.cfg)
        assert "error" in grep.grep_code("(unclosed")

    def test_patch(self, boxed, monkeypatch):
        files.setup(boxed.cfg)
        ran = []
        real = sec_runner.run
        monkeypatch.setattr(sec_runner, "run", lambda argv, **k: ran.append(argv) or real(argv, **k))
        (boxed.root / "f.txt").write_text("zażółć\nb\n")
        diff = "--- a\n+++ b\n@@ -1,2 +1,2 @@\n zażółć\n-b\n+c\n"
        assert files.patch_file("f.txt", diff) == {"ok": "f.txt"}
        assert (boxed.root / "f.txt").read_text() == "zażółć\nc\n"
        assert "Patch failed" in files.patch_file("f.txt", diff)["error"]
        assert len(ran) == 2

    def test_patch_without_a_policy(self):
        assert _apply_unified_diff("a\n", "--- a\n+++ b\n@@ -1 +1 @@\n-a\n+b\n") == "b\n"
