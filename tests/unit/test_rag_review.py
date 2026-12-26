"""Agent review 2026-12-23, steps 24-26: chunks, index passes, keyword and vector search."""
from __future__ import annotations

import os

import pytest

from agent.config.models import Config
from agent.memory.store import MemoryStore
from agent.rag import health
from agent.rag.asm_store import AsmStore
from agent.rag.chunker import chunk_file
from agent.rag.code_store import CodeStore
from agent.rag.indexer import embed_missing, index_directory, pending_files
from agent.rag.store import VectorStore


class Emb:
    """Embedder stand-in. *fail_at*: raise KeyboardInterrupt on that call."""

    def __init__(self, dims=4, fail_at=0, workers=1):
        self._cfg = type("C", (), {"model": "m", "base_url": "x", "dimensions": dims,
                                   "embed_workers": workers})()
        self.dims, self.fail_at, self.calls = dims, fail_at, 0

    def embed(self, texts):
        self.calls += 1
        if self.calls == self.fail_at:
            raise KeyboardInterrupt
        return [[1.0] + [0.1] * (self.dims - 1) for _ in texts]


def _chunks(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return chunk_file(str(p), Config().rag)


def _func(name, n, word="value"):
    return f"def {name}():\n" + "".join(f"    {word}_{i} = compute({i})\n" for i in range(n))


# ── 24 chunker ────────────────────────────────────────────────────────────────

def test_non_ascii_text_above_does_not_shift_chunks(tmp_path):
    src = '"""Zażółć gęślą jaźń — → 🙂🙂🙂🙂🙂"""\n\n' + _func("first", 8) + "\n" + _func("second", 8)
    by_name = {c["name"]: c for c in _chunks(tmp_path, "a.py", src)}
    assert by_name["second"]["content"] == _func("second", 8).rstrip("\n")


def test_long_function_is_indexed_to_its_end(tmp_path):
    src = _func("long", 400)
    cs = _chunks(tmp_path, "a.py", src)
    text = "".join(c["content"] for c in cs)
    assert all(f"value_{i} = compute({i})\n" in text + "\n" for i in range(400))
    assert len({c["id"] for c in cs}) == len(cs) > 1
    lines = src.split("\n")
    for c in cs:
        assert c["name"] == "long"
        assert c["content"].split("\n")[0] == lines[c["start_line"] - 1]
    assert [c["start_line"] for c in cs[1:]] == [c["end_line"] + 1 for c in cs[:-1]]


def test_big_class_keeps_lines_no_method_chunk_holds(tmp_path):
    methods = "".join("    " + _func(f"m{i}", 30).replace("\n", "\n    ").rstrip() + "\n" for i in range(6))
    src = "class Big:\n" + methods + "    def tiny(self):\n        return LAST_ONE\n    TAIL = 'needle'\n"
    text = "".join(c["content"] for c in _chunks(tmp_path, "a.py", src))
    assert "LAST_ONE" in text and "needle" in text
    assert text.count("value_29 = compute(29)") == 6, "method bodies are not stored twice"


def test_small_top_level_lines_between_functions_are_kept(tmp_path):
    src = "".join(f"CONST_{i} = {i}\n\n" + _func(f"f{i}", 8) + "\n" for i in range(12))
    text = "".join(c["content"] for c in _chunks(tmp_path, "a.py", src))
    assert all(f"CONST_{i} = " in text for i in range(12))


def test_form_feed_does_not_shift_line_numbers(tmp_path):
    src = "# a\x0cb\n" * 3 + _func("f", 8) + "".join(f"after_{i} = {i}\n" for i in range(20))
    c = next(c for c in _chunks(tmp_path, "a.py", src) if c["node_type"] == "top_level")
    assert "after_0 = 0\n" in c["content"] and "value_" not in c["content"]


def test_short_asm_blocks_are_kept(tmp_path):
    src = "".join(f"lbl_{i}:\n    lda #{i}\n    rts\n\n" for i in range(200))
    cs = _chunks(tmp_path, "a.asm", src)
    assert "".join(c["content"] for c in cs) == src
    assert len(cs) > 10


def test_one_very_long_line_is_cut(tmp_path):
    cs = _chunks(tmp_path, "a.txt", "x" * 10_000)
    assert "".join(c["content"] for c in cs) == "x" * 10_000
    assert max(len(c["content"]) for c in cs) <= 400 * 4 + 20 * 4


# ── 25 indexer ────────────────────────────────────────────────────────────────

@pytest.fixture
def proj(tmp_path):
    from agent.tools.rules import load_rules
    root = tmp_path / "proj"
    root.mkdir()
    load_rules(str(root))
    cfg = Config()
    cfg.rag.db_path = str(tmp_path / "index.db")
    store = VectorStore(cfg.rag)
    units = CodeStore(str(tmp_path / "units.db"))

    def run(emb=None, **kw):
        return index_directory(str(root), store, emb or Emb(), cfg.rag, code_store=units, **kw)

    def describe():
        units._conn.execute("UPDATE units SET status='described', description='d'")
        units._conn.commit()

    yield type("P", (), dict(root=root, store=store, units=units, run=staticmethod(run),
                             describe=staticmethod(describe), cfg=cfg))
    store.close()


def _texts(store):
    return {p: "".join(r["content"] for r in store.rows_for_paths([p])) for p in store.list_paths()}


@pytest.mark.parametrize("workers", [1, 2])
def test_renamed_copied_and_overwritten_files_are_indexed(proj, workers):
    (proj.root / "a.py").write_text(_func("alpha", 8))
    (proj.root / "b.py").write_text(_func("beta", 8))
    proj.run(Emb(workers=workers))
    proj.describe()
    (proj.root / "copy.py").write_text(_func("alpha", 8))
    (proj.root / "b.py").write_text(_func("alpha", 8))
    os.utime(proj.root / "b.py", (1, 1))
    proj.run(Emb(workers=workers))
    texts = _texts(proj.store)
    assert "alpha" in texts["copy.py"]
    assert "alpha" in texts["b.py"] and "beta" not in texts["b.py"]


@pytest.mark.parametrize("workers", [1, 2])
def test_touched_file_is_not_embedded_again(proj, workers):
    (proj.root / "a.py").write_text(_func("alpha", 8))
    proj.run()
    os.utime(proj.root / "a.py", (5, 5))
    emb = Emb(workers=workers)
    assert proj.run(emb)["skipped"] == 1 and emb.calls == 0
    assert pending_files(str(proj.root), proj.store)["pending"] == 0


def test_interrupted_file_stays_pending_and_is_resumed(proj):
    (proj.root / "a.py").write_text("".join(_func(f"f{i}", 8) + "\n" for i in range(100)))
    with pytest.raises(KeyboardInterrupt):
        proj.run(Emb(fail_at=2))
    assert 0 < proj.store.stats()["chunks"] < 100
    assert pending_files(str(proj.root), proj.store)["pending"] == 1
    proj.run()
    assert proj.store.stats()["chunks"] == 100
    assert pending_files(str(proj.root), proj.store)["pending"] == 0


@pytest.mark.parametrize("workers", [1, 2])
def test_emptied_file_loses_its_chunks(proj, workers):
    f = proj.root / "a.py"
    f.write_text(_func("alpha", 8))
    proj.run()
    f.write_text("")
    os.utime(f, (5, 5))
    proj.run(Emb(workers=workers))
    assert proj.store.list_paths() == []
    assert pending_files(str(proj.root), proj.store)["pending"] == 0


def test_chunks_of_an_older_chunker_are_reported_and_redone_on_request(proj):
    from agent.rag.chunker import CHUNKER_VERSION
    (proj.root / "a.py").write_text(_func("alpha", 8))
    proj.run()
    proj.describe()
    proj.store._conn().execute("UPDATE file_state SET chunker = ?", (CHUNKER_VERSION - 1,))
    proj.store._conn().commit()
    h = health.check(proj.store, str(proj.root))
    assert any("older version" in d for d in h["defects"])
    assert proj.run()["indexed"] == 0, "a background pass leaves them alone"
    assert proj.run(rechunk_outdated=True)["indexed"] == 1
    assert proj.units.stats()["by_status"] == {"described": 1}, "the summary is kept"
    assert not any("older version" in d for d in health.check(proj.store, str(proj.root))["defects"])


# ── 26 search ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("query", ["load_session", "load_session()", "Store.load_session",
                                   "where is load_session?", 'say "load_session', "load_ses*"])
def test_keyword_search_takes_ordinary_text(proj, tmp_path, query):
    (proj.root / "a.py").write_text(_func("load_session", 8))
    proj.run()
    assert proj.store.fts_search(query)
    mem = MemoryStore(tmp_path / "m.db")
    mem.add("note", "call load_session first")
    assert mem.fts_search(query, scope="note")


@pytest.mark.parametrize("query", ["", "  ", "()?!", '"'])
def test_keyword_search_without_words_finds_nothing(proj, tmp_path, query):
    assert proj.store.fts_search(query) == []
    assert MemoryStore(tmp_path / "m.db").fts_search(query) == []


def test_rule_duplicate_check_needs_every_word(tmp_path):
    from agent.memory.reflector import _dedup_action
    mem = MemoryStore(tmp_path / "m.db")
    for i in range(30):
        mem.add("behavioral_rule", f"filler number {i}")
    mem.add("behavioral_rule", "always run the linter before committing generated parsers")
    assert mem.fts_search("run the linter, before committing!", match_all=True)
    assert _dedup_action(mem, "run the profiler before committing generated kernels", None) is None


@pytest.mark.parametrize("max_k", [4096, 5])
def test_scoped_vector_search_is_not_crowded_out(tmp_path, monkeypatch, max_k):
    monkeypatch.setattr("agent.memory.store._VEC0_MAX_K", max_k, raising=False)
    mem = MemoryStore(tmp_path / "m.db")
    for i in range(40):
        mem.add("session_summary", f"s{i}", embedding=[1.0, 0.0, 0.0])
    note = mem.add("note", "the note", tags=["t"], embedding=[0.5, 0.5, 0.0])
    q = [1.0, 0.0, 0.0]
    assert [h["id"] for h in mem.vector_search(q, scope="note", top_k=1)] == [note]
    assert [h["id"] for h in mem.vector_search(q, tags_filter=["t"], top_k=1)] == [note]
    assert mem.vector_search(q, top_k=1)[0]["score"] == pytest.approx(1.0)


def test_memory_store_survives_a_new_embedding_width(tmp_path):
    mem = MemoryStore(tmp_path / "m.db")
    old = mem.add("note", "old note", embedding=[1.0, 0.0, 0.0])
    new = mem.add("note", "new note", embedding=[1.0, 0.0, 0.0, 0.0])
    assert [h["id"] for h in mem.vector_search([1.0, 0, 0, 0], scope="note")] == [new]
    assert embed_missing(mem, Emb(dims=4))["embedded"] == 1
    assert {h["id"] for h in mem.vector_search([1.0, 0, 0, 0], scope="note")} == {old, new}


def test_memory_store_with_contradicting_metadata_is_repaired(tmp_path):
    """What the old code left behind: a 3-wide table under metadata saying 4."""
    mem = MemoryStore(tmp_path / "m.db")
    mem.add("note", "old", embedding=[1.0, 0.0, 0.0])
    mem._conn().execute("UPDATE _meta SET value='4' WHERE key='embedding_dims'")
    mem._conn().commit()
    mem.close()
    mem = MemoryStore(tmp_path / "m.db")
    mem.add("note", "new", embedding=[1.0, 0.0, 0.0, 0.0])
    assert mem.vector_search([1.0, 0, 0, 0])


def test_unit_stores_survive_a_new_embedding_width(tmp_path):
    code = CodeStore(str(tmp_path / "c.db"))
    cfg = Config()
    cfg.rag.db_path = str(tmp_path / "a.db")
    asm = AsmStore(cfg.rag)
    for dims in (3, 4):
        emb = [1.0] + [0.0] * (dims - 1)
        code.upsert_unit({"id": f"u{dims}", "path": "a.py", "embedding": emb})
        asm.upsert_unit({"id": f"u{dims}", "path": "a.asm", "level": 0, "start_line": 1,
                         "end_line": 2, "checksum": "c", "embedding": emb})
        assert [h["unit_id"] for h in code.semantic_search(emb)] == [f"u{dims}"]
        assert [h["unit_id"] for h in asm.semantic_search(emb)] == [f"u{dims}"]
