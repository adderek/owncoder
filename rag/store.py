from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from agent.config import RAGConfig


class VectorStore:
    def __init__(self, cfg: "RAGConfig") -> None:
        self._cfg = cfg
        db_path = Path(cfg.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(db_path.resolve())
        self._local = threading.local()
        self._setup()
        # Dimension of the vec0 KNN table; set on first embedding insert, read back from _meta.
        self._vec_dims: int | None = self._read_vec_dims()

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            from agent.core.sqlite_util import open_threadlocal_conn
            self._local.conn = open_threadlocal_conn(self._db_path, load_vec=True)
        return self._local.conn

    def _setup(self) -> None:
        conn = self._conn()
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                path TEXT NOT NULL,
                language TEXT,
                node_type TEXT,
                name TEXT,
                start_line INTEGER,
                end_line INTEGER,
                content TEXT NOT NULL,
                mtime REAL,
                git_hash TEXT
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                content,
                name,
                path,
                content=chunks,
                content_rowid=rowid
            );

            CREATE TABLE IF NOT EXISTS _meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS file_mtimes (
                path TEXT PRIMARY KEY,
                mtime REAL NOT NULL
            );

            -- What the stored chunks of a file were made from. Written once the
            -- whole file is stored.
            CREATE TABLE IF NOT EXISTS file_state (
                path TEXT PRIMARY KEY,
                checksum TEXT NOT NULL,
                chunker INTEGER NOT NULL
            );
        """)
        conn.commit()

    def _read_vec_dims(self) -> int | None:
        conn = self._conn()
        row = conn.execute(
            "SELECT value FROM _meta WHERE key = 'embedding_dims'"
        ).fetchone()
        if not row:
            return None
        meta_dims = int(row["value"])
        # Verify the actual table schema matches _meta — they can diverge when the
        # embedding model changes (table created at old dims, meta updated separately).
        ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='vec_chunks'"
        ).fetchone()
        if ddl is None:
            # Table missing; reset so _ensure_vec_table recreates it.
            conn.execute("DELETE FROM _meta WHERE key='embedding_dims'")
            conn.commit()
            return None
        if f"float[{meta_dims}]" not in (ddl["sql"] or ""):
            # Schema mismatch: drop stale table and clear meta so it gets rebuilt.
            actual = (ddl["sql"] or "").split("float[")[-1].split("]")[0] if "float[" in (ddl["sql"] or "") else "?"
            logger.warning(
                "Embedding dimension mismatch: index.db has float[%s] but config expects %d dims. "
                "Dropping stale vec_chunks table. Run `agent index --reembed` to "
                "rebuild every embedding; `agent index --update` only re-embeds files "
                "changed since the last index.",
                actual, meta_dims,
            )
            conn.executescript("DROP TABLE IF EXISTS vec_chunks;")
            conn.execute("DELETE FROM _meta WHERE key='embedding_dims'")
            conn.commit()
            return None
        return meta_dims

    def _ensure_vec_table(self, dims: int) -> None:
        """Create the vec0 KNN table if it doesn't exist for the given dimensions."""
        if self._vec_dims == dims:
            return
        conn = self._conn()
        # Drop any stale table with the wrong dims before creating the new one.
        if self._vec_dims is not None:
            logger.warning(
                "Embedding dimensions changed (%d → %d); dropping vec_chunks. "
                "Run `agent index --reembed` to rebuild every embedding.",
                self._vec_dims, dims,
            )
            conn.executescript("DROP TABLE IF EXISTS vec_chunks;")
        conn.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
                chunk_id TEXT PRIMARY KEY,
                embedding float[{dims}] distance_metric=cosine
            )
        """)
        conn.execute(
            "INSERT OR REPLACE INTO _meta(key, value) VALUES ('embedding_dims', ?)",
            (str(dims),),
        )
        conn.commit()
        self._vec_dims = dims

    def upsert(self, chunk: dict) -> None:
        conn = self._conn()
        # Remove stale FTS entry (INSERT OR REPLACE on chunks changes the rowid).
        existing = conn.execute(
            "SELECT rowid FROM chunks WHERE id = ?", (chunk["id"],)
        ).fetchone()
        if existing:
            conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (existing["rowid"],))

        cur = conn.execute("""
            INSERT OR REPLACE INTO chunks
            (id, path, language, node_type, name, start_line, end_line, content, mtime, git_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            chunk["id"], chunk["path"], chunk.get("language"), chunk.get("node_type"),
            chunk.get("name"), chunk.get("start_line"), chunk.get("end_line"),
            chunk["content"], chunk.get("mtime"), chunk.get("git_hash"),
        ))
        conn.execute(
            "INSERT INTO chunks_fts(rowid, content, name, path) VALUES (?, ?, ?, ?)",
            (cur.lastrowid, chunk["content"], chunk.get("name") or "", chunk["path"]),
        )

        if chunk.get("embedding"):
            import sqlite_vec
            emb = chunk["embedding"]
            dims = len(emb)
            self._ensure_vec_table(dims)
            conn.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (chunk["id"],))
            conn.execute(
                "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                (chunk["id"], sqlite_vec.serialize_float32(emb)),
            )

        conn.commit()

    def upsert_many(self, chunks: list[dict], fresh: bool = False) -> None:
        """Insert chunks. Set fresh=True when delete_by_path was already called for
        these chunks' path — skips the per-chunk rowid lookup and stale FTS/vec cleanup."""
        conn = self._conn()
        for chunk in chunks:
            if not fresh:
                existing = conn.execute(
                    "SELECT rowid FROM chunks WHERE id = ?", (chunk["id"],)
                ).fetchone()
                if existing:
                    conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (existing["rowid"],))

            cur = conn.execute("""
                INSERT OR REPLACE INTO chunks
                (id, path, language, node_type, name, start_line, end_line, content, mtime, git_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk["id"], chunk["path"], chunk.get("language"), chunk.get("node_type"),
                chunk.get("name"), chunk.get("start_line"), chunk.get("end_line"),
                chunk["content"], chunk.get("mtime"), chunk.get("git_hash"),
            ))
            conn.execute(
                "INSERT INTO chunks_fts(rowid, content, name, path) VALUES (?, ?, ?, ?)",
                (cur.lastrowid, chunk["content"], chunk.get("name") or "", chunk["path"]),
            )

            if chunk.get("embedding"):
                import sqlite_vec
                emb = chunk["embedding"]
                dims = len(emb)
                self._ensure_vec_table(dims)
                # Always delete before insert — cheap primary-key lookup, prevents
                # UNIQUE violations when legacy absolute-path chunks share the same id.
                conn.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (chunk["id"],))
                conn.execute(
                    "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                    (chunk["id"], sqlite_vec.serialize_float32(emb)),
                )

        conn.commit()

    def all_chunk_texts(self) -> list[tuple[str, str]]:
        """Return (chunk_id, content) for every chunk, in rowid order.

        Read from the index rather than from disk: re-embedding repairs the
        stored vectors, and re-reading files would import edits that were never
        indexed — leaving text and vectors describing different content.
        """
        return [
            (r["id"], r["content"])
            for r in self._conn().execute(
                "SELECT id, content FROM chunks ORDER BY rowid"
            ).fetchall()
        ]

    def reset_vectors(self, dims: int) -> None:
        """Drop every stored vector and recreate vec_chunks at *dims*.

        Used by re-embedding, where the old vectors are replaced wholesale.
        ``_ensure_vec_table`` alone is not enough: it only drops when the
        dimensions differ, which would leave same-width vectors from a different
        model mixed into the table. chunks_fts is untouched — chunk text does
        not change here.
        """
        conn = self._conn()
        conn.executescript("DROP TABLE IF EXISTS vec_chunks;")
        conn.execute("DELETE FROM _meta WHERE key='embedding_dims'")
        conn.commit()
        self._vec_dims = None
        self._ensure_vec_table(dims)

    def write_embeddings(self, rows: list[tuple[str, list[float]]]) -> int:
        """Attach precomputed vectors to existing chunks. Text is not touched.

        Empty vectors (the Embedder's per-text failure marker) are skipped, and a
        width that disagrees with the existing table raises instead of resizing
        it: resizing drops every stored vector, and one failed batch of empty
        vectors used to do exactly that (2026-09-21, the whole bge-m3 index).
        Returns the number of vectors written.
        """
        rows = [(cid, emb) for cid, emb in rows if emb]
        if not rows:
            return 0
        widths = {len(emb) for _, emb in rows}
        if len(widths) != 1:
            raise ValueError(f"write_embeddings: mixed vector widths {sorted(widths)}")
        width = widths.pop()
        if self._vec_dims is not None and self._vec_dims != width:
            raise ValueError(
                f"write_embeddings: {width}-dim vectors for a float[{self._vec_dims}] "
                "table — reset_vectors() first"
            )
        import sqlite_vec
        conn = self._conn()
        self._ensure_vec_table(width)
        for chunk_id, emb in rows:
            conn.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (chunk_id,))
            conn.execute(
                "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, sqlite_vec.serialize_float32(emb)),
            )
        conn.commit()
        return len(rows)

    def has_vectors(self) -> bool:
        if self._vec_dims is None:
            return False
        return self._conn().execute("SELECT 1 FROM vec_chunks LIMIT 1").fetchone() is not None

    def sample_vectors(self, n: int = 8) -> list[tuple[str, str, list[float]]]:
        """(chunk_id, content, vector) for up to *n* random embedded chunks."""
        if not self.has_vectors():
            return []
        import struct
        rows = self._conn().execute(
            "SELECT v.chunk_id, ch.content, v.embedding FROM vec_chunks v "
            "JOIN chunks ch ON ch.id = v.chunk_id ORDER BY random() LIMIT ?", (int(n),)
        ).fetchall()
        out = []
        for r in rows:
            blob = bytes(r[2])
            out.append((r[0], r[1], list(struct.unpack(f"{len(blob) // 4}f", blob))))
        return out

    def fts_drift(self) -> int:
        """How far the keyword index disagrees with the chunks table (0 = in step).

        chunks_fts is an external-content table: rows it holds for rowids that no
        longer exist are never cleaned up by SQLite, match queries, and join to
        whatever chunk later reuses the rowid. Counting is cheap; a full
        integrity-check is not.
        """
        conn = self._conn()
        fts = conn.execute("SELECT count(*) FROM chunks_fts_docsize").fetchone()[0]
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return abs(fts - chunks)

    def rebuild_fts(self) -> None:
        """Rebuild the keyword index from the chunks table. Vectors are untouched."""
        conn = self._conn()
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        conn.commit()

    def delete_by_path(self, path: str) -> None:
        conn = self._conn()
        conn.execute("DELETE FROM file_mtimes WHERE path = ?", (path,))
        conn.execute("DELETE FROM file_state WHERE path = ?", (path,))
        rows = conn.execute("SELECT id, rowid FROM chunks WHERE path = ?", (path,)).fetchall()
        if not rows:
            conn.commit()
            return
        ids = [r["id"] for r in rows]
        rowids = [r["rowid"] for r in rows]
        placeholders = ",".join("?" * len(ids))
        rowid_placeholders = ",".join("?" * len(rowids))
        conn.execute(f"DELETE FROM chunks_fts WHERE rowid IN ({rowid_placeholders})", rowids)
        if self._vec_dims is not None:
            conn.execute(f"DELETE FROM vec_chunks WHERE chunk_id IN ({placeholders})", ids)
        conn.execute(f"DELETE FROM chunks WHERE id IN ({placeholders})", ids)
        conn.commit()

    def list_paths(self) -> list[str]:
        rows = self._conn().execute(
            "SELECT DISTINCT path FROM chunks ORDER BY path"
        ).fetchall()
        return [r["path"] for r in rows]

    def rows_for_paths(self, paths: list[str]) -> list[dict]:
        """Return chunk rows for the given paths, including raw embedding blobs
        from vec_chunks (as bytes) when present. Used by the archive pipeline."""
        if not paths:
            return []
        conn = self._conn()
        placeholders = ",".join("?" * len(paths))
        rows = conn.execute(
            f"SELECT * FROM chunks WHERE path IN ({placeholders})", paths
        ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            emb_blob = None
            if self._vec_dims is not None:
                emb_row = conn.execute(
                    "SELECT embedding FROM vec_chunks WHERE chunk_id = ?",
                    (d["id"],),
                ).fetchone()
                if emb_row is not None:
                    emb_blob = bytes(emb_row["embedding"])
            d["embedding_blob"] = emb_blob
            d["embedding_dims"] = self._vec_dims if emb_blob else None
            result.append(d)
        return result

    def insert_raw(self, row: dict) -> None:
        """Insert a row (as returned by rows_for_paths) back into the main store,
        preserving its embedding blob. Used for archive restore."""
        conn = self._conn()
        existing = conn.execute(
            "SELECT rowid FROM chunks WHERE id = ?", (row["id"],)
        ).fetchone()
        if existing:
            conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (existing["rowid"],))
        conn.execute("""
            INSERT OR REPLACE INTO chunks
            (id, path, language, node_type, name, start_line, end_line, content, mtime, git_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            row["id"], row["path"], row.get("language"), row.get("node_type"),
            row.get("name"), row.get("start_line"), row.get("end_line"),
            row["content"], row.get("mtime"), row.get("git_hash"),
        ))
        new_row = conn.execute("SELECT rowid FROM chunks WHERE id = ?", (row["id"],)).fetchone()
        conn.execute(
            "INSERT INTO chunks_fts(rowid, content, name, path) VALUES (?, ?, ?, ?)",
            (new_row["rowid"], row["content"], row.get("name") or "", row["path"]),
        )
        emb_blob = row.get("embedding_blob")
        dims = row.get("embedding_dims")
        if emb_blob and dims:
            self._ensure_vec_table(dims)
            conn.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (row["id"],))
            conn.execute(
                "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                (row["id"], emb_blob),
            )
        conn.commit()

    def get_mtime(self, path: str) -> float | None:
        row = self._conn().execute(
            "SELECT mtime FROM chunks WHERE path = ? LIMIT 1", (path,)
        ).fetchone()
        if row:
            return row["mtime"]
        row = self._conn().execute(
            "SELECT mtime FROM file_mtimes WHERE path = ? LIMIT 1", (path,)
        ).fetchone()
        return row["mtime"] if row else None

    def touch_mtime(self, path: str, mtime: float) -> None:
        """Record that *path* is current at *mtime* without re-chunking it.

        Chunks are authoritative for a path that has them: updating only
        file_mtimes left the old chunk mtime in place, `get_mtime` kept
        returning it, and the file looked changed on every pass.
        """
        conn = self._conn()
        cur = conn.execute("UPDATE chunks SET mtime = ? WHERE path = ?", (mtime, path))
        if cur.rowcount:
            conn.execute("DELETE FROM file_mtimes WHERE path = ?", (path,))
            conn.commit()
            return
        self.set_file_mtime(path, mtime)

    def set_file_state(self, path: str, checksum: str, chunker: int) -> None:
        conn = self._conn()
        conn.execute("INSERT OR REPLACE INTO file_state(path, checksum, chunker) VALUES (?, ?, ?)",
                     (path, checksum, chunker))
        conn.commit()

    def file_checksum(self, path: str, chunker: int) -> str | None:
        """Checksum of the content *path*'s chunks hold, None when unknown, when
        the file has no chunks, or when another chunker version made them."""
        row = self._conn().execute(
            "SELECT checksum FROM file_state WHERE path = ? AND chunker = ? "
            "AND EXISTS (SELECT 1 FROM chunks WHERE path = ?)", (path, chunker, path)).fetchone()
        return row["checksum"] if row else None

    def outdated_paths(self, chunker: int) -> set[str]:
        """Files whose chunks were made by another version of the chunker."""
        return {r["path"] for r in self._conn().execute(
            "SELECT DISTINCT path FROM chunks WHERE path NOT IN "
            "(SELECT path FROM file_state WHERE chunker = ?)", (chunker,)).fetchall()}

    def list_mtime_only_paths(self) -> list[str]:
        """Visited-but-chunkless paths (empty files etc.) — prune must see these too."""
        rows = self._conn().execute(
            "SELECT path FROM file_mtimes WHERE path NOT IN (SELECT DISTINCT path FROM chunks) "
            "ORDER BY path"
        ).fetchall()
        return [r["path"] for r in rows]

    def dedupe_file_mtimes(self) -> int:
        """Drop file_mtimes rows shadowed by chunks for the same path."""
        conn = self._conn()
        cur = conn.execute("DELETE FROM file_mtimes WHERE path IN (SELECT DISTINCT path FROM chunks)")
        conn.commit()
        return cur.rowcount or 0

    def vector_coverage(self) -> dict:
        """Chunks with/without an embedding, and embeddings whose chunk is gone."""
        conn = self._conn()
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        has_vec = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks'").fetchone() is not None
        if not has_vec:
            return {"chunks": chunks, "embedded": 0, "missing": chunks, "orphans": 0}
        try:
            import sqlite_vec  # noqa: F401  (loaded by _conn when available)
            embedded = conn.execute(
                "SELECT count(*) FROM chunks WHERE id IN (SELECT chunk_id FROM vec_chunks)").fetchone()[0]
            orphans = conn.execute(
                "SELECT count(*) FROM vec_chunks WHERE chunk_id NOT IN (SELECT id FROM chunks)").fetchone()[0]
        except Exception:
            return {"chunks": chunks, "embedded": None, "missing": None, "orphans": None}
        return {"chunks": chunks, "embedded": embedded, "missing": chunks - embedded, "orphans": orphans}

    def missing_vector_texts(self, limit: int = 0) -> list[tuple[str, str]]:
        """(chunk_id, content) for chunks with no embedding; [] when there is no
        vector table yet (that is a full `--reembed`, not a gap fill)."""
        conn = self._conn()
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'vec_chunks'").fetchone() is None:
            return []
        sql = ("SELECT id, content FROM chunks WHERE id NOT IN (SELECT chunk_id FROM vec_chunks) "
               "ORDER BY rowid")
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [(r["id"], r["content"]) for r in conn.execute(sql).fetchall()]

    def delete_orphan_vectors(self) -> int:
        conn = self._conn()
        cur = conn.execute("DELETE FROM vec_chunks WHERE chunk_id NOT IN (SELECT id FROM chunks)")
        conn.commit()
        return cur.rowcount or 0

    def set_file_mtime(self, path: str, mtime: float) -> None:
        conn = self._conn()
        conn.execute(
            "INSERT OR REPLACE INTO file_mtimes(path, mtime) VALUES (?, ?)",
            (path, mtime),
        )
        conn.commit()

    def vector_search(self, embedding: list[float], top_k: int = 20) -> list[dict]:
        import sqlite_vec
        if self._vec_dims is None or self._vec_dims != len(embedding):
            return []
        query_blob = sqlite_vec.serialize_float32(embedding)
        rows = self._conn().execute("""
            SELECT vc.chunk_id, vc.distance,
                   c.id, c.path, c.language, c.node_type, c.name,
                   c.start_line, c.end_line, c.content
            FROM vec_chunks vc
            JOIN chunks c ON c.id = vc.chunk_id
            WHERE vc.embedding MATCH ? AND k = ?
            ORDER BY vc.distance
        """, (query_blob, top_k)).fetchall()
        # vec0 cosine distance: 0 = identical, 2 = opposite. Convert to similarity score.
        return [{"score": 1.0 - row["distance"] / 2.0, **dict(row)} for row in rows]

    def fts_search(self, query: str, top_k: int = 20) -> list[dict]:
        from agent.core.sqlite_util import fts_query
        query = fts_query(query)
        if not query:
            return []
        try:
            rows = self._conn().execute("""
                SELECT c.id, c.path, c.language, c.node_type, c.name,
                       c.start_line, c.end_line, c.content,
                       bm25(chunks_fts) AS score
                FROM chunks_fts
                JOIN chunks c ON c.rowid = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY score
                LIMIT ?
            """, (query, top_k)).fetchall()
        except sqlite3.OperationalError:
            return []
        return [dict(r) for r in rows]

    def hybrid_search(self, query: str, embedding: list[float], top_k: int = 8) -> list[dict]:
        vec_results = self.vector_search(embedding, top_k=20)
        fts_results = self.fts_search(query, top_k=20)

        # Normalize a list of (id, score) where higher is better to [0, 1].
        def normalize(id_score: list[tuple[str, float]]) -> dict[str, float]:
            if not id_score:
                return {}
            scores = [s for _, s in id_score]
            mn, mx = min(scores), max(scores)
            if mx == mn:
                return {i: 1.0 for i, _ in id_score}
            return {i: (s - mn) / (mx - mn) for i, s in id_score}

        # vec score is already similarity (higher = better)
        vec_norm = normalize([(r["id"], r["score"]) for r in vec_results])
        # bm25 returns negative values — negate so higher is better
        fts_norm = normalize([(r["id"], -r["score"]) for r in fts_results])

        all_chunks: dict[str, dict] = {}
        for r in vec_results:
            all_chunks[r["id"]] = r
        for r in fts_results:
            all_chunks.setdefault(r["id"], r)

        combined = []
        for cid, chunk in all_chunks.items():
            v = vec_norm.get(cid, 0.0)
            b = fts_norm.get(cid, 0.0)
            combined.append((0.6 * v + 0.4 * b, chunk))

        combined.sort(key=lambda x: x[0], reverse=True)
        return [{"combined_score": s, **d} for s, d in combined[:top_k]]

    def get_meta(self, key: str) -> str | None:
        row = self._conn().execute(
            "SELECT value FROM _meta WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        conn = self._conn()
        conn.execute(
            "INSERT OR REPLACE INTO _meta(key, value) VALUES (?, ?)", (key, value)
        )
        conn.commit()

    def compare_embedding_model(self, model: str) -> tuple[str | None, int | None]:
        """Read-only: what produced this index's vectors, if it differs.

        Returns (previous_model, previous_dims), or (None, None) when the index
        carries no stamp, matches *model*, or holds no vectors yet.

        Deliberately does not write. The stamp is committed by
        ``record_embedding_model`` only once vectors have actually been
        produced, so a session whose embedder never answered cannot relabel an
        index it did not re-embed — which is how an index came to be stamped
        'nomic-embed-text' while still holding 1024-dim Qwen3 vectors.
        """
        prev = self.get_meta("embedding_model")
        if not prev or prev == model:
            return None, None
        has_vecs = self._vec_dims is not None and self._conn().execute(
            "SELECT 1 FROM vec_chunks LIMIT 1"
        ).fetchone() is not None
        if not has_vecs:
            return None, None
        return prev, self._vec_dims

    def embedding_mismatch(self, model: str, dims: int) -> str:
        """Return "" when the stored vectors can serve *model*/*dims*, else a code.

        "dims"  — stored vectors have a different width. Cosine distance is not
                  defined across float[N] vs float[M], so vector search cannot
                  return anything but noise; callers must fall back to FTS.
        "model" — same width, different model or quantisation (bge-m3 q4_k_m vs
                  q8_0, Qwen3 vs nomic). Distances stay computable, so search
                  still works, but the ranking is only as good as the weaker
                  side of the pair.

        Read-only. Empty index or missing stamp reports "" — an index that has
        never been embedded is not mismatched, it is simply empty.
        """
        if not model or not dims or self._vec_dims is None:
            return ""
        has_vecs = self._conn().execute(
            "SELECT 1 FROM vec_chunks LIMIT 1"
        ).fetchone() is not None
        if not has_vecs:
            return ""
        if self._vec_dims != dims:
            return "dims"
        prev = self.get_meta("embedding_model")
        if prev and prev != model:
            return "model"
        return ""

    def record_embedding_model(self, model: str, endpoint: str = "") -> str | None:
        """Record which embedding model produced this index's vectors.

        Returns the PREVIOUS model name when it differs and the index already
        holds embeddings (the caller should warn: same dims from a different
        model/quant — e.g. bge-m3 q4_k_m vs q8_0 — silently degrade search).
        Returns None when unchanged or the index was empty.
        """
        prev = self.get_meta("embedding_model")
        self.set_meta("embedding_model", model)
        if endpoint:
            self.set_meta("embedding_endpoint", endpoint)
        if prev and prev != model:
            has_vecs = self._vec_dims is not None and self._conn().execute(
                "SELECT 1 FROM vec_chunks LIMIT 1"
            ).fetchone() is not None
            if has_vecs:
                return prev
        return None

    def stats(self) -> dict:
        conn = self._conn()
        row = conn.execute("SELECT COUNT(*) as cnt FROM chunks").fetchone()
        paths = conn.execute("SELECT COUNT(DISTINCT path) as cnt FROM chunks").fetchone()
        return {
            "chunks": row["cnt"],
            "files": paths["cnt"],
            "embedding_model": self.get_meta("embedding_model"),
            "embedding_endpoint": self.get_meta("embedding_endpoint"),
        }

    def get_indexed_mtimes(self) -> dict[str, float]:
        """Return {path: mtime} for all indexed files (including chunk-less visited files)."""
        conn = self._conn()
        result: dict[str, float] = {}
        for r in conn.execute("SELECT path, mtime FROM file_mtimes").fetchall():
            result[r["path"]] = r["mtime"]
        # chunks entries override file_mtimes (chunks are authoritative when present)
        for r in conn.execute("SELECT path, mtime FROM chunks GROUP BY path").fetchall():
            result[r["path"]] = r["mtime"]
        return result

    def close(self) -> None:
        if hasattr(self._local, "conn"):
            self._local.conn.close()
            del self._local.conn
