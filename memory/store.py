"""General-purpose text memory store: FTS5 + optional sqlite-vec embeddings.

Backs all memory tiers:
  scope='facts_round'      — per-session compaction rounds (semantic recall)
  scope='note'             — user/agent-saved cross-session notes
  scope='session_summary'  — session summaries for cross-session search
  scope='context_chunk'    — pre-chunked context file sections

DB lives at a caller-specified path:
  per-session: <session_dir>/memory.db
  project:     <agent_dir>/memory.db
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from agent.security import vault


logger = logging.getLogger(__name__)

_VEC0_MAX_K = 4096  # sqlite-vec refuses a larger k


class MemoryStore:
    def __init__(self, db_path: str | Path) -> None:
        # The logical path is what the caller asked for; the DSN is where the
        # data actually lives, which in incognito/private is memory and in vault
        # mode is a tmpfs working copy of the sealed image (agent/security/vault.py).
        self._logical_path = Path(db_path).resolve()
        self._dsn, self._uri = vault.sqlite_target(self._logical_path)
        if not self._uri:
            Path(self._dsn).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = self._dsn
        self._local = threading.local()
        self._vec_dims: int | None = None
        self._setup()
        self._vec_dims = self._read_vec_dims()

    # ── connection ──────────────────────────────────────────────────────────

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            from agent.core.sqlite_util import open_threadlocal_conn
            self._local.conn = open_threadlocal_conn(
                self._dsn, load_vec=True, uri=self._uri
            )
        return self._local.conn

    def _commit(self, conn: sqlite3.Connection) -> None:
        """Commit, then re-seal the database if this session is a vault one."""
        conn.commit()
        vault.reseal_sqlite(self._logical_path)

    def _setup(self) -> None:
        self._conn().executescript("""
            CREATE TABLE IF NOT EXISTS entries (
                id          TEXT PRIMARY KEY,
                scope       TEXT NOT NULL,
                source      TEXT,
                title       TEXT,
                body        TEXT NOT NULL,
                tags        TEXT,
                created_at  REAL,
                updated_at  REAL
            );
            CREATE INDEX IF NOT EXISTS idx_entries_scope ON entries(scope);
            CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
                body, title, tags,
                content=entries,
                content_rowid=rowid
            );
            CREATE TABLE IF NOT EXISTS _meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)
        self._commit(self._conn())
        # Migration: add hit_count if missing (SQLite doesn't support IF NOT EXISTS for columns).
        try:
            self._conn().execute("ALTER TABLE entries ADD COLUMN hit_count INTEGER DEFAULT 0")
            self._commit(self._conn())
        except Exception:
            pass
        # Usefulness feedback (notes injection grading): how often an entry was
        # injected into context vs how often a grader judged it actually useful.
        for col in ("inject_count", "used_count"):
            try:
                self._conn().execute(f"ALTER TABLE entries ADD COLUMN {col} INTEGER DEFAULT 0")
                self._commit(self._conn())
            except Exception:
                pass

    # ── vec table ───────────────────────────────────────────────────────────

    def _read_vec_dims(self) -> int | None:
        from agent.core.sqlite_util import vec_table_dims
        return vec_table_dims(self._conn(), "vec_entries")

    def _ensure_vec(self, dims: int) -> bool:
        if self._vec_dims == dims:
            return True
        try:
            from agent.core.sqlite_util import ensure_vec_table
            ensure_vec_table(self._conn(), "vec_entries", "entry_id", dims)
            self._conn().execute(
                "INSERT OR REPLACE INTO _meta(key,value) VALUES('embedding_dims',?)",
                (str(dims),),
            )
            self._commit(self._conn())
            self._vec_dims = dims
            return True
        except Exception:
            return False

    # ── write ────────────────────────────────────────────────────────────────

    def add(
        self,
        scope: str,
        body: str,
        *,
        source: str = "",
        title: str = "",
        tags: list[str] | None = None,
        embedding: list[float] | None = None,
        entry_id: str | None = None,
    ) -> str:
        eid = entry_id or str(uuid.uuid4())
        now = time.time()
        tags_json = json.dumps(tags or [], ensure_ascii=False)
        conn = self._conn()

        existing = conn.execute(
            "SELECT rowid FROM entries WHERE id=?", (eid,)
        ).fetchone()
        if existing:
            conn.execute(
                "DELETE FROM entries_fts WHERE rowid=?", (existing["rowid"],)
            )

        cur = conn.execute(
            """INSERT OR REPLACE INTO entries
               (id, scope, source, title, body, tags, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (eid, scope, source, title, body, tags_json, now, now),
        )
        conn.execute(
            "INSERT INTO entries_fts(rowid,body,title,tags) VALUES(?,?,?,?)",
            (cur.lastrowid, body, title or "", tags_json),
        )

        if embedding:
            dims = len(embedding)
            if self._ensure_vec(dims):
                try:
                    import sqlite_vec
                    conn.execute(
                        "DELETE FROM vec_entries WHERE entry_id=?", (eid,)
                    )
                    conn.execute(
                        "INSERT INTO vec_entries(entry_id,embedding) VALUES(?,?)",
                        (eid, sqlite_vec.serialize_float32(embedding)),
                    )
                except Exception:
                    pass

        self._commit(conn)
        return eid

    # The two methods rag.indexer.embed_missing works through: entries saved while
    # the embedder was down, or whose vectors a width change dropped, get theirs
    # from the stored text.

    def missing_vector_texts(self, limit: int = 0) -> list[tuple[str, str]]:
        """(entry id, text) for entries without a vector; [] when vectors were
        never used here."""
        if self._vec_dims is None:
            return []
        sql = ("SELECT id, title, body FROM entries "
               "WHERE id NOT IN (SELECT entry_id FROM vec_entries) ORDER BY rowid")
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [(r["id"], f"{r['title'] or ''}\n\n{r['body']}".strip()[:4000])
                for r in self._conn().execute(sql).fetchall()]

    @property
    def vector_dims(self) -> int | None:
        return self._vec_dims

    def reset_vectors(self, dims: int) -> None:
        """Replace the vector table with an empty one of width *dims*."""
        self._ensure_vec(dims)

    def write_embeddings(self, rows: list[tuple[str, list[float]]]) -> int:
        import sqlite_vec
        rows = [(eid, emb) for eid, emb in rows if emb and len(emb) == self._vec_dims]
        conn = self._conn()
        for eid, emb in rows:
            conn.execute("DELETE FROM vec_entries WHERE entry_id=?", (eid,))
            conn.execute("INSERT INTO vec_entries(entry_id,embedding) VALUES(?,?)",
                         (eid, sqlite_vec.serialize_float32(emb)))
        self._commit(conn)
        return len(rows)

    def find_duplicate(self, scope: str, title: str, body: str) -> str | None:
        """Entry id of an existing entry with identical title+body, or None."""
        row = self._conn().execute(
            "SELECT id FROM entries WHERE scope=? AND title=? AND body=?",
            (scope, title, body),
        ).fetchone()
        return row["id"] if row else None

    def touch(self, entry_id: str, tags: list[str] | None = None) -> None:
        """Bump updated_at; optionally replace tags (entries + FTS index)."""
        conn = self._conn()
        if tags is not None:
            tags_json = json.dumps(tags, ensure_ascii=False)
            row = conn.execute(
                "SELECT rowid, body, title, tags FROM entries WHERE id=?", (entry_id,)
            ).fetchone()
            if row:
                # entries_fts is external-content: delete+reinsert, as in add().
                conn.execute("DELETE FROM entries_fts WHERE rowid=?", (row["rowid"],))
                conn.execute(
                    "INSERT INTO entries_fts(rowid,body,title,tags) VALUES(?,?,?,?)",
                    (row["rowid"], row["body"], row["title"] or "", tags_json),
                )
            conn.execute(
                "UPDATE entries SET tags=?, updated_at=? WHERE id=?",
                (tags_json, time.time(), entry_id),
            )
        else:
            conn.execute(
                "UPDATE entries SET updated_at=? WHERE id=?", (time.time(), entry_id)
            )
        self._commit(conn)

    def delete(self, entry_id: str) -> None:
        conn = self._conn()
        row = conn.execute(
            "SELECT rowid FROM entries WHERE id=?", (entry_id,)
        ).fetchone()
        if row:
            conn.execute("DELETE FROM entries_fts WHERE rowid=?", (row["rowid"],))
        if self._vec_dims is not None:
            conn.execute("DELETE FROM vec_entries WHERE entry_id=?", (entry_id,))
        conn.execute("DELETE FROM entries WHERE id=?", (entry_id,))
        self._commit(conn)

    # ── read ─────────────────────────────────────────────────────────────────

    def get(self, entry_id: str) -> dict | None:
        row = self._conn().execute(
            "SELECT * FROM entries WHERE id=?", (entry_id,)
        ).fetchone()
        return dict(row) if row else None

    def counts_by_scope(self) -> dict[str, int]:
        """{scope: row count} — cheap tier overview for status views/UI panels."""
        rows = self._conn().execute(
            "SELECT scope, COUNT(*) FROM entries GROUP BY scope"
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def list_entries(
        self,
        scope: str | None = None,
        limit: int = 100,
        order_by: str = "created_at DESC",
    ) -> list[dict]:
        conn = self._conn()
        if scope:
            rows = conn.execute(
                f"SELECT * FROM entries WHERE scope=? ORDER BY {order_by} LIMIT ?",
                (scope, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT * FROM entries ORDER BY {order_by} LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── search ────────────────────────────────────────────────────────────────

    def update_source_tags(self, scope: str, source: str, tags: list[str]) -> int:
        """Update tags for all entries matching scope+source. Returns count updated."""
        conn = self._conn()
        rows = conn.execute(
            "SELECT rowid, id, body, title FROM entries WHERE scope=? AND source=?",
            (scope, source),
        ).fetchall()
        if not rows:
            return 0
        tags_json = json.dumps(tags, ensure_ascii=False)
        now = time.time()
        for row in rows:
            # Delete FTS entry before changing content table to avoid inconsistency.
            conn.execute("DELETE FROM entries_fts WHERE rowid=?", (row["rowid"],))
            conn.execute(
                "UPDATE entries SET tags=?, updated_at=? WHERE rowid=?",
                (tags_json, now, row["rowid"]),
            )
            conn.execute(
                "INSERT INTO entries_fts(rowid,body,title,tags) VALUES(?,?,?,?)",
                (row["rowid"], row["body"] or "", row["title"] or "", tags_json),
            )
        self._commit(conn)
        return len(rows)

    def _tag_filter_sql(self, tags_filter: list[str] | None) -> tuple[str, list]:
        """Return (sql_fragment, params) for filtering entries by tags."""
        if not tags_filter:
            return "", []
        clauses = [
            "EXISTS (SELECT 1 FROM json_each(e.tags) WHERE json_each.value=?)"
            for _ in tags_filter
        ]
        return " AND " + " AND ".join(clauses), list(tags_filter)

    def fts_search(
        self,
        query: str,
        scope: str | None = None,
        top_k: int = 10,
        tags_filter: list[str] | None = None,
        match_all: bool = False,
    ) -> list[dict]:
        """Keyword search for any word of *query*, or only entries holding every
        word with *match_all*."""
        from agent.core.sqlite_util import fts_query
        query = fts_query(query, match_all=match_all)
        if not query:
            return []
        conn = self._conn()
        tag_sql, tag_params = self._tag_filter_sql(tags_filter)
        try:
            if scope:
                rows = conn.execute(
                    f"""SELECT e.*, bm25(entries_fts) AS score
                       FROM entries_fts
                       JOIN entries e ON e.rowid = entries_fts.rowid
                       WHERE entries_fts MATCH ? AND e.scope=?{tag_sql}
                       ORDER BY score LIMIT ?""",
                    (query, scope, *tag_params, top_k),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""SELECT e.*, bm25(entries_fts) AS score
                       FROM entries_fts
                       JOIN entries e ON e.rowid = entries_fts.rowid
                       WHERE entries_fts MATCH ?{tag_sql}
                       ORDER BY score LIMIT ?""",
                    (query, *tag_params, top_k),
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [dict(r) for r in rows]

    def vector_search(
        self,
        embedding: list[float],
        scope: str | None = None,
        top_k: int = 10,
        tags_filter: list[str] | None = None,
    ) -> list[dict]:
        if self._vec_dims is None or self._vec_dims != len(embedding):
            return []
        tag_sql, tag_params = self._tag_filter_sql(tags_filter)
        try:
            import sqlite_vec
            blob = sqlite_vec.serialize_float32(embedding)
            scope_sql, scope_params = (" AND e.scope=?", [scope]) if scope else ("", [])
            conn = self._conn()
            total = conn.execute("SELECT count(*) FROM vec_entries").fetchone()[0]
            # A nearest-neighbour query picks its k rows before scope and tags
            # are looked at, so a crowded scope can push all others out of them.
            # Ask for more until enough match or the table is exhausted.
            k = top_k * 3
            while True:
                k = min(k, _VEC0_MAX_K)
                rows = conn.execute(
                    f"""SELECT ve.entry_id, ve.distance, e.*
                       FROM vec_entries ve
                       JOIN entries e ON e.id = ve.entry_id
                       WHERE ve.embedding MATCH ? AND k=?{scope_sql}{tag_sql}
                       ORDER BY ve.distance LIMIT ?""",
                    (blob, k, *scope_params, *tag_params, top_k),
                ).fetchall()
                if len(rows) >= top_k or k >= total or k == _VEC0_MAX_K:
                    break
                k *= 8
            if len(rows) < top_k and k < total:
                # Measure every matching entry: slow, but this is a big store.
                rows = conn.execute(
                    f"""SELECT ve.entry_id, vec_distance_cosine(ve.embedding, ?) AS distance, e.*
                       FROM entries e
                       JOIN vec_entries ve ON ve.entry_id = e.id
                       WHERE 1{scope_sql}{tag_sql}
                       ORDER BY distance LIMIT ?""",
                    (blob, *scope_params, *tag_params, top_k),
                ).fetchall()
            return [{"score": 1.0 - r["distance"] / 2.0, **dict(r)} for r in rows]
        except Exception:
            logger.warning("memory vector search failed", exc_info=True)
            return []

    def hybrid_search(
        self,
        query: str,
        embedding: list[float] | None = None,
        scope: str | None = None,
        top_k: int = 10,
        tags_filter: list[str] | None = None,
    ) -> list[dict]:
        vec_results = (
            self.vector_search(embedding, scope=scope, top_k=top_k * 2, tags_filter=tags_filter)
            if embedding
            else []
        )
        fts_results = self.fts_search(query, scope=scope, top_k=top_k * 2, tags_filter=tags_filter)

        def _norm(id_score: list[tuple[str, float]]) -> dict[str, float]:
            if not id_score:
                return {}
            scores = [s for _, s in id_score]
            mn, mx = min(scores), max(scores)
            if mx == mn:
                return {i: 1.0 for i, _ in id_score}
            return {i: (s - mn) / (mx - mn) for i, s in id_score}

        vec_norm = _norm([(r["id"], r["score"]) for r in vec_results])
        fts_norm = _norm([(r["id"], -r["score"]) for r in fts_results])

        all_entries: dict[str, dict] = {}
        for r in vec_results:
            all_entries[r["id"]] = r
        for r in fts_results:
            all_entries.setdefault(r["id"], r)

        # Absolute per-source signals for downstream relevance filtering:
        # combined_score is min-max normalized within this result set, so it
        # is relative only — someone always scores high, even on garbage.
        vec_raw = {r["id"]: r["score"] for r in vec_results}
        fts_ids = {r["id"] for r in fts_results}

        combined = []
        for eid, entry in all_entries.items():
            v = vec_norm.get(eid, 0.0)
            b = fts_norm.get(eid, 0.0)
            combined.append((0.6 * v + 0.4 * b, entry))

        combined.sort(key=lambda x: x[0], reverse=True)
        return [{"combined_score": s,
                 "vec_score": vec_raw.get(d["id"]),
                 "fts_hit": d["id"] in fts_ids,
                 **d} for s, d in combined[:top_k]]

    def bump_counter(self, entry_ids: list[str], column: str) -> None:
        """Increment a usage counter (inject_count / used_count) for entries."""
        if column not in ("inject_count", "used_count", "hit_count") or not entry_ids:
            return
        conn = self._conn()
        conn.executemany(
            f"UPDATE entries SET {column} = COALESCE({column}, 0) + 1 WHERE id = ?",
            [(i,) for i in entry_ids],
        )
        self._commit(conn)

    def increment_hit_count(self, entry_id: str) -> None:
        conn = self._conn()
        conn.execute(
            "UPDATE entries SET hit_count = COALESCE(hit_count, 0) + 1, updated_at = ? WHERE id = ?",
            (time.time(), entry_id),
        )
        self._commit(conn)

    def close(self) -> None:
        if hasattr(self._local, "conn"):
            self._local.conn.close()
            del self._local.conn
