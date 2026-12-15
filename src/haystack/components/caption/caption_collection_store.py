# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Collection-owned captions beside the compatible legacy global caption store.

The state row records an explicit deletion even when the owned tables are empty.
It prevents legacy global captions from reappearing in that collection. A durable
pending manifest lets API deletion resume after a vector-store failure.
Service-written embedding provenance identifies the vector space separately
from caller-supplied caption labels. Lifecycle locks protect both vector stores.
"""

from contextlib import contextmanager

import psycopg2
import psycopg2.extras

from src.haystack.components.caption.caption_fts_store import (
    _bm25_positive_text,
    _compiled_to_tsquery,
    _is_pg_textsearch_corruption,
    _sanitize_caption_query,
    _sanitize_ds,
)


def ensure_collection_tables(store):
    """Install only additive tables, serializing concurrent worker startup."""
    connection = psycopg2.connect(store.db_url)
    try:
        with connection:
            with connection.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock('captions'::regclass::oid::bigint)"
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS collection_caption_state (
                        collection_id TEXT PRIMARY KEY,
                        legacy_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                        pending_delete JSONB
                    )
                """
                )
                cur.execute(
                    "ALTER TABLE collection_caption_state "
                    "ADD COLUMN IF NOT EXISTS delete_generation BIGINT NOT NULL DEFAULT 0"
                )
                cur.execute(
                    "ALTER TABLE collection_caption_state "
                    "ADD COLUMN IF NOT EXISTS embedding_provenance JSONB"
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS collection_caption_publications (
                        collection_id TEXT NOT NULL,
                        publication_id TEXT NOT NULL,
                        entry_id TEXT NOT NULL,
                        generation BIGINT NOT NULL,
                        payload JSONB NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                        PRIMARY KEY (collection_id, publication_id, entry_id)
                    )
                """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_collection_caption_publications_created "
                    "ON collection_caption_publications(created_at)"
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS collection_captions (
                        uid BIGSERIAL PRIMARY KEY,
                        collection_id TEXT NOT NULL,
                        clip_id TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        caption TEXT NOT NULL,
                        data_source TEXT NOT NULL DEFAULT '',
                        start_time REAL DEFAULT -1,
                        end_time REAL DEFAULT -1
                    )
                """
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_collection_captions_identity ON collection_captions(collection_id, clip_id)"
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS collection_clip_fts (
                        collection_id TEXT NOT NULL,
                        clip_id TEXT NOT NULL,
                        sources TEXT NOT NULL DEFAULT '',
                        captions_text TEXT NOT NULL DEFAULT '',
                        search_vector TSVECTOR,
                        PRIMARY KEY (collection_id, clip_id)
                    )
                """
                )
                cur.execute(
                    "SELECT to_regclass('idx_collection_clip_fts_search') IS NOT NULL"
                )
                if not cur.fetchone()[0]:
                    cur.execute("SAVEPOINT scoped_bm25")
                    try:
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_collection_clip_fts_bm25 ON collection_clip_fts USING bm25(captions_text) WITH (text_config='english')"
                        )
                    except psycopg2.Error:
                        cur.execute("ROLLBACK TO SAVEPOINT scoped_bm25")
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_collection_clip_fts_search ON collection_clip_fts USING GIN(search_vector)"
                        )
                    finally:
                        cur.execute("RELEASE SAVEPOINT scoped_bm25")
    finally:
        connection.close()


def _publication_limit(limit):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Publication limit must be a positive integer")
    return limit


def pending_publication_collections(store, limit=20, after=None):
    """Discover bounded pending collections without taking lifecycle locks."""
    store._ensure_connection()
    with store.conn.cursor() as cur:
        cur.execute(
            "SELECT p.collection_id FROM collection_caption_publications p "
            "LEFT JOIN collection_caption_state s USING(collection_id) "
            "WHERE s.pending_delete IS NULL AND (%s IS NULL OR p.collection_id > %s) "
            "GROUP BY p.collection_id ORDER BY p.collection_id LIMIT %s",
            (after, after, _publication_limit(limit)),
        )
        return [row[0] for row in cur.fetchall()]


class CollectionCaptionStore:
    """A scoped view with shared reads and exclusive cross-store mutations."""

    def __init__(self, store, collection_id=None, connection=None, *, _lock_mode=None):
        if collection_id is not None and (
            not isinstance(collection_id, str) or not collection_id.strip()
        ):
            raise ValueError("collection_id must be a nonblank string")
        self.store = store
        self.collection_id = collection_id
        self.connection = connection
        self._lock_mode = _lock_mode

    @contextmanager
    def mutation(self, *, wait=True):
        """Hold an exclusive lifecycle lock across database and vector writes."""
        with self._lifecycle("exclusive", wait=wait) as locked:
            yield locked

    @contextmanager
    def reading(self):
        """Keep provenance stable through a vector search without blocking readers."""
        with self._lifecycle("shared") as locked:
            yield locked

    @contextmanager
    def _lifecycle(self, mode, *, wait=True):
        if self.collection_id is None:
            raise ValueError("Caption lifecycle locking requires a collection")
        if self.connection is not None:
            if self._lock_mode not in ("exclusive", mode):
                raise RuntimeError("Caption write requires a mutation context")
            yield self
            return
        connection = psycopg2.connect(self.store.db_url)
        try:
            with connection:
                with connection.cursor() as cur:
                    # Keep recovery's nonblocking exclusive lock and search's
                    # shared provenance lock in the same collection namespace.
                    lock = "pg_advisory_lock" if wait else "pg_try_advisory_lock"
                    if mode == "shared":
                        lock += "_shared"
                    cur.execute(
                        f"SELECT {lock}('collection_caption_state'::regclass::oid::int, hashtext(%s))",
                        (self.collection_id,),
                    )
                    if not wait and not cur.fetchone()[0]:
                        yield None
                        return
            if mode == "shared":
                # Hold the session lock through ANN without retaining a read
                # transaction's table locks during additive schema setup.
                connection.autocommit = True
            yield type(self)(
                self.store, self.collection_id, connection, _lock_mode=mode
            )
        finally:
            connection.close()

    def _write_connection(self):
        if self.connection is None or self._lock_mode != "exclusive":
            raise RuntimeError("Caption write requires a mutation context")
        return self.connection

    def embedding_provenance(self):
        """Read service-written identity; absent metadata leaves legacy data unknown."""
        self.store._ensure_connection()
        connection = self.connection or self.store.conn
        with connection, connection.cursor() as cur:
            cur.execute(
                "SELECT embedding_provenance FROM collection_caption_state WHERE collection_id = %s",
                (self.collection_id,),
            )
            row = cur.fetchone()
        return row[0] if row else None

    def bind_embedding_provenance(self, provenance):
        """Commit identity before vector writes while retaining the lifecycle lock."""
        connection = self._write_connection()
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("Embedding provenance must be a nonempty dictionary")
        with connection:
            with connection.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO collection_caption_state(collection_id, embedding_provenance)
                    VALUES (%s, %s)
                    ON CONFLICT(collection_id) DO UPDATE
                    SET embedding_provenance = EXCLUDED.embedding_provenance
                """,
                    (self.collection_id, psycopg2.extras.Json(provenance)),
                )

    def clear_embedding_provenance(self):
        """Clear identity only after the caller confirms all vectors were removed."""
        with self._write_connection() as connection:
            with connection.cursor() as cur:
                cur.execute(
                    "UPDATE collection_caption_state SET embedding_provenance = NULL WHERE collection_id = %s",
                    (self.collection_id,),
                )

    def _mutate(self, action):
        connection = self._write_connection()
        for attempt in range(2):
            try:
                with connection:
                    return action(connection)
            except Exception as exc:
                if attempt or not _is_pg_textsearch_corruption(exc):
                    raise
                # The failed write rolled back. Repair while still holding the
                # collection lifecycle lock, then replay the unchanged input.
                with connection:
                    with connection.cursor() as cur:
                        cur.execute("DROP INDEX IF EXISTS idx_collection_clip_fts_bm25")
                        cur.execute(
                            "CREATE INDEX IF NOT EXISTS idx_collection_clip_fts_search ON collection_clip_fts USING GIN(search_vector)"
                        )

    def pending_delete(self):
        self.store._ensure_connection()
        connection = self.connection or self.store.conn
        with connection, connection.cursor() as cur:
            cur.execute(
                "SELECT pending_delete FROM collection_caption_state WHERE collection_id = %s",
                (self.collection_id,),
            )
            row = cur.fetchone()
        return row[0] if row else None

    def delete_generation(self):
        """Read the persistent fence before waiting on a mutation lock."""
        self.store._ensure_connection()
        connection = self.connection or self.store.conn
        with connection, connection.cursor() as cur:
            cur.execute(
                "SELECT delete_generation FROM collection_caption_state WHERE collection_id = %s",
                (self.collection_id,),
            )
            row = cur.fetchone()
        return row[0] if row else 0

    def begin_delete(self, manifest):
        self._write_connection()
        prior = self.pending_delete()
        count_fields = ("keyword_caption_rows_deleted", "keyword_clips_deleted")
        if prior is not None:
            return {name: prior[name] for name in count_fields}

        def apply(connection):
            with connection.cursor() as cur:
                cur.execute(
                    "DELETE FROM collection_caption_publications WHERE collection_id = %s",
                    (self.collection_id,),
                )
                cur.execute(
                    "DELETE FROM collection_captions WHERE collection_id = %s",
                    (self.collection_id,),
                )
                rows = cur.rowcount
                cur.execute(
                    "DELETE FROM collection_clip_fts WHERE collection_id = %s",
                    (self.collection_id,),
                )
                clips = cur.rowcount
                counts = dict(zip(count_fields, (rows, clips)))
                cur.execute(
                    """
                    INSERT INTO collection_caption_state(collection_id, legacy_enabled, pending_delete, delete_generation)
                    VALUES (%s, FALSE, %s, 1)
                    ON CONFLICT(collection_id) DO UPDATE
                    SET legacy_enabled = FALSE, pending_delete = EXCLUDED.pending_delete,
                        delete_generation = collection_caption_state.delete_generation + 1
                """,
                    (self.collection_id, psycopg2.extras.Json({**manifest, **counts})),
                )
                return counts

        counts = self._mutate(apply)
        return counts

    def finish_delete(self):
        with self._write_connection() as connection:
            with connection.cursor() as cur:
                cur.execute(
                    "UPDATE collection_caption_state SET pending_delete = NULL WHERE collection_id = %s",
                    (self.collection_id,),
                )

    def _publication_generation(self, cur):
        cur.execute(
            "SELECT delete_generation, pending_delete FROM collection_caption_state "
            "WHERE collection_id = %s",
            (self.collection_id,),
        )
        state = cur.fetchone()
        if state and state[1] is not None:
            raise RuntimeError(
                "Caption deletion is pending; retry deletion before upload"
            )
        return state[0] if state else 0

    def enqueue_publication(self, publication_id, entries):
        """Persist immutable replay entries before visual writes under this lock.

        A publication ID belongs to one ingest attempt. Repeated pending entries
        are idempotent, but completed IDs must never be enqueued again: completion
        removes their outbox rows rather than retaining an unbounded receipt log.
        """
        if not isinstance(publication_id, str) or not publication_id.strip():
            raise ValueError("publication_id must be a nonblank string")
        payloads = {}
        fields = ("clip_id", "caption", "model_name", "data_source", "indexed_at")
        for entry in entries:
            entry_id = entry.get("entry_id")
            if not isinstance(entry_id, str) or not entry_id.strip():
                raise ValueError("entry_id must be a nonblank string")
            payload = {field: entry[field] for field in fields}
            if any(not isinstance(value, str) for value in payload.values()):
                raise ValueError("Publication payload values must be strings")
            if not payload["clip_id"].strip() or not payload["indexed_at"].strip():
                raise ValueError("Publication clip_id and indexed_at must be nonblank")
            if entry_id in payloads and payloads[entry_id] != payload:
                raise ValueError("A publication entry cannot be overwritten")
            payloads[entry_id] = payload
        if self.connection is None:
            with self.mutation() as locked:
                return locked.enqueue_publication(
                    publication_id,
                    [{"entry_id": key, **value} for key, value in payloads.items()],
                )

        def apply(connection):
            with connection.cursor() as cur:
                generation = self._publication_generation(cur)
                inserted = 0
                for entry_id, payload in payloads.items():
                    cur.execute(
                        "INSERT INTO collection_caption_publications "
                        "(collection_id, publication_id, entry_id, generation, payload) "
                        "VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                        (
                            self.collection_id,
                            publication_id,
                            entry_id,
                            generation,
                            psycopg2.extras.Json(payload),
                        ),
                    )
                    inserted += cur.rowcount
                    cur.execute(
                        "SELECT generation, payload FROM collection_caption_publications "
                        "WHERE collection_id = %s AND publication_id = %s AND entry_id = %s",
                        (self.collection_id, publication_id, entry_id),
                    )
                    if cur.fetchone() != (generation, payload):
                        raise ValueError("A publication entry cannot be overwritten")
                return inserted

        return self._mutate(apply)

    def pending_publications(self, limit=20, after=None, *, include_entries=True):
        """List operations; workers omit payloads and page entries separately."""
        limit = _publication_limit(limit)
        if self.connection is None:
            with self.mutation() as locked:
                return locked.pending_publications(
                    limit, after=after, include_entries=include_entries
                )
        with self._write_connection().cursor() as cur:
            self._publication_generation(cur)
            if not include_entries:
                cur.execute(
                    "SELECT publication_id, MIN(generation) "
                    "FROM collection_caption_publications WHERE collection_id = %s "
                    "AND (%s IS NULL OR publication_id > %s) "
                    "GROUP BY publication_id ORDER BY publication_id LIMIT %s",
                    (self.collection_id, after, after, limit),
                )
                return [
                    {"publication_id": publication_id, "generation": generation}
                    for publication_id, generation in cur.fetchall()
                ]
            cur.execute(
                "WITH selected AS (SELECT DISTINCT publication_id "
                "FROM collection_caption_publications WHERE collection_id = %s "
                "AND (%s IS NULL OR publication_id > %s) "
                "ORDER BY publication_id LIMIT %s) "
                "SELECT p.publication_id, p.generation, p.entry_id, p.payload "
                "FROM collection_caption_publications p JOIN selected s USING(publication_id) "
                "WHERE p.collection_id = %s "
                "ORDER BY p.publication_id, p.entry_id",
                (self.collection_id, after, after, limit, self.collection_id),
            )
            operations = {}
            for publication_id, generation, entry_id, payload in cur.fetchall():
                operation = operations.setdefault(
                    publication_id,
                    {
                        "publication_id": publication_id,
                        "generation": generation,
                        "entries": [],
                    },
                )
                operation["entries"].append({"entry_id": entry_id, **payload})
            return list(operations.values())

    def pending_publication_entries(self, publication_id, limit=20, after=None):
        """Read a bounded payload page so unmatched entries cannot block later ones."""
        limit = _publication_limit(limit)
        if self.connection is None:
            with self.mutation() as locked:
                return locked.pending_publication_entries(publication_id, limit, after)
        with self._write_connection().cursor() as cur:
            self._publication_generation(cur)
            cur.execute(
                "SELECT entry_id, payload FROM collection_caption_publications "
                "WHERE collection_id = %s AND publication_id = %s "
                "AND (%s IS NULL OR entry_id > %s) ORDER BY entry_id LIMIT %s",
                (self.collection_id, publication_id, after, after, limit),
            )
            return [
                {"entry_id": entry_id, **payload}
                for entry_id, payload in cur.fetchall()
            ]

    def publish_publication(self, publication_id, entry_ids=None):
        """Atomically insert captions/FTS and acknowledge selected outbox entries."""
        if self.connection is None:
            with self.mutation() as locked:
                return locked.publish_publication(publication_id, entry_ids)

        def apply(connection):
            with connection.cursor() as cur:
                generation = self._publication_generation(cur)
                identity = (self.collection_id, publication_id)
                cur.execute(
                    "SELECT EXISTS(SELECT 1 FROM collection_caption_publications "
                    "WHERE collection_id = %s AND publication_id = %s AND generation <> %s)",
                    (*identity, generation),
                )
                if cur.fetchone()[0]:
                    cur.execute(
                        "DELETE FROM collection_caption_publications "
                        "WHERE collection_id = %s AND publication_id = %s",
                        identity,
                    )
                    return 0
                predicate = "collection_id = %s AND publication_id = %s"
                parameters = list(identity)
                if entry_ids is not None:
                    predicate += " AND entry_id = ANY(%s)"
                    parameters.append(list(entry_ids))
                cur.execute(
                    "SELECT entry_id, payload FROM collection_caption_publications WHERE "
                    + predicate
                    + " ORDER BY entry_id",
                    parameters,
                )
                entries = cur.fetchall()
                rows = [
                    (
                        self.collection_id,
                        payload["clip_id"],
                        payload["model_name"],
                        payload["caption"],
                        payload["data_source"],
                        -1.0,
                        -1.0,
                    )
                    for _, payload in entries
                ]
                if rows:
                    self._insert_caption_rows(cur, rows)
                    cur.execute(
                        "DELETE FROM collection_caption_publications WHERE "
                        + predicate,
                        parameters,
                    )
                return len(rows)

        return self._mutate(apply)

    def cancel_publications(self, clip_ids=None):
        """Cancel pending entries under the same collection lock as native deletion."""
        if self.connection is None:
            with self.mutation() as locked:
                return locked.cancel_publications(clip_ids)

        def apply(connection):
            with connection.cursor() as cur:
                predicate = "collection_id = %s"
                parameters = [self.collection_id]
                if clip_ids is not None:
                    predicate += " AND payload->>'clip_id' = ANY(%s)"
                    parameters.append(list(clip_ids))
                cur.execute(
                    "DELETE FROM collection_caption_publications WHERE " + predicate,
                    parameters,
                )
                return cur.rowcount

        return self._mutate(apply)

    def insert_captions(
        self,
        clip_id,
        caption,
        model_name,
        data_source="",
        start_time=-1.0,
        end_time=-1.0,
    ):
        import pandas as pd

        frame = pd.DataFrame(
            [
                {
                    "clip_id": clip_id,
                    "summary": caption,
                    "start_time": start_time,
                    "end_time": end_time,
                }
            ]
        )
        self.insert_from_dataframe(frame, model_name, data_source)

    def insert_from_dataframe(self, df, model_name, data_source):
        if self.connection is None:
            with self.mutation() as locked:
                return locked.insert_from_dataframe(df, model_name, data_source)
        if self.pending_delete() is not None:
            raise RuntimeError(
                "Caption deletion is pending; retry deletion before upload"
            )
        missing = {"clip_id", "summary"} - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        rows = [
            (
                self.collection_id,
                str(row["clip_id"]),
                str(model_name),
                str(row["summary"]),
                str(data_source),
                float(row.get("start_time", -1)),
                float(row.get("end_time", -1)),
            )
            for _, row in df.iterrows()
        ]
        if not rows:
            return

        def apply(connection):
            with connection.cursor() as cur:
                self._insert_caption_rows(cur, rows)

        self._mutate(apply)

    def _insert_caption_rows(self, cur, rows):
        """Maintain scoped text and both FTS backends in the caller transaction."""
        psycopg2.extras.execute_batch(
            cur,
            "INSERT INTO collection_captions(collection_id, clip_id, model_name, caption, data_source, start_time, end_time) VALUES (%s,%s,%s,%s,%s,%s,%s)",
            rows,
        )
        for clip_id in sorted({row[1] for row in rows}):
            cur.execute(
                "SELECT caption, data_source FROM collection_captions WHERE collection_id = %s AND clip_id = %s ORDER BY uid",
                (self.collection_id, clip_id),
            )
            captions = cur.fetchall()
            text = " ".join(row[0] for row in captions)
            sources = " ".join(
                sorted({_sanitize_ds(row[1]) for row in captions if row[1]})
            )
            cur.execute(
                """
                INSERT INTO collection_clip_fts(collection_id, clip_id, sources, captions_text, search_vector)
                VALUES (%s,%s,%s,%s,to_tsvector('simple',%s))
                ON CONFLICT(collection_id,clip_id) DO UPDATE
                SET sources = EXCLUDED.sources, captions_text = EXCLUDED.captions_text,
                    search_vector = EXCLUDED.search_vector
            """,
                (self.collection_id, clip_id, sources, text, text),
            )

    def _scope_predicate(self, scoped, alias="c"):
        if self.collection_id is None:
            return "TRUE", []
        if scoped:
            return f"{alias}.collection_id = %s", [self.collection_id]
        return (
            "COALESCE((SELECT legacy_enabled FROM collection_caption_state WHERE collection_id = %s), TRUE) "
            "AND NOT EXISTS(SELECT 1 FROM collection_clip_fts AS owned WHERE owned.collection_id = %s "
            f"AND owned.clip_id = {alias}.clip_id)",
            [self.collection_id, self.collection_id],
        )

    def _read_rows(self):
        parts, parameters = [], []
        for table, scoped in (("captions", False), ("collection_captions", True)):
            predicate, values = self._scope_predicate(scoped)
            parts.append(
                f"SELECT clip_id, model_name, caption, start_time, end_time FROM {table} c WHERE {predicate}"
            )
            parameters.extend(values)
        return " UNION ALL ".join(parts), parameters

    def get(self, clip_id, model_name=None):
        self.store._ensure_connection()
        query, parameters = self._read_rows()
        query = f"SELECT model_name, caption, start_time, end_time FROM ({query}) captions WHERE clip_id = %s"
        parameters.append(clip_id)
        if model_name:
            query += " AND model_name = %s"
            parameters.append(model_name)
        query += " ORDER BY model_name, start_time"
        with self.store.conn.cursor() as cur:
            cur.execute(query, parameters)
            rows = cur.fetchall()
        result = {}
        for model, caption, start, end in rows:
            result.setdefault(model, []).append(
                {
                    "caption": caption,
                    "start_time": None if start == -1 else start,
                    "end_time": None if end == -1 else end,
                }
            )
        return result or ({model_name: []} if model_name else {})

    def count(self):
        self.store._ensure_connection()
        query, parameters = self._read_rows()
        with self.store.conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT clip_id) FROM ({query}) captions",
                parameters,
            )
            rows, clips = cur.fetchone()
        return {"total_captions": rows, "unique_clips": clips}

    def search_scored(
        self, query, limit=5000, data_sources=None, _retry=True, _force_tsvector=False
    ):
        self.store._ensure_connection()
        compiled = _sanitize_caption_query(query.replace("-", " "))
        tsquery = _compiled_to_tsquery(compiled)
        if not tsquery:
            return []
        with self.store.conn.cursor() as cur:
            if (
                not _force_tsvector
                and self.store._bm25_available
                and self.store._has_tsvector_fallback(cur)
            ):
                self.store._bm25_available = False
            cur.execute(
                "SELECT EXISTS(SELECT 1 FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid WHERE i.indrelid = 'collection_clip_fts'::regclass AND c.relname = 'idx_collection_clip_fts_bm25')"
            )
            scoped_bm25 = cur.fetchone()[0] and not _force_tsvector
            parts, parameters = [], []
            for table, scoped, bm25, index in (
                (
                    "clip_fts",
                    False,
                    self.store._bm25_available and not _force_tsvector,
                    self.store._BM25_INDEX,
                ),
                (
                    "collection_clip_fts",
                    True,
                    scoped_bm25,
                    "idx_collection_clip_fts_bm25",
                ),
            ):
                predicate, scope_parameters = self._scope_predicate(scoped)
                positive = _bm25_positive_text(compiled)
                vector = (
                    "to_tsvector('simple', c.captions_text)"
                    if bm25 or _force_tsvector
                    else "c.search_vector"
                )
                if bm25 and positive:
                    score = f"COALESCE(-(c.captions_text <@> to_bm25query(%s, '{index}')), 0.0)"
                    values = [positive]
                elif bm25:
                    score, values = "0.0", []
                else:
                    score = f"ts_rank({vector}, to_tsquery('simple', %s))"
                    values = [tsquery]
                # The lexical predicate determines membership. BM25 may not
                # rank stop words or newly committed segments yet; a zero
                # ranking score must never hide a committed matching caption.
                sql = f"SELECT c.clip_id, {score} AS score FROM {table} c WHERE {vector} @@ to_tsquery('simple', %s) AND ({predicate})"
                values.extend([tsquery, *scope_parameters])
                patterns = [
                    f"%{_sanitize_ds(source)}%"
                    for source in data_sources or []
                    if source and _sanitize_ds(source)
                ]
                if patterns:
                    sql += (
                        " AND ("
                        + " OR ".join("c.sources LIKE %s" for _ in patterns)
                        + ")"
                    )
                    values.extend(patterns)
                parts.append(sql)
                parameters.extend(values)
            statement = (
                "SELECT clip_id, MAX(score) FROM ("
                + " UNION ALL ".join(parts)
                + ") matches GROUP BY clip_id ORDER BY MAX(score) DESC, clip_id LIMIT %s"
            )
            try:
                cur.execute(statement, [*parameters, limit])
            except psycopg2.Error as exc:
                if not _retry:
                    raise
                if _is_pg_textsearch_corruption(exc):
                    # Reads do not repair or permanently disable indexes.
                    # Compute vectors from the committed aggregate text while
                    # a writer repairs BM25, including before GIN is installed.
                    return self.search_scored(
                        query, limit, data_sources, _retry=False, _force_tsvector=True
                    )
                cur.execute(
                    "SELECT to_regclass('idx_collection_clip_fts_bm25') IS NULL"
                )
                scoped_changed = scoped_bm25 and cur.fetchone()[0]
                cur.execute("SELECT to_regclass('idx_clip_fts_bm25') IS NULL")
                legacy_missing = self.store._bm25_available and cur.fetchone()[0]
                legacy_changed = (
                    self.store._bm25_available
                    and self.store._has_tsvector_fallback(cur)
                )
                if not (scoped_changed or legacy_missing or legacy_changed):
                    raise
                if legacy_changed:
                    self.store._bm25_available = False
                return self.search_scored(
                    query, limit, data_sources, _retry=False, _force_tsvector=True
                )
            return [(clip, float(score)) for clip, score in cur.fetchall()]

    def search(self, query, limit=5000, data_sources=None):
        return [clip for clip, _ in self.search_scored(query, limit, data_sources)]

    def multi_search_scored(self, queries, limit=5000, data_sources=None):
        result = {}
        for query in queries:
            for clip, score in self.search_scored(query, limit, data_sources):
                result[clip] = max(result.get(clip, score), score)
        return result

    def multi_search(self, queries, limit=5000, data_sources=None):
        return list(self.multi_search_scored(queries, limit, data_sources))
