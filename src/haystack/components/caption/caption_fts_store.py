# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PostgreSQL-backed caption store and Haystack search component.

Provides BM25-ranked keyword search over video/image captions using
pg_textsearch (github.com/timescale/pg_textsearch). The <@> operator
returns negative BM25 scores (lower = better match) with proper IDF,
TF saturation, and document length normalization.

Schema (2 tables):
    captions    -- one row per caption (source of truth)
    clip_fts    -- one row per clip (aggregated captions with BM25 index)
"""

import logging
import math
import os
import re
import struct
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
import psycopg2.extras

from haystack import component
from haystack.dataclasses import Document

logger = logging.getLogger(__name__)

_DS_RE = re.compile(r"[^a-zA-Z0-9]")
_QUERY_RE = re.compile(r'"([^"]+)"|([^\s"]+)')
_BOOL_OPS = frozenset({"AND", "OR", "NOT"})
_STARTUP_LOCK_TIMEOUT_MS = 30_000


def _sanitize_ds(ds: str) -> str:
    return _DS_RE.sub("", ds).lower()


def _caption_timestamp(value) -> float:
    """Reject values that overflow or underflow PostgreSQL's float32 REAL."""
    try:
        timestamp = float(value)
        if timestamp == 0 and value != 0 and Decimal(str(value)) != 0:
            raise ValueError("Caption timestamp underflows during conversion")
        rounded = struct.unpack("!f", struct.pack("!f", timestamp))[0]
    except (OverflowError, InvalidOperation) as error:
        raise ValueError("Caption timestamps must fit PostgreSQL REAL") from error
    if not math.isfinite(rounded) or (timestamp != 0 and rounded == 0):
        raise ValueError("Caption timestamps must be finite PostgreSQL REAL values")
    return timestamp


def _is_pg_textsearch_corruption(exc: Exception) -> bool:
    message = str(exc).lower()
    return isinstance(exc, psycopg2.errors.DataCorrupted) or any(
        marker in message
        for marker in (
            "datacorrupted",
            "could not read blocks",
            "could not read block",
        )
    )


def _sanitize_caption_query(query: str) -> str:
    """Compile a caption keyword query the same way SIL Wheel compiles FTS5.

    Consecutive bare words become one double-quoted phrase by default. Explicit
    quotes are preserved. AND / OR / NOT stay boolean operators. Hyphens are
    normalized to spaces (so "left-turn" -> "left turn").

        "stop sign"              -> '"stop sign"'
        "homeless on the road"   -> '"homeless on the road"'
        '"red light"'            -> '"red light"'
        '"red light" on the road'-> '"red light" "on the road"'
        "left-turn signal"       -> '"left turn signal"'
        "stop OR sign"           -> '"stop" OR "sign"'
    """
    parts: List[str] = []
    pending: List[str] = []
    for phrase, token in _QUERY_RE.findall(query.replace("-", " ")):
        if phrase:
            if pending:
                parts.append(f'"{" ".join(pending)}"')
                pending = []
            phrase = " ".join(phrase.strip().split())
            if phrase:
                parts.append(f'"{phrase}"')
        elif token:
            if token.upper() in _BOOL_OPS:
                if pending:
                    parts.append(f'"{" ".join(pending)}"')
                    pending = []
                parts.append(token.upper())
            else:
                pending.append(token.strip())
    if pending:
        parts.append(f'"{" ".join(pending)}"')
    return " ".join(parts) if parts else ""


class InvalidCaptionQuery(ValueError):
    """A caption Boolean operator is missing a required operand."""


def _compiled_to_tsquery(compiled: str) -> Optional[str]:
    """Translate a SIL-Wheel-style compiled query into a Postgres tsquery string.

    Phrases become term1 <-> term2 <-> ... (adjacent). Boolean ops map to
    Postgres operators (& | !). Adjacent phrases with no boolean between them
    are AND-ed (FTS5 default). Terms are lowercased for the 'simple' text
    config (no stemming / no stopwords), matching SIL Wheel unicode61.
    Returns None if the compiled query is empty.
    """
    if not compiled:
        return None
    op_map = {"AND": "&", "OR": "|", "NOT": "!"}
    out: List[str] = []
    last_was_term = False
    negate_next = False
    for phrase, token in _QUERY_RE.findall(compiled):
        if phrase:
            words = [w for w in phrase.split() if w]
            if not words:
                continue
            # Quote every lexeme: punctuation must never become tsquery
            # operators. Backslashes and quotes have meaning inside lexemes too.
            safe = [
                "'" + w.lower().replace("\\", "\\\\").replace("'", "''") + "'"
                for w in words
            ]
            term = " <-> ".join(safe) if len(safe) > 1 else safe[0]
            if negate_next:
                # `!` binds tighter than `<->`, so a negated multi-word phrase must
                # be parenthesized: `! (traffic <-> light)`, otherwise Postgres reads
                # `! traffic <-> light` as `(!traffic) <-> light` (wrong meaning).
                term = f"! ({term})" if len(safe) > 1 else f"! {term}"
                negate_next = False
            if last_was_term:
                out.append("&")
            out.append(term)
            last_was_term = True
        elif token and token.upper() in op_map:
            op = op_map[token.upper()]
            if op == "!":
                # Negation is deferred onto its operand (the next phrase). Join it
                # to any preceding term with `&` so "stop NOT sign" -> "stop & ! sign"
                # (never the invalid "stop ! sign").
                if last_was_term:
                    out.append("&")
                negate_next = not negate_next
            else:
                if not last_was_term:
                    raise InvalidCaptionQuery("Boolean operators require search terms.")
                out.append(op)
            last_was_term = False
    if not last_was_term:
        raise InvalidCaptionQuery("Boolean operators require search terms.")
    return " ".join(out) if out else None


def _bm25_positive_text(compiled: str) -> str:
    """Return ranking terms only when every OR branch requires a positive term.

    AND binds more tightly than OR. A branch containing only negated phrases
    can match a clip without any positive ranking term, so the BM25 match gate
    would discard valid members. Return an empty string for those queries and
    let the caller use the complete membership-only path instead.
    """
    words: List[str] = []
    negate_next = False
    branch_has_positive = False
    for phrase, token in _QUERY_RE.findall(compiled):
        if phrase:
            if not negate_next:
                words.extend(phrase.split())
                branch_has_positive = True
            negate_next = False
        elif token:
            up = token.upper()
            if up == "OR":
                if not branch_has_positive:
                    return ""
                branch_has_positive = False
                negate_next = False
            elif up in _BOOL_OPS:
                negate_next = not negate_next if up == "NOT" else False
            else:
                words.append(token)
                branch_has_positive = True
    return " ".join(words) if branch_has_positive else ""


class CaptionFTSStore:
    """PostgreSQL-backed caption store with full-text search.

    Parameters
    ----------
    db_url:
        PostgreSQL connection string (e.g., "postgresql://user:pass@host:5432/captions").
    """

    def __init__(self, db_url: str):
        self.db_url = db_url
        self.conn = psycopg2.connect(db_url)
        try:
            self.conn.autocommit = True
            # IF NOT EXISTS does not serialize PostgreSQL catalog creation.
            # Workers can race on captions' table/type/sequence before there is
            # a table OID to use for the normal caption writer lock. Scope this
            # startup-only session lock to the schema, and retain it across the
            # autocommit DDL and any BM25-to-GIN initialization fallback.
            with self.conn.cursor() as cur:
                cur.execute(
                    "SELECT current_setting('lock_timeout'), setting::int "
                    "FROM pg_settings WHERE name = 'lock_timeout'"
                )
                previous_timeout, previous_ms = cur.fetchone()
                timeout_ms = min(
                    previous_ms or _STARTUP_LOCK_TIMEOUT_MS, _STARTUP_LOCK_TIMEOUT_MS
                )
                cur.execute(
                    "SELECT set_config('lock_timeout', %s, false)",
                    (f"{timeout_ms}ms",),
                )
                try:
                    cur.execute(
                        "SELECT pg_advisory_lock("
                        "hashtext('cvds.caption.initialize'), hashtext(current_schema()))"
                    )
                except psycopg2.errors.LockNotAvailable as error:
                    raise TimeoutError(
                        "Timed out waiting for caption schema initialization lock "
                        f"after {timeout_ms} ms; another worker may still be initializing"
                    ) from error
                finally:
                    # Bound only the startup lock wait. Preserve a stricter
                    # operator setting, and restore it before DDL and requests.
                    cur.execute(
                        "SELECT set_config('lock_timeout', %s, false)",
                        (previous_timeout,),
                    )
                try:
                    self._create_tables()
                    from .caption_collection_store import ensure_collection_tables

                    ensure_collection_tables(self)
                finally:
                    cur.execute(
                        "SELECT pg_advisory_unlock("
                        "hashtext('cvds.caption.initialize'), hashtext(current_schema()))"
                    )
        except BaseException:
            self.conn.close()
            raise

    def for_collection(self, collection_id):
        """Read/write only this collection, retaining explicit legacy fallback."""
        from .caption_collection_store import CollectionCaptionStore

        return CollectionCaptionStore(self, collection_id)

    def _global_view(self):
        from .caption_collection_store import CollectionCaptionStore

        return CollectionCaptionStore(self)

    def _ensure_connection(self) -> None:
        """Reconnect if the connection has been closed (e.g., DB restart).

        The store holds a single persistent connection; this method
        reconnects on demand instead of crashing the entire service
        when Postgres bounces. Should be called at the top of any
        public method that touches `self.conn`.
        """
        try:
            if self.conn.closed:
                logger.warning("CaptionFTSStore: reconnecting (conn was closed)")
                self.conn = psycopg2.connect(self.db_url)
                self.conn.autocommit = True
        except Exception as e:
            logger.warning("CaptionFTSStore: reconnect attempt failed: %s", e)
            self.conn = psycopg2.connect(self.db_url)
            self.conn.autocommit = True

    def _create_tables(self):
        with self.conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS captions (
                    uid SERIAL PRIMARY KEY,
                    clip_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    caption TEXT NOT NULL,
                    data_source TEXT DEFAULT '',
                    start_time REAL DEFAULT -1.0,
                    end_time REAL DEFAULT -1.0
                )
            """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_captions_clip_id ON captions(clip_id)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_captions_model ON captions(model_name)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_captions_ds ON captions(data_source)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS clip_fts (
                    clip_id TEXT PRIMARY KEY,
                    sources TEXT DEFAULT '',
                    captions_text TEXT DEFAULT ''
                )
            """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_clip_fts_sources ON clip_fts(sources)"
            )
            # Maintain the fallback vector even while BM25 is active. Another
            # process can finish recovery between our backend check and write.
            cur.execute(
                "ALTER TABLE clip_fts ADD COLUMN IF NOT EXISTS search_vector tsvector"
            )
            # A previous worker may have recovered from BM25 corruption by
            # installing the GIN index. Keep that shared backend choice on
            # restart instead of rebuilding the failed index behind its back.
            if self._has_tsvector_fallback(cur):
                self._bm25_available = False
                return
            try:
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_clip_fts_bm25 "
                    "ON clip_fts USING bm25(captions_text) "
                    "WITH (text_config='english')"
                )
            except Exception as e:
                logger.warning(
                    "pg_textsearch BM25 index creation failed (extension not installed?): %s. "
                    "Falling back to tsvector/GIN.",
                    e,
                )
                self.conn.rollback()
                self._ensure_tsvector_fallback_index()
                self._bm25_available = False
                return
        self._bm25_available = True

    _BM25_INDEX = "idx_clip_fts_bm25"
    _TSVECTOR_INDEX = "idx_clip_fts_search"
    _TSVECTOR_CONFIG = "simple"

    def _has_tsvector_fallback(self, cur) -> bool:
        """Detect another worker's completed fallback on this caption table."""
        cur.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_index AS i "
            "JOIN pg_class AS c ON c.oid = i.indexrelid "
            "WHERE i.indrelid = 'clip_fts'::regclass AND c.relname = %s)",
            (self._TSVECTOR_INDEX,),
        )
        return cur.fetchone()[0]

    def _ensure_tsvector_fallback_index(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                ALTER TABLE clip_fts
                ADD COLUMN IF NOT EXISTS search_vector tsvector
            """
            )
            # The tsvector path is only a fallback for pg_textsearch failures.
            # Populate missing vectors without rewriting the whole table.
            cur.execute(
                f"""
                UPDATE clip_fts
                SET search_vector = to_tsvector(
                    '{self._TSVECTOR_CONFIG}',
                    COALESCE(captions_text, '')
                )
                WHERE search_vector IS NULL
            """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self._TSVECTOR_INDEX} "
                "ON clip_fts USING GIN(search_vector)"
            )

    def _fallback_to_tsvector_search(self, exc: Exception) -> None:
        logger.warning(
            "pg_textsearch BM25 index failed with %s; falling back to tsvector/GIN.",
            exc,
        )
        self.conn.rollback()
        with self.conn.cursor() as cur:
            cur.execute(f"DROP INDEX IF EXISTS {self._BM25_INDEX}")
        self._ensure_tsvector_fallback_index()
        self._bm25_available = False

    def _update_clip_fts(self, clip_ids: List[str], connection=None):
        connection = connection if connection is not None else self.conn
        with connection.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            if self._bm25_available and self._has_tsvector_fallback(cur):
                self._bm25_available = False
            for clip_id in clip_ids:
                cur.execute(
                    "SELECT caption, data_source FROM captions WHERE clip_id = %s",
                    (clip_id,),
                )
                rows = cur.fetchall()
                if not rows:
                    continue

                all_captions = " ".join(r["caption"] for r in rows)
                sources = " ".join(
                    {_sanitize_ds(r["data_source"]) for r in rows if r["data_source"]}
                )

                cur.execute(
                    f"""
                    INSERT INTO clip_fts (
                        clip_id, sources, captions_text, search_vector
                    )
                    VALUES (%s, %s, %s, to_tsvector('{self._TSVECTOR_CONFIG}', %s))
                    ON CONFLICT (clip_id) DO UPDATE SET
                        sources = EXCLUDED.sources,
                        captions_text = EXCLUDED.captions_text,
                        search_vector = EXCLUDED.search_vector
                """,
                    (clip_id, sources, all_captions, all_captions),
                )

    def _update_clip_fts_with_fallback(self, clip_ids: List[str]):
        try:
            self._update_clip_fts(clip_ids)
        except Exception as exc:
            if not getattr(
                self, "_bm25_available", True
            ) or not _is_pg_textsearch_corruption(exc):
                raise
            self._fallback_to_tsvector_search(exc)
            self._update_clip_fts(clip_ids)

    def insert_captions(
        self,
        clip_id: str,
        caption: str,
        model_name: str,
        data_source: str = "",
        start_time: float = -1.0,
        end_time: float = -1.0,
    ):
        rows = [(clip_id, model_name, caption, data_source, start_time, end_time)]
        self._insert_caption_batches(lambda: [rows], recover_bm25=True)

    @staticmethod
    def _dataframe_batches(df, model_name: str, data_source: str):
        """Convert a frame in bounded chunks, including timestamp validation."""
        required = {"clip_id", "summary"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if df["clip_id"].isna().any():
            raise ValueError("Caption clip IDs must not be null")
        if df["summary"].isna().any():
            raise ValueError("Caption summaries must not be null")
        for start in range(0, len(df), 2000):
            rows = []
            for _, row in df.iloc[start : start + 2000].iterrows():
                rows.append(
                    (
                        row["clip_id"],
                        model_name,
                        row["summary"],
                        data_source,
                        _caption_timestamp(row.get("start_time", -1.0)),
                        _caption_timestamp(row.get("end_time", -1.0)),
                    )
                )
            yield rows

    @classmethod
    def validate_dataframe(cls, df):
        """Validate a staged import without modifying either caption table."""
        for _ in cls._dataframe_batches(df, model_name="", data_source=""):
            pass

    def insert_from_dataframes(self, frames):
        """Commit a multi-file import and its FTS rows in one isolated transaction.

        ``frames`` yields (dataframe, model_name, data_source) tuples from local
        staged files. It must not read remote objects while holding this lock.
        All caption insertion paths serialize; readers continue normally.
        """

        def batches():
            for df, model_name, data_source in frames:
                yield from self._dataframe_batches(df, model_name, data_source)
                del df

        # Staged frames need not be replayable. Any FTS failure rolls back this
        # entire import; only the single/dataframe entry points permit recovery.
        self._insert_caption_batches(batches)

    def _insert_caption_batches(self, batches, *, recover_bm25=False):
        """Atomically insert rows and refresh their aggregates under one writer lock.

        ``batches`` returns an iterator of bounded row batches. Recovery requires
        a replayable input. A session lock stays held across rollback and legacy
        BM25 repair, which must run outside the failed write transaction. Closing
        the dedicated connection releases the lock on every exit path without
        changing the shared reader connection's autocommit mode.
        """
        connection = psycopg2.connect(self.db_url)
        try:
            with connection:
                with connection.cursor() as cur:
                    # regclass respects the DSN's search_path, including tests
                    # and deployments that isolate caption tables by schema.
                    cur.execute(
                        "SELECT pg_advisory_lock('captions'::regclass::oid::bigint)"
                    )
            for attempt in range(2):
                try:
                    with connection:
                        clip_ids = set()
                        with connection.cursor() as cur:
                            for rows in batches():
                                psycopg2.extras.execute_batch(
                                    cur,
                                    "INSERT INTO captions (clip_id, model_name, caption, data_source, start_time, end_time) "
                                    "VALUES (%s, %s, %s, %s, %s, %s)",
                                    rows,
                                )
                                clip_ids.update(row[0] for row in rows)
                        self._update_clip_fts(sorted(clip_ids), connection=connection)
                    break
                except Exception as exc:
                    if (
                        not recover_bm25
                        or attempt
                        or not self._bm25_available
                        or not _is_pg_textsearch_corruption(exc)
                    ):
                        raise
                    # The transaction context has rolled back all new rows.
                    # Repair uses the existing autocommit connection while this
                    # connection continues to exclude other caption writers.
                    self._ensure_connection()
                    self._fallback_to_tsvector_search(exc)
            # Let pg_textsearch maintain its segments. Forcing a merge after
            # every upload can corrupt the pinned 0.6.1 index, even after a
            # successful commit, and make the next worker silently use GIN.
            # Committed captions are immediately searchable without a merge.
        finally:
            connection.close()
        # Some release branches still have a process-local search cache; newer
        # branches read PostgreSQL directly to avoid stale cross-worker hits.
        legacy_cache = getattr(self, "searches", None)
        if legacy_cache is not None:
            legacy_cache.clear()

    def insert_from_dataframe(self, df, model_name: str, data_source: str):
        self._insert_caption_batches(
            lambda: self._dataframe_batches(df, model_name, data_source),
            recover_bm25=True,
        )

    def search(
        self, query: str, limit: int = 5000, data_sources: Optional[List[str]] = None
    ) -> List[str]:
        """Return matching clip_ids ordered best-first (ids only, back-compat)."""

        return [
            clip_id
            for clip_id, _ in self.search_scored(
                query, limit=limit, data_sources=data_sources
            )
        ]

    def search_scored(
        self, query: str, limit: int = 5000, data_sources: Optional[List[str]] = None
    ) -> List[Tuple[str, float]]:
        """Return (clip_id, relevance_score) ordered best-first.

        Scores are normalized so higher = better regardless of backend:
        pg_textsearch BM25 `<@>` returns negative distances (lower = better), so we
        negate them; the tsvector `ts_rank` fallback is already higher = better.
        """

        self._ensure_connection()
        # Read both ownership tables in one statement snapshot. A separate
        # emptiness check could split an atomic legacy/scoped publication.
        return self._global_view().search_scored(query, limit, data_sources)

    def _search_bm25(
        self, cur, query: str, limit: int, data_sources: Optional[List[str]]
    ) -> List[Tuple[str, float]]:
        """BM25 search via pg_textsearch <@> with SIL-Wheel phrase-by-default recall.

        Query compilation mirrors SIL Wheel FTSCaptionStore._sanitize_fts5_query:
        consecutive words become one phrase, so "stop sign" requires the contiguous
        phrase (not bag-of-words). Membership is enforced with to_tsquery / <->;
        BM25 (<@>) only ranks the survivors. Explicit AND/OR/NOT and quoted phrases
        are preserved. Returns (clip_id, -raw_bm25) so higher = better.
        """
        compiled = _sanitize_caption_query(query)
        tsquery = _compiled_to_tsquery(compiled)
        if not tsquery:
            return []
        bm25_text = _bm25_positive_text(compiled)
        if not bm25_text:
            # Pure negation or a negative-only OR branch can match without any
            # positive ranking term. The BM25 gate would lose those members.
            return self._search_membership_only(cur, tsquery, limit, data_sources)

        idx = self._BM25_INDEX
        # Membership uses 'simple' (no stemming / no stopwords) so single-letter
        # tokens like "T" in "T-intersection" survive, matching SIL Wheel unicode61.
        # BM25 ranking still uses the english-configured idx_clip_fts_bm25 index.
        sql = (
            f"SELECT clip_id, captions_text <@> to_bm25query(%s, '{idx}') AS s FROM clip_fts "
            f"WHERE captions_text <@> to_bm25query(%s, '{idx}') < 0 "
            f"AND to_tsvector('{self._TSVECTOR_CONFIG}', captions_text) "
            f"@@ to_tsquery('{self._TSVECTOR_CONFIG}', %s)"
        )
        params: List[Any] = [bm25_text, bm25_text, tsquery]

        if data_sources:
            ds_tokens = [_sanitize_ds(ds) for ds in data_sources if ds]
            ds_patterns = [f"%{tok}%" for tok in ds_tokens if tok]
            if ds_patterns:
                ds_clause = " OR ".join(["sources LIKE %s"] * len(ds_patterns))
                sql += f" AND ({ds_clause})"
                params.extend(ds_patterns)

        sql += " ORDER BY s LIMIT %s"
        params.append(limit)

        cur.execute(sql, params)
        return [(r[0], -float(r[1])) for r in cur.fetchall()]

    def _search_membership_only(
        self, cur, tsquery: str, limit: int, data_sources: Optional[List[str]]
    ) -> List[Tuple[str, float]]:
        """Complete membership when positive ranking terms are not required.

        Runs only the ``to_tsvector @@ to_tsquery`` gate (no BM25 ``<@>``), so
        negation-only branches retain clips lacking every positive term. Return
        a constant 0.0 score and order by clip_id for deterministic limits.
        """
        sql = (
            f"SELECT clip_id FROM clip_fts "
            f"WHERE to_tsvector('{self._TSVECTOR_CONFIG}', captions_text) "
            f"@@ to_tsquery('{self._TSVECTOR_CONFIG}', %s)"
        )
        params: List[Any] = [tsquery]

        if data_sources:
            ds_tokens = [_sanitize_ds(ds) for ds in data_sources if ds]
            ds_patterns = [f"%{tok}%" for tok in ds_tokens if tok]
            if ds_patterns:
                ds_clause = " OR ".join(["sources LIKE %s"] * len(ds_patterns))
                sql += f" AND ({ds_clause})"
                params.extend(ds_patterns)

        sql += " ORDER BY clip_id LIMIT %s"
        params.append(limit)

        cur.execute(sql, params)
        return [(r[0], 0.0) for r in cur.fetchall()]

    def _search_tsvector(
        self, cur, query: str, limit: int, data_sources: Optional[List[str]]
    ) -> List[Tuple[str, float]]:
        """Fallback: tsvector/GIN search with ts_rank (no BM25). Higher = better.

        Uses the same SIL-Wheel phrase-by-default compilation as _search_bm25.
        """
        compiled = _sanitize_caption_query(query)
        tsquery = _compiled_to_tsquery(compiled)
        if not tsquery:
            return []

        sql = (
            f"SELECT clip_id, ts_rank(search_vector, to_tsquery('{self._TSVECTOR_CONFIG}', %s)) AS s FROM clip_fts "
            f"WHERE search_vector @@ to_tsquery('{self._TSVECTOR_CONFIG}', %s)"
        )
        params: List[Any] = [tsquery, tsquery]

        if data_sources:
            ds_tokens = [_sanitize_ds(ds) for ds in data_sources if ds]
            ds_patterns = [f"%{tok}%" for tok in ds_tokens if tok]
            if ds_patterns:
                ds_clause = " OR ".join(["sources LIKE %s"] * len(ds_patterns))
                sql += f" AND ({ds_clause})"
                params.extend(ds_patterns)

        sql += " ORDER BY s DESC LIMIT %s"
        params.append(limit)

        cur.execute(sql, params)
        return [(r[0], float(r[1])) for r in cur.fetchall()]

    def multi_search(
        self,
        queries: List[str],
        limit: int = 5000,
        data_sources: Optional[List[str]] = None,
    ) -> List[str]:
        seen: set = set()
        result: list = []
        for q in queries:
            for clip_id in self.search(q, limit=limit, data_sources=data_sources):
                if clip_id not in seen:
                    seen.add(clip_id)
                    result.append(clip_id)
        return result

    def multi_search_scored(
        self,
        queries: List[str],
        limit: int = 5000,
        data_sources: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Union the OR-keyword matches, keeping the max (best) score per clip_id."""

        best: Dict[str, float] = {}
        for q in queries:
            for clip_id, score in self.search_scored(
                q, limit=limit, data_sources=data_sources
            ):
                if clip_id not in best or score > best[clip_id]:
                    best[clip_id] = score
        return best

    def get(self, clip_id: str, model_name: Optional[str] = None) -> Dict[str, list]:
        return self._global_view().get(clip_id, model_name)

    def count(self) -> Dict[str, int]:
        return self._global_view().count()


@component
class CaptionFTSSearchComponent:
    """Post-retrieval caption keyword filter using PostgreSQL BM25 search.

    Filters documents retrieved by vector search to only include those whose
    clip_id matches a BM25 keyword search on captions (via pg_textsearch).
    Falls back to tsvector/ts_rank if pg_textsearch is not installed.
    Supports data-source filtering.

    If db_url is empty, the component acts as a passthrough (no filtering).
    The store is lazily initialized on first use to avoid blocking pipeline loading.
    """

    def __init__(self, db_url: str = ""):
        self.db_url = db_url
        self._store: Optional[CaptionFTSStore] = None

    @property
    def store(self) -> Optional[CaptionFTSStore]:
        if self._store is None and self.db_url:
            try:
                self._store = CaptionFTSStore(self.db_url)
            except Exception as e:
                logger.warning("Failed to initialize CaptionFTSStore: %s", e)
        return self._store

    @component.output_types(documents=List[Document])
    def run(
        self,
        documents: List[Document],
        caption_query: Optional[str] = None,
        caption_data_sources: Optional[List[str]] = None,
        caption_extra_queries: Optional[List[str]] = None,
        caption_filter: bool = True,
        collection_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Filter and/or annotate vector documents with caption relevance.

        caption_filter=True (default): intersection - keep only documents whose
        captions match (current behavior), each annotated with ``caption_score``.
        caption_filter=False: annotate-only - matched documents get a
        ``caption_score`` but nothing is dropped, so the caller (search.py) can
        union these with the caption-only BM25 matches and re-rank.
        """
        if not caption_query:
            return {"documents": documents}

        # BM25 returns the doc's external clip_id (e.g. "video7020"), but the
        # haystack DocumentWriter rewrites `d.id` to a SHA-256 of content+metadata
        # at ingest time. Match against ANY of d.id, d.meta.clip_id, or
        # d.meta.source_id so we work whether the doc was inserted with a raw id,
        # a caption-keyed clip_id, or a cradio-style pyramid source_id.
        def _doc_keys(d):
            return {d.id, d.meta.get("clip_id"), d.meta.get("source_id")}

        if collection_id and self.store is None:
            raise RuntimeError("Collection caption store is unavailable")

        # Postgres BM25 search via pg_textsearch (scored)
        id_to_score: Dict[str, float] = {}
        if self.store is not None:
            try:
                queries = list(
                    dict.fromkeys([caption_query] + list(caption_extra_queries or []))
                )
                store = (
                    self.store.for_collection(collection_id)
                    if collection_id
                    else self.store
                )
                id_to_score = store.multi_search_scored(
                    queries, data_sources=caption_data_sources
                )
            except Exception as e:
                if collection_id:
                    raise
                logger.warning(
                    "Postgres FTS search failed, falling back to metadata: %s", e
                )

        if id_to_score:

            def _match_score(d):
                keys = _doc_keys(d) & id_to_score.keys()
                return max((id_to_score[k] for k in keys), default=None)

            annotated: List[Document] = []
            for d in documents:
                score = _match_score(d)
                if score is not None:
                    d.meta["caption_score"] = score
                if caption_filter:
                    if score is not None:
                        annotated.append(d)
                else:
                    annotated.append(d)
            return {"documents": annotated}

        if collection_id and self.store is not None:
            # An explicit empty scoped result (including a deletion tombstone)
            # must never resurrect captions from stale vector metadata.
            return {"documents": [] if caption_filter else documents}

        # Fallback: no store or no BM25 matches -> substring match in metadata.
        terms = caption_query.lower().split()

        def _substr_match(d):
            cap = d.meta.get("caption")
            return bool(cap) and all(t in cap.lower() for t in terms)

        if caption_filter:
            return {"documents": [d for d in documents if _substr_match(d)]}
        return {"documents": documents}
