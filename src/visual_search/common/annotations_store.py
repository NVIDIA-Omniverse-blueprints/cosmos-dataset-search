# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PostgreSQL-backed annotations store."""

import logging
import math
import os
import struct
from contextlib import contextmanager
from typing import Iterator
from uuid import uuid4

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

DEFAULT_DB_URL = "postgresql://cvds:cvds@localhost:5432/cvds_annotations"
_UNSET = object()


def _stored_time(value: float | None) -> float | None:
    """Normalize timestamps to the REAL precision used by the existing table."""
    if value is None:
        return None
    try:
        normalized = struct.unpack("!f", struct.pack("!f", value))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("Timestamp must fit finite REAL storage.") from exc
    if not math.isfinite(normalized):
        raise ValueError("Timestamp must fit finite REAL storage.")
    return normalized


def _annotation_identity(annotation: dict) -> tuple:
    """Match input and returned timestamps despite PostgreSQL's float formatting."""
    return (
        annotation["collection_id"],
        annotation["project_id"],
        annotation["document_id"],
        annotation["label"],
        _stored_time(annotation["start_time"]),
        _stored_time(annotation["end_time"]),
    )


def get_annotations_db_url() -> str:
    return os.getenv("ANNOTATIONS_DB_URL", DEFAULT_DB_URL)


class AnnotationConflictError(ValueError):
    """An identity-changing request would create duplicate annotations."""


class AnnotationsStore:
    def __init__(self, db_url: str | None = None) -> None:
        self.db_url = db_url or get_annotations_db_url()
        self._ensure_schema()

    @contextmanager
    def connection(self) -> Iterator[psycopg2.extensions.connection]:
        conn = psycopg2.connect(
            self.db_url, cursor_factory=psycopg2.extras.RealDictCursor
        )
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS annotations (
                        uid TEXT PRIMARY KEY,
                        collection_id TEXT NOT NULL DEFAULT '',
                        project_id TEXT NOT NULL DEFAULT '',
                        document_id TEXT NOT NULL,
                        label TEXT NOT NULL,
                        start_time REAL,
                        end_time REAL,
                        label_type TEXT NOT NULL DEFAULT 'manual'
                    )
                    """
                )
                cur.execute(
                    """
                    ALTER TABLE annotations
                    ADD COLUMN IF NOT EXISTS project_id TEXT NOT NULL DEFAULT ''
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_annotations_document_id
                    ON annotations(document_id)
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_annotations_collection_label
                    ON annotations(collection_id, label)
                    """
                )
                cur.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_annotations_project_label
                    ON annotations(collection_id, project_id, label)
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS classifiers (
                        collection_id TEXT NOT NULL,
                        label TEXT NOT NULL,
                        coef JSONB NOT NULL,
                        intercept JSONB NOT NULL,
                        trained_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                        PRIMARY KEY (collection_id, label)
                    )
                    """
                )

    def list_annotations(
        self, document_ids: list[str] | None = None, project_id: str | None = None
    ) -> list[dict]:
        query = "SELECT uid, collection_id, project_id, document_id, label, label_type, start_time, end_time FROM annotations"
        params: list = []
        conditions = []
        if document_ids:
            conditions.append("document_id = ANY(%s)")
            params.append(document_ids)
        if project_id is not None:
            conditions.append("project_id = %s")
            params.append(project_id.strip())
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY ctid DESC"
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                return [dict(row) for row in cur.fetchall()]

    def list_labels(
        self, collection_id: str, project_id: str | None = None
    ) -> list[str]:
        normalized = collection_id.strip()
        if not normalized:
            return []
        with self.connection() as conn:
            with conn.cursor() as cur:
                if project_id is not None:
                    cur.execute(
                        """
                        SELECT label FROM annotations
                        WHERE collection_id = %s AND project_id = %s
                        GROUP BY label
                        ORDER BY lower(label) ASC
                        """,
                        (normalized, project_id.strip()),
                    )
                else:
                    cur.execute(
                        """
                        SELECT label FROM annotations
                        WHERE collection_id = %s
                        GROUP BY label
                        ORDER BY lower(label) ASC
                        """,
                        (normalized,),
                    )
                return [row["label"] for row in cur.fetchall()]

    def list_label_counts(
        self, collection_id: str, project_id: str | None = None
    ) -> dict[str, int]:
        normalized = collection_id.strip()
        if not normalized:
            return {}
        with self.connection() as conn:
            with conn.cursor() as cur:
                if project_id is not None:
                    cur.execute(
                        """
                        SELECT label, COUNT(DISTINCT document_id) AS count
                        FROM annotations
                        WHERE collection_id = %s AND project_id = %s
                        GROUP BY label
                        ORDER BY lower(label) ASC
                        """,
                        (normalized, project_id.strip()),
                    )
                else:
                    cur.execute(
                        """
                        SELECT label, COUNT(DISTINCT document_id) AS count
                        FROM annotations
                        WHERE collection_id = %s
                        GROUP BY label
                        ORDER BY lower(label) ASC
                        """,
                        (normalized,),
                    )
                return {row["label"]: row["count"] for row in cur.fetchall()}

    @staticmethod
    def _prepare_annotation(
        document_id: str,
        label: str,
        collection_id: str = "",
        project_id: str = "",
        start_time: float | None = None,
        end_time: float | None = None,
        label_type: str = "manual",
    ) -> dict:
        if label_type not in {"manual", "autolabel"}:
            raise ValueError("label_type must be 'manual' or 'autolabel'.")
        normalized_document_id = document_id.strip()
        if not normalized_document_id:
            raise ValueError("Document ID must not be empty.")
        normalized_label = label.strip()
        if not normalized_label:
            raise ValueError("Label must not be empty.")
        normalized_collection_id = collection_id.strip()
        normalized_project_id = project_id.strip()
        start_time = _stored_time(start_time)
        end_time = _stored_time(end_time)
        if start_time is not None and end_time is not None and start_time >= end_time:
            raise ValueError("start_time must be less than end_time.")

        return {
            "uid": str(uuid4()),
            "collection_id": normalized_collection_id,
            "project_id": normalized_project_id,
            "document_id": normalized_document_id,
            "label": normalized_label,
            "label_type": label_type,
            "start_time": start_time,
            "end_time": end_time,
        }

    @staticmethod
    def _insert_annotations(cur, annotations: list[dict]) -> list[tuple[dict, bool]]:
        """Insert in bounded SQL batches with one identity lock per transaction."""
        if not annotations:
            return []
        # Serialize identity writes for the actual search_path-resolved
        # table. The next lookup sees the previous writer's committed rows.
        # One lock avoids reversed-order batch deadlocks; it does not block readers.
        cur.execute(
            "SELECT pg_advisory_xact_lock('annotations'::regclass::oid::bigint)"
        )
        results = []
        for offset in range(0, len(annotations), 1000):
            batch = annotations[offset : offset + 1000]
            candidates = {}
            for annotation in batch:
                candidates.setdefault(_annotation_identity(annotation), annotation)
            existing_rows = psycopg2.extras.execute_values(
                cur,
                """
                SELECT a.* FROM annotations a
                JOIN (VALUES %s) AS wanted(collection_id, project_id, document_id, label, start_time, end_time)
                  ON a.collection_id = wanted.collection_id
                 AND a.project_id = wanted.project_id
                 AND a.document_id = wanted.document_id
                 AND a.label = wanted.label
                 AND a.start_time IS NOT DISTINCT FROM wanted.start_time
                 AND a.end_time IS NOT DISTINCT FROM wanted.end_time
                """,
                list(candidates),
                template="(%s, %s, %s, %s, %s::real, %s::real)",
                page_size=1000,
                fetch=True,
            )
            by_identity = {}
            for row in existing_rows:
                by_identity.setdefault(_annotation_identity(row), dict(row))
            new = [row for key, row in candidates.items() if key not in by_identity]
            inserted = {}
            if new:
                rows = psycopg2.extras.execute_values(
                    cur,
                    """
                    INSERT INTO annotations(uid, collection_id, project_id, document_id, label, label_type, start_time, end_time)
                    VALUES %s
                    RETURNING uid, collection_id, project_id, document_id, label, label_type, start_time, end_time
                    """,
                    new,
                    template="(%(uid)s, %(collection_id)s, %(project_id)s, %(document_id)s, %(label)s, %(label_type)s, %(start_time)s, %(end_time)s)",
                    page_size=1000,
                    fetch=True,
                )
                inserted = {_annotation_identity(row): dict(row) for row in rows}
            for annotation in batch:
                key = _annotation_identity(annotation)
                created = key not in by_identity
                if created:
                    by_identity[key] = inserted[key]
                results.append((by_identity[key], created))
        return results

    def create_annotation(
        self,
        document_id: str,
        label: str,
        collection_id: str = "",
        project_id: str = "",
        start_time: float | None = None,
        end_time: float | None = None,
        label_type: str = "manual",
    ) -> dict:
        annotation = self._prepare_annotation(
            document_id,
            label,
            collection_id,
            project_id,
            start_time,
            end_time,
            label_type,
        )
        with self.connection() as conn:
            with conn.cursor() as cur:
                [(annotation, _)] = self._insert_annotations(cur, [annotation])
        return annotation

    def create_annotations(
        self,
        document_ids: list[str],
        label: str,
        collection_id: str = "",
        project_id: str = "",
        label_type: str = "manual",
    ) -> list[dict]:
        seen: set[str] = set()
        unique_ids: list[str] = []
        for index, doc_id in enumerate(document_ids):
            normalized = doc_id.strip()
            if not normalized:
                raise ValueError(
                    f"document_ids[{index}]: Document ID must not be empty."
                )
            if normalized not in seen:
                seen.add(normalized)
                unique_ids.append(normalized)

        if not unique_ids:
            raise ValueError("At least one document ID is required.")

        prepared = [
            self._prepare_annotation(
                document_id=doc_id,
                label=label,
                collection_id=collection_id,
                project_id=project_id,
                label_type=label_type,
            )
            for doc_id in unique_ids
        ]
        with self.connection() as conn:
            with conn.cursor() as cur:
                return [item for item, _ in self._insert_annotations(cur, prepared)]

    def get_document_ids_for_labels(
        self,
        collection_id: str,
        labels: list[str],
        project_ids: list[str] | None = None,
    ) -> list[str]:
        normalized_collection_id = collection_id.strip()
        normalized_labels = [label.strip() for label in labels if label.strip()]
        if not normalized_collection_id or not normalized_labels:
            return []

        with self.connection() as conn:
            with conn.cursor() as cur:
                if project_ids:
                    normalized_pids = [p.strip() for p in project_ids if p.strip()]
                    cur.execute(
                        """
                        SELECT document_id FROM annotations
                        WHERE collection_id = %s AND label = ANY(%s) AND project_id = ANY(%s)
                        GROUP BY document_id
                        ORDER BY MAX(ctid) DESC
                        """,
                        (normalized_collection_id, normalized_labels, normalized_pids),
                    )
                else:
                    cur.execute(
                        """
                        SELECT document_id FROM annotations
                        WHERE collection_id = %s AND label = ANY(%s)
                        GROUP BY document_id
                        ORDER BY MAX(ctid) DESC
                        """,
                        (normalized_collection_id, normalized_labels),
                    )
                return [row["document_id"] for row in cur.fetchall()]

    def get_document_ids_excluded_by_labels(
        self,
        collection_id: str,
        labels: list[str],
        project_ids: list[str] | None = None,
    ) -> list[str]:
        normalized_collection_id = collection_id.strip()
        normalized_labels = [label.strip() for label in labels if label.strip()]
        if not normalized_collection_id or not normalized_labels:
            return []

        with self.connection() as conn:
            with conn.cursor() as cur:
                if project_ids:
                    normalized_pids = [p.strip() for p in project_ids if p.strip()]
                    cur.execute(
                        """
                        SELECT document_id FROM annotations
                        WHERE collection_id = %s AND label = ANY(%s) AND project_id = ANY(%s)
                        GROUP BY document_id
                        """,
                        (normalized_collection_id, normalized_labels, normalized_pids),
                    )
                else:
                    cur.execute(
                        """
                        SELECT document_id FROM annotations
                        WHERE collection_id = %s AND label = ANY(%s)
                        GROUP BY document_id
                        """,
                        (normalized_collection_id, normalized_labels),
                    )
                return [row["document_id"] for row in cur.fetchall()]

    def delete_annotation(self, annotation_id: str) -> bool:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM annotations WHERE uid = %s", (annotation_id,))
                return cur.rowcount > 0

    def get_annotation(self, annotation_id: str) -> dict | None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT uid, collection_id, project_id, document_id, label, label_type, start_time, end_time FROM annotations WHERE uid = %s",
                    (annotation_id,),
                )
                row = cur.fetchone()
        return dict(row) if row else None

    def update_annotation_times(
        self,
        annotation_id: str,
        start_time: float | None | object = _UNSET,
        end_time: float | None | object = _UNSET,
    ) -> dict | None:
        """Validate the effective interval and preserve its unique scoped identity."""
        with self.connection() as conn:
            with conn.cursor() as cur:
                # Match create/rename lock ordering: identity lock before row
                # lock. Hold it through commit so another writer cannot create
                # the candidate identity between this check and the update.
                cur.execute(
                    "SELECT pg_advisory_xact_lock('annotations'::regclass::oid::bigint)"
                )
                cur.execute(
                    "SELECT uid, collection_id, project_id, document_id, label, label_type, start_time, end_time FROM annotations WHERE uid = %s FOR UPDATE",
                    (annotation_id,),
                )
                existing = cur.fetchone()
                if existing is None:
                    return None
                effective_start = (
                    existing["start_time"] if start_time is _UNSET else start_time
                )
                effective_end = existing["end_time"] if end_time is _UNSET else end_time
                effective_start = _stored_time(effective_start)
                effective_end = _stored_time(effective_end)
                if (
                    effective_start is not None
                    and effective_end is not None
                    and effective_start >= effective_end
                ):
                    raise ValueError("start_time must be less than end_time.")
                if (effective_start, effective_end) == (
                    _stored_time(existing["start_time"]),
                    _stored_time(existing["end_time"]),
                ):
                    return dict(existing)
                cur.execute(
                    """
                    SELECT 1 FROM annotations
                    WHERE uid <> %s AND collection_id = %s AND project_id = %s
                      AND document_id = %s AND label = %s
                      AND start_time IS NOT DISTINCT FROM %s::real
                      AND end_time IS NOT DISTINCT FROM %s::real
                    LIMIT 1
                    """,
                    (
                        annotation_id,
                        existing["collection_id"],
                        existing["project_id"],
                        existing["document_id"],
                        existing["label"],
                        effective_start,
                        effective_end,
                    ),
                )
                if cur.fetchone() is not None:
                    raise AnnotationConflictError(
                        "Timestamp update conflicts with an existing annotation. "
                        "No annotations were changed."
                    )
                cur.execute(
                    "UPDATE annotations SET start_time = %s, end_time = %s WHERE uid = %s",
                    (effective_start, effective_end, annotation_id),
                )
                cur.execute(
                    "SELECT uid, collection_id, project_id, document_id, label, label_type, start_time, end_time FROM annotations WHERE uid = %s",
                    (annotation_id,),
                )
                row = cur.fetchone()
        return dict(row) if row else None

    def delete_label(self, collection_id: str, label: str) -> int:
        normalized_collection_id = collection_id.strip()
        normalized_label = label.strip()
        if not normalized_collection_id:
            raise ValueError("Collection ID must not be empty.")
        if not normalized_label:
            raise ValueError("Label must not be empty.")
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM annotations WHERE collection_id = %s AND label = %s",
                    (normalized_collection_id, normalized_label),
                )
                return cur.rowcount

    def merge_labels(
        self, collection_id: str, source_label: str, target_label: str
    ) -> int:
        normalized_collection_id = collection_id.strip()
        normalized_source = source_label.strip()
        normalized_target = target_label.strip()
        if not normalized_collection_id:
            raise ValueError("Collection ID must not be empty.")
        if not normalized_source:
            raise ValueError("Source label must not be empty.")
        if not normalized_target:
            raise ValueError("Target label must not be empty.")
        if normalized_source == normalized_target:
            raise ValueError("Source and target labels must be different.")
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE annotations
                    SET label = %s
                    WHERE collection_id = %s AND label = %s
                      AND NOT EXISTS (
                        SELECT 1 FROM annotations a2
                        WHERE a2.collection_id = annotations.collection_id
                          AND a2.document_id = annotations.document_id
                          AND a2.label = %s
                      )
                    """,
                    (
                        normalized_target,
                        normalized_collection_id,
                        normalized_source,
                        normalized_target,
                    ),
                )
                merged = cur.rowcount
                cur.execute(
                    "DELETE FROM annotations WHERE collection_id = %s AND label = %s",
                    (normalized_collection_id, normalized_source),
                )
        return merged

    def upload_annotations(self, items: list[dict]) -> dict[str, int]:
        """Validate the entire import, then commit all new annotations together."""
        prepared = []
        for index, item in enumerate(items):
            try:
                prepared.append(self._prepare_annotation(**item))
            except ValueError as exc:
                raise ValueError(f"annotations[{index}]: {exc}") from exc
            except (TypeError, AttributeError) as exc:
                raise ValueError(
                    f"annotations[{index}]: Invalid annotation fields."
                ) from exc
        created = 0
        skipped = 0
        with self.connection() as conn:
            with conn.cursor() as cur:
                for _, inserted in self._insert_annotations(cur, prepared):
                    if inserted:
                        created += 1
                    else:
                        skipped += 1
        return {"created_count": created, "skipped_count": skipped}

    # --- Classifier methods ---

    def save_classifier(
        self, collection_id: str, label: str, coef: list, intercept: list
    ) -> dict:
        import json

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO classifiers (collection_id, label, coef, intercept)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (collection_id, label) DO UPDATE
                      SET coef = EXCLUDED.coef,
                          intercept = EXCLUDED.intercept,
                          trained_at = now()
                    RETURNING collection_id, label, trained_at
                    """,
                    (collection_id, label, json.dumps(coef), json.dumps(intercept)),
                )
                row = cur.fetchone()
        return dict(row)

    def load_classifier(self, collection_id: str, label: str) -> dict | None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT collection_id, label, coef, intercept, trained_at FROM classifiers WHERE collection_id = %s AND label = %s",
                    (collection_id, label),
                )
                row = cur.fetchone()
        return dict(row) if row else None

    def list_classifiers(self, collection_id: str) -> list[dict]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT label, trained_at FROM classifiers WHERE collection_id = %s ORDER BY lower(label) ASC",
                    (collection_id,),
                )
                return [dict(row) for row in cur.fetchall()]

    def delete_classifier(self, collection_id: str, label: str) -> bool:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM classifiers WHERE collection_id = %s AND label = %s",
                    (collection_id, label),
                )
                return cur.rowcount > 0

    def verify_annotation(self, annotation_id: str) -> dict | None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE annotations SET label_type = 'manual' WHERE uid = %s",
                    (annotation_id,),
                )
                if cur.rowcount == 0:
                    return None
                cur.execute(
                    "SELECT uid, collection_id, project_id, document_id, label, label_type, start_time, end_time FROM annotations WHERE uid = %s",
                    (annotation_id,),
                )
                row = cur.fetchone()
        return dict(row) if row else None

    def rename_label(self, collection_id: str, old_label: str, new_label: str) -> int:
        normalized_collection_id = collection_id.strip()
        normalized_old = old_label.strip()
        normalized_new = new_label.strip()
        if not normalized_collection_id:
            raise ValueError("Collection ID must not be empty.")
        if not normalized_old:
            raise ValueError("Old label must not be empty.")
        if not normalized_new:
            raise ValueError("New label must not be empty.")
        with self.connection() as conn:
            with conn.cursor() as cur:
                # Coordinate with create/batch/upload, timestamp PATCH and renames. Hold
                # this lock through commit so the conflict check and rename are
                # one operation even when another connection creates a label.
                cur.execute(
                    "SELECT pg_advisory_xact_lock('annotations'::regclass::oid::bigint)"
                )
                if normalized_old != normalized_new:
                    cur.execute(
                        """
                        SELECT 1 FROM annotations source
                        JOIN annotations target
                          ON target.collection_id = source.collection_id
                         AND target.project_id = source.project_id
                         AND target.document_id = source.document_id
                         AND target.start_time IS NOT DISTINCT FROM source.start_time
                         AND target.end_time IS NOT DISTINCT FROM source.end_time
                        WHERE source.collection_id = %s AND source.label = %s
                          AND target.label = %s
                        LIMIT 1
                        """,
                        (normalized_collection_id, normalized_old, normalized_new),
                    )
                    if cur.fetchone() is not None:
                        raise AnnotationConflictError(
                            "Rename conflicts with an existing annotation. "
                            "No annotations were changed."
                        )
                cur.execute(
                    "UPDATE annotations SET label = %s WHERE collection_id = %s AND label = %s",
                    (normalized_new, normalized_collection_id, normalized_old),
                )
                return cur.rowcount
