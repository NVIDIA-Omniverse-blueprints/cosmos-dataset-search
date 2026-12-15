# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared metadata job status, immutable uploads, and resumable checkpoints.

PostgreSQL session locks fence simultaneous runners, including retry requests
served by another API replica. If an API worker exits, PostgreSQL releases its
locks and the job can be resumed explicitly from the last completed batch.
"""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import psycopg2
from psycopg2 import sql
from psycopg2.extras import RealDictCursor

from .metadata_updates import (
    COLLECTION_GENERATION_ERROR,
    MetadataValidationError,
    apply_metadata_parquet,
    open_parquet,
)

# Keep the SQL next to this module so source checkouts, wheels and service images
# use the same statements. Values remain bound parameters; only the allowlisted
# progress column identifiers are composed at runtime.
QUERIES = dict(
    statement.split("\n", 1)
    for statement in Path(__file__)
    .with_suffix(".sql")
    .read_text(encoding="utf-8")
    .split("-- name: ")[1:]
)


class MetadataJobNotFound(LookupError):
    pass


class MetadataJobConflict(RuntimeError):
    pass


def lock_key(value: str) -> int:
    return int.from_bytes(
        hashlib.sha256(value.encode()).digest()[:8], "big", signed=True
    )


class MetadataUpdateJobs:
    def __init__(self, db_url: str | None = None):
        self.db_url = (
            db_url
            or os.getenv("METADATA_UPDATE_DB_URL")
            or os.getenv("REFINEMENT_DB_URL")
            or os.getenv("CAPTION_PG_URL")
            or "postgresql://cvds:cvds@localhost:5432/cvds"
        )

    @contextmanager
    def connection(self):
        conn = psycopg2.connect(self.db_url, connect_timeout=5)
        conn.autocommit = True
        try:
            yield conn
        finally:
            conn.close()

    def ensure_schema(self):
        # Serialize lazy initialization across API replicas.
        with self.connection() as conn, conn, conn.cursor() as cur:
            cur.execute(
                QUERIES["schema_lock"],
                (lock_key("metadata-update-schema-v1"),),
            )
            cur.execute(QUERIES["ensure_schema"])
            cur.execute(QUERIES["ensure_collection_generation"])

    def create(
        self,
        collection_id: str,
        data: bytes,
        batch_size: int,
        dry_run: bool,
        *,
        collection_generation: str | None = None,
    ) -> dict:
        parquet = open_parquet(data)
        self.ensure_schema()
        job_id = str(uuid4())
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                QUERIES["create"],
                (
                    job_id,
                    collection_id,
                    collection_generation,
                    data,
                    hashlib.sha256(data).hexdigest(),
                    batch_size,
                    dry_run,
                    parquet.metadata.num_rows,
                ),
            )
        return self.get(collection_id, job_id)

    @staticmethod
    def _read(conn, collection_id: str, job_id: str, *, artifact: bool = False) -> dict:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                QUERIES["read_artifact" if artifact else "read"],
                (job_id, collection_id),
            )
            row = cur.fetchone()
            if not row:
                raise MetadataJobNotFound("Metadata update job not found.")
            result = dict(row)
            result["job_id"] = str(result["job_id"])
            return result

    def get(self, collection_id: str, job_id: str) -> dict:
        with self.connection() as conn:
            row = self._read(conn, collection_id, job_id)
            if row["status"] in ("validating", "updating"):
                with conn.cursor() as cur, conn:
                    cur.execute(QUERIES["try_transaction_lock"], (lock_key(job_id),))
                    if cur.fetchone()[0]:
                        # Check again after acquiring the lock in case a runner just finished.
                        row = self._read(conn, collection_id, job_id)
                        if row["status"] in ("validating", "updating"):
                            row["status"] = "interrupted"
            return row

    def get_by_id(self, job_id: str) -> dict:
        """Resolve a UUID from the shared ingestion job-status endpoint."""
        self.ensure_schema()
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(
                QUERIES["collection_id"],
                (job_id,),
            )
            row = cur.fetchone()
            if not row:
                raise MetadataJobNotFound("Metadata update job not found.")
        return self.get(row[0], job_id)

    def retry(
        self,
        collection_id: str,
        job_id: str,
        *,
        collection_generation: str | None = None,
    ) -> dict:
        with self.connection() as conn, conn, conn.cursor() as cur:
            cur.execute(QUERIES["try_transaction_lock"], (lock_key(job_id),))
            if not cur.fetchone()[0]:
                raise MetadataJobConflict("Metadata update job is still running.")
            row = self._read(conn, collection_id, job_id)
            if row["status"] == "succeeded":
                raise MetadataJobConflict("Metadata update job has already succeeded.")
            if row["collection_generation"] != collection_generation:
                raise MetadataJobConflict(COLLECTION_GENERATION_ERROR)
            cur.execute(
                QUERIES["retry"],
                (job_id,),
            )
        return self.get(collection_id, job_id)

    @staticmethod
    def _progress(conn, job_id: str, **updates):
        retry_increment = updates.pop("retry_increment", 0)
        allowed = {"status", "total_rows", "validated_rows", "completed_rows", "error"}
        if set(updates) - allowed:
            raise ValueError("Unsupported metadata job progress field.")
        assignments = sql.SQL("").join(
            sql.SQL("{} = %s, ").format(sql.Identifier(key)) for key in updates
        )
        with conn.cursor() as cur:
            cur.execute(
                sql.SQL(QUERIES["progress"]).format(assignments=assignments),
                (*updates.values(), retry_increment, job_id),
            )

    def run(
        self,
        collection_id: str,
        job_id: str,
        *,
        client,
        collection_name: str,
        backend: str = "milvus",
    ):
        with self.connection() as conn, conn.cursor() as cur:
            cur.execute(QUERIES["try_session_lock"], (lock_key(job_id),))
            if not cur.fetchone()[0]:
                return
            row = self._read(conn, collection_id, job_id, artifact=True)
            if row["status"] != "queued":
                return
            try:
                # Prevent lost dynamic-field merges between this service's jobs.
                cur.execute(
                    QUERIES["try_session_lock"],
                    (lock_key("metadata:" + collection_id),),
                )
                if not cur.fetchone()[0]:
                    raise MetadataJobConflict(
                        "Another metadata update is running for this collection; retry later."
                    )
                cur.execute(
                    QUERIES["start"],
                    (job_id,),
                )
                # Legacy LanceDB jobs have no trustworthy original generation.
                # Never adopt a replacement collection or reset its checkpoint.
                if (backend == "lancedb") != bool(row["collection_generation"]):
                    raise MetadataJobConflict(COLLECTION_GENERATION_ERROR)
                # apply_metadata_parquet owns the caption lifecycle lock when
                # needed. Its lock-entry failures remain inside this checkpoint;
                # a second outer PostgreSQL session would deadlock on that lock.
                result = apply_metadata_parquet(
                    bytes(row["artifact"]),
                    client=client,
                    collection_name=collection_name,
                    collection_id=collection_id,
                    backend=backend,
                    collection_generation=row["collection_generation"],
                    batch_size=row["batch_size"],
                    completed_rows=row["completed_rows"],
                    dry_run=row["dry_run"],
                    progress=lambda **values: self._progress(conn, job_id, **values),
                )
                self._progress(conn, job_id, **result)
                # Completed uploads are no longer needed for retry; retain the audit hash.
                cur.execute(
                    QUERIES["clear_artifact"],
                    (job_id,),
                )
            except Exception as exc:  # noqa: BLE001
                # Checkpoint every terminal worker failure.
                message = (
                    str(exc)
                    if isinstance(exc, (MetadataValidationError, MetadataJobConflict))
                    else (
                        f"{type(exc).__name__}: update failed; retry resumes from the last completed batch."
                    )
                )
                self._progress(conn, job_id, status="failed", error=message[:2000])
