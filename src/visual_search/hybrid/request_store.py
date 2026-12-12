# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Durable adaptive jobs in the shared PostgreSQL service; ambiguous execution is never retried."""

import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from functools import lru_cache
from threading import Lock
from uuid import uuid4

from ..common.refinement_jobs import RefinementJobStore, get_refinement_db_url


def execute(cursor, statement, parameters=()):
    """Execute a statement and return the cursor for a single fetch/row count."""
    cursor.execute(statement, parameters)
    return cursor


def database_now(cursor):
    """Read the authoritative lease clock, including time spent waiting on locks."""
    return float(
        execute(
            cursor, "SELECT EXTRACT(EPOCH FROM clock_timestamp()) AS now"
        ).fetchone()["now"]
    )


class RequestConflict(Exception):
    """An idempotency key identifies a different or legacy operation."""


class QueueFull(Exception):
    """No more queued work can be accepted."""


class LeaseLost(Exception):
    """This worker no longer owns the operation and must stop advancing it."""


class JobStore:
    """Reuse refinement's bounded PostgreSQL pool with an independent job ledger."""

    def __init__(self, db_url=None, *, lease_seconds=90, max_queued=1000):
        if not math.isfinite(lease_seconds) or lease_seconds < 3 or max_queued < 1:
            raise ValueError("Invalid job store limits")
        db_url = get_refinement_db_url() if db_url is None else db_url
        if not db_url or not db_url.strip():
            raise ValueError(
                "REFINEMENT_DB_URL must name the shared PostgreSQL database"
            )
        self.lease_seconds = lease_seconds
        self.max_queued = max_queued
        self._schema_ready = False
        self._schema_lock = Lock()
        self._database = RefinementJobStore(db_url, ensure_schema=False)
        self.db_url = self._database.db_url

    def close(self):
        """Release this process's database connections."""
        self._database.close()

    @classmethod
    def from_env(cls):
        """Share refinement's DSN and one bounded pool per process."""
        if os.getenv("ADAPTIVE_REQUEST_DB_PATH"):
            raise ValueError(
                "Migrate the draft SQLite ledger before removing ADAPTIVE_REQUEST_DB_PATH"
            )
        return cls._from_url(get_refinement_db_url())

    @classmethod
    @lru_cache(maxsize=8)
    def _from_url(cls, db_url):
        return cls(db_url)

    def ensure_schema(self):
        """Create only adaptive tables; never alter the refinement ledger."""
        with self._schema_lock:
            if self._schema_ready:
                return
            with self._database.connection() as conn, conn.cursor() as cur:
                cur.execute("SET LOCAL lock_timeout = '5s'")
                cur.execute("SET LOCAL statement_timeout = '30s'")
                cur.execute("SELECT pg_advisory_xact_lock(1128551233, 0)")
                cur.execute(
                    """CREATE TABLE IF NOT EXISTS adaptive_jobs (
                    job_id TEXT PRIMARY KEY, identity TEXT UNIQUE NOT NULL,
                    collection_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
                    request TEXT NOT NULL, status TEXT NOT NULL, stage TEXT NOT NULL,
                    progress TEXT NOT NULL DEFAULT '{}', result TEXT, error TEXT,
                    created_at DOUBLE PRECISION NOT NULL, started_at DOUBLE PRECISION,
                    finished_at DOUBLE PRECISION, heartbeat_at DOUBLE PRECISION,
                    lease_until DOUBLE PRECISION, token TEXT,
                    error_details TEXT, payload_expired_at DOUBLE PRECISION
                )"""
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS adaptive_jobs_queue ON adaptive_jobs(status, created_at)"
                )
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS adaptive_legacy_keys (identity TEXT PRIMARY KEY)"
                )
                cur.execute(
                    """CREATE TABLE IF NOT EXISTS adaptive_model_attempts (
                    job_id TEXT NOT NULL REFERENCES adaptive_jobs(job_id),
                    call_id TEXT NOT NULL, attempt INTEGER NOT NULL,
                    state TEXT NOT NULL, record TEXT NOT NULL,
                    PRIMARY KEY (job_id, call_id, attempt, state)
                    )"""
                )
            self._schema_ready = True

    @contextmanager
    def connection(self, *, write=True):
        """Borrow a transaction; polling does not create tables or acquire row locks."""
        if write:
            self.ensure_schema()
        with self._database.connection() as conn, conn.cursor() as cur:
            if not write:
                cur.execute("SET TRANSACTION READ ONLY")
            cur.execute("SET LOCAL lock_timeout = '5s'")
            cur.execute("SET LOCAL statement_timeout = '30s'")
            yield cur

    @staticmethod
    def identity(collection_id, key):
        """Scope an idempotency key to its collection without persisting the key."""
        return hashlib.sha256(json.dumps([collection_id, key]).encode()).hexdigest()

    @staticmethod
    def _expire(db):
        """Persist expired leases during a mutation, without requeuing work."""
        now = database_now(db)
        execute(
            db,
            "UPDATE adaptive_jobs SET status='interrupted', finished_at=lease_until, error=%s "
            "WHERE job_id IN (SELECT job_id FROM adaptive_jobs "
            "WHERE status='running' AND lease_until < %s FOR UPDATE SKIP LOCKED)",
            (
                "Worker heartbeat expired. Provider outcome may be ambiguous; reconcile before resubmitting.",
                now,
            ),
        )

    def _existing_submission(self, db, identity, fingerprint):
        """Check replay/conflict precedence under the admission transaction."""
        old = execute(
            db, "SELECT * FROM adaptive_jobs WHERE identity=%s", (identity,)
        ).fetchone()
        if old:
            if old["fingerprint"] != fingerprint:
                raise RequestConflict(
                    "Idempotency-Key already belongs to a different request."
                )
            return self._public(old, database_now(db))
        if execute(
            db, "SELECT 1 FROM adaptive_legacy_keys WHERE identity=%s", (identity,)
        ).fetchone():
            raise RequestConflict(
                "This key belongs to a legacy synchronous operation; reconcile before creating a new job."
            )
        return None

    def submit(self, collection_id, key, request, *, validate_new=None):
        """Replay matching keys, or validate and atomically admit a new job.

        Validation must be read-only: simultaneous new submissions may validate
        more than once, but the final locked recheck admits only one job.
        """
        encoded = json.dumps(
            request, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        identity = self.identity(collection_id, key)
        fingerprint = hashlib.sha256(encoded.encode()).hexdigest()
        validation_error = None
        if validate_new is not None:
            with self.connection() as db:
                execute(db, "SELECT pg_advisory_xact_lock(1128551233, 1)")
                self._expire(db)
                old = self._existing_submission(db, identity, fingerprint)
                if old:
                    return old
            # Registry I/O must hold neither the shared admission lock nor a
            # pooled database connection. Existing-key checks always run first.
            try:
                validate_new()
            except Exception as exc:
                validation_error = exc
        with self.connection() as db:
            # Serialize admission (including the global queue cap), not execution.
            execute(db, "SELECT pg_advisory_xact_lock(1128551233, 1)")
            self._expire(db)
            # A peer may have published a replay/conflict while validation ran.
            # That committed result takes precedence even if validation failed.
            old = self._existing_submission(db, identity, fingerprint)
            if old:
                return old
            if validation_error is not None:
                raise validation_error
            queued = execute(
                db, "SELECT count(*) AS count FROM adaptive_jobs WHERE status='queued'"
            ).fetchone()["count"]
            if queued >= self.max_queued:
                raise QueueFull(
                    "Adaptive queue is full; retry submission later with the same key."
                )
            job_id = uuid4().hex
            execute(
                db,
                "INSERT INTO adaptive_jobs (job_id,identity,collection_id,fingerprint,request,status,stage,created_at) VALUES (%s,%s,%s,%s,%s,'queued','queued',%s)",
                (
                    job_id,
                    identity,
                    collection_id,
                    fingerprint,
                    encoded,
                    database_now(db),
                ),
            )
            return self._public(
                execute(
                    db, "SELECT * FROM adaptive_jobs WHERE job_id=%s", (job_id,)
                ).fetchone(),
                database_now(db),
            )

    def claim(self):
        """Exclusively lease the oldest queued job to one worker."""
        with self.connection() as db:
            self._expire(db)
            row = execute(
                db,
                "SELECT * FROM adaptive_jobs WHERE status='queued' ORDER BY created_at, job_id LIMIT 1 FOR UPDATE SKIP LOCKED",
            ).fetchone()
            if row is None:
                return None
            now, token = database_now(db), uuid4().hex
            clock_sample = (now, time.monotonic())
            execute(
                db,
                "UPDATE adaptive_jobs SET status='running',stage='validating',started_at=%s,heartbeat_at=%s,lease_until=%s,token=%s WHERE job_id=%s",
                (now, now, now + self.lease_seconds, token, row["job_id"]),
            )
            return {
                "job_id": row["job_id"],
                "collection_id": row["collection_id"],
                "request": json.loads(row["request"]),
                "token": token,
                "lease_until": now + self.lease_seconds,
                "clock_sample": clock_sample,
            }

    def advance(self, job_id, token, *, stage=None, counters=None):
        """Update progress and renew a still-owned, unexpired lease."""
        with self.connection() as db:
            row = execute(
                db,
                "SELECT * FROM adaptive_jobs WHERE job_id=%s AND token=%s AND status='running' FOR UPDATE",
                (job_id, token),
            ).fetchone()
            now = database_now(db)
            if row is None or row["lease_until"] < now:
                raise LeaseLost("Adaptive job no longer owns its lease")
            progress = json.loads(row["progress"])
            progress.update(counters or {})
            execute(
                db,
                "UPDATE adaptive_jobs SET stage=%s,progress=%s,heartbeat_at=%s,lease_until=%s WHERE job_id=%s AND token=%s",
                (
                    stage or row["stage"],
                    json.dumps(progress),
                    now,
                    now + self.lease_seconds,
                    job_id,
                    token,
                ),
            )

            return now + self.lease_seconds

    def finish(
        self,
        job_id,
        token,
        *,
        result=None,
        error=None,
        error_details=None,
        deadline=None,
    ):
        """Persist a terminal result only while the worker still owns its lease."""
        with self.connection() as db:
            # Acquire the row before checking time: a lock wait can cross the
            # deadline even when its owner did not modify the row.
            execute(
                db,
                "SELECT job_id FROM adaptive_jobs WHERE job_id=%s FOR UPDATE",
                (job_id,),
            )
            now = database_now(db)
            completed = result is not None
            changed = execute(
                db,
                "UPDATE adaptive_jobs SET status=%s,stage=CASE WHEN %s THEN 'completed' ELSE stage END,result=%s,error=%s,error_details=%s,finished_at=%s,heartbeat_at=%s "
                "WHERE job_id=%s AND token=%s AND status='running' AND lease_until>=EXTRACT(EPOCH FROM clock_timestamp()) AND (%s::double precision IS NULL OR %s > EXTRACT(EPOCH FROM clock_timestamp()))",
                (
                    "completed" if completed else "failed",
                    completed,
                    json.dumps(result, allow_nan=False) if completed else None,
                    error,
                    json.dumps(error_details) if error_details else None,
                    now,
                    now,
                    job_id,
                    token,
                    deadline,
                    deadline,
                ),
            ).rowcount
            if changed != 1:
                raise LeaseLost("Adaptive job no longer owns its lease")

    def interrupt(self, job_id, token, *, code="JOB_DEADLINE_EXCEEDED"):
        """Fence late completions atomically, preserving an ambiguous operation key."""
        with self.connection() as db:
            return (
                execute(
                    db,
                    "UPDATE adaptive_jobs SET status='interrupted',finished_at=%s,error=%s,error_details=%s "
                    "WHERE job_id=%s AND token=%s AND status='running'",
                    (
                        database_now(db),
                        "Adaptive job stopped; provider outcome may be ambiguous. Reconcile before starting another operation.",
                        json.dumps({"code": code}),
                        job_id,
                        token,
                    ),
                ).rowcount
                == 1
            )

    def record_attempt(self, job_id, token, stage, clip, record):
        """Commit private model receipts before dispatch/retry; never expose via polling."""
        encoded = json.dumps({"stage": stage, "clip": clip, **record}, allow_nan=False)
        if len(encoded.encode()) > 8 * 1024 * 1024:
            raise ValueError("Model attempt record exceeds size limit")
        if record["state"] not in {"started", "validated", "rejected", "unresolved"}:
            raise ValueError("Invalid attempt state")
        with self.connection() as db:
            owner = execute(
                db,
                "SELECT status, lease_until FROM adaptive_jobs WHERE job_id=%s AND token=%s FOR UPDATE",
                (job_id, token),
            ).fetchone()
            if not owner or (
                record["state"] == "started"
                and (
                    owner["status"] != "running"
                    or owner["lease_until"] < database_now(db)
                )
            ):
                raise LeaseLost("Cannot dispatch model call without a live job lease")
            # A terminal receipt may arrive while a cancelled call drains. Keep it.
            execute(
                db,
                "INSERT INTO adaptive_model_attempts(job_id,call_id,attempt,state,record) VALUES (%s,%s,%s,%s,%s)",
                (
                    job_id,
                    record["call_id"],
                    record["attempt"],
                    record["state"],
                    encoded,
                ),
            )

    def purge(self, retention_seconds=30 * 86400):
        """Expire large terminal payloads while retaining idempotency tombstones."""
        if not math.isfinite(retention_seconds) or retention_seconds <= 0:
            raise ValueError("Job retention must be positive and finite")
        with self.connection() as db:
            now = database_now(db)
            execute(
                db,
                "DELETE FROM adaptive_model_attempts WHERE job_id IN (SELECT job_id FROM adaptive_jobs "
                "WHERE status IN ('completed','failed','interrupted') AND finished_at<%s)",
                (now - retention_seconds,),
            )
            return execute(
                db,
                "UPDATE adaptive_jobs SET request='{}',result=NULL,payload_expired_at=%s "
                "WHERE status IN ('completed','failed','interrupted') AND finished_at<%s AND payload_expired_at IS NULL",
                (now, now - retention_seconds),
            ).rowcount

    def get(self, collection_id, job_id, *, result=False):
        """Poll committed state without reserving the writer or persisting expiry."""
        with self.connection(write=False) as db:
            if not execute(
                db, "SELECT to_regclass('adaptive_jobs') AS name"
            ).fetchone()["name"]:
                return None
            row = execute(
                db,
                "SELECT * FROM adaptive_jobs WHERE job_id=%s AND collection_id=%s",
                (job_id, collection_id),
            ).fetchone()
            if row is None:
                return None
            # A later mutation persists this same expiry. Lease predicates already
            # fence late workers, so polling never needs to update the database.
            row = dict(row)
            now = database_now(db)
            if row["status"] == "running" and row["lease_until"] < now:
                row.update(
                    status="interrupted",
                    finished_at=row["lease_until"],
                    error="Worker heartbeat expired. Provider outcome may be ambiguous; reconcile before resubmitting.",
                )
            output = self._public(row, now)
            if result and row["status"] == "completed" and row["result"] is not None:
                output["result"] = json.loads(row["result"])
            return output

    def _public(self, row, now):
        """Return customer-visible state without requests or ownership tokens."""
        row = dict(row)
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "stage": row["stage"],
            "progress": json.loads(row["progress"]),
            "created_at": row["created_at"],
            "started_at": row["started_at"],
            "finished_at": row["finished_at"],
            "heartbeat_at": row["heartbeat_at"],
            "elapsed_seconds": max(0, (row["finished_at"] or now) - row["created_at"]),
            "error": row["error"],
            "error_details": (
                json.loads(row["error_details"]) if row.get("error_details") else None
            ),
            "payload_expired": row.get("payload_expired_at") is not None,
        }
