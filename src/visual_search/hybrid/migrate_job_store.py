# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import a stopped draft SQLite ledger into the shared PostgreSQL database."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

from psycopg2 import sql

from .request_store import JobStore, RequestConflict, execute

COLUMNS = (
    "job_id",
    "identity",
    "collection_id",
    "fingerprint",
    "request",
    "status",
    "stage",
    "progress",
    "result",
    "error",
    "created_at",
    "started_at",
    "finished_at",
    "heartbeat_at",
    "lease_until",
    "token",
    "error_details",
    "payload_expired_at",
)


def migrate(path, store):
    """Atomically preserve jobs/keys; never resume an imported nonterminal job.

    Stop all source/target APIs and workers first. The source is read-only.
    Repeating an import is safe; conflicting target identities abort the import.
    """
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as source:
        source.row_factory = sqlite3.Row
        source.execute("BEGIN")
        tables = {
            r[0]
            for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if not tables.intersection({"adaptive_jobs", "adaptive_requests"}):
            raise ValueError("Source contains no adaptive ledger")
        jobs = (
            source.execute("SELECT * FROM adaptive_jobs")
            if "adaptive_jobs" in tables
            else ()
        )
        counts = {"jobs": 0, "legacy_keys": 0}
        with store.connection() as target:
            target.execute("SELECT pg_advisory_xact_lock(1128551233, 1)")
            for record in jobs:
                row = dict(record)
                previous = execute(
                    target,
                    "SELECT job_id,fingerprint FROM adaptive_jobs WHERE identity=%s",
                    (row["identity"],),
                ).fetchone()
                if previous:
                    if (
                        previous["job_id"] != row["job_id"]
                        or previous["fingerprint"] != row["fingerprint"]
                    ):
                        raise RequestConflict(
                            "Target contains a conflicting adaptive operation"
                        )
                    continue
                if row["status"] in {"queued", "running"}:
                    row.update(
                        status="interrupted",
                        finished_at=time.time(),
                        token=None,
                        error="Draft ledger migrated; reconcile before starting another operation.",
                        error_details=json.dumps({"code": "LEDGER_MIGRATED"}),
                    )
                statement = sql.SQL(
                    "INSERT INTO adaptive_jobs ({}) VALUES ({})"
                ).format(
                    sql.SQL(",").join(map(sql.Identifier, COLUMNS)),
                    sql.SQL(",").join(sql.Placeholder() for _ in COLUMNS),
                )
                target.execute(statement, [row.get(name) for name in COLUMNS])
                counts["jobs"] += 1
            if "adaptive_requests" in tables:
                for row in source.execute("SELECT identity FROM adaptive_requests"):
                    target.execute(
                        "INSERT INTO adaptive_legacy_keys(identity) VALUES (%s) ON CONFLICT DO NOTHING",
                        (row["identity"],),
                    )
                    counts["legacy_keys"] += target.rowcount
        return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sqlite",
        required=True,
        help="Read-only source ledger; stop APIs and workers first",
    )
    args = parser.parse_args()
    store = JobStore()
    try:
        print(json.dumps(migrate(args.sqlite, store)))
    finally:
        store.close()


if __name__ == "__main__":
    main()
