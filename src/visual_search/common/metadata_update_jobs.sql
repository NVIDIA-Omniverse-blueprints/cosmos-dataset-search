-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Statements are delimited by the name comments and executed independently.

-- name: schema_lock
SELECT pg_advisory_xact_lock(%s);

-- name: try_transaction_lock
SELECT pg_try_advisory_xact_lock(%s);

-- name: try_session_lock
SELECT pg_try_advisory_lock(%s);

-- name: ensure_schema
CREATE TABLE IF NOT EXISTS metadata_update_jobs (
    job_id UUID PRIMARY KEY,
    collection_id TEXT NOT NULL,
    collection_generation TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    artifact BYTEA,
    artifact_sha256 TEXT NOT NULL,
    batch_size INTEGER NOT NULL,
    dry_run BOOLEAN NOT NULL,
    total_rows BIGINT NOT NULL,
    validated_rows BIGINT NOT NULL DEFAULT 0,
    completed_rows BIGINT NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    retries INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- name: ensure_collection_generation
-- Avoid an exclusive table lock on every status poll after migration.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_attribute
        WHERE attrelid = 'metadata_update_jobs'::regclass
          AND attname = 'collection_generation' AND NOT attisdropped
    ) THEN
        ALTER TABLE metadata_update_jobs ADD COLUMN collection_generation TEXT;
    END IF;
END $$;

-- name: create
INSERT INTO metadata_update_jobs
    (job_id, collection_id, collection_generation, artifact, artifact_sha256,
     batch_size, dry_run, total_rows)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s);

-- name: read
SELECT job_id, collection_id, collection_generation, status, artifact_sha256,
    batch_size, dry_run, total_rows, validated_rows, completed_rows, attempts, retries, error,
    created_at, updated_at
FROM metadata_update_jobs WHERE job_id = %s AND collection_id = %s;

-- name: read_artifact
SELECT * FROM metadata_update_jobs WHERE job_id = %s AND collection_id = %s;

-- name: collection_id
SELECT collection_id FROM metadata_update_jobs WHERE job_id = %s;

-- name: retry
UPDATE metadata_update_jobs SET status = 'queued', error = NULL, updated_at = now()
WHERE job_id = %s;

-- name: progress
UPDATE metadata_update_jobs
SET {assignments} retries = retries + %s, updated_at = now()
WHERE job_id = %s;

-- name: start
UPDATE metadata_update_jobs
SET attempts = attempts + 1, status = 'validating', error = NULL, updated_at = now()
WHERE job_id = %s;

-- name: clear_artifact
UPDATE metadata_update_jobs SET artifact = NULL WHERE job_id = %s;
