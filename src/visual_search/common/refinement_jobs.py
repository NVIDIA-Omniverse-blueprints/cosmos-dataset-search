# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Durable PostgreSQL storage for reusable refinement contexts and jobs.

The API process stores an immutable fast-result context, then may queue any
number of intent-specific jobs against it.  A separate worker claims jobs with
a lease, checkpoints stage outputs, and records progress and terminal results.
Keeping this state in PostgreSQL makes it visible to every Gunicorn worker and
recoverable after an API or refinement-worker restart.

This module deliberately stores JSON-safe model provenance and canonical media
references only.  It rejects presigned asset URLs and common credential fields
in candidate snapshots.
"""

from __future__ import annotations

import json
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from threading import BoundedSemaphore, Lock
from typing import Any, Iterator, Mapping, Optional, Sequence
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

import psycopg2
import psycopg2.extras
import psycopg2.pool
from pydantic import BaseModel

from .refinement_contract import (
    REFINEMENT_INTENT_MAX_LENGTH,
    RefinementAccepted,
    RefinementContext,
    RefinementJobStatus,
    RefinementJobStatusResponse,
    RefinementLinks,
    RefinementMethod,
    RefinementProgressStep,
    RefinementStepStatus,
)
from .multicamera import CameraRefinementContext

DEFAULT_REFINEMENT_DB_URL = "postgresql://cvds:cvds@localhost:5432/cvds"
DEFAULT_CONTEXT_TTL_SECONDS = 21_600
DEFAULT_JOB_RETENTION_SECONDS = 86_400
DEFAULT_QUEUE_TTL_SECONDS = 3_600
DEFAULT_MAX_QUEUED_JOBS = 1_000
DEFAULT_MAX_QUEUED_JOBS_PER_COLLECTION = 100
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_POLL_AFTER_MS = 2_000
DEFAULT_DB_POOL_MIN_SIZE = 1
DEFAULT_DB_POOL_MAX_SIZE = 8
DEFAULT_DB_POOL_ACQUIRE_TIMEOUT_SECONDS = 30.0
REFINEMENT_SCHEMA_VERSION = 1
_REFINEMENT_SCHEMA_LOCK_NAMESPACE = 1_126_093
_REFINEMENT_SCHEMA_LOCK_KEY = 0
_REFINEMENT_ADMISSION_LOCK_KEY = 1

_TERMINAL_STATUSES = {
    RefinementJobStatus.SUCCEEDED,
    RefinementJobStatus.SUCCEEDED_WITH_WARNINGS,
    RefinementJobStatus.FAILED,
    RefinementJobStatus.CANCELLED,
}
_SENSITIVE_SNAPSHOT_KEYS = {
    "access_token",
    "access_key",
    "api_key",
    "apikey",
    "authorization",
    "aws_access_key_id",
    "aws_secret_access_key",
    "bearer",
    "client_secret",
    "cookie",
    "credentials",
    "password",
    "passwd",
    "private_key",
    "refresh_token",
    "secret",
    "secret_access_key",
    "secret_key",
    "session_token",
    "set_cookie",
}
_SIGNED_URL_QUERY_KEYS = {
    "awsaccesskeyid",
    "googleaccessid",
    "key-pair-id",
    "policy",
    "sig",
    "x-amz-credential",
    "x-amz-security-token",
    "x-amz-signature",
    "x-goog-credential",
    "x-goog-signature",
    "signature",
    "token",
}
_SENSITIVE_KEY_SUFFIXES = (
    "_access_key",
    "_api_key",
    "_authorization",
    "_cookie",
    "_credentials",
    "_password",
    "_private_key",
    "_secret",
    "_secret_key",
    "_session_token",
    "_token",
)


def _normalize_snapshot_key(key: Any) -> str:
    """Normalize JSON keys so punctuation/casing variants cannot evade checks."""

    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key).strip())
    normalized = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return normalized


def _is_sensitive_snapshot_key(key: Any, parent_path: str) -> bool:
    normalized = _normalize_snapshot_key(key)
    # This field is a database/configuration *name*, not secret material.  It is
    # only allowed in the tightly validated media descriptor.
    if normalized == "storage_secrets" and parent_path.endswith(".media"):
        return False
    if normalized in _SENSITIVE_SNAPSHOT_KEYS:
        return True
    return normalized.startswith(
        (
            "authorization_",
            "cookie_",
            "credentials_",
            "password_",
            "secret_",
            "token_",
        )
    ) or normalized.endswith(_SENSITIVE_KEY_SUFFIXES)


def _is_signed_url_query_key(key: str) -> bool:
    normalized = key.strip().lower()
    return (
        normalized in _SIGNED_URL_QUERY_KEYS
        or normalized.startswith("x-amz-")
        or normalized.startswith("x-goog-")
    )


def get_refinement_db_url() -> str:
    """Return the refinement database URL using the shared DB as a fallback."""

    return os.getenv(
        "REFINEMENT_DB_URL",
        os.getenv("ANNOTATIONS_DB_URL", DEFAULT_REFINEMENT_DB_URL),
    )


class RefinementJobStoreError(RuntimeError):
    """Base class for expected refinement-store failures."""


class RefinementJobStoreUnavailable(RefinementJobStoreError):
    """The PostgreSQL service could not be reached or the connection was lost."""


class RefinementJobNotFound(RefinementJobStoreError):
    """The requested job, result, or detail does not exist."""


class RefinementContextNotFound(RefinementJobStoreError):
    """The requested context does not exist in the caller's scope."""


class RefinementContextExpired(RefinementJobStoreError):
    """The requested context can no longer start a refinement job."""


class RefinementJobQueueFull(RefinementJobStoreError):
    """The bounded pending-job queue cannot admit more work."""


class RefinementSchemaMigrationRequired(RefinementJobStoreError):
    """The database contains an unsupported experimental refinement schema."""


class RefinementJobInvalidState(RefinementJobStoreError):
    """The requested state transition is not valid for the current job."""


class RefinementJobLeaseLost(RefinementJobStoreError):
    """A worker no longer owns the lease required to mutate a job."""


class UnsafeRefinementSnapshot(RefinementJobStoreError, ValueError):
    """A candidate snapshot contains unsafe or structurally invalid data."""


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        return value.dict()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_value(value: Any) -> Any:
    """Copy a value into a deterministic, JSON-compatible representation."""

    return json.loads(
        json.dumps(
            value,
            default=_json_default,
            allow_nan=False,
            separators=(",", ":"),
        )
    )


def _model_json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")
        return json.loads(value.json())
    return _json_value(value)


def _walk_for_credentials(value: Any, path: str = "snapshot") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if _is_sensitive_snapshot_key(key, path):
                raise UnsafeRefinementSnapshot(
                    f"{path}.{key} may not contain credentials."
                )
            _walk_for_credentials(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_for_credentials(child, f"{path}[{index}]")
    elif isinstance(value, str):
        stripped = value.strip()
        if stripped.lower().startswith("data:"):
            raise UnsafeRefinementSnapshot(
                f"{path} may not contain an inline data URL."
            )
        if "://" not in stripped:
            return
        parsed = urlsplit(stripped)
        if parsed.username is not None or parsed.password is not None:
            raise UnsafeRefinementSnapshot(
                f"{path} may not contain URL-embedded credentials."
            )
        query_keys = {key for key, _ in parse_qsl(parsed.query, keep_blank_values=True)}
        if any(_is_signed_url_query_key(key) for key in query_keys):
            raise UnsafeRefinementSnapshot(
                f"{path} may not contain a signed or tokenized URL."
            )


def validate_refinement_durable_payload(
    value: Any,
    *,
    path: str = "refinement_payload",
) -> Any:
    """Normalize durable worker output and reject credentials or media payloads."""

    normalized = _model_json(value)
    _walk_for_credentials(normalized, path)
    return normalized


def _validate_refinement_context_payload(
    payload: Mapping[str, Any],
    *,
    collection_id: str,
) -> dict[str, Any]:
    """Validate and normalize an immutable fast-result context payload."""

    normalized = _json_value(payload)
    if not isinstance(normalized, dict):
        raise UnsafeRefinementSnapshot("refinement_context must be an object.")
    if normalized.get("schema_version") != "1":
        raise UnsafeRefinementSnapshot("refinement_context.schema_version must be '1'.")
    if normalized.get("collection_id") != collection_id:
        raise UnsafeRefinementSnapshot(
            "refinement_context.collection_id must match the requested collection."
        )
    if "query_text" in normalized or "intent" in normalized:
        raise UnsafeRefinementSnapshot(
            "refinement_context must not contain query text or refinement intent."
        )
    expected_keys = {"schema_version", "collection_id", "candidates"}
    if set(normalized) != expected_keys:
        raise UnsafeRefinementSnapshot(
            "refinement_context must contain only schema_version, collection_id, "
            "and candidates."
        )

    candidates = normalized.get("candidates")
    if not isinstance(candidates, list):
        raise UnsafeRefinementSnapshot(
            "refinement_context.candidates must be an ordered list."
        )

    document_ids: list[str] = []
    coarse_ranks: list[int] = []
    for index, candidate in enumerate(candidates):
        path = f"refinement_context.candidates[{index}]"
        if not isinstance(candidate, dict):
            raise UnsafeRefinementSnapshot(f"{path} must be an object.")

        document_id = candidate.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise UnsafeRefinementSnapshot(
                f"{path}.document_id must be a non-empty string."
            )
        document_ids.append(document_id)

        coarse_rank = candidate.get("coarse_rank")
        if not isinstance(coarse_rank, int) or isinstance(coarse_rank, bool):
            raise UnsafeRefinementSnapshot(f"{path}.coarse_rank must be an integer.")
        coarse_ranks.append(coarse_rank)

        coarse_score = candidate.get("coarse_score")
        if coarse_score is not None and (
            not isinstance(coarse_score, (int, float))
            or isinstance(coarse_score, bool)
            or not math.isfinite(float(coarse_score))
        ):
            raise UnsafeRefinementSnapshot(
                f"{path}.coarse_score must be a finite number or null."
            )

        retrieval = candidate.get("retrieval")
        if not isinstance(retrieval, dict):
            raise UnsafeRefinementSnapshot(f"{path}.retrieval must be an object.")
        if retrieval.get("asset_url") is not None:
            raise UnsafeRefinementSnapshot(
                f"{path}.retrieval.asset_url must be null; presigned URLs "
                "must not be persisted."
            )

        context = None
        if "camera_context" in candidate:
            try:
                context = CameraRefinementContext.model_validate(candidate["camera_context"])
            except ValueError as exc:
                raise UnsafeRefinementSnapshot(f"{path}.camera_context is invalid.") from exc
            if context.camera.name != (retrieval.get("metadata") or {}).get("camera_view"):
                raise UnsafeRefinementSnapshot(f"{path}.camera_context must match the selected camera view.")
            candidate["camera_context"] = context.model_dump(mode="json")

        media = candidate.get("media")
        if not isinstance(media, dict):
            raise UnsafeRefinementSnapshot(f"{path}.media must be an object.")
        uri = media.get("uri")
        if uri is not None:
            if not isinstance(uri, str) or not uri.strip():
                raise UnsafeRefinementSnapshot(
                    f"{path}.media.uri must be a non-empty string or null."
                )
            parsed_uri = urlsplit(uri)
            if parsed_uri.query or parsed_uri.fragment:
                raise UnsafeRefinementSnapshot(
                    f"{path}.media.uri must be canonical and may not contain "
                    "a query string or fragment."
                )
        storage_secrets = media.get("storage_secrets")
        if storage_secrets is not None and (
            not isinstance(storage_secrets, str) or not storage_secrets.strip()
        ):
            raise UnsafeRefinementSnapshot(
                f"{path}.media.storage_secrets must be a named reference or null."
            )

        if "camera_views" in candidate:
            if context is None:
                raise UnsafeRefinementSnapshot(f"{path}.camera_views require camera context.")
            views = candidate["camera_views"]
            if not isinstance(views, list) or not 1 <= len(views) <= 64:
                raise UnsafeRefinementSnapshot(f"{path}.camera_views must contain 1 to 64 source views.")
            if any(not isinstance(view, dict) or "camera_views" in view for view in views):
                raise UnsafeRefinementSnapshot(f"{path}.camera_views must not contain nested bundles.")
            children = _validate_refinement_context_payload(
                {"schema_version": "1", "collection_id": collection_id, "candidates": views},
                collection_id=collection_id,
            )["candidates"]
            parent_id = candidate.get("parent_clip_id")
            if not isinstance(parent_id, str) or parent_id != (retrieval.get("metadata") or {}).get("clip_id"):
                raise UnsafeRefinementSnapshot(f"{path}.parent_clip_id must match the parent retrieval.")
            names = []
            for child in children:
                child_retrieval = child["retrieval"]
                metadata = child_retrieval.get("metadata") or {}
                if metadata.get("clip_id") != parent_id or child_retrieval.get("collection_id") != collection_id:
                    raise UnsafeRefinementSnapshot(f"{path}.camera_views must belong to the same collection and parent.")
                names.append(metadata.get("camera_view"))
            if len(names) != len(set(names)) or any(not isinstance(name, str) for name in names):
                raise UnsafeRefinementSnapshot(f"{path}.camera_views must have unique camera names.")
            public_views = retrieval.get("camera_views") or []
            if not isinstance(public_views, list) or any(not isinstance(view, dict) for view in public_views):
                raise UnsafeRefinementSnapshot(f"{path}.retrieval camera views must be objects.")
            if [view.get("id") for view in public_views] != [view["document_id"] for view in children]:
                raise UnsafeRefinementSnapshot(f"{path}.retrieval camera views must match the frozen sources.")
            if any(view.get("asset_url") is not None for view in public_views):
                raise UnsafeRefinementSnapshot(f"{path}.retrieval camera asset URLs must not be persisted.")
            if [view.name for view in context.views] != names:
                raise UnsafeRefinementSnapshot(f"{path}.camera_context views must match the frozen sources.")
            if document_id not in [view["document_id"] for view in children]:
                raise UnsafeRefinementSnapshot(f"{path}.camera_views must include the primary document.")
            if [item.camera_view for item in context.view_timelines] != names:
                raise UnsafeRefinementSnapshot(f"{path}.camera timelines must match the frozen views.")
            for child, view, clock in zip(children, public_views, context.view_timelines):
                if view.get("camera_view") != child["retrieval"]["metadata"].get("camera_view") or view.get("metadata") != child["retrieval"]["metadata"]:
                    raise UnsafeRefinementSnapshot(f"{path}.retrieval camera metadata must match the frozen sources.")
                if view.get("time_offset_seconds") != clock.offset_seconds:
                    raise UnsafeRefinementSnapshot(f"{path}.retrieval camera timelines must match the frozen context.")
            if context.time_alignment != "unknown" and any(item.offset_seconds is None for item in context.view_timelines):
                raise UnsafeRefinementSnapshot(f"{path}.synchronized camera views require all time offsets.")
            if retrieval.get("parent_clip_id") != parent_id or retrieval.get("camera_time_alignment") != context.time_alignment:
                raise UnsafeRefinementSnapshot(f"{path}.retrieval must match the frozen parent and alignment.")
            candidate["camera_views"] = children

    if len(document_ids) != len(set(document_ids)):
        raise UnsafeRefinementSnapshot(
            "refinement_context document IDs must be unique."
        )
    if sorted(coarse_ranks) != list(range(1, len(candidates) + 1)):
        raise UnsafeRefinementSnapshot(
            "refinement_context coarse ranks must be contiguous from 1."
        )
    if coarse_ranks != list(range(1, len(candidates) + 1)):
        raise UnsafeRefinementSnapshot(
            "refinement_context candidates must be ordered by coarse rank."
        )

    _walk_for_credentials(normalized)
    return normalized


def _cancel_unfinished_steps(
    steps: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    cancelled: list[dict[str, Any]] = []
    for raw_step in steps:
        step = dict(raw_step)
        if step.get("status") in {
            RefinementStepStatus.PENDING.value,
            RefinementStepStatus.RUNNING.value,
        }:
            step["status"] = RefinementStepStatus.CANCELLED.value
        cancelled.append(step)
    return cancelled


def _fail_current_step(steps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    failed: list[dict[str, Any]] = []
    current_failed = False
    for raw_step in steps:
        step = dict(raw_step)
        if step.get("status") == RefinementStepStatus.RUNNING.value:
            step["status"] = RefinementStepStatus.FAILED.value
            current_failed = True
        elif step.get("status") == RefinementStepStatus.PENDING.value:
            step["status"] = RefinementStepStatus.SKIPPED.value
        failed.append(step)
    if not current_failed:
        for step in failed:
            if step.get("status") == RefinementStepStatus.SKIPPED.value:
                step["status"] = RefinementStepStatus.FAILED.value
                break
    return failed


@dataclass(frozen=True)
class RefinementContextRecord:
    """Immutable, reusable fast-result context stored independently of jobs."""

    id: str
    schema_version: str
    collection_id: str
    owner_subject: Optional[str]
    input_count: int
    payload: dict[str, Any]
    created_at: datetime
    expires_at: datetime

    def to_contract(self) -> RefinementContext:
        """Build the context descriptor returned with fast-search results."""

        return RefinementContext(
            id=self.id,
            input_count=self.input_count,
            expires_at=self.expires_at,
        )


@dataclass(frozen=True)
class RefinementPurgeResult:
    """Counts returned by one bounded retention-cleanup pass."""

    jobs_deleted: int
    contexts_deleted: int

    @property
    def total_deleted(self) -> int:
        return self.jobs_deleted + self.contexts_deleted


@dataclass(frozen=True)
class RefinementQueueStats:
    """Low-cardinality operational snapshot derived from the durable queue."""

    queued: int
    running: int
    cancel_requested: int
    stale_leases: int
    oldest_queued_age_seconds: Optional[float]


@dataclass(frozen=True)
class RefinementResultBundle:
    """One transactionally consistent job/result/context read."""

    record: "RefinementJobRecord"
    result: Optional[dict[str, Any]]
    context_payload: dict[str, Any]


@dataclass(frozen=True)
class RefinementJobRecord:
    """Internal durable job record returned by :class:`RefinementJobStore`."""

    id: str
    context_id: str
    collection_id: str
    owner_subject: Optional[str]
    intent: str
    method: RefinementMethod
    algorithm_revision: str
    options: dict[str, Any]
    models: dict[str, Any]
    status: RefinementJobStatus
    revision: int
    current_step: Optional[str]
    input_count: int
    steps: list[dict[str, Any]]
    poll_after_ms: int
    retention_seconds: int
    created_at: datetime
    started_at: Optional[datetime]
    updated_at: datetime
    completed_at: Optional[datetime]
    cancel_requested_at: Optional[datetime]
    expires_at: Optional[datetime]
    error: Optional[dict[str, Any]]
    warnings: list[dict[str, Any]]
    result: Optional[dict[str, Any]]
    lease_owner: Optional[str]
    lease_token: Optional[str]
    lease_expires_at: Optional[datetime]
    heartbeat_at: Optional[datetime]
    attempts: int
    max_attempts: int

    @property
    def terminal(self) -> bool:
        """Whether the job has reached an immutable terminal state."""

        return self.status in _TERMINAL_STATUSES

    @property
    def cancellation_requested(self) -> bool:
        """Whether a worker should stop launching new work."""

        return self.status == RefinementJobStatus.CANCEL_REQUESTED

    def to_accepted(self, links: RefinementLinks) -> RefinementAccepted:
        """Build the descriptor returned by a successful start request."""

        if self.status not in {
            RefinementJobStatus.QUEUED,
            RefinementJobStatus.RUNNING,
        }:
            raise RefinementJobInvalidState(
                f"Job {self.id} in status {self.status.value} is not newly accepted."
            )
        return RefinementAccepted(
            id=self.id,
            method=self.method,
            algorithm_revision=self.algorithm_revision,
            models=self.models,
            status=self.status,
            input_count=self.input_count,
            context_id=self.context_id,
            created_at=self.created_at,
            expires_at=self.expires_at,
            poll_after_ms=self.poll_after_ms,
            links=links,
        )

    def to_status_response(self, links: RefinementLinks) -> RefinementJobStatusResponse:
        """Build the public polling response for this durable record."""

        return RefinementJobStatusResponse(
            id=self.id,
            revision=self.revision,
            collection_id=self.collection_id,
            method=self.method,
            algorithm_revision=self.algorithm_revision,
            models=self.models,
            status=self.status,
            intent=self.intent,
            current_step=self.current_step,
            input_count=self.input_count,
            context_id=self.context_id,
            steps=self.steps,
            poll_after_ms=self.poll_after_ms,
            created_at=self.created_at,
            started_at=self.started_at,
            updated_at=self.updated_at,
            completed_at=self.completed_at,
            cancel_requested_at=self.cancel_requested_at,
            expires_at=self.expires_at,
            links=links,
            error=self.error,
            warnings=self.warnings,
        )


class RefinementJobStore:
    """PostgreSQL-backed refinement job ledger and worker queue."""

    def __init__(
        self,
        db_url: Optional[str] = None,
        *,
        ensure_schema: bool = True,
    ) -> None:
        self.db_url = db_url or get_refinement_db_url()
        self._pool_min_size = self._positive_int_setting(
            "REFINEMENT_DB_POOL_MIN_SIZE",
            DEFAULT_DB_POOL_MIN_SIZE,
        )
        self._pool_max_size = self._positive_int_setting(
            "REFINEMENT_DB_POOL_MAX_SIZE",
            DEFAULT_DB_POOL_MAX_SIZE,
        )
        if self._pool_max_size < self._pool_min_size:
            raise ValueError(
                "REFINEMENT_DB_POOL_MAX_SIZE must be greater than or equal to "
                "REFINEMENT_DB_POOL_MIN_SIZE."
            )
        self._pool_acquire_timeout_seconds = self._positive_float_setting(
            "REFINEMENT_DB_POOL_ACQUIRE_TIMEOUT_SECONDS",
            DEFAULT_DB_POOL_ACQUIRE_TIMEOUT_SECONDS,
        )
        self._pool: Optional[psycopg2.pool.ThreadedConnectionPool] = None
        self._pool_lock = Lock()
        self._pool_slots = BoundedSemaphore(self._pool_max_size)
        if ensure_schema:
            self.ensure_schema()

    @staticmethod
    def _positive_int_setting(name: str, default: int) -> int:
        raw_value = os.getenv(name, str(default))
        try:
            value = int(raw_value)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer.") from exc
        if value < 1:
            raise ValueError(f"{name} must be at least 1.")
        return value

    @staticmethod
    def _positive_float_setting(name: str, default: float) -> float:
        raw_value = os.getenv(name, str(default))
        try:
            value = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"{name} must be numeric.") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be greater than 0.")
        return value

    def _connection_pool(self) -> psycopg2.pool.ThreadedConnectionPool:
        """Create the bounded process-local pool on first database use."""

        if self._pool is not None:
            return self._pool
        with self._pool_lock:
            if self._pool is None:
                try:
                    self._pool = psycopg2.pool.ThreadedConnectionPool(
                        self._pool_min_size,
                        self._pool_max_size,
                        self.db_url,
                        cursor_factory=psycopg2.extras.RealDictCursor,
                    )
                except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
                    raise RefinementJobStoreUnavailable(
                        "The refinement job database is unavailable."
                    ) from exc
        return self._pool

    def close(self) -> None:
        """Close all pooled database connections owned by this process."""

        with self._pool_lock:
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.closeall()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def connection(self) -> Iterator[psycopg2.extensions.connection]:
        """Borrow a pooled transaction and map connection failures safely."""

        if not self._pool_slots.acquire(timeout=self._pool_acquire_timeout_seconds):
            raise RefinementJobStoreUnavailable(
                "The refinement job database connection pool is busy."
            )

        pool: Optional[psycopg2.pool.ThreadedConnectionPool] = None
        conn: Optional[psycopg2.extensions.connection] = None
        discard_connection = False
        try:
            pool = self._connection_pool()
            try:
                conn = pool.getconn()
            except (psycopg2.OperationalError, psycopg2.InterfaceError) as exc:
                raise RefinementJobStoreUnavailable(
                    "The refinement job database is unavailable."
                ) from exc

            try:
                yield conn
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except (psycopg2.OperationalError, psycopg2.InterfaceError):
                    discard_connection = True
                raise
        finally:
            if conn is not None and pool is not None:
                discard_connection = discard_connection or bool(conn.closed)
                try:
                    pool.putconn(conn, close=discard_connection)
                except Exception:
                    try:
                        conn.close()
                    except Exception:
                        pass
            self._pool_slots.release()

    def ensure_schema(self) -> None:
        """Create or verify the first released refinement schema.

        The one-step experimental schema is intentionally not modified or
        dropped at service startup because PostgreSQL is shared with unrelated
        CVDS data. Operators must perform the documented refinement-table-only
        reset before deploying this schema.
        """

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock(%s, %s)",
                    (_REFINEMENT_SCHEMA_LOCK_NAMESPACE, _REFINEMENT_SCHEMA_LOCK_KEY),
                )
                cur.execute(
                    """
                    SELECT to_regclass('refinement_candidate_snapshots') AS legacy,
                           to_regclass('refinement_contexts') AS contexts,
                           to_regclass('refinement_jobs') AS jobs
                    """
                )
                layout = cur.fetchone()
                if layout["legacy"] is not None:
                    raise RefinementSchemaMigrationRequired(
                        "The unreleased one-step refinement schema is present. "
                        "Run the documented refinement-table-only PostgreSQL reset "
                        "before starting the API or worker."
                    )

                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS refinement_schema_versions (
                        version INTEGER PRIMARY KEY CHECK (version > 0),
                        description TEXT NOT NULL,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                cur.execute(
                    "SELECT max(version) AS version FROM refinement_schema_versions"
                )
                version = cur.fetchone()["version"]
                if version is None and (
                    layout["contexts"] is not None or layout["jobs"] is not None
                ):
                    raise RefinementSchemaMigrationRequired(
                        "Unversioned refinement tables are present. Back them up "
                        "and run the documented refinement-table-only reset."
                    )
                if version is not None and int(version) != REFINEMENT_SCHEMA_VERSION:
                    raise RefinementSchemaMigrationRequired(
                        f"Refinement schema version {version} is not supported by "
                        f"this service (expected {REFINEMENT_SCHEMA_VERSION})."
                    )

                self._create_schema_v1(cur)
                self._assert_schema_v1(cur)
                if version is None:
                    cur.execute(
                        """
                        INSERT INTO refinement_schema_versions(version, description)
                        VALUES (%s, %s)
                        """,
                        (
                            REFINEMENT_SCHEMA_VERSION,
                            "Reusable refinement contexts and intent-specific jobs",
                        ),
                    )

    @staticmethod
    def _create_schema_v1(cur) -> None:
        """Create the version-1 context/job schema and supporting indexes."""

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS refinement_contexts (
                id TEXT PRIMARY KEY,
                schema_version TEXT NOT NULL,
                collection_id TEXT NOT NULL,
                owner_subject TEXT,
                input_count INTEGER NOT NULL CHECK (input_count >= 0),
                payload JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                expires_at TIMESTAMPTZ NOT NULL,
                CHECK (expires_at > created_at)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_refinement_contexts_expires_at
            ON refinement_contexts(expires_at)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS refinement_jobs (
                id TEXT PRIMARY KEY,
                context_id TEXT NOT NULL
                    REFERENCES refinement_contexts(id) ON DELETE RESTRICT,
                collection_id TEXT NOT NULL,
                owner_subject TEXT,
                intent TEXT NOT NULL,
                method TEXT NOT NULL,
                algorithm_revision TEXT NOT NULL,
                options JSONB NOT NULL,
                models JSONB NOT NULL,
                status TEXT NOT NULL,
                revision BIGINT NOT NULL DEFAULT 0 CHECK (revision >= 0),
                current_step TEXT,
                input_count INTEGER NOT NULL CHECK (input_count >= 0),
                steps JSONB NOT NULL,
                poll_after_ms INTEGER NOT NULL,
                retention_seconds INTEGER NOT NULL
                    CHECK (retention_seconds >= 60),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                started_at TIMESTAMPTZ,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                completed_at TIMESTAMPTZ,
                cancel_requested_at TIMESTAMPTZ,
                expires_at TIMESTAMPTZ,
                error JSONB,
                warnings JSONB NOT NULL DEFAULT '[]'::jsonb,
                result JSONB,
                lease_owner TEXT,
                lease_token TEXT,
                lease_expires_at TIMESTAMPTZ,
                heartbeat_at TIMESTAMPTZ,
                attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
                max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts > 0)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_refinement_jobs_context
            ON refinement_jobs(context_id)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_refinement_jobs_claim
            ON refinement_jobs(status, lease_expires_at, created_at)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_refinement_jobs_collection
            ON refinement_jobs(collection_id, created_at DESC)
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_refinement_jobs_expires_at
            ON refinement_jobs(expires_at)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS refinement_job_checkpoints (
                job_id TEXT NOT NULL
                    REFERENCES refinement_jobs(id) ON DELETE CASCADE,
                collection_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                document_id TEXT NOT NULL DEFAULT '',
                payload JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (job_id, stage, document_id)
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_refinement_checkpoints_job_stage
            ON refinement_job_checkpoints(job_id, stage)
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS refinement_document_details (
                job_id TEXT NOT NULL
                    REFERENCES refinement_jobs(id) ON DELETE CASCADE,
                collection_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                detail JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (job_id, document_id)
            )
            """
        )

    @staticmethod
    def _assert_schema_v1(cur) -> None:
        """Fail early when a version-1 marker hides an incompatible layout."""

        expected_columns = {
            "refinement_schema_versions": {
                ("version", "integer", True),
                ("description", "text", True),
                ("applied_at", "timestamp with time zone", True),
            },
            "refinement_contexts": {
                ("id", "text", True),
                ("schema_version", "text", True),
                ("collection_id", "text", True),
                ("owner_subject", "text", False),
                ("input_count", "integer", True),
                ("payload", "jsonb", True),
                ("created_at", "timestamp with time zone", True),
                ("expires_at", "timestamp with time zone", True),
            },
            "refinement_jobs": {
                ("id", "text", True),
                ("context_id", "text", True),
                ("collection_id", "text", True),
                ("owner_subject", "text", False),
                ("intent", "text", True),
                ("method", "text", True),
                ("algorithm_revision", "text", True),
                ("options", "jsonb", True),
                ("models", "jsonb", True),
                ("status", "text", True),
                ("revision", "bigint", True),
                ("current_step", "text", False),
                ("input_count", "integer", True),
                ("steps", "jsonb", True),
                ("poll_after_ms", "integer", True),
                ("retention_seconds", "integer", True),
                ("created_at", "timestamp with time zone", True),
                ("started_at", "timestamp with time zone", False),
                ("updated_at", "timestamp with time zone", True),
                ("completed_at", "timestamp with time zone", False),
                ("cancel_requested_at", "timestamp with time zone", False),
                ("expires_at", "timestamp with time zone", False),
                ("error", "jsonb", False),
                ("warnings", "jsonb", True),
                ("result", "jsonb", False),
                ("lease_owner", "text", False),
                ("lease_token", "text", False),
                ("lease_expires_at", "timestamp with time zone", False),
                ("heartbeat_at", "timestamp with time zone", False),
                ("attempts", "integer", True),
                ("max_attempts", "integer", True),
            },
            "refinement_job_checkpoints": {
                ("job_id", "text", True),
                ("collection_id", "text", True),
                ("stage", "text", True),
                ("document_id", "text", True),
                ("payload", "jsonb", True),
                ("created_at", "timestamp with time zone", True),
                ("updated_at", "timestamp with time zone", True),
            },
            "refinement_document_details": {
                ("job_id", "text", True),
                ("collection_id", "text", True),
                ("document_id", "text", True),
                ("detail", "jsonb", True),
                ("created_at", "timestamp with time zone", True),
                ("updated_at", "timestamp with time zone", True),
            },
        }
        table_names = tuple(expected_columns)
        cur.execute(
            """
            SELECT tables.relname AS table_name,
                   attributes.attname AS column_name,
                   attributes.atttypid::regtype::text AS type_name,
                   attributes.attnotnull AS not_null
            FROM pg_class AS tables
            JOIN pg_namespace AS namespaces
              ON namespaces.oid = tables.relnamespace
            JOIN pg_attribute AS attributes
              ON attributes.attrelid = tables.oid
            WHERE namespaces.nspname = current_schema()
              AND tables.relname = ANY(%s)
              AND tables.relkind = 'r'
              AND attributes.attnum > 0
              AND NOT attributes.attisdropped
            """,
            (list(table_names),),
        )
        actual_columns = {table_name: set() for table_name in table_names}
        for row in cur.fetchall():
            actual_columns[row["table_name"]].add(
                (row["column_name"], row["type_name"], bool(row["not_null"]))
            )
        for table_name, expected in expected_columns.items():
            if actual_columns[table_name] != expected:
                raise RefinementSchemaMigrationRequired(
                    "Refinement schema v1 column layout does not match for "
                    f"{table_name}. Run the documented refinement-table-only "
                    "PostgreSQL reset or apply a versioned migration."
                )

        cur.execute(
            """
            SELECT child.relname AS child_table,
                   parent.relname AS parent_table,
                   constraints.contype AS constraint_type,
                   constraints.confdeltype AS delete_action,
                   ARRAY(
                       SELECT attributes.attname
                       FROM unnest(constraints.conkey) WITH ORDINALITY
                            AS keys(attnum, position)
                       JOIN pg_attribute AS attributes
                         ON attributes.attrelid = constraints.conrelid
                        AND attributes.attnum = keys.attnum
                       ORDER BY keys.position
                   ) AS child_columns,
                   ARRAY(
                       SELECT attributes.attname
                       FROM unnest(constraints.confkey) WITH ORDINALITY
                            AS keys(attnum, position)
                       JOIN pg_attribute AS attributes
                         ON attributes.attrelid = constraints.confrelid
                        AND attributes.attnum = keys.attnum
                       ORDER BY keys.position
                   ) AS parent_columns
            FROM pg_constraint AS constraints
            JOIN pg_class AS child ON child.oid = constraints.conrelid
            JOIN pg_namespace AS namespaces
              ON namespaces.oid = child.relnamespace
            LEFT JOIN pg_class AS parent ON parent.oid = constraints.confrelid
            WHERE namespaces.nspname = current_schema()
              AND child.relname = ANY(%s)
              AND constraints.contype IN ('p', 'f')
            """,
            (list(table_names),),
        )
        primary_keys = set()
        foreign_keys = set()
        for row in cur.fetchall():
            if row["constraint_type"] == "p":
                primary_keys.add((row["child_table"], tuple(row["child_columns"])))
            else:
                foreign_keys.add(
                    (
                        row["child_table"],
                        tuple(row["child_columns"]),
                        row["parent_table"],
                        tuple(row["parent_columns"]),
                        row["delete_action"],
                    )
                )

        expected_primary_keys = {
            ("refinement_schema_versions", ("version",)),
            ("refinement_contexts", ("id",)),
            ("refinement_jobs", ("id",)),
            (
                "refinement_job_checkpoints",
                ("job_id", "stage", "document_id"),
            ),
            ("refinement_document_details", ("job_id", "document_id")),
        }
        if primary_keys != expected_primary_keys:
            raise RefinementSchemaMigrationRequired(
                "Refinement schema v1 primary-key layout does not match. Run "
                "the documented refinement-table-only PostgreSQL reset or "
                "apply a versioned migration."
            )

        expected_foreign_keys = {
            (
                "refinement_jobs",
                ("context_id",),
                "refinement_contexts",
                ("id",),
                "r",
            ),
            (
                "refinement_job_checkpoints",
                ("job_id",),
                "refinement_jobs",
                ("id",),
                "c",
            ),
            (
                "refinement_document_details",
                ("job_id",),
                "refinement_jobs",
                ("id",),
                "c",
            ),
        }
        if foreign_keys != expected_foreign_keys:
            raise RefinementSchemaMigrationRequired(
                "Refinement schema v1 foreign-key layout does not match. Run "
                "the documented refinement-table-only PostgreSQL reset or "
                "apply a versioned migration."
            )

    @staticmethod
    def _expire_queued_jobs(
        cur,
        *,
        job_id: Optional[str] = None,
        batch_size: int = 1_000,
    ) -> int:
        """Fail queued jobs whose admission deadline elapsed before claim."""

        queue_error = {
            "code": "REFINEMENT_QUEUE_EXPIRED",
            "message": "The refinement job expired before a worker claimed it.",
            "retryable": True,
        }
        job_filter = "AND id = %s" if job_id is not None else ""
        params: list[Any] = [
            RefinementJobStatus.QUEUED.value,
            DEFAULT_QUEUE_TTL_SECONDS,
        ]
        if job_id is not None:
            params.append(job_id)
        params.append(batch_size)
        cur.execute(
            f"""
            SELECT id, steps
            FROM refinement_jobs
            WHERE status = %s
              AND COALESCE(
                    expires_at,
                    created_at + (%s * interval '1 second')
                  ) <= now()
              {job_filter}
            ORDER BY created_at
            LIMIT %s
            FOR UPDATE SKIP LOCKED
            """,
            tuple(params),
        )
        expired_jobs = cur.fetchall()
        for expired in expired_jobs:
            cur.execute(
                """
                UPDATE refinement_jobs
                SET status = %s,
                    revision = revision + 1,
                    current_step = NULL,
                    steps = %s,
                    completed_at = now(),
                    expires_at = now() + (
                        retention_seconds * interval '1 second'
                    ),
                    updated_at = now(),
                    error = %s,
                    lease_owner = NULL,
                    lease_token = NULL,
                    lease_expires_at = NULL
                WHERE id = %s
                """,
                (
                    RefinementJobStatus.FAILED.value,
                    psycopg2.extras.Json(_fail_current_step(expired["steps"])),
                    psycopg2.extras.Json(queue_error),
                    expired["id"],
                ),
            )
        return len(expired_jobs)

    def create_context(
        self,
        *,
        collection_id: str,
        candidates: Sequence[Any],
        owner_subject: Optional[str] = None,
        ttl_seconds: int = DEFAULT_CONTEXT_TTL_SECONDS,
        context_id: Optional[str] = None,
    ) -> RefinementContextRecord:
        """Persist one immutable fast-result context without creating a job."""

        normalized_collection_id = collection_id.strip()
        normalized_owner = self._normalize_owner_subject(owner_subject)
        if not normalized_collection_id:
            raise ValueError("collection_id must not be empty.")
        if ttl_seconds < 60:
            raise ValueError("ttl_seconds must be at least 60.")

        resolved_context_id = (context_id or str(uuid4())).strip()
        if not resolved_context_id:
            raise ValueError("context_id must not be empty.")
        if len(resolved_context_id) > 256:
            raise ValueError("context_id must contain at most 256 characters.")
        normalized_payload = _validate_refinement_context_payload(
            {
                "schema_version": "1",
                "collection_id": normalized_collection_id,
                "candidates": list(candidates),
            },
            collection_id=normalized_collection_id,
        )
        created_at = datetime.now(timezone.utc)
        expires_at = created_at + timedelta(seconds=ttl_seconds)
        input_count = len(normalized_payload["candidates"])

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO refinement_contexts(
                        id, schema_version, collection_id, owner_subject,
                        input_count, payload, created_at, expires_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        resolved_context_id,
                        normalized_payload["schema_version"],
                        normalized_collection_id,
                        normalized_owner,
                        input_count,
                        psycopg2.extras.Json(normalized_payload),
                        created_at,
                        expires_at,
                    ),
                )
                return self._context_record(cur.fetchone())

    def create_job_from_context(
        self,
        *,
        context_id: str,
        collection_id: str,
        intent: str,
        options: Any,
        models: Mapping[str, Any],
        algorithm_revision: str,
        steps: Sequence[Any],
        owner_subject: Optional[str] = None,
        poll_after_ms: int = DEFAULT_POLL_AFTER_MS,
        retention_seconds: int = DEFAULT_JOB_RETENTION_SECONDS,
        queue_ttl_seconds: int = DEFAULT_QUEUE_TTL_SECONDS,
        max_queued_jobs: int = DEFAULT_MAX_QUEUED_JOBS,
        max_queued_jobs_per_collection: int = DEFAULT_MAX_QUEUED_JOBS_PER_COLLECTION,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        job_id: Optional[str] = None,
    ) -> RefinementJobRecord:
        """Validate a reusable context and atomically queue one intent-specific job."""

        normalized_context_id = context_id.strip()
        normalized_collection_id = collection_id.strip()
        normalized_owner = self._normalize_owner_subject(owner_subject)
        frozen_intent = intent.strip()
        if not normalized_context_id:
            raise ValueError("context_id must not be empty.")
        if len(normalized_context_id) > 256:
            raise ValueError("context_id must contain at most 256 characters.")
        if not normalized_collection_id:
            raise ValueError("collection_id must not be empty.")
        if not frozen_intent:
            raise ValueError("intent must not be empty.")
        if len(frozen_intent) > REFINEMENT_INTENT_MAX_LENGTH:
            raise ValueError(
                f"intent must contain at most {REFINEMENT_INTENT_MAX_LENGTH} "
                "characters."
            )
        if not algorithm_revision.strip():
            raise ValueError("algorithm_revision must not be empty.")
        if poll_after_ms < 250 or poll_after_ms > 60_000:
            raise ValueError("poll_after_ms must be between 250 and 60000.")
        if retention_seconds < 60:
            raise ValueError("retention_seconds must be at least 60.")
        if queue_ttl_seconds < 60:
            raise ValueError("queue_ttl_seconds must be at least 60.")
        if max_queued_jobs < 1:
            raise ValueError("max_queued_jobs must be at least 1.")
        if max_queued_jobs_per_collection < 1:
            raise ValueError("max_queued_jobs_per_collection must be at least 1.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        normalized_options = _model_json(options)
        if not isinstance(normalized_options, dict):
            raise ValueError("options must be an object.")
        normalized_models = _model_json(models)
        if not isinstance(normalized_models, dict):
            raise ValueError("models must be an object.")
        normalized_steps = [_model_json(step) for step in steps]
        validated_steps = [RefinementProgressStep(**step) for step in normalized_steps]
        step_codes = [step.code for step in validated_steps]
        if len(step_codes) != len(set(step_codes)):
            raise ValueError("Refinement progress step codes must be unique.")

        method_value = normalized_options.get(
            "method", RefinementMethod.QUERY_CONDITIONED_RUBRIC.value
        )
        method = RefinementMethod(method_value)
        created_at = datetime.now(timezone.utc)
        queue_expires_at = created_at + timedelta(seconds=queue_ttl_seconds)
        resolved_job_id = (job_id or str(uuid4())).strip()
        if not resolved_job_id:
            raise ValueError("job_id must not be empty.")
        if len(resolved_job_id) > 128:
            raise ValueError("job_id must contain at most 128 characters.")

        with self.connection() as conn:
            with conn.cursor() as cur:
                # Serialize the bounded admission check across API processes.
                # Expired rows do not consume capacity, even before a worker or
                # status poll has converted them to a terminal state.
                cur.execute(
                    "SELECT pg_advisory_xact_lock(%s, %s)",
                    (
                        _REFINEMENT_SCHEMA_LOCK_NAMESPACE,
                        _REFINEMENT_ADMISSION_LOCK_KEY,
                    ),
                )
                self._expire_queued_jobs(cur)
                cur.execute(
                    """
                    SELECT
                        count(*) AS queued_count,
                        count(*) FILTER (
                            WHERE collection_id = %s
                        ) AS collection_queued_count
                    FROM refinement_jobs
                    WHERE status = %s
                      AND COALESCE(
                            expires_at,
                            created_at + (%s * interval '1 second')
                          ) > now()
                    """,
                    (
                        normalized_collection_id,
                        RefinementJobStatus.QUEUED.value,
                        DEFAULT_QUEUE_TTL_SECONDS,
                    ),
                )
                queue_counts = cur.fetchone()
                if int(queue_counts["queued_count"]) >= max_queued_jobs:
                    raise RefinementJobQueueFull(
                        "The global refinement queue is at its configured capacity."
                    )
                if (
                    int(queue_counts["collection_queued_count"])
                    >= max_queued_jobs_per_collection
                ):
                    raise RefinementJobQueueFull(
                        "The collection refinement queue is at its configured capacity."
                    )

                cur.execute(
                    """
                    SELECT *, expires_at <= now() AS expired
                    FROM refinement_contexts
                    WHERE id = %s
                      AND collection_id = %s
                      AND owner_subject IS NOT DISTINCT FROM %s
                    FOR KEY SHARE
                    """,
                    (
                        normalized_context_id,
                        normalized_collection_id,
                        normalized_owner,
                    ),
                )
                context = cur.fetchone()
                if context is None:
                    raise RefinementContextNotFound(
                        "The refinement context was not found."
                    )
                if context["expired"]:
                    raise RefinementContextExpired(
                        "The refinement context has expired."
                    )

                cur.execute(
                    """
                    INSERT INTO refinement_jobs(
                        id, context_id, collection_id, owner_subject,
                        intent, method, algorithm_revision, options, models,
                        status, revision, current_step, input_count, steps,
                        poll_after_ms, retention_seconds, created_at, updated_at,
                        expires_at, max_attempts
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s, %s, %s,
                        %s, 0, NULL, %s, %s, %s, %s, %s, %s, %s, %s
                    )
                    RETURNING *
                    """,
                    (
                        resolved_job_id,
                        context["id"],
                        context["collection_id"],
                        context["owner_subject"],
                        frozen_intent,
                        method.value,
                        algorithm_revision.strip(),
                        psycopg2.extras.Json(normalized_options),
                        psycopg2.extras.Json(normalized_models),
                        RefinementJobStatus.QUEUED.value,
                        int(context["input_count"]),
                        psycopg2.extras.Json(normalized_steps),
                        poll_after_ms,
                        retention_seconds,
                        created_at,
                        created_at,
                        queue_expires_at,
                        max_attempts,
                    ),
                )
                return self._record(cur.fetchone())

    @staticmethod
    def _normalize_owner_subject(owner_subject: Optional[str]) -> Optional[str]:
        if owner_subject is None:
            return None
        if not isinstance(owner_subject, str):
            raise ValueError("owner_subject must be a string or null.")
        normalized = owner_subject.strip()
        if not normalized:
            raise ValueError("owner_subject must not be blank when supplied.")
        return normalized

    def get_job(self, job_id: str) -> RefinementJobRecord:
        """Return one job or raise :class:`RefinementJobNotFound`."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                self._expire_queued_jobs(cur, job_id=job_id)
                cur.execute(
                    "SELECT * FROM refinement_jobs WHERE id = %s",
                    (job_id,),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementJobNotFound(f"Refinement job {job_id} was not found.")
        return self._record(row)

    def request_cancel(self, job_id: str) -> RefinementJobRecord:
        """Request cancellation idempotently, cancelling queued work immediately."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                self._expire_queued_jobs(cur, job_id=job_id)
                cur.execute(
                    "SELECT * FROM refinement_jobs WHERE id = %s FOR UPDATE",
                    (job_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise RefinementJobNotFound(
                        f"Refinement job {job_id} was not found."
                    )
                record = self._record(row)
                if (
                    record.terminal
                    or record.status == RefinementJobStatus.CANCEL_REQUESTED
                ):
                    return record

                if record.status == RefinementJobStatus.QUEUED:
                    status = RefinementJobStatus.CANCELLED
                    completed_at_sql = "now()"
                    steps = _cancel_unfinished_steps(record.steps)
                    current_step = None
                    clear_lease = True
                elif record.status == RefinementJobStatus.RUNNING:
                    status = RefinementJobStatus.CANCEL_REQUESTED
                    completed_at_sql = "NULL"
                    steps = record.steps
                    current_step = record.current_step
                    clear_lease = False
                else:
                    raise RefinementJobInvalidState(
                        f"Cannot cancel job {job_id} from {record.status.value}."
                    )

                cur.execute(
                    f"""
                    UPDATE refinement_jobs
                    SET status = %s,
                        revision = revision + 1,
                        current_step = %s,
                        steps = %s,
                        cancel_requested_at = COALESCE(
                            cancel_requested_at, now()
                        ),
                        completed_at = {completed_at_sql},
                        expires_at = CASE
                            WHEN %s THEN now() + (
                                retention_seconds * interval '1 second'
                            )
                            ELSE expires_at
                        END,
                        updated_at = now(),
                        lease_owner = CASE WHEN %s THEN NULL ELSE lease_owner END,
                        lease_token = CASE WHEN %s THEN NULL ELSE lease_token END,
                        lease_expires_at = CASE
                            WHEN %s THEN NULL ELSE lease_expires_at END
                    WHERE id = %s
                    RETURNING *
                    """,
                    (
                        status.value,
                        current_step,
                        psycopg2.extras.Json(steps),
                        clear_lease,
                        clear_lease,
                        clear_lease,
                        clear_lease,
                        job_id,
                    ),
                )
                return self._record(cur.fetchone())

    def claim_next(
        self,
        worker_id: str,
        *,
        lease_seconds: int = 30,
    ) -> Optional[RefinementJobRecord]:
        """Claim one queued or abandoned job using ``FOR UPDATE SKIP LOCKED``."""

        if not worker_id.strip():
            raise ValueError("worker_id must not be empty.")
        if lease_seconds < 5:
            raise ValueError("lease_seconds must be at least 5.")

        exhausted_error = {
            "code": "REFINEMENT_ATTEMPTS_EXHAUSTED",
            "message": "The refinement worker could not complete this job.",
            "retryable": True,
        }
        lease_token = str(uuid4())
        with self.connection() as conn:
            with conn.cursor() as cur:
                self._expire_queued_jobs(cur)
                cur.execute(
                    """
                    SELECT id, steps
                    FROM refinement_jobs
                    WHERE status = %s
                      AND lease_expires_at <= now()
                      AND attempts >= max_attempts
                    ORDER BY lease_expires_at ASC
                    LIMIT 100
                    FOR UPDATE SKIP LOCKED
                    """,
                    (RefinementJobStatus.RUNNING.value,),
                )
                for exhausted in cur.fetchall():
                    cur.execute(
                        """
                        UPDATE refinement_jobs
                        SET status = %s,
                            revision = revision + 1,
                            current_step = NULL,
                            steps = %s,
                            completed_at = now(),
                            expires_at = now() + (
                                retention_seconds * interval '1 second'
                            ),
                            updated_at = now(),
                            error = %s,
                            lease_owner = NULL,
                            lease_token = NULL,
                            lease_expires_at = NULL
                        WHERE id = %s
                        """,
                        (
                            RefinementJobStatus.FAILED.value,
                            psycopg2.extras.Json(
                                _fail_current_step(exhausted["steps"])
                            ),
                            psycopg2.extras.Json(exhausted_error),
                            exhausted["id"],
                        ),
                    )
                cur.execute(
                    """
                    SELECT id, status
                    FROM refinement_jobs
                    WHERE (
                        (
                            status = %s
                            AND COALESCE(
                                expires_at,
                                created_at + (%s * interval '1 second')
                            ) > now()
                        )
                        OR (
                            status = %s
                            AND lease_expires_at <= now()
                            AND attempts < max_attempts
                        )
                        OR (
                            status = %s
                            AND lease_expires_at <= now()
                        )
                    )
                    ORDER BY
                        CASE WHEN status = %s THEN 0 ELSE 1 END,
                        created_at ASC
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                    """,
                    (
                        RefinementJobStatus.QUEUED.value,
                        DEFAULT_QUEUE_TTL_SECONDS,
                        RefinementJobStatus.RUNNING.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                    ),
                )
                selected = cur.fetchone()
                if selected is None:
                    return None

                selected_status = RefinementJobStatus(selected["status"])
                next_status = (
                    RefinementJobStatus.CANCEL_REQUESTED
                    if selected_status == RefinementJobStatus.CANCEL_REQUESTED
                    else RefinementJobStatus.RUNNING
                )
                cur.execute(
                    """
                    UPDATE refinement_jobs
                    SET status = %s,
                        revision = revision + 1,
                        started_at = COALESCE(started_at, now()),
                        updated_at = now(),
                        lease_owner = %s,
                        lease_token = %s,
                        lease_expires_at = now() + (%s * interval '1 second'),
                        heartbeat_at = now(),
                        expires_at = NULL,
                        attempts = attempts + 1
                    WHERE id = %s
                    RETURNING *
                    """,
                    (
                        next_status.value,
                        worker_id,
                        lease_token,
                        lease_seconds,
                        selected["id"],
                    ),
                )
                return self._record(cur.fetchone())

    def heartbeat(
        self,
        job_id: str,
        lease_token: str,
        *,
        lease_seconds: int = 30,
    ) -> RefinementJobRecord:
        """Renew an active worker lease and return the latest cancellation state."""

        if lease_seconds < 5:
            raise ValueError("lease_seconds must be at least 5.")
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE refinement_jobs
                    SET lease_expires_at = now() + (%s * interval '1 second'),
                        heartbeat_at = now(),
                        updated_at = now()
                    WHERE id = %s
                      AND lease_token = %s
                      AND status IN (%s, %s)
                    RETURNING *
                    """,
                    (
                        lease_seconds,
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                    ),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementJobLeaseLost(
                f"Worker lease for refinement job {job_id} was lost."
            )
        return self._record(row)

    def is_cancel_requested(
        self,
        job_id: str,
        lease_token: Optional[str] = None,
    ) -> bool:
        """Return whether cancellation has been requested for a job."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                if lease_token is None:
                    cur.execute(
                        "SELECT status FROM refinement_jobs WHERE id = %s",
                        (job_id,),
                    )
                else:
                    cur.execute(
                        """
                        SELECT status FROM refinement_jobs
                        WHERE id = %s AND lease_token = %s
                        """,
                        (job_id, lease_token),
                    )
                row = cur.fetchone()
        if row is None:
            if lease_token is not None:
                raise RefinementJobLeaseLost(
                    f"Worker lease for refinement job {job_id} was lost."
                )
            raise RefinementJobNotFound(f"Refinement job {job_id} was not found.")
        return row["status"] in {
            RefinementJobStatus.CANCEL_REQUESTED.value,
            RefinementJobStatus.CANCELLED.value,
        }

    def update_progress(
        self,
        job_id: str,
        lease_token: str,
        *,
        current_step: Optional[str],
        steps: Sequence[Any],
    ) -> RefinementJobRecord:
        """Persist a complete, monotonic progress snapshot for an active job."""

        normalized_steps = [_model_json(step) for step in steps]
        validated_steps = [RefinementProgressStep(**step) for step in normalized_steps]
        codes = {step.code for step in validated_steps}
        if current_step is not None and current_step not in codes:
            raise ValueError("current_step must reference an existing step.")

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE refinement_jobs
                    SET current_step = %s,
                        steps = %s,
                        revision = revision + 1,
                        updated_at = now()
                    WHERE id = %s
                      AND lease_token = %s
                      AND status IN (%s, %s)
                    RETURNING *
                    """,
                    (
                        current_step,
                        psycopg2.extras.Json(normalized_steps),
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                    ),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementJobLeaseLost(
                f"Worker lease for refinement job {job_id} was lost."
            )
        return self._record(row)

    def save_checkpoint(
        self,
        job_id: str,
        lease_token: str,
        stage: str,
        payload: Any,
        *,
        document_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Upsert one stage or per-document checkpoint under an active lease."""

        normalized_stage = stage.strip()
        if not normalized_stage:
            raise ValueError("checkpoint stage must not be empty.")
        checkpoint_document_id = (document_id or "").strip()
        normalized_payload = validate_refinement_durable_payload(
            payload,
            path=f"checkpoint.{normalized_stage}",
        )
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO refinement_job_checkpoints(
                        job_id, collection_id, stage, document_id, payload
                    )
                    SELECT id, collection_id, %s, %s, %s
                    FROM refinement_jobs
                    WHERE id = %s
                      AND lease_token = %s
                      AND status IN (%s, %s)
                    ON CONFLICT (job_id, stage, document_id)
                    DO UPDATE SET
                        payload = EXCLUDED.payload,
                        updated_at = now()
                    RETURNING job_id, collection_id, stage, document_id,
                              payload, created_at, updated_at
                    """,
                    (
                        normalized_stage,
                        checkpoint_document_id,
                        psycopg2.extras.Json(normalized_payload),
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                    ),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementJobLeaseLost(
                f"Worker lease for refinement job {job_id} was lost."
            )
        checkpoint = dict(row)
        checkpoint["document_id"] = checkpoint["document_id"] or None
        return checkpoint

    def get_checkpoint(
        self,
        job_id: str,
        stage: str,
        *,
        document_id: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Return one checkpoint, or ``None`` when that stage has not completed."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT job_id, collection_id, stage, document_id,
                           payload, created_at, updated_at
                    FROM refinement_job_checkpoints
                    WHERE job_id = %s AND stage = %s AND document_id = %s
                    """,
                    (job_id, stage, (document_id or "").strip()),
                )
                row = cur.fetchone()
        if row is None:
            return None
        checkpoint = dict(row)
        checkpoint["document_id"] = checkpoint["document_id"] or None
        return checkpoint

    def list_checkpoints(
        self,
        job_id: str,
        *,
        stage: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """List checkpoints in deterministic stage/document order."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                if stage is None:
                    cur.execute(
                        """
                        SELECT job_id, collection_id, stage, document_id,
                               payload, created_at, updated_at
                        FROM refinement_job_checkpoints
                        WHERE job_id = %s
                        ORDER BY stage, document_id
                        """,
                        (job_id,),
                    )
                else:
                    cur.execute(
                        """
                        SELECT job_id, collection_id, stage, document_id,
                               payload, created_at, updated_at
                        FROM refinement_job_checkpoints
                        WHERE job_id = %s AND stage = %s
                        ORDER BY document_id
                        """,
                        (job_id, stage),
                    )
                rows = cur.fetchall()
        checkpoints = [dict(row) for row in rows]
        for checkpoint in checkpoints:
            checkpoint["document_id"] = checkpoint["document_id"] or None
        return checkpoints

    def finish_success(
        self,
        job_id: str,
        lease_token: str,
        *,
        result: Any,
        details: Optional[Mapping[str, Any]] = None,
        warnings: Optional[Sequence[Any]] = None,
    ) -> RefinementJobRecord:
        """Atomically publish a completed result and optional document details."""

        normalized_warnings = [
            validate_refinement_durable_payload(
                warning,
                path=f"warnings[{index}]",
            )
            for index, warning in enumerate(warnings or [])
        ]
        status = (
            RefinementJobStatus.SUCCEEDED_WITH_WARNINGS
            if normalized_warnings
            else RefinementJobStatus.SUCCEEDED
        )
        normalized_result = validate_refinement_durable_payload(
            result,
            path="result",
        )
        normalized_result["status"] = status.value
        normalized_result["warnings"] = normalized_warnings
        normalized_details = {
            document_id: validate_refinement_durable_payload(
                detail,
                path=f"details[{document_id!r}]",
            )
            for document_id, detail in (details or {}).items()
        }

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT collection_id
                    FROM refinement_jobs
                    WHERE id = %s AND lease_token = %s AND status = %s
                    FOR UPDATE
                    """,
                    (
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                    ),
                )
                ownership = cur.fetchone()
                if ownership is None:
                    raise RefinementJobLeaseLost(
                        f"Worker lease for refinement job {job_id} was lost "
                        "or cancellation was requested."
                    )

                for document_id, detail in normalized_details.items():
                    cur.execute(
                        """
                        INSERT INTO refinement_document_details(
                            job_id, collection_id, document_id, detail
                        )
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (job_id, document_id)
                        DO UPDATE SET detail = EXCLUDED.detail, updated_at = now()
                        """,
                        (
                            job_id,
                            ownership["collection_id"],
                            document_id,
                            psycopg2.extras.Json(detail),
                        ),
                    )

                cur.execute(
                    """
                    UPDATE refinement_jobs
                    SET status = %s,
                        revision = revision + 1,
                        current_step = NULL,
                        result = %s,
                        warnings = %s,
                        error = NULL,
                        completed_at = now(),
                        expires_at = now() + (
                            retention_seconds * interval '1 second'
                        ),
                        updated_at = now(),
                        lease_owner = NULL,
                        lease_token = NULL,
                        lease_expires_at = NULL
                    WHERE id = %s AND lease_token = %s AND status = %s
                    RETURNING *
                    """,
                    (
                        status.value,
                        psycopg2.extras.Json(normalized_result),
                        psycopg2.extras.Json(normalized_warnings),
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                    ),
                )
                return self._record(cur.fetchone())

    def finish_cancelled(
        self,
        job_id: str,
        lease_token: str,
    ) -> RefinementJobRecord:
        """Acknowledge cooperative cancellation and release the worker lease."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT steps FROM refinement_jobs
                    WHERE id = %s AND lease_token = %s
                      AND status IN (%s, %s)
                    FOR UPDATE
                    """,
                    (
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                    ),
                )
                row = cur.fetchone()
                if row is None:
                    raise RefinementJobLeaseLost(
                        f"Worker lease for refinement job {job_id} was lost."
                    )
                steps = _cancel_unfinished_steps(row["steps"])
                cur.execute(
                    """
                    UPDATE refinement_jobs
                    SET status = %s,
                        revision = revision + 1,
                        current_step = NULL,
                        steps = %s,
                        cancel_requested_at = COALESCE(
                            cancel_requested_at, now()
                        ),
                        completed_at = now(),
                        expires_at = now() + (
                            retention_seconds * interval '1 second'
                        ),
                        updated_at = now(),
                        lease_owner = NULL,
                        lease_token = NULL,
                        lease_expires_at = NULL
                    WHERE id = %s AND lease_token = %s
                    RETURNING *
                    """,
                    (
                        RefinementJobStatus.CANCELLED.value,
                        psycopg2.extras.Json(steps),
                        job_id,
                        lease_token,
                    ),
                )
                return self._record(cur.fetchone())

    def finish_failed(
        self,
        job_id: str,
        lease_token: str,
        *,
        error: Any,
    ) -> RefinementJobRecord:
        """Record a safe terminal error for an actively leased job."""

        normalized_error = validate_refinement_durable_payload(
            error,
            path="error",
        )
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT steps FROM refinement_jobs
                    WHERE id = %s AND lease_token = %s AND status = %s
                    FOR UPDATE
                    """,
                    (
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                    ),
                )
                row = cur.fetchone()
                if row is None:
                    raise RefinementJobLeaseLost(
                        f"Worker lease for refinement job {job_id} was lost "
                        "or cancellation was requested."
                    )
                steps = _fail_current_step(row["steps"])
                cur.execute(
                    """
                    UPDATE refinement_jobs
                    SET status = %s,
                        revision = revision + 1,
                        current_step = NULL,
                        steps = %s,
                        error = %s,
                        completed_at = now(),
                        expires_at = now() + (
                            retention_seconds * interval '1 second'
                        ),
                        updated_at = now(),
                        lease_owner = NULL,
                        lease_token = NULL,
                        lease_expires_at = NULL
                    WHERE id = %s AND lease_token = %s AND status = %s
                    RETURNING *
                    """,
                    (
                        RefinementJobStatus.FAILED.value,
                        psycopg2.extras.Json(steps),
                        psycopg2.extras.Json(normalized_error),
                        job_id,
                        lease_token,
                        RefinementJobStatus.RUNNING.value,
                    ),
                )
                return self._record(cur.fetchone())

    def get_context_for_submission(
        self,
        context_id: str,
        collection_id: str,
        owner_subject: Optional[str] = None,
    ) -> RefinementContextRecord:
        """Return an unexpired context in the caller's authorized scope."""

        normalized_context_id = context_id.strip()
        normalized_collection_id = collection_id.strip()
        normalized_owner = self._normalize_owner_subject(owner_subject)
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT *, expires_at <= now() AS expired
                    FROM refinement_contexts
                    WHERE id = %s
                      AND collection_id = %s
                      AND owner_subject IS NOT DISTINCT FROM %s
                    """,
                    (
                        normalized_context_id,
                        normalized_collection_id,
                        normalized_owner,
                    ),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementContextNotFound("The refinement context was not found.")
        if row["expired"]:
            raise RefinementContextExpired("The refinement context has expired.")
        return self._context_record(row)

    def get_context(self, context_id: str) -> RefinementContextRecord:
        """Return a context even after logical expiry while jobs reference it."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT * FROM refinement_contexts
                    WHERE id = %s
                    """,
                    (context_id,),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementContextNotFound(
                f"Refinement context {context_id} was not found."
            )
        return self._context_record(row)

    def get_result(self, job_id: str) -> Optional[dict[str, Any]]:
        """Return a stored result mapping, or ``None`` while it is unavailable."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT result FROM refinement_jobs WHERE id = %s",
                    (job_id,),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementJobNotFound(f"Refinement job {job_id} was not found.")
        return dict(row["result"]) if row["result"] is not None else None

    def get_result_bundle(self, job_id: str) -> RefinementResultBundle:
        """Read a job, its result, and candidate context in one DB snapshot.

        Keeping this as one joined statement prevents retention cleanup from
        deleting the job or context between independent result-page reads.
        """

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT jobs.*, contexts.payload AS context_payload
                    FROM refinement_jobs AS jobs
                    JOIN refinement_contexts AS contexts
                      ON contexts.id = jobs.context_id
                    WHERE jobs.id = %s
                    """,
                    (job_id,),
                )
                row = cur.fetchone()
        if row is None:
            raise RefinementJobNotFound(f"Refinement job {job_id} was not found.")

        record = self._record(row)
        return RefinementResultBundle(
            record=record,
            result=(dict(row["result"]) if row["result"] is not None else None),
            context_payload=dict(row["context_payload"]),
        )

    def get_detail(
        self,
        job_id: str,
        document_id: str,
    ) -> Optional[dict[str, Any]]:
        """Return one lazily fetched document detail, or ``None`` if unavailable."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT detail FROM refinement_document_details
                    WHERE job_id = %s AND document_id = %s
                    """,
                    (job_id, document_id),
                )
                row = cur.fetchone()
        return dict(row["detail"]) if row is not None else None

    def get_queue_stats(self) -> RefinementQueueStats:
        """Return current queue depth, age, and abandoned-lease signals."""

        with self.connection() as conn:
            with conn.cursor() as cur:
                self._expire_queued_jobs(cur)
                cur.execute(
                    """
                    SELECT
                        count(*) FILTER (
                            WHERE status = %s
                        ) AS queued,
                        count(*) FILTER (
                            WHERE status = %s
                        ) AS running,
                        count(*) FILTER (
                            WHERE status = %s
                        ) AS cancel_requested,
                        count(*) FILTER (
                            WHERE status IN (%s, %s)
                              AND lease_expires_at <= now()
                        ) AS stale_leases,
                        EXTRACT(
                            EPOCH FROM (
                                now() - min(created_at) FILTER (
                                    WHERE status = %s
                                )
                            )
                        ) AS oldest_queued_age_seconds
                    FROM refinement_jobs
                    """,
                    (
                        RefinementJobStatus.QUEUED.value,
                        RefinementJobStatus.RUNNING.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                        RefinementJobStatus.RUNNING.value,
                        RefinementJobStatus.CANCEL_REQUESTED.value,
                        RefinementJobStatus.QUEUED.value,
                    ),
                )
                row = cur.fetchone()

        oldest_age = row["oldest_queued_age_seconds"]
        return RefinementQueueStats(
            queued=int(row["queued"]),
            running=int(row["running"]),
            cancel_requested=int(row["cancel_requested"]),
            stale_leases=int(row["stale_leases"]),
            oldest_queued_age_seconds=(
                max(0.0, float(oldest_age)) if oldest_age is not None else None
            ),
        )

    def purge_expired(self, *, batch_size: int = 1000) -> RefinementPurgeResult:
        """Expire stale queue entries and delete retained terminal state."""

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        with self.connection() as conn:
            with conn.cursor() as cur:
                self._expire_queued_jobs(cur, batch_size=batch_size)
                cur.execute(
                    """
                    DELETE FROM refinement_jobs
                    WHERE id IN (
                        SELECT id
                        FROM refinement_jobs
                        WHERE expires_at <= now()
                          AND status IN (%s, %s, %s, %s)
                        ORDER BY expires_at
                        FOR UPDATE SKIP LOCKED
                        LIMIT %s
                    )
                    RETURNING id
                    """,
                    (
                        *(status.value for status in _TERMINAL_STATUSES),
                        batch_size,
                    ),
                )
                jobs_deleted = len(cur.fetchall())
                cur.execute(
                    """
                    WITH expired_contexts AS (
                        SELECT contexts.id
                        FROM refinement_contexts AS contexts
                        WHERE contexts.expires_at <= now()
                          AND NOT EXISTS (
                              SELECT 1
                              FROM refinement_jobs AS jobs
                              WHERE jobs.context_id = contexts.id
                          )
                        ORDER BY contexts.expires_at
                        FOR UPDATE OF contexts SKIP LOCKED
                        LIMIT %s
                    )
                    DELETE FROM refinement_contexts AS contexts
                    USING expired_contexts
                    WHERE contexts.id = expired_contexts.id
                    RETURNING contexts.id
                    """,
                    (batch_size,),
                )
                contexts_deleted = len(cur.fetchall())
                return RefinementPurgeResult(
                    jobs_deleted=jobs_deleted,
                    contexts_deleted=contexts_deleted,
                )

    @staticmethod
    def _record(row: Mapping[str, Any]) -> RefinementJobRecord:
        return RefinementJobRecord(
            id=row["id"],
            context_id=row["context_id"],
            collection_id=row["collection_id"],
            owner_subject=row["owner_subject"],
            intent=row["intent"],
            method=RefinementMethod(row["method"]),
            algorithm_revision=row["algorithm_revision"],
            options=dict(row["options"]),
            models=dict(row["models"]),
            status=RefinementJobStatus(row["status"]),
            revision=int(row["revision"]),
            current_step=row["current_step"],
            input_count=int(row["input_count"]),
            steps=list(row["steps"]),
            poll_after_ms=int(row["poll_after_ms"]),
            retention_seconds=int(row["retention_seconds"]),
            created_at=row["created_at"],
            started_at=row["started_at"],
            updated_at=row["updated_at"],
            completed_at=row["completed_at"],
            cancel_requested_at=row["cancel_requested_at"],
            expires_at=row["expires_at"],
            error=dict(row["error"]) if row["error"] is not None else None,
            warnings=list(row["warnings"] or []),
            result=dict(row["result"]) if row["result"] is not None else None,
            lease_owner=row["lease_owner"],
            lease_token=row["lease_token"],
            lease_expires_at=row["lease_expires_at"],
            heartbeat_at=row["heartbeat_at"],
            attempts=int(row["attempts"]),
            max_attempts=int(row["max_attempts"]),
        )

    @staticmethod
    def _context_record(row: Mapping[str, Any]) -> RefinementContextRecord:
        return RefinementContextRecord(
            id=row["id"],
            schema_version=row["schema_version"],
            collection_id=row["collection_id"],
            owner_subject=row["owner_subject"],
            input_count=int(row["input_count"]),
            payload=dict(row["payload"]),
            created_at=row["created_at"],
            expires_at=row["expires_at"],
        )
