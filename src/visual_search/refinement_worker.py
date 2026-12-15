# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone worker for durable asynchronous search refinement jobs."""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from threading import Event, Thread
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)
from urllib.parse import quote, urlsplit
from uuid import uuid4

from .common.media_access import (
    DEFAULT_MAX_INLINE_MEDIA_BYTES,
    MediaAccessError,
    ResolvedRefinementMedia,
    resolve_refinement_media_data,
    resolve_refinement_media_url,
)
from .common.refinement_contract import (
    DocumentRefinementDetail,
    EventRerankAggregation,
    EvidenceCoverage,
    QueryConditionedRubricRefinementOptions,
    RefinementAtomJudgment,
    RefinementAtomObservation,
    RefinementAtomResult,
    RefinementCandidateState,
    RefinementError,
    RefinementJobStatus,
    RefinementMethod,
    RefinementModelRole,
    RefinementProgressStep,
    RefinementRankingItem,
    RefinementResultSummary,
    RefinementRubric,
    RefinementRubricAtom,
    RefinementRubricCriteria,
    RefinementScoreDefinition,
    RefinementStepStatus,
    RefinementVerdictCounts,
    RubricVerdict,
)
from .common.refinement_jobs import (
    RefinementJobLeaseLost,
    RefinementJobRecord,
    RefinementJobStore,
    RefinementJobStoreError,
)
from .common.refinement_runtime import (
    DEFAULT_HOSTED_JUDGE_MODEL,
    DEFAULT_HOSTED_PLANNER_MODEL,
    EVENT_ALGORITHM_REVISION,
    HOSTED_RUNNER_MODES,
    OPENAI_COMPATIBLE_RUNNER_MODE,
    SIMULATED_ALGORITHM_REVISION,
    SIMULATED_RUNNER_MODE,
    get_refinement_runner_mode,
    refinement_model_roles,
    resolve_refinement_models,
)
from .logger import logger
from .refinement.event_reranker import (
    event_batches,
    event_text_key,
    prepare_frozen_events,
    score_event_batch,
)
from .common.multicamera import CameraRefinementContext, MULTICAMERA_REFINEMENT_REVISION
from .refinement.nim_client import (
    HostedNIMClient,
    NIMClientError,
    NIMRequestCancelled,
    NIMResponseError,
    is_trusted_internal_http_host,
)
from .refinement.query_conditioned_rubric import (
    ALGORITHM_REVISION,
    CandidateAssessment,
    StructuredModelRequest,
    UnusableJudgmentResponse,
    ValidatedEvidence,
    ValidatedJudgment,
    build_evidence_request,
    build_judgment_request,
    build_rubric_plan_request,
    build_rubric_review_request,
    order_candidates,
    refinement_score_definition,
    score_atom_results,
    validate_evidence_response,
    validate_judgment_response,
    validate_rubric_plan,
)


class _RefinementStopped(RuntimeError):
    """Internal control flow after publishing cancellation or timeout."""


_MIN_VIDEO_SAMPLE_FRAMES = 2
_MAX_VIDEO_SAMPLE_FRAMES = 40


class _RefinementTerminalFailure(RuntimeError):
    """Internal control flow carrying a safe terminal contract error."""

    def __init__(self, error: RefinementError) -> None:
        super().__init__(error.message)
        self.error = error


def _float_setting(name: str, default: float, minimum: float) -> float:
    raw_value = os.getenv(name, str(default))
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _int_setting(name: str, default: int, minimum: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _bounded_int_setting(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = _int_setting(name, default, minimum)
    if value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return value


def _bounded_float_setting(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    value = _float_setting(name, default, minimum)
    if value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return value


def _first_nonempty_env(*names: str) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _csv_env(name: str) -> FrozenSet[str]:
    return frozenset(
        value.strip() for value in os.getenv(name, "").split(",") if value.strip()
    )


def _uses_unauthenticated_internal_endpoint(base_url: str) -> bool:
    parsed = urlsplit(base_url)
    if parsed.scheme != "http" or parsed.hostname is None:
        return False
    return is_trusted_internal_http_host(parsed.hostname)


def _endpoint_api_key(base_url: str, *role_names: str) -> Optional[str]:
    role_key = _first_nonempty_env(*role_names)
    if role_key is not None:
        return role_key
    if get_refinement_runner_mode() == OPENAI_COMPATIBLE_RUNNER_MODE:
        return _first_nonempty_env("REFINEMENT_API_KEY", "REFINEMENT_NIM_API_KEY") or (
            "not-used" if _uses_unauthenticated_internal_endpoint(base_url) else None
        )
    shared_refinement_key = _first_nonempty_env(
        "REFINEMENT_API_KEY", "REFINEMENT_NIM_API_KEY"
    )
    if shared_refinement_key is not None:
        return shared_refinement_key
    if _uses_unauthenticated_internal_endpoint(base_url):
        return "not-used"
    return _first_nonempty_env("NVIDIA_API_KEY")


def _choice_setting(name: str, default: str, allowed: set[str]) -> str:
    value = os.getenv(name, default).strip().lower()
    if value not in allowed:
        choices = ", ".join(sorted(allowed))
        raise ValueError(f"{name} must be one of: {choices}.")
    return value


@dataclass(frozen=True)
class RefinementWorkerSettings:
    """Configuration for one independently scalable worker process."""

    worker_id: str
    poll_seconds: float
    lease_seconds: int
    max_runtime_seconds: int
    simulation_step_seconds: float
    purge_interval_seconds: int
    planner_api_key: Optional[str] = field(default=None, repr=False)
    fallback_llm_api_key: Optional[str] = field(default=None, repr=False)
    judge_api_key: Optional[str] = field(default=None, repr=False)
    event_judge_api_key: Optional[str] = field(default=None, repr=False)
    vlm_api_key: Optional[str] = field(default=None, repr=False)
    planner_base_url: str = ""
    fallback_llm_base_url: str = "https://integrate.api.nvidia.com/v1"
    judge_base_url: str = ""
    judge_endpoint_models: FrozenSet[str] = field(default_factory=frozenset)
    event_judge_base_url: str = ""
    event_judge_has_dedicated_endpoint: bool = False
    event_judge_endpoint_models: FrozenSet[str] = field(default_factory=frozenset)
    vlm_base_url: str = ""
    planner_model_id: str = DEFAULT_HOSTED_PLANNER_MODEL
    planner_endpoint_models: FrozenSet[str] = field(
        default_factory=lambda: frozenset({DEFAULT_HOSTED_PLANNER_MODEL})
    )
    request_timeout_seconds: float = 120.0
    request_max_tokens: int = 4096
    adaptive_reasoning_effort: str = "high"
    astra_max_completion_tokens: int = 32768
    request_temperature: float = 0.2
    request_top_p: float = 0.7
    video_fps: float = 2.0
    request_max_retries: int = 2
    request_backoff_seconds: float = 1.0
    request_max_retry_delay_seconds: float = 120.0
    response_validation_attempts: int = 3
    vlm_concurrency: int = 6
    judge_concurrency: int = 4
    media_url_ttl_seconds: int = 3600
    media_transport: str = "url"
    media_max_bytes: int = DEFAULT_MAX_INLINE_MEDIA_BYTES
    camera_bundle_max_bytes: int = 512 * 1024 * 1024

    @classmethod
    def from_env(cls) -> "RefinementWorkerSettings":
        default_worker_id = f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex[:8]}"
        legacy_llm_base_url = _first_nonempty_env("REFINEMENT_LLM_BASE_URL")
        planner_model_id = (
            _first_nonempty_env(
                "REFINEMENT_PLANNER_MODEL",
                "REFINEMENT_LLM_MODEL",
            )
            or DEFAULT_HOSTED_PLANNER_MODEL
        )
        if get_refinement_runner_mode() == OPENAI_COMPATIBLE_RUNNER_MODE:
            # Use the API's role registry: legacy shared-model fallbacks must not
            # allow the worker to start with a configuration the API rejects.
            models = resolve_refinement_models(
                QueryConditionedRubricRefinementOptions()
            )
            planner_model_id = models[RefinementModelRole.RUBRIC_PLANNER.value].model_id
        planner_base_url = (
            _first_nonempty_env("REFINEMENT_PLANNER_BASE_URL")
            or legacy_llm_base_url
            or ""
        )
        judge_base_url = (
            _first_nonempty_env("REFINEMENT_JUDGE_BASE_URL")
            or legacy_llm_base_url
            or ""
        )
        dedicated_event_url = _first_nonempty_env("REFINEMENT_EVENT_JUDGE_BASE_URL")
        event_judge_base_url = dedicated_event_url or judge_base_url
        judge_model = (
            _first_nonempty_env("REFINEMENT_JUDGE_MODEL", "REFINEMENT_LLM_MODEL")
            or DEFAULT_HOSTED_JUDGE_MODEL
        )
        event_judge_model = (
            _first_nonempty_env("REFINEMENT_EVENT_JUDGE_MODEL") or judge_model
        )
        judge_endpoint_models = {
            judge_model,
            *_csv_env("REFINEMENT_REGISTERED_JUDGE_MODELS"),
            *_csv_env("REFINEMENT_REGISTERED_LLM_MODELS"),
        }
        event_judge_endpoint_models = {
            event_judge_model,
            *_csv_env("REFINEMENT_REGISTERED_EVENT_JUDGE_MODELS"),
        }
        if dedicated_event_url is None and not _first_nonempty_env(
            "REFINEMENT_EVENT_JUDGE_MODEL"
        ):
            event_judge_endpoint_models.update(
                _csv_env("REFINEMENT_REGISTERED_JUDGE_MODELS")
            )
            event_judge_endpoint_models.update(
                _csv_env("REFINEMENT_REGISTERED_LLM_MODELS")
            )
        event_key_names = ["REFINEMENT_EVENT_JUDGE_API_KEY"]
        if dedicated_event_url is None:
            event_key_names.extend(
                ("REFINEMENT_JUDGE_API_KEY", "REFINEMENT_LLM_API_KEY")
            )
        vlm_base_url = _first_nonempty_env("REFINEMENT_VLM_BASE_URL") or ""
        if get_refinement_runner_mode() in HOSTED_RUNNER_MODES:
            missing_endpoints = [
                name
                for name, value in (
                    ("REFINEMENT_PLANNER_BASE_URL", planner_base_url),
                    ("REFINEMENT_JUDGE_BASE_URL", judge_base_url),
                    ("REFINEMENT_VLM_BASE_URL", vlm_base_url),
                )
                if not value
            ]
            if missing_endpoints:
                raise ValueError(
                    "Hosted refinement requires explicit model endpoints: "
                    + ", ".join(missing_endpoints)
                    + "."
                )
        fallback_llm_base_url = legacy_llm_base_url or (
            ""
            if get_refinement_runner_mode() == OPENAI_COMPATIBLE_RUNNER_MODE
            else "https://integrate.api.nvidia.com/v1"
        )
        judge_api_key = _endpoint_api_key(
            judge_base_url,
            "REFINEMENT_JUDGE_API_KEY",
            "REFINEMENT_LLM_API_KEY",
        )
        fallback_llm_api_key = _endpoint_api_key(
            fallback_llm_base_url,
            "REFINEMENT_LLM_API_KEY",
        )
        planner_endpoint_models = frozenset(
            {
                planner_model_id,
                *_csv_env("REFINEMENT_REGISTERED_PLANNER_MODELS"),
            }
        )
        if get_refinement_runner_mode() == OPENAI_COMPATIBLE_RUNNER_MODE:
            # The API accepts shared LLM aliases for the explicit planner role.
            # Legacy hosted modes keep routing these aliases through the fallback.
            planner_endpoint_models |= _csv_env("REFINEMENT_REGISTERED_LLM_MODELS")
        return cls(
            worker_id=os.getenv("REFINEMENT_WORKER_ID", default_worker_id),
            poll_seconds=_float_setting("REFINEMENT_WORKER_POLL_SECONDS", 1.0, 0.05),
            lease_seconds=_int_setting("REFINEMENT_WORKER_LEASE_SECONDS", 30, 5),
            max_runtime_seconds=_int_setting(
                "REFINEMENT_WORKER_MAX_RUNTIME_SECONDS", 3600, 1
            ),
            simulation_step_seconds=_float_setting(
                "REFINEMENT_SIMULATION_STEP_SECONDS", 0.25, 0.0
            ),
            purge_interval_seconds=_int_setting(
                "REFINEMENT_WORKER_PURGE_INTERVAL_SECONDS", 300, 10
            ),
            planner_api_key=_endpoint_api_key(
                planner_base_url,
                "REFINEMENT_PLANNER_API_KEY",
                "REFINEMENT_LLM_API_KEY",
            ),
            fallback_llm_api_key=fallback_llm_api_key,
            judge_api_key=judge_api_key,
            event_judge_api_key=_endpoint_api_key(
                event_judge_base_url, *event_key_names
            ),
            vlm_api_key=_endpoint_api_key(
                vlm_base_url,
                "REFINEMENT_VLM_API_KEY",
            ),
            planner_base_url=planner_base_url,
            fallback_llm_base_url=fallback_llm_base_url,
            judge_base_url=judge_base_url,
            judge_endpoint_models=frozenset(judge_endpoint_models),
            event_judge_base_url=event_judge_base_url,
            event_judge_has_dedicated_endpoint=dedicated_event_url is not None,
            event_judge_endpoint_models=frozenset(event_judge_endpoint_models),
            vlm_base_url=vlm_base_url,
            planner_model_id=planner_model_id,
            planner_endpoint_models=planner_endpoint_models,
            request_timeout_seconds=_float_setting(
                "REFINEMENT_REQUEST_TIMEOUT_SECONDS", 120.0, 1.0
            ),
            request_max_tokens=_int_setting("REFINEMENT_MAX_TOKENS", 4096, 1),
            adaptive_reasoning_effort=os.getenv(
                "ADAPTIVE_REASONING_EFFORT",
                os.getenv("ADAPTIVE_ASTRA_REASONING_EFFORT", "high"),
            )
            .strip()
            .lower(),
            astra_max_completion_tokens=_int_setting(
                "ADAPTIVE_ASTRA_MAX_COMPLETION_TOKENS", 32768, 1
            ),
            request_temperature=_bounded_float_setting(
                "REFINEMENT_TEMPERATURE", 0.2, 0.0, 2.0
            ),
            request_top_p=_bounded_float_setting("REFINEMENT_TOP_P", 0.7, 0.0, 1.0),
            video_fps=_float_setting("REFINEMENT_VIDEO_FPS", 2.0, 0.01),
            request_max_retries=_int_setting("REFINEMENT_REQUEST_MAX_RETRIES", 2, 0),
            request_backoff_seconds=_float_setting(
                "REFINEMENT_REQUEST_BACKOFF_SECONDS", 1.0, 0.0
            ),
            request_max_retry_delay_seconds=_float_setting(
                "REFINEMENT_REQUEST_MAX_RETRY_DELAY_SECONDS", 120.0, 0.01
            ),
            response_validation_attempts=_int_setting(
                "REFINEMENT_RESPONSE_VALIDATION_ATTEMPTS",
                3,
                1,
            ),
            vlm_concurrency=_bounded_int_setting(
                "REFINEMENT_VLM_CONCURRENCY",
                6,
                1,
                64,
            ),
            judge_concurrency=_bounded_int_setting(
                "REFINEMENT_JUDGE_CONCURRENCY",
                4,
                1,
                32,
            ),
            media_url_ttl_seconds=_int_setting(
                "REFINEMENT_MEDIA_URL_TTL_SECONDS", 3600, 1
            ),
            media_transport=_choice_setting(
                "REFINEMENT_MEDIA_TRANSPORT",
                "url",
                {"url", "base64"},
            ),
            media_max_bytes=_int_setting(
                "REFINEMENT_MEDIA_MAX_BYTES",
                DEFAULT_MAX_INLINE_MEDIA_BYTES,
                1,
            ),
            camera_bundle_max_bytes=_int_setting(
                "REFINEMENT_CAMERA_BUNDLE_MAX_BYTES", 512 * 1024 * 1024, 1,
            ),
        )


_CallResult = TypeVar("_CallResult")


class _LeaseHeartbeat:
    """Renew a job lease while synchronous provider requests are in flight."""

    def __init__(
        self,
        *,
        store: RefinementJobStore,
        record: RefinementJobRecord,
        lease_token: str,
        settings: RefinementWorkerSettings,
        worker_stop_event: Event,
        job_started: float,
    ) -> None:
        self._store = store
        self._record = record
        self._lease_token = lease_token
        self._settings = settings
        self._worker_stop_event = worker_stop_event
        self._job_started = job_started
        self._done = Event()
        self._cancel_requested = Event()
        self._runtime_exceeded = Event()
        self._abort_requested = Event()
        self._failure: Optional[Exception] = None
        self._thread = Thread(
            target=self._run,
            name=f"refinement-heartbeat-{record.id[:12]}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._done.set()
        self._thread.join()

    def should_cancel_request(self) -> bool:
        """Tell the retry loop to stop without doing database I/O there."""

        return (
            self._worker_stop_event.is_set()
            or self._cancel_requested.is_set()
            or self._runtime_exceeded.is_set()
            or self._abort_requested.is_set()
            or self._failure is not None
        )

    def request_abort(self) -> None:
        """Stop provider retries after a coordinator-side stage failure."""

        self._abort_requested.set()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested.is_set()

    @property
    def runtime_exceeded(self) -> bool:
        return self._runtime_exceeded.is_set()

    @property
    def failure(self) -> Optional[Exception]:
        return self._failure

    def _run(self) -> None:
        heartbeat_interval = max(0.25, self._settings.lease_seconds / 3)
        while not self._done.is_set():
            runtime_remaining = self._settings.max_runtime_seconds - (
                time.monotonic() - self._job_started
            )
            if runtime_remaining <= 0:
                self._runtime_exceeded.set()
                runtime_remaining = heartbeat_interval
            if self._done.wait(min(heartbeat_interval, runtime_remaining)):
                return
            try:
                latest = self._store.heartbeat(
                    self._record.id,
                    self._lease_token,
                    lease_seconds=self._settings.lease_seconds,
                )
            except Exception as exc:
                self._failure = exc
                return
            if latest.cancellation_requested:
                self._cancel_requested.set()


class SimulatedRefinementWorker:
    """Exercise the real job lifecycle with explicit development-only outputs."""

    def __init__(
        self,
        store: RefinementJobStore,
        settings: RefinementWorkerSettings,
    ) -> None:
        self.store = store
        self.settings = settings
        self.stop_event = Event()
        self._last_purge = 0.0

    def stop(self) -> None:
        """Stop polling after the current database operation."""

        self.stop_event.set()

    def _log_event(
        self,
        level: str,
        event: str,
        *,
        record: Optional[RefinementJobRecord] = None,
        **fields: Any,
    ) -> None:
        """Emit one secret-free, machine-readable worker lifecycle event."""

        payload: dict[str, Any] = {
            "event": event,
            "worker_id": self.settings.worker_id,
            "runner_mode": get_refinement_runner_mode(),
        }
        if record is not None:
            payload["job_id"] = record.id
            collection_id = getattr(record, "collection_id", None)
            if collection_id is not None:
                payload["collection_id"] = collection_id
            attempt = getattr(record, "attempts", None)
            if attempt is not None:
                payload["attempt"] = attempt
        payload.update(fields)
        getattr(logger, level)(
            "refinement_event=%s",
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
        )

    def run_forever(self) -> None:
        """Claim and process jobs until SIGINT or SIGTERM."""

        self._log_event("info", "worker_started")
        while not self.stop_event.is_set():
            try:
                worked = self.run_once()
                self._purge_expired_if_due()
            except RefinementJobStoreError as exc:
                self._log_event(
                    "error",
                    "store_operation_failed",
                    error_type=type(exc).__name__,
                )
                worked = False
            except Exception as exc:
                self._log_event(
                    "error",
                    "worker_loop_failed",
                    error_type=type(exc).__name__,
                )
                worked = False
            if not worked:
                self.stop_event.wait(self.settings.poll_seconds)

    def run_once(self) -> bool:
        """Process at most one job and report whether a job was claimed."""

        record = self.store.claim_next(
            self.settings.worker_id,
            lease_seconds=self.settings.lease_seconds,
        )
        if record is None:
            return False
        if record.lease_token is None:
            raise RefinementJobLeaseLost(
                f"Claimed job {record.id} did not include a lease token."
            )

        self._log_event("info", "job_claimed", record=record)

        try:
            if record.status == RefinementJobStatus.CANCEL_REQUESTED:
                self.store.finish_cancelled(record.id, record.lease_token)
                self._log_event("info", "job_cancelled", record=record)
                return True
            self._run_record(record)
            self._log_event("info", "job_completed", record=record)
        except _RefinementStopped:
            self._log_event("info", "job_stopped", record=record)
        except _RefinementTerminalFailure as exc:
            try:
                if self.store.is_cancel_requested(record.id, record.lease_token):
                    self.store.finish_cancelled(record.id, record.lease_token)
                    self._log_event("info", "job_cancelled", record=record)
                else:
                    self.store.finish_failed(
                        record.id,
                        record.lease_token,
                        error=exc.error,
                    )
                    self._log_event(
                        "warning",
                        "job_failed",
                        record=record,
                        error_code=exc.error.code,
                    )
            except RefinementJobStoreError:
                self._log_event(
                    "warning",
                    "terminal_state_publish_failed",
                    record=record,
                )
        except RefinementJobLeaseLost:
            self._log_event("warning", "job_lease_lost", record=record)
            try:
                if self.store.is_cancel_requested(record.id, record.lease_token):
                    self.store.finish_cancelled(record.id, record.lease_token)
                    self._log_event("info", "job_cancelled", record=record)
            except RefinementJobStoreError:
                pass
        except Exception as exc:
            self._log_event(
                "error",
                "job_failed",
                record=record,
                error_type=type(exc).__name__,
            )
            error = self._unexpected_failure_error()
            try:
                if self.store.is_cancel_requested(record.id, record.lease_token):
                    self.store.finish_cancelled(record.id, record.lease_token)
                else:
                    self.store.finish_failed(
                        record.id,
                        record.lease_token,
                        error=error,
                    )
            except RefinementJobStoreError:
                self._log_event(
                    "warning",
                    "terminal_state_publish_failed",
                    record=record,
                )
        return True

    def _run_record(self, record: RefinementJobRecord) -> None:
        self._validate_algorithm_revision(record)
        self._run_simulation(record)

    @classmethod
    def _supported_algorithm_revision(cls) -> str:
        return SIMULATED_ALGORITHM_REVISION

    @classmethod
    def _validate_algorithm_revision(cls, record: RefinementJobRecord) -> None:
        if record.algorithm_revision == cls._supported_algorithm_revision():
            return
        raise _RefinementTerminalFailure(
            RefinementError(
                code="REFINEMENT_ALGORITHM_REVISION_UNAVAILABLE",
                message=(
                    "This worker does not implement the algorithm revision "
                    "frozen into the accepted refinement job."
                ),
                retryable=False,
            )
        )

    def _load_context_candidates(
        self,
        record: RefinementJobRecord,
    ) -> List[dict[str, Any]]:
        """Load and validate the immutable candidates referenced by a job."""

        context = self.store.get_context(record.context_id)
        candidates = context.payload.get("candidates")
        if (
            not isinstance(candidates, list)
            or len(candidates) != record.input_count
            or any(not isinstance(candidate, dict) for candidate in candidates)
        ):
            raise _RefinementTerminalFailure(
                RefinementError(
                    code="REFINEMENT_CONTEXT_INVALID",
                    message=(
                        "The frozen fast-search candidate context is not "
                        "available in the expected form."
                    ),
                    retryable=False,
                )
            )
        return candidates

    @staticmethod
    def _unexpected_failure_error() -> RefinementError:
        return RefinementError(
            code="REFINEMENT_WORKER_FAILED",
            message="The simulated refinement worker could not complete the job.",
            retryable=True,
        )

    def _run_simulation(self, record: RefinementJobRecord) -> None:
        lease_token = record.lease_token
        assert lease_token is not None
        started = time.monotonic()
        candidates = self._load_context_candidates(record)
        rubric = self._rubric(record)
        steps = [RefinementProgressStep.model_validate(step) for step in record.steps]

        if self.store.get_checkpoint(record.id, "plan_rubric") is None:
            self._start_step(record, lease_token, steps, "plan_rubric")
            self._wait_or_cancel(record, lease_token, started)
            self.store.save_checkpoint(
                record.id,
                lease_token,
                "plan_rubric",
                rubric.model_dump(mode="json"),
            )
        self._complete_step(
            record,
            lease_token,
            steps,
            "plan_rubric",
            completed=1,
        )

        observations: Dict[str, RefinementAtomObservation] = {}
        caption_checkpoints = {
            item["document_id"]: item["payload"]
            for item in self.store.list_checkpoints(
                record.id,
                stage="caption_candidates",
            )
        }
        if len(caption_checkpoints) < len(candidates):
            self._start_step(
                record,
                lease_token,
                steps,
                "caption_candidates",
                completed=len(caption_checkpoints),
            )
        for candidate in candidates:
            document_id = candidate["document_id"]
            checkpoint = caption_checkpoints.get(document_id)
            if checkpoint is None:
                self._wait_or_cancel(record, lease_token, started)
                observation = self._observation()
                checkpoint = observation.model_dump(mode="json")
                self.store.save_checkpoint(
                    record.id,
                    lease_token,
                    "caption_candidates",
                    checkpoint,
                    document_id=document_id,
                )
                caption_checkpoints[document_id] = checkpoint
                self._advance_step(
                    record,
                    lease_token,
                    steps,
                    "caption_candidates",
                    len(caption_checkpoints),
                )
            observations[document_id] = RefinementAtomObservation.model_validate(
                checkpoint
            )
        self._complete_step(
            record,
            lease_token,
            steps,
            "caption_candidates",
            completed=len(candidates),
        )

        atom_results: Dict[str, RefinementAtomResult] = {}
        judgment_checkpoints = {
            item["document_id"]: item["payload"]
            for item in self.store.list_checkpoints(
                record.id,
                stage="judge_candidates",
            )
        }
        if len(judgment_checkpoints) < len(candidates):
            self._start_step(
                record,
                lease_token,
                steps,
                "judge_candidates",
                completed=len(judgment_checkpoints),
            )
        for candidate in candidates:
            document_id = candidate["document_id"]
            checkpoint = judgment_checkpoints.get(document_id)
            if checkpoint is None:
                self._wait_or_cancel(record, lease_token, started)
                atom_result = RefinementAtomResult(
                    atom_id="A1",
                    observation=observations[document_id],
                    judgment=RefinementAtomJudgment(
                        verdict=RubricVerdict.UNKNOWN,
                        confidence=0.0,
                        rationale=(
                            "Development simulation did not invoke a rubric judge."
                        ),
                    ),
                )
                checkpoint = atom_result.model_dump(mode="json")
                self.store.save_checkpoint(
                    record.id,
                    lease_token,
                    "judge_candidates",
                    checkpoint,
                    document_id=document_id,
                )
                judgment_checkpoints[document_id] = checkpoint
                self._advance_step(
                    record,
                    lease_token,
                    steps,
                    "judge_candidates",
                    len(judgment_checkpoints),
                )
            atom_results[document_id] = RefinementAtomResult.model_validate(checkpoint)
        self._complete_step(
            record,
            lease_token,
            steps,
            "judge_candidates",
            completed=len(candidates),
        )

        self._start_step(record, lease_token, steps, "rank_candidates")
        self._wait_or_cancel(record, lease_token, started)
        warning = RefinementError(
            code="DEVELOPMENT_SIMULATION",
            message=(
                "This result was produced by the development lifecycle simulator. "
                "No LLM or VLM refinement was performed."
            ),
            retryable=False,
        )
        counts = RefinementVerdictCounts(unknown=1, total=1)
        ranking: List[RefinementRankingItem] = []
        details: Dict[str, DocumentRefinementDetail] = {}
        for candidate in candidates:
            document_id = candidate["document_id"]
            coarse_rank = candidate["coarse_rank"]
            coarse_score = candidate.get("coarse_score")
            detail_path = (
                f"/v1/collections/{record.collection_id}/refinements/"
                f"{record.id}/documents/{quote(document_id, safe='')}"
            )
            ranking.append(
                RefinementRankingItem(
                    document_id=document_id,
                    state=RefinementCandidateState.SUCCEEDED,
                    coarse_rank=coarse_rank,
                    coarse_score=coarse_score,
                    output_rank=coarse_rank,
                    refined_rank=coarse_rank,
                    refinement_score=0.0,
                    counts=counts,
                    detail_path=detail_path,
                )
            )
            details[document_id] = DocumentRefinementDetail(
                refinement_id=record.id,
                rubric_id=rubric.id,
                document_id=document_id,
                state=RefinementCandidateState.SUCCEEDED,
                coarse_rank=coarse_rank,
                coarse_score=coarse_score,
                output_rank=coarse_rank,
                refined_rank=coarse_rank,
                refinement_score=0.0,
                counts=counts,
                atom_results=[atom_results[document_id]],
                overall_note=(
                    "Candidate order is unchanged because this is a development "
                    "lifecycle simulation."
                ),
            )

        result = RefinementResultSummary(
            id=record.id,
            collection_id=record.collection_id,
            method=record.method,
            algorithm_revision=record.algorithm_revision,
            models=record.models,
            status=RefinementJobStatus.SUCCEEDED_WITH_WARNINGS,
            intent=record.intent,
            input_count=record.input_count,
            context_id=record.context_id,
            score_definition=RefinementScoreDefinition(
                name="development_passthrough",
                minimum=0.0,
                maximum=1.0,
                higher_is_better=True,
            ),
            rubric=rubric,
            ranking=ranking,
            completed_at=datetime.now(timezone.utc),
            warnings=[warning],
        )
        self.store.save_checkpoint(
            record.id,
            lease_token,
            "rank_candidates",
            result.model_dump(mode="json"),
        )
        self._complete_step(
            record,
            lease_token,
            steps,
            "rank_candidates",
            completed=1,
        )
        self._check_cancel(record, lease_token)
        self.store.finish_success(
            record.id,
            lease_token,
            result=result,
            details=details,
            warnings=[warning],
        )

    def _rubric(self, record: RefinementJobRecord) -> RefinementRubric:
        return RefinementRubric(
            id=f"{record.id}:development-simulation",
            summary="Development-only single-atom rubric for lifecycle validation.",
            logic="A1",
            atoms=[
                RefinementRubricAtom(
                    id="A1",
                    condition=record.intent,
                    criteria=RefinementRubricCriteria(
                        evidence_to_check=(
                            "No evidence is checked by the development simulator."
                        ),
                        met="Not produced by the development simulator.",
                        not_met="Not produced by the development simulator.",
                        unknown="The simulator always returns unknown.",
                    ),
                )
            ],
        )

    @staticmethod
    def _observation() -> RefinementAtomObservation:
        return RefinementAtomObservation(
            coverage=EvidenceCoverage.NONE,
            time_range=None,
            evidence="",
            counterevidence="",
            uncertainty=(
                "Development simulation did not invoke an evidence-captioning VLM."
            ),
        )

    def _wait_or_cancel(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
    ) -> None:
        deadline = time.monotonic() + self.settings.simulation_step_seconds
        heartbeat_interval = max(0.25, self.settings.lease_seconds / 3)
        while True:
            self._check_runtime(record, lease_token, started)
            self._check_cancel(record, lease_token)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self.stop_event.wait(min(remaining, heartbeat_interval)):
                # Leave the durable job resumable after this worker's lease expires.
                raise _RefinementStopped("Worker is shutting down.")
            self.store.heartbeat(
                record.id,
                lease_token,
                lease_seconds=self.settings.lease_seconds,
            )
        self.store.heartbeat(
            record.id,
            lease_token,
            lease_seconds=self.settings.lease_seconds,
        )
        self._check_cancel(record, lease_token)

    def _check_runtime(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
    ) -> None:
        if time.monotonic() - started <= self.settings.max_runtime_seconds:
            return
        self.store.finish_failed(
            record.id,
            lease_token,
            error=RefinementError(
                code="REFINEMENT_TIMEOUT",
                message="Refinement exceeded its configured maximum runtime.",
                retryable=True,
            ),
        )
        raise _RefinementStopped("Refinement runtime limit exceeded.")

    def _check_cancel(
        self,
        record: RefinementJobRecord,
        lease_token: str,
    ) -> None:
        if not self.store.is_cancel_requested(record.id, lease_token):
            return
        self.store.finish_cancelled(record.id, lease_token)
        raise _RefinementStopped("Refinement cancellation was acknowledged.")

    def _start_step(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        steps: List[RefinementProgressStep],
        code: str,
        *,
        completed: int = 0,
    ) -> None:
        self._set_step(
            steps,
            code,
            status=RefinementStepStatus.RUNNING,
            completed=completed,
        )
        self._publish_steps(record, lease_token, steps)

    def _advance_step(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        steps: List[RefinementProgressStep],
        code: str,
        completed: int,
    ) -> None:
        self._set_step(
            steps,
            code,
            status=RefinementStepStatus.RUNNING,
            completed=completed,
        )
        self._publish_steps(record, lease_token, steps)

    def _complete_step(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        steps: List[RefinementProgressStep],
        code: str,
        *,
        completed: int,
    ) -> None:
        self._set_step(
            steps,
            code,
            status=RefinementStepStatus.SUCCEEDED,
            completed=completed,
        )
        self._publish_steps(record, lease_token, steps)

    @staticmethod
    def _set_step(
        steps: List[RefinementProgressStep],
        code: str,
        *,
        status: RefinementStepStatus,
        completed: int,
    ) -> None:
        for step in steps:
            if step.code == code:
                step.status = status
                step.completed = completed
                return
        raise ValueError(f"Unknown refinement progress step '{code}'.")

    def _publish_steps(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        steps: List[RefinementProgressStep],
    ) -> None:
        running_steps = [
            step.code for step in steps if step.status == RefinementStepStatus.RUNNING
        ]
        if running_steps:
            # ``current_step`` is the primary compact-display step, not the
            # only active step. Prefer the furthest downstream running stage
            # so overlapping candidate work never makes the label jump back.
            current_step: str | None = running_steps[-1]
        else:
            current_step = None
        self.store.update_progress(
            record.id,
            lease_token,
            current_step=current_step,
            steps=[step.model_dump(mode="json") for step in steps],
        )

    def _purge_expired_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_purge < self.settings.purge_interval_seconds:
            return
        purged = self.store.purge_expired()
        self._last_purge = now
        if purged.total_deleted:
            logger.info(
                "Purged %s retained refinement jobs and %s expired contexts.",
                purged.jobs_deleted,
                purged.contexts_deleted,
            )


class HostedNIMRefinementWorker(SimulatedRefinementWorker):
    """Run refinement against role-specific OpenAI-compatible endpoints."""

    def _run_event_pipeline(self, record, clients) -> None:
        """Use the shared lease, progress and publication lifecycle for event text."""
        lease_token = record.lease_token
        assert lease_token is not None
        started = time.monotonic()
        self._check_cancel(record, lease_token)
        candidates = self._load_context_candidates(record)
        steps = [RefinementProgressStep.model_validate(step) for step in record.steps]
        try:
            aggregation = EventRerankAggregation(
                record.options.get("aggregation", EventRerankAggregation.MAX_TWO)
            )
            selected = prepare_frozen_events(
                candidates, record.options.get("max_events", 4)
            )
        except ValueError as exc:
            raise _RefinementTerminalFailure(
                RefinementError(
                    code="REFINEMENT_EVENT_CONTEXT_INVALID",
                    message=str(exc),
                    retryable=False,
                    step="prepare_events",
                )
            ) from None
        batches = event_batches(selected)
        self._complete_step(
            record, lease_token, steps, "prepare_events", completed=len(candidates)
        )
        for step in steps:
            if step.code == "score_events":
                step.total = len(batches)
        scores = self._score_event_batches(
            record, lease_token, started, steps, batches, clients
        )
        self._start_step(record, lease_token, steps, "rank_candidates")
        warnings = []
        score_limit, score_name = {
            EventRerankAggregation.MAX: (1, "max_event_score"),
            EventRerankAggregation.AVG: (None, "mean_event_score"),
            EventRerankAggregation.MAX_TWO: (2, "mean_best_two_event_scores"),
        }[aggregation]
        outcomes = []
        for candidate in candidates:
            document_id = candidate["document_id"]
            evidence = [
                {**event, "score": scores[event_text_key(event)]}
                for event in selected[document_id]
            ]
            best = sorted((event["score"] for event in evidence), reverse=True)[
                :score_limit
            ]
            score = sum(best) / len(best) / 100 if best else None
            issue = None
            if score is None:
                issue = RefinementError(
                    code="REFINEMENT_EVENTS_MISSING",
                    message="This candidate has no stored events.",
                    retryable=False,
                    step="prepare_events",
                    document_id=document_id,
                )
                warnings.append(issue)
            outcomes.append((candidate, evidence, score, issue))
        outcomes.sort(
            key=lambda item: (item[2] is None, -(item[2] or 0), item[0]["coarse_rank"])
        )
        ranking, details = [], {}
        for output_rank, (candidate, evidence, score, issue) in enumerate(outcomes, 1):
            document_id = candidate["document_id"]
            state = (
                RefinementCandidateState.FAILED
                if issue
                else RefinementCandidateState.SUCCEEDED
            )
            common = dict(
                document_id=document_id,
                state=state,
                coarse_rank=candidate["coarse_rank"],
                coarse_score=candidate.get("coarse_score"),
                output_rank=output_rank,
                refined_rank=None if issue else output_rank,
                refinement_score=score,
                issue=issue,
            )
            ranking.append(
                RefinementRankingItem(
                    **common,
                    event_count=len(evidence) or None,
                    detail_path=f"/v1/collections/{record.collection_id}/refinements/{record.id}/documents/{quote(document_id, safe='')}",
                )
            )
            details[document_id] = DocumentRefinementDetail(
                **common,
                refinement_id=record.id,
                method=record.method,
                event_evidence=evidence,
            )
        result = RefinementResultSummary(
            id=record.id,
            collection_id=record.collection_id,
            context_id=record.context_id,
            method=record.method,
            algorithm_revision=record.algorithm_revision,
            models=record.models,
            status=(
                RefinementJobStatus.SUCCEEDED_WITH_WARNINGS
                if warnings
                else RefinementJobStatus.SUCCEEDED
            ),
            intent=record.intent,
            input_count=record.input_count,
            score_definition=RefinementScoreDefinition(
                name=score_name, minimum=0, maximum=1
            ),
            ranking=ranking,
            completed_at=datetime.now(timezone.utc),
            warnings=warnings,
        )
        self._check_runtime(record, lease_token, started)
        self._check_cancel(record, lease_token)
        self.store.save_checkpoint(
            record.id, lease_token, "rank_candidates", result.model_dump(mode="json")
        )
        self._complete_step(record, lease_token, steps, "rank_candidates", completed=1)
        self._check_cancel(record, lease_token)
        self.store.finish_success(
            record.id, lease_token, result=result, details=details, warnings=warnings
        )

    def _score_event_batches(
        self, record, lease_token, started, steps, batches, clients
    ):
        """Bound in-flight calls to judge slots; resume each durable batch exactly once."""
        checkpoints = {
            item["document_id"]: item["payload"]
            for item in self.store.list_checkpoints(record.id, stage="score_events")
        }
        scores = {}
        pending = deque()
        completed = 0
        for index, batch in enumerate(batches):
            batch_id = f"batch-{index}"
            checkpoint = checkpoints.get(batch_id)
            if checkpoint is None:
                pending.append((batch_id, batch))
                continue
            saved = checkpoint.get("scores")
            if (
                not isinstance(saved, dict)
                or set(saved) != set(batch)
                or any(
                    type(value) is not int or not 0 <= value <= 100
                    for value in saved.values()
                )
            ):
                raise _RefinementTerminalFailure(
                    RefinementError(
                        code="REFINEMENT_CHECKPOINT_INVALID",
                        message="An event scoring checkpoint is invalid.",
                        retryable=False,
                        step="score_events",
                    )
                )
            scores.update(saved)
            completed += 1
        self._start_step(
            record, lease_token, steps, "score_events", completed=completed
        )
        controller = _LeaseHeartbeat(
            store=self.store,
            record=record,
            lease_token=lease_token,
            settings=self.settings,
            worker_stop_event=self.stop_event,
            job_started=started,
        )
        available = deque(clients)
        futures = {}
        executor = ThreadPoolExecutor(
            max_workers=len(clients), thread_name_prefix="event-judge"
        )
        stage_error = None

        def score(batch, client):
            return score_event_batch(
                batch,
                query=record.intent,
                client=client,
                should_cancel=controller.should_cancel_request,
            )

        controller.start()
        try:
            while pending or futures:
                if controller.should_cancel_request():
                    pending.clear()
                    for future in futures:
                        future.cancel()
                while pending and available and not controller.should_cancel_request():
                    batch_id, batch = pending.popleft()
                    client = available.popleft()
                    futures[executor.submit(score, batch, client)] = (batch_id, client)
                if not futures:
                    break
                done, _ = wait(
                    futures,
                    timeout=max(0.25, self.settings.lease_seconds / 3),
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    batch_id, client = futures.pop(future)
                    available.append(client)
                    if future.cancelled() or controller.should_cancel_request():
                        continue
                    values = future.result()
                    if controller.should_cancel_request():
                        continue
                    self.store.save_checkpoint(
                        record.id,
                        lease_token,
                        "score_events",
                        {"scores": values},
                        document_id=batch_id,
                    )
                    scores.update(values)
                    completed += 1
                    self._advance_step(
                        record, lease_token, steps, "score_events", completed
                    )
        except BaseException as exc:
            stage_error = exc
            controller.request_abort()
            for future in futures:
                future.cancel()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            controller.stop()
        if controller.failure is not None:
            raise controller.failure
        if self.stop_event.is_set():
            raise _RefinementStopped("Worker is shutting down.")
        self._check_runtime(record, lease_token, started)
        self._check_cancel(record, lease_token)
        if stage_error is not None:
            if isinstance(stage_error, NIMClientError):
                raise _RefinementTerminalFailure(
                    RefinementError(
                        code="REFINEMENT_EVENT_SCORING_FAILED",
                        message="The event judge could not score a batch.",
                        retryable=(
                            False
                            if isinstance(stage_error, NIMResponseError)
                            else stage_error.retryable
                        ),
                        step="score_events",
                        model_role=RefinementModelRole.EVENT_JUDGE,
                    )
                ) from None
            raise stage_error
        if completed != len(batches):
            raise RuntimeError("Event pipeline ended before all batches completed.")
        self._complete_step(
            record, lease_token, steps, "score_events", completed=completed
        )
        return scores

    @classmethod
    def _supported_algorithm_revision(cls) -> str:
        return ALGORITHM_REVISION

    @classmethod
    def _validate_algorithm_revision(cls, record: RefinementJobRecord) -> None:
        if (
            record.method == RefinementMethod.QUERY_CONDITIONED_RUBRIC
            and record.algorithm_revision == MULTICAMERA_REFINEMENT_REVISION
        ):
            return
        if record.method != RefinementMethod.EVENT_RERANK:
            super()._validate_algorithm_revision(record)
            return
        if record.algorithm_revision != EVENT_ALGORITHM_REVISION:
            raise _RefinementTerminalFailure(
                RefinementError(
                    code="REFINEMENT_ALGORITHM_REVISION_UNAVAILABLE",
                    message=(
                        "This worker does not implement the algorithm revision "
                        "frozen into the accepted refinement job."
                    ),
                    retryable=False,
                )
            )

    def _run_record(self, record: RefinementJobRecord) -> None:
        self._validate_algorithm_revision(record)
        clients: List[HostedNIMClient] = []
        try:
            role_clients: Dict[
                RefinementModelRole,
                Tuple[HostedNIMClient, ...],
            ] = {}
            for role in refinement_model_roles(record.method):
                model_id = self._resolved_model_id(record, role)
                if role == RefinementModelRole.EVENT_JUDGE:
                    base_url, api_key = self._endpoint_for_role(
                        role,
                        model_id,
                        event_route=record.options.get("_event_judge_route"),
                    )
                else:
                    base_url, api_key = self._endpoint_for_role(role, model_id)
                if not api_key:
                    raise _RefinementTerminalFailure(
                        RefinementError(
                            code="REFINEMENT_CREDENTIALS_UNAVAILABLE",
                            message=(
                                "The refinement API credential is unavailable "
                                f"for role '{role.value}'."
                            ),
                            retryable=False,
                            model_role=role,
                        )
                    )
                if role == RefinementModelRole.EVIDENCE_CAPTIONER:
                    slot_count = self.settings.vlm_concurrency
                elif role in {
                    RefinementModelRole.RUBRIC_JUDGE,
                    RefinementModelRole.EVENT_JUDGE,
                }:
                    slot_count = self.settings.judge_concurrency
                else:
                    slot_count = 1
                role_slot_clients: List[HostedNIMClient] = []
                for _slot in range(slot_count):
                    client = HostedNIMClient(
                        api_key=api_key,
                        model=model_id,
                        base_url=base_url,
                        timeout_seconds=self.settings.request_timeout_seconds,
                        max_retries=self.settings.request_max_retries,
                        fresh_connections=os.getenv(
                            "REFINEMENT_FRESH_CONNECTIONS", "true"
                        ).lower()
                        == "true",
                        initial_backoff_seconds=(self.settings.request_backoff_seconds),
                        max_retry_delay_seconds=(
                            self.settings.request_max_retry_delay_seconds
                        ),
                    )
                    clients.append(client)
                    role_slot_clients.append(client)
                role_clients[role] = tuple(role_slot_clients)
        except _RefinementTerminalFailure:
            for client in clients:
                client.close()
            raise
        except Exception:
            for client in clients:
                client.close()
            raise _RefinementTerminalFailure(
                RefinementError(
                    code="REFINEMENT_CONFIGURATION_INVALID",
                    message=(
                        "The hosted refinement model client is not configured "
                        "correctly."
                    ),
                    retryable=False,
                )
            ) from None

        try:
            if record.method == RefinementMethod.EVENT_RERANK:
                self._run_event_pipeline(
                    record, role_clients[RefinementModelRole.EVENT_JUDGE]
                )
            else:
                self._run_hosted_pipeline(record, role_clients)
        finally:
            for client in clients:
                client.close()

    def _endpoint_for_role(
        self,
        role: RefinementModelRole,
        model_id: str,
        *,
        event_route: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        if role == RefinementModelRole.RUBRIC_PLANNER:
            if model_id not in self.settings.planner_endpoint_models:
                return (
                    self.settings.fallback_llm_base_url,
                    self.settings.fallback_llm_api_key,
                )
            return self.settings.planner_base_url, self.settings.planner_api_key
        if role == RefinementModelRole.EVENT_JUDGE:
            if (
                event_route == "event"
                and not self.settings.event_judge_has_dedicated_endpoint
            ):
                raise _RefinementTerminalFailure(
                    RefinementError(
                        code="REFINEMENT_CONFIGURATION_INVALID",
                        message="The event endpoint used by this accepted job is no longer configured.",
                        retryable=False,
                    )
                )
            if event_route is None:
                # Legacy jobs have no frozen route. Keep shared models on the
                # shared endpoint; retired event defaults stay on the event endpoint.
                event_route = (
                    "shared"
                    if model_id in self.settings.judge_endpoint_models
                    and model_id not in self.settings.event_judge_endpoint_models
                    else "event"
                )
            if event_route not in {"event", "shared"}:
                raise _RefinementTerminalFailure(
                    RefinementError(
                        code="REFINEMENT_CONFIGURATION_INVALID",
                        message="The accepted event job has an invalid endpoint route.",
                        retryable=False,
                    )
                )
            if self.settings.event_judge_base_url and (
                event_route == "event"
                or (
                    not self.settings.event_judge_has_dedicated_endpoint
                    and self.settings.event_judge_base_url
                    == self.settings.judge_base_url
                )
            ):
                return (
                    self.settings.event_judge_base_url,
                    self.settings.event_judge_api_key,
                )
        if role in {RefinementModelRole.RUBRIC_JUDGE, RefinementModelRole.EVENT_JUDGE}:
            return self.settings.judge_base_url, self.settings.judge_api_key
        return self.settings.vlm_base_url, self.settings.vlm_api_key

    @staticmethod
    def _unexpected_failure_error() -> RefinementError:
        return RefinementError(
            code="REFINEMENT_WORKER_FAILED",
            message="The hosted refinement worker could not complete the job.",
            retryable=True,
        )

    @staticmethod
    def _resolved_model_id(
        record: RefinementJobRecord,
        role: RefinementModelRole,
    ) -> str:
        model_record = record.models.get(role.value)
        if not isinstance(model_record, Mapping):
            raise _RefinementTerminalFailure(
                RefinementError(
                    code="REFINEMENT_MODEL_RESOLUTION_INVALID",
                    message=(
                        f"The accepted job has no frozen model for role '{role.value}'."
                    ),
                    retryable=False,
                    model_role=role,
                )
            )
        model_id = model_record.get("model_id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise _RefinementTerminalFailure(
                RefinementError(
                    code="REFINEMENT_MODEL_RESOLUTION_INVALID",
                    message=(
                        f"The accepted job has an invalid frozen model for role "
                        f"'{role.value}'."
                    ),
                    retryable=False,
                    model_role=role,
                )
            )
        return model_id.strip()

    def _run_hosted_pipeline(
        self,
        record: RefinementJobRecord,
        clients: Mapping[
            RefinementModelRole,
            Sequence[HostedNIMClient],
        ],
    ) -> None:
        lease_token = record.lease_token
        assert lease_token is not None
        started = time.monotonic()
        candidates = self._load_context_candidates(record)
        steps = [RefinementProgressStep.model_validate(step) for step in record.steps]
        camera_contexts = [
            CameraRefinementContext.model_validate(candidate["camera_context"])
            for candidate in candidates if candidate.get("camera_context") is not None
        ]

        rubric = self._plan_rubric(
            record,
            lease_token,
            started,
            steps,
            clients[RefinementModelRole.RUBRIC_PLANNER][0],
            has_candidates=bool(candidates),
            **({"camera_contexts": camera_contexts} if camera_contexts else {}),
        )
        judgment_checkpoints = self._caption_and_judge_candidates(
            record,
            lease_token,
            started,
            steps,
            candidates,
            rubric,
            clients[RefinementModelRole.EVIDENCE_CAPTIONER],
            clients[RefinementModelRole.RUBRIC_JUDGE],
        )
        self._rank_and_publish(
            record,
            lease_token,
            started,
            steps,
            candidates,
            rubric,
            judgment_checkpoints,
        )

    def _plan_rubric(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
        steps: List[RefinementProgressStep],
        client: HostedNIMClient,
        *,
        has_candidates: bool,
        camera_contexts: Sequence[CameraRefinementContext] = (),
    ) -> Optional[RefinementRubric]:
        final_checkpoint = self.store.get_checkpoint(record.id, "plan_rubric")
        if final_checkpoint is None:
            self._start_step(
                record,
                lease_token,
                steps,
                "plan_rubric",
            )

        if not has_candidates:
            if final_checkpoint is None:
                self._check_runtime(record, lease_token, started)
                self._check_cancel(record, lease_token)
                self.store.save_checkpoint(
                    record.id,
                    lease_token,
                    "plan_rubric",
                    {"empty_candidate_set": True},
                )
            self._complete_step(
                record,
                lease_token,
                steps,
                "plan_rubric",
                completed=1,
            )
            return None

        try:
            if final_checkpoint is not None:
                rubric = RefinementRubric.model_validate(final_checkpoint["payload"])
            else:
                draft_checkpoint = self.store.get_checkpoint(
                    record.id,
                    "plan_rubric_draft",
                )
                if draft_checkpoint is None:
                    draft_request = build_rubric_plan_request(
                        record.intent,
                        **({"camera_contexts": camera_contexts} if camera_contexts else {}),
                    )
                    draft = self._complete_validated_rubric(
                        record,
                        lease_token,
                        started,
                        client,
                        draft_request,
                        record.intent,
                    )
                    self.store.save_checkpoint(
                        record.id,
                        lease_token,
                        "plan_rubric_draft",
                        draft.model_dump(mode="json"),
                    )
                else:
                    draft = RefinementRubric.model_validate(draft_checkpoint["payload"])

                review_request = build_rubric_review_request(
                    record.intent,
                    draft,
                    **({"camera_contexts": camera_contexts} if camera_contexts else {}),
                )
                rubric = self._complete_validated_rubric(
                    record,
                    lease_token,
                    started,
                    client,
                    review_request,
                    record.intent,
                )
                self.store.save_checkpoint(
                    record.id,
                    lease_token,
                    "plan_rubric",
                    rubric.model_dump(mode="json"),
                )
        except (_RefinementStopped, RefinementJobStoreError):
            raise
        except Exception as exc:
            raise _RefinementTerminalFailure(self._planning_error(exc)) from None

        self._complete_step(
            record,
            lease_token,
            steps,
            "plan_rubric",
            completed=1,
        )
        return rubric

    def _complete_validated_rubric(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
        client: HostedNIMClient,
        request: StructuredModelRequest,
        raw_query: str,
    ) -> RefinementRubric:
        """Retry semantically invalid planner JSON without weakening validation."""

        retry_suffix = """

IMPORTANT CORRECTION FOR THIS RETRY:
Your previous response failed semantic cross-field validation. Rebuild the
entire JSON object from the raw query. Before responding, verify that atom IDs
are exactly A1 through An, `logic` references every emitted atom at least once,
`logic` references no absent atom, and every required query condition appears.
Atom IDs are references and may recur when faithful general Boolean structure
requires it; each unique semantic condition must still appear only once in the
`atoms` array. Ensure the expression is satisfiable, non-tautological, and every
emitted atom can affect its result.
Return the complete corrected JSON object only.
"""
        current_request = request
        last_error: Optional[Exception] = None
        for attempt in range(self.settings.response_validation_attempts):
            completion = self._text_completion(
                record,
                lease_token,
                started,
                client,
                current_request,
            )
            try:
                return validate_rubric_plan(
                    raw_query,
                    completion.json(),
                )
            except (NIMResponseError, TypeError, ValueError) as exc:
                last_error = exc
                if attempt + 1 >= self.settings.response_validation_attempts:
                    break
                logger.warning(
                    "Rubric response for refinement job %s failed semantic "
                    "validation; retrying planner call (%s/%s).",
                    record.id,
                    attempt + 2,
                    self.settings.response_validation_attempts,
                )
                current_request = replace(
                    request,
                    user_prompt=request.user_prompt + retry_suffix,
                )
        assert last_error is not None
        raise last_error

    @staticmethod
    def _planning_error(exc: Exception) -> RefinementError:
        if isinstance(exc, (NIMResponseError, TypeError, ValueError)):
            return RefinementError(
                code="REFINEMENT_PLAN_RESPONSE_INVALID",
                message=("The rubric planner returned an invalid structured response."),
                retryable=False,
                step="plan_rubric",
                model_role=RefinementModelRole.RUBRIC_PLANNER,
            )
        if isinstance(exc, NIMClientError):
            return RefinementError(
                code="REFINEMENT_PLAN_PROVIDER_FAILED",
                message="The hosted rubric planner request failed.",
                retryable=exc.retryable,
                step="plan_rubric",
                model_role=RefinementModelRole.RUBRIC_PLANNER,
            )
        return RefinementError(
            code="REFINEMENT_PLANNING_FAILED",
            message="The refinement rubric could not be created.",
            retryable=True,
            step="plan_rubric",
            model_role=RefinementModelRole.RUBRIC_PLANNER,
        )

    def _caption_and_judge_candidates(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
        steps: List[RefinementProgressStep],
        candidates: List[dict[str, Any]],
        rubric: Optional[RefinementRubric],
        caption_clients: Sequence[HostedNIMClient],
        judge_clients: Sequence[HostedNIMClient],
    ) -> Dict[str, dict[str, Any]]:
        """Pipeline durable caption checkpoints into concurrent judgments."""

        if not caption_clients:
            raise ValueError("At least one evidence-captioner client is required.")
        if not judge_clients:
            raise ValueError("At least one rubric-judge client is required.")

        candidate_order = {
            candidate["document_id"]: index
            for index, candidate in enumerate(candidates)
        }
        candidate_ids = set(candidate_order)
        candidates_by_id = {candidate["document_id"]: candidate for candidate in candidates}
        caption_checkpoints = {
            item["document_id"]: item["payload"]
            for item in self.store.list_checkpoints(
                record.id,
                stage="caption_candidates",
            )
            if item["document_id"] in candidate_ids
        }
        judgment_checkpoints = {
            item["document_id"]: item["payload"]
            for item in self.store.list_checkpoints(
                record.id,
                stage="judge_candidates",
            )
            if item["document_id"] in candidate_ids
        }

        if not candidates:
            self._publish_candidate_pipeline_progress(
                record,
                lease_token,
                steps,
                total=0,
                caption_completed=0,
                judge_completed=0,
                judge_started=False,
            )
            return judgment_checkpoints
        assert rubric is not None
        self._check_runtime(record, lease_token, started)
        self._check_cancel(record, lease_token)

        caption_pending: deque[Tuple[str, Mapping[str, Any]]] = deque()
        judge_pending: deque[Tuple[str, ValidatedEvidence]] = deque()
        derived_judge_failures: List[Tuple[str, dict[str, Any]]] = []
        for candidate in candidates:
            document_id = candidate["document_id"]
            caption_checkpoint = caption_checkpoints.get(document_id)
            if caption_checkpoint is None:
                # Repair a missing prerequisite even if a later checkpoint is
                # already present. The existing judgment is never recomputed.
                caption_pending.append((document_id, candidate))
                continue
            if document_id in judgment_checkpoints:
                continue
            try:
                evidence, caption_issue = self._evidence_checkpoint(
                    rubric,
                    caption_checkpoint,
                )
                if caption_issue is None:
                    assert evidence is not None
                    judge_pending.append((document_id, evidence))
                    continue
                derived_judge_failures.append(
                    (document_id, self._failure_checkpoint(caption_issue))
                )
            except Exception as exc:
                issue = self._candidate_error(
                    exc,
                    step="judge_candidates",
                    role=RefinementModelRole.RUBRIC_JUDGE,
                    document_id=document_id,
                )
                derived_judge_failures.append(
                    (document_id, self._failure_checkpoint(issue))
                )

        controller = _LeaseHeartbeat(
            store=self.store,
            record=record,
            lease_token=lease_token,
            settings=self.settings,
            worker_stop_event=self.stop_event,
            job_started=started,
        )
        caption_executor = ThreadPoolExecutor(
            max_workers=len(caption_clients),
            thread_name_prefix=f"refinement-caption-{record.id[:8]}",
        )
        judge_executor = ThreadPoolExecutor(
            max_workers=len(judge_clients),
            thread_name_prefix=f"refinement-judge-{record.id[:8]}",
        )
        available_caption_clients = deque(caption_clients)
        available_judge_clients = deque(judge_clients)
        caption_futures: Dict[
            Future[dict[str, Any]],
            Tuple[str, HostedNIMClient],
        ] = {}
        judge_futures: Dict[
            Future[dict[str, Any]],
            Tuple[str, HostedNIMClient],
        ] = {}
        stage_error: Optional[BaseException] = None
        judge_started = bool(judgment_checkpoints or judge_pending)

        def submit_captions() -> None:
            while (
                caption_pending
                and available_caption_clients
                and not controller.should_cancel_request()
            ):
                document_id, candidate = caption_pending.popleft()
                client = available_caption_clients.popleft()
                future = caption_executor.submit(
                    self._caption_one_candidate_without_heartbeat,
                    record,
                    candidate,
                    rubric,
                    client,
                    controller.should_cancel_request,
                )
                caption_futures[future] = (document_id, client)

        def submit_judgments() -> None:
            while (
                judge_pending
                and available_judge_clients
                and not controller.should_cancel_request()
            ):
                document_id, evidence = judge_pending.popleft()
                client = available_judge_clients.popleft()
                candidate_context = candidates_by_id[document_id].get("camera_context")
                camera_options = (
                    {"camera_context": {**candidate_context, "query": record.intent}}
                    if candidate_context is not None else {}
                )
                future = judge_executor.submit(
                    self._judge_one_candidate_without_heartbeat,
                    rubric,
                    evidence,
                    client,
                    controller.should_cancel_request,
                    **camera_options,
                )
                judge_futures[future] = (document_id, client)

        def persist_judge_failure(
            document_id: str,
            checkpoint: dict[str, Any],
        ) -> None:
            nonlocal judge_started
            if controller.should_cancel_request():
                return
            self.store.save_checkpoint(
                record.id,
                lease_token,
                "judge_candidates",
                checkpoint,
                document_id=document_id,
            )
            judgment_checkpoints[document_id] = checkpoint
            judge_started = True

        def route_caption_to_judge(
            document_id: str,
            checkpoint: dict[str, Any],
        ) -> None:
            nonlocal judge_started
            if document_id in judgment_checkpoints:
                return
            try:
                evidence, caption_issue = self._evidence_checkpoint(
                    rubric,
                    checkpoint,
                )
            except Exception as exc:
                issue = self._candidate_error(
                    exc,
                    step="judge_candidates",
                    role=RefinementModelRole.RUBRIC_JUDGE,
                    document_id=document_id,
                )
                persist_judge_failure(
                    document_id,
                    self._failure_checkpoint(issue),
                )
                return
            if caption_issue is not None:
                persist_judge_failure(
                    document_id,
                    self._failure_checkpoint(caption_issue),
                )
                return
            assert evidence is not None
            judge_pending.append((document_id, evidence))
            judge_started = True

        def publish_progress() -> None:
            self._publish_candidate_pipeline_progress(
                record,
                lease_token,
                steps,
                total=len(candidates),
                caption_completed=len(caption_checkpoints),
                judge_completed=len(judgment_checkpoints),
                judge_started=judge_started,
            )

        controller.start()
        try:
            for document_id, checkpoint in derived_judge_failures:
                if controller.should_cancel_request():
                    break
                persist_judge_failure(document_id, checkpoint)
            if not controller.should_cancel_request():
                publish_progress()
            submit_judgments()
            submit_captions()

            while caption_pending or judge_pending or caption_futures or judge_futures:
                in_flight = set(caption_futures) | set(judge_futures)
                if not in_flight:
                    break
                done, _not_done = wait(
                    in_flight,
                    timeout=max(0.25, self.settings.lease_seconds / 3),
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    if controller.should_cancel_request():
                        caption_pending.clear()
                        judge_pending.clear()
                        for future in caption_futures:
                            future.cancel()
                        for future in judge_futures:
                            future.cancel()
                    continue

                completed_captions = sorted(
                    done.intersection(caption_futures),
                    key=lambda future: candidate_order[caption_futures[future][0]],
                )
                for future in completed_captions:
                    document_id, client = caption_futures.pop(future)
                    available_caption_clients.append(client)
                    if future.cancelled():
                        continue
                    if controller.should_cancel_request():
                        continue
                    try:
                        checkpoint = future.result()
                    except Exception as exc:
                        issue = self._candidate_error(
                            exc,
                            step="caption_candidates",
                            role=RefinementModelRole.EVIDENCE_CAPTIONER,
                            document_id=document_id,
                        )
                        checkpoint = self._failure_checkpoint(issue)
                    if controller.should_cancel_request():
                        continue
                    self.store.save_checkpoint(
                        record.id,
                        lease_token,
                        "caption_candidates",
                        checkpoint,
                        document_id=document_id,
                    )
                    caption_checkpoints[document_id] = checkpoint
                    route_caption_to_judge(document_id, checkpoint)

                # Feed the judge immediately, before waiting for later VLM
                # completions. This is the cross-stage pipeline boundary.
                submit_judgments()

                completed_judgments = sorted(
                    done.intersection(judge_futures),
                    key=lambda future: candidate_order[judge_futures[future][0]],
                )
                for future in completed_judgments:
                    document_id, client = judge_futures.pop(future)
                    available_judge_clients.append(client)
                    if future.cancelled():
                        continue
                    if controller.should_cancel_request():
                        continue
                    try:
                        checkpoint = future.result()
                    except Exception as exc:
                        issue = self._candidate_error(
                            exc,
                            step="judge_candidates",
                            role=RefinementModelRole.RUBRIC_JUDGE,
                            document_id=document_id,
                        )
                        checkpoint = self._failure_checkpoint(issue)
                    if controller.should_cancel_request():
                        continue
                    self.store.save_checkpoint(
                        record.id,
                        lease_token,
                        "judge_candidates",
                        checkpoint,
                        document_id=document_id,
                    )
                    judgment_checkpoints[document_id] = checkpoint

                if not controller.should_cancel_request():
                    publish_progress()
                submit_judgments()
                submit_captions()
                if controller.should_cancel_request():
                    caption_pending.clear()
                    judge_pending.clear()
                    for future in caption_futures:
                        future.cancel()
                    for future in judge_futures:
                        future.cancel()
        except BaseException as exc:
            stage_error = exc
            controller.request_abort()
            caption_pending.clear()
            judge_pending.clear()
            for future in caption_futures:
                future.cancel()
            for future in judge_futures:
                future.cancel()
        finally:
            caption_executor.shutdown(wait=True, cancel_futures=True)
            judge_executor.shutdown(wait=True, cancel_futures=True)
            controller.stop()

        if stage_error is not None:
            raise stage_error
        if controller.failure is not None:
            raise controller.failure
        if self.stop_event.is_set():
            raise _RefinementStopped("Worker is shutting down.")
        if controller.cancel_requested:
            self._check_cancel(record, lease_token)
        if controller.runtime_exceeded:
            self._check_runtime(record, lease_token, started)
        self._check_runtime(record, lease_token, started)
        self._check_cancel(record, lease_token)

        if len(caption_checkpoints) != len(candidates):
            raise RuntimeError(
                "Caption pipeline ended before all candidates completed."
            )
        if len(judgment_checkpoints) != len(candidates):
            raise RuntimeError("Judge pipeline ended before all candidates completed.")
        return {
            candidate["document_id"]: judgment_checkpoints[candidate["document_id"]]
            for candidate in candidates
        }

    def _publish_candidate_pipeline_progress(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        steps: List[RefinementProgressStep],
        *,
        total: int,
        caption_completed: int,
        judge_completed: int,
        judge_started: bool,
    ) -> None:
        caption_status = (
            RefinementStepStatus.SUCCEEDED
            if caption_completed == total
            else RefinementStepStatus.RUNNING
        )
        if judge_completed == total:
            judge_status = RefinementStepStatus.SUCCEEDED
        elif judge_started:
            judge_status = RefinementStepStatus.RUNNING
        else:
            judge_status = RefinementStepStatus.PENDING
        self._set_step(
            steps,
            "caption_candidates",
            status=caption_status,
            completed=caption_completed,
        )
        self._set_step(
            steps,
            "judge_candidates",
            status=judge_status,
            completed=judge_completed,
        )
        self._publish_steps(record, lease_token, steps)

    def _caption_one_candidate_without_heartbeat(
        self,
        record: RefinementJobRecord,
        candidate: Mapping[str, Any],
        rubric: RefinementRubric,
        client: HostedNIMClient,
        should_cancel: Callable[[], bool],
    ) -> dict[str, Any]:
        """Resolve media and collect evidence without worker-thread store access."""

        if should_cancel():
            raise NIMRequestCancelled()
        context = candidate.get("camera_context")
        camera_context = (
            CameraRefinementContext.model_validate({**context, "query": record.intent})
            if context is not None else None
        )
        request = build_evidence_request(
            rubric,
            camera_context=camera_context,
        )
        views = candidate.get("camera_views") or []
        if len(views) > 1 and camera_context is not None:
            from .refinement.multicamera_media import resolve_camera_bundle_media

            resolved_media = resolve_camera_bundle_media(
                views, camera_context, maximum_bytes=self.settings.camera_bundle_max_bytes,
                should_cancel=should_cancel,
            )
        else:
            resolved_media = self._resolve_media_for_vlm(candidate.get("media"))
        media_reference = resolved_media.reference
        video_fps = self._video_fps_for_duration(
            resolved_media.duration_seconds,
        )
        resolved_media = None
        try:
            if should_cancel():
                raise NIMRequestCancelled()
            evidence = self._complete_validated_evidence_without_heartbeat(
                record,
                client,
                request,
                rubric,
                media_reference,
                video_fps,
                should_cancel,
            )
        finally:
            # Keep each inline video alive only for its active slot and retries.
            media_reference = ""
        return {
            "state": RefinementCandidateState.SUCCEEDED.value,
            "observations": [
                {
                    "atom_id": item.atom_id,
                    **item.observation.model_dump(mode="json"),
                }
                for item in evidence.observations
            ],
        }

    def _complete_validated_evidence_without_heartbeat(
        self,
        record: RefinementJobRecord,
        client: HostedNIMClient,
        request: StructuredModelRequest,
        rubric: RefinementRubric,
        media_reference: str,
        video_fps: float,
        should_cancel: Callable[[], bool],
    ) -> ValidatedEvidence:
        """Retry invalid evidence JSON under a shared stage heartbeat."""

        return self._complete_validated_evidence_with_call(
            record,
            request,
            rubric,
            lambda current_request: self._video_completion_without_heartbeat(
                record,
                client,
                current_request,
                media_reference,
                video_fps,
                should_cancel,
            ),
        )

    def _complete_validated_evidence_with_call(
        self,
        record: RefinementJobRecord,
        request: StructuredModelRequest,
        rubric: RefinementRubric,
        complete: Callable[[StructuredModelRequest], Any],
    ) -> ValidatedEvidence:
        """Retry invalid evidence JSON using the supplied transport call."""

        atom_ids = ", ".join(atom.id for atom in rubric.atoms)
        retry_suffix = f"""

IMPORTANT CORRECTION FOR THIS RETRY:
Your previous response failed structured evidence validation. Rebuild the
entire JSON object. Emit exactly one observation per atom in this order:
{atom_ids}. Include all six required observation fields, use valid enum values,
and keep every text field within the schema length limit. Return corrected JSON
only.
"""
        current_request = request
        last_error: Optional[Exception] = None
        for attempt in range(self.settings.response_validation_attempts):
            try:
                completion = complete(current_request)
                return validate_evidence_response(rubric, completion.json())
            except (NIMResponseError, TypeError, ValueError) as exc:
                last_error = exc
                if attempt + 1 >= self.settings.response_validation_attempts:
                    break
                logger.warning(
                    "Evidence response for refinement job %s failed structured "
                    "validation; retrying evidence call (%s/%s).",
                    record.id,
                    attempt + 2,
                    self.settings.response_validation_attempts,
                )
                current_request = replace(
                    request,
                    user_prompt=request.user_prompt + retry_suffix,
                )
        assert last_error is not None
        raise last_error

    def _judge_one_candidate_without_heartbeat(
        self,
        rubric: RefinementRubric,
        evidence: ValidatedEvidence,
        client: HostedNIMClient,
        should_cancel: Callable[[], bool],
        *,
        camera_context: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Complete one judgment, retrying only unusable response structure."""

        resolved_camera_context = (
            CameraRefinementContext.model_validate(camera_context)
            if camera_context is not None
            else None
        )
        request = build_judgment_request(
            rubric,
            evidence,
            camera_context=resolved_camera_context,
        )
        retry_suffix = """

IMPORTANT CORRECTION FOR THIS RETRY:
Your previous response could not be read as one complete judgment object.
Return one standalone JSON object with an `atom_judgments` JSON array and an
`overall_note`. Rebuild the complete object and return JSON only.
"""
        current_request = request
        last_error: Optional[Exception] = None
        for attempt in range(self.settings.response_validation_attempts):
            try:
                completion = client.text_completion(
                    current_request.user_prompt,
                    system_prompt=current_request.system_prompt,
                    response_format=current_request.response_format,
                    extra_body=self._common_completion_body(current_request),
                    should_cancel=should_cancel,
                )
                judgment = validate_judgment_response(
                    rubric,
                    evidence,
                    completion.json(),
                    camera_context=resolved_camera_context,
                )
                break
            except (NIMResponseError, UnusableJudgmentResponse) as exc:
                last_error = exc
                if attempt + 1 >= self.settings.response_validation_attempts:
                    raise
                logger.warning(
                    "Judge response had unusable structure; retrying judge "
                    "call (%s/%s).",
                    attempt + 2,
                    self.settings.response_validation_attempts,
                )
                current_request = replace(
                    request,
                    user_prompt=request.user_prompt + retry_suffix,
                )
        else:  # pragma: no cover - settings validation requires at least one attempt.
            assert last_error is not None
            raise last_error

        return {
            "state": RefinementCandidateState.SUCCEEDED.value,
            "atom_results": [
                item.model_dump(mode="json") for item in judgment.atom_results
            ],
            "overall_note": judgment.overall_note,
            "normalization_codes": list(judgment.normalization_codes),
        }

    def _rank_and_publish(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
        steps: List[RefinementProgressStep],
        candidates: List[dict[str, Any]],
        rubric: Optional[RefinementRubric],
        judgment_checkpoints: Mapping[str, dict[str, Any]],
    ) -> None:
        self._start_step(record, lease_token, steps, "rank_candidates")
        self._check_runtime(record, lease_token, started)
        self._check_cancel(record, lease_token)

        assessments: List[CandidateAssessment] = []
        judgments: Dict[str, ValidatedJudgment] = {}
        issues: Dict[str, RefinementError] = {}
        normalization_warnings: Dict[str, RefinementError] = {}
        if candidates:
            assert rubric is not None
            for candidate in candidates:
                document_id = candidate["document_id"]
                detail_path = (
                    f"/v1/collections/{record.collection_id}/refinements/"
                    f"{record.id}/documents/{quote(document_id, safe='')}"
                )
                try:
                    judgment, issue = self._judgment_checkpoint(
                        rubric,
                        judgment_checkpoints[document_id],
                    )
                except Exception as exc:
                    judgment = None
                    issue = self._candidate_error(
                        exc,
                        step="judge_candidates",
                        role=RefinementModelRole.RUBRIC_JUDGE,
                        document_id=document_id,
                    )
                if issue is not None:
                    issues[document_id] = issue
                    assessments.append(
                        CandidateAssessment(
                            document_id=document_id,
                            coarse_rank=candidate["coarse_rank"],
                            coarse_score=candidate.get("coarse_score"),
                            issue=issue,
                            detail_path=detail_path,
                        )
                    )
                else:
                    assert judgment is not None
                    judgments[document_id] = judgment
                    if judgment.normalization_codes:
                        normalization_warnings[document_id] = RefinementError(
                            code="REFINEMENT_JUDGMENT_NORMALIZED",
                            message=(
                                "The rubric judge returned a partial or invalid "
                                "judgment; corrections or conservative defaults "
                                "were applied."
                            ),
                            retryable=False,
                            step="judge_candidates",
                            model_role=RefinementModelRole.RUBRIC_JUDGE,
                            document_id=document_id,
                        )
                    assessments.append(
                        CandidateAssessment(
                            document_id=document_id,
                            coarse_rank=candidate["coarse_rank"],
                            coarse_score=candidate.get("coarse_score"),
                            atom_results=judgment.atom_results,
                            detail_path=detail_path,
                        )
                    )
            ranking = order_candidates(rubric, assessments)
        else:
            ranking = []

        warnings = []
        for candidate in candidates:
            document_id = candidate["document_id"]
            if document_id in issues:
                warnings.append(issues[document_id])
            elif document_id in normalization_warnings:
                warnings.append(normalization_warnings[document_id])
        result_status = (
            RefinementJobStatus.SUCCEEDED_WITH_WARNINGS
            if warnings
            else RefinementJobStatus.SUCCEEDED
        )
        result = RefinementResultSummary(
            id=record.id,
            collection_id=record.collection_id,
            method=record.method,
            algorithm_revision=record.algorithm_revision,
            models=record.models,
            status=result_status,
            intent=record.intent,
            input_count=record.input_count,
            context_id=record.context_id,
            score_definition=refinement_score_definition(),
            rubric=rubric,
            ranking=ranking,
            completed_at=datetime.now(timezone.utc),
            warnings=warnings,
        )
        ranking_by_document = {item.document_id: item for item in ranking}
        details: Dict[str, DocumentRefinementDetail] = {}
        for candidate in candidates:
            assert rubric is not None
            document_id = candidate["document_id"]
            ranking_item = ranking_by_document[document_id]
            if ranking_item.state == RefinementCandidateState.FAILED:
                details[document_id] = DocumentRefinementDetail(
                    refinement_id=record.id,
                    rubric_id=rubric.id,
                    document_id=document_id,
                    state=RefinementCandidateState.FAILED,
                    coarse_rank=candidate["coarse_rank"],
                    coarse_score=candidate.get("coarse_score"),
                    output_rank=ranking_item.output_rank,
                    issue=issues[document_id],
                )
                continue

            judgment = judgments[document_id]
            score = score_atom_results(rubric, judgment.atom_results)
            details[document_id] = DocumentRefinementDetail(
                refinement_id=record.id,
                rubric_id=rubric.id,
                document_id=document_id,
                state=RefinementCandidateState.SUCCEEDED,
                coarse_rank=candidate["coarse_rank"],
                coarse_score=candidate.get("coarse_score"),
                output_rank=ranking_item.output_rank,
                refined_rank=ranking_item.refined_rank,
                refinement_score=score.score,
                counts=score.counts,
                atom_results=list(judgment.atom_results),
                overall_note=judgment.overall_note,
            )

        self.store.save_checkpoint(
            record.id,
            lease_token,
            "rank_candidates",
            result.model_dump(mode="json"),
        )
        self._complete_step(
            record,
            lease_token,
            steps,
            "rank_candidates",
            completed=1,
        )
        self._check_cancel(record, lease_token)
        self.store.finish_success(
            record.id,
            lease_token,
            result=result,
            details=details,
            warnings=warnings,
        )

    @staticmethod
    def _failure_checkpoint(issue: RefinementError) -> dict[str, Any]:
        return {
            "state": RefinementCandidateState.FAILED.value,
            "issue": issue.model_dump(mode="json"),
        }

    @staticmethod
    def _evidence_checkpoint(
        rubric: RefinementRubric,
        checkpoint: Mapping[str, Any],
    ) -> Tuple[Optional[ValidatedEvidence], Optional[RefinementError]]:
        state = RefinementCandidateState(checkpoint.get("state"))
        if state == RefinementCandidateState.FAILED:
            return None, RefinementError.model_validate(checkpoint.get("issue"))
        if state != RefinementCandidateState.SUCCEEDED:
            raise ValueError("Caption checkpoint is not terminal.")
        evidence = validate_evidence_response(
            rubric,
            {"observations": checkpoint.get("observations")},
        )
        return evidence, None

    @staticmethod
    def _judgment_checkpoint(
        rubric: RefinementRubric,
        checkpoint: Mapping[str, Any],
    ) -> Tuple[Optional[ValidatedJudgment], Optional[RefinementError]]:
        state = RefinementCandidateState(checkpoint.get("state"))
        if state == RefinementCandidateState.FAILED:
            return None, RefinementError.model_validate(checkpoint.get("issue"))
        if state != RefinementCandidateState.SUCCEEDED:
            raise ValueError("Judgment checkpoint is not terminal.")
        atom_results = tuple(
            RefinementAtomResult.model_validate(item)
            for item in checkpoint.get("atom_results", [])
        )
        score_atom_results(rubric, atom_results)
        overall_note = checkpoint.get("overall_note")
        if not isinstance(overall_note, str) or not overall_note.strip():
            raise ValueError("Judgment checkpoint has no overall note.")
        raw_normalization_codes = checkpoint.get("normalization_codes", [])
        if (
            not isinstance(raw_normalization_codes, list)
            or len(raw_normalization_codes) > 16
            or any(
                not isinstance(code, str) or not code or len(code) > 64
                for code in raw_normalization_codes
            )
        ):
            raise ValueError("Judgment checkpoint has invalid normalization codes.")
        normalization_codes = tuple(raw_normalization_codes)
        if normalization_codes != tuple(sorted(normalization_codes)) or len(
            normalization_codes
        ) != len(set(normalization_codes)):
            raise ValueError("Judgment checkpoint normalization codes are not stable.")
        return (
            ValidatedJudgment(
                atom_results=atom_results,
                overall_note=overall_note.strip(),
                normalization_codes=normalization_codes,
            ),
            None,
        )

    @staticmethod
    def _candidate_error(
        exc: Exception,
        *,
        step: str,
        role: RefinementModelRole,
        document_id: str,
    ) -> RefinementError:
        safe_document_id = document_id[:1024]
        if isinstance(exc, MediaAccessError):
            return RefinementError(
                code=exc.code,
                message=exc.message,
                retryable=exc.retryable,
                step=step,
                model_role=role,
                document_id=safe_document_id,
            )
        if isinstance(exc, NIMResponseError) or isinstance(exc, ValueError):
            message = (
                "The evidence model returned an invalid structured response."
                if role == RefinementModelRole.EVIDENCE_CAPTIONER
                else "The rubric judge returned an invalid structured response."
            )
            return RefinementError(
                code="REFINEMENT_MODEL_RESPONSE_INVALID",
                message=message,
                retryable=False,
                step=step,
                model_role=role,
                document_id=safe_document_id,
            )
        if isinstance(exc, NIMClientError):
            message = (
                "The evidence-captioning request failed for this candidate."
                if role == RefinementModelRole.EVIDENCE_CAPTIONER
                else "The rubric-judgment request failed for this candidate."
            )
            return RefinementError(
                code="REFINEMENT_MODEL_PROVIDER_FAILED",
                message=message,
                retryable=exc.retryable,
                step=step,
                model_role=role,
                document_id=safe_document_id,
            )
        return RefinementError(
            code="REFINEMENT_CANDIDATE_FAILED",
            message="This candidate could not be refined.",
            retryable=True,
            step=step,
            model_role=role,
            document_id=safe_document_id,
        )

    def _text_completion(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
        client: HostedNIMClient,
        request: StructuredModelRequest,
    ) -> Any:
        extra_body = self._common_completion_body(request)
        return self._call_with_heartbeat(
            record,
            lease_token,
            started,
            lambda should_cancel: client.text_completion(
                request.user_prompt,
                system_prompt=request.system_prompt,
                response_format=request.response_format,
                extra_body=extra_body,
                should_cancel=should_cancel,
            ),
        )

    def _video_completion_without_heartbeat(
        self,
        record: RefinementJobRecord,
        client: HostedNIMClient,
        request: StructuredModelRequest,
        media_reference: str,
        video_fps: float,
        should_cancel: Callable[[], bool],
    ) -> Any:
        evidence_model = self._resolved_model_id(
            record,
            RefinementModelRole.EVIDENCE_CAPTIONER,
        )
        extra_body = self._common_completion_body(
            request,
            include_thinking_control=not evidence_model.startswith("nvidia/cosmos3-"),
        )
        extra_body["media_io_kwargs"] = {"video": {"fps": video_fps}}
        return client.video_url_completion(
            request.user_prompt,
            media_reference,
            system_prompt=request.system_prompt,
            response_format=request.response_format,
            extra_body=extra_body,
            should_cancel=should_cancel,
        )

    def _video_fps_for_duration(
        self,
        duration_seconds: Optional[float],
    ) -> float:
        """Keep the probed video sample count between the configured bounds."""

        configured_fps = self.settings.video_fps
        if (
            not isinstance(duration_seconds, (int, float))
            or isinstance(duration_seconds, bool)
            or not math.isfinite(float(duration_seconds))
            or duration_seconds <= 0
        ):
            return configured_fps
        minimum_fps = float(
            math.ceil(_MIN_VIDEO_SAMPLE_FRAMES / float(duration_seconds))
        )
        maximum_fps = _MAX_VIDEO_SAMPLE_FRAMES / float(duration_seconds)
        return min(max(configured_fps, minimum_fps), maximum_fps)

    def _resolve_media_for_vlm(
        self,
        media: Any,
    ) -> ResolvedRefinementMedia:
        if self.settings.media_transport == "base64":
            return resolve_refinement_media_data(
                media,
                maximum_bytes=self.settings.media_max_bytes,
                probe_duration=True,
            )
        return ResolvedRefinementMedia(
            reference=resolve_refinement_media_url(
                media,
                expires_in=self.settings.media_url_ttl_seconds,
            )
        )

    def _common_completion_body(
        self,
        request: StructuredModelRequest,
        *,
        include_thinking_control: bool = True,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "max_tokens": min(
                request.max_output_tokens,
                self.settings.request_max_tokens,
            ),
            "temperature": self.settings.request_temperature,
            "top_p": self.settings.request_top_p,
        }
        if include_thinking_control:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def _call_with_heartbeat(
        self,
        record: RefinementJobRecord,
        lease_token: str,
        started: float,
        call: Callable[[Callable[[], bool]], _CallResult],
    ) -> _CallResult:
        self._check_runtime(record, lease_token, started)
        self._check_cancel(record, lease_token)
        heartbeat = _LeaseHeartbeat(
            store=self.store,
            record=record,
            lease_token=lease_token,
            settings=self.settings,
            worker_stop_event=self.stop_event,
            job_started=started,
        )
        heartbeat.start()
        completion: Optional[_CallResult] = None
        call_error: Optional[BaseException] = None
        try:
            completion = call(heartbeat.should_cancel_request)
        except BaseException as exc:
            call_error = exc
        finally:
            heartbeat.stop()

        if heartbeat.failure is not None:
            raise heartbeat.failure
        latest: Optional[RefinementJobRecord] = None
        if not self.stop_event.is_set():
            # Fast calls may complete before the background interval elapses.
            # Renew once here so a long sequence of individually short calls
            # cannot collectively age out the lease.
            latest = self.store.heartbeat(
                record.id,
                lease_token,
                lease_seconds=self.settings.lease_seconds,
            )
        if latest is not None and latest.cancellation_requested:
            self._check_cancel(record, lease_token)
        if heartbeat.cancel_requested:
            self._check_cancel(record, lease_token)
        if heartbeat.runtime_exceeded:
            self._check_runtime(record, lease_token, started)
        if self.stop_event.is_set():
            # Do not publish a terminal state during worker shutdown. The
            # durable checkpointed job is reclaimable after this lease expires.
            raise _RefinementStopped("Worker is shutting down.")
        self._check_runtime(record, lease_token, started)
        self._check_cancel(record, lease_token)

        if call_error is not None:
            if isinstance(call_error, NIMRequestCancelled):
                raise _RefinementStopped(
                    "Hosted request stopped cooperatively."
                ) from None
            raise call_error
        assert completion is not None
        return completion


def main() -> None:
    """Run the configured standalone refinement worker."""

    mode = get_refinement_runner_mode()
    settings = RefinementWorkerSettings.from_env()
    store = RefinementJobStore()
    if mode == SIMULATED_RUNNER_MODE:
        worker: SimulatedRefinementWorker = SimulatedRefinementWorker(
            store,
            settings,
        )
    elif mode in HOSTED_RUNNER_MODES:
        worker = HostedNIMRefinementWorker(
            store,
            settings,
        )
    else:
        raise RuntimeError(
            "REFINEMENT_RUNNER_MODE must be 'simulated', 'openai_compatible', "
            "'hosted_openai', or legacy 'hosted_nim'."
        )

    def _stop(_signum, _frame) -> None:
        worker.stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    worker.run_forever()


if __name__ == "__main__":
    main()
