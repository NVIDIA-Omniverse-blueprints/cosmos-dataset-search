# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime configuration shared by refinement submission and workers.

The public refinement contract accepts only server-registered model selectors.
This module is the deployment-side registry: it resolves those selectors to
the concrete models frozen into each durable job, without persisting provider
URLs or credentials.
"""

import os
from typing import Dict, Optional

from ..refinement.query_conditioned_rubric import (
    ALGORITHM_REVISION as QUERY_CONDITIONED_RUBRIC_REVISION,
)
from .refinement_contract import (
    EventRerankRefinementOptions,
    QueryConditionedRubricRefinementOptions,
    RefinementMethod,
    RefinementModelRole,
    RefinementProgressStep,
    RefinementStepStatus,
    ResolvedRefinementModel,
)
from .multicamera import MULTICAMERA_REFINEMENT_REVISION

SIMULATED_RUNNER_MODE = "simulated"
HOSTED_OPENAI_RUNNER_MODE = "hosted_openai"
# Legacy configuration/import aliases retained for existing deployments.
HOSTED_NIM_RUNNER_MODE = "hosted_nim"
OPENAI_COMPATIBLE_RUNNER_MODE = "openai_compatible"
HOSTED_RUNNER_MODES = {HOSTED_OPENAI_RUNNER_MODE, OPENAI_COMPATIBLE_RUNNER_MODE}
DISABLED_RUNNER_MODE = "disabled"
SIMULATED_ALGORITHM_REVISION = "query-conditioned-rubric/skeleton-v1"
HOSTED_OPENAI_ALGORITHM_REVISION = QUERY_CONDITIONED_RUBRIC_REVISION
HOSTED_NIM_ALGORITHM_REVISION = HOSTED_OPENAI_ALGORITHM_REVISION
SIMULATED_MODEL_REVISION = "development-simulation-v1"
HOSTED_NIM_MODEL_REVISION = "nvidia-api-catalog"
EVENT_ALGORITHM_REVISION = "event-rerank/v1"

# OSS checkpoints served through the OpenAI-compatible vLLM API.
DEFAULT_HOSTED_PLANNER_MODEL = "qwen/qwen3.5-35b-a3b"
DEFAULT_HOSTED_PLANNER_REVISION = "59d61f3ce65a6d9863b86d2e96597125219dc754"
DEFAULT_HOSTED_JUDGE_MODEL = DEFAULT_HOSTED_PLANNER_MODEL
DEFAULT_HOSTED_JUDGE_REVISION = DEFAULT_HOSTED_PLANNER_REVISION
DEFAULT_HOSTED_VLM_MODEL = "nvidia/cosmos3-nano-reasoner"
DEFAULT_HOSTED_VLM_REVISION = "e59a53c25979a090fa8706c9acc0c254a6e89b92"

_DEFAULT_SIMULATED_MODELS = {
    RefinementModelRole.RUBRIC_PLANNER.value: "dev/noop-rubric-planner",
    RefinementModelRole.EVIDENCE_CAPTIONER.value: "dev/noop-evidence-captioner",
    RefinementModelRole.RUBRIC_JUDGE.value: "dev/noop-rubric-judge",
}


def refinement_model_roles(method: RefinementMethod) -> tuple[RefinementModelRole, ...]:
    if method == RefinementMethod.EVENT_RERANK:
        return (RefinementModelRole.EVENT_JUDGE,)
    return (
        RefinementModelRole.RUBRIC_PLANNER,
        RefinementModelRole.EVIDENCE_CAPTIONER,
        RefinementModelRole.RUBRIC_JUDGE,
    )


class RefinementRuntimeUnavailable(RuntimeError):
    """Safe configuration error that can be returned with fast search results."""

    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


def get_refinement_runner_mode() -> str:
    """Return the explicitly configured runner mode."""

    mode = os.getenv("REFINEMENT_RUNNER_MODE", DISABLED_RUNNER_MODE).strip().lower()
    return HOSTED_OPENAI_RUNNER_MODE if mode == HOSTED_NIM_RUNNER_MODE else mode


def require_supported_runner_mode(
    method: RefinementMethod = RefinementMethod.QUERY_CONDITIONED_RUBRIC,
) -> str:
    """Reject job submission unless an implemented runner is configured."""

    mode = get_refinement_runner_mode()
    if mode == SIMULATED_RUNNER_MODE and method == RefinementMethod.EVENT_RERANK:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_RUNNER_UNAVAILABLE",
            "Event reranking requires REFINEMENT_RUNNER_MODE=hosted_openai.",
        )
    if mode in {SIMULATED_RUNNER_MODE, *HOSTED_RUNNER_MODES}:
        return mode
    if mode == DISABLED_RUNNER_MODE:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_DISABLED",
            "Asynchronous refinement is not enabled on this deployment.",
        )
    raise RefinementRuntimeUnavailable(
        "REFINEMENT_RUNNER_UNAVAILABLE",
        f"The configured refinement runner mode '{mode}' is not available.",
    )


def _requested_selector(
    options: QueryConditionedRubricRefinementOptions | EventRerankRefinementOptions,
    role: RefinementModelRole,
) -> Optional[str]:
    selector = getattr(options.models, role.value)
    return selector.selector if selector is not None else None


def resolve_refinement_models(
    options: QueryConditionedRubricRefinementOptions | EventRerankRefinementOptions,
) -> Dict[str, ResolvedRefinementModel]:
    """Resolve the configured registry without accepting arbitrary model names."""

    mode = require_supported_runner_mode(options.method)
    if mode in HOSTED_RUNNER_MODES:
        return _resolve_hosted_models(options)

    resolved: Dict[str, ResolvedRefinementModel] = {}
    for role in refinement_model_roles(options.method):
        requested = _requested_selector(options, role)
        model_id = _DEFAULT_SIMULATED_MODELS[role.value]
        allowed_aliases = {"dev/noop", model_id}
        if requested is not None and requested not in allowed_aliases:
            raise RefinementRuntimeUnavailable(
                "REFINEMENT_MODEL_NOT_REGISTERED",
                (
                    f"Model selector '{requested}' is not registered for "
                    f"refinement role '{role.value}'."
                ),
            )
        resolved[role.value] = ResolvedRefinementModel(
            requested_selector=requested,
            model_id=model_id,
            revision=SIMULATED_MODEL_REVISION,
        )
    return resolved


def _csv_models(name: str) -> set[str]:
    return {value.strip() for value in os.getenv(name, "").split(",") if value.strip()}


def _first_nonempty_env(*names: str) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def event_judge_route() -> str:
    """Freeze an endpoint role without persisting provider URLs or credentials."""
    return (
        "event" if _first_nonempty_env("REFINEMENT_EVENT_JUDGE_BASE_URL") else "shared"
    )


def _registered_models_for_role(role: RefinementModelRole) -> set[str]:
    if role == RefinementModelRole.EVENT_JUDGE:
        registered = _csv_models("REFINEMENT_REGISTERED_EVENT_JUDGE_MODELS")
        if _first_nonempty_env(
            "REFINEMENT_EVENT_JUDGE_BASE_URL", "REFINEMENT_EVENT_JUDGE_MODEL"
        ):
            # Models registered at the rubric endpoint need not exist here.
            return registered
        return registered | _registered_models_for_role(
            RefinementModelRole.RUBRIC_JUDGE
        )
    if role == RefinementModelRole.EVIDENCE_CAPTIONER:
        return _csv_models("REFINEMENT_REGISTERED_VLM_MODELS")
    role_name = (
        "REFINEMENT_REGISTERED_PLANNER_MODELS"
        if role == RefinementModelRole.RUBRIC_PLANNER
        else "REFINEMENT_REGISTERED_JUDGE_MODELS"
    )
    return _csv_models(role_name) | _csv_models("REFINEMENT_REGISTERED_LLM_MODELS")


def _hosted_model_for_role(
    role: RefinementModelRole,
) -> tuple[str, Optional[str], set[str]]:
    if (
        get_refinement_runner_mode() == OPENAI_COMPATIBLE_RUNNER_MODE
        and role != RefinementModelRole.EVENT_JUDGE
    ):
        prefix = {
            RefinementModelRole.EVIDENCE_CAPTIONER: "REFINEMENT_VLM",
            RefinementModelRole.RUBRIC_PLANNER: "REFINEMENT_PLANNER",
            RefinementModelRole.RUBRIC_JUDGE: "REFINEMENT_JUDGE",
        }[role]
        model_id = _first_nonempty_env(prefix + "_MODEL")
        if not model_id:
            raise RefinementRuntimeUnavailable(
                "REFINEMENT_CONFIGURATION_INVALID",
                f"{prefix}_MODEL must explicitly name the deployed model.",
            )
        revision = _first_nonempty_env(prefix + "_REVISION")
        aliases = {"default", "hosted/default", model_id}
        aliases.update(_registered_models_for_role(role))
        return model_id, revision, aliases
    if role == RefinementModelRole.EVENT_JUDGE:
        shared_model, shared_revision, _ = _hosted_model_for_role(
            RefinementModelRole.RUBRIC_JUDGE
        )
        model_id = _first_nonempty_env("REFINEMENT_EVENT_JUDGE_MODEL") or shared_model
        revision = _first_nonempty_env("REFINEMENT_EVENT_JUDGE_REVISION")
        if (
            revision is None
            and model_id == shared_model
            and not _first_nonempty_env("REFINEMENT_EVENT_JUDGE_BASE_URL")
        ):
            revision = shared_revision
        registered = _registered_models_for_role(role)
        aliases = {"default", "hosted/default", "hosted/event_judge"}
    elif role == RefinementModelRole.EVIDENCE_CAPTIONER:
        model_id = (
            _first_nonempty_env("REFINEMENT_VLM_MODEL") or DEFAULT_HOSTED_VLM_MODEL
        )
        revision = _first_nonempty_env("REFINEMENT_VLM_REVISION") or (
            DEFAULT_HOSTED_VLM_REVISION
            if model_id == DEFAULT_HOSTED_VLM_MODEL
            else None
        )
        registered = _registered_models_for_role(role)
        aliases = {"default", "hosted/default", "hosted/evidence-captioner"}
    elif role == RefinementModelRole.RUBRIC_PLANNER:
        model_id = (
            _first_nonempty_env(
                "REFINEMENT_PLANNER_MODEL",
                "REFINEMENT_LLM_MODEL",
            )
            or DEFAULT_HOSTED_PLANNER_MODEL
        )
        configured_revision = _first_nonempty_env(
            "REFINEMENT_PLANNER_REVISION",
            "REFINEMENT_LLM_REVISION",
        )
        revision = configured_revision or (
            DEFAULT_HOSTED_PLANNER_REVISION
            if model_id == DEFAULT_HOSTED_PLANNER_MODEL
            else None
        )
        registered = _registered_models_for_role(role)
        aliases = {"default", "hosted/default", "hosted/rubric_planner"}
    else:
        model_id = (
            _first_nonempty_env(
                "REFINEMENT_JUDGE_MODEL",
                "REFINEMENT_LLM_MODEL",
            )
            or DEFAULT_HOSTED_JUDGE_MODEL
        )
        configured_revision = _first_nonempty_env(
            "REFINEMENT_JUDGE_REVISION",
            "REFINEMENT_LLM_REVISION",
        )
        revision = configured_revision or (
            DEFAULT_HOSTED_JUDGE_REVISION
            if model_id == DEFAULT_HOSTED_JUDGE_MODEL
            else HOSTED_NIM_MODEL_REVISION
        )
        registered = _registered_models_for_role(role)
        aliases = {"default", "hosted/default", "hosted/rubric_judge"}

    if not model_id:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            f"No hosted model is configured for refinement role '{role.value}'.",
        )
    registered.add(model_id)
    aliases.update(registered)
    return model_id, revision, aliases


def _resolve_hosted_models(
    options: QueryConditionedRubricRefinementOptions | EventRerankRefinementOptions,
) -> Dict[str, ResolvedRefinementModel]:
    resolved: Dict[str, ResolvedRefinementModel] = {}
    for role in refinement_model_roles(options.method):
        default_model, revision, allowed_selectors = _hosted_model_for_role(role)
        requested = _requested_selector(options, role)
        if requested is not None and requested not in allowed_selectors:
            raise RefinementRuntimeUnavailable(
                "REFINEMENT_MODEL_NOT_REGISTERED",
                (
                    f"Model selector '{requested}' is not registered for "
                    f"refinement role '{role.value}'."
                ),
            )
        model_id = (
            requested
            if requested in _registered_models_for_role(role)
            else default_model
        )
        resolved_revision = revision if model_id == default_model else None
        resolved[role.value] = ResolvedRefinementModel(
            requested_selector=requested,
            model_id=model_id,
            revision=resolved_revision,
        )
    return resolved


def refinement_algorithm_revision(
    method: RefinementMethod = RefinementMethod.QUERY_CONDITIONED_RUBRIC,
    *,
    camera_aware: bool = False,
) -> str:
    """Return the immutable algorithm revision for newly accepted jobs."""

    mode = require_supported_runner_mode(method)
    if method == RefinementMethod.EVENT_RERANK:
        return EVENT_ALGORITHM_REVISION
    if mode in HOSTED_RUNNER_MODES:
        if camera_aware:
            return MULTICAMERA_REFINEMENT_REVISION
        return HOSTED_OPENAI_ALGORITHM_REVISION
    return SIMULATED_ALGORITHM_REVISION


def refinement_max_candidates() -> int:
    """Return the server-side cap for frozen contexts and refinement fan-out."""

    raw_value = os.getenv("REFINEMENT_MAX_CANDIDATES", "100")
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            "REFINEMENT_MAX_CANDIDATES must be an integer.",
        ) from exc
    if value < 1:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            "REFINEMENT_MAX_CANDIDATES must be at least 1.",
        )
    return value


def validate_refinement_candidate_count(input_count: int) -> None:
    """Reject unsafe remote fan-out while preserving the completed fast result."""

    maximum = refinement_max_candidates()
    if input_count <= maximum:
        return
    raise RefinementRuntimeUnavailable(
        "REFINEMENT_TOO_MANY_CANDIDATES",
        (
            f"Refinement supports at most {maximum} fast-search candidates on "
            "this deployment. Reduce top_k or run fast search only."
        ),
    )


def initial_refinement_steps(
    input_count: int,
    method: RefinementMethod = RefinementMethod.QUERY_CONDITIONED_RUBRIC,
) -> list[RefinementProgressStep]:
    """Return stable progress steps understood by both the worker and UI."""

    if method == RefinementMethod.EVENT_RERANK:
        return [
            RefinementProgressStep(
                code=code,
                label=label,
                status=RefinementStepStatus.PENDING,
                total=total,
                unit=unit,
            )
            for code, label, total, unit in (
                ("prepare_events", "Selecting stored events", input_count, "source"),
                ("score_events", "Judging event text", 0, "batch"),
                ("rank_candidates", "Building the refined ranking", 1, "ranking"),
            )
        ]
    return [
        RefinementProgressStep(
            code="plan_rubric",
            label="Breaking down the query",
            status=RefinementStepStatus.PENDING,
            total=1,
            unit="query",
        ),
        RefinementProgressStep(
            code="caption_candidates",
            label="Reviewing candidate videos",
            status=RefinementStepStatus.PENDING,
            total=input_count,
            unit="video",
        ),
        RefinementProgressStep(
            code="judge_candidates",
            label="Judging rubric conditions",
            status=RefinementStepStatus.PENDING,
            total=input_count,
            unit="video",
        ),
        RefinementProgressStep(
            code="rank_candidates",
            label="Building the refined ranking",
            status=RefinementStepStatus.PENDING,
            total=1,
            unit="ranking",
        ),
    ]


def _refinement_duration_seconds(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            f"{name} must be an integer.",
        ) from exc
    if value < 60:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            f"{name} must be at least 60 seconds.",
        )
    return value


def refinement_context_ttl_seconds() -> int:
    """Return how long a reusable fast-result context accepts new jobs."""

    return _refinement_duration_seconds("REFINEMENT_CONTEXT_TTL_SECONDS", 21_600)


def refinement_job_retention_seconds() -> int:
    """Return result retention measured from terminal job completion."""

    return _refinement_duration_seconds("REFINEMENT_JOB_RETENTION_SECONDS", 86_400)


def refinement_queue_ttl_seconds() -> int:
    """Return how long accepted work may wait for a worker claim."""

    return _refinement_duration_seconds("REFINEMENT_QUEUE_TTL_SECONDS", 3_600)


def refinement_max_queued_jobs() -> int:
    """Return the global cap enforced atomically before queue admission."""

    return _refinement_positive_count("REFINEMENT_MAX_QUEUED_JOBS", 1_000)


def refinement_max_queued_jobs_per_collection() -> int:
    """Return the queued-job cap for any one collection."""

    return _refinement_positive_count(
        "REFINEMENT_MAX_QUEUED_JOBS_PER_COLLECTION",
        100,
    )


def _refinement_positive_count(name: str, default: int) -> int:
    """Parse one positive integer deployment limit with a stable error."""

    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            f"{name} must be an integer.",
        ) from exc
    if value < 1:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            f"{name} must be at least 1.",
        )
    return value


def refinement_poll_after_ms() -> int:
    """Return the client polling hint."""

    raw_value = os.getenv("REFINEMENT_POLL_AFTER_MS", "2000")
    try:
        return min(60_000, max(250, int(raw_value)))
    except ValueError as exc:
        raise RefinementRuntimeUnavailable(
            "REFINEMENT_CONFIGURATION_INVALID",
            "REFINEMENT_POLL_AFTER_MS must be an integer.",
        ) from exc
