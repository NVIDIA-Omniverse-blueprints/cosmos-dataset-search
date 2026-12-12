# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public contracts for optional asynchronous search refinement.

These models define the API boundary only. Durable job persistence, model
resolution, orchestration, and the refinement implementations live outside
this module.
"""

from datetime import datetime
from enum import Enum
from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, root_validator, validator

REFINEMENT_INTENT_MAX_LENGTH = 4096


class StrictContractModel(BaseModel):
    """Base model for additive contracts where unknown keys are unsafe."""

    class Config:
        extra = "forbid"
        allow_inf_nan = False


class RefinementMethod(str, Enum):
    """Stable identifiers for refinement algorithm families."""

    QUERY_CONDITIONED_RUBRIC = "query_conditioned_rubric"
    EVENT_RERANK = "event_rerank"


class RefinementModelRole(str, Enum):
    """Semantic model roles used by query-conditioned rubric refinement."""

    RUBRIC_PLANNER = "rubric_planner"
    EVIDENCE_CAPTIONER = "evidence_captioner"
    RUBRIC_JUDGE = "rubric_judge"
    EVENT_JUDGE = "event_judge"


class RefinementJobStatus(str, Enum):
    """Lifecycle state of an accepted refinement."""

    QUEUED = "queued"
    RUNNING = "running"
    CANCEL_REQUESTED = "cancel_requested"
    SUCCEEDED = "succeeded"
    SUCCEEDED_WITH_WARNINGS = "succeeded_with_warnings"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RefinementStepStatus(str, Enum):
    """Lifecycle state of one method-defined progress step."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class RefinementCandidateState(str, Enum):
    """Processing state of one frozen fast-search candidate."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class RubricVerdict(str, Enum):
    """Evidence-based verdict for one rubric atom."""

    MET = "met"
    NOT_MET = "not_met"
    UNKNOWN = "unknown"


class EvidenceCoverage(str, Enum):
    """How completely the video supports inspection of one rubric atom."""

    FULL = "full"
    PARTIAL = "partial"
    NONE = "none"


_QUERY_CONDITIONED_MODEL_ROLES = {
    RefinementModelRole.RUBRIC_PLANNER.value,
    RefinementModelRole.EVIDENCE_CAPTIONER.value,
    RefinementModelRole.RUBRIC_JUDGE.value,
}


def _validate_resolved_models(
    method: Optional[RefinementMethod],
    models: Optional[Dict[str, "ResolvedRefinementModel"]],
) -> None:
    """Validate the frozen role map for a method without coupling its envelope."""

    if models is None:
        return

    if method == RefinementMethod.EVENT_RERANK:
        if set(models) != {RefinementModelRole.EVENT_JUDGE.value}:
            raise ValueError("Resolved event models must contain exactly event_judge.")
        return

    actual_roles = set(models)
    if actual_roles != _QUERY_CONDITIONED_MODEL_ROLES:
        missing = sorted(_QUERY_CONDITIONED_MODEL_ROLES - actual_roles)
        extra = sorted(actual_roles - _QUERY_CONDITIONED_MODEL_ROLES)
        problems = []
        if missing:
            problems.append(f"missing roles: {', '.join(missing)}")
        if extra:
            problems.append(f"unknown roles: {', '.join(extra)}")
        raise ValueError(
            "Resolved query-conditioned rubric models must contain exactly "
            "rubric_planner, evidence_captioner, and rubric_judge"
            + (f" ({'; '.join(problems)})." if problems else ".")
        )


def _validate_relative_api_path(value: Optional[str]) -> Optional[str]:
    """Keep provider URLs and arbitrary external links out of persisted contracts."""

    if value is None:
        return None
    if not value.startswith("/") or value.startswith("//") or "://" in value:
        raise ValueError(
            "Resource links must be relative API paths beginning with '/'."
        )
    return value


class RefinementModelSelector(StrictContractModel):
    """A server-registered model identifier for one semantic role.

    Model service URLs and credentials are deliberately not part of the public
    request. The service resolves this identifier through its model registry.
    """

    selector: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Registered model ID or alias. URLs are not accepted.",
    )

    @validator("selector")
    def validate_selector(cls, value: str) -> str:
        selector = value.strip()
        if not selector:
            raise ValueError("selector cannot be empty.")
        if "://" in selector:
            raise ValueError(
                "selector must be a registered ID or alias, not a service URL."
            )
        return selector


class QueryConditionedRubricModelSelection(StrictContractModel):
    """Optional model choices for each query-conditioned rubric role.

    Omitted roles use server defaults. During resolution, an omitted
    ``rubric_judge`` may inherit the selected ``rubric_planner`` when the
    registered model supports both roles.
    """

    rubric_planner: Optional[RefinementModelSelector] = Field(
        default=None,
        description="Text model used to decompose the query and build the rubric.",
    )
    evidence_captioner: Optional[RefinementModelSelector] = Field(
        default=None,
        description=(
            "Video-capable model used to generate query-conditioned structured "
            "evidence for each candidate."
        ),
    )
    rubric_judge: Optional[RefinementModelSelector] = Field(
        default=None,
        description="Text model used to judge each evidence record against the rubric.",
    )


class QueryConditionedRubricRefinementOptions(StrictContractModel):
    """Request options for the initial query-conditioned rubric method."""

    method: RefinementMethod = Field(
        default=RefinementMethod.QUERY_CONDITIONED_RUBRIC,
        description="Refinement algorithm family.",
    )
    models: QueryConditionedRubricModelSelection = Field(
        default_factory=QueryConditionedRubricModelSelection,
        description="Optional server-registered model selections by semantic role.",
    )

    @validator("method")
    def require_query_conditioned_rubric(
        cls, value: RefinementMethod
    ) -> RefinementMethod:
        if value != RefinementMethod.QUERY_CONDITIONED_RUBRIC:
            raise ValueError("Unsupported refinement method.")
        return value


class RefinementContext(StrictContractModel):
    """Reusable reference to an immutable fast-search candidate set."""

    id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Opaque ID supplied when starting a refinement.",
    )
    input_count: int = Field(
        ...,
        ge=0,
        description="Number of ordered fast-search candidates frozen in the context.",
    )
    expires_at: datetime = Field(
        ...,
        description="Time after which this context cannot start another refinement.",
    )

    @validator("id", pre=True)
    def strip_context_id(cls, value):
        return value.strip() if isinstance(value, str) else value


class EventRerankModelSelection(StrictContractModel):
    """Stored events need only the registered text judge."""

    event_judge: Optional[RefinementModelSelector] = None


class EventRerankAggregation(str, Enum):
    """Combine selected event scores into one source score."""

    MAX = "max"
    AVG = "avg"
    MAX_TWO = "max_two"


class EventRerankRefinementOptions(StrictContractModel):
    method: Literal[RefinementMethod.EVENT_RERANK] = RefinementMethod.EVENT_RERANK
    models: EventRerankModelSelection = Field(default_factory=EventRerankModelSelection)
    max_events: int = Field(default=4, ge=1, le=12, strict=True)
    aggregation: EventRerankAggregation = EventRerankAggregation.MAX_TWO


class RefinementRequest(StrictContractModel):
    """Start one refinement against an existing fast-result context."""

    method: RefinementMethod = RefinementMethod.QUERY_CONDITIONED_RUBRIC
    models: Union[QueryConditionedRubricModelSelection, EventRerankModelSelection] = (
        Field(default_factory=QueryConditionedRubricModelSelection)
    )
    max_events: Optional[int] = Field(
        default=None,
        ge=1,
        le=12,
        strict=True,
        description="Event method only: selected events per source; defaults to 4.",
    )
    aggregation: Optional[EventRerankAggregation] = Field(
        default=None,
        description="Event method only: max, avg, or max_two; defaults to max_two.",
    )

    @root_validator(skip_on_failure=True)
    def validate_method_options(cls, values):
        models = values["models"].model_dump(exclude_unset=True)
        if values["method"] == RefinementMethod.EVENT_RERANK:
            values["models"] = EventRerankModelSelection.model_validate(models)
            if values.get("max_events") is None:
                values["max_events"] = 4
            if values.get("aggregation") is None:
                values["aggregation"] = EventRerankAggregation.MAX_TWO
        else:
            values["models"] = QueryConditionedRubricModelSelection.model_validate(
                models
            )
            if values.get("max_events") is not None:
                raise ValueError("max_events is only supported by event_rerank.")
            if values.get("aggregation") is not None:
                raise ValueError("aggregation is only supported by event_rerank.")
        return values

    def refinement_options(self):
        if self.method == RefinementMethod.EVENT_RERANK:
            return EventRerankRefinementOptions(
                models=self.models,
                max_events=self.max_events,
                aggregation=self.aggregation,
            )
        return QueryConditionedRubricRefinementOptions(models=self.models)

    context_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Opaque refinement context ID returned by fast search.",
    )
    intent: str = Field(
        ...,
        min_length=1,
        max_length=REFINEMENT_INTENT_MAX_LENGTH,
        description="Natural-language intent used to review and rerank the context.",
    )

    @validator("context_id", "intent", pre=True)
    def strip_required_text(cls, value):
        return value.strip() if isinstance(value, str) else value


class ResolvedRefinementModel(StrictContractModel):
    """Frozen model resolution for one role in an accepted job."""

    requested_selector: Optional[str] = Field(
        default=None,
        description="Client-requested registered model ID, if one was supplied.",
    )
    model_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Resolved model ID frozen for the job.",
    )
    revision: Optional[str] = Field(
        default=None,
        max_length=256,
        description="Resolved model revision, when the backend exposes one.",
    )

    @validator("requested_selector", "model_id", "revision")
    def strip_model_identifiers(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model identifiers cannot be empty.")
        if "://" in cleaned:
            raise ValueError("Resolved model provenance cannot contain service URLs.")
        return cleaned


class RefinementError(StrictContractModel):
    """Safe, public error or warning without provider internals."""

    code: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=2048)
    retryable: bool = False
    step: Optional[str] = Field(default=None, max_length=128)
    model_role: Optional[RefinementModelRole] = None
    document_id: Optional[str] = Field(default=None, max_length=1024)


class RefinementQueueHealth(StrictContractModel):
    """Low-cardinality queue signals suitable for health pages and alerts."""

    queued: int = Field(..., ge=0)
    running: int = Field(..., ge=0)
    cancel_requested: int = Field(..., ge=0)
    stale_leases: int = Field(..., ge=0)
    oldest_queued_age_seconds: Optional[float] = Field(default=None, ge=0)
    capacity_global: int = Field(..., ge=1)
    capacity_per_collection: int = Field(..., ge=1)
    admission: Literal["open", "saturated"]


class RefinementServiceHealth(StrictContractModel):
    """Operator-facing readiness for the optional refinement subsystem."""

    status: Literal["disabled", "ready", "unavailable", "misconfigured"]
    runner_mode: str = Field(..., min_length=1, max_length=64)
    storage: Literal["not_checked", "ready", "unavailable"]
    queue: Optional[RefinementQueueHealth] = None
    error: Optional[RefinementError] = None


class RefinementLinks(StrictContractModel):
    """Relative API paths associated with a refinement resource."""

    status: str
    result: str
    cancel: str

    _relative_paths = validator(
        "status",
        "result",
        "cancel",
        allow_reuse=True,
    )(_validate_relative_api_path)


class RefinementAccepted(StrictContractModel):
    """Descriptor returned after a refinement job is accepted."""

    schema_version: Literal["1"] = "1"
    id: str = Field(..., min_length=1, max_length=128)
    method: RefinementMethod
    algorithm_revision: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description=(
            "Immutable revision covering prompts, output schemas, validation, "
            "and scoring semantics."
        ),
    )
    models: Dict[str, ResolvedRefinementModel] = Field(
        ...,
        description=(
            "Resolved model provenance keyed by semantic role. Every role required "
            "by the selected method is present, including roles that resolve to the "
            "same backend model."
        ),
    )
    status: Literal[
        RefinementJobStatus.QUEUED,
        RefinementJobStatus.RUNNING,
    ]
    input_count: int = Field(..., ge=0)
    context_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description=(
            "Reusable immutable context containing the ordered fast-search "
            "candidates and their canonical media references."
        ),
    )
    created_at: datetime
    expires_at: Optional[datetime] = Field(
        default=None,
        description=(
            "Current lifecycle deadline: queue-admission deadline while queued, "
            "null while running, then retention deadline after completion."
        ),
    )
    poll_after_ms: int = Field(default=2000, ge=250, le=60_000)
    links: RefinementLinks

    @root_validator(skip_on_failure=True)
    def validate_accepted_job(cls, values):
        _validate_resolved_models(values.get("method"), values.get("models"))
        created_at = values.get("created_at")
        expires_at = values.get("expires_at")
        if (
            created_at is not None
            and expires_at is not None
            and expires_at <= created_at
        ):
            raise ValueError("expires_at must be later than created_at.")
        return values


class RefinementProgressStep(StrictContractModel):
    """Method-defined progress step returned while polling a refinement job."""

    code: str = Field(..., min_length=1, max_length=128)
    label: str = Field(..., min_length=1, max_length=256)
    status: RefinementStepStatus
    completed: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)
    unit: str = Field(default="item", min_length=1, max_length=64)

    @root_validator(skip_on_failure=True)
    def completed_does_not_exceed_total(cls, values):
        completed = values.get("completed", 0)
        total = values.get("total", 0)
        if completed > total:
            raise ValueError("Progress completed cannot exceed total.")
        return values


class RefinementJobStatusResponse(StrictContractModel):
    """Durable status snapshot returned while polling a refinement."""

    schema_version: Literal["1"] = "1"
    id: str = Field(..., min_length=1, max_length=128)
    revision: int = Field(default=0, ge=0)
    collection_id: str
    method: RefinementMethod
    algorithm_revision: str
    models: Dict[str, ResolvedRefinementModel] = Field(
        ...,
        description="Resolved model provenance keyed by semantic role.",
    )
    status: RefinementJobStatus
    intent: str = Field(..., min_length=1, max_length=REFINEMENT_INTENT_MAX_LENGTH)
    current_step: Optional[str] = Field(
        default=None,
        max_length=128,
        description=(
            "Primary compact-display step. Multiple entries in steps may be "
            "running concurrently."
        ),
    )
    input_count: int = Field(..., ge=0)
    context_id: str = Field(..., min_length=1, max_length=256)
    steps: List[RefinementProgressStep] = Field(
        default_factory=list,
        description=(
            "Ordered progress stages; more than one stage may be running when "
            "work is pipelined."
        ),
    )
    poll_after_ms: int = Field(default=2000, ge=250, le=60_000)
    created_at: datetime
    started_at: Optional[datetime] = None
    updated_at: datetime
    completed_at: Optional[datetime] = None
    cancel_requested_at: Optional[datetime] = None
    expires_at: Optional[datetime] = Field(
        default=None,
        description=(
            "Current lifecycle deadline: queue-admission deadline while queued, "
            "null while running, then retention deadline after completion."
        ),
    )
    links: RefinementLinks
    error: Optional[RefinementError] = None
    warnings: List[RefinementError] = Field(default_factory=list)

    @validator("intent", "context_id", pre=True)
    def strip_lineage_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @root_validator(skip_on_failure=True)
    def validate_terminal_error(cls, values):
        status = values.get("status")
        error = values.get("error")
        steps = values.get("steps") or []
        step_codes = [step.code for step in steps]
        current_step = values.get("current_step")
        started_at = values.get("started_at")
        completed_at = values.get("completed_at")
        cancel_requested_at = values.get("cancel_requested_at")
        warnings = values.get("warnings") or []
        created_at = values.get("created_at")
        updated_at = values.get("updated_at")
        expires_at = values.get("expires_at")

        _validate_resolved_models(values.get("method"), values.get("models"))

        if len(step_codes) != len(set(step_codes)):
            raise ValueError("Refinement progress step codes must be unique.")
        if current_step is not None and current_step not in set(step_codes):
            raise ValueError("current_step must reference an existing progress step.")
        if status == RefinementJobStatus.RUNNING and started_at is None:
            raise ValueError("A running refinement must include started_at.")
        if (
            status == RefinementJobStatus.CANCEL_REQUESTED
            and cancel_requested_at is None
        ):
            raise ValueError(
                "A cancel-requested refinement must include cancel_requested_at."
            )

        terminal_statuses = {
            RefinementJobStatus.SUCCEEDED,
            RefinementJobStatus.SUCCEEDED_WITH_WARNINGS,
            RefinementJobStatus.FAILED,
            RefinementJobStatus.CANCELLED,
        }
        if status in terminal_statuses and completed_at is None:
            raise ValueError("A terminal refinement must include completed_at.")
        if status in terminal_statuses and current_step is not None:
            raise ValueError("A terminal refinement cannot include current_step.")
        if status == RefinementJobStatus.FAILED and error is None:
            raise ValueError("A failed refinement must include an error.")
        if (
            status
            in {
                RefinementJobStatus.SUCCEEDED,
                RefinementJobStatus.SUCCEEDED_WITH_WARNINGS,
            }
            and error is not None
        ):
            raise ValueError("A successful refinement cannot include a terminal error.")
        if status == RefinementJobStatus.SUCCEEDED_WITH_WARNINGS and not warnings:
            raise ValueError(
                "A succeeded-with-warnings refinement must include warnings."
            )
        if status == RefinementJobStatus.SUCCEEDED and warnings:
            raise ValueError(
                "A succeeded refinement with warnings must use "
                "status=succeeded_with_warnings."
            )
        if status in terminal_statuses and any(
            step.status
            in {
                RefinementStepStatus.PENDING,
                RefinementStepStatus.RUNNING,
            }
            for step in steps
        ):
            raise ValueError(
                "A terminal refinement cannot contain pending or running steps."
            )
        if (
            created_at is not None
            and updated_at is not None
            and updated_at < created_at
        ):
            raise ValueError("updated_at cannot be earlier than created_at.")
        if (
            created_at is not None
            and started_at is not None
            and started_at < created_at
        ):
            raise ValueError("started_at cannot be earlier than created_at.")
        if (
            created_at is not None
            and completed_at is not None
            and completed_at < created_at
        ):
            raise ValueError("completed_at cannot be earlier than created_at.")
        if (
            updated_at is not None
            and completed_at is not None
            and completed_at > updated_at
        ):
            raise ValueError("completed_at cannot be later than updated_at.")
        if (
            created_at is not None
            and expires_at is not None
            and expires_at <= created_at
        ):
            raise ValueError("expires_at must be later than created_at.")
        return values


class RefinementRubricCriteria(StrictContractModel):
    """Observable criteria used to judge one atomic condition."""

    evidence_to_check: str
    met: str
    not_met: str
    unknown: str


class RefinementRubricAtom(StrictContractModel):
    """One independently judged query condition."""

    id: str = Field(..., min_length=1, max_length=64)
    condition: str
    criteria: RefinementRubricCriteria

    @root_validator(pre=True)
    def discard_legacy_category(cls, values):
        """Accept older persisted rubrics without exposing their UI-only field."""

        if isinstance(values, dict) and "category" in values:
            values = dict(values)
            values.pop("category", None)
        return values


class RefinementRubric(StrictContractModel):
    """Public, auditable rubric generated for one refinement."""

    id: str = Field(..., min_length=1, max_length=128)
    summary: str
    logic: str = Field(
        ...,
        min_length=1,
        description=(
            "Boolean or temporal expression over atom IDs that defines how the "
            "atomic conditions compose into the requested event."
        ),
    )
    atoms: List[RefinementRubricAtom] = Field(..., min_items=1)

    @validator("atoms")
    def require_unique_atom_ids(
        cls, atoms: List[RefinementRubricAtom]
    ) -> List[RefinementRubricAtom]:
        atom_ids = [atom.id for atom in atoms]
        if len(atom_ids) != len(set(atom_ids)):
            raise ValueError("Rubric atom IDs must be unique.")
        return atoms


class RefinementScoreDefinition(StrictContractModel):
    """Meaning and direction of a method-specific refinement score."""

    name: str = Field(..., min_length=1, max_length=128)
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    higher_is_better: bool = True

    @root_validator(skip_on_failure=True)
    def validate_range(cls, values):
        minimum = values.get("minimum")
        maximum = values.get("maximum")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("Score minimum cannot exceed maximum.")
        return values


class RefinementVerdictCounts(StrictContractModel):
    """Aggregate atom verdict counts for one candidate."""

    met: int = Field(default=0, ge=0)
    not_met: int = Field(default=0, ge=0)
    unknown: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)

    @root_validator(skip_on_failure=True)
    def validate_total(cls, values):
        counted = (
            values.get("met", 0) + values.get("not_met", 0) + values.get("unknown", 0)
        )
        if counted != values.get("total", 0):
            raise ValueError("Verdict counts must sum to total.")
        return values


class RefinementRankingItem(StrictContractModel):
    """Compact refinement outcome for one frozen candidate."""

    document_id: str
    state: RefinementCandidateState
    coarse_rank: int = Field(..., ge=1)
    coarse_score: Optional[float] = None
    output_rank: int = Field(
        ...,
        ge=1,
        description=(
            "Final display position. Failed candidates use the method's documented "
            "fallback ordering."
        ),
    )
    refined_rank: Optional[int] = Field(
        default=None,
        ge=1,
        description="Rank among successfully assessed candidates.",
    )
    refinement_score: Optional[float] = None
    counts: Optional[RefinementVerdictCounts] = None
    event_count: Optional[int] = Field(default=None, ge=1, le=12)
    detail_path: Optional[str] = Field(
        default=None,
        description="Relative API path for lazily fetching this candidate's evidence.",
    )
    issue: Optional[RefinementError] = None

    _relative_detail_path = validator("detail_path", allow_reuse=True)(
        _validate_relative_api_path
    )

    @root_validator(skip_on_failure=True)
    def validate_terminal_candidate(cls, values):
        state = values.get("state")
        refined_rank = values.get("refined_rank")
        score = values.get("refinement_score")
        counts = values.get("counts")
        issue = values.get("issue")
        if state == RefinementCandidateState.SUCCEEDED:
            if (
                refined_rank is None
                or score is None
                or (counts is None and values.get("event_count") is None)
            ):
                raise ValueError(
                    "A succeeded candidate requires refined rank, score, and counts."
                )
            if issue is not None:
                raise ValueError("A succeeded candidate cannot include an issue.")
        elif state == RefinementCandidateState.FAILED:
            if values.get("event_count") is not None:
                raise ValueError("A failed candidate cannot include event_count.")
            if refined_rank is not None or score is not None or counts is not None:
                raise ValueError(
                    "A failed candidate cannot include refined rank, score, or counts."
                )
            if issue is None:
                raise ValueError("A failed candidate must include an issue.")
        else:
            raise ValueError("Final ranking candidates must be succeeded or failed.")
        return values


class RefinementResultSummary(StrictContractModel):
    """Method result and provenance accompanying refined retrievals."""

    schema_version: Literal["1"] = "1"
    id: str = Field(..., min_length=1, max_length=128)
    collection_id: str
    method: RefinementMethod
    algorithm_revision: str
    models: Dict[str, ResolvedRefinementModel] = Field(
        ...,
        description="Resolved model provenance keyed by semantic role.",
    )
    status: RefinementJobStatus
    intent: str = Field(..., min_length=1, max_length=REFINEMENT_INTENT_MAX_LENGTH)
    input_count: int = Field(..., ge=0)
    context_id: str = Field(..., min_length=1, max_length=256)
    score_definition: RefinementScoreDefinition
    rubric: Optional[RefinementRubric] = None
    ranking: List[RefinementRankingItem] = Field(default_factory=list)
    completed_at: datetime
    warnings: List[RefinementError] = Field(default_factory=list)

    @validator("intent", "context_id", pre=True)
    def strip_lineage_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @root_validator(skip_on_failure=True)
    def validate_completed_result(cls, values):
        status = values.get("status")
        if status not in {
            RefinementJobStatus.SUCCEEDED,
            RefinementJobStatus.SUCCEEDED_WITH_WARNINGS,
        }:
            raise ValueError("A refinement result must have a successful status.")

        input_count = values.get("input_count", 0)
        ranking = values.get("ranking") or []
        rubric = values.get("rubric")
        warnings = values.get("warnings") or []
        score_definition = values.get("score_definition")
        _validate_resolved_models(values.get("method"), values.get("models"))

        if len(ranking) != input_count:
            raise ValueError("Refinement ranking must contain every input candidate.")
        is_event = values.get("method") == RefinementMethod.EVENT_RERANK
        if input_count > 0 and rubric is None and not is_event:
            raise ValueError("A non-empty refinement result must include its rubric.")
        if is_event and rubric is not None:
            raise ValueError("Event refinement does not use a rubric.")

        document_ids = [item.document_id for item in ranking]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Refinement ranking document IDs must be unique.")

        coarse_ranks = sorted(item.coarse_rank for item in ranking)
        if coarse_ranks != list(range(1, input_count + 1)):
            raise ValueError("Coarse ranks must be contiguous from 1 to input_count.")

        output_ranks = sorted(item.output_rank for item in ranking)
        if output_ranks != list(range(1, input_count + 1)):
            raise ValueError("Output ranks must be contiguous from 1 to input_count.")

        succeeded = [
            item for item in ranking if item.state == RefinementCandidateState.SUCCEEDED
        ]
        for item in succeeded:
            if is_event:
                if item.event_count is None or item.counts is not None:
                    raise ValueError(
                        "Event rankings require event_count, not rubric counts."
                    )
            elif item.counts is None or item.event_count is not None:
                raise ValueError(
                    "Rubric rankings require verdict counts, not event_count."
                )
        refined_ranks = sorted(item.refined_rank for item in succeeded)
        if refined_ranks != list(range(1, len(succeeded) + 1)):
            raise ValueError("Successful refined ranks must be contiguous from 1.")

        failed = [
            item for item in ranking if item.state == RefinementCandidateState.FAILED
        ]
        ordered_items = sorted(ranking, key=lambda item: item.output_rank)
        ordered_succeeded = ordered_items[: len(succeeded)]
        ordered_failed = ordered_items[len(succeeded) :]
        if any(
            item.state != RefinementCandidateState.SUCCEEDED
            for item in ordered_succeeded
        ) or any(
            item.state != RefinementCandidateState.FAILED for item in ordered_failed
        ):
            raise ValueError(
                "Successfully assessed candidates must precede failed candidates "
                "in output order."
            )
        if any(item.output_rank != item.refined_rank for item in ordered_succeeded):
            raise ValueError(
                "A successful candidate's output_rank must equal its refined_rank."
            )
        if [item.coarse_rank for item in ordered_failed] != sorted(
            item.coarse_rank for item in ordered_failed
        ):
            raise ValueError(
                "Failed candidates must be appended in their original coarse order."
            )

        if rubric is not None:
            atom_count = len(rubric.atoms)
            if any(item.counts.total != atom_count for item in succeeded):
                raise ValueError(
                    "Successful candidate verdict totals must match the rubric atom count."
                )

        if score_definition is not None:
            minimum = score_definition.minimum
            maximum = score_definition.maximum
            if minimum is not None and any(
                item.refinement_score < minimum for item in succeeded
            ):
                raise ValueError(
                    "Candidate refinement scores cannot be below the declared minimum."
                )
            if maximum is not None and any(
                item.refinement_score > maximum for item in succeeded
            ):
                raise ValueError(
                    "Candidate refinement scores cannot exceed the declared maximum."
                )

        expected_status = (
            RefinementJobStatus.SUCCEEDED_WITH_WARNINGS
            if failed or warnings
            else RefinementJobStatus.SUCCEEDED
        )
        if status != expected_status:
            raise ValueError(
                "Result status must reflect candidate failures and job warnings."
            )
        return values


class RefinementAtomObservation(StrictContractModel):
    """Structured video evidence produced before rubric judgment."""

    coverage: EvidenceCoverage
    time_range: Optional[str] = None
    evidence: str
    counterevidence: str
    uncertainty: str


class RefinementAtomJudgment(StrictContractModel):
    """Rubric verdict derived from the structured observation."""

    verdict: RubricVerdict
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str


class RefinementAtomResult(StrictContractModel):
    """Observation and judgment for one rubric atom."""

    atom_id: str
    observation: RefinementAtomObservation
    judgment: RefinementAtomJudgment


class RefinementEventEvidence(StrictContractModel):
    event_id: str
    action: str
    object: str
    description: str
    start_s: float
    end_s: float
    score: int = Field(..., ge=0, le=100, strict=True)


class DocumentRefinementDetail(StrictContractModel):
    """Rich, lazily fetched evidence for one refined document."""

    schema_version: Literal["1"] = "1"
    refinement_id: str
    method: RefinementMethod = RefinementMethod.QUERY_CONDITIONED_RUBRIC
    rubric_id: Optional[str] = Field(
        default=None,
        description="ID of the rubric whose atom order this detail follows.",
    )
    document_id: str
    state: RefinementCandidateState
    coarse_rank: int = Field(..., ge=1)
    coarse_score: Optional[float] = None
    output_rank: int = Field(..., ge=1)
    refined_rank: Optional[int] = Field(default=None, ge=1)
    refinement_score: Optional[float] = None
    counts: Optional[RefinementVerdictCounts] = None
    atom_results: List[RefinementAtomResult] = Field(default_factory=list)
    event_evidence: List[RefinementEventEvidence] = Field(
        default_factory=list, max_length=12
    )
    overall_note: Optional[str] = None
    issue: Optional[RefinementError] = None

    @root_validator(skip_on_failure=True)
    def validate_candidate_detail(cls, values):
        state = values.get("state")
        if values.get("method") == RefinementMethod.EVENT_RERANK:
            if (
                values.get("rubric_id") is not None
                or values.get("counts") is not None
                or values.get("atom_results")
            ):
                raise ValueError("Event details cannot contain rubric fields.")
            if state == RefinementCandidateState.SUCCEEDED:
                if (
                    values.get("refined_rank") is None
                    or values.get("refinement_score") is None
                    or not values.get("event_evidence")
                ):
                    raise ValueError(
                        "Successful event details require rank, score and evidence."
                    )
                if values.get("issue") is not None:
                    raise ValueError("A succeeded detail cannot include an issue.")
            elif state == RefinementCandidateState.FAILED:
                if (
                    values.get("issue") is None
                    or values.get("refined_rank") is not None
                    or values.get("refinement_score") is not None
                    or values.get("event_evidence")
                ):
                    raise ValueError(
                        "Failed event details require an issue and no score or evidence."
                    )
            else:
                raise ValueError("Document detail must be succeeded or failed.")
            return values
        if not values.get("rubric_id") or values.get("event_evidence"):
            raise ValueError(
                "Rubric details require rubric_id and cannot include event evidence."
            )
        if state == RefinementCandidateState.SUCCEEDED:
            if (
                values.get("refined_rank") is None
                or values.get("refinement_score") is None
                or values.get("counts") is None
            ):
                raise ValueError(
                    "A succeeded detail requires refined rank, score, and counts."
                )
            if values.get("issue") is not None:
                raise ValueError("A succeeded detail cannot include an issue.")

            counts = values["counts"]
            atom_results = values.get("atom_results") or []
            atom_ids = [result.atom_id for result in atom_results]
            if len(atom_ids) != len(set(atom_ids)):
                raise ValueError("Document atom result IDs must be unique.")
            if len(atom_results) != counts.total:
                raise ValueError(
                    "Document atom result count must match verdict counts total."
                )

            actual_counts = {
                RubricVerdict.MET: 0,
                RubricVerdict.NOT_MET: 0,
                RubricVerdict.UNKNOWN: 0,
            }
            for result in atom_results:
                actual_counts[result.judgment.verdict] += 1
            if (
                actual_counts[RubricVerdict.MET] != counts.met
                or actual_counts[RubricVerdict.NOT_MET] != counts.not_met
                or actual_counts[RubricVerdict.UNKNOWN] != counts.unknown
            ):
                raise ValueError("Document verdict counts must match atom judgments.")
        elif state == RefinementCandidateState.FAILED:
            if values.get("issue") is None:
                raise ValueError("A failed detail must include an issue.")
            if (
                values.get("refined_rank") is not None
                or values.get("refinement_score") is not None
                or values.get("counts") is not None
            ):
                raise ValueError(
                    "A failed detail cannot include refined rank, score, or counts."
                )
            if values.get("atom_results"):
                raise ValueError("A failed detail cannot include atom results.")
        else:
            raise ValueError("Document detail must be succeeded or failed.")
        return values
