# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure query-conditioned rubric refinement logic.

This module owns prompts, model-output validation and normalization, contract
conversion, scoring, and final ordering. It deliberately contains no HTTP
client, model selection, retry, checkpoint, media URL, or job orchestration
code.

The intended call sequence is:

1. ``build_rubric_plan_request`` -> planner model -> ``validate_rubric_plan``
2. Optionally ``build_rubric_review_request`` -> planner model ->
   ``validate_rubric_plan``
3. For every frozen fast-search candidate, ``build_evidence_request`` ->
   video model -> ``validate_evidence_response``
4. ``build_judgment_request`` -> judge model ->
   ``validate_judgment_response``
5. ``order_candidates`` to score and rerank all successful candidates while
   appending failed candidates in their original coarse order.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar

from pydantic import Field, validator

from ..common.multicamera import CameraRefinementContext, camera_planner_prompt
from ..common.refinement_contract import (
    EvidenceCoverage,
    RefinementAtomJudgment,
    RefinementAtomObservation,
    RefinementAtomResult,
    RefinementCandidateState,
    RefinementError,
    RefinementRankingItem,
    RefinementRubric,
    RefinementRubricAtom,
    RefinementRubricCriteria,
    RefinementScoreDefinition,
    RefinementVerdictCounts,
    RubricVerdict,
    StrictContractModel,
)

ALGORITHM_REVISION = "query-conditioned-rubric/2026-08-14.v6"
SCORE_NAME = "logic_expression_score"
MAX_RUBRIC_ATOMS = 12
MAX_LOGIC_TOKENS = 256
MODEL_TEXT_MAX_CHARACTERS = 512

_UNKNOWN_JUDGMENT_RATIONALE = (
    "The judge did not return a usable judgment for this atom."
)
_UNKNOWN_RATIONALE = "No usable rationale was returned."
_UNKNOWN_OVERALL_NOTE = "No usable overall judge note was returned."

_ATOM_ID_RE = re.compile(r"^A[1-9][0-9]*$")
_LOGIC_TOKEN_RE = re.compile(r"A[1-9][0-9]*|AND|OR|NOT|THEN|\(|\)")


DECOMPOSITION_SYSTEM_PROMPT = """\
You design auditable relevance rubrics for a general-purpose video search system.
Return exactly one strict JSON object conforming to the requested schema.
Never use or request ground-truth examples, video IDs, dataset labels,
retrieval ranks, or known answers."""


DECOMPOSITION_USER_TEMPLATE = """\
Turn the raw video-search query below into the smallest complete set of
essential, equally weighted, independently scoreable visual conditions.

Together, the atoms and their logic must preserve the exact meaning of the
original query.

Rules:
1. Preserve every required source constraint and do not add facts.
2. Put one independently judgeable semantic requirement in each atom. Keep
   inseparable actor-action-object, interaction, spatial, and participant
   bindings together when splitting them would change the meaning.
3. Put independently judgeable source-query alternatives in separate atoms and
   join their IDs with OR so satisfying any complete alternative receives full
   credit. Keep an alternative inside one atom only when splitting it would
   destroy an inseparable semantic binding.
4. Do not duplicate, paraphrase, aggregate, or otherwise overweight atoms.
5. Use 1-12 atoms with IDs A1, A2, ... in order. Reference every ID at least once
   in `logic`, using only AND, OR, NOT, THEN, and parentheses:
   - AND represents cumulative requirements.
   - OR represents source-authored full-credit alternatives.
   - NOT is used only for an explicit negation or absence requirement.
   - THEN is used only for a required temporal order.
   Use parentheses whenever operators are mixed.
   Atom IDs are references, not scoring votes. Reuse an ID when faithful Boolean
   structure requires it, as in `(A1 AND A2) OR (A1 AND A3)`. The deterministic
   scorer evaluates each unique atom once and normalizes equivalent expressions.
   Prefer a factored expression such as `A1 AND (A2 OR A3)` when it is equally
   clear, but never change the query meaning merely to avoid a repeated ID.
6. For NOT, phrase its operand atom as the positive observable fact being
   negated. Its `met_when` establishes that positive fact, its `not_met_when`
   establishes the requested absence over the complete relevant interval, and
   its `unknown_when` covers incomplete evidence. Do not double-negate the atom.
7. Do not rely on THEN alone to establish temporal order. Make the required
   order explicit in the later event's `condition` and `met_when`.
8. Every atom must be assessable from the video. Do not require hidden intent,
   off-screen events, or evidence that cannot be observed. If a source
   constraint cannot be established visually, preserve it and explain the
   limitation in `unknown_when`.
9. Make `evidence_to_check`, `met_when`, `not_met_when`, and `unknown_when`
   concrete and observable. `not_met_when` requires visible contradictory
   evidence; missing, obscured, or incomplete evidence belongs in
   `unknown_when`.
10. For absence conditions, specify the relevant subject, region, and time
   interval over which the absence must be observable.
11. Preserve causal, participant, spatial, and temporal relations.
    Co-occurrence alone does not establish causality, participant identity, or
    before/after order.
12. Treat "preferably", "ideally", and "best if" as non-mandatory supporting
    cues. Put them in `evidence_to_check` of the nearest required atom rather
    than creating another scored atom.

Return exactly:
{
  "query_summary": "one faithful sentence",
  "logic": "A1 AND ((A2 OR A3) THEN A4) AND NOT A5",
  "atoms": [
    {
      "id": "A1",
      "condition": "one scoreable semantic requirement",
      "evidence_to_check": "neutral visible evidence to inspect",
      "met_when": "visible evidence sufficient for met",
      "not_met_when": "visible contradiction sufficient for not_met",
      "unknown_when": "why the video cannot establish either"
    }
  ]
}

RAW QUERY:
{raw_query}
"""


PLAN_REVIEW_SYSTEM_PROMPT = """\
You are the final quality controller for an auditable video-relevance rubric.
Return one corrected strict-JSON rubric only. Never use or request ground-truth
examples, video IDs, dataset labels, retrieval ranks, or known answers."""


PLAN_REVIEW_USER_TEMPLATE = """\
Audit and, where needed, rewrite the draft rubric so it is exactly faithful to
the raw driving-video query.

Mandatory checks:
1. Every essential source constraint is represented, with no invented facts.
2. Every atom is independently judgeable and receives one scoring vote.
   Put independently judgeable source-authored full-credit alternatives in
   separate atoms joined by OR. Keep inseparable semantic bindings together.
3. No atom duplicates, paraphrases, aggregates, or implicitly reweights
   evidence covered by another atom.
4. Initial state, transition, intermediate state, and final state remain
   separate when the source requires them.
5. Required components use AND, full-credit alternatives use OR, explicit
   negations use NOT, and temporal events use THEN. IDs are A1, A2, ... in
   order and every ID occurs at least once in `logic`. Parenthesize mixed
   operators. IDs are references rather than votes and may recur when general
   Boolean structure requires it. Prefer factoring when it preserves the exact
   meaning, but do not reject or distort a valid expression to make IDs unique.
6. `not_met_when` is an observed contradiction. Missing evidence, an obscured
   view, or a clip too short to decide is `unknown_when`.
7. A lane change requires a visible same-direction inter-lane boundary crossing
   followed by full destination-lane occupancy. Do not invent metric distance
   thresholds or count shoulders, gore, opposing lanes, or ramp pavement.
8. Recheck causal and participant relations. Co-occurrence alone does not
   satisfy "because of", "due to", or "yielding to".
9. Do not request evidence outside the forward-facing view. Treat
   "preferably" and "best if" only as supporting cues in `evidence_to_check`.
10. Ordinary road curvature is not a requested turn. Scope absence conditions
    to the relevant path and interval.
11. For NOT, the operand atom describes the positive observable fact being
    negated; `not_met_when` must establish its absence over the complete
    relevant interval. For THEN, the later atom's criteria must explicitly
    check the required order.

Use exactly the same JSON schema as the draft and return JSON only.

RAW QUERY:
{raw_query}

DRAFT RUBRIC:
{draft_rubric}
"""


EVIDENCE_SYSTEM_PROMPT = """\
You are a conservative visual evidence recorder. Inspect the supplied video
from beginning to end and return strict JSON only. The candidate may be
negative: never assume the requested event occurred. Record visible evidence
and counterevidence, not relevance verdicts."""


_EGO_EVIDENCE_VIEW_INSTRUCTIONS = """\
The ego vehicle is the camera viewpoint, not a visible vehicle. Distinguish ego
motion from road curvature, camera motion, and other actors. Do not call an ego
lane change unless one continuous same-direction inter-lane boundary visibly
passes beneath or across the camera and the ego is subsequently fully between a
different pair of lane boundaries. Exclude opposing lanes, shoulders, gore
areas, and ramp pavement from same-direction lane counts.

"""


_EVIDENCE_OBSERVATION_PREFIX = f"""\
For every observation return exactly: `atom_id`, `coverage`, `time_range`,
`evidence`, `counterevidence`, and `uncertainty`.
- Preserve the requested atom order and output each atom exactly once.
- `coverage` is `full` only when the relevant view and interval are adequately
  visible, `partial` when some is missing, and `none` when it cannot be checked.
- Give timestamped visible facts. Use `none observed` when appropriate.
- Absence requires full relevant coverage; otherwise state the limitation.
- Never infer intent, legality, safety, compliance, or an unseen cause.

Writing rules:
- `time_range`: use only the shortest useful timestamp or interval.
- `evidence`: report only decisive, candidate-specific visible facts in 1-2
  complete sentences and at most 50 words. Do not restate the rubric.
- `counterevidence`: use one complete sentence and at most 25 words, or exactly
  `none observed`.
- `uncertainty`: use one complete sentence and at most 25 words, or exactly
  `none`.
- Do not fill the schema limit. Never cut off a word or sentence; rewrite it
  more concisely instead.
- Keep every text field within the {MODEL_TEXT_MAX_CHARACTERS}-character schema
  limit.

Observation requests:
"""

EVIDENCE_USER_PREFIX = _EGO_EVIDENCE_VIEW_INSTRUCTIONS + _EVIDENCE_OBSERVATION_PREFIX


JUDGMENT_SYSTEM_PROMPT = """\
You are a conservative evidence grader. Judge only from the supplied structured
video observations. Return strict JSON only. Do not use outside knowledge,
dataset labels, video IDs, retrieval scores, likely intent, or any other
caption."""


JUDGMENT_USER_TEMPLATE = """\
Grade every rubric atom against the structured video observations.

Verdicts:
- met: the observation affirmatively satisfies `met`.
- not_met: the observation affirmatively satisfies `not_met`.
- unknown: neither side is established, including omission, partial or absent
  coverage, poor visibility, ambiguous identity, or an unobserved interval.

Rules:
1. Silence, `none observed`, and incomplete coverage do not prove absence.
2. A negative condition is met only if the observation explicitly establishes
   absence over the complete relevant interval.
3. Temporal conditions require the stated order.
4. Do not repair, reinterpret, or supplement the observations.
5. Return every atom exactly once in rubric order.
6. Keep each `evidence` at most 20 words and `overall_note` at most 30 words.

Return exactly:
{
  "atom_judgments": [
    {
      "atom_id": "A1",
      "verdict": "met|not_met|unknown",
      "confidence": 0.0,
      "evidence": "brief observation-grounded rationale"
    }
  ],
  "overall_note": "brief uncertainty note"
}

RUBRIC:
{rubric_json}

STRUCTURED VIDEO OBSERVATIONS:
{observations_json}
"""


@dataclass(frozen=True)
class StructuredModelRequest:
    """Transport-neutral request for one structured model completion."""

    system_prompt: str
    user_prompt: str
    response_format: Dict[str, Any]
    max_output_tokens: int


@dataclass(frozen=True)
class AtomicObservation:
    """One atom ID paired with its contract observation."""

    atom_id: str
    observation: RefinementAtomObservation


@dataclass(frozen=True)
class ValidatedEvidence:
    """Strict, rubric-ordered observations returned by the evidence model."""

    observations: Tuple[AtomicObservation, ...]


@dataclass(frozen=True)
class ValidatedJudgment:
    """Rubric-ordered judge results, including conservative normalizations."""

    atom_results: Tuple[RefinementAtomResult, ...]
    overall_note: str
    normalization_codes: Tuple[str, ...] = ()


class UnusableJudgmentResponse(ValueError):
    """The judge response has no usable top-level judgment array."""


@dataclass(frozen=True)
class AtomScore:
    """Raw verdict counts and the logic-aware score derived from atom results."""

    counts: RefinementVerdictCounts
    score: float


@dataclass(frozen=True)
class _LogicExpression:
    """One node in the deterministically parsed rubric-logic expression."""

    operator: str
    atom_id: Optional[str] = None
    children: Tuple["_LogicExpression", ...] = ()


@dataclass(frozen=True)
class _LogicLiteral:
    """One positive or negated atom in a sufficient Boolean alternative."""

    atom_id: str
    negated: bool = False


@dataclass(frozen=True)
class _NormalizedLogic:
    """Canonical minimal sufficient alternatives for one Boolean function."""

    alternatives: Tuple[Tuple[_LogicLiteral, ...], ...]
    satisfying_assignment_count: int
    influential_atom_ids: Tuple[str, ...]


@dataclass(frozen=True)
class CandidateAssessment:
    """Worker-owned input to deterministic final ordering.

    Exactly one of ``atom_results`` and ``issue`` must be provided. Successful
    candidates are ordered by score and then coarse rank. Failed candidates are
    appended in their original coarse order, as required by the public contract.
    """

    document_id: str
    coarse_rank: int
    coarse_score: Optional[float] = None
    atom_results: Optional[Tuple[RefinementAtomResult, ...]] = None
    issue: Optional[RefinementError] = None
    detail_path: Optional[str] = None

    def __post_init__(self) -> None:
        document_id = self.document_id.strip()
        if not document_id:
            raise ValueError("Candidate document_id cannot be empty.")
        if isinstance(self.coarse_rank, bool) or self.coarse_rank < 1:
            raise ValueError("Candidate coarse_rank must be a positive integer.")
        if self.coarse_score is not None and not math.isfinite(self.coarse_score):
            raise ValueError("Candidate coarse_score must be finite.")
        if (self.atom_results is None) == (self.issue is None):
            raise ValueError(
                "CandidateAssessment requires exactly one of atom_results or issue."
            )
        if self.atom_results is not None:
            object.__setattr__(self, "atom_results", tuple(self.atom_results))
        object.__setattr__(self, "document_id", document_id)


class _PlanAtomPayload(StrictContractModel):
    id: str
    condition: str
    evidence_to_check: str
    met_when: str
    not_met_when: str
    unknown_when: str

    _clean_text = validator(
        "id",
        "condition",
        "evidence_to_check",
        "met_when",
        "not_met_when",
        "unknown_when",
        allow_reuse=True,
        pre=True,
    )(lambda value: _strict_text(value, "rubric atom field", 4000))


class _PlanPayload(StrictContractModel):
    query_summary: str
    logic: str
    atoms: List[_PlanAtomPayload] = Field(
        ...,
        min_items=1,
        max_items=MAX_RUBRIC_ATOMS,
    )

    _clean_text = validator(
        "query_summary",
        "logic",
        allow_reuse=True,
        pre=True,
    )(lambda value: _strict_text(value, "rubric plan field", 8000))


class _ObservationPayload(StrictContractModel):
    atom_id: str
    coverage: EvidenceCoverage
    time_range: str
    evidence: str
    counterevidence: str
    uncertainty: str

    _clean_text = validator(
        "atom_id",
        "time_range",
        "evidence",
        "counterevidence",
        "uncertainty",
        allow_reuse=True,
        pre=True,
    )(
        lambda value: _strict_text(
            value,
            "evidence field",
            MODEL_TEXT_MAX_CHARACTERS,
        )
    )


class _EvidencePayload(StrictContractModel):
    observations: List[_ObservationPayload] = Field(..., min_items=1)


_ModelT = TypeVar("_ModelT", bound=StrictContractModel)


def _strict_text(value: Any, label: str, maximum: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a JSON string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{label} cannot be empty.")
    if len(cleaned) > maximum:
        raise ValueError(f"{label} cannot exceed {maximum} characters.")
    return cleaned


def _parse_strict_json_object(value: Any) -> Dict[str, Any]:
    """Parse exactly one JSON object without fences or trailing prose."""

    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        raise TypeError("Structured model output must be a JSON object or string.")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Structured model output is not valid standalone JSON."
        ) from exc
    if not isinstance(parsed, dict):
        raise ValueError("Structured model output must be one JSON object.")
    return parsed


def _model_validate(model: Type[_ModelT], value: Mapping[str, Any]) -> _ModelT:
    if hasattr(model, "model_validate"):
        return model.model_validate(value)
    return model.parse_obj(value)


def _model_dump(value: Any) -> Dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value.dict()


def _rubric_atom_ids(rubric: RefinementRubric) -> Tuple[str, ...]:
    return tuple(atom.id for atom in rubric.atoms)


def _parse_logic(
    logic: str,
    atom_ids: Sequence[str],
) -> _LogicExpression:
    """Parse and validate the small Boolean/temporal rubric-logic language.

    Operator precedence is ``NOT``, ``THEN``, ``AND``, then ``OR``. Parentheses
    may override it. Atom IDs are references: general Boolean formulas may
    refer to the same atom more than once, but every declared atom must be used
    and no undeclared atom may be referenced.
    """

    tokens = _LOGIC_TOKEN_RE.findall(logic)
    if "".join(tokens) != re.sub(r"\s+", "", logic):
        raise ValueError("Rubric logic contains an unsupported token.")
    if len(tokens) > MAX_LOGIC_TOKENS:
        raise ValueError(
            f"Rubric logic cannot exceed {MAX_LOGIC_TOKENS} tokens."
        )

    references = [token for token in tokens if _ATOM_ID_RE.fullmatch(token)]
    unknown_ids = sorted(set(references) - set(atom_ids))
    if unknown_ids:
        raise ValueError(
            "Rubric logic references undeclared atoms: "
            + ", ".join(unknown_ids)
            + "."
        )
    missing_ids = [atom_id for atom_id in atom_ids if atom_id not in references]
    if missing_ids:
        raise ValueError(
            "Rubric logic must reference every atom at least once; missing: "
            + ", ".join(missing_ids)
            + "."
        )

    index = 0

    def combine(
        operator: str,
        left: _LogicExpression,
        right: _LogicExpression,
    ) -> _LogicExpression:
        children: List[_LogicExpression] = []
        for expression in (left, right):
            if expression.operator == operator:
                children.extend(expression.children)
            else:
                children.append(expression)
        return _LogicExpression(operator=operator, children=tuple(children))

    def parse_factor() -> _LogicExpression:
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Rubric logic ends before its expression is complete.")
        token = tokens[index]
        if token == "NOT":
            index += 1
            return _LogicExpression(
                operator="NOT",
                children=(parse_factor(),),
            )
        if token == "(":
            index += 1
            expression = parse_expression()
            if index >= len(tokens) or tokens[index] != ")":
                raise ValueError("Rubric logic has unbalanced parentheses.")
            index += 1
            return expression
        if _ATOM_ID_RE.fullmatch(token):
            index += 1
            return _LogicExpression(operator="ATOM", atom_id=token)
        raise ValueError(f"Unexpected rubric logic token: {token!r}.")

    def parse_then() -> _LogicExpression:
        nonlocal index
        expression = parse_factor()
        while index < len(tokens) and tokens[index] == "THEN":
            index += 1
            expression = combine("THEN", expression, parse_factor())
        return expression

    def parse_and() -> _LogicExpression:
        nonlocal index
        expression = parse_then()
        while index < len(tokens) and tokens[index] == "AND":
            index += 1
            expression = combine("AND", expression, parse_then())
        return expression

    def parse_expression() -> _LogicExpression:
        nonlocal index
        expression = parse_and()
        while index < len(tokens) and tokens[index] == "OR":
            index += 1
            expression = combine("OR", expression, parse_and())
        return expression

    if not tokens:
        raise ValueError("Rubric logic cannot be empty.")
    expression = parse_expression()
    if index != len(tokens):
        raise ValueError(f"Unexpected rubric logic token: {tokens[index]!r}.")
    return expression


def _evaluate_boolean_expression(
    expression: _LogicExpression,
    assignment: int,
    atom_positions: Mapping[str, int],
) -> bool:
    """Evaluate one Boolean assignment of the parsed rubric expression.

    ``THEN`` projects to conjunction here. Temporal order remains visible in
    the public expression and, by planner contract, must also be explicit in
    the later atom's condition and ``met`` criteria. A scalar verdict map has
    no event timestamps from which a scorer could independently infer order.
    """

    if expression.operator == "ATOM":
        if expression.atom_id is None:
            raise ValueError("Parsed atom expression is missing its atom ID.")
        return bool(assignment & (1 << atom_positions[expression.atom_id]))
    if expression.operator == "NOT":
        if len(expression.children) != 1:
            raise ValueError("Parsed NOT expression must have exactly one operand.")
        return not _evaluate_boolean_expression(
            expression.children[0], assignment, atom_positions
        )
    if expression.operator in {"AND", "THEN"}:
        return all(
            _evaluate_boolean_expression(child, assignment, atom_positions)
            for child in expression.children
        )
    if expression.operator == "OR":
        return any(
            _evaluate_boolean_expression(child, assignment, atom_positions)
            for child in expression.children
        )
    raise ValueError(f"Unsupported parsed logic operator: {expression.operator!r}.")


def _cube_subsumes(
    candidate: Tuple[int, int],
    other: Tuple[int, int],
) -> bool:
    """Return whether every assignment in ``other`` is covered by ``candidate``."""

    positive, negative = candidate
    other_positive, other_negative = other
    return positive & ~other_positive == 0 and negative & ~other_negative == 0


def _absorb_cubes(cubes: Sequence[Tuple[int, int]]) -> Tuple[Tuple[int, int], ...]:
    """Remove duplicate and strictly more specific conjunctions."""

    ordered = sorted(
        set(cubes),
        key=lambda cube: ((cube[0] | cube[1]).bit_count(), cube),
    )
    kept = []
    for cube in ordered:
        if any(_cube_subsumes(existing, cube) for existing in kept):
            continue
        kept.append(cube)
    return tuple(kept)


def _combine_cube_products(
    left: Sequence[Tuple[int, int]],
    right: Sequence[Tuple[int, int]],
) -> Tuple[Tuple[int, int], ...]:
    """Distribute conjunction over two sets of alternatives."""

    products = []
    for left_positive, left_negative in left:
        for right_positive, right_negative in right:
            if left_positive & right_negative or left_negative & right_positive:
                continue
            products.append(
                (
                    left_positive | right_positive,
                    left_negative | right_negative,
                )
            )
    return _absorb_cubes(products)


def _expression_dnf_cubes(
    expression: _LogicExpression,
    atom_positions: Mapping[str, int],
    *,
    negated: bool = False,
) -> Tuple[Tuple[int, int], ...]:
    """Convert the expression to an absorbed DNF of signed atom cubes."""

    if expression.operator == "ATOM":
        if expression.atom_id is None:
            raise ValueError("Parsed atom expression is missing its atom ID.")
        atom_bit = 1 << atom_positions[expression.atom_id]
        return ((0, atom_bit),) if negated else ((atom_bit, 0),)
    if expression.operator == "NOT":
        if len(expression.children) != 1:
            raise ValueError("Parsed NOT expression must have exactly one operand.")
        return _expression_dnf_cubes(
            expression.children[0],
            atom_positions,
            negated=not negated,
        )
    if expression.operator not in {"AND", "THEN", "OR"}:
        raise ValueError(
            f"Unsupported parsed logic operator: {expression.operator!r}."
        )

    conjunction = expression.operator in {"AND", "THEN"}
    if negated:
        conjunction = not conjunction
    child_cubes = [
        _expression_dnf_cubes(child, atom_positions, negated=negated)
        for child in expression.children
    ]
    if conjunction:
        result: Tuple[Tuple[int, int], ...] = ((0, 0),)
        for child in child_cubes:
            result = _combine_cube_products(result, child)
        return result
    return _absorb_cubes(tuple(cube for child in child_cubes for cube in child))


def _cube_consensus(
    left: Tuple[int, int],
    right: Tuple[int, int],
) -> Optional[Tuple[int, int]]:
    """Return the consensus of cubes with exactly one complementary literal."""

    left_positive, left_negative = left
    right_positive, right_negative = right
    complements = (
        (left_positive & right_negative) | (left_negative & right_positive)
    )
    if complements.bit_count() != 1:
        return None
    return (
        (left_positive | right_positive) & ~complements,
        (left_negative | right_negative) & ~complements,
    )


def _complete_prime_implicants(
    cubes: Sequence[Tuple[int, int]],
) -> Tuple[Tuple[int, int], ...]:
    """Build the unique complete sum of prime implicants by consensus closure."""

    current = set(_absorb_cubes(cubes))
    while True:
        ordered = tuple(sorted(current))
        additions = set()
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1 :]:
                consensus = _cube_consensus(left, right)
                if consensus is None or consensus in current:
                    continue
                if any(_cube_subsumes(cube, consensus) for cube in current):
                    continue
                additions.add(consensus)
        if not additions:
            return _absorb_cubes(tuple(current))
        reduced = set(_absorb_cubes(tuple(current | additions)))
        if reduced == current:
            return _absorb_cubes(tuple(current))
        current = reduced


@lru_cache(maxsize=512)
def _normalize_logic(
    logic: str,
    atom_ids: Tuple[str, ...],
) -> _NormalizedLogic:
    """Compile syntax into the canonical complete set of prime implicants."""

    expression = _parse_logic(logic, atom_ids)
    atom_positions = {atom_id: index for index, atom_id in enumerate(atom_ids)}
    assignment_count = 1 << len(atom_ids)
    satisfying = tuple(
        assignment
        for assignment in range(assignment_count)
        if _evaluate_boolean_expression(expression, assignment, atom_positions)
    )
    satisfying_set = set(satisfying)

    influential = []
    for atom_id, position in atom_positions.items():
        atom_bit = 1 << position
        if any(
            (assignment in satisfying_set)
            != ((assignment | atom_bit) in satisfying_set)
            for assignment in range(assignment_count)
            if not assignment & atom_bit
        ):
            influential.append(atom_id)

    prime_implicants = _complete_prime_implicants(
        _expression_dnf_cubes(expression, atom_positions)
    )
    alternatives = []
    for positive_bits, negative_bits in prime_implicants:
        alternatives.append(
            tuple(
                _LogicLiteral(
                    atom_id=atom_id,
                    negated=bool(negative_bits & (1 << position)),
                )
                for position, atom_id in enumerate(atom_ids)
                if (positive_bits | negative_bits) & (1 << position)
            )
        )
    alternatives.sort(
        key=lambda alternative: (
            len(alternative),
            tuple((literal.atom_id, literal.negated) for literal in alternative),
        )
    )
    return _NormalizedLogic(
        alternatives=tuple(alternatives),
        satisfying_assignment_count=len(satisfying),
        influential_atom_ids=tuple(influential),
    )


def _validate_logic(logic: str, atom_ids: Sequence[str]) -> None:
    """Validate syntax and reject semantically degenerate relevance logic."""

    normalized = _normalize_logic(logic, tuple(atom_ids))
    assignment_count = 1 << len(atom_ids)
    if normalized.satisfying_assignment_count == 0:
        raise ValueError("Rubric logic is unsatisfiable.")
    if normalized.satisfying_assignment_count == assignment_count:
        raise ValueError("Rubric logic is a tautology.")
    unused_ids = [
        atom_id
        for atom_id in atom_ids
        if atom_id not in normalized.influential_atom_ids
    ]
    if unused_ids:
        raise ValueError(
            "Rubric atoms must affect the logic result; redundant: "
            + ", ".join(unused_ids)
            + "."
        )


def _planner_response_format() -> Dict[str, Any]:
    text = {"type": "string", "minLength": 1}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "query_conditioned_rubric",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "query_summary": text,
                    "logic": text,
                    "atoms": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_RUBRIC_ATOMS,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {
                                "id": {
                                    "type": "string",
                                    "pattern": r"^A[1-9][0-9]*$",
                                },
                                "condition": text,
                                "evidence_to_check": text,
                                "met_when": text,
                                "not_met_when": text,
                                "unknown_when": text,
                            },
                            "required": [
                                "id",
                                "condition",
                                "evidence_to_check",
                                "met_when",
                                "not_met_when",
                                "unknown_when",
                            ],
                        },
                    },
                },
                "required": ["query_summary", "logic", "atoms"],
            },
        },
    }


def _observation_schema(atom_id: str) -> Dict[str, Any]:
    short_text = {
        "type": "string",
        "minLength": 1,
        "maxLength": MODEL_TEXT_MAX_CHARACTERS,
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "atom_id": {"type": "string", "const": atom_id},
            "coverage": {
                "type": "string",
                "enum": [coverage.value for coverage in EvidenceCoverage],
            },
            "time_range": short_text,
            "evidence": short_text,
            "counterevidence": short_text,
            "uncertainty": short_text,
        },
        "required": [
            "atom_id",
            "coverage",
            "time_range",
            "evidence",
            "counterevidence",
            "uncertainty",
        ],
    }


def _evidence_response_format(atom_ids: Sequence[str]) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "query_conditioned_video_evidence",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "observations": {
                        "type": "array",
                        "minItems": len(atom_ids),
                        "maxItems": len(atom_ids),
                        "prefixItems": [
                            _observation_schema(atom_id) for atom_id in atom_ids
                        ],
                        "items": False,
                    }
                },
                "required": ["observations"],
            },
        },
    }


def _judgment_item_schema(atom_id: str) -> Dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "atom_id": {"type": "string", "const": atom_id},
            "verdict": {
                "type": "string",
                "enum": [verdict.value for verdict in RubricVerdict],
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "evidence": {
                "type": "string",
                "minLength": 1,
                "maxLength": MODEL_TEXT_MAX_CHARACTERS,
            },
        },
        "required": ["atom_id", "verdict", "confidence", "evidence"],
    }


def _judgment_response_format(atom_ids: Sequence[str]) -> Dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "query_conditioned_rubric_judgment",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "atom_judgments": {
                        "type": "array",
                        "minItems": len(atom_ids),
                        "maxItems": len(atom_ids),
                        "prefixItems": [
                            _judgment_item_schema(atom_id) for atom_id in atom_ids
                        ],
                        "items": False,
                    },
                    "overall_note": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 300,
                    },
                },
                "required": ["atom_judgments", "overall_note"],
            },
        },
    }


def _plan_payload_from_rubric(rubric: RefinementRubric) -> Dict[str, Any]:
    return {
        "query_summary": rubric.summary,
        "logic": rubric.logic,
        "atoms": [
            {
                "id": atom.id,
                "condition": atom.condition,
                "evidence_to_check": atom.criteria.evidence_to_check,
                "met_when": atom.criteria.met,
                "not_met_when": atom.criteria.not_met,
                "unknown_when": atom.criteria.unknown,
            }
            for atom in rubric.atoms
        ],
    }


def _serialized_observations(evidence: ValidatedEvidence) -> Dict[str, Any]:
    return {
        "observations": [
            {
                "atom_id": item.atom_id,
                **_model_dump(item.observation),
            }
            for item in evidence.observations
        ]
    }


def _validate_evidence_matches_rubric(
    rubric: RefinementRubric,
    evidence: ValidatedEvidence,
) -> None:
    expected = _rubric_atom_ids(rubric)
    observed = tuple(item.atom_id for item in evidence.observations)
    if observed != expected:
        raise ValueError(
            f"Evidence atom order must match rubric order: {observed} != {expected}."
        )


def build_rubric_plan_request(
    raw_query: str,
    *,
    camera_contexts: Sequence[CameraRefinementContext] = (),
) -> StructuredModelRequest:
    """Build the initial planner request from the user's unmodified text query."""

    query = _strict_text(raw_query, "raw_query", 16_000)
    return StructuredModelRequest(
        system_prompt=DECOMPOSITION_SYSTEM_PROMPT,
        user_prompt=(
            (camera_planner_prompt(camera_contexts) + "\n\n" if camera_contexts else "")
            + DECOMPOSITION_USER_TEMPLATE.replace("{raw_query}", query)
        ),
        response_format=_planner_response_format(),
        max_output_tokens=4096,
    )


def build_rubric_review_request(
    raw_query: str,
    draft_rubric: RefinementRubric,
    *,
    camera_contexts: Sequence[CameraRefinementContext] = (),
) -> StructuredModelRequest:
    """Build an optional second planner pass that corrects a validated draft."""

    query = _strict_text(raw_query, "raw_query", 16_000)
    draft_json = json.dumps(
        _plan_payload_from_rubric(draft_rubric),
        ensure_ascii=False,
        indent=2,
    )
    review_template = PLAN_REVIEW_USER_TEMPLATE
    if camera_contexts:
        review_template = review_template.replace(
            "Do not request evidence outside the forward-facing view. ", ""
        ).replace("raw driving-video query", "raw video query")
    return StructuredModelRequest(
        system_prompt=PLAN_REVIEW_SYSTEM_PROMPT,
        user_prompt=(
            (camera_planner_prompt(camera_contexts) + "\n\n" if camera_contexts else "")
            + review_template.replace("{raw_query}", query).replace(
                "{draft_rubric}", draft_json
            )
        ),
        response_format=_planner_response_format(),
        max_output_tokens=4096,
    )


def validate_rubric_plan(
    raw_query: str,
    model_output: Any,
    *,
    rubric_id: Optional[str] = None,
) -> RefinementRubric:
    """Strictly validate planner JSON and convert it to the public contract."""

    query = _strict_text(raw_query, "raw_query", 16_000)
    payload = _model_validate(
        _PlanPayload,
        _parse_strict_json_object(model_output),
    )
    expected_ids = tuple(f"A{index}" for index in range(1, len(payload.atoms) + 1))
    observed_ids = tuple(atom.id for atom in payload.atoms)
    if observed_ids != expected_ids:
        raise ValueError(
            f"Rubric atom IDs must be contiguous and ordered: "
            f"{observed_ids} != {expected_ids}."
        )
    _validate_logic(payload.logic, expected_ids)

    plan_data = _model_dump(payload)
    if rubric_id is None:
        digest_input = json.dumps(
            {"raw_query": query, "plan": plan_data},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        rubric_id = (
            "qcr-" + hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:24]
        )
    rubric_id = _strict_text(rubric_id, "rubric_id", 128)

    return RefinementRubric(
        id=rubric_id,
        summary=payload.query_summary,
        logic=payload.logic,
        atoms=[
            RefinementRubricAtom(
                id=atom.id,
                condition=atom.condition,
                criteria=RefinementRubricCriteria(
                    evidence_to_check=atom.evidence_to_check,
                    met=atom.met_when,
                    not_met=atom.not_met_when,
                    unknown=atom.unknown_when,
                ),
            )
            for atom in payload.atoms
        ],
    )


def build_evidence_request(
    rubric: RefinementRubric,
    *,
    camera_context: Optional[CameraRefinementContext] = None,
) -> StructuredModelRequest:
    """Build the Cosmos3 request text for one candidate video.

    The transport adapter should attach exactly one candidate video to the user
    message that contains ``user_prompt``.
    """

    atom_ids = _rubric_atom_ids(rubric)
    if not atom_ids:
        raise ValueError("Evidence collection requires a non-empty rubric.")
    requests = [
        (
            f"- {atom.id}: Inspect {atom.criteria.evidence_to_check.rstrip('.')}. "
            "Report visible support, contradiction, timing, and uncertainty "
            "without issuing a verdict."
        )
        for atom in rubric.atoms
    ]
    view_instructions = (
        camera_context.evidence_prompt() + "\n\n"
        if camera_context is not None else _EGO_EVIDENCE_VIEW_INSTRUCTIONS
    )
    return StructuredModelRequest(
        system_prompt=EVIDENCE_SYSTEM_PROMPT,
        user_prompt=view_instructions + _EVIDENCE_OBSERVATION_PREFIX + "\n".join(requests),
        response_format=_evidence_response_format(atom_ids),
        max_output_tokens=max(1024, 256 * len(atom_ids)),
    )


def validate_evidence_response(
    rubric: RefinementRubric,
    model_output: Any,
) -> ValidatedEvidence:
    """Strictly validate one structured Cosmos3 evidence response."""

    payload = _model_validate(
        _EvidencePayload,
        _parse_strict_json_object(model_output),
    )
    expected_ids = _rubric_atom_ids(rubric)
    observed_ids = tuple(item.atom_id for item in payload.observations)
    if observed_ids != expected_ids:
        raise ValueError(
            f"Evidence atom order must match rubric order: "
            f"{observed_ids} != {expected_ids}."
        )
    return ValidatedEvidence(
        observations=tuple(
            AtomicObservation(
                atom_id=item.atom_id,
                observation=RefinementAtomObservation(
                    coverage=item.coverage,
                    time_range=item.time_range,
                    evidence=item.evidence,
                    counterevidence=item.counterevidence,
                    uncertainty=item.uncertainty,
                ),
            )
            for item in payload.observations
        )
    )


def build_judgment_request(
    rubric: RefinementRubric,
    evidence: ValidatedEvidence,
    *,
    camera_context: Optional[CameraRefinementContext] = None,
) -> StructuredModelRequest:
    """Build the judge request from observations and optional viewpoint semantics."""

    _validate_evidence_matches_rubric(rubric, evidence)
    atom_ids = _rubric_atom_ids(rubric)
    user_template = JUDGMENT_USER_TEMPLATE
    if camera_context is not None:
        user_template = user_template.replace(
            "Do not repair, reinterpret, or supplement the observations.",
            "Do not repair or supplement the observed visual facts.",
        )
    return StructuredModelRequest(
        system_prompt=JUDGMENT_SYSTEM_PROMPT,
        user_prompt=(
            (camera_context.judgment_prompt() + "\n\n" if camera_context is not None else "")
            +
            user_template.replace(
                "{rubric_json}",
                json.dumps(
                    _plan_payload_from_rubric(rubric),
                    ensure_ascii=False,
                    indent=2,
                ),
            ).replace(
                "{observations_json}",
                json.dumps(
                    _serialized_observations(evidence),
                    ensure_ascii=False,
                    indent=2,
                ),
            )
        ),
        response_format=_judgment_response_format(atom_ids),
        max_output_tokens=max(1024, 192 * len(atom_ids)),
    )


def validate_judgment_response(
    rubric: RefinementRubric,
    evidence: ValidatedEvidence,
    model_output: Any,
    *,
    camera_context: Optional[CameraRefinementContext] = None,
) -> ValidatedJudgment:
    """Normalize parseable judge JSON into complete rubric-ordered results.

    Only an unusable JSON root or a missing/non-array ``atom_judgments`` value
    is a whole-response failure. Atom-level defects are converted to
    conservative defaults so they cannot create positive evidence.
    """

    _validate_evidence_matches_rubric(rubric, evidence)
    try:
        payload = _parse_strict_json_object(model_output)
    except (TypeError, ValueError) as exc:
        raise UnusableJudgmentResponse(
            "Judgment output must be one standalone JSON object."
        ) from exc

    raw_judgments = payload.get("atom_judgments")
    if not isinstance(raw_judgments, list):
        raise UnusableJudgmentResponse(
            "Judgment output must contain an atom_judgments JSON array."
        )

    expected_ids = _rubric_atom_ids(rubric)
    expected_id_set = set(expected_ids)
    items_by_id: Dict[str, List[Mapping[str, Any]]] = {}
    first_seen_expected_ids: List[str] = []
    normalization_codes: set[str] = set()

    for raw_item in raw_judgments:
        if not isinstance(raw_item, Mapping):
            normalization_codes.add("invalid_entry_ignored")
            continue
        raw_atom_id = raw_item.get("atom_id")
        if not isinstance(raw_atom_id, str) or not raw_atom_id.strip():
            normalization_codes.add("invalid_entry_ignored")
            continue
        atom_id = raw_atom_id.strip()
        if atom_id not in expected_id_set:
            normalization_codes.add("unexpected_atom_ignored")
            continue
        bucket = items_by_id.setdefault(atom_id, [])
        if not bucket:
            first_seen_expected_ids.append(atom_id)
        bucket.append(raw_item)

    expected_present_order = [
        atom_id for atom_id in expected_ids if atom_id in items_by_id
    ]
    if first_seen_expected_ids != expected_present_order:
        normalization_codes.add("atom_order_corrected")

    atom_results: List[RefinementAtomResult] = []
    for observation in evidence.observations:
        atom_id = observation.atom_id
        matching_items = items_by_id.get(atom_id, [])
        if not matching_items:
            normalization_codes.add("missing_atom_defaulted")
            verdict = RubricVerdict.UNKNOWN
            confidence = 0.0
            rationale = _UNKNOWN_JUDGMENT_RATIONALE
        elif len(matching_items) > 1:
            normalization_codes.add("duplicate_atom_defaulted")
            verdict = RubricVerdict.UNKNOWN
            confidence = 0.0
            rationale = _UNKNOWN_JUDGMENT_RATIONALE
        else:
            item = matching_items[0]
            raw_verdict = item.get("verdict")
            try:
                verdict = RubricVerdict(raw_verdict)
            except (TypeError, ValueError):
                normalization_codes.add("invalid_verdict_defaulted")
                verdict = RubricVerdict.UNKNOWN
                confidence = 0.0
                rationale = _UNKNOWN_JUDGMENT_RATIONALE
            else:
                raw_confidence = item.get("confidence")
                if isinstance(raw_confidence, bool) or not isinstance(
                    raw_confidence, (int, float)
                ):
                    normalized_confidence = None
                else:
                    try:
                        normalized_confidence = float(raw_confidence)
                    except (OverflowError, ValueError):
                        normalized_confidence = None
                    if normalized_confidence is not None and (
                        not math.isfinite(normalized_confidence)
                        or not 0.0 <= normalized_confidence <= 1.0
                    ):
                        normalized_confidence = None

                if normalized_confidence is None:
                    normalization_codes.add("invalid_confidence_defaulted")
                    confidence = 0.0
                else:
                    confidence = normalized_confidence

                raw_rationale = item.get("evidence")
                if (
                    not isinstance(raw_rationale, str)
                    or not raw_rationale.strip()
                    or len(raw_rationale.strip()) > MODEL_TEXT_MAX_CHARACTERS
                ):
                    normalization_codes.add("invalid_rationale_defaulted")
                    rationale = _UNKNOWN_RATIONALE
                else:
                    rationale = raw_rationale.strip()

        if (
            camera_context is not None
            and observation.observation.coverage == EvidenceCoverage.NONE
            and verdict != RubricVerdict.UNKNOWN
        ):
            # No relevant view cannot prove presence or absence. In particular,
            # a negated atom must not earn credit from an unobserved region.
            normalization_codes.add("no_camera_coverage_defaulted")
            verdict = RubricVerdict.UNKNOWN
            confidence = 0.0
            rationale = (
                "The selected camera provides no relevant coverage for this "
                "condition, so its presence or absence cannot be established."
            )

        atom_results.append(
            RefinementAtomResult(
                atom_id=atom_id,
                observation=observation.observation,
                judgment=RefinementAtomJudgment(
                    verdict=verdict,
                    confidence=confidence,
                    rationale=rationale,
                ),
            )
        )

    raw_overall_note = payload.get("overall_note")
    if (
        not isinstance(raw_overall_note, str)
        or not raw_overall_note.strip()
        or len(raw_overall_note.strip()) > 300
    ):
        normalization_codes.add("invalid_overall_note_defaulted")
        overall_note = _UNKNOWN_OVERALL_NOTE
    else:
        overall_note = raw_overall_note.strip()

    return ValidatedJudgment(
        atom_results=tuple(atom_results),
        overall_note=overall_note,
        normalization_codes=tuple(sorted(normalization_codes)),
    )


def compute_verdict_counts(
    atom_results: Sequence[RefinementAtomResult],
) -> RefinementVerdictCounts:
    """Count contract verdicts after checking atom IDs are unique."""

    if not atom_results:
        raise ValueError("At least one atom result is required for scoring.")
    atom_ids = [item.atom_id for item in atom_results]
    if len(atom_ids) != len(set(atom_ids)):
        raise ValueError("Atom result IDs must be unique.")
    met = sum(item.judgment.verdict == RubricVerdict.MET for item in atom_results)
    not_met = sum(
        item.judgment.verdict == RubricVerdict.NOT_MET for item in atom_results
    )
    unknown = sum(
        item.judgment.verdict == RubricVerdict.UNKNOWN for item in atom_results
    )
    return RefinementVerdictCounts(
        met=met,
        not_met=not_met,
        unknown=unknown,
        total=len(atom_results),
    )


def compute_refinement_score(counts: RefinementVerdictCounts) -> float:
    """Return the legacy conjunction-only ``met / total`` soft score."""

    if counts.total < 1:
        raise ValueError("A positive verdict count total is required for scoring.")
    return counts.met / counts.total


def _score_normalized_logic(
    normalized: _NormalizedLogic,
    verdicts: Mapping[str, RubricVerdict],
) -> float:
    """Score the best minimal sufficient alternative once per unique atom.

    A positive literal receives credit only from ``met``; a negated literal
    receives credit only from affirmative ``not_met``. Unknown never proves a
    fact or its absence. Averaging within each prime implicant preserves the
    legacy conjunction score, while taking the best complete alternative
    preserves full-credit OR semantics. Canonical prime implicants make this
    score invariant to equivalent factoring, distribution, and repeated IDs.
    """

    if not normalized.alternatives:
        return 0.0

    alternative_scores = []
    for alternative in normalized.alternatives:
        if not alternative:
            alternative_scores.append(1.0)
            continue
        credits = []
        for literal in alternative:
            verdict = verdicts[literal.atom_id]
            satisfied = (
                verdict == RubricVerdict.NOT_MET
                if literal.negated
                else verdict == RubricVerdict.MET
            )
            credits.append(1.0 if satisfied else 0.0)
        alternative_scores.append(sum(credits) / len(credits))
    return max(alternative_scores)


def score_atom_results(
    rubric: RefinementRubric,
    atom_results: Sequence[RefinementAtomResult],
) -> AtomScore:
    """Validate alignment and compute raw counts plus a logic-aware score."""

    expected_ids = _rubric_atom_ids(rubric)
    observed_ids = tuple(item.atom_id for item in atom_results)
    if observed_ids != expected_ids:
        raise ValueError(
            f"Atom result order must match rubric order: "
            f"{observed_ids} != {expected_ids}."
        )
    counts = compute_verdict_counts(atom_results)
    normalized = _normalize_logic(rubric.logic, expected_ids)
    verdicts = {item.atom_id: item.judgment.verdict for item in atom_results}
    return AtomScore(
        counts=counts,
        score=_score_normalized_logic(normalized, verdicts),
    )


def refinement_score_definition() -> RefinementScoreDefinition:
    """Return the public range and direction of logic-expression scores."""

    return RefinementScoreDefinition(
        name=SCORE_NAME,
        minimum=0.0,
        maximum=1.0,
        higher_is_better=True,
    )


def order_candidates(
    rubric: RefinementRubric,
    candidates: Sequence[CandidateAssessment],
) -> List[RefinementRankingItem]:
    """Score and deterministically order one frozen fast-search candidate set."""

    if not candidates:
        return []
    document_ids = [candidate.document_id for candidate in candidates]
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Candidate document IDs must be unique.")
    coarse_ranks = sorted(candidate.coarse_rank for candidate in candidates)
    if coarse_ranks != list(range(1, len(candidates) + 1)):
        raise ValueError(
            "Candidate coarse ranks must be contiguous from 1 to candidate count."
        )

    successful: List[Tuple[CandidateAssessment, AtomScore]] = []
    failed: List[CandidateAssessment] = []
    for candidate in candidates:
        if candidate.atom_results is None:
            failed.append(candidate)
            continue
        successful.append(
            (
                candidate,
                score_atom_results(rubric, candidate.atom_results),
            )
        )

    successful.sort(
        key=lambda item: (
            -item[1].score,
            item[0].coarse_rank,
            item[0].document_id,
        )
    )
    failed.sort(key=lambda item: (item.coarse_rank, item.document_id))

    ranking: List[RefinementRankingItem] = []
    for refined_rank, (candidate, score) in enumerate(successful, start=1):
        ranking.append(
            RefinementRankingItem(
                document_id=candidate.document_id,
                state=RefinementCandidateState.SUCCEEDED,
                coarse_rank=candidate.coarse_rank,
                coarse_score=candidate.coarse_score,
                output_rank=refined_rank,
                refined_rank=refined_rank,
                refinement_score=score.score,
                counts=score.counts,
                detail_path=candidate.detail_path,
            )
        )

    failed_offset = len(successful)
    for failed_index, candidate in enumerate(failed, start=1):
        ranking.append(
            RefinementRankingItem(
                document_id=candidate.document_id,
                state=RefinementCandidateState.FAILED,
                coarse_rank=candidate.coarse_rank,
                coarse_score=candidate.coarse_score,
                output_rank=failed_offset + failed_index,
                detail_path=candidate.detail_path,
                issue=candidate.issue,
            )
        )
    return ranking


__all__ = [
    "ALGORITHM_REVISION",
    "MODEL_TEXT_MAX_CHARACTERS",
    "SCORE_NAME",
    "AtomScore",
    "AtomicObservation",
    "CandidateAssessment",
    "StructuredModelRequest",
    "ValidatedEvidence",
    "ValidatedJudgment",
    "UnusableJudgmentResponse",
    "build_evidence_request",
    "build_judgment_request",
    "build_rubric_plan_request",
    "build_rubric_review_request",
    "compute_refinement_score",
    "compute_verdict_counts",
    "order_candidates",
    "refinement_score_definition",
    "score_atom_results",
    "validate_evidence_response",
    "validate_judgment_response",
    "validate_rubric_plan",
]
