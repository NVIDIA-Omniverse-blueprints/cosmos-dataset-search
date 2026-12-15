# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated, collection-local camera layouts shared by ingestion and search."""

import hashlib
import json
import math
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import yaml
from pydantic import BaseModel, Field, root_validator, validator

PROFILES_DIR = Path(__file__).with_name("multicamera_profiles")
MULTICAMERA_PIPELINE = "cosmos_multicam_video_search_milvus"
MULTICAMERA_REFINEMENT_REVISION = "query-conditioned-rubric/multicamera/2026-10-30.v3"

STORAGE_FIELDS = frozenset({"id", "embedding", "content"})


@lru_cache(maxsize=1)
def _default_prompts() -> Dict[str, str]:
    with (PROFILES_DIR / "prompts.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


class CameraView(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    description: str = Field(min_length=1, max_length=2000)
    position: str = Field(min_length=1, max_length=200)
    fov_degrees: Optional[float] = Field(default=None, gt=0, le=360)

    class Config:
        extra = "forbid"

    @validator("name")
    def unambiguous_name(cls, value):
        if "__" in value:
            raise ValueError(
                "Camera names must not contain the document ID separator '__'."
            )
        return value

    @validator("description", "position")
    def nonblank_text(cls, value):
        if not value.strip():
            raise ValueError("Camera descriptions and positions must not be blank.")
        return value.strip()

    @validator("fov_degrees", pre=True)
    def numeric_fov(cls, value):
        if isinstance(value, bool):
            raise ValueError("fov_degrees must be a number, not a boolean.")
        return value


class CameraAdvisorConfig(BaseModel):
    enabled: bool = True
    default_guidance: str = Field(
        default="", max_length=4000,
        description="Collection-specific viewpoint convention for otherwise ambiguous queries.",
    )
    view_selection: Literal["relevant", "all"] = Field(
        default="relevant",
        description=(
            "Search positive-weight cameras, or retain all views for soft boosts only. "
            "All-zero weights search all views."
        ),
    )
    system_prompt: str = Field(
        default_factory=lambda: _default_prompts()["advisor_system"],
        min_length=1,
        max_length=16000,
    )
    user_prompt: str = Field(
        default_factory=lambda: _default_prompts()["advisor_user"],
        min_length=1,
        max_length=32000,
    )

    class Config:
        extra = "forbid"

    @validator("user_prompt")
    def valid_template(cls, value):
        variables = set()
        for match in Template.pattern.finditer(value):
            if match.group("invalid") is not None:
                raise ValueError(
                    "Invalid advisor template; use $$ for a literal dollar sign."
                )
            name = match.group("named") or match.group("braced")
            if name:
                variables.add(name)
        if not {"query", "camera_layout"}.issubset(variables):
            raise ValueError("Advisor prompt must contain $query and $camera_layout.")
        if variables - {"query", "camera_layout", "reference_frame"}:
            raise ValueError("Unknown advisor prompt variable.")
        return value


class CameraCoverage(BaseModel):
    """One region/phase to inspect, with interchangeable camera coverage."""

    requirement: str = Field(min_length=1, max_length=300)
    cameras: List[str] = Field(max_length=64)

    class Config:
        extra = "forbid"

    @validator("requirement")
    def nonblank_requirement(cls, value):
        value = " ".join(value.split())
        if not value:
            raise ValueError("Coverage requirements must not be blank.")
        return value


class CameraAdvice(BaseModel):
    """The camera recommendation for one search, including explicit fallbacks."""

    status: Literal["ready", "unavailable", "disabled", "not_requested", "no_matching_view"]
    source: Literal["advisor", "user"] = "advisor"
    weights: Dict[str, float] = Field(default_factory=dict)
    rationale: str = Field(min_length=1, max_length=2000)
    guidance: Optional[str] = Field(default=None, max_length=4000)
    default_guidance: str = Field(default="", max_length=4000)
    coverage: List[CameraCoverage] = Field(default_factory=list, max_length=64)

    class Config:
        extra = "forbid"


class CameraRerankerConfig(BaseModel):
    """Editable camera instructions for planning, evidence and judgment."""

    planner_prompt: str = Field(
        default_factory=lambda: _default_prompts()["reranker_planner"],
        min_length=1,
        max_length=16000,
    )
    evidence_prompt: str = Field(
        default_factory=lambda: _default_prompts()["reranker_evidence"],
        min_length=1,
        max_length=16000,
    )
    judgment_prompt: str = Field(
        default_factory=lambda: _default_prompts()["reranker_judgment"],
        min_length=1,
        max_length=16000,
    )
    bundle_planner_prompt: str = Field(
        default_factory=lambda: _default_prompts()["reranker_bundle_planner"],
        min_length=1, max_length=16000,
    )
    bundle_evidence_prompt: str = Field(
        default_factory=lambda: _default_prompts()["reranker_bundle_evidence"],
        min_length=1, max_length=16000,
    )
    bundle_judgment_prompt: str = Field(
        default_factory=lambda: _default_prompts()["reranker_bundle_judgment"],
        min_length=1, max_length=16000,
    )

    class Config:
        extra = "forbid"

    @validator("planner_prompt", "evidence_prompt", "judgment_prompt", "bundle_planner_prompt", "bundle_evidence_prompt", "bundle_judgment_prompt")
    def selected_camera_template(cls, value):
        variables = set()
        for match in Template.pattern.finditer(value):
            if match.group("invalid") is not None:
                raise ValueError(
                    "Invalid reranker template; use $$ for a literal dollar sign."
                )
            name = match.group("named") or match.group("braced")
            if name:
                variables.add(name)
        if variables != {"camera_context"}:
            raise ValueError(
                "Camera reranker prompts must contain $camera_context and no other variables."
            )
        return value


class CameraBundleConfig(BaseModel):
    """Bounded view selection and the dataset's declared shared clock."""

    enabled: bool = True
    max_views: int = Field(default=8, ge=1, le=64)
    time_alignment: Literal["unknown", "clip_relative", "source_frame_index"] = "unknown"
    offset_field: Optional[str] = None
    frame_index_field: str = "source_first_frame_index"
    fps_field: str = "playback_fps"

    class Config:
        extra = "forbid"

    @validator("offset_field", "frame_index_field", "fps_field")
    def metadata_field(cls, value):
        if value is not None and not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", value
        ):
            raise ValueError("Timeline fields must be metadata paths.")
        return value


class CameraViewTimeline(BaseModel):
    camera_view: str
    offset_seconds: Optional[float] = None

    class Config:
        extra = "forbid"

    @validator("offset_seconds", pre=True)
    def finite_offset(cls, value):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
            raise ValueError("Camera time offsets must be finite.")
        return value


class MultiCameraConfig(BaseModel):
    version: Literal[1] = 1
    reference_frame: str = Field(min_length=1, max_length=2000)
    clip_id_field: str = "clip_id"
    camera_view_field: str = "camera_view"
    cameras: List[CameraView] = Field(min_length=1, max_length=64)
    advisor: CameraAdvisorConfig = Field(default_factory=CameraAdvisorConfig)
    reranker: CameraRerankerConfig = Field(default_factory=CameraRerankerConfig)
    view_bundle: CameraBundleConfig = Field(default_factory=CameraBundleConfig)

    class Config:
        extra = "forbid"

    @validator("version", pre=True)
    def integer_version(cls, value):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("version must be the integer 1.")
        return value

    @validator("reference_frame")
    def nonblank_reference(cls, value):
        if not value.strip():
            raise ValueError(
                "reference_frame must describe the dataset's coordinate frame."
            )
        return value.strip()

    @validator("clip_id_field", "camera_view_field")
    def metadata_path(cls, value):
        if not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", value
        ):
            raise ValueError(
                "Metadata fields must be field names or dotted object paths."
            )
        if value.split(".", 1)[0] in STORAGE_FIELDS:
            raise ValueError(
                "Identity mappings cannot use reserved storage fields id, embedding or content. "
                "Place source fields under a metadata object, for example source.id."
            )
        return value

    @root_validator(skip_on_failure=True)
    def consistent_layout(cls, values):
        names = [camera.name for camera in values["cameras"]]
        if len(set(names)) != len(names):
            raise ValueError("Camera names must be unique within a collection.")
        if values["clip_id_field"] == values["camera_view_field"]:
            raise ValueError("Clip identity and camera view must use different fields.")
        clip_path = values["clip_id_field"]
        camera_path = values["camera_view_field"]
        if clip_path.startswith(camera_path + ".") or camera_path.startswith(
            clip_path + "."
        ):
            raise ValueError(
                "Clip identity and camera view paths must not contain one another. "
                "Each path must resolve to its own scalar value."
            )
        canonical_fields = {
            "clip_id",
            "camera_view",
            "camera_caption",
            "camera_position",
            "camera_reference_frame",
            "camera_fov",
        }
        for setting, canonical in (
            ("clip_id_field", "clip_id"),
            ("camera_view_field", "camera_view"),
        ):
            path = values[setting]
            if path.split(".", 1)[0] in canonical_fields and path != canonical:
                raise ValueError(
                    f"{setting} must use {canonical!r} or an input path outside "
                    "the canonical camera metadata fields. Normalization replaces "
                    "those fields, including any nested input values."
                )
        return values

    @property
    def camera_names(self) -> List[str]:
        return [camera.name for camera in self.cameras]

    def camera(self, name: str) -> CameraView:
        for camera in self.cameras:
            if camera.name == name:
                return camera
        raise ValueError(
            f"Unknown camera_view {name!r}; expected one of {self.camera_names}."
        )

    def advisor_prompt(self, query: str) -> str:
        return Template(self.advisor.user_prompt).substitute(
            query=query,
            reference_frame=self.reference_frame,
            camera_layout=json.dumps([camera.model_dump() for camera in self.cameras]),
        )

    def weights_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                name: {"type": "number", "minimum": 0, "maximum": 1}
                for name in self.camera_names
            },
            "required": self.camera_names,
            "additionalProperties": False,
        }

    def advice_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "rationale": {"type": "string", "maxLength": 1000},
                "weights": self.weights_schema(),
                "coverage": {
                    "type": "array", "maxItems": 64,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "properties": {
                            "requirement": {"type": "string", "minLength": 1, "maxLength": 300},
                            "cameras": {"type": "array", "maxItems": 64, "items": {
                                "type": "string", "enum": self.camera_names,
                            }},
                        },
                        "required": ["requirement", "cameras"],
                    },
                },
            },
            "required": ["rationale", "weights", "coverage"],
            "additionalProperties": False,
        }


class CameraPriority(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    weight: float = Field(ge=0, le=1)

    class Config:
        extra = "forbid"


def select_camera_views(
    available: Sequence[str], winner: str, advice: Optional[CameraAdvice], limit: int,
) -> Tuple[List[str], List[str], str]:
    """Keep the winner, then cover missing regions with as few extra views as possible.

    This uses declared coverage, never claims to detect an event in the footage.
    Caller order is descending priority; advice orders equivalent alternatives.
    """
    ordered = list(dict.fromkeys([winner, *available]))
    coverage = advice.coverage if advice else []
    if not coverage:
        return ordered[:limit], [], "No coverage plan; retained eligible views within the configured limit."
    selected = [winner]
    # Prefer the strongest declared coverage of each region before minimizing
    # redundancy. A lower-priority diagonal must not displace two primary views
    # merely because the advisor lists it as covering both regions.
    choices = {}
    for index, group in enumerate(coverage):
        candidates = [name for name in ordered if name in group.cameras]
        highest = max((advice.weights.get(name, 0.0) for name in candidates), default=0.0)
        choices[index] = {name for name in candidates if advice.weights.get(name, 0.0) == highest}
    uncovered = [index for index, group in enumerate(coverage) if winner not in group.cameras]
    while uncovered and len(selected) < limit:
        remaining = [name for name in ordered if name not in selected]
        if not remaining:
            break
        def preference(name):
            covered = [index for index in uncovered if name in choices[index]]
            return len(covered), -min((coverage[index].cameras.index(name) for index in covered), default=64)

        best = max(remaining, key=preference)
        if not any(best in choices[index] for index in uncovered):
            break
        selected.append(best)
        uncovered = [index for index in uncovered if best not in choices[index]]
    gaps = [coverage[index].requirement for index in uncovered]
    rationale = "Best match plus complementary views for the requested regions and event phases."
    if gaps:
        rationale += " Some coverage is unavailable or excluded by the view limit or filters."
    return selected, gaps, rationale


class CameraRefinementContext(BaseModel):
    """Frozen camera semantics and policy; excludes retrieval and media fields."""

    reference_frame: str = Field(min_length=1, max_length=2000)
    camera: CameraView
    reranker: CameraRerankerConfig
    query: Optional[str] = Field(default=None, max_length=16000)
    query_guidance: Optional[str] = Field(default=None, max_length=4000)
    default_guidance: str = Field(default="", max_length=4000)
    advisor_rationale: Optional[str] = Field(default=None, max_length=2000)
    advisor_status: Optional[Literal["ready", "unavailable", "disabled", "not_requested", "no_matching_view"]] = None
    priority_source: Literal["advisor", "user"] = "advisor"
    retrieval_priority: Optional[float] = Field(default=None, ge=0, le=1)
    camera_priorities: List[CameraPriority] = Field(default_factory=list, max_length=64)
    views: List[CameraView] = Field(default_factory=list, max_length=64)
    view_timelines: List[CameraViewTimeline] = Field(default_factory=list, max_length=64)
    time_alignment: Literal["unknown", "clip_relative", "source_frame_index"] = "unknown"
    omitted_views: List[str] = Field(default_factory=list, max_length=64)
    coverage_gaps: List[str] = Field(default_factory=list, max_length=64)

    class Config:
        extra = "forbid"

    def evidence_prompt(self) -> str:
        if len(self.views) > 1:
            return self._render(self.reranker.bundle_evidence_prompt)
        return self._render(self.reranker.evidence_prompt)

    def judgment_prompt(self) -> str:
        if len(self.views) > 1:
            return self._render(self.reranker.bundle_judgment_prompt)
        return self._render(self.reranker.judgment_prompt)

    def intent(self) -> Dict[str, Any]:
        return {
            **({"query": self.query} if self.query is not None else {}),
            "query_guidance": self.query_guidance,
            "default_guidance": self.default_guidance,
        }

    def _render(self, prompt: str) -> str:
        return Template(prompt).substitute(
            camera_context=json.dumps(
                {
                    "reference_frame": self.reference_frame,
                    "camera": self.camera.model_dump(),
                    "views": [view.model_dump() for view in self.views],
                    "view_timelines": [view.model_dump() for view in self.view_timelines],
                    "time_alignment": self.time_alignment,
                    "omitted_views": self.omitted_views,
                    "coverage_gaps": self.coverage_gaps,
                    "camera_intent": self.intent(),
                },
                ensure_ascii=False,
            )
        )


def camera_planner_prompt(contexts: Sequence[CameraRefinementContext]) -> str:
    """Render frozen geometry and query intent without relevance judgments."""
    groups: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = {}
    for context in contexts:
        prompt = context.reranker.bundle_planner_prompt if len(context.views) > 1 else context.reranker.planner_prompt
        key = (prompt, context.reference_frame, json.dumps(context.intent(), sort_keys=True))
        for view in context.views or [context.camera]:
            groups.setdefault(key, {})[view.name] = view.model_dump()
    return "\n\n".join(
        Template(prompt).substitute(
            camera_context=json.dumps(
                {"reference_frame": reference_frame, "cameras": list(cameras.values()),
                 "camera_intent": json.loads(intent)},
                ensure_ascii=False,
            ),
        )
        for (prompt, reference_frame, intent), cameras in groups.items()
    )


def camera_view_timeline(metadata: Mapping[str, Any], config: MultiCameraConfig) -> CameraViewTimeline:
    """Resolve a view's clip-relative zero into the explicitly declared clock."""
    setting = config.view_bundle
    offset = None
    try:
        if setting.time_alignment == "source_frame_index":
            index = _metadata_value(metadata, setting.frame_index_field)
            fps = _metadata_value(metadata, setting.fps_field)
            if isinstance(index, bool) or isinstance(fps, bool):
                raise ValueError("Invalid camera timing.")
            if not isinstance(index, (int, float)) or not isinstance(fps, (int, float)) or not math.isfinite(index) or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid camera timing.")
            offset = index / fps
        elif setting.time_alignment == "clip_relative":
            offset = _metadata_value(metadata, setting.offset_field) if setting.offset_field else 0.0
            if isinstance(offset, bool) or not isinstance(offset, (int, float)):
                raise ValueError("Invalid camera timing.")
        if offset is not None and not math.isfinite(offset):
            offset = None
    except ValueError:
        offset = None
    return CameraViewTimeline(camera_view=metadata["camera_view"], offset_seconds=offset)


def camera_refinement_context(
    config: MultiCameraConfig, camera_view: str, advice: Optional[CameraAdvice] = None,
) -> CameraRefinementContext:
    return CameraRefinementContext(
        reference_frame=config.reference_frame,
        camera=config.camera(camera_view),
        reranker=config.reranker,
        query_guidance=advice.guidance if advice else None,
        default_guidance=advice.default_guidance if advice else config.advisor.default_guidance,
        advisor_rationale=advice.rationale if advice else None,
        advisor_status=advice.status if advice else None,
        priority_source=advice.source if advice else "advisor",
        retrieval_priority=advice.weights.get(camera_view) if advice else None,
        camera_priorities=[CameraPriority(name=name, weight=weight) for name, weight in advice.weights.items()] if advice else [],
    )


def legacy_physicalai_config() -> MultiCameraConfig:
    """Compatibility for existing collections, never a default for new ones."""
    with (PROFILES_DIR / "physicalai.yaml").open(encoding="utf-8") as stream:
        return MultiCameraConfig.model_validate(yaml.safe_load(stream))


def get_multicamera_config(collection: Any) -> Optional[MultiCameraConfig]:
    if collection.pipeline != MULTICAMERA_PIPELINE:
        return None
    configured = (collection.init_params or {}).get("multicamera")
    if configured is not None:
        return MultiCameraConfig.model_validate(configured)
    return legacy_physicalai_config()


def _metadata_value(metadata: Mapping[str, Any], path: str) -> Any:
    value: Any = metadata
    for name in path.split("."):
        if not isinstance(value, Mapping) or name not in value:
            raise ValueError(
                f"Multicamera document is missing metadata field {path!r}."
            )
        value = value[name]
    return value


def multicamera_document_id(clip_id: str, camera_view: str) -> str:
    composite = f"{clip_id}__{camera_view}"
    if (
        re.fullmatch(r"[A-Za-z0-9_-]{1,100}", composite)
        and not clip_id.endswith("_")
        and not camera_view.startswith("_")
    ):
        return composite
    identity = json.dumps([clip_id, camera_view], ensure_ascii=False).encode("utf-8")
    return "mc_" + hashlib.sha256(identity).hexdigest()


def normalize_camera_metadata(
    metadata: Mapping[str, Any],
    config: MultiCameraConfig,
    *,
    canonical: bool = False,
) -> Dict[str, Any]:
    """Validate identity and attach authoritative camera descriptors.

    Bulk Parquet uses canonical field names; document ingestion accepts the
    configured input names, including nested objects. Extra metadata survives.
    """
    if STORAGE_FIELDS.intersection(metadata):
        raise ValueError(
            "Multicamera metadata cannot overwrite storage fields id, embedding or content. "
            "Place original source fields under a metadata object such as source."
        )
    clip_id = _metadata_value(
        metadata, "clip_id" if canonical else config.clip_id_field
    )
    camera_view = _metadata_value(
        metadata, "camera_view" if canonical else config.camera_view_field
    )
    if isinstance(clip_id, int) and not isinstance(clip_id, bool):
        clip_id = str(clip_id)
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise ValueError(
            "Multicamera clip identity must be a non-empty string or integer."
        )
    if not isinstance(camera_view, str):
        raise ValueError("Multicamera camera view must be a string.")
    camera = config.camera(camera_view)
    result = deepcopy(dict(metadata))
    result.update(
        clip_id=clip_id,
        camera_view=camera.name,
        camera_caption=camera.description,
        camera_position=camera.position,
        camera_reference_frame=config.reference_frame,
    )
    if camera.fov_degrees is None:
        result.pop("camera_fov", None)
    else:
        result["camera_fov"] = camera.fov_degrees
    return result
