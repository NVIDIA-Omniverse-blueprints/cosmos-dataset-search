# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validated adaptive reasoning settings, frozen with each request."""

import math
import os
import re
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class AdaptiveReasoningSettings:
    """Keep reasoning budgets distinct from the total completion allowance."""

    max_output_tokens: int = 65536
    planner_thinking_tokens: int = 15360
    reranker_thinking_tokens: int = 15360
    visual_thinking_tokens: int = 15360
    judge_thinking_tokens: int = 8192
    thinking_backend: str = "vllm"
    native_thinking_budget_enabled: bool = False
    planner_reasoning_mode: str = "auto"
    visual_reasoning_mode: str = "auto"
    reranker_reasoning_mode: str = "auto"
    judge_reasoning_mode: str = "auto"
    temperature: float = 0.6
    qwen_temperature: float = 1.0
    top_p: float = 0.95
    repetition_penalty: float = 1.05
    presence_penalty: float = 0.3
    seed: int = 1729

    def __post_init__(self):
        if type(self.native_thinking_budget_enabled) is not bool:
            raise ValueError(
                "ADAPTIVE_NATIVE_THINKING_BUDGET_ENABLED must be true or false"
            )
        for name in (
            "max_output_tokens",
            "planner_thinking_tokens",
            "reranker_thinking_tokens",
            "judge_thinking_tokens",
            "visual_thinking_tokens",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"ADAPTIVE_{name.upper()} must be a positive integer")
        if (
            max(
                self.planner_thinking_tokens,
                self.reranker_thinking_tokens,
                self.judge_thinking_tokens,
                self.visual_thinking_tokens,
            )
            >= self.max_output_tokens
        ):
            raise ValueError(
                "Adaptive thinking budgets must be below ADAPTIVE_MAX_OUTPUT_TOKENS to leave room for the answer"
            )
        if self.thinking_backend not in {"sglang", "vllm"}:
            raise ValueError("ADAPTIVE_THINKING_BACKEND must be sglang or vllm")
        for role in ("planner", "visual", "reranker", "judge"):
            allowed = {"auto", "qwen", "off"}
            if role == "visual":
                allowed.add("native")
            if getattr(self, role + "_reasoning_mode") not in allowed:
                raise ValueError(f"Invalid ADAPTIVE_{role.upper()}_REASONING_MODE")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("ADAPTIVE_SEED must be a nonnegative integer")
        for name, low, high in (
            ("temperature", 0, 2),
            ("qwen_temperature", 0, 2),
            ("top_p", 0, 1),
            ("repetition_penalty", 0, 2),
            ("presence_penalty", -2, 2),
        ):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError(f"Invalid ADAPTIVE_{name.upper()}")
        if self.top_p == 0 or self.repetition_penalty == 0:
            raise ValueError("Adaptive top_p and repetition_penalty must be positive")

    @classmethod
    def from_env(cls):
        values = {}
        for item in fields(cls):
            key = "ADAPTIVE_" + item.name.upper()
            try:
                raw = os.getenv(key, item.default)
                if item.type is bool:
                    normalized = str(raw).strip().lower() or "false"
                    if normalized not in {"true", "false"}:
                        raise ValueError("Expected true or false")
                    values[item.name] = normalized == "true"
                else:
                    values[item.name] = item.type(raw)
            except (TypeError, ValueError):
                raise ValueError(f"Invalid {key}") from None
        return cls(**values)

    def sampling(self, *, qwen=False):
        values = {
            name: getattr(self, name)
            for name in (
                "temperature",
                "top_p",
                "repetition_penalty",
                "presence_penalty",
                "seed",
            )
        }

        if qwen:
            values["temperature"] = self.qwen_temperature
        return values

    def mode_for(self, role, model):
        """Resolve only vetted automatic families; aliases require explicit capability."""
        mode = getattr(self, role + "_reasoning_mode")
        if mode != "auto":
            return mode
        name = model.lower().rsplit("/", 1)[-1]
        if "qwen" in model.lower():
            # Production presets use these thinking-capable families. Instruct,
            # older Qwen and arbitrary aliases must be configured deliberately.
            if re.match(r"qwen3\.(5|8)(?:-|$)", name) and "instruct" not in name:
                return "qwen"
            raise ValueError(
                f"Unknown Qwen reasoning capability for {role}; set "
                f"ADAPTIVE_{role.upper()}_REASONING_MODE=qwen for a verified thinking "
                "model or off for a non-thinking model"
            )
        if role == "visual" and any(n in name for n in ("cosmos3", "nemotron")):
            return "native"
        return "off"


def validate_reasoning_startup(*, resolve_models=True):
    """Validate settings and optionally resolve roles without making inference calls."""
    policy = AdaptiveReasoningSettings.from_env()
    if not resolve_models:
        return {}
    from ..common.refinement_contract import QueryConditionedRubricRefinementOptions
    from ..common.refinement_runtime import (
        get_refinement_runner_mode,
        resolve_refinement_models,
    )

    model_keys = {
        "planner": ("REFINEMENT_PLANNER_MODEL", "rubric_planner"),
        "visual": ("REFINEMENT_VLM_MODEL", "evidence_captioner"),
        "reranker": ("REFINEMENT_JUDGE_MODEL", "rubric_judge"),
        "judge": ("ADAPTIVE_JUDGE_MODEL", None),
    }
    resolved = {}
    if get_refinement_runner_mode() in {"hosted_openai", "openai_compatible"}:
        resolved = resolve_refinement_models(QueryConditionedRubricRefinementOptions())
    modes = {}
    for role, (env_key, registry_key) in model_keys.items():
        model = (
            resolved[registry_key].model_id
            if registry_key in resolved
            else os.getenv(env_key, "").strip()
        )
        if not model:
            continue  # Ordinary API deployments need not configure adaptive models.
        provider = os.getenv(f"ADAPTIVE_{role.upper()}_PROVIDER", "auto")
        if provider not in {"auto", "astra", "openai-compatible"}:
            raise ValueError(f"Invalid ADAPTIVE_{role.upper()}_PROVIDER")
        astra = provider == "astra" or (
            provider == "auto" and model.rsplit("/", 1)[-1] == "gpt-6-astra"
        )
        modes[role] = "astra" if astra else policy.mode_for(role, model)
    return modes
