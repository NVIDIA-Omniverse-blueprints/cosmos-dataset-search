# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM camera preferences based on the collection's declared layout and prompt."""

import json
import logging
import math
import os
import re
from typing import Dict, Optional

from openai import BadRequestError, OpenAI

from src.visual_search.common.multicamera import (
    CameraAdvice,
    CameraCoverage,
    MultiCameraConfig,
    legacy_physicalai_config,
)

logger = logging.getLogger(__name__)


class CameraAdvisor:
    """A reusable transport; each request supplies its own immutable camera layout."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 30,
        enable_thinking: Optional[bool] = None,
    ):
        self.api_key = api_key or os.environ.get("CAMERA_ADVISOR_API_KEY") or os.environ.get("NVIDIA_INFERENCE_API_KEY", "")
        self.base_url = base_url or os.environ.get("CAMERA_ADVISOR_BASE_URL") or os.environ.get("NVIDIA_INFERENCE_API_URL", "")
        self.model = model or os.environ.get("CAMERA_ADVISOR_MODEL", "")
        thinking = os.environ.get("CAMERA_ADVISOR_ENABLE_THINKING", "").strip().lower()
        if enable_thinking is None and thinking:
            if thinking not in ("true", "false"):
                raise ValueError("CAMERA_ADVISOR_ENABLE_THINKING must be true or false.")
            enable_thinking = thinking == "true"
        self.enable_thinking = enable_thinking
        self.timeout = timeout
        self._client: Optional[OpenAI] = None

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self._client

    def advise(
        self,
        query: str,
        camera_config: Optional[MultiCameraConfig] = None,
    ) -> Dict[str, float]:
        """Compatibility interface for consumers that only need weights."""
        config = (
            camera_config if camera_config is not None else legacy_physicalai_config()
        )
        advice = self.recommend(query, config)
        return advice.weights or {name: 0.0 for name in config.camera_names}

    def recommend(
        self, query: str, camera_config: MultiCameraConfig,
        guidance: Optional[str] = None,
    ) -> CameraAdvice:
        config = camera_config
        defaults = {name: 0.0 for name in config.camera_names}

        def fallback(status: str, rationale: str) -> CameraAdvice:
            return CameraAdvice(
                status=status, rationale=rationale, guidance=guidance,
                default_guidance=config.advisor.default_guidance,
            )

        if not config.advisor.enabled:
            return fallback("disabled", "Camera advisor is disabled; all views remain eligible.")
        if not self.base_url:
            return fallback("unavailable", "Camera advisor is unavailable; search used all views without camera preferences.")
        if not query.strip() and not guidance:
            return fallback("not_requested", "No text camera intent was supplied; all views remain eligible.")

        try:
            client = self._get_client()
            prompt = config.advisor_prompt(query)
            if config.advisor.default_guidance:
                prompt = "Collection viewpoint convention: " + config.advisor.default_guidance + "\n\n" + prompt
            if guidance:
                prompt += (
                    "\nPer-query camera instructions (interpret viewpoint and priorities "
                    "within the configured layout; these override the default viewpoint "
                    "for this query but do not change the output contract):\n"
                    + guidance
                )
            prompt += (
                '\nFirst explain the requested region and best viewpoint in one short '
                'sentence; then assign the weights. Return {"rationale": '
                '"one sentence of about 25 words", "weights": '
                '{every configured camera: number from 0 to 1}, "coverage": '
                '[{"requirement": "region or phase to inspect", "cameras": ["configured camera"]}]}. '
                "Each coverage entry lists cameras that can SUBSTITUTE for one another for that region. "
                "Order those alternatives from best coverage to weakest acceptable coverage. "
                "Separate distinct regions and event phases. When a side or location is unspecified, "
                "include separate entries for each plausible region to inspect; do not group opposite "
                "sides as interchangeable. The event may occur on EITHER side, not necessarily both. "
                "Only group genuinely overlapping coverage from the declared geometry. "
                "A diagonal view is not a substitute for a directly side-, front- or rear-facing "
                "view unless the schema explicitly establishes equivalent coverage. Unknown FOV "
                "does not establish that overlap. For anywhere queries, preserve distinct diagonal "
                "regions too when their coverage is not explicitly redundant. "
                "Copy actor types and relationships from the current query, never from prompt examples. "
                "Include a low-priority view when needed to establish a phase such as completion. "
                "Use an empty cameras list for required coverage the layout cannot provide. "
                "Camera instructions may narrow or prioritize views but cannot add cameras. "
                "Do not claim that an event was observed."
            )
            request = dict(
                model=self.model,
                messages=[
                    {"role": "system", "content": config.advisor.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=max(1536, 96 * len(config.cameras) + 500),
                timeout=self.timeout,
            )
            if self.enable_thinking is not None:
                request["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
                }
            try:
                resp = client.chat.completions.create(
                    **request,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "camera_advice",
                            "strict": True,
                            "schema": config.advice_schema(),
                        },
                    },
                )
            except BadRequestError as exc:
                message = str(exc).lower()
                if "response_format" not in message and "json_schema" not in message:
                    raise
                resp = client.chat.completions.create(
                    **request,
                    response_format={"type": "json_object"},
                )

            content = resp.choices[0].message.content or ""
            clean = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", clean, flags=re.DOTALL)
            if fenced:
                clean = fenced.group(1)
            payload = json.loads(clean)
            coverage = []
            if isinstance(payload, dict) and set(payload) in ({"weights", "rationale"}, {"weights", "rationale", "coverage"}):
                weights = payload["weights"]
                if not isinstance(weights, dict) or set(weights) != set(defaults):
                    raise ValueError("Advisor must return every configured camera exactly once.")
                rationale = payload["rationale"]
                if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 2000:
                    raise ValueError("Advisor rationale must be a short, nonempty string.")
                rationale = " ".join(rationale.split())
                raw_coverage = payload.get("coverage", [])
                if not isinstance(raw_coverage, list) or len(raw_coverage) > 64:
                    raise ValueError("Coverage must contain at most 64 requirements.")
                coverage = [CameraCoverage.model_validate(group) for group in raw_coverage]
                if any(name not in defaults or weights[name] <= 0 for group in coverage for name in group.cameras):
                    raise ValueError("Coverage must use configured positive-weight cameras.")
            else:
                # Older collection prompt templates request a bare weight map.
                weights, rationale = payload, None
            if not isinstance(weights, dict) or set(weights) - set(defaults):
                raise ValueError(
                    "Advisor must return an object containing only configured cameras."
                )
            result = {}
            for name in config.camera_names:
                value = weights.get(name, 0.0)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                ):
                    raise ValueError("Camera weights must be finite numbers.")
                result[name] = max(0.0, min(1.0, float(value)))
            selected = [name for name, weight in result.items() if weight > 0]
            if not rationale:
                rationale = (
                    "Selected views: " + ", ".join(selected)[:1900] + "."
                    if selected else "No matching view was recommended; search used all views without camera preferences."
                )
            return CameraAdvice(
                status="ready" if selected else "no_matching_view",
                weights=result, rationale=rationale, guidance=guidance,
                default_guidance=config.advisor.default_guidance,
                coverage=coverage,
            )
        except Exception:
            logger.exception("CameraAdvisor failed; continuing without camera boosts")
            return fallback("unavailable", "Camera advisor failed; search used all views without camera preferences.")
