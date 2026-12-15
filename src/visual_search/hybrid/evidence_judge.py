# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evidence-only relevance judge with a 0–4 rating normalized to [0, 1]."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import yaml
from ..refinement.query_conditioned_rubric import StructuredModelRequest

DEFAULT_CONFIG_PATH = Path(__file__).with_suffix(".yaml")


@dataclass(frozen=True)
class JudgeConfig:
    """Immutable, validated configuration shared by all calls in one run."""

    payload: str

    @property
    def system_prompt(self):
        """Return the configured system instruction."""
        return json.loads(self.payload)["system_prompt"]

    @property
    def response_format(self):
        """Return a fresh schema so provider adapters cannot mutate the snapshot."""
        return json.loads(self.payload)["response_format"]

    @property
    def fingerprint(self):
        """Bind persisted evaluations to the effective prompt and response schema."""
        return hashlib.sha256(self.payload.encode()).hexdigest()


def load_judge_config(path=None):
    """Load trusted operator YAML once, failing before any model call on errors."""
    path = Path(path or os.getenv("ADAPTIVE_JUDGE_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    try:
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict) or set(config) != {
            "version",
            "system_prompt",
            "response_format",
        }:
            raise ValueError("Expected version, system_prompt and response_format")
        if type(config["version"]) is not int or config["version"] != 1:
            raise ValueError("Unsupported judge configuration version")
        if (
            not isinstance(config["system_prompt"], str)
            or not config["system_prompt"].strip()
        ):
            raise ValueError("Judge system_prompt must be nonempty")
        response = config["response_format"]
        spec = response["json_schema"]
        schema = spec["schema"]
        properties = schema["properties"]
        # Keep the score parser's contract fixed; the prompt and schema metadata
        # live in YAML and can evolve without editing provider/request code.
        if (
            response["type"] != "json_schema"
            or not isinstance(spec["name"], str)
            or not spec["name"].strip()
            or spec["strict"] is not True
            or schema["type"] != "object"
            or set(properties) != {"score", "reason"}
            or sorted(schema["required"]) != ["reason", "score"]
            or schema["additionalProperties"] is not False
            or properties["score"]["type"] != "integer"
            or properties["score"]["enum"] != list(range(5))
            or any(type(x) is not int for x in properties["score"]["enum"])
            or properties["reason"]["type"] != "string"
        ):
            raise ValueError(
                "Judge schema must return only score (integer 0–4) and reason"
            )
        payload = json.dumps(
            config, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (
        OSError,
        UnicodeError,
        yaml.YAMLError,
        ValueError,
        TypeError,
        KeyError,
        RecursionError,
    ) as error:
        raise ValueError("Invalid adaptive judge YAML configuration") from error
    return JudgeConfig(payload)


def judge_request(raw_query, evidence, config=None):
    """Build an evidence-only request from a fixed judge configuration."""
    config = load_judge_config() if config is None else config
    observations = [
        {"atom_id": x.atom_id, "observation": x.observation.model_dump(mode="json")}
        for x in evidence.observations
    ]
    return StructuredModelRequest(
        config.system_prompt,
        json.dumps({"original_query": raw_query, "visual_observations": observations}),
        config.response_format,
        2048,
    )


def judge_score(raw):
    if (
        not isinstance(raw, dict)
        or type(raw.get("score")) is not int
        or raw["score"] not in range(5)
    ):
        raise ValueError("Invalid independent judgment")
    if set(raw) != {"score", "reason"} or not isinstance(raw["reason"], str):
        raise ValueError("Invalid independent judgment schema")
    return raw["score"] / 4
