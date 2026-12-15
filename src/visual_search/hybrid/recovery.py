# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation guidance and bounded, recorded response recovery."""

import json
import math
import re
from collections import Counter

MAX_RESPONSE_ATTEMPTS = 3
GUIDANCE = (
    "Reason carefully but concisely. Do not repeat sentences, paragraphs, or prior analysis. "
    "Once the evidence supports a decision, finish reasoning and produce the required final JSON. "
    "State uncertainty when evidence is insufficient. Do not invent observations or add commentary "
    "outside the required format."
)
NATIVE_GUIDANCE = (
    "Always first reason about the visible evidence inside <think> and </think> tags, "
    "then provide your final answer in the requested format. Do not skip the reasoning section."
)


def strict_json(text):
    """Match the reference's rejection of duplicate keys and non-finite numbers."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError("Non-finite JSON number")

    def number(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("Non-finite JSON number")
        return result

    return json.loads(
        text, object_pairs_hook=pairs, parse_constant=invalid, parse_float=number
    )


def repetitive(text):
    """Reference rule: dominant long verbatim loops, not repeated schema keys."""
    words = re.findall(r"\S+", text.lower())
    if len(words) < 120:
        return False
    blocks = Counter(tuple(words[i : i + 20]) for i in range(len(words) - 19))
    block, count = blocks.most_common(1)[0]
    if count < 6:
        return False
    covered, last = 0, -20
    for i in range(len(words) - 19):
        if tuple(words[i : i + 20]) == block and i >= last + 20:
            covered += 20
            last = i
    return covered / len(words) >= 0.35
