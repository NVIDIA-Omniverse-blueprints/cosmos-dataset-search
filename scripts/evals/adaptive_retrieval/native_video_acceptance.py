# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operational native-video acceptance; never add these calls to scientific results.

Cases JSON contains model, model_revision, tokenizer_json, and cases with name,
structured request and canonical media. Supply at least three representative
videos. Execution requires the application Python dependencies and src package.
Use a fresh output directory; ambiguous/failed canaries are never retried.
"""

import argparse
import hashlib
import json
import os
import re
import time
import urllib.request
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace


def check_budget(
    content,
    tokenizer,
    budget,
    *,
    reasoning_content="",
    token_ids=None,
    reasoning_tokens=None,
    must_exhaust=False,
):
    """Validate inline/split reasoning using generated IDs or a server counter.

    Decoding and re-encoding is not lossless. Only the fixed boundary markers
    are encoded here; generated reasoning text is never tokenized again.
    """
    match = re.fullmatch(r"\s*<think>(.*?)</think>\s*(.*?)\s*", content, re.DOTALL)
    reasoning, final = match.groups() if match else (reasoning_content, content)
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("Expected nonempty native reasoning and final JSON")
    json.loads(final)

    count = None
    if token_ids is not None:
        if not isinstance(token_ids, list) or any(
            type(token) is not int or token < 0 for token in token_ids
        ):
            raise ValueError("Invalid generated token IDs")
        start = tokenizer.encode("<think>", add_special_tokens=False).ids
        end = tokenizer.encode("</think>", add_special_tokens=False).ids
        if len(start) != 1 or len(end) != 1 or start == end:
            raise ValueError("Expected distinct single-token reasoning boundaries")
        starts = [i for i, token in enumerate(token_ids) if token == start[0]]
        ends = [i for i, token in enumerate(token_ids) if token == end[0]]
        if len(starts) == len(ends) == 1 and starts[0] < ends[0]:
            count = ends[0] - starts[0] - 1
        elif starts or len(ends) > 1:
            raise ValueError("Expected one complete generated thinking phase")
        # A parser may start reasoning in the prompt, so the opening marker
        # is absent from generated IDs. Require its server-side counter then.
    if count is None:
        if type(reasoning_tokens) is not int or reasoning_tokens <= 0:
            raise ValueError(
                "Generated reasoning token count unavailable; require return_token_ids "
                "with thinking boundaries or usage.completion_tokens_details.reasoning_tokens"
            )
        count = reasoning_tokens
    if count <= 0 or count > budget or (must_exhaust and count != budget):
        raise ValueError(
            f"Thinking budget not demonstrated: {count} tokens, budget {budget}"
        )
    return count


def server_timing_snapshot(url, model):
    """Read cumulative server timings; never infer GPU time from HTTP latency."""
    if not url:
        return {}
    with urllib.request.urlopen(url, timeout=10) as response:
        lines = response.read(1024 * 1024).decode().splitlines()
    totals = {}
    for line in lines:
        match = re.match(
            r"vllm:request_(queue|inference|prefill|decode)_time_seconds_(sum|count)\{.*\}\s+([0-9.eE+-]+)$",
            line,
        )
        if match and "model_name=" + json.dumps(model) in line:
            key = match[1] + "_" + match[2]
            totals[key] = totals.get(key, 0.0) + float(match[3])
    return totals


def run(cases_path, output, base_url, metrics_url=None):
    """Run four or more non-retried canaries and retain private token evidence."""
    from tokenizers import Tokenizer

    from src.visual_search.hybrid.reasoning import AdaptiveReasoningSettings
    from src.visual_search.hybrid.scoring import ModelTransport
    from src.visual_search.refinement.openai_client import OpenAICompatibleClient
    from src.visual_search.refinement.query_conditioned_rubric import (
        StructuredModelRequest,
    )

    policy = AdaptiveReasoningSettings.from_env()
    data = json.loads(Path(cases_path).read_text())
    cases = data["cases"]
    if (
        len(cases) < 3
        or len({json.dumps(c["media"], sort_keys=True) for c in cases}) < 3
    ):
        raise ValueError("Supply at least three distinct representative videos")
    if not re.fullmatch(r"[0-9a-f]{40}", data["model_revision"]):
        raise ValueError("Record a pinned model revision")
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)

    def save(name, value):
        path = output / name
        with path.open("x") as f:
            os.chmod(path, 0o600)
            json.dump(value, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())

    tokenizer_path = Path(data["tokenizer_json"])
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    save(
        "manifest.json",
        {
            **data,
            "purpose": "operational acceptance, not scientific scoring",
            "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        },
    )
    settings = SimpleNamespace(
        request_max_tokens=65536,
        request_temperature=0.6,
        request_top_p=0.95,
        video_fps=4,
        media_transport="base64",
        media_max_bytes=100 * 1024 * 1024,
        media_url_ttl_seconds=600,
    )

    class CaptureClient(OpenAICompatibleClient):
        """Retain raw token metadata without changing the production client."""

        def _extract_completion(self, response):
            """Capture generated IDs and usage alongside the parsed completion."""
            self.last_response = response.json()
            return super()._extract_completion(response)

        def video_url_completion(self, *args, **kwargs):
            """Keep the validated response for the acceptance gate and receipt."""
            self.last_completion = super().video_url_completion(*args, **kwargs)
            return self.last_completion

    class AcceptanceTransport(ModelTransport):
        """Request generated token IDs only for operational acceptance calls."""

        def request_spec(self, request, media=None):
            """Include token metadata in both the dispatch and saved request."""
            spec = super().request_spec(request, media)
            spec["provider"]["extra_body"]["return_token_ids"] = True
            return spec

    results = []
    with CaptureClient(
        model=data["model"],
        base_url=base_url,
        api_key=os.getenv("ACCEPTANCE_API_KEY", "local"),
        max_retries=0,
        timeout_seconds=1800,
    ) as client:
        # A deliberately tiny budget proves forced transition, not merely API acceptance.
        for index, (case, budget) in enumerate(
            [(cases[0], 32), *[(c, policy.visual_thinking_tokens) for c in cases]]
        ):
            transport = AcceptanceTransport(
                client,
                data["model"],
                settings,
                "production",
                1800,
                role="visual",
                reasoning=replace(
                    policy,
                    visual_thinking_tokens=budget,
                    native_thinking_budget_enabled=True,
                ),
            )
            request = StructuredModelRequest(**case["request"])
            spec = transport.request_spec(request, case["media"])
            save(
                f"{index}-started.json",
                {"case": case["name"], "spec": spec, "time": time.time()},
            )
            started = time.monotonic()
            try:
                before = server_timing_snapshot(metrics_url, data["model"])
                answer = transport.complete(
                    "evidence", case["name"], request, media=case["media"]
                )
                completion = client.last_completion
                raw = client.last_response
                token_ids = raw["choices"][0].get("token_ids")
                usage = raw.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                reasoning_tokens = details.get("reasoning_tokens")
                save(
                    f"{index}-response.json",
                    {
                        **asdict(completion),
                        "generated_token_ids": token_ids,
                        "server_reasoning_tokens": reasoning_tokens,
                    },
                )
                tokens = check_budget(
                    completion.content,
                    tokenizer,
                    budget,
                    reasoning_content=completion.reasoning_content,
                    token_ids=token_ids,
                    reasoning_tokens=reasoning_tokens,
                    must_exhaust=index == 0,
                )
                record = {
                    "case": case["name"],
                    "budget": budget,
                    "thinking_tokens": tokens,
                    "finish_reason": completion.finish_reason,
                    "answer": answer,
                    "elapsed_seconds": time.monotonic() - started,
                }
                after = server_timing_snapshot(metrics_url, data["model"])
                record["server_timing"] = {
                    "scope": "replica aggregate delta; per-request only with exclusive traffic",
                    "before": before,
                    "after": after,
                    "delta": {
                        k: after[k] - before[k] for k in before.keys() & after.keys()
                    },
                }
                save(f"{index}-passed.json", record)
                results.append(record)
            except Exception as error:
                save(
                    f"{index}-failed.json",
                    {
                        "error_type": type(error).__name__,
                        "message": str(error),
                        "completed_response": getattr(
                            error, "completed_response", None
                        ),
                    },
                )
                raise
    save(
        "passed.json",
        {"passed": True, "cases": results, "model_revision": data["model_revision"]},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--metrics-url", help="Optional isolated vLLM /metrics URL")
    args = parser.parse_args()
    run(args.cases, args.output, args.base_url, args.metrics_url)
