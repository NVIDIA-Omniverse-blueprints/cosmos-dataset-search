# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executable adaptive scoring using the production rubric implementation.

Provider transport varies by model/profile. Astra uses configurable reasoning and
timestamped JPEG frames. Qwen reasoning is enabled in both profiles with explicit
per-role budgets. Cosmos3/Nemotron visual reasoning precedes structured evidence.
"""

import base64
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from collections import Counter
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict, replace
from queue import Empty, Queue
from threading import Event, Lock

from ..common.refinement_contract import QueryConditionedRubricRefinementOptions
from ..common.refinement_runtime import (
    HOSTED_RUNNER_MODES,
    get_refinement_runner_mode,
    resolve_refinement_models,
)
from ..refinement import query_conditioned_rubric as qcr
from ..refinement.openai_client import (
    OpenAICompatibleClient,
    ProviderRequestCancelled,
    ProviderResponseError,
)
from .adaptive_retrieval import _query, rank_branches
from .evidence_judge import judge_request, judge_score, load_judge_config
from .judge_config import AdaptiveJudgeConfig
from .provider_io import astra_response_format, frame_content, validate_original_tuples
from .reasoning import AdaptiveReasoningSettings
from .recovery import (
    GUIDANCE,
    MAX_RESPONSE_ATTEMPTS,
    NATIVE_GUIDANCE,
    repetitive,
    strict_json,
)

logger = logging.getLogger(__name__)
_REJECTION_COUNTS = Counter()
_REJECTION_LOCK = Lock()


class RejectedCompletion(ProviderResponseError):
    """Bounded diagnostic codes, without provider text or request identifiers."""

    MESSAGES = {
        "truncated": "Truncated adaptive completion",
        "abnormal_finish": "Adaptive completion did not finish normally",
        "repetitive_reasoning": "Repetitive adaptive reasoning",
        "missing_reasoning": "Adaptive reasoning model requires observed reasoning",
        "repetitive_output": "Repetitive adaptive final output",
        "invalid_json": "Invalid adaptive JSON response",
    }

    def __init__(self, reason):
        super().__init__(self.MESSAGES[reason])
        self.rejection_reason = reason


def _count_rejection(role, reason):
    # Fixed roles/reasons keep this process-local counter bounded across jobs.
    with _REJECTION_LOCK:
        _REJECTION_COUNTS[role, reason] += 1
        count = _REJECTION_COUNTS[role, reason]
    logger.warning(
        "adaptive_response_rejected role=%s reason=%s count=%d", role, reason, count
    )
    return count


class ModelTransport:
    """A role's configured client with model-specific schemas and media transport."""

    def __init__(
        self,
        client,
        model,
        settings,
        profile,
        timeout,
        clients=None,
        *,
        cancel=None,
        provider="auto",
        role="planner",
        reasoning=None,
    ):
        if provider not in {"auto", "astra", "openai-compatible"}:
            raise ValueError("Unknown adaptive provider type")
        if role not in {"planner", "visual", "reranker", "judge"}:
            raise ValueError("Unknown adaptive model role")
        self.role = role
        self.reasoning = (
            reasoning if reasoning is not None else AdaptiveReasoningSettings()
        )
        self.provider = provider
        self.cancel = cancel if cancel is not None else Event()
        self.client, self.model, self.settings = client, model, settings
        self.profile, self.timeout = profile, timeout
        # Automatic recovery requires a durable observer installed by the eval
        # cache or job worker. A bare transport fails closed after one attempt.
        self.attempt_observer = None
        self.astra = provider == "astra" or (
            provider == "auto" and model.rsplit("/", 1)[-1] == "gpt-6-astra"
        )
        # Effort is a provider-neutral operator setting. Only adapters that
        # support it validate/apply it; Qwen/CR retain their existing settings.
        if self.astra and settings.adaptive_reasoning_effort not in {
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        }:
            raise ValueError(
                "ADAPTIVE_REASONING_EFFORT is unsupported by the Astra adapter"
            )
        mode = "off" if self.astra else self.reasoning.mode_for(role, model)
        self.thinking_qwen = mode == "qwen"
        self.native_visual = mode == "native"
        # Text may use SGLang while Cosmos uses vLLM. Enable this separately
        # only for a visual endpoint with verified budget support; older NIM
        # endpoints remain usable with their reference uncapped reasoning policy.
        self.bounded_cosmos = (
            self.native_visual
            and "cosmos3" in model.lower()
            and self.reasoning.native_thinking_budget_enabled
        )
        self.requires_reasoning = self.thinking_qwen or self.native_visual
        self.frames = self.astra or (self.thinking_qwen and profile == "report")
        self._clients = Queue()
        for item in clients or [client]:
            self._clients.put(item)

    def complete(self, stage, clip, request, media=None):
        queued = time.monotonic()
        while True:
            if self.cancel.is_set():
                raise ProviderRequestCancelled()
            try:
                client = self._clients.get(timeout=0.1)
                break
            except Empty:
                continue
        try:
            if self.cancel.is_set():
                raise ProviderRequestCancelled()
            queue_seconds = time.monotonic() - queued
            call_id = uuid.uuid4().hex
            attempts = MAX_RESPONSE_ATTEMPTS if self.attempt_observer else 1
            for attempt in range(1, attempts + 1):
                record = {
                    "call_id": call_id,
                    "attempt": attempt,
                    "role": self.role,
                    "model": self.model,
                    "started_at": time.time(),
                    "client_queue_seconds": queue_seconds if attempt == 1 else 0.0,
                    "request_sha256": hashlib.sha256(
                        json.dumps(
                            self.request_spec(request, media), sort_keys=True
                        ).encode()
                    ).hexdigest(),
                }

                def observe(state, **details):
                    if self.attempt_observer:
                        self.attempt_observer(
                            stage, clip, {**record, "state": state, **details}
                        )

                observe(
                    "started"
                )  # Must commit before dispatch; failure prevents the call.
                timing = {}
                try:
                    value = self._complete(client, request, media, timing=timing)
                except Exception as error:
                    completed = getattr(error, "completed_response", None)
                    rejection = {}
                    if completed is not None:
                        reason = error.rejection_reason
                        rejection = {
                            "rejection_reason": reason,
                            "rejection_count": _count_rejection(self.role, reason),
                        }
                    observe(
                        "rejected" if completed is not None else "unresolved",
                        ended_at=time.time(),
                        timing=timing,
                        error_type=type(error).__name__,
                        completed_response=completed,
                        **rejection,
                    )
                    # Only a received, fully decoded provider completion can be
                    # retried. Never replay timeouts, disconnects or unknown outcomes.
                    if completed is None or attempt == attempts or self.cancel.is_set():
                        raise
                else:
                    observe("validated", ended_at=time.time(), timing=timing)
                    return value
        except Exception:
            self.cancel.set()
            raise
        finally:
            self._clients.put(client)

    def request_spec(self, request, media=None):
        """Describe provider options and canonical media inputs, without credentials."""
        settings = self.settings
        body = {
            "max_tokens": min(request.max_output_tokens, settings.request_max_tokens),
            "temperature": settings.request_temperature,
            "top_p": settings.request_top_p,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        timeout = self.timeout
        schema = request.response_format
        system, user = request.system_prompt, request.user_prompt
        user += "\n" + GUIDANCE
        if self.astra:
            body = {
                "max_completion_tokens": settings.astra_max_completion_tokens,
                "reasoning_effort": settings.adaptive_reasoning_effort,
            }
            schema = astra_response_format(schema)
        elif self.requires_reasoning:
            body = {
                **self.reasoning.sampling(qwen=self.thinking_qwen),
                "max_tokens": self.reasoning.max_output_tokens,
                "chat_template_kwargs": {"enable_thinking": True},
            }
            if self.thinking_qwen:
                budget = getattr(self.reasoning, self.role + "_thinking_tokens")
                if self.reasoning.thinking_backend == "sglang":
                    body["custom_params"] = {"thinking_budget": budget}
                else:
                    body["thinking_token_budget"] = budget
            if self.native_visual:
                if self.bounded_cosmos:
                    body["thinking_token_budget"] = (
                        self.reasoning.visual_thinking_tokens
                    )
                # Nemotron's separate pinned 0.20 runtime does not support this API.
                body["top_k"] = 20
                if (
                    not isinstance(schema, dict)
                    or not isinstance(schema.get("json_schema"), dict)
                    or not isinstance(schema["json_schema"].get("schema"), dict)
                ):
                    raise ValueError(
                        "Native visual reasoning requires a JSON object response schema"
                    )
                if "return strict JSON only" not in system:
                    raise ValueError(
                        "Native visual reasoning requires the expected evidence system prompt"
                    )
                system = system.replace(
                    "return strict JSON only",
                    "produce a reasoning section followed by a final strict JSON evidence object",
                )
                system += "\n\n" + NATIVE_GUIDANCE
                user += (
                    "\nAnswer using exactly this format:\n<think>\nYour reasoning.\n</think>\nImmediately return one JSON object conforming to this schema:\n"
                    + json.dumps(request.response_format["json_schema"]["schema"])
                )
                body["structured_outputs"] = {
                    "structural_tag": json.dumps(
                        {
                            "type": "structural_tag",
                            "structures": [
                                {
                                    "begin": "</think>",
                                    "schema": request.response_format["json_schema"][
                                        "schema"
                                    ],
                                    "end": "",
                                }
                            ],
                            "triggers": ["</think>"],
                        }
                    )
                }
                schema = None
        if media is not None and not self.frames:
            if (
                not self.requires_reasoning
                and "qwen" not in self.model.lower()
                and getattr(self.reasoning, self.role + "_reasoning_mode") != "off"
            ):
                body.pop("chat_template_kwargs", None)
            # Send both fields: vLLM replaces the server frame limit when only FPS
            # is supplied. Keep native-video evidence capped like frame transport.
            body["media_io_kwargs"] = {
                "video": {"fps": settings.video_fps, "num_frames": 40}
            }
        return {
            "recovery_policy": {
                "max_attempts": MAX_RESPONSE_ATTEMPTS,
                "retry": "recorded-completed-invalid-only",
                "seed": "unchanged",
            },
            "structured": asdict(request),
            "user_prompt": user,
            "model": self.model,
            "endpoint": self.client._completion_url,
            "provider": {
                "system_prompt": system,
                "response_format": schema,
                "extra_body": body,
                "timeout_seconds": timeout,
            },
            "media": media,
            "media_options": (
                None
                if media is None
                else {
                    "transport": "frames" if self.frames else settings.media_transport,
                    "maximum_bytes": settings.media_max_bytes,
                    "url_ttl_seconds": settings.media_url_ttl_seconds,
                    "fps": settings.video_fps,
                    "duration_fps_policy": "clamp-2-to-40-frames-v1",
                    "frames": (
                        {
                            "video_max_frames": 40,
                            "video_min_frames": 2,
                            "video_fps": settings.video_fps,
                            "frame_max_width": 1280,
                            "media_max_bytes": settings.media_max_bytes,
                            "image_detail": "high",
                        }
                        if self.frames
                        else None
                    ),
                }
            ),
        }

    def _complete(self, client, request, media, *, timing=None):
        timing = {} if timing is None else timing
        if self.cancel.is_set():
            raise ProviderRequestCancelled()
        spec = self.request_spec(request, media)
        args = {**spec["provider"], "should_cancel": self.cancel.is_set}
        body = args["extra_body"]

        def invoke(method, *positional, **keywords):
            started = time.monotonic()
            try:
                return method(*positional, **keywords)
            finally:
                # Includes network, server queue, prefill and decode; not pure inference.
                timing["provider_round_trip_seconds"] = time.monotonic() - started

        if media is None:
            completion = invoke(client.text_completion, spec["user_prompt"], **args)
        else:
            from ..common.media_access import (
                ResolvedRefinementMedia,
                resolve_refinement_media_data,
                resolve_refinement_media_url,
            )

            options = spec["media_options"]
            if options["transport"] in {"frames", "base64"}:
                resolved = resolve_refinement_media_data(
                    media, maximum_bytes=options["maximum_bytes"], probe_duration=True
                )
            else:
                resolved = ResolvedRefinementMedia(
                    resolve_refinement_media_url(
                        media, expires_in=options["url_ttl_seconds"]
                    )
                )
            if self.frames:
                content, _ = frame_content(
                    base64.b64decode(resolved.reference.split(",", 1)[1]),
                    resolved.duration_seconds,
                    spec["user_prompt"],
                    options["frames"],
                )
                completion = invoke(client.image_content_completion, content, **args)
            else:
                duration = resolved.duration_seconds
                if duration:
                    # Inline base64 media can be probed locally; URL transport
                    # uses the canonical configured FPS already in the spec.
                    fps = body["media_io_kwargs"]["video"]["fps"]
                    body["media_io_kwargs"]["video"]["fps"] = min(
                        max(fps, math.ceil(2 / duration)), 40 / duration
                    )
                completion = invoke(
                    client.video_url_completion,
                    spec["user_prompt"],
                    resolved.reference,
                    **args,
                )
        try:
            return self._decode_completion(completion, request)
        except (ProviderResponseError, ValueError) as error:
            error.rejection_reason = getattr(
                error,
                "rejection_reason",
                "invalid_schema" if isinstance(error, ValueError) else "invalid_json",
            )
            error.completed_response = {
                "finish_reason": completion.finish_reason,
                "usage": asdict(completion.usage) if completion.usage else None,
                "content": completion.content,
                "reasoning_content": completion.reasoning_content,
            }
            raise

    def _decode_completion(self, completion, request):
        if completion.finish_reason == "length":
            raise RejectedCompletion("truncated")
        if self.requires_reasoning and completion.finish_reason != "stop":
            raise RejectedCompletion("abnormal_finish")
        if self.requires_reasoning:
            content = completion.content
            match = re.fullmatch(
                r"\s*<think>(.*?)</think>\s*(.*?)\s*", content, re.DOTALL
            )
            reasoning_text = match.group(1) if match else completion.reasoning_content
            if repetitive(reasoning_text):
                raise RejectedCompletion("repetitive_reasoning")
            if not completion.reasoning_present and not (
                match and match.group(1).strip()
            ):
                raise RejectedCompletion("missing_reasoning")
            if match:
                content = match.group(2).strip()
            if content.startswith("<answer>") and content.endswith("</answer>"):
                content = content[len("<answer>") : -len("</answer>")].strip()
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
            if repetitive(content):
                raise RejectedCompletion("repetitive_output")
            try:
                value = strict_json(content)
            except ValueError:
                raise RejectedCompletion("invalid_json") from None
        elif self.astra and self.profile == "report":
            try:
                value = json.loads(completion.content)
            except ValueError:
                raise RejectedCompletion("invalid_json") from None
        else:
            value = completion.json()
        validate_original_tuples(
            value, request.response_format["json_schema"]["schema"]
        )
        return value


class AdaptiveScorer:
    """One fixed query rubric, cached visual evidence, and separate score stages."""

    def __init__(
        self,
        planner,
        visual,
        reranker,
        judge,
        *,
        vlm_concurrency=1,
        judge_concurrency=1,
        cancel=None,
    ):
        self.cancel = cancel if cancel is not None else Event()
        self.planner, self.visual, self.reranker, self.judge = (
            planner,
            visual,
            reranker,
            judge,
        )
        self.vlm_concurrency = vlm_concurrency
        self.judge_concurrency = judge_concurrency
        self.judge_config = load_judge_config()
        self._stack = None

    @classmethod
    def from_env(cls, profile="report", *, cancel=None):
        cancel = cancel if cancel is not None else Event()
        if profile not in {"report", "production"}:
            raise ValueError("Unknown adaptive scoring profile")
        if get_refinement_runner_mode() not in HOSTED_RUNNER_MODES:
            raise ValueError(
                "Adaptive execution requires REFINEMENT_RUNNER_MODE=openai_compatible "
                "or hosted_openai (legacy hosted_nim is also supported)"
            )
        # Reuse the exact existing endpoint/credential resolver, including legacy aliases.
        from ..refinement_worker import RefinementWorkerSettings

        settings = RefinementWorkerSettings.from_env()
        # Adaptive evidence matches the 4 FPS / 40-frame serving policy.
        # Preserve explicit overrides and ordinary refinement defaults.
        if "REFINEMENT_VIDEO_FPS" not in os.environ:
            settings = replace(settings, video_fps=4.0)
        if "REFINEMENT_REQUEST_TIMEOUT_SECONDS" not in os.environ:
            settings = replace(settings, request_timeout_seconds=3720.0)
        reasoning = AdaptiveReasoningSettings.from_env()
        models = resolve_refinement_models(QueryConditionedRubricRefinementOptions())
        config = AdaptiveJudgeConfig.from_env()
        roles = [
            (
                "planner",
                models["rubric_planner"].model_id,
                settings.planner_base_url,
                settings.planner_api_key,
                settings.request_timeout_seconds,
            ),
            (
                "visual",
                models["evidence_captioner"].model_id,
                settings.vlm_base_url,
                settings.vlm_api_key,
                settings.request_timeout_seconds,
            ),
            (
                "reranker",
                models["rubric_judge"].model_id,
                settings.judge_base_url,
                settings.judge_api_key,
                settings.request_timeout_seconds,
            ),
            (
                "judge",
                config.model,
                config.base_url,
                config.api_key,
                config.timeout_seconds,
            ),
        ]
        stack = ExitStack()
        transports = {}
        try:
            for role, model, url, key, timeout in roles:
                if not key or not url:
                    raise ValueError(f"Missing existing endpoint/credential for {role}")
                clients = [
                    stack.enter_context(
                        OpenAICompatibleClient(
                            model=model,
                            base_url=url,
                            api_key=key,
                            timeout_seconds=timeout,
                            # Ambiguous HTTP outcomes must not be replayed below
                            # the durable completed-response attempt ledger.
                            max_retries=0,
                            fresh_connections=os.getenv(
                                "ADAPTIVE_FRESH_CONNECTIONS", "true"
                            ).lower()
                            == "true",
                            initial_backoff_seconds=settings.request_backoff_seconds,
                            max_retry_delay_seconds=settings.request_max_retry_delay_seconds,
                        )
                    )
                    for _ in range(
                        1
                        if role == "planner"
                        else (
                            settings.vlm_concurrency
                            if role == "visual"
                            else settings.judge_concurrency
                        )
                    )
                ]
                transports[role] = ModelTransport(
                    clients[0],
                    model,
                    settings,
                    profile,
                    timeout,
                    clients,
                    cancel=cancel,
                    provider=os.getenv(f"ADAPTIVE_{role.upper()}_PROVIDER", "auto"),
                    role=role,
                    reasoning=reasoning,
                )
            result = cls(
                **transports,
                cancel=cancel,
                vlm_concurrency=settings.vlm_concurrency,
                judge_concurrency=settings.judge_concurrency,
            )
            result._stack = stack
            return result
        except BaseException:
            stack.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self._stack:
            self._stack.close()

    def rank(
        self,
        branches,
        media,
        *,
        on_text_ranking=lambda ranking: None,
        emit=lambda trial: None,
        report=lambda stage, **counts: None,
    ):
        raw = branches.raw_query
        _query(raw)
        if not (set(branches.text) | set(branches.video)) <= media.keys():
            raise ValueError("Missing candidate media descriptor")
        report("building_rubric")
        draft = qcr.validate_rubric_plan(
            raw,
            self.planner.complete(
                "rubric", "draft", qcr.build_rubric_plan_request(raw)
            ),
        )
        rubric = qcr.validate_rubric_plan(
            raw,
            self.planner.complete(
                "rubric", "review", qcr.build_rubric_review_request(raw, draft)
            ),
        )
        evidence = {}
        counts = {
            "evidence_completed": 0,
            "reranked_completed": 0,
            "judged_completed": 0,
            "trials_completed": 0,
        }
        progress_lock = Lock()
        finalizing = False

        def completed(stage, counter):
            with progress_lock:
                counts[counter] += 1
                report(stage, **counts)

        def trial_completed(trial):
            completed("searching_weights", "trials_completed")
            emit(trial)

        evidence_request = qcr.build_evidence_request(rubric)

        def observe_one(clip):
            observation = qcr.validate_evidence_response(
                rubric,
                self.visual.complete(
                    "evidence", clip, evidence_request, media=media[clip]
                ),
            )
            completed("scoring_candidates", "evidence_completed")
            return clip, observation

        def rerank_one(clip):
            observation = evidence[clip]
            verdict = qcr.validate_judgment_response(
                rubric,
                observation,
                self.reranker.complete(
                    "reranker", clip, qcr.build_judgment_request(rubric, observation)
                ),
            )
            if verdict.normalization_codes:
                raise ValueError("Malformed reranker judgment")
            completed("scoring_candidates", "reranked_completed")
            return clip, qcr.score_atom_results(rubric, verdict.atom_results).score

        def judge_one(clip):
            score = judge_score(
                self.judge.complete(
                    "independent",
                    clip,
                    judge_request(raw, evidence[clip], self.judge_config),
                )
            )
            completed(
                "judging_final" if finalizing else "judging_candidates",
                "judged_completed",
            )
            return clip, score

        # Per-query stage limits are independent of the number of concurrent jobs.
        # Each concurrent provider call leases its own HTTP session.
        with (
            ThreadPoolExecutor(max_workers=self.vlm_concurrency) as visual_workers,
            ThreadPoolExecutor(max_workers=self.judge_concurrency) as judge_workers,
        ):

            def dispatch(executor, function, ids):
                """Stop this query at the failing task, before its next dispatch."""
                failures, guard = [], Lock()

                def checked(clip):
                    if self.cancel.is_set():
                        raise ProviderRequestCancelled()
                    try:
                        return function(clip)
                    except Exception as error:
                        with guard:
                            failures.append(error)
                            self.cancel.set()
                        raise

                if not ids:
                    return []
                futures = [executor.submit(checked, clip) for clip in ids]
                done, pending = wait(futures, return_when=FIRST_EXCEPTION)
                if any(f.exception() is not None for f in done):
                    self.cancel.set()
                    for future in pending:
                        future.cancel()
                    # Transport cancellation can arrive before its originating
                    # failure reaches this dispatcher. Drain before selecting the
                    # cause so a sibling cancellation cannot hide that failure.
                    wait(futures)
                    for failure in failures:
                        if not isinstance(failure, ProviderRequestCancelled):
                            raise failure
                    raise ProviderRequestCancelled()
                return [future.result() for future in futures]

            def rerank(query, ids):
                report("scoring_candidates", **counts)
                for clip, observation in dispatch(visual_workers, observe_one, ids):
                    evidence[clip] = observation
                return dict(dispatch(judge_workers, rerank_one, ids))

            def judge(query, ids):
                report(
                    "judging_final" if finalizing else "judging_candidates", **counts
                )
                return dict(dispatch(judge_workers, judge_one, ids))

            def final_judging():
                nonlocal finalizing
                finalizing = True
                report("judging_final", **counts)

            return rank_branches(
                branches,
                rerank=rerank,
                judge=judge,
                on_text_ranking=on_text_ranking,
                emit=trial_completed,
                on_final_judging=final_judging,
            )
