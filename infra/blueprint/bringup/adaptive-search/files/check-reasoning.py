# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reject vLLM runtimes lacking the budget API before loading a checkpoint."""


def check_runtime():
    try:
        from vllm.config import ReasoningConfig
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )
        from vllm.sampling_params import SamplingParams

        if "thinking_token_budget" not in ChatCompletionRequest.model_fields:
            raise ValueError("Chat Completions has no thinking_token_budget")
        params = SamplingParams(max_tokens=32, thinking_token_budget=8)
        config = ReasoningConfig(
            reasoning_start_str="<think>", reasoning_end_str="</think>"
        )
        if params.thinking_token_budget != 8 or config.reasoning_end_str != "</think>":
            raise ValueError("Runtime did not retain reasoning configuration")
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        raise RuntimeError(
            "Adaptive reasoning requires vLLM with thinking_token_budget and reasoning boundaries; "
            "supply a compatible runtime and verify budget enforcement before accepting traffic"
        ) from error


if __name__ == "__main__":
    check_runtime()
