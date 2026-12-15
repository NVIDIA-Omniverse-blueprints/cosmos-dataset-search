# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Legacy EA imports; adaptive search uses openai_client directly.

These names preserve existing refinement callers without requiring a NIM SDK,
container, registry, or authentication service.
"""

from .openai_client import (
    requests,
    time,
    FreshConnectionSession,
    ChatCompletion as NIMChatCompletion,
    CompletionUsage as NIMUsage,
    OpenAICompatibleClient,
    ProviderClientError as NIMClientError,
    ProviderHTTPError as NIMProviderError,
    ProviderRequestCancelled as NIMRequestCancelled,
    ProviderResponseError as NIMResponseError,
    is_trusted_internal_http_host,
)


class HostedNIMClient(OpenAICompatibleClient):
    """Compatibility for EA callers that historically omitted the endpoint."""

    def __init__(self, *, base_url="https://integrate.api.nvidia.com/v1", **kwargs):
        super().__init__(base_url=base_url, **kwargs)


__all__ = [
    "HostedNIMClient",
    "FreshConnectionSession",
    "requests",
    "time",
    "NIMChatCompletion",
    "NIMUsage",
    "NIMClientError",
    "NIMProviderError",
    "NIMRequestCancelled",
    "NIMResponseError",
    "is_trusted_internal_http_host",
]
