# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Client-side health checks for native vLLM and NIM endpoints."""

from collections.abc import Sequence

import requests

MODEL_READINESS_ENDPOINTS = ("/v1/health/ready", "/health")


def get_health_response(
    base_url: str,
    endpoints: str | Sequence[str] = MODEL_READINESS_ENDPOINTS,
    *,
    timeout: float = 5,
) -> requests.Response:
    """Try alternate paths only when an endpoint is absent.

    Preserve readiness failures, authentication errors, and transport errors;
    none of those indicate that a different health URL should be used.
    """
    if isinstance(endpoints, str):
        endpoints = (endpoints,)
    if not endpoints:
        raise ValueError("At least one health endpoint is required")

    for endpoint in endpoints:
        response = requests.get(
            f"{base_url.rstrip('/')}{endpoint}",
            timeout=timeout,
            allow_redirects=False,
        )
        if response.status_code not in (404, 405):
            return response
    return response
