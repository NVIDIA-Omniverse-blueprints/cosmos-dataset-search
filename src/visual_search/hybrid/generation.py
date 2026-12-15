# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-request generation against a separately deployed Cosmos service."""

import base64
import hashlib
import math
import logging
import os
from urllib.parse import urlsplit

import requests

from ..refinement.nim_client import is_trusted_internal_http_host


class LocalVideoGenerator:
    """Use the validated form-encoded /v1/videos/sync API and raw MP4 response.

    The operator owns model deployment and admission control. No inference Hub,
    provider fallback, redirects, or automatic generation retries are used.
    """

    def __init__(self):
        self.base_url = os.getenv("ADAPTIVE_T2V_BASE_URL", "").strip().rstrip("/")
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "ADAPTIVE_T2V_BASE_URL requires an HTTP(S) service root without credentials or query parameters"
            )
        if parsed.scheme == "http" and not is_trusted_internal_http_host(
            parsed.hostname
        ):
            raise ValueError("ADAPTIVE_T2V_BASE_URL requires HTTPS for external hosts")
        self.prompt_prefix = os.getenv(
            "ADAPTIVE_GENERATION_PROMPT_PREFIX", "Front-facing vehicle dashcam video. "
        )
        self.dimensions = {}
        for name, default in (("width", 720), ("height", 480)):
            setting = "ADAPTIVE_T2V_" + name.upper()
            try:
                value = int(os.getenv(setting, str(default)))
            except ValueError:
                raise ValueError(f"{setting} must be a positive integer") from None
            if value <= 0:
                raise ValueError(f"{setting} must be a positive integer")
            self.dimensions[name] = value
        self.key = os.getenv("ADAPTIVE_T2V_API_KEY", "").strip()
        try:
            self.timeout = float(os.getenv("ADAPTIVE_T2V_TIMEOUT_SECONDS", "1200"))
        except ValueError:
            raise ValueError(
                "ADAPTIVE_T2V_TIMEOUT_SECONDS must be positive and finite"
            ) from None
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("ADAPTIVE_T2V_TIMEOUT_SECONDS must be positive and finite")

    def generate(self, query):
        from .service import GENERATION_PARAMETERS, validate_generated_video

        params = {**GENERATION_PARAMETERS, **self.dimensions}
        params["resolution"] = str(params["height"])
        body = {
            "prompt": self.prompt_prefix + query,
            "seed": params["seed"],
            "width": params["width"],
            "height": params["height"],
            "num_frames": params["num_output_frames"],
            "fps": params["fps"],
            "num_inference_steps": params["steps"],
            "guidance_scale": params["guidance_scale"],
        }
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        try:
            with requests.post(
                self.base_url + "/v1/videos/sync",
                data=body,
                headers=headers,
                timeout=(15, self.timeout),
                allow_redirects=False,
                stream=True,
            ) as response:
                response.raise_for_status()
                if (
                    response.status_code != 200
                    or response.headers.get("Content-Type", "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                    != "video/mp4"
                ):
                    raise ValueError("Expected an MP4 response")
                chunks, size = [], 0
                for chunk in response.iter_content(1024 * 1024):
                    size += len(chunk)
                    if size > 32 * 1024 * 1024:
                        raise ValueError("Generated video exceeds the media envelope")
                    chunks.append(chunk)
                payload = b"".join(chunks)
            if not payload:
                raise ValueError("Empty generated video")
            validate_generated_video(payload)
        except Exception as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            logging.getLogger(__name__).error(
                "Adaptive generation failed (%s, HTTP %s)",
                type(error).__name__,
                status if isinstance(status, int) else "unavailable",
            )
            # Provider errors may contain credentials or signed URLs. A timeout
            # does not establish whether the provider completed generation.
            raise RuntimeError(
                "Query-video generation failed; reconcile before repeating an ambiguous request"
            ) from None
        return "data:video/mp4;base64," + base64.b64encode(payload).decode(), {
            "backend": "cosmos-videos-sync",
            "prompt": body["prompt"],
            "prompt_prefix": self.prompt_prefix,
            "parameters": params,
            "video_sha256": hashlib.sha256(payload).hexdigest(),
        }
