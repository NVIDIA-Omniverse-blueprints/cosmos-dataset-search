# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small synchronous client for OpenAI-compatible model servers.

The refinement worker is synchronous today, so this module deliberately uses
``requests`` instead of introducing an async client.  Errors exposed by this
module are intentionally terse: provider response bodies, request bodies,
headers, and URLs may contain API keys or short-lived signed media URLs and are
never included in exception messages.
"""

from __future__ import annotations

import ipaddress
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Dict, Mapping, Optional
from urllib.parse import urlsplit

import requests

CancelCallback = Callable[[], bool]

_TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 425, 429})
_RESERVED_EXTRA_BODY_KEYS = frozenset(
    {"messages", "model", "response_format", "stream"}
)
_JSON_FENCE_RE = re.compile(
    r"\A\s*```(?:json)?\s*(?P<json>.*?)\s*```\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
_INTERNAL_HTTP_HOST_SUFFIXES = (
    ".colossus.nvidia.com",
    ".svc",
    ".svc.cluster.local",
)


def is_trusted_internal_http_host(hostname: str) -> bool:
    """Allow plaintext HTTP only for local, Kubernetes, or Colossus microservice hosts."""

    normalized = hostname.rstrip(".").lower()
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return True
    if any(normalized.endswith(suffix) for suffix in _INTERNAL_HTTP_HOST_SUFFIXES):
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        # Single-label names are commonly Docker/Kubernetes service DNS.
        return "." not in normalized


class ProviderClientError(RuntimeError):
    """Base class for safe errors returned by :class:`OpenAICompatibleClient`."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class ProviderRequestCancelled(ProviderClientError):
    """Raised when the worker requests cooperative cancellation."""

    def __init__(self) -> None:
        super().__init__(
            "The model provider request was cancelled before the next attempt.",
            retryable=False,
        )


class ProviderHTTPError(ProviderClientError):
    """A safe representation of an HTTP or transport error from the provider."""


class ProviderResponseError(ProviderClientError):
    """The provider returned a successful but unusable response."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


@dataclass(frozen=True)
class CompletionUsage:
    """Token usage returned by an OpenAI-compatible completion."""

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


@dataclass(frozen=True)
class ChatCompletion:
    """Completion content and the small set of safe metadata consumers need."""

    content: str
    model: Optional[str]
    usage: Optional[CompletionUsage]
    finish_reason: Optional[str]
    reasoning_present: bool = False
    reasoning_content: str = ""

    def json(self) -> Any:
        """Decode JSON content, accepting an optional Markdown JSON fence.

        Structured-output-capable models normally return bare JSON.  The fence
        tolerance is useful for models that do not perfectly honor that
        instruction.  The response content is never copied into the error.
        """

        candidate = self.content
        fenced = _JSON_FENCE_RE.match(candidate)
        if fenced is not None:
            candidate = fenced.group("json")
        try:
            return json.loads(candidate)
        except (TypeError, ValueError):
            raise ProviderResponseError(
                "The model provider completion did not contain valid JSON."
            ) from None


class FreshConnectionSession(requests.Session):
    """Use a new connection for each request through long-lived model clients.

    Model sessions can be idle for minutes while another role runs or waits for
    the shared dispatch gate. Network devices may silently expire those idle
    connections. Clear the pools at send time, after any gate wait, so a request
    cannot spend its inference timeout writing to an expired connection. This
    does not add retries or change the model request body.
    """

    def send(self, request, **kwargs):
        self.close()
        request.headers["Connection"] = "close"
        try:
            return super().send(request, **kwargs)
        finally:
            self.close()


class OpenAICompatibleClient:
    """Synchronous client for ``/v1/chat/completions``-compatible servers."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        initial_backoff_seconds: float = 1.0,
        max_retry_delay_seconds: float = 120.0,
        session: Optional[requests.Session] = None,
        fresh_connections: bool = True,
    ) -> None:
        if not api_key.strip():
            raise ValueError("A model provider API key is required.")
        if not model.strip():
            raise ValueError("A model provider model identifier is required.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if initial_backoff_seconds < 0:
            raise ValueError("initial_backoff_seconds cannot be negative.")
        if max_retry_delay_seconds <= 0:
            raise ValueError("max_retry_delay_seconds must be greater than zero.")

        parsed_base_url = urlsplit(base_url)
        try:
            parsed_port = parsed_base_url.port
        except ValueError:
            parsed_port = None
            invalid_port = True
        else:
            invalid_port = False
        if (
            parsed_base_url.scheme not in {"http", "https"}
            or not parsed_base_url.netloc
            or parsed_base_url.hostname is None
            or parsed_base_url.username is not None
            or parsed_base_url.password is not None
            or parsed_base_url.query
            or parsed_base_url.fragment
            or invalid_port
            or parsed_port is not None
            and not 1 <= parsed_port <= 65_535
        ):
            raise ValueError("base_url must be an HTTP(S) URL without a query.")
        if parsed_base_url.scheme == "http" and not is_trusted_internal_http_host(
            parsed_base_url.hostname
        ):
            raise ValueError(
                "Hosted microservice endpoints must use HTTPS unless they use local "
                "service DNS, Kubernetes service DNS, or an NVIDIA Colossus "
                "hostname."
            )

        self._api_key = api_key.strip()
        self._model = model.strip()
        self._completion_url = f"{base_url.rstrip('/')}/chat/completions"
        self._timeout_seconds = float(timeout_seconds)
        self._max_retries = max_retries
        self._initial_backoff_seconds = float(initial_backoff_seconds)
        self._max_retry_delay_seconds = float(max_retry_delay_seconds)
        self._session = session or (
            FreshConnectionSession() if fresh_connections else requests.Session()
        )
        self._owns_session = session is None

    def close(self) -> None:
        """Close the internally-created HTTP session."""

        if self._owns_session:
            self._session.close()

    def __enter__(self) -> "OpenAICompatibleClient":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def text_completion(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        response_format: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        timeout_seconds: Optional[float] = None,
        should_cancel: Optional[CancelCallback] = None,
    ) -> ChatCompletion:
        """Complete a text-only chat request."""

        self._require_nonempty(prompt, "prompt")
        messages = self._messages(
            system_prompt,
            user_content=prompt,
        )
        return self._complete(
            messages,
            response_format=response_format,
            extra_body=extra_body,
            timeout_seconds=timeout_seconds,
            should_cancel=should_cancel,
        )

    def video_url_completion(
        self,
        prompt: str,
        video_url: str,
        *,
        system_prompt: Optional[str] = None,
        response_format: Optional[Mapping[str, Any]] = None,
        extra_body: Optional[Mapping[str, Any]] = None,
        timeout_seconds: Optional[float] = None,
        should_cancel: Optional[CancelCallback] = None,
    ) -> ChatCompletion:
        """Complete a chat request containing one remotely accessible video."""

        self._require_nonempty(prompt, "prompt")
        self._require_nonempty(video_url, "video_url")
        user_content = [
            {"type": "text", "text": prompt},
            {"type": "video_url", "video_url": {"url": video_url}},
        ]
        messages = self._messages(system_prompt, user_content=user_content)
        return self._complete(
            messages,
            response_format=response_format,
            extra_body=extra_body,
            timeout_seconds=timeout_seconds,
            should_cancel=should_cancel,
        )

    def image_content_completion(
        self,
        content: list[Dict[str, Any]],
        *,
        system_prompt: str,
        response_format: Mapping[str, Any],
        extra_body: Optional[Mapping[str, Any]] = None,
        timeout_seconds: Optional[float] = None,
        should_cancel: Optional[CancelCallback] = None,
    ) -> ChatCompletion:
        """Complete a bounded caller-prepared sequence of timestamped frames."""
        if not content or any(
            p.get("type") not in {"text", "image_url"} for p in content
        ):
            raise ValueError("Expected text and image content")
        return self._complete(
            self._messages(system_prompt, user_content=content),
            response_format=response_format,
            extra_body=extra_body,
            timeout_seconds=timeout_seconds,
            should_cancel=should_cancel,
        )

    @staticmethod
    def _require_nonempty(value: str, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string.")

    @staticmethod
    def _messages(
        system_prompt: Optional[str],
        *,
        user_content: Any,
    ) -> list[Dict[str, Any]]:
        messages: list[Dict[str, Any]] = []
        if system_prompt is not None:
            OpenAICompatibleClient._require_nonempty(system_prompt, "system_prompt")
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_content})
        return messages

    def _complete(
        self,
        messages: list[Dict[str, Any]],
        *,
        response_format: Optional[Mapping[str, Any]],
        extra_body: Optional[Mapping[str, Any]],
        timeout_seconds: Optional[float],
        should_cancel: Optional[CancelCallback],
    ) -> ChatCompletion:
        timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        if timeout <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")

        payload: Dict[str, Any] = dict(extra_body or {})
        reserved = _RESERVED_EXTRA_BODY_KEYS.intersection(payload)
        if reserved:
            raise ValueError(
                "extra_body cannot override messages, model, response_format, or stream."
            )
        payload.update(
            {
                "model": self._model,
                "messages": messages,
                "stream": False,
            }
        )
        if response_format is not None:
            payload["response_format"] = dict(response_format)

        response = self._post_with_retries(
            payload,
            timeout=float(timeout),
            should_cancel=should_cancel,
        )
        return self._extract_completion(response)

    def _post_with_retries(
        self,
        payload: Mapping[str, Any],
        *,
        timeout: float,
        should_cancel: Optional[CancelCallback],
    ) -> requests.Response:
        for attempt in range(self._max_retries + 1):
            self._raise_if_cancelled(should_cancel)
            try:
                response = self._session.post(
                    self._completion_url,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout,
                    allow_redirects=False,
                )
            except requests.Timeout:
                if attempt >= self._max_retries:
                    raise ProviderHTTPError(
                        "The model provider request timed out.",
                        retryable=True,
                    ) from None
                self._wait_before_retry(
                    self._backoff_seconds(attempt),
                    should_cancel,
                )
                continue
            except requests.ConnectionError:
                if attempt >= self._max_retries:
                    raise ProviderHTTPError(
                        "The model provider service could not be reached.",
                        retryable=True,
                    ) from None
                self._wait_before_retry(
                    self._backoff_seconds(attempt),
                    should_cancel,
                )
                continue
            except requests.RequestException:
                raise ProviderHTTPError(
                    "The model provider request could not be sent.",
                    retryable=False,
                ) from None

            status_code = response.status_code
            if 200 <= status_code < 300:
                return response

            retryable = self._is_transient_status(status_code)
            if retryable and attempt < self._max_retries:
                retry_after = self._retry_after_seconds(
                    response.headers.get("Retry-After")
                )
                delay = (
                    self._backoff_seconds(attempt)
                    if retry_after is None
                    else min(retry_after, self._max_retry_delay_seconds)
                )
                self._wait_before_retry(delay, should_cancel)
                continue

            raise ProviderHTTPError(
                f"The model provider request failed with HTTP {status_code}.",
                retryable=retryable,
                status_code=status_code,
            )

        raise AssertionError("Hosted microservice retry loop exited unexpectedly.")

    @staticmethod
    def _is_transient_status(status_code: int) -> bool:
        return status_code in _TRANSIENT_HTTP_STATUSES or 500 <= status_code <= 599

    def _backoff_seconds(self, retry_number: int) -> float:
        return min(
            self._initial_backoff_seconds * (2**retry_number),
            self._max_retry_delay_seconds,
        )

    @staticmethod
    def _retry_after_seconds(value: Optional[str]) -> Optional[float]:
        if value is None:
            return None
        value = value.strip()
        try:
            return max(0.0, float(value))
        except ValueError:
            pass
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        return max(0.0, (retry_at - now).total_seconds())

    def _wait_before_retry(
        self,
        delay_seconds: float,
        should_cancel: Optional[CancelCallback],
    ) -> None:
        # Short increments keep cancellation responsive while honoring a
        # provider-specified Retry-After delay.
        remaining = max(0.0, delay_seconds)
        while remaining > 0:
            self._raise_if_cancelled(should_cancel)
            interval = min(0.25, remaining)
            time.sleep(interval)
            remaining -= interval
        self._raise_if_cancelled(should_cancel)

    @staticmethod
    def _raise_if_cancelled(
        should_cancel: Optional[CancelCallback],
    ) -> None:
        if should_cancel is not None and should_cancel():
            raise ProviderRequestCancelled()

    @staticmethod
    def _extract_completion(response: requests.Response) -> ChatCompletion:
        try:
            body = response.json()
        except (requests.RequestException, ValueError):
            raise ProviderResponseError(
                "The model provider service returned an invalid JSON response."
            ) from None

        if not isinstance(body, dict):
            raise ProviderResponseError(
                "The model provider service returned an unexpected response."
            )
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError(
                "The model provider response did not contain a completion choice."
            )
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ProviderResponseError(
                "The model provider response contained an invalid completion choice."
            )
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ProviderResponseError(
                "The model provider response did not contain a completion message."
            )

        finish_reason = OpenAICompatibleClient._safe_metadata(
            choice.get("finish_reason")
        )
        reasoning_content = next(
            (
                value
                for value in (
                    message.get("reasoning_content"),
                    message.get("reasoning"),
                )
                if isinstance(value, str) and value.strip()
            ),
            "",
        )
        content = message.get("content")
        if (
            "content" in message
            and content is None
            and reasoning_content
            and finish_reason in {"length", "stop"}
        ):
            # Reasoning parsers can return null when no final answer exists.
            # Keep the completed response so adaptive validation can journal its
            # rejection before recovery; malformed envelopes still fail below.
            content = ""
        return ChatCompletion(
            content=OpenAICompatibleClient._extract_content(content),
            model=OpenAICompatibleClient._safe_metadata(body.get("model")),
            usage=OpenAICompatibleClient._extract_usage(body.get("usage")),
            finish_reason=finish_reason,
            reasoning_present=bool(reasoning_content),
            reasoning_content=reasoning_content,
        )

    @staticmethod
    def _extract_content(value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            text_parts = []
            for part in value:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict) and isinstance(part.get("text"), str):
                    text_parts.append(part["text"])
            if text_parts:
                return "".join(text_parts)
        raise ProviderResponseError(
            "The model provider response did not contain text content."
        )

    @staticmethod
    def _safe_metadata(value: Any) -> Optional[str]:
        if not isinstance(value, str) or len(value) > 256:
            return None
        if any(character.isspace() or ord(character) < 32 for character in value):
            return None
        # Metadata should be a model identifier or finish reason, never a URL.
        if "://" in value or "?" in value or "&" in value:
            return None
        return value

    @staticmethod
    def _extract_usage(value: Any) -> Optional[CompletionUsage]:
        if not isinstance(value, dict):
            return None
        return CompletionUsage(
            prompt_tokens=OpenAICompatibleClient._nonnegative_int(
                value.get("prompt_tokens")
            ),
            completion_tokens=OpenAICompatibleClient._nonnegative_int(
                value.get("completion_tokens")
            ),
            total_tokens=OpenAICompatibleClient._nonnegative_int(
                value.get("total_tokens")
            ),
        )

    @staticmethod
    def _nonnegative_int(value: Any) -> Optional[int]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value
