# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HTTP adapter for external caption embedding services.

Nemotron is the default and uses vLLM's ``/v2/embed`` contract so
query/document roles select the model's server-side prompts. Qwen's OpenAI
``/v1/embeddings`` contract requires explicit provider selection. No model
runs in this client, and service failures never switch providers.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Iterable, List, Optional

import requests

from src.haystack.components.caption.caption_embedding_providers import (
    CAPTION_EMBED_MODEL_NAME as CAPTION_EMBED_MODEL_NAME,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_BATCH as DEFAULT_CAPTION_EMBED_BATCH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_DIM as DEFAULT_CAPTION_EMBED_DIM,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_ENDPOINT_PATH as DEFAULT_CAPTION_EMBED_ENDPOINT_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_HEALTH_PATH as DEFAULT_CAPTION_EMBED_HEALTH_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_MODEL as DEFAULT_CAPTION_EMBED_MODEL,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_NIM_URL as DEFAULT_CAPTION_EMBED_NIM_URL,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_PROVIDER as DEFAULT_CAPTION_EMBED_PROVIDER,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_CAPTION_EMBED_REQUEST_FORMAT as DEFAULT_CAPTION_EMBED_REQUEST_FORMAT,
)
from src.haystack.components.caption.caption_embedding_providers import (
    DEFAULT_MODEL_ALIAS as DEFAULT_MODEL_ALIAS,
)
from src.haystack.components.caption.caption_embedding_providers import (
    MAX_CAPTION_EMBED_BATCH as MAX_CAPTION_EMBED_BATCH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_DIM as NEMOTRON3_CAPTION_EMBED_DIM,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_ENDPOINT_PATH as NEMOTRON3_CAPTION_EMBED_ENDPOINT_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_HEALTH_PATH as NEMOTRON3_CAPTION_EMBED_HEALTH_PATH,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_MODEL as NEMOTRON3_CAPTION_EMBED_MODEL,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_MODEL_NAME as NEMOTRON3_CAPTION_EMBED_MODEL_NAME,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_CAPTION_EMBED_REQUEST_FORMAT as NEMOTRON3_CAPTION_EMBED_REQUEST_FORMAT,
)
from src.haystack.components.caption.caption_embedding_providers import (
    NEMOTRON3_PROVIDER as NEMOTRON3_PROVIDER,
)
from src.haystack.components.caption.caption_embedding_providers import (
    PROVIDER_DEFAULTS as _PROVIDER_DEFAULTS,
)
from src.haystack.components.caption.caption_embedding_providers import (
    QWEN3_PROVIDER as QWEN3_PROVIDER,
)
from src.haystack.components.caption.caption_embedding_providers import (
    REQUEST_FORMAT_COHERE_V2 as REQUEST_FORMAT_COHERE_V2,
)
from src.haystack.components.caption.caption_embedding_providers import (
    REQUEST_FORMAT_OPENAI as REQUEST_FORMAT_OPENAI,
)
from src.haystack.components.caption.caption_embedding_providers import (
    SUPPORTED_REQUEST_FORMATS as SUPPORTED_REQUEST_FORMATS,
)

try:
    from prometheus_client import Counter, Histogram
except Exception:  # pragma: no cover - prometheus_client is a runtime dependency
    Counter = None
    Histogram = None

logger = logging.getLogger(__name__)


class _NoopMetric:
    def labels(self, **kwargs):
        return self

    def observe(self, value):
        return None

    def inc(self):
        return None


def _make_metric(factory: Any, *args: Any, **kwargs: Any) -> Any:
    if factory is None:
        return _NoopMetric()
    try:
        return factory(*args, **kwargs)
    except ValueError:
        logger.debug(
            "Prometheus metric %s is already registered; using a no-op handle",
            args[0] if args else "<unknown>",
            exc_info=True,
        )
        return _NoopMetric()


if Counter is not None and Histogram is not None:
    _REQUEST_DURATION = _make_metric(
        Histogram,
        "caption_embed_nim_request_duration_seconds",
        "Caption embedding microservice request duration per batch.",
        ["status"],
    )
    _ERRORS_TOTAL = _make_metric(
        Counter,
        "caption_embed_nim_errors_total",
        "Caption embedding microservice call failures by error type.",
        ["error_type"],
    )
else:
    _REQUEST_DURATION = _NoopMetric()
    _ERRORS_TOTAL = _NoopMetric()


class CaptionEmbeddingNIMError(RuntimeError):
    """Base exception for caption embedding microservice client failures."""


class CaptionEmbeddingNIMUnavailableError(CaptionEmbeddingNIMError):
    """Raised when the caption embedding microservice cannot be reached or is unavailable."""


class CaptionEmbeddingNIMResponseError(CaptionEmbeddingNIMError):
    """Raised when the caption embedding microservice returns malformed data."""


class CaptionEmbeddingNIMDimensionError(CaptionEmbeddingNIMResponseError):
    """Raised when returned embeddings do not match the configured dimension."""


class CaptionEmbeddingNIMValidationError(ValueError):
    """Raised when the caller provides an invalid request to the client."""


def _normalize_provider(provider: Optional[str] = None) -> str:
    value = (
        provider
        if provider is not None
        else os.getenv("CAPTION_EMBED_PROVIDER", DEFAULT_CAPTION_EMBED_PROVIDER)
    )
    normalized = value.strip().lower() or DEFAULT_CAPTION_EMBED_PROVIDER
    if normalized not in _PROVIDER_DEFAULTS:
        allowed = ", ".join(sorted(_PROVIDER_DEFAULTS))
        raise CaptionEmbeddingNIMValidationError(
            f"CAPTION_EMBED_PROVIDER must be one of: {allowed}"
        )
    return normalized


def _optional_str(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name, "").strip()
    return value or default


def _optional_prefix(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name, "")
    return value if value else default


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise CaptionEmbeddingNIMValidationError(f"{name} must be an integer") from exc
    if parsed <= 0:
        raise CaptionEmbeddingNIMValidationError(f"{name} must be positive")
    return parsed


def _normalize_url(url: str) -> str:
    normalized = url.strip().rstrip("/")
    if not normalized:
        normalized = DEFAULT_CAPTION_EMBED_NIM_URL
    if not normalized.startswith(("http://", "https://")):
        normalized = f"http://{normalized}"
    return normalized


def _normalize_path(path: str) -> str:
    normalized = path.strip() or "/"
    if not normalized.startswith("/"):
        normalized = f"/{normalized}"
    return normalized


def _normalize_request_format(request_format: str) -> str:
    normalized = request_format.strip().lower() or DEFAULT_CAPTION_EMBED_REQUEST_FORMAT
    if normalized not in SUPPORTED_REQUEST_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_REQUEST_FORMATS))
        raise CaptionEmbeddingNIMValidationError(
            f"CAPTION_EMBED_REQUEST_FORMAT must be one of: {allowed}"
        )
    return normalized


def caption_embedding_config_metadata() -> dict:
    """Describe environment configuration without connecting to a model service.

    Use the client's provider defaults and normalizers even when construction
    fails. Invalid fields are unknown (``None``), not another provider's defaults.
    """
    try:
        provider = _normalize_provider()
    except CaptionEmbeddingNIMValidationError:
        provider = _env_str(
            "CAPTION_EMBED_PROVIDER", DEFAULT_CAPTION_EMBED_PROVIDER
        ).lower()
    defaults = _PROVIDER_DEFAULTS.get(provider)
    metadata = {
        "provider": provider,
        "model": None,
        "url": _normalize_url(
            _env_str("CAPTION_EMBED_NIM_URL", DEFAULT_CAPTION_EMBED_NIM_URL)
        ),
        "embeddings_path": None,
        "health_path": None,
        "request_format": None,
        "embedding_dim": None,
    }
    if defaults is None:
        return metadata
    metadata.update(
        model=_env_str("CAPTION_EMBED_MODEL", defaults.model),
        embeddings_path=_normalize_path(
            _env_str("CAPTION_EMBED_ENDPOINT_PATH", defaults.embeddings_path)
        ),
        health_path=_normalize_path(
            _env_str("CAPTION_EMBED_HEALTH_PATH", defaults.health_path)
        ),
    )
    try:
        metadata["request_format"] = _normalize_request_format(
            _env_str("CAPTION_EMBED_REQUEST_FORMAT", defaults.request_format)
        )
    except CaptionEmbeddingNIMValidationError:
        pass
    try:
        metadata["embedding_dim"] = _env_int(
            "CAPTION_EMBED_DIM", defaults.embedding_dim
        )
    except CaptionEmbeddingNIMValidationError:
        pass
    return metadata


def _coalesce_optional_str(
    value: Optional[str],
    env_name: str,
    default: Optional[str],
) -> Optional[str]:
    if value is not None:
        return value.strip() or None
    return _optional_str(env_name, default)


def _coalesce_optional_prefix(
    value: Optional[str],
    env_name: str,
    default: Optional[str],
) -> Optional[str]:
    if value is not None:
        return value or None
    return _optional_prefix(env_name, default)


def _batches(items: List[str], batch_size: int) -> Iterable[List[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _record_error(error_type: str) -> None:
    _ERRORS_TOTAL.labels(error_type=error_type).inc()


class CaptionEmbeddingNIMClient:
    """Client for OpenAI- and Cohere-compatible caption embedding services.

    Env vars:
        CAPTION_EMBED_PROVIDER: provider selector, ``nemotron3`` (default) or
            explicitly selected ``qwen3``. Nemotron uses upstream vLLM's Cohere-compatible
            ``/v2/embed`` route; query/document input types select the pinned
            model's query/passage prompts on the server.
        CAPTION_EMBED_NIM_URL: base URL, default ``http://localhost:8001``.
        CAPTION_EMBED_DIM: expected output dimension, default ``4096`` for
            Qwen3 and Nemotron 3 Embed 8B.
        CAPTION_EMBED_ENDPOINT_PATH: embedding request path.
        CAPTION_EMBED_HEALTH_PATH: health check request path.
        CAPTION_EMBED_REQUEST_FORMAT: ``openai`` or ``cohere_v2``.
        CAPTION_EMBED_BATCH: maximum texts per microservice request, default ``64``.
        CAPTION_EMBED_MODEL: embedding API model value.
        CAPTION_EMBED_EMBEDDING_TYPE: optional embedding_type request field.
        CAPTION_EMBED_MODALITY: optional modality request field.
        CAPTION_EMBED_QUERY_INPUT_TYPE: optional query input_type request field.
        CAPTION_EMBED_PASSAGE_INPUT_TYPE: optional passage input_type request field.
        CAPTION_EMBED_NIM_API_KEY: optional bearer token for secured microservices.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        batch_size: Optional[int] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        embeddings_path: Optional[str] = None,
        health_path: Optional[str] = None,
        request_format: Optional[str] = None,
        embedding_type: Optional[str] = None,
        modality: Optional[str] = None,
        query_input_type: Optional[str] = None,
        passage_input_type: Optional[str] = None,
        query_prefix: Optional[str] = None,
        passage_prefix: Optional[str] = None,
        truncate: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        backoff_seconds: float = 0.25,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.provider = _normalize_provider(provider)
        defaults = _PROVIDER_DEFAULTS[self.provider]
        self.base_url = _normalize_url(
            url
            if url is not None
            else _env_str("CAPTION_EMBED_NIM_URL", DEFAULT_CAPTION_EMBED_NIM_URL)
        )
        self.embeddings_path = _normalize_path(
            embeddings_path
            if embeddings_path is not None
            else _env_str("CAPTION_EMBED_ENDPOINT_PATH", defaults.embeddings_path)
        )
        self.health_path = _normalize_path(
            health_path
            if health_path is not None
            else _env_str("CAPTION_EMBED_HEALTH_PATH", defaults.health_path)
        )
        self.request_format = _normalize_request_format(
            request_format
            if request_format is not None
            else _env_str("CAPTION_EMBED_REQUEST_FORMAT", defaults.request_format)
        )
        self.embeddings_endpoint = f"{self.base_url}{self.embeddings_path}"
        self.ready_endpoint = f"{self.base_url}{self.health_path}"
        self.model = (
            model.strip()
            if model is not None
            else _env_str("CAPTION_EMBED_MODEL", defaults.model)
        )
        self.model_name = defaults.model_name
        self.embedding_type = _coalesce_optional_str(
            embedding_type,
            "CAPTION_EMBED_EMBEDDING_TYPE",
            defaults.embedding_type,
        )
        self.modality = _coalesce_optional_str(
            modality,
            "CAPTION_EMBED_MODALITY",
            defaults.modality,
        )
        self.query_input_type = _coalesce_optional_str(
            query_input_type,
            "CAPTION_EMBED_QUERY_INPUT_TYPE",
            defaults.query_input_type,
        )
        self.passage_input_type = _coalesce_optional_str(
            passage_input_type,
            "CAPTION_EMBED_PASSAGE_INPUT_TYPE",
            defaults.passage_input_type,
        )
        self.query_prefix = _coalesce_optional_prefix(
            query_prefix,
            "CAPTION_EMBED_QUERY_PREFIX",
            defaults.query_prefix,
        )
        self.passage_prefix = _coalesce_optional_prefix(
            passage_prefix,
            "CAPTION_EMBED_PASSAGE_PREFIX",
            defaults.passage_prefix,
        )
        self.truncate = _coalesce_optional_str(
            truncate,
            "CAPTION_EMBED_TRUNCATE",
            defaults.truncate,
        )
        self.api_key = (
            api_key.strip()
            if api_key is not None
            else os.getenv("CAPTION_EMBED_NIM_API_KEY", "").strip()
        )
        self.embedding_dim = (
            embedding_dim
            if embedding_dim is not None
            else _env_int("CAPTION_EMBED_DIM", defaults.embedding_dim)
        )
        self.batch_size = (
            batch_size
            if batch_size is not None
            else _env_int("CAPTION_EMBED_BATCH", DEFAULT_CAPTION_EMBED_BATCH)
        )
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self._session = session or requests.Session()

        if not self.model:
            raise CaptionEmbeddingNIMValidationError("model must be non-empty")
        if self.embedding_dim <= 0:
            raise CaptionEmbeddingNIMValidationError("embedding_dim must be positive")
        if self.batch_size <= 0:
            raise CaptionEmbeddingNIMValidationError("batch_size must be positive")
        if self.batch_size > MAX_CAPTION_EMBED_BATCH:
            raise CaptionEmbeddingNIMValidationError(
                "caption embedding microservice supports at most "
                f"{MAX_CAPTION_EMBED_BATCH} texts per request"
            )
        if self.max_attempts <= 0:
            raise CaptionEmbeddingNIMValidationError("max_attempts must be positive")

    def health(self) -> dict:
        """Return whether the caption embedding microservice readiness endpoint is reachable."""
        try:
            response = self._session.get(self.ready_endpoint, timeout=5)
            if response.status_code == 200:
                return {
                    "status": "ok",
                    "provider": self.provider,
                    "model": self.model,
                    "url": self.base_url,
                    "embeddings_path": self.embeddings_path,
                    "health_path": self.health_path,
                    "request_format": self.request_format,
                    "embedding_dim": self.embedding_dim,
                }
            logger.warning(
                "Caption embedding microservice health check returned HTTP %s",
                response.status_code,
            )
        except requests.exceptions.RequestException as exc:
            logger.warning(
                "Caption embedding microservice health check failed: %s", exc
            )

        return {
            "status": "unavailable",
            "provider": self.provider,
            "model": self.model,
            "url": self.base_url,
            "embeddings_path": self.embeddings_path,
            "health_path": self.health_path,
            "request_format": self.request_format,
            "embedding_dim": self.embedding_dim,
        }

    def embed_queries(self, texts: List[str]) -> List[List[float]]:
        """Embed search queries using the provider's query request contract."""
        return self.embed_texts(
            texts,
            input_type=self.query_input_type,
            prefix=self.query_prefix,
        )

    def embed_passages(self, texts: List[str]) -> List[List[float]]:
        """Embed indexed captions using the provider's passage request contract."""
        return self.embed_texts(
            texts,
            input_type=self.passage_input_type,
            prefix=self.passage_prefix,
        )

    def embed_texts(
        self,
        texts: List[str],
        input_type: Optional[str] = None,
        prefix: Optional[str] = None,
    ) -> List[List[float]]:
        """Embed text strings in batches and validate the response shape."""
        if not texts:
            return []
        self._validate_texts(texts)

        embeddings: List[List[float]] = []
        for batch in _batches(texts, self.batch_size):
            embeddings.extend(
                self._embed_batch(batch, input_type=input_type, prefix=prefix)
            )
        return embeddings

    def _validate_texts(self, texts: List[str]) -> None:
        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise CaptionEmbeddingNIMValidationError(
                    f"texts[{index}] must be a string"
                )
            if not text.strip():
                raise CaptionEmbeddingNIMValidationError(
                    f"texts[{index}] cannot be empty"
                )

    def _embed_batch(
        self,
        texts: List[str],
        input_type: Optional[str] = None,
        prefix: Optional[str] = None,
    ) -> List[List[float]]:
        payload = self._build_payload(texts, input_type=input_type, prefix=prefix)
        start = time.monotonic()
        try:
            response = self._post_with_retries(payload)
            embeddings = self._parse_embeddings_response(
                response, expected_count=len(texts)
            )
        except Exception:
            _REQUEST_DURATION.labels(status="error").observe(time.monotonic() - start)
            raise
        _REQUEST_DURATION.labels(status="ok").observe(time.monotonic() - start)
        return embeddings

    def _build_payload(
        self,
        texts: List[str],
        input_type: Optional[str],
        prefix: Optional[str],
    ) -> dict:
        request_texts = [f"{prefix}{text}" if prefix else text for text in texts]
        if self.request_format == REQUEST_FORMAT_COHERE_V2:
            payload: dict[str, Any] = {
                "texts": request_texts,
                "model": self.model,
            }
            if input_type:
                payload["input_type"] = input_type
            if self.embedding_type:
                payload["embedding_types"] = [self.embedding_type]
            if self.truncate:
                payload["truncate"] = self.truncate
            return payload

        payload = {
            "input": request_texts,
            "model": self.model,
            "encoding_format": "float",
        }
        if input_type:
            payload["input_type"] = input_type
        if self.modality:
            payload["modality"] = self.modality
        if self.embedding_type:
            payload["embedding_type"] = self.embedding_type
        return payload

    def _post_with_retries(self, payload: dict) -> dict:
        last_error: Optional[BaseException] = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self._session.post(
                    self.embeddings_endpoint,
                    json=payload,
                    timeout=self.timeout_seconds,
                    headers=self._headers(),
                )
            except requests.exceptions.Timeout as exc:
                _record_error("timeout")
                last_error = exc
                if attempt == self.max_attempts:
                    break
                self._sleep_before_retry(attempt)
                continue
            except requests.exceptions.ConnectionError as exc:
                _record_error("connection")
                last_error = exc
                if attempt == self.max_attempts:
                    break
                self._sleep_before_retry(attempt)
                continue
            except requests.exceptions.RequestException as exc:
                _record_error("request")
                raise CaptionEmbeddingNIMUnavailableError(
                    f"Caption embedding microservice request failed: {exc}"
                ) from exc

            if response.status_code == 400 or response.status_code == 422:
                _record_error("invalid_request")
                raise CaptionEmbeddingNIMValidationError(
                    f"Caption embedding microservice rejected the request: {self._response_text(response)}"
                )
            if response.status_code == 503:
                _record_error("5xx")
                last_error = CaptionEmbeddingNIMUnavailableError(
                    "Caption embedding microservice not available"
                )
                if attempt == self.max_attempts:
                    break
                self._sleep_before_retry(attempt)
                continue
            if response.status_code >= 500:
                _record_error("5xx")
                last_error = CaptionEmbeddingNIMError(
                    f"Caption embedding microservice server error {response.status_code}: "
                    f"{self._response_text(response)}"
                )
                if attempt == self.max_attempts:
                    break
                self._sleep_before_retry(attempt)
                continue
            if response.status_code >= 400:
                _record_error("http")
                raise CaptionEmbeddingNIMError(
                    f"Caption embedding microservice HTTP {response.status_code}: "
                    f"{self._response_text(response)}"
                )

            try:
                return response.json()
            except ValueError as exc:
                _record_error("malformed_response")
                raise CaptionEmbeddingNIMResponseError(
                    "Caption embedding microservice returned non-JSON response"
                ) from exc

        if isinstance(last_error, CaptionEmbeddingNIMError):
            raise last_error
        raise CaptionEmbeddingNIMUnavailableError(
            f"Caption embedding microservice not available after {self.max_attempts} attempts"
        ) from last_error

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _sleep_before_retry(self, attempt: int) -> None:
        delay = self.backoff_seconds * (2 ** (attempt - 1))
        if delay > 0:
            time.sleep(delay)

    def _parse_embeddings_response(
        self, response: dict, expected_count: int
    ) -> List[List[float]]:
        if not isinstance(response, dict):
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                "Caption embedding microservice response must be a JSON object"
            )
        if "error" in response:
            _record_error("response_error")
            raise CaptionEmbeddingNIMError(
                f"Caption embedding microservice error: {response['error']}"
            )

        if self.request_format == REQUEST_FORMAT_COHERE_V2:
            return self._parse_cohere_v2_embeddings_response(
                response, expected_count=expected_count
            )

        data = response.get("data")
        if not isinstance(data, list):
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                "Caption embedding microservice response missing list field 'data'"
            )
        if len(data) != expected_count:
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                "Caption embedding microservice returned "
                f"{len(data)} embeddings for {expected_count} inputs"
            )

        embeddings_by_index: list[Optional[List[float]]] = [None] * expected_count
        for position, item in enumerate(data):
            if not isinstance(item, dict):
                _record_error("malformed_response")
                raise CaptionEmbeddingNIMResponseError(
                    f"Caption embedding microservice data[{position}] is not an object"
                )
            index = item.get("index", position)
            if not isinstance(index, int) or not 0 <= index < expected_count:
                _record_error("malformed_response")
                raise CaptionEmbeddingNIMResponseError(
                    f"Caption embedding microservice data[{position}] has invalid index {index!r}"
                )
            embedding = item.get("embedding")
            embeddings_by_index[index] = self._validate_embedding(embedding, index)

        missing = [
            i for i, embedding in enumerate(embeddings_by_index) if embedding is None
        ]
        if missing:
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                f"Caption embedding microservice response missing embeddings for indices {missing}"
            )

        return [embedding for embedding in embeddings_by_index if embedding is not None]

    def _parse_cohere_v2_embeddings_response(
        self, response: dict, expected_count: int
    ) -> List[List[float]]:
        embeddings = response.get("embeddings")
        if isinstance(embeddings, dict):
            embedding_type = self.embedding_type or "float"
            embeddings = embeddings.get(embedding_type)
        if not isinstance(embeddings, list):
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                "Caption embedding microservice response missing embeddings list"
            )
        if len(embeddings) != expected_count:
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                "Caption embedding microservice returned "
                f"{len(embeddings)} embeddings for {expected_count} inputs"
            )
        return [
            self._validate_embedding(embedding, index)
            for index, embedding in enumerate(embeddings)
        ]

    def _validate_embedding(self, embedding: Any, index: int) -> List[float]:
        if not isinstance(embedding, list):
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                f"Caption embedding microservice data[{index}].embedding is not a list"
            )
        if len(embedding) != self.embedding_dim:
            _record_error("dimension_mismatch")
            raise CaptionEmbeddingNIMDimensionError(
                f"Caption embedding microservice returned dimension {len(embedding)} for "
                f"embedding {index}; expected {self.embedding_dim}"
            )
        if not all(isinstance(value, (int, float)) for value in embedding):
            _record_error("malformed_response")
            raise CaptionEmbeddingNIMResponseError(
                f"Caption embedding microservice data[{index}].embedding contains non-numeric values"
            )
        return [float(value) for value in embedding]

    def _response_text(self, response: requests.Response) -> str:
        text = response.text.strip()
        if len(text) > 500:
            return text[:500] + "..."
        return text
