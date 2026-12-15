# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict v4 HTTP integration; model inference remains in the model service."""

import math
import os
import time
from typing import Any, Dict, List, Optional

import requests

from haystack import Document, component
from src.haystack.components.image._cradio_batching import (
    CRadioEmbedClient,
    CRadioImageEmbedder,
    CRadioPyramidDocumentEmbedder,
    CRadioSimpleDocumentEmbedder,
    CRadioTextEmbedder,
)
from src.haystack.components.image.cradio_v4_contract import (
    MAX_PIXELS,
    embedding_provenance,
    finetuned_embedding_provenance,
)
from src.haystack.serializer import SerializerMixin
from src.visual_search.common.models import ImageQuery, QueryType, TextQuery
from src.visual_search.exceptions import InputValidationError


class CRadioV4EmbedClient(CRadioEmbedClient):
    """Preserve proven transport/batching while enforcing the v4 vector space."""

    def __init__(self, url: str, max_pixels: int = MAX_PIXELS, timeout: int = 300):
        if max_pixels < 256:
            raise ValueError("C-RADIO v4 max_pixels must be at least 256")
        super().__init__(url=url, max_pixels=max_pixels, timeout=timeout)

    def _send_request(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        provenance = self._expected_provenance()
        payload = {
            **payload,
            "model": provenance["model"],
            "adaptor": provenance["adaptor"],
        }
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self.embeddings_endpoint,
                    json=payload,
                    timeout=self.timeout,
                    headers={"Content-Type": "application/json"},
                )
                response.raise_for_status()
                return self._validate_response(response.json(), payload)
            except requests.exceptions.HTTPError as exc:
                if exc.response is None or exc.response.status_code < 500:
                    raise RuntimeError(
                        "C-RADIO v4 request rejected by service"
                    ) from exc
                last_error = exc
            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
            ) as exc:
                last_error = exc
            if attempt < self.max_retries:
                time.sleep(self.retry_delay * self.retry_backoff**attempt)
        raise RuntimeError(
            "C-RADIO v4 service unavailable after retries"
        ) from last_error

    @staticmethod
    def _validate_response(result, payload):
        return CRadioV4EmbedClient._validate_contract(
            result, payload, embedding_provenance()
        )

    def _expected_provenance(self):
        return embedding_provenance()

    @staticmethod
    def _validate_contract(result, payload, provenance):
        if not isinstance(result, dict):
            raise RuntimeError("C-RADIO v4 returned an invalid response")
        for key, expected in provenance.items():
            if result.get(key) != expected:
                raise RuntimeError(f"C-RADIO v4 response has incompatible {key}")
        inputs = payload["input"]
        expected_count = len(inputs) if isinstance(inputs, list) else 1
        pyramid = payload.get("pyramid")
        if pyramid is not None:
            expected_count *= sum(rows * cols for rows, cols in pyramid)
        data = result.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            raise RuntimeError(
                "C-RADIO v4 response embedding count does not match input"
            )
        expected_patches = (
            [
                (level, row, col)
                for level, (rows, cols) in enumerate(pyramid)
                for row in range(rows)
                for col in range(cols)
            ]
            if pyramid is not None
            else None
        )
        for index, item in enumerate(data):
            if not isinstance(item, dict) or item.get("index") != index:
                raise RuntimeError("C-RADIO v4 response embedding indexes are invalid")
            vector = item.get("embedding")
            if (
                not isinstance(vector, list)
                or len(vector) != provenance["embedding_dim"]
            ):
                raise RuntimeError("C-RADIO v4 response embedding dimension is invalid")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            ):
                raise RuntimeError(
                    "C-RADIO v4 response embedding is not finite numeric data"
                )
            norm = math.sqrt(sum(value * value for value in vector))
            if not math.isclose(norm, 1.0, rel_tol=1e-3, abs_tol=1e-3):
                raise RuntimeError("C-RADIO v4 response embedding is not L2-normalized")
            if expected_patches is not None:
                patch = item.get("patch_metadata", {})
                actual = tuple(patch.get(key) for key in ("level", "row", "col"))
                if actual != expected_patches[index]:
                    raise RuntimeError(
                        "C-RADIO v4 response pyramid metadata is invalid"
                    )
        return data


def _stamp_documents(result, pipeline_id, provenance=None):
    provenance = provenance if provenance is not None else embedding_provenance()
    for document in result["documents"]:
        document.meta.update(
            {f"embedding_{key}": value for key, value in provenance.items()}
        )
        document.meta["embedding_pipeline"] = pipeline_id
    return result


@component
class CRadioV4SimpleDocumentEmbedder(CRadioSimpleDocumentEmbedder):
    def __init__(
        self,
        url: str,
        batch_size: int = 64,
        max_pixels: int = MAX_PIXELS,
        timeout: int = 300,
    ):
        CRadioSimpleDocumentEmbedder.__init__(
            self, url=url, batch_size=batch_size, max_pixels=max_pixels, timeout=timeout
        )
        self._client = CRadioV4EmbedClient(url, max_pixels, timeout)

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        return _stamp_documents(
            CRadioSimpleDocumentEmbedder.run(self, documents),
            "cradio_simple_v4_image_search_milvus",
        )


@component
class CRadioV4PyramidDocumentEmbedder(CRadioPyramidDocumentEmbedder):
    def __init__(
        self,
        url: str,
        pyramid: List[List[int]] = None,
        max_pixels: int = MAX_PIXELS,
        timeout: int = 300,
    ):
        CRadioPyramidDocumentEmbedder.__init__(
            self, url=url, pyramid=pyramid, max_pixels=max_pixels, timeout=timeout
        )
        self._client = CRadioV4EmbedClient(url, max_pixels, timeout)

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        return _stamp_documents(
            CRadioPyramidDocumentEmbedder.run(self, documents),
            "cradio_pyramid_v4_image_search_milvus",
        )


@component
class CRadioV4ImageEmbedder(CRadioImageEmbedder):
    def __init__(self, url: str, max_pixels: int = MAX_PIXELS, timeout: int = 300):
        CRadioImageEmbedder.__init__(
            self, url=url, max_pixels=max_pixels, timeout=timeout
        )
        self._client = CRadioV4EmbedClient(url, max_pixels, timeout)

    @component.output_types(embeddings=List[List[float]])
    def run(self, image_urls: List[str]) -> Dict[str, List[List[float]]]:
        return CRadioImageEmbedder.run(self, image_urls)


@component
class CRadioV4TextEmbedder(CRadioTextEmbedder):
    def __init__(self, url: str, timeout: int = 300):
        CRadioTextEmbedder.__init__(self, url=url, timeout=timeout)
        self._client = CRadioV4EmbedClient(url=url, timeout=timeout)

    @component.output_types(embeddings=List[List[float]])
    def run(self, texts: List[str]) -> Dict[str, List[List[float]]]:
        return CRadioTextEmbedder.run(self, texts)


class CRadioV4FinetunedEmbedClient(CRadioV4EmbedClient):
    """Require the selected published or local 512D identity on every response."""

    def __init__(
        self,
        url: str,
        manifest_path: Optional[str] = None,
        max_pixels: int = MAX_PIXELS,
        timeout: int = 300,
    ):
        self.manifest_path = (
            manifest_path or os.environ.get("CRADIO_V4_FINETUNED_MANIFEST") or None
        )
        self.provenance = finetuned_embedding_provenance(self.manifest_path)
        super().__init__(url=url, max_pixels=max_pixels, timeout=timeout)

    def _expected_provenance(self):
        if finetuned_embedding_provenance(self.manifest_path) != self.provenance:
            raise RuntimeError(
                "C-RADIO v4 finetuned manifest changed; restart with the intended bundle"
            )
        return self.provenance

    def _validate_response(self, result, payload):
        return self._validate_contract(result, payload, self.provenance)


@component
class CRadioV4FinetunedSimpleDocumentEmbedder(CRadioSimpleDocumentEmbedder):
    """Index one vector per image in the selected finetuned space."""

    def __init__(
        self,
        url: str,
        manifest_path: Optional[str] = None,
        batch_size: int = 64,
        max_pixels: int = MAX_PIXELS,
        timeout: int = 300,
    ):
        CRadioSimpleDocumentEmbedder.__init__(
            self, url=url, batch_size=batch_size, max_pixels=max_pixels, timeout=timeout
        )
        self._client = CRadioV4FinetunedEmbedClient(
            url, manifest_path, max_pixels, timeout
        )
        self.manifest_path = self._client.manifest_path

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        return _stamp_documents(
            CRadioSimpleDocumentEmbedder.run(self, documents),
            "cradio_simple_v4_finetuned_image_search_milvus",
            self._client.provenance,
        )


@component
class CRadioV4FinetunedPyramidDocumentEmbedder(CRadioPyramidDocumentEmbedder):
    """Index image patches without mixing base and finetuned vectors."""

    def __init__(
        self,
        url: str,
        manifest_path: Optional[str] = None,
        pyramid: List[List[int]] = None,
        max_pixels: int = MAX_PIXELS,
        timeout: int = 300,
    ):
        CRadioPyramidDocumentEmbedder.__init__(
            self, url=url, pyramid=pyramid, max_pixels=max_pixels, timeout=timeout
        )
        self._client = CRadioV4FinetunedEmbedClient(
            url, manifest_path, max_pixels, timeout
        )
        self.manifest_path = self._client.manifest_path

    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        return _stamp_documents(
            CRadioPyramidDocumentEmbedder.run(self, documents),
            "cradio_pyramid_v4_finetuned_image_search_milvus",
            self._client.provenance,
        )


@component
class CRadioV4FinetunedImageEmbedder(CRadioImageEmbedder):
    """Embed image queries with the selected finetuned service."""

    def __init__(
        self,
        url: str,
        manifest_path: Optional[str] = None,
        max_pixels: int = MAX_PIXELS,
        timeout: int = 300,
    ):
        CRadioImageEmbedder.__init__(
            self, url=url, max_pixels=max_pixels, timeout=timeout
        )
        self._client = CRadioV4FinetunedEmbedClient(
            url, manifest_path, max_pixels, timeout
        )
        self.manifest_path = self._client.manifest_path

    @component.output_types(embeddings=List[List[float]])
    def run(self, image_urls: List[str]) -> Dict[str, List[List[float]]]:
        return CRadioImageEmbedder.run(self, image_urls)


@component
class CRadioV4FinetunedTextEmbedder(CRadioTextEmbedder):
    """Embed text queries in the same 512D space as indexed images."""

    def __init__(
        self, url: str, manifest_path: Optional[str] = None, timeout: int = 300
    ):
        CRadioTextEmbedder.__init__(self, url=url, timeout=timeout)
        self._client = CRadioV4FinetunedEmbedClient(
            url=url, manifest_path=manifest_path, timeout=timeout
        )
        self.manifest_path = self._client.manifest_path

    @component.output_types(embeddings=List[List[float]])
    def run(self, texts: List[str]) -> Dict[str, List[List[float]]]:
        return CRadioTextEmbedder.run(self, texts)


@component
class CRadioV4IndexRouter(SerializerMixin):
    @component.output_types(to_index=List[Document])
    def run(self, documents: List[Document]) -> Dict[str, List[Document]]:
        if any(document.embedding is not None for document in documents):
            raise InputValidationError(
                "C-RADIO v4 requires image media; external vectors have no verified provenance"
            )
        return {"to_index": documents}


@component
class CRadioV4QueryRouter(SerializerMixin):
    @component.output_types(texts=List[str], images=List[str])
    def run(self, query: QueryType) -> Dict[str, Any]:
        queries = query if isinstance(query, (list, tuple)) else [query]
        output = {}
        for item in queries:
            if isinstance(item, TextQuery):
                output.setdefault("texts", []).append(item.text)
            elif isinstance(item, ImageQuery):
                output.setdefault("images", []).append(item.image)
            else:
                raise InputValidationError(
                    "C-RADIO v4 accepts text and image queries; external vectors have no verified provenance"
                )
        return output
