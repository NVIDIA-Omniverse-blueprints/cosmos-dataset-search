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

"""Haystack components for document filtering models."""

from typing import Any, Dict, List

import numpy as np

from haystack import Document, component
from src.haystack.serializer import SerializerMixin


class ClassifierInputError(ValueError):
    """The caller supplied invalid linear classifier weights."""


def validate_classifier_weights(clf: Dict[str, Any]):
    """Validate the weights-only binary classifier contract without deserialization."""
    if not isinstance(clf, dict):
        raise ClassifierInputError("clf must contain a weights object")
    if "model" in clf and "weights" not in clf:
        raise ClassifierInputError(
            'clf.model is no longer supported; use clf: {"weights": response["weights"]} '
            "from /v1/search_refinement/train instead"
        )
    weights = clf.get("weights", clf)
    try:
        coef = np.asarray(weights["coef"])
        intercept = np.asarray(weights["intercept"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ClassifierInputError(
            "clf must contain linear classifier weights with coef and intercept"
        ) from exc

    if coef.ndim != 2 or intercept.ndim != 1:
        raise ClassifierInputError("clf weights must contain 2D coef and 1D intercept")
    if coef.shape[0] != 1 or coef.shape[1] == 0 or intercept.shape[0] != 1:
        raise ClassifierInputError(
            "clf weights must describe a nonempty binary linear classifier"
        )
    if coef.dtype.kind not in "iuf" or intercept.dtype.kind not in "iuf":
        raise ClassifierInputError("clf weights must contain only finite numbers")
    with np.errstate(over="ignore", invalid="ignore"):
        coef = coef.astype(np.float32)
        intercept = intercept.astype(np.float32)
    if not np.isfinite(coef).all() or not np.isfinite(intercept).all():
        raise ClassifierInputError(
            "clf weights must contain only finite float32 numbers"
        )
    return coef, intercept


def _linear_classifier_predictions(
    embeddings: np.ndarray, clf: Dict[str, Any]
) -> np.ndarray:
    coef, intercept = validate_classifier_weights(clf)
    if embeddings.shape[1] != coef.shape[1]:
        raise ClassifierInputError(
            "clf coef dimension "
            f"{coef.shape[1]} does not match embedding dimension "
            f"{embeddings.shape[1]}"
        )

    scores = embeddings @ coef.T + intercept
    return scores[:, 0] > 0


@component
class LinearClassifierFilter(SerializerMixin):
    """Class definition for a linear classifier which is used to filter results based on the classification score.

    The classifier weights are passed as coefficients and intercept terms.
    """

    @component.output_types(documents=List[Document])
    def run(
        self,
        documents: List[Document],
        clf: Dict[str, Any] = {},
        reconstruct: bool = False,
    ):
        if not clf:
            return {"documents": documents}

        if not documents:
            return {"documents": []}

        if documents[0].embedding is None:
            raise TypeError("To enable filtering, please set reconstuct=True")

        all_embeddings = np.array([doc.embedding for doc in documents])
        preds = _linear_classifier_predictions(all_embeddings, clf)

        filtered_documents = []
        for doc, pred in zip(documents, preds):
            if pred:
                if not reconstruct:
                    doc.embedding = None
                filtered_documents.append(doc)

        return {"documents": filtered_documents}
