# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption Haystack components.

Imports are resolved lazily so lightweight clients do not pull in optional
runtime dependencies for unrelated caption subsystems.
"""

from importlib import import_module

_EXPORTS = {
    "CaptionEmbeddingNIMClient": (
        "src.haystack.components.caption.caption_embedding_nim_client",
        "CaptionEmbeddingNIMClient",
    ),
    "CaptionSemanticRetriever": (
        "src.haystack.components.caption.caption_semantic_retriever",
        "CaptionSemanticRetriever",
    ),
    "CaptionFTSStore": (
        "src.haystack.components.caption.caption_fts_store",
        "CaptionFTSStore",
    ),
    "CaptionFTSSearchComponent": (
        "src.haystack.components.caption.caption_fts_store",
        "CaptionFTSSearchComponent",
    ),
    "CaptionGeneratorComponent": (
        "src.haystack.components.caption.caption_generator",
        "CaptionGeneratorComponent",
    ),
    "QueryRewriterComponent": (
        "src.haystack.components.caption.query_rewriter",
        "QueryRewriterComponent",
    ),
    "CaptionBM25Retriever": (
        "src.haystack.components.caption.caption_retriever",
        "CaptionBM25Retriever",
    ),
    "bm25_scores": (
        "src.haystack.components.caption.caption_retriever",
        "bm25_scores",
    ),
    "intersect_vector_caption": (
        "src.haystack.components.caption.caption_retriever",
        "intersect_vector_caption",
    ),
    "rrf_vector_caption": (
        "src.haystack.components.caption.caption_retriever",
        "rrf_vector_caption",
    ),
    "union_ranked_documents": (
        "src.haystack.components.caption.caption_retriever",
        "union_ranked_documents",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
