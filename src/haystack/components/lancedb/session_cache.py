# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Share an explicitly sized native cache across a worker's pipeline stores."""

import logging
import os
import threading
from dataclasses import dataclass
from weakref import WeakValueDictionary

import lancedb


@dataclass
class SessionCache:
    # Native Session cannot be weakly referenced; stores retain this holder.
    session: lancedb.Session


_CACHES = WeakValueDictionary()
_GUARD = threading.Lock()
logger = logging.getLogger(__name__)


def _after_fork():
    # A child must not inherit a locked Python guard or reuse a parent's Session.
    # Native connections themselves must still be constructed after worker startup.
    global _CACHES, _GUARD
    _CACHES = WeakValueDictionary()
    _GUARD = threading.Lock()


os.register_at_fork(after_in_child=_after_fork)


def configured_cache(index_cache_size_bytes=None, metadata_cache_size_bytes=None):
    """Keep SDK defaults when unset; share each explicit budget per process.

    A Session budget is not an RSS limit. Active query buffers are additional.
    Distinct explicit budgets and worker processes have independent caches.
    """
    for name, value in (
        ("index_cache_size_bytes", index_cache_size_bytes),
        ("metadata_cache_size_bytes", metadata_cache_size_bytes),
    ):
        if value is not None and (
            type(value) is not int or not 0 <= value <= 2**63 - 1
        ):
            raise ValueError(f"{name} must be a nonnegative integer byte count.")
    if index_cache_size_bytes is None and metadata_cache_size_bytes is None:
        return None
    # LanceDB 0.40.0 defaults; normalize partial settings to one cache key.
    index_bytes = (
        6 * 1024**3 if index_cache_size_bytes is None else index_cache_size_bytes
    )
    metadata_bytes = (
        1024**3 if metadata_cache_size_bytes is None else metadata_cache_size_bytes
    )
    key = (os.getpid(), index_bytes, metadata_bytes)
    with _GUARD:
        cache = _CACHES.get(key)
        created = cache is None
        if cache is None:
            cache = SessionCache(
                lancedb.Session(
                    index_cache_size_bytes=index_bytes,
                    metadata_cache_size_bytes=metadata_bytes,
                )
            )
            _CACHES[key] = cache
        logger.info(
            "LanceDB Session %s: pid=%s session_id=%s "
            "index_cache_size_bytes=%s metadata_cache_size_bytes=%s",
            "created" if created else "reused",
            os.getpid(),
            id(cache.session),
            index_bytes,
            metadata_bytes,
        )
        return cache
