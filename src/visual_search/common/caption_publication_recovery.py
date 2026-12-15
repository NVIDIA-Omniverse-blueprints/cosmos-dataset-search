# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded, restart-safe delivery of captions for already indexed documents."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections import OrderedDict
from contextlib import ExitStack, asynccontextmanager
from threading import Event, Thread

from psycopg2.extensions import make_dsn, parse_dsn

from haystack import Document
from src.haystack.components.caption.caption_identity import (
    caption_identity_filter,
    resolve_caption_keys,
)
from src.haystack.components.milvus.filter_utils import LogicalFilterClause
from src.haystack.components.vector_store import backend_for_store

logger = logging.getLogger(__name__)
MAX_MATCHES = 256
QUERY_TIMEOUT = 5


def configured_caption_databases():
    """Read configuration without opening or sharing a generator connection."""
    from src.visual_search.common.pipelines import (
        enabled_pipelines,
        parse_connect_string,
    )

    urls = {os.getenv("CAPTION_PG_URL", "").strip()}
    for pipeline in enabled_pipelines.values():
        for socket in pipeline.index_pipeline_inputs.caption_store:
            component, _ = parse_connect_string(socket)
            generator = pipeline.index_pipeline.get_component(component)
            urls.add(getattr(generator, "db_url", ""))
            explicit = getattr(generator, "_fts_store_explicit", None)
            urls.add(getattr(explicit, "db_url", ""))
    return sorted(url for url in urls if isinstance(url, str) and url.strip())


def _open_store(db_url):
    from src.haystack.components.caption.caption_fts_store import CaptionFTSStore

    options = parse_dsn(db_url).get("options", "")
    bounded = make_dsn(
        db_url,
        connect_timeout=QUERY_TIMEOUT,
        options=options + " -c statement_timeout=5000 -c lock_timeout=1000",
    )
    return CaptionFTSStore(bounded)


def _pending_collections(store, limit, after):
    from src.haystack.components.caption.caption_collection_store import (
        pending_publication_collections,
    )

    return pending_publication_collections(store, limit=limit, after=after)


def _collection_stores(collection_id):
    from src.visual_search.common.db_models import get_collections
    from src.visual_search.common.pipelines import (
        get_document_stores,
        get_pipeline_by_collection,
    )

    collection = get_collections(collection_id, timeout=QUERY_TIMEOUT)
    pipeline = get_pipeline_by_collection(collection)
    return [
        store
        for store in get_document_stores(pipeline.index_pipeline)
        if backend_for_store(store) is not None
    ]


def _matching_documents(store, collection_name, clip_id):
    """Complete bounded identity candidates; never interpret truncation as absence."""
    predicate = caption_identity_filter([clip_id])
    backend = backend_for_store(store)
    options = {"limit": MAX_MATCHES + 1, "output_fields": ["*"]}
    if backend == "milvus":
        from src.haystack.components.milvus.document_store import _expand_dynamic_meta

        rows = store.client.query(
            collection_name=collection_name,
            filter=LogicalFilterClause.parse(predicate).convert_to_milvus(),
            consistency_level="Strong",
            timeout=QUERY_TIMEOUT,
            filter_params={"expr_use_json_stats": False},
            **options,
        )
        documents = [Document.from_dict(_expand_dynamic_meta(row)) for row in rows]
    elif backend == "lancedb":
        rows = store.client.query(
            collection_name=collection_name, filter=predicate, **options
        )
        documents = [store._document(row) for row in rows]
    else:
        raise ValueError("Caption recovery requires a vector store")
    if len(documents) > MAX_MATCHES:
        raise ValueError("Caption identity exceeds recovery read bound")
    matches = resolve_caption_keys(documents, [clip_id])
    return [doc for doc in documents if str(doc.id) in matches]


def _matches(entry, documents):
    """Every live row for this identity must describe the queued publication."""
    if not documents or not entry.get("indexed_at"):
        return False
    expected = (
        entry["indexed_at"],
        entry["caption"],
        entry["model_name"],
        entry["data_source"],
    )
    return all(
        (
            doc.meta.get("indexed_at"),
            doc.meta.get("caption"),
            doc.meta.get("caption_model") or "uploaded",
            doc.meta.get("data_source") or "",
        )
        == expected
        for doc in documents
    )


class CaptionPublicationRecovery:
    """A worker owns its connections; cursors keep unresolved intents fair."""

    def __init__(self, *, max_collections=20, max_publications=20, max_entries=20):
        self.max_collections = max_collections
        self.max_publications = max_publications
        self.max_entries = max_entries
        self.cursors = OrderedDict()
        self.database_offset = 0

    def _remember(self, key, value):
        self.cursors[key] = value
        self.cursors.move_to_end(key)
        while len(self.cursors) > 2048:
            self.cursors.popitem(last=False)

    def _recover_collection(self, store, collection_id, budget, stopped, deadline):
        from src.visual_search.v1.apis.utils.milvus_utils import create_safe_name

        key = (store.db_url, collection_id)
        with store.for_collection(collection_id).mutation(wait=False) as scope:
            if scope is None or stopped.is_set():
                return budget
            publications = scope.pending_publications(
                limit=self.max_publications,
                after=self.cursors.get(key),
                include_entries=False,
            )
            if not publications:
                self.cursors.pop(key, None)
                return budget
            vectors = _collection_stores(collection_id)
            if not vectors:
                return budget
            with ExitStack() as locks:
                lance = {
                    vector.uri: vector
                    for vector in vectors
                    if backend_for_store(vector) == "lancedb"
                }
                for uri in sorted(lance):
                    if not locks.enter_context(lance[uri]._write_lock(wait=False)):
                        return budget
                for publication in publications:
                    publication_id = publication["publication_id"]
                    entry_key = (*key, publication_id)
                    entries = scope.pending_publication_entries(
                        publication_id,
                        limit=budget["remaining"],
                        after=self.cursors.get(entry_key),
                    )
                    if not entries:
                        self.cursors.pop(entry_key, None)
                    accepted = []
                    for entry in entries:
                        if (
                            budget["remaining"] <= 0
                            or stopped.is_set()
                            or time.monotonic() >= deadline
                        ):
                            break
                        budget["remaining"] -= 1
                        self._remember(entry_key, entry["entry_id"])
                        try:
                            matches = [
                                _matching_documents(
                                    vector,
                                    create_safe_name(collection_id),
                                    entry["clip_id"],
                                )
                                for vector in vectors
                            ]
                            if all(_matches(entry, docs) for docs in matches):
                                accepted.append(entry["entry_id"])
                        except Exception as exc:
                            logger.warning(
                                "Caption recovery read deferred (%s)",
                                type(exc).__name__,
                            )
                    if accepted:
                        scope.publish_publication(publication_id, accepted)
                    self._remember(key, publication_id)
                    if (
                        budget["remaining"] <= 0
                        or stopped.is_set()
                        or time.monotonic() >= deadline
                    ):
                        break
        return budget

    def run_once(self, stopped=None):
        stopped = stopped or Event()
        deadline = time.monotonic() + 20
        budget = {"remaining": self.max_entries}
        urls = configured_caption_databases()
        if not urls:
            return
        offset = self.database_offset % len(urls)
        self.database_offset += 1
        for url in (urls[offset:] + urls[:offset])[:8]:
            if (
                budget["remaining"] <= 0
                or stopped.is_set()
                or time.monotonic() >= deadline
            ):
                break
            store = None
            try:
                store = _open_store(url)
                key = (url,)
                collections = _pending_collections(
                    store, self.max_collections, self.cursors.get(key)
                )
                if not collections:
                    self.cursors.pop(key, None)
                for collection_id in collections:
                    if (
                        budget["remaining"] <= 0
                        or stopped.is_set()
                        or time.monotonic() >= deadline
                    ):
                        break
                    self._remember(key, collection_id)
                    try:
                        budget = self._recover_collection(
                            store, collection_id, budget, stopped, deadline
                        )
                    except Exception as exc:
                        logger.warning(
                            "Caption recovery collection deferred (%s)",
                            type(exc).__name__,
                        )
            except Exception as exc:
                logger.warning(
                    "Caption recovery database deferred (%s)", type(exc).__name__
                )
            finally:
                if store is not None:
                    store.conn.close()

    def serve(self, stopped, interval=5):
        while not stopped.is_set():
            try:
                self.run_once(stopped)
            except Exception as exc:
                logger.warning(
                    "Caption recovery pass deferred (%s)", type(exc).__name__
                )
            stopped.wait(interval)


@asynccontextmanager
async def caption_publication_recovery():
    """Stop admission and await the worker's current bounded pass on shutdown."""
    stopped = Event()
    worker = CaptionPublicationRecovery()
    thread = Thread(target=worker.serve, args=(stopped,), name="caption-recovery")
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        joining = asyncio.create_task(asyncio.to_thread(thread.join))
        cancelled = False
        while not joining.done():
            try:
                await asyncio.shield(joining)
            except asyncio.CancelledError:
                cancelled = True
        joining.result()
        if cancelled:
            raise asyncio.CancelledError
