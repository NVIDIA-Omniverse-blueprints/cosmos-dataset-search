# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-worker serialization of caption ingestion and visual collection removal."""

import os
from contextlib import contextmanager

import psycopg2

from src.visual_search.v1.apis.utils.milvus_utils import create_safe_name


@contextmanager
def caption_collection_lifecycle(collection_id):
    """Hold an independent PostgreSQL session lock through the full operation.

    This is the outer lock; caption ownership/deletion mutation locks are inner.
    All API workers must share CAPTION_PG_URL/database/search_path. Direct native
    database clients do not participate. No PG URL means semantic ingestion is
    unavailable, so visual-only deployments do not need a PostgreSQL dependency.
    """
    collection_id = create_safe_name(collection_id)
    db_url = os.getenv("CAPTION_PG_URL", "")
    if not db_url:
        yield
        return
    connection = psycopg2.connect(db_url, connect_timeout=10)
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT pg_advisory_lock(hashtext('cvds.caption.lifecycle:' || current_schema()), hashtext(%s))",
                (collection_id,),
            )
        yield connection
    finally:
        # Session close releases the advisory lock even on a failed vector or
        # keyword write; it is not tied to an independently committed PG write.
        connection.close()
