# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serialize overlapping uploads across threads and local API worker processes.

Lance locks live on its shared POSIX volume. Other backends use the API host's
per-user temporary directory; this is not a distributed Milvus transaction and
does not coordinate separate API hosts. Bulk imports and explicit deletes do
not participate in this upload lock.
"""

import fcntl
import hashlib
import os
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from src.haystack.components.vector_store import lance_uri, selected_backend


@contextmanager
def document_replacement_lock(collection_name, documents):
    """Hold every overlapping identity until the full replacement has finished.

    Fixed stripes bound filesystem usage; collisions only serialize unrelated
    uploads. Sort all stripes so partially overlapping, differently ordered
    batches cannot deadlock. Open a distinct descriptor per acquisition so flock
    also excludes other threads. Never unlink lock files: waiters must keep
    referring to the same inode. Call once around the upload, not recursively.
    """
    # Pipeline binding enforces this deployment-wide URI for every Lance store.
    root = (
        Path(lance_uri()).resolve() / ".cvds-ingestion-locks"
        if selected_backend() == "lancedb"
        else Path(tempfile.gettempdir()) / f"cvds-ingestion-locks-{os.getuid()}"
    )
    identities = {
        identity
        for document in documents
        for identity in (document.id, document.meta.get("source_id"))
        if isinstance(identity, str) and identity
    }
    stripes = sorted(
        {
            int.from_bytes(
                hashlib.sha256(f"{collection_name}\0{identity}".encode()).digest()[:2],
                "big",
            )
            % 4096
            for identity in identities
        }
    )
    with ExitStack() as stack:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for stripe in stripes:
            handle = stack.enter_context((root / f"{stripe:03x}.lock").open("a+b"))
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
