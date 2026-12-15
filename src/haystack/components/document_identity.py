# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Server-owned upload identity and guards for untrusted metadata imports."""

import json

UPLOAD_IDENTITY = "cvds_upload_identity"
PRECOMPUTED_IDENTITY = "precomputed"
RAW_IDENTITY_PREFIX = "raw:"


def reject_upload_identity(metadata):
    """Reject both metadata representations that native writers flatten."""
    if not metadata:
        return
    if UPLOAD_IDENTITY in metadata:
        raise ValueError(f"{UPLOAD_IDENTITY} is reserved for server upload identity.")
    dynamic = metadata.get("$meta", {})
    if isinstance(dynamic, str):
        dynamic = json.loads(dynamic)
    if isinstance(dynamic, dict) and UPLOAD_IDENTITY in dynamic:
        raise ValueError(f"{UPLOAD_IDENTITY} is reserved for server upload identity.")


def validate_import_upload_identity(parquet):
    """Scan only dynamic metadata, without loading vectors or whole imports."""
    fields = set(parquet.schema_arrow.names)
    reject_upload_identity({name: None for name in fields})
    if "$meta" not in fields:
        return
    for batch in parquet.iter_batches(columns=["$meta"], batch_size=64):
        if batch.nbytes > 8 * 1024 * 1024:
            raise ValueError("Dynamic metadata batch exceeds 8 MiB.")
        for value in batch.column(0).to_pylist():
            reject_upload_identity({"$meta": value})
