# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded Arrow helpers for CVDS bulk writes; no database or job side effects."""

import os
from dataclasses import dataclass, fields

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from src.visual_search.exceptions import InputValidationError


@dataclass(frozen=True)
class BulkImportConfig:
    """Deployment limits, validated once when a LanceDB store is constructed."""

    batch_bytes: int = 64 * 1024**2
    max_batch_rows: int = 65536
    pending_rows: int = 1024
    max_footer_bytes: int = 128 * 1024**2

    @classmethod
    def from_env(cls):
        values = {}
        for field in fields(cls):
            name = f"LANCEDB_BULK_{field.name.upper()}"
            minimum = 0 if field.name == "pending_rows" else 1
            try:
                value = int(os.environ.get(name, field.default))
                if value < minimum:
                    raise ValueError
            except ValueError as exc:
                raise InputValidationError(
                    f"{name} must be an integer >= {minimum}."
                ) from exc
            values[field.name] = value
        return cls(**values)

    def batch_rows(self, dimension):
        return max(1, min(self.max_batch_rows, self.batch_bytes // (4 * dimension)))


def open_parquet_source(path, storage_options):
    """Open S3 without read-ahead that repeatedly fetches adjacent columns."""
    if fsspec.utils.get_protocol(path) in {"s3", "s3a"}:
        filesystem, source = fsspec.core.url_to_fs(path, **storage_options)
        # This is a file option, not a filesystem constructor option. Parquet
        # seeks between column chunks; s3fs's default 50 MiB read-ahead can
        # fetch the same ranges repeatedly. Leave Arrow prebuffering disabled.
        return filesystem.open(source, "rb", cache_type="none")
    return fsspec.open(path, "rb", **storage_options)


def validate_footer(handle, max_footer_bytes):
    """Bound metadata admission before Arrow allocates the Parquet footer."""
    handle.seek(0, 2)
    size = handle.tell()
    if size < 12:
        raise InputValidationError("Parquet file is too small to contain a footer.")
    handle.seek(-8, 2)
    trailer = handle.read(8)
    handle.seek(0)
    if len(trailer) != 8 or trailer[4:] != b"PAR1":
        raise InputValidationError("Invalid or unsupported Parquet footer.")
    footer_bytes = int.from_bytes(trailer[:4], "little")
    if footer_bytes > size - 12:
        raise InputValidationError("Parquet footer length exceeds the file size.")
    if footer_bytes > max_footer_bytes:
        raise InputValidationError(
            f"Parquet footer exceeds the metadata limit ({max_footer_bytes} bytes)."
        )


def vectors(batch, dimension, metric):
    """Validate and cast vector buffers without constructing Python float lists."""
    values = batch.column("embedding").combine_chunks()
    try:
        if values.null_count or not (
            pa.types.is_list(values.type)
            or pa.types.is_large_list(values.type)
            or pa.types.is_fixed_size_list(values.type)
        ):
            raise ValueError("Null or non-list embedding")
        lengths = pc.list_value_length(values)
        if pc.any(pc.not_equal(lengths, dimension)).as_py():
            raise ValueError("Wrong embedding dimension")
        flat = pc.cast(pc.list_flatten(values), pa.float32())
        if flat.null_count:
            raise ValueError("Null vector element")
        matrix = flat.to_numpy(zero_copy_only=False).reshape(-1, dimension)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite vector element")
        if metric == "COSINE" and np.any(~np.any(matrix != 0, axis=1)):
            raise InputValidationError("COSINE embeddings must have nonzero norm.")
        return pa.FixedSizeListArray.from_arrays(flat, dimension)
    except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
        raise InputValidationError(
            f"Embedding must contain {dimension} finite numbers: {exc}"
        ) from exc


def last_wins_indices(rows, *, sort=False):
    # Only IDs cross into Python; embeddings remain in Arrow buffers.
    unique = {
        identifier: index for index, identifier in enumerate(rows["id"].to_pylist())
    }
    indices = pa.array(list(unique.values()), type=pa.int64())
    if sort and len(indices):
        order = pc.sort_indices(
            rows.select(["id"]).take(indices), sort_keys=[("id", "ascending")]
        )
        indices = pc.take(indices, order)
    return indices
