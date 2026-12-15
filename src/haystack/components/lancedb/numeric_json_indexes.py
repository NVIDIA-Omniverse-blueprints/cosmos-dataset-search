# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional numeric candidate indexes over unchanged dynamic JSON metadata."""

import hashlib
import math

import pyarrow as pa

from src.visual_search.exceptions import InputValidationError

_PREFIX = "_cvds_json_num_"
_KEY_MARKER = b"cvds:json_numeric_key"
_VERSION_MARKER = b"cvds:json_numeric_version"
_RESERVED_KEYS = {
    "id",
    "embedding",
    "content",
    "$meta",
    "caption",
    "caption_model",
    "caption_embedding",
}


def is_numeric_index_column(name):
    return isinstance(name, str) and name.startswith(_PREFIX)


def _valid_key(key):
    if not isinstance(key, str) or not key:
        return False
    try:
        return len(key.encode("utf-8")) <= 256
    except UnicodeEncodeError:
        return False


def validate_numeric_indexes(policy, metadata):
    """Validate literal top-level JSON keys, rather than JSONPath expressions."""
    static = {field.name for field in metadata.fields}
    if (
        not isinstance(policy, dict)
        or len(policy) > 16
        or (policy and not metadata.allow_dynamic_schema)
        or any(
            not _valid_key(key)
            or key.startswith("_cvds_")
            or key in _RESERVED_KEYS | static
            or not isinstance(kind, str)
            or kind.upper() != "BTREE"
            for key, kind in policy.items()
        )
    ):
        raise InputValidationError(
            "json_numeric_indexes must map at most 16 literal top-level dynamic "
            "JSON keys (1-256 UTF-8 bytes) to BTREE; static, internal and caption "
            "fields are not supported. Dynamic schema must be enabled."
        )
    return {key: "BTREE" for key in policy}


def _column_name(key):
    return _PREFIX + hashlib.sha256(key.encode("utf-8")).hexdigest()


def numeric_index_fields(policy):
    return [
        pa.field(
            _column_name(key),
            pa.float64(),
            nullable=True,
            metadata={_KEY_MARKER: key.encode("utf-8"), _VERSION_MARKER: b"1"},
        )
        for key in policy
    ]


def numeric_index_values(policy, metadata):
    result = {}
    for key in policy:
        value = metadata.get(key)
        number = None
        if type(value) in (int, float):
            try:
                converted = float(value)
                if math.isfinite(converted):
                    number = converted
            except OverflowError:
                pass
        result[_column_name(key)] = number
    return result


def indexed_numeric_column(schema, key):
    """Recognize only the exact field/type/marker produced by this adapter."""
    if not _valid_key(key):
        return None
    name = _column_name(key)
    if name not in schema.names:
        return None
    field = schema.field(name)
    marker = field.metadata or {}
    if (
        field.type == pa.float64()
        and marker.get(_KEY_MARKER) == key.encode("utf-8")
        and marker.get(_VERSION_MARKER) == b"1"
    ):
        return name
    return None
