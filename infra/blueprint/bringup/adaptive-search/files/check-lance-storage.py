# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Refuse an empty/wrong claim before CVDS can initialize a new registry."""

import os
import sys
from pathlib import Path


def check():
    """Read an existing registry without creating directories, tables or rows."""
    value = os.environ.get("LANCEDB_URI", "")
    expected = os.environ.get("ADAPTIVE_LANCE_COLLECTION_ID", "")
    path = Path(value)
    if not value or not path.is_absolute() or not path.is_dir() or not expected:
        raise ValueError("Existing Lance directory and known collection are required")
    if not (path / "_collection_registry.lance").is_dir():
        raise ValueError("Existing Lance collection registry is missing")
    if not os.access(path, os.R_OK | os.W_OK | os.X_OK):
        raise PermissionError(
            "Existing Lance directory is not writable by the application user"
        )
    lock = path / ".cvds-write.lock"
    if lock.exists() and not os.access(lock, os.R_OK | os.W_OK):
        raise PermissionError(
            "Existing Lance writer lock is not writable by the application user"
        )

    import lancedb

    from src.visual_search.v1.apis.utils.milvus_utils import create_safe_name

    database = lancedb.connect(str(path))
    table = database.open_table("_collection_registry")
    literal = "'" + expected.replace("'", "''") + "'"
    rows = table.search().where("id = " + literal).select(["id"]).limit(1).to_list()
    if not rows:
        raise ValueError("Known collection is absent from the selected Lance registry")
    if database.open_table(create_safe_name(expected)).count_rows() == 0:
        raise ValueError("Known Lance collection has no indexed rows")


if __name__ == "__main__":
    try:
        check()
    except Exception as error:
        print(
            f"Lance storage check failed: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        sys.exit(1)
    print("Existing Lance registry and known collection are accessible")
