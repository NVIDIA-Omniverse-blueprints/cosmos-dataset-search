# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
SQLite-backed telemetry store for multi-worker Prometheus metrics.

All gunicorn workers write to the same SQLite database (WAL mode).
The /cds_metrics endpoint reads aggregated totals from it.
This avoids the per-worker counter problem with prometheus_client.
"""

import json
import os
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_DB_PATH = os.environ.get("CDS_TELEMETRY_DB", "/tmp/cds_telemetry.db")
_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    """Get a thread-local SQLite connection (WAL mode for concurrent writes)."""
    if not hasattr(_local, "conn") or _local.conn is None:
        conn = sqlite3.connect(_DB_PATH, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn = conn
    return _local.conn


def _ensure_tables():
    conn = _get_conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS counters (
            name TEXT NOT NULL,
            labels TEXT NOT NULL DEFAULT '{}',
            value REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (name, labels)
        );
        CREATE TABLE IF NOT EXISTS histograms (
            name TEXT NOT NULL,
            labels TEXT NOT NULL DEFAULT '{}',
            le REAL NOT NULL,
            count REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (name, labels, le)
        );
        CREATE TABLE IF NOT EXISTS histogram_sums (
            name TEXT NOT NULL,
            labels TEXT NOT NULL DEFAULT '{}',
            total_sum REAL NOT NULL DEFAULT 0,
            total_count REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (name, labels)
        );
    """
    )
    conn.commit()


# Initialize tables on first import (each worker calls this)
try:
    _ensure_tables()
except Exception:
    pass


def _labels_key(labels: Dict[str, str]) -> str:
    return json.dumps(labels, sort_keys=True)


def _format_labels(labels: Dict[str, str]) -> str:
    """Escape label values for Prometheus text exposition, including old rows."""
    escaped = {
        key: str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
        for key, value in labels.items()
    }
    return ",".join(f'{key}="{value}"' for key, value in sorted(escaped.items()))


def inc_counter(name: str, labels: Dict[str, str], value: float = 1.0):
    """Increment a counter (atomic, cross-worker safe)."""
    key = _labels_key(labels)
    try:
        conn = _get_conn()
        conn.execute(
            "INSERT INTO counters (name, labels, value) VALUES (?, ?, ?) "
            "ON CONFLICT(name, labels) DO UPDATE SET value = value + excluded.value",
            (name, key, value),
        )
        conn.commit()
    except Exception:
        pass


def observe_histogram(
    name: str,
    labels: Dict[str, str],
    value: float,
    buckets: Tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
):
    """Record a histogram observation (atomic, cross-worker safe)."""
    key = _labels_key(labels)
    try:
        conn = _get_conn()
        for le in buckets:
            if value <= le:
                conn.execute(
                    "INSERT INTO histograms (name, labels, le, count) VALUES (?, ?, ?, 1) "
                    "ON CONFLICT(name, labels, le) DO UPDATE SET count = count + 1",
                    (name, key, le),
                )
        # +Inf bucket
        conn.execute(
            "INSERT INTO histograms (name, labels, le, count) VALUES (?, ?, ?, 1) "
            "ON CONFLICT(name, labels, le) DO UPDATE SET count = count + 1",
            (name, key, float("inf")),
        )
        # Sum and count
        conn.execute(
            "INSERT INTO histogram_sums (name, labels, total_sum, total_count) VALUES (?, ?, ?, 1) "
            "ON CONFLICT(name, labels) DO UPDATE SET total_sum = total_sum + excluded.total_sum, total_count = total_count + 1",
            (name, key, value),
        )
        conn.commit()
    except Exception:
        pass


def generate_metrics_text() -> str:
    """Generate Prometheus-format metrics text from the SQLite store."""
    lines: List[str] = []
    try:
        conn = _get_conn()

        # Counters
        seen_counters = set()
        for name, labels_json, value in conn.execute(
            "SELECT name, labels, value FROM counters ORDER BY name"
        ):
            if name not in seen_counters:
                lines.append(f"# TYPE {name} counter")
                seen_counters.add(name)
            labels = json.loads(labels_json)
            label_str = _format_labels(labels)
            lines.append(f"{name}{{{label_str}}} {value}")

        # Histograms
        seen_histograms = set()
        for name, labels_json, le, count in conn.execute(
            "SELECT name, labels, le, count FROM histograms ORDER BY name, labels, le"
        ):
            if name not in seen_histograms:
                lines.append(f"# TYPE {name} histogram")
                seen_histograms.add(name)
            labels = json.loads(labels_json)
            label_str = _format_labels(labels)
            le_str = "+Inf" if le == float("inf") else f"{le}"
            if label_str:
                lines.append(f'{name}_bucket{{{label_str},le="{le_str}"}} {count}')
            else:
                lines.append(f'{name}_bucket{{le="{le_str}"}} {count}')

        for name, labels_json, total_sum, total_count in conn.execute(
            "SELECT name, labels, total_sum, total_count FROM histogram_sums ORDER BY name"
        ):
            labels = json.loads(labels_json)
            label_str = _format_labels(labels)
            lines.append(f"{name}_sum{{{label_str}}} {total_sum}")
            lines.append(f"{name}_count{{{label_str}}} {total_count}")

    except Exception as e:
        lines.append(f"# Error reading telemetry store: {e}")

    return "\n".join(lines) + "\n"
