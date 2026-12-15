# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Audit or reconcile orphaned project payloads while project writers are paused."""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from pymilvus import MilvusClient

from src.haystack.components.milvus.project_payload_cleanup import (
    audit_project_payloads,
    reconcile_project_payloads,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", required=True, help="Milvus endpoint to audit.")
    parser.add_argument("--database", required=True, help="Exact Milvus database name.")
    parser.add_argument(
        "--apply", action="store_true", help="Delete audited orphan payloads."
    )
    parser.add_argument(
        "--writers-quiesced",
        action="store_true",
        help="Acknowledge all project writers are stopped and will stay stopped until completion.",
    )
    parser.add_argument(
        "--output", type=Path, help="Write the JSON result to this file."
    )
    args = parser.parse_args(argv)
    if args.apply and not args.writers_quiesced:
        parser.error("--apply requires --writers-quiesced; see the maintenance runbook")
    client = MilvusClient(
        uri=args.uri, db_name=args.database, token=os.getenv("MILVUS_TOKEN", "")
    )
    report = {"database": args.database, "mode": "apply" if args.apply else "audit"}
    try:
        store = SimpleNamespace(client=client)
        if args.apply:
            report["result"] = reconcile_project_payloads(
                store, "_project_registry", writers_quiesced=True
            )
        else:
            report["result"] = audit_project_payloads(store, "_project_registry")
        report["status"] = "complete"
        code = 0
    except Exception as exc:
        report.update(
            status="failed",
            error=str(exc),
            recovery="Keep project writers stopped and rerun audit; a failed apply may have deleted some unreferenced rows.",
        )
        code = 1
    finally:
        client.close()
    rendered = json.dumps(report, indent=2) + "\n"
    stdout_delivered = False
    try:
        print(rendered, end="", flush=True)
        stdout_delivered = True
    except OSError as exc:
        print(f"Could not write the cleanup report to stdout: {exc}", file=sys.stderr)
        code = 1
    if args.output:
        try:
            args.output.write_text(rendered)
        except OSError as exc:
            recovery = (
                "The cleanup result is available on stdout."
                if stdout_delivered
                else "The cleanup report could not be delivered to either destination."
            )
            print(
                f"Could not write the requested report file: {exc}. {recovery}",
                file=sys.stderr,
            )
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
