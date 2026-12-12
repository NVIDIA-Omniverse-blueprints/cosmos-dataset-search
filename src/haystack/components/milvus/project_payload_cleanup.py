# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit, offline reconciliation of durable project payload generations.

Project writers must remain stopped throughout application. Milvus has no
transaction spanning registry publication and payload deletion, so this is
intentionally not an online garbage collector.
"""

import hashlib
import json

from pydantic import ValidationError

from src.haystack.components.milvus.project_payloads import (
    PROJECT_PAYLOADS,
    project_payload_id,
    read_project_record,
)
from src.visual_search.common.models import Project


def _records(client, collection, fields):
    client.load_collection(collection, using=client._using)
    iterator = client.query_iterator(
        collection_name=collection,
        filter="",
        output_fields=fields,
        batch_size=500,
        consistency_level="Strong",
    )
    try:
        rows = []
        while batch := iterator.next():
            rows.extend(batch)
        return rows
    finally:
        iterator.close()


def audit_project_payloads(store, registry):
    """Read durable state and fail closed on any uncertain project reference."""
    client = store.client
    if not client.has_collection(registry):
        raise RuntimeError("Project registry is missing; refusing payload cleanup.")
    records = _records(client, registry, ["id", "data"])
    references = set()
    for record in records:
        if not record["id"]:
            raise RuntimeError(
                "Invalid empty project ID in the registry; refusing cleanup."
            )
        payload_id = project_payload_id(record)
        # Validate inline records too: a missing reference marker must never
        # turn an unreadable registry row into permission to delete payloads.
        payload = read_project_record(store, record)
        try:
            project = Project.model_validate(payload)
        except ValidationError as exc:
            raise RuntimeError(
                f"Invalid stored project metadata for {record['id']}"
            ) from exc
        if project.id != record["id"]:
            raise RuntimeError(f"Stored project identity does not match {record['id']}")
        if payload_id is not None:
            references.add(payload_id)
    payloads = (
        {row["id"] for row in _records(client, PROJECT_PAYLOADS, ["id"])}
        if client.has_collection(PROJECT_PAYLOADS)
        else set()
    )
    if not references.issubset(payloads):
        raise RuntimeError("A referenced project payload disappeared during audit.")
    signature = hashlib.sha256(
        json.dumps(
            sorted(records, key=lambda row: row["id"]),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "registry_sha256": signature,
        "project_count": len(records),
        "referenced_payload_ids": sorted(references),
        "payload_ids": sorted(payloads),
        "orphan_payload_ids": sorted(payloads - references),
    }


def reconcile_project_payloads(
    store, registry, *, writers_quiesced=False, batch_size=100
):
    """Delete only unreferenced payloads after two matching, validated snapshots.

    After interruption, invoke again: each successful delete is durable and the
    next audit discovers the remaining work. No local journal is authoritative.
    """
    if not writers_quiesced:
        raise ValueError("Stop all project writers and acknowledge writers_quiesced.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    before = audit_project_payloads(store, registry)
    confirmed = audit_project_payloads(store, registry)
    if before != confirmed:
        raise RuntimeError("Project state changed between audits; no payloads deleted.")
    candidates = before["orphan_payload_ids"]
    for offset in range(0, len(candidates), batch_size):
        store.client.delete(
            collection_name=PROJECT_PAYLOADS,
            ids=candidates[offset : offset + batch_size],
            using=store.client._using,
        )
    after = audit_project_payloads(store, registry)
    if (
        before["registry_sha256"] != after["registry_sha256"]
        or before["referenced_payload_ids"] != after["referenced_payload_ids"]
        or after["orphan_payload_ids"]
    ):
        raise RuntimeError(
            "Project state changed during cleanup; keep writers stopped and audit again."
        )
    return {"before": before, "after": after, "deleted_payload_ids": candidates}
