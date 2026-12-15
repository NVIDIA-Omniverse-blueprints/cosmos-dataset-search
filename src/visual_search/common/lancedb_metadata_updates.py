# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Existing-row metadata patches for the embedded, single-host LanceDB store."""

import re
from pathlib import Path

import pyarrow as pa
from pymilvus import DataType

from src.haystack.components.lancedb.document_store import (
    _CAPTION_CLIP,
    _CAPTION_COLUMNS,
    _META,
    _json,
    _native_json_schema,
)
from src.haystack.components.lancedb.filter_utils import sql_literal
from src.haystack.components.lancedb.numeric_json_indexes import numeric_index_values

from .metadata_updates import (
    COLLECTION_GENERATION_ERROR,
    CONTROL_FIELDS,
    MAX_BATCH_BYTES,
    PROTECTED_FIELDS,
    MetadataValidationError,
    validate_field_value,
    validate_json_size,
)


class LanceMetadataTarget:
    def __init__(self, store, collection_name, columns, *, collection_generation=None):
        self.store = store
        self.name = collection_name
        with store._write_lock():
            self.config = store._config(self.name)
            if (
                collection_generation is not None
                and self.config.get("generation") != collection_generation
            ):
                raise MetadataValidationError(COLLECTION_GENERATION_ERROR)
            self.identity = self._identity()
            schema = store._table(self.name).schema
        self.fields = {}
        for field in self.config["metadata"]["fields"]:
            self.fields[field["name"]] = {
                "name": field["name"],
                "type": DataType[field["dtype"]],
                "element_type": (
                    DataType[field["element_dtype"]]
                    if field.get("element_dtype")
                    else None
                ),
                "params": {
                    key: field[key]
                    for key in ("max_length", "max_capacity")
                    if field.get(key) is not None
                },
            }
        metadata = set(columns) - CONTROL_FIELDS
        protected = (
            PROTECTED_FIELDS
            | _CAPTION_COLUMNS
            | (set(schema.names) - self.fields.keys())
        )
        forbidden = metadata & protected | {
            name for name in metadata if name.startswith("_cvds_")
        }
        if forbidden:
            raise MetadataValidationError(
                "Metadata updates cannot modify identity, content, vector, or internal response fields: "
                + ", ".join(sorted(forbidden))
            )
        if any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,254}", name) for name in metadata
        ):
            raise MetadataValidationError("Metadata columns must be valid field names.")
        if (
            not self.config["metadata"]["allow_dynamic_schema"]
            and metadata - self.fields.keys()
        ):
            raise MetadataValidationError(
                "Unknown metadata columns with dynamic fields disabled."
            )

    def _identity(self):
        info = (Path(self.store.uri) / f"{self.name}.lance").stat()
        return info.st_dev, info.st_ino

    def _prepare(self, rows):
        # Called under the store lock in both preflight and write phases. A fresh
        # table handle observes peer-worker commits and avoids stale JSON merges.
        if (
            self._identity() != self.identity
            or self.store._config(self.name) != self.config
        ):
            raise MetadataValidationError(
                "Target LanceDB collection changed during the metadata job."
            )
        table = self.store._table(self.name)
        schema = table.schema
        ids = [row["id"] for row in rows]
        columns = ["id", _META, *self.fields]
        if _CAPTION_CLIP in schema.names:
            columns.append(_CAPTION_CLIP)
        existing = (
            table.search()
            .where("id IN (" + ",".join(sql_literal(value) for value in ids) + ")")
            .select(columns)
            .limit(None)
            .to_arrow()
        )
        if existing.nbytes > MAX_BATCH_BYTES:
            raise MetadataValidationError(
                "Stored metadata batch exceeds 16 MiB; reduce batch_size."
            )
        previous = {row["id"]: row for row in existing.to_pylist()}
        missing = set(ids) - previous.keys()
        if missing:
            raise MetadataValidationError(
                f"{len(missing)} document IDs in this batch do not exist; no new documents are inserted."
            )
        if len(previous) != len(existing):
            raise MetadataValidationError(
                "Target LanceDB collection contains duplicate document IDs."
            )
        updates, proposed, invalidated = [], [], set()
        for row in rows:
            patch = {key: value for key, value in row.items() if key != "id"}
            for name, value in patch.items():
                if name in self.fields:
                    validate_field_value(value, self.fields[name])
            old = previous[row["id"]]
            meta = self.store._decode(old, schema)
            meta.pop("id")
            # Caption embeddings encode caption text and its source identity.
            # Clear stale derived vectors without reading/re-uploading vectors.
            changed_caption = any(
                key in patch and patch[key] != meta.get(key)
                for key in ("caption", "caption_model")
            )
            meta.update(patch)
            if old.get(_CAPTION_CLIP) is not None and changed_caption:
                invalidated.add(row["id"])
            proposed.append({**meta, "id": row["id"]})
            validate_json_size(meta, "metadata")
            update = {"id": row["id"], _META: _json(meta)}
            for name, field in self.fields.items():
                # Preserve unpatched physical values, which are authoritative
                # over the JSON copy on collections written by older adapters.
                update[name] = (
                    _json(meta[name])
                    if field["type"] == DataType.JSON and meta[name] is not None
                    else meta[name]
                )
            update.update(
                numeric_index_values(self.config.get("json_numeric_indexes", {}), meta)
            )
            updates.append(update)
        bindings = self.store._caption_bindings_for_write(self.name, proposed)
        preserved = self.store._preserved_caption_bindings(
            self.name, proposed, bindings
        )
        invalidated.update(bindings.keys() - preserved)
        # Clear invalid bindings before publishing competing identities in a
        # preserved group; a later partial-merge failure must not leave stale
        # vectors attached to a key that has already moved to another row.
        groups = {True: [], False: []}
        for update in updates:
            invalidate_caption = update["id"] in invalidated
            if invalidate_caption:
                update.update({key: None for key in _CAPTION_COLUMNS})
            groups[invalidate_caption].append(update)
        peer_invalidated = invalidated - previous.keys()
        payloads = (
            [self.store._caption_clear_payload(table, peer_invalidated)]
            if peer_invalidated
            else []
        )
        for updates in groups.values():
            if not updates:
                continue
            names = set(updates[0])
            partial_schema = pa.schema(
                [field for field in _native_json_schema(schema) if field.name in names]
            )
            try:
                payloads.append(pa.Table.from_pylist(updates, schema=partial_schema))
            except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
                raise MetadataValidationError(
                    "Metadata does not match the LanceDB collection schema."
                ) from exc
        if sum(payload.nbytes for payload in payloads) > MAX_BATCH_BYTES:
            raise MetadataValidationError(
                "Merged metadata batch exceeds 16 MiB; reduce batch_size."
            )
        return table, payloads

    def validate(self, rows):
        with self.store._write_lock():
            self._prepare(rows)

    def apply(self, rows, progress):
        with self.store._write_lock():
            table, payloads = self._prepare(rows)
            for payload in payloads:
                # No insert clause: a missing row can never create a vectorless
                # document. Columns absent from the payload stay untouched.
                result = (
                    table.merge_insert("id").when_matched_update_all().execute(payload)
                )
                if result.num_updated_rows != len(payload):
                    raise RuntimeError(
                        "LanceDB did not acknowledge every metadata update."
                    )
