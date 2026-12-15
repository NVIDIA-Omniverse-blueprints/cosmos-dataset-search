# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native LanceDB document storage with durable CVDS registries and bulk jobs.

The supported topology is one host/pod with a persistent local filesystem.
Writes across threads and worker processes use one advisory lock; reads check
the latest committed table version. Lance commits are synchronous and durable.
No Milvus connection or Milvus server operations occur in this implementation.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import lancedb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from lancedb.index import BTree

from haystack.dataclasses import Document
from haystack.document_stores.types import DuplicatePolicy
from src.haystack.components.caption.caption_identity import (
    ALIAS_FIELDS,
    caption_identity_filter,
    resolve_caption_keys,
)
from src.haystack.components.document_identity import reject_upload_identity
from src.haystack.components.lancedb.bulk_import import (
    BulkImportConfig,
    last_wins_indices,
    open_parquet_source,
    validate_footer,
)
from src.haystack.components.lancedb.bulk_import import vectors as bulk_vectors
from src.haystack.components.lancedb.filter_utils import (
    compile_filter,
    quote_identifier,
    sql_literal,
)
from src.haystack.components.lancedb.numeric_json_indexes import (
    indexed_numeric_column,
    is_numeric_index_column,
    numeric_index_fields,
    numeric_index_values,
    validate_numeric_indexes,
)
from src.haystack.components.lancedb.session_cache import configured_cache
from src.haystack.components.milvus.schema_utils import MetadataConfig
from src.haystack.serializer import SerializerMixin
from src.visual_search.exceptions import InputValidationError, ProjectPayloadReadError

logger = logging.getLogger(__name__)
ID_FIELD = "id"
VECTOR_FIELD = "embedding"
COLL_META = "_collection_registry"
PROJ_META = "_project_registry"
DATASET_META = "_dataset_registry"
_CONFIG = "_cvds_table_config"
_JOBS = "_cvds_bulk_jobs"
_META = "_cvds_meta"
_CAPTION_VECTOR = "caption_embedding"
_CAPTION_CLIP = "_cvds_caption_clip_id"
_CAPTION_MODEL = "_cvds_caption_model"
_CAPTION_SOURCE = "_cvds_caption_source"
_CAPTION_COLUMNS = {_CAPTION_VECTOR, _CAPTION_CLIP, _CAPTION_MODEL, _CAPTION_SOURCE}
_REGISTRIES = {COLL_META, PROJ_META, DATASET_META, _CONFIG, _JOBS}
_LOCKS: dict[str, Any] = {}
_LOCKS_GUARD = threading.Lock()
_EXECUTORS: dict[tuple[str, int], ThreadPoolExecutor] = {}
_READ_CACHE_SIZE = 128


def _metric(similarity):
    aliases = {
        "ip": "IP",
        "dot": "IP",
        "dot_product": "IP",
        "cosine": "COSINE",
        "l2": "L2",
        "euclidean": "L2",
    }
    try:
        return aliases[similarity.lower()]
    except (KeyError, AttributeError) as exc:
        raise InputValidationError(
            f"Unsupported similarity metric {similarity!r}."
        ) from exc


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _native_json_schema(schema):
    """Lance exposes JSONB storage fields; writes require Arrow's JSON extension."""
    return pa.schema(
        [
            (
                pa.field(field.name, pa.json_(), nullable=field.nullable)
                if (field.metadata or {}).get(b"ARROW:extension:name") == b"lance.json"
                else field
            )
            for field in schema
        ],
        metadata=schema.metadata,
    )


def _process_identity():
    # Linux process start time avoids mistaking a reused PID for a surviving job.
    try:
        return (
            Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
        )
    except OSError:
        return ""


class LanceDBDocumentStore(SerializerMixin):
    backend = "lancedb"

    def __init__(
        self,
        uri: str,
        *,
        api_key: str | None = None,
        database: str | None = None,
        embedding_dim: int = 768,
        similarity: str = "dot_product",
        index_cache_size_bytes: int | None = None,
        metadata_cache_size_bytes: int | None = None,
    ):
        if not uri or "://" in str(uri) or str(uri) == ":memory:":
            raise InputValidationError(
                "LANCEDB_URI must be a persistent local directory."
            )
        if api_key or database:
            raise InputValidationError(
                "Embedded LanceDB does not accept api_key/database; use LANCEDB_URI."
            )
        if embedding_dim <= 0:
            raise InputValidationError("Embedding dimension must be positive.")
        self._bulk_import_config = BulkImportConfig.from_env()
        self.uri = str(Path(uri).expanduser().resolve())
        self.api_key = api_key
        self.database = database
        self.embedding_dim = embedding_dim
        self.similarity = similarity
        self.metric_type = _metric(similarity)
        self.dummy_data = [0.0] * embedding_dim
        self.index_cache_size_bytes = index_cache_size_bytes
        self.metadata_cache_size_bytes = metadata_cache_size_bytes
        self._session_cache = configured_cache(
            index_cache_size_bytes, metadata_cache_size_bytes
        )
        Path(self.uri).mkdir(parents=True, exist_ok=True)
        with _LOCKS_GUARD:
            self._lock, self._local = _LOCKS.setdefault(
                self.uri, (threading.RLock(), threading.local())
            )
        self._db = lancedb.connect(
            self.uri,
            read_consistency_interval=timedelta(0),
            session=self._session_cache.session if self._session_cache else None,
        )
        self._read_cache = OrderedDict()
        self._read_cache_lock = threading.Lock()
        self.client = _LanceClient(self)
        with self._write_lock():
            for name in _REGISTRIES:
                try:
                    self._db.open_table(name)
                except ValueError as exc:
                    if "was not found" not in str(exc) and "does not exist" not in str(
                        exc
                    ):
                        raise
                    self._db.create_table(
                        name,
                        schema=pa.schema([("id", pa.string()), ("data", pa.json_())]),
                    )

    @property
    def using_alias(self):
        return self.uri

    @contextmanager
    def _write_lock(self, *, wait=True):
        if not self._lock.acquire(blocking=wait):
            yield False
            return
        try:
            depth = getattr(self._local, "depth", 0)
            self._local.depth = depth + 1
            try:
                if depth:
                    yield True
                else:
                    with open(Path(self.uri) / ".cvds-write.lock", "a+b") as handle:
                        try:
                            fcntl.flock(
                                handle.fileno(),
                                fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB),
                            )
                        except BlockingIOError:
                            yield False
                            return
                        try:
                            yield True
                        finally:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                self._local.depth = depth
        finally:
            self._lock.release()

    def collection_creation_lock(self):
        """Serialize collection provisioning and registry publication locally."""
        return self._write_lock()

    def _table(self, name):
        return self._db.open_table(name)

    def _registry_get(self, table_name, ids=None, *, errors=None):
        if ids is not None and not ids:
            return []
        table = self._table(table_name)
        cache_key = None
        if table_name in {_CONFIG, COLL_META} and ids is not None and len(ids) == 1:
            cache_key = (table_name, str(ids[0]))
            # Check the committed revision on every read, including peer-worker
            # writes. Directory identity also distinguishes restored/recreated
            # registries whose native version numbers can start over.
            identity = (Path(self.uri) / f"{table_name}.lance").stat()
            revision = (
                identity.st_dev,
                identity.st_ino,
                identity.st_ctime_ns,
                table.version,
            )
            with self._read_cache_lock:
                cached = self._read_cache.get(cache_key)
                if cached is not None and cached[0] == revision:
                    self._read_cache.move_to_end(cache_key)
                    return deepcopy(cached[1])
        query = table.search().limit(None)
        if ids is not None:
            query = query.where(
                "id IN (" + ",".join(sql_literal(str(value)) for value in ids) + ")"
            )
        records = []
        # Native query/I/O failures remain store-wide errors. Only a malformed
        # project row can be omitted from an explicitly partial project list.
        for row in query.to_list():
            if table_name != PROJ_META:
                records.append(json.loads(row["data"]))
                continue
            try:
                record = json.loads(row["data"])
                if not isinstance(record, dict) or record.get("id") != row["id"]:
                    raise ValueError("Project identity does not match its registry")
            except (ValueError, TypeError) as exc:
                message = f"Invalid stored payload for project {row['id']}"
                if errors is None:
                    raise ProjectPayloadReadError(message) from exc
                errors.append(
                    {
                        "project_id": row["id"],
                        "code": "project_payload_unavailable",
                        "message": message,
                    }
                )
            else:
                records.append(record)
        if cache_key is not None and records and table.version == revision[-1]:
            # A concurrent commit during the query must not be cached against
            # an older revision. Return independent values to callers, some of
            # which modify configuration before committing it.
            with self._read_cache_lock:
                self._read_cache[cache_key] = (revision, deepcopy(records))
                self._read_cache.move_to_end(cache_key)
                while len(self._read_cache) > _READ_CACHE_SIZE:
                    self._read_cache.popitem(last=False)
        return records

    def _registry_write(self, table_name, key, data):
        with self._write_lock():
            table = self._table(table_name)
            rows = pa.Table.from_pylist(
                [{"id": str(key), "data": _json(data)}],
                schema=_native_json_schema(table.schema),
            )
            table.merge_insert(
                "id"
            ).when_matched_update_all().when_not_matched_insert_all().execute(rows)

    def _registry_register(self, table_name, key, data):
        with self._write_lock():
            if self._registry_get(table_name, [key]):
                raise ValueError(f"ID {key!r} already registered.")
            self._registry_write(table_name, key, data)

    def _registry_update(self, table_name, key, updates):
        with self._write_lock():
            records = self._registry_get(table_name, [key])
            if not records:
                raise KeyError(key)
            records[0].update(updates)
            self._registry_write(table_name, key, records[0])

    def _registry_delete(self, table_name, key, *, require_exists=False):
        with self._write_lock():
            table = self._table(table_name)
            predicate = "id = " + sql_literal(str(key))
            if require_exists and table.count_rows(predicate) == 0:
                raise KeyError(key)
            table.delete(predicate)

    def _config(self, name):
        records = self._registry_get(_CONFIG, [name])
        if not records:
            raise KeyError(f"No LanceDB schema configuration for {name!r}.")
        return records[0]

    def _table_generation(self, name):
        """Bind existing tables to an incarnation before accepting async work."""
        with self._write_lock():
            config = self._config(name)
            self._table(name)  # Do not migrate an orphaned configuration record.
            if not config.get("generation"):
                # Older stores have no generation. Upgrade once under the same
                # lock used by table creation/deletion and import submission.
                config["generation"] = str(uuid4())
                self._registry_write(_CONFIG, name, config)
            return config["generation"]

    def create_index(
        self,
        index: str,
        collection_config=None,
        index_config=None,
        metadata_config=None,
    ):
        with self._write_lock():
            index_config = dict(index_config or {})
            existing = self._registry_get(_CONFIG, [index])
            if existing:
                if "index_type" not in index_config:
                    # Defaults apply to new collections only. Reopening an
                    # existing FLAT collection must not change its index, and
                    # an existing IVF index keeps its partition count.
                    index_config["index_type"] = existing[0]["index_type"]
                    if existing[0]["index_type"] == "IVF_FLAT":
                        index_config.setdefault(
                            "params", {"num_partitions": existing[0]["num_partitions"]}
                        )
                index_config.setdefault(
                    "scalar_indexes", existing[0].get("scalar_indexes", {})
                )
                index_config.setdefault(
                    "json_numeric_indexes", existing[0].get("json_numeric_indexes", {})
                )
            self._create_table(
                index,
                self.embedding_dim,
                collection_config or {},
                index_config,
                metadata_config or MetadataConfig(),
            )

    def _create_table(
        self, index, dimension, collection_config, index_config, metadata_config
    ):
        if (
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,254}", index)
            or index in _REGISTRIES
        ):
            raise InputValidationError("Invalid or reserved collection name.")
        if (
            set(collection_config) - {"consistency_level"}
            or collection_config.get("consistency_level", "Strong") != "Strong"
        ):
            raise InputValidationError(
                "LanceDB collection_config supports only consistency_level=Strong; Milvus shard/partition/properties options do not apply."
            )
        unknown = set(index_config) - {
            "index_type",
            "metric_type",
            "params",
            "scalar_indexes",
            "json_numeric_indexes",
        }
        index_type = index_config.get("index_type", "IVF_FLAT").upper()
        params = index_config.get("params", {})
        if unknown or index_type not in {"FLAT", "IVF_FLAT"}:
            raise InputValidationError("LanceDB supports index_type FLAT or IVF_FLAT.")
        if (
            _metric(index_config.get("metric_type", self.metric_type))
            != self.metric_type
        ):
            raise InputValidationError(
                "Index metric must match the pipeline embedding metric."
            )
        if not isinstance(params, dict) or set(params) - {"num_partitions"}:
            raise InputValidationError(
                "LanceDB index params support only num_partitions."
            )
        if index_type == "FLAT" and params:
            raise InputValidationError("FLAT does not accept index params.")
        partitions = params.get("num_partitions", 32)
        if (
            not isinstance(partitions, int)
            or isinstance(partitions, bool)
            or partitions < 1
        ):
            raise InputValidationError("num_partitions must be a positive integer.")
        fields = [
            pa.field("id", pa.string(), nullable=False),
            pa.field("embedding", pa.list_(pa.float32(), dimension), nullable=False),
            pa.field("content", pa.string()),
            pa.field(_META, pa.json_()),
        ]
        reserved = {field.name for field in fields} | _CAPTION_COLUMNS
        for field in metadata_config.fields:
            if field.dtype.value == "ARRAY" and field.element_dtype.value == "JSON":
                raise InputValidationError(
                    "LanceDB does not support ARRAY(JSON) metadata."
                )
            if field.name in reserved or field.name.startswith("_cvds_"):
                raise InputValidationError(
                    f"Reserved or duplicate metadata field {field.name!r}."
                )
            reserved.add(field.name)
            dtype = (
                pa.json_() if field.dtype.value == "JSON" else field.to_pyarrow_type()
            )
            fields.append(pa.field(field.name, dtype))
        scalar_indexes = index_config.get("scalar_indexes", {})
        scalar_fields = {
            field.name
            for field in metadata_config.fields
            if field.dtype.value not in {"JSON", "ARRAY"}
        }
        if not isinstance(scalar_indexes, dict) or any(
            field not in scalar_fields
            or not isinstance(kind, str)
            or kind.upper() != "BTREE"
            for field, kind in scalar_indexes.items()
        ):
            raise InputValidationError(
                "scalar_indexes must map declared scalar metadata fields to BTREE; "
                "dynamic, internal, JSON and ARRAY fields are not supported."
            )
        scalar_indexes = {field: "BTREE" for field in scalar_indexes}
        json_numeric_indexes = validate_numeric_indexes(
            index_config.get("json_numeric_indexes", {}), metadata_config
        )
        fields.extend(numeric_index_fields(json_numeric_indexes))
        config = {
            "dimension": dimension,
            "metric_type": self.metric_type,
            "metadata": metadata_config.model_dump(mode="json"),
            "index_type": index_type,
            "num_partitions": partitions,
        }
        if scalar_indexes:
            config["scalar_indexes"] = scalar_indexes
        if json_numeric_indexes:
            config["json_numeric_indexes"] = json_numeric_indexes
        with self._write_lock():
            if index in self.client.list_collections():
                existing = self._registry_get(_CONFIG, [index])
                if json_numeric_indexes:
                    schema = self._table(index).schema
                    if any(
                        indexed_numeric_column(schema, key) is None
                        for key in json_numeric_indexes
                    ):
                        raise InputValidationError(
                            "Collection numeric JSON index markers do not match its configuration."
                        )
                if not existing:
                    table = self._table(index)
                    expected = pa.schema(fields)
                    if table.count_rows() or not _native_json_schema(
                        table.schema
                    ).equals(expected, check_metadata=False):
                        raise InputValidationError(
                            "Collection has no schema configuration and cannot be recovered automatically."
                        )
                    # Recover an interrupted empty-table creation. No data can
                    # be written through this adapter before config exists.
                    config["generation"] = str(uuid4())
                    self._registry_write(_CONFIG, index, config)
                    return
                settings = {
                    key: value
                    for key, value in existing[0].items()
                    if key != "generation"
                }
                if not settings.get("scalar_indexes"):
                    settings.pop("scalar_indexes", None)
                if not settings.get("json_numeric_indexes"):
                    settings.pop("json_numeric_indexes", None)
                if settings != config:
                    raise InputValidationError(
                        "Collection already exists with different schema/index settings."
                    )
                self._table_generation(index)
                return
            self._db.create_table(index, schema=pa.schema(fields))
            try:
                config["generation"] = str(uuid4())
                self._registry_write(_CONFIG, index, config)
            except Exception:
                self._db.drop_table(index, ignore_missing=True)
                raise

    def _caption_table(self, collection_name, *, allow_missing=False):
        if self.client.has_collection(collection_name + "_caption_emb"):
            raise InputValidationError(
                "Legacy Lance caption companion exists. Export/back up and remove "
                "the legacy companion with the prior image, then re-upload caption "
                "parquet into the base collection. Automatic migration is not supported."
            )
        # Only deletion accepts confirmed absence. Listing/open failures must
        # still propagate so an unavailable backend cannot look like empty data.
        if allow_missing and not self.client.has_collection(collection_name):
            return None
        table = self._table(collection_name)
        present = _CAPTION_COLUMNS.intersection(table.schema.names)
        if present and present != _CAPTION_COLUMNS:
            raise InputValidationError(
                "Incomplete or conflicting caption column schema."
            )
        if present:
            dtype = table.schema.field(_CAPTION_VECTOR).type
            if (
                not pa.types.is_fixed_size_list(dtype)
                or dtype.value_type != pa.float32()
            ):
                raise InputValidationError("Invalid caption embedding column schema.")
        return table

    def _ensure_caption_columns(self, table, embedding_dim):
        if (
            not isinstance(embedding_dim, int)
            or isinstance(embedding_dim, bool)
            or embedding_dim <= 0
        ):
            raise InputValidationError("Caption embedding dimension must be positive.")
        if _CAPTION_VECTOR in table.schema.names:
            if table.schema.field(_CAPTION_VECTOR).type.list_size == embedding_dim:
                return
            if table.count_rows(f'"{_CAPTION_VECTOR}" IS NOT NULL'):
                raise InputValidationError(
                    "Caption embedding dimension conflicts with the existing column; "
                    "delete caption embeddings before changing its dimension."
                )
            # Only an empty vector column can change dimension. Dropping all
            # caption columns makes an interrupted schema replacement retryable.
            table.drop_columns(sorted(_CAPTION_COLUMNS))
        table.add_columns(
            [
                pa.field(_CAPTION_VECTOR, pa.list_(pa.float32(), embedding_dim)),
                pa.field(_CAPTION_CLIP, pa.string()),
                pa.field(_CAPTION_MODEL, pa.string()),
                pa.field(_CAPTION_SOURCE, pa.string()),
            ]
        )

    def has_caption_embeddings(self, collection_name):
        table = self._caption_table(collection_name)
        return _CAPTION_VECTOR in table.schema.names and bool(
            table.count_rows(f'"{_CAPTION_VECTOR}" IS NOT NULL')
        )

    def caption_collection_generation(self, collection_name):
        """Capture the native generation before slow caption inference."""
        return self._table_generation(collection_name)

    def upsert_caption_embeddings(
        self, collection_name, records, embedding_dim, *, expected_generation=None
    ):
        """Update captions on matching base rows in one partial-column commit."""
        if (
            not isinstance(embedding_dim, int)
            or isinstance(embedding_dim, bool)
            or embedding_dim <= 0
        ):
            raise InputValidationError("Caption embedding dimension must be positive.")
        if not records:
            return 0
        with self._write_lock():
            if expected_generation is not None:
                try:
                    current_generation = self._table_generation(collection_name)
                except (KeyError, ValueError) as exc:
                    raise InputValidationError(
                        "Collection changed during caption inference; retry using the current collection."
                    ) from exc
                if current_generation != expected_generation:
                    raise InputValidationError(
                        "Collection changed during caption inference; retry using the current collection."
                    )
            table = self._caption_table(collection_name)
            config = self._config(collection_name)
            metadata = MetadataConfig(**config["metadata"])
            static = {field.name: field for field in metadata.fields}
            if not metadata.allow_dynamic_schema and {"caption", "caption_model"} - set(
                static
            ):
                raise InputValidationError(
                    "Caption upload requires caption/caption_model metadata fields "
                    "or dynamic metadata."
                )
            by_clip = {}
            for source in records:
                record = dict(source)
                clip_id = record.get("clip_id", record.get("id"))
                if (
                    not isinstance(clip_id, str)
                    or not clip_id
                    or len(clip_id.encode("utf-8")) > 255
                    or ("id" in record and record["id"] != clip_id)
                ):
                    raise InputValidationError(
                        "Caption records require a consistent clip ID."
                    )
                try:
                    vector = np.asarray(record.get("embedding"), dtype=np.float32)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise InputValidationError(
                        "Caption embedding requires numeric values."
                    ) from exc
                if vector.shape != (embedding_dim,) or not np.isfinite(vector).all():
                    raise InputValidationError(
                        f"Caption embedding must contain {embedding_dim} finite numbers."
                    )
                if config["metric_type"] == "COSINE" and not np.any(vector):
                    raise InputValidationError(
                        "COSINE caption embeddings must have nonzero norm."
                    )
                for field, limit in (
                    ("caption", None),
                    ("model_name", 128),
                    ("data_source", 512),
                ):
                    value = record.get(field)
                    if not isinstance(value, str) or (
                        limit and len(value.encode("utf-8")) > limit
                    ):
                        raise InputValidationError(f"Invalid caption {field!r}.")
                by_clip[clip_id] = {**record, "embedding": vector.tolist()}

            identity = caption_identity_filter(list(by_clip))
            schema = table.schema
            base_rows = (
                table.search()
                .where(compile_filter(identity, schema))
                .select(self.client._physical_columns(["*"], schema))
                .limit(None)
                .to_list()
            )
            updates = []
            matched = set()
            bindings = resolve_caption_keys(
                [self._document(self._decode(row, schema)) for row in base_rows],
                by_clip,
            )
            bound_keys = set(bindings.values())
            for row in base_rows:
                document = self._decode(row, schema)
                keys = [
                    document.get("clip_id"),
                    document["id"],
                    *(document.get(field) for field in ALIAS_FIELDS),
                ]
                candidates = list(
                    dict.fromkeys(
                        str(key)
                        for key in keys
                        if key is not None and str(key) in by_clip
                    )
                )
                if len(candidates) > 1 and any(
                    candidate not in bound_keys for candidate in candidates
                ):
                    raise InputValidationError(
                        "Caption IDs ambiguously match the same base document."
                    )
                if row["id"] not in bindings:
                    continue
                clip_id = bindings[row["id"]]
                matched.add(clip_id)
                caption = by_clip[clip_id]
                meta = json.loads(row.get(_META) or "{}")
                meta.update(
                    caption=caption["caption"], caption_model=caption["model_name"]
                )
                update = {
                    "id": row["id"],
                    _META: _json(meta),
                    _CAPTION_VECTOR: caption["embedding"],
                    _CAPTION_CLIP: clip_id,
                    _CAPTION_MODEL: caption["model_name"],
                    _CAPTION_SOURCE: caption["data_source"],
                    **numeric_index_values(
                        config.get("json_numeric_indexes", {}), meta
                    ),
                }
                for field in ("caption", "caption_model"):
                    if field in static:
                        value = meta[field]
                        definition = static[field]
                        if (
                            definition.dtype.value == "VARCHAR"
                            and len(value.encode("utf-8")) > definition.max_length
                        ):
                            raise InputValidationError(
                                f"Invalid VARCHAR value for {field!r}."
                            )
                        update[field] = (
                            _json(value) if definition.dtype.value == "JSON" else value
                        )
                updates.append(update)
            if set(by_clip) - matched:
                raise InputValidationError(
                    "Caption clip IDs do not match base documents: "
                    + ", ".join(sorted(set(by_clip) - matched)[:10])
                )
            # Validate the complete partial payload before the optional schema
            # addition; no vector/metadata commit occurs for a malformed batch.
            fields = [
                schema.field("id"),
                pa.field(_META, pa.json_()),
                pa.field(_CAPTION_VECTOR, pa.list_(pa.float32(), embedding_dim)),
                pa.field(_CAPTION_CLIP, pa.string()),
                pa.field(_CAPTION_MODEL, pa.string()),
                pa.field(_CAPTION_SOURCE, pa.string()),
            ]
            fields.extend(
                _native_json_schema(schema).field(name)
                for name in ("caption", "caption_model")
                if name in static
            )
            fields.extend(numeric_index_fields(config.get("json_numeric_indexes", {})))
            try:
                payload = pa.Table.from_pylist(updates, schema=pa.schema(fields))
            except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
                raise InputValidationError(f"Invalid caption metadata: {exc}") from exc
            self._ensure_caption_columns(table, embedding_dim)
            table.merge_insert("id").when_matched_update_all().execute(payload)
            return len(updates)

    def clear_caption_embeddings(self, collection_name):
        """Clear only vectors/provenance; retain base rows and caption text."""
        with self._write_lock():
            table = self._caption_table(collection_name)
            if _CAPTION_VECTOR not in table.schema.names:
                return 0
            predicate = f'"{_CAPTION_VECTOR}" IS NOT NULL'
            count = table.count_rows(predicate)
            if count:
                table.update(
                    where=predicate, values={name: None for name in _CAPTION_COLUMNS}
                )
            return count

    def clear_caption_data(self, collection_name):
        """Remove caption text and vectors, preserving every visual column.

        Partial-column commits avoid rebuilding visual vectors. The native write
        lock spans the bounded scan and all commits, so other CVDS writers cannot
        interleave. A failed chunk can be retried without touching cleared rows.
        """
        with self._write_lock():
            table = self._caption_table(collection_name, allow_missing=True)
            if table is None:
                return {"rows_cleared": 0, "documents_metadata_cleared": 0}
            schema = _native_json_schema(table.schema)
            caption_columns = _CAPTION_COLUMNS.intersection(schema.names)
            text_columns = {"caption", "caption_model"}.intersection(schema.names)
            columns = ["id", _META, *sorted(caption_columns | text_columns)]
            payload_schema = pa.schema([schema.field(name) for name in columns])
            vectors_cleared = 0
            metadata_cleared = 0
            batches = table.search().select(columns).limit(None).to_batches(500)
            for batch in batches:
                updates = []
                for row in batch.to_pylist():
                    metadata = json.loads(row.get(_META) or "{}")
                    has_vector = row.get(_CAPTION_VECTOR) is not None
                    has_provenance = any(
                        row.get(name) is not None for name in caption_columns
                    )
                    has_metadata = any(
                        metadata.get(name) not in (None, "")
                        or row.get(name) not in (None, "")
                        for name in ("caption", "caption_model")
                    )
                    if not has_provenance and not has_metadata:
                        continue
                    metadata.pop("caption", None)
                    metadata.pop("caption_model", None)
                    updates.append(
                        {
                            "id": row["id"],
                            _META: _json(metadata),
                            **{name: None for name in caption_columns | text_columns},
                        }
                    )
                    vectors_cleared += int(has_vector)
                    metadata_cleared += int(has_metadata)
                if updates:
                    payload = pa.Table.from_pylist(updates, schema=payload_schema)
                    # This partial payload intentionally nulls caption vectors;
                    # visual vectors are excluded and remain unchanged.
                    result = (
                        table.merge_insert("id")
                        .when_matched_update_all()
                        .execute(payload, on_bad_vectors="null")
                    )
                    if result.num_updated_rows != len(payload):
                        raise RuntimeError(
                            "LanceDB did not acknowledge every caption cleanup."
                        )
            return {
                "rows_cleared": vectors_cleared,
                "documents_metadata_cleared": metadata_cleared,
            }

    def filter_caption_documents(
        self,
        collection_name,
        clip_ids,
        filters=None,
        return_embedding=False,
        include_caption_identity=False,
    ):
        table = self._caption_table(collection_name)
        if not clip_ids or _CAPTION_VECTOR not in table.schema.names:
            return []
        schema = table.schema
        predicate = (
            f'"{_CAPTION_VECTOR}" IS NOT NULL AND "{_CAPTION_CLIP}" IN ('
            + ",".join(sql_literal(value) for value in clip_ids)
            + ") AND ("
            + compile_filter(filters, schema)
            + ")"
        )
        fields = ["*", "embedding"] if return_embedding else ["*"]
        columns = self.client._physical_columns(fields, schema)
        if include_caption_identity:
            columns.append(_CAPTION_CLIP)
        rows = table.search().where(predicate).select(columns).limit(None).to_list()
        documents = [
            self._document(self._decode(row, schema), return_embedding) for row in rows
        ]
        return (
            list(zip(documents, [row[_CAPTION_CLIP] for row in rows]))
            if include_caption_identity
            else documents
        )

    def search_caption_embeddings(
        self, collection_name, query_embeddings, limit, filters=None
    ):
        table = self._caption_table(collection_name)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
            raise InputValidationError("Caption search requires a positive limit.")
        schema = table.schema
        if _CAPTION_VECTOR not in schema.names:
            return [[] for _ in query_embeddings]
        dimension = schema.field(_CAPTION_VECTOR).type.list_size
        metric = self._config(collection_name)["metric_type"]
        predicate = (
            f'"{_CAPTION_VECTOR}" IS NOT NULL AND ('
            + compile_filter(filters, schema)
            + ")"
        )
        # Only an upper bound is needed for adaptive over-fetch. Counting the
        # filtered rows would scan caption vectors/metadata before every search.
        total = table.count_rows()
        results = []
        for source in query_embeddings:
            try:
                vector = np.asarray(source, dtype=np.float32)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InputValidationError(
                    "Caption query embedding requires numeric values."
                ) from exc
            if vector.shape != (dimension,) or not np.isfinite(vector).all():
                raise InputValidationError(
                    f"Caption query embedding must have {dimension} finite values."
                )
            if metric == "COSINE" and not np.any(vector):
                raise InputValidationError(
                    "COSINE caption query embeddings must have nonzero norm."
                )
            requested = min(max(limit * 2, 32), total)
            hits = []
            while requested:
                rows = (
                    table.search(vector, vector_column_name=_CAPTION_VECTOR)
                    .distance_type(
                        {"IP": "dot", "COSINE": "cosine", "L2": "l2"}[metric]
                    )
                    .where(predicate, prefilter=True)
                    .bypass_vector_index()
                    .select(["id", _CAPTION_CLIP, "_distance"])
                    .limit(requested)
                    .to_list()
                )
                hits, seen = [], set()
                for row in rows:
                    clip_id = row[_CAPTION_CLIP]
                    if clip_id in seen:
                        continue
                    seen.add(clip_id)
                    distance = float(row["_distance"])
                    hits.append(
                        {
                            "id": clip_id,
                            "entity": {"id": clip_id, "clip_id": clip_id},
                            "distance": distance if metric == "L2" else 1.0 - distance,
                        }
                    )
                    if len(hits) == limit:
                        break
                if len(hits) == limit or requested >= total or len(rows) < requested:
                    break
                requested = min(requested * 2, total)
            results.append(hits)
        return results

    def get_metadata_schema(self, collection_name):
        return MetadataConfig(**self._config(collection_name)["metadata"])

    @staticmethod
    def _validate_metadata_value(name, dtype, value):
        # Arrow permits lossy float-to-integer casts. Milvus rejects these,
        # and accepting them would make stored predicates disagree with the
        # metadata submitted by the caller. Keep Arrow's range/type checks for
        # the remaining scalar types.
        if dtype.value.startswith("INT") and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            raise InputValidationError(f"Metadata field {name!r} requires integers.")
        if value is None:
            raise InputValidationError(
                f"Metadata field {name!r} does not accept null elements."
            )

    def _encode_rows(self, name, records, *, vectors=None, config=None, schema=None):
        config = config if config is not None else self._config(name)
        metadata = MetadataConfig(**config["metadata"])
        static = {field.name: field for field in metadata.fields}
        physical_schema = _native_json_schema(
            schema if schema is not None else self._table(name).schema
        )
        schema = pa.schema(
            [
                field
                for field in physical_schema
                if field.name not in _CAPTION_COLUMNS
                and (vectors is None or field.name != VECTOR_FIELD)
            ]
        )
        rows = []
        for source in records:
            record = dict(source)
            dynamic = record.pop("$meta", {})
            if isinstance(dynamic, str):
                dynamic = json.loads(dynamic)
            record = {**dynamic, **record}
            identifier = record.pop("id", None)
            if (
                not isinstance(identifier, str)
                or not identifier
                or len(identifier) > 255
            ):
                raise InputValidationError(
                    "Document id must be a nonempty string of at most 255 characters."
                )
            supplied_vector = record.pop("embedding", None)
            if vectors is None:
                vector = np.asarray(supplied_vector, dtype=np.float32)
                if (
                    vector.shape != (config["dimension"],)
                    or not np.isfinite(vector).all()
                ):
                    raise InputValidationError(
                        f"Embedding must contain {config['dimension']} finite numbers."
                    )
                if config["metric_type"] == "COSINE" and not np.any(vector):
                    raise InputValidationError(
                        "COSINE embeddings must have nonzero norm."
                    )
            content = record.pop("content", None)
            if content is not None and not isinstance(content, str):
                raise InputValidationError("Document content must be a string.")
            unknown = set(record) - set(static)
            if not metadata.allow_dynamic_schema and unknown:
                raise InputValidationError(
                    f"Dynamic metadata is disabled; unknown fields: {sorted(unknown)}."
                )
            if any(
                key.startswith("_cvds_") or key in _CAPTION_COLUMNS for key in record
            ):
                raise InputValidationError(
                    "Metadata names beginning _cvds_ are reserved."
                )
            row = {
                "id": identifier,
                "content": content,
            }
            if vectors is None:
                row[VECTOR_FIELD] = vector.tolist()
            for name, field in static.items():
                value = record.get(name)
                if value is None:
                    # Caption deletion leaves these nullable static fields empty.
                    # Visual-only reindexing must not require restoring captions.
                    if name in {"caption", "caption_model"}:
                        row[name] = None
                        continue
                    raise InputValidationError(
                        f"Missing required metadata field {name!r}."
                    )
                if field.dtype.value == "VARCHAR" and (
                    not isinstance(value, str)
                    or len(value.encode("utf-8")) > field.max_length
                ):
                    raise InputValidationError(f"Invalid VARCHAR value for {name!r}.")
                if field.dtype.value == "ARRAY":
                    if not isinstance(value, list) or len(value) > field.max_capacity:
                        raise InputValidationError(f"Invalid ARRAY value for {name!r}.")
                    for item in value:
                        self._validate_metadata_value(name, field.element_dtype, item)
                    if field.element_dtype.value == "VARCHAR" and any(
                        not isinstance(item, str)
                        or len(item.encode("utf-8")) > field.max_length
                        for item in value
                    ):
                        raise InputValidationError(
                            f"Invalid ARRAY string value for {name!r}."
                        )
                else:
                    self._validate_metadata_value(name, field.dtype, value)
                if field.dtype.value == "JSON":
                    try:
                        value = _json(value)
                    except (TypeError, ValueError) as exc:
                        raise InputValidationError(
                            f"Invalid JSON metadata for {name!r}: {exc}"
                        ) from exc
                row[name] = value
            try:
                row[_META] = _json(record)
            except (TypeError, ValueError) as exc:
                raise InputValidationError(f"Invalid JSON metadata: {exc}") from exc
            row.update(
                numeric_index_values(config.get("json_numeric_indexes", {}), record)
            )
            rows.append(row)
        try:
            encoded = pa.Table.from_pylist(rows, schema=schema)
            if vectors is not None:
                encoded = encoded.add_column(
                    1, physical_schema.field(VECTOR_FIELD), vectors
                )
            # FLOAT values can be finite in Python but overflow Arrow float32.
            # Reject the entire batch before merge_insert rather than commit
            # metadata that cannot be returned in a JSON API response.
            for name, field in static.items():
                dtype = (
                    field.element_dtype if field.dtype.value == "ARRAY" else field.dtype
                )
                if dtype.value in {"FLOAT", "DOUBLE"}:
                    values = encoded.column(name)
                    if field.dtype.value == "ARRAY":
                        values = values.combine_chunks().flatten()
                    if not np.isfinite(values.to_numpy()).all():
                        raise ValueError(f"Non-finite numeric metadata for {name!r}.")
            return encoded
        except (pa.ArrowException, TypeError, ValueError, OverflowError) as exc:
            raise InputValidationError(
                f"Metadata does not match the collection schema: {exc}"
            ) from exc

    def _caption_bindings_for_write(self, name, records):
        """Include untouched caption owners that new identities can shadow."""
        table = self._table(name)
        if _CAPTION_CLIP not in table.schema.names:
            return {}
        ids = list(dict.fromkeys(str(row["id"]) for row in records))
        keys = list(
            dict.fromkeys(
                str(row[field])
                for row in records
                for field in ("id", "clip_id", *ALIAS_FIELDS)
                if row.get(field) is not None and str(row[field])
            )
        )
        bindings = {}
        for start in range(0, max(len(ids), len(keys)), 500):
            clauses = [
                field + " IN (" + ",".join(sql_literal(value) for value in values) + ")"
                for field, values in (
                    ("id", ids[start : start + 500]),
                    (_CAPTION_CLIP, keys[start : start + 500]),
                )
                if values
            ]
            rows = (
                table.search()
                .where(
                    f"{_CAPTION_CLIP} IS NOT NULL AND (" + " OR ".join(clauses) + ")"
                )
                .select(["id", _CAPTION_CLIP])
                .limit(None)
                .to_list()
            )
            bindings.update({row["id"]: row[_CAPTION_CLIP] for row in rows})
        return bindings

    def _caption_clear_payload(self, table, ids):
        schema = pa.schema(
            [
                field
                for field in table.schema
                if field.name == "id" or field.name in _CAPTION_COLUMNS
            ]
        )
        return pa.Table.from_pylist(
            [
                {"id": identifier, **{key: None for key in _CAPTION_COLUMNS}}
                for identifier in sorted(ids)
            ],
            schema=schema,
        )

    def _preserved_caption_bindings(self, name, records, bindings):
        """Resolve stored keys against the proposed batch under the writer lock."""
        if not bindings:
            return set()
        keys = list(dict.fromkeys(bindings.values()))
        candidates = {}
        for start in range(0, len(keys), 500):
            for document in self.filter_documents(
                name, caption_identity_filter(keys[start : start + 500])
            ):
                candidates[str(document.id)] = document
        # Include every proposed identity, including newly inserted rows and
        # removals. As in the native merge, the last duplicate document wins.
        for row in records:
            identifier = str(row["id"])
            candidates[identifier] = Document(
                id=identifier,
                meta={key: row.get(key) for key in ("clip_id", *ALIAS_FIELDS)},
            )
        preserved = set()
        for key in keys:
            # Resolve each binding independently: one row can match multiple
            # requested keys, while resolve_caption_keys returns its preferred
            # key when several are supplied together.
            preserved.update(
                identifier
                for identifier in resolve_caption_keys(candidates.values(), [key])
                if bindings.get(identifier) == key
            )
        return preserved

    def _upsert(
        self, name, records, *, caption_values=None, vectors=None, build_index=True
    ):
        if not records:
            return 0
        with self._write_lock():
            table = self._table(name)
            invalidated = set()
            if _CAPTION_VECTOR in table.schema.names and caption_values is None:
                # Visual writes carry no caption columns, so native partial
                # merge preserves their vectors. Preserve caption text/model
                # too when the caller replaces other metadata without them.
                ids = [row.get("id") for row in records]
                existing = (
                    table.search()
                    .where(
                        "id IN (" + ",".join(sql_literal(value) for value in ids) + ")"
                    )
                    .select(["id", _META, _CAPTION_CLIP])
                    .limit(None)
                    .to_list()
                )
                captions = {
                    row["id"]: row for row in existing if row[_CAPTION_CLIP] is not None
                }
                prepared = []
                for source in records:
                    dynamic = source.get("$meta", {})
                    if isinstance(dynamic, str):
                        dynamic = json.loads(dynamic)
                    row = {
                        **dynamic,
                        **{
                            key: value
                            for key, value in source.items()
                            if key != "$meta"
                        },
                    }
                    old = captions.get(row.get("id"))
                    if old:
                        meta = json.loads(old.get(_META) or "{}")
                        changed = any(
                            key in row and row[key] != meta.get(key)
                            for key in ("caption", "caption_model")
                        )
                        if changed:
                            invalidated.add(row["id"])
                        else:
                            # Last duplicate ID wins, just as it does for the
                            # visual vector and metadata merge below.
                            invalidated.discard(row["id"])
                        row = {
                            **{
                                key: value
                                for key, value in meta.items()
                                if key in {"caption", "caption_model"}
                            },
                            **row,
                        }
                    prepared.append(row)
                records = prepared
            # Validate the complete batch before resolving identities or clearing
            # peers; malformed IDs/vectors must retain the normal input error.
            rows = self._encode_rows(name, records, vectors=vectors)
            rows = rows.take(last_wins_indices(rows))
            unique = rows[ID_FIELD].to_pylist()
            peer_invalidated = set()
            if _CAPTION_VECTOR in table.schema.names:
                bindings = self._caption_bindings_for_write(name, records)
                if caption_values is not None:
                    # Copies replace the target row's caption with the source
                    # value, which must resolve in the target collection too.
                    for identifier in unique:
                        bindings.pop(identifier, None)
                        key = caption_values[identifier].get(_CAPTION_CLIP)
                        if key is not None:
                            bindings[identifier] = key
                preserved = self._preserved_caption_bindings(name, records, bindings)
                invalidated.update(bindings.keys() - preserved)
                peer_invalidated = invalidated - set(unique)
                if invalidated.intersection(unique):
                    if caption_values is None:
                        physical = (
                            table.search()
                            .where(
                                "id IN ("
                                + ",".join(sql_literal(value) for value in unique)
                                + ")"
                            )
                            .select(["id", *sorted(_CAPTION_COLUMNS)])
                            .limit(None)
                            .to_list()
                        )
                        caption_values = {row["id"]: row for row in physical}
                    # Clear changed rows atomically with their visual metadata,
                    # and preserve unrelated caption values in the same batch.
                    caption_values = {
                        identifier: (
                            {key: None for key in _CAPTION_COLUMNS}
                            if identifier in invalidated
                            else caption_values.get(identifier, {})
                        )
                        for identifier in unique
                    }
            if caption_values is not None:
                for field in table.schema:
                    if field.name in _CAPTION_COLUMNS:
                        rows = rows.append_column(
                            field,
                            pa.array(
                                [
                                    caption_values[identifier].get(field.name)
                                    for identifier in unique
                                ],
                                type=field.type,
                            ),
                        )
            if peer_invalidated:
                # Validate/encode the entire visual batch before any mutation.
                # Then clear untouched owners before publishing identities that
                # shadow them. A later failed merge is safe to retry; the cleared
                # captions can be re-uploaded without stale peer vectors.
                cleared = (
                    table.merge_insert("id")
                    .when_matched_update_all()
                    .execute(self._caption_clear_payload(table, peer_invalidated))
                )
                if cleared.num_updated_rows != len(peer_invalidated):
                    raise RuntimeError("LanceDB did not clear every shadowed caption.")
            table.merge_insert(
                "id"
            ).when_matched_update_all().when_not_matched_insert_all().execute(rows)
            if build_index:
                self._maybe_build_index(name)
        return len(unique)

    def _maybe_build_index(self, name, rebuild=False):
        config = self._config(name)
        table = self._table(name)
        if config["index_type"] != "IVF_FLAT":
            return
        if table.count_rows() < config["num_partitions"]:
            return  # Exact search until there are enough training rows.
        existing = next(
            (
                index
                for index in table.list_indices()
                if index.columns == [VECTOR_FIELD]
            ),
            None,
        )
        if existing is None:
            table.create_index(
                metric={"IP": "dot", "COSINE": "cosine", "L2": "l2"}[
                    config["metric_type"]
                ],
                vector_column_name="embedding",
                index_type="IVF_FLAT",
                num_partitions=config["num_partitions"],
            )
        elif rebuild:
            self._extend_index(table, existing.name)

    @staticmethod
    def _extend_index(table, index_name):
        """Index the unindexed delta without retraining, compaction or pruning.

        LanceDB's combined optimize also compacts data and removes old versions.
        Use the matching pinned Lance engine's public index-only operation. Keep
        existing index segments instead of rewriting them after each source file.
        The caller holds the CVDS writer lock through this commit and refresh.
        """
        stats = table.index_stats(index_name)
        if stats is not None and stats.num_unindexed_rows == 0:
            return
        table.to_lance().optimize.optimize_indices(
            index_names=[index_name], num_indices_to_merge=0, retrain=False
        )
        # The Lance dataset publishes a new version outside this LanceDB handle.
        table.checkout_latest()

    def _build_scalar_indexes(self, name):
        # Called only under the writer lock by explicit flush/import completion.
        # Native queries include unindexed rows between flushes, so an append
        # does not require a full scalar-index rebuild on the upload path.
        config = self._config(name)
        policy = {
            **config.get("scalar_indexes", {}),
            **{
                field.name: "BTREE"
                for field in numeric_index_fields(
                    config.get("json_numeric_indexes", {})
                )
            },
        }
        if not policy:
            return
        table = self._table(name)
        if not table.count_rows():
            return
        indices = list(table.list_indices())
        for field in policy:
            existing = next(
                (
                    index
                    for index in indices
                    if index.columns == [field] and index.index_type == "BTree"
                ),
                None,
            )
            if existing is not None:
                self._extend_index(table, existing.name)
                continue
            # Use a separate name so a scalar index never replaces an existing
            # FTS or vector index. Native replacement publishes atomically.
            index_name = (
                existing.name
                if existing is not None
                else "_cvds_btree_" + hashlib.sha256(field.encode()).hexdigest()
            )
            table.create_index(field, config=BTree(), name=index_name, replace=True)

    def write_documents(self, collection_name, documents, policy=DuplicatePolicy.NONE):
        if not documents:
            return 0
        with self._write_lock():
            if policy in (DuplicatePolicy.SKIP, DuplicatePolicy.FAIL):
                existing = set(
                    self.get_existing_ids(
                        collection_name, [doc.id for doc in documents]
                    )
                )
                if existing and policy == DuplicatePolicy.FAIL:
                    raise InputValidationError(
                        f"Duplicate document IDs: {sorted(existing)}."
                    )
                documents = [doc for doc in documents if doc.id not in existing]
            rows = []
            for document in documents:
                vector = np.asarray(
                    (
                        document.embedding
                        if document.embedding is not None
                        else self.dummy_data
                    ),
                    dtype=np.float32,
                )
                norm = np.linalg.norm(vector)
                if norm:
                    vector = vector / norm
                rows.append(
                    {
                        **{
                            key: value
                            for key, value in document.meta.items()
                            if value is not None
                        },
                        "id": document.id,
                        "embedding": vector.tolist(),
                        "content": document.content,
                    }
                )
            return self._upsert(collection_name, rows)

    @staticmethod
    def _decode(row, schema=None):
        metadata = json.loads(row.get(_META) or "{}")
        # Static columns are authoritative, including rows created by older
        # adapters whose JSON copy predates Arrow's scalar conversion.
        if schema is not None:
            for field in schema:
                if field.name in {
                    "id",
                    "embedding",
                    "content",
                    _META,
                } | _CAPTION_COLUMNS or is_numeric_index_column(field.name):
                    continue
                if field.name in row:
                    value = row[field.name]
                    if value is not None and (
                        isinstance(field.type, pa.JsonType)
                        or (field.metadata or {}).get(b"ARROW:extension:name")
                        == b"lance.json"
                    ):
                        value = json.loads(value)
                    metadata[field.name] = value
        result = {**metadata, "id": row["id"]}
        if row.get("content") is not None:
            result["content"] = row["content"]
        if "embedding" in row:
            result["embedding"] = row["embedding"]
        return result

    @staticmethod
    def _document(row, return_embedding=False, score=None):
        row = dict(row)
        embedding = row.pop("embedding", None)
        identifier = row.pop("id")
        content = row.pop("content", None)
        return Document(
            id=identifier,
            content=content,
            meta=row,
            embedding=embedding if return_embedding else None,
            score=score,
        )

    def filter_documents(self, collection_name, filters=None, return_embedding=False):
        if not filters:
            raise InputValidationError(
                "Empty filter is not supported for performance reasons."
            )
        fields = ["*", "embedding"] if return_embedding else ["*"]
        rows = self.client.query(collection_name, filter=filters, output_fields=fields)
        return [self._document(row, return_embedding) for row in rows]

    def get_embedding_count(self, collection_name):
        return self._table(collection_name).count_rows()

    def get_existing_ids(self, collection_name, ids, timeout=None):
        return [
            row["id"]
            for row in self.client.get(collection_name, ids, output_fields=["id"])
        ]

    def _embedding_retrieval(
        self,
        collection_name,
        query_embedding,
        filters=None,
        top_k=10,
        search_params=None,
        return_embedding=None,
    ):
        params = dict(search_params or {})
        hits = self.client.search(
            collection_name=collection_name,
            data=[query_embedding],
            filter=filters,
            output_fields=["*", "embedding"] if return_embedding else ["*"],
            group_by_field=params.pop("group_by_field", None),
            search_params={"metric_type": self.metric_type, "params": params},
            limit=top_k,
        )[0]
        return [
            self._document(hit["entity"], return_embedding, hit["distance"])
            for hit in hits
        ]

    def delete_documents(self, collection_name, document_ids):
        self.client.delete(collection_name, ids=document_ids)

    def delete_documents_by_filter(self, collection_name, filters=None):
        if not filters:
            raise InputValidationError(
                "Empty filter is not supported for performance reasons."
            )
        return self.client.delete(collection_name, filter=filters)["delete_count"]

    def delete_index(self, index):
        if index in _REGISTRIES:
            raise InputValidationError("Cannot delete a storage registry.")
        with self._write_lock():
            self._db.drop_table(index, ignore_missing=True)
            self._registry_delete(_CONFIG, index)
            self._bulk_checkpoint_path(index).unlink(missing_ok=True)

    def flush(self, collection_name):
        # Writes commit synchronously. Flush refreshes the vector index and
        # explicitly requested scalar indexes, without pruning old versions.
        with self._write_lock():
            self._table(collection_name).count_rows()
            self._maybe_build_index(collection_name, rebuild=True)
            self._build_scalar_indexes(collection_name)

    def copy_documents_between_collections(
        self,
        source_collection_name,
        target_collection_name,
        filters=None,
        batch_size=500,
    ):
        with self._write_lock():
            source = self._caption_table(source_collection_name)
            # Re-read copied captions only from this immutable source version,
            # including when source and target name the same collection.
            source.checkout(source.version)
            schema = source.schema
            has_caption_columns = _CAPTION_VECTOR in schema.names
            target = self._caption_table(target_collection_name)
            target_has_caption_columns = _CAPTION_VECTOR in target.schema.names
            if has_caption_columns:
                self._ensure_caption_columns(
                    target, schema.field(_CAPTION_VECTOR).type.list_size
                )
            predicate = compile_filter(filters, schema)
            batches = (
                source.search()
                .where(predicate)
                .limit(None)
                .to_batches(batch_size=batch_size)
            )
            count = 0
            try:
                for batch in batches:
                    physical = batch.to_pylist()
                    if has_caption_columns:
                        captions = {
                            row["id"]: {key: row.get(key) for key in _CAPTION_COLUMNS}
                            for row in physical
                        }
                    elif target_has_caption_columns:
                        # Copying an uncaptioned row clears prior target captions.
                        captions = {
                            row["id"]: {key: None for key in _CAPTION_COLUMNS}
                            for row in physical
                        }
                    else:
                        captions = None
                    count += self._upsert(
                        target_collection_name,
                        [self._decode(row, schema) for row in physical],
                        caption_values=captions,
                    )
            finally:
                close = getattr(batches, "close", None)
                if close:
                    close()
            if has_caption_columns:
                self._complete_caption_copy(
                    source, target_collection_name, predicate, batch_size
                )
            return count

    def _complete_caption_copy(self, source, target_name, predicate, batch_size):
        """Restore valid copied bindings only after all visual batches commit.

        Per-batch upserts clear unsafe bindings before publishing identities.
        A later batch may remove a temporary conflict; this caption-only pass
        resolves the original source values against the completed target while
        the caller still holds the writer lock. No identities change here.
        """
        target = self._table(target_name)
        batches = (
            source.search()
            .where(predicate)
            .select(["id", *sorted(_CAPTION_COLUMNS)])
            .limit(None)
            .to_batches(batch_size=batch_size)
        )
        try:
            for batch in batches:
                bindings = {
                    row["id"]: row[_CAPTION_CLIP]
                    for row in batch.to_pylist()
                    if row[_CAPTION_CLIP] is not None
                }
                preserved = self._preserved_caption_bindings(target_name, [], bindings)
                if not preserved:
                    continue
                rows = pa.Table.from_batches([batch])
                rows = rows.filter(
                    pc.is_in(rows["id"], value_set=pa.array(sorted(preserved)))
                )
                result = (
                    target.merge_insert("id").when_matched_update_all().execute(rows)
                )
                if result.num_updated_rows != len(preserved):
                    raise RuntimeError("LanceDB did not restore every copied caption.")
        finally:
            close = getattr(batches, "close", None)
            if close:
                close()

    def register_collection(self, collection_id, data):
        self._registry_register(COLL_META, collection_id, data)

    def update_collection_meta(self, collection_id, updates):
        self._registry_update(COLL_META, collection_id, updates)

    def fetch_collection_meta(self, collection_ids):
        return self._registry_get(COLL_META, collection_ids)

    def delete_collection(self, collection_id):
        if collection_id in _REGISTRIES:
            raise InputValidationError("Cannot delete a storage registry.")
        with self._write_lock():
            self.delete_index(collection_id)
            # Caption vectors live on this table. A suffix-named table may be
            # another visual collection and is never ours to delete.
            self._registry_delete(COLL_META, collection_id)

    def register_project(self, project_id, data):
        self._registry_register(PROJ_META, project_id, data)

    def fetch_project_meta(self, project_ids):
        return self._registry_get(PROJ_META, project_ids)

    def list_all_projects(self, *, errors=None):
        return self._registry_get(PROJ_META, errors=errors)

    def update_project_meta(self, project_id, updates):
        self._registry_update(PROJ_META, project_id, updates)

    def delete_project_meta(self, project_id):
        self._registry_delete(PROJ_META, project_id, require_exists=True)

    def register_dataset(self, dataset_id, data):
        self._registry_register(DATASET_META, dataset_id, data)

    def fetch_dataset_meta(self, dataset_ids):
        return self._registry_get(DATASET_META, dataset_ids)

    def list_all_datasets(self):
        return self._registry_get(DATASET_META)

    def update_dataset_meta(self, dataset_id, updates):
        self._registry_update(DATASET_META, dataset_id, updates)

    def delete_dataset_meta(self, dataset_id):
        self._registry_delete(DATASET_META, dataset_id, require_exists=True)

    def validate_parquet_file(self, file_path, collection_name, storage_options=None):
        with open_parquet_source(file_path, storage_options or {}) as handle:
            validate_footer(handle, self._bulk_import_config.max_footer_bytes)
            parquet = pq.ParquetFile(handle, pre_buffer=False)
            reject_upload_identity({name: None for name in parquet.schema_arrow.names})
            required = {"id", "embedding"} | {
                field.name for field in self.get_metadata_schema(collection_name).fields
            }
            missing = required - set(parquet.schema_arrow.names)
            if missing:
                raise InputValidationError(
                    f"Parquet is missing required fields: {sorted(missing)}."
                )
            # Metadata-only admission. Value validation happens once in the
            # durable asynchronous job, with bounded columnar batches.

    def bulk_insert_files(self, collection_name, file_paths, **storage_opts):
        task_id = uuid4().int & ((1 << 63) - 1)
        job = {
            "task_id": task_id,
            "state": 0,
            "state_name": "pending",
            "collection_name": collection_name,
            "progress": 0,
            "files": list(file_paths),
            "failed_reason": "",
            "stage": "pending",
            "rows_read": 0,
            "rows_written": 0,
            "owner_pid": os.getpid(),
            "owner_start": _process_identity(),
        }
        with self._write_lock():
            job["collection_generation"] = self._table_generation(collection_name)
            self._registry_write(_JOBS, task_id, job)
        with _LOCKS_GUARD:
            executor = _EXECUTORS.setdefault(
                (self.uri, os.getpid()),
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="lance-import"),
            )
        executor.submit(self._run_import, job, storage_opts)
        return task_id

    def _check_import_generation(self, job):
        # Caller holds _write_lock through the corresponding write/flush so a
        # delete/recreate cannot occur between this check and the operation.
        configs = self._registry_get(_CONFIG, [job["collection_name"]])
        if (
            not job.get("collection_generation")
            or not configs
            or configs[0].get("generation") != job["collection_generation"]
        ):
            raise InputValidationError(
                "Bulk import target collection was deleted/recreated or its "
                "generation is unknown; resubmit the source files for the intended collection."
            )

    def _bulk_checkpoint_path(self, name):
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,254}", name):
            raise InputValidationError("Invalid collection name for bulk checkpoint.")
        return Path(self.uri) / ".cvds-bulk-append" / (name + ".json")

    def _read_bulk_checkpoint(self, job, table):
        # This is an optional optimization proof, separate from immutable schema
        # configuration. Missing, stale or interrupted checkpoints fall back to
        # merges; no scan of the existing collection is needed to recover them.
        try:
            value = json.loads(
                self._bulk_checkpoint_path(job["collection_name"]).read_text()
            )
        except (FileNotFoundError, ValueError):
            return None
        if (
            isinstance(value, dict)
            and value.get("generation") == job["collection_generation"]
            and value.get("version") == table.version
            and isinstance(value.get("maximum_id"), str)
        ):
            return value["maximum_id"]
        return None

    def _save_bulk_checkpoint(self, job, maximum_id):
        # Called under the writer lock after index commits. Atomic replacement
        # and fsync retain the proof across process/host restarts. Older images
        # ignore this sidecar; their writes invalidate its table version.
        path = self._bulk_checkpoint_path(job["collection_name"])
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix("." + uuid4().hex + ".tmp")
        value = {
            "generation": job["collection_generation"],
            "version": self._table(job["collection_name"]).version,
            "maximum_id": maximum_id,
        }
        try:
            with temporary.open("x") as stream:
                stream.write(_json(value))
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)

    def _run_import(self, job, storage_opts):
        try:
            with self._write_lock():
                self._check_import_generation(job)
                table = self._table(job["collection_name"])
                table.checkout_latest()
                maximum_id = self._read_bulk_checkpoint(job, table)
                empty = table.count_rows() == 0
                state = {
                    "append": empty or maximum_id is not None,
                    "version": table.version,
                    "maximum_id": maximum_id if not empty else None,
                    "pending": None,
                }
                job.update(state=2, state_name="in_progress", stage="reading")
                job.setdefault("rows_read", 0)
                job.setdefault("rows_written", 0)
                self._registry_write(_JOBS, job["task_id"], job)
            for number, path in enumerate(job["files"]):
                with open_parquet_source(path, storage_opts) as handle:
                    validate_footer(handle, self._bulk_import_config.max_footer_bytes)
                    parquet = pq.ParquetFile(handle, pre_buffer=False)
                    total = parquet.metadata.num_rows
                    read_rows = 0
                    dimension = self._config(job["collection_name"])["dimension"]
                    for batch in parquet.iter_batches(
                        batch_size=self._bulk_import_config.batch_rows(dimension)
                    ):
                        raw = pa.Table.from_batches([batch])
                        read_rows += raw.num_rows
                        job["rows_read"] += raw.num_rows
                        if state["pending"] is not None:
                            raw = pa.concat_tables([state["pending"], raw])
                        with self._write_lock():
                            self._check_import_generation(job)
                            self._write_bulk_batch(job, raw, state, keep_tail=True)
                            pending = (
                                state["pending"].num_rows
                                if state["pending"] is not None
                                else 0
                            )
                            job.update(
                                stage="writing",
                                progress=min(
                                    99,
                                    int(
                                        99
                                        * (
                                            number
                                            + max(0, read_rows - pending)
                                            / max(total, 1)
                                        )
                                        / len(job["files"])
                                    ),
                                ),
                            )
                            self._registry_write(_JOBS, job["task_id"], job)
                with self._write_lock():
                    self._check_import_generation(job)
                    if state["pending"] is not None:
                        self._write_bulk_batch(
                            job, state["pending"], state, keep_tail=False
                        )
                    job["progress"] = int(99 * (number + 1) / len(job["files"]))
                    self._registry_write(_JOBS, job["task_id"], job)
            with self._write_lock():
                self._check_import_generation(job)
                table = self._table(job["collection_name"])
                if table.version != state["version"]:
                    state["append"] = False
                job["stage"] = "indexing"
                self._registry_write(_JOBS, job["task_id"], job)
                self.flush(job["collection_name"])
                self._bulk_id_index(self._table(job["collection_name"]), final=True)
                if state["append"] and state["maximum_id"] is not None:
                    # Continue the proven ID bound across one-file API jobs and
                    # process restarts. Any intervening table commit invalidates
                    # it. Never infer absence from IDs observed only in this job.
                    self._save_bulk_checkpoint(job, state["maximum_id"])
                job.update(
                    state=6, state_name="completed", stage="completed", progress=100
                )
                self._registry_write(_JOBS, job["task_id"], job)
        except Exception as exc:
            logger.exception("LanceDB bulk import %s failed", job["task_id"])
            job.update(
                state=1, state_name="failed", stage="failed", failed_reason=str(exc)
            )
            self._registry_write(_JOBS, job["task_id"], job)

    @staticmethod
    def _bulk_id_index(table, *, final=False):
        """Extend merge-key indexing geometrically, without pruning versions.

        Updating per append creates many small index deltas. Native
        merges include the unindexed delta between these checkpoints.
        """
        existing = next(
            (
                i
                for i in table.list_indices()
                if i.columns == [ID_FIELD] and i.index_type == "BTree"
            ),
            None,
        )
        if existing is None:
            if not table.count_rows():
                return
        else:
            stats = table.index_stats(existing.name)
            if stats is not None and (
                stats.num_unindexed_rows == 0
                or (
                    not final
                    and stats.num_unindexed_rows
                    < max(65536, stats.num_indexed_rows // 4)
                )
            ):
                return
            LanceDBDocumentStore._extend_index(table, existing.name)
            return
        table.create_index(
            ID_FIELD,
            config=BTree(),
            name=existing.name if existing else "_cvds_bulk_id",
            replace=True,
        )

    def _write_bulk_batch(self, job, raw, state, *, keep_tail):
        """Caller holds the cross-process writer lock through proof and commit."""
        name = job["collection_name"]
        table = self._table(name)
        table.checkout_latest()
        if table.version != state["version"]:
            state["append"] = False
        config = self._config(name)
        vectors = bulk_vectors(raw, config["dimension"], config["metric_type"])
        records = raw.drop([VECTOR_FIELD]).to_pylist()
        for record in records:
            reject_upload_identity(record)
        if _CAPTION_VECTOR in table.schema.names:
            # Keep established same-table caption preservation/invalidation;
            # only vectors bypass Python materialization.
            state["append"] = False
            self._bulk_id_index(table)
            written = self._upsert(name, records, vectors=vectors, build_index=False)
            state["pending"] = None
        else:
            rows = self._encode_rows(
                name, records, vectors=vectors, config=config, schema=table.schema
            )
            indices = last_wins_indices(rows, sort=state["append"])
            rows = rows.take(indices)
            tail = (
                min(self._bulk_import_config.pending_rows, rows.num_rows)
                if keep_tail and state["append"]
                else 0
            )
            state["pending"] = (
                raw.take(indices.slice(len(indices) - tail)) if tail else None
            )
            rows = rows.slice(0, rows.num_rows - tail)
            written = rows.num_rows
            if written:
                if state["append"]:
                    maximum = state["maximum_id"]
                    fresh = (
                        pa.array([True] * written)
                        if maximum is None
                        else pc.greater(rows[ID_FIELD], maximum)
                    )
                    updates, additions = rows.filter(pc.invert(fresh)), rows.filter(
                        fresh
                    )
                else:
                    updates, additions = rows, rows.slice(0, 0)
                if updates.num_rows:
                    self._bulk_id_index(table)
                    table.merge_insert(
                        ID_FIELD
                    ).when_matched_update_all().when_not_matched_insert_all().execute(
                        updates
                    )
                if additions.num_rows:
                    # Within-batch last-ID-wins deduplication plus a strict
                    # bound above all previously committed IDs proves absence.
                    table.add(additions, write_parallelism=2)
                    state["maximum_id"] = pc.max(additions[ID_FIELD]).as_py()
        table.checkout_latest()
        state["version"] = table.version
        job["rows_written"] += written

    def _job_state(self, job):
        if job["state"] in (0, 2):
            try:
                identity = (
                    Path(f"/proc/{job['owner_pid']}/stat")
                    .read_text()
                    .rsplit(")", 1)[1]
                    .split()[19]
                )
            except OSError:
                identity = None
            if identity == job["owner_start"]:
                # Live job status must not wait behind final index construction.
                return SimpleNamespace(**job)
            with self._write_lock():
                # A poll can hold an old pending snapshot after the owner has
                # committed completion and exited. Never overwrite that commit.
                current = self._registry_get(_JOBS, [str(job["task_id"])])
                if not current:
                    raise KeyError(job["task_id"])
                job = current[0]
                if job["state"] in (0, 2):
                    try:
                        identity = (
                            Path(f"/proc/{job['owner_pid']}/stat")
                            .read_text()
                            .rsplit(")", 1)[1]
                            .split()[19]
                        )
                    except OSError:
                        identity = None
                    if identity != job["owner_start"]:
                        job.update(
                            state=1,
                            state_name="failed",
                            failed_reason="Import worker stopped before completion; re-submit the source files to resume idempotently.",
                        )
                        self._registry_write(_JOBS, job["task_id"], job)
        return SimpleNamespace(**job)

    def get_bulk_insert_state(self, job_id):
        jobs = self._registry_get(_JOBS, [str(job_id)])
        if not jobs:
            raise KeyError(job_id)
        return self._job_state(jobs[0])

    def list_bulk_insert_tasks(self, limit=None, collection_name=None):
        jobs = self._registry_get(_JOBS)
        if collection_name:
            jobs = [job for job in jobs if job["collection_name"] == collection_name]
        return [self._job_state(job) for job in jobs[:limit]]


class _QueryIterator:
    def __init__(self, batches, store, fields, schema):
        self.batches = iter(batches)
        self.store = store
        self.fields = fields
        self.schema = schema

    def next(self):
        batch = next(self.batches, None)
        return (
            []
            if batch is None
            else [
                _LanceClient._project(self.store._decode(row, self.schema), self.fields)
                for row in batch.to_pylist()
            ]
        )

    def close(self):
        close = getattr(self.batches, "close", None)
        if close:
            close()


class _LanceClient:
    """Small row/search interface used by existing CVDS caption components."""

    def __init__(self, store):
        self.store = store
        self._using = store.uri

    def list_collections(self):
        names = []
        token = None
        while True:
            page = self.store._db.list_tables(page_token=token, limit=100)
            names.extend(name for name in page.tables if name not in {_CONFIG, _JOBS})
            token = page.page_token
            if not token:
                return names

    def has_collection(self, collection_name, **kwargs):
        return collection_name in self.list_collections()

    def describe_collection(self, collection_name, **kwargs):
        config = self.store._config(collection_name)
        return {
            "collection_name": collection_name,
            "enable_dynamic_field": config["metadata"]["allow_dynamic_schema"],
            "fields": [
                {"name": "id", "params": {}},
                {"name": "embedding", "params": {"dim": config["dimension"]}},
            ],
        }

    def load_collection(self, collection_name, **kwargs):
        self.store._table(collection_name)

    def drop_collection(self, collection_name, **kwargs):
        self.store.delete_index(collection_name)

    @staticmethod
    def _project(row, fields):
        if not fields or "*" in fields:
            return row
        return {
            key: value for key, value in row.items() if key in fields or key == "id"
        }

    @staticmethod
    def _physical_columns(fields, schema):
        if fields is not None and any(is_numeric_index_column(name) for name in fields):
            raise InputValidationError(
                "Internal numeric index columns are not public output fields."
            )
        if fields is None:
            return [
                name
                for name in schema.names
                if name not in _CAPTION_COLUMNS and not is_numeric_index_column(name)
            ]
        columns = ["id"]
        if "*" in fields or any(
            field not in {"id", "embedding", "content"} for field in fields
        ):
            columns.append(_META)
        if "content" in fields or "*" in fields:
            columns.append("content")
        if "embedding" in fields:
            columns.append("embedding")
        columns.extend(
            name
            for name in schema.names
            if name not in {"id", "embedding", "content", _META} | _CAPTION_COLUMNS
            and not is_numeric_index_column(name)
            and ("*" in fields or name in fields)
        )
        return [column for column in columns if column in schema.names]

    def query(
        self,
        collection_name,
        filter=None,
        output_fields=None,
        limit=None,
        offset=0,
        **kwargs,
    ):
        table = self.store._table(collection_name)
        schema = table.schema
        query = table.search().where(compile_filter(filter, schema)).limit(limit)
        if collection_name not in _REGISTRIES:
            query = query.select(self._physical_columns(output_fields, schema))
        if offset:
            query = query.offset(offset)
        rows = query.to_list()
        if collection_name in _REGISTRIES:
            return [{"id": row["id"], "data": json.loads(row["data"])} for row in rows]
        return [
            self._project(self.store._decode(row, schema), output_fields)
            for row in rows
        ]

    def get(self, collection_name, ids, output_fields=None, **kwargs):
        if not ids:
            return []
        return self.query(
            collection_name,
            {"field": "id", "operator": "in", "value": list(ids)},
            output_fields,
        )

    def query_iterator(
        self,
        collection_name,
        filter=None,
        output_fields=None,
        batch_size=1000,
        limit=None,
        **kwargs,
    ):
        table = self.store._table(collection_name)
        schema = table.schema
        batches = (
            table.search()
            .where(compile_filter(filter, schema))
            .select(self._physical_columns(output_fields, schema))
            .limit(limit)
            .to_batches(batch_size=batch_size)
        )
        return _QueryIterator(batches, self.store, output_fields, schema)

    def upsert(self, collection_name, data, **kwargs):
        return {"upsert_count": self.store._upsert(collection_name, data)}

    def insert(self, collection_name, data, **kwargs):
        return {"insert_count": self.store._upsert(collection_name, data)}

    def delete(self, collection_name, ids=None, pks=None, filter=None, **kwargs):
        identifiers = ids if ids is not None else pks
        if identifiers is not None:
            if not identifiers:
                return {"delete_count": 0}
            filter = {"field": "id", "operator": "in", "value": identifiers}
        if not filter:
            raise InputValidationError("Delete requires document IDs or a filter.")
        with self.store._write_lock():
            table = self.store._table(collection_name)
            predicate = compile_filter(filter, table.schema)
            count = table.count_rows(predicate)
            table.delete(predicate)
        return {"delete_count": count}

    @staticmethod
    def _prepare_search_filter(table, filters):
        """Prepare one request-owned handle; coverage and search share a snapshot."""
        schema = table.schema
        candidates = set()
        predicate = compile_filter(filters, schema, numeric_index_candidates=candidates)
        if candidates:
            # A peer/older writer can commit NULL derived values between reads.
            # Pin this fresh handle before proving coverage, and use it for the
            # entire search/overfetch loop. No mutable table handles are cached.
            table.checkout(table.version)
            schema = table.schema
            candidates.clear()
            predicate = compile_filter(
                filters, schema, numeric_index_candidates=candidates
            )
            if (
                candidates
                and table.count_rows(
                    " OR ".join(
                        f"{quote_identifier(name)} IS NULL"
                        for name in sorted(candidates)
                    )
                )
                == 0
            ):
                predicate = compile_filter(
                    filters, schema, complete_numeric_indexes=candidates
                )
        return schema, predicate

    def search(
        self,
        collection_name,
        data,
        filter=None,
        output_fields=None,
        search_params=None,
        limit=10,
        group_by_field=None,
        anns_field="embedding",
        **kwargs,
    ):
        if is_numeric_index_column(group_by_field):
            raise InputValidationError(
                "Internal numeric index columns are not public grouping fields."
            )
        if (
            anns_field != "embedding"
            or not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit <= 0
        ):
            raise InputValidationError(
                "Search requires embedding field and positive limit."
            )
        config = self.store._config(collection_name)
        settings = search_params or {}
        if not isinstance(settings, dict) or set(settings) - {"metric_type", "params"}:
            raise InputValidationError(
                "Search settings support metric_type and params only."
            )
        metric = _metric(settings.get("metric_type", config["metric_type"]))
        if metric != config["metric_type"]:
            raise InputValidationError(
                "Search metric must match the collection metric."
            )
        params = settings.get("params", {})
        if not isinstance(params, dict):
            raise InputValidationError("Search params must be an object.")
        params = dict(params)
        unknown = set(params) - {"nprobe", "nprobes", "bypass_vector_index"}
        if unknown:
            raise InputValidationError(
                f"Unsupported LanceDB search parameters: {sorted(unknown)}."
            )
        if "nprobe" in params and "nprobes" in params:
            raise InputValidationError("Specify nprobe or nprobes, not both.")
        probes = params.get("nprobes", params.get("nprobe"))
        if probes is not None:
            if config["index_type"] != "IVF_FLAT":
                raise InputValidationError("nprobe/nprobes applies only to IVF_FLAT.")
            if not isinstance(probes, int) or isinstance(probes, bool) or probes <= 0:
                raise InputValidationError("nprobe/nprobes must be a positive integer.")
        if "bypass_vector_index" in params and not isinstance(
            params["bypass_vector_index"], bool
        ):
            raise InputValidationError("bypass_vector_index must be a boolean.")
        table = self.store._table(collection_name)
        schema, predicate = self._prepare_search_filter(table, filter)
        results = []
        for vector in data:
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != (config["dimension"],) or not np.isfinite(vector).all():
                raise InputValidationError(
                    f"Query embedding must have {config['dimension']} finite values."
                )
            if config["metric_type"] == "COSINE" and not np.any(vector):
                raise InputValidationError(
                    "COSINE query embeddings must have nonzero norm."
                )
            total = table.count_rows() if group_by_field else None
            requested = min(max(limit * 2, 32), total) if group_by_field else limit
            while requested:
                columns = self._physical_columns(output_fields or ["*"], schema)
                if "_distance" not in columns:
                    columns.append("_distance")
                if group_by_field and _META not in columns:
                    columns.append(_META)
                if group_by_field in schema.names and group_by_field not in columns:
                    columns.append(group_by_field)
                query = (
                    table.search(vector, vector_column_name="embedding")
                    .distance_type(
                        {"IP": "dot", "COSINE": "cosine", "L2": "l2"}[metric]
                    )
                    .select(columns)
                    .limit(requested)
                )
                # A vacuous prefilter selects a more expensive native plan
                # (filter/repartition/sort) than Lance's unfiltered KNN scan.
                if predicate != "TRUE":
                    query = query.where(predicate, prefilter=True)
                if config["index_type"] == "IVF_FLAT":
                    query = query.nprobes(probes or config["num_partitions"])
                if params.get("bypass_vector_index"):
                    query = query.bypass_vector_index()
                rows = query.to_list()
                hits = []
                groups = set()
                for row in rows:
                    entity = self.store._decode(row, schema)
                    if group_by_field:
                        group = _json(entity.get(group_by_field))
                        if group in groups:
                            continue
                        groups.add(group)
                    distance = float(row["_distance"])
                    score = distance if metric == "L2" else 1.0 - distance
                    hits.append(
                        {
                            "id": entity["id"],
                            "distance": score,
                            "entity": self._project(entity, output_fields),
                        }
                    )
                    if len(hits) == limit:
                        break
                if (
                    not group_by_field
                    or len(hits) >= limit
                    or requested >= total
                    or len(rows) < requested
                ):
                    break
                requested = min(total, requested * 2)
            else:
                hits = []
            results.append(hits)
        return results
