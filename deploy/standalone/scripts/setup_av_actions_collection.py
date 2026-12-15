#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Setup AV Actions Collection for Visual-Search API

This script:
1. Drops all existing Milvus collections (optional)
2. Creates a new collection using exported metadata (schema, index, dynamic fields)
3. Imports all data (embeddings + dynamic fields) from exported JSON
4. Registers the collection in _collection_registry for visual-search API
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from pymilvus import Collection, DataType, MilvusClient, connections, utility

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
LOGGER = logging.getLogger("setup-av-actions")

DEFAULT_EXPORT_DIR = "deploy/standalone/milvus_export_benchmark"
COLLECTION_REGISTRY = "_collection_registry"

# Map string dtype to Milvus DataType
DTYPE_MAP = {
    "VARCHAR": DataType.VARCHAR,
    "FLOAT_VECTOR": DataType.FLOAT_VECTOR,
    "INT64": DataType.INT64,
    "FLOAT": DataType.FLOAT,
    "BOOL": DataType.BOOL,
    "JSON": DataType.JSON,
}


def load_export_metadata(export_dir: str) -> dict:
    """Load metadata from exported collection."""
    export_path = Path(export_dir)
    metadata_files = list(export_path.glob("*_metadata.json"))
    if not metadata_files:
        raise FileNotFoundError(f"No metadata files found in {export_dir}")

    with open(metadata_files[0]) as f:
        metadata = json.load(f)

    LOGGER.info("Loaded metadata for collection: %s", metadata["collection_name"])
    LOGGER.info("  Entities: %d", metadata["num_entities"])
    LOGGER.info("  Vector dim: %d", metadata["vector_dim"])
    LOGGER.info("  Dynamic fields: %s", metadata.get("dynamic_fields", []))
    return metadata


def load_export_data(export_dir: str) -> list:
    """Load data from exported collection.

    Supports two formats:
    - Record format: {"records": [{"id": ..., "embedding": ...}, ...]}
    - Column format: {"ids": [...], "embeddings": [...]}

    If metadata_with_labels.json exists, merges filename/label fields.
    """
    export_path = Path(export_dir)
    data_files = list(export_path.glob("*_data.json"))
    if not data_files:
        raise FileNotFoundError(f"No data files found in {export_dir}")

    LOGGER.info("Loading data from: %s", data_files[0])
    with open(data_files[0]) as f:
        data = json.load(f)

    # Handle column format (ids + embeddings arrays)
    if "ids" in data and "embeddings" in data:
        ids = data["ids"]
        embeddings = data["embeddings"]
        records = [{"id": id_, "embedding": emb} for id_, emb in zip(ids, embeddings)]
        LOGGER.info("Loaded %d records (column format)", len(records))
    else:
        # Handle record format (array of records)
        records = data.get("records", [])
        LOGGER.info("Loaded %d records (record format)", len(records))

    # Try to merge metadata from metadata_with_labels.json
    metadata_file = export_path / "metadata_with_labels.json"
    if metadata_file.exists():
        LOGGER.info("Found metadata_with_labels.json, merging fields...")
        with open(metadata_file) as f:
            metadata_list = json.load(f)
        # Build id -> metadata lookup
        id_to_meta = {m["id"]: m for m in metadata_list}
        # Merge metadata fields into records
        merged = 0
        for record in records:
            rec_id = record.get("id", "")
            if rec_id in id_to_meta:
                meta = id_to_meta[rec_id]
                record["filename"] = meta.get("filename", "")
                record["source_url"] = meta.get("source_url", "")
                record["source_id"] = meta.get("source_id", "")
                record["label"] = meta.get("label", "")
                merged += 1
        LOGGER.info("Merged metadata for %d/%d records", merged, len(records))

    return records


def drop_all_collections(host: str = "localhost", port: str = "19530"):
    """Drop all Milvus collections."""
    LOGGER.info("Connecting to Milvus at %s:%s", host, port)
    connections.connect(host=host, port=port)

    collections = utility.list_collections()
    LOGGER.info("Found %d collections: %s", len(collections), collections)

    for name in collections:
        LOGGER.info("Dropping collection: %s", name)
        utility.drop_collection(name)

    LOGGER.info("All collections dropped")
    connections.disconnect("default")


def create_collection_registry(client: MilvusClient, metric_type: str = "IP"):
    """Create _collection_registry if it doesn't exist."""
    if COLLECTION_REGISTRY in client.list_collections():
        LOGGER.info("%s already exists", COLLECTION_REGISTRY)
        return

    LOGGER.info("Creating %s registry", COLLECTION_REGISTRY)
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("data", DataType.JSON)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=2)

    client.create_collection(
        collection_name=COLLECTION_REGISTRY, schema=schema, consistency_level="Strong"
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_type="FLAT",
        metric_type=metric_type,
        index_name="dummy_flat",
    )
    client.create_index(collection_name=COLLECTION_REGISTRY, index_params=index_params)
    client.load_collection(collection_name=COLLECTION_REGISTRY)
    LOGGER.info("%s created successfully", COLLECTION_REGISTRY)


def create_data_collection(client: MilvusClient, collection_id: str, metadata: dict):
    """Create the data collection from exported metadata."""
    LOGGER.info("Creating data collection: %s", collection_id)

    # Build schema from metadata
    schema = client.create_schema(
        auto_id=False, enable_dynamic_field=metadata.get("enable_dynamic_field", True)
    )

    for field_info in metadata["schema"]["fields"]:
        field_name = field_info["name"]
        dtype = DTYPE_MAP.get(field_info["dtype"])
        if dtype is None:
            LOGGER.warning(
                "Unknown dtype %s for field %s, skipping",
                field_info["dtype"],
                field_name,
            )
            continue

        params = field_info.get("params", {})

        if dtype == DataType.VARCHAR:
            schema.add_field(
                field_name,
                dtype,
                is_primary=field_info.get("is_primary", False),
                max_length=params.get("max_length", 255),
            )
        elif dtype == DataType.FLOAT_VECTOR:
            schema.add_field(
                field_name, dtype, dim=params.get("dim", metadata["vector_dim"])
            )
        else:
            schema.add_field(
                field_name, dtype, is_primary=field_info.get("is_primary", False)
            )

    LOGGER.info("Schema fields: %s", [f.name for f in schema.fields])

    # Create collection
    client.create_collection(
        collection_name=collection_id, schema=schema, consistency_level="Strong"
    )

    # Create index using exported index params
    index_info = metadata.get("index_params", {})
    index_type = index_info.get("index_type", "AUTOINDEX")
    metric_type = index_info.get("metric_type", "IP")

    LOGGER.info("Creating index: type=%s, metric=%s", index_type, metric_type)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name=metadata["vector_field"],
        index_type=index_type,
        metric_type=metric_type,
    )
    client.create_index(collection_name=collection_id, index_params=index_params)

    LOGGER.info("Collection %s created successfully", collection_id)
    return metric_type


def register_collection(
    client: MilvusClient,
    collection_id: str,
    collection_name: str,
    pipeline: str,
    metadata: dict,
):
    """Register collection in _collection_registry for visual-search."""
    LOGGER.info("Registering collection in %s", COLLECTION_REGISTRY)

    # Build collection metadata matching visual-search's Collection model
    collection_data = {
        "id": collection_id,
        "pipeline": pipeline,
        "name": collection_name,
        "created_at": datetime.utcnow().isoformat(),
        "tags": {
            "storage-secrets": "local-env",
            "source": "milvus_export_import",
            "original_collection": metadata.get("collection_name", "unknown"),
            "num_entities": metadata.get("num_entities", 0),
            "vector_dim": metadata.get("vector_dim", 256),
            "dynamic_fields": ",".join(metadata.get("dynamic_fields", [])),
        },
        "cameras": "camera_front_wide_120fov",
        "init_params": {
            "index_type": metadata.get("index_params", {}).get(
                "index_type", "AUTOINDEX"
            ),
            "metric_type": metadata.get("index_params", {}).get("metric_type", "IP"),
        },
    }

    # Check if already registered
    existing = client.query(
        collection_name=COLLECTION_REGISTRY,
        filter=f'id == "{collection_id}"',
        output_fields=["id"],
    )

    if existing:
        LOGGER.info("Collection %s already registered, updating...", collection_id)
        client.delete(
            collection_name=COLLECTION_REGISTRY, filter=f'id == "{collection_id}"'
        )

    client.insert(
        collection_name=COLLECTION_REGISTRY,
        data=[
            {
                "id": collection_id,
                "data": collection_data,
                "embedding": [0.0, 0.0],  # dummy vector required by schema
            }
        ],
    )

    LOGGER.info("Collection registered: %s", collection_id)
    LOGGER.info("  Pipeline: %s", pipeline)
    LOGGER.info("  Name: %s", collection_name)
    LOGGER.info("  Tags: %s", collection_data["tags"])


def import_data(
    client: MilvusClient, collection_id: str, records: list, batch_size: int = 1000
):
    """Import records into the collection."""
    LOGGER.info("Importing %d records into %s", len(records), collection_id)

    total_inserted = 0
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        client.insert(collection_name=collection_id, data=batch)
        total_inserted += len(batch)
        if total_inserted % 10000 == 0 or total_inserted == len(records):
            LOGGER.info(
                "  Inserted %d/%d records (%.1f%%)",
                total_inserted,
                len(records),
                100 * total_inserted / len(records),
            )

    # Flush to ensure all segments are persisted before loading
    client.flush(collection_name=collection_id)
    LOGGER.info("Flush complete for %s", collection_id)

    # Load collection for search
    client.load_collection(collection_name=collection_id)

    LOGGER.info("Import complete: %d records", total_inserted)
    return total_inserted


def verify_setup(host: str = "localhost", port: str = "19530"):
    """Verify the setup is correct."""
    client = MilvusClient(uri=f"http://{host}:{port}")

    collections = client.list_collections()
    LOGGER.info("\n=== Verification ===")
    LOGGER.info("Milvus collections: %s", collections)

    # Check registry
    if COLLECTION_REGISTRY in collections:
        results = client.query(
            collection_name=COLLECTION_REGISTRY,
            filter="",
            output_fields=["id", "data"],
            limit=10,
        )
        LOGGER.info("\nRegistered collections in %s:", COLLECTION_REGISTRY)
        for r in results:
            data = r["data"]
            LOGGER.info("  - ID: %s", r["id"])
            LOGGER.info("    Name: %s", data.get("name", "unknown"))
            LOGGER.info("    Pipeline: %s", data.get("pipeline", "unknown"))
            LOGGER.info("    Created: %s", data.get("created_at", "unknown"))

    # Check data collections
    for coll_name in collections:
        if coll_name != COLLECTION_REGISTRY:
            coll = Collection(coll_name)
            coll.load()
            LOGGER.info("\nCollection '%s':", coll_name)
            LOGGER.info("  Entities: %d", coll.num_entities)
            LOGGER.info("  Schema fields: %s", [f.name for f in coll.schema.fields])
            LOGGER.info(
                "  Dynamic fields enabled: %s", coll.schema.enable_dynamic_field
            )

            # Sample a record to show dynamic fields
            sample = client.query(
                collection_name=coll_name, filter="", output_fields=["*"], limit=1
            )
            if sample:
                LOGGER.info("  Sample record keys: %s", list(sample[0].keys()))

    return collections


def main():
    parser = argparse.ArgumentParser(
        description="Setup AV Actions collection for visual-search API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full setup with new collection name
  python setup_av_actions_collection.py --drop-all --verify

  # Keep original collection ID
  python setup_av_actions_collection.py --drop-all --use-original-id --verify

  # Custom collection name
  python setup_av_actions_collection.py --drop-all --collection-id my_collection --verify
""",
    )
    parser.add_argument(
        "--collection-id",
        default="av_actions_benchmark",
        help="Collection ID to create (default: av_actions_benchmark)",
    )
    parser.add_argument(
        "--use-original-id",
        action="store_true",
        help="Use the original collection ID from export metadata",
    )
    parser.add_argument(
        "--collection-name",
        default="AV Actions V2 Benchmark",
        help="Human-readable collection name",
    )
    parser.add_argument(
        "--pipeline",
        default="cosmos_video_search_milvus",
        help="Pipeline name for visual-search",
    )
    parser.add_argument(
        "--export-dir", default=DEFAULT_EXPORT_DIR, help="Directory with exported data"
    )
    parser.add_argument("--host", default="localhost", help="Milvus host")
    parser.add_argument("--port", default="19530", help="Milvus port")
    parser.add_argument(
        "--batch-size", type=int, default=1000, help="Batch size for data import"
    )
    parser.add_argument(
        "--drop-all", action="store_true", help="Drop all existing collections first"
    )
    parser.add_argument(
        "--skip-import",
        action="store_true",
        help="Skip data import (only create collection and register)",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Verify setup after completion"
    )

    args = parser.parse_args()

    try:
        # Load export metadata and data
        metadata = load_export_metadata(args.export_dir)

        # Determine collection ID
        if args.use_original_id:
            collection_id = metadata["collection_name"]
        else:
            collection_id = args.collection_id

        LOGGER.info("Target collection ID: %s", collection_id)

        # Load data if not skipping import
        records = []
        if not args.skip_import:
            records = load_export_data(args.export_dir)

        # Drop existing collections if requested
        if args.drop_all:
            drop_all_collections(args.host, args.port)

        # Connect with MilvusClient
        client = MilvusClient(uri=f"http://{args.host}:{args.port}")

        # Also connect with connections for Collection API
        connections.connect(host=args.host, port=args.port)

        # Create registry
        metric_type = metadata.get("index_params", {}).get("metric_type", "IP")
        create_collection_registry(client, metric_type)

        # Create data collection
        create_data_collection(client, collection_id, metadata)

        # Register with visual-search
        register_collection(
            client, collection_id, args.collection_name, args.pipeline, metadata
        )

        # Import data
        if not args.skip_import and records:
            import_data(client, collection_id, records, args.batch_size)

        # Verify
        if args.verify:
            verify_setup(args.host, args.port)

        connections.disconnect("default")

        LOGGER.info("\n" + "=" * 60)
        LOGGER.info("SUCCESS! Collection '%s' is ready", collection_id)
        LOGGER.info("  - Registered with visual-search API")
        LOGGER.info("  - Pipeline: %s", args.pipeline)
        LOGGER.info(
            "  - Entities: %d",
            len(records) if records else metadata.get("num_entities", 0),
        )
        LOGGER.info("=" * 60)

    except Exception as e:
        LOGGER.error("Setup failed: %s", e, exc_info=True)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
