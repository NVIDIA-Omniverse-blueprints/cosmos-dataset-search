#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
AV Actions v2 Benchmark - Uses existing Milvus collection directly.

This script evaluates text-to-video retrieval on AV Actions dataset using:
- Existing Milvus collection (pre-ingested)
- Cosmos-Embed NIM for text encoding
- Class-level relevance (any video with same label is relevant)
- Proper English queries for action labels
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set

import requests
from pymilvus import Collection, connections

# Reuse existing metrics calculator
sys.path.insert(0, str(Path(__file__).parent))
from metrics_calculator import MetricsCalculator  # noqa: E402
from metrics_calculator import RelevanceManager, RetrievalMetrics

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
LOGGER = logging.getLogger("av-actions-benchmark")

# Defaults
DEFAULT_COLLECTION = "av_actions_benchmark"
DEFAULT_METADATA_JSON = "deploy/standalone/milvus_export_test/metadata_with_labels.json"
DEFAULT_EMBED_URL = "http://localhost:9000"
DEFAULT_MILVUS_HOST = "localhost"
DEFAULT_MILVUS_PORT = "19530"

# Label to English Query Mapping
# Expanding abbreviations: tl = traffic light, aws = all-way stop
LABEL_TO_QUERY = {
    "in-lane nudge": "vehicle performing an in-lane nudge maneuver to adjust position within the lane",
    "lane keep straight road": "Vehicle maintaining lane position while driving on a straight road",
    "keep distance": "Vehicle maintaining safe following distance from the vehicle ahead",
    "lane keep within traffic light intersection": "Vehicle keeping lane while navigating through a traffic light controlled intersection",
    "perform urban lane change": "Vehicle performing a lane change maneuver in an urban driving environment",
    "react to tl: ego straight": "Vehicle reacting to traffic light signal while proceeding straight through intersection",
    "vehicle following": "Vehicle following another vehicle while maintaining safe distance",
    "ego straight through an intersection": "Ego vehicle driving straight through an intersection",
    "lane keep within aws intersection": "Vehicle keeping lane while navigating through an all-way stop intersection",
    "traverse intersection: ego unprotected left turn": "Vehicle making an unprotected left turn at an intersection without dedicated turn signal",
    "lane keep curved road": "Vehicle maintaining lane position while driving on a curved road",
    "out-of-lane nudge": "Vehicle performing a nudge maneuver that briefly moves outside the current lane",
    "traverse intersection: ego protected right turn": "Vehicle making a protected right turn at an intersection with dedicated turn signal",
    "metered lights": "Vehicle navigating through metered traffic lights controlling highway on-ramp access",
    "nudge in intersection": "Vehicle performing a nudge maneuver while inside an intersection",
    "cross-obstacle handling non intersection": "Vehicle handling cross-traffic obstacles outside of intersection areas",
    "2 way stop sign intersection": "Vehicle navigating a two-way stop sign controlled intersection",
    "yield sign intersection": "Vehicle navigating an intersection controlled by yield signs",
    "all way stop": "Vehicle navigating an all-way stop intersection where all directions must stop",
    "react to tl: ego protected left turn": "Vehicle reacting to traffic light while making a protected left turn with dedicated signal",
    "traverse intersection: ego protected left turn": "Vehicle making a protected left turn at intersection with dedicated left turn signal",
}


class CosmosEmbedClient:
    """Client for Cosmos-Embed NIM text encoding."""

    def __init__(self, base_url: str = DEFAULT_EMBED_URL):
        self.base_url = base_url.rstrip("/")
        self.embed_endpoint = f"{self.base_url}/v1/embeddings"

    def encode_text(self, text: str) -> List[float]:
        """Encode text to embedding vector."""
        payload = {
            "input": [text],
            "model": "nvidia/cosmos-embed1",
            "request_type": "query",
            "encoding_format": "float",
        }
        response = requests.post(self.embed_endpoint, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["data"][0]["embedding"]

    def health_check(self) -> bool:
        """Check if Cosmos-Embed NIM is available."""
        try:
            resp = requests.get(f"{self.base_url}/v1/models", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False


class MilvusSearcher:
    """Direct Milvus search for existing collection."""

    def __init__(
        self,
        collection_name: str,
        embed_client: CosmosEmbedClient,
        host: str = DEFAULT_MILVUS_HOST,
        port: str = DEFAULT_MILVUS_PORT,
    ):
        self.collection_name = collection_name
        self.embed_client = embed_client

        connections.connect(host=host, port=port)
        self.collection = Collection(collection_name)
        self.collection.load()

        LOGGER.info(
            "Connected to Milvus collection: %s (%d entities)",
            collection_name,
            self.collection.num_entities,
        )

    def search(self, text_query: str, top_k: int = 10) -> List[Dict]:
        """Search collection with text query, return docs with metadata."""
        # Encode text to embedding
        embedding = self.embed_client.encode_text(text_query)

        # Search Milvus - request all available dynamic fields
        results = self.collection.search(
            data=[embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["*"],  # Get all fields including dynamic ones
        )

        # Format as expected by metrics calculator
        # IMPORTANT: video_id must match what we use for relevance (filename)
        docs = []
        for hit in results[0]:
            # Access entity fields - hit.entity doesn't support default values
            entity = hit.to_dict().get("entity", {})
            filename = entity.get("filename", "")
            docs.append(
                {
                    "score": hit.score,
                    "metadata": {
                        "video_id": filename,  # Use filename for class-level relevance matching
                        "filename": filename,
                        "source_url": entity.get("source_url", ""),
                        "source_id": entity.get("source_id", ""),
                        "id": hit.id,  # Milvus primary key
                    },
                }
            )
        return docs

    def close(self):
        connections.disconnect("default")


def load_av_actions_dataset(metadata_json_path: str) -> tuple:
    """
    Load AV Actions metadata from JSON and return queries and label mapping.

    Uses metadata_with_labels.json which has:
    - id: Milvus primary key
    - filename: video filename (used for matching)
    - label: action label
    - label_id, multilabels, country, month, hour, etc.
    """
    with open(metadata_json_path) as f:
        data = json.load(f)

    LOGGER.info("Loaded %d records from %s", len(data), metadata_json_path)

    # Build label -> filenames mapping for class-level relevance
    label_to_filenames: Dict[str, Set[str]] = defaultdict(set)
    for record in data:
        label_to_filenames[record["label"]].add(record["filename"])

    LOGGER.info("Found %d unique labels", len(label_to_filenames))

    # Verify all labels have English query mappings
    missing_labels = set(label_to_filenames.keys()) - set(LABEL_TO_QUERY.keys())
    if missing_labels:
        LOGGER.warning("Labels without English query mapping: %s", missing_labels)
        # Add fallback for any missing labels
        for label in missing_labels:
            LABEL_TO_QUERY[label] = f"Autonomous vehicle: {label}"

    # Create queries using English descriptions
    # For class-level relevance, we query with the label description
    # and consider all videos with that label as relevant
    queries = []
    for label in sorted(label_to_filenames.keys()):
        # Use English query instead of raw label
        english_query = LABEL_TO_QUERY.get(label, label)
        # Pick first filename as representative (not really used in class-level)
        representative_filename = next(iter(label_to_filenames[label]))
        queries.append(
            (english_query, representative_filename, label)
        )  # Include original label

    LOGGER.info("Created %d English queries for labels", len(queries))
    return queries, label_to_filenames


def run_benchmark(
    collection_name: str,
    metadata_json_path: str,
    top_k: int = 10,
    embed_url: str = DEFAULT_EMBED_URL,
    milvus_host: str = DEFAULT_MILVUS_HOST,
    milvus_port: str = DEFAULT_MILVUS_PORT,
    output_path: str | None = None,
    use_raw_labels: bool = False,
) -> RetrievalMetrics:
    """Run the AV Actions benchmark."""

    # Initialize Cosmos-Embed client
    embed_client = CosmosEmbedClient(embed_url)

    # Health check
    if not embed_client.health_check():
        raise RuntimeError(f"Cosmos-Embed NIM not available at {embed_url}")
    LOGGER.info("Cosmos-Embed NIM is healthy at %s", embed_url)

    # Initialize Milvus searcher
    searcher = MilvusSearcher(collection_name, embed_client, milvus_host, milvus_port)

    # Load dataset
    queries, label_to_filenames = load_av_actions_dataset(metadata_json_path)

    # Setup evaluator with class-level relevance
    relevance_manager = RelevanceManager("class")

    # Build label mapping for relevance manager
    # IMPORTANT: For class-level relevance, we use the ENGLISH QUERY as the key
    # and all filenames with that label as relevant
    all_pairs = []
    for english_query, _, original_label in queries:
        query_key = original_label if use_raw_labels else english_query
        for filename in label_to_filenames[original_label]:
            all_pairs.append((query_key, filename))
    relevance_manager.build_label_mapping(all_pairs)

    calculator = MetricsCalculator(relevance_manager)

    # Run evaluation
    LOGGER.info("=" * 60)
    LOGGER.info("Starting benchmark: %d queries, top_k=%d", len(queries), top_k)
    LOGGER.info("Using %s", "raw labels" if use_raw_labels else "English queries")
    LOGGER.info("=" * 60)

    results = []
    detailed_results = []

    for i, (english_query, representative_filename, original_label) in enumerate(
        queries, 1
    ):
        # Use English query or raw label based on flag
        search_query = original_label if use_raw_labels else english_query
        query_key = search_query  # Key for relevance lookup

        retrieved_docs = searcher.search(search_query, top_k)
        results.append((query_key, representative_filename, retrieved_docs))

        # Calculate hits for logging
        relevant_filenames = label_to_filenames[original_label]
        hits = sum(
            1 for d in retrieved_docs if d["metadata"]["filename"] in relevant_filenames
        )

        # Store detailed result
        detailed_results.append(
            {
                "query_id": i,
                "original_label": original_label,
                "english_query": english_query,
                "search_query": search_query,
                "total_relevant": len(relevant_filenames),
                "hits_at_k": hits,
                "top_results": [
                    {
                        "rank": j + 1,
                        "filename": d["metadata"]["filename"],
                        "score": d["score"],
                        "is_relevant": d["metadata"]["filename"] in relevant_filenames,
                    }
                    for j, d in enumerate(retrieved_docs[:5])  # Top 5 for logging
                ],
            }
        )

        LOGGER.info(
            "[%2d/%d] '%s' | relevant=%d | hits@%d=%d",
            i,
            len(queries),
            original_label[:40],
            len(relevant_filenames),
            top_k,
            hits,
        )

    # Calculate metrics
    metrics = calculator.evaluate_batch(results, top_k)

    # Print summary
    print("\n" + "=" * 60)
    metrics.print_summary()
    print("=" * 60)

    # Save results
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Save metrics
        metrics.save_json(output_file)

        # Save detailed results
        detailed_output = output_file.with_suffix(".detailed.json")
        with open(detailed_output, "w") as f:
            json.dump(
                {
                    "metrics": metrics.to_dict(),
                    "config": {
                        "collection": collection_name,
                        "top_k": top_k,
                        "use_raw_labels": use_raw_labels,
                        "embed_url": embed_url,
                    },
                    "queries": detailed_results,
                },
                f,
                indent=2,
            )

        LOGGER.info("Results saved to: %s", output_file)
        LOGGER.info("Detailed results saved to: %s", detailed_output)

    searcher.close()
    return metrics


def print_label_query_mapping():
    """Print the label to English query mapping."""
    print("\n=== Label to English Query Mapping ===")
    print("-" * 80)
    for label, query in sorted(LABEL_TO_QUERY.items()):
        print(f"\nLabel: {label}")
        print(f"Query: {query}")
    print("-" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="AV Actions v2 Benchmark (direct Milvus search with English queries)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run with default settings (English queries)
  python benchmark_av_actions.py

  # Run with raw labels (for comparison)
  python benchmark_av_actions.py --use-raw-labels

  # Custom top-k and output
  python benchmark_av_actions.py -k 20 -o results/av_actions_benchmark.json

  # Show label mappings
  python benchmark_av_actions.py --show-labels
""",
    )
    parser.add_argument(
        "--collection",
        "-c",
        default=DEFAULT_COLLECTION,
        help=f"Milvus collection name (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--metadata-json",
        "-m",
        default=DEFAULT_METADATA_JSON,
        help=f"Path to metadata JSON file (default: {DEFAULT_METADATA_JSON})",
    )
    parser.add_argument(
        "--top-k", "-k", type=int, default=10, help="Top-K for retrieval (default: 10)"
    )
    parser.add_argument(
        "--embed-url",
        default=DEFAULT_EMBED_URL,
        help=f"Cosmos-Embed NIM URL (default: {DEFAULT_EMBED_URL})",
    )
    parser.add_argument(
        "--milvus-host",
        default=DEFAULT_MILVUS_HOST,
        help=f"Milvus host (default: {DEFAULT_MILVUS_HOST})",
    )
    parser.add_argument(
        "--milvus-port",
        default=DEFAULT_MILVUS_PORT,
        help=f"Milvus port (default: {DEFAULT_MILVUS_PORT})",
    )
    parser.add_argument("--output", "-o", help="Output JSON file for results")
    parser.add_argument(
        "--use-raw-labels",
        action="store_true",
        help="Use raw labels as queries instead of English descriptions",
    )
    parser.add_argument(
        "--show-labels",
        action="store_true",
        help="Print label to English query mapping and exit",
    )

    args = parser.parse_args()

    if args.show_labels:
        print_label_query_mapping()
        return 0

    try:
        run_benchmark(
            collection_name=args.collection,
            metadata_json_path=args.metadata_json,
            top_k=args.top_k,
            embed_url=args.embed_url,
            milvus_host=args.milvus_host,
            milvus_port=args.milvus_port,
            output_path=args.output,
            use_raw_labels=args.use_raw_labels,
        )
        return 0
    except KeyboardInterrupt:
        LOGGER.info("Benchmark interrupted")
        return 130
    except Exception as e:
        LOGGER.error("Benchmark failed: %s", e, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
