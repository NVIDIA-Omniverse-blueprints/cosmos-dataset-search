#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MSR-VTT Benchmark - Text-to-video retrieval on the ingested video collection.

This script evaluates text-to-video retrieval on MSR-VTT dataset using:
- Existing Milvus collection (ingested during integration-ingest)
- Cosmos-Embed NIM for text encoding
- Class-level relevance (any video with same category is relevant)
- English queries derived from MSR-VTT's 20 video categories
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
LOGGER = logging.getLogger("msrvtt-benchmark")

# Defaults
DEFAULT_COLLECTION = "video"
DEFAULT_EMBED_URL = "http://localhost:9000"
DEFAULT_MILVUS_HOST = "localhost"
DEFAULT_MILVUS_PORT = "19530"

# MSR-VTT has 20 video categories (from category.txt in friedrichor/MSR-VTT)
MSRVTT_CATEGORIES = {
    0: "music",
    1: "people",
    2: "gaming",
    3: "sports/actions",
    4: "news/events/politics",
    5: "education",
    6: "tv shows",
    7: "movie/comedy",
    8: "animation",
    9: "vehicles/autos",
    10: "howto",
    11: "travel",
    12: "science/technology",
    13: "animals/pets",
    14: "kids/family",
    15: "documentary",
    16: "food/drink",
    17: "cooking",
    18: "beauty/fashion",
    19: "advertisement",
}

# Category to English Query Mapping for text-to-video retrieval
LABEL_TO_QUERY = {
    "music": "A music video or musical performance on stage",
    "people": "People talking, interacting, or being interviewed",
    "gaming": "Video game gameplay or gaming walkthrough",
    "sports/actions": "Sports highlights or athletes performing physical actions",
    "news/events/politics": "News broadcast reporting on current events or politics",
    "education": "Educational video explaining a topic or classroom lecture",
    "tv shows": "Television show clip or TV series scene",
    "movie/comedy": "Movie scene or comedy sketch performance",
    "animation": "Animated cartoon or computer generated animation",
    "vehicles/autos": "Vehicle driving on a road or automobile demonstration",
    "howto": "How-to tutorial with step by step instructions",
    "travel": "Travel video showing tourist destinations or scenic locations",
    "science/technology": "Science experiment or technology product demonstration",
    "animals/pets": "Animals or pets in their natural habitat or at home",
    "kids/family": "Children playing or family activity together",
    "documentary": "Documentary footage or factual narration",
    "food/drink": "Food or drink review and tasting",
    "cooking": "Cooking recipe or meal preparation in a kitchen",
    "beauty/fashion": "Beauty tutorial or fashion show and styling",
    "advertisement": "Commercial advertisement or product promotion",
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
        embedding = self.embed_client.encode_text(text_query)

        results = self.collection.search(
            data=[embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["*"],
        )

        docs = []
        for hit in results[0]:
            entity = hit.to_dict().get("entity", {})
            filename = entity.get("filename", "")
            docs.append(
                {
                    "score": hit.score,
                    "metadata": {
                        "video_id": filename,
                        "filename": filename,
                        "source_url": entity.get("source_url", ""),
                        "source_id": entity.get("source_id", ""),
                        "id": hit.id,
                    },
                }
            )
        return docs

    def close(self):
        connections.disconnect("default")


def load_msrvtt_dataset(metadata_json_path: str) -> tuple:
    """
    Load MSR-VTT metadata and return queries and category mapping.

    Accepts metadata in the same format as the HuggingFace friedrichor/MSR-VTT
    dataset (msrvtt_test_1k.json): list of dicts with video_id, video, category (int).
    """
    with open(metadata_json_path) as f:
        data = json.load(f)

    LOGGER.info("Loaded %d records from %s", len(data), metadata_json_path)

    # Build category -> filenames mapping for class-level relevance
    category_to_filenames: Dict[str, Set[str]] = defaultdict(set)
    for record in data:
        cat_id = record.get("category", -1)
        cat_name = MSRVTT_CATEGORIES.get(cat_id, f"unknown_{cat_id}")
        filename = record.get("video", record.get("video_id", ""))
        if filename:
            category_to_filenames[cat_name].add(filename)

    LOGGER.info("Found %d categories with videos", len(category_to_filenames))

    # Create queries using English descriptions
    queries = []
    for cat_name in sorted(category_to_filenames.keys()):
        english_query = LABEL_TO_QUERY.get(cat_name, cat_name)
        representative_filename = next(iter(category_to_filenames[cat_name]))
        queries.append((english_query, representative_filename, cat_name))

    LOGGER.info("Created %d English queries for categories", len(queries))
    return queries, category_to_filenames


def run_benchmark(
    collection_name: str,
    metadata_json_path: str,
    top_k: int = 10,
    embed_url: str = DEFAULT_EMBED_URL,
    milvus_host: str = DEFAULT_MILVUS_HOST,
    milvus_port: str = DEFAULT_MILVUS_PORT,
    output_path: str | None = None,
) -> RetrievalMetrics:
    """Run the MSR-VTT benchmark."""

    embed_client = CosmosEmbedClient(embed_url)

    if not embed_client.health_check():
        raise RuntimeError(f"Cosmos-Embed NIM not available at {embed_url}")
    LOGGER.info("Cosmos-Embed NIM is healthy at %s", embed_url)

    searcher = MilvusSearcher(collection_name, embed_client, milvus_host, milvus_port)

    queries, category_to_filenames = load_msrvtt_dataset(metadata_json_path)

    relevance_manager = RelevanceManager("class")

    all_pairs = []
    for english_query, _, original_label in queries:
        for filename in category_to_filenames[original_label]:
            all_pairs.append((english_query, filename))
    relevance_manager.build_label_mapping(all_pairs)

    calculator = MetricsCalculator(relevance_manager)

    LOGGER.info("=" * 60)
    LOGGER.info("Starting MSR-VTT benchmark: %d queries, top_k=%d", len(queries), top_k)
    LOGGER.info("=" * 60)

    results = []
    detailed_results = []

    for i, (english_query, representative_filename, original_label) in enumerate(
        queries, 1
    ):
        retrieved_docs = searcher.search(english_query, top_k)
        results.append((english_query, representative_filename, retrieved_docs))

        relevant_filenames = category_to_filenames[original_label]
        hits = sum(
            1 for d in retrieved_docs if d["metadata"]["filename"] in relevant_filenames
        )

        detailed_results.append(
            {
                "query_id": i,
                "category": original_label,
                "english_query": english_query,
                "total_relevant": len(relevant_filenames),
                "hits_at_k": hits,
                "top_results": [
                    {
                        "rank": j + 1,
                        "filename": d["metadata"]["filename"],
                        "score": d["score"],
                        "is_relevant": d["metadata"]["filename"] in relevant_filenames,
                    }
                    for j, d in enumerate(retrieved_docs[:5])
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

    metrics = calculator.evaluate_batch(results, top_k)

    print("\n" + "=" * 60)
    metrics.print_summary()
    print("=" * 60)

    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        metrics.save_json(output_file)

        detailed_output = output_file.with_suffix(".detailed.json")
        with open(detailed_output, "w") as f:
            json.dump(
                {
                    "metrics": metrics.to_dict(),
                    "config": {
                        "collection": collection_name,
                        "top_k": top_k,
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
    """Print the category to English query mapping."""
    print("\n=== MSR-VTT Category to English Query Mapping ===")
    print("-" * 80)
    for cat_id in sorted(MSRVTT_CATEGORIES.keys()):
        cat_name = MSRVTT_CATEGORIES[cat_id]
        query = LABEL_TO_QUERY.get(cat_name, "")
        print(f"\n[{cat_id:2d}] {cat_name}")
        print(f"     Query: {query}")
    print("-" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="MSR-VTT Benchmark (direct Milvus search with category queries)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run against the ingested video collection
  python benchmark_msrvtt.py --metadata-json /tmp/msrvtt_test_1k.json

  # Custom collection and output
  python benchmark_msrvtt.py -c video -k 20 -o results/msrvtt_benchmark.json

  # Show category mappings
  python benchmark_msrvtt.py --show-labels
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
        required=True,
        help="Path to MSR-VTT metadata JSON (e.g. msrvtt_test_1k.json from HuggingFace)",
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
        "--show-labels",
        action="store_true",
        help="Print category to English query mapping and exit",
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
