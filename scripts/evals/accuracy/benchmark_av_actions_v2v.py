#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
AV Actions v2 Benchmark - Video-to-Video (1-NN Classification)

This evaluates video embeddings by:
1. For each video, find K nearest neighbors (excluding itself)
2. Check if neighbor labels match query video label
3. Compute Classification Accuracy and Macro F1-score

This methodology matches the reference benchmark numbers:
- Cosmos-Embed1-224p: 65.82% F1, 66.00% Accuracy
- Cosmos-Embed1-336p: 72.91% F1, 72.30% Accuracy
"""

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from pymilvus import Collection, connections
from sklearn.metrics import accuracy_score, classification_report, f1_score

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
LOGGER = logging.getLogger("av-actions-v2v-benchmark")

# Defaults
DEFAULT_COLLECTION = "av_actions_benchmark"
DEFAULT_METADATA_JSON = "deploy/standalone/milvus_export_test/metadata_with_labels.json"
DEFAULT_MILVUS_HOST = "localhost"
DEFAULT_MILVUS_PORT = "19530"


def load_metadata(metadata_json_path: str) -> Dict[str, dict]:
    """Load metadata and create filename -> record mapping."""
    with open(metadata_json_path) as f:
        data = json.load(f)

    filename_to_record = {r["filename"]: r for r in data}
    LOGGER.info(
        "Loaded %d records from %s", len(filename_to_record), metadata_json_path
    )

    # Count per label
    label_counts = defaultdict(int)
    for r in data:
        label_counts[r["label"]] += 1

    LOGGER.info("Labels distribution:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        LOGGER.info("  %s: %d", label, count)

    return filename_to_record


class MilvusV2VEvaluator:
    """Video-to-Video 1-NN classification evaluator using Milvus."""

    def __init__(
        self,
        collection_name: str,
        metadata: Dict[str, dict],
        host: str = DEFAULT_MILVUS_HOST,
        port: str = DEFAULT_MILVUS_PORT,
    ):
        self.collection_name = collection_name
        self.metadata = metadata

        connections.connect(host=host, port=port)
        self.collection = Collection(collection_name)
        self.collection.load()

        LOGGER.info(
            "Connected to Milvus collection: %s (%d entities)",
            collection_name,
            self.collection.num_entities,
        )

    def get_video_embedding(self, filename: str) -> List[float] | None:
        """Retrieve embedding for a video by filename."""
        results = self.collection.query(
            expr=f'filename == "{filename}"', output_fields=["embedding"]
        )
        if results:
            return results[0]["embedding"]
        return None

    def search_nearest_neighbors(
        self, embedding: List[float], top_k: int = 2, exclude_filename: str = None
    ) -> List[Dict]:
        """Search for nearest neighbors, optionally excluding the query video."""
        # Search with top_k+1 to account for self-match
        search_k = top_k + 1 if exclude_filename else top_k

        results = self.collection.search(
            data=[embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=search_k,
            output_fields=["filename"],
        )

        neighbors = []
        for hit in results[0]:
            filename = hit.entity.get("filename", "")
            if exclude_filename and filename == exclude_filename:
                continue
            neighbors.append({"filename": filename, "score": hit.score})
            if len(neighbors) >= top_k:
                break

        return neighbors

    def evaluate_knn_classification(
        self, k: int = 1, sample_size: int = None, seed: int = 42
    ) -> Dict:
        """
        Evaluate k-NN classification accuracy and F1.

        For each video:
        1. Get its embedding from Milvus
        2. Find k nearest neighbors (excluding itself)
        3. Predict label = majority vote of neighbors' labels
        4. Compare to ground truth
        """
        from collections import Counter

        random.seed(seed)

        # Get all filenames that exist in both Milvus and metadata
        all_filenames = list(self.metadata.keys())

        if sample_size and sample_size < len(all_filenames):
            # Stratified sampling - sample proportionally from each class
            label_to_files = defaultdict(list)
            for fn in all_filenames:
                label_to_files[self.metadata[fn]["label"]].append(fn)

            sampled_files = []
            samples_per_class = max(1, sample_size // len(label_to_files))

            for label, files in label_to_files.items():
                n_samples = min(len(files), samples_per_class)
                sampled_files.extend(random.sample(files, n_samples))

            # If we need more samples, add randomly
            remaining = sample_size - len(sampled_files)
            if remaining > 0:
                available = [f for f in all_filenames if f not in sampled_files]
                sampled_files.extend(
                    random.sample(available, min(remaining, len(available)))
                )

            eval_filenames = sampled_files[:sample_size]
            LOGGER.info("Sampled %d videos for evaluation", len(eval_filenames))
        else:
            eval_filenames = all_filenames
            LOGGER.info("Evaluating all %d videos", len(eval_filenames))

        y_true = []
        y_pred = []
        detailed_results = []

        total = len(eval_filenames)
        for i, filename in enumerate(eval_filenames, 1):
            if i % 500 == 0 or i == total:
                LOGGER.info("Progress: %d/%d (%.1f%%)", i, total, 100 * i / total)

            # Get ground truth label
            true_label = self.metadata[filename]["label"]

            # Get embedding
            embedding = self.get_video_embedding(filename)
            if embedding is None:
                LOGGER.warning("No embedding found for %s, skipping", filename)
                continue

            # Find k nearest neighbors (excluding self)
            neighbors = self.search_nearest_neighbors(
                embedding, top_k=k, exclude_filename=filename
            )

            if not neighbors:
                LOGGER.warning("No neighbors found for %s, skipping", filename)
                continue

            # Get labels of all neighbors
            neighbor_labels = []
            for neighbor in neighbors:
                nn_filename = neighbor["filename"]
                if nn_filename in self.metadata:
                    neighbor_labels.append(self.metadata[nn_filename]["label"])

            if not neighbor_labels:
                LOGGER.warning("No valid neighbor labels for %s, skipping", filename)
                continue

            # Predict label via majority voting
            label_counts = Counter(neighbor_labels)
            pred_label = label_counts.most_common(1)[0][0]

            # For logging, use first neighbor info
            nn_filename = neighbors[0]["filename"]
            nn_score = neighbors[0]["score"]

            y_true.append(true_label)
            y_pred.append(pred_label)

            detailed_results.append(
                {
                    "query_filename": filename,
                    "query_label": true_label,
                    "nn_filename": nn_filename,
                    "nn_label": pred_label,
                    "nn_score": nn_score,
                    "correct": true_label == pred_label,
                }
            )

        # Guard against empty evaluation set
        if not y_true:
            LOGGER.error("No valid samples evaluated. Check collection and metadata.")
            return {
                "metrics": {
                    "accuracy": 0.0,
                    "f1_macro": 0.0,
                    "f1_weighted": 0.0,
                    "f1_micro": 0.0,
                    "total_evaluated": 0,
                    "total_correct": 0,
                },
                "per_class": {},
                "detailed_results": [],
            }

        # Compute metrics
        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average="macro")
        f1_weighted = f1_score(y_true, y_pred, average="weighted")
        f1_micro = f1_score(y_true, y_pred, average="micro")

        # Per-class metrics
        class_report = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )

        return {
            "metrics": {
                "accuracy": accuracy * 100,
                "f1_macro": f1_macro * 100,
                "f1_weighted": f1_weighted * 100,
                "f1_micro": f1_micro * 100,
                "total_evaluated": len(y_true),
                "total_correct": sum(1 for t, p in zip(y_true, y_pred) if t == p),
            },
            "per_class": class_report,
            "detailed_results": detailed_results,
        }

    def close(self):
        connections.disconnect("default")


def run_benchmark(
    collection_name: str,
    metadata_json_path: str,
    k: int = 1,
    sample_size: int | None = None,
    output_path: str | None = None,
    milvus_host: str = DEFAULT_MILVUS_HOST,
    milvus_port: str = DEFAULT_MILVUS_PORT,
    seed: int = 42,
) -> Dict:
    """Run the video-to-video 1-NN classification benchmark."""

    # Load metadata
    metadata = load_metadata(metadata_json_path)

    # Initialize evaluator
    evaluator = MilvusV2VEvaluator(collection_name, metadata, milvus_host, milvus_port)

    # Run evaluation
    LOGGER.info("=" * 60)
    LOGGER.info("Starting %d-NN Classification Benchmark", k)
    LOGGER.info("Collection: %s", collection_name)
    LOGGER.info("k (neighbors): %d", k)
    LOGGER.info("Sample size: %s", sample_size if sample_size else "ALL")
    LOGGER.info("=" * 60)

    results = evaluator.evaluate_knn_classification(
        k=k, sample_size=sample_size, seed=seed
    )

    # Print summary
    print("\n" + "=" * 60)
    print(f"{k}-NN CLASSIFICATION RESULTS")
    print("=" * 60)
    print(f"Total Evaluated:  {results['metrics']['total_evaluated']}")
    print(f"Total Correct:    {results['metrics']['total_correct']}")
    print("-" * 60)
    print(f"Accuracy:         {results['metrics']['accuracy']:.2f}%")
    print(f"F1 (Macro):       {results['metrics']['f1_macro']:.2f}%")
    print(f"F1 (Weighted):    {results['metrics']['f1_weighted']:.2f}%")
    print(f"F1 (Micro):       {results['metrics']['f1_micro']:.2f}%")
    print("=" * 60)

    # Print per-class accuracy
    print("\nPer-Class Performance:")
    print("-" * 60)
    print(f"{'Label':<50} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 60)

    for label in sorted(results["per_class"].keys()):
        if label in ["accuracy", "macro avg", "weighted avg"]:
            continue
        stats = results["per_class"][label]
        print(
            f"{label:<50} {stats['precision']*100:>9.1f}% {stats['recall']*100:>9.1f}% {stats['f1-score']*100:>9.1f}%"
        )

    print("-" * 60)

    # Save results
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Save summary (without detailed results for smaller file)
        summary_output = {
            "config": {
                "collection": collection_name,
                "k": k,
                "sample_size": sample_size,
                "seed": seed,
                "method": f"{k}-NN Classification",
            },
            "metrics": results["metrics"],
            "per_class": results["per_class"],
        }

        with open(output_file, "w") as f:
            json.dump(summary_output, f, indent=2)
        LOGGER.info("Results saved to: %s", output_file)

        # Save detailed results separately
        detailed_output = output_file.with_suffix(".detailed.json")
        with open(detailed_output, "w") as f:
            json.dump(
                {
                    "config": summary_output["config"],
                    "metrics": results["metrics"],
                    "results": results["detailed_results"][
                        :1000
                    ],  # Limit for file size
                },
                f,
                indent=2,
            )
        LOGGER.info("Detailed results saved to: %s", detailed_output)

    evaluator.close()
    return results


def main():
    parser = argparse.ArgumentParser(
        description="AV Actions v2 Benchmark - Video-to-Video 1-NN Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with 1000 samples
  python benchmark_av_actions_v2v.py --sample-size 1000

  # Full evaluation (all ~42k videos)
  python benchmark_av_actions_v2v.py -o results/av_actions_v2v_full.json

  # Custom collection
  python benchmark_av_actions_v2v.py -c my_collection -m my_metadata.json

Reference Numbers (to match):
  Cosmos-Embed1-224p: 65.82% F1, 66.00% Accuracy
  Cosmos-Embed1-336p: 72.91% F1, 72.30% Accuracy
  Cosmos-Embed1-448p: 63.48% F1, 63.00% Accuracy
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
        "--k",
        "-k",
        type=int,
        default=1,
        help="Number of neighbors for k-NN classification (default: 1)",
    )
    parser.add_argument(
        "--sample-size",
        "-n",
        type=int,
        default=None,
        help="Number of videos to evaluate (default: all)",
    )
    parser.add_argument("--output", "-o", help="Output JSON file for results")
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
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for sampling (default: 42)"
    )

    args = parser.parse_args()

    try:
        run_benchmark(
            collection_name=args.collection,
            metadata_json_path=args.metadata_json,
            k=args.k,
            sample_size=args.sample_size,
            output_path=args.output,
            milvus_host=args.milvus_host,
            milvus_port=args.milvus_port,
            seed=args.seed,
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
