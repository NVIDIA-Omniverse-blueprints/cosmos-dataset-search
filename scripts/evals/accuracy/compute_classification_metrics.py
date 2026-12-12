#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Compute Accuracy and F1 Score for AV Actions Classification

Methodology:
1. For each video in the dataset:
   - Use its embedding to find k nearest neighbors (excluding itself)
   - Predict label = majority vote of neighbors' labels
   - Compare prediction to ground truth label

2. Accuracy = (number of correct predictions) / (total predictions)

3. F1 Score (per class):
   - Precision = TP / (TP + FP)
   - Recall = TP / (TP + FN)
   - F1 = 2 * Precision * Recall / (Precision + Recall)

4. Macro F1 = mean of all class F1 scores
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from pymilvus import Collection, connections

# Config
COLLECTION_NAME = "av_actions_benchmark"
METADATA_PATH = "deploy/standalone/milvus_export_test/metadata_with_labels.json"


def compute_precision_recall_f1(y_true: List[str], y_pred: List[str]) -> Dict:
    """
    Compute per-class and overall metrics manually (no sklearn dependency).

    For each class c:
        TP = videos with true=c and pred=c
        FP = videos with true!=c and pred=c
        FN = videos with true=c and pred!=c

        Precision_c = TP / (TP + FP)
        Recall_c = TP / (TP + FN)
        F1_c = 2 * P * R / (P + R)
    """
    if not y_true:
        return {
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "total_samples": 0,
            "total_correct": 0,
            "per_class": {},
        }

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)}, y_pred has {len(y_pred)}"
        )

    # Get all unique labels
    labels = sorted(set(y_true) | set(y_pred))

    # Count TP, FP, FN for each class
    class_metrics = {}

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        class_metrics[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,  # Total actual instances of this class
        }

    # Compute macro averages (unweighted mean across classes)
    macro_precision = sum(m["precision"] for m in class_metrics.values()) / len(labels)
    macro_recall = sum(m["recall"] for m in class_metrics.values()) / len(labels)
    macro_f1 = sum(m["f1"] for m in class_metrics.values()) / len(labels)

    # Compute accuracy
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true)

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "total_samples": len(y_true),
        "total_correct": correct,
        "per_class": class_metrics,
    }


def run_knn_classification(
    k: int = 1, limit: int | None = None
) -> Tuple[List[str], List[str]]:
    """
    Run k-NN classification on all videos.
    Returns (y_true, y_pred) lists.
    """
    # Load metadata
    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    filename_to_label = {r["filename"]: r["label"] for r in metadata}
    print(f"Loaded {len(filename_to_label)} videos with labels")

    # Connect to Milvus
    connections.connect(host="localhost", port="19530")
    collection = Collection(COLLECTION_NAME)
    collection.load()
    print(
        f"Connected to collection: {COLLECTION_NAME} ({collection.num_entities} entities)"
    )

    # Get all filenames to evaluate
    filenames = list(filename_to_label.keys())
    if limit is not None:
        filenames = filenames[:limit]

    y_true = []
    y_pred = []

    print(f"\nRunning {k}-NN classification on {len(filenames)} videos...")

    for i, filename in enumerate(filenames):
        if (i + 1) % 2000 == 0:
            print(
                f"  Progress: {i+1}/{len(filenames)} ({100*(i+1)/len(filenames):.1f}%)"
            )

        # Get embedding for this video
        results = collection.query(
            expr=f'filename == "{filename}"', output_fields=["embedding"]
        )

        if not results:
            continue

        embedding = results[0]["embedding"]

        # Search for k+1 neighbors (to exclude self)
        search_results = collection.search(
            data=[embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k + 1,
            output_fields=["filename"],
        )

        # Get neighbor labels (excluding self)
        neighbor_labels = []
        for hit in search_results[0]:
            nn_filename = hit.entity.get("filename", "")
            if nn_filename != filename and nn_filename in filename_to_label:
                neighbor_labels.append(filename_to_label[nn_filename])
                if len(neighbor_labels) >= k:
                    break

        if not neighbor_labels:
            continue

        # Predict via majority voting
        label_counts = Counter(neighbor_labels)
        predicted_label = label_counts.most_common(1)[0][0]

        y_true.append(filename_to_label[filename])
        y_pred.append(predicted_label)

    connections.disconnect("default")
    return y_true, y_pred


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compute classification metrics for AV Actions"
    )
    parser.add_argument(
        "-k", type=int, default=1, help="Number of neighbors (default: 1)"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of videos (for testing)"
    )
    parser.add_argument("-o", "--output", help="Output JSON file")
    args = parser.parse_args()

    print("=" * 70)
    print(f"AV Actions Classification - {args.k}-NN")
    print("=" * 70)

    # Run classification
    y_true, y_pred = run_knn_classification(k=args.k, limit=args.limit)

    # Compute metrics
    print(f"\nComputing metrics for {len(y_true)} predictions...")
    metrics = compute_precision_recall_f1(y_true, y_pred)

    # Print results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Total Videos Evaluated: {metrics['total_samples']}")
    print(f"Total Correct:          {metrics['total_correct']}")
    print("-" * 70)
    print(f"ACCURACY:               {metrics['accuracy']*100:.2f}%")
    print(f"MACRO F1:               {metrics['macro_f1']*100:.2f}%")
    print(f"MACRO PRECISION:        {metrics['macro_precision']*100:.2f}%")
    print(f"MACRO RECALL:           {metrics['macro_recall']*100:.2f}%")
    print("=" * 70)

    # Print per-class breakdown
    print("\nPER-CLASS BREAKDOWN:")
    print("-" * 70)
    print(f"{'Label':<50} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Support':>8}")
    print("-" * 70)

    for label in sorted(
        metrics["per_class"].keys(), key=lambda x: -metrics["per_class"][x]["f1"]
    ):
        m = metrics["per_class"][label]
        print(
            f"{label:<50} {m['precision']*100:>7.1f}% {m['recall']*100:>7.1f}% "
            f"{m['f1']*100:>7.1f}% {m['support']:>8}"
        )

    print("-" * 70)

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_data = {
            "config": {"k": args.k, "limit": args.limit},
            "metrics": {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "total_samples": metrics["total_samples"],
                "total_correct": metrics["total_correct"],
            },
            "per_class": {
                label: {
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "support": m["support"],
                }
                for label, m in metrics["per_class"].items()
            },
        }

        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
