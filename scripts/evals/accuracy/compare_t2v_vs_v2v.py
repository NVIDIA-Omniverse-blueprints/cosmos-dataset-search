#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Compare Text-to-Video vs Video-to-Video evaluation methods.

Method 1: Text-to-Video
  - Query: Text label → embed with Cosmos-Embed NIM
  - Search: Find nearest video embeddings
  - For each label, check if top-k results have correct label

Method 2: Video-to-Video
  - Query: Video embedding (from Milvus)
  - Search: Find nearest video embeddings (excluding self)
  - Predict label via majority voting
"""

import json
from collections import Counter
from typing import Dict, List

import requests
from pymilvus import Collection, connections

# Config
COLLECTION_NAME = "av_actions_benchmark"
METADATA_PATH = "deploy/standalone/milvus_export_test/metadata_with_labels.json"
EMBED_URL = "http://localhost:9000"


def embed_text(text: str) -> List[float]:
    """Embed text using Cosmos-Embed NIM."""
    payload = {
        "input": [text],
        "model": "nvidia/cosmos-embed1",
        "request_type": "query",
        "encoding_format": "float",
    }
    response = requests.post(f"{EMBED_URL}/v1/embeddings", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]


def compute_metrics(y_true: List[str], y_pred: List[str]) -> Dict:
    """Compute accuracy and macro F1."""
    if not y_true:
        return {"accuracy": 0.0, "macro_f1": 0.0}

    labels = sorted(set(y_true) | set(y_pred))

    # Per-class F1
    f1_scores = []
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
        f1_scores.append(f1)

    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    macro_f1 = sum(f1_scores) / len(f1_scores)

    return {"accuracy": accuracy, "macro_f1": macro_f1}


def run_text_to_video(collection, filename_to_label: Dict, k: int = 1) -> Dict:
    """
    Text-to-Video evaluation.
    For each unique label, embed the label text, search for videos,
    and check if results have correct label.
    """
    labels = sorted(set(filename_to_label.values()))

    y_true = []
    y_pred = []

    print(f"\n[Text-to-Video] Evaluating {len(labels)} labels with k={k}...")

    for label in labels:
        # Embed the label text
        text_embedding = embed_text(label)

        # Search for nearest videos
        results = collection.search(
            data=[text_embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k,
            output_fields=["filename"],
        )

        # Get predicted labels from results
        for hit in results[0]:
            filename = hit.entity.get("filename", "")
            if filename in filename_to_label:
                pred_label = filename_to_label[filename]
                y_true.append(label)  # Query was for this label
                y_pred.append(pred_label)  # Result has this label

    return compute_metrics(y_true, y_pred)


def run_video_to_video(
    collection, filename_to_label: Dict, k: int = 1, limit: int = None
) -> Dict:
    """
    Video-to-Video evaluation (k-NN classification).
    For each video, find k nearest neighbors, predict via majority vote.
    """
    filenames = list(filename_to_label.keys())
    if limit:
        filenames = filenames[:limit]

    y_true = []
    y_pred = []

    print(f"\n[Video-to-Video] Evaluating {len(filenames)} videos with k={k}...")

    for i, filename in enumerate(filenames):
        if (i + 1) % 5000 == 0:
            print(f"  Progress: {i+1}/{len(filenames)}")

        # Get video embedding
        results = collection.query(
            expr=f'filename == "{filename}"', output_fields=["embedding"]
        )
        if not results:
            continue

        embedding = results[0]["embedding"]

        # Search for neighbors
        search_results = collection.search(
            data=[embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=k + 1,
            output_fields=["filename"],
        )

        # Get neighbor labels (exclude self)
        neighbor_labels = []
        for hit in search_results[0]:
            nn_filename = hit.entity.get("filename", "")
            if nn_filename != filename and nn_filename in filename_to_label:
                neighbor_labels.append(filename_to_label[nn_filename])
                if len(neighbor_labels) >= k:
                    break

        if not neighbor_labels:
            continue

        # Majority vote
        predicted = Counter(neighbor_labels).most_common(1)[0][0]

        y_true.append(filename_to_label[filename])
        y_pred.append(predicted)

    return compute_metrics(y_true, y_pred)


def main():
    # Load metadata
    with open(METADATA_PATH) as f:
        metadata = json.load(f)
    filename_to_label = {r["filename"]: r["label"] for r in metadata}
    print(f"Loaded {len(filename_to_label)} videos")

    # Connect to Milvus
    connections.connect(host="localhost", port="19530")
    collection = Collection(COLLECTION_NAME)
    collection.load()
    print(f"Connected to: {COLLECTION_NAME}")

    print("\n" + "=" * 70)
    print("COMPARISON: Text-to-Video vs Video-to-Video")
    print("=" * 70)

    # Text-to-Video
    t2v_k1 = run_text_to_video(collection, filename_to_label, k=1)
    t2v_k10 = run_text_to_video(collection, filename_to_label, k=10)

    # Video-to-Video (use sample for speed, or full dataset)
    v2v_k1 = run_video_to_video(collection, filename_to_label, k=1)
    v2v_k5 = run_video_to_video(collection, filename_to_label, k=5)

    connections.disconnect("default")

    # Print comparison
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)
    print(f"\n{'Method':<35} {'Accuracy':>12} {'Macro F1':>12}")
    print("-" * 70)
    print(
        f"{'Text-to-Video (k=1)':<35} {t2v_k1['accuracy']*100:>11.2f}% {t2v_k1['macro_f1']*100:>11.2f}%"
    )
    print(
        f"{'Text-to-Video (k=10)':<35} {t2v_k10['accuracy']*100:>11.2f}% {t2v_k10['macro_f1']*100:>11.2f}%"
    )
    print(
        f"{'Video-to-Video 1-NN':<35} {v2v_k1['accuracy']*100:>11.2f}% {v2v_k1['macro_f1']*100:>11.2f}%"
    )
    print(
        f"{'Video-to-Video 5-NN':<35} {v2v_k5['accuracy']*100:>11.2f}% {v2v_k5['macro_f1']*100:>11.2f}%"
    )
    print("-" * 70)
    print(f"{'Reference (Cosmos-Embed1-336p)':<35} {'72.30%':>12} {'72.91%':>12}")
    print("=" * 70)


if __name__ == "__main__":
    main()
