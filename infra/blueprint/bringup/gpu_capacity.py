#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read GPU readiness or remaining requests without mutating Kubernetes."""

import argparse
import json
import subprocess
import sys

GPU = "nvidia.com/gpu"


def gpu_request(container):
    resources = container.get("resources", {})
    # Kubernetes defaults an extended-resource request to its limit.
    value = resources.get("requests", {}).get(
        GPU, resources.get("limits", {}).get(GPU, 0)
    )
    return int(value)


def pod_gpu_request(pod):
    """Include bound Pending pods and init/sidecar scheduler reservations."""
    spec = pod["spec"]
    regular = sum(gpu_request(c) for c in spec.get("containers", []))
    sidecars = 0
    init_peak = 0
    for container in spec.get("initContainers", []):
        request = gpu_request(container)
        if container.get("restartPolicy") == "Always":
            sidecars += request
            init_peak = max(init_peak, sidecars)
        else:
            init_peak = max(init_peak, sidecars + request)
    return max(regular + sidecars, init_peak) + int(
        spec.get("overhead", {}).get(GPU, 0)
    )


def available_gpus(nodes, pods, allocatable_only=False):
    remaining = {}
    for node in nodes["items"]:
        spec = node.get("spec", {})
        status = node.get("status", {})
        if (
            spec.get("unschedulable")
            or node["metadata"].get("deletionTimestamp")
            or not any(
                c.get("type") == "Ready" and c.get("status") == "True"
                for c in status.get("conditions", [])
            )
        ):
            continue
        # cvs-gpu is intentionally untainted. Require nodes usable by both
        # Milvus components; dataNode has no NoSchedule/NoExecute tolerations.
        if any(
            t.get("effect") in {"NoSchedule", "NoExecute"}
            for t in spec.get("taints", [])
        ):
            continue
        remaining[node["metadata"]["name"]] = int(
            status.get("allocatable", {}).get(GPU, 0)
        )
    if not allocatable_only:
        for pod in pods["items"]:
            name = pod.get("spec", {}).get("nodeName")
            if name not in remaining or pod.get("status", {}).get("phase") in {
                "Succeeded",
                "Failed",
            }:
                continue
            # A terminating pod still holds its reservation until removed.
            remaining[name] -= pod_gpu_request(pod)
    return sum(max(0, count) for count in remaining.values())


def read_resource(resource, *args):
    return json.loads(
        subprocess.check_output(
            ["kubectl", "get", resource, *args, "-o", "json", "--request-timeout=20s"],
            text=True,
            timeout=30,
            stderr=subprocess.DEVNULL,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selector")
    parser.add_argument("--allocatable", action="store_true")
    args = parser.parse_args()
    try:
        nodes = read_resource("nodes", "-l", args.selector)
        pods = {"items": []} if args.allocatable else read_resource("pods", "-A")
        print(available_gpus(nodes, pods, args.allocatable))
    except (
        subprocess.SubprocessError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ):
        # A denied/failed pod read is not evidence that all GPUs are free.
        print(
            "Unable to read GPU reservations; reporting zero capacity.", file=sys.stderr
        )
        print(0)


if __name__ == "__main__":
    main()
