# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only admission snapshot for the rendered adaptive LanceDB application.

Run after rendering Helm and before installation, with adaptive scaled to zero.
Only kubectl GET is used; no Secret reads, exec, storage writes or mutations.
This does not establish data parity or reserve capacity. The chart's known-collection
init check and post-start acceptance remain required.
"""

import argparse
import json
import re
import subprocess
from decimal import ROUND_CEILING, Decimal
from pathlib import Path, PurePosixPath

import yaml


class PreflightError(Exception):
    """A bounded, credential-free operator diagnostic."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def require(condition, code, message):
    if not condition:
        raise PreflightError(code, message)


def quantity(value, resource):
    """Parse Kubernetes quantities and round to scheduler CPU/memory units."""
    match = re.fullmatch(
        r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+|[numkKMGTPE]|[KMGTPE]i)?",
        str(value),
    )
    require(match, "quantity", "Unsupported or negative resource quantity")
    number, suffix = Decimal(match[1]), match[2] or ""
    powers = {
        "n": -9,
        "u": -6,
        "m": -3,
        "k": 3,
        "K": 3,
        "M": 6,
        "G": 9,
        "T": 12,
        "P": 15,
        "E": 18,
        "": 0,
    }
    if suffix.endswith("i"):
        number *= Decimal(1024) ** ("KMGTPE".index(suffix[0]) + 1)
    elif re.fullmatch(r"[eE][+-]?[0-9]+", suffix):
        number *= Decimal(10) ** int(suffix[1:])
    else:
        number *= Decimal(10) ** powers[suffix]
    scale = Decimal(1000) if resource == "cpu" else Decimal(1)
    return (number * scale).to_integral_value(rounding=ROUND_CEILING) / scale


def requests(spec, resource):
    """Include regular/init-sidecar peaks and Pod overhead in requested capacity."""

    def container_request(container):
        resources = container.get("resources", {})
        return quantity(
            resources.get("requests", {}).get(
                resource, resources.get("limits", {}).get(resource, "0")
            ),
            resource,
        )

    regular = sum(container_request(c) for c in spec.get("containers", []))
    sidecars = Decimal(0)
    peak = Decimal(0)
    for container in spec.get("initContainers", []):
        current = container_request(container)
        if container.get("restartPolicy") == "Always":
            sidecars += current
            peak = max(peak, sidecars)
        else:
            peak = max(peak, sidecars + current)
    computed = max(regular + sidecars, peak)
    # Pod-level requests, when present, are the scheduler's pod budget.
    pod_request = spec.get("resources", {}).get("requests", {}).get(resource)
    if pod_request is not None:
        computed = quantity(pod_request, resource)
    return computed + quantity(spec.get("overhead", {}).get(resource, "0"), resource)


class Kubectl:
    def __init__(self, context, namespace):
        self.context = context
        self.namespace = namespace

    def get(self, resource, *arguments, cluster=False):
        command = ["kubectl", "--context", self.context, "--request-timeout=20s"]
        if not cluster:
            command += ["--namespace", self.namespace]
        command += ["get", resource, *arguments, "-o", "json"]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=30, check=False
            )
            require(result.returncode == 0, "kubectl", "Read-only kubectl GET failed")
            return json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            raise PreflightError("kubectl", "Read-only kubectl GET failed") from None


def literal_env(container, key):
    matches = [item for item in container.get("env", []) if item.get("name") == key]
    require(
        len(matches) == 1 and "value" in matches[0] and "valueFrom" not in matches[0],
        "environment",
        "Backend and URI must be unique literal environment values",
    )
    return matches[0]["value"]


def digest(image):
    image = (image or "").split("://", 1)[-1]
    match = re.search(r"(?:@|^)(sha256:[0-9a-f]{64})$", image)
    require(
        match, "image", "Application images must identify an immutable SHA256 digest"
    )
    return match[1]


def root_mount(spec, container, uri):
    mounts = [m for m in container.get("volumeMounts", []) if m.get("mountPath") == uri]
    require(
        len(mounts) == 1,
        "mount",
        "Each application must mount its Lance URI exactly once",
    )
    mount = mounts[0]
    require(
        not mount.get("subPath")
        and not mount.get("subPathExpr")
        and not mount.get("readOnly"),
        "mount",
        "Lance must use a writable full-root PVC mount without subPath",
    )
    for other in container.get("volumeMounts", []):
        path = other.get("mountPath", "")
        require(
            other is mount or not path.startswith(uri.rstrip("/") + "/"),
            "mount",
            "A nested mount would hide part of the Lance directory",
        )
    volumes = [v for v in spec.get("volumes", []) if v.get("name") == mount["name"]]
    require(len(volumes) == 1, "mount", "Lance volume must resolve to exactly one PVC")
    pvc = volumes[0].get("persistentVolumeClaim", {})
    require(
        pvc.get("claimName") and not pvc.get("readOnly"),
        "mount",
        "Lance volume must reference a writable existing PVC",
    )
    return pvc["claimName"]


def ready(pod):
    return (
        not pod.get("metadata", {}).get("deletionTimestamp")
        and pod.get("status", {}).get("phase") == "Running"
        and any(
            c.get("type") == "Ready" and c.get("status") == "True"
            for c in pod.get("status", {}).get("conditions", [])
        )
    )


def tolerates(taint, tolerations):
    for item in tolerations:
        if item.get("effect") not in (None, "", taint.get("effect")):
            continue
        operator = item.get("operator", "Equal")
        if operator == "Exists" and item.get("key", "") in ("", taint["key"]):
            return True
        if (
            operator == "Equal"
            and item.get("key") == taint["key"]
            and item.get("value", "") == taint.get("value", "")
        ):
            return True
    return False


def preflight(context, namespace, documents):
    require(
        all(
            isinstance(v, str) and v.strip() == v and v and not v.startswith("-")
            for v in (context, namespace)
        ),
        "target",
        "An explicit nonempty context and namespace are required",
    )
    applications = [
        d
        for d in documents
        if isinstance(d, dict)
        and d.get("kind") == "StatefulSet"
        and {
            c.get("name")
            for c in d.get("spec", {})
            .get("template", {})
            .get("spec", {})
            .get("containers", [])
        }
        == {"api", "worker"}
    ]
    require(
        len(applications) == 1,
        "manifest",
        "Render exactly one adaptive API/worker StatefulSet",
    )
    application = applications[0]
    require(
        application.get("metadata", {}).get("namespace", namespace) == namespace,
        "namespace",
        "Rendered application namespace differs from the explicit namespace",
    )
    require(
        application["spec"].get("replicas") == 1,
        "replicas",
        "Shared local Lance requires one adaptive replica",
    )
    template = application["spec"]["template"]
    spec = template["spec"]
    labels = template.get("metadata", {}).get("labels", {})
    require(
        not spec.get("nodeName")
        and spec.get("schedulerName", "default-scheduler") == "default-scheduler",
        "scheduling",
        "Use the default scheduler without a fixed nodeName",
    )
    affinity = spec.get("affinity", {})
    terms = affinity.get("podAffinity", {}).get(
        "requiredDuringSchedulingIgnoredDuringExecution", []
    )
    require(
        len(terms) == 1 and terms[0].get("topologyKey") == "kubernetes.io/hostname",
        "affinity",
        "Require exactly one base-pod hostname affinity term",
    )
    term = terms[0]
    require(
        term.get("namespaces", [namespace]) == [namespace]
        and "namespaceSelector" not in term,
        "affinity",
        "Base pod affinity must select only the explicit namespace",
    )
    selector = term.get("labelSelector", {}).get("matchLabels", {})
    require(
        selector
        and not term.get("labelSelector", {}).get("matchExpressions")
        and all(
            isinstance(k, str)
            and isinstance(v, str)
            and re.fullmatch(r"[A-Za-z0-9._/-]+", k)
            and re.fullmatch(r"[A-Za-z0-9._-]+", v)
            for k, v in selector.items()
        ),
        "selector",
        "Use nonempty explicit base-pod matchLabels",
    )
    require(
        not all(labels.get(k) == v for k, v in selector.items()),
        "selector",
        "Base pod selector must not match the adaptive pod itself",
    )
    require(
        not affinity.get("nodeAffinity") and not affinity.get("podAntiAffinity"),
        "scheduling",
        "Additional affinity needs a separate scheduler-aware review",
    )

    containers = spec["containers"]
    uri = literal_env(containers[0], "LANCEDB_URI")
    require(
        isinstance(uri, str)
        and uri.startswith("/")
        and str(PurePosixPath(uri)) == uri
        and uri != "/"
        and ".." not in uri.split("/"),
        "uri",
        "Lance URI must be a normalized dedicated absolute directory",
    )
    expected_digest = digest(containers[0].get("image"))
    claim = root_mount(spec, containers[0], uri)
    for container in containers:
        require(
            literal_env(container, "VECTOR_DB_BACKEND") == "lancedb"
            and literal_env(container, "LANCEDB_URI") == uri,
            "environment",
            "Both adaptive containers must select the same Lance backend and URI",
        )
        require(
            digest(container.get("image")) == expected_digest,
            "image",
            "Both adaptive containers must use the same immutable image",
        )
        require(
            root_mount(spec, container, uri) == claim,
            "mount",
            "Both adaptive containers must use the same existing PVC",
        )
        require(
            all(
                key in container.get("resources", {}).get("requests", {})
                for key in ("cpu", "memory")
            ),
            "capacity",
            "Explicit CPU and memory requests are required for both containers",
        )
    for container in spec.get("initContainers", []):
        require(
            digest(container.get("image")) == expected_digest,
            "image",
            "Init checks must use the same immutable application image",
        )
    client = Kubectl(context, namespace)
    selected = client.get(
        "pods", "--selector", ",".join(f"{k}={v}" for k, v in sorted(selector.items()))
    )["items"]
    require(
        len(selected) == 1 and ready(selected[0]),
        "base-pod",
        "Selector must identify exactly one non-terminating Ready base pod",
    )
    base = selected[0]
    require(
        base["metadata"].get("namespace") == namespace,
        "namespace",
        "Selected base pod belongs to a different namespace",
    )
    base_spec = base["spec"]
    base_containers = [
        c
        for c in base_spec["containers"]
        if any(
            e.get("name") == "VECTOR_DB_BACKEND" and e.get("value") == "lancedb"
            for e in c.get("env", [])
        )
    ]
    require(
        len(base_containers) == 1,
        "base-backend",
        "Identify exactly one Lance-backed base application container",
    )
    base_container = base_containers[0]
    require(
        literal_env(base_container, "VECTOR_DB_BACKEND") == "lancedb"
        and literal_env(base_container, "LANCEDB_URI") == uri,
        "base-backend",
        "Base and adaptive backend/URI must match",
    )
    require(
        root_mount(base_spec, base_container, uri) == claim,
        "claim",
        "Adaptive claim must be the selected base pod's actual full-root PVC",
    )
    statuses = [
        s
        for s in base.get("status", {}).get("containerStatuses", [])
        if s.get("name") == base_container["name"]
    ]
    require(
        len(statuses) == 1
        and statuses[0].get("ready")
        and digest(statuses[0].get("imageID")) == expected_digest,
        "image",
        "Adaptive digest must match the base container's running imageID",
    )
    for container in containers + spec.get("initContainers", []):
        for key in ("runAsUser", "runAsGroup"):
            actual = base_container.get("securityContext", {}).get(
                key, base_spec.get("securityContext", {}).get(key)
            )
            candidate = container.get("securityContext", {}).get(
                key, spec.get("securityContext", {}).get(key)
            )
            require(
                actual == candidate,
                "identity",
                "Base and adaptive numeric user/group overrides must match",
            )

    pvc = client.get("pvc", claim)
    require(
        pvc.get("metadata", {}).get("namespace") == namespace
        and pvc["metadata"].get("uid")
        and not pvc["metadata"].get("deletionTimestamp")
        and pvc.get("status", {}).get("phase") == "Bound"
        and pvc.get("spec", {}).get("volumeName"),
        "pvc",
        "Existing PVC must be Bound, identified by UID, and not deleting",
    )
    require(
        pvc["spec"].get("volumeMode", "Filesystem") == "Filesystem"
        and pvc["spec"].get("accessModes") == ["ReadWriteOnce"],
        "pvc",
        "This topology requires a filesystem ReadWriteOnce PVC",
    )
    pv = client.get("pv", pvc["spec"]["volumeName"], cluster=True)
    reference = pv.get("spec", {}).get("claimRef", {})
    require(
        all(
            reference.get(k) == v
            for k, v in {
                "name": claim,
                "namespace": namespace,
                "uid": pvc["metadata"]["uid"],
            }.items()
        )
        and pv.get("status", {}).get("phase") == "Bound",
        "pvc",
        "PV binding must match the exact existing PVC UID",
    )

    node_name = base_spec.get("nodeName")
    require(node_name, "node", "Base pod must already be assigned to a node")
    node = client.get("node", node_name, cluster=True)
    require(
        not node.get("spec", {}).get("unschedulable")
        and any(
            c.get("type") == "Ready" and c.get("status") == "True"
            for c in node.get("status", {}).get("conditions", [])
        ),
        "node",
        "Base node must be Ready and schedulable",
    )
    require(
        all(
            node.get("metadata", {}).get("labels", {}).get(k) == v
            for k, v in spec.get("nodeSelector", {}).items()
        ),
        "node",
        "Adaptive nodeSelector excludes the base node",
    )
    require(
        all(
            tolerates(t, spec.get("tolerations", []))
            for t in node.get("spec", {}).get("taints", [])
            if t.get("effect") in ("NoSchedule", "NoExecute")
        ),
        "node",
        "Adaptive tolerations do not admit the base node's taints",
    )
    pods = client.get(
        "pods",
        "--all-namespaces",
        "--field-selector",
        f"spec.nodeName={node_name}",
        cluster=True,
    )["items"]
    active = [
        p
        for p in pods
        if p.get("status", {}).get("phase") not in ("Succeeded", "Failed")
    ]
    snapshots = [
        p
        for p in active
        if p.get("metadata", {}).get("uid") == base["metadata"].get("uid")
    ]
    require(
        base["metadata"].get("uid")
        and len(snapshots) == 1
        and ready(snapshots[0])
        and snapshots[0]["metadata"].get("namespace") == namespace
        and snapshots[0].get("spec", {}).get("nodeName") == node_name
        and all(
            snapshots[0]["metadata"].get("labels", {}).get(k) == v
            for k, v in selector.items()
        ),
        "base-pod",
        "Base pod changed during the placement snapshot; rerun preflight",
    )
    require(
        not any(
            p.get("metadata", {}).get("namespace") == namespace
            and any(
                o.get("kind") == "StatefulSet"
                and o.get("name") == application["metadata"]["name"]
                for o in p.get("metadata", {}).get("ownerReferences", [])
            )
            for p in active
        ),
        "capacity",
        "Run preflight before installation or with adaptive scaled to zero",
    )
    allocatable = node["status"]["allocatable"]
    require(
        len(active) + 1 <= int(allocatable["pods"]),
        "capacity",
        "Base node has no allocatable pod slot for adaptive",
    )
    capacity = {}
    for resource in ("cpu", "memory"):
        used = sum(requests(p["spec"], resource) for p in active)
        added = requests(spec, resource)
        total = quantity(allocatable[resource], resource)
        require(
            added > 0 and used + added <= total,
            "capacity",
            f"Insufficient allocatable {resource} on the base node",
        )
        capacity[resource] = {
            "allocatable": str(total),
            "existing_requests": str(used),
            "adaptive_requests": str(added),
        }
    return {
        "passed": True,
        "scope": "read-only placement snapshot; data acceptance still required",
        "base_pod": base["metadata"]["name"],
        "node": node_name,
        "claim": claim,
        "claim_uid": pvc["metadata"]["uid"],
        "image_digest": expected_digest,
        "capacity": capacity,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Rendered Helm YAML, not a values file",
    )
    args = parser.parse_args(argv)
    try:
        documents = list(yaml.safe_load_all(args.manifest.read_text()))
        receipt = preflight(args.context, args.namespace, documents)
    except PreflightError as exc:
        receipt = {"passed": False, "check": exc.code, "message": str(exc)}
    except Exception as exc:
        # Pod specs and kubectl stderr may contain credentials: never print them.
        receipt = {
            "passed": False,
            "check": "input-or-api",
            "error_type": type(exc).__name__,
        }
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
