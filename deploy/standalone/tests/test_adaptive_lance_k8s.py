# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read-only Kubernetes preflight against fixture API responses, without a cluster."""

import copy
import importlib.util
import json
import subprocess
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from deploy.standalone.tests.deploy_tools import deployment_tool

spec = importlib.util.spec_from_file_location(
    "lance_k8s_probe", Path(__file__).parents[1] / "scripts/check-adaptive-lance-k8s.py"
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
DIGEST = "sha256:" + "a" * 64
IMAGE = "registry.example/app@" + DIGEST
URI = "/app/data/lancedb"


@pytest.fixture
def cluster(monkeypatch):
    run_command = subprocess.run
    container = {
        "name": "api",
        "image": IMAGE,
        "env": [
            {"name": "VECTOR_DB_BACKEND", "value": "lancedb"},
            {"name": "LANCEDB_URI", "value": URI},
        ],
        "volumeMounts": [{"name": "data", "mountPath": URI}],
        "resources": {"requests": {"cpu": "500m", "memory": "2Gi"}},
    }
    pod_spec = {
        "containers": [
            container,
            {
                **copy.deepcopy(container),
                "name": "worker",
                "resources": {"requests": {"cpu": "1", "memory": "2Gi"}},
            },
        ],
        "volumes": [
            {
                "name": "data",
                "persistentVolumeClaim": {"claimName": "visual-search-lancedb"},
            }
        ],
        "nodeSelector": {"role": "cpu"},
        "affinity": {
            "podAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": [
                    {
                        "topologyKey": "kubernetes.io/hostname",
                        "namespaces": ["ea"],
                        "labelSelector": {"matchLabels": {"app": "visual-search"}},
                    }
                ]
            }
        },
    }
    manifest = {
        "kind": "StatefulSet",
        "metadata": {"name": "ea-adaptive", "namespace": "ea"},
        "spec": {
            "replicas": 1,
            "template": {
                "metadata": {"labels": {"app.kubernetes.io/instance": "ea-adaptive"}},
                "spec": pod_spec,
            },
        },
    }
    base_container = copy.deepcopy(container)
    base_container["name"] = "visual-search"
    base_container["image"] = "registry.example/app:release-tag"
    base_container["resources"] = {"requests": {"cpu": "4", "memory": "8Gi"}}
    base = {
        "metadata": {
            "name": "base-pod",
            "namespace": "ea",
            "uid": "base-uid",
            "labels": {"app": "visual-search"},
        },
        "spec": {
            "nodeName": "cpu-1",
            "containers": [base_container],
            "volumes": copy.deepcopy(pod_spec["volumes"]),
        },
        "status": {
            "phase": "Running",
            "conditions": [{"type": "Ready", "status": "True"}],
            "containerStatuses": [
                {
                    "name": "visual-search",
                    "ready": True,
                    "imageID": "containerd://" + DIGEST,
                }
            ],
        },
    }
    responses = {
        "selected": {"items": [base]},
        "pods": {"items": [base]},
        "pvc": {
            "metadata": {
                "name": "visual-search-lancedb",
                "namespace": "ea",
                "uid": "pvc-uid",
            },
            "spec": {
                "volumeName": "pv-1",
                "accessModes": ["ReadWriteOnce"],
                "volumeMode": "Filesystem",
            },
            "status": {"phase": "Bound"},
        },
        "pv": {
            "spec": {
                "claimRef": {
                    "name": "visual-search-lancedb",
                    "namespace": "ea",
                    "uid": "pvc-uid",
                }
            },
            "status": {"phase": "Bound"},
        },
        "node": {
            "metadata": {"labels": {"role": "cpu"}},
            "spec": {},
            "status": {
                "conditions": [{"type": "Ready", "status": "True"}],
                "allocatable": {"cpu": "7900m", "memory": "31Gi", "pods": "30"},
            },
        },
    }
    calls = []

    def kubectl(command, **kwargs):
        calls.append(command)
        assert command[:4] == [
            "kubectl",
            "--context",
            "test-context",
            "--request-timeout=20s",
        ]
        assert (
            kwargs["capture_output"] and kwargs["timeout"] == 30 and not kwargs["check"]
        )
        assert "get" in command and command[-2:] == ["-o", "json"]
        assert not any(
            word in command
            for word in ("exec", "apply", "patch", "delete", "secrets", "secret")
        )
        resource = command[command.index("get") + 1]
        if resource == "pods":
            key = "pods" if "--all-namespaces" in command else "selected"
            if key == "selected":
                assert command[command.index("--namespace") + 1] == "ea"
                assert command[command.index("--selector") + 1] == "app=visual-search"
            else:
                assert "spec.nodeName=cpu-1" in command
        else:
            key = resource
        return SimpleNamespace(
            returncode=0, stdout=json.dumps(responses[key]), stderr="private credential"
        )

    monkeypatch.setattr(probe.subprocess, "run", kubectl)
    return SimpleNamespace(
        manifest=manifest,
        pod=pod_spec,
        base=base,
        responses=responses,
        calls=calls,
        run_command=run_command,
        run=lambda: probe.preflight("test-context", "ea", [manifest]),
    )


def test_preflight_verifies_binding_running_digest_and_capacity_without_writes(cluster):
    result = cluster.run()
    assert result["passed"] and result["claim_uid"] == "pvc-uid"
    assert result["image_digest"] == DIGEST
    assert result["capacity"]["cpu"] == {
        "allocatable": "7.9",
        "existing_requests": "4",
        "adaptive_requests": "1.5",
    }
    assert len(cluster.calls) == 5
    assert "private credential" not in json.dumps(result)


@pytest.mark.parametrize(
    "failure", ["missing", "two", "unready", "terminating", "namespace", "moved"]
)
def test_requires_one_ready_stable_base_pod(cluster, failure):
    if failure == "missing":
        cluster.responses["selected"]["items"] = []
    elif failure == "two":
        cluster.responses["selected"]["items"].append(copy.deepcopy(cluster.base))
    elif failure == "unready":
        cluster.base["status"]["conditions"][0]["status"] = "False"
    elif failure == "terminating":
        cluster.base["metadata"]["deletionTimestamp"] = "2026-11-19T00:00:00Z"
    elif failure == "namespace":
        cluster.base["metadata"]["namespace"] = "different"
    else:
        cluster.responses["pods"]["items"] = []
    with pytest.raises(probe.PreflightError):
        cluster.run()


@pytest.mark.parametrize(
    "change", ["unready", "terminating", "label", "namespace", "node"]
)
def test_revalidates_base_pod_in_later_snapshot(cluster, change):
    later = copy.deepcopy(cluster.base)
    cluster.responses["pods"]["items"] = [later]
    if change == "unready":
        later["status"]["conditions"][0]["status"] = "False"
    elif change == "terminating":
        later["metadata"]["deletionTimestamp"] = "2026-11-19T20:00:00Z"
    elif change == "label":
        later["metadata"]["labels"]["app"] = "other"
    elif change == "namespace":
        later["metadata"]["namespace"] = "other"
    else:
        later["spec"]["nodeName"] = "other"
    with pytest.raises(probe.PreflightError, match="placement snapshot"):
        cluster.run()


@pytest.mark.parametrize(
    "failure",
    [
        "wrong-claim",
        "wrong-uri",
        "subpath",
        "readonly",
        "ephemeral",
        "nested",
        "backend",
        "secret-env",
    ],
)
def test_rejects_different_storage_even_if_the_base_is_ready(cluster, failure):
    container = cluster.base["spec"]["containers"][0]
    if failure == "wrong-claim":
        cluster.base["spec"]["volumes"][0]["persistentVolumeClaim"][
            "claimName"
        ] = "empty-other-claim"
    elif failure == "wrong-uri":
        container["env"][1]["value"] = "/different"
    elif failure == "subpath":
        container["volumeMounts"][0]["subPath"] = "old-data"
    elif failure == "readonly":
        container["volumeMounts"][0]["readOnly"] = True
    elif failure == "ephemeral":
        cluster.base["spec"]["volumes"][0] = {"name": "data", "emptyDir": {}}
    elif failure == "nested":
        container["volumeMounts"].append(
            {"name": "hidden", "mountPath": URI + "/_collection_registry.lance"}
        )
    elif failure == "backend":
        container["env"][0]["value"] = "milvus"
    else:
        container["env"][1] = {
            "name": "LANCEDB_URI",
            "valueFrom": {"secretKeyRef": {"name": "private", "key": "uri"}},
        }
    with pytest.raises(probe.PreflightError):
        cluster.run()
    assert not any("secret" in call for call in cluster.calls)


@pytest.mark.parametrize(
    "failure", ["unbound", "deleting", "rwop", "block", "uid", "unbound-pv"]
)
def test_rejects_unusable_or_rebound_pvc(cluster, failure):
    pvc = cluster.responses["pvc"]
    if failure == "unbound":
        pvc["status"]["phase"] = "Pending"
    elif failure == "deleting":
        pvc["metadata"]["deletionTimestamp"] = "now"
    elif failure == "rwop":
        pvc["spec"]["accessModes"] = ["ReadWriteOncePod"]
    elif failure == "block":
        pvc["spec"]["volumeMode"] = "Block"
    elif failure == "uid":
        cluster.responses["pv"]["spec"]["claimRef"]["uid"] = "replaced-claim"
    else:
        cluster.responses["pv"]["status"]["phase"] = "Released"
    with pytest.raises(probe.PreflightError, match="PVC|topology|PV binding"):
        cluster.run()


@pytest.mark.parametrize(
    "failure", ["mutable", "different-image", "different-running", "different-uid"]
)
def test_requires_same_running_image_and_numeric_identity(cluster, failure):
    if failure == "mutable":
        cluster.pod["containers"][0]["image"] = "app:mutable"
    elif failure == "different-image":
        cluster.pod["containers"][1]["image"] = IMAGE[:-1] + "b"
    elif failure == "different-running":
        cluster.base["status"]["containerStatuses"][0]["imageID"] = (
            "containerd://sha256:" + "b" * 64
        )
    else:
        cluster.pod["containers"][0]["securityContext"] = {"runAsUser": 1000}
    with pytest.raises(probe.PreflightError):
        cluster.run()


@pytest.mark.parametrize(
    "failure",
    [
        "self",
        "other-namespace",
        "zone",
        "empty",
        "replicas",
        "uri",
        "different-worker-claim",
    ],
)
def test_rejects_candidate_configuration_before_cluster_access(cluster, failure):
    term = cluster.pod["affinity"]["podAffinity"][
        "requiredDuringSchedulingIgnoredDuringExecution"
    ][0]
    if failure == "self":
        term["labelSelector"]["matchLabels"] = {
            "app.kubernetes.io/instance": "ea-adaptive"
        }
    elif failure == "other-namespace":
        term["namespaces"] = ["other"]
    elif failure == "zone":
        term["topologyKey"] = "topology.kubernetes.io/zone"
    elif failure == "empty":
        term["labelSelector"]["matchLabels"] = {}
    elif failure == "replicas":
        cluster.manifest["spec"]["replicas"] = 2
    elif failure == "uri":
        cluster.pod["containers"][0]["env"][1]["value"] = "/./"
    else:
        cluster.pod["volumes"].append(
            {"name": "other", "persistentVolumeClaim": {"claimName": "empty-claim"}}
        )
        cluster.pod["containers"][1]["volumeMounts"][0]["name"] = "other"
    with pytest.raises(probe.PreflightError):
        cluster.run()
    assert cluster.calls == []


@pytest.mark.parametrize(
    "failure",
    ["cordoned", "unready", "selector", "taint", "cpu", "memory", "pod-slots"],
)
def test_rejects_insufficient_capacity_on_the_required_node(cluster, failure):
    node = cluster.responses["node"]
    if failure == "cordoned":
        node["spec"]["unschedulable"] = True
    elif failure == "unready":
        node["status"]["conditions"][0]["status"] = "False"
    elif failure == "selector":
        node["metadata"]["labels"]["role"] = "gpu"
    elif failure == "taint":
        node["spec"]["taints"] = [
            {"key": "dedicated", "value": "other", "effect": "NoSchedule"}
        ]
    else:
        key = {"cpu": "cpu", "memory": "memory", "pod-slots": "pods"}[failure]
        node["status"]["allocatable"][key] = {
            "cpu": "5",
            "memory": "10Gi",
            "pod-slots": "1",
        }[failure]
    with pytest.raises(probe.PreflightError):
        cluster.run()


def test_capacity_includes_other_namespaces_init_peaks_and_overhead(cluster):
    cluster.responses["pods"]["items"].append(
        {
            "metadata": {"namespace": "other", "name": "busy"},
            "status": {"phase": "Pending"},
            "spec": {
                "containers": [
                    {"resources": {"requests": {"cpu": "100m", "memory": "128Mi"}}}
                ],
                "initContainers": [
                    {"resources": {"requests": {"cpu": "2300m", "memory": "128Mi"}}}
                ],
                "overhead": {"cpu": "200m", "memory": "64Mi"},
            },
        }
    )
    # 4 + max(0.1, 2.3) + .2 + 1.5 = 8 CPU, beyond 7.9 allocatable.
    with pytest.raises(probe.PreflightError, match="Insufficient allocatable cpu"):
        cluster.run()


def test_matching_toleration_and_terminal_pods_do_not_block(cluster):
    cluster.responses["node"]["spec"]["taints"] = [
        {"key": "dedicated", "value": "cpu", "effect": "NoSchedule"}
    ]
    cluster.pod["tolerations"] = [
        {
            "key": "dedicated",
            "operator": "Equal",
            "value": "cpu",
            "effect": "NoSchedule",
        }
    ]
    old = copy.deepcopy(cluster.base)
    old["status"]["phase"] = "Succeeded"
    cluster.responses["pods"]["items"].append(old)
    assert cluster.run()["passed"]


@pytest.mark.parametrize(
    "value,resource,expected",
    [
        ("1.5", "cpu", "1.5"),
        ("250m", "cpu", ".25"),
        ("100u", "cpu", ".001"),
        (".5Gi", "memory", "536870912"),
        ("1e3", "memory", "1000"),
    ],
)
def test_resource_quantity_units(value, resource, expected):
    assert probe.quantity(value, resource) == Decimal(expected)


def test_restartable_init_resources_are_counted_with_regular_containers():
    spec = {
        "containers": [{"resources": {"requests": {"cpu": "2"}}}],
        "initContainers": [
            {"restartPolicy": "Always", "resources": {"requests": {"cpu": "1"}}},
            {"resources": {"requests": {"cpu": "4"}}},
        ],
        "overhead": {"cpu": "100m"},
    }
    assert probe.requests(spec, "cpu") == Decimal("5.1")


@pytest.mark.parametrize("failure", ["stderr", "timeout", "bad-json"])
def test_cli_sanitizes_failed_reads(cluster, tmp_path, monkeypatch, capsys, failure):
    manifest = tmp_path / "rendered.yaml"
    manifest.write_text(yaml.safe_dump(cluster.manifest))

    def fail(*args, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(
                "private credential", 30, output="private credential"
            )
        return SimpleNamespace(
            returncode=1 if failure == "stderr" else 0,
            stdout="private credential",
            stderr="private credential",
        )

    monkeypatch.setattr(probe.subprocess, "run", fail)
    assert (
        probe.main(
            [
                "--context",
                "test-context",
                "--namespace",
                "ea",
                "--manifest",
                str(manifest),
            ]
        )
        == 1
    )
    output = capsys.readouterr().out
    assert "private credential" not in output
    assert json.loads(output)["check"] == "kubectl"


def test_cli_emits_sanitized_success_receipt(cluster, tmp_path, capsys):
    path = tmp_path / "rendered.yaml"
    path.write_text(yaml.safe_dump(cluster.manifest))
    assert (
        probe.main(
            ["--context", "test-context", "--namespace", "ea", "--manifest", str(path)]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["passed"]


def test_current_helm_output_is_the_preflight_input(cluster):
    root = Path(__file__).resolve().parents[3]
    result = cluster.run_command(
        [
            deployment_tool("helm"),
            "template",
            "ea",
            str(root / "infra/blueprint/bringup/adaptive-search"),
            "--namespace",
            "ea",
            "--set-string",
            "image=" + IMAGE,
            "--set-string",
            "existingSecret=fixture",
            "--set",
            "vectorDatabase.backend=lancedb",
            "--set-string",
            "lancedb.uri=" + URI,
            "--set-string",
            "lancedb.persistence.existingClaim=visual-search-lancedb",
            "--set-string",
            "lancedb.baseApiPodLabels.app=visual-search",
            "--set-string",
            "lancedb.expectedCollectionId=known-collection",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    receipt = probe.preflight(
        "test-context", "ea", list(yaml.safe_load_all(result.stdout))
    )
    assert (
        receipt["passed"] and receipt["capacity"]["cpu"]["adaptive_requests"] == "1.5"
    )
