# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Existing indexed Lance storage must reach both adaptive processes in Helm."""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from queue import Queue
from threading import Thread

import pytest
import yaml

from deploy.standalone.tests.deploy_tools import deployment_tool

ROOT = Path(__file__).resolve().parents[3]
CHART = ROOT / "infra/blueprint/bringup/adaptive-search"
IMAGE = "example.test/cvds@sha256:" + "a" * 64


def lance_values(uri="/app/data/lancedb"):
    return {
        "image": IMAGE,
        "existingSecret": "adaptive-settings",
        "vectorDatabase": {"backend": "lancedb"},
        "lancedb": {
            "uri": uri,
            "persistence": {"existingClaim": "base-lance"},
            "baseApiPodLabels": {"app": "visual-search"},
            "expectedCollectionId": "shared_clips",
        },
    }


def render(tmp_path, values):
    path = tmp_path / "values.yaml"
    path.write_text(yaml.safe_dump(values))
    return subprocess.run(
        [
            deployment_tool("helm"),
            "template",
            "search",
            str(CHART),
            "--namespace",
            "base-namespace",
            "-f",
            str(path),
        ],
        text=True,
        capture_output=True,
    )


def rendered_app(result):
    assert result.returncode == 0, result.stderr
    documents = list(yaml.safe_load_all(result.stdout))
    app = next(item for item in documents if item["kind"] == "StatefulSet")
    return documents, app, app["spec"]["template"]["spec"]


@pytest.mark.parametrize("models", [False, True])
def test_lance_uses_base_claim_in_both_containers_on_base_node(tmp_path, models):
    values = lance_values()
    values["models"] = {"enabled": models}
    documents, app, pod = rendered_app(render(tmp_path, values))
    assert app["spec"]["replicas"] == 1
    assert "volumeClaimTemplates" not in app["spec"]
    claims = {
        item["metadata"]["name"]
        for item in documents
        if item["kind"] == "PersistentVolumeClaim"
    }
    assert claims == (
        {"search-adaptive-evidence-cache", "search-adaptive-text-cache"}
        if models
        else set()
    )
    assert pod["affinity"]["podAffinity"] == {
        "requiredDuringSchedulingIgnoredDuringExecution": [
            {
                "labelSelector": {"matchLabels": {"app": "visual-search"}},
                "namespaces": ["base-namespace"],
                "topologyKey": "kubernetes.io/hostname",
            }
        ]
    }
    volumes = {item["name"]: item for item in pod["volumes"]}
    assert volumes["lancedb-data"] == {
        "name": "lancedb-data",
        "persistentVolumeClaim": {"claimName": "base-lance"},
    }
    assert {item["name"] for item in pod["containers"]} == {"api", "worker"}
    for container in pod["containers"]:
        env = {item["name"]: item.get("value") for item in container["env"]}
        assert env["VECTOR_DB_BACKEND"] == "lancedb"
        assert env["LANCEDB_URI"] == "/app/data/lancedb"
        assert env["GUNICORN_WORKERS"] == "1"
        assert container["volumeMounts"] == [
            {"name": "lancedb-data", "mountPath": "/app/data/lancedb"}
        ]
    check = pod["initContainers"][0]
    assert check["image"] == IMAGE
    assert "runAsUser" not in check["securityContext"]
    assert check["securityContext"]["allowPrivilegeEscalation"] is False
    assert "fsGroup" not in pod.get("securityContext", {})
    assert check["command"] == ["python", "/opt/adaptive/check-lance-storage.py"]


@pytest.mark.parametrize(
    "path,value",
    [
        (("vectorDatabase", "backend"), "remote"),
        (("lancedb", "persistence", "existingClaim"), ""),
        (("lancedb", "persistence", "subPath"), "other"),
        (("lancedb", "baseApiPodLabels"), {}),
        (("lancedb", "expectedCollectionId"), ""),
        (("lancedb", "uri"), "/"),
        (("lancedb", "uri"), "/."),
        (("lancedb", "uri"), "/app//data"),
        (("lancedb", "uri"), "/app/data/"),
        (("lancedb", "uri"), "/app/../wrong"),
        (("lancedb", "uri"), "s3://bucket/path"),
        (("lancedb", "uri"), "relative"),
        (("image",), "example.test/cvds:mutable"),
        (("env",), {"VECTOR_DB_BACKEND": "milvus"}),
        (("env",), {"LANCEDB_URI": "/other"}),
        (("defaults",), {"VECTOR_DB_BACKEND": "milvus"}),
        (("defaults",), {"LANCEDB_URI": "/other"}),
        (
            ("lancedb", "baseApiPodLabels"),
            {"app.kubernetes.io/instance": "search-adaptive"},
        ),
    ],
)
def test_lance_rejects_unsafe_or_ambiguous_settings(tmp_path, path, value):
    values = lance_values()
    parent = values
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    assert render(tmp_path, values).returncode != 0


def test_default_milvus_keeps_no_local_storage(tmp_path):
    _, _, pod = rendered_app(
        render(tmp_path, {"image": "example:test", "existingSecret": "private"})
    )
    assert "volumes" not in pod
    assert "initContainers" not in pod
    assert "affinity" not in pod
    for container in pod["containers"]:
        assert "volumeMounts" not in container
        env = {item["name"]: item.get("value") for item in container["env"]}
        assert env["VECTOR_DB_BACKEND"] == "milvus"
        assert "LANCEDB_URI" not in env


@pytest.mark.parametrize("legacy_id", [False, True])
def test_rendered_storage_reaches_live_readers_and_restart(tmp_path, legacy_id):
    """Long-lived native pipeline readers observe base writes without reopening."""
    from src.visual_search.v1.apis.utils.milvus_utils import create_safe_name

    directory = tmp_path / "lance"
    identity = "12345678-1234-1234-1234-123456789abc"
    if not legacy_id:
        identity = create_safe_name(identity)
    values = lance_values(str(directory))
    values["lancedb"]["expectedCollectionId"] = identity
    documents, _, pod = rendered_app(render(tmp_path, values))
    envs = {}
    for container in pod["containers"]:
        envs[container["name"]] = {
            item["name"]: item["value"]
            for item in container["env"]
            if item["name"] in {"VECTOR_DB_BACKEND", "LANCEDB_URI", "ALLOWED_PIPELINES"}
        }
    config = next(
        item for item in documents if "check-lance-storage.py" in item.get("data", {})
    )
    check = tmp_path / "check.py"
    check.write_text(config["data"]["check-lance-storage.py"])
    program = textwrap.dedent(
        """
        import asyncio, json, os, sys
        from datetime import datetime, timezone
        from unittest.mock import patch
        os.environ.update(json.loads(sys.argv[1]))
        os.environ.update(COSMOS_EMBED_URI="http://127.0.0.1:1", CAPTION_VLM_URI="",
            CAPTION_VLM_MODEL_NAME="", CAPTION_PROMPT="", CAPTION_PG_URL="",
            MILVUS_DOCUMENT_STORE_URI="http://127.0.0.1:1", MILVUS_DB="",
            TRACE_HAYSTACK="false", HF_HUB_OFFLINE="1", HAYSTACK_TELEMETRY_ENABLED="false")
        with patch("pymilvus.MilvusClient", side_effect=AssertionError("Unexpected Milvus")):
            from haystack import Document
            from src.visual_search.common.pipelines import load_pipelines
            from src.visual_search.common.db_models import _global_store, create_collection
            from src.visual_search.common.models import Collection
            from src.visual_search.v1.apis.utils.milvus_utils import create_safe_name
            from src.visual_search.v1.apis.adaptive_search import get_collection, get_pipeline, retrieve_candidates
            asyncio.run(load_pipelines())
            store = _global_store()
            vector = [1.0] + [0.0] * 255
            identity = sys.argv[3]
            index = create_safe_name(identity)
            if sys.argv[2] == "base":
                store.create_index(index, index_config={"index_type": "FLAT"})
                collection = Collection(id=identity, name="Existing collection",
                    pipeline="cosmos_video_search_milvus", created_at=datetime.now(timezone.utc))
                if identity == index:
                    create_collection(collection)
                else:
                    store.register_collection(identity, collection.model_dump(mode="json"))
            print("READY", flush=True)
            for command in sys.stdin:
                command = command.strip()
                if command.startswith("write "):
                    document_id = command.split()[1]
                    store.write_documents(index, [Document(id=document_id, embedding=vector,
                        meta={"source_url": "https://example.test/" + document_id + ".mp4", "mime_type": "video/mp4"})])
                    result = document_id
                else:
                    collection = asyncio.run(get_collection(identity))
                    retrieval = asyncio.run(retrieve_candidates(collection, get_pipeline(collection), {"embedding": vector}, 10))
                    result = sorted(item.id for item in retrieval.response.retrievals)
                print("RESULT " + json.dumps(result), flush=True)
        """
    )
    processes = []
    output = {}
    process_env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
        "PYTHONPATH": str(ROOT),
    }

    def start(role):
        log = (tmp_path / (role + ".stderr")).open("w")
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                program,
                json.dumps(envs.get(role, envs["worker"])),
                role,
                identity,
            ],
            cwd=ROOT,
            env=process_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
        )
        processes.append((process, log))
        lines = Queue()
        output[process] = lines

        def collect():
            for line in process.stdout:
                lines.put(line)
            lines.put("")

        Thread(target=collect, daemon=True).start()
        while True:
            line = lines.get(timeout=60)
            assert line, (tmp_path / (role + ".stderr")).read_text()
            if line.strip() == "READY":
                return process

    def command(process, value):
        process.stdin.write(value + "\n")
        process.stdin.flush()
        while True:
            line = output[process].get(timeout=60)
            assert line, "Native reader exited unexpectedly"
            if line.startswith("RESULT "):
                return json.loads(line[7:])

    try:
        base = start("base")
        valid_env = {
            **process_env,
            **envs["api"],
            "ADAPTIVE_LANCE_COLLECTION_ID": identity,
        }
        empty = subprocess.run(
            [sys.executable, str(check)],
            env=valid_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert empty.returncode != 0
        assert "no indexed rows" in empty.stderr
        assert command(base, "write first") == "first"
        api, worker = start("api"), start("worker")
        for reader in (api, worker):
            assert command(reader, "read") == ["first"]
        assert command(base, "write second") == "second"
        for reader in (api, worker):
            assert command(reader, "read") == ["first", "second"]
        worker.stdin.close()
        assert worker.wait(timeout=20) == 0
        restarted = start("worker-restarted")
        assert command(restarted, "read") == ["first", "second"]
        valid = subprocess.run(
            [sys.executable, str(check)],
            env=valid_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert valid.returncode == 0, valid.stderr
        before = sorted(
            str(item.relative_to(directory)) for item in directory.rglob("*")
        )
        invalid = subprocess.run(
            [sys.executable, str(check)],
            env={**valid_env, "ADAPTIVE_LANCE_COLLECTION_ID": "wrong_collection"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert invalid.returncode != 0
        assert (
            sorted(str(item.relative_to(directory)) for item in directory.rglob("*"))
            == before
        )
    finally:
        for process, log in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            log.close()


def test_storage_check_refuses_empty_claim_without_creating_tables(tmp_path):
    directory = tmp_path / "empty"
    directory.mkdir()
    result = subprocess.run(
        [sys.executable, str(CHART / "files/check-lance-storage.py")],
        env={
            **os.environ,
            "LANCEDB_URI": str(directory),
            "ADAPTIVE_LANCE_COLLECTION_ID": "known",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "registry" in result.stderr.lower()
    assert list(directory.iterdir()) == []


@pytest.mark.parametrize("inaccessible", ["directory", "lock"])
@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses Unix permission checks")
def test_storage_check_rejects_application_permission_mismatch(tmp_path, inaccessible):
    directory = tmp_path / "lance"
    (directory / "_collection_registry.lance").mkdir(parents=True)
    lock = directory / ".cvds-write.lock"
    lock.touch()
    target = directory if inaccessible == "directory" else lock
    mode = target.stat().st_mode
    target.chmod(0o500 if inaccessible == "directory" else 0o400)
    try:
        result = subprocess.run(
            [sys.executable, str(CHART / "files/check-lance-storage.py")],
            env={
                **os.environ,
                "LANCEDB_URI": str(directory),
                "ADAPTIVE_LANCE_COLLECTION_ID": "known",
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode != 0
        assert "PermissionError" in result.stderr
    finally:
        target.chmod(mode)
