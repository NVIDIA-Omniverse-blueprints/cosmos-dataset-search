# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adaptive deployment ports and sharing of the existing local vector database."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from deploy.standalone.tests.deploy_tools import deployment_tool

ROOT = Path(__file__).resolve().parents[3]
STANDALONE = ROOT / "deploy/standalone"


def render(*, host=False, lance=False, overrides=None):
    env = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
    env["ADAPTIVE_IMAGE"] = "example/cds:test"
    env["ADAPTIVE_ENV_FILE"] = str(STANDALONE / ".env.adaptive.example")
    env.update(overrides or {})
    command = [
        deployment_tool("docker"),
        "compose",
        "--env-file",
        "/dev/null",
        "-f",
        str(STANDALONE / "adaptive-api.compose.yml"),
    ]
    if host:
        command += ["-f", str(STANDALONE / "adaptive-api.host.compose.yml")]
    if lance:
        command += ["-f", str(STANDALONE / "adaptive-api.lancedb.compose.yml")]
    return subprocess.run(
        command + ["config", "--format", "json"],
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("port", [None, "18889"])
def test_adaptive_listener_and_health_check_keep_base_api_port_free(host, port):
    result = render(host=host, overrides={"ADAPTIVE_API_PORT": port} if port else {})
    assert result.returncode == 0, result.stderr
    api = json.loads(result.stdout)["services"]["adaptive-api"]
    selected = port or "8889"
    if host:
        assert not api.get("ports")
        assert api["network_mode"] == "host"
        assert api["entrypoint"][-1] == selected
        assert f"127.0.0.1:{selected}/health" in api["healthcheck"]["test"][-1]
    else:
        assert api["ports"] == [
            {
                "mode": "ingress",
                "host_ip": "127.0.0.1",
                "target": 8888,
                "published": selected,
                "protocol": "tcp",
            }
        ]
        assert api["environment"]["GUNICORN_PORT"] == "8888"
        assert "127.0.0.1:8888/health" in api["healthcheck"]["test"][-1]
    assert selected != "8888"


@pytest.mark.parametrize("host", [False, True])
def test_api_and_worker_mount_the_same_external_lance_volume(host):
    result = render(
        host=host,
        lance=True,
        overrides={"ADAPTIVE_LANCEDB_VOLUME": "base_cds_lancedb_data"},
    )
    assert result.returncode == 0, result.stderr
    model = json.loads(result.stdout)
    assert model["volumes"]["adaptive_lancedb"] == {
        "name": "base_cds_lancedb_data",
        "external": True,
    }
    assert set(model["services"]) == {"adaptive-api", "adaptive-worker"}
    for service in model["services"].values():
        assert service["environment"]["VECTOR_DB_BACKEND"] == "lancedb"
        assert service["environment"]["LANCEDB_URI"] == "/app/data/lancedb"
        assert service["volumes"][0]["source"] == "adaptive_lancedb"
        assert service["volumes"][0]["target"] == "/app/data/lancedb"
        assert not service["volumes"][0].get("read_only", False)


def test_lance_overlay_requires_existing_volume_name():
    result = render(lance=True)
    assert result.returncode != 0
    assert "ADAPTIVE_LANCEDB_VOLUME" in result.stderr


def test_adaptive_processes_reopen_base_collection_without_milvus(tmp_path):
    """Exercise real pipeline loading and adaptive retrieval across process restarts."""
    import sys
    import textwrap

    program = """
        import asyncio
        import json
        import os
        import sys
        from datetime import datetime, timezone
        from unittest.mock import patch

        os.environ.update(
            VECTOR_DB_BACKEND="lancedb", LANCEDB_URI=sys.argv[2],
            ALLOWED_PIPELINES="cosmos_video_search_milvus",
            COSMOS_EMBED_URI="http://127.0.0.1:1", CAPTION_VLM_URI="",
            CAPTION_VLM_MODEL_NAME="", CAPTION_PROMPT="", CAPTION_PG_URL="",
            MILVUS_DOCUMENT_STORE_URI="http://127.0.0.1:1", MILVUS_DB="",
            TRACE_HAYSTACK="false", HF_HUB_OFFLINE="1", HAYSTACK_TELEMETRY_ENABLED="false",
        )
        # A LanceDB startup or retrieval must never construct a Milvus client.
        with patch("pymilvus.MilvusClient", side_effect=AssertionError("Unexpected Milvus")):
            from haystack import Document
            from src.visual_search.common.pipelines import load_pipelines
            from src.visual_search.common.db_models import _global_store, create_collection
            from src.visual_search.common.models import Collection
            from src.visual_search.v1.apis.adaptive_search import (
                get_collection, get_pipeline, retrieve_candidates,
            )

            asyncio.run(load_pipelines())
            vector = [1.0] + [0.0] * 255
            if sys.argv[1] == "base":
                store = _global_store()
                store.create_index("shared_clips", index_config={"index_type": "FLAT"})
                create_collection(Collection(
                    id="shared_clips", name="Existing base collection",
                    pipeline="cosmos_video_search_milvus",
                    created_at=datetime.now(timezone.utc),
                ))
                store.write_documents("shared_clips", [Document(
                    id="clip", embedding=vector,
                    meta={"source_url": "https://example.test/clip.mp4", "mime_type": "video/mp4"},
                )])
            else:
                collection = asyncio.run(get_collection("shared_clips"))
                assert collection.name == "Existing base collection"
                result = asyncio.run(retrieve_candidates(
                    collection, get_pipeline(collection), {"embedding": vector}, 1,
                ))
                assert [item.id for item in result.response.retrievals] == ["clip"]
                assert result.candidates[0]["document_id"] == "clip"
            print(json.dumps({"role": sys.argv[1], "backend": "lancedb", "passed": True}))
        """
    program = textwrap.dedent(program)
    env = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    # API and worker open independently, and a restarted worker sees the same data.
    for role in ("base", "api", "worker", "worker-restarted"):
        result = subprocess.run(
            [sys.executable, "-c", program, role, str(tmp_path / "lance")],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        receipt = json.loads(result.stdout.strip().splitlines()[-1])
        assert receipt == {"role": role, "backend": "lancedb", "passed": True}


@pytest.mark.parametrize(
    "backend,expected", [("milvus", {"nprobe": 128}), ("lancedb", {})]
)
def test_adaptive_search_parameters_follow_selected_backend(
    monkeypatch, backend, expected
):
    import asyncio
    import sys
    from types import SimpleNamespace

    from src.visual_search.v1.apis.adaptive_search import retrieve_candidates

    async def search(collection, pipeline, request, **kwargs):
        return request.search_params

    monkeypatch.setenv("VECTOR_DB_BACKEND", backend)
    monkeypatch.setitem(
        sys.modules,
        "src.visual_search.v1.apis.search",
        SimpleNamespace(_execute_fast_search=search),
    )
    assert (
        asyncio.run(retrieve_candidates(None, None, {"embedding": [1.0]}, 1))
        == expected
    )
