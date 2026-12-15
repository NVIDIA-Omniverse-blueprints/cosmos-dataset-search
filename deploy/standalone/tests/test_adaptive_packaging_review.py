# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deployment packaging, credential handling and resumable sample indexing."""

import base64
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
import yaml

from deploy.standalone.tests.deploy_tools import deployment_tool
from scripts.evals.adaptive_retrieval import sample_data
from src.visual_search.common import media_access
from src.visual_search.hybrid import scoring
from src.visual_search.hybrid.adaptive_retrieval import RetrievalBranches
from src.visual_search.hybrid.adaptive_search import Protocol
from src.visual_search.refinement import openai_client

ROOT = Path(__file__).resolve().parents[3]
CHART = ROOT / "infra/blueprint/bringup/adaptive-search"
command = runpy.run_path(str(CHART / "files/serve-model.py"))["command"]


@pytest.mark.parametrize("kind", ["valid", "missing", "empty", "unreadable"])
def test_hf_secret_read_finishes_before_server_exec(tmp_path, monkeypatch, kind):
    """Optional HF credentials are loaded before exec; failures never start a server."""
    import runpy

    module = runpy.run_path(
        str(ROOT / "infra/blueprint/bringup/adaptive-search/files/serve-model.py")
    )
    monkeypatch.setattr(runpy, "run_path", Mock(return_value={"check_runtime": Mock()}))
    secret = tmp_path / "private-path-never-log"
    secret.write_text("fake-private-key" if kind != "empty" else "")
    if kind == "missing":
        secret.unlink()
    if kind == "unreadable":
        secret.unlink()
        secret.mkdir()
    for key, value in {
        "HF_TOKEN_FILE": str(secret),
        "MODEL_ROLE": "text",
        "MODEL_REPOSITORY": "Qwen/test",
        "MODEL_REVISION": "a" * 40,
        "SERVED_MODEL_NAME": "text",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    calls = []
    monkeypatch.setattr(os, "execv", lambda *args: calls.append(args))
    if kind in {"valid", "empty"}:
        module["main"]()
        assert calls[0][0] == sys.executable
        assert calls[0][1][:4] == [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
        ]
        assert os.getenv("HF_TOKEN") == (
            "fake-private-key" if kind == "valid" else None
        )
    else:
        with pytest.raises(SystemExit, match="Unable to read") as error:
            module["main"]()
        assert str(secret) not in str(error.value)
        assert not calls


@pytest.mark.parametrize("prefix", ["my-sample", "my-sample/", "my-sample///", "", "/"])
def test_sample_resume_uses_checked_reindex_after_committed_post(
    tmp_path, monkeypatch, prefix
):
    """An acknowledged POST followed by a lost progress write resumes with one ID."""
    import boto3
    import requests

    clip = tmp_path / "clip-00.mp4"
    clip.write_bytes(b"synthetic-video")
    monkeypatch.setattr(
        sample_data, "generate", lambda root: {"clips": [{"filename": clip.name}]}
    )
    s3 = Mock()
    monkeypatch.setattr(boto3, "client", Mock(return_value=s3))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sample",
            "--output",
            str(tmp_path),
            "--api-url",
            "https://cds.example",
            "--bucket",
            "bucket",
            "--prefix",
            prefix,
        ],
    )
    documents, modes = [], []

    def request(method, url, **kwargs):
        """Model EA's remove-before-insert behavior for checked document IDs."""
        body = kwargs["json"]
        if url.endswith("/v1/collections"):
            data = {"collection": {"id": "collection"}}
        elif "/documents?" in url:
            mode = url.split("existence_check_mode=")[1]
            modes.append(mode)
            if mode != "skip":
                documents[:] = [
                    d for d in documents if d not in {x["id"] for x in body}
                ]
            documents.extend(x["id"] for x in body)
            data = {}
        else:
            data = {}
        return SimpleNamespace(status_code=200, content=b"{}", json=lambda: data)

    session = Mock()
    session.request.side_effect = request
    monkeypatch.setattr(requests, "Session", lambda: session)
    original = Path.write_text
    crashed = False

    def write(path, value, *args, **kwargs):
        """Fail once between server acknowledgment and the indexed-state update."""
        nonlocal crashed
        if path.name == "collection.json.tmp" and documents and not crashed:
            crashed = True
            raise OSError("Simulated process interruption")
        return original(path, value, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write)
    with pytest.raises(OSError, match="interruption"):
        sample_data.main()
    sample_data.main()
    assert documents == ["clip-00"]
    assert modes == ["must", "must"]
    creation = next(
        call.kwargs["json"]
        for call in session.request.call_args_list
        if call.args[1].endswith("/v1/collections")
    )
    normalized = prefix.rstrip("/")
    expected_key = (normalized + "/" if normalized else "") + clip.name
    template = creation["tags"]["storage-template"]
    assert template.replace("{{filename}}", clip.name) == f"s3://bucket/{expected_key}"
    assert all(call.args[2] == expected_key for call in s3.upload_file.call_args_list)
    assert (
        json.loads((tmp_path / "collection.json").read_text())["identity"]["prefix"]
        == normalized
    )


ASTRA = "openai/openai/gpt-6-astra"
PLAN = {
    "query_summary": "A vehicle turns left",
    "logic": "A1",
    "atoms": [
        {
            "id": "A1",
            "condition": "Vehicle turns left",
            "evidence_to_check": "Motion",
            "met_when": "Left turn observed",
            "not_met_when": "Straight motion observed",
            "unknown_when": "Motion obscured",
        }
    ],
}

@pytest.fixture
def astra_calls(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_ALLOW_REPORT_PROFILE", "true")
    monkeypatch.setenv("ADAPTIVE_ALLOW_PROTOCOL_OVERRIDE", "true")
    calls = []
    for name, value in {
        "REFINEMENT_RUNNER_MODE": "openai_compatible",
        "ADAPTIVE_T2V_BASE_URL": "http://generator:8000",
        "REFINEMENT_MAX_TOKENS": "4096",
        "REFINEMENT_TEMPERATURE": "0.2",
    }.items():
        monkeypatch.setenv(name, value)
    for role in ("PLANNER", "VLM", "JUDGE"):
        for suffix, value in {
            "MODEL": ASTRA,
            "BASE_URL": f"https://{role.lower()}.example.test/v1",
            "API_KEY": role.lower() + "-secret",
        }.items():
            monkeypatch.setenv(f"REFINEMENT_{role}_{suffix}", value)
    for suffix, value in {
        "MODEL": ASTRA,
        "BASE_URL": "https://independent.example.test/v1",
        "API_KEY": "independent-secret",
    }.items():
        monkeypatch.setenv("ADAPTIVE_JUDGE_" + suffix, value)

    def post(url, **kw):
        body = kw["json"]
        calls.append((url, kw))
        user = body["messages"][-1]["content"]
        if "planner." in url:
            value = PLAN
        elif "vlm." in url:
            if user[-1].get("type") == "video_url":
                clip = user[-1]["video_url"]["url"].rsplit("/", 1)[-1]
            else:
                clip = user[-1]["text"].split(":")[-1]
            value = {
                "observations": [
                    {
                        "atom_id": "A1",
                        "coverage": "full",
                        "time_range": "0-5",
                        "evidence": clip,
                        "counterevidence": "None",
                        "uncertainty": "None",
                    }
                ]
            }
        elif "independent." in url:
            value_input, end = json.JSONDecoder().raw_decode(user)
            assert user[end:] == "\n" + scoring.GUIDANCE
            assert set(value_input) == {"original_query", "visual_observations"}
            assert "RERANKER_ONLY" not in user and "FORBIDDEN_GT" not in user
            clip = value_input["visual_observations"][0]["observation"]["evidence"]
            value = {"score": 4 if clip == "b" else 0, "reason": "Observed"}
        else:
            value = {
                "atom_judgments": [
                    {
                        "atom_id": "A1",
                        "verdict": "met",
                        "confidence": 1,
                        "evidence": "RERANKER_ONLY_REASON",
                    }
                ],
                "overall_note": "RERANKER_ONLY_NOTE",
            }
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(value),
                            "reasoning_content": "observed",
                        },
                    }
                ]
            }
        ).encode()
        return response

    session = Mock(spec=requests.Session)
    session.post.side_effect = post
    monkeypatch.setattr(requests, "Session", lambda: session)
    monkeypatch.setattr(openai_client, "FreshConnectionSession", lambda: session)
    monkeypatch.setattr(
        media_access,
        "resolve_refinement_media_data",
        lambda media, **kw: SimpleNamespace(
            reference="data:video/mp4;base64,"
            + base64.b64encode(media["uri"].rsplit("/", 1)[-1].encode()).decode(),
            duration_seconds=5,
        ),
    )
    monkeypatch.setattr(
        media_access, "resolve_refinement_media_url", lambda media, **kw: media["uri"]
    )
    monkeypatch.setattr(
        scoring,
        "frame_content",
        lambda payload, duration, user, config: (
            [{"type": "text", "text": "frame:" + payload.decode()}],
            [],
        ),
    )
    return calls


def test_ea_environment_keeps_astra_profile_requests_identical(astra_calls, monkeypatch):
    """The shipped defaults produce identical Astra requests for both profiles."""
    import shlex

    for line in (
        (ROOT / "deploy/standalone/.env.adaptive.example").read_text().splitlines()
    ):
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        # Keep the fixture's model IDs, credentials and media fake endpoints.
        if key.endswith(("_MODEL", "_BASE_URL", "_API_KEY", "_REVISION")):
            continue
        monkeypatch.setenv(key, shlex.split(value)[0] if value else "")
    expected = {
        "REFINEMENT_REQUEST_TIMEOUT_SECONDS": "3720",
        "ADAPTIVE_JUDGE_TIMEOUT_SECONDS": "3720",
        "ADAPTIVE_REASONING_EFFORT": "high",
        "ADAPTIVE_ASTRA_MAX_COMPLETION_TOKENS": "32768",
        "REFINEMENT_MAX_TOKENS": "32768",
    }
    assert {key: os.environ[key] for key in expected} == expected
    protocol = Protocol(
        depth=2,
        pool_size=2,
        judge_per_iteration=2,
        judge_final=2,
        max_unique_reranked=4,
        max_unique_judged=4,
    )
    branches = RetrievalBranches("A vehicle turns left", ("a", "b"), ("b", "a"), protocol)
    media = {
        clip: {
            "uri": f"https://media.example.test/{clip}",
            "storage_secrets": "local-env",
            "mime_type": "video/mp4",
        }
        for clip in branches.text
    }
    calls = astra_calls
    records, results = [], []
    for profile in ("production", "report"):
        calls.clear()
        with scoring.AdaptiveScorer.from_env(profile) as scorer:
            results.append(scorer.rank(branches, media))
        records.append(
            sorted(
                json.dumps(
                    {"url": url, "body": kw["json"], "timeout": kw["timeout"]},
                    sort_keys=True,
                )
                for url, kw in calls
            )
        )
        assert len(calls) == 8
        assert all(
            kw["json"]["max_completion_tokens"] == 32768
            and kw["json"]["reasoning_effort"] == "high"
            for _, kw in calls
        )
    assert records[0] == records[1]
    assert results[0] == results[1]


def test_interrupted_clip_generation_never_publishes_partial_media(
    tmp_path, monkeypatch
):
    """A failing ffmpeg leaves neither a reusable clip nor a stale temporary file."""

    def fail(command, **kwargs):
        Path(command[-1]).write_bytes(b"truncated")
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(sample_data.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        sample_data.generate(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_corrupt_cached_clip_is_rejected_before_reuse(tmp_path, monkeypatch):
    """Existing filenames are insufficient proof of a complete fixture."""
    (tmp_path / "clip-00.mp4").write_bytes(b"truncated")
    run = Mock(side_effect=subprocess.CalledProcessError(1, "ffprobe"))
    monkeypatch.setattr(sample_data.subprocess, "run", run)
    with pytest.raises(ValueError, match="invalid"):
        sample_data.generate(tmp_path)
    assert run.call_count == 1
    assert not (tmp_path / "manifest.json").exists()


def test_chart_defaults_allow_secret_overrides_and_reject_managed_env_collisions():
    """Render the chart and verify actual defaults/order, not just source spelling."""
    import yaml

    helm = deployment_tool("helm")
    chart = ROOT / "infra/blueprint/bringup/adaptive-search"
    command = [
        helm,
        "template",
        "test",
        str(chart),
        "--set",
        "image=example:test",
        "--set",
        "existingSecret=private",
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    docs = list(yaml.safe_load_all(result.stdout))
    config = next(d for d in docs if d["kind"] == "ConfigMap")
    stateful = next(d for d in docs if d["kind"] == "StatefulSet")
    for key, value in {
        "REFINEMENT_MAX_TOKENS": "32768",
        "ADAPTIVE_ASTRA_MAX_COMPLETION_TOKENS": "32768",
        "ADAPTIVE_REASONING_EFFORT": "high",
        "REFINEMENT_REQUEST_TIMEOUT_SECONDS": "3720",
        "ADAPTIVE_JUDGE_TIMEOUT_SECONDS": "3720",
    }.items():
        assert config["data"][key] == value
    for container in stateful["spec"]["template"]["spec"]["containers"]:
        assert container["envFrom"] == [
            {"configMapRef": {"name": config["metadata"]["name"]}},
            {"secretRef": {"name": "private"}},
        ]
        assert not set(config["data"]) & {e["name"] for e in container["env"]}
    bad = subprocess.run(
        command
        + [
            "--set",
            "models.enabled=true",
            "--set-string",
            "env.REFINEMENT_VLM_BASE_URL=http://wrong-model/v1",
        ],
        text=True,
        capture_output=True,
    )
    assert bad.returncode != 0
    assert "REFINEMENT_VLM_BASE_URL" in bad.stderr


def test_model_packages_use_oss_runtime_and_writable_cache():
    """Render actual model launches with no NGC credentials or image-owned cache."""
    import yaml

    compose = yaml.safe_load(
        (ROOT / "deploy/standalone/adaptive-models.compose.yml").read_text()
    )
    for name in ("adaptive-text", "adaptive-evidence"):
        model = compose["services"][name]
        assert model["entrypoint"] == ["python3", "/run/config/serve-model.py"]
        assert not any(key.startswith("NIM_") for key in model["environment"])
        cache = next(
            v
            for v in model["volumes"]
            if isinstance(v, dict) and v["target"] == "/cache"
        )
        assert cache["volume"]["nocopy"] is True
    result = subprocess.run(
        [
            deployment_tool("helm"),
            "template",
            "test",
            str(ROOT / "infra/blueprint/bringup/adaptive-search"),
            "--set",
            "image=example:test,existingSecret=private,models.enabled=true",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    docs = list(yaml.safe_load_all(result.stdout))
    models = [d for d in docs if d["kind"] == "Deployment"]
    assert len(models) == 2
    for model in models:
        container = model["spec"]["template"]["spec"]["containers"][0]
        assert container["image"] == (
            "vllm/vllm-openai:v0.34.0@sha256:"
            "20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
        )
        env = {v["name"]: v.get("value") for v in container["env"]}
        assert "HF_TOKEN" not in env and "NGC_API_KEY" not in env
        assert container["command"] == ["python3", "/run/config/serve-model.py"]
        assert env["HF_HOME"].startswith("/cache/")


def test_shared_postgres_replaces_application_state_volume():
    """Both packages use the operator's DB Secret/env and require no SQLite volume."""
    import yaml

    compose = yaml.safe_load(
        (ROOT / "deploy/standalone/adaptive-api.compose.yml").read_text()
    )
    assert set(compose["services"]) == {"adaptive-api", "adaptive-worker"}
    assert "volumes" not in compose
    for service in compose["services"].values():
        assert service["env_file"][-1] == "${ADAPTIVE_ENV_FILE:-.env.adaptive}"
        assert "ADAPTIVE_REQUEST_DB_PATH" not in service.get("environment", {})
        assert "volumes" not in service
    example = (ROOT / "deploy/standalone/.env.adaptive.example").read_text()
    assert "\nREFINEMENT_DB_URL=\n" in example
    assert "ADAPTIVE_T2V_WIDTH=720" in example and "ADAPTIVE_T2V_HEIGHT=480" in example
    rendered = subprocess.run(
        [
            deployment_tool("helm"),
            "template",
            "test",
            str(ROOT / "infra/blueprint/bringup/adaptive-search"),
            "--set",
            "image=example:test",
            "--set",
            "existingSecret=private",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    docs = list(yaml.safe_load_all(rendered.stdout))
    stateful = next(doc for doc in docs if doc["kind"] == "StatefulSet")
    assert "volumeClaimTemplates" not in stateful["spec"]
    pod = stateful["spec"]["template"]["spec"]
    assert "initContainers" not in pod
    for container in pod["containers"]:
        assert container["envFrom"][-1] == {"secretRef": {"name": "private"}}
        assert "ADAPTIVE_REQUEST_DB_PATH" not in {
            value["name"] for value in container["env"]
        }
        assert "volumeMounts" not in container


@pytest.mark.parametrize("enabled", [False, True])
def test_multi_embedding_chart_routes_both_containers(enabled):
    """Both application processes receive the same OSS retrieval contracts."""
    import yaml

    chart = ROOT / "infra/blueprint/bringup/adaptive-search"
    args = [
        deployment_tool("helm"),
        "template",
        "test",
        str(chart),
        "--set",
        "image=example:test,existingSecret=private",
    ]
    if enabled:
        args += ["-f", str(chart / "values-multi-embedding.yaml")]
        unsupported = subprocess.run(args, capture_output=True, text=True)
        assert unsupported.returncode != 0
        assert "Nemotron caption and pyramidal CE1" in unsupported.stderr
        assert "prerequisitesIncluded=true" in unsupported.stderr
        args += ["--set", "multiEmbedding.prerequisitesIncluded=true"]
    rendered = subprocess.run(args, check=True, capture_output=True, text=True)
    docs = list(yaml.safe_load_all(rendered.stdout))
    app = next(d for d in docs if d["kind"] == "StatefulSet")
    for container in app["spec"]["template"]["spec"]["containers"]:
        env = {e["name"]: e.get("value") for e in container["env"]}
        assert (
            "cosmos_pyramidal_video_search_milvus" in env["ALLOWED_PIPELINES"]
        ) == enabled
        if enabled:
            assert env["CAPTION_EMBED_PROVIDER"] == "nemotron3"
            assert env["CAPTION_EMBED_ENDPOINT_PATH"] == "/v2/embed"
            assert env["CAPTION_EMBED_REQUEST_FORMAT"] == "cohere_v2"
            assert env["COSMOS_EMBED_NIM_URI"] == "http://cosmos-embed-oss:8000"
        else:
            assert "CAPTION_EMBED_PROVIDER" not in env
    if enabled:
        for override in (
            "multiEmbedding.captionBaseUrl=",
            "multiEmbedding.videoBaseUrl=https://user:secret@host",
            "env.CAPTION_EMBED_PROVIDER=qwen3",
            "env.COSMOS_EMBED_NIM_URI=http://wrong",
        ):
            bad = subprocess.run(
                args + ["--set-string", override], capture_output=True, text=True
            )
            assert bad.returncode != 0


def test_scoped_defaults_match_team_oss_artifacts():
    """Keep the optional adaptive package aligned with the main OSS deployment."""
    values = yaml.safe_load((CHART / "values.yaml").read_text())["models"]
    reason = yaml.safe_load((CHART.parent / "cosmos-reason/values.yaml").read_text())
    text = yaml.safe_load((CHART.parent / "qwen-refinement/values.yaml").read_text())
    evidence = values["evidence"]
    assert evidence["image"] == reason["image"]
    assert evidence["repository"] == reason["model"]["checkpoint"]
    assert evidence["revision"] == reason["model"]["revision"]
    assert evidence["model"] == reason["model"]["servedName"]
    assert values["text"]["image"] == text["image"]
    assert values["text"]["repository"] == text["args"][1]
    assert (
        values["text"]["revision"] == text["args"][text["args"].index("--revision") + 1]
    )
    assert (
        values["text"]["model"]
        == text["args"][text["args"].index("--served-model-name") + 1]
    )


@pytest.mark.parametrize(
    "role,chart_name", [("evidence", "cosmos-reason"), ("text", "qwen-refinement")]
)
def test_launcher_arguments_match_rendered_team_oss_service(role, chart_name):
    """Retain team options except explicit adaptive capacity, reasoning and media settings."""
    import json
    import subprocess

    from deploy.standalone.tests.deploy_tools import deployment_tool

    values = yaml.safe_load((CHART / "values.yaml").read_text())["models"][role]
    args = command(
        {
            "MODEL_ROLE": role,
            "MODEL_REPOSITORY": values["repository"],
            "MODEL_REVISION": values["revision"],
            "SERVED_MODEL_NAME": values["model"],
            "TENSOR_PARALLEL_SIZE": str(values["tensorParallelSize"]),
            "MAX_MODEL_LEN": str(values["maxModelLen"]),
            "MAX_NUM_SEQS": str(values["maxNumSeqs"]),
        }
    )
    rendered = subprocess.run(
        [deployment_tool("helm"), "template", "test", str(CHART.parent / chart_name)],
        check=True,
        text=True,
        capture_output=True,
    )
    deployment = next(
        d for d in yaml.safe_load_all(rendered.stdout) if d["kind"] == "Deployment"
    )
    server = deployment["spec"]["template"]["spec"]["containers"][0]
    expected = server["command"] + server["args"]
    assert args[:3] == expected[:3]

    def options(argv):
        result = {}
        for arg in argv[3:]:
            if arg.startswith("--"):
                key = arg
                result[key] = True
            else:
                try:
                    result[key] = json.loads(arg)
                except ValueError:
                    result[key] = arg
        return result

    expected_options = options(expected)
    expected_options["--max-model-len"] = 131072
    # Adaptive serving has a larger context and separately tunable sequence limit.
    expected_options["--max-num-seqs"] = int(values["maxNumSeqs"])
    if role == "text":
        expected_options["--reasoning-parser"] = "qwen3"
        expected_options["--reasoning-config"] = {
            "reasoning_start_str": "<think>",
            "reasoning_end_str": "</think>",
        }
    else:
        expected_options["--media-io-kwargs"] = {"video": {"fps": 4, "num_frames": 40}}
        expected_options["--limit-mm-per-prompt"] = {"image": 40, "video": 1}
    assert options(args) == expected_options


def test_qwen38_compose_and_helm_share_the_runtime():
    def env(path):
        return dict(
            line.split("=", 1)
            for line in path.read_text().splitlines()
            if line and not line.startswith("#")
        )

    base = yaml.safe_load((CHART / "values.yaml").read_text())
    override = yaml.safe_load((CHART / "values-qwen38.yaml").read_text())
    helm_model = {**base["models"]["text"], **override["models"]["text"]}
    compose = env(ROOT / "deploy/standalone/.env.adaptive-qwen38.example")
    for suffix, key in (
        ("IMAGE", "image"),
        ("REPOSITORY", "repository"),
        ("REVISION", "revision"),
        ("MODEL", "model"),
    ):
        assert compose["QWEN_" + suffix] == helm_model[key]


@pytest.mark.parametrize(
    "evidence_model", ["nano", "super", "nemotron", "super-gb300", "super-custom"]
)
@pytest.mark.parametrize("qwen38", [False, True], ids=["qwen35", "qwen38"])
def test_model_pairs_render_consistently_in_compose_and_helm(
    tmp_path, monkeypatch, evidence_model, qwen38
):
    """Render every pair; verify GPU isolation and every application role binding."""
    import json
    import os
    import subprocess

    from deploy.standalone.tests.deploy_tools import deployment_tool

    gb300 = evidence_model == "super-gb300"
    custom = evidence_model == "super-custom"
    if gb300 or custom:
        evidence_model = "super"

    def documented_override(filename):
        import re

        guide = (ROOT / "docs/docs/adaptive-search-serving.md").read_text()
        block = guide.split(f"`{filename}`", 1)[1]
        content = re.search(r"```yaml\n(.*?)```", block, re.DOTALL).group(1)
        path = tmp_path / filename
        path.write_text(content)
        return str(path)

    standalone = ROOT / "deploy/standalone"
    # Do not let an operator's exported model settings contaminate the preset test.
    for key in list(os.environ):
        if key.startswith(("COSMOS_", "QWEN_", "HF_TOKEN_", "MODEL_", "ADAPTIVE_")):
            monkeypatch.delenv(key)
    app_env = tmp_path / "app.env"
    app_env.write_text("")
    monkeypatch.setenv("ADAPTIVE_ENV_FILE", str(app_env))
    monkeypatch.setenv("ADAPTIVE_IMAGE", "example/cds:test")
    if custom:
        for key, value in {
            "COSMOS_GPU_0": "4",
            "COSMOS_GPU_1": "5",
            "QWEN_GPU_0": "6",
            "QWEN_GPU_1": "7",
            "COSMOS_MAX_NUM_SEQS": "3",
            "QWEN_MAX_NUM_SEQS": "2",
        }.items():
            monkeypatch.setenv(key, value)
    compose_args = [deployment_tool("docker"), "compose"]
    for name in (
        ["models"]
        + ([evidence_model] if evidence_model != "nano" else [])
        + (["qwen38"] if qwen38 else [])
    ):
        compose_args += [
            "--env-file",
            str(standalone / f".env.adaptive-{name}.example"),
        ]
    for name in (
        ["adaptive-api", "adaptive-models"]
        + ([f"adaptive-models.{evidence_model}"] if evidence_model != "nano" else [])
        + (["adaptive-models.qwen38"] if qwen38 else [])
    ):
        compose_args += ["-f", str(standalone / f"{name}.compose.yml")]
    if gb300:
        compose_args += ["-f", documented_override("super-gb300.compose.yml")]
    compose_args += ["config", "--format", "json"]
    services = json.loads(
        subprocess.run(compose_args, check=True, text=True, capture_output=True).stdout
    )["services"]

    helm_args = [
        deployment_tool("helm"),
        "template",
        "test",
        str(CHART),
        "--set",
        "image=application:test",
        "--set",
        "existingSecret=settings",
        "--set",
        "models.enabled=true",
    ]
    for name in ([evidence_model] if evidence_model != "nano" else []) + (
        ["qwen38"] if qwen38 else []
    ):
        helm_args += ["-f", str(CHART / f"values-{name}.yaml")]
    if gb300:
        helm_args += ["-f", documented_override("super-gb300.values.yaml")]
    if custom:
        helm_args += ["--set", "models.evidence.maxNumSeqs=3,models.text.maxNumSeqs=2"]
    manifests = list(
        yaml.safe_load_all(
            subprocess.run(helm_args, check=True, text=True, capture_output=True).stdout
        )
    )
    model_envs = {}
    allocations = {}
    for role, expected_repository in (
        (
            "evidence",
            {
                "nano": "nvidia/Cosmos3-Nano",
                "super": "nvidia/Cosmos3-Super",
                "nemotron": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
            }[evidence_model],
        ),
        ("text", "Qwen/" + ("Qwen3.8-27B" if qwen38 else "Qwen3.5-35B-A3B")),
    ):
        service = services[f"adaptive-{role}"]
        deployment = next(
            doc
            for doc in manifests
            if doc
            and doc["kind"] == "Deployment"
            and doc["metadata"]["name"].endswith("-" + role)
        )
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        if evidence_model == "nemotron" and role == "evidence":
            assert service["platform"] == "linux/amd64"
            assert (
                deployment["spec"]["template"]["spec"]["nodeSelector"][
                    "kubernetes.io/arch"
                ]
                == "amd64"
            )
        environment = {e["name"]: e["value"] for e in container["env"]}
        assert container["image"] == service["image"]
        for key, expected in {
            "HOME": "/cache/home",
            "FLASHINFER_WORKSPACE_BASE": "/cache/flashinfer",
            "TVM_FFI_CACHE_DIR": "/cache/tvm-ffi",
            "VLLM_NO_USAGE_STATS": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
        }.items():
            assert environment[key] == service["environment"][key] == expected
        assert environment["MODEL_REPOSITORY"] == expected_repository
        for key in (
            "MODEL_REPOSITORY",
            "MODEL_REVISION",
            "SERVED_MODEL_NAME",
            "TENSOR_PARALLEL_SIZE",
            "MAX_MODEL_LEN",
            "MAX_OUTPUT_TOKENS",
            "MAX_NUM_SEQS",
        ):
            assert environment[key] == service["environment"][key]
        # The same pinned launcher command is generated for either packaging path.
        assert command(environment) == command(service["environment"])
        devices = service["deploy"]["resources"]["reservations"]["devices"]
        assert len(devices) == 1
        allocations[role] = set(devices[0]["device_ids"])
        expected_gpus = (
            {"nano": 1, "super": 1 if gb300 else 2, "nemotron": 2}[evidence_model]
            if role == "evidence"
            else (2 if qwen38 else 1)
        )
        assert len(allocations[role]) == expected_gpus
        assert int(environment["TENSOR_PARALLEL_SIZE"]) == expected_gpus
        expected_sequences = (
            (6 if evidence_model == "super" else 1)
            if role == "evidence"
            else (4 if qwen38 else 1)
        )
        if custom:
            expected_sequences = 3 if role == "evidence" else 2
            assert allocations[role] == (
                {"4", "5"} if role == "evidence" else ({"6", "7"} if qwen38 else {"6"})
            )
        assert int(environment["MAX_NUM_SEQS"]) == expected_sequences
        for kind in ("requests", "limits"):
            assert container["resources"][kind]["nvidia.com/gpu"] == expected_gpus
        model_envs[role] = environment
    assert allocations["evidence"].isdisjoint(allocations["text"])

    app = next(doc for doc in manifests if doc and doc["kind"] == "StatefulSet")
    app_containers = app["spec"]["template"]["spec"]["containers"]
    app_envs = [
        services[name]["environment"] for name in ("adaptive-api", "adaptive-worker")
    ]
    app_envs += [
        {e["name"]: e["value"] for e in container["env"] if "value" in e}
        for container in app_containers
    ]
    defaults = next(
        doc["data"]
        for doc in manifests
        if doc
        and doc["kind"] == "ConfigMap"
        and doc["metadata"]["name"].endswith("-defaults")
    )
    from src.visual_search.hybrid.reasoning import AdaptiveReasoningSettings
    from src.visual_search.hybrid.service import default_protocol

    for index, environment in enumerate(app_envs):
        expected_visual_budget = 15360 if evidence_model == "nemotron" else 4096
        # Compose resolves env_file itself; only Helm inherits the ConfigMap.
        effective = {**defaults, **environment} if index >= 2 else environment
        assert (
            int(effective["ADAPTIVE_VISUAL_THINKING_TOKENS"]) == expected_visual_budget
        )
        for key, value in effective.items():
            monkeypatch.setenv(key, str(value))
        policy = AdaptiveReasoningSettings.from_env()
        assert policy == AdaptiveReasoningSettings(
            thinking_backend="vllm",
            native_thinking_budget_enabled=True,
            visual_thinking_tokens=expected_visual_budget,
        )
        assert (
            model_envs["evidence"]["MODEL_REASONING_MODE"]
            == policy.visual_reasoning_mode
        )
        protocol = default_protocol()
        assert (
            protocol.depth,
            protocol.pool_size,
            protocol.judge_per_iteration,
            protocol.judge_final,
        ) == (200, 200, 100, 200)
        for role in ("evidence", "text"):
            assert (
                int(model_envs[role]["MAX_OUTPUT_TOKENS"]) == policy.max_output_tokens
            )
            assert int(model_envs[role]["MAX_MODEL_LEN"]) > policy.max_output_tokens
        for prefix, role in (
            ("REFINEMENT_VLM", "evidence"),
            ("REFINEMENT_PLANNER", "text"),
            ("REFINEMENT_JUDGE", "text"),
            ("ADAPTIVE_JUDGE", "text"),
        ):
            assert (
                environment[prefix + "_MODEL"] == model_envs[role]["SERVED_MODEL_NAME"]
            )
            if prefix != "ADAPTIVE_JUDGE":
                assert (
                    environment[prefix + "_REVISION"]
                    == model_envs[role]["MODEL_REVISION"]
                )


@pytest.mark.parametrize("role", ["text", "evidence"])
def test_helm_rejects_context_smaller_than_inherited_output(role):
    import subprocess

    from deploy.standalone.tests.deploy_tools import deployment_tool

    result = subprocess.run(
        [
            deployment_tool("helm"),
            "template",
            "test",
            str(CHART),
            "--set",
            "image=application:test",
            "--set",
            "existingSecret=settings",
            "--set",
            "models.enabled=true",
            "--set",
            f"models.{role}.maxModelLen=32768",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "must exceed ADAPTIVE_MAX_OUTPUT_TOKENS" in result.stderr
