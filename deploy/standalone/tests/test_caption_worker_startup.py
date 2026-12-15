# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the customer deployment entry points and check the caption serving contract."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from deploy.standalone.tests.deploy_tools import deployment_tool, render_environment

ROOT = Path(__file__).resolve().parents[3]
STANDALONE = ROOT / "deploy/standalone"
QWEN_MODEL = "Qwen/Qwen3-Embedding-8B"
QWEN_ALIAS = "qwen3-embedding"
NEMOTRON_MODEL = "nvidia/Nemotron-3-Embed-8B-BF16"


def assert_vllm_server(image, entrypoint, args, environment, model, alias):
    assert re.fullmatch(
        r"(?:docker\.io/)?vllm/vllm-openai(?::[^@]+)?@sha256:[0-9a-f]{64}", image
    )
    assert entrypoint == ["vllm", "serve"]
    assert args[0] == model
    assert re.fullmatch(r"[0-9a-f]{40}", args[args.index("--revision") + 1])
    assert args[args.index("--served-model-name") + 1] == alias
    assert args[args.index("--runner") + 1] == "pooling"
    assert environment["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


@pytest.mark.parametrize(
    ("provider", "env_file", "model", "alias", "endpoint", "request_format"),
    [
        (None, "/dev/null", NEMOTRON_MODEL, NEMOTRON_MODEL, "/v2/embed", "cohere_v2"),
        ("qwen3", "/dev/null", QWEN_MODEL, QWEN_ALIAS, "/v1/embeddings", "openai"),
        (
            "qwen3",
            STANDALONE / ".env.example",
            QWEN_MODEL,
            QWEN_ALIAS,
            "/v1/embeddings",
            "openai",
        ),
    ],
    ids=["default-nemotron", "qwen-provider-only", "qwen-with-example-env"],
)
def test_compose_caption_provider(
    provider, env_file, model, alias, endpoint, request_format
):
    deployment_tool("docker")
    env = render_environment()
    env["DATA_DIR"] = "/tmp"
    if provider:
        env["CAPTION_EMBED_PROVIDER"] = provider
    result = subprocess.run(
        [
            str(STANDALONE / "compose.sh"),
            "--env-file",
            str(env_file),
            "config",
            "--no-env-resolution",
            "--format",
            "json",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    services = json.loads(result.stdout)["services"]
    caption = services["caption-embedding-nim"]
    assert_vllm_server(
        caption["image"],
        caption["entrypoint"],
        caption["command"],
        caption["environment"],
        model,
        alias,
    )
    assert re.search(r"/health(?=['\"\s]|$)", " ".join(caption["healthcheck"]["test"]))
    for name in ("visual-search", "validate-env"):
        client = services[name]["environment"]
        assert client["CAPTION_EMBED_PROVIDER"] == (provider or "nemotron3")
        assert client["CAPTION_EMBED_NIM_URL"] == "http://caption-embedding-nim:8000"
        assert client["CAPTION_EMBED_MODEL"] == alias
        assert client["CAPTION_EMBED_DIM"] == "4096"
        assert client["CAPTION_EMBED_ENDPOINT_PATH"] == endpoint
        assert client["CAPTION_EMBED_REQUEST_FORMAT"] == request_format
        assert client["CAPTION_EMBED_HEALTH_PATH"] == "/health"


def test_qwen_env_validation_needs_no_caption_image_or_ngc_credentials(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    validator = scripts / "validate_env.sh"
    shutil.copy(STANDALONE / "scripts/validate_env.sh", validator)
    # Use the distributed .env template, with only unrelated CE1 and data
    # prerequisites supplied. The validator checks the HF source locally.
    (tmp_path / ".env").write_text(
        (STANDALONE / ".env.example").read_text() + '\nDATA_DIR="$PWD"\n'
    )
    env = render_environment()
    env.update(
        CAPTION_EMBED_PROVIDER="qwen3",
        CAPTION_EMBED_IMAGE="",
        CAPTION_EMBED_NIM_IMAGE="",
        COSMOS_EMBED_MODEL_PATH="",
        COSMOS_EMBED_ALLOW_HF_DOWNLOAD="true",
        COSMOS_EMBED_MODEL_INTEGRITY_CHECKER=str(
            ROOT / "src/cosmos_embed_oss/model_integrity.py"
        ),
        HF_TOKEN="ce1-validation-placeholder",
    )
    subprocess.run([str(validator)], cwd=tmp_path, env=env, check=True)


def test_helm_qwen_serves_without_private_image_or_credentials():
    result = subprocess.run(
        [
            deployment_tool("helm"),
            "template",
            "caption-startup-test",
            str(ROOT / "infra/blueprint/bringup/caption-embedding-nim"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    documents = {doc["kind"]: doc for doc in yaml.safe_load_all(result.stdout) if doc}
    pod = documents["Deployment"]["spec"]["template"]["spec"]
    assert not pod.get("imagePullSecrets")
    container = next(
        c for c in pod["containers"] if c["name"] == "caption-embedding-nim"
    )
    for item in container["env"]:
        secret = item.get("valueFrom", {}).get("secretKeyRef")
        assert not secret or secret.get("optional"), item["name"]
    environment = {item["name"]: item.get("value") for item in container["env"]}
    # Kubernetes substitutes $(VAR_NAME) references in the container's args.
    args = [
        re.sub(r"\$\((\w+)\)", lambda m: environment[m[1]], arg)
        for arg in container["args"]
    ]
    assert_vllm_server(
        container["image"],
        container["command"],
        args,
        environment,
        QWEN_MODEL,
        QWEN_ALIAS,
    )
    port = int(args[args.index("--port") + 1])
    service = documents["Service"]["spec"]
    assert any(p["port"] == 8000 and p["targetPort"] == port for p in service["ports"])
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"]["path"] == "/health"
        assert container[probe]["httpGet"]["port"] == port
