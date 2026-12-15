# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise customer configuration and tools as shipped, outside the source tree."""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from deploy.standalone.tests.deploy_tools import copy_deployment_files, deployment_tool

ROOT = Path(__file__).resolve().parents[3]


def render_chart(*options):
    """Read rendered Kubernetes objects without contacting a cluster."""
    helm = deployment_tool("helm")
    result = subprocess.run(
        [
            helm,
            "template",
            "test",
            str(ROOT / "infra/blueprint/bringup/adaptive-search"),
            "--set",
            "image=example:test",
            "--set",
            "existingSecret=adaptive-settings",
            *options,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return {doc["kind"]: doc for doc in yaml.safe_load_all(result.stdout)}


def test_shared_env_example_is_safe_for_literal_secret_import():
    """Catch the quote regression even without Helm or kubectl installed."""
    values = {}
    example = ROOT / "deploy/standalone/.env.adaptive.example"
    for line in example.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        assert not value.strip().startswith(("'", '"')), key
        values[key.strip()] = value
    assert "ADAPTIVE_GENERATION_PROMPT_PREFIX" not in values


@pytest.mark.parametrize("preset", ["external", "nano", "super", "nemotron", "qwen"])
@pytest.mark.parametrize("override", ["preset", "defaults", "secret", "env"])
def test_visual_budget_preserves_operator_precedence(preset, override):
    key = "ADAPTIVE_VISUAL_THINKING_TOKENS"
    options = []
    if preset != "external":
        options += ["--set", "models.enabled=true"]
    if preset in {"super", "nemotron"}:
        options += [
            "-f",
            str(ROOT / f"infra/blueprint/bringup/adaptive-search/values-{preset}.yaml"),
        ]
    if preset == "qwen":
        options += ["--set-string", "models.evidence.repository=Qwen/Qwen3.5-35B-A3B"]
    if override != "preset":
        options += ["--set-string", f"defaults.{key}=8192"]
    if override == "env":
        options += ["--set-string", f"env.{key}=12000"]
    # Include all layers so explicit env must beat Secret, and Secret defaults.
    secret = {key: "10000"} if override in {"secret", "env"} else {}
    # models.enabled also renders a launcher ConfigMap: identify defaults by
    # the reference actually mounted by the application, not YAML document order.
    helm = deployment_tool("helm")
    manifests = list(
        yaml.safe_load_all(
            subprocess.run(
                [
                    helm,
                    "template",
                    "test",
                    str(ROOT / "infra/blueprint/bringup/adaptive-search"),
                    "--set",
                    "image=example:test,existingSecret=adaptive-settings",
                    *options,
                ],
                check=True,
                text=True,
                capture_output=True,
            ).stdout
        )
    )
    containers = next(doc for doc in manifests if doc["kind"] == "StatefulSet")["spec"][
        "template"
    ]["spec"]["containers"]
    config = next(
        doc
        for doc in manifests
        if doc["kind"] == "ConfigMap" and doc["metadata"]["name"].endswith("-defaults")
    )
    expected = {"defaults": "8192", "secret": "10000", "env": "12000"}.get(
        override, "4096" if preset in {"nano", "super"} else "15360"
    )
    for container in containers:
        assert container["envFrom"] == [
            {"configMapRef": {"name": config["metadata"]["name"]}},
            {"secretRef": {"name": "adaptive-settings"}},
        ]
        explicit = {item["name"]: item.get("value") for item in container["env"]}
        if override != "env":
            assert key not in explicit
        assert {**config["data"], **secret, **explicit}[key] == expected


@pytest.mark.parametrize("name", ["helm", "kubectl"])
@pytest.mark.parametrize("strict", [False, True])
def test_missing_deployment_tools_fail_strict_checks(monkeypatch, name, strict):
    """A missing release prerequisite must not become a passing skipped check."""
    monkeypatch.setenv("REQUIRE_DEPLOY_TOOLS", "1" if strict else "0")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    outcome = pytest.fail.Exception if strict else pytest.skip.Exception
    with pytest.raises(outcome, match=f"{name} executable not found"):
        deployment_tool(name)


def test_documented_secret_import_preserves_effective_generation_prompt(
    tmp_path, monkeypatch
):
    """Run the documented kubectl env-file workflow, then send its generator body."""
    import shlex

    from src.visual_search.hybrid import generation, service

    kubectl = deployment_tool("kubectl")
    config_path = tmp_path / "deploy/standalone/.env.adaptive"
    config_path.parent.mkdir(parents=True)
    shutil.copy(ROOT / "deploy/standalone/.env.adaptive.example", config_path)
    guide = (ROOT / "docs/docs/adaptive-search-deployment.md").read_text()
    documented = re.search(
        r"kubectl -n adaptive-search create secret generic adaptive-settings \\\n"
        r"  --from-env-file=[^\n]+",
        guide,
    )
    assert documented, "Keep this regression tied to the documented import command"
    command = shlex.split(documented.group().replace("\\\n", ""))
    # Client dry-run exercises kubectl's real parser without creating a Secret.
    command[0] = kubectl
    result = subprocess.run(
        command + ["--dry-run=client", "-o", "json"],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
        timeout=30,
    )
    secret = {
        key: base64.b64decode(value).decode()
        for key, value in json.loads(result.stdout)["data"].items()
    }
    key = "ADAPTIVE_GENERATION_PROMPT_PREFIX"
    assert key not in secret
    config = render_chart()["ConfigMap"]["data"]
    assert config[key] == "Front-facing vehicle dashcam video. "
    # Compose's quoted dotenv default preserves the same trailing separator.
    compose_line = next(
        line
        for line in (ROOT / "deploy/standalone/adaptive-defaults.env")
        .read_text()
        .splitlines()
        if line.startswith(key + "=")
    )
    assert shlex.split(compose_line.split("=", 1)[1]) == [config[key]]
    for name, value in {**config, **secret}.items():
        monkeypatch.setenv(name, value)
    protocol = service.AdaptiveSearchRequest(query="A car turns left.").protocol
    assert (protocol.judge_per_iteration, protocol.judge_final) == (100, 200)
    response = Mock(status_code=200, headers={"Content-Type": "video/mp4"})
    response.iter_content.return_value = [b"synthetic-video"]
    post = Mock(
        return_value=Mock(
            __enter__=Mock(return_value=response), __exit__=Mock(return_value=False)
        )
    )
    monkeypatch.setattr(generation.requests, "post", post)
    monkeypatch.setattr(service, "validate_generated_video", lambda _: None)
    _, receipt = generation.LocalVideoGenerator().generate("A car turns left.")
    expected = "Front-facing vehicle dashcam video. A car turns left."
    assert post.call_args.kwargs["data"]["prompt"] == expected
    assert receipt["prompt"] == expected


def test_chart_defaults_changes_roll_pod_template():
    """A defaults-only upgrade changes the pod template; identical input is stable."""
    original = render_chart()
    changed = render_chart(
        "--set-string", "defaults.REFINEMENT_REQUEST_TIMEOUT_SECONDS=480"
    )
    repeated = render_chart()

    def checksum(docs):
        return docs["StatefulSet"]["spec"]["template"]["metadata"]["annotations"][
            "checksum/defaults"
        ]

    assert changed["ConfigMap"]["data"]["REFINEMENT_REQUEST_TIMEOUT_SECONDS"] == "480"
    assert checksum(original) == checksum(repeated)
    assert checksum(original) != checksum(changed)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    """Exercise tracked deployment files in an isolated directory."""
    output = tmp_path_factory.mktemp("adaptive-bundle") / "unpacked"
    copy_deployment_files(ROOT, output)
    return output


def test_shipped_adaptive_cli_entry_points(bundle):
    """Exercise each shipped CLI in its documented environment."""
    scripts = bundle / "scripts/evals/adaptive_retrieval"
    shipped = sorted(p.stem for p in scripts.glob("*.py") if p.name != "__init__.py")
    standalone_clis = ["acceptance", "native_video_acceptance", "sample_data"]
    assert shipped == sorted([*standalone_clis, "astra_smoke"])
    assert not (bundle / "src/visual_search/hybrid").exists()
    # Remove environment-based access to the original checkout and installed packages.
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    # The Astra smoke CLI uses the application environment, as its guide specifies.
    astra = subprocess.run(
        [sys.executable, "-m", "scripts.evals.adaptive_retrieval.astra_smoke", "--help"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "usage:" in astra.stdout
    for name in standalone_clis:
        for invocation in (
            [str(scripts / (name + ".py"))],
            ["-m", "scripts.evals.adaptive_retrieval." + name],
        ):
            result = subprocess.run(
                [sys.executable, "-S", *invocation, "--help"],
                cwd=bundle,
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
            )
            assert result.returncode == 0, result.stderr
            assert "usage:" in result.stdout


def test_lance_cluster_preflight_is_shipped_without_application_source(bundle):
    """The operator preflight runs from the customer package with PyYAML only."""
    script = bundle / "deploy/standalone/scripts/check-adaptive-lance-k8s.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=bundle,
        env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert "--manifest" in result.stdout


def test_adaptive_document_links_resolve_in_bundle(bundle):
    """Customer links cannot depend on files excluded from their distribution."""
    documents = list((bundle / "docs/docs").glob("adaptive-search*.md"))
    for document in documents:
        for target in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            if "://" in target or target.startswith("#"):
                continue
            path = target.split("#", 1)[0]
            assert (document.parent / path).is_file(), (document.name, target)


@pytest.mark.parametrize("scope", ["defaults", "env"])
@pytest.mark.parametrize(
    "iteration,final",
    [("201", "200"), ("200", "300"), ("200", "100"), ("0", "200"), ("bad", "200")],
)
def test_chart_rejects_invalid_judge_depths(scope, iteration, final):
    """Reject invalid judge settings at render time before Kubernetes sees them."""
    with pytest.raises(subprocess.CalledProcessError) as error:
        render_chart(
            "--set-string",
            f"{scope}.ADAPTIVE_JUDGE_PER_ITERATION={iteration}",
            "--set-string",
            f"{scope}.ADAPTIVE_JUDGE_FINAL={final}",
        )
    assert "ADAPTIVE_JUDGE" in error.value.stderr


@pytest.mark.parametrize("scope", ["defaults", "env"])
@pytest.mark.parametrize(
    "iteration,final", [("1", "1"), ("100", "200"), ("200", "200")]
)
def test_chart_accepts_valid_judge_depths(scope, iteration, final):
    """Retain valid smaller protocols and the shipped 100/200 defaults."""
    docs = render_chart(
        "--set-string",
        f"{scope}.ADAPTIVE_JUDGE_PER_ITERATION={iteration}",
        "--set-string",
        f"{scope}.ADAPTIVE_JUDGE_FINAL={final}",
    )
    values = docs["ConfigMap"]["data"]
    if scope == "env":
        values = {
            item["name"]: item.get("value")
            for item in docs["StatefulSet"]["spec"]["template"]["spec"]["containers"][
                0
            ]["env"]
        }
    assert values["ADAPTIVE_JUDGE_PER_ITERATION"] == iteration
    assert values["ADAPTIVE_JUDGE_FINAL"] == final


def test_chart_checks_judge_order_with_partial_env_override():
    """An explicit final-depth override must still cover the default iteration depth."""
    with pytest.raises(subprocess.CalledProcessError) as error:
        render_chart("--set-string", "env.ADAPTIVE_JUDGE_FINAL=50")
    assert "ADAPTIVE_JUDGE_PER_ITERATION" in error.value.stderr


def test_packaged_deployment_file_dependencies_are_complete(bundle):
    """Check source declarations against the actual copied customer package."""
    standalone = ROOT / "deploy/standalone"
    for compose in standalone.glob("adaptive*.compose.yml"):
        data = yaml.load(compose.read_text(), Loader=yaml.BaseLoader)
        for service in data.get("services", {}).values():
            for mount in service.get("volumes", []):
                source = (
                    mount.get("source", "")
                    if isinstance(mount, dict)
                    else mount.split(":", 1)[0]
                )
                if not source.startswith(".") or "$" in source:
                    continue  # Named volumes and operator-provided runtime paths.
                path = (standalone / source).resolve()
                if path.is_file():
                    shipped = bundle / path.relative_to(ROOT)
                    assert shipped.is_file(), (compose.name, source)
                    assert shipped.read_bytes() == path.read_bytes()
    for source in list(standalone.glob(".env.adaptive*.example")) + list(
        standalone.glob("adaptive*.compose.yml")
    ):
        assert (bundle / source.relative_to(ROOT)).read_bytes() == source.read_bytes()
    chart = ROOT / "infra/blueprint/bringup/adaptive-search"
    for source in chart.glob("values*.yaml"):
        assert (bundle / source.relative_to(ROOT)).read_bytes() == source.read_bytes()
    for template in (chart / "templates").iterdir():
        for name in re.findall(r'\.Files\.Get\s+"([^"]+)"', template.read_text()):
            shipped = bundle / chart.relative_to(ROOT) / name
            assert shipped.is_file(), (template.name, name)
            assert shipped.read_text().strip(), (template.name, name)
    assert (
        bundle / "deploy/standalone/examples/adaptive-search-multi-embedding.json"
    ).is_file()


def packaged_model_chart_args(chart):
    args = [
        deployment_tool("helm"),
        "template",
        "packaged",
        str(chart),
        "--set",
        "image=app:test",
        "--set",
        "existingSecret=settings",
        "--set",
        "models.enabled=true",
    ]
    return args


def test_packaged_chart_contains_executable_reasoning_probe(bundle):
    chart = bundle / "infra/blueprint/bringup/adaptive-search"
    result = subprocess.run(
        packaged_model_chart_args(chart), check=True, text=True, capture_output=True
    )
    configs = [
        d for d in yaml.safe_load_all(result.stdout) if d and d["kind"] == "ConfigMap"
    ]
    probe = next(
        c["data"]["check-reasoning.py"]
        for c in configs
        if "check-reasoning.py" in c["data"]
    )
    namespace = {}
    exec(compile(probe, "packaged-check-reasoning.py", "exec"), namespace)
    assert callable(namespace["check_runtime"])


@pytest.mark.parametrize(
    "name",
    sorted(
        {
            name
            for template in (
                ROOT / "infra/blueprint/bringup/adaptive-search/templates"
            ).iterdir()
            for name in re.findall(r'\.Files\.Get\s+"([^"]+)"', template.read_text())
        }
    ),
)
@pytest.mark.parametrize("damage", ["missing", "empty"])
def test_packaged_chart_rejects_missing_reasoning_probe(bundle, tmp_path, damage, name):
    chart = tmp_path / "chart"
    shutil.copytree(bundle / "infra/blueprint/bringup/adaptive-search", chart)
    probe = chart / name
    if damage == "missing":
        probe.unlink()
    else:
        probe.write_text(" \n")
    command = packaged_model_chart_args(chart)
    if name == "files/check-lance-storage.py":
        command += [
            "--set-string",
            "image=example.test/cvds@sha256:" + "a" * 64,
            "--set",
            "vectorDatabase.backend=lancedb",
            "--set",
            "lancedb.persistence.existingClaim=base-lance",
            "--set",
            "lancedb.baseApiPodLabels.app=visual-search",
            "--set",
            "lancedb.expectedCollectionId=known",
        ]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode != 0
    assert "Missing or empty " + name in result.stderr


@pytest.mark.parametrize("scope", [None, "defaults", "env"])
def test_qwen_temperature_renders_independently_of_native_visual(scope):
    options = (
        []
        if scope is None
        else ["--set-string", f"{scope}.ADAPTIVE_QWEN_TEMPERATURE=0.8"]
    )
    docs = render_chart(*options)
    defaults = docs["ConfigMap"]["data"]
    assert defaults["ADAPTIVE_QWEN_TEMPERATURE"] == (
        "0.8" if scope == "defaults" else "1.0"
    )
    for container in docs["StatefulSet"]["spec"]["template"]["spec"]["containers"]:
        explicit = {
            item["name"]: item["value"] for item in container["env"] if "value" in item
        }
        effective = {**defaults, **explicit}
        assert effective["ADAPTIVE_QWEN_TEMPERATURE"] == (
            "1.0" if scope is None else "0.8"
        )
        assert effective["ADAPTIVE_TEMPERATURE"] == "0.6"
