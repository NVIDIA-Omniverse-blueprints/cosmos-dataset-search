# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render default GPU placement without allocating GPUs or starting services."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from deploy.standalone.tests.deploy_tools import (
    copy_deployment_files,
    deployment_tool,
    render_environment,
)

ROOT = Path(__file__).resolve().parents[3]
STANDALONE = ROOT / "deploy/standalone"
DEFAULTS = {
    "cosmos-embed": ("COSMOS_EMBED_GPU_ID", "0"),
    "cradio-v4-nim": ("CRADIO_GPU_ID", "1"),
    "cosmos-reason": ("COSMOS_REASON_GPU_ID", "2"),
    "caption-embedding-nim": ("CAPTION_EMBED_GPU_ID", "3"),
    "milvus": ("MILVUS_GPU_ID", "0"),
}


def render(
    backend, explicit=False, overrides=None, standalone=STANDALONE, extra_args=()
):
    deployment_tool("docker")
    # Use only public fixture values; do not read the operator's .env or exports.
    env = render_environment()
    env.update(
        NVIDIA_API_KEY="render-test",
        DATA_DIR="/tmp",
        VECTOR_DB_BACKEND=backend,
        COMPOSE_PROFILES="",
    )
    env.update(overrides or {})
    command = [str(standalone / "compose.sh"), "--env-file", "/dev/null"]
    command += list(extra_args)
    if explicit:
        command += ["-f", str(standalone / "gpu-placement.compose.yml")]
    result = subprocess.run(
        command + ["config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(result.stdout)["services"]


@pytest.mark.parametrize("backend", ["milvus", "lancedb"])
@pytest.mark.parametrize("custom", [False, True])
def test_default_placement_replaces_counts_and_preserves_backend(backend, custom):
    overrides = {
        variable: f"GPU-test-{index}"
        for index, (variable, _) in enumerate(DEFAULTS.values())
    }
    services = render(backend, overrides=overrides if custom else {})
    assert ("milvus" in services) == (backend == "milvus")
    assert ("etcd" in services) == (backend == "milvus")
    for service, (variable, default) in DEFAULTS.items():
        if service not in services:
            continue
        devices = services[service]["deploy"]["resources"]["reservations"]["devices"]
        assert len(devices) == 1
        reservation = devices[0]
        assert "count" not in reservation
        assert reservation["device_ids"] == [overrides[variable] if custom else default]
        assert reservation["capabilities"] == ["gpu"]
    if backend == "milvus":
        assert services["milvus"]["environment"]["CUDA_VISIBLE_DEVICES"] == "0"


def test_count_mode_keeps_multi_gpu_reasoner_count_and_tensor_parallelism():
    services = render(
        "milvus",
        explicit=False,
        overrides={"COSMOS_REASON_GPUS": "2", "CVDS_GPU_PLACEMENT": "count"},
    )
    reasoner = services["cosmos-reason"]
    reservation = reasoner["deploy"]["resources"]["reservations"]["devices"][0]
    assert reservation["count"] == 2
    assert "device_ids" not in reservation
    command = reasoner["command"]
    assert command[command.index("--tensor-parallel-size") + 1] == "2"


@pytest.mark.parametrize("backend", ["milvus", "lancedb"])
def test_public_bundle_renders_documented_gpu_override(tmp_path, backend):
    output = tmp_path / "bundle"
    copy_deployment_files(ROOT, output)
    services = render(backend, standalone=output / "deploy/standalone")
    assert "cosmos-embed" in services
    assert ("milvus" in services) == (backend == "milvus")


def reservation(services, name):
    return services[name]["deploy"]["resources"]["reservations"]["devices"][0]


@pytest.mark.parametrize("backend", ["milvus", "lancedb"])
def test_default_reasoner_tp_two_moves_caption_service_to_spare_gpu(backend):
    services = render(backend, overrides={"COSMOS_REASON_GPUS": "2"})
    assert reservation(services, "cosmos-reason")["device_ids"] == ["2", "3"]
    assert reservation(services, "caption-embedding-nim")["device_ids"] == ["4"]
    command = services["cosmos-reason"]["command"]
    assert command[command.index("--tensor-parallel-size") + 1] == "2"


def test_explicit_list_reserves_devices_before_automatic_placement():
    services = render(
        "milvus",
        overrides={"COSMOS_REASON_GPUS": "2", "COSMOS_REASON_GPU_IDS": "0,2"},
    )
    assert reservation(services, "cosmos-reason")["device_ids"] == ["0", "2"]
    assert reservation(services, "cosmos-embed")["device_ids"] == ["1"]
    assert reservation(services, "cradio-v4-nim")["device_ids"] == ["3"]
    assert reservation(services, "caption-embedding-nim")["device_ids"] == ["4"]
    assert reservation(services, "milvus")["device_ids"] == ["1"]


@pytest.mark.parametrize("backend", ["milvus", "lancedb"])
def test_remote_reasoner_keeps_stable_slots_without_reenabling_services(backend):
    services = render(backend, overrides={"CVDS_REMOTE_CR2": "true"})
    assert "cosmos-reason" not in services
    assert reservation(services, "caption-embedding-nim")["device_ids"] == ["3"]
    assert ("milvus" in services) == (backend == "milvus")


def test_zero_count_does_not_steal_a_device():
    services = render("milvus", overrides={"CRADIO_V4_NIM_GPUS": "0"})
    assert not services["cradio-v4-nim"]["deploy"]["resources"]["reservations"].get(
        "devices"
    )
    assert reservation(services, "cosmos-reason")["device_ids"] == ["1"]
    assert reservation(services, "caption-embedding-nim")["device_ids"] == ["2"]


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"COSMOS_REASON_GPUS": "2", "COSMOS_REASON_GPU_IDS": "2"}, "must contain 2"),
        ({"COSMOS_REASON_GPU_IDS": "2,"}, "Empty GPU device"),
        ({"COSMOS_REASON_GPU_IDS": "2,3"}, "must contain 1"),
        ({"COSMOS_REASON_GPU_IDS": "bad id"}, "Invalid GPU device ID"),
        ({"COSMOS_REASON_GPUS": "all"}, "integer from 0 to 64"),
        ({"COSMOS_REASON_GPUS": "65"}, "at most 64"),
        ({"COSMOS_REASON_GPUS": "-1"}, "integer from 0 to 64"),
        ({"COSMOS_REASON_GPU_ID": "0", "CRADIO_GPU_ID": "0"}, "more than one model"),
        ({"COSMOS_REASON_GPU_ID": "GPU-example"}, "Set every configured model"),
        ({"CVDS_GPU_PLACEMENT": "surprise"}, "must be auto or count"),
    ],
)
def test_invalid_placement_fails_before_compose_action(overrides, message):
    with pytest.raises(subprocess.CalledProcessError) as caught:
        render("milvus", overrides=overrides)
    assert caught.value.returncode == 2
    assert message in caught.value.stderr


@pytest.mark.parametrize(
    "source", ["dotenv", "cli", "environment", "project-directory"]
)
def test_gpu_settings_follow_compose_env_precedence(tmp_path, source):
    deployment_tool("docker")
    # Copy the real project and use config only, never run a container.
    standalone = tmp_path / "standalone"
    shutil.copytree(STANDALONE, standalone)
    envfile = standalone / ".env"
    envfile.write_text(
        "NVIDIA_API_KEY=render-test\nDATA_DIR=/tmp\n"
        "VECTOR_DB_BACKEND=lancedb\nCVDS_REMOTE_CR2=true\n"
        "COSMOS_EMBED_GPUS=2\nCOSMOS_EMBED_GPU_IDS=4,5\n"
        "UNRELATED_SECRET=must-not-be-emitted\n"
    )
    env = render_environment()
    args = []
    if source == "cli":
        args = ["--env-file", str(envfile)]
    elif source == "environment":
        env["COMPOSE_ENV_FILES"] = str(envfile)
    elif source == "project-directory":
        args = [f"--project-directory={standalone}"]
    result = subprocess.run(
        [str(standalone / "compose.sh"), *args, "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert "must-not-be-emitted" not in result.stdout + result.stderr
    services = json.loads(result.stdout)["services"]
    assert reservation(services, "cosmos-embed")["device_ids"] == ["4", "5"]
    assert reservation(services, "cradio-v4-nim")["device_ids"] == ["0"]
    assert reservation(services, "caption-embedding-nim")["device_ids"] == ["2"]
    assert "cosmos-reason" not in services
    assert "milvus" not in services
    # Shell exports win even when deliberately empty (Compose :- default).
    env.update(
        COSMOS_EMBED_GPUS="", COSMOS_EMBED_GPU_IDS="", CVDS_GPU_PLACEMENT="count"
    )
    second = subprocess.run(
        [str(standalone / "compose.sh"), *args, "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert (
        reservation(json.loads(second.stdout)["services"], "cosmos-embed")["count"] == 1
    )


def test_existing_manual_overlay_remains_available_in_count_mode():
    services = render(
        "milvus", explicit=True, overrides={"CVDS_GPU_PLACEMENT": "count"}
    )
    assert reservation(services, "cosmos-reason")["device_ids"] == ["2"]


def test_documented_validation_and_start_use_gpu_placement_launcher():
    troubleshooting = (ROOT / "docs/docs/troubleshooting-docker-compose.md").read_text()
    guide = (ROOT / "docs/docs/docker-compose-deployment.md").read_text()
    assert "deploy/standalone/compose.sh run --rm validate-env" in troubleshooting
    assert "deploy/standalone/compose.sh up -d --remove-orphans" in guide


@pytest.mark.parametrize(
    "profile_args", [("--profile", "local-cr2"), ("--profile=local-cr2",)]
)
def test_selecting_remote_reasoners_local_profile_allocates_its_gpu(profile_args):
    services = render(
        "milvus",
        overrides={"CVDS_REMOTE_CR2": "true"},
        extra_args=profile_args,
    )
    assert reservation(services, "cosmos-reason")["device_ids"] == ["2"]
    assert reservation(services, "caption-embedding-nim")["device_ids"] == ["3"]


@pytest.mark.parametrize("mode", ["cli", "environment"])
def test_last_gpu_env_file_wins(tmp_path, mode):
    deployment_tool("docker")
    first, last = tmp_path / "first.env", tmp_path / "last.env"
    first.write_text("COSMOS_REASON_GPUS=1\nCOSMOS_REASON_GPU_IDS=2\n")
    last.write_text("COSMOS_REASON_GPUS=2\nCOSMOS_REASON_GPU_IDS=3,4\n")
    overrides, extra_args = {}, []
    if mode == "cli":
        extra_args = ["--env-file", str(first), f"--env-file={last}"]
    else:
        # This direct invocation intentionally omits the render helper's
        # --env-file /dev/null, which takes precedence over COMPOSE_ENV_FILES.
        env = render_environment()
        env.update(
            NVIDIA_API_KEY="render-test",
            DATA_DIR="/tmp",
            COMPOSE_ENV_FILES=f"{first},{last}",
        )
        result = subprocess.run(
            [str(STANDALONE / "compose.sh"), "config", "--format", "json"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        services = json.loads(result.stdout)["services"]
    if mode == "cli":
        services = render("milvus", overrides=overrides, extra_args=extra_args)
    assert reservation(services, "cosmos-reason")["device_ids"] == ["3", "4"]
    assert reservation(services, "caption-embedding-nim")["device_ids"] == ["2"]


@pytest.mark.parametrize("failure", [False, True])
def test_temporary_overlay_removed_after_compose_exit(tmp_path, failure):
    overrides = {"TMPDIR": str(tmp_path)}
    if failure:
        invalid = tmp_path / "invalid-compose.yml"
        invalid.write_text("services: [not-a-map]\n")
        with pytest.raises(subprocess.CalledProcessError):
            render("milvus", overrides=overrides, extra_args=["-f", str(invalid)])
    else:
        render("milvus", overrides=overrides)
    assert not list(tmp_path.glob("cvds-gpu-placement.*.yml"))


@pytest.mark.parametrize("backend", ["milvus", "lancedb"])
@pytest.mark.parametrize("reasoner_gpus", [1, 2])
def test_remote_up_then_targeted_reasoner_up_preserves_live_caption_placement(
    tmp_path, backend, reasoner_gpus
):
    docker = deployment_tool("docker")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_docker = fake_bin / "docker"
    state = tmp_path / "running.json"
    snapshots = tmp_path / "snapshots.json"
    # Delegate config to actual Compose. Intercept up before Docker can create
    # anything, applying only the selected services to simulated running state.
    script = r"""
import json
import os
import subprocess
import sys
from pathlib import Path

docker = DOCKER_PATH
state_path = Path(STATE_PATH)
snapshot_path = Path(SNAPSHOT_PATH)
args = sys.argv[1:]
if "up" not in args:
    os.execv(docker, [docker, *args])
position = args.index("up")
targets = [value for value in args[position + 1:] if not value.startswith("-")]
render_args = args[:position]
# Compose up activates a specifically targeted service's profile automatically.
if "cosmos-reason" in targets:
    render_args += ["--profile", "local-cr2"]
result = subprocess.run(
    [docker, *render_args, "config", "--format", "json"],
    check=True, text=True, capture_output=True,
)
services = json.loads(result.stdout)["services"]
model_names = {"cosmos-embed", "cradio-v4-nim", "cosmos-reason", "caption-embedding-nim"}
desired = {
    name: config["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"]
    for name, config in services.items() if name in model_names
}
running = json.loads(state_path.read_text()) if state_path.exists() else {}
for name in targets or desired:
    if name in desired:
        running[name] = desired[name]
state_path.write_text(json.dumps(running))
snapshots = json.loads(snapshot_path.read_text()) if snapshot_path.exists() else []
snapshots.append({"targets": targets, "desired": desired, "running": running})
snapshot_path.write_text(json.dumps(snapshots))
"""
    for name, value in (
        ("DOCKER_PATH", docker),
        ("STATE_PATH", str(state)),
        ("SNAPSHOT_PATH", str(snapshots)),
    ):
        script = script.replace(name, repr(value))
    fake_docker.write_text(f"#!{sys.executable}\n" + textwrap.dedent(script))
    fake_docker.chmod(0o755)
    env = render_environment()
    env.update(
        PATH=str(fake_bin) + os.pathsep + env["PATH"],
        NVIDIA_API_KEY="render-test",
        DATA_DIR="/tmp",
        VECTOR_DB_BACKEND=backend,
        COMPOSE_PROFILES="",
        CVDS_REMOTE_CR2="true",
        COSMOS_REASON_GPUS=str(reasoner_gpus),
    )
    launcher = [str(STANDALONE / "compose.sh"), "--env-file", "/dev/null"]
    for command in (["up", "-d"], ["up", "-d", "cosmos-reason"]):
        subprocess.run(
            [*launcher, *command],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
    first, second = json.loads(snapshots.read_text())
    assert "cosmos-reason" not in first["running"]
    assert second["targets"] == ["cosmos-reason"]
    original_caption = first["running"]["caption-embedding-nim"]
    assert second["desired"]["caption-embedding-nim"] == original_caption
    assert second["running"]["caption-embedding-nim"] == original_caption
    occupied = set()
    for devices in second["running"].values():
        assert not occupied.intersection(devices)
        occupied.update(devices)


@pytest.mark.parametrize("backend", ["milvus", "lancedb"])
def test_three_gpu_remote_placement_uses_only_existing_devices(backend):
    services = render(
        backend,
        overrides={"CVDS_REMOTE_CR2": "true", "CAPTION_EMBED_GPU_IDS": "2"},
    )
    assert "cosmos-reason" not in services
    for name, device in (
        ("cosmos-embed", "0"),
        ("cradio-v4-nim", "1"),
        ("caption-embedding-nim", "2"),
    ):
        assert reservation(services, name)["device_ids"] == [device]
    # If a fourth GPU is later available, enabling only the local reasoner
    # keeps all three existing model assignments stable.
    with_reasoner = render(
        backend,
        overrides={"CVDS_REMOTE_CR2": "true", "CAPTION_EMBED_GPU_IDS": "2"},
        extra_args=["--profile", "local-cr2"],
    )
    assert reservation(with_reasoner, "cosmos-reason")["device_ids"] == ["3"]
    for name in ("cosmos-embed", "cradio-v4-nim", "caption-embedding-nim"):
        assert reservation(with_reasoner, name) == reservation(services, name)
