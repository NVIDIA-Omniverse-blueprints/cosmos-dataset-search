# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run real cluster shell orchestration with every cloud command replaced."""

import json
import os
import re
import shutil
import string
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "infra/blueprint/bringup/make_cluster.sh"
TEMPLATE = REPO / "infra/blueprint/bringup/cvs.yaml"
FAKE_TOOL = r"""
import json
import os
import shutil
import string
import sys
from pathlib import Path

name = Path(sys.argv[0]).name
args = sys.argv[1:]
with Path('commands.jsonl').open('a') as log:
    log.write(json.dumps([name, *args]) + '\n')
if name == 'envsubst':
    print(string.Template(sys.stdin.read()).substitute(os.environ), end='')
elif name == 'helm':
    if args[args.index('--show-only') + 1] == 'templates/deployment.yaml':
        print('- name: VECTOR_DB_BACKEND\n  value: milvus')
    elif os.environ.get('REFINEMENT_ENABLED') != 'false':
        print('kind: Deployment')
elif name == 'eksctl':
    if args[:2] == ['get', 'cluster']:
        if not Path('created-cluster').exists():
            sys.exit(1)
        print('test-cluster ACTIVE')
    elif args[:2] == ['create', 'cluster']:
        shutil.copyfile(args[args.index('-f') + 1], 'submitted.yaml')
        Path('created-cluster').touch()
    else:
        raise AssertionError('Unexpected eksctl arguments')
elif name == 'aws':
    if args[:2] == ['cloudformation', 'describe-stacks']:
        sys.exit(1)
    assert args[:2] == ['eks', 'update-kubeconfig'], args
else:
    raise AssertionError('Unexpected executable')
"""


@pytest.fixture
def shell_run(tmp_path):
    tools = tmp_path / "fake-bin"
    tools.mkdir()
    # The EKS bring-up environment uses GNU sed for in-place pool edits.
    sed = shutil.which("gsed") or shutil.which("sed")
    assert sed, "GNU sed is required for the EKS provisioning tests"
    (tools / "sed").symlink_to(sed)
    for name in ("envsubst", "helm", "eksctl", "aws"):
        executable = tools / name
        executable.write_text(f"#!{sys.executable}\n" + FAKE_TOOL)
        executable.chmod(0o755)
    (tmp_path / "cvs.yaml").write_text(TEMPLATE.read_text())
    (tmp_path / "vector_database.sh").write_text(
        (SCRIPT.parent / "vector_database.sh").read_text()
    )
    env = {
        "PATH": str(tools) + os.pathsep + os.defpath,
        "VISUAL_SEARCH_IMAGE_REPOSITORY": "example/cds",
        "VISUAL_SEARCH_IMAGE_TAG": "test",
        "AWS_REGION": "us-east-1",
        "CLUSTER_NAME": "cvds-it-test",
        "S3_BUCKET_NAME": "cvds-it-test-bucket",
    }

    def run(**overrides):
        effective = dict(env, **overrides)
        result = subprocess.run(
            ["bash", str(SCRIPT), "-y"],
            cwd=tmp_path,
            env=effective,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        return result, effective

    return run, tmp_path


def rendered_template(env):
    return string.Template(TEMPLATE.read_text()).substitute(env)


def submitted(path):
    return (path / "submitted.yaml").read_text()


def node_groups(text):
    return re.findall(r"^  - name: (.+)$", text, flags=re.MULTILINE)


def test_unset_zones_preserve_the_exact_existing_render(shell_run):
    run, path = shell_run
    result, env = run(AWS_REGION="us-east-2")
    assert result.returncode == 0, result.stderr
    assert submitted(path) == rendered_template(env)
    assert "availabilityZones:" not in submitted(path)
    assert len(node_groups(submitted(path))) == 9


@pytest.mark.parametrize(
    "zones",
    [
        "us-east-1b,us-east-1d",
        "us-east-1b,us-east-1d,us-east-1f",
        "us-east-1b, us-east-1d",
    ],
)
def test_valid_zones_add_only_top_level_placement(shell_run, zones):
    run, path = shell_run
    result, env = run(EKS_AVAILABILITY_ZONES=zones)
    assert result.returncode == 0, result.stderr
    expected = rendered_template(env)
    expected += (
        "\navailabilityZones: "
        + json.dumps([zone.strip() for zone in zones.split(",")])
        + "\n"
    )
    assert submitted(path) == expected
    assert node_groups(submitted(path)) == node_groups(rendered_template(env))
    calls = [
        json.loads(line) for line in (path / "commands.jsonl").read_text().splitlines()
    ]
    assert [
        "eksctl",
        "create",
        "cluster",
        "-f",
        "cvs-rendered.yaml",
        "--timeout",
        "25m",
    ] in calls
    assert calls[-1] == [
        "aws",
        "eks",
        "update-kubeconfig",
        "--name",
        "cvds-it-test",
        "--region",
        "us-east-1",
    ]


def test_zone_override_with_refinement_disabled_retains_every_other_pool(shell_run):
    run, path = shell_run
    result, env = run(
        EKS_AVAILABILITY_ZONES="us-east-1b,us-east-1d", REFINEMENT_ENABLED="false"
    )
    assert result.returncode == 0, result.stderr
    default = rendered_template(env)
    expected = re.sub(
        r"^  # refinement-pool: begin.*?^  # refinement-pool: end[^\n]*\n",
        "",
        default,
        flags=re.MULTILINE | re.DOTALL,
    )
    expected += '\navailabilityZones: ["us-east-1b", "us-east-1d"]\n'
    assert submitted(path) == expected
    groups = node_groups(submitted(path))
    assert len(groups) == 8
    assert "qwen-refinement-pool" not in groups
    assert groups == [
        name for name in node_groups(default) if name != "qwen-refinement-pool"
    ]


@pytest.mark.parametrize(
    "zones",
    [
        "",
        "us-east-1b",
        "us-east-1b,us-east-1b",
        "us-east-1b,us-east-2d",
        "us-west-2b,us-west-2d",
        "us-east-1b,us-east-1d,us-east-1b",
        "us-east-1b,us-east-1D",
        "us-east-1b,us-east-1dd",
        "us-east-1b,us-east-1",
        "us-east-1b,us-east-1-wl1-bos-wlz-1",
        "us-east-1b,",
        ",us-east-1d",
        "us-east-1b,,us-east-1d",
        "us-east-1b\nus-east-1d",
        "us-east-1b,us-east-1d;touch should-not-exist",
    ],
)
def test_invalid_zones_fail_before_rendering_or_any_tool(shell_run, zones):
    run, path = shell_run
    result, _ = run(EKS_AVAILABILITY_ZONES=zones)
    assert result.returncode != 0
    assert "EKS_AVAILABILITY_ZONES" in result.stderr
    assert not (path / "commands.jsonl").exists()
    assert not (path / "cvs-rendered.yaml").exists()
    assert not (path / "submitted.yaml").exists()
    assert not (path / "should-not-exist").exists()
