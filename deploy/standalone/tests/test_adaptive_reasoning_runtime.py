# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail closed for unsupported budget runtimes and mismatched packaged backends."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from deploy.standalone.tests.deploy_tools import deployment_tool

ROOT = Path(__file__).resolve().parents[3]
CHART = ROOT / "infra/blueprint/bringup/adaptive-search"
command = runpy.run_path(str(CHART / "files/serve-model.py"))["command"]


@pytest.mark.parametrize("size", ["Nano", "Super"])
def test_native_cosmos_has_budget_boundaries_without_changing_precision(size):
    args = command(
        {
            "MODEL_ROLE": "evidence",
            "MODEL_REPOSITORY": f"nvidia/Cosmos3-{size}",
            "MODEL_REVISION": "a" * 40,
            "SERVED_MODEL_NAME": f"nvidia/cosmos3-{size.lower()}-reasoner",
        }
    )
    assert json.loads(args[args.index("--reasoning-config") + 1]) == {
        "reasoning_start_str": "<think>",
        "reasoning_end_str": "</think>",
    }
    assert "--reasoning-parser" not in args
    assert args[args.index("--dtype") + 1] == "bfloat16"
    assert args[args.index("--tensor-parallel-size") + 1] == "1"


def test_shared_cosmos_presets_keep_reasoning_boundaries():
    for filename in ("cosmos-reason/values.yaml", "cosmos-reason-super.yaml"):
        config = yaml.safe_load(
            (ROOT / "infra/blueprint/bringup" / filename).read_text()
        )
        args = config["extraArgs"]
        assert json.loads(args[args.index("--reasoning-config") + 1]) == {
            "reasoning_start_str": "<think>",
            "reasoning_end_str": "</think>",
        }
        assert config["resources"]["limits"]["nvidia.com/gpu"] == "1"


@pytest.mark.parametrize("unsupported", [None, "request", "sampling", "boundaries"])
def test_runtime_budget_capability_check(monkeypatch, unsupported):
    def sampling(**kwargs):
        return SimpleNamespace(
            thinking_token_budget=(
                None if unsupported == "sampling" else kwargs["thinking_token_budget"]
            )
        )

    def boundaries(**kwargs):
        return SimpleNamespace(
            reasoning_end_str=(
                None if unsupported == "boundaries" else kwargs["reasoning_end_str"]
            )
        )

    monkeypatch.setitem(
        sys.modules, "vllm.config", SimpleNamespace(ReasoningConfig=boundaries)
    )
    monkeypatch.setitem(
        sys.modules, "vllm.sampling_params", SimpleNamespace(SamplingParams=sampling)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.entrypoints.openai.chat_completion.protocol",
        SimpleNamespace(
            ChatCompletionRequest=SimpleNamespace(
                model_fields=(
                    {}
                    if unsupported == "request"
                    else {"thinking_token_budget": object()}
                )
            )
        ),
    )
    check = runpy.run_path(str(CHART / "files/check-reasoning.py"))["check_runtime"]
    if unsupported:
        with pytest.raises(
            RuntimeError, match="requires vLLM with thinking_token_budget"
        ):
            check()
    else:
        check()


def test_oss_backend_cannot_be_overridden_to_sglang():
    args = [
        deployment_tool("helm"),
        "template",
        "test",
        str(CHART),
        "--set",
        "image=app:test",
        "--set",
        "existingSecret=settings",
        "--set",
        "models.enabled=true",
        "--set",
        "env.ADAPTIVE_THINKING_BACKEND=sglang",
    ]
    result = subprocess.run(args, text=True, capture_output=True)
    assert result.returncode != 0
    assert "ADAPTIVE_THINKING_BACKEND" in result.stderr


@pytest.mark.parametrize("mode", ["off", "auto"])
def test_model_operational_overrides_match_app_reasoning(tmp_path, monkeypatch, mode):
    """Render overrides in both deployment paths, then execute the packaged command builder."""
    import os

    for key in list(os.environ):
        if key.startswith(("ADAPTIVE_", "COSMOS_", "QWEN_", "MODEL_")):
            monkeypatch.delenv(key)
    standalone = ROOT / "deploy/standalone"
    app_env = tmp_path / "app.env"
    app_env.write_text("")
    monkeypatch.setenv("ADAPTIVE_ENV_FILE", str(app_env))
    monkeypatch.setenv("ADAPTIVE_IMAGE", "example/cds:test")
    overrides = tmp_path / "models.env"
    overrides.write_text(
        "\n".join(
            [
                "COSMOS_MAX_NUM_SEQS=2",
                "QWEN_MAX_NUM_SEQS=3",
                "MODEL_START_PERIOD=90m",
                "ADAPTIVE_VISUAL_THINKING_TOKENS=15360",
                *[
                    f"ADAPTIVE_{role}_REASONING_MODE={mode}"
                    for role in ("PLANNER", "RERANKER", "JUDGE")
                ],
            ]
        )
    )
    compose = subprocess.run(
        [
            deployment_tool("docker"),
            "compose",
            "--env-file",
            str(standalone / ".env.adaptive-models.example"),
            "--env-file",
            str(overrides),
            "-f",
            str(standalone / "adaptive-api.compose.yml"),
            "-f",
            str(standalone / "adaptive-models.compose.yml"),
            "config",
            "--format",
            "json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    services = json.loads(compose.stdout)["services"]
    args = [
        deployment_tool("helm"),
        "template",
        "test",
        str(CHART),
        "--set",
        "image=app:test",
        "--set",
        "existingSecret=settings",
        "--set",
        "models.enabled=true",
        "--set",
        "models.startupFailureThreshold=540",
        "--set",
        "models.evidence.maxNumSeqs=2",
        "--set",
        "models.text.maxNumSeqs=3",
        "--set-string",
        "env.ADAPTIVE_VISUAL_THINKING_TOKENS=15360",
    ]
    for role in ("PLANNER", "RERANKER", "JUDGE"):
        args += ["--set-string", f"env.ADAPTIVE_{role}_REASONING_MODE={mode}"]
    docs = list(
        yaml.safe_load_all(
            subprocess.run(args, check=True, capture_output=True, text=True).stdout
        )
    )
    launch = runpy.run_path(str(CHART / "files/serve-model.py"))["command"]
    app = next(d for d in docs if d and d["kind"] == "StatefulSet")
    for name in ("adaptive-api", "adaptive-worker"):
        assert (
            services[name]["environment"]["ADAPTIVE_VISUAL_THINKING_TOKENS"] == "15360"
        )
    for container in app["spec"]["template"]["spec"]["containers"]:
        assert {e["name"]: e["value"] for e in container["env"] if "value" in e}[
            "ADAPTIVE_VISUAL_THINKING_TOKENS"
        ] == "15360"
    for role, sequences in (("evidence", "2"), ("text", "3")):
        service = services[f"adaptive-{role}"]
        deployment = next(
            d
            for d in docs
            if d
            and d["kind"] == "Deployment"
            and d["metadata"]["name"].endswith("-" + role)
        )
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        environment = {e["name"]: e["value"] for e in container["env"]}
        assert (
            environment["MAX_NUM_SEQS"]
            == service["environment"]["MAX_NUM_SEQS"]
            == sequences
        )
        assert service["healthcheck"]["start_period"] == "1h30m0s"
        assert container["startupProbe"]["failureThreshold"] == 540
        assert launch(environment) == launch(service["environment"])
        if role == "text":
            assert ("--reasoning-parser" in launch(environment)) == (mode != "off")
            for setting in ("PLANNER", "RERANKER", "JUDGE"):
                key = f"ADAPTIVE_{setting}_REASONING_MODE"
                assert environment[key] == mode
                for name in ("adaptive-api", "adaptive-worker"):
                    assert services[name]["environment"][key] == mode
                for app_container in app["spec"]["template"]["spec"]["containers"]:
                    assert {
                        e["name"]: e["value"]
                        for e in app_container["env"]
                        if "value" in e
                    }[key] == mode


def nemotron_env():
    return {
        "MODEL_ROLE": "evidence",
        "MODEL_REPOSITORY": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
        "SERVED_MODEL_NAME": "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
        "MODEL_REVISION": "e5e9932441de940c9a62185c870ea5bcd4cd24e2",
        "TENSOR_PARALLEL_SIZE": "2",
    }


@pytest.mark.parametrize("preset", ["nano", "super", "nemotron", "qwen35", "qwen38"])
def test_evidence_presets_bound_media_inputs(preset):
    """Native video and extracted-frame requests share bounded server defaults."""
    models = yaml.safe_load((CHART / "values.yaml").read_text())["models"]
    role = "text" if preset.startswith("qwen") else "evidence"
    model = models[role]
    if preset in {"super", "nemotron", "qwen38"}:
        model = {
            **model,
            **yaml.safe_load((CHART / f"values-{preset}.yaml").read_text())["models"][
                role
            ],
        }
    args = command(
        {
            "MODEL_ROLE": "evidence",
            "MODEL_REPOSITORY": model["repository"],
            "MODEL_REVISION": model["revision"],
            "SERVED_MODEL_NAME": model["model"],
        }
    )
    limits = json.loads(args[args.index("--limit-mm-per-prompt") + 1])
    assert limits["image"] == 40
    assert limits["video"] == 1
    assert json.loads(args[args.index("--media-io-kwargs") + 1]) == {
        "video": {"fps": 4, "num_frames": 40}
    }


def test_nemotron_launch_preserves_experimental_media_and_reasoning_contract():
    import json

    env = nemotron_env()
    args = command(env)

    def option(name):
        return args[args.index(name) + 1]

    assert option("--reasoning-parser") == "nemotron_v3"
    assert option("--code-revision") == env["MODEL_REVISION"]
    assert option("--revision") == env["MODEL_REVISION"]
    assert "--trust-remote-code" in args
    assert option("--dtype") == "bfloat16"
    assert option("--video-pruning-rate") == "0"
    assert option("--gpu-memory-utilization") == "0.85"
    assert json.loads(option("--media-io-kwargs")) == {
        "video": {"fps": 4, "num_frames": 40}
    }
    assert json.loads(option("--limit-mm-per-prompt")) == {
        "video": 1,
        "image": 40,
        "audio": 0,
    }
    for flag in (
        "--reasoning-config",
        "--trust-request-mm-kwargs",
        "--mm-encoder-tp-mode",
        "--allowed-local-media-path",
        "--kv-cache-dtype",
    ):
        assert flag not in args


@pytest.mark.parametrize("mode", ["auto", "native", "off"])
def test_nemotron_exec_uses_own_interpreter_without_qwen_budget_probe(
    monkeypatch, mode
):
    import os
    import sys
    from unittest.mock import Mock

    launcher = runpy.run_path(str(CHART / "files/serve-model.py"))
    for key, value in {**nemotron_env(), "MODEL_REASONING_MODE": mode}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    probe = Mock(
        side_effect=AssertionError("Nemotron must not require the Qwen budget API")
    )
    monkeypatch.setattr(runpy, "run_path", probe)
    execute = Mock()
    monkeypatch.setattr(os, "execv", execute)
    launcher["main"]()
    probe.assert_not_called()
    executable, args = execute.call_args.args
    assert executable == sys.executable
    assert args[:4] == [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"]
    assert ("--reasoning-parser" in args) == (mode != "off")


@pytest.mark.parametrize(
    "key,value",
    [
        ("MODEL_ROLE", "text"),
        ("MODEL_REASONING_MODE", "qwen"),
        ("SERVED_MODEL_NAME", "private-alias"),
    ],
)
def test_nemotron_rejects_mismatched_role_or_reasoning(key, value):
    with pytest.raises(ValueError, match="Nemotron Omni"):
        command({**nemotron_env(), key: value})


@pytest.mark.parametrize("role", ["evidence", "text"])
def test_source_model_launch_contract(role):
    values = yaml.safe_load((CHART / "values.yaml").read_text())["models"][role]
    env = {
        "MODEL_ROLE": role,
        "MODEL_REPOSITORY": values["repository"],
        "MODEL_REVISION": values["revision"],
        "SERVED_MODEL_NAME": values["model"],
        "TENSOR_PARALLEL_SIZE": str(values["tensorParallelSize"]),
    }
    args = command(env)
    assert args[:3] == ["vllm", "serve", values["repository"]]
    assert args[args.index("--revision") + 1] == values["revision"]
    assert args[args.index("--served-model-name") + 1] == values["model"]
    assert "--trust-remote-code" not in args
    assert "--allowed-local-media-path" not in args
    # Use the pinned checkpoint's native architecture, which is in vLLM's registry.
    assert "--hf-overrides" not in args
    assert "--disable-log-requests" not in args
    if role == "text":
        assert args[args.index("--reasoning-parser") + 1] == "qwen3"
    else:
        assert "--reasoning-parser" not in args


@pytest.mark.parametrize(
    "key,value",
    [
        ("MODEL_REVISION", "main"),
        ("MODEL_REPOSITORY", ""),
        ("SERVED_MODEL_NAME", ""),
        ("TENSOR_PARALLEL_SIZE", "0"),
        ("MAX_NUM_SEQS", "-1"),
        ("MAX_MODEL_LEN", "65536"),
        ("MAX_OUTPUT_TOKENS", "131072"),
        ("MODEL_ROLE", "unknown"),
    ],
)
def test_invalid_launch_configuration_fails_before_start(key, value):
    env = {
        "MODEL_ROLE": "text",
        "MODEL_REPOSITORY": "Qwen/test",
        "SERVED_MODEL_NAME": "text",
        "MODEL_REVISION": "a" * 40,
    }
    env[key] = value
    with pytest.raises(ValueError):
        command(env)


def test_cli_help_check_rejects_removed_or_prefix_only_flags():
    from deploy.standalone.tests.check_adaptive_model_cli import validate_flags

    help_text = "--enable-log-requests --max-model-len --max-num-seqs"
    validate_flags(["vllm", "serve", "model", "--max-model-len", "32768"], help_text)
    with pytest.raises(ValueError, match="--disable-log-requests"):
        validate_flags(["--disable-log-requests"], help_text)
    with pytest.raises(ValueError, match="--max-model"):
        validate_flags(["--max-model"], help_text)


@pytest.mark.parametrize("nemotron_first", [False, True])
def test_cli_checker_probes_budget_capable_launches_with_shared_runtime(
    monkeypatch, tmp_path, nemotron_first
):
    from shutil import copytree
    from types import SimpleNamespace
    from unittest.mock import Mock

    from deploy.standalone.tests import check_adaptive_model_cli as checker

    if nemotron_first:
        chart = tmp_path / "adaptive-search"
        copytree(CHART, chart)
        values = yaml.safe_load((chart / "values.yaml").read_text())
        nemotron = yaml.safe_load((chart / "values-nemotron.yaml").read_text())
        values["models"]["evidence"].update(nemotron["models"]["evidence"])
        (chart / "values.yaml").write_text(yaml.safe_dump(values))
        monkeypatch.setattr(checker, "CHART", chart)

    last_launch = None

    def record_launch(args, _help_text):
        nonlocal last_launch
        last_launch = args

    def run_cli(args, **_kwargs):
        if "-c" in args:
            assert last_launch is not None
            assert "--reasoning-config" in last_launch
            if nemotron_first:
                assert last_launch[2] in {
                    "Qwen/Qwen3.5-35B-A3B",
                    "Qwen/Qwen3.8-27B",
                }
            else:
                assert last_launch[2] == "nvidia/Cosmos3-Nano"
        return SimpleNamespace(stdout="runtime CLI help")

    run = Mock(side_effect=run_cli)
    validate = Mock(side_effect=record_launch)
    monkeypatch.setattr(checker.subprocess, "run", run)
    monkeypatch.setattr(checker, "validate_flags", validate)
    checker.main()
    launches = [call.args[0] for call in validate.call_args_list]
    expected_repositories = {
        "nvidia/Cosmos3-Super",
        nemotron_env()["MODEL_REPOSITORY"],
        "Qwen/Qwen3.5-35B-A3B",
        "Qwen/Qwen3.8-27B",
    }
    if not nemotron_first:
        expected_repositories.add("nvidia/Cosmos3-Nano")
    assert {args[2] for args in launches} == expected_repositories
    helps = [
        call.args[0] for call in run.call_args_list if "--help=all" in call.args[0]
    ]
    probes = [call.args[0] for call in run.call_args_list if "-c" in call.args[0]]
    assert len(launches) == 7  # Includes both Qwen checkpoints in the visual role.
    for repository in ("Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.8-27B"):
        visual = next(
            args
            for args in launches
            if args[2] == repository and "--media-io-kwargs" in args
        )
        assert visual[visual.index("--reasoning-parser") + 1] == "qwen3"
    assert len(helps) == 1  # All model roles now share one pinned serving runtime.
    assert any("v0.34.0@" in arg for cmd in helps for arg in cmd)
    assert len(probes) == 1
    assert any("v0.34.0@" in arg for arg in probes[0])


@pytest.mark.parametrize(
    "model,mode,expected",
    [
        ("Qwen/Qwen3.5-35B-A3B", "auto", True),
        ("Qwen/Qwen3.8-27B", "auto", True),
        ("private-alias", "qwen", True),
        ("Qwen/Qwen2.5-VL-7B-Instruct", "off", False),
    ],
)
def test_qwen_visual_launcher_enables_budget_parser(model, mode, expected):
    args = command(
        {
            "MODEL_ROLE": "evidence",
            "MODEL_REPOSITORY": model,
            "SERVED_MODEL_NAME": model,
            "MODEL_REVISION": "a" * 40,
            "MODEL_REASONING_MODE": mode,
        }
    )
    assert ("--reasoning-parser" in args) == expected
    if expected:
        assert args[args.index("--reasoning-parser") + 1] == "qwen3"
        assert "--reasoning-config" in args


@pytest.mark.parametrize(
    "model,served",
    [
        ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"),
        ("Qwen/Qwen3.5-35B-A3B", "vision"),
        ("Qwen/Qwen3.8-27B", "vision"),
    ],
)
def test_unverified_qwen_visual_launcher_fails_before_model_loading(model, served):
    with pytest.raises(ValueError, match="MODEL_REASONING_MODE"):
        command(
            {
                "MODEL_ROLE": "evidence",
                "MODEL_REPOSITORY": model,
                "SERVED_MODEL_NAME": served,
                "MODEL_REVISION": "a" * 40,
            }
        )


@pytest.mark.parametrize(
    "role,mode,expected_probe",
    [
        ("evidence", "qwen", True),
        ("evidence", "off", False),
        ("evidence", "native", False),
        ("text", "auto", True),
    ],
)
def test_aliased_launcher_preserves_explicit_modes_and_text(
    monkeypatch, role, mode, expected_probe
):
    """An explicit Qwen alias must still run the budget probe before serving."""
    import os
    from unittest.mock import Mock

    launcher = runpy.run_path(str(CHART / "files/serve-model.py"))
    for key, value in {
        "MODEL_ROLE": role,
        "MODEL_REPOSITORY": "Qwen/Qwen3.5-35B-A3B",
        "SERVED_MODEL_NAME": "vision",
        "MODEL_REVISION": "a" * 40,
        "MODEL_REASONING_MODE": mode,
        "ADAPTIVE_PLANNER_REASONING_MODE": "auto",
        "ADAPTIVE_RERANKER_REASONING_MODE": "auto",
        "ADAPTIVE_JUDGE_REASONING_MODE": "auto",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    check = Mock()
    monkeypatch.setattr(runpy, "run_path", Mock(return_value={"check_runtime": check}))
    execute = Mock()
    monkeypatch.setattr(os, "execv", execute)
    launcher["main"]()
    assert check.call_count == int(expected_probe)
    execute.assert_called_once()
    assert ("--reasoning-parser" in execute.call_args.args[1]) == expected_probe


def test_runtime_failure_prevents_model_exec(monkeypatch):
    import os
    from unittest.mock import Mock

    launcher = runpy.run_path(str(CHART / "files/serve-model.py"))
    for key, value in {
        "MODEL_ROLE": "text",
        "MODEL_REPOSITORY": "Qwen/Qwen3.5-35B-A3B",
        "SERVED_MODEL_NAME": "Qwen/Qwen3.5-35B-A3B",
        "MODEL_REVISION": "a" * 40,
    }.items():
        monkeypatch.setenv(key, value)
    check = Mock(side_effect=RuntimeError("missing budget API"))
    monkeypatch.setattr(runpy, "run_path", Mock(return_value={"check_runtime": check}))
    execute = Mock()
    monkeypatch.setattr(os, "execv", execute)
    with pytest.raises(RuntimeError, match="missing budget API"):
        launcher["main"]()
    check.assert_called_once()
    execute.assert_not_called()


@pytest.mark.parametrize(
    "modes,enabled",
    [
        (("off", "off", "off"), False),
        (("auto", "off", "off"), True),
        (("off", "qwen", "off"), True),
        (("off", "off", "auto"), True),
    ],
)
def test_text_reasoning_opt_out_preserves_mixed_role_enforcement(
    monkeypatch, modes, enabled
):
    import os
    from unittest.mock import Mock

    launcher = runpy.run_path(str(CHART / "files/serve-model.py"))
    model = yaml.safe_load((CHART / "values.yaml").read_text())["models"]["text"]
    env = {
        "MODEL_ROLE": "text",
        "MODEL_REPOSITORY": model["repository"],
        "MODEL_REVISION": model["revision"],
        "SERVED_MODEL_NAME": model["model"],
    }
    for role, mode in zip(("PLANNER", "RERANKER", "JUDGE"), modes):
        env[f"ADAPTIVE_{role}_REASONING_MODE"] = mode
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("HF_TOKEN_FILE", raising=False)
    check = Mock()
    probe = Mock(return_value={"check_runtime": check})
    monkeypatch.setattr(runpy, "run_path", probe)
    execute = Mock()
    monkeypatch.setattr(os, "execv", execute)
    launcher["main"]()
    assert check.call_count == int(enabled)
    args = execute.call_args.args[1]
    assert ("--reasoning-parser" in args) == enabled
    assert ("--reasoning-config" in args) == enabled
