# OSS model serving and reproducibility

The scoped package supports Cosmos3-Nano, Cosmos3-Super or Nemotron Omni BF16
for evidence, independently paired with Qwen3.5-35B-A3B or Qwen3.8-27B for text roles.
The base Nano/Qwen3.5 preset uses the pinned vLLM v0.34.0 runtime;
Super and Qwen3.8 use their own immutable Hugging Face revisions. `REFINEMENT_RUNNER_MODE=hosted_openai` and its
legacy `hosted_nim` alias continue to work. The scoped package selects
`openai_compatible`, which requires explicit role models/endpoints and does not
fall back to ambient `NVIDIA_API_KEY` credentials or catalog endpoints. Explicit
role keys and the shared `REFINEMENT_API_KEY`/legacy `REFINEMENT_NIM_API_KEY` remain supported.

- Compose: `.env.adaptive-models.example` and `adaptive-models.compose.yml`.
  Select Super with `.env.adaptive-super.example` plus
  `adaptive-models.super.compose.yml`; independently select Qwen3.8 with
  `.env.adaptive-qwen38.example` plus `adaptive-models.qwen38.compose.yml`. Nemotron uses `.env.adaptive-nemotron.example`
  plus `adaptive-models.nemotron.compose.yml`. The model overlays
  require Compose 2.24.4 or later.
- Helm: optional `models.enabled=true`; `values-super.yaml` selects Super and
  two evidence GPUs and a six-sequence ceiling. `values-qwen38.yaml` selects Qwen3.8
  with two text GPUs and four sequences;
  combine both files for Super/Qwen3.8. `values-nemotron.yaml` selects Nemotron
  instead of Cosmos and can also be combined with either text preset.
- Shared launcher: `infra/blueprint/bringup/adaptive-search/files/serve-model.py`.
  It requires immutable model revisions and starts upstream `vllm serve`.
  It shares the main deployment's pinned artifacts and base options, with adaptive
  context and Qwen reasoning-parser additions. Native request logging remains disabled by default.

The intended scoring reference hardware is **NVIDIA RTX PRO 6000 Blackwell,
96 GB per GPU**. Models use distinct GPUs. Preset capacity is:

| Model | Tensor parallel GPUs | Maximum sequences |
| --- | --- | --- |
| Cosmos3-Nano | 1 | 1 |
| Cosmos3-Super | 2 | 6 |
| Nemotron Omni | 2 | 1 |
| Qwen3.5-35B-A3B | 1 | 1 |
| Qwen3.8-27B | 2 | 4 |

The RTX Super TP2 preset is pending acceptance. The validated reference used
BF16 Super at TP1/six sequences on GB300 and Qwen3.8 at TP2/four sequences on
H100/L40S pairs, with NIM vLLM and SGLang respectively. Maximum sequences is a
scheduling ceiling, not a guarantee that every sequence can use the full context
simultaneously. The OSS runtimes and RTX target still need live acceptance.

All presets use BF16 and 131072 context. Packaged
scoring retains the 65536 total output allowance, with remaining context reserved
for prompt/media tokens. Application query concurrency is configured separately
(default five). Verify model loading, memory headroom, reasoning budgets, video
sampling and throughput on the intended hardware before increasing capacity.
The separate video generator has its own serving requirements below; this scoring
target does not establish generator compatibility on RTX PRO 6000.

For the shared CUDA 13.0-based vLLM v0.34.0 image used by Cosmos, Qwen,
Nemotron Omni and Nemotron caption embeddings, use an **R580 or newer NVIDIA driver**
under [CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
Check `nvidia-smi` and validate the exact pinned image/driver combination before
model startup; GPU model alone does not establish driver compatibility.
The [upstream v0.34.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)
identifies CUDA 13.0 as the default image runtime. This driver prerequisite also
applies when migrating Nemotron from its earlier CUDA 12.9 image.

An optional Hugging Face token comes from an external file (Compose) or Secret
(Helm); public ungated weights can use `/dev/null` in Compose. There are no NIM
profiles, NGC credentials, nginx cache paths or CUDA compatibility wrappers in
this package. Caches remain persistent and writable by the configured model UID.
Verify the exact image, checkpoint and `GET /v1/models` before running acceptance.

For retrieval, follow [Multi-embedding microservices](adaptive-search-multi-embedding-oss.md).
For installation, use the [deployment guide](adaptive-search-deployment.md).

(adaptive-gpu-selection)=
## GPU selection and GB300 reference override

GPU IDs in the Compose examples are suggested assignments, not model requirements.
`COSMOS_GPU_0` / `COSMOS_GPU_1` select the two Super devices; `QWEN_GPU_0` selects
Qwen3.5's device, and Qwen3.8 also uses `QWEN_GPU_1`. Choose free, distinct devices
in your private env file, a later `--env-file`, or shell exports. For example,
Super can use GPUs `4,5` while Qwen3.5 uses `6` or Qwen3.8 uses `6,7`.
`COSMOS_MAX_NUM_SEQS` and `QWEN_MAX_NUM_SEQS` override the Compose concurrency
ceilings. Helm uses `models.evidence.maxNumSeqs` / `models.text.maxNumSeqs` and
GPU resource counts; Kubernetes assigns devices, so no physical GPU IDs are pinned.

To reproduce the GB300 reference capacity, keep Super at TP1/six sequences. Save
this local override as `super-gb300.compose.yml` and append it **after** the model
overlays with `-f super-gb300.compose.yml`:

```yaml
services:
  adaptive-evidence:
    environment:
      TENSOR_PARALLEL_SIZE: "1"
      MAX_NUM_SEQS: ${COSMOS_MAX_NUM_SEQS:-6}
    deploy:
      resources:
        reservations:
          devices: !override
            - driver: nvidia
              device_ids: ["${COSMOS_GPU_0:-0}"]
              capabilities: [gpu]
```

For Helm, save `super-gb300.values.yaml` and append it after `values-super.yaml`
and any text preset with `-f super-gb300.values.yaml`:

```yaml
models:
  evidence:
    tensorParallelSize: 1
    maxNumSeqs: 6
    resources:
      requests: {nvidia.com/gpu: 1}
      limits: {nvidia.com/gpu: 1}
```

Keep TP and GPU resource count aligned when overriding capacity. The GB300 override
changes only Super; Qwen retains its independently selected preset.

## Nemotron Omni evidence preset

Select `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` with immutable
checkpoint/code revision `e5e9932441de940c9a62185c870ea5bcd4cd24e2`. The evidence
image uses the shared public vLLM v0.34.0 CUDA 13.0 runtime, pinned to
`vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`.
The [pinned model card](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16/blob/e5e9932441de940c9a62185c870ea5bcd4cd24e2/README.md)
documents the earlier vLLM 0.20.0 CUDA 12.9 baseline and the `nemotron_v3`
reasoning parser. The packaged runtime now uses v0.34.0 for the security refresh;
the older baseline does not validate the upgraded image. Repeat the live
acceptance checks below with the pinned image and an R580 or newer host driver.
This visual model is separate from the Nemotron caption-embedding service used
for retrieval.

The launcher enables that parser and pins trusted model code to the same revision
as the weights. It uses BF16, 131072 context, 0.85 GPU-memory utilization, video
sampling at 4 fps with at most 40 frames, zero video-token pruning, and no audio.
It does not apply Cosmos-specific encoder/scheduling flags or the Qwen budget
probe to Nemotron. Requests enable native reasoning followed by structured JSON
evidence under the inherited 65536 total-output allowance. Qwen remains on its
own model service on the shared vLLM v0.34.0 image and budget probe, with 15360
planner/reranker thinking tokens and 8192 judge thinking tokens. Neither Qwen selection nor retrieval defaults
change when the evidence preset changes.

For Compose, copy the Nemotron example to a private env file, select free GPU IDs,
and append its env and Compose overrides after the base model files. For example,
validate Nemotron/Qwen3.8 from the repository or deployment-bundle root:

```sh
docker compose --env-file deploy/standalone/.env.adaptive-models \
  --env-file deploy/standalone/.env.adaptive-nemotron.example \
  --env-file deploy/standalone/.env.adaptive-qwen38.example \
  -f deploy/standalone/adaptive-api.compose.yml \
  -f deploy/standalone/adaptive-models.compose.yml \
  -f deploy/standalone/adaptive-models.nemotron.compose.yml \
  -f deploy/standalone/adaptive-models.qwen38.compose.yml config --quiet
```

Use the same arguments with `up -d` after configuring the app and checking GPU
capacity. Omit both Qwen3.8 overrides for Qwen3.5. The existing `COSMOS_*` variable
names configure the evidence role even when selecting Nemotron. For Helm, append
`-f infra/blueprint/bringup/adaptive-search/values-nemotron.yaml` to your installation
command, with `values-qwen38.yaml` afterward when selecting Qwen3.8. Choose one
evidence overlay, not both Super and Nemotron.

The Nemotron preset allocates two evidence GPUs (TP2) plus one Qwen3.5 or two Qwen3.8 text GPUs.
It uses an amd64 image and admits one model sequence at a time. Validate memory,
tensor parallelism, video timestamps, complete structured evidence, native
reasoning and Qwen budget enforcement on the intended scoring hardware before
accepting traffic. Configuration and packaging checks do not establish live fit
or throughput.

(adaptive-generator-setup)=
## Separate vLLM-Omni generator

The separate generator uses form POST `/v1/videos/sync`, returning MP4 bytes.
Choose the ARM64/GB300 recipe below or the [AMD64/H100 profile](#amd64-h100-generator).
Run the generator separately from the API and worker.

### ARM64/GB300 generator

Run on a GB300 with sufficient free memory:

```sh
export GENERATOR_CACHE_DIR=/data/adaptive-generator/huggingface
export HF_TOKEN_FILE=/secure/outside-git/huggingface-token
export GENERATOR_GPU=0
export GENERATOR_PORT=8007
# Same-host bridge-network API: bind the generator to Docker's host-gateway.
export GENERATOR_BIND_ADDR=$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')
mkdir -p "$GENERATOR_CACHE_DIR"
docker compose -p adaptive-generator \
  -f deploy/standalone/adaptive-generator.compose.yml config --quiet
docker compose -p adaptive-generator \
  -f deploy/standalone/adaptive-generator.compose.yml up -d
curl --fail "http://${GENERATOR_BIND_ADDR}:${GENERATOR_PORT}/health"
curl --fail "http://${GENERATOR_BIND_ADDR}:${GENERATOR_PORT}/v1/models"
```

The recipe pins vLLM-Omni image digest
`c38685041504b389de54545b46e4363d300118e695cf6bcc62097d3fad8b8ec7`
and `nvidia/Cosmos3-Super` revision
`fe77b66696d645f663b8f27e942b3b43e4629e23`, using BF16 and one GPU.
The startup helper resolves that immutable Hugging Face snapshot first, then
passes its local directory to vLLM-Omni. Supplying the repository ID and
`--revision` alone is insufficient in this image: some diffusion component
loaders otherwise resolve the repository's default branch. Keep the helper and
Compose file together; the recipe mounts the helper read-only. The container
uses an init process to forward signals and reap child processes.
Allow sufficient time for model startup and verify health and one generation
before accepting traffic. Cached startup does not validate empty-cache download
or entitlement under a new operator account.

### AMD64 H100 generator

For an x86-64 host with **eight free H100 80GB GPUs**, append
`adaptive-generator.h100-amd64.compose.yml` to the base generator recipe.
This profile uses BF16, CFG parallelism 2, Ulysses degree 4 and HSDP shard size 8.
Eight GPUs are the tested configuration, not an established minimum.
The generator GPUs must be separate from GPUs serving scoring or embedding models.

Install NVIDIA Container Toolkit and Docker Compose **2.24.4 or later**.
The pinned image uses CUDA 13; use an R580 or newer NVIDIA driver
(the smoke test used 595.112.07). Set the cache, credential file, port and bind
address as in the GB300 example above. Then validate and start both files:

```sh
# Defaults select GPU IDs 0 through 7. Override GENERATOR_GPU_0 through
# GENERATOR_GPU_7 when necessary; all eight IDs must identify distinct free GPUs.
docker compose -p adaptive-generator \
  -f deploy/standalone/adaptive-generator.compose.yml \
  -f deploy/standalone/adaptive-generator.h100-amd64.compose.yml config --quiet
docker compose -p adaptive-generator \
  -f deploy/standalone/adaptive-generator.compose.yml \
  -f deploy/standalone/adaptive-generator.h100-amd64.compose.yml up -d
curl --fail "http://${GENERATOR_BIND_ADDR}:${GENERATOR_PORT}/health"
curl --fail "http://${GENERATOR_BIND_ADDR}:${GENERATOR_PORT}/v1/models"
```

Include both Compose files for subsequent `logs`, `stop` and `down` commands.
The overlay replaces the base image, command and GPU reservation, while
inheriting its snapshot-resolution helper, credential mount, cache and healthcheck.
It pins the AMD64 `vllm/vllm-omni:cosmos3-x86_64` image by digest:
`sha256:e65cb84e3ad0f818b6f005aaccc475ed33ade6d468d3415ebf61893374cf8414`.
The Cosmos3-Super model revision and client generation settings are unchanged.
The API and worker require no architecture-specific changes; configure
`ADAPTIVE_T2V_BASE_URL` to reach this generator as described below.

**Validation scope:** the pinned AMD64 runtime generated a valid 720x480,
121-frame, 24 fps video on eight H100s. An all-x86 Adaptive Search smoke test
completed two queries with ten results each, using LanceDB, Nemotron caption
embeddings and pyramidal CE1 retrieval, with zero failed model calls.
The generator ran through Slurm/Pyxis; the Compose overlay was rendered but
has not been executed through Docker Compose on the eight-H100 host.
Helm and other GPU configurations were not exercised by this test.

**Known upstream warning:** this image contains vLLM `0.31.0` and vLLM-Omni
`0.32.dev2+g4f62d6809`. Its version check emits a major/minor mismatch warning.
The Omni source revision's Dockerfile itself selects vLLM `0.31.0` as its base.
The warning did not block the canary or either end-to-end query, but those tests
do not establish compatibility for all features. Keep this warning visible;
a replacement runtime requires generation and Adaptive Search validation again.

### Worker connectivity and generation settings

The client requests 720x480, 121 frames at 24 fps, 35 steps, seed 20260926 and
CFG 6. Set `ADAPTIVE_T2V_BASE_URL` to the service root reachable by the worker.
`GENERATOR_BIND_ADDR` defaults to `127.0.0.1` for host-only access. For the
bridge-network API's `http://model-host:8007` URL, the command above explicitly
binds Docker's default host-gateway interface instead; use your daemon's configured
host-gateway address if it differs. Loopback binding cannot serve that bridge path.
For the host-network API overlay, set `GENERATOR_BIND_ADDR=127.0.0.1` and use
`http://127.0.0.1:8007` in the API configuration. Across hosts, bind an appropriate
private interface and use an operator-managed private network or authenticated TLS proxy; do not expose an unauthenticated model port
publicly. Temporary test tunnels are not a production networking recipe.
Use the [networking guide and preflight](adaptive-search-deployment.md#connectivity-and-preflight) to check
the paths from the actual worker before running search.

One worker process serializes generator requests while other jobs can retrieve
or score. A second generator replica is not automatically pooled. GPU residency
and health responses do not establish sustained utilization.

For optional Astra scoring, see [Astra in EA](adaptive-search-astra.md).


## Reasoning settings

The model services use the shared adaptive scorer defaults. Qwen planning/reranking use 15360 thinking
tokens and the independent judge uses 8192, within a 65536 total output allowance.
Both profiles enable Qwen thinking. Cosmos3 Nano/Super and Nemotron visual roles
use native reasoning before structured JSON evidence; Astra retains high effort.
Nano and Super Compose/Helm presets use **4096 thinking tokens per visual-evidence
call**, with the total output allowance still 65536. Override this through
`ADAPTIVE_VISUAL_THINKING_TOKENS` in the Compose interpolation environment or
`env.ADAPTIVE_VISUAL_THINKING_TOKENS` in Helm. External Nano/Super deployments should
set the same value explicitly after validating native budget support. Qwen's
text-role budgets and Nemotron's visual preset setting are unchanged.
Capped-run quality and live enforcement still require validation. Preserve
the concise/nonrepetition guidance and final JSON checks.
The 200 text / 200 video / 200 rerank and 100-per-iteration / 200-final protocol
is inherited unchanged, as is judge → reranker → weighted RRF → clip-ID ordering.

Bundled Compose and Helm models select `ADAPTIVE_THINKING_BACKEND=vllm`, enabling
vLLM's `thinking_token_budget` wire field. The Qwen server starts with `qwen3`
reasoning parsing and explicit `<think>` / `</think>` budget boundaries. Native
visual reasoning uses structural tags; Nemotron uses its own `nemotron_v3` parser.
The pinned vLLM [budget API](https://docs.vllm.ai/en/v0.34.0/features/reasoning_outputs/#thinking-budget-control)
differs from SGLang’s `custom_params.thinking_budget`; sending the
wrong field is not equivalent. The shared default is now vLLM. External SGLang endpoints must explicitly select
`sglang`; external vLLM endpoints must enable parsing. The reference Qwen3.8
SGLang service also enabled `--enable-strict-thinking --max-running-requests 4`,
with `SGLANG_MAX_THINK_TOKENS=8192` as a fallback and explicit per-request role
budgets. Native Cosmos budget support is separately selected with
`ADAPTIVE_NATIVE_THINKING_BUDGET_ENABLED`: bundled compatible Cosmos enables it;
external older NIM endpoints default to false. This supports the mixed NIM
Cosmos/SGLang Qwen reference without claiming a native cap on that older runtime.

All six evidence/text combinations default to 131072 model context,
leaving 65536 tokens for the prompt/media alongside the default output allowance.
The launcher and Helm rendering reject context <= output allowance. Larger context
increases KV-cache memory demand; provision appropriate GPU memory and parallelism.
The Cosmos evidence launcher's 8192 `--max-num-batched-tokens` option is scheduler
batch capacity, not an output cap; the Nemotron launcher uses its runtime default. GPU capacity and live quality require acceptance
with the selected checkpoints; the request settings alone do not establish parity.

The application and model server must use consistent settings. When overriding total
output, supply the same `ADAPTIVE_MAX_OUTPUT_TOKENS` to the Compose interpolation
environment and application env file. For Helm, use `env.ADAPTIVE_MAX_OUTPUT_TOKENS`
so both the application and bundled model launcher receive the value. A private
Secret can override app defaults but cannot configure the separate model launcher;
keep token settings in the explicit shared deployment configuration.


### All-Qwen visual alternative

Explicitly set `ADAPTIVE_VISUAL_THINKING_TOKENS=15360` in the Compose interpolation
environment or `env.ADAPTIVE_VISUAL_THINKING_TOKENS=15360` in Helm when replacing
the Nano/Super preset with Qwen visual evidence. This remains independent of the
text-role budgets. To experiment with Qwen visual evidence, configure a verified
vision-capable Qwen checkpoint for the evidence role. Helm uses
`models.evidence.repository`, `revision` (immutable SHA) and `model` (served ID);
Compose uses the existing evidence variables `COSMOS_REPOSITORY`,
`COSMOS_REVISION` and `COSMOS_MODEL` even when selecting Qwen. Match the pinned
vLLM runtime and provision appropriate GPU memory; this is configuration support,
not a measured all-Qwen deployment preset.

The launcher enables Qwen parsing for Qwen3.5/3.8 visual model IDs, as it does for
the text server. Custom aliases/other verified thinking Qwen models require
`ADAPTIVE_VISUAL_REASONING_MODE=qwen`; non-thinking variants use `off`. For Compose,
supply this setting in the interpolation env file so the app and launcher agree.
For Helm use `env.ADAPTIVE_VISUAL_REASONING_MODE`. Budget overrides use the shared
app env/Helm configuration. See the [API guide](adaptive-search.md) for other role settings.
Unsupported automatic Qwen names and unrecognized visual aliases (for example,
`vision`) fail before model loading. Set the visual reasoning mode explicitly:
`qwen` for Qwen thinking, `native` for native reasoning, or `off` to disable it.

All evidence servers explicitly allow up to 40 images or one video per request.
Their video sampling defaults are 4 FPS and at most 40 frames, matching the
adaptive request policy and the microservice configuration. Adaptive
requests send both FPS and the frame cap explicitly, including the existing
duration-based FPS adjustment; server defaults also cover callers that omit
sampling settings. This changes scoring inputs relative to earlier 2 FPS runs;
use a fresh evaluation/cache directory. Effective frame selection still requires
runtime acceptance.

Before loading a Qwen model, the launcher checks the installed vLLM request and
sampling budget APIs and reasoning-boundary configuration. The pinned-container
CLI check also runs this probe without model loading. Missing support fails startup
rather than silently accepting an unenforced budget. Live acceptance still needs
to verify model/proxy behavior and actual reasoning enforcement.


### Interpreter and packaged-file checks

The OSS launcher runs the budget probe in its own Python process, then starts
vLLM with that exact `sys.executable` via `-m vllm.entrypoints.cli.main`. It does
not resolve a potentially different `vllm` console script from `PATH`. The
pinned-container CLI check uses the same module entry point. No separate
`QWEN_SERVER_PYTHON`/`models.text.serverPython` NIM setting is used in this package.

The release file list includes both launcher/probe scripts and the multi-embedding
request example. Packaging tests inspect the assembled package's Compose mounts
and Helm file references; Helm rejects missing or empty required scripts during
rendering. Drain queued and active work before upgrading as described in the
[release notes](adaptive-search-deployment.md#upgrade-existing-adaptive-jobs).


### API startup isolation

API startup resolves adaptive role models and reasoning modes only when a nonempty
`ADAPTIVE_JUDGE_MODEL` is configured; ordinary refinement models do not opt an API
deployment into adaptive capability checks. The dedicated adaptive worker always
resolves the roles. Both entrypoints validate adaptive setting values without
making model calls. Unknown Qwen aliases in an adaptive deployment require an
explicit capability setting before work is admitted.


### Startup and request capacity

Pre-download the pinned checkpoint revisions into each model's persistent
Hugging Face cache before a cold deployment. Ensure the configured container UID
can write the cache volume. Model HOME, FlashInfer and TVM caches live under
`/cache`; Hugging Face telemetry and vLLM usage reporting are disabled.

Compose's `MODEL_START_PERIOD` defaults to `30m`. An unhealthy Compose container
is not automatically restarted merely because its health check fails. Helm's
`models.startupFailureThreshold` defaults to 180 checks at ten-second intervals;
exceeding that window restarts the pod. Increase the window if checkpoint download,
loading or compilation takes longer; readiness must still pass before use.

Compose exposes `COSMOS_MAX_NUM_SEQS` and `QWEN_MAX_NUM_SEQS`, both defaulting to 1;
Helm retains `models.evidence.maxNumSeqs` and `models.text.maxNumSeqs`. Tune server
capacity with the application settings `REFINEMENT_VLM_CONCURRENCY`,
`REFINEMENT_JUDGE_CONCURRENCY`, `REFINEMENT_REQUEST_TIMEOUT_SECONDS`,
`ADAPTIVE_JUDGE_TIMEOUT_SECONDS` and `ADAPTIVE_JOB_MAX_RUNTIME_SECONDS`, plus worker
job concurrency. Queued requests count toward request timeouts. Measure actual
latency and cache headroom before increasing concurrency; a larger sequence limit
alone does not establish throughput. GPU allocation and model presets are unchanged.

### Explicit reasoning opt-out

The default remains reasoning enabled. To disable reasoning for the shared text
server, set **all three** `ADAPTIVE_PLANNER_REASONING_MODE`,
`ADAPTIVE_RERANKER_REASONING_MODE` and `ADAPTIVE_JUDGE_REASONING_MODE` to `off`.
Compose requires these in its interpolation env file (the `--env-file` used for
models); it passes the same values to the API, worker and text server. Helm requires
these under `env`, not only `existingSecret`, so the renderer can pass them to the
server. Mixed settings retain the parser and budget probe for enabled roles.
This opt-out changes reasoning behavior and can affect quality. Visual reasoning remains an independent setting.

In `openai_compatible` mode, both API and worker require explicit
`REFINEMENT_PLANNER_MODEL`, `REFINEMENT_JUDGE_MODEL` and `REFINEMENT_VLM_MODEL`.
Use the same role settings for both processes. Legacy `REFINEMENT_LLM_MODEL`
fallbacks remain available only in the legacy hosted modes. An omitted, blank or
whitespace-only `ADAPTIVE_MULTI_EMBEDDING_ENABLED` skips startup prerequisite
validation; it does not disable multi-embedding requests. Misspellings still fail
configuration validation. See [startup validation and request admission](adaptive-search-multi-embedding-oss.md#startup-validation-and-request-admission)
for worker validation and request behavior.
