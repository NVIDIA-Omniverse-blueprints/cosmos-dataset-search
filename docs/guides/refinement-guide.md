# Query-Conditioned Refinement Guide

Query-conditioned refinement reranks a search result set using a
plain-language intent. It runs asynchronously: search first returns fast CE1
results and a short-lived `refinement_context`; a refinement worker then uses
Qwen3.5 to plan and judge the request and CR3 Nano to assess video
evidence. CR3 Super is available as a deployment option.

Use refinement for complex, compositional, or ambiguous queries. For simple,
well-specified queries, standard retrieval is typically faster and avoids the
additional model-service dependency.

Stored events can use the same lifecycle with `method: "event_rerank"`.
See [event refinement](../docs/event-reranking.md) for its text-only flow, event
budget, concurrency, and evidence results.

## Choose a deployment path

Refinement must be enabled before jobs can run. Select the guide that matches
your environment:

- **[AWS EKS refinement deployment](../docs/aws-eks-deployment.md)**: Deploys the
  refinement worker and private Qwen3.5 and CR3 model servers on
  Kubernetes. Set `REFINEMENT_ENABLED=true` in `my-env.sh`; the guide also
  covers the required S3 media and credential allowlists.
- **[Docker Compose refinement deployment](../docs/docker-compose-deployment.md)**:
  Connects the refinement worker to the shared CR3 service and a separately
  hosted, OpenAI-compatible Qwen server. Configure
  `deploy/standalone/.env` and start the `refinement-hosted` profile.

For Docker Compose lifecycle testing without provider calls, set
`REFINEMENT_RUNNER_MODE=simulated` and start the `refinement-dev` profile. This
mode is for development only and does not produce hosted-model results.

## Model serving defaults

The refinement runtime, Helm deployment, and standalone Compose configuration
default to the following checkpoints served by vLLM:

| Role | Checkpoint | Served model ID |
| --- | --- | --- |
| Evidence | `nvidia/Cosmos3-Nano` | `nvidia/cosmos3-nano-reasoner` |
| Planner and judge | `Qwen/Qwen3.5-35B-A3B` | `qwen/qwen3.5-35b-a3b` |

Both checkpoints and the vLLM image are pinned in the deployment configuration.
The Helm chart also shares Nano with captions, query rewriting, and the camera
advisor. EKS enables refinement by default. Nano uses one L40S on
`g6e.4xlarge` (128 GiB host RAM), while Qwen uses one 96 GB RTX PRO 6000 on
`g7e.4xlarge`. Nano's Helm preset uses BF16, a 32,768-token context, up to ten
active sequences, and at most 8,192 tokens per prefill batch. The context limit
includes video, text prompts, and generated output.

The chart directories are `infra/blueprint/bringup/cosmos-reason` and
`infra/blueprint/bringup/qwen-refinement`. Their Helm releases, Kubernetes
deployments and services, and Compose services and containers use
`cosmos-reason` and `qwen-refinement`. Their PVCs are `cosmos-reason-cache` and
`qwen-refinement-cache`. Both model services run OSS vLLM. When upgrading a
deployment that uses the earlier NIM service names, follow the service-name
migration below.

Standalone refinement remains opt-in: use the `refinement-hosted`
Compose profile and set `REFINEMENT_RUNNER_MODE=hosted_openai`, explicit role
endpoints, and the media allowlists in `.env.example`.

### CR3 Nano fallback for planning and judging

For local bring-up, set `REFINEMENT_LLM_VARIANT=cr3-nano` in the deployment
environment **before both cluster and Kubernetes bring-up**. Keep
`REFINEMENT_ENABLED=true`, `COSMOS_REASON_ENABLED=true`, and
`COSMOS_REASON_VARIANT=nano` (the default).

Bring-up omits Qwen's GPU pool and model server, keeps the refinement worker,
and applies `infra/blueprint/bringup/refinement-cr3-nano.yaml` to visual-search.
Planning, evidence, and judging then share the Nano endpoint and its L40S.
The override sets evidence and judge concurrency to one to reduce queueing on
that shared GPU. Ranking quality and throughput may differ from the Qwen
configuration. The choice is made during deployment; it does not change during
individual requests.

Set `REFINEMENT_LLM_VARIANT=qwen` to restore the default after provisioning the
Qwen pool. Re-running Kubernetes bring-up with the fallback removes an existing
Qwen Helm release, but does not delete existing EC2 node groups. After a failed
local cluster provisioning attempt, use the normal cluster cleanup/retry
procedure with the fallback selected; changing the variable alone does not
repair partial AWS resources.

## Switching to CR3 Super

Nano remains the default. Super uses checkpoint `nvidia/Cosmos3-Super`, served
ID `nvidia/cosmos3-super-reasoner`, and pinned revision
`f543c56225b2e04d0ad141e29655be3a45d9c455`. The switch applies to captions,
query rewriting, camera advice, and refinement evidence; Qwen still handles
planning and judging.

For standalone Compose, run from `deploy/standalone` with your configured `.env`:

```bash
docker compose --env-file .env --env-file .env.cosmos-super.example \
  -f docker-compose.build.yml --profile refinement-hosted up -d
```

Enable hosted refinement and configure Qwen endpoints as described above; omit
`--profile refinement-hosted` if refinement is disabled. Keep the Super env file
on subsequent Compose commands. To return to Nano, use only `--env-file .env`
with its Nano defaults. The preset also replaces explicit Nano refinement
model/revision settings in older `.env` files. Shell environment variables take
precedence over env files, so clear stale exported model settings before switching.
New `.env` files leave refinement's VLM model/revision empty so they inherit
`COSMOS_REASON_MODEL` and `COSMOS_REASON_REVISION`. Explicit refinement overrides
remain available for separate evidence servers. `COSMOS_REASON_CHECKPOINT`
selects the downloaded weights; `COSMOS_REASON_GPUS` sets both the GPU reservation
and tensor-parallel size.

For the Kubernetes bring-up, use:

```bash
COSMOS_REASON_VARIANT=super bash infra/blueprint/bringup/k8s_up.sh
```

Unset `COSMOS_REASON_VARIANT` or set it to `nano` to return to Nano. Bring-up applies
`infra/blueprint/bringup/cosmos-reason-super.yaml` to both the model server and
visual-search releases, including the refinement worker. If managing releases
manually, apply that override after the base values to **both** releases and
preserve your existing deployment-specific values. The model chart exposes
`model.checkpoint`, `model.revision`, `model.servedName`, and `extraArgs`; a nonempty
legacy `args` value still overrides the complete server command and must be
removed when using the preset.

Provision Super-capable hardware before switching. The repository's BF16 Super
benchmark uses one `g7e.4xlarge` node; the preset follows its CPU/memory allocations.
The default `cosmos-reason-pool` uses `g6e.4xlarge` with an L40S, so update
that pool's capacity before using Super. The switch does not provision or resize GPU nodes. It restarts
the shared model service; let active refinement jobs finish before changing models.

This is a deployment-wide model choice. Request-time selectors remain restricted
to models configured by the operator on the evidence endpoint; registering a name
alone does not deploy another model.

## Model endpoints and health checks

The model services use these endpoints:

- `cosmos-reason:8000` serves the selected CR3 model (Nano by default).
- `qwen-refinement:8000` serves Qwen3.5.
- `/v1/chat/completions` and `/v1/models` remain the inference API paths.
- vLLM servers expose their native `/health` endpoint.

Health URL compatibility is handled by callers; no custom middleware is loaded
into vLLM. The Python model readiness checks try `/v1/health/ready`, then `/health`
only if the first path returns 404 or 405. Unhealthy responses such as 503,
authentication errors, and connection failures remain failures.

Helm probes default to `/health`. For a NIM deployment, set
`healthProbePaths.ready=/v1/health/ready` (startup and readiness) and
`healthProbePaths.live=/v1/health/live`. Standalone Compose uses
`COSMOS_REASON_HEALTH_PATH` or `QWEN_REFINEMENT_HEALTH_PATH`, both defaulting
to `/health`; set the relevant variable to `/v1/health/ready` for NIM.
External monitors should likewise use the server's native health URL.

### Model service name migration

Existing deployments using `cosmos-reason-nim` or `qwen-refinement-nim` need a
one-time restart. Let active jobs finish and update any custom endpoint URLs,
monitoring selectors, and deployment overrides to `cosmos-reason` and
`qwen-refinement` before restarting consumers. Ports remain unchanged.

For Helm, bring-up stops before changing cluster resources if either old release
is still installed. In the deployment namespace, uninstall each old release
listed by the check with `helm uninstall <old-release> --wait --timeout 10m`,
then rerun `k8s_up.sh`. Uninstalling also deletes the old release's model-cache
PVC; back up its contents first if needed. Kubernetes cannot rename a PVC.
The new releases create `cosmos-reason-cache` and `qwen-refinement-cache` and
download their pinned checkpoints again. Allow time for the cold startup.

For Compose, stop and remove the old `cosmos-reason-nim` container on the
application host and the old `qwen-refinement-nim` container on the Qwen host
before running the updated Compose projects. Use `docker stop <old-container>`
followed by `docker rm <old-container>`. Keep the named volumes:
`cosmos-reason-cache` and `qwen-refinement-cache` already use the new names and
can be reused with the same Compose project name. Update `COSMOS_REASON_URL`
in existing `.env` files to `http://cosmos-reason:8000` when using the local
server; preserve explicitly configured remote endpoints.

## Settings migration

Update existing standalone `.env` files to the provider-neutral names:

| Previous setting | Current setting |
| --- | --- |
| `COSMOS_REASON_NIM_IMAGE` | `COSMOS_REASON_IMAGE` |
| `COSMOS_REASON_NIM_URI` | `COSMOS_REASON_URL` |
| `COSMOS_REASON_NIM_MODEL` | `COSMOS_REASON_MODEL` |
| `COSMOS_REASON_NIM_GPUS` | `COSMOS_REASON_GPUS` |
| `COSMOS_REASON_NIM_API_KEY` | `COSMOS_REASON_API_KEY` |
| `QWEN_REFINEMENT_NIM_IMAGE` | `QWEN_REFINEMENT_IMAGE` |
| `QWEN_REFINEMENT_NIM_GPUS` | `QWEN_REFINEMENT_GPUS` |
| `QWEN_REFINEMENT_NIM_SHM_SIZE` | `QWEN_REFINEMENT_SHM_SIZE` |
| `QWEN_REFINEMENT_NIM_PORT` | `QWEN_REFINEMENT_PORT` |
| `REFINEMENT_NIM_API_KEY` | `REFINEMENT_API_KEY` |
| `CAPTION_VLM_NIM_URI` | `CAPTION_VLM_URI` |

The camera advisor retains `NVIDIA_INFERENCE_API_URL` and
`NVIDIA_INFERENCE_API_KEY`; its model follows `COSMOS_REASON_MODEL`.

The application accepts legacy caption settings, the shared refinement
credential, and the `hosted_nim` runner mode as fallbacks. New settings take
precedence. The hosted runner's canonical name is `hosted_openai`.

## Submit and retrieve a refinement job

First, create a search context. Then submit it with the intent that should
guide the reranking:

```bash
CONTEXT_ID=$(curl -s -X POST http://localhost:8888/v1/collections/$COLLECTION_ID/search \
  -H 'Content-Type: application/json' \
  -d '{"query":[{"text":"vehicle changes into an exit lane"}],"top_k":100}' \
  | jq -r '.refinement_context.id')

JOB_ID=$(curl -s -X POST http://localhost:8888/v1/collections/$COLLECTION_ID/refinements \
  -H 'Content-Type: application/json' \
  -d "{\"context_id\":\"$CONTEXT_ID\",\"intent\":\"prioritize a complete right lane change\"}" \
  | jq -r '.id')

curl http://localhost:8888/v1/collections/$COLLECTION_ID/refinements/$JOB_ID
curl http://localhost:8888/v1/collections/$COLLECTION_ID/refinements/$JOB_ID/result
```

The first request returns an ID and queue deadline. Poll the status endpoint
until the job completes, then retrieve the reranked result. To stop a pending
or running job, call:

```bash
curl -X POST http://localhost:8888/v1/collections/$COLLECTION_ID/refinements/$JOB_ID/cancel
```

Search contexts and queued jobs expire. Queue admission is bounded by
`REFINEMENT_MAX_QUEUED_JOBS` and
`REFINEMENT_MAX_QUEUED_JOBS_PER_COLLECTION`; a full queue returns retryable
HTTP 429.

## Verify and operate refinement

Check readiness before submitting jobs:

```bash
curl http://localhost:8888/v1/refinements/health
curl http://localhost:8888/v1/refinements/metrics
```

The health endpoint reports runner, storage, and queue readiness. The metrics
endpoint provides low-cardinality queue depth, age, capacity, and stale-lease
signals for Prometheus.

Media access is fail-closed. In AWS, permit only the necessary S3 prefixes and
credential Secrets using `REFINEMENT_MEDIA_S3_ALLOWLIST` and
`REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST`. In Docker Compose, configure the
equivalent allowlists in `.env`. A refinement job can reject media even when
ingestion succeeded if either allowlist does not authorize that candidate.

## KV-cache configuration

The KV cache is temporary GPU memory used by the model while it generates a
response. A larger cache allows longer prompts and more concurrent work, but
uses more GPU memory; reducing it helps a shared GPU fit more services, at the
cost of context capacity and potentially throughput.

The default servers use these vLLM settings:

| Deployment | Context length | GPU memory utilization | Active sequences |
| --- | --- | --- | --- |
| Helm CR3 Nano | 32,768 | 0.88 | 10 |
| Helm CR3 Super preset | 32,768 | 0.88 | 1 |
| Compose CR3 Nano / Super | 32,768 | 0.88 | 1 |
| Helm Qwen | 32,768 | 0.90 | 16 |
| Compose Qwen | 32,768 | 0.90 | 1 |

For Helm CR3, set `model.maxModelLen` and `model.gpuMemoryUtilization` in
`cosmos-reason/values.yaml` or your deployment override. The template emits
those arguments; do not duplicate them in `extraArgs`. Use `extraArgs` for
`--max-num-seqs` and `--max-num-batched-tokens` (8,192 by default). A nonempty
legacy `args` list replaces the complete command, including the `model` settings.
For Helm Qwen, edit `qwen-refinement/values.yaml` (`args`). For Compose,
edit the corresponding service's `command`. Restart or redeploy after changes,
and preserve the other serving arguments when replacing an argument list.

On October 22, 2026, the pinned Nano checkpoint and vLLM image completed 20-
and 40-frame 720p video requests on one L40S with a 32,768-token context,
0.88 GPU memory utilization, and an 8,192-token prefill batch limit. The
requests used 8,900 and 12,070 prompt tokens and each allowed up to 4,096 output
tokens. Sampled GPU memory stayed at 43,407 MiB of 46,068 MiB. That running
server allowed 10 active sequences; the Helm preset also allows 10. This
checks representative video inference, not every input shape or concurrency
level. Longer prompts and higher-resolution media still need budget checks.

Choose a context length that accommodates the expected video prompt and
response, and leave enough GPU memory for the model weights and runtime.
The former CR2 NIM settings such as `NIM_MAX_MODEL_LEN` and
`NIM_KVCACHE_PERCENT` do not configure these vLLM containers.

## Reliability and repeatability

Refinement results are not deterministic: repeated jobs can produce different
evidence, scores, or ordering, including at temperature zero. For more
repeatable evaluation, set `REFINEMENT_VLM_CONCURRENCY=1` and
`REFINEMENT_JUDGE_CONCURRENCY=1`, and persist completed results when exact
replay matters. Increasing `REFINEMENT_REQUEST_MAX_RETRIES` or
`REFINEMENT_RESPONSE_VALIDATION_ATTEMPTS` can improve completion reliability,
but increases job latency.

See the [search and filtering guide](../docs/search-and-filtering.md)
for additional API context and evaluation notes, and the deployment guides
above for environment-specific configuration.
