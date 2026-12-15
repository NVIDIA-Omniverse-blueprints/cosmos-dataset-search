# Deploy adaptive search locally or on an AWS host

This is the application-only deployment path for adaptive search. It uses the
same application image and configuration on a Linux GPU deployment or an AWS
host. Model services may run on separate GPU hosts, or use the optional scoped
evidence/Qwen packages below. Vector storage (Milvus or local LanceDB), PostgreSQL,
media storage, an indexed
collection, and the compatible video-generation service are prerequisites.

Choose and verify the [deployment network topology](adaptive-search-deployment.md#connectivity-and-preflight)
before starting the worker. The checked-in probe detects unreachable dependencies
without submitting inference requests.



## Required services

Before starting the API, provision and record these dependencies:

| Dependency | Interface / requirement |
|---|---|
| Cosmos generator | Service-root URL; form-encoded `POST /v1/videos/sync`, raw MP4 response. Must support seed 20260926, 720×480, 121 frames, 24 fps, 35 steps and guidance 6. |
| Visual evidence (Nano, Super or Nemotron Omni) | Upstream vLLM Chat Completions endpoint supporting the selected video transport. |
| Qwen planner and reranker | Chat-completions endpoints supporting the existing structured-output contracts. One deployment may serve both roles. |
| Independent judge | Separately configured role; may share the Qwen deployment, but receives only the query and reused raw evidence. |
| Retrieval | CE1 OSS embedding endpoint and a compatible indexed collection in Milvus or a shared local LanceDB directory. |
| Metadata / job storage | PostgreSQL for the CDS caption pipeline and refinement. Set `REFINEMENT_DB_URL` for the adaptive job ledger; both application containers need the same database. |
| Media | Collection video URIs reachable from the API; storage credentials and media allowlists configured. |

Provision an existing CDS installation and use its API documentation at `/docs`
for the collection and ingestion contract. The [synthetic sample guide](adaptive-search-sample.md)
provides an installation dataset and ingestion command.
This recipe connects to independently provisioned services. Set ADAPTIVE_IMAGE to your CDS image.

The supported generator uses vLLM-Omni with the `/v1/videos/sync` interface.
A NIM `/v1/infer` endpoint is not wire-compatible with this client;
swapping only the URL will not work. Record the selected generator's exact image,
model revision, precision and settings. A hardware validation of another serving
stack does not validate this transport. Model IDs must match each server's model
listing; the guide deliberately supplies no guessed Cosmos/Qwen model IDs.

Use the pinned generator recipe in [model serving](adaptive-search-serving.md).
The CE1 OSS service comes from `release/ce1-oss-v2.0`; the legacy
`COSMOS_EMBED_NIM_URI` points at that service. The caption vector branch uses
the OSS Nemotron `/v2/embed` service. The [multi-embedding guide](adaptive-search-multi-embedding-oss.md)
provides exact settings, prerequisite revisions and acceptance commands.

## Build and configure

The inherited application lockfile pins CUDA 11.8 PyTorch wheels for Linux
x86_64. Build the application on an x86_64 host; a native ARM build on a GB300
host currently fails at dependency installation. Model services may run on
separate GB300 hosts or on x86-64 GPU hosts. ARM application packaging requires
a separate dependency validation before it is supported. For T2V on x86-64,
use the [eight-H100 generator profile](adaptive-search-serving.md#amd64-h100-generator).

Build the CDS application on the Linux x86-64 host using the [image build guide](build-images.md). The adaptive API and worker share that image.

```sh
make build-visual-search
export ADAPTIVE_IMAGE=cosmos-dataset-search:2.0.0
cp deploy/standalone/.env.adaptive.example deploy/standalone/.env.adaptive
```

To use a registry build, set `ADAPTIVE_IMAGE` to the full image reference in your registry. Compose uses its local cache for this recipe, so run `docker pull "$ADAPTIVE_IMAGE"` on that host first.

Edit `.env.adaptive` and fill in the model IDs/revisions, database URL, media
allowlist, service addresses, and credentials. The example addresses assume
services reachable through the `model-host` Docker host-gateway alias. A service bound exclusively
to the host loopback may not be reachable there; expose it on a reachable private
interface or use an appropriate proxy. For services on other hosts, use HTTPS endpoints. Local Compose service names
and Kubernetes service DNS can use HTTP; arbitrary remote plaintext addresses
are not accepted by the chat client. Inside the API container, `localhost` refers to the
API container itself.

To keep the populated configuration outside the checkout, set
`ADAPTIVE_ENV_FILE` to its absolute path when invoking Compose. Restrict that
file to its owner; it can contain database/provider credentials.

The existing chat client requires a nonempty API key even for unauthenticated
local services; `not-used` is a placeholder only for servers that ignore bearer
authentication. Set real credentials where required. Generator authentication is
optional. Configure AWS/storage credentials
through the existing CDS credential mechanism; never commit them to the example.

For an S3-compatible store with underscore bucket names, explicitly list those
bucket names in `REFINEMENT_MEDIA_S3_COMPAT_BUCKETS`. The named credential source
must supply an explicit storage endpoint. The media-prefix and credential
allowlists still apply, and the default remains strict AWS bucket syntax. This
is unnecessary for ordinary AWS S3 buckets.

Choose `production` scoring initially and smoke-test the selected Cosmos/Qwen
stack. The `report` profile changes Qwen video transport to frames; reasoning defaults
remain the same. Different transport is not evidence of quality equivalence. See [API and scoring details](adaptive-search.md).

Validate Compose configuration without printing the resolved secret values:

```sh
docker compose -f deploy/standalone/adaptive-api.compose.yml config --quiet
docker compose -f deploy/standalone/adaptive-api.compose.yml up -d
curl --fail http://127.0.0.1:8889/health
```

Compose publishes the adaptive API on host port **8889**, leaving the base CDS
API on 8888. The application still listens on container port 8888. To choose a
different host port, export `ADAPTIVE_API_PORT` in the shell before invoking
Compose (for example, `export ADAPTIVE_API_PORT=18889`) and use that port in client
URLs. The host-network overlay uses the same setting for its listener and health
check. The service `env_file` is not a Compose interpolation file: putting this
port setting only in `.env.adaptive` does not change the published port.

### Use an existing LanceDB installation

The base CDS API, adaptive API, and adaptive worker must run on the same Docker
host and access the **same existing persistent LanceDB volume**. Do not create a
new empty volume for adaptive search: it would not contain the collection registry
or indexed documents. Milvus is unnecessary in this configuration. PostgreSQL
and the model microservices remain required.

Find the exact volume name in the base API container's mounts (for example,
`docker inspect visual-search --format '{{json .Mounts}}'`). Set it explicitly,
then add the storage override to every adaptive Compose invocation:

```sh
export ADAPTIVE_LANCEDB_VOLUME=YOUR_EXISTING_CDS_LANCEDB_VOLUME
docker compose -f deploy/standalone/adaptive-api.compose.yml \
  -f deploy/standalone/adaptive-api.lancedb.compose.yml config --quiet
docker compose -f deploy/standalone/adaptive-api.compose.yml \
  -f deploy/standalone/adaptive-api.lancedb.compose.yml up -d
```

The override selects `VECTOR_DB_BACKEND=lancedb` and mounts the existing volume
at `/app/data/lancedb` for both processes; Compose refuses an absent external
volume. It also works with the host-network overlay. For a bind-mounted base
installation, make a private override mounting that same absolute host directory
at `/app/data/lancedb` in both services and selecting the same backend and URI.
Keep the directory writable by the application user. The preflight checks local
storage access instead of connecting to Milvus; collection visibility and a
completed adaptive smoke request still establish runtime readiness. The embedded
backend is a single-host option; this overlay does not provide distributed or
multi-node LanceDB storage. For Kubernetes, use the separate
[existing-claim Helm recipe](#existing-lancedb-claim-on-eks) below; the Compose
override does not configure Kubernetes storage.

The API and independent worker use the shared PostgreSQL service, with separate
adaptive job tables and refinement's bounded connection-pool implementation.
`REFINEMENT_DB_URL` falls back to `ANNOTATIONS_DB_URL` when unset; explicitly
configure it in the shared private env file/Secret. PostgreSQL must already
exist and the database role must be able to create/update the adaptive tables.
The health check uses Python because the image may not contain curl. API health
is not an end-to-end database, model or collection readiness check.

Use one job-worker process to preserve process-local generation admission.
`ADAPTIVE_JOB_WORKERS` controls concurrent queries
(default 5, configurable from 1 to 32). Additional submitted jobs wait in the
durable queue. Size concurrency to the available model capacity. Within each query,
`REFINEMENT_VLM_CONCURRENCY` limits evidence calls (default 6, range 1–6), and
`REFINEMENT_JUDGE_CONCURRENCY` limits reranker/judge calls (default 4, range 1–4).
These stage limits multiply by running queries; lower them for constrained
providers. The example sets both per-role request timeouts to 3720 seconds
explicitly. Smaller configured timeouts are honored for Astra and Qwen too.
Keep API and worker pointed at the same database across restarts. Back up
PostgreSQL and retain the adaptive job tables while operation keys are needed.
Large payloads expire after 30 days by default; compact operation records remain
reserved. Monitor database storage use. The job ledger needs no application
state volume; a Lance-backed deployment separately needs its indexed-data volume.

`ADAPTIVE_T2V_WIDTH` / `ADAPTIVE_T2V_HEIGHT` default to 720 / 480. They must be
positive integers supported by the selected generator model; changing them also
changes the generation receipt. The default dimensions remain the validated recipe.

## Submit, poll and retrieve

The shipped example uses retrieve10/rerank10/judge10. Use an indexed collection
with at least ten searchable clips per branch. The service defaults remain
retrieve/rerank 200, judge 100 per iteration and 200 final when no explicit protocol is supplied; see the [protocol contract](adaptive-search.md).
The example request is a query, not an included indexed dataset.

```sh
export COLLECTION_ID=your-existing-collection-id
export REQUEST_ID=$(python3 -c 'import uuid; print(uuid.uuid4())')
curl --fail-with-body --max-time 30 \
  -H 'Content-Type: application/json' \
  -H "Idempotency-Key: $REQUEST_ID" \
  --data-binary @deploy/standalone/examples/adaptive-search-smoke.json \
  "http://127.0.0.1:8889/v1/collections/$COLLECTION_ID/adaptive-search"
```

This returns 202 and a job ID immediately. Save `status_url` and `result_url` from
the response. Poll the status URL for stage, completed-work counters and heartbeat;
fetch the result URL for the final ranking. Both URLs are relative to this API
origin. Poll no faster than the returned `Retry-After` interval.

Repeat an uncertain submission with the same request ID and body. It returns the
same job, including failed/interrupted jobs, without restarting it. A changed body
with the same key returns 409; queue capacity returns 429; unavailable job storage
returns 503. Results return 202 while pending, 200 on completion, or 409 after
failure/interruption. See the [full job contract](adaptive-search.md).

API restarts leave the independent worker running. Queued jobs survive worker
restarts. A worker heartbeat is emitted every 15 seconds; 90 seconds without a
heartbeat marks a running job interrupted when inspected. Generation may already
have happened, so interrupted jobs are never automatically executed again.
Worker shutdown drains active work for the container's grace period; forced
termination subsequently expires the lease. There is no cancellation API or
automatic mid-search resume in this increment.

A heartbeat establishes worker liveness, not provider progress. Display the real
stage and counts, and avoid invented percentages or completion-time promises.
Independent query failures do not terminate other jobs, although shared model
failures or capacity can affect several. This implementation provides pollable
updates; it does not send outbound heartbeat notifications.

## AWS reference path

1. Provision suitable Linux host(s), GPU capacity for the selected model serving
   stack, and storage for models, the collection, and request state.
2. Install Docker and the GPU runtime on model hosts. Record exact versions and
   verify model/image access with credentials an external user can obtain.
3. Deploy the same required services in the VPC. Set the example endpoints to
   their private addresses and configure collection media access to S3.
4. Build/start the API using the commands above. Keep the shared PostgreSQL ledger on
   persistent storage and preserve it across API restarts.
5. Run the same search and retry checks. The recipe binds the API to loopback;
   use an SSH tunnel for the reference test, or configure the intended gateway
   and validate its authentication and timeout behavior.

The scoped Helm chart below also supports Kubernetes/EKS. Provision the cluster,
block-storage driver, and any GPU node groups independently; this package does
not select or purchase cloud instances.


(adaptive-compose-models)=
## Optional upstream vLLM services in Compose

The model overlays serve Cosmos3-Nano, Cosmos3-Super or Nemotron Omni from Hugging
Face with either Qwen3.5 or Qwen3.8 for text roles. All six combinations are
configurable. Cosmos, Qwen and Nemotron use public `vllm/vllm-openai:v0.34.0`
images pinned by digest. Checkpoint revisions are also pinned. Served model names
are API aliases and do not select an NGC artifact. There are no NIM images,
profiles, launchers or NGC credentials in this package.

The default BF16 recipe allocates one GPU per model, with 131072 context and one
sequence per server. Use sufficient GPU memory (Qwen BF16 exceeds 48 GB), and
validate the combined workload. The optional package caps scoring output at
65536 tokens, including thinking and the final answer. Old NIM timings do not establish capacity for this package.

```sh
cp deploy/standalone/.env.adaptive-models.example deploy/standalone/.env.adaptive-models
```

Set free GPU IDs and the UID/GID that owns the model caches. Public ungated
checkpoints need no credential; `HF_TOKEN_FILE=/dev/null` is the default. For a
private/gated Hugging Face dependency, set an owner-readable token file outside
the checkout. Never put its contents in the example. Model caches persist in
named volumes and the initialization container assigns their root directories
to the configured UID/GID.

```sh
docker compose --env-file deploy/standalone/.env.adaptive-models \
  -f deploy/standalone/adaptive-api.compose.yml \
  -f deploy/standalone/adaptive-models.compose.yml config --quiet
docker compose --env-file deploy/standalone/.env.adaptive-models \
  -f deploy/standalone/adaptive-api.compose.yml \
  -f deploy/standalone/adaptive-models.compose.yml up -d
```

Wait for both `/health` probes and check their `/v1/models` listings before
submitting queries. First download/compilation can take time. Model ports stay
inside the Compose network. The overlay wires the model role endpoints into the
API and worker; it does not provision generation, embedding or collection data.
The launcher is shared with Helm at
`infra/blueprint/bringup/adaptive-search/files/serve-model.py`.

### Qwen3.8-27B option

Append `--env-file deploy/standalone/.env.adaptive-qwen38.example` after your
populated model environment and `-f deploy/standalone/adaptive-models.qwen38.compose.yml`
after the model Compose files in both commands. This selects TP2 with four
concurrent sequences for
[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) weights with upstream
vLLM v0.34.0 on the same pinned image as Qwen3.5 while retaining the served alias `nvidia/qwen/qwen3.8-27b`. Planner, reranker
and independent judge follow the selection. Qwen3.5 remains the base option.
This text override works independently of the evidence selection.

### Evidence and text model combinations

Paths below are relative to `deploy/standalone/`. Start with the base model env
and the API/model Compose files shown above, then append the listed overrides
in both `config --quiet` and `up -d` commands:

| Evidence / text | Additional `--env-file` arguments | Additional `-f` argument |
|---|---|---|
| Nano / Qwen3.5 | None | None |
| Nano / Qwen3.8 | `.env.adaptive-qwen38.example` | `adaptive-models.qwen38.compose.yml` |
| Super / Qwen3.5 | `.env.adaptive-super.example` | `adaptive-models.super.compose.yml` |
| Super / Qwen3.8 | `.env.adaptive-super.example`, then `.env.adaptive-qwen38.example` | `adaptive-models.super.compose.yml`, then `adaptive-models.qwen38.compose.yml` |
| Nemotron Omni / Qwen3.5 | `.env.adaptive-nemotron.example` | `adaptive-models.nemotron.compose.yml` |
| Nemotron Omni / Qwen3.8 | `.env.adaptive-nemotron.example`, then `.env.adaptive-qwen38.example` | `adaptive-models.nemotron.compose.yml`, then `adaptive-models.qwen38.compose.yml` |

The RTX Super preset uses two evidence GPUs (TP2), with a six-sequence ceiling,
pending RTX acceptance. Qwen3.8 uses two separate GPUs (TP2) and a four-sequence
ceiling; Qwen3.5 remains TP1/one sequence. The Super env example suggests GPUs
0–1 for evidence and 2–3 for Qwen3.8 (only 2 for Qwen3.5). These IDs are configurable:
copy the example to a private env file and choose free, distinct devices on your host.
See [GPU selection and the GB300 TP1 override](adaptive-search-serving.md#gpu-selection-and-gb300-reference-override). Provision sufficient
memory for each BF16 checkpoint and KV cache. The Super overlay requires
Compose 2.24.4 or later to replace the base GPU reservation explicitly.
For example, validate Super/Qwen3.8 with:

```sh
docker compose --env-file deploy/standalone/.env.adaptive-models \
  --env-file deploy/standalone/.env.adaptive-super.example \
  --env-file deploy/standalone/.env.adaptive-qwen38.example \
  -f deploy/standalone/adaptive-api.compose.yml \
  -f deploy/standalone/adaptive-models.compose.yml \
  -f deploy/standalone/adaptive-models.super.compose.yml \
  -f deploy/standalone/adaptive-models.qwen38.compose.yml config --quiet
```

Use the same arguments with `up -d` after validation. For Super/Qwen3.5, omit
both Qwen3.8 env-file and Compose-file arguments. These are deployment configurations; live
GPU acceptance of the packaged combinations on their pinned runtimes remains outstanding.

Nemotron uses a separate evidence service on the shared pinned vLLM v0.34.0
CUDA 13.0 image and two evidence GPUs (TP2). The host requires an R580 or newer
driver, including when upgrading from the previous CUDA 12.9 image. See the [serving guide](adaptive-search-serving.md) for the intended
RTX PRO 6000 Blackwell 96 GB scoring target and driver prerequisites, and the
[Nemotron notes](adaptive-search-serving.md#nemotron-omni-evidence-preset) for
runtime acceptance requirements. Choose one evidence overlay.

### Existing host-local services

For an existing Linux deployment whose dependencies bind only to loopback, combine
`adaptive-api.host.compose.yml` with the application-only file. This overlay
binds the API to `127.0.0.1:8889` by default (`ADAPTIVE_API_PORT` overrides it); set dependency URLs to their host-loopback ports.
It requires Compose 2.24.4 or later. Do not combine it with the model overlay,
which uses Compose DNS.

## Scoped Helm / EKS

The chart is `infra/blueprint/bringup/adaptive-search`. It installs one API/worker
pod and an internal Service, using the existing PostgreSQL service for durable jobs. The optional model mode adds
only evidence/text model services and their GPU/cache resources.

From the checkout root, use the [image build and chart guide](build-images.md#chart-paths-and-image-values) to build and push CDS. The [adaptive chart](../../infra/blueprint/bringup/adaptive-search) uses this image for both its API and worker. For private images, create the `cds-registry` pull secret in the new namespace before installing the chart.

Prepare a namespace and an existing Secret from the same adaptive configuration
file; the chart never renders credential values. `kubectl --from-env-file`
retains quote characters literally, unlike Compose dotenv parsing. Use unquoted
values in this shared file. Leave the generation prefix absent to use the quoted
YAML default, which preserves its trailing space. For a custom prefix, set
`defaults.ADAPTIVE_GENERATION_PROMPT_PREFIX` as a quoted string in a private Helm
values file (or use the Compose-specific dotenv configuration).
For local model mode the chart
supplies model role URLs/IDs. Otherwise the Secret must configure every role.

```sh
export ADAPTIVE_IMAGE="${VISUAL_SEARCH_IMAGE_REPOSITORY:?Set the pushed CDS image repository}:${VISUAL_SEARCH_IMAGE_TAG:?Set the CDS image tag}"
kubectl create namespace adaptive-search
kubectl -n adaptive-search create secret generic adaptive-settings \
  --from-env-file=deploy/standalone/.env.adaptive
helm lint infra/blueprint/bringup/adaptive-search \
  --set-string image="$ADAPTIVE_IMAGE" \
  --set-string 'imagePullSecrets[0]=cds-registry' \
  --set existingSecret=adaptive-settings
helm upgrade --install search infra/blueprint/bringup/adaptive-search \
  --namespace adaptive-search \
  --set-string image="$ADAPTIVE_IMAGE" \
  --set-string 'imagePullSecrets[0]=cds-registry' \
  --set existingSecret=adaptive-settings
kubectl -n adaptive-search rollout status statefulset/search-adaptive
kubectl -n adaptive-search port-forward service/search-adaptive 8888:8888
```

The default Milvus deployment needs no application PVC or ownership init container.
The chart still
fixes the pod count to one because generation admission is process-local;
`jobConcurrency: 5` controls concurrent jobs and accepts 1–32, for example
`--set jobConcurrency=8`. Do not add an HPA or another worker pod until distributed
generator admission is supported. API-container restarts leave the worker alive;
a pod rollout replaces both containers and can interrupt running jobs after the
termination grace period. Queued jobs, results and operation keys remain in
PostgreSQL. Never force-delete a pod while its worker may still be running.

The application has no Kubernetes API permissions by default. If collection media
uses named Kubernetes credential Secrets, list their exact names in
`storageSecretNames`; the chart grants only `get` on those names in the release
namespace. Keep `REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST` and media-prefix
allowlists consistent with the collection. For `local-env`, supply explicit AWS
credentials in the configuration Secret; ambient instance-role discovery is not
used by this media resolver.

### Existing LanceDB claim on EKS

This opt-in runs the existing two-container adaptive pod beside the base CDS API
on the **same node**, using that API's existing retained EBS RWO filesystem claim.
Install in the **base API's namespace**, not the separate namespace in the Milvus
example above. One API worker and one adaptive worker process remain enforced.
PostgreSQL and the model/media services remain required. This is a local-disk EA
deployment with coordinated maintenance downtime, not automatic multi-node failover.

First create and index a small collection through the base API. Record its ID,
the base API's actual PVC, and the URI mounted inside the base container. The
supported recipe mounts the **entire PVC root** at `lancedb.uri` in all three
containers (base API, adaptive API, adaptive worker). A base `subPath` or
`subPathExpr` mount, another namespace, or a ReadWriteOncePod claim is unsupported.
Do not create a new empty claim or change ownership recursively to make it start.
Use the same immutable platform application image digest as the running base API;
different images can assign different numeric IDs to `appuser`.

Create a private `adaptive-lance-values.yaml` alongside the shared configuration
Secret, replacing the example claim, selector and collection with verified values:

```yaml
existingSecret: adaptive-settings
imagePullSecrets: [cds-registry]
vectorDatabase:
  backend: lancedb
lancedb:
  uri: /app/data/lancedb
  persistence:
    existingClaim: visual-search-lancedb
  baseApiPodLabels:
    app: visual-search
  expectedCollectionId: YOUR_EXISTING_INDEXED_COLLECTION_ID
```

Set `CONTEXT`, `NAMESPACE` and `IMAGE_DIGEST` to the explicit target context,
base namespace and immutable application reference. Render the exact candidate,
then run the read-only preflight with Python 3/PyYAML and kubectl:

```sh
helm template search infra/blueprint/bringup/adaptive-search \
  --namespace "$NAMESPACE" -f adaptive-lance-values.yaml \
  --set-string image="$IMAGE_DIGEST" > adaptive-lance-rendered.yaml
python3 deploy/standalone/scripts/check-adaptive-lance-k8s.py \
  --context "$CONTEXT" --namespace "$NAMESPACE" \
  --manifest adaptive-lance-rendered.yaml
helm upgrade --install search infra/blueprint/bringup/adaptive-search \
  --kube-context "$CONTEXT" --namespace "$NAMESPACE" \
  -f adaptive-lance-values.yaml --set-string image="$IMAGE_DIGEST"
kubectl --context "$CONTEXT" -n "$NAMESPACE" rollout status statefulset/search-adaptive
```

The preflight compares the candidate against the selected ready base pod, its
actual claim and PVC UID, full-root URI, running image and node constraints. It
also checks node capacity; spare capacity on a different node cannot satisfy
same-node affinity. The default adaptive API/worker requests add 1.5 CPU and 4Gi
to the base pod's node, before model services and system reservations. Size the
node and container limits for the combined processes and Lance caches. This check
is a point-in-time check, so rerun it immediately before installation or relocation.

The chart mounts the existing claim writable in both containers and uses required
hostname pod affinity to the base pod. A storage init check, running as the
application image's existing user, refuses a missing registry, unknown/empty
collection or inaccessible directory/lock before CVDS can initialize a new
database. It does not create a PVC, table or ownership change. Confirm the known
collection and a completed small adaptive request after installation; `/health`
alone does not establish data or model readiness. Keep ordinary indexing and
bulk-import status polling on the base API: the extra adaptive API is not an
interchangeable ingestion replica, and import ownership uses process-local IDs.

#### Base API rollout, node drain and recovery

Required affinity applies when scheduling; it does not move an existing adaptive
pod when the base API moves. The adaptive pod can otherwise retain the old node's
EBS attachment and prevent the replacement base API from starting. For every base
API rollout, node drain or storage move:

1. Pause new adaptive submissions and drain **queued and running** jobs before
   stopping the worker. Poll known job IDs or inspect
   `SELECT status, count(*) FROM adaptive_jobs WHERE status IN ('queued','running') GROUP BY status;`
   in the configured adaptive PostgreSQL database. Stop base writes when moving
   storage. Do not assume scale-down is graceful: the default 120-second pod
   grace period is shorter than the 3720-second model timeout. If work cannot
   drain, explicitly record interruption and follow the job reconciliation
   contract; never automatically regenerate an uncertain provider request.
2. Scale `statefulset/search-adaptive` to zero on the explicit context/namespace
   and wait for its pod to terminate normally. Preserve the PVC and PostgreSQL.
3. Roll or move the base API, wait for CSI detach/attach if needed, and verify
   exactly one ready base pod with the original claim and data. Rerun preflight.
4. Restore adaptive to one replica; verify both containers' collection access
   and a small completed adaptive job before reopening submissions.

For an unplanned node failure, keep adaptive stopped until the failed node is
fenced and EBS recovery has completed, establish the base API first, then restart
adaptive. Do not force-delete a still-running writer or force-detach its volume.
An adaptive-only rollback can stop/remove its release without deleting the shared
claim; the base API and durable PostgreSQL state remain available. Roll back
application versions only when their persisted-data/job schemas are compatible.

To deploy models in Kubernetes, set `models.enabled=true`. The defaults contain
upstream vLLM image digests, Hugging Face repository/revision pins and served
names. Configure the GPU node selector/tolerations and a block-storage class.
Nano and Qwen each request one GPU; each tensor-parallel setting must match
its GPU limit. The device plugin and runtime must already be installed.
`models.existingSecret` is optional; when supplied, it must contain `HF_TOKEN`.
No NGC secret is required. Wait for model readiness before acceptance.

Select evidence and text independently by appending these values files after
your deployment values (paths relative to the chart):

| Evidence / text | Additional Helm values |
|---|---|
| Nano / Qwen3.5 | None |
| Nano / Qwen3.8 | `-f values-qwen38.yaml` |
| Super / Qwen3.5 | `-f values-super.yaml` |
| Super / Qwen3.8 | `-f values-super.yaml -f values-qwen38.yaml` |
| Nemotron Omni / Qwen3.5 | `-f values-nemotron.yaml` |
| Nemotron Omni / Qwen3.8 | `-f values-nemotron.yaml -f values-qwen38.yaml` |

For example, add `-f infra/blueprint/bringup/adaptive-search/values-super.yaml`
and `-f infra/blueprint/bringup/adaptive-search/values-qwen38.yaml` with
`--set models.enabled=true` for Super/Qwen3.8. Super requests two evidence GPUs;
Qwen3.8 requests two separate GPUs and Qwen3.5 requests one. All application role IDs and
revision settings follow the selected models automatically.
The application image, application Secret, storage and node settings still need
configuration. There is no NIM/SGLang profile override.

Uninstall preserves model-cache claims; durable jobs remain in the external
PostgreSQL database. Retain both until reconciliation and data retention are complete.

## Reproducible serving and sample data

Use the [pinned serving recipes](adaptive-search-serving.md) and
[synthetic installation sample](adaptive-search-sample.md) to prepare an independent
installation. Keep provider credentials in private files or Kubernetes Secrets.

## Customer defaults and runtime controls

`examples/adaptive-search.json` submits the full default protocol (retrieve/rerank 200, judge 100 per iteration / 200 final).
`examples/adaptive-search-smoke.json` uses 10/10/10 for small installation tests.
Collections must contain enough unique candidates for the requested depth. A
worker that discovers fewer candidates records `INSUFFICIENT_CANDIDATES` with
requested/available counts; it does not silently change the protocol.

Both examples default to the production scoring profile. Report mode requires
`ADAPTIVE_ALLOW_REPORT_PROFILE=true`; custom protocols other than the full default
and smoke preset require `ADAPTIVE_ALLOW_PROTOCOL_OVERRIDE=true`. Hard service
caps still apply. Drain queued/running jobs before changing these controls.

Compose loads `adaptive-defaults.env` before the private operator env file. Helm
loads its defaults ConfigMap before `existingSecret`; the Secret wins on duplicate
keys. Explicit `env` values override both. Defaults include 3720-second scoring
timeouts, the existing EA 32768 shared token budget, and separate Astra HIGH /
32768 settings. An explicitly shorter timeout remains effective. Never place
credentials in chart defaults. Managed local-model role keys cannot be overridden
through `env` while `models.enabled=true`.

Environment values must be strings. For numeric timeout overrides use, for
example, `--set-string defaults.REFINEMENT_REQUEST_TIMEOUT_SECONDS=480`; use
quoted strings in a values file. The configuration Secret still wins over this
default, so remove its corresponding key or change that key to apply an override.
`jobConcurrency` is an integer chart setting and uses `--set jobConcurrency=8`.

Changing chart defaults updates the pod-template checksum and triggers a rollout.
Drain active jobs before upgrading. Changing an externally managed Secret alone
does not trigger a rollout; after draining, run
`kubectl -n adaptive-search rollout restart statefulset/search-adaptive` to load it.

`ADAPTIVE_JOB_MAX_RUNTIME_SECONDS` defaults to 0 (no overall query deadline).
Per-call timeouts and worker leases still apply. Set a positive value to bound the
whole query. An enabled deadline stops new calls
and retries for that job and marks it interrupted. In-flight provider calls drain
or hit their own timeout before the worker slot is released. Other jobs continue.
`ADAPTIVE_JOB_RETENTION_DAYS` defaults to 30; an hourly pass removes large terminal
payloads while retaining operation keys/fingerprints/status. Fetching an expired
completed result returns 410. Compact idempotency records have no automatic expiry,
including failed and interrupted jobs. Reusing any retained key never starts
another search. To deliberately retry a failed query, first reconcile any
ambiguous provider work, then submit with a new key.

The application drops all capabilities and no longer needs a root state-volume
init container. Optional GPU model charts have their own security requirements;
review their rendered manifests against your namespace policy.

## Upgrading a draft SQLite deployment

This migration is only for installations of the earlier, unreleased draft.
For a fresh installation, configure PostgreSQL and skip this section.

1. Stop submissions and gracefully stop the old API and worker. Back up the SQLite
   file and keep its volume; do not run old and new workers concurrently.
2. In the new application image with `REFINEMENT_DB_URL` supplied privately, mount
   the old ledger read-only and run:
   `python -m src.visual_search.hybrid.migrate_job_store --sqlite /backup/requests.sqlite3`.
   This imports jobs, results, expired-payload tombstones and legacy synchronous
   keys in one transaction. Repeating the import is safe. Queued/running imports
   become `interrupted`; reconcile them before deliberately starting a new operation.
3. Remove `ADAPTIVE_REQUEST_DB_PATH` from private configuration. Its presence
   blocks startup/use of the new store, to prevent accidentally forgetting old keys.
   Rename any `ADAPTIVE_ASTRA_REASONING_EFFORT` override to
   `ADAPTIVE_REASONING_EFFORT`: the new package defaults use the canonical name.
4. For Helm, scale the old StatefulSet to zero and wait for its pod to terminate
   before migration. After migration, delete that stopped StatefulSet before
   `helm upgrade --install`: Kubernetes cannot remove `volumeClaimTemplates`
   in place. Retain the old PVC for rollback; the new application has no PVC.
   For Compose, stop the old project without `--volumes`, then start the new recipe.
5. Replay an existing operation key and poll its status/results to confirm the
   imported job ID is retained. Never switch back to the old ledger after accepting
   new jobs without reconciling the two stores.

For optional multi-embedding retrieval and the 100-per-iteration / 200-final judging defaults, see [launch configuration and acceptance](adaptive-search.md#launch-multi-embedding-retrieval).

Helm validates judge depths as integer strings from 1 to 200 and rejects
`ADAPTIVE_JUDGE_PER_ITERATION > ADAPTIVE_JUDGE_FINAL` when rendering chart
defaults and explicit `env` overrides. Values in `existingSecret` are not
available during offline rendering; the API and worker also validate the
effective configuration at startup.


## Migration from the earlier NIM model package

Do not reuse an old values file unchanged. Start from the new `values.yaml`, copy
application/database/media settings, then migrate model settings explicitly:

| Old setting | Migration |
|---|---|
| `models.evidence.profile`, `models.text.profile` | Remove NGC profile IDs; set `repository`, immutable Hugging Face `revision`, and the deployed `model` alias. NGC profile hashes are not checkpoint revisions. |
| `models.text.serverPython` / `QWEN_SERVER_PYTHON` | Remove. The OSS launcher uses its own interpreter for both the probe and model server. |
| `models.text.backend` | Remove. This package now launches upstream vLLM; the old NIM/SGLang launcher is not supported. |
| `models.*.cudaCompat` | Remove. Install a host driver compatible with the pinned vLLM image; the old image-specific compatibility wrapper is gone. |
| Shared `models.resources` | Copy intended requests/limits into both `models.evidence.resources` and `models.text.resources`; set each role's `tensorParallelSize` to its GPU limit. |
| NIM `models.*.image` | Use the pinned public vLLM image. Update Compose `COSMOS_IMAGE`/`QWEN_IMAGE` too. Qwen3.8 uses the same v0.34.0 runtime in both packages. |
| `models.existingSecret` containing only `NGC_API_KEY` | Remove the reference for public ungated weights, or use a separate Secret containing `HF_TOKEN` when needed. Compose uses `HF_TOKEN_FILE`. |

Old keys intentionally fail schema validation. The default evidence model changes
to Nano and GPU allocation to one GPU per role. Review memory requirements, served
aliases, 131072 context, the inherited 65536 output allowance, and Qwen reasoning
parser/budget configuration. Use `values-super.yaml`
for the explicit Super checkpoint/hardware option; prior NIM capacity measurements
do not validate the new recipe.

For externally served models, the application's `REFINEMENT_API_KEY` takes
precedence over legacy `REFINEMENT_NIM_API_KEY`; explicit role keys take precedence
over both. `openai_compatible` retains that legacy shared-key alias but never
falls back to the ambient `NVIDIA_API_KEY` or an implicit catalog endpoint.

Before enabling multi-embedding, build and preflight an image containing the Nemotron caption provider and pyramidal CE1 pipeline.
The Helm opt-in additionally requires `multiEmbedding.prerequisitesIncluded=true`.
See the [prerequisite and configuration guide](adaptive-search-multi-embedding-oss.md).
## Upgrade existing adaptive jobs

**Qwen temperature migration:** Qwen thinking roles now default to
`ADAPTIVE_QWEN_TEMPERATURE=1.0`. `ADAPTIVE_TEMPERATURE` controls only native
Cosmos/Nemotron visual reasoning and retains its 0.6 default. If you previously
set `ADAPTIVE_TEMPERATURE` to tune Qwen, copy that value to
`ADAPTIVE_QWEN_TEMPERATURE` explicitly before upgrading (use `0.6` to retain the
former Qwen default). The operator env example includes both settings. Astra and
reasoning-off roles keep their existing sampling behavior.

Stop admitting new jobs and drain the queue and active work before upgrading.
Jobs persisted with the removed `final_size` field require explicit migration or
resubmission with `judge_per_iteration` and `judge_final`; never silently change
an existing job's scientific protocol. Preserve completed results and idempotency
records. Interrupted or uncertain jobs require reconciliation before resubmission;
draining does not mean cancelling occupied retrievals or freeing their slots.


## Connectivity and preflight

Choose the dependency topology before installing the scoped application package.
The packages do not create VPC routes, VPNs, TLS gateways or external storage
credentials. Run checks from the worker's network namespace: a successful request
from a developer laptop does not establish worker connectivity.

### Local Compose

Run the API/worker and optional Cosmos/Nemotron/Qwen vLLM services on the same Compose
network. The model overlay supplies `adaptive-evidence:8000` and
`adaptive-text:8000` service URLs; these model ports are not published externally.
Keep Milvus, the embedding service and PostgreSQL on reachable service addresses.

T2V remains a separate vLLM-Omni/Hugging Face service. Its packaged port binds to
the GPU host's loopback. If the worker runs on that same Linux host, use the
application-only host-network overlay and loopback dependency URLs. Do not combine
that overlay with the bridge-network model overlay. If the generator is on another
host, provision a private TLS gateway reachable by the worker, forward to the
loopback generator, and configure `ADAPTIVE_T2V_API_KEY` for gateway authentication.
Preserve the `/v1/videos/sync` path, form request and raw MP4 response, and allow the
configured generation timeout. Do not publish the unauthenticated GPU service.

For a local S3-compatible store, provide the storage endpoint, credentials and
exact permitted bucket/prefix through the existing CDS media settings. The worker
must be able to resolve and reach that endpoint directly.

### AWS / EKS

The reproducible AWS topology keeps Milvus, PostgreSQL, embedding and optional vLLM
services in the same reachable VPC/cluster and stores sample media in AWS S3:

| Path | Operator configuration |
|---|---|
| Worker → model services | Enable the scoped Helm model deployments on nodes with sufficient GPU memory; the chart supplies service DNS. Alternatively provide managed HTTPS model URLs. |
| Worker → generator | Provision the separate generator on a GPU host with private connectivity and an authenticated TLS gateway, or an already supported reachable generator endpoint. |
| Worker → retrieval/metadata | Set explicit internal service URLs. Security groups, routes and network policies must allow their configured ports. |
| Worker → S3 | Provide an S3 VPC endpoint or outbound HTTPS route, bucket access, explicit supported storage credentials, and media-prefix/credential allowlists. |
| Model startup → artifacts | Allow authenticated HTTPS to the pinned container registry and Hugging Face checkpoints. Keep downloads on persistent cache storage. |
| Worker → OpenAI API | When selected, allow HTTPS to `api.openai.com` and supply the customer’s authorized API key/model for each selected role. |

For on-prem dependencies, establish operator-managed VPN/private routing, DNS and
TLS trust first. A private on-prem hostname is not made reachable by adding it to
an environment variable. Configure persistent routes before starting the worker;
these deployment packages do not provision VPNs, proxies or tunnels.

### Read-only preflight

The checked-in probe uses the worker's environment and prints only dependency
names, outcomes and error types. It performs no inference and follows no redirects.
It checks database/retrieval TCP access, exact served model IDs and generator
health. TCP checks do not verify database credentials or a populated collection.

From the repository root, run against the actual deployed worker:

```sh
# Include the same Compose files/project/env settings used for installation.
docker compose -f deploy/standalone/adaptive-api.compose.yml \
  exec -T adaptive-worker python - \
  < deploy/standalone/scripts/check-adaptive-network.py

kubectl -n adaptive-search exec -i statefulset/search-adaptive \
  -c worker -- python - \
  < deploy/standalone/scripts/check-adaptive-network.py
```

To verify one media object, place a short-lived presigned URL in an owner-only
file or mounted Secret inside the worker and append
`--media-url-file /run/secrets/media-probe-url` after `python -`. Do not paste the
URL into a command line or commit it. The probe reads one byte and does not log
the URL. Remove the temporary credential file afterward. This tests access via
that URL; the real-query acceptance still verifies the application's configured
media credential resolver.

`--dependencies-only` intentionally skips all model/generator checks and is useful
before model installation; its receipt identifies this reduced scope. A gateway
that does not support model listing may require the bounded Astra inference check
instead; do not interpret a model-listing failure as a successful provider test.

After all required paths pass, the optional two- or three-query 10/10/10 smoke
test can check basic integration. That small engineering workload does not define
customer acceptance or establish retrieval quality and production capacity.
Validate representative queries using the intended dataset, search settings and
concurrency. Retain progress, result and restart/replay receipts. See the
[deployment guide](adaptive-search-deployment.md).
