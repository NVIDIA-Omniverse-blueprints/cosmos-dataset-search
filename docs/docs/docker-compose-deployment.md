# Docker Compose Deployment Guide

Prepare the customer images using the [build and registry guide](build-images.md).

This page describes the default Milvus deployment. For the single-host LanceDB
option and its scaling and recovery limits, follow the
[vector database deployment guide](vector-database-deployment.md).


This guide walks through deploying CDS using Docker Compose for local development and testing.

CE1 uses the [OSS PyTorch container](ce1-oss-deployment.md). Prepare its pinned
model snapshot and build the service before starting Compose. This guide uses
the API and CLI for GA 2.0 workflows.

## Prerequisites

Before proceeding, ensure you have completed the [Docker Compose Prerequisites](docker-compose-prerequisites.md), including the following:

- Docker and NVIDIA Container Toolkit installed
- NGC authentication configured
- Environment variables set or persisted
- LocalStack hostname mapping added to `/etc/hosts`

## Overview

Docker Compose deployment provides a complete CDS stack running on a single node. This deployment method is ideal for the following use cases:

- Local development and testing
- Evaluating CDS capabilities
- Small-scale deployments
- Prototyping and experimentation

The default stack includes the CDS API, CE1 OSS embedding service, Milvus,
PostgreSQL, LocalStack, and configured model services.

### Microservice names and compatibility

The model-serving containers are embedding, caption-embedding, and reasoning
microservices. Some configuration keys, image repositories, Compose service
names, Helm chart names, and API paths retain `NIM` or `nim` for compatibility
with existing installations. Those identifiers do not select a NIM runtime.
Use the documented identifiers as written when configuring or calling a service;
the descriptions and health messages use microservice terminology.

## Deployment Steps

### Step 1: Clone the Repository

Clone the CDS repository and navigate to the project directory:

```bash
# Clone the repository
git clone https://github.com/NVIDIA-Omniverse-blueprints/cosmos-dataset-search
cd cosmos-dataset-search

# Verify you're in the correct directory
ls -la
# You should see Makefile, pyproject.toml, and other project files
```

### Step 2: Review Milvus Configuration (Optional)

CDS includes multiple Milvus configuration files:

- **Default (Recommended)**: `deploy/standalone/milvus_localstack.yaml`: Optimized for CDS with LocalStack
- **Official Reference**: `deploy/standalone/milvus_official.yaml`: Standard official Milvus configuration [github.com/milvus-io/milvus/blob/master/configs/milvus.yaml](https://github.com/milvus-io/milvus/blob/master/configs/milvus.yaml)

The following optimizations are included in the `milvus_localstack.yaml` configuration file:
- GPU memory configuration for shared GPU with Cosmos-Embed
- Storage V2 enabled with full configuration for better reliability
- LocalStack S3 endpoints pre-configured
- Automatic startup ordering for reliable milvus startup(cosmos-embed → milvus)

  :::{note}
  This startup ordering applies only to local Docker Compose deployments where both services share the same GPU on a single node. In EKS deployments, cosmos-embed and Milvus are deployed on different nodes (GPU nodes versus memory-optimized nodes) and do not have this dependency, allowing them to start in parallel.
  :::

To switch to the official Milvus config, edit the `deploy/standalone/docker-compose.build.yml` file:

```yaml
milvus:
  volumes:
    # Option 1: Use LocalStack-optimized config (default, recommended)
    - ./milvus_localstack.yaml:/milvus/configs/milvus.yaml

    # Option 2: Use official Milvus config (requires manual LocalStack setup)
    # - ./milvus_official.yaml:/milvus/configs/milvus.yaml
```

If you're using `milvus_official.yaml`, you MUST manually configure the following settings:

- S3/LocalStack settings (`minio.address: localstack`, `minio.port: 4566`)
- GPU memory allocation (`gpu.initMemSize`, `gpu.maxMemSize`)
- Storage scheme (`common.storage.scheme: s3`)

For more details on GPU memory configuration, refer to the GPU Memory Management Guide (/guides/gpu-memory-management.md).

(docker-compose-deployment-configure-environment-variables)=
### Step 3: Configure Environment Variables

CDS uses a `.env` file to manage all required environment variables. Start by copying the provided template:

```bash
# Copy the environment template
cp deploy/standalone/.env.example deploy/standalone/.env
```

Edit the `.env` file and update the following required variables:

```bash
# Edit the .env file with your preferred editor
nano deploy/standalone/.env
# or
vi deploy/standalone/.env
```

Update the following required variables:

1. `DATA_DIR` - Add the path to your data directory (e.g., `$HOME/cds-data`)
   ```bash
   DATA_DIR=/path/to/your/data
   ```

   :::{important}
   This directory must exist before proceeding. Create it if it doesn't exist:
   ```bash
   mkdir -p $HOME/cds-data
   ```
   :::

   This folder is used to enable faster LocalStack uploads by providing direct file system
    access to the containerized S3 service.

Local CE1, C-Radio, and Cosmos Reason inference does not require a generic
`NVIDIA_API_KEY`. Registry authentication remains separate: use `docker login`
for private images. If the selected caption embedding service needs NGC model
assets, set `CAPTION_EMBED_NGC_API_KEY`. Configure hosted inference with its
service-specific API key; the optional `NVIDIA_API_KEY` fallback is retained for
legacy hosted integrations.

The following are typical settings for local deployment:
- `AWS_ACCESS_KEY_ID=test` (for LocalStack)
- `AWS_SECRET_ACCESS_KEY=test` (for LocalStack)
- `AWS_ENDPOINT_URL=http://localstack:4566`
- `COSMOS_EMBED_URI=http://cosmos-embed:8000` (preferred internal service endpoint). If unset, Compose falls back to `COSMOS_EMBED_NIM_URI`, which defaults to the same address.
- `GUNICORN_PORT=8888`

:::{note}
Port 8000 is the internal container port for cosmos-embed. It's mapped to port 9000 on the host for external access.
:::

For remote access, configure network routes and service endpoints for the
client and enabled services. See the comments in `.env.example` and the
[refinement guide](refinement-guide.md) for model and media access settings.

### Caption embedding provider and existing collections

Nemotron-3-Embed-8B-BF16 is the default for caption upload and semantic caption
search, including when `CAPTION_EMBED_PROVIDER` is absent or empty. The base
Compose file starts the pinned vLLM pooling server, and the EKS bring-up selects
`caption-embedding-oss`. The client uses `/v2/embed` with the `cohere_v2` format
and `/health`. A failed Nemotron request does not switch to Qwen3.

When upgrading an existing deployment, replace the old Qwen caption settings in
`.env` with the caption block from `.env.example`. Its optional model, protocol,
path and input-role fields are blank so the selected provider supplies matching
defaults. Explicit operator settings, including a remote URL or custom model
alias, remain effective; remove or migrate stale values when changing providers.
Existing Qwen vectors remain Qwen vectors; equal dimensions do not make them
compatible. Caption upload and semantic search check service-written provenance
in PostgreSQL, including provider, model, embedding contract, and vector-store
identity. They return HTTP 409 for a mismatched index or legacy vectors without
provenance, including when Qwen is explicitly selected. Caller-supplied
`model_name` and `caption_model` labels cannot establish that provenance.
Provenance storage must be available through `CAPTION_PG_URL`; otherwise caption
operations return HTTP 503.

To migrate, retain a copy of the source caption Parquet and stop old API workers
from writing. Call `DELETE /v1/collections/{collection_id}/caption-embeddings`,
change the configured provider/model and restart the API workers, then re-upload
all captions through the caption embedding upload endpoint. Deletion clears caption
vectors and their binding while retaining visual vectors and keyword captions.
Search cannot use the old vectors while rebuilding. New uploads record the
embedding client's identity automatically; partial uploads cannot mix providers.

For rollback, select the explicit Qwen configuration and rebuild the caption
vectors, or restore a matching vector index and its PostgreSQL provenance
together. Changing deployment configuration does not regenerate stored vectors.

To select Qwen3, set `CAPTION_EMBED_PROVIDER=qwen3` in your Compose environment and run `deploy/standalone/compose.sh up -d`. The wrapper applies [the Qwen overlay](../../deploy/standalone/docker-compose.qwen3.yml). With Docker Compose directly, layer it after `docker-compose.build.yml` (Compose 2.24.4 or later).

Both providers use the same pinned public vLLM image. Qwen downloads the pinned public `Qwen/Qwen3-Embedding-8B` weights on first start and serves the alias `qwen3-embedding` at `/v1/embeddings`. Readiness is `/health`. When migrating from the private Qwen wrapper, remove its `CAPTION_EMBED_NIM_IMAGE` and any old readiness-path override from your environment. Leave `CAPTION_EMBED_IMAGE` at its public default, or set it to a mirror of that image. Check the local service with `curl -f http://localhost:8003/health` and `curl -f http://localhost:8003/v1/models`. Validate or rebuild existing Qwen vectors before combining them with vectors from the new runtime.

### GPU placement on multi-GPU hosts

`deploy/standalone/compose.sh` and `deploy/standalone/compose.sh up -d` now select distinct
host GPUs automatically. With the default counts, CE1 uses GPU 0, C-Radio GPU 1,
Cosmos Reason GPU 2, and caption embeddings GPU 3. **The full default stack
requires at least four suitably sized GPUs.** Milvus shares CE1's first GPU;
set `MILVUS_GPU_ID` to a spare GPU to isolate it. Sharing CE1 and Milvus still
requires sufficient combined memory. Compose 2.24.4 or later is required.

The launcher allocates the requested `COSMOS_EMBED_GPUS`, `CRADIO_V4_NIM_GPUS`,
`COSMOS_REASON_GPUS`, and `CAPTION_EMBED_NIM_GPUS` counts without overlap.
`COSMOS_REASON_GPUS` also sets the reasoner's tensor-parallel size. For example,
`COSMOS_REASON_GPUS=2` assigns it GPUs 2 and 3 and moves caption embeddings to
GPU 4; that configuration needs five GPUs. Assignments include every configured
model slot and stay fixed when a service or profile is selected on a later
command. Remote mode keeps the local reasoner disabled while retaining its
logical slot: caption embeddings stay on GPU 3, so a later targeted
`up -d cosmos-reason` cannot collide with the running caption service. The
unused logical slot does not start a container or consume GPU memory.
LanceDB still disables Milvus and etcd. The launcher does not query or change
the host; inspect available devices with `nvidia-smi -L` before deployment.

```bash
# Preview the exact reservations, then start the same configuration.
deploy/standalone/compose.sh config
deploy/standalone/compose.sh up -d
```

To choose particular devices, set comma-separated `COSMOS_EMBED_GPU_IDS`,
`CRADIO_GPU_IDS`, `COSMOS_REASON_GPU_IDS`, and `CAPTION_EMBED_GPU_IDS` in
`deploy/standalone/.env`, a CLI `--env-file`, or the shell. For example:

```bash
COSMOS_REASON_GPUS=2
COSMOS_REASON_GPU_IDS=4,5
```

Unspecified services receive the lowest unused numeric IDs. Each explicit list
must match that service's count. The existing single-device `_GPU_ID` aliases
remain supported; `_GPU_IDS` takes precedence. For GPU or MIG UUIDs, specify
UUIDs for every configured model slot, including a disabled local reasoner,
since an index and UUID might name the
same physical device. For MIG, verify the parent GPU and partition capacity;
UUID validation cannot infer physical-parent sharing. The launcher rejects
repeated model device IDs. Milvus
keeps container-local `CUDA_VISIBLE_DEVICES=0` even when its host ID is different.
Use the same environment for subsequent lifecycle commands. After changing
counts or explicit device assignments, reconcile the entire stack with `up -d`;
a targeted command cannot move other already-running containers.

A three-GPU host using a remote reasoner can explicitly place caption embedding
on GPU 2. The disabled local reasoner then retains logical slot 3:

```bash
CVDS_REMOTE_CR2=true
CAPTION_EMBED_GPU_IDS=2
```

This uses devices 0, 1 and 2 for the three active model services. Starting the
local reasoner later requires a fourth GPU; its activation does not move the
existing model containers.

For an existing limited-GPU development setup, set `CVDS_GPU_PLACEMENT=count`
to retain Docker's previous count-based reservations. This mode can place all
models on GPU 0; it requires explicit model selection and sufficient shared
memory, and is not the full four-model deployment default. Count zero remains
available for CPU/test substitutes. Direct `docker compose -f
.../docker-compose.build.yml` also retains the underlying count configuration;
use the launcher for automatic placement.

The existing `gpu-placement.compose.yml` remains available as a deliberate
one-GPU-per-model custom overlay. Set `CVDS_GPU_PLACEMENT=count` when using it
or another hand-written placement overlay. For tensor parallelism, provide the
full `device_ids` list and matching count yourself; ensure the caption service
does not share one of the reasoner's devices. Never set both `count` and
`device_ids` in a reservation. Verify rendered reservations and actual
`nvidia-smi` memory use after startup.

### Port Configuration (Optional)

**Default Port Mappings:**

The CDS deployment uses the following host ports:

| Service | Host Port | Purpose |
|---------|-----------|---------|
| CDS API | 8888 | REST API endpoint |
| CE1 OSS | 9000 | Embedding service; container port 8000 |
| Milvus | 19530, 9091 | Vector database (gRPC + health/metrics) |
| LocalStack S3 | 4566 | S3-compatible storage |

**Changing Ports (if conflicts exist):**

If these ports conflict with existing services on your machine, you can customize them by editing `deploy/standalone/docker-compose.build.yml`:

```yaml
# Example: Change CDS API from port 8888 to 8889
services:
  visual-search:
    ports:
      - "8889:8888"  # Host:Container format
```

If you change a host port, update the URLs used by external clients. Container-to-container
URLs continue to use the internal service ports.

### Step 4: Install Dependencies

Install Python dependencies and set up the development environment using the following command:

```bash
make install
```

This command will perform the following steps:
- Create a Python virtual environment using UV.
- Install all Python dependencies with GPU support.
- Generate protobuf definitions for service communication.
- Set up the complete development environment.

The command should complete without errors. Look for messages about dependency installation and protobuf generation.

### Step 5: Prepare the CE1 Model

Download and verify the pinned CE1 snapshot before starting the stack:

```bash
make download-ce1-model
```

The default model directory is `$HOME/.cache/cosmos-embed1`. A writable
Hugging Face cache and, on an empty cache, access to configuration metadata may
still be required at startup; mounted weights alone do not guarantee offline
startup. See [CE1 setup](ce1-oss-deployment.md) for the model path, integrity
checks, cache and image configuration.

### Step 6: Validate Environment Configuration

Before proceeding, validate your environment configuration:

```bash
# Run the validation script
bash deploy/standalone/scripts/validate_env.sh
```

This script will perform the following checks:

- Verify that all required variables are set.
- Validate port numbers, URIs, and other settings.
- Provide helpful error messages if issues are found.

The script should complete with "Environment validation completed successfully." If validation fails, review the error messages and update your `.env` file accordingly, then run the validation script again.

(compose-build-images)=
### Step 7: Build and select the service images

Follow [Build the CDS images](build-images.md). Set the image variables in
`deploy/standalone/.env` to the local tags or to your registry references.
Run `deploy/standalone/compose.sh config --images` to inspect the selection.

### Step 8: Launch Services

Start the complete CDS stack with the following command:

```bash
deploy/standalone/compose.sh up -d
```

This command will perform the following steps:
- Start the  Milvus vector database with `etcd`.
- Launch the CE1 OSS PyTorch embedding service (GPU-accelerated).
- Start the CDS API service.
- Launch the LocalStack S3-compatible storage (automatically creates the `cosmos-test-bucket` S3 bucket).
- Wait for the services checked by the integration startup command.

Check the CE1 service logs if model initialization fails, and use `nvidia-smi` to verify
GPU access. Startup times vary with model availability and hardware.

#### Monitoring Startup

Use the following commands to monitor the startup process:

```bash
# View logs in real-time
deploy/standalone/compose.sh logs -f

# Or view specific service logs
docker compose -f deploy/standalone/docker-compose.build.yml logs -f cosmos-embed
```

<a id="enable-hosted-nims-for-query-conditioned-refinement"></a>

(compose-hosted-refinement)=
#### Enable hosted models for query-conditioned refinement

Refinement is disabled by default. The standard Compose startup does not run
the worker and cannot emit simulated rankings.

The refinement worker calls OpenAI-compatible model servers. Qwen3.5
performs rubric planning and final judging, while CR3 Nano performs video
evidence captioning. The main Compose file starts the shared CR3 server.
Run `deploy/standalone/qwen-refinement-compose.yml` on the dedicated Qwen host
or supply an existing compatible Qwen endpoint. Model weights stay in the
model-server containers.

See the [refinement guide](refinement-guide.md)
for the pinned model defaults, the CR3 Super option, health endpoints, and
migration from older NIM settings.

Configure endpoints reachable from the `refinement-worker` container in
`deploy/standalone/.env`:

```bash
REFINEMENT_RUNNER_MODE=hosted_openai

REFINEMENT_PLANNER_BASE_URL=https://qwen.example.com/v1
REFINEMENT_PLANNER_API_KEY=your-qwen-api-key
REFINEMENT_PLANNER_MODEL=qwen/qwen3.5-35b-a3b
REFINEMENT_PLANNER_REVISION=59d61f3ce65a6d9863b86d2e96597125219dc754

REFINEMENT_JUDGE_BASE_URL=https://qwen.example.com/v1
REFINEMENT_JUDGE_API_KEY=your-qwen-api-key
REFINEMENT_JUDGE_MODEL=qwen/qwen3.5-35b-a3b
REFINEMENT_JUDGE_REVISION=59d61f3ce65a6d9863b86d2e96597125219dc754

# Empty values inherit the shared Cosmos endpoint, model, and revision.
REFINEMENT_VLM_BASE_URL=
REFINEMENT_VLM_API_KEY=not-used
REFINEMENT_VLM_MODEL=
REFINEMENT_VLM_REVISION=

# Required fail-closed media policy. Narrow these to the credential source and
# bucket/prefix that contain the collection's videos.
REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST=local-env
REFINEMENT_MEDIA_S3_ALLOWLIST=s3://cosmos-test-bucket/

# Queue and database safety limits.
REFINEMENT_QUEUE_TTL_SECONDS=3600
REFINEMENT_MAX_QUEUED_JOBS=1000
REFINEMENT_MAX_QUEUED_JOBS_PER_COLLECTION=100
REFINEMENT_DB_POOL_MIN_SIZE=1
REFINEMENT_DB_POOL_MAX_SIZE=8

# Model request retry controls. Request retries address transient request failures;
# validation attempts reissue calls whose response fails semantic or structured
# output validation. Increasing either can improve completion reliability at
# the cost of longer job completion.
REFINEMENT_REQUEST_MAX_RETRIES=2
REFINEMENT_REQUEST_BACKOFF_SECONDS=1
REFINEMENT_RESPONSE_VALIDATION_ATTEMPTS=3
```

Each request carries a `model` field, so the configured model IDs must match
the served models. Empty VLM settings in this example inherit
`COSMOS_REASON_URL`, `COSMOS_REASON_MODEL`, and `COSMOS_REASON_REVISION` from
the shared CR3 service. Set explicit VLM values only for a separate evidence
server. Revision values are immutable provenance recorded with each accepted
job and must match the deployed model checkpoint.

For an intentionally unauthenticated internal model server, set the corresponding API
key to `not-used`. Plain HTTP is accepted only for local service DNS and NVIDIA
Colossus hosts; other deployments must use HTTPS. Then opt in to the hosted
refinement worker profile:

```bash
docker compose --env-file deploy/standalone/.env \
  -f deploy/standalone/docker-compose.build.yml --profile refinement-hosted up -d
```

Verify each configured base URL exposes `/v1/models` before submitting hosted
refinement jobs.

Use `GET /v1/refinements/health` for runner, storage, and queue readiness. The
low-cardinality Prometheus view is available at `GET /v1/refinements/metrics`.

For development-only lifecycle testing without provider calls, set
`REFINEMENT_RUNNER_MODE=simulated` and explicitly start the simulation profile:

```bash
docker compose -f deploy/standalone/docker-compose.build.yml \
  --profile refinement-dev up -d
```

### Step 9: Verify Deployment (Optional)

Once all services are running, you can optionally verify each component service manually:

```bash
# Check service health
curl http://localhost:8888/health

# Expected response: "OK"

# Check CE1 OSS readiness
curl http://localhost:9000/v1/health/ready

# Expected response: {"status":"ready"}

# List available embedding pipelines
curl http://localhost:8888/v1/pipelines

# Expected response: JSON list of available pipelines

```

All health checks should return successful responses. If any service fails, refer to the [Troubleshooting section](#troubleshooting).

### Step 10: Install and Configure the CDS CLI

Install the CDS command-line interface for data ingestion and management.

**Note**: This step is required for the commands in the [Testing the Deployment](#testing-the-deployment) section below.

```bash
# Install CDS CLI
make install-cds-cli

# Activate the virtual environment
source .venv/bin/activate

# Verify CLI installation
cds --help

# Configure CLI to connect to local deployment
cds config set
# When prompted, enter: http://localhost:8888

# Verify configuration
cds pipelines list
```


## Accessing the Services

### API Documentation

Interactive API documentation is available at the following URL:

```bash
http://localhost:8888/v1/docs
```

The live documentation reflects the running service and supports interactive
request testing. For usage examples, see the [API User Guide](api-user-guide.md).

## Testing the Deployment

### Quick Verification Test

Check that the service responds after model initialization.

```sh
deploy/standalone/compose.sh ps
curl --fail http://localhost:8888/v1/health
```

### Ingest Sample Data

Test data ingestion with a small sample dataset:

```bash
# Ingest 100 videos from MSR-VTT dataset for testing
make ingest-msrvtt-small
```

This command ingests a small subset of videos for quick testing using the following steps:

1. Download videos from the dataset
2. Upload to LocalStack S3 storage
3. Process videos through the embedding pipeline
4. Index embeddings in Milvus

The ingestion process will take 5-10 minutes for 100 videos, depending on your system.

Use the following command for a more comprehensive test with the full dataset:

```bash
make ingest-msrvtt
```

### Verify Data Ingestion

After ingestion completes, validate the data using the following commands:

```bash
# List collections (should show the newly created collection)
curl http://localhost:8888/v1/collections

# Or use the CLI
cds collections list

# Perform a test search
cds search --collection-ids <collection-id> \
  --text-query "person walking" \
  --top-k 5
```

## Managing the Deployment

### Data Persistence

Compose uses named volumes for services including Milvus and PostgreSQL.
Persistence depends on the selected backend and storage configuration. Keep
the volumes and back up the associated media and metadata according to the
[vector database guide](vector-database-deployment.md). The default LocalStack
service has no persistent data volume; do not rely on it to retain objects
when its container is recreated.

### Stopping and Restarting Services

To stop and start the existing containers:

```bash
deploy/standalone/compose.sh stop
deploy/standalone/compose.sh start
```

To apply configuration changes, use `deploy/standalone/compose.sh up -d --remove-orphans`.
This recreates affected containers and retains their named volumes.

The integration cleanup commands `deploy/standalone/compose.sh down` and
`deploy/standalone/compose.sh down --volumes` remove volumes; use them only when intentionally
discarding the corresponding local data. `test-integration-clean` also prunes
unused Docker resources.

### Advanced Management

For detailed service management, including viewing logs, restarting individual services, and advanced configuration options, refer to the [CDS User Guide](user-guide.md).

## Service Endpoints Reference

| Service | Endpoint | Purpose |
|---------|----------|---------|
| CDS API | http://localhost:8888 | REST API for search operations |
| API Documentation | http://localhost:8888/v1/docs | Interactive API documentation |
| CE1 OSS container | http://localhost:9000<br/>(internal: `cosmos-embed:8000`) | Embedding service (container: `cosmos-embed`) |
| Milvus Database | localhost:19530 (gRPC)<br/>http://localhost:9091 (health/metrics) | Vector database |
| LocalStack S3 | http://localhost:4566 | S3-compatible storage (internal) |

## Troubleshooting

If you encounter issues during deployment or operation, refer to the [Docker Compose Troubleshooting Guide](troubleshooting-docker-compose.md) for detailed solutions to common problems.

## Next Steps

After deploying CDS, use the [API User Guide](api-user-guide.md) to create a
collection, ingest data and search, or the [CLI User Guide](cli-user-guide.md)
for supported command-line workflows.
