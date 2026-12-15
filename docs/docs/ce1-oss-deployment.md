# CE1 OSS Deployment

Prepare the customer images using the [build and registry guide](build-images.md).

CE1 runs in its own PyTorch container. CDS calls the existing
`/v1/embeddings` API with model alias `nvidia/cosmos-embed1`; embeddings remain
256-dimensional. Readiness is `/v1/health/ready` and liveness is
`/v1/health/live`. Configure additional model services and vector storage
for the search and curation features you enable.

## Dependencies and distribution

The CE1 dependency manifest and lock are under
`docker/services/cosmos-embed-oss/`. CE1 and CDS pin Transformers 5.24.1 in independent dependency locks. CE1 uses CUDA 12.6 PyTorch. Both images use separate build stages and omit `uv`
from the final runtime. The CDS runtime omits compilers; CE1 retains the
compiler and Python headers required by its default `torch.compile` warmup.

Neither service installs the Decord or PyAV wheels. CE1 decodes video using
NVDEC and validates media using the distribution's `ffprobe`. PyAV is available
only through the optional offline benchmark dependencies. Distribution FFmpeg
libraries are still present: this change does not remove every media library.

For the pinned model’s Transformers compatibility adapter and dependency details, see
[`docker/services/cosmos-embed-oss/README.md`](../../docker/services/cosmos-embed-oss/README.md).
Dependency regression tests are not a replacement for scans of newly built
images. `LICENSE`, `ACKNOWLEDGEMENTS.txt` and `OSS_SOURCES.txt`
continue to govern and describe distribution. The term "OSS container" names
the implementation; it does not change those license terms.

(ce1-compose-setup)=
## Local Compose

Copy and configure `deploy/standalone/.env.example` as
`deploy/standalone/.env`, then prepare the model before starting Compose:

```bash
make download-ce1-model
```

This downloads `nvidia/Cosmos-Embed1-224p` at revision
`787e0b996f5260a71ad474a283c90539a2e12986` to
`COSMOS_EMBED_MODEL_HOST_PATH` (default `$HOME/.cache/cosmos-embed1`). The
container verifies the application-owned checksum manifest before loading
custom model code. An incomplete or modified snapshot fails startup.
The downloader, Compose validator and PVC seeder use the same manifest and
verify every required file's hash. The downloader repairs invalid snapshots
using a temporary sibling directory, preserving the old snapshot if download
or verification fails; allow disk space for both snapshots during repair.

The model snapshot's custom code can still fetch BERT configuration metadata
on the first start with an empty Hugging Face cache. Mounted weights and
`COSMOS_EMBED_LOCAL_FILES_ONLY=true` do not guarantee offline startup. Retain
the writable Hugging Face cache, and validate a prepopulated cache before
using a deployment without outbound access. Compose uses a named cache volume;
the default Helm cache uses `emptyDir` and is reset when the pod is replaced.
Compose keeps both Hugging Face hub-cache aliases nonempty and defaults them to
`HF_HOME/hub`. A custom `HF_HOME` moves the shared runtime/cache-initializer
mount together. If a hub-cache alias points outside `HF_HOME`, provide a
writable mount at that path and expose the same cache to the validator.

Build the CE1 image and configure Compose to use the same tag:

```bash
CE1_IMAGE_TAG=$(git rev-parse --short HEAD)
make build-cosmos-embed-oss-pytorch IMAGE_TAG="$CE1_IMAGE_TAG"
export COSMOS_EMBED_IMAGE="cosmos-embed1-oss:$CE1_IMAGE_TAG"
```

Before starting the stack, [build the remaining CDS images](build-images.md)
and configure the other service images in `.env`. Then run:

```bash
deploy/standalone/compose.sh up -d
```

The default CE1 local tag expects a prior local build; it is not a published
image. The optional `docker-compose.ce1-oss-hf.yml` overlay
enables a pinned Hugging Face download with an operator-provided token.

`COSMOS_EMBED_URI` selects the CDS client endpoint. The existing
`COSMOS_EMBED_NIM_URI` setting remains a supported fallback. Existing
Compose configuration continues to work with that fallback.

## Request limits and GPU decoding

CE1 admits at most `COSMOS_EMBED_MAX_INFLIGHT_REQUESTS=4` embedding requests
before reading their bodies. The slot remains occupied through inference and
response delivery; excess requests receive HTTP 503 with `Retry-After`.
`COSMOS_EMBED_MAX_CONNECTIONS=32` also caps handler threads, including clients
that have not finished sending headers. Socket inactivity and the entire request-header phase are limited by
`COSMOS_EMBED_HTTP_TIMEOUT_SECONDS=30`; the entire body must arrive within
`COSMOS_EMBED_BODY_TIMEOUT_SECONDS=60`, even when bytes arrive slowly.
The existing `COSMOS_EMBED_MAX_REQUEST_BYTES` default is 128 MiB per request.
These positive integer settings can be adjusted to the deployment's memory
budget and upload speed.

`COSMOS_EMBED_IMAGE_DECODER_CPU_THREADS=4` controls nvImageCodec's CPU worker
limit. Video probing and NVDEC use the same fixed 4096 by 2160 maximum to bound
decoder allocation and accepted input dimensions. This is the service's tested
safety envelope, rather than a claim about every GPU's hardware capability.
Invalid media returns 422; temporary resource or probe unavailability returns
503; unexpected backend failures return 500.

## Helm

The Blueprint uses the [CE1 chart](../../infra/blueprint/bringup/cosmos-embed) at `infra/blueprint/bringup/cosmos-embed` and retains the
dedicated `cosmos-embed-gpu` node pool. Supply a published image repository and
immutable tag through `COSMOS_EMBED_OSS_IMAGE_REPOSITORY` and
`COSMOS_EMBED_OSS_IMAGE_TAG`. Resolve its registry digest before rollout.

From the repository root, use [the model seeder](../../infra/blueprint/bringup/seed_ce1_oss_model.sh) before installing CE1. The [EKS installation](aws-eks-deployment.md#step-6-deploy-kubernetes-services) shows how to read the pinned revision and seed the PVC. Set `image.repository`, `image.tag` and `extraVolumes.ce1-oss-model.persistentVolumeClaim.claimName` when rendering the chart. See the [image override example](build-images.md#render-the-image-selections).

## Import policy

CDS now validates remote text and S3 Parquet import destinations before reading
them or replacing documents. Configure private object storage through the
operator settings in [Text and Parquet import destinations](import-url-security.md).
The default Compose LocalStack origin is explicitly configured as trusted.

Classifier responses retain the deprecated `model` field as an empty string;
filtering uses the returned numeric `weights`. Old payloads containing only a
serialized classifier model must be regenerated through the training API.
