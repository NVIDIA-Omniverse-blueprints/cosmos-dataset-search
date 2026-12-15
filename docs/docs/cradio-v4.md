# C-RADIO v4 image search

The default `cradio_simple_v4_image_search_milvus` and
`cradio_pyramid_v4_image_search_milvus` pipelines add text-to-image and
image-to-image search using `nvidia/C-RADIOv4-H` with its `siglip2-g` adaptor.
They use normalized 1536-dimensional vectors and a separate model service
whose source, container build and integration all live in this CVDS repository.
The simple pipeline stores one vector per image. The pyramid pipeline stores
35 patches using `[[1,1],[3,3],[5,5]]`; search groups by `image_id` so results
represent distinct images. `GET /v1/pipelines` lists the enabled pipelines and
their rendered component graphs for API clients.

The build downloads upstream RADIO code. Its license limits use by parties other than NVIDIA and its affiliates to non-commercial research or evaluation. The model weights have separate terms. Review the [component licenses](component-licenses.md) before deploying this service.

## Shared pipelines and model selection

The base and AV profiles share the simple and pyramid pipeline templates. Select the model when creating the collection. The base pipelines use 1536-dimensional vectors. The two optional fine-tuned pipelines use 512-dimensional vectors and the published AV checkpoint by default. Ingestion and search validate the same model, adaptor and revisions.

When migrating a v3 installation, replace the old IDs in any custom `ALLOWED_PIPELINES` list with the v4 IDs above. Create fresh v4 collections and re-ingest the original images. The previous v3 collections contain 1024-dimensional vectors in a different embedding space. Keep those collections and backups until you verify the v4 results. A tag change or collection rename cannot convert existing vectors.

## Model contract

- Served model: `nvidia/c-radio-v4-h`; adaptor: `siglip2-g`.
- C-RADIOv4-H weights revision: `0057b339059c0b9e1b4ba996f975410ebbfdfcc8`.
- Text model: `google/siglip2-giant-opt-patch16-384`, revision
  `a713301b217d38485fb2204c808367d10bc3cc40`.
- `POST /v1/embeddings`; readiness: `/v1/health/ready`.
- Image preprocessing uses aspect-preserving RGB resize aligned to 16 pixels;
  default maximum pixel count is 262144.

CVDS sends explicit model and adaptor values. It requires the response to
declare the matching model, adaptor, model and text revisions, and dimension.
It rejects missing/reordered results, invalid pyramid coordinates, wrong
dimensions, nonfinite values and vectors whose norm differs from one by more
than 0.001. Model loading and inference live in `src/models/cradio_v4`, outside
the Search API process.

## Build the v4 runtime

Use `make build-cradio-v4` from the repository root and follow the [image build and registry guide](build-images.md) to tag and push your build.

## Enable locally

Set `CRADIO_V4_NIM_IMAGE` in `deploy/standalone/.env` to the local `cvds-cradio-v4:2.0.0` image or its full registry reference. The standard Compose stack starts `cradio-v4-nim` and configures the API endpoint. From the repository root:

```bash
deploy/standalone/compose.sh config --images
deploy/standalone/compose.sh up -d
```

Existing scripts can still run `./compose.sh -f cradio-v4-compose.yml up -d` from `deploy/standalone`.
Both commands start the same v4 service with `restart: unless-stopped`. If you set `ALLOWED_PIPELINES`, the base command uses your list as supplied. The compatibility overlay also enables simple and pyramid v4 image search.

## Deploy with Helm

Set `CRADIO_V4_NIM_IMAGE` in the EKS bring-up environment to the image in your registry. Bring-up installs the [v4 chart](../../infra/blueprint/bringup/cradio-v4-nim) from `infra/blueprint/bringup/cradio-v4-nim`. Its top-level `image` value takes the full registry reference including the tag. The [Helm install and rollout example](build-images.md#install-and-verify) shows the exact command and how to check the deployed image. When upgrading an existing cluster, retire the old v3 model deployment before reusing its GPU node. Preserve the collection data for migration.

## Create and use a v4 collection

```json
{"pipeline":"cradio_simple_v4_image_search_milvus","name":"C-RADIO v4 fixture"}
```

POST this body to `/v1/collections`. Each collection owns its vector index;
the collection's immutable pipeline binds ingestion and queries to the same
model. The server stores model, adaptor, revisions, dimension and pipeline in
`init_params.embedding_provenance`. Documents receive matching provenance
metadata. Collections with absent or incompatible provenance are rejected.
Create a fresh collection for each embedding-space revision.
The pyramid pipeline automatically adds the static `image_id` field needed
for native result grouping. V4 collections require dynamic metadata so their
embedding provenance is retained.

Upload image media through `/v1/collections/{id}/documents`, then submit text
or image queries to `/v1/collections/{id}/search` using the existing API schema.
Precomputed document vectors, Parquet vector imports and raw query vectors are
rejected for v4 because their model origin cannot be verified. This includes
exported linear-probe vectors; use text or image queries with these pipelines.

## Validation

For an authorized disposable deployment with the real v4 service running:

```bash
python3 scripts/smoke_cradio_v4.py \
  --profile base \
  --api http://127.0.0.1:18885/v1 \
  --model-api http://127.0.0.1:18884/v1 \
  --output outputs/cradio-v4/smoke.json \
  --cleanup-on-success
```

This creates two uniquely named collections, uploads a two-image synthetic
fixture, and checks direct model contracts, simple/pyramid ingestion,
text/image retrieval, vector counts and incompatible-input rejection. It uses
the backend's automatic pyramid schema. The JSON records collection IDs,
provenance, vector counts, timings and cleanup URLs; its parent directory is
created automatically. These checks establish operation, not retrieval quality.
Use `--profile av` against the AV model and its two fine-tuned pipelines to
check the pinned 512D profile with the same API lifecycle.

With `--cleanup-on-success`, only this run's two collections are deleted after
all checks pass, retaining their evidence in the report. Without the flag, or
after a failure, inspect the recorded collections and issue `DELETE` to each
report entry's `cleanup_url` when finished. The script does not deploy or stop
services and does not alter existing collections.

## Hugging Face AV fine-tuned model

The existing `cradio_simple_v4_finetuned_image_search_milvus` and
`cradio_pyramid_v4_finetuned_image_search_milvus` IDs use the published
`nvidia/C-RADIOv4-H-AV` model by default. Its immutable revision is
`2d825817ef75b12d7f20e44fa21b555cca94d63c`. The image build downloads
`c-radio_v4-h_half_av.pth.tar` and `c-radio_v4-h_half_av-eigenvectors.npy`, checking
their sizes and SHA256 digests from `src/models/cradio_v4/model-manifest.json`.
The service serves `nvidia/c-radio-v4-h-av` with normalized 512D vectors and
runs offline after the build. No local bundle or weights mount is required.

Set `CRADIO_V4_FINETUNED_NIM_IMAGE` to the verified image from a build containing
this profile. From `deploy/standalone`:

```bash
./compose.sh -f cradio-v4-finetuned-compose.yml config
./compose.sh -f cradio-v4-finetuned-compose.yml up -d
```

This overlay selects `MODEL_VERSION=c-radio_v4-h-av`, sets the model endpoint
on the backend, and enables the two fine-tuned pipeline IDs. For an externally
managed service, configure `CRADIO_V4_FINETUNED_NIM_URI` and
`CRADIO_V4_FINETUNED_MAX_PIXELS` and enable those IDs in `ALLOWED_PIPELINES`.
Leave `CRADIO_V4_FINETUNED_MANIFEST` unset to select the pinned HF identity.
An explicit manifest remains an override for the local workflow below.
Create new collections when moving from local assets to the published profile;
existing collections keep their original identity and reject a mismatch.

The published profile preserves the CVDS/DataScout-style preprocessing and PCA
recipe below. The HF model card's example uses a square 384x384 bicubic resize;
this source change does not change CVDS resizing or establish retrieval parity
with that example.

## Optional local fine-tuned model

The local fine-tuned override uses the same two selectable pipelines:
`cradio_simple_v4_finetuned_image_search_milvus` and
`cradio_pyramid_v4_finetuned_image_search_milvus`. It uses
`nvidia/c-radio-v4-h-cds-av-ft-local` with the `siglip2-g` adaptor and normalized
512-dimensional text/image vectors. The base v4 profile remains
1536-dimensional. Create separate collections for the local profile and for
each checkpoint/PCA revision. Existing v3 and public v4 collections retain
their original embedding spaces.

The local recipe `cds-av-ft-pca512-min384-v1` folds the matching PCA matrix's
transpose into both image and text head weights and biases in FP32, keeps the
first 512 output dimensions, then L2-normalizes the result. Image and patch
preprocessing preserves aspect ratio and aligns dimensions to 16 pixels, with
a minimum short edge of 384. That minimum can exceed the configured 262144
pixel preprocessing budget. The local profile separately limits each final
model input to 1,048,576 pixels, checked before allocating the enlarged tensor
or running the model. Inputs that exceed it return HTTP 400 `IMAGE_TOO_LARGE`;
ordinary 384×768 inputs remain valid. This per-image admission limit does not
guarantee sufficient GPU memory for every batch. Images or pyramid patches
smaller than 16 pixels along either axis are rejected.

Prepare the authorized checkpoint and its matching PCA file locally. The
owner's published PCA filename is
`c-radio_v4-h_half-cds-av-ft-eigenvectors.npy`; the helper stages it as
`eigenvectors.npy` in the bundle.
From the CVDS repository root:

```bash
python3 scripts/prepare_cradio_v4_local.py \
  --checkpoint /absolute/downloads/c-radio_v4-h_half-cds-av-ft.pth.tar \
  --eigenvectors /absolute/downloads/c-radio_v4-h_half-cds-av-ft-eigenvectors.npy \
  --output-dir /absolute/model-bundles/cradio-v4-finetuned
```

The bundle contains `local-model.json`,
`c-radio_v4-h_half-cds-av-ft.pth.tar` and `eigenvectors.npy`. Its receipt records
file sizes and SHA256 hashes. A composite `local-sha256:` model revision binds
both asset hashes and the recipe. These hashes identify the locally supplied
files; they do not authenticate the publisher or prove that the PCA matrix
belongs to the checkpoint. Obtain the pair from the model owner.

Omitting `--eigenvectors` stages an incomplete checkpoint bundle. An incomplete
bundle cannot serve the 512-dimensional profile; both the backend and model
service reject it. There is no fallback to a different projection or public
checkpoint. The helper reports `INCOMPLETE` while successfully staging the
checkpoint; rerun it with the matching PCA file to complete the same bundle.
It refuses to overwrite different existing assets. Keep the local binary
assets outside the repository, image build
context. The preparation helper does not publish them.

Use a newly built and verified CVDS runtime image that supports this local
profile; earlier public-v4 images do not contain it. Set
`CRADIO_V4_FINETUNED_NIM_IMAGE` to that image's immutable reference and
`CRADIO_V4_LOCAL_ASSETS` to the absolute bundle directory. Ensure UID/GID 10001
can read the bundle. From `deploy/standalone`, render the optional overlay:

```bash
export CRADIO_V4_LOCAL_ASSETS=/absolute/model-bundles/cradio-v4-finetuned
./compose.sh -f cradio-v4-finetuned-local-compose.yml config
```

After checking the rendered configuration in an isolated local stack, use the
same overlay with `up -d`. The `cradio-v4-finetuned-nim` service mounts the
bundle read-only at `/opt/cradio/local-assets` and selects
`MODEL_VERSION=c-radio_v4-h-cds-av-ft-local`. The backend mounts only the
receipt, read-only at `/opt/cradio-local/local-model.json`; it receives
`CRADIO_V4_FINETUNED_MANIFEST`, `CRADIO_V4_FINETUNED_NIM_URI` and
`CRADIO_V4_FINETUNED_MAX_PIXELS`. The model service checks the actual asset
bytes, while the backend checks the same receipt-derived identity in service
responses and collection/document provenance. Select GPU allocation separately
with `CRADIO_V4_FINETUNED_NIM_GPUS`.

The overlay adds both AV pipeline IDs to the configured allowlist and starts a second model service. Supply both image variables and reserve capacity for both services.

Setting `VECTOR_DB_BACKEND=lancedb`
uses the existing shared storage binding and Compose wrapper; the pipeline IDs
retain their `_milvus` suffix. Local fine-tuned pipelines retain the same
raw-vector rejection and collection/document provenance protections as public
v4.

Real fine-tuned inference has not been validated with the intended checkpoint
and matching PCA file. A staged checkpoint, rendered Compose configuration or
passing synthetic tests does not establish runtime readiness. Once both files
are available, record the composite revision, image digest, actual GPU
text/image/simple/pyramid results and ingestion/search evidence before claiming
the profile is ready.
