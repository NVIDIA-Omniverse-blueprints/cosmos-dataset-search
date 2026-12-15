# Multi-embedding microservice deployment

The text branch uses Nemotron caption embeddings and the synthetic-video branch
uses pyramidal CE1. Search, reasoning and ranking defaults are described in the
[API guide](adaptive-search.md).

## Application and service prerequisites

The application image must include the Nemotron caption provider and the
`cosmos_pyramidal_video_search_milvus` pipeline. Deploy their compatible embedding
services and aligned indices before enabling multi-embedding; configuration alone
does not install missing provider or ingestion code.

| Role | Microservice | Contract |
|---|---|---|
| Caption vectors | vLLM Nemotron-3-Embed-8B-BF16 deployment | `POST /v2/embed`, `cohere_v2`, query/document input types, 4096 dimensions; `GET /health` |
| Visual vectors | CE1 PyTorch/Hugging Face service from `release/ce1-oss-v2.0` | Existing `POST /v1/embeddings` video/frame API; 256 dimensions |
| Evidence and text scoring | Scoped vLLM package: Nano, Super or Nemotron Omni × Qwen3.5 or Qwen3.8 | `/v1/chat/completions`; explicit served model IDs |
| Synthetic video | Separately provisioned vLLM-Omni Cosmos generator | Form POST `/v1/videos/sync`, raw MP4 response |

Use a Nemotron embedding server supporting the contract above; do not send its
requests to the OpenAI `/v1/embeddings` endpoint. The legacy `*_NIM_*` application
keys below remain API compatibility names and can address OSS services.

Create two aligned indexes over the same full-video corpus. The request collection
contains one caption vector per video, embedded with Nemotron. The video collection
uses `cosmos_pyramidal_video_search_milvus` and seven temporal windows with
the same upload document IDs on both sides. Caption `source_id` and pyramidal
`parent_clip_id`/`source_id` must refer to that upload identity; descriptive
`clip_id`/`video_id` aliases do not redefine it. Preserve original full-video MP4
media on both branches.
Re-embed caption data when changing providers. Rebuild/validate the CE1 index when
changing checkpoint or preprocessing; matching dimensions do not prove compatibility.

## Validate the application image first

Before enabling this configuration, check the application image without inference
or service access:

```sh
docker run --rm --network=none --entrypoint python \
  -e CAPTION_EMBED_PROVIDER=nemotron3 "$ADAPTIVE_IMAGE" \
  -m src.visual_search.hybrid.multi_embedding
```

This checks the selected Nemotron provider and installed pyramidal pipeline.
It does not verify index contents, model availability, or all ingestion behavior.
Both API and worker repeat the prerequisite check before loading pipelines when
`ADAPTIVE_MULTI_EMBEDDING_ENABLED=true`. The check uses `PIPELINES_DIR`, with the
same default (`src/visual_search/pipelines`) and working-directory-relative path
resolution as the pipeline loader. If using a custom directory, pass the same
`PIPELINES_DIR` and template mounts to the preflight container and application.
An incomplete image fails with a message naming the missing prerequisites, rather
than attempting to load an absent pipeline file.

### Startup validation and request admission

`ADAPTIVE_MULTI_EMBEDDING_ENABLED` controls startup prerequisite validation only.
Setting it to `false` (the default) skips that startup check; it does not disable
multi-embedding requests. The request's `multi_embedding` field selects this path,
and the worker validates the provider and collection pipelines during execution.
With valid prerequisites and configuration, requests can succeed even when the
startup-check flag is false; otherwise they can be accepted and fail in the worker.

The Helm `multiEmbedding.enabled` option adds the deployment configuration and
sets this startup-check flag. It is not an API admission switch. Job retries and
replays retain their original idempotency behavior.

## Compose

Start from `.env.adaptive.example`. Replace its `ALLOWED_PIPELINES` and
`COSMOS_EMBED_NIM_URI` with the settings from
`.env.adaptive-multi-embedding.example`, and add the remaining caption settings.
Replace both service roots with addresses reachable from the API and worker.
Keep one definition per key in the final `.env.adaptive` file.

Use the normal `adaptive-api.compose.yml`, optionally adding
`adaptive-models.compose.yml` for Nano/Qwen. Both application containers read the
same env file. Model services, Milvus, PostgreSQL and indexed media are provisioned
separately; a Compose service name resolves only on a shared Docker network.

This multi-embedding recipe uses the Milvus pyramidal pipeline described above.
LanceDB reuse for adaptive search is limited to the
[single-host Compose recipe](adaptive-search-deployment.md#use-an-existing-lancedb-installation)
in this release. The Helm recipe below continues to use Milvus; it does not
configure shared or distributed LanceDB storage.

## Helm

After the image preflight passes, set `ADAPTIVE_IMAGE` to the full CDS image reference you [built and pushed](build-images.md). From the repository root, use the [adaptive chart](../../infra/blueprint/bringup/adaptive-search) with the configuration Secret and the prerequisites below. For a private registry, create `cds-registry` in the adaptive namespace.

```sh
helm upgrade --install adaptive-search infra/blueprint/bringup/adaptive-search \
  --namespace adaptive-search \
  --set-string image="$ADAPTIVE_IMAGE" --set existingSecret=adaptive-settings \
  --set-string 'imagePullSecrets[0]=cds-registry' \
  -f infra/blueprint/bringup/adaptive-search/values-multi-embedding.yaml \
  --set multiEmbedding.prerequisitesIncluded=true \
  --set-string multiEmbedding.captionBaseUrl=http://nemotron-caption-embed:8000 \
  --set-string multiEmbedding.videoBaseUrl=http://cosmos-embed-oss:8000
```

The chart deliberately fails rendering without `multiEmbedding.prerequisitesIncluded=true`.
That acknowledgment does not install dependencies or replace the image preflight.
Use fully qualified service names across namespaces. The opt-in adds both allowed
pipelines and supplies the same Nemotron/CE1 settings to API and worker. The chart
rejects empty roots and conflicting `env` overrides for managed retrieval settings.
Optional caption endpoint authentication belongs in the existing Secret as
`CAPTION_EMBED_NIM_API_KEY`. No NGC key is needed for these OSS model services.

## Checks and bounded acceptance

Run `check-adaptive-network.py --dependencies-only` from the actual worker network.
It checks retrieval/database TCP reachability and Nemotron `/health` without
inference. This does not establish index provenance, readiness, or retrieval quality.

Submit the full-video caption collection ID in the URL and the pyramidal collection
ID in the body:

```json
{
  "query": "Ego vehicle turns left at an intersection.",
  "multi_embedding": {"video_collection_id": "YOUR_PYRAMIDAL_COLLECTION_ID"}
}
```

After both indexes and models are ready, run the two/three-query integration smoke:

```sh
python scripts/evals/adaptive_retrieval/acceptance.py \
  --api-url http://127.0.0.1:8889 \
  --collection "$CAPTION_COLLECTION_ID" \
  --video-collection "$PYRAMIDAL_COLLECTION_ID" \
  --output /data/adaptive-acceptance/multi-embedding-oss
```

This targets the default adaptive Compose host port. For the
[scoped Helm port-forward](adaptive-search-deployment.md#scoped-helm--eks), use
`--api-url http://127.0.0.1:8888`. If you customize `ADAPTIVE_API_PORT` or the
port-forward, pass that host URL explicitly; the CLI does not read
`ADAPTIVE_API_PORT`.

The CLI freezes both collection IDs with its operation keys, checks returned branch
receipts and ten distinct clips per branch, and rejects reuse with a different
video collection before submission. Reuse the output directory to resume an
uncertain run. Omitting `--video-collection` retains single-collection acceptance.

Local tests cover configuration, routing, replay and receipt checks. Live combined
acceptance against OSS Nemotron, pyramidal CE1, Nano/Qwen and the final application
image remains required; configuration checks alone do not establish runtime compatibility or quality.
