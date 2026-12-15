# NVIDIA Cosmos Dataset Search 2.0.0

CDS 2.0 extends the text-to-video and video-to-video search available in 1.2.0. You can now find a short action within a clip, search still images by text or example image, combine caption and visual matches, and save selected results for downstream use. These workflows are available through the CDS API.

## Search and ranking

- **Find a moment in a long clip.** Pyramidal Cosmos Embed1 indexes a whole video and shorter windows at configurable resolutions. A search returns each parent clip once and identifies its best-matching window. For synchronized multicamera footage, you can specify the relevant views or let the camera advisor weight them for the query. Results identify the selected camera. [Pyramidal video search](../guides/pyramidal-video-search.md) · [Multicamera search](../guides/multicamera.md)
- **Search images with C-Radio v4.** Use text or an example image to search whole-image embeddings. The pyramid pipeline also matches regions and groups the results by source image. The service includes a base profile and an optional AV fine-tuned profile. [C-Radio v4 guide](../docs/cradio-v4.md)
- **Combine what a clip shows with what its caption says.** Search captions by keyword, phrase or semantic similarity. Intersect caption and visual matches when both signals are required, or use reciprocal rank fusion to combine their ranked lists. Nemotron is the default caption embedding provider. The optional Qwen3 profile uses the same pinned public vLLM image. Re-embed captions when switching providers. [Search and filtering](../guides/search-and-filtering.md) · [Caption collection ownership](../docs/caption-collection-ownership.md) · [Compose configuration](../docs/docker-compose-deployment.md#caption-embedding-provider-and-existing-collections)
- **Rerank an existing result set.** Submit a refinement job after the initial search. The visual reranker assesses clip evidence against the query. For datasets with timestamped event descriptions, the event reranker scores those descriptions and returns the supporting events and times without decoding the video again. Multicamera refinement can use synchronized views from the same parent clip. [Visual refinement](../guides/refinement-guide.md) · [Event reranking](../event-reranking.md)
- **Run adaptive search for a complex query.** A background job retrieves real clips using both the original text and a generated example video, combines the candidates, and judges them against a query-specific rubric. Clients can retry a submission with the same idempotency key, poll progress, and inspect the final ranking and stopping reason. Of the two job types, only refinement jobs support cancellation. An optional configuration pairs a Nemotron caption collection with a pyramidal CE1 video collection using matching clip IDs. The combined deployment still requires end-to-end validation on the target system. [Adaptive search](../docs/adaptive-search.md) · [Multi-embedding setup](../docs/adaptive-search-multi-embedding-oss.md)

## Curation and storage

- **Keep and reuse review decisions.** Save selected documents to a project and export them as CSV. Apply labels to individual clips, time intervals or a batch of search results. Train and save a collection classifier from labeled examples, use it in later searches, or export its coefficients as JSON. [Versioned API schema](../api_reference/openapi_schema_cds.json)
- **Update metadata without re-embedding media.** Submit a Parquet metadata update for existing document IDs on Milvus or LanceDB. A dry run validates the input, and durable job status and checkpointed retries let you follow a large update. Omitted fields and existing vectors are preserved. [Metadata updates](../metadata-updates.md)
- **Choose embedded or distributed vector storage.** Milvus remains the default. The new LanceDB option runs inside the API on a single host with persistent disk. It removes the separate vector database service while retaining PostgreSQL for captions, annotations and jobs. Changing backends requires migrating or reindexing your data. [Backend selection, backup and migration](../docs/vector-database-deployment.md)

## Source and component licenses

This release provides source and build recipes. The default C-RADIO v4 service downloads RADIO code that upstream licenses for non-commercial research or evaluation by parties other than NVIDIA and its affiliates. Model weights and FFmpeg carry separate terms. [Component licenses](../docs/component-licenses.md)

## Deploying and upgrading

1. Fetch the source and notices with Git LFS, then build the four service images on Linux x86-64 with `make build-docker`. This builds CDS, CE1 OSS, C-Radio v4 and PostgreSQL with `pg_textsearch`. The API and search workers share the CDS image. Compose can use local tags. For Kubernetes, push the four images to your registry and set the image values in the Helm charts under `infra/blueprint/bringup/`. [Build targets, registry example and Helm values](../docs/build-images.md) · [Compose deployment](../docs/docker-compose-deployment.md) · [EKS deployment](../docs/aws-eks-deployment.md)
2. Select the GPUs for the model services you enable. The Compose launcher can assign devices automatically or accept explicit device IDs. Refinement and adaptive search have additional model and worker requirements. [Compose GPU placement](../docs/docker-compose-deployment.md#gpu-placement-on-multi-gpu-hosts) · [Adaptive deployment](../docs/adaptive-search-deployment.md)
3. Check index settings before creating collections. New Milvus collections created with CLI defaults use the automatic index. To keep the previous `GPU_CAGRA` behavior, specify it at creation. If migrating from a C-Radio v3 preview, create v4 collections and re-ingest the images. The embedding spaces differ. [CLI index configuration](../docs/cli-user-guide.md#preserve-the-previous-milvus-gpu-configuration) · [C-Radio migration](../docs/cradio-v4.md#shared-pipelines-and-model-selection)

## Collection creation ID compatibility

`POST /v1/collections?id=<hyphenated UUID>` now returns HTTP 422. Custom
collection IDs must contain 1–64 ASCII letters, digits, or underscores and start
with a letter or underscore (`[A-Za-z_][A-Za-z0-9_]{0,63}`). Invalid custom IDs
are rejected before collection creation and are never rewritten.

Update scripts to omit the `id` query parameter and use the ID returned by the
API, or supply a conforming custom ID such as
`collection_489bc0b8_3c57_4d64_9a9d_3b0fd87d2db9`. Omitting `id` preserves the
existing generated-ID behavior. Existing stored collection IDs are unchanged;
continue using their exact IDs for subsequent requests.

## Document response compatibility

Document, search, and refinement responses now return the document's stored
dataset association as the top-level `dataset_id` field. A missing, empty, or
non-string stored association returns `null`.

All top-level metadata keys beginning with `_` are omitted from these responses,
including customer-defined keys. This also applies to camera-view metadata.
Nested metadata keys are preserved. Stored and uploaded metadata are unchanged;
asset signing and ranking continue to use the internal fields.

Clients that read `metadata._dataset_id` should read `dataset_id` instead. Use
the public `score` field for the final ranking score. Customer metadata intended
for display should use top-level keys without a leading underscore or nested
JSON keys.
