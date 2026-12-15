# REST API Overview

The CDS REST API provides collection and dataset management, ingestion, multimodal search, caption search, refinement jobs, adaptive search, projects, annotations and classifiers.

## Interactive Documentation

When the CDS service is running, you can access the interactive API documentation:

- **Interactive API documentation**: `http://localhost:8888/v1/docs`
- **ReDoc**: `http://localhost:8888/v1/redoc`

## Practical Examples

For hands-on curl and Python examples, see the [REST API User Guide](api-user-guide.md).

## Key Endpoints Overview

The CDS API provides the following main endpoint categories:

### Health & Status
- `GET /v1/health` - Service health check
- `GET /v1/pipelines` - List available pipelines

### Collection Management
- `POST /v1/collections` - Create new collection
- `GET /v1/collections` - List all collections
- `GET /v1/collections/{collection_id}` - Get collection details
- `PATCH /v1/collections/{collection_id}` - Update collection name, tags or camera configuration
- `DELETE /v1/collections/{collection_id}` - Delete collection
- `POST /v1/admin/collections/{collection_id}/flush` - Flush pending writes and index updates for the selected vector backend

### Document Indexing
- `POST /v1/collections/{collection_id}/documents` - Index documents
- `DELETE /v1/collections/{collection_id}/documents` - Delete documents by filter
- `DELETE /v1/collections/{collection_id}/documents/{document_id}` - Delete specific document

### Bulk Indexing
- `POST /v1/insert-data` - Initiate bulk insert of Parquet files
- `GET /v1/job-status/{job_id}` - Check bulk insert job status
- `GET /v1/jobs` - List recent bulk insert jobs

### Search & Retrieval
- `POST /v1/collections/{collection_id}/search` - Text, video, keyword caption, and semantic caption search
- `POST /v1/retrieval` - Multi-collection search

For camera layouts, query guidance and grouped results, see the [Multicamera Search Guide](multicamera.md).

### Caption Search
- `POST /v1/collections/{collection_id}/caption-embeddings/upload` - Upload captions for semantic caption search
- `POST /v1/collections/{collection_id}/caption-embeddings/bulk-insert` - Bulk insert caption embeddings from Parquet files
- `POST /v1/captions/search` - Keyword search over uploaded captions
- `GET /v1/caption-embedding-nim/health` - Caption embedding service health check

### Pipeline Operations
- `GET /v1/pipelines/{pipeline_id}/collections` - Get pipeline collections
- `GET /v1/pipelines/draw/{name}` - Visualize pipeline diagram

### Visual and Event Refinement

Submit asynchronous refinement jobs, inspect progress, retrieve results and cancel jobs. See the [Refinement Guide](refinement-guide.md) and [Event Reranking Guide](event-reranking.md).

### Adaptive Search

Submit adaptive-search jobs and retrieve their status and results. Adaptive search combines text and generated-video retrieval with bounded scoring and fusion refinement. Cancellation is not supported for adaptive-search jobs. See the [Adaptive Search Guide](adaptive-search.md).

### Projects and Curation

Manage projects and saved candidates; create and update labels and temporal annotations; train, apply and manage classifiers; and export saved results as CSV. Endpoint and request schemas are available in the interactive API documentation.

`POST /v1/projects` preserves the supplied `saved_documents`. Append results with
`POST /v1/projects/{id}/documents`, or replace the list with `PATCH /v1/projects/{id}`.
Milvus-backed projects support up to 16 MiB of ASCII-escaped serialized project
JSON; larger writes return HTTP 422 without publishing a partial project. Split
results across projects when this limit is reached. LanceDB projects keep their
existing storage format.

For Milvus upgrades, existing project records remain readable without a migration.
Projects that exceed 60,000 serialized bytes move to a companion
`_project_payload_registry` collection. The full JSON is split into bounded string
elements in one ARRAY row, so each subsequent update replaces the complete payload
atomically. The original `_project_registry` entry becomes a versioned reference
only after the payload is saved. New references use a separate UUID payload key;
deletion captures that key before removing the registry entry, so delayed cleanup
cannot delete a newly recreated project's payload with the same custom project ID.
Existing version-1 references keyed by project ID remain readable and writable.

A failed initial reference publication can retain an unreferenced generation of
up to 16 MiB. Each retry without a published reference uses a fresh key; retries
and later deletion do not remove retained generations. Repeated failures can
accumulate these rows. Cleanup is not automatic because a publication error may
occur after the server committed the reference.

Back up both registries together. New version-2 references require this reader;
the previous version-1-only reader rejects them, and pre-payload readers cannot
read any promoted project. Keep compatible readers during rollout and rollback,
or restore both registries from the same pre-upgrade backup.

### Linear-Probe Training
- `POST /v1/search_refinement/train` - Train a search refinement model

## Authentication

Currently, the CDS API does not require authentication for local development. For production deployments, refer to the [AWS EKS Deployment Guide](aws-eks-deployment.md) for security configuration.

## Rate Limits

Refer to the [API Guide](api-user-guide.md) for current rate limits and usage guidelines.
