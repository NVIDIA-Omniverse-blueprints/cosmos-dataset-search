# API Reference

## OpenAPI Schema

The complete OpenAPI schema is available in JSON format at:
- **File**: [openapi_schema_cds.json](../api_reference/openapi_schema_cds.json)
- **Live Documentation**: `http://localhost:8888/v1/docs` (when running locally)
- **Raw Schema Endpoint**: `http://localhost:8888/v1/openapi.json`

## Interactive Documentation

When the CDS service is running, you can access the interactive API documentation:

- **Interactive API documentation**: `http://localhost:8888/v1/docs`
- **ReDoc**: `http://localhost:8888/v1/redoc`

## Practical Examples

For hands-on curl examples and practical usage, see the [API Guide](../docs/api-user-guide.md).

## Key Endpoints Overview

The CDS API provides the following main endpoint categories:

### Health & Status
- `GET /v1/health` - Service health check
- `GET /v1/pipelines` - List available pipelines

### Collection Management
- `POST /v1/collections` - Create new collection
- `GET /v1/collections` - List all collections
- `GET /v1/collections/{collection_id}` - Get collection details
- `PATCH /v1/collections/{collection_id}` - Update collection (name/tags)
- `DELETE /v1/collections/{collection_id}` - Delete collection
- `POST /v1/admin/collections/{collection_id}/flush` - Force-flush the Milvus collection backing collection_id

### Document Indexing
- `POST /v1/collections/{collection_id}/documents` - Index documents
- `DELETE /v1/collections/{collection_id}/documents` - Delete documents by filter
- `DELETE /v1/collections/{collection_id}/documents/{document_id}` - Delete specific document

### Bulk Indexing
- `POST /v1/insert-data` - Initiate bulk insert of Parquet files
- `GET /v1/job-status/{job_id}` - Check bulk insert job status
- `GET /v1/jobs` - List recent bulk insert jobs

### Search & Retrieval
- `POST /v1/collections/{collection_id}/search` - Semantic search
- `POST /v1/retrieval` - Multi-collection search

### Pipeline Operations
- `GET /v1/pipelines/{pipeline_id}/collections` - Get pipeline collections
- `GET /v1/pipelines/draw/{name}` - Visualize pipeline diagram

### Search Refinement
- `POST /v1/search_refinement/train` - Train search refinement model
- `POST /v1/collections/{collection_id}/refinements` - Start an asynchronous query-conditioned rerank
- `GET /v1/collections/{collection_id}/refinements/{refinement_id}` - Get rerank progress
- `GET /v1/collections/{collection_id}/refinements/{refinement_id}/result` - Get the completed ranking
- `POST /v1/collections/{collection_id}/refinements/{refinement_id}/cancel` - Cancel a rerank

### Annotations
- `GET /v1/annotations` - List annotations (filter by collection, label, label_type)
- `GET /v1/annotations/labels` - List labels for a collection
- `POST /v1/annotations` - Create an annotation
- `POST /v1/annotations/batch` - Create annotations for multiple documents
- `POST /v1/annotations/bulk-upload` - Bulk upload annotations
- `POST /v1/annotations/by-search` - Annotate all documents matching a search query
- `POST /v1/annotations/merge` - Merge one label into another
- `POST /v1/annotations/verify` - Promote an autolabel annotation to manual
- `PUT /v1/annotations/labels/{label}` - Rename a label across a collection
- `PATCH /v1/annotations/{annotation_id}` - Update annotation timestamps
- `DELETE /v1/annotations/{annotation_id}` - Delete an annotation
- `DELETE /v1/annotations/labels/{label}` - Delete all annotations for a label

### Classifiers
- `POST /v1/classifiers` - Train and save a logistic-regression classifier for a label (uses embeddings + annotations)
- `GET /v1/classifiers` - List trained classifiers for a collection
- `GET /v1/classifiers/{classifier_id}` - Export classifier weights as JSON
- `DELETE /v1/classifiers/{classifier_id}` - Delete a trained classifier
- Note: `/v1/collections/{collection_id}/search` accepts `classifier_label` and `probability_expression` (e.g. `p > 0.8`) to filter results by classifier scores.

### Captions
Captions are uploaded by the user (CDS does not auto-generate them). Backed by Postgres FTS; configure with `CAPTION_PG_URL`.
- `POST /v1/captions/` - Add a single caption for a clip
- `POST /v1/captions/upload` - Upload captions from a parquet file (`clip_id`, `summary`, optional `start_time`/`end_time`)
- `POST /v1/captions/bulk-insert` - Bulk insert captions from S3 parquet paths
- `GET /v1/captions/{clip_id}` - Retrieve all captions for a clip, grouped by model name
- `POST /v1/captions/search` - PostgreSQL full-text keyword search over captions (BM25-like ranking, phrase matching, data-source filtering)
- `GET /v1/captions/stats` - Total caption count and unique clip count

For collection-scoped ingestion, use
`POST /v1/collections/{collection_id}/caption-embeddings/upload` (Parquet
`clip_id`, `caption`) or `/bulk-insert`; these populate both semantic vectors
and collection-owned keyword captions. The global keyword-only APIs above
remain compatible and are not deprecated.

`DELETE /v1/collections/{collection_id}/caption-embeddings` removes the selected
collection's semantic vectors, caption text metadata, and owned keyword rows.
Visual documents/vectors and other collections are preserved. Existing empty
collections return 200. Legacy global keyword records are retained, but this
collection no longer reads them after deletion. Failed cleanup returns 503 and
blocks new caption uploads with 409 until DELETE completes. Keyword deletion
counts survive retries; native cleanup counts cover the successful attempt.
A DELETE after a subsequent successful upload is a new deletion.

Before caption deletion, finish all backend-native asynchronous bulk imports
of preembedded data for the selected collection. These jobs do not hold the
caption lifecycle lock for their lifetime and can republish imported caption
metadata after deletion.

#### Caption query syntax and operators

`caption_query` (on `/v1/collections/{collection_id}/search`) and the `/v1/captions/search`
query string are **phrase-by-default**: consecutive words are matched as one contiguous
phrase. Double quotes are preserved, hyphens become spaces (single-letter tokens like the
`T` in `T-intersection` are kept), and the boolean operators `AND` / `OR` / `NOT` are
supported (uppercase).

| Query | Matches captions with |
|-------|-----------------------|
| `sign` | the word "sign" |
| `stop sign` | the contiguous phrase "stop sign" |
| `"red light"` | the quoted phrase "red light" |
| `"red light" crossing` | the phrase "red light" AND the word "crossing" (adjacent groups are AND-ed) |
| `stop AND sign` | both words, any position |
| `"stop sign" AND pedestrian` | the phrase "stop sign" and the word "pedestrian" |
| `"stop sign" AND "red light"` | both phrases |
| `stop OR sign` | either word |
| `"stop sign" OR "red light"` | either phrase |
| `stop NOT sign` | "stop" but not "sign" |
| `"stop sign" NOT pedestrian` | the phrase "stop sign" but not "pedestrian" |
| `"stop sign" NOT "traffic light"` | the phrase "stop sign" but not the phrase "traffic light" |
| `NOT sign` / `NOT "traffic light"` | any caption without the word/phrase (pure negation, complement set) |
| `"stop sign" AND pedestrian NOT bicycle` | phrase "stop sign" AND "pedestrian" AND NOT "bicycle" |

Precedence follows PostgreSQL text search (`NOT` > phrase adjacency > `AND` > `OR`);
explicit grouping parentheses are not supported. Ranking uses only the positive
(non-negated) terms; a negated term filters but never scores. A pure-negation query
returns the complement set unranked (most useful as a filter on top of a vector query).

Related search fields: `rank_mode` (`original` and `primary_score` use caption
intersection; `rrf` uses caption union before fusion), `caption_extra_queries`
(unioned for recall), `auto_rewrite` (Cosmos Reason keyword expansion), and
`caption_semantic_query` (embedding/ANN caption search). See
[Search and Filtering](search-and-filtering.md#caption-keyword-search) for full details.

## Authentication

Currently, the CDS API does not require authentication for local development. For production deployments, refer to the [AWS EKS Deployment Guide](../docs/aws-eks-deployment.md) for security configuration.

## Rate Limits

See the [API Guide](../docs/api-user-guide.md) for current rate limits and usage guidelines.
