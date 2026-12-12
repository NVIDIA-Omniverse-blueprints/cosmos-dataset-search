# API response contracts and operational limits

The mounted `/v1/openapi.json` is the API schema for version 2.0.0. The checked-in
`docs/api_reference/openapi_schema_cds.json` is generated from that application.
The following details supplement the individual operations.

## Error responses

Callers should inspect the HTTP status before parsing a success model. Errors do
not all share one envelope:

| Source | Response shape |
|---|---|
| HTTP input/resource error | `{"detail": "description"}` |
| Structured refinement error | `{"detail": {"code": "...", "message": "...", "retryable": false}}` |
| Request validation | `{"detail": [{"type": "...", "loc": ["body", "field"], "msg": "..."}]}`; earlier 2.0 builds may return a single issue object |
| Legacy input or unhandled error | `{"object": "error", "message": "...", "detail": "...", "type": "..."}` |

Request validation omits the supplied input value. HTTP 422 can carry either
request-validation detail, a route's HTTP error, or the legacy input-error
envelope. A refinement readiness failure at `/refinements/health` uses HTTP 503
with the same health object as HTTP 200, including `status`, `runner_mode`,
`storage`, and an optional structured `error`.

## Retrieval and exports

`POST /retrieval` returns the `SearchResponse` envelope, including `retrievals`
and optional `refinement_context` and `camera_advice`. It does not submit a
refinement job. Radius search remains represented in the request schema for
compatibility but returns HTTP 422. Mixed-pipeline reranking and missing requested
metadata keys return HTTP 400.

Classifier export returns JSON with `label`, `collection_id`, `trained_at`,
`coef`, and `intercept`, plus a `Content-Disposition` attachment header. The
response body is a JSON object, not an encoded file string.

## Caption storage and limits

| Endpoint | Input limit/behavior |
|---|---|
| `POST /captions/upload` | Uploaded Parquet file at most 200 MiB (209715200 bytes); larger files return 413. Requires `clip_id` and `summary`; invalid Parquet or missing columns returns 422 before storage access. |
| `POST /collections/{id}/caption-embeddings/upload` | Uploaded Parquet file at most 500 MiB (524288000 bytes); larger files return 413. Requires nonblank `clip_id` and `caption`; invalid rows return 400. |
| Caption embedding row fields | Character limits: `clip_id` 255, `caption` 8192, `model_name` 128, `data_source` 512. These are row validation limits, not total file limits. |
| `POST /captions/search` | Requested result limit 1–50000, default 5000. |
| `POST /captions/rewrite` | Requested rewrites 1–20, default 5. A disabled rewriter returns 200 with `enabled: false` and an empty rewrite list. |

The file-size limits apply to HTTP file uploads, not to the separate JSON requests
that identify S3 Parquet paths. Byte caps do not describe decoded in-memory size.
Keyword-caption routes return 503 when `CAPTION_PG_URL` is not configured.
A configured PostgreSQL connection failure or database-operation failure can
return 500. Semantic-caption ingestion separately maps its caption-store
initialization failures to 503.

The legacy `/captions` write routes store global keyword-search caption text in
PostgreSQL independently of vector collections. Semantic-caption ingestion and
generated captions instead store text owned by the selected collection. Collection
search prefers its owned text and does not read another collection's owned copy;
see [Collection-owned caption text](caption-collection-ownership.md) for legacy
fallback and lifecycle behavior. Global caption GET, search, and statistics include
both legacy and owned text.

Legacy upload returns `status` and `rows_inserted`; adding one
caption returns `status` and `clip_id`. Statistics returns `total_captions` and
`unique_clips`. Reading a clip returns a map of model names to caption entries
with `caption`, `start_time`, and `end_time`; unknown times are null. Unknown clips
return 200 with `{}`, or `{model_name: []}` when a model filter is supplied.

Semantic caption vectors have different backend lifecycles:

| Behavior | LanceDB | Milvus |
|---|---|---|
| Caption vector storage | `caption_embedding` field on existing visual rows | Separate companion collection |
| Caption upload for an unknown `clip_id` | 409; visual rows must already exist | Can create companion caption rows without corresponding visual rows |
| Delete collection captions | Clears caption vectors and text metadata; returns `cleared_field` and `rows_cleared` | Clears base caption text metadata and drops the companion collection if present; returns `dropped_collection` when dropped |
| Drop/recreate visual collection | Its same-table caption vectors are removed | Independent companion collection may remain |

`DELETE /collections/{id}/caption-embeddings` also removes collection-owned
PostgreSQL keyword captions on both backends. Visual documents, visual embeddings,
unrelated metadata, and other collections are preserved. Legacy global captions
remain stored for other consumers but no longer contribute matches in the deleted
collection. A registered collection without captions returns 200; an unknown
collection returns 404.

Deletion requires `CAPTION_PG_URL`. Incomplete cleanup returns 503 and persists a
pending operation; retry DELETE before submitting new caption uploads or caption
metadata writes. Cleanup across stores is retryable, without distributed rollback.
Complete backend-native asynchronous bulk imports before deletion because their
direct storage writes bypass the caption lifecycle lock. See the
[caption cleanup example](api-user-guide.md) for usage.
