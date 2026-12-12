# Update existing document metadata from Parquet

`POST /api/v1/insert-data` accepts `mode: "metadata_update"` to update existing
Milvus or LanceDB documents from S3 Parquet. Milvus uses `partial_update=True`;
LanceDB uses native partial-column merges. It returns HTTP 202
with a durable UUID `job_id`. Source vectors and omitted fields are preserved;
no embedding model runs. The default `mode: "insert"` retains the existing bulk
import behavior and integer Milvus job IDs. The separate metadata-update route
has been removed.

The same request, Parquet contract, UUID job status, dry runs, and checkpointed
retries work on both backends. LanceDB jobs still require PostgreSQL for durable
job storage; they do not connect to a Milvus server.

```bash
aws s3 cp metadata.parquet "$PARQUET_S3_URI"

curl --fail-with-body "$CDS_BASE_URL/insert-data" \
  -H 'Content-Type: application/json' \
  -d "{\"mode\":\"metadata_update\",\"collection_name\":\"$COLLECTION_ID\",\"parquet_paths\":[\"$PARQUET_S3_URI\"],\"dry_run\":true,\"batch_size\":250}"

curl --fail-with-body \
  "$CDS_BASE_URL/job-status/$JOB_ID"
```

`CDS_BASE_URL` includes `/api/v1`. Set `dry_run=false` (the default) on a new
submission to apply the artifact after validating it. Use exactly one S3 path
per metadata job. The API reads it with the same optional `access_key`,
`secret_key`, and `endpoint_url` fields as bulk import, or its ambient storage
credentials. The dry-run flag is fixed
for each job; retrying a dry-run job does not turn it into a write.

## Parquet contract

Each row has a unique, nonempty string `document_id`, equal to the existing CDS
document ID. Other columns are metadata fields to update. Optional
`collection_id` must match the target collection ID (or be empty); optional `schema_version`
must be `1.0`. These control columns are not stored as document metadata.

```python
import pyarrow as pa
import pyarrow.parquet as pq

pq.write_table(pa.Table.from_pylist([{
    "document_id": "source-001",
    "source_id": "source-001",
    "events": [{
        "event_id": "event-001", "start_s": 0.0, "end_s": 0.25,
        "action": "opening", "object": "door",
        "description": "A hand opens the door."
    }],
    "event_model": "Qwen/Qwen3-VL-8B-Instruct",
    "event_version": "run-configuration-hash"
}]), "metadata.parquet", compression="zstd")
```

Nested Arrow objects/lists become JSON metadata. A supplied array or object
replaces that entire field value; `events=[]` intentionally clears previous
events. Null cells skip that field, preserving its existing value. This API does
not delete metadata keys or recursively merge JSON objects. Each row must contain
at least one non-null update. Metadata must be finite JSON-compatible data.

Document and search responses preserve nested metadata as JSON values, including
fields added beyond the upload request's 42-entry limit. Milvus
may normalize numerically equivalent JSON values, such as `1.0` to `1`, during
an update. Collection information counts live rows using `count(*)` when the
collection is loaded. Unloaded or loading collections use Milvus entity
statistics, which can include superseded upsert versions until compaction.

Identity, content, vector and internal response fields cannot be patched,
including `mime_type`, `indexed_at`, `caption_score` and additional vector fields
declared by the collection. Dynamic metadata must be enabled for
new keys; otherwise columns must be declared in the collection schema. There is
no fallback to full-row upsert on older Milvus servers.

LanceDB additionally protects `caption_embedding` and all `_cvds_` internal
columns. It preserves visual embeddings, content, and omitted metadata without
fetching vectors. Supplied metadata updates declared scalar/JSON/array columns
and the stored JSON object together, including derived numeric index values.
The same scalar and JSON validation limits apply; LanceDB's combined stored
metadata object, including declared fields, must fit 65,536 bytes. Stored and
merged metadata batches must each fit 16 MiB; reduce `batch_size` if necessary.

Unchanged caption text and identity preserve existing caption embeddings.
Changing `caption`, `caption_model`, `clip_id`, or `source_id` invalidates the
affected rows' derived caption embeddings and provenance. Re-upload caption
embeddings to restore caption semantic search for those rows; metadata jobs do
not generate new embeddings.

Limits: 64 MiB downloaded Parquet, 256 MiB for both declared uncompressed pages
and decoded Arrow data (counting every dictionary reference), 1,000,000 rows,
and 1–1,000 rows per batch (default 250). Each batch must fit 16 MiB of decoded
data before conversion to Python rows; reduce `batch_size` or individual row
sizes if it exceeds that limit. Nested list and object values count toward these
limits. Milvus's field and request size limits also apply. For larger datasets,
submit separate artifacts in sequence. All row shapes, duplicate IDs, collection
IDs and document existence are checked before the first write. Declared fields
are also checked for scalar types, integer ranges, finite floats, UTF-8 string
byte lengths, and array capacity and element constraints. Each declared JSON
field and the merged
dynamic `$meta` object must fit Milvus's 65,536-byte limit, measured using the SDK's
JSON serialization. Preflight reads existing dynamic metadata for patched rows
to check the combined size; it never fetches vectors. Dry runs use the same
validation. A document missing during preflight fails the whole job with zero
updates. IDs and merged dynamic sizes are checked again before each write batch.

## Export events

`caption-gen generate-events` and `caption-gen export-events-cds` in
`cds-agents/caption_generation` produce nested event metadata. Input `clip_id` must match the
CDS source document ID. Export to `.parquet` and submit a metadata-update job:

```bash
caption-gen export-events-cds --checkpoint ./project/outputs/events.jsonl \
  --collection-id "$COLLECTION_ID" --output ./project/outputs/event-metadata.parquet

aws s3 cp ./project/outputs/event-metadata.parquet "$PARQUET_S3_URI"

curl --fail-with-body "$CDS_BASE_URL/insert-data" \
  -H 'Content-Type: application/json' \
  -d "{\"mode\":\"metadata_update\",\"collection_name\":\"$COLLECTION_ID\",\"parquet_paths\":[\"$PARQUET_S3_URI\"],\"batch_size\":250}"
```

`CDS_BASE_URL` includes `/api/v1`. Submission returns HTTP 202 and a UUID `job_id`.
Poll `GET /job-status/{job_id}`; use
`POST /job-status/{job_id}/retry` for a failed
or interrupted job. The sections below describe validation, progress and retry semantics. The toolkit exporter
itself still only writes a local artifact. JSONL exports retain their existing
`document_id`/`metadata_patch` wrapper for custom deployment adapters.

## Progress and retries

Job status is `queued`, `validating`, `updating`, `succeeded`, `failed`, or
`interrupted`. Responses include `total_rows`, `validated_rows`, `completed_rows`,
`attempts`, `retries`, `error`, and the immutable upload's `artifact_sha256`.
`completed_rows` counts fully acknowledged input batches; a partially applied
batch is replayed on retry. Dry runs report zero completed rows.

Transient Milvus connectivity failures receive up to three attempts per write
group. A terminal failure keeps the last completed-batch checkpoint. To resume:

```bash
curl --fail-with-body -X POST \
  "$CDS_BASE_URL/job-status/$JOB_ID/retry"
```

Retry revalidates the saved artifact and target IDs, then skips completed
batches. Replaying the last unacknowledged batch is idempotent because supplied
values are replacements. Malformed artifacts require a corrected new upload.
Retry returns 409 for an actively running or already succeeded job.

LanceDB jobs also retain the collection generation captured at submission.
Retry returns 409 if the collection was deleted and recreated under the same ID;
submit a new job for the replacement collection. Workers check the saved generation
again before processing, including if the collection changed after retry was
accepted. Jobs created before generation tracking cannot safely resume against
LanceDB and require a new submission. Retrying the original generation preserves
the saved checkpoint.

Jobs are not collection-wide transactions: earlier successful batches remain
applied after a later failure. Metadata-update jobs for the same collection are
serialized using PostgreSQL advisory locks; a competing job fails with a
retryable conflict. Coordinate other document writers/deleters with these jobs;
Milvus partial updates internally perform a read/merge/write and do not provide
application-level conflict resolution against unrelated writers.

LanceDB rereads metadata and commits each batch under the existing store write
lock, shared by cooperating CVDS threads and processes. It checks for missing IDs
again under that lock and never inserts missing rows. Unrelated metadata written
after preflight is preserved. Write directly through the supported store adapter
so other writers honor this lock. A batch that also invalidates some caption
embeddings can use two commits; a failure before its checkpoint replays the
whole batch on retry. LanceDB uses its native conflict handling; terminal write
failures use the same explicit job retry endpoint.

## Deployment

Requires PostgreSQL accessible to all API workers. Milvus deployments need
Milvus 2.6.2+ with explicit `id` primary keys and a loaded collection. LanceDB
deployments use the pinned LanceDB 0.40.0 runtime and the existing single-host/pod
topology with all workers sharing the same persistent local `LANCEDB_URI`.
Set `METADATA_UPDATE_DB_URL`, or
reuse the existing `REFINEMENT_DB_URL` / `CAPTION_PG_URL` (in that order).
The `metadata_update_jobs` table is initialized lazily on the first upload.

Execution runs in the accepting API worker's background thread. Upload bytes,
status and checkpoints are shared in PostgreSQL. If the worker terminates,
its advisory locks are released; polling reports `interrupted` and an explicit
retry can resume on any replica. Queued jobs can also be retried if their
accepting worker stopped before starting them. Automatic restart recovery is
not enabled. Successful jobs discard upload bytes and retain their audit record;
failed jobs retain the immutable upload for retries. Include this table in your
database retention policy.

## Integration test

The following describes the development integration suite. Its two test modules and cluster script are absent from the release source. Use the API examples above to exercise the update workflow on your deployment.

`src/visual_search/v1/apis/tests/test_lancedb_metadata_updates.py` exercises real
embedded LanceDB updates, indexes, vector preservation, validation, and replay.
Set `METADATA_UPDATE_TEST_DB_URL` and run
`src/visual_search/v1/apis/tests/test_metadata_update_jobs_postgres.py` to also
exercise HTTP upload, status, dry runs, and retry with real LanceDB and an isolated
PostgreSQL schema. The retry test injects failure after a committed batch and
resumes using new store and job-ledger instances.

`scripts/test_metadata_update_cluster.py` runs the ingestion router against real CDS,
Milvus and PostgreSQL, using a scratch collection and isolated PostgreSQL schema.
Run in a CDS environment with this checkout available. The script removes its
collection and schema in `finally` and writes a JSON verification report. It
checks vector/content preservation, preflight rejection, dry runs, replacement
arrays, shared status, interrupted runners and retry after a committed batch.
Its fault-injection checks replace only the S3 reader with fixed artifact bytes;
the live deployment integration additionally exercises actual S3 retrieval.

Add `--benchmark-rows 2000` to compare the earlier client-side read/merge/full
upsert with the new durable metadata job. It uses the same documents and batch
size, warms up both paths, alternates order over three trials, and reports median
rows per second. New-job timings include PostgreSQL upload persistence,
preflight and checkpointing; the baseline has no job ledger. Both clients run
inside the cluster. The result is a workload-specific measurement, not a
guarantee of a fixed throughput multiplier.

On Milvus 2.6.4, the October 4 replay test exposed a
grouped-search caveat: immediately after updates, `group_by_field="source_id"`
returned 95 candidates for a requested 100, although strong reads still saw all
3,000 documents and ungrouped searches returned 100. Flushing the test collection
restored full grouped results. The comparison benchmark uses an explicit Milvus
`client.flush(collection_name, timeout=60)` before searching, as the earlier
benchmark did. The metadata job itself does not flush; `succeeded` means all
update batches were acknowledged, not that this grouped-search issue is absent.
Check candidate counts when benchmarking immediately after updates. The reported
ingestion time excludes this separate flush step.
