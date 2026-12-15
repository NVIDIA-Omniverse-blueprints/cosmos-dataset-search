# Milvus Parquet import storage

`POST /v1/insert-data` reads each requested `s3://bucket/key` using the request's
source credentials and approved endpoint. Milvus itself accepts only keys in
its configured object store: passing source credentials to its bulk-import RPC
does not select another bucket. CVDS first checks source size, schema and a vector sample for every file before copying.
It then streams each source into a unique
`cvds-imports/<uuid>.parquet` key in that store, validates the staged snapshot,
and submits the staged key without forwarding source credentials.

Configure `CDS_MILVUS_IMPORT_BUCKET` to match Milvus `externalS3.bucketName` (or
`minio.bucketName`). `CDS_MILVUS_IMPORT_ENDPOINT` selects its S3-compatible
endpoint. Omit it for AWS; the normal SDK endpoint configuration then applies.
An empty bucket fails closed with HTTP 503 before reading the source. There is
no inference from the caller's bucket. Configure the same destination for every
API replica serving the same Milvus deployment.

Destination credentials use the API server's AWS credential chain, including
IRSA. A separately authenticated destination may use
`CDS_MILVUS_IMPORT_ACCESS_KEY`, `CDS_MILVUS_IMPORT_SECRET_KEY`, and optional
`CDS_MILVUS_IMPORT_SESSION_TOKEN`, supplied through the deployment's secret
mechanism. Request credentials never override these settings. The API service
account needs GetObject, PutObject, DeleteObject, multipart-upload permissions
and the usual bucket list permission on this prefix. Blueprint setup grants
DeleteObject and AbortMultipartUpload only on `cvds-imports/*`; existing
installations must update their service-account policy before deploying the API.
Milvus needs read access.

Compose defaults match its bundled LocalStack/Milvus configuration. Blueprint
bring-up passes the same `S3_BUCKET_NAME` and regional endpoint used by Milvus;
the Helm chart exposes these three `env.CDS_MILVUS_IMPORT_*` settings. Other
installation paths, including NVCF, must explicitly provide the variables (the
NVCF chart supports `envVars`) and grant storage access before enabling imports.

The source reader still enforces `CDS_FETCH_S3_ENDPOINTS`,
`CDS_FETCH_PRIVATE_ORIGINS`, and the connection-time outbound policy. Those
settings authorize source reads, not destination configuration. Both source
bucket and key remain significant even when a same-named key exists in the
Milvus bucket. Copies use bounded buffers; `CDS_MILVUS_IMPORT_MAX_BYTES` caps each
file (default 8 GiB). Staging is synchronous and adds transfer time before the
202 response, so client and ingress timeouts must cover the transfer.

All sources must pass preflight before the first copy. Staged snapshots are validated
again before any import job starts, including multicamera identity checks where
applicable; a source change after preflight cannot bypass staged validation. Failed
copy/validation deletes that batch's staging objects and aborts incomplete
multipart uploads. Request cancellation waits for its copying worker before
cleanup; a killed process still relies on the lifecycle fallback. After the first submission attempt, objects are retained:
Milvus reads asynchronously, and an RPC timeout can mean a job was accepted.
HTTP 502 on submission failure includes any known accepted `job_ids`; inspect
those jobs before retrying. Existing native Milvus job status/list APIs remain
authoritative; this does not make multi-file imports transactional.

Set an object lifecycle rule scoped **only to `cvds-imports/`**, with expiration
longer than the maximum import duration and retry/diagnosis window (for example,
7 days), plus abort-incomplete-multipart-upload cleanup. The API does not install
or alter bucket policies automatically. Do not expire objects while jobs are
pending; monitor prefix growth. Successful staged objects and ambiguous
submission failures are deliberately retained until that rule or an operator
cleans them after job completion. Existing Milvus internal data must never be
covered by this staging expiration rule.

LanceDB and metadata-update ingestion keep their existing source-reading paths.


Use the operator helper to plan and install the staging lifecycle while preserving
all unrelated bucket rules and the bucket-wide transition setting:

```bash
python -m scripts.configure_milvus_import_lifecycle --bucket "$S3_BUCKET_NAME" --expiration-days 7
# After reviewing the plan and choosing retention longer than your import window:
python -m scripts.configure_milvus_import_lifecycle --bucket "$S3_BUCKET_NAME" --expiration-days 7 --apply
```

`--expiration-days` is required; 7 above is an example, not an API default.
The default command only reads configuration and prints a plan. Explicit `--apply`
creates or updates the `CVDSImportStaging` rule for `cvds-imports/` only, with
expiration and incomplete multipart cleanup (`--abort-after-days`, default 1).
It refuses to replace an existing rule with that ID if it has a different scope.
Extra controls on that staging rule, including noncurrent-version cleanup on
versioned buckets, are retained. Use `--endpoint-url` for operator-owned S3-compatible
storage. Run with an operator identity allowed to get/put bucket lifecycle
configuration; these permissions are not needed by the API service account.
Coordinate lifecycle updates with other operators because S3 replaces the complete
rule set when applying a configuration. No rule or retention change occurs at API
startup, and no source bucket is modified.
