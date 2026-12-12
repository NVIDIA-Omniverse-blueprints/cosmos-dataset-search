# Choose Milvus or LanceDB

CVDS selects one vector database for the entire deployment. `milvus` remains
the default. `lancedb` uses open-source LanceDB 0.40.0 inside the API process;
there is no separate LanceDB server and no Milvus or etcd dependency. PostgreSQL
continues to own annotations, caption text search, secrets, and refinement jobs.
Model serving and existing search/upload request payloads remain the same.
Caption deletion reports the backend-specific operation described below.

Use an API image built from this change, including its matching Python base
image and `uv.lock`. Existing published backend images do not acquire LanceDB
support merely by changing their environment variables.

## Choosing and sizing a backend

Choose this LanceDB option when one API host and a persistent local disk meet
the workload and recovery requirements. It removes the separate Milvus/etcd
services and Milvus-specific node pools. It retains PostgreSQL. LanceDB stores
caption embeddings in a separate vector column on the base collection table;
Milvus continues to use its existing caption companion collection.
Milvus remains the choice for the existing distributed deployment and its
independently provisioned database capacity. Neither backend removes the need
to measure the complete API, model, database, and storage path.

The LanceDB preset uses `IVF_FLAT` with every partition searched by default;
it retains exact vector search while using a native vector index. Search and
index building run within the API's CPU and memory budget. Validate latency,
throughput, query correctness, and concurrent
ingestion at the intended row count and metadata schema before selecting it
for a larger deployment. API compatibility and a configured PVC size do not
establish capacity or availability parity with a measured Milvus deployment.

A historical local scale assessment on CVDS `08324d2a`, using the earlier
unindexed `FLAT` preset, tested 100k, 500k, and 1M
256-dimensional vectors through the Search API, using cached query embeddings
without model inference and equal total API/database budgets of 4 CPUs and
8 GiB. At 1M rows, one worker and one concurrent client,
unfiltered API p95 was 450 ms for LanceDB and 151 ms for standalone Milvus.
LanceDB dynamic-JSON category filtering (1% selectivity) reached the client
timeout limit at 16 concurrent clients with either one or three workers. More
LanceDB API workers did not consistently improve throughput under the fixed
CPU budget. These warm,
synthetic exact-search measurements are a sizing warning, not a universal
engine limit or an 8 GiB-host capacity certification. See the scale report and

The default `100Gi` Lance PVC is an allocation, not a tested capacity limit.
Raw float32 vectors alone require `rows × dimension × 4` bytes; metadata,
caption vectors, indexes, retained versions, temporary index-build space, and
free disk headroom add to that. Available disk, API memory/CPU, query shape,
and ingestion rate determine practical capacity. This adapter serializes
writes across collections, builds indexes under that lock, and can materialize
many candidates for grouped searches. It does not schedule compaction or old
version cleanup. Monitor disk growth and establish a maintenance policy before
sustained ingestion; do not delete Lance version files manually.

The October 21 latency follow-up compared the `5f6d33c4` baseline with the
optimized adapter and exact indexed configuration. The final API image used
the same 41,853 AV Actions vectors, 21 cached queries, exact IP top-100 search
and 1,071 timed requests per condition:

| Clients | Milvus FLAT p95 | Previous Lance FLAT p95 | Final Lance IVF_FLAT p95 |
| ---: | ---: | ---: | ---: |
| 1 | 60.66 ms | 112.76 ms | 56.98 ms |
| 4 | 200.51 ms | 398.30 ms | 188.99 ms |

A separate seeded, normalized 1M-row/256D fixture used a 128-query bank,
exact IP top-20 and 256 timed requests per final condition. The category
predicate selects 1% of rows. Each row below compares the same metadata
contract and query workload:

| Workload | Clients | Milvus p95 | LanceDB p95 |
| --- | ---: | ---: | ---: |
| Unfiltered | 1 | 136.71 ms | 84.07 ms |
| Unfiltered | 4 | 534.71 ms | 315.21 ms |
| Unfiltered | 16 | 1997.09 ms | 1277.27 ms |
| Dynamic numeric JSON (Lance projection/B-tree) | 1 | 75.65 ms | 73.51 ms |
| Dynamic numeric JSON (Lance projection/B-tree) | 4 | 295.35 ms | 303.76 ms |
| Dynamic numeric JSON (Lance projection/B-tree) | 16 | 1094.87 ms | 1082.24 ms |
| Declared INT64 (Lance B-tree) | 1 | 77.10 ms | 73.05 ms |
| Declared INT64 (Lance B-tree) | 4 | 305.28 ms | 291.71 ms |
| Declared INT64 (Lance B-tree) | 16 | 1102.76 ms | 1108.23 ms |

Indexed Lance p95 was at or below Milvus in 9/11 conditions;
the largest indexed p95 difference was +2.85%. Fixed sequential
runs do not establish statistical equivalence or a production latency SLO.

Each deployment had the same combined 4 CPU / 8 GiB budget, one API
worker, the default Lance CPU pool and warm caches. Both API containers set
OMP/OpenBLAS/MKL/NumExpr thread counts to one. Only one measured
backend ran at a time; builds, tests and ingestion did not overlap timing.
Shared PostgreSQL (1 CPU / 1 GiB) and the startup embedding fixture
(0.25 CPU / 256 MiB) were outside that API/database budget for both backends.
Queries used cached embeddings, so inference is excluded. All measured Lance
IVF searches visited all 32 partitions, without quantization or reduced recall.
There were zero errors and exact top-k membership recall was 100%. Near-tied
scores can reorder within the documented 1e-6 tolerance. This compares exact
search with different physical execution plans. Milvus automatic JSON
shared-key indexes were observed in the final dynamic-filter serving logs.

The dynamic projection keeps the original JSON uploads, filters and returned
metadata. It requires the explicit `json_numeric_indexes` policy shown below,
complete numeric coverage and completed index maintenance. It is separate
from declaring a typed field. Without that projection, the final 64-request
one-client JSON diagnostic still measured **985.57 ms p95**.
Missing or unsupported JSON values preserve correctness through the original
JSON residual and can reduce the speedup. Do not extend indexed results to
unconfigured or arbitrary dynamic predicates.

The 1M-row projected Lance fixture retained all 250 ingestion fragments,
with 1M indexed rows and no unindexed tail. Final flush took 7.36 seconds;
physical files occupied 2.16 GB, including 1.04 GB of index files. These are
observed build/storage costs, not isolated ingestion-throughput measurements.
Existing FLAT collections do not acquire these results automatically: create
a separate collection with the intended indexes, replay the data and flush.

Full p50/p95/p99, throughput, exactness checks, prior failed configurations,
source/image hashes and reproduction commands are linked from
These warm visual-query results do not certify caption-vector performance,
cold-cache latency, concurrent ingestion, high availability or 100M clips.

### Starting API resource budget

The LanceDB preset reserves **4 CPUs and 8 GiB memory** for the combined
API/database container in Helm, with matching limits. Compose limits that
container to the same budget. Both default to **one Gunicorn worker** for Lance;
Milvus deployments retain their existing API settings. The memory limit includes
the API, native database allocations, and charged filesystem cache. Model
services, PostgreSQL, object storage, other containers, and host overhead need
additional resources; this is not an 8 GiB recommendation for the whole host.

Use this as an evaluation starting point, then measure your own workload before
production use. The current indexed measurements are above; earlier FLAT
measurements are retained below to show the cost of unindexed scans:

| Measured visual workload | LanceDB API p95 | What it establishes |
| --- | ---: | --- |
| 10K seven-camera clips / 70K rows, 1 client | 114.23 ms | Warm, cached, exact FLAT/IP pilot under a 4 CPU / 8 GiB container budget |
| Same pilot, 4 clients | 454.94 ms | Concurrency consumes the shared API/database budget |
| 1M rows, 1 client, earlier scale assessment | 450 ms | Larger exact scans completed; this does not establish a production SLO |

These are historical synthetic visual-query measurements from the linked MR
reports, not new results for these deployment settings. They exclude inference
latency and do not validate 4096D captions, C-Radio/pyramid capacity, concurrent
bulk ingestion, cold caches, high availability, or 100M clips. There is no
certified dataset-size ceiling. Caption fan-out, metadata filters, retained
versions, and indexes can dominate the raw visual-vector footprint. Watch
container RSS/cache, OOM events, CPU throttling, disk space, and p95/p99 under
real query/ingest concurrency before increasing corpus size or worker count.

Override the Lance-only budget with `LANCEDB_API_CPUS`, `LANCEDB_API_MEMORY`, and
`LANCEDB_API_WORKERS` in Compose; use `lancedb.resources` and `lancedb.workers`
in Helm. The default `100Gi` PVC must be sized separately. Ensure the chosen
Kubernetes node can satisfy the requests after system and other pod reservations.

(vector-compose-setup)=
## Docker Compose

Copy and complete `deploy/standalone/.env.example` as usual. Set:

```dotenv
VECTOR_DB_BACKEND=lancedb
LANCEDB_URI=/app/data/lancedb
LANCEDB_API_CPUS=4
LANCEDB_API_MEMORY=8g
LANCEDB_API_WORKERS=1
```

`LANCEDB_INDEX_CACHE_BYTES` and `LANCEDB_METADATA_CACHE_BYTES` optionally size
the native Lance Session caches in **bytes**. Empty values retain the SDK
defaults. When only one budget is supplied, the other uses the pinned
LanceDB 0.40.0 default: 6 GiB for index data or 1 GiB for metadata. Zero disables
the corresponding cache. In Helm, use quoted decimal strings for
`lancedb.indexCacheBytes` and `lancedb.metadataCacheBytes`. Restart the API to
apply a changed budget; data does not need reimporting or index rebuilding.

Stores with the same explicit budgets share one native Session per API worker,
including indexing and retrieval pipelines. Other workers and different
budgets use separate caches. Construct stores after worker startup; native
connections must not be inherited across a process fork. Queries still open
their own table handles and observe committed changes; this does not cache
query results or change IVF_FLAT, probe counts or consistency settings.

Leave memory for active query buffers, partition decoding and the application
in addition to these cache budgets. They are not process RSS or container memory
limits. OS file-cache residency does not imply that decoded index partitions
fit in the native cache. Cache sizing does not remove the cost of scoring all
probed vectors and needs validation against both ingestion and search workloads.

Run from the repository root:

```bash
deploy/standalone/compose.sh config --services
deploy/standalone/compose.sh up -d --build
curl --fail http://localhost:8888/v1/ready
```

Build `python-base:3.10` from `docker/base/python-base.Dockerfile` before
building the API if it has not been rebuilt with the new dependency lock.
The launcher reads Compose's `.env` selection; an exported
`VECTOR_DB_BACKEND` overrides it. Existing `deploy/standalone/compose.sh up -d` also uses
the launcher. Set `VECTOR_DB_BACKEND=milvus` to select Milvus for a **fresh,
separate deployment**.

Compose 2.24.4 or newer is required. The launcher adds
`lancedb-compose.yml` after the base file and excludes Milvus and etcd from the
active services. For a remotely hosted Cosmos Reason service, set
`CVDS_REMOTE_CR2=true` and configure the existing remote model URLs; the
launcher applies `remote-cr2-override.yml` before the LanceDB override.

For direct Compose commands, use the same explicit file list:

```bash
cd deploy/standalone
docker compose -f docker-compose.build.yml -f lancedb-compose.yml up -d
```

Setting the environment variable while using only the base Compose file does
not remove the Milvus services. Use the launcher or the override file. Do not
enable the internal `milvus-only` profile in a LanceDB deployment.

LanceDB files live in the named `lancedb_data` volume. The image initializes
the mount point as `appuser`, so a newly created volume is writable without
changing the user identity of existing Milvus deployments. Use the supplied
path with this Compose preset. For custom bind mounts, create a dedicated
directory owned by the image's `appuser` before mounting it.

Stop without deleting persistent data:

```bash
deploy/standalone/compose.sh down
```

`down -v`, `deploy/standalone/compose.sh down`, and `deploy/standalone/compose.sh down --volumes`
delete test data. They are not restart or backup commands.

## Helm and EKS

For the standard fresh-cluster bringup, export `VECTOR_DB_BACKEND=lancedb`
before running the existing bringup workflow. Both `make_cluster.sh` and
`k8s_up.sh` resolve the effective Helm selection: the former omits the Milvus
GPU/query pools, and the latter skips Milvus installation and its readiness
wait. Existing model pools, PostgreSQL and the API remain configured.

For an independently managed chart, use these overrides with the existing
release values and required refinement settings:

```yaml
vectorDatabase:
  backend: lancedb
replicaCount: 1
lancedb:
  uri: /app/data/lancedb
  workers: 1
  resources:
    requests: {cpu: "4", memory: 8Gi}
    limits: {cpu: "4", memory: 8Gi}
  persistence:
    existingClaim: ""
    storageClassName: high-perf-gp3
    size: 100Gi
```

From the repository root, set the CDS registry variables from [the image guide](build-images.md#use-your-registry-with-helm) and render before deployment:

```bash
helm template visual-search infra/blueprint/bringup/visual-search \
  -f infra/blueprint/bringup/values.yaml \
  --set-string visualSearch.image.repository="${VISUAL_SEARCH_IMAGE_REPOSITORY:?Set the CDS image repository}" \
  --set-string visualSearch.image.tag="${VISUAL_SEARCH_IMAGE_TAG:?Set the CDS image tag}" \
  --set vectorDatabase.backend=lancedb \
  --set refinement.enabled=false
```

This example disables refinement only for the standalone render. Preserve the
intended refinement setting and its media allowlist in the actual deployment.
Point `visualSearch.image` to your newly built and validated backend image.

The LanceDB chart creates a retained `visual-search-lancedb` ReadWriteOnce PVC,
uses a `Recreate` deployment strategy, and rejects `replicaCount` other than 1.
An init container from the **same API image** sets the mount-root ownership
to that image's `appuser`; it runs as root only for that operation. The API
continues running as `appuser`. Set `lancedb.persistence.existingClaim` when
restoring or reusing a retained claim. Storage class availability and PVC
binding must be verified on the selected cluster before runtime readiness is
claimed. `/v1/ready` checks the selected store; readiness probes include
`FASTAPI_ROOT_PATH` when configured (for example, `/api/v1/ready`). `/health`
remains process liveness.

The full-cluster `shutdown_sequence.sh` explicitly deletes all PVCs, including
retained LanceDB claims. A normal `helm uninstall visual-search` retains the
LanceDB PVC. Back up before full-cluster teardown.

## Supported concurrency and durability

This integration supports one API container/pod with multiple Gunicorn
workers, all using the same local POSIX filesystem. API initialization occurs
inside workers, after Gunicorn forks. Registry and table mutations use
process-safe locks; reads check the latest committed Lance version. Do not
preload the application into Gunicorn's parent process.

The supported Helm volume is an EBS-backed filesystem attached to one API
pod. Horizontal API scaling, NFS/RWX volumes, object-store Lance URIs, and
Enterprise/Cloud `db://` endpoints are not supported by this integration.
Changing replica count does not turn embedded LanceDB into a distributed
service. The independent refinement worker continues to use PostgreSQL and
does not need the Lance volume.

Persistence across process restarts is not high availability. The API pod and
its writable volume remain a single serving failure domain; an EBS-backed
deployment also depends on volume attachment and availability-zone recovery.
`Recreate` upgrades interrupt serving. Define and test a restore-time target
and acceptable data-loss window using the backup procedure below. No automatic
database failover or cross-zone replica is provided by this preset.

`POST /v1/insert-data` validates the supplied S3 paths and Parquet schema before
returning HTTP 202. For LanceDB, admission reads the footer rather than scanning
every vector. Each asynchronous job validates row values as it imports them.
A 202 response acknowledges the job; it does not certify valid data or search
readiness. By default, Lance admission rejects Parquet footers larger than
128 MiB before parsing their metadata; split such inputs into smaller files or
adjust the footer limit below after checking memory requirements. This bounds
footer input, not the reader's total memory use. The endpoint submits one
asynchronous job per file. The response's `job_ids` lists all submitted jobs in
request order; the legacy `job_id` is the first. Poll each job through
`GET /v1/job-status/{job_id}` or list jobs with `GET /v1/jobs`.

For Milvus, `completed` / 100 requires a successful refresh of the loaded
collection so imported rows are queryable. A `persisted` / 99 response means
Milvus has imported the data but CVDS has not yet confirmed query visibility;
retry status polling, not the import. Status reads do not load released or
deleted collections or partitions. The target partitions must be loaded both
before and after refresh. If the server omits an import's partition identity,
CVDS conservatively requires all of that collection's partitions to be loaded;
a collection-level `Loaded` state alone does not establish visibility. Load the
required partitions before confirming the job. Completed status includes the
collection name, including after an API worker restart.
Temporary refresh deadlines, unavailable transport, service startup/restart
responses (`NotReadyServe`, `ServiceUnavailable`), and rate limits remain
`persisted`. A nonretryable visibility error returns `failed` / 99 with a
sanitized explanation: the rows were persisted, but making them queryable
failed. Contact an operator and do not resubmit the import. A later status
poll rechecks visibility after repair; failed checks are not cached.
Successful visibility receipts are bounded and process-local, so a worker
restart or receipt eviction can temporarily return a completed job to
`persisted` while visibility is rechecked. A receipt records visibility at
completion; it does not prevent a later explicit collection release or deletion.
The Milvus job metadata REST endpoint must be reachable using the configured
database and credentials. With `MILVUS_CERTS_PATH`, CVDS uses HTTPS and verifies
the CA and client certificates; the URI hostname must match `MILVUS_SERVER`
when that TLS server name is configured.

Lance imports execute inside CVDS, with one importer thread per API process
and Lance URI. The pending queue and source credentials are in memory; job
status, owner process identity, and collection generation are persisted in
the local `_cvds_bulk_jobs` registry. Import workers keep vector data in Arrow
buffers and, by default, bound each batch by vector dimension: at most 65,536
rows and about 64 MiB of vector values, plus metadata and conversion buffers.
Parquet prefetching is disabled so the reader does not prebuffer the whole input.
S3 reads also disable s3fs read-ahead: Parquet seeks between column chunks,
and speculative adjacent reads can repeatedly transfer the same bytes.
Storage credentials and endpoint options are preserved; local-file reads
retain their existing behavior.
Writes use the same URI-wide write lock as other mutations. Jobs
compete with API work for resources; this integration does not provide a
separate import service or bounded admission queue.

The following settings tune import bounds for the deployment. Set the environment
variables in Compose or the corresponding `lancedb.bulkImport` values in Helm:

| Environment variable | Helm value under `lancedb.bulkImport` | Default | Controls |
| --- | --- | ---: | --- |
| `LANCEDB_BULK_BATCH_BYTES` | `batchBytes` | `67108864` (64 MiB) | Target vector payload bytes per decoded batch; batch row count also depends on vector dimension |
| `LANCEDB_BULK_MAX_BATCH_ROWS` | `maxBatchRows` | `65536` | Maximum decoded rows per batch |
| `LANCEDB_BULK_PENDING_ROWS` | `pendingRows` | `1024` | Maximum sorted rows retained between batches to absorb nearby out-of-order IDs; `0` disables this carryover |
| `LANCEDB_BULK_MAX_FOOTER_BYTES` | `maxFooterBytes` | `134217728` (128 MiB) | Maximum accepted serialized Parquet footer size before metadata decoding |

These values are read and validated once when a Lance store is constructed.
Restart or recreate the API processes after changing them. Values must be
positive integers, except `pendingRows`, which also accepts zero; invalid values
fail store initialization. Compose applies defaults only to unset variables, so
an explicitly empty value also reaches this validation.

The batch byte target covers vector payload, not total process memory. Metadata,
Arrow/decompression and conversion buffers, indexes, query work, and retained
carryover require additional memory. The pending cap is an actual row count,
independent of the decoded batch size, and may exceed it. Lowering the batch byte
target does not lower that carryover cap. Likewise the footer cap limits serialized
metadata size, not the full memory needed to decode it. Keep the API/container
memory limit and the combined query/import workload in view when tuning these
bounds.

For an empty destination, the importer checks ID uniqueness and committed ID
ranges before using native append. A bounded pending tail handles nearby
out-of-order IDs. Existing IDs and arbitrary overlapping ranges use a merge;
the last occurrence of an ID wins. Successful imports persist the proven maximum
ID with the exact table version, allowing subsequent file jobs and restarted API
processes to append IDs above that bound. Another table commit invalidates the
bound and restores merge behavior; existing collections without a valid bound
also use merges. Tables with caption vectors retain the caption-aware merge path.
An ID BTree supports merge lookup: pure append loads defer its initial construction
until finalization, while later jobs extend it with unindexed rows. Final ID-index
creation or extension must succeed before a job is
marked completed; failure leaves the job failed even if all input rows were
written. Caption preservation and invalidation follow the same rules as ordinary
visual writes.

Progress and the current stage are visible through the job APIs. Progress is
recorded during import and stays below 100 until the final index
build and flush succeed. `completed` means that final work finished; successful
submission or a visible row count does not. Progress is not a durable resume
checkpoint or a count of unique rows. Internal `rows_read` counts source rows;
`rows_written` counts committed input operations after each batch's duplicate
resolution and can count the same ID more than once. Vector index maintenance is
deferred until each job finishes. The first job with enough rows builds the index;
later jobs add index segments for unindexed rows while retaining the existing IVF
centroids. The collection's selected index type and distance metric remain
unchanged. Searches during an unfinished load can still be
expensive because newly written rows are not yet vector-indexed.

An import is not one transaction: earlier batches remain committed if a later
batch fails. When polling/listing detects that an owning process has stopped,
its unfinished jobs are marked failed. Another API worker does not resume them
automatically. Resubmit the same immutable source files with stable IDs and the
required credentials to create new jobs and upsert already committed rows.
There is no automatic retry, cancellation API, or persisted row-level resume
position. Each job is bound to that table's creation generation: deleting and
recreating the same collection ID cannot redirect an old job into the new table.
Pending jobs from an older image without a generation must be resubmitted after
upgrade. Completed job records remain readable after restart.

The caption `POST /v1/collections/{collection_id}/caption-embeddings/bulk-insert`
route is synchronous despite its name: it reads the Parquet files, calls the
embedding service, writes caption fields, and synchronizes PostgreSQL before
returning counts. It does not create jobs in the generic import registry.
Lance caption imports update base-table caption fields and then PostgreSQL;
schema/configuration changes and these writes are not one transaction across
stores. An interrupted caption upload can require replay and verification of
both the base table and PostgreSQL. Milvus retains its separate companion-vector,
base-metadata, and PostgreSQL writes.

Collection registry and physical-table creation are separate commits too. If
the API process exits during creation, the requested ID can remain reserved
without a usable collection. Stop competing requests, inspect the Lance store
and logs for that known ID, and confirm that no completed collection/data is
being discarded. Delete that incomplete collection through
`DELETE /v1/collections/{collection_id}` and repeat the original create request.
Do not apply this recovery procedure to an ambiguous or populated collection.

Within a running Lance deployment, collection creation holds the same
process-safe lock as deletion until initialization or rollback finishes. This
prevents a failed creator from deleting a replacement collection. All pipeline
store declarations, including explicit Lance declarations, bind to the
deployment's `LANCEDB_URI` so registries and lifecycle locks share one directory.

LanceDB's [consistency documentation](https://docs.lancedb.com/tables/consistency)
explains why the default connection would otherwise retain stale views of
other workers' writes. Its [performance guide](https://docs.lancedb.com/performance)
documents native thread-pool/fork restrictions and index maintenance. The
worker count, local storage, and index choices are part of any latency result.

## Create collections and re-index

Keep the existing pipeline IDs for API compatibility, including their legacy
`_milvus` suffix. The deployment selection determines their storage backend.
The CLI's default collection configuration works with either backend. To
specify the LanceDB index settings explicitly, use the compatible preset:

```bash
cds collections create --pipeline cosmos_video_search_milvus \
  --name my-lance-videos \
  --config-yaml src/visual_search/client/datasets/simple_lancedb.yaml
```

The preset and newly created collections with no `index_type` specified use
`IVF_FLAT` with 32 partitions. Searches probe **all partitions** by default,
preserving exact search; reducing `nprobe`/`nprobes` explicitly opts into an
approximate search. The pipeline retains its existing metric and embedding
dimension. Explicit `FLAT` requests and existing collections retain their
stored settings. Reopening an old collection does not migrate its index.

Bulk import builds or extends the visual index before marking a job `Completed`. After
a series of document uploads or updates, call the existing flush API to bring
the whole collection into the index:

```bash
curl --fail --request POST \
  "$CVDS_API_BASE/admin/collections/$COLLECTION_ID/flush"
```

`CVDS_API_BASE` includes `/v1`. Flush blocks while index maintenance runs and
holds the deployment's write lock. Account for build time, temporary disk space,
and memory separately from query latency. Newly appended/replaced rows remain
searchable before flush, but scanning their unindexed tail can increase latency.
Small collections below the partition count use exact scans until enough rows
exist to build the index. Flush uses the pinned Lance engine's index-only
maintenance operation: it does not retrain IVF centroids, merge existing index
segments, compact data files, or remove old versions. This avoids rebuilding the
whole index after every file; repeated imports accumulate index segments and
retained versions, whose query and storage costs require monitoring. Continuous
ingestion and changes in vector distribution need a measured maintenance and
retraining schedule; this adapter does
not inherit Milvus's background index management.

To adopt the indexed preset for an existing explicit `FLAT` collection, create
a separate collection with the new settings and replay retained data. The
adapter does not silently rewrite existing index configuration.

The supplied preset uses `metadata_config.fields: []`, so user metadata is
stored dynamically in JSON. Frequently filtered fields need their own index;
the vector index does not remove the cost of reading JSON for every row.

To index a numeric key while keeping the existing dynamic metadata payloads,
copy the preset and select the keys when creating a new collection:

```yaml
index_config:
  index_type: IVF_FLAT
  params:
    num_partitions: 32
  json_numeric_indexes:
    category: BTREE
metadata_config:
  allow_dynamic_schema: true
  fields: []
```

`json_numeric_indexes` accepts up to 16 literal, top-level dynamic keys, each
containing 1-256 UTF-8 bytes. It
does not interpret its keys as dotted paths or JSONPath expressions. Declared
fields, internal fields, `caption`, and `caption_model` are excluded. Only
`BTREE` is supported. The original JSON remains authoritative and is returned
unchanged; internal numeric columns are excluded from public results.

Each selected key adds a nullable DOUBLE column, derived atomically with the
document's JSON, and a scalar index built during flush. For bounded numeric
visual-search filters, CVDS pins a consistent table snapshot and checks whether
any referenced projection has missing values. Only when that count is zero
does it evaluate the comparison directly on the numeric columns. The check and
search share the same snapshot, so a concurrent write cannot invalidate it.
This is checked on each search; it does not cache query results.

Numeric-looking strings and booleans are not converted into numbers. Any
missing, invalid or legacy unpopulated projection retains the original JSON
residual for that query, after the index narrows candidates. Other read/delete
paths also retain that residual. Large fallback sets can reduce the speedup.
Queries with numeric literals
at or beyond +/-2**53, unconfigured keys, nested paths and unsupported index
predicates retain the existing exact JSON evaluation. This is a selected-field
optimization, not a promise that arbitrary dynamic filters match Milvus.

Alternatively, declare a field's type when every document must contain a value
of that type, and index its physical column:

```yaml
index_config:
  index_type: IVF_FLAT
  params:
    num_partitions: 32
  scalar_indexes:
    category: BTREE
metadata_config:
  allow_dynamic_schema: true
  fields:
    - name: category
      dtype: INT64
```

Supply a valid integer `category` in every ingested document. This creates a
physical INT64 column while retaining other dynamic metadata such as clip and
source IDs. The filter adapter uses the declared column for `category`
comparisons; undeclared fields continue through the JSON filter path. The
optional `scalar_indexes` map adds a B-tree for the named physical column.
Compare both schemas and index configurations with your actual fields, filter
selectivity, vector distribution, and workload before choosing one. Declared
fields must be selected at collection creation; use a separate collection and
replay retained data when changing an existing collection's schema.

`scalar_indexes` supports `BTREE` on declared BOOL, integer, floating-point and
VARCHAR metadata fields. JSON, ARRAY, undeclared and internal fields are
rejected. Omit the map for no scalar indexes. This is a Lance-specific index
setting; Milvus retains its own index configuration.

Scalar indexes build or extend during explicit flush and before bulk jobs
report `Completed`, independently of the visual index and its minimum row
count. Ordinary writes do not refresh them; native searches include appended
and updated rows outside the existing index. Flush can increase ingestion time,
CPU, temporary disk use and retained index bytes. It does not compact or prune
versions. Creation persists the selected policy; reopening preserves it.
Existing collections keep their policy and require a separately created
collection plus replay to change it. Images predating `scalar_indexes` do not
implement this maintenance policy, and existing-collection API paths do not
universally reject newer configuration. Retain the previous collection and
image for rollback rather than running an older image against the new policy.

Both index policies are fixed at collection creation. Existing collections do
not acquire projections or scalar indexes automatically; create a separate
collection and replay retained data to adopt them. Indexed numeric projections
add stored values and index files, as well as work during writes and flush.
Measure those costs separately from query latency.

Declaring a field changes the metadata contract, so faster typed-field results
do not establish parity for the original dynamic-JSON workload. Dynamic
projection results also require the specified index configuration and a
completed flush. Unindexed JSON predicates still scan values. For a strict
no-degradation requirement, retain Milvus for workloads whose unchanged
acceptance tests remain slower on LanceDB.

Integer fields and integer arrays require integer values; fractional values
are rejected before the batch commits. Reads return the stored typed value,
including float32 rounding for `FLOAT` fields, so returned metadata and filter
predicates agree. Values that overflow a floating-point field are rejected.
`ARRAY(JSON)` metadata is rejected at collection creation because the adapter
cannot round-trip it. Use a JSON field for nested data or an array of a supported
scalar type.

A separate paired 100k-row diagnostic used the same category filter, vectors,
and exact search with one worker/client: declaring `category` as INT64 reduced
API p95 from 481 ms to 46 ms, with all 256 queries in each case matching the
exact top20 oracle. This small, warm local comparison supports testing typed
fields; it does not establish the same improvement at 1M rows or under higher
concurrency. Raw results and methodology are linked from MR901 above.

To choose a different partition count, use:

```yaml
index_config:
  index_type: IVF_FLAT
  params:
    num_partitions: 64
```

Select partition count for your corpus size and measure recall along with
latency. The default query still visits all configured partitions; a smaller
explicit probe count trades recall for speed and requires separate validation.
Milvus-specific GPU_CAGRA, IVF_SQ8, `mmap.enabled`, and nested `nlist`
settings are rejected for LanceDB. Do not reuse a Milvus collection YAML
without replacing its index settings.

`search_params` controls the visual vector index. LanceDB caption-column search
is exact; visual-index IVF probe and grouping settings do not apply to it.
Milvus retains its existing caption companion index and search behavior.

Custom `COSINE` pipelines require nonzero stored and query vectors. Zero
vectors have undefined cosine similarity and are rejected; the standard `IP`
pipelines retain their existing behavior.

The LanceDB filter adapter supports comparisons (`==`, `!=`, `>`, `>=`, `<`,
`<=`), `IN`/`NOT IN`, `LIKE`/`NOT LIKE`, and boolean `AND`/`OR`/`NOT`.
Nested metadata can use dotted or quoted-bracket object paths and zero-based
array indexes. `JSON_CONTAINS` and `ARRAY_CONTAINS`, including their `_ALL`
and `_ANY` forms, accept finite scalar values; `_ALL`/`_ANY` require between
1 and 256 values. Arbitrary Milvus functions, arithmetic, and nested list/object
containment operands are rejected. Validate your application's expressions
against this supported grammar before switching backends.

Existing Milvus collections are not automatically migrated. Deploy LanceDB
with its own clean Lance volume **and PostgreSQL database**, create projects,
datasets, and collections through the unchanged APIs, and replay ingestion
from retained source media/metadata. Upload captions and caption embeddings
through the normal APIs using the same model provider. Verify document/vector
counts, search/filter results, caption modes, and access to the original media
before moving traffic. Do not point two backends at a shared metadata database
or flip a live deployment's selector while reusing its registry/metadata state.

## Caption embeddings on LanceDB

The caption upload and S3 bulk-insert APIs embed caption text through the
configured external caption embedding service. For LanceDB, they add a nullable
`caption_embedding` vector column to the **existing base collection table**.
They do not create a `<collection>_caption_emb` table. The existing visual
`embedding` column is preserved and may have a different dimension. Caption
dimension and internal clip/provenance fields are stored separately; ordinary
document responses and `reconstruct` continue to expose the visual embedding.

One clip can correspond to several base rows. A caption upload matches metadata
`clip_id`, document ID, or metadata `source_id` and applies to all matching rows.
Multiple uploaded clip IDs that ambiguously match one base row reject the batch.
Its response distinguishes uploaded
caption rows (`rows_indexed`) from matched base rows
(`documents_metadata_updated`). Unknown clip IDs reject the entire caption
batch with HTTP 409, as do dimension changes while existing caption vectors
remain. Clear caption embeddings before switching dimension. Create
the base documents before uploading their captions. Re-uploading a clip replaces
its caption vector without replacing its visual vector. Rows without a caption
vector are excluded from semantic caption search, including newly inserted rows
that share an already-captioned clip ID; upload captions again to annotate them.

Caption search uses the caption column and the existing metric, applies base
filters, and retains the existing semantic/hybrid API modes. The visual and
caption embeddings remain distinct vector spaces. Hit search and the subsequent
document fetch are separate reads: a concurrent caption replacement can pair
an earlier similarity score with newer document metadata. An atomic same-table
caption write does not make the whole search request a pinned snapshot.
Use the same caption model
for upload and query; a matching dimension does not establish model
compatibility. The upload's `model_name` remains caller-supplied caption
provenance, not an enforced embedding-model revision. Ordinary VLM caption
generation does not automatically populate this vector column. The earlier
latency reports above did not measure this caption-column workflow.

`DELETE /v1/collections/{collection_id}/caption-embeddings` removes both caption
representations from the selected collection: semantic vectors, caption text
metadata, and collection-owned PostgreSQL keyword captions. It preserves the
base documents, visual vectors, unrelated metadata, and other collections,
including collections that use the same clip IDs. Lance clears its caption
columns and returns `cleared_field: "caption_embedding"` with `rows_cleared`;
Milvus drops the selected companion and returns `dropped_collection` when one
existed. Both return `documents_metadata_cleared`,
`keyword_caption_rows_deleted`, and `keyword_clips_deleted`.

An existing collection with no captions returns HTTP 200; a missing collection
returns 404. When no caption vectors remain, semantic caption search returns
404 until a new upload. Legacy global keyword-only captions remain available
to their existing global API and other collections, but the deleted collection
no longer falls back to them, even after a new scoped upload.

If either backend cleanup fails, the API returns 503 and keeps a durable pending
deletion. New caption uploads to that collection return 409 until DELETE is
retried successfully. PostgreSQL keyword counts are retained across retry;
native vector/metadata counts report work completed by the successful attempt.
The operation has no distributed rollback: a failed attempt may already have
removed some caption data. A DELETE issued after a later successful upload is
a new deletion, not replay of the earlier operation. Standalone keyword upload
APIs retain their existing contract and are not deprecated by this change.

Before deleting captions, finish all backend-native asynchronous bulk imports
of preembedded data for the selected collection. These jobs do not hold the
caption lifecycle lock for their lifetime and can republish imported caption
metadata after deletion. Wait for every import job to complete before DELETE.

Milvus caption metadata synchronization and semantic/BM25 identity fetches set
`expr_use_json_stats=false` on their queries to preserve all matching clip views.
Milvus 2.6.4 can omit dynamic-string `IN` matches after JSON statistics load;
[upstream fix #45956](https://github.com/milvus-io/milvus/pull/45956) is included
in 2.6.7. This compatibility override trades JSON-statistics acceleration for
correct caption identity results and remains active on newer servers. Generic
filters, numeric visual-search queries, and LanceDB retain their existing query
settings; other Milvus string-`IN` predicates still depend on the server version.

Native Lance ID upserts preserve existing caption vectors when the row's
caption text/model and clip/source identity remain unchanged. Changing that
binding clears the stale vector and requires a caption re-upload. The public
document-upload API has different
replacement semantics: it deletes an existing document before inserting the
replacement, so that row loses its caption vector. Re-upload captions after
replacing documents through that API. Do not treat public replacement as an
atomic update. Collection copy through the native helper preserves caption
fields and their dimension configuration.

Earlier versions of this Lance integration created caption companion tables.
The column-based path rejects those legacy companions rather than silently
ignoring, deleting, or migrating them. Before upgrading such a deployment,
retain the source caption Parquet and take a coherent backup. Using the prior
image, delete the affected caption companion through the caption-embeddings
DELETE endpoint, then upgrade and re-upload the retained captions into the
base table. Quiesce competing writes during this transition and verify both
semantic and keyword results afterwards. PostgreSQL caption imports retain
their append behavior, so replay can add duplicate text-history rows.

## Back up and restore

A coherent backup includes the entire Lance directory, its corresponding
PostgreSQL database, service configuration/secrets, and retained object-store
media. Table-version files alone are not a database backup. Quiesce external
ingestion, stop the API and refinement workers, and prevent maintenance writes
while taking both database backups. Copy all Lance files, including hidden
files and manifests. Do not run compaction/cleanup during the copy.

For Compose, from the repository root, with the deployment already configured
for LanceDB:

```bash
mkdir -p backups/lancedb
deploy/standalone/compose.sh stop visual-search refinement-worker
deploy/standalone/compose.sh run --rm --no-deps --entrypoint tar visual-search \
  -C /app/data/lancedb -czf - . > backups/lancedb/lancedb.tar.gz
deploy/standalone/compose.sh exec -T metadata-db sh -c \
  'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"' > backups/lancedb/postgres.sql
deploy/standalone/compose.sh up -d
```

Restore only into an empty, separate deployment using the matching image and
configuration. Start PostgreSQL first; keep the API/refinement workers stopped:

```bash
deploy/standalone/compose.sh up -d --wait metadata-db
deploy/standalone/compose.sh run --rm -T --no-deps --entrypoint sh visual-search \
  -ec 'test -z "$(ls -A /app/data/lancedb)"; tar -C /app/data/lancedb -xzf -' \
  < backups/lancedb/lancedb.tar.gz
deploy/standalone/compose.sh exec -T metadata-db sh -c \
  'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" "$POSTGRES_DB"' \
  < backups/lancedb/postgres.sql
deploy/standalone/compose.sh up -d
curl --fail http://localhost:8888/v1/ready
```

For EKS, stop writers and scale the API/refinement deployments to zero in the
verified namespace. Snapshot the Lance PVC and PostgreSQL volume/database as
one quiesced backup set. Restore into fresh claims and select the Lance claim
using `lancedb.persistence.existingClaim`; never mount one RWO claim into two
active API deployments. Keep the old deployment/claims until restored registry
counts, collection counts, representative filtered/vector/caption searches,
and media access match the backup baseline. Record the backup timestamp,
image digests, database versions, and verification output.

Rollback to Milvus means routing traffic back to the preserved Milvus
deployment and its matching PostgreSQL state. It is not an in-place conversion
of Lance files or an automatic replay of writes made after the traffic switch.

## Moving a LanceDB collection to Milvus

Changing `VECTOR_DB_BACKEND` does not migrate data. Use a separate Milvus deployment
and PostgreSQL database; preserve the Lance deployment and its backups for rollback.
Recreate projects, datasets and collections through the public APIs. Keep document
IDs, clip/source aliases, camera/timing metadata and media URLs unchanged; record
old-to-new collection IDs. Collection/project/dataset registries live in the selected
vector backend; PostgreSQL caption/FTS, annotations and classifier state are separate.
The steps below migrate visual rows and current semantic captions, not those other
registries or historical caption/annotation state.

Prefer replaying retained immutable visual Parquet files that represent the desired
current collection, with the original visual model, dimension and metric. Recover the
original collection-create payload and pipeline configuration: `GET /v1/collections`
does **not** return the metadata/index schema. A Lance backup's `_cvds_table_config`
contains those storage settings; its `generation` UUID is a lifecycle guard, not an
embedding-model identifier, and must not be copied into the new backend.

If retained files are unavailable, quiesce writers/imports, snapshot the complete Lance
directory, then export the backup with the CVDS image's pinned Python dependencies.
This bounded example supports **only the default dynamic metadata schema** (no typed
fields). Save it as `export_lance.py`, then run
`python export_lance.py /backup/lance PHYSICAL_TABLE /new/export-dir`. Resolve
`PHYSICAL_TABLE` with CVDS `create_safe_name(collection_id)`; it is not necessarily the
API UUID. Export artifacts are usable only when `complete.json` exists.

```python
"""Offline example for this CVDS schema; run only against a quiesced backup."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import lancedb
import pyarrow as pa
import pyarrow.parquet as pq

snapshot, name, destination = sys.argv[1:]
out = Path(destination)
out.mkdir(parents=True, exist_ok=False)
db = lancedb.connect(snapshot)
table = db.open_table(name)
config_rows = db.open_table("_cvds_table_config").search().where(
    "id = '" + name.replace("'", "''") + "'"
).limit(2).to_list()
if len(config_rows) != 1:
    raise ValueError("Missing or ambiguous source schema configuration")
config = json.loads(config_rows[0]["data"])
if config["metadata"]["fields"] or not config["metadata"]["allow_dynamic_schema"]:
    raise ValueError("Example requires dynamic metadata with no declared fields")
visual_schema = pa.schema([
    ("id", pa.string()),
    ("embedding", pa.list_(pa.float32())),
    ("$meta", pa.string()),
])
caption_schema = pa.schema([(key, pa.string()) for key in (
    "clip_id", "caption", "model_name", "data_source"
)])
seen = sqlite3.connect(out / "caption-dedup.sqlite")
seen.execute("CREATE TABLE captions (id TEXT PRIMARY KEY, payload TEXT, vector_hash TEXT)")
rows = captioned_rows = 0
batches = table.search().limit(None).to_batches(batch_size=1024)
for part, batch in enumerate(batches):
    visuals = []
    for row in batch.to_pylist():
        meta = json.loads(row.get("_cvds_meta") or "{}")
        if row.get("content") is not None:
            meta["content"] = row["content"]
        visuals.append({"id": row["id"], "embedding": row["embedding"],
                        "$meta": json.dumps(meta, allow_nan=False)})
        if row.get("caption_embedding") is None:
            continue
        values = [row["_cvds_caption_clip_id"], meta.get("caption"),
                  row["_cvds_caption_model"], row["_cvds_caption_source"]]
        if not all(isinstance(value, str) for value in values) or not all(
            value.strip() for value in values[:2]
        ):
            raise ValueError(f"Missing caption text/provenance for {row['id']}")
        payload = json.dumps(dict(zip(caption_schema.names, values)), sort_keys=True)
        digest = hashlib.sha256(json.dumps(row["caption_embedding"]).encode()).hexdigest()
        prior = seen.execute("SELECT payload, vector_hash FROM captions WHERE id=?",
                             (values[0],)).fetchone()
        if prior and prior != (payload, digest):
            raise ValueError(f"Conflicting caption rows for binding {values[0]}")
        seen.execute("INSERT OR IGNORE INTO captions VALUES (?,?,?)",
                     (values[0], payload, digest))
        captioned_rows += 1
    pq.write_table(pa.Table.from_pylist(visuals, schema=visual_schema),
                   out / f"visual-{part:06d}.parquet")
    rows += len(visuals)
    seen.commit()
cursor = seen.execute("SELECT payload FROM captions ORDER BY id")
part = clips = 0
while captions := cursor.fetchmany(1024):
    pq.write_table(pa.Table.from_pylist([json.loads(item[0]) for item in captions],
                                      schema=caption_schema),
                   out / f"captions-{part:06d}.parquet")
    clips += len(captions)
    part += 1
seen.close()
if rows != table.count_rows():
    raise ValueError("Snapshot row count changed during export")
(out / "complete.json").write_text(json.dumps({
    "table": name, "version": table.version, "config": config,
    "visual_rows": rows, "captioned_base_rows": captioned_rows,
    "caption_bindings": clips,
}, indent=2))
```

Each visual file has `id`, `embedding` and JSON-encoded `$meta`; internal Lance columns
are excluded. Export vectors as variable-length Arrow `list<float32>` for Milvus
bulk Parquet import, keeping every vector at the configured dimension. Lance
stores fixed-size vector lists internally; Milvus 2.6.4 rejects that fixed-size
Parquet encoding. The example preserves nested JSON and physical `content`. For typed
schemas, stop and adapt the export: declared fields must be top-level Parquet columns
of the destination types, decoded from authoritative physical columns (including
scalar JSON), and `$meta` must contain only dynamic fields. Do not simply rename
`_cvds_meta` for typed collections: its old numeric values can differ from stored
float32 values. Validate each custom schema on an isolated destination first.

Create a fresh destination through `POST /v1/collections` using the same pipeline and
metadata contract, with a **Milvus-supported** index config (`FLAT` is useful for
initial parity checks). Upload all `visual-*.parquet` shards to a new immutable S3
prefix in **Milvus's configured import bucket**. Submit their full S3 paths to
`POST /v1/insert-data` as `{"collection_name":"DESTINATION_API_ID",
"parquet_paths":["s3://configured-bucket/prefix/visual-000000.parquet"]}`. Include the
usual storage credentials only as needed. Milvus workers must reach that bucket;
API credentials/endpoint alone do not reconfigure Milvus object storage. Poll **every**
returned `job_ids` entry via `GET /v1/job-status/{job_id}` until completed, then verify
all rows are visible before importing captions. A failed import is not a completed
migration; avoid blindly replaying completed Milvus bulk jobs into the same target.

Caption mapping is deliberately separate: `_cvds_caption_clip_id` becomes the
companion `id` and `clip_id`; caption text is re-embedded into companion `embedding`;
`_cvds_caption_model`/`_cvds_caption_source` become `model_name`/`data_source`.
The exporter deduplicates repeated camera/patch rows by the **stored caption binding**
and rejects conflicting text, provenance or source vectors for one binding. It exports
only rows with active caption vectors. Audit document-ID/clip-ID/source-ID alias
collisions and uncaptioned rows sharing those aliases: the upload matches all eligible
base rows, which can expand caption coverage relative to a sparse source snapshot.
Resolve these cases before replay; this example does not implement a general migration
planner or preserve arbitrary partial per-row caption coverage.

Upload each `captions-*.parquet` shard through
`POST /v1/collections/{destination_id}/caption-embeddings/upload` (multipart field
`file`). This creates/updates `<safe_destination_id>_caption_emb`, synchronizes base
caption metadata, and populates the destination PostgreSQL keyword index. There is
**no public raw-caption-vector import route**: configure the intended
`CAPTION_EMBED_NIM_URL`, `CAPTION_EMBED_MODEL` and `CAPTION_EMBED_DIM` first. The file's
`model_name` describes caption provenance; it does not select the embedding model.
Re-embedding may change vectors. Do not upload all caption shards as one unbounded
bulk request: that endpoint concatenates its files in memory. Keep each shard below
the upload limit (500 MiB) and measured API memory budget.

Before moving traffic, compare visual row counts/IDs, metadata/media access, exact
visual retrieval and filter results, distinct caption bindings versus companion row
counts, and semantic/keyword/hybrid results. Keep source backup/version, output
checksums, model image/config provenance, all job IDs and validation results. Switch
traffic only after acceptance; rollback sends traffic to the preserved Lance
application and its matching PostgreSQL database.

## Project payload maintenance

Milvus project writes can retain unreferenced payload generations after an
interrupted publication or deletion. Use the [project payload maintenance
runbook](../guides/project-payload-maintenance.md) to audit and reconcile them
with all project writers paused. The runbook also explains partial project-list
responses when an individual stored project is unavailable.
