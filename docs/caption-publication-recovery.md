# Durable caption publication after document upload

`POST /v1/collections/{collection_id}/documents` preserves saved visual documents
when the final keyword-caption publication fails. It returns the saved document
IDs and `caption_publication_pending: true`. Clients must not repeat the upload
just to retry captions: the API worker retries the saved caption text without
calling the embedding or caption-generation model again.

```mermaid
sequenceDiagram
    participant Client
    participant API as Document upload
    participant PG as Caption PostgreSQL
    participant Vector as Milvus or LanceDB
    participant Worker as Caption recovery worker
    Client->>API: Upload documents
    API->>PG: Lock collection lifecycle
    API->>PG: Commit caption intent and document version
    API->>Vector: Save visual documents
    API->>PG: Publish captions + FTS + acknowledge intent atomically
    alt Publication succeeds
        API-->>Client: Saved IDs, caption_publication_pending=false
    else Publication fails
        API-->>Client: Saved IDs, caption_publication_pending=true
        Worker->>PG: Try collection lock; read bounded intent page
        Worker->>Vector: Read current document version
        Worker->>PG: Publish matching captions + FTS + acknowledge atomically
    end
```

## Persistence and recovery

The additive `collection_caption_publications` table records a generated
publication ID, an entry ID, collection deletion generation, caption text, model,
data source, clip identity, and the server's protected `indexed_at` value.
Supplied captions are recorded before document replacement; generated captions
are recorded by the generator before the downstream visual writer. A failure to
record an intent fails before that document's visual write. A visual-writer
failure still fails the request; any prepared intent remains available for
recovery of document versions that actually reached storage.

Caption insertion, full-text index updates, and removal of acknowledged intents
share one PostgreSQL transaction. A rollback leaves the intent intact. Replaying
an already acknowledged entry does nothing. Recovery does not re-enqueue entries
or generate new document IDs.

Each API process starts a recovery worker after pipelines load. It discovers the
configured caption databases (`CAPTION_PG_URL` and pipeline caption-generator
configuration), opens dedicated connections, and retries periodically. Work uses
bounded pages and rotating cursors, so an unresolved early entry does not starve
later entries. A busy collection or native Lance writer is skipped for a later
pass. Shutdown stops admission and waits for the bounded current pass.

For each entry, all matching visual rows must have the recorded `indexed_at`,
caption, caption model, and data source. Milvus reads use Strong consistency;
Lance reads hold its native write lock until publication completes. Missing,
changed, oversized, or unreadable identity matches remain pending. Absence is
not proof that an earlier remote write never completed. Retaining ambiguous
intents is deliberate; no retention timer silently discards captions.

## Deletion and concurrent writes

Collection-scoped PostgreSQL lifecycle locks serialize synchronous document
uploads, document deletes, metadata-update jobs, caption deletion, and recovery.
The lock order is PostgreSQL, then native Lance locks. Caption deletion increments
a durable generation and cancels pending publication in the same transaction,
so old work cannot restore deleted captions. Successful collection deletion and
unfiltered document deletion cancel all pending intents; individual document
deletion cancels the requested/actual document IDs. A narrow filtered delete
retains ambiguous intents, whose remaining visual rows must still pass the
version check.

A deployment with configured caption storage also takes this lifecycle lock for
caption-free document replacement. If that database is unavailable, these
mutations fail closed rather than racing recovery. Deployments with no caption
storage configured retain independent visual-only operation. Asynchronous Milvus
bulk imports and direct database writes are not coordinated by these lifecycle
locks. Prefer a separate collection. Same-collection native import maintenance
requires draining pending caption work and stopping the Search API processes
(which also stops recovery) until the import completes; stopping client uploads
alone does not stop the worker. There is no independent worker pause switch. A Strong
read verifies the current version; it is not a distributed transaction against
those independent writers. Native Lance imports share the write lock held by
recovery.

## Operations

A pending response is a successful document upload, not a request to re-upload.
Keyword search becomes available after caption storage recovers and the worker
publishes the matching entry. Investigate repeated `Caption recovery ... deferred`
messages or a growing/aging outbox. Logs identify exception types without
printing database URLs, document contents, or credentials.

For a read-only backlog check in the configured caption database/search path:

```sql
SELECT collection_id, count(*) AS pending_entries,
       min(created_at) AS oldest_pending
FROM collection_caption_publications
GROUP BY collection_id
ORDER BY oldest_pending;
```

Restore database/vector-store availability and keep an API worker running to
resume retries. Do not delete pending rows as a substitute for recovery. A
missing or changed document needs investigation; deliberate caption deletion
should use the collection caption-delete API, which also applies the generation
fence. No cluster provisioning or teardown is part of caption recovery.
