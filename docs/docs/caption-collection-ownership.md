# Collection-owned caption text

Keyword search uses PostgreSQL's `simple` lexical matching for membership;
BM25 ranks those matches when available. An English BM25 stop word or a zero
BM25 score does not exclude a matching caption. If BM25 reports corruption or
an index disappears during writer recovery, that request retries once using
`ts_rank` over the committed caption text. It preserves collection and source
filters without changing indexes or requiring an API restart. The fallback's
scores differ from BM25 scores; unrelated database failures still fail the
request. Index repair remains a writer operation.

Semantic captions already belong to a vector collection. Keyword caption text
now has an additive PostgreSQL ownership layer so two collections can contain
the same clip ID with different text. Search uses the requested collection ID,
including keyword-only search, vector/keyword intersection, union, and the
shared multi-collection retrieval path. Generated captions in the maintained
video pipeline also use collection ownership.

New semantic and generated captions belong to `collection_captions` and their
`collection_clip_fts` aggregate. Existing `captions` and `clip_fts` remain intact
for legacy clients. A collection reads its owned copy for a clip in preference
to legacy text. For clips it has not taken ownership of, legacy text remains
available until the collection explicitly deletes its captions. This preserves
existing indexed collections without guessing ownership of historical rows.

A complete collection-caption deletion removes its owned text and aggregate
rows and records `legacy_enabled=false` in `collection_caption_state`. This
marker remains after deletion, so another collection's legacy captions or a
later standalone keyword upload cannot restore keyword results in the cleared
collection. Re-uploaded owned captions become searchable in that collection;
legacy fallback stays disabled. Shared legacy rows remain available to other
collections and the global legacy API. This is collection-local removal, not a
physical purge of shared text from the deployment.

The global caption GET and statistics APIs include legacy and owned rows. Global
keyword search matches each collection's copy independently, combines matching
clip IDs, and keeps the best score per clip. It does not concatenate text across
unrelated collection copies to create artificial phrase matches. Collection
search never reads another collection's owned text. BM25 is retained where
available; the existing PostgreSQL tsvector/GIN fallback applies independently
to the scoped index.

Each collection has a PostgreSQL advisory lifecycle lock. Semantic upload,
caption generation, caption-bearing document replacement, and complete deletion
share this lock. Generation holds it through the downstream visual writer.
Caption-bearing writes require configured PostgreSQL storage; ordinary visual
uploads remain independent of caption storage. A pending deletion rejects new
caption writes before existing documents are replaced.

Deletion first commits the owned-text removal, legacy marker, and pending native
cleanup manifest in one PostgreSQL transaction. Native cleanup is a separate
storage operation; failures leave the manifest for an idempotent retry and block
new caption uploads. Only successful native cleanup clears the pending marker.
The stores do not provide a distributed transaction: partial deletion can be
visible after a failed request, which must be retried. Successful completion
must only be reported after native cleanup finishes.

The schema change creates additive tables and indexes at store initialization;
it does not rewrite historical rows. Older backend images cannot read newly
owned captions, so reverting to an older image loses their keyword visibility
until the newer image is restored. Preserve these tables during rollback.

Native PostgreSQL regression tests run with `make test-haystack-pg` and a
disposable `CAPTION_PG_URL`. They cover BM25 and GIN, shared clip IDs, legacy
fallback and suppression, deletion recovery, concurrent writers, HTTP keyword
modes, generator publication, and rejection before document replacement.

Caller-supplied document caption metadata is stored in the selected collection
once visual indexing succeeds, even when caption generation is disabled. A failed
visual write does not publish the supplied caption into keyword search.

The additive `delete_generation` state column advances once at the beginning of
each new deletion and remains after completion. Writers can compare a generation
captured before waiting for the collection lock to reject stale publication even
when the pending-delete marker has already been cleared.

Caption embedding uploads require every supplied clip ID to resolve to an
existing document in the selected collection on both Milvus and LanceDB.
Resolution prefers `clip_id`, then document ID, then an unambiguous `source_id`,
`filename`, `video_id`, or `parent_clip_id`. Unknown or ambiguous IDs reject the
whole request with HTTP 409 before inference, vector writes, or keyword writes.
A failure to read existing identities returns HTTP 503 without starting those
operations. Use visual indexing first, then upload the captions for those IDs.

Semantic vector storage remains backend-specific: Milvus uses a collection-owned
companion collection; LanceDB uses separate caption columns on the visual rows.
Deleting a collection removes its semantic vectors in either backend. Recreating
the same collection ID starts without semantic captions and requires re-upload;
other collections containing the same clip IDs keep their vectors. Milvus removes
its companion before removing the registry entry so failed companion cleanup can
be retried. Collection-local keyword deletion and its durable pending-cleanup
rules above remain in force.


### Caption identity and collection lifecycle

A caption upload may use a document ID, `clip_id`, or an unambiguous `source_id`,
`filename`, `video_id`, or `parent_clip_id`. One batch must use only one identity
for each base document. For example, uploading separate rows for both `clip`
and `doc` when `doc` has `clip_id=clip` returns HTTP 409 before inference or any
caption write; neither valid alias is reported as missing. This prevents two
caption rows from competing for Lance's one caption vector per visual row.
Lance visual updates and metadata patches preserve a caption only while its stored
binding still resolves to that row using the collection-wide identity rules and
the entire proposed batch. An alias remaining on the row is insufficient when
another document's primary identity takes precedence or the alias becomes
ambiguous. Changing an unrelated `clip_id` or `source_id` preserves a valid
filename-bound caption. Removing or shadowing the bound identity, or explicitly
changing caption text/model, invalidates its vector. This also applies to caption
owners outside the update batch when a new or changed row shadows their key.
After validating the full batch, writes clear these peers before publishing the
competing identities; metadata patches also write invalidated rows before other
groups. A later partial failure can leave captions cleared and require re-upload,
but cannot publish the competing identity ahead of invalidation. Collection copy
uses the same rules for each committed batch: copied caption bindings must resolve
in the target, and newly shadowed target captions are cleared. After all selected
visual rows are copied, a final pass resolves captions from a pinned source version
against the completed target. This preserves copied captions when a later batch
removes a temporary collision, regardless of batch size or source order. Captions
still shadowed in the final target remain cleared. Copy failures may leave partial
progress and require retry; the completion pass never publishes ahead of unfinished
visual batches. Peer visual vectors and metadata remain unchanged.

Milvus caption ingestion uses Strong reads for identity validation and the later
base-document metadata synchronization, so newly indexed documents cannot pass
validation yet be omitted from caption metadata publication by a stale read.
Other reads retain their configured consistency defaults.

Milvus caption ingestion and visual collection deletion share a PostgreSQL
session advisory lock through inference, companion creation, and publication.
All API workers must use the same `CAPTION_PG_URL` database and search path.
A waiting upload verifies both the native collection incarnation and the current
registry creation time before writing. Collection deletion removes the registry
entry last, after physical cleanup, so a concurrent API creation cannot reuse
its ID during teardown. Configured PostgreSQL unavailability fails closed;
visual-only deployments without `CAPTION_PG_URL` retain collection deletion.

The lifecycle lock is always outermost. The per-collection caption ownership
and deletion mutation guard is acquired inside it in a separate lock namespace.
There is no reverse acquisition. An observed loss of the lifecycle session
during inference fails before vector publication. This is cooperative
serialization across API workers, not a distributed transaction or a fence
against direct database clients or a session loss during a native write.

Suffixes alone do not prove ownership. Milvus deletes only an unregistered
companion with its fixed caption schema and matching owner marker (or the exact
legacy schema with no marker); registered visual collections remain intact.
Lance captions live on the visual table, so deleting it never deletes another
suffix-named table.

Lance captures its existing durable table generation before caption inference.
After checking the authoritative registry creation time, it verifies that
captured generation inside the native write lock before applying caption
columns. A delete/recreate during inference returns HTTP 409 before vector or
keyword publication and leaves replacement rows unchanged. The global Lance
write lock is not held during model inference.
