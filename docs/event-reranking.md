# Refine search results using stored events

Event reranking is a method on the existing asynchronous refinement API. Search
retrieves and freezes candidates; a CPU refinement worker judges their stored
event text. No video inference or rubric-planning pass is needed.

## Search, submit, poll

First send `POST /api/v1/collections/{collection_id}/search`:

```json
{
  "query": {"text": "open cupboard"},
  "top_k": 100,
  "search_params": {"group_by_field": "source_id"}
}
```

Group by source before freezing the pool. The returned
`refinement_context.input_count` is the candidate count, bounded by
`REFINEMENT_MAX_CANDIDATES` (default 100). Then send
`POST /api/v1/collections/{collection_id}/refinements`:

```json
{
  "context_id": "<search_response.refinement_context.id>",
  "intent": "A person opens a cupboard",
  "method": "event_rerank"
}
```

`intent` is required for every query type. Both `max_events` and `aggregation`
are optional: omitting them applies `max_events: 4` and `aggregation: "max_two"`.
Include either field only to override its default. `max_events` accepts integers
1–12. `aggregation` selects how the chosen event scores become one source score:

| `aggregation` | Source score |
| --- | --- |
| `max` | Highest selected event score |
| `avg` | Mean of all selected event scores |
| `max_two` | Mean of the two highest selected event scores |

A source with one event uses that score for all three choices. The aggregation
is frozen in the job options and reused on recovery. It is only accepted for
`event_rerank`. Candidate count comes from the context, so do not pass
`candidate_k`. An omitted method still selects `query_conditioned_rubric`.
The old `search.event_rerank` option is rejected with migration guidance.

Retrieve a wider candidate pool before refining, then select the desired number
of results from the completed ranking. For example, to select 20 results, search
100 source-grouped candidates, refine the returned context, then take the first
20 refined results. Refining a context containing only 20 candidates cannot
promote matches from coarse ranks 21–100. Set `REFINEMENT_MAX_CANDIDATES=200`
to allow contexts containing up to 200 candidates.

Submission returns HTTP 202 with the shared status, result and cancellation
links. Poll `GET /api/v1/collections/{collection_id}/refinements/{id}`; read
`.../{id}/result` after success or use `POST .../{id}/cancel` to stop work.
Progress stages are `prepare_events`, `score_events` (batches), and
`rank_candidates`. A context with duplicate sources, invalid event metadata, or
no events is rejected with HTTP 422 before a job is queued.

## Models and parallelism

Enable `REFINEMENT_RUNNER_MODE=hosted_openai`, the PostgreSQL refinement store, and
the existing refinement worker. Event jobs resolve only `event_judge`. Configure
`REFINEMENT_EVENT_JUDGE_MODEL`, `REFINEMENT_EVENT_JUDGE_REVISION`,
`REFINEMENT_EVENT_JUDGE_BASE_URL` and, if needed, `REFINEMENT_EVENT_JUDGE_API_KEY`
to use a separate event model without changing rubric refinement. For example,
the deployed Qwen3.5 service uses model `qwen/qwen3.5-35b-a3b`.
When no event override is set, the shared `REFINEMENT_JUDGE_*` configuration
(including the existing `REFINEMENT_LLM_*` fallbacks) still applies. A separate
event endpoint accepts its configured model and any additional models listed in
`REFINEMENT_REGISTERED_EVENT_JUDGE_MODELS`; it does not inherit the rubric
endpoint's model registry or role-specific credential. Select a registered text
model per request with
`"models": {"event_judge": {"selector": "<registered-model-id>"}}`.
Omit the selector or use `"default"` to use the configured model. Endpoint URLs and
credentials remain server settings. Event reranking requires a real
judge endpoint; simulated mode rejects event submissions. Tests can mock the
judge without introducing a simulated event algorithm.

Standalone Compose forwards the event-judge overrides to both the API and worker.
The Helm chart currently does not expose `REFINEMENT_EVENT_JUDGE_*` or
`REFINEMENT_REGISTERED_EVENT_JUDGE_MODELS`; its event jobs use the shared
`refinement.judge` configuration. Using a dedicated event judge with Helm requires
customizing both the API and worker deployments with matching event-judge
settings so submission and execution agree on the model and endpoint role.

Submission freezes the selected model and whether it uses the shared or dedicated
event endpoint. Changing the default model does not redirect pending jobs or
checkpoint recovery to another endpoint. Keep previously accepted models served
until their jobs finish. Removing a dedicated endpoint fails its pending jobs
with a configuration error. URLs and credentials remain server settings and are
not stored with jobs.

One CPU worker owns one active job. It deduplicates identical action/object/
description text and packs at most 32 unique texts into one prompt.
`REFINEMENT_JUDGE_CONCURRENCY` sets the number of concurrent judge requests per
worker for both rubric and event jobs (1–32, default 4). Set it to 1 for serial
scoring, or 4 when the model server can process four requests concurrently.
Each in-flight request owns a separate HTTP client; serial and parallel runs
use the same event selection, prompt, aggregation and stable tie order.
All requests use the configured event judge service. More worker replicas handle
separate jobs, so this limit does not cap requests across the deployment.
GPU count is independent of worker and thread count. No caption-model clients
are created for event jobs.
Standalone Compose forwards this setting; the Helm chart exposes it as
`refinement.judgeConcurrency`, with 8 in the bring-up values.

Each completed batch is checkpointed under the worker lease. A reclaimed job
reuses those scores and processes only unfinished batches. Cancellation,
shutdown, timeout and lease loss stop scheduling; late responses are discarded.
A scoring failure fails the job without publishing a partial ranking. Model
errors appear in job status, not in the completed fast-search response.

The retrieval pool follows normal search filters. For source-only retrieval in
a mixed source/event collection, use `"filters": "record_type == \"source\""`
when source documents carry that tag.

## Stored event formats

Attach a JSON array to each source document's metadata:

```json
{
  "source_id": "source-001",
  "events": [{
    "event_id": "event-001",
    "start_s": 0.0,
    "end_s": 0.25,
    "action": "opening",
    "object": "cupboard door",
    "description": "A hand pulls the cupboard door outward."
  }]
}
```

`caption-gen generate-events` and `caption-gen export-events-cds` in
`cds-agents/caption_generation` produce this shape. Export rows contain
`document_id` and `metadata_patch`; merge the patch into the existing source
document with your ingestion adapter, preserving other metadata and the source
embedding. The exporter does not publish to CDS. Input `clip_id` must match the
CDS source document ID.

Store observations on the source document under `metadata.events`. The existing
search context freezes this metadata with each candidate. An empty or absent
array means that source has no stored events in the context. Separate event rows
must be attached to the source's metadata before searching; the reranker reads
only the frozen context.

## Scoring and diagnostics

Events are sorted by start/end/ID and selected at uniformly spaced positions
in that list. There is no minimum duration cutoff. Only action, object and description enter the judge:
filenames, labels, ground truth and timestamps are excluded. Identical text
shares an inference score, while repeated selected events retain their
multiplicity when aggregating. The requested `aggregation` combines the selected
scores; the default is the mean of the best two. All three choices are normalized
from 0–100 to 0–1, and `score_definition.name` identifies the calculation used.

Results contain every frozen candidate in refined order. Ties preserve retrieval
order. Sources without events follow scored sources in their original order,
with per-candidate `REFINEMENT_EVENTS_MISSING` warnings. The response's retrieval
`score` and each ranking item's `coarse_score` retain the original search score.
The separate `refinement.ranking[].refinement_score` is normalized to 0–1; its
`event_count` records the number of selected observations. No rubric or rubric
verdict counts are fabricated for this method.

Fetch a ranking item's `detail_path` for `event_evidence`: selected observations,
timestamps and individual 0–100 scores. Contexts freeze nested event metadata.
Metadata changes after
search do not affect an accepted job or a rerun against that context.

Event scoring measures textual support. It does not independently verify event
descriptions or predicted timestamps.
