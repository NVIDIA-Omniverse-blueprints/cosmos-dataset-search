# Adaptive retrieval: raw text plus one synthetic video

Adaptive retrieval provides an executable single-video search path. The HTTP
endpoint runs generation and retrieval, the concrete scorer runs the production
rubric/evidence/scoring functions plus an independent evidence-only judge, and the
shared loop returns the final judge-first ranking. The ordinary search and
refinement endpoints keep their existing behavior.

## Submit and monitor a job

Enable `REFINEMENT_RUNNER_MODE=openai_compatible` and configure the existing
`REFINEMENT_PLANNER_*`, `REFINEMENT_VLM_*`, `REFINEMENT_JUDGE_*` roles and
`ADAPTIVE_JUDGE_*`. Set `ADAPTIVE_T2V_BASE_URL` to the local Cosmos service root;
its form-encoded `POST /v1/videos/sync` returns raw MP4. The generator key is
optional; `ADAPTIVE_T2V_TIMEOUT_SECONDS` defaults to 1200 seconds.
`ADAPTIVE_T2V_WIDTH` and `ADAPTIVE_T2V_HEIGHT` accept positive integers and default
to the validated 720×480 dimensions. Overrides require support from the selected
model and are recorded in the generation receipt. No provider fallback is used.

Run the API and a separate worker against the same PostgreSQL database used by
refinement. Set `REFINEMENT_DB_URL` in both private environments (falling back to
`ANNOTATIONS_DB_URL` when unset):

```sh
# REFINEMENT_DB_URL is supplied by your deployment secret.
export ADAPTIVE_JOB_WORKERS=5
python -m src.visual_search.hybrid.worker
```

The database role needs permission to create and update the adaptive ledger tables.
The refinement ledger stays separate and unchanged. The worker loads the existing
collection pipelines and requires the same model, retrieval and media settings
as the API. Run one worker process; `ADAPTIVE_JOB_WORKERS` sets its concurrent
queries (default 5, range 1–32). Generation is serialized in that process while
other jobs may retrieve or score. All clients still share model capacity.

```sh
curl --fail-with-body -X POST "$CDS_URL/v1/collections/$COLLECTION/adaptive-search" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: replace-with-a-unique-operation-id' \
  -d '{"query":"Ego vehicle merging into a lane.","scoring_profile":"production"}'
```

Submission returns **202 after collection checks** with `job_id`, `status_url` and
`result_url`. Reuse the same key and identical body after an uncertain submission;
it returns the same job in any state and never enqueues a second execution.
Different bodies with the same key return 409. The queue is bounded to 1000
waiting jobs; a full queue returns 429 with `Retry-After`. Missing storage returns
503. Neither condition starts generation.

Each collection-registry check has a five-second deadline. A timed-out or busy
registry returns 503 without admitting a new job; retry with the same key and
body. Replays still skip secondary-collection validation after the existing
job is found. Primary-collection checks remain required for submission and polls.

`GET /v1/collections/{collection_id}/adaptive-search/jobs/{job_id}` returns:

- `status`: queued, running, completed, failed, or interrupted;
- `stage`: current work such as retrieving_text, waiting_for_generator,
  generating_video, retrieving_video, building_rubric, scoring_candidates,
  judging_candidates, searching_weights, judging_final, or finalizing;
- `progress`: completed candidate/evidence/judgment/trial counts as available;
- `created_at`, `started_at`, `finished_at`, `heartbeat_at`: Unix seconds in UTC;
- `elapsed_seconds` and a sanitized `error`, when present.

The worker updates its heartbeat every 15 seconds even during a long provider
call. A heartbeat means the worker is alive; it does not prove the provider is
making progress. Counts describe completed work, not an estimated percentage or
ETA. Poll at the returned `Retry-After` interval or less frequently; a customer
can display a 15-minute summary without keeping the submission request open.
No outbound notifications are sent automatically.

`GET .../jobs/{job_id}/result` returns 202 while queued/running, 200 with the
ranking on completion, or 409 with failed/interrupted state. The result includes
`adaptive_ranking`, baseline, trials/rewards, selected weight, stopping reason,
scoring counts, protocol, profile and generated-video hash. Failed jobs do not
substitute partial rankings. One query's exception is isolated from other jobs;
shared provider outages or capacity constraints can still affect several queries.

Queued work and completed results survive API and worker restarts. An API restart
does not stop the independent worker. If a running worker stops heartbeating for
90 seconds, the job becomes **interrupted** when polled or inspected by another
worker. It is never automatically retried because generation may have succeeded.
Old worker tokens cannot publish results after lease loss. Reconcile the provider
outcome before intentionally starting a new operation. There is no cancellation
API or automatic mid-search resume in this increment.

Use the same persistent PostgreSQL database for the API and job worker.
Keep its adaptive ledger tables across restarts. Large request/result
payloads expire after 30 days by default; compact operation records and key
fingerprints remain to prevent duplicate execution. Expired results return 410.
Keys from the earlier synchronous draft are rejected for reconciliation rather
than reused for new jobs.

The default `production` profile honors deployment settings. Astra uses HIGH
reasoning, a 32,768-token cap and timestamped JPEG frames in both profiles.
Both profiles enable Qwen thinking; the evaluation `report` profile selects frame transport;
API use requires the operator to enable `ADAPTIVE_ALLOW_REPORT_PROFILE`.
Model selection always uses the existing role settings.

For all-Astra scoring, configure all three `REFINEMENT_*_MODEL` roles
and `ADAPTIVE_JUDGE_MODEL` as `gpt-6-astra`, with each role's base URL set to
`https://api.openai.com/v1` and its key supplied by the customer's authorized
OpenAI API project. See [Astra configuration](adaptive-search-astra.md).
Direct API access requires a separate live check; mocked request parity does not
prove account access. Do not commit credentials.

## Package organization

Production modules live under `src/visual_search/hybrid/`:

- `adaptive_search.py`: fusion, weight search and final tie-break.
- `adaptive_retrieval.py`: frozen branches and cached scoring orchestration.
- `scoring.py`: executable scorer reusing production rubric functions.
- `evidence_judge.py`: evidence-only judge prompt, schema and normalization.
- `provider_io.py`: provider schema adaptation and bounded JPEG frame sampling.
- `judge_config.py`: explicit settings for the added adaptive judge.
- `service.py`: generation, retrieval and scoring orchestration, exposed by
  `src/visual_search/v1/apis/adaptive_search.py`.

## Two-branch contract

`adaptive_retrieval.prepare_branches` accepts an unchanged raw query, a `Protocol`
and three adapters. It retrieves text candidates, generates one video from that
query, and retrieves candidates using that video. Each adapter is called once.
Both retrieval calls use `top_k=protocol.depth`. Each returned list must contain
that many unique IDs; overlap between the two lists is allowed.

The result is immutable `RetrievalBranches`, including the protocol used to
prepare it. There is no extra video, prompt augmentation or best-video selection.
The generation adapter owns any fixed rendering prefix and settings; it must
preserve the query and produce one video without regeneration.

`adaptive_retrieval.rank_branches` uses the saved lists and protocol. It accepts
reranker and independent-judge adapters, each called with the original query and
candidate IDs. Weighted reciprocal-rank fusion combines the lists, then each
trial reranks `protocol.pool_size` candidates and judges its top
`protocol.judge_per_iteration`. Mean independent-judge score chooses the weight; ties
prefer less video. The search starts with video weights 0, 0.5 and 1, then refines
neighboring midpoints on the configured grid. Duplicate candidate pools are
skipped. Trial count, unique scoring budgets and the non-improvement stop are
configurable.

After weight selection is frozen, the selected trial's first `protocol.judge_final`
candidates receive complete independent judgments. Already valid judgments are
reused; only missing judgments are requested. The final ordering is descending
**judge score → reranker score → selected-weight RRF score**, then ascending clip
ID. Scores are not rounded before comparison. The RRF tie-break uses the winning
trial's video weight, not a fixed 50/50 mix; a missing branch contributes zero.
This final step does not change trial rewards, selected weights, prefix membership,
or the remaining tail. The plain text-only control is still saved before judging.

`baseline` and `best` contain pre-finalization trial rankings; `adaptive_ranking`
is the final ranking of the full rerank pool (200 by default). Each trial records
its reward prefix as `final_topN`, where N is `judge_per_iteration` (the name is
retained for trace compatibility). `final_judging` reports reused/new judgments;
`unique_judged` includes finalization. `final_scores`, `retrieval_ranks` and
`ranking_policy` make the final ordering reproducible without model calls.

## Configuration

**The defaults are retrieval 200 / rerank 200 / judge 100 per iteration /
judge 200 final. All four depths are parameters.** Pass a `Protocol` to `prepare_branches`, or include it when
constructing `RetrievalBranches` from saved candidate lists. Ranking uses that
same frozen protocol. Persist its fields with the candidate lists on resume.

| Protocol field | Meaning | Default used by `prepare_branches` |
|---|---|---:|
| `depth` | Candidates retrieved per branch | 200 |
| `pool_size` | Candidates reranked per trial | 200 |
| `judge_per_iteration` | Reranked prefix used for each trial reward | 100 |
| `judge_final` | Selected prefix fully judged for final ordering | 200 |
| `rrf_k` | Reciprocal-rank fusion constant | 60 |
| `max_trials` | Maximum evaluated candidate pools | 9 |
| `max_unique_reranked` | Unique rerank budget across trials | 400 |
| `max_unique_judged` | Total unique judge budget, including finalization | 400 |
| `grid_denominator` | Weight grid denominator | 16 |
| `failed_refinements` | Consecutive non-improving refinements before stopping | 2 |
| `min_improvement` | Minimum reward improvement | 0.000001 |

For example, retrieve 300 candidates from each branch, rerank 150 per trial and
judge 50 per iteration and 150 final:

```python
from src.visual_search.hybrid.adaptive_search import Protocol
from src.visual_search.hybrid.adaptive_retrieval import prepare_branches, rank_branches

protocol = Protocol(
    depth=300,
    pool_size=150,
    judge_per_iteration=50,
    judge_final=150,
    max_unique_reranked=600,
    max_unique_judged=300,
    max_trials=7,
)
branches = prepare_branches(
    raw_query,
    retrieve_text=retrieve_text,
    generate_video=generate_video,
    retrieve_video=retrieve_video,
    protocol=protocol,
)
result = rank_branches(
    branches,
    rerank=rerank,
    judge=judge,
    on_text_ranking=persist_text_ranking,
)
```

Depths must satisfy `0 < judge_per_iteration <= judge_final <= pool_size <= depth`.
The judge budget must cover final judging. Before judging a new trial, search
reserves budget for finalization of either the current winner or the prospective
winner. A tight budget can therefore stop search earlier; it never causes partial
final judging or a silent depth reduction. Counts and RRF k must be positive
integers; the grid denominator must be even to include the 0.5 anchor, and
`min_improvement` must be finite and nonnegative. Invalid protocols fail on
construction, before any adapter call. `Protocol()` and preparation share the
launch defaults: retrieve 200 per branch, rerank 200, judge 100 per iteration,
and judge all 200 finalists. The old judge-20 pool presets and reranker-first
final sorter have been removed. Smaller test or experimental protocols must
state both judge depths explicitly; HTTP custom protocols require operator opt-in
(except the explicitly selected 10-candidate smoke profile).

### Existing reranker configuration; one added judge

Adaptive search keeps the production visual reranker. It adds one synthetic-video
retrieval branch, weighted fusion and a judge-guided weight-search loop. The
production rubric planning, visual evidence and evidence-to-score implementation
remain in `refinement/` and continue to use their existing configuration:

| Role | Existing settings |
|---|---|
| Rubric planning | `REFINEMENT_PLANNER_MODEL`, `REFINEMENT_PLANNER_BASE_URL`, `REFINEMENT_PLANNER_API_KEY` |
| Visual evidence | `REFINEMENT_VLM_MODEL`, `REFINEMENT_VLM_BASE_URL`, `REFINEMENT_VLM_API_KEY` |
| Evidence-to-score in the reranker | `REFINEMENT_JUDGE_MODEL`, `REFINEMENT_JUDGE_BASE_URL`, `REFINEMENT_JUDGE_API_KEY` |

There is no second reranker configuration namespace or replacement rubric/score
formula. The concrete scorer calls the existing production rubric functions.
The lower-level `rank_branches` API remains available for injected stages.

The only new environment settings belong to the added evidence-scoring judge:

| Setting | Meaning | Default |
|---|---|---|
| `ADAPTIVE_JUDGE_MODEL` | Model ID accepted by the selected endpoint | Required |
| `ADAPTIVE_JUDGE_BASE_URL` | API root; `/chat/completions` is appended | Required |
| `ADAPTIVE_JUDGE_API_KEY` | Credential for that endpoint | Required |
| `ADAPTIVE_JUDGE_TIMEOUT_SECONDS` | Positive, finite timeout per request | 3720 |

Model choice changes the deployment values, not the retrieval or reranking
algorithm:

| Scoring setup | Existing visual evidence model | Existing reranker scoring model | Added judge model |
|---|---|---|---|
| Report's all-Astra scoring | Astra | Astra | Astra |
| All-Qwen scoring | Qwen | Qwen | Qwen |
| Production reranker + Qwen judge | Production CR2 | Production Qwen3.5 | Qwen |

For all-Astra, set the existing `REFINEMENT_PLANNER_MODEL`, `REFINEMENT_VLM_MODEL`
and `REFINEMENT_JUDGE_MODEL` plus the new `ADAPTIVE_JUDGE_MODEL` to
`gpt-6-astra`, with `https://api.openai.com/v1` as each API root and
the customer’s authorized API credentials. For all-Qwen, select the deployed Qwen model through those
same keys. To retain production CR2/Qwen3.5, leave `REFINEMENT_*` unchanged and
configure only the added judge. Rubric planning remains part of the production
reranker; generation and embedding models are separate from these scoring roles.

Astra uses timestamped JPEG frames (4 fps by default, at most 40, maximum width
1280, high detail), configurable reasoning (default `high`), a configurable
completion-token cap (default 32768), and the configured per-role request timeout.
Set `ADAPTIVE_REASONING_EFFORT` and
`ADAPTIVE_ASTRA_MAX_COMPLETION_TOKENS` to override those defaults. The schema adapter preserves the original tuple validation.
The `report` profile uses the same frame transport for Qwen; thinking is enabled in both profiles;
both use the adaptive reasoning budgets and sampling settings documented below.
The `production` profile retains raw-video transport. CR2 keeps its existing
sampling/token settings; Qwen uses the adaptive scoring settings. The client only adds an image-content method
and retains reasoning text for adaptive validation; existing refinement-worker call sites are unchanged.

All stages reject truncated or invalid structured responses. The concrete runner
uses configured per-query VLM/judge concurrency with separate HTTP sessions and
at most three recorded attempts per model call. Only fully received completions
that fail validation may be retried; hidden HTTP retries are disabled for all
adaptive roles, regardless of the legacy refinement retry setting. No malformed
response is replaced by a score. Cross-query scheduling
and experiment-wide rate limits are not reproduced by this endpoint;
latency and cost equivalence are not claimed.

### Added judge and shared observations

The added judge reads the original query and the same raw observations used by
the reranker: evidence, counterevidence, timestamps, coverage and uncertainty.
It does not receive reranker verdicts/scores, branch weights, retrieval source,
the generated video or labels, and does not watch each clip again. It makes a
separate scoring decision but may intentionally use the same model and endpoint
as the reranker. Shared observations can still produce correlated errors.

The evidence-only judge emits an integer 0–4; its scoring adapter divides by four
before returning scores to the library's [0, 1] contract. The mean score guides
weight selection. Both scoring stages cache their pointwise scores separately.

For example, retain the production reranker and add a Qwen judge:

```sh
ADAPTIVE_JUDGE_MODEL=qwen/qwen3.5-35b-a3b
ADAPTIVE_JUDGE_BASE_URL=http://adaptive-text:8000/v1
ADAPTIVE_JUDGE_API_KEY=not-used
ADAPTIVE_JUDGE_TIMEOUT_SECONDS=3720
```

For the Qwen3.8 preset, use `ADAPTIVE_JUDGE_MODEL=nvidia/qwen/qwen3.8-27b`
instead. Match the served alias returned by the selected endpoint's `/v1/models`.

Use `not-used` only for an intentionally unauthenticated local endpoint. Real
credentials belong in secret injection or an untracked environment file. The
added judge's model, endpoint and credential are explicit even when intentionally
matching the existing rubric scorer; missing judge settings are an error.

```python
from src.visual_search.hybrid.judge_config import configured_judge

# production_rerank uses the existing REFINEMENT_* settings and scoring logic.
# judge_evidence(client, query, ids) reads its cached raw observations and
# returns independent normalized scores, never the reranker's verdicts/scores.
with configured_judge(judge_evidence) as judge:
    result = rank_branches(
        branches,
        rerank=production_rerank,
        judge=judge,
        on_text_ranking=persist_text_ranking,
    )
```

Alternatively, pass `AdaptiveJudgeConfig(model=..., base_url=..., api_key=...)`
as `config=`. The judge scorer owns its prompt, model-specific request settings
and response parsing; the context owns and closes its HTTP client. This lower-level
helper honors ADAPTIVE_JUDGE_MAX_RETRIES (default 2) and never substitutes models. The concrete runner
uses the recorded completed-response recovery described above. Production reranker callbacks
retain their existing behavior.

The default protocol is:
retrieve 200 from each branch, rerank 200 per trial, judge the top 100 per trial,
then judge the selected 200 for final ordering.
`Protocol` still allows other valid depths and budgets without adding environment
keys. The concrete Astra transport honors the configured timeout and applies explicit
reasoning/token settings without changing the ordinary refinement worker.

Compose forwards the new judge settings and the already existing refinement
endpoint, credential, request and media-access settings to the API. No new
reranker environment keys are introduced.

## Adapter responsibilities and persistence

Adapters supply generation, retrieval, rubric/evidence/reranker/judge model calls,
media access, credentials, reasoning effort, concurrency and request budgets.
Those provider settings are independent of the search protocol.

The independent judge receives neither reranker scores nor verdicts through this
interface. Providers may share raw observations, which can correlate their errors.
Ground-truth labels never enter these APIs. Terminal scoring errors propagate
without score substitution; provider retries are bounded as described above.
Scoring adapters may return real numeric scalars, including
NumPy floating-point and integer scalars. Scores are normalized to finite Python
floats before caching or sorting. Booleans, complex values, strings, arrays and
nonfinite or unrepresentable values are rejected, as are incomplete scoring
responses. Independent-judge scores must lie in [0, 1].

Persist prepared branches and their protocol, generated-video receipts, request
fingerprints and terminal/pending states. Resume by loading prepared branches,
not by invoking preparation again. The module caches scores only within one
ranking invocation; cross-process resume/idempotency belongs to the adapters.
Never retry an ambiguous generation automatically. Persist the text-control
callback atomically; callback failures abort before judge dispatch. Trial
callbacks receive detached snapshots.

## Validation

The following command records the offline validation used during development. These six test modules are absent from the release source. To check a deployment from this checkout, use the [adaptive deployment guide](adaptive-search-deployment.md).

```sh
python -m pytest -o addopts='' --noconftest -q \
  src/visual_search/tests/test_adaptive_search.py \
  src/visual_search/tests/test_adaptive_retrieval.py \
  src/visual_search/tests/test_adaptive_judge_config.py \
  src/visual_search/tests/test_refinement_logic.py \
  src/visual_search/tests/test_adaptive_execution.py \
  src/visual_search/tests/test_hosted_refinement.py
```

Tests cover default and custom depths, scoring budgets, invalid configurations,
exactly one generation/two retrievals, raw-query preservation, cached scoring,
independent judge inputs, text preservation after judge failure, tie ordering
and terminal-error propagation. Model-selection tests use the existing production
configuration resolver for Astra, Qwen and CR2/Qwen choices, with a mock reranker
callback and mocked judge HTTP calls. Production rubric-logic tests verify the reused score
formula. No live model calls are made. `--noconftest` isolates these tests from
unrelated service/database fixtures.

The execution tests exercise the registered HTTP route through the real
configuration resolver, clients, prompt builders, validators and score formula,
mocking only external retrieval/generation/model/media I/O. They cover all-Astra,
all-Qwen and production CR2/Qwen plus Qwen judge. A real ffmpeg smoke test checks
121-frame generation validation and the timestamped JPEG sampler. Prepared-run
tests cover successful reuse, immutable inputs/outcomes and terminal failures.


## Operator controls

Adaptive model calls honor `REFINEMENT_REQUEST_TIMEOUT_SECONDS` and the independent
judge's `ADAPTIVE_JUDGE_TIMEOUT_SECONDS` exactly, including Astra and report-Qwen.
Both default to 3720 seconds, matching the reference client allowance around a
3600-second upstream request deadline. Explicit shorter timeouts are honored.
The overall job deadline defaults to disabled (`ADAPTIVE_JOB_MAX_RUNTIME_SECONDS=0`);
set a positive value to bound the whole query, independently of per-call limits. Per-query stage concurrency uses
`REFINEMENT_VLM_CONCURRENCY` (default 6, range 1–6) and
`REFINEMENT_JUDGE_CONCURRENCY` (default 4, range 1–4). The latter controls both
rubric reranking and the independent judge; planning remains sequential. Each
concurrent call has a separate leased HTTP session. These stage limits multiply
by concurrent queries and are independent of the job-worker limit.

Generator URLs follow the existing model-client policy: HTTPS for external
hosts, with HTTP permitted for trusted local/internal service names. Failed
Astra credential-file reads stop before media generation or provider requests
and report a sanitized CLI error without a credential path or traceback.

## Controls and failure behavior

Production is the default profile. Astra's frame/reasoning/token request settings
are identical in production and report mode; Qwen report frame transport remains an
operator-enabled experiment. `ADAPTIVE_ALLOW_REPORT_PROFILE=true` permits it.
The full default and 10/10/10 smoke protocols are always allowed; other protocols
require `ADAPTIVE_ALLOW_PROTOCOL_OVERRIDE=true` and remain bounded by hard caps.
The result records the effective protocol and scoring profile.

`ADAPTIVE_GENERATION_PROMPT_PREFIX` defaults to `Front-facing vehicle dashcam video. `
including its trailing space, preserving the existing AV configuration. Set it to
an empty string for unprefixed generation. Results record the effective prompt
and prefix. This is a rendering prefix, not an LLM query rewrite. Historical
benchmark reproduction still requires the original experiment records/settings.

A failed query stops its own pending provider calls and retries. Other queries
continue. Scoring timeouts, job deadlines and payload retention are described in
the [deployment guide](adaptive-search-deployment.md). Insufficient unique
candidates produce a structured terminal error without a partial ranking.
Fresh connections remain enabled by default; `ADAPTIVE_FRESH_CONNECTIONS=false`
selects pooling for adaptive clients, while `REFINEMENT_FRESH_CONNECTIONS` controls
the existing refinement worker separately. Change connection policy only after
checking the deployment's proxy/idle-connection behavior.

## Launch multi-embedding retrieval

The launch path uses the configured self-hosted Cosmos/Qwen model services and
video generator. This extension adds no Inference Hub dependency and requires no
Hub key. Provider identities and serving settings remain those of the deployment.

This mode fixes the raw-text branch to **Nemotron caption embeddings** and the
one-generated-video branch to **pyramidal Cosmos Embed 1 (CE1)**. It calls the
existing collection search code directly; `POST /v1/multimodal-search` is not
required. There is no extra retrieval service, collection group,
representation mix, or retrieval API credential.

Use `deploy/standalone/examples/adaptive-search-multi-embedding.json` with the
existing asynchronous submission endpoint:

- Submit to `/collections/{collection_id}/adaptive-search`, where `collection_id`
  is the full-video collection with the Nemotron caption semantic index.
- Set `multi_embedding.video_collection_id` to the aligned collection indexed
  with `cosmos_pyramidal_video_search_milvus`.
- Include the Nemotron caption provider and pyramidal CE1 ingestion/search
  pipeline in the application image. Configure `CAPTION_EMBED_PROVIDER=nemotron3`,
  its service URL/model/dimension and `COSMOS_EMBED_NIM_URI` to match the indexed
  embeddings. The adapter validates the active
  caption provider and visual pipeline; it does not install either feature.

The text branch sends `caption_semantic_query` with no ordinary vector query.
The video branch uses the existing video query path and groups by `parent_clip_id`.
Both indices must cover the same full-video corpus. The caption collection must
contain one row per full video; do not use a window/frame collection as the
caption-side collection. Caption ANN hits are deduplicated by clip by the
existing retriever. Both branches use the **upload document ID** as their shared identity.
Caption rows use `source_id`, falling back to their document ID only when the
original full-video row has no `source_id`. Pyramidal windows use `parent_clip_id`
or `source_id`; a physical window ID is never a fallback. Descriptive `clip_id`
and `video_id` metadata do not override this identity. Provision both indices
with the same upload IDs; separate random upload IDs are not aligned merely
because they refer to the same media URI. Pyramidal windows retain the original source
media; the scorer reads that full video, not a window excerpt. Missing parent
IDs/media, non-MP4 media and insufficient unique clips fail before ranking;
conflicting media for a shared clip also fails. There is no fallback to another
embedding. Index provenance must be verified during provisioning: selecting
Nemotron at query time does not re-embed an existing Qwen index.

Requests without `multi_embedding` retain the existing single-collection path.
Receipts record the collection, fixed embedding, options and ordered clip IDs,
without query text or generated video bytes. The two frozen branch rankings are
combined with adaptive text/video weights, and the selected weights determine
the final RRF tie-break after judge and visual-reranker scores.

`ADAPTIVE_JUDGE_PER_ITERATION=100` and `ADAPTIVE_JUDGE_FINAL=200` set operator
defaults in Compose and Helm. Request `protocol` fields override them with the
existing `ADAPTIVE_ALLOW_PROTOCOL_OVERRIDE=true` opt-in; service budget caps still
apply. Values are resolved at submission and stored explicitly with the durable
job, so a later default change cannot change that queued job's protocol.
The API and worker validate these defaults at startup: both must be integers
with `1 <= judge_per_iteration <= judge_final <= 200`.
The 100/200 launch default is the provisional choice for Nano+Qwen. It is not a
claim that this depth pair is best for every model stack. To run 200/200, set
`ADAPTIVE_JUDGE_PER_ITERATION=200` and keep `ADAPTIVE_JUDGE_FINAL=200`, or submit
both protocol fields with the existing override opt-in. Judge depth should be
selected per deployment using paired quality and latency measurements. Existing
queued jobs retain their persisted depths; changing defaults does not rewrite them.

`final_size` is no longer accepted by the API, Python constructor or prepared
runner, even when supplied alongside the new fields or set to null. Specify
`judge_per_iteration` and `judge_final` explicitly. The former automatic 100/100
request exception is removed: reducing final judging requires an intentional
operator default or protocol override. Persisted jobs containing explicit new
fields keep their original depths. Old alias-only jobs/configs require explicit
migration or resubmission; they are never silently upgraded to a different
scientific protocol. Historical trace/output field names are retained for audit
compatibility; they do not select an older ranking policy.

The worker reports `judging_final` during final expansion. A missing or failed
final judgment fails the operation without publishing a partial ranking. The
inherited job store preserves completed results and idempotency. **Interrupted
jobs remain interrupted and require reconciliation; this MR does not introduce
automatic restart or cross-process scoring resume.** In-memory judgments are
reused within the execution, and the separate prepared-run tool retains its
existing explicit cache/reconciliation semantics.

### Acceptance

Run focused engine, request, execution and worker tests with local fixtures and
an isolated PostgreSQL test schema. The multi-embedding execution test covers
API submission → worker → separate retrieval branches → local-provider scoring
→ final-only judging → durable result/error → same-key replay. It makes no model
calls. Keep the existing 10/10/10 smoke protocol for inexpensive installation
checks. Before launch, run the multi-embedding example on the aligned collections
and self-hosted models; verify one generated video, complete final judgments,
receipts, progress, and replay without duplicate work. A fixture-based test does
not establish live backend readiness or launch-model quality.

### Reasoning defaults

Adaptive scoring uses the configured reasoning settings in **both**
`production` and `report` profiles. The ordinary refinement worker is unchanged.
The report profile still selects frame transport for Qwen vision; it is no longer
required to enable Qwen thinking.

| Setting | Default |
| --- | --- |
| `ADAPTIVE_PLANNER_THINKING_TOKENS` | 15360 |
| `ADAPTIVE_RERANKER_THINKING_TOKENS` | 15360 |
| `ADAPTIVE_JUDGE_THINKING_TOKENS` | 8192 |
| `ADAPTIVE_VISUAL_THINKING_TOKENS` | 15360; Nano/Super Compose/Helm presets override to 4096 |
| `ADAPTIVE_MAX_OUTPUT_TOKENS` | 65536, including reasoning and final answer |
| `ADAPTIVE_THINKING_BACKEND` | `vllm`; select `sglang` explicitly for Qwen SGLang endpoints |
| `ADAPTIVE_NATIVE_THINKING_BUDGET_ENABLED` | `false` for external endpoints; bundled Cosmos enables it |
| `ADAPTIVE_QWEN_TEMPERATURE` | 1.0 for Qwen reasoning roles |
| `ADAPTIVE_TEMPERATURE` / `ADAPTIVE_TOP_P` | 0.6 for native visual reasoning / 0.95 |
| `ADAPTIVE_REPETITION_PENALTY` / `ADAPTIVE_PRESENCE_PENALTY` | 1.05 / 0.3 |
| `ADAPTIVE_SEED` | 1729 |

Reasoning settings are validated at API and worker startup before pipelines load.
Qwen reasoning roles (planner, reranker, judge, and Qwen visual when selected)
use `ADAPTIVE_QWEN_TEMPERATURE=1.0`, following the
[Qwen3.8 thinking-mode recommendation](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices).
Native Cosmos/Nemotron visual reasoning retains `ADAPTIVE_TEMPERATURE=0.6`.
To override Qwen temperature, including reproducing a 0.6 run, set
`ADAPTIVE_QWEN_TEMPERATURE` explicitly; `ADAPTIVE_TEMPERATURE` no longer controls
Qwen reasoning. Other sampling settings (`TOP_P`, `REPETITION_PENALTY`,
`PRESENCE_PENALTY`, and `SEED`, each with the `ADAPTIVE_` prefix) remain shared.
This changes only temperature, not the rest of Qwen's recommended sampling recipe.
Qwen requests do not send `top_k`; its effective value is determined by the serving
backend's configuration. Verify that configuration when reproducing a run or
switching between vLLM and SGLang; the client does not enforce `top_k=20` for Qwen.
Native visual reasoning requests explicitly send `top_k=20`.
Astra uses its provider-specific effort/completion settings; reasoning-off roles
use ordinary refinement sampling settings. Both temperatures are frozen in new
replay exports; older exports retain their recorded shared temperature.

For prepared evaluations, sampling settings are part of the frozen run manifest
and therefore the run identity used by response-cache fingerprints. Changing
temperature requires a new run directory. Reusing an existing directory with
changed settings fails with `Frozen adaptive run configuration changed`; it does
not silently generate new responses or reuse the earlier run's responses. Preserve
the original directory and attempt receipts for replay and reconciliation.

`ADAPTIVE_{PLANNER,VISUAL,RERANKER,JUDGE}_REASONING_MODE` defaults to `auto`.
Automatic Qwen support is restricted to Qwen3.5/3.8 family names without Instruct;
other Qwen names fail before inference rather than guessing their capability.
For a verified thinking model or a custom served alias, select `qwen` explicitly;
for a non-thinking model, select `off`. The visual role also accepts `native`
for Cosmos3/Nemotron-style reasoning with structured evidence. Astra's explicit
provider setting takes precedence over these OSS modes.

For all-Qwen experiments, point all four role endpoints/models at the intended
Qwen deployment, including `REFINEMENT_VLM_MODEL`/`BASE_URL`. A separate visual
endpoint must also use a Qwen reasoning parser. The generic visual default is 15360;
explicitly set `ADAPTIVE_VISUAL_THINKING_TOKENS=15360` when adapting a Nano/Super
Compose/Helm preset, which selects 4096. The budget is independent of
planner/reranker/judge budgets and is frozen in replay exports. This visual budget
is an experimental starting point, not a measured optimum for all-Qwen quality.

Qwen sends `enable_thinking=true`. The explicit backend maps each text-role budget
(including Qwen visual) onto SGLang `custom_params.thinking_budget` or vLLM `thinking_token_budget`; these
are not interchangeable API fields. vLLM text serving must enable its model's
reasoning parser and budget boundary tokens. See the
[vLLM thinking-budget contract](https://docs.vllm.ai/en/v0.34.0/features/reasoning_outputs/#thinking-budget-control).
Changing `REFINEMENT_MAX_TOKENS` does not lower the adaptive reasoning allowance.
Budgets must be positive and below the output limit, leaving room for the answer.

Cosmos3 Nano/Super and Nemotron visual roles explicitly enable thinking and use
native reasoning followed by structurally constrained JSON evidence, with top-k
20 and the same 65536 output ceiling. When
`ADAPTIVE_NATIVE_THINKING_BUDGET_ENABLED=true`, Cosmos3 also sends the visual
budget as `thinking_token_budget`. The bundled compatible vLLM deployment enables
this switch and configures `<think>` / `</think>` boundaries, allowing the server
to close reasoning at the cap and retain room for JSON. External Cosmos endpoints
must enable it only after checking runtime support and live enforcement. Older
NIM endpoints can leave it false, preserving their uncapped native reasoning.
This switch is independent of the Qwen backend: SGLang text and vLLM Cosmos
evidence can be used together.
The budget begins at the opening marker: guidance and live acceptance must also
verify that the model actually emits a reasoning phase and final JSON.
This is a new enforcement contract, not a claim that earlier multi-GPU reference
evaluations enforced a separate Super budget.

Nemotron's evidence service now uses the shared pinned vLLM v0.34.0 image.
Its preset still enables native reasoning without configuring the Cosmos/Qwen
thinking-budget boundaries or capability probe. Its completion ceiling is not a
separate thinking cap; the image upgrade alone does not establish budget parity.
Validate enforcement before changing that preset.
Responses without observed reasoning, with dominant verbatim loops in reasoning
or final output, duplicate JSON keys, non-finite JSON numbers, or a non-stop
finish reason are rejected for reasoning models. Model IDs must identify the supported family.
Astra continues to send `ADAPTIVE_REASONING_EFFORT=high` and
`ADAPTIVE_ASTRA_MAX_COMPLETION_TOKENS=32768`, without OSS-specific sampling fields.

Prepared-run manifests freeze the reasoning policy, and exported replay bundles
verify it against recorded provider requests. Changed settings require a fresh
run identity; replay uses the frozen policy rather than the current environment.
Serving context must accommodate both the prompt/media tokens and the output
allowance. These request settings do not certify checkpoint/backend parity or
replace live model-specific acceptance. Operational timeouts and job deadlines
remain separate operator controls.

Bundled Compose and Helm deployments use the pinned upstream vLLM runtime. The vLLM launch path explicitly
configures Qwen and Cosmos reasoning boundaries and rejects runtimes without the request and
sampling budget APIs before starting the model. The pinned-image CLI check also verifies this API without loading weights. This
local capability check does not certify live budget enforcement through proxies;
acceptance must still verify the selected server's reasoning behavior. External
endpoints must select the correct backend and configure their reasoning parser.

Current prepared exports use replay contract version 3, including the complete
reasoning policy and final audit fields. Older bundles require their original
code revision or a fresh run; never patch frozen artifacts with current defaults.
Scoring-only replay remains available for older archives with complete final audit
fields, but does not verify provider options or reasoning enforcement.

### Recorded recovery and operational acceptance

Requests include the reference evaluation's concise, nonrepetition guidance and
instruction to finish with the required JSON. Native visual prompts additionally
require an explicit thinking section to support the new budget enforcement. The production job worker and
prepared evaluation runner record each attempt **before** dispatch and its outcome
**before** retrying. A completed response rejected by JSON/schema, reasoning or
truncation validation receives at most three total attempts, with the same prompt,
sampling and seed. The fixed seed preserves the reference policy; deterministic
failures may repeat rather than improve on retry. There is no automatic fourth attempt. A bare transport without
a durable observer uses one attempt. Semantic failures discovered later by a
scoring stage remain terminal.

Adaptive HTTP clients disable hidden transport retries, independently of
`REFINEMENT_REQUEST_MAX_RETRIES` and `ADAPTIVE_JUDGE_MAX_RETRIES`. Those settings
still control ordinary refinement and the separate `configured_judge` helper,
respectively; they do not change adaptive completed-response recovery.
Timeouts, disconnects,
malformed provider envelopes and cancellation have unresolved outcomes and are
never automatically replayed. Exhausted attempts remain recorded; a failed query
does not stop the query worker from admitting the next queued job. Query concurrency
is independent of model-call concurrency. Evaluation defaults remain J100/F200:
100 judged candidates per iteration and 200 in final judging.

Prepared runs retain private `attempts/` records and export them with the validated
responses. Production jobs retain private receipts in `adaptive_model_attempts`,
under the job's existing retention policy; polling does not expose response text.
Changed prompts or budgets require a fresh run identity, not edits to old caches.

Rejected completions log `adaptive_response_rejected` with the role, reason and a
process-local cumulative count, without response text. Counts reset on process
restart. Reasons distinguish truncation, abnormal finish, repetitive reasoning,
missing reasoning, repetitive output, invalid JSON and invalid schema. Each rejected
attempt receipt also stores `rejection_reason` and `rejection_count`; aggregate
receipt events by role/reason across workers, not the cumulative counts. Unresolved
HTTP outcomes are recorded separately and do not increment rejection counters.

Receipts distinguish `client_queue_seconds` (waiting for a client slot) from
`provider_round_trip_seconds` (network plus server queue, prefill and decode).
The latter is **not** inference time. For server timing, use vLLM's
`request_queue_time_seconds`, `request_inference_time_seconds`,
`request_prefill_time_seconds` and `request_decode_time_seconds` histograms.
Histogram deltas are per-request only on an otherwise idle, isolated replica;
on shared replicas they describe the aggregate workload. These controls are
hardware-independent. Deployment preset capacities are documented in the
[serving guide](adaptive-search-serving.md).

Before admitting native Cosmos traffic, run from a source checkout with the
application Python dependencies, or copy the packaged script into the application
container and run it with `/app` as the working directory. For a source checkout:

```sh
ADAPTIVE_VISUAL_THINKING_TOKENS=4096 \
python -m scripts.evals.adaptive_retrieval.native_video_acceptance \
  --cases cases.json --output /private/new-acceptance-run \
  --base-url http://localhost:8000/v1
```

The private cases file contains `model`, pinned `model_revision`, `tokenizer_json`,
and at least three distinct representative video cases. Each case has `name`,
`request` (the serialized `StructuredModelRequest`) and canonical `media`.
Use the application's normal media allowlists and credential mounts. The tool
requires a fresh directory and never retries a failed or ambiguous canary.
Set the acceptance environment to match the application: the example uses the
Nano/Super presets' 4096-token thinking cap. The tool reads `ADAPTIVE_VISUAL_THINKING_TOKENS`
(15360 when unset). It checks a deliberately exhausted 32-token budget, then the
configured budget on all three videos, requiring completed reasoning and schema-valid JSON. It accepts
inline thinking tags or separate reasoning/content fields. Counts come from
generated token IDs requested with `return_token_ids`, or the server’s
`usage.completion_tokens_details.reasoning_tokens` counter when the opening
marker is in the prompt. Decoded text is never re-tokenized to infer a count;
missing token evidence fails the check. Private receipts retain the IDs/counter. Keep
deployment image/revision receipts alongside the results: API model names alone
cannot prove which checkpoint was loaded. Acceptance is operational evidence,
not a replacement for the 69-query quality evaluation.


### Explicit adaptive video sampling

Adaptive native-video evidence requests send both `REFINEMENT_VIDEO_FPS` (default
4) and `num_frames=40`, so the runtime does not silently substitute its default
frame count when FPS overrides server settings. This is the intended 4 FPS,
at-most-40-frame policy; short inline clips retain the existing minimum-frame
FPS adjustment. Frame transport keeps its existing 2–40-frame policy.

This changes scoring inputs relative to earlier 2 FPS runs and native-video runs
that could use a server default of 32 frames. Effective sampling on the selected
runtime still needs live verification. Start a fresh evaluation/cache directory when upgrading;
provider requests include the explicit cap, and replay rejects changed frame
limits. Keep earlier results with their original code and request metadata rather
than treating this update as metric-equivalent.
