# Search and Filtering Guide

# Metadata Filtering

Metadata filters narrow search results based on document attributes. Essential for large-scale datasets where you need to find specific scenarios.

## Examples

### 1. Filter by country

Only return clips captured in Finland.

```json
{
  "filters": {
    "field": "country",
    "operator": "==",
    "value": "Finland"
  }
}
```

Multiple countries with `in`:

```json
{
  "filters": {
    "field": "country",
    "operator": "in",
    "value": ["Finland", "Sweden", "Estonia", "United States"]
  }
}
```

### 2. Filter by camera view

On the **multicam** collection, each row tags which physical camera produced
the clip. Restrict to the three front-facing cameras:

```json
{
  "filters": {
    "field": "camera_view",
    "operator": "in",
    "value": ["camera_front_wide_120fov", "camera_cross_left_120fov", "camera_cross_right_120fov"]
  }
}
```

(On the single-cam PhysicalAI-AV collection `camera_view` is a constant —
`camera_front_wide_120fov` — so filtering on it is a no-op.)

### 3. Filter by frame rate (numeric)

Only clips recorded at 30 fps or higher. Numeric values are **not** quoted.

```json
{
  "filters": {
    "field": "fps",
    "operator": ">=",
    "value": 30
  }
}
```

### 4. Filter by time of day (numeric range)

"Clips recorded between 7 and 9 a.m." (morning rush hour).

```json
{
  "filters": {
    "operator": "AND",
    "conditions": [
      {"field": "hour_of_day", "operator": ">=", "value": 7},
      {"field": "hour_of_day", "operator": "<=", "value": 9}
    ]
  }
}
```

### 5. Filter by month (set membership)

"Winter Nordic clips" — months Nov–Feb in Finland, Sweden, or Estonia.

```json
{
  "filters": {
    "operator": "AND",
    "conditions": [
      {"field": "month",   "operator": "in", "value": [11, 12, 1, 2]},
      {"field": "country", "operator": "in", "value": ["Finland", "Sweden", "Estonia"]}
    ]
  }
}
```

### 6. Filter by dataset split

Train-split clips only.

```json
{
  "filters": {
    "field": "split",
    "operator": "==",
    "value": "train"
  }
}
```

### 7. Filter by platform / sensor configuration

Hyperion 8.1 platforms with at least medium radar coverage:

```json
{
  "filters": {
    "operator": "AND",
    "conditions": [
      {"field": "platform_class", "operator": "==", "value": "hyperion_8.1"},
      {"field": "radar_config",   "operator": "in", "value": ["med", "high"]}
    ]
  }
}
```

### 8. Combine multiple conditions (country + camera + time-of-day)

"Finland front-camera clips recorded between 7 and 9 a.m."

```json
{
  "filters": {
    "operator": "AND",
    "conditions": [
      {"field": "country",     "operator": "==", "value": "Finland"},
      {"field": "camera_view", "operator": "in", "value": ["camera_front_wide_120fov"]},
      {"field": "hour_of_day", "operator": ">=", "value": 7},
      {"field": "hour_of_day", "operator": "<=", "value": 9}
    ]
  }
}
```

### 9. OR across multiple values of the same field

"Clips from Finland *or* Sweden." `in` is the idiomatic form, but `OR` works
too.

```json
{
  "filters": {
    "operator": "OR",
    "conditions": [
      {"field": "country", "operator": "==", "value": "Finland"},
      {"field": "country", "operator": "==", "value": "Sweden"}
    ]
  }
}
```

Shorter, equivalent:

```json
{
  "filters": {
    "field": "country",
    "operator": "in",
    "value": ["Finland", "Sweden"]
  }
}
```

### 10. Exclude a value with NOT

"Anything that isn't a rear camera."

```json
{
  "filters": {
    "operator": "NOT",
    "conditions": [
      {"field": "camera_view", "operator": "==", "value": "camera_rear_tele_30fov"}
    ]
  }
}
```

Equivalently with `!=`:

```json
{
  "filters": {
    "field": "camera_view",
    "operator": "!=",
    "value": "camera_rear_tele_30fov"
  }
}
```

### 11. Nested AND with an OR subgroup

"Train-split clips in morning rush hour that are either German/French *or*
have some radar coverage."

```json
{
  "filters": {
    "operator": "AND",
    "conditions": [
      {"field": "split",       "operator": "==", "value": "train"},
      {"field": "hour_of_day", "operator": ">=", "value": 7},
      {"field": "hour_of_day", "operator": "<=", "value": 9},
      {
        "operator": "OR",
        "conditions": [
          {"field": "country",      "operator": "in", "value": ["Germany", "France"]},
          {"field": "radar_config", "operator": "!=", "value": "none"}
        ]
      }
    ]
  }
}
```

### 12. Crowded scenes (numeric `>`)

Clips with more than 2000 privacy-blurred regions.

```json
{
  "filters": {
    "field": "num_blurred_boxes",
    "operator": ">",
    "value": 2000
  }
}
```

### 13. Exclude one country + restrict to summer

"Everything except U.S. clips, summer months only."

```json
{
  "filters": {
    "operator": "AND",
    "conditions": [
      {"field": "country", "operator": "!=", "value": "United States"},
      {"field": "month",   "operator": "in", "value": [6, 7, 8]}
    ]
  }
}
```

### 14. Specific source chunk

Pin results to a single ingest chunk (useful for reproducibility / debugging):

```json
{
  "filters": {
    "field": "chunk",
    "operator": "==",
    "value": 42
  }
}
```

### 15. String prefix / wildcard match

"Clips whose caption starts with 'highway'." The wildcard character is `%`
(not `*`).

```json
{
  "filters": {
    "field": "caption",
    "operator": "like",
    "value": "highway%"
  }
}
```

## Filter Syntax Reference

CDS uses [Milvus boolean expressions](https://milvus.io/docs/boolean.md) for filtering.

### Comparison Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `==` | Equal to | `vehicle_type == "car"` |
| `!=` | Not equal to | `weather != "clear"` |
| `>` | Greater than | `speed > 60` |
| `<` | Less than | `confidence < 0.8` |
| `>=` | Greater than or equal | `frame_count >= 100` |
| `<=` | Less than or equal | `duration <= 30` |

### Logical Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `and` / `AND` | Logical AND | `vehicle_type == "truck" and action == "turning"` |
| `or` / `OR` | Logical OR | `weather == "rain" or weather == "snow"` |
| `not` / `NOT` | Logical NOT | `not (action == "parked")` |

### Set Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `in` | Value in list | `action in ["accelerating", "braking", "turning"]` |
| `not in` | Value not in list | `vehicle_type not in ["bicycle", "pedestrian"]` |

### String Operators

| Operator | Description | Example |
|----------|-------------|---------|
| `like` | Pattern matching (% wildcard) | `filename like "highway_%"` |

---

# Caption Keyword Search

If a collection has captions uploaded (see the Captions API), you can search the
caption text with keywords, either on its own or combined with the vector query.
Caption keyword search uses PostgreSQL full-text search to decide membership and
BM25 to rank the matches. It is a separate signal from `filters` above (which
matches structured metadata) and from vector similarity.

## Query syntax

Caption queries are **phrase-by-default**: consecutive words are treated as one
contiguous phrase, not a bag of words. Explicit double quotes are preserved,
hyphens become spaces, and the boolean operators `AND` / `OR` / `NOT` (uppercase)
are supported. The building blocks are:

- **Bare words**: consecutive words become one contiguous phrase (`stop sign` matches "stop" immediately followed by "sign").
- **Double quotes**: an explicit phrase (`"red light"`). Multiple quoted phrases with no operator between them are AND-ed.
- **Hyphens**: normalized to spaces, keeping single-letter tokens (`T-intersection` -> the phrase "T intersection").
- **`AND` / `OR` / `NOT`** (uppercase): boolean operators. Each operand can be a single word or a phrase.

### Single terms and phrases

| Query | Matches captions with |
|-------|-----------------------|
| `sign` | the word "sign" |
| `stop sign` | the contiguous phrase "stop sign" |
| `"red light"` | the quoted phrase "red light" |
| `"red light" crossing` | the phrase "red light" AND the word "crossing" (adjacent groups are AND-ed) |
| `T-intersection` | "T intersection" (hyphen becomes a space; the single letter `T` is kept) |

### `AND` (all operands must appear, in any position)

| Query | Matches captions with |
|-------|-----------------------|
| `stop AND sign` | both words "stop" and "sign" |
| `"stop sign" AND pedestrian` | the phrase "stop sign" and the word "pedestrian" |
| `"stop sign" AND "red light"` | both phrases "stop sign" and "red light" |

### `OR` (any operand may appear)

| Query | Matches captions with |
|-------|-----------------------|
| `stop OR sign` | either "stop" or "sign" |
| `"stop sign" OR "red light"` | either phrase "stop sign" or "red light" |
| `bicycle OR pedestrian OR "traffic cone"` | any of "bicycle", "pedestrian", or the phrase "traffic cone" |

### `NOT` (exclude the operand)

| Query | Matches captions with |
|-------|-----------------------|
| `stop NOT sign` | "stop" but not "sign" |
| `"stop sign" NOT pedestrian` | the phrase "stop sign" but not the word "pedestrian" |
| `"stop sign" NOT "traffic light"` | the phrase "stop sign" but not the phrase "traffic light" |
| `NOT sign` | any caption that does not contain "sign" (pure negation, see notes) |
| `NOT "traffic light"` | any caption that does not contain the phrase "traffic light" (pure negation) |

### Combining operators

Operators can be mixed. Precedence follows PostgreSQL text search: `NOT` binds
tightest, then phrase adjacency, then `AND`, then `OR` (so `OR` splits the query
into the broadest groups). Explicit grouping parentheses are not supported in the
query string.

| Query | Interpreted as |
|-------|----------------|
| `"stop sign" AND pedestrian NOT bicycle` | (phrase "stop sign") AND ("pedestrian") AND NOT ("bicycle") |
| `stop OR yield NOT "traffic light"` | ("stop") OR ("yield" AND NOT the phrase "traffic light") |
| `intersection AND "left turn" OR "right turn"` | (intersection AND the phrase "left turn") OR (the phrase "right turn") |

Notes:

- Ranking uses only the positive (non-negated) terms. A negated term filters the
  result set but never contributes to the score, so `stop NOT sign` is ranked as
  if you had searched `stop`, and `"stop sign" NOT "traffic light"` is ranked as
  if you had searched `"stop sign"`.
- `NOT` applies to the whole phrase that follows it, so `NOT traffic light`
  excludes the contiguous phrase "traffic light" (not the two words independently).
- A pure-negation query (only `NOT ...`, with no positive term) returns the full
  complement set with no meaningful ranking. It is most useful as a filter on top
  of a vector query, for example "cars turning" whose captions do not mention
  "intersection".

## Combining caption keywords with vector search

`caption_query` can be combined with a vector `query`. The combine behavior is
derived from `rank_mode`:

| `rank_mode` | Caption combine behavior |
|----------------|----------|
| omitted / `original` | Intersection: keep only the vector results whose captions also match the keyword query. |
| `primary_score` | Intersection: keep only the vector results whose captions also match the keyword query, then sort by the primary active score. |
| `rrf` | Union: merge vector results and caption keyword matches, de-duplicate, then fuse active signal ranks with Reciprocal Rank Fusion. |

### Example: keyword filter on top of a vector query

```json
{
  "query": [{"text": "car turning at an intersection"}],
  "caption_query": "protected right turn",
  "top_k": 20
}
```

### Example: caption keywords only (no vector query)

```json
{
  "caption_query": "stop sign NOT traffic light",
  "top_k": 20
}
```

### Caption search fields

| Field | Description |
|-------|-------------|
| `caption_query` | Keyword/phrase query using the syntax above. |
| `caption_extra_queries` | Extra keyword queries unioned with `caption_query` (the best score per clip is kept) to improve recall. |
| `auto_rewrite` | When `true`, expand `caption_query` into related variants using the shared Cosmos Reason microservice. Explicit `caption_extra_queries` take precedence. |
| `caption_semantic_query` | Embedding-based (ANN) caption search. With a vector query, `original` and `primary_score` use intersection; `rrf` uses union before fusion. |

Matched documents carry a `caption_score` (BM25, normalized so higher is better) in
the response; it is `null` for documents that did not match the caption query.

---

# Query-Conditioned Refinement Reranking

A collection search returns fast CE1 results plus a short-lived
`refinement_context`. Submit that context with a plain-language intent, poll the
job, and then read the refined ranking:

```bash
CONTEXT_ID=$(curl -s -X POST http://localhost:8888/v1/collections/$COLLECTION_ID/search \
  -H 'Content-Type: application/json' \
  -d '{"query":[{"text":"vehicle changes into an exit lane"}],"top_k":100}' \
  | jq -r '.refinement_context.id')

JOB_ID=$(curl -s -X POST http://localhost:8888/v1/collections/$COLLECTION_ID/refinements \
  -H 'Content-Type: application/json' \
  -d "{\"context_id\":\"$CONTEXT_ID\",\"intent\":\"prioritize a complete right lane change\"}" \
  | jq -r '.id')

curl http://localhost:8888/v1/collections/$COLLECTION_ID/refinements/$JOB_ID
curl http://localhost:8888/v1/collections/$COLLECTION_ID/refinements/$JOB_ID/result
```

Accepted jobs must be claimed before `REFINEMENT_QUEUE_TTL_SECONDS` elapses;
the acceptance/status `expires_at` is that queue deadline until a worker
claims the job. Deployments also cap pending work with
`REFINEMENT_MAX_QUEUED_JOBS` globally and
`REFINEMENT_MAX_QUEUED_JOBS_PER_COLLECTION` per collection; a full scope
returns retryable HTTP 429 instead of growing without bound. Admission is
request-agnostic and does not depend on a user identity. After completion,
`expires_at` becomes the result retention deadline.

Operators can inspect runner/storage readiness and queue pressure through
`GET /v1/refinements/health`; `GET /v1/refinements/metrics` exposes the same
low-cardinality queue depth, age, capacity, and stale-lease signals for
Prometheus scraping.

Refinement is **not deterministic**: even at temperature zero, repeated jobs can
produce byte-different evidence, scores, or ordering. In our internal 13-query
Li Auto/AvActions benchmark it improved P@10 by about 15 percentage points over
CE1, with a standard deviation of about 3.4 percentage points. This is a
benchmark result, not a general quality guarantee. On GB300, refining 100 videos
took about 3.5 minutes.

For repeatable evaluation, set `REFINEMENT_VLM_CONCURRENCY=1` and
`REFINEMENT_JUDGE_CONCURRENCY=1`. Warm runs were byte-identical, but a cold
Cosmos request was not; the estimated cost is about 17 minutes per 100 videos
(about 5x, extrapolated from a five-video run). Strict Qwen byte determinism used
`VLLM_BATCH_INVARIANT=1`, `NIM_DISABLE_CUDA_GRAPH=true`, and
`NIM_ENABLE_KV_CACHE_REUSE=false`; its two-request judge latency increased from
3.56 seconds to 60.3 seconds (16.95x). Cosmos still requires separate validation,
so persist completed results when exact replay matters.

---

# Search Parameters

Search parameters (`search_params`) control how Milvus performs the vector search. Tune these to optimize accuracy vs. speed.

## Quick Reference

| Parameter | Index Types | Description | Default |
|-----------|-------------|-------------|---------|
| `nprobe` | IVF_FLAT, IVF_SQ8, IVF_PQ, GPU_IVF | Clusters to search | 32 |
| `ef` | HNSW | Search expansion factor | 64 |
| `radius` | All | Maximum similarity threshold | None |
| `range_filter` | All | Minimum similarity threshold | 0.0 |
| `group_by_field` | All | Deduplicate by field | None |

---

## Index-Specific Parameters

### IVF Indices (`nprobe`)

IVF indices partition vectors into clusters. `nprobe` controls how many clusters to search.

**Trade-offs:**
- **Higher nprobe** → Better recall, slower search
- **Lower nprobe** → Faster search, lower recall

### GPU_CAGRA Index

NVIDIA's GPU-native graph index. Defaults work well for most cases.

```json
{"search_params": {"itopk_size": 256}}
```

---

## Universal Parameters

### `group_by_field` — Deduplication

Returns only the top result per unique value of a metadata field.

```json
{"search_params": {"group_by_field": "video_id"}}
```

**Use cases:**
- Get diverse results across different videos
- Avoid multiple frames from the same video
- Session-level deduplication

### `radius` and `range_filter` — Similarity Thresholds

Control the similarity score range for results.

```json
{
  "search_params": {
    "radius": 0.9,
    "range_filter": 0.3
  }
}
```

- `radius`: Maximum distance (exclude dissimilar results)
- `range_filter`: Minimum distance (exclude near-duplicates)

---

# Full API Example

End-to-end search request: "car changing lanes on a Finnish highway, front
camera, between 7--9 a.m." — returning 50 results deduped per video.

```bash
curl -X POST http://localhost:8888/v1/collections/{collection_id}/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": [{"text": "car changing lanes on highway"}],
    "top_k": 50,
    "filters": {
      "operator": "AND",
      "conditions": [
        {"field": "country",     "operator": "==", "value": "Finland"},
        {"field": "camera_view", "operator": "in", "value": ["camera_front_wide_120fov"]},
        {"field": "hour_of_day", "operator": ">=", "value": 7},
        {"field": "hour_of_day", "operator": "<=", "value": 9}
      ]
    },
    "search_params": {
      "nprobe": 64,
      "group_by_field": "video_id"
    }
  }'
```

Equivalent request using the raw-string filter form:

```bash
curl -X POST http://localhost:8888/v1/collections/{collection_id}/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": [{"text": "car changing lanes on highway"}],
    "top_k": 50,
    "filters": "country == \"Finland\" and camera_view in [\"camera_front_wide_120fov\"] and hour_of_day >= 7 and hour_of_day <= 9",
    "search_params": {
      "nprobe": 64,
      "group_by_field": "video_id"
    }
  }'
```

## Related Documentation

- [Milvus Boolean Expressions](https://milvus.io/docs/boolean.md) — Complete filter syntax
- [Milvus Index Types](https://milvus.io/docs/index.md) — Index selection guide
- [API User Guide](../docs/api-user-guide.md) — Full API documentation
