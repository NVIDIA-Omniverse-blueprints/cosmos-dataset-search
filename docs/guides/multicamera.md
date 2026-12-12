# Configuring multicamera datasets

The `cosmos_multicam_video_search_milvus` pipeline stores one video embedding per camera view and groups results by clip identity. Each collection declares its own camera layout. Camera names, camera count, descriptions, coordinate frame, input field names and advisor prompts are configuration rather than Python constants.

## Create a collection from YAML

Start with [camera_schema.yaml](../../configs/multicamera/camera_schema.yaml), which contains the seven PhysicalAI AV cameras and their default field mappings. For another dataset, edit its camera entries, descriptions, reference frame, field mappings and advisor settings before creating the collection. Use the existing collection configuration for storage, index and metadata settings, and provide the camera schema separately:

Add or remove entries in `cameras` to match the dataset. Four-camera and five-camera rigs use the same schema; camera count, advisor output keys and retrieval sizing come from that list. Missing views within an individual clip are allowed.

```bash
cds collections create cosmos_multicam_video_search_milvus \
  --name my-multicamera-dataset \
  --camera_schema_yaml configs/multicamera/camera_schema.yaml \
  --profile your-profile
```

The CLI loads the YAML locally and sends its validated contents as `init_params.multicamera`. The server persists the resolved configuration, including default prompts, in the existing collection registry. No server file mount or database migration is required. Alternatively, put the same object under `init_params.multicamera` in the file passed to `--config_yaml`, or send it in `POST /v1/collections`.

Required schema:

| Setting | Contract |
|---|---|
| `version` | `1` |
| `reference_frame` | Describe the dataset's direction convention; names alone do not determine orientation. |
| `cameras` | 1 to 64 uniquely named views. Names use letters, digits, hyphens or underscores, without `__`. |
| Each camera | `name`, `description` and `position`; optional `fov_degrees` in `(0, 360]`. |
| `clip_id_field` | Field or dotted metadata path containing shared clip identity; defaults to `clip_id`. |
| `camera_view_field` | Field or dotted metadata path containing a configured camera name; defaults to `camera_view`. |
| `advisor` | Optional `enabled`, `view_selection`, `default_guidance`, `system_prompt` and `user_prompt`. |
| `reranker` | Optional single-view and `bundle_*_prompt` instructions for planning, evidence and judgment. |
| `view_bundle` | `enabled` (default true), `max_views` (1 to 64; default 8), and declared shared-clock settings. |

New multicamera collections without a declared schema return 422. Existing collections without configuration continue to use the packaged PhysicalAI profile. Other pipelines retain their current camera validation and behavior.

## Document and embedding uploads

Send one document per available view. Missing views are allowed; missing identity, undeclared cameras and duplicate clip/view identities in a request are errors. With the default PAI schema, metadata can contain:

```json
{"clip_id": "clip-3", "camera_view": "camera_rear_tele_30fov", "weather": "rain"}
```

For nested metadata, change `clip_id_field` and `camera_view_field` in `camera_schema.yaml` to the matching dotted paths, such as `recording.sequence` and `sensor.name`. Camera names in each document must match the camera entries you configure.

The two identity paths must resolve to separate scalar values. A path cannot contain the other path: for example, `source.identity` and `source.identity.camera` are incompatible because `source.identity` cannot be both a clip ID and an object.

Input paths must remain available after normalization. Use `clip_id` and `camera_view` directly, or keep custom paths outside the reserved roots `clip_id`, `camera_view`, `camera_caption`, `camera_position`, `camera_reference_frame` and `camera_fov`. For example, `recording.sequence` is valid, while `clip_id.original` is rejected when creating the schema because normalization replaces the `clip_id` object with its canonical string value.

The storage fields `id`, `embedding` and `content` cannot appear at the top level of multicamera metadata or as mapping roots. Keep original source fields under a metadata object, such as `source.id`, so they cannot overwrite canonical storage values. This validation runs before indexing or duplicate deletion.

Raw-video and precomputed-embedding uploads normalize this into `clip_id`, `camera_view`, `camera_caption`, `camera_position`, `camera_reference_frame` and optional `camera_fov`. Extra JSON metadata survives. The returned document ID is the canonical clip/view identity used for indexing and duplicate handling. Simple, unambiguous IDs retain `{clip_id}__{camera_view}`; identities containing other characters, exceeding 100 characters, ending the clip ID with `_`, or starting the camera name with `_` use a deterministic SHA256 ID. Thus `(clip_, front)` and `(clip, _front)` remain distinct. Existing ambiguous records require deliberate re-ingestion; stored records are never silently renamed.

Use dynamic metadata, or declare every normalized and extra metadata field in the collection's static schema. Supply the correct video URL for each view so later VLM refinement inspects that selected view.

## Bulk Parquet imports

Milvus bulk import bypasses the embedder. Publish canonical `id`, `clip_id` and `camera_view` columns, or `id` with JSON `$meta` containing the canonical metadata. Apply input field mappings before writing Parquet. Every row is checked for known cameras, nonempty clip identity and a matching canonical document ID before any bulk job is submitted. Embeddings retain the existing 256-dimensional Cosmos-Embed1 contract.

Preparation code can use the shared normalization contract:

```python
from src.visual_search.common.multicamera import (
    MultiCameraConfig, multicamera_document_id, normalize_camera_metadata,
)

config = MultiCameraConfig.model_validate(yaml.safe_load(schema_file))
metadata = normalize_camera_metadata(input_metadata, config)
row = {
    **metadata,
    "id": multicamera_document_id(metadata["clip_id"], metadata["camera_view"]),
    "embedding": embedding,
    "source_url": camera_video_url,
}
```

Existing canonical PhysicalAI Parquet can be imported without re-embedding. Camera descriptors used at search time come from the collection's declared schema. The schema's identity mapping and camera layout stay fixed after creation; use a new collection to change that contract.

## Edit advisor prompts

The default generic prompts live in [prompts.yaml](../../src/visual_search/common/multicamera_profiles/prompts.yaml). A schema can override them under `advisor`. The user prompt must include `$query` and `$camera_layout`; `$reference_frame` is optional. JSON braces are literal and `$$` represents a literal dollar sign. Unknown template variables are rejected.

To change prompts on an existing collection, write advisor settings to YAML and run:

```bash
cds collections configure_camera_advisor COLLECTION_ID advisor.yaml --profile your-profile
```

This sends `PATCH /v1/collections/{id}` with `camera_advisor` and merges only supplied settings. It does not alter the stored camera layout or indexed documents. For example, `enabled: false` disables camera boosting without replacing the prompt.

Search derives the advisor output schema and overfetch count from the declared views. The response includes `camera_advice` with `status`, `source`, `weights`, a short `rationale`, and the query/collection guidance used. A disabled endpoint, network failure or invalid response explicitly reports `disabled` or `unavailable`, with no recommended weights. `no_matching_view` means the advisor returned zeros for every configured camera. These fallback cases search all views without camera preferences; clients must not present them as a valid all-zero recommendation. Results are collapsed to the best camera per clip and retain the selected camera's metadata and media location.

`advisor.default_guidance` records a collection-specific interpretation convention. The PhysicalAI starter treats unqualified road-control and ego-path queries as the approaching road, with forward primary and forward-adjacent/detail support. Change or remove that convention for another domain. Explicit query relationships and per-query instructions override it; the generic pipeline has no camera-name or driving-query lookup table.

The AV starter also interprets driving-action phrases with an omitted subject as ego actions. For example, "overtaking a truck towing a trailer" means ego overtakes the truck, the truck tows the trailer, and the passing side is unspecified. Explicit subjects and passive constructions override this default: "a truck overtakes ego" and "being overtaken by a truck" describe the opposite event. This editable convention is frozen in `camera_intent.default_guidance` and reaches both rubric-planning passes, VLM evidence and LLM judgment. It does not rewrite the embedding query or establish that the event occurred. Existing collections retain their saved prompts; update their advisor guidance and reranker templates explicitly to adopt new defaults.

## Per-query camera intent

For an authenticated advisor in Blueprint Helm, set `cameraAdvisor.apiKeySecret.name` and `cameraAdvisor.apiKeySecret.key` on the visual-search subchart to reference an existing Kubernetes secret. The chart injects `CAMERA_ADVISOR_API_KEY` with `secretKeyRef`; it does not store the key in values or collection metadata.

The advisor is text-only and can use a different model endpoint from video evidence generation. Set `CAMERA_ADVISOR_BASE_URL`, `CAMERA_ADVISOR_MODEL`, and, if required, `CAMERA_ADVISOR_API_KEY` in the service environment. URL/key settings fall back to the existing `NVIDIA_INFERENCE_API_URL` and `NVIDIA_INFERENCE_API_KEY`. For a compatible Qwen endpoint, `CAMERA_ADVISOR_ENABLE_THINKING=false` sends `chat_template_kwargs.enable_thinking`; leave it unset for servers without that extension. Supply credentials through deployment secrets, never the collection YAML. Blueprint Helm accepts the URL/model/thinking overrides under `env`; Compose accepts the same environment variables.

Send `camera_guidance` in `POST /v1/collections/{id}/search` to clarify intended views for one search. It accepts up to 4,000 characters, does not update the collection, and is not appended to the semantic embedding query. For example:

```json
{
  "query": [{"text": "2 way stop sign intersection"}],
  "camera_guidance": "The intersection ego has already passed: favor the rear-facing view and rear diagonals; exclude forward views.",
  "top_k": 20
}
```

For exact control, optional `camera_weights` bypasses the advisor and returns `source: user`. Supply configured camera names with finite numbers in `[0,1]`; omitted views receive zero and at least one weight must be positive. Explicit zero-weight views are excluded even when the collection's automatic advisor uses `view_selection: all`. Unknown names, invalid weights and camera controls on a non-multicamera collection return 422. Both controls are query-local; changing collection prompts later does not change an already returned recommendation.

Weights are relative retrieval priorities, not probabilities or strict camera ordering. Supporting views can outrank a primary view when their semantic match is stronger. The rationale describes intended visibility; it does not establish that a retrieved video contains the event.

The reusable refinement context freezes query guidance, the collection convention and camera geometry. The planner, VLM and judge receive those interpretation fields. Advisor rationale, status and numeric priorities remain in the snapshot for debugging but are excluded from rendered model context. Later query changes or collection updates cannot change the frozen context. Camera preferences neither multiply refinement scores nor count as visual evidence.

Optional `camera_min_weight` in the search request excludes positive priorities below that value before retrieval. It defaults to `0` and accepts finite numbers in `[0,1]`. This explicit filter also applies with `view_selection: all`; if no positive recommendation meets it, the result is empty. Unavailable, disabled or all-zero advice retains the existing unweighted fallback. A high threshold can remove coverage needed for a multi-view event, so use the default when the advisor should retain all plausible event regions.

`advisor.view_selection: relevant` is the default. If the advisor returns any positive weights, search only those configured cameras before applying the vector candidate limit. Zero-weight views are excluded, and caller-supplied filters remain an intersection; an incompatible camera filter returns no results. An all-zero map, a disabled advisor or a non-text query searches all views. To retain all cameras with soft score boosts only, set `view_selection: all` in the advisor YAML and apply it with `configure_camera_advisor`.

Among eligible views, each clip selects the view with the highest `raw_score * (1 + camera_weight)`. Results expose `raw_score`, `camera_weight` and `_camera_weighted_score`. The raw semantic score remains available separately. Final `rrf` and `primary_score` ranking use the camera-adjusted vector signal so they do not undo the boost. Grouping and the final result limit follow camera weighting; a client `group_by_field` cannot discard views before their weights are applied.

## Camera-aware VLM and rubric refinement

When query-conditioned rubric refinement is requested for a multicamera result, the fast-search snapshot freezes the selected camera's name, position, description, optional field of view, reference frame and reranker prompt settings. It also freezes query guidance, the collection convention, advisor status/rationale and the complete camera priority selection, including excluded views. With view bundles enabled, the VLM inspects the selected parent's supplied camera videos together in a camera-labelled contact sheet over time. With one supplied view it inspects the original video. The LLM judge receives the same camera context plus the structured observations. Numeric priorities and advisor rationale are debugging fields only; they are not rendered in planner, VLM or judge requests. The frozen bundle lists every supplied view and any selected views that are unavailable or beyond the configured budget. Neither stage receives retrieval scores or stored candidate captions as judging input. Queued jobs and checkpoint resumes keep their frozen camera context even if the collection's prompts are edited later.

The durable refinement snapshot omits metadata fields rejected by the credential guard, including credential-like field names and fields containing signed URLs or inline media. Other metadata and the canonical clip/view identity remain available. A dataset identifier named `scenario_token`, for example, stays in the fast-search response but is omitted from the durable refinement result. This keeps the credential checks intact without disabling refinement for the whole result set.

The default camera instructions in `prompts.yaml` distinguish image coordinates from dataset coordinates, account for rear and side viewpoints, and treat hidden regions and incomplete intervals as uncertainty. Stationary cameras do not inherit an ego-vehicle viewpoint. A camera descriptor explains geometry; it does not establish an event or absence. The rubric, verdict schema and deterministic scoring rules stay the same. Single-camera collections keep their existing evidence and judging prompts.

For camera-aware jobs, judgment validation changes any supported verdict to `unknown` when its evidence reports `coverage: none`. This also prevents a negated condition from earning credit for an unseen region. For example, a front view with no rear coverage cannot establish "no vehicle behind ego." Full and partial coverage still use the model's validated observations and verdicts. Jobs without camera context retain their existing validation behavior.

Both rubric planning passes receive the distinct selected views and frozen camera intent from the candidates. They preserve rear, side and stationary-camera conditions instead of restricting the rubric to forward-facing driving footage. The shared rubric stays faithful to the query; each parent candidate is subsequently judged only on its own supplied camera bundle. The planner receives camera geometry, prompt settings and explicit/default interpretation guidance, without candidate identities, media, captions, numeric camera priorities or advisor rationale.

Override `reranker.planner_prompt`, `reranker.evidence_prompt` or `reranker.judgment_prompt` in the camera schema, or merge prompt settings on an existing collection:

```bash
cds collections configure_camera_reranker COLLECTION_ID reranker.yaml --profile your-profile
```

This sends `camera_reranker` to the collection PATCH endpoint. Each template must include `$camera_context`. For evidence and judgment it expands to the supplied cameras, their declared timing, omitted views and reference frame. For planning it expands to the distinct selected views and their declared reference frame. Other template variables are rejected; `$$` escapes a literal dollar sign. For example:

```yaml
judgment_prompt: |-
  Selected camera and dataset coordinate frame:
  $camera_context
  Grade only the supplied structured observations. Do not infer other views.
  Camera geometry is context, not event evidence. Unseen regions, ambiguous
  directions or incomplete intervals require unknown unless observations
  establish the condition or its contradiction. Preserve the rubric.
```

Supply accurate orientation and mounting information in `reference_frame` and each camera's description. The model cannot derive a reliable image-to-world direction mapping from a sensor name alone. The default evidence and judge instructions translate explicit camera-relative positions into that frame: an observed object in front of an explicitly rear-facing ego camera is behind ego. A visible headlight or grille describes the actor's appearance and does not establish its ego-relative position. Contradictory ego-relative observations still require uncertainty; the judge must not repair visual facts. Camera evidence instructions stay in the video request's user message. The global system prompt is shared with single-camera evidence requests. Camera-aware hosted jobs use the separate revision `query-conditioned-rubric/multicamera/2026-10-30.v2`. Ordinary jobs retain the current reranker revision `query-conditioned-rubric/2026-10-22.v13`. The worker accepts both and rejects unsupported revisions rather than reusing incompatible checkpoints. Collection-local prompt changes are frozen separately in each search context.

For narrow fields of view, image size alone cannot establish a close following gap. The planner and judge instructions require supporting depth and temporal observations, with uncertainty when these cues are insufficient. Constant apparent size does not prove a safe gap, and an unsupported event label is not visual evidence. These prompts do not calibrate distance or guarantee model accuracy; inspect the per-condition observations and verdicts for the selected video.

## Parent clips and synchronized evidence

With `view_bundle.enabled: true`, Top K counts unique parent clip IDs. The existing maximum camera-weighted similarity selects each parent and its representative child ID. The response keeps that child `id` for compatibility and adds `parent_clip_id`, `camera_views`, `camera_time_alignment` and `omitted_camera_views`. Sibling views are fetched by shared clip ID after ranking; they need not independently survive the vector Top K. Only selected cameras that satisfy the caller's filters are included. The representative comes first. The advisor also returns `coverage` entries: each names a required region or event phase and lists cameras with interchangeable declared coverage. Selection keeps the representative, prefers the highest-priority available cameras for each uncovered requirement, then removes redundant support, subject to `max_views`. A necessary low-priority view remains when it is the best available coverage for a missing phase. Disabling bundles preserves the previous single-view response and refinement path.

For an unspecified passing side, the coverage plan inspects both plausible side regions; the rubric accepts the event on either side and must not require both. An explicit actor or direction overrides defaults. Missing subject, action or context is filled only by user guidance or an editable collection convention, never inferred from a dataset name. A convention cannot invent an omitted action. For an "anywhere" query, all distinct regions can remain necessary; there is no universal four-camera cap. Cameras are interchangeable only when their descriptions establish equivalent coverage, not merely because their names are adjacent.

The response adds `camera_selection_rationale`, `camera_coverage_gaps` and preview-only `other_camera_views`. The `camera_views` field contains the main group; `other_camera_views` contains the remaining eligible views for previews. Only the main group is frozen as refinement media. Clients can retain these previews from search when displaying the matching refined result; the standalone refinement result API does not restore those preview-only sources. Filters, explicit exclusions and `camera_min_weight` still constrain both groups. Missing media, excluded coverage or an insufficient budget is reported as a coverage gap; it does not add a scored condition. If an older advisor response has no coverage plan, or manual priorities bypass the advisor, selection conservatively keeps eligible views up to the limit and explains that fallback.

`camera_views` includes each source document ID, camera name, URL, metadata and optional timeline offset. An unsearched support view has a null similarity score. The parent score is a retrieval signal; it does not establish that the event occurred. Grouped refinement applies the existing rubric and deterministic score once per parent. It does not sum per-camera scores or reward the number of cameras.

A shared parent ID does not prove synchronization. Choose `view_bundle.time_alignment` explicitly:

| Mode | Required dataset contract |
|---|---|
| `unknown` | Default. Views retain independent local timestamps; cross-view temporal order cannot be assumed. |
| `clip_relative` | Camera starts share a clip clock. Offsets default to zero, or come from the metadata path named by `offset_field`. |
| `source_frame_index` | Offsets equal the metadata `frame_index_field` divided by `fps_field`, which default to `source_first_frame_index` and `playback_fps`. Requires a shared source-frame origin across cameras. |

Missing or invalid timing makes the whole bundle's alignment unknown. Source-frame alignment describes the dataset's declared clock, not measured calibration. Set it for WaymoQA's extracted views only when their documented camera frame indices share that origin.

Existing collections can update this setting without reindexing:

```json
{"camera_view_bundle": {"enabled": true, "max_views": 8, "time_alignment": "source_frame_index"}}
```

Send this body to `PATCH /v1/collections/{id}`. It changes no indexed identity or camera layout. Rubric prompts remain editable through `camera_reranker`, including `bundle_planner_prompt`, `bundle_evidence_prompt` and `bundle_judgment_prompt`. Every template requires `$camera_context`.

The worker reads all supplied MP4s through the existing S3 and credential allowlists. It letterboxes full frames, labels camera names and shared or local times, marks missing intervals black, and renders at most 40 temporal samples into one ephemeral video for the current single-video VLM interface. `REFINEMENT_CAMERA_BUNDLE_MAX_BYTES` bounds the aggregate sources (default 512 MiB); the existing single-video byte limit is unchanged. Decoding has process timeouts and cancellation checks. Oversized or unavailable bundles fail explicitly rather than silently grading a subset. No composite media or signed URL is checkpointed. Many views reduce spatial detail and increase preparation cost, so use a view budget appropriate to the query and model. Same-actor continuity and temporal order still require visible evidence.
