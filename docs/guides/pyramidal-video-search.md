# Pyramidal Cosmos video search

`cosmos_pyramidal_video_search_milvus` uses the existing Cosmos-Embed1 endpoint
configured by `COSMOS_EMBED_NIM_URI`. By default it indexes each clip as seven temporal
windows: the whole clip, two halves, and four quarters. Search groups results
by `parent_clip_id`. These are relative partitions, not fixed-length sliding
windows.

## Enable and create a collection

Add `cosmos_pyramidal_video_search_milvus` to `ALLOWED_PIPELINES` in the backend
and worker environment. The standalone `.env.example` includes it; existing
`.env` files must be updated explicitly. Use a backend image built from this
MR or a release containing it, with the existing Cosmos-Embed1 service reachable
at `COSMOS_EMBED_NIM_URI`.

Select this pipeline when creating the collection. The API automatically adds
the static `parent_clip_id` field needed for grouping. Dynamic metadata must
remain enabled; `source_url` is optional so inline videos and `video_frames`
can be indexed without a URL. Existing collections with a required static
`source_url` field need schema migration or recreation for URL-less inputs;
collection creation does not change existing storage schemas. The CLI and evaluation harness share
`src/visual_search/client/cosmos_pyramidal_video.yaml` for index and schema settings.

Set `init_params.temporal_pyramid` at collection creation to choose positive
integer partition counts, for example `[1, 3]` for the whole clip plus thirds.
The API persists the effective recipe; the default is `[1, 2, 4]`. Recipe values
are partition counts, not seconds. Each level covers the whole clip with adjacent
windows; different levels overlap. This is not DataScout's fixed 15/10/5/2-second
sliding-window recipe.

Upload source videos or decoded frames through the documents endpoint.
Precomputed embeddings and bulk Parquet imports return HTTP 422 for this
pipeline because they bypass temporal expansion and clip replacement.

## Clip identity and search

The upload document ID is the canonical `source_id` and `parent_clip_id`.
Re-ingesting that ID replaces its existing windows after new embeddings succeed.
Embedding failures preserve the previous windows. Storage deletion and insertion
are separate operations, so a storage failure during replacement requires a retry.
Deletion accepts the parent ID or a stored window ID and removes all sibling
windows. Search returns the parent ID and records the winning window as
`matched_window_id` in metadata; annotations and exclusions apply to the clip.

The video pipeline generates embeddings only. Caption search requires captions
uploaded separately through the existing caption APIs, using the same clip IDs;
semantic caption search also requires caption embeddings. Caption, multi-query,
and hybrid searches group windows before applying the final clip limit.

Frame payloads are prepared one clip at a time. microservice calls remain sequential and
frame resolution is unchanged; concurrent calls and resizing require separate
capacity and retrieval-quality measurements.

## Video storage access

For raw video URLs, configure `COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS` with a
comma-separated list of exact trusted storage origins, including scheme and
any nondefault port. For example:

```text
COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS=https://my-videos.s3.us-east-2.amazonaws.com
```

The configured `AWS_ENDPOINT_URL_S3` or `AWS_ENDPOINT_URL` is also trusted,
which supports the existing Compose LocalStack endpoint. Do not allow an
origin serving untrusted redirects or arbitrary proxy requests. User document
metadata cannot extend this policy. Additional collection buckets must be
explicitly allowed by the deployment operator.

`k8s_up.sh` supplies origins for its deployment bucket by default. Override
`COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS` before bring-up to use other buckets.
A different `CUSTOM_S3_BUCKET_NAME` is not automatically trusted; bring-up warns
when neither standard origin for that bucket is allowed. Direct Helm deployments can set `env.COSMOS_PYRAMID_VIDEO_ALLOWED_ORIGINS`.

The worker downloads approved videos to a temporary local file before running
ffprobe/ffmpeg. Redirects are rejected; raw videos are limited to 512 MiB and
MP4/MOV, Matroska/WebM, or AVI containers. Download I/O has a total deadline,
and subprocess input protocols are restricted to local files. Inline base64 videos
also use local temporary files. An unconfigured URL is rejected before any
network request or video subprocess. Decoded `video_frames` continue through
the existing microservice input contract.

Stored `source_url` metadata retains only the durable origin and path. URL user
information, query strings (including presigned credentials), and fragments are
removed; the complete approved URL is used only to download the input.
