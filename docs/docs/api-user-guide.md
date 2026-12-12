# REST API User Guide

This guide provides a hands-on tutorial for interacting with CDS using the REST API. You'll learn how to create collections, ingest video data, perform searches, and manage your data using direct HTTP calls.

This guide assumes you have successfully deployed CDS using Docker Compose and the virtual environment is activated.

See [API response contracts and operational limits](openapi-contract-notes.md)
for error envelopes, caption upload limits, and backend-specific caption behavior.

## Prerequisites

Before starting, ensure the following:
- CDS services are running (`deploy/standalone/compose.sh up -d`)
- The virtual environment is activated: `source .venv/bin/activate`.
- (For Python examples) The `requests` library is available (installed with CDS)

## Tutorial Overview

This tutorial walks through a complete API workflow:

1. Verify the API is accessible.
2. Check available embedding pipelines.
3. Create a new collection.
4. Prepare video files for ingestion.
5. Ingest videos into the collection.
6. Perform a text-to-video search.
7. Clean up by deleting the collection.

Optional caption search examples are included after the text-to-video search step.

You can follow along using either **curl** (terminal) or **Python** code.

## Step 1: Verify API is Accessible

Check that the CDS API is running and responsive.

::::{tab-set}
:::{tab-item} curl
```bash
curl http://localhost:8888/health
```

Expected response: `OK`

:::

:::{tab-item} Python
```python
import requests

response = requests.get("http://localhost:8888/health")
print(f"Status: {response.status_code}")
print(f"Response: {response.text}")
```
:::
::::

If you get a connection error, verify the services are running with `docker compose -f deploy/standalone/docker-compose.build.yml ps`

## Step 2: List Available Pipelines

Pipelines define the embedding model and vector database configuration. Check which pipelines are available.

::::{tab-set}
:::{tab-item} curl
```bash
curl http://localhost:8888/v1/pipelines
```

:::

:::{tab-item} Python
```python
import requests

response = requests.get("http://localhost:8888/v1/pipelines")
pipelines = response.json()

for pipeline in pipelines.get("pipelines", []):
    print(f"Pipeline: {pipeline['id']}")
    print(f"  Enabled: {pipeline['enabled']}")
    print(f"  Description: {pipeline['config']['index']['description']}")
```
:::
::::

For the Milvus deployment used in this tutorial, the response should include the `cosmos_video_search_milvus` pipeline, which uses CE1 OSS for video embeddings and Milvus for vector storage.

### Document input validation

`POST /v1/collections/{collection_id}/documents` accepts media supported by the
selected pipeline. The shipped Cosmos video pipelines accept `video/mp4`;
C-Radio image pipelines accept `image/jpeg` and `image/png`. Other media returns
HTTP 415 before any download, model request, or replacement of existing rows.
Custom pipelines can declare their media types under
`index.pipeline.metadata.supported_mime_types` in their pipeline configuration.

Precomputed embeddings bypass media processing, so their MIME type continues to
describe the original asset. Their dimension must match the existing collection's
visual embedding field, and every value must be finite. Invalid vectors return
HTTP 422 before any document in the request replaces existing data. This applies
to both Milvus and LanceDB.

Media URLs must be absolute HTTP(S) URLs with a valid host/port, without embedded
credentials or fragments. Invalid syntax returns HTTP 422 without echoing the URL.
Signed query strings are preserved for valid URLs. Text imports on custom text
pipelines also follow the [outbound import policy](import-url-security.md).
An embedding service's rejection of the supplied media/source returns its client
error status with a generic detail; service outages remain server errors. A
syntactically valid URL is not a promise that its resource exists or can be read.

When `dataset_id` is supplied, the upload response returns it and the indexed
metadata retains the same association. These checks do not make replacement
transactional if a later model or storage operation fails.

## Step 3: Create a Collection

Create a new collection using the `cosmos_video_search_milvus` pipeline. Collections organize your video embeddings and enable search.

::::{tab-set}
:::{tab-item} curl
```bash
curl -X POST http://localhost:8888/v1/collections \
  -H 'Content-Type: application/json' \
  -d '{
    "pipeline": "cosmos_video_search_milvus",
    "name": "My First Video Collection",
    "tags": {
      "storage-template": "s3://cosmos-test-bucket/videos/{{filename}}"
    }
  }'
```
:::

:::{tab-item} Python
```python
import requests

payload = {
    "pipeline": "cosmos_video_search_milvus",
    "name": "My First Video Collection",
    "tags": {
        "storage-template": "s3://cosmos-test-bucket/videos/{{filename}}"
    }
}

response = requests.post(
    "http://localhost:8888/v1/collections",
    json=payload
)

collection = response.json()
collection_id = collection['collection']['id']
print(f"Created collection: {collection_id}")
```
:::
::::

Save the collection ID from the response. You'll need it for the following steps.

## Step 4: List Collections

Verify your collection was created and retrieve its ID.

::::{tab-set}
:::{tab-item} curl
```bash
curl http://localhost:8888/v1/collections
```

:::

:::{tab-item} Python
```python
import requests

response = requests.get("http://localhost:8888/v1/collections")
collections = response.json()

for collection in collections.get("collections", []):
    print(f"Collection ID: {collection['id']}")
    print(f"  Name: {collection['name']}")
    print(f"  Pipeline: {collection['pipeline']}")
    print(f"  Created: {collection['created_at']}")

collection_id = collections["collections"][0]["id"]
print(f"\nUsing collection ID: {collection_id}")
```
:::
::::

## Step 5: Prepare Videos for Ingestion

For LocalStack (Docker Compose deployment), you need to upload videos to the LocalStack S3 bucket.

### Prepare Sample Videos

For this tutorial, you can either use your own videos or download a small subset of MSR-VTT videos.

### Option 1: Use Your Own Videos

If you have your own video files (`.mp4`, `.avi`, etc.), place them in a directory:

```bash
mkdir -p ~/cds-data/sample-videos
cp /path/to/your/videos/*.mp4 ~/cds-data/sample-videos/
```

### Option 2: Download from MSR-VTT Dataset

Download sample videos from the MSR-VTT dataset. First, download and extract the MSR-VTT video archive from HuggingFace:

```bash
mkdir -p ~/cds-data/msrvtt-videos
cd ~/cds-data/msrvtt-videos

python << 'EOF'
from huggingface_hub import hf_hub_download
import zipfile
from pathlib import Path

print("Downloading MSR-VTT videos from HuggingFace Hub...")
print("Note: This is a large file (~2.1GB) and will take several minutes")

zip_path = hf_hub_download(
    repo_id="friedrichor/MSR-VTT",
    filename="MSRVTT_Videos.zip",
    repo_type="dataset",
    resume_download=True
)

print(f"Downloaded to: {zip_path}")
print("Extracting videos (this may take a while)...")

with zipfile.ZipFile(zip_path) as zf:
    zf.extractall(".")

print("MSR-VTT videos extracted successfully!")

Path(".videos_extracted").touch()
EOF
```

Now, copy a few videos to use for the tutorial. The following command copies the first 5 videos from the MSR-VTT dataset to a sample directory:

```bash
mkdir -p ~/cds-data/sample-videos

find ~/cds-data/msrvtt-videos -name "video70*.mp4" | head -5 | xargs -I {} cp {} ~/cds-data/sample-videos/

cd ~/cds-data/sample-videos
ls -lh *.mp4
```

### Upload Videos to LocalStack

Upload the videos to the LocalStack S3 bucket using the Python boto3 client for S3:

```bash
cd ~/cds-data/sample-videos

python << 'EOF'
import boto3
from pathlib import Path

s3_client = boto3.client(
    's3',
    endpoint_url='http://localhost:4566',
    aws_access_key_id='test',
    aws_secret_access_key='test',
    region_name='us-east-1'
)

bucket = 'cosmos-test-bucket'
prefix = 'videos'

video_files = list(Path('.').glob('*.mp4'))

print(f"Uploading {len(video_files)} videos to s3://{bucket}/{prefix}/")

for video_file in video_files:
    key = f"{prefix}/{video_file.name}"
    print(f"  Uploading {video_file.name}...")
    s3_client.upload_file(str(video_file), bucket, key)

print("\nUpload complete! Verifying...")

response = s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix)
if 'Contents' in response:
    print(f"\nFiles in s3://{bucket}/{prefix}/:")
    for obj in response['Contents']:
        size_mb = obj['Size'] / (1024 * 1024)
        print(f"  {obj['Key']} ({size_mb:.2f} MB)")
else:
    print("No files found in bucket")
EOF
```

The console output should include the uploaded video files with their sizes.

:::{note}
For ingesting from AWS S3 or other S3-compatible storage, refer to the MinIO Support Guide (/docs/guides/minio-support.md) for configuration details.
:::

## Step 6: Ingest Videos

Next, you will ingest the videos into your collection using the REST API. You will use presigned URLs to allow the service to access the videos from S3 storage.

Create a Python script for ingestion:

```bash
cat > ingest_videos.py << 'EOF'
import boto3
import requests

collection_id = "<your-collection-id>"  # Replace with your actual collection ID

s3_client = boto3.client(
    's3',
    endpoint_url='http://localstack:4566',
    aws_access_key_id='test',
    aws_secret_access_key='test',
    region_name='us-east-1'
)

bucket = 'cosmos-test-bucket'
prefix = 'videos'
video_files = ['video70.mp4', 'video700.mp4', 'video7000.mp4', 'video7001.mp4', 'video7002.mp4']

# First, test that we can generate and access presigned URLs
print("Testing presigned URL generation...")
test_key = f"{prefix}/{video_files[0]}"
test_url = s3_client.generate_presigned_url(
    'get_object',
    Params={'Bucket': bucket, 'Key': test_key},
    ExpiresIn=3600
)
print(f"Sample presigned URL: {test_url[:80]}...")

# Verify URL is accessible
try:
    test_response = requests.head(test_url, timeout=5)
    print(f"✓ Presigned URL is accessible (status: {test_response.status_code})")
except Exception as e:
    print(f"✗ Warning: Could not access presigned URL: {e}")
    print("  Continuing anyway...")

# Generate documents with presigned URLs
documents = []
for filename in video_files:
    key = f"{prefix}/{filename}"
    
    presigned_url = s3_client.generate_presigned_url(
        'get_object',
        Params={'Bucket': bucket, 'Key': key},
        ExpiresIn=3600
    )
    
    documents.append({
        'url': presigned_url,
        'mime_type': 'video/mp4',
        'metadata': {'filename': filename}
    })
    
    print(f"Prepared {filename} for ingestion")

print(f"\nRequest preview (first document):")
import json
print(json.dumps(documents[0], indent=2))

print(f"\nIngesting {len(documents)} videos via REST API...")

response = requests.post(
    f"http://localhost:8888/v1/collections/{collection_id}/documents",
    json=documents
)

print(f"Response: {response.status_code}")
if response.status_code == 200:
    result = response.json()
    print(f"✓ Successfully ingested {len(result.get('documents', []))} videos")
    print(f"Document IDs: {[d['id'][:16] + '...' for d in result.get('documents', [])]}")
else:
    print(f"✗ Error: {response.text}")
EOF
```

Edit the script to replace `<your-collection-id>` with your actual collection ID, then run it:

```bash
# Edit the collection ID in the script
nano ingest_videos.py

# Run the ingestion
python ingest_videos.py
```

Note the following when creating the ingestion script:
- Use the `url` field with the presigned URL directly (no special formatting is needed).
- The API automatically handles the request formatting for the CE1 OSS service.
- The `mime_type` must be `'video/mp4'`.
- The script tests URL accessibility before ingesting.

### Alternative: Ingest Video Frames

If you have pre-extracted frames from videos (e.g., from a video processing pipeline), you can ingest them directly without the full video file. This requires exactly 8 frames per video.

**Using Python with base64-encoded frames:**

```python
import base64
import requests
from PIL import Image
import io

collection_id = "<your-collection-id>"

# Extract or load 8 frames from your video
# frames = [frame1, frame2, ..., frame8]  # PIL Image objects or numpy arrays

def frames_to_b64_list(frames, format='JPEG'):
    """Convert list of PIL Images to base64 strings."""
    b64_frames = []
    for frame in frames:
        buffer = io.BytesIO()
        frame.save(buffer, format=format, quality=95)
        b64_frames.append(base64.b64encode(buffer.getvalue()).decode('utf-8'))
    return b64_frames

# Convert frames to base64
frames_b64 = frames_to_b64_list(frames)

# Build video_frames content string
video_frames_content = f"data:video_frames/jpeg;base64,{{{','.join(frames_b64)}}}"

# Ingest using DocumentUploadJson format
document = {
    'content': video_frames_content,
    'mime_type': 'video/mp4',
    'metadata': {'source': 'extracted_frames', 'title': 'My Video'}
}

response = requests.post(
    f"http://localhost:8888/v1/collections/{collection_id}/documents",
    json=[document]
)
print(f"Ingestion status: {response.status_code}")
```

**Using presigned URLs to frame images:**

```python
# If frames are stored as images in S3
frame_urls = [
    "https://bucket.s3.amazonaws.com/video1/frame_0.jpg",
    "https://bucket.s3.amazonaws.com/video1/frame_1.jpg",
    # ... 8 URLs total
]

video_frames_content = f"data:video_frames/jpeg;presigned_url,{{{','.join(frame_urls)}}}"

document = {
    'content': video_frames_content,
    'mime_type': 'video/mp4',
    'metadata': {'source': 's3_frames'}
}
```

**Requirements:**
- Exactly **8 frames** per video
- Supported formats: `jpeg`, `jpg`, `png`
- Frames should be evenly distributed across the video duration

## Step 7: Perform a Search

Now that videos are ingested, perform a text-to-video search to find relevant content.

::::{tab-set}
:::{tab-item} curl
```bash
COLLECTION_ID="<your-collection-id>"

curl -X POST http://localhost:8888/v1/collections/${COLLECTION_ID}/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": [{"text": "person walking outdoors"}],
    "top_k": 3
  }'
```
:::

:::{tab-item} Python
Create a search script:

```bash
cat > search_videos.py << 'EOF'
import requests
import json

collection_id = "<your-collection-id>"  # Replace with your actual collection ID

search_payload = {
    "query": [{"text": "person walking outdoors"}],
    "top_k": 3
}

print(f"Searching collection: {collection_id}")
print(f"Query: {search_payload['query'][0]['text']}\n")

response = requests.post(
    f"http://localhost:8888/v1/collections/{collection_id}/search",
    json=search_payload
)

print(f"Response status: {response.status_code}")

if response.status_code != 200:
    print(f"Error: {response.text}")
else:
    results = response.json()
    
    retrievals = results.get('retrievals', [])
    print(f"Found {len(retrievals)} results:\n")
    
    for i, result in enumerate(retrievals, 1):
        print(f"Result {i}:")
        print(f"  Score: {result['score']:.4f}")
        if 'metadata' in result:
            if 'filename' in result['metadata']:
                print(f"  Filename: {result['metadata']['filename']}")
            if 'source_url' in result['metadata']:
                print(f"  Video: {result['metadata']['source_url'][:70]}...")
EOF
```

Edit and run the script:

```bash
nano search_videos.py  # Update collection_id
python search_videos.py
```
:::
::::

The response includes ranked video segments with similarity scores based on cosine similarity (the range is `0.0-1.0`, where higher values indicate better matches). Results are sorted by score, with the most relevant videos first.

## Optional: Caption Search

### Atomic keyword-caption bulk imports

`POST /v1/captions/bulk-insert` accepts up to 1000 guarded S3 Parquet paths
with `clip_id` and `summary` columns. Every file is staged and validated before
one PostgreSQL transaction writes captions and their keyword-search index.
The complete staging, decoding, lock wait and transaction run in a worker
thread; temporary files are removed on success and failure. Invalid Parquet,
missing columns, null clip IDs or summaries, a null selected model name, or invalid
timestamps return 422. An omitted model-name column uses `default`; an explicit
model-name override takes precedence over file metadata. Timestamps
must be finite and fit PostgreSQL's 32-bit `REAL` type without overflowing or
rounding a nonzero value to zero during parsing or float32 conversion; omitted
timestamps retain the `-1` default. Numeric and string zero values remain valid.
Valid caption strings, including empty strings, remain accepted. Unsafe source paths return
400. Resource-budget violations return 413. Missing S3 objects, including objects
that disappear during a read, return a sanitized 422. Other source, local
filesystem and database failures remain server errors; no failed request leaves
a partial import.

The backend process accepts these positive-integer operator settings:

| Setting | Default | Scope |
| --- | --- | --- |
| `CAPTION_IMPORT_MAX_FILE_BYTES` | 209715200 (200 MiB) | Compressed bytes per S3 file |
| `CAPTION_IMPORT_MAX_TOTAL_BYTES` | 1073741824 (1 GiB) | Total staged bytes per request |
| `CAPTION_IMPORT_MAX_DECODED_BYTES` | 134217728 (128 MiB) | Conservative decoded batch budget |
| `CAPTION_IMPORT_MAX_DECODED_TOTAL_BYTES` | 536870912 (512 MiB) | Total decoded DataFrame bytes per request |
| `CAPTION_IMPORT_MAX_ROWS` | 1000000 | Total rows per request |

Files are streamed without trusting their declared size. Only the six supported
caption columns are decoded, in batches of at most 2000 rows. Before decoding,
a conservative uncompressed row-group estimate accounts for dictionary expansion
and Python object overhead; actual Arrow and DataFrame sizes are also checked.
A separate total decoded-data limit bounds retained clip identifiers and avoids
accepting an arbitrarily large expansion spread across many small batches.
Large row groups can therefore be rejected even when they would decode below
the budget. Write smaller Parquet row groups or raise the operator budget for
trusted inputs. These are per-request data budgets, not a process-wide RSS cap;
service concurrency and process memory limits still apply. File-level model and
data-source overrides keep their existing behavior across every batch.

### Semantic and keyword caption search

If you have captions for indexed clips, upload a parquet file with `clip_id` and
`caption` columns to populate both semantic caption search and keyword search
for the selected collection.

```bash
COLLECTION_ID="<your-collection-id>"

curl -X GET http://localhost:8888/v1/caption-embedding-nim/health

curl -X POST "http://localhost:8888/v1/collections/${COLLECTION_ID}/caption-embeddings/upload?model_name=default&data_source=my_dataset" \
  -F "file=@captions.parquet"
```

Search captions semantically:

```bash
curl -X POST http://localhost:8888/v1/collections/${COLLECTION_ID}/search \
  -H 'Content-Type: application/json' \
  -d '{
    "caption_semantic_query": "vehicle turns left at an intersection",
    "top_k": 10
  }'
```

Search captions by keyword:

Keyword search normally ranks with BM25. If a caption writer detects a broken
BM25 index, it switches the shared caption table to PostgreSQL tsvector/GIN.
That fallback persists across worker restarts; the application intentionally
does not rebuild BM25 automatically and risk repeating the failure. Phrase and
Boolean matching remain supported, but fallback ranking uses `ts_rank`, so
result scores and ordering can differ. Caption writes maintain the fallback
vectors even while BM25 is active, including uploads concurrent with recovery.
Unmatched double quotes are treated as separators without discarding terms.

```bash
curl -X POST http://localhost:8888/v1/collections/${COLLECTION_ID}/search \
  -H 'Content-Type: application/json' \
  -d '{
    "caption_query": "stop sign",
    "top_k": 10
  }'
```

Combine text-to-video search with semantic caption search:

```bash
curl -X POST http://localhost:8888/v1/collections/${COLLECTION_ID}/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": [{"text": "vehicle driving on road"}],
    "caption_semantic_query": "vehicle swerves near traffic",
    "top_k": 10,
    "rank_mode": "primary_score"
  }'
```

`rank_mode` controls the final ordering when multiple search signals are used. When omitted, the API uses `primary_score`. Supported values are `primary_score`, `rrf`, `original`, and `default`; `default` is an alias for `original`.

Before deleting captions, finish all backend-native asynchronous bulk imports
of preembedded data for the selected collection. These jobs do not hold the
caption lifecycle lock for their lifetime and can republish imported caption
metadata after deletion. Wait for each import job to complete before proceeding.

To remove both caption search representations and caption text metadata from
this collection while preserving its visual documents and vectors:

```bash
curl -X DELETE "http://localhost:8888/v1/collections/${COLLECTION_ID}/caption-embeddings"
```

Other collections are preserved even when they use the same clip IDs. An empty
existing collection succeeds with HTTP 200. If cleanup returns 503, retry the
DELETE; new caption uploads return 409 while deletion is pending. Keyword
removal counts are retained across retries, while native cleanup counts cover
the successful attempt. A DELETE after a new successful upload removes that
new upload. Global keyword-only upload APIs remain supported; their records
are retained globally, but this collection stops using legacy global captions
after deletion.

Metadata Parquet updates that write `caption` or `caption_model` also require
`CAPTION_PG_URL` and participate in the same collection lifecycle lock; they
cannot publish caption text while deletion is pending. A writer waiting across
completed deletion is rejected by a persistent generation fence and requires an
explicit retry. Validation and publication hold the same lock. Dry runs and updates
to unrelated metadata retain their existing behavior.

## Step 8: Delete the Collection

When you're done experimenting, clean up by deleting the collection. This removes all ingested data and embeddings.

:::{warning}
Deletion is permanent and cannot be undone.
:::

::::{tab-set}
:::{tab-item} curl
```bash
COLLECTION_ID="<your-collection-id>"

curl -X DELETE http://localhost:8888/v1/collections/${COLLECTION_ID}
```
:::

:::{tab-item} Python
```python
import requests

collection_id = "<your-collection-id>"

response = requests.delete(
    f"http://localhost:8888/v1/collections/{collection_id}"
)

print(f"Collection deleted: {response.status_code}")
```
:::
::::

## Complete Example Script

Here's a complete Python script that performs all the tutorial steps from start to finish:

```bash
cat > api_tutorial_complete.py << 'EOF'
import requests
import boto3
from pathlib import Path
import time

BASE_URL = "http://localhost:8888"

print("=" * 60)
print("CDS REST API Complete Tutorial")
print("=" * 60)

# Step 1: Check API Health
print("\n1. Checking API health...")
health = requests.get(f"{BASE_URL}/health")
assert health.status_code == 200, "API not healthy"
print("   ✓ API is healthy")

# Step 2: List Available Pipelines
print("\n2. Listing available pipelines...")
pipelines_resp = requests.get(f"{BASE_URL}/v1/pipelines")
pipelines = pipelines_resp.json()
pipeline_id = "cosmos_video_search_milvus"
print(f"   ✓ Using pipeline: {pipeline_id}")

# Step 3: Create Collection
print("\n3. Creating collection...")
collection_payload = {
    "pipeline": pipeline_id,
    "name": "API Tutorial Collection",
    "tags": {"storage-template": "s3://cosmos-test-bucket/videos/{{filename}}"}
}
collection_resp = requests.post(f"{BASE_URL}/v1/collections", json=collection_payload)
collection_id = collection_resp.json()["collection"]["id"]
print(f"   ✓ Created collection: {collection_id}")

# Step 4: List Collections
print("\n4. Listing collections...")
collections = requests.get(f"{BASE_URL}/v1/collections").json()
print(f"   ✓ Total collections: {len(collections.get('collections', []))}")

# Step 5: Prepare and Upload Videos to LocalStack
print("\n5. Preparing sample videos...")

# Assuming videos are already downloaded to ~/cds-data/sample-videos
sample_dir = Path.home() / "cds-data" / "sample-videos"
video_files = list(sample_dir.glob("*.mp4"))[:5]

if not video_files:
    print("   ✗ No videos found. Please download videos first (see Step 5 in guide)")
    exit(1)

print(f"   Found {len(video_files)} videos in {sample_dir}")

# Upload to LocalStack
s3_client = boto3.client(
    's3',
    endpoint_url='http://localstack:4566',
    aws_access_key_id='test',
    aws_secret_access_key='test',
    region_name='us-east-1'
)

bucket = 'cosmos-test-bucket'
prefix = 'videos'

print("   Uploading videos to LocalStack...")
for video_file in video_files:
    key = f"{prefix}/{video_file.name}"
    s3_client.upload_file(str(video_file), bucket, key)
    print(f"      Uploaded {video_file.name}")

# Step 6: Ingest Videos
print("\n6. Ingesting videos via REST API...")

documents = []
for video_file in video_files:
    key = f"{prefix}/{video_file.name}"
    presigned_url = s3_client.generate_presigned_url(
        'get_object',
        Params={'Bucket': bucket, 'Key': key},
        ExpiresIn=3600
    )
    documents.append({
        'url': presigned_url,
        'mime_type': 'video/mp4',
        'metadata': {'filename': video_file.name}
    })

ingest_resp = requests.post(
    f"{BASE_URL}/v1/collections/{collection_id}/documents",
    json=documents
)

if ingest_resp.status_code == 200:
    print(f"   ✓ Ingested {len(documents)} videos")
else:
    print(f"   ✗ Ingestion failed: {ingest_resp.text}")
    exit(1)

print("   Waiting for embeddings to be generated (30 seconds)...")
time.sleep(30)

# Step 7: Perform Search
print("\n7. Performing text-to-video search...")
search_payload = {
    "query": [{"text": "person walking"}],
    "top_k": 3
}

search_resp = requests.post(
    f"{BASE_URL}/v1/collections/{collection_id}/search",
    json=search_payload
)

results = search_resp.json()
retrievals = results.get('retrievals', [])
print(f"   ✓ Found {len(retrievals)} results")

for i, result in enumerate(retrievals, 1):
    print(f"\n   Result {i}:")
    print(f"      Score: {result['score']:.4f}")
    if 'metadata' in result and 'filename' in result['metadata']:
        print(f"      Filename: {result['metadata']['filename']}")

# Step 8: Delete Collection
print("\n8. Cleaning up - deleting collection...")
delete_resp = requests.delete(f"{BASE_URL}/v1/collections/{collection_id}")
print(f"   ✓ Collection deleted (status: {delete_resp.status_code})")

print("\n" + "=" * 60)
print("✅ Tutorial complete!")
print("=" * 60)
EOF
```

You can run the complete tutorial script as follows:

```bash
python api_tutorial_complete.py
```

:::{note}
Ensure you have already downloaded videos to `~/cds-data/sample-videos` as described in Step 5 of the tutorial.
:::

## Next Steps

Now that you've learned the basics of the CDS REST API, continue your learning:

**[Back to User Guide](user-guide.md)** - Explore CDS API and CLI workflows

### Continue Learning

- **[API Reference](api-reference.rst)**: A full list of available API endpoints
- **[API Examples](guides/api-examples.md)**: Examples demonstrating advanced operations, including video-to-video search, filters, bulk operations, and more.
- **[API Troubleshooting](troubleshooting.md#rest-api-troubleshooting)**: Common API issues and solutions
- **[OpenAPI Schema](../api_reference/openapi_schema_cds.json)**: Machine-readable API specification

### Other Resources

- **MinIO Support Guide (`/docs/guides/minio-support.md`)**: Configure alternative S3-compatible storage
- **[Docker Compose Troubleshooting](troubleshooting-docker-compose.md)**: Deployment troubleshooting
