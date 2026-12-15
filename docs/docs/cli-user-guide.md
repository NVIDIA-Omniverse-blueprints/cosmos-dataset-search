# CDS Command Line Interface User Guide

The CDS CLI provides comprehensive command-line tools for managing collections, ingesting data, and performing searches.

## Installation

### Prerequisites

[Prerequisites for CLI installation]

### Installing the CLI

Use the following command to install the CDS CLI:

```bash
# Install CDS CLI with all required dependencies
make install-cds-cli
```

The CDS CLI will be available when the virtual environment is activated:

```bash
source .venv/bin/activate
cds --help
```

## Configuration

### Setting Up API Endpoint

Configure the CLI to connect to your CDS API endpoint. You can set up multiple profiles for different environments.

#### Configure Default Profile

Use the following command to set up the default profile:

```bash
cds config set
```

#### Configure Named Profile

The following commands demonstrate setting two different named profiles:

```bash
# Configure a local deployment profile
cds config set --profile local

# Configure a production profile
cds config set --profile production
```

### Configuration File

The CDS CLI stores configuration at `~/.config/cds/config`:

```ini
[default]
api_endpoint = http://production-endpoint.example.com

[local]
api_endpoint = http://localhost:8888

[production]
api_endpoint = https://production.example.com
```

### Using Profiles

Use the `--profile` flag to select which endpoint to use:

```bash
cds collections list --profile local
```

## S3 Configuration for Data Ingestion

CDS ingests data from S3-compatible storage (LocalStack, MinIO, AWS S3). Configure S3 access using one of the following methods:

### Option 1: Environment Variables (Quick Setup)

The following command configures S3 credentials for ingestion using environment variables:

```bash
export AWS_ACCESS_KEY_ID=test
export AWS_SECRET_ACCESS_KEY=test
export AWS_ENDPOINT_URL=http://localhost:4566  # Required for LocalStack/MinIO
export AWS_DEFAULT_REGION=us-east-1

cds ingest files s3://bucket/videos/ --collection-id <ID> --extensions .mp4
```

### Option 2: AWS Profile (Multiple S3 Endpoints)

This method requires two configuration files:

* `~/.aws/credentials`: Sets access keys

  ```ini
  [cds-s3]
  aws_access_key_id = test
  aws_secret_access_key = test
  ```

* `~/.aws/config`: Sets the endpoint URL. This is required for non-AWS S3 configurations (e.g. `localstack/minio`).

  ```ini
  [profile cds-s3]
  endpoint_url = http://localstack:4566
  region = us-east-1
  ```

For ingestion from AWS S3, your environment variables should look like the following:

```bash
export AWS_ACCESS_KEY_ID=xxxxxxxxxxxxxxxx
export AWS_SECRET_ACCESS_KEY=xxxxxxxxxxxxxxxxxxxx
export AWS_DEFAULT_REGION=us-east-2
# Do not set AWS_ENDPOINT_URL when using AWS S3 (only needed for LocalStack/MinIO)
```

Alternatively, you can set up a profile in your AWS credentials/config files:

* `~/.aws/credentials`: Sets access keys

  ```ini
  [cds-s3-aws]
  aws_access_key_id = xxxxxxxxxxxxxx
  aws_secret_access_key = xxxxxxxxxxxxxxxxxxxx
  aws_session_token = xxxxxxxxxxxxxxxxxxxxxxxxxxxxx # Not necessary for Permanent keys
  ```

* `~/.aws/config`: Sets the region

  ```ini
  [profile cds-s3-aws]
  region = us-east-2
  ```

Then, run ingestion with the following command:

```bash
cds ingest files s3://<bucket>/videos/ \
  --collection-id <ID> \
  --extensions .mp4 \
  --s3-profile cds-s3-aws
```

:::{note}
Do not set `AWS_ENDPOINT_URL` when using AWS S3.
:::


Then, use with `--s3-profile` as follows:

```bash
cds ingest files s3://bucket/videos/ \
  --collection-id <ID> \
  --extensions .mp4 \
  --s3-profile cds-s3
```

**Key Notes**:
- Always use `s3://` URIs (not presigned URLs).
- For LocalStack, the default endpoint is `http://localhost:4566`.
- The profile name format differs between `~/.aws/credentials` and `~/.aws/config`: `[cds-s3]` in credentials, `[profile cds-s3]` in config.

## Managing Pipelines

### List Available Pipelines

List all pipelines available for creating collections:

```bash
cds pipelines list
```

The following is an example output:

```json
{
  "pipelines": [
    {
      "id": "cosmos_video_search_milvus",
      "enabled": true,
      "missing": []
    }
  ]
}
```

To list all pipelines with verbose output, use the `--verbose` flag:

```bash
cds pipelines list --verbose
```

This will output the complete pipeline configuration, including all components, connections, and initialization parameters.

### Using Different Profiles

```bash
# List pipelines from a different endpoint
cds pipelines list --profile production
```

## Managing Collections

### Create a Collection

Use the `collections create` command to create a new collection for storing and searching videos:

```bash
cds collections create --pipeline cosmos_video_search_milvus --name "My Video Collection"
```

Without `--config-yaml`, the CLI uses the API's selected vector backend defaults:
LanceDB uses `IVF_FLAT`, while Milvus selects its automatic index. The pipeline
name can retain its legacy `_milvus` suffix when the deployment uses LanceDB.
Milvus GPU indexes and collection properties must be requested explicitly;
the CLI no longer sends them to every backend. Existing collections are unchanged.

**Migration note:** New Milvus collections created with the CLI defaults no
longer use `GPU_CAGRA`. This can change indexing and search performance for
existing CLI workflows. To retain the previous GPU index settings, use the
[complete Milvus GPU configuration](#preserve-the-previous-milvus-gpu-configuration)
below when creating a collection.

**Example output**:
```json
{
  "collection": {
    "pipeline": "cosmos_video_search_milvus",
    "name": "My Video Collection",
    "tags": {
      "storage-secrets": "local-env"
    },
    "init_params": null,
    "cameras": "camera_front_wide_120fov",
    "id": "a7a5f9d38_078e_49ec_872e_a97a3277db69",
    "created_at": "2025-10-17T21:26:53.748150"
  }
}
```

Take note of the collection ID (e.g. `a7a5f9d38_078e_49ec_872e_a97a3277db69`). You will need this for ingestion and search.

**Advanced: Override index type**:

Use a type supported by the deployment's backend. For example, `GPU_CAGRA`
requires Milvus with GPU support; LanceDB accepts `FLAT` or `IVF_FLAT`.
`--index-type` takes precedence over `CVDS_INDEX_TYPE`.

```bash
cds collections create \
  --pipeline cosmos_video_search_milvus \
  --name "High Performance Collection" \
  --index-type GPU_CAGRA
```

#### Preserve the previous Milvus GPU configuration

On a GPU-enabled Milvus deployment, the included
`src/visual_search/client/cosmos_video.yaml` preset retains the previous CLI
defaults: `GPU_CAGRA`, its graph/build parameters, device caching,
`adapt_for_cpu: "true"`, and `mmap.enabled: true`. Run from the repository root:

```bash
cds collections create \
  --pipeline cosmos_video_search_milvus \
  --name "Milvus GPU Collection" \
  --config-yaml src/visual_search/client/cosmos_video.yaml
```

Copy and customize the preset if your workflow uses different storage tags or
metadata fields. Setting only `--index-type GPU_CAGRA` selects the index type;
it does not restore the previous build parameters or collection properties.
This preset is Milvus-only and must not be used with LanceDB.

**Advanced: Use a custom configuration**:

```bash
# Create a config file with custom settings
cat > my-collection-config.yaml << EOF
tags:
  storage-template: "s3://my-bucket/videos/{{filename}}"
  storage-secrets: "my-s3-credentials"
index_config:
  index_type: GPU_CAGRA
  params:
    intermediate_graph_degree: 64
    graph_degree: 32
EOF

cds collections create \
  --pipeline cosmos_video_search_milvus \
  --name "Custom Collection" \
  --config-yaml my-collection-config.yaml
```

### List Collections

Use the `collections list` command to list all collections in your deployment:

```bash
cds collections list
```

**Example output**:
```json
{
  "collections": [
    {
      "pipeline": "cosmos_video_search_milvus",
      "name": "My Video Collection",
      "tags": {
        "storage-secrets": "local-env"
      },
      "init_params": null,
      "cameras": "camera_front_wide_120fov",
      "id": "a87235cc0_7a76_493a_8610_72080629baeb",
      "created_at": "2025-10-17T20:00:38.827842"
    }
  ]
}
```

### Get Collection Details

Use the `collections get` command to get detailed information about a specific collection:

```bash
cds collections get a87235cc0_7a76_493a_8610_72080629baeb
```

**Example output**:
```json
{
  "collection": {
    "pipeline": "cosmos_video_search_milvus",
    "name": "My Video Collection",
    "tags": {
      "storage-template": "s3://your-cds-bucket/msrvtt-videos/{{filename}}",
      "storage-secrets": "your-cds-bucket-secrets-videos"
    },
    "init_params": null,
    "cameras": "camera_front_wide_120fov",
    "id": "a87235cc0_7a76_493a_8610_72080629baeb",
    "created_at": "2025-10-17T20:00:38.827842"
  },
  "total_documents_count": 5
}
```

The `total_documents_count` value shows how many videos have been ingested.

### Delete a Collection

Use the `collections delete` command to delete a collection.

:::{warning}
This action is irreversible! All videos and embeddings will be permanently deleted.
:::

```bash
cds collections delete a7a5f9d38_078e_49ec_872e_a97a3277db69
```

The following is an example output:

```json
{
  "message": "Collection a7a5f9d38_078e_49ec_872e_a97a3277db69 deleted successfully.",
  "id": "a7a5f9d38_078e_49ec_872e_a97a3277db69",
  "deleted_at": "2025-10-17T21:27:46.499448"
}
```

## Ingesting Data

### Ingest Videos from S3

Use the `ingest files` command to ingest video files from an S3 bucket into a collection:

```bash
cds ingest files s3://my-bucket/videos/ \
  --collection-id a87235cc0_7a76_493a_8610_72080629baeb \
  --extensions .mp4 \
  --num-workers 3 \
  --limit 10
```

**Parameters**:
- `s3://my-bucket/videos/`: The S3 path containing videos
- `--collection-id`: The collection UUID (from `cds collections create`)
- `--extensions`: The file extensions to ingest (use `mp4` for videos)
- `--num-workers`: The number of parallel workers (default: 1)
- `--limit`: The maximum number of files to ingest (optional)

The following is example output:

```bash
INFO:root:Loading profile default
2025-10-17 13:00:45,409 INFO worker.py:1951 -- Started a local Ray instance.
[13:00:45] 🧠 Spawned 3 file batch processors.

╭─────────────────────────────────── File ingestion ───────────────────────────────────╮╭───────── Responses ──────────╮
│                                                                                      ││                              │
│   Processed files: 5/5 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:04 0:00:00 ││    Status code 200: 5/5 100% │
│                                                                                      ││                              │
╰──────────────────────────────────────────────────────────────────────────────────────╯╰──────────────────────────────╯

[13:00:52] 🚀 Finished processing job queue!
           Processed 5 files successfully
```

A `Status code 200` response indicates that ingestion was successful.

**Using S3 profiles** (required for AWS S3 access):

```bash
# Configure AWS profile with your S3 credentials
aws configure set aws_access_key_id YOUR_KEY --profile cds-s3-aws
aws configure set aws_secret_access_key YOUR_SECRET --profile cds-s3-aws
aws configure set region us-east-2 --profile cds-s3-aws

# Ingest videos from S3
cds ingest files s3://your-cds-bucket/msrvtt-videos/ \
  --collection-id d5aa2e3d_7421_4f42_911d_1a681c43d760 \
  --extensions .mp4 \
  --s3-profile cds-s3-aws \
  --limit 3 \
  --num-workers 2
```

**Verified output** (from actual test):

```bash
INFO:root:Loading profile default
2025-10-17 19:23:49,612 INFO worker.py:1951 -- Started a local Ray instance.
[19:23:50] 🧠 Spawned 2 file batch processors.

╭─────────────────────────────────── File ingestion ───────────────────────────────────╮╭───────── Responses ──────────╮
│                                                                                      ││                              │
│   Processed files: 3/3 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:02 0:00:00 ││    Status code 200: 3/3 100% │
│                                                                                      ││                              │
╰──────────────────────────────────────────────────────────────────────────────────────╯╰──────────────────────────────╯

[19:23:53] 🚀 Finished processing job queue!
           Processed 3 files successfully
200: 3
```

A `Status code 200` response indicates that ingestion was successful.

### Ingest Precomputed Embeddings

If you have precomputed embeddings in Parquet format, you can bulk insert them directly.

**Parquet Requirements**:
- Must have `id` field (string), as a document identifier.
- Must have `embeddings` field (list of 256 floats), for vector embeddings (or specify a custom column name with `--embeddings-col`).
- Can include additional metadata fields.

**Configure AWS profile**:
```bash
aws configure set aws_access_key_id YOUR_KEY --profile cds-s3-aws
aws configure set aws_secret_access_key YOUR_SECRET --profile cds-s3-aws
aws configure set region us-east-2 --profile cds-s3-aws
```

**Ingest parquet embeddings**:

> **⚠️ Important Requirements**:
> 1. The parquet file **must be in the same S3 bucket that Milvus is configured to use** (check your `milvus-values.yaml` for `externalS3.bucketName`)
> 2. The parquet file should **only contain columns defined in the collection schema** (typically `id` and `embeddings`)
> 3. For metadata fields, they must be formatted using Milvus's `$meta` column format (not supported via `--metadata-cols` parameter)

```bash
# Assumption is that your aws cli is configured and you have your milvus bucket configured
# First, ensure your parquet file is in the correct bucket
# Example: if Milvus is configured to use bucket 'my-milvus-bucket'
aws s3 cp s3://your-source-bucket/embeddings.parquet s3://my-milvus-bucket/embeddings.parquet

# Then ingest (without metadata columns)
cds ingest embeddings \
  --parquet-dataset s3://your-cds-bucket/milvus_embeddings.parquet \
  --collection-id a68495826_0c1d_4de4_8cdd_9e309d876ad7 \
  --id-cols id \
  --embeddings-col embeddings \
  --s3-profile cds-s3-aws
```

The `ingest embeddings` command has the following parameters:

- `--parquet-dataset`: The S3 path to parquet file(s) (must be in the Milvus configured bucket)
- `--id-cols`: The columns to generate document IDs from (required)
- `--embeddings-col`: The column containing embedding vectors (default: "embeddings")
- `--s3-profile`: The AWS profile with S3 credentials

The following is an example output:

```bash
INFO:root:Loading profile default
2025-10-19 00:56:17,410 INFO worker.py:1951 -- Started a local Ray instance.
[00:56:17] 🧠 Spawned 1 parquet batch processors.

╭─────────────────────────────────── File ingestion ───────────────────────────────────╮╭───────── Responses ──────────╮
│                                                                                      ││                              │
│   Processed files: 1/1 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:01 0:00:00 ││    Status code 202: 1/1 100% │
│                                                                                      ││                              │
╰──────────────────────────────────────────────────────────────────────────────────────╯╰──────────────────────────────╯

[00:56:20] 🚀 Finished processing job queue!
           1 files returned status code 202
202: 1
```

A `Status code 202` response indicates that the bulk insert job was queued successfully and will be processed asynchronously.

#### Verify Job Completion

Since a 202 response indicates the job was accepted (not completed), use the following commands to verify bulk insert job completion succeeded:

**Docker Compose:**
```bash
# Check job status for your collection (adjust endpoint as needed)
curl "http://localhost:8888/api/v1/jobs?collection_name=<your-collection-id>" | jq

# Verify documents were inserted
cds collections get --collection-id <your-collection-id>
```

**Kubernetes:**
```bash
# Get the API endpoint
VS_API=$(docker exec cds-deployment bash -c "kubectl get ingress simple-ingress -o jsonpath='{.status.loadBalancer.ingress[0].hostname}'")

# Check job status for your collection
curl -k "https://$VS_API/api/v1/jobs?collection_name=<your-collection-id>" | jq

# Verify documents were inserted
cds collections get --collection-id <your-collection-id>
```

Look for `"status": "completed"` and `"progress": 100` in the job status, and verify `total_documents_count` > 0 in the collection info. 

### Monitoring Ingestion Progress

The CLI provides real-time progress monitoring with the following:

- Progress bar for files processed
- Status codes breakdown (200 = success, 500 = error)
- Time elapsed and remaining
- Final summary

## Searching

### Text-to-Video Search

Use the `search` command to search for videos using natural language queries:

```bash
cds search \
  --collection-ids d5aa2e3d_7421_4f42_911d_1a681c43d760 \
  --text-query "a person walking on the street" \
  --top-k 3
```

:::{note}
This example shows `asset_url: null` because the collection was not configured with S3 storage secrets. To enable asset URLs, configure the collection with `storage-template` and `storage-secrets` (refer to the [Managing Secrets](#managing-secrets) section for more details).
:::

**Example output**:

```
{
  "retrievals": [
    {
      "id": "246d908df260e456a1fd9f84d1a453fd39fb8398b95527fc87ad4fce55960120",
      "metadata": {
        "filename": "video7116.mp4",
        "video_id": "video7116",
        "source_id": "57b29b3afa4f55a212603214512e76ce03ebf158d95c5238189641a62a23fbc3",
        "indexed_at": "2025-11-06T06:32:01.066801",
        "source_url": "https://s3.us-east-2.amazonaws.com/cds-test/msrvtt-videos/video7116.mp4"
      },
      "collection_id": "a0c33b709_4ecf_4adc_b55d_98d06d8fcc61",
      "asset_url": null,
      "score": 0.4250869154930115,
      "content": "",
      "mime_type": "video/mp4",
      "embedding": null
    },
    {
      "id": "93c350045ea09ad394a55e057a13909cf22b646e1736579f309f6f9099a0db96",
      "metadata": {
        "filename": "video7236.mp4",
        "video_id": "video7236",
        "source_id": "03abeacb0712f7bb694056f33c13d2ce702186eb9e5e6ea6388ec8fc8540b6ad",
        "indexed_at": "2025-11-06T06:32:29.379455",
        "source_url": "https://s3.us-east-2.amazonaws.com/cds-test/msrvtt-videos/video7236.mp4"
      },
      "collection_id": "a0c33b709_4ecf_4adc_b55d_98d06d8fcc61",
      "asset_url": null,
      "score": 0.2117658108472824,
      "content": "",
      "mime_type": "video/mp4",
      "embedding": null
    },
    {
      "id": "fd6a3c4c83095f611f2a4039ce90de093b2248d6313f074cbc1b2053471b9d6b",
      "metadata": {
        "filename": "video7028.mp4",
        "video_id": "video7028",
        "source_id": "632cc17ba6951d59780434b53c9fcee14e88a89b39d2ee19d86f7bd25e4c4f59",
        "indexed_at": "2025-11-06T06:31:55.866553",
        "source_url": "https://s3.us-east-2.amazonaws.com/cds-test/msrvtt-videos//video7028.mp4"
      },
      "collection_id": "a0c33b709_4ecf_4adc_b55d_98d06d8fcc61",
      "asset_url": null,
      "score": 0.20522025227546692,
      "content": "",
      "mime_type": "video/mp4",
      "embedding": null
    }
  ]
}
```

**Understanding the results**:
- `score`: Similarity score based on cosine similarity between query and video embeddings
  - Range: 0.0 to 1.0 (higher values indicate better matches)
  - Typical values: 0.2-0.6 for relevant matches, >0.4 for strong matches
  - Results are automatically sorted by score (most relevant first)
- `asset_url`: Presigned S3 URL to download/view the video (or `null`)
  - **Contains generated presigned URL when**: Collection has `storage-template` and `storage-secrets` configured (refer to the [Managing Secrets](#managing-secrets) section for more details).
  - **Returns `null` when**:
    - Collection missing `storage-template` or `storage-secrets` configuration
    - Search called with `--generate-asset-url false` (faster for large result sets)
- `metadata`: Associated metadata (filename, timestamps, etc.)

### Search Multiple Collections

Pass multiple collection IDs to the `search` command to search across multiple collections at once:

```bash
cds search \
  --collection-ids "d5aa2e3d_7421_4f42_911d_1a681c43d760,a87235cc0_7a76_493a_8610_72080629baeb" \
  --text-query "person walking" \
  --top-k 5
```

The results are merged from all specified collections and ranked by score. Each result includes the `collection_id` field indicating which collection it came from.

### Search Options

#### Disable Asset URL Generation

This method is faster for large result sets or when URLs not needed:

```bash
cds search \
  --collection-ids <collection-id> \
  --text-query "query text" \
  --generate-asset-url false
```

Setting `--generate-asset-url false` returns `asset_url: null` in results, reducing query latency by skipping presigned URL generation.

**Use different profile**:

```bash
# Configure production profile
cds config set --profile production
# Enter API endpoint: https://your-production-hostname/api
```

Then use it for commands:

```bash
cds search \
  --collection-ids d5aa2e3d_7421_4f42_911d_1a681c43d760 \
  --text-query "person walking" \
  --top-k 3 \
  --profile production
```

:::{note}
The output will show `INFO:root:Loading profile production` confirming the correct profile is being used.
:::

## Managing Secrets

:::{note}
The `secrets` API endpoint is not implemented in this version. For S3 credentials, use the appropriate method for your deployment.
:::

### Create Secret for S3 Access

For collections that need S3 access:

**Docker Compose:**

Set environment variables in your `docker-compose.yaml` or pass them at runtime:

```bash
# Option 1: Add to docker-compose.yaml environment section
# services:
#   visual-search:
#     environment:
#       - AWS_ACCESS_KEY_ID=AKIA...
#       - AWS_SECRET_ACCESS_KEY=secret...
#       - AWS_DEFAULT_REGION=us-east-2

# Option 2: Use environment variables or AWS profiles on host
# The container can access credentials via volume mounts
```

**Kubernetes:**

Create a Kubernetes secret:

```bash
# Create secret with AWS credentials
docker exec cds-deployment bash -c "kubectl create secret generic my-s3-creds \
  --from-literal=aws_access_key_id=AKIA... \
  --from-literal=aws_secret_access_key=secret... \
  --from-literal=aws_region=us-east-2"
```

### List Secrets

**Docker Compose:**

```bash
# Check environment variables in container
docker exec visual-search env | grep AWS
```

**Kubernetes:**

```bash
docker exec cds-deployment bash -c "kubectl get secrets"
```

### Use Secret in Collection

Use the `collections create` command to create a collection that references S3 videos:

**Kubernetes only** (Docker Compose uses environment variables directly):

```bash
cds collections create --pipeline cosmos_video_search_milvus \
  --name "My Collection" \
  --config-yaml <(echo "
tags:
  storage-template: 's3://my-bucket/videos/{{filename}}'
  storage-secrets: 'my-s3-creds'
")
```

## Advanced Usage

### Batch Ingestion

For ingesting large numbers of videos, increase workers for parallel processing:

```bash
cds ingest files s3://your-cds-bucket/msrvtt-videos/ \
  --collection-id a9fab0958_1079_412e_b7b8_d863fcecccae \
  --extensions .mp4 \
  --num-workers 10 \
  --batch-size 5 \
  --limit 30 \
  --s3-profile cds-s3-aws
```

**Verified output** (30 videos in 4 seconds on NVIDIA H100):

```bash
INFO:root:Loading profile default
[19:53:23] 🧠 Spawned 10 file batch processors.

╭──────────────────────────────────── File ingestion ────────────────────────────────────╮╭────────── Responses ───────────╮
│                                                                                        ││                                │
│   Processed files: 30/30 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 100% 0:00:04 0:00:00 ││    Status code 200: 30/30 100% │
│                                                                                        ││                                │
╰────────────────────────────────────────────────────────────────────────────────────────╯╰────────────────────────────────╯

[19:53:29] 🚀 Finished processing job queue!
           Processed 30 files successfully
200: 30
```

**Performance tips**:
- More workers will increase ingestion speed (10 workers processed 30 videos in 4 seconds on H100).
- The optimal number of workers is 3-10, depending on your deployment size.
- Use the `--limit` parameter for testing before full ingestion.
- Batch size affects API request grouping (default: 1).

> **Note**: For detailed performance benchmarks, optimization strategies, and hardware specifications, see [Performance Benchmarks](performance.md).

### Output Logging

Use the `--output-log` parameter to log ingestion results to a CSV file for analysis:

```bash
cds ingest files s3://your-cds-bucket/msrvtt-videos/ \
  --collection-id a9fab0958_1079_412e_b7b8_d863fcecccae \
  --extensions .mp4 \
  --limit 10 \
  --num-workers 3 \
  --s3-profile cds-s3-aws \
  --output-log ~/ingestion-results.csv
```

The console output will report where the log file is being written:

```bash
📖 Logging responses in /home/user/ingestion-results.csv
```

The following is an example of the CSV file contents:

```bash
file,status
s3://your-cds-bucket/msrvtt-videos/video7020.mp4,200
s3://your-cds-bucket/msrvtt-videos/video7024.mp4,200
s3://your-cds-bucket/msrvtt-videos/video7021.mp4,200
...
```

Each row contains the file path and HTTP status code (a 200 value indicates success).

## CLI Command Reference

### Quick Command Summary

```bash
# Configuration
cds config set [--profile PROFILE]

# Pipelines
cds pipelines list [--verbose] [--profile PROFILE]

# Collections
cds collections create --pipeline PIPELINE --name NAME [options]
cds collections list [--profile PROFILE]
cds collections get COLLECTION_ID [--profile PROFILE]
cds collections delete COLLECTION_ID [--profile PROFILE]

# Ingestion
cds ingest files S3_PATH --collection-id ID --extensions .mp4 [options]
cds ingest embeddings --parquet-dataset S3_PATH --collection-id ID --id-cols COLS [options]

# Search
cds search --collection-ids ID --text-query "TEXT" --top-k K [options]

# Secrets
# Docker Compose:
docker exec visual-search env | grep AWS
# Kubernetes:
docker exec cds-deployment bash -c "kubectl create secret generic NAME --from-literal=key=value"
docker exec cds-deployment bash -c "kubectl get secrets"
docker exec cds-deployment bash -c "kubectl delete secret NAME"
```

## Troubleshooting

### Common CLI Issues

**Issue**: `Profile 'xyz' is not available`

**Solution**: Configure the profile first:
```bash
cds config set --profile xyz
```

**Issue**: `Collection not found`

**Solution**: List the collections to verify the ID:
```bash
cds collections list
```

**Issue**: `S3 access denied`

**Solution**: Check your S3 credentials or profile configuration:
```bash
aws s3 ls s3://your-bucket/  # Test AWS credentials work
```

**Issue**: `Status code 500` during ingestion

**Solution**: Check:
- Video format is supported by [PyNvVideoCodec](https://developer.nvidia.com/pynvvideocodec)
- Videos are accessible from S3
- CDS service logs:
  - Docker Compose: `docker logs visual-search`
  - Kubernetes: `docker exec cds-deployment bash -c "kubectl logs deployment/visual-search --tail=100"`

### Getting Help

Run `cds --help` for command overview or `cds <command> --help` for detailed command information:

```bash
cds --help
cds collections create --help
cds ingest files --help
```

## Related Documentation

- [User Guide Overview](user-guide.md): The main user guide
- [API Reference](api-reference.rst): The REST API documentation
- [Docker Compose Troubleshooting](troubleshooting-docker-compose.md): Troubleshooting guide for Docker Compose
- [Kubernetes Troubleshooting](troubleshooting-kubernetes.md): Troubleshooting guide for Kubernetes
