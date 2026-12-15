# AWS EKS Deployment Guide

All repository paths in this guide start at the root of the CDS checkout. The [image and Helm guide](build-images.md#chart-paths-and-image-values) maps each customer-built image to its chart directory and values keys.

This page describes the default Milvus deployment. For the single-host LanceDB
option and its scaling and recovery limits, follow the
[vector database deployment guide](vector-database-deployment.md).


This guide provides complete step-by-step instructions for deploying CDS (Cosmos Dataset Search) on Amazon Elastic Kubernetes Service (EKS).

For CE1, follow the [OSS container setup](ce1-oss-deployment.md) to provision
and populate a model PVC and configure a verified image before bringup. The
pinned snapshot is verified before loading. Its custom code may still fetch
BERT configuration metadata on first startup with an empty cache; validate a
prepopulated writable cache for deployments without outbound access.

## Overview

This deployment uses a pre-configured Docker container that includes all necessary tools (AWS CLI, eksctl, kubectl, helm) to deploy CDS on AWS EKS. The following services will be deployed:

- EKS cluster with GPU and CPU node groups
- S3 bucket for storage
- Milvus vector database
- CE1 OSS PyTorch container for video embeddings
- C-Radio v4 for image and text embeddings
- PostgreSQL with pg_textsearch for metadata and captions
- Qwen3.5-35B-A3B via vLLM for refinement planning and rubric judging
- CR3 Nano via vLLM for video evidence, captions, query rewriting, and camera advice
- CPU-only asynchronous refinement worker
- CDS service

**Total deployment time**: Allow approximately 45-60 minutes for a cold deployment because the model caches must be populated.

See the [refinement guide](refinement-guide.md)
for the pinned model defaults, switching CR3 Nano to Super, and model
health-check configuration. Model services are named `cosmos-reason` and
`qwen-refinement`; existing deployments must follow the
[service-name migration](refinement-guide.md).

## Prerequisites

### AWS Account Requirements

- **IAM Permissions**: For creating EKS, EC2, S3, IAM, VPC, CloudFormation
- **Service Quotas**: Sufficient quotas for G6, G6e, and G7e accelerated instances

### Required credentials

Use AWS credentials with the IAM permissions listed above. Temporary credentials also require `AWS_SESSION_TOKEN`. You need push access to your chosen container registry from the build host and pull access from EKS. For a private registry, prepare a pull-only Docker config for the `cds-registry` Secret. Optional providers may require their own download credentials.

### Local Machine Requirements

- Docker Desktop or Docker Engine installed and running
- 10GB+ free disk space
- Stable internet connection

## Deployment Steps

### Step 1: Build and publish the service images

Start in the root of your CDS checkout on a Linux x86-64 build host. Follow [Build the CDS images](build-images.md) to fetch the Git LFS files, run `make build-docker`, and tag and push CDS, CE1 OSS, C-Radio v4 and PostgreSQL to a registry that EKS can reach. Verify each pushed reference before continuing. Then build the local deployment shell on the machine where you will run the commands below.

```bash
make build-host-setup
```

### Step 2: Configure Environment Variables

Keep the deployment environment file outside the checkout. From the repository root, create a private copy once and replace its placeholders. Use one literal `NAME=value` per line so both Bash and Docker can read it. Put comments on their own lines.

```bash
export CDS_ENV_FILE="$HOME/.config/cds/my-env.sh"
mkdir -p "$(dirname "$CDS_ENV_FILE")"
(umask 077 && cp -n infra/blueprint/host-setup-docker/env_vars_template.sh "$CDS_ENV_FILE")
nano "$CDS_ENV_FILE"
```

Use the repository and tag you actually pushed. For example, images published under `registry.example.com/team/cds` at tag `2.0.0` would use these literal entries. Replace every credential and deployment placeholder before sourcing the file.

```bash
# Images pushed in Step 1
VISUAL_SEARCH_IMAGE_REPOSITORY=registry.example.com/team/cds/cosmos-dataset-search
VISUAL_SEARCH_IMAGE_TAG=2.0.0
COSMOS_EMBED_OSS_IMAGE_REPOSITORY=registry.example.com/team/cds/cosmos-embed1-oss
COSMOS_EMBED_OSS_IMAGE_TAG=2.0.0
METADATA_POSTGRES_IMAGE=registry.example.com/team/cds/cds-postgres:2.0.0
CRADIO_V4_NIM_IMAGE=registry.example.com/team/cds/cvds-cradio-v4:2.0.0

# Deployment configuration
CLUSTER_NAME=<your-cluster-name>
AWS_REGION=us-east-2
S3_BUCKET_NAME=<unique-bucket-name>

# Metadata database password. Generate a strong value and retain it for
# subsequent helm upgrades; k8s_up.sh requires this value.
METADATA_POSTGRES_PASSWORD=<generate-with-openssl-rand-hex-32>

# Prepared CE1 model PVC and an image available to the cluster
COSMOS_EMBED_OSS_MODEL_PVC=ce1-oss-model

# Optional asynchronous refinement. Set false to omit the Qwen refinement
# node group, Qwen model server, and refinement worker.
REFINEMENT_ENABLED=true

# AWS Credentials
AWS_ACCESS_KEY_ID=<your-access-key>
AWS_SECRET_ACCESS_KEY=<your-secret-key>
AWS_SESSION_TOKEN=

# Custom S3 Credentials (For Data Ingestion)
# Fill in these optional entries for the custom-video ingestion recipe.
CUSTOM_AWS_ACCESS_KEY_ID=
CUSTOM_AWS_SECRET_ACCESS_KEY=
CUSTOM_AWS_REGION=
CUSTOM_S3_BUCKET_NAME=
CUSTOM_S3_FOLDER=
```

To verify the configuration, use the following command:

```bash
set -a && source "$CDS_ENV_FILE" && set +a
echo "Cluster: $CLUSTER_NAME"
echo "Region: $AWS_REGION"
```

Generate the metadata-database password before sourcing the file, for example:

```bash
openssl rand -hex 32
```

:::{important}
Environment variables are the backbone of the deployment. Set them carefully to ensure a successful deployment.
:::

#### Select Qwen3 caption embeddings

The default caption provider is Nemotron. For Qwen3, set `CAPTION_EMBED_PROVIDER=qwen3` in your private deployment environment file before starting the deployment shell. Bring-up installs the [Qwen caption chart](../../infra/blueprint/bringup/caption-embedding-nim) on the caption GPU node. Its default image and model revision are pinned. Allow access to Docker Hub and Hugging Face for the first start. If mirroring vLLM, set `CAPTION_EMBED_IMAGE` to the mirrored reference. For a private Qwen image mirror, set `CAPTION_EMBED_IMAGE_PULL_SECRET` to a pull secret in the deployment namespace. Check the Deployment with `kubectl -n default rollout status deployment/caption-embedding-nim`. See the [caption provider guide](docker-compose-deployment.md#caption-embedding-provider-and-existing-collections) before reusing an index.

#### Deploying without refinement

Refinement is optional. To deploy the supported lower-cost configuration in
`us-west-2`, use a new, unique cluster and bucket name and set the following
values in `my-env.sh` before starting the deployment container:

```bash
CLUSTER_NAME=cvds-ea-<unique-suffix>
AWS_REGION=us-west-2
S3_BUCKET_NAME=<globally-unique-bucket-name>
REFINEMENT_ENABLED=false
```

`REFINEMENT_ENABLED=false` omits the Qwen refinement GPU pool, the Qwen model server,
and the asynchronous refinement worker. Cosmos Reason remains deployed because
caption generation, query rewriting, and camera-advisor features share it.

The refinement API remains discoverable so clients can determine capability,
but it fails closed: `GET /api/v1/refinements/health` returns `status:
"disabled"`, and a `POST /api/v1/collections/<collection>/refinements` returns
HTTP 503 with the structured error code `REFINEMENT_DISABLED`. Clients should
hide or disable refinement controls after the health check and present that
message rather than polling for a job that cannot run.

#### Sourcing the Shell Script

To properly source the `my-env.sh` file and ensure all environment variables are exported, *always* use the following syntax:

```bash
set -a && source "$CDS_ENV_FILE" && set +a
```

This practice ensures that every variable in `my-env.sh` is exported into your shell environment and available to all subsequent commands. Omitting `set -a` or `set +a` may lead to subtle bugs where some variables are not exported.

### Step 3: Start Deployment Container

Run the `cds-deployment` container in detached mode. For the rest of the guide, we will use this deployment container whenever we reference `cds-deployment`.

```bash
docker run -it -d \
  --env-file "$CDS_ENV_FILE" \
  -v "$HOME/.kube:/root/.kube" \
  --name cds-deployment \
  host-setup:2.0.0 \
  /bin/bash

docker exec cds-deployment mkdir -p infra src
docker cp ./infra/blueprint cds-deployment:/workspace/infra/
docker cp ./src/cosmos_embed_oss cds-deployment:/workspace/src/
```

The shell starts in its own `/workspace` directory. These copies preserve the repository layout the scripts use to locate charts and verify CE1 model files. Recopy the directories when switching releases.

#### Verifying AWS Credentials

To verify the AWS credentials work, use the following command:

```bash
docker exec cds-deployment bash -c "aws sts get-caller-identity"
```

You should see your AWS account ID and user ARN.

#### Validating the Configuration

To validate the configuration, use the following command:

```bash
docker exec cds-deployment ./infra/blueprint/bringup/configuration.sh
```

All credentials should be validated with checkmarks (✓).

### Step 4: Create EKS Cluster

Create the cluster with all node groups:

```bash
docker exec cds-deployment ./infra/blueprint/bringup/cluster_up.sh -y
```

This process will take approximately 15-20 minutes to complete. The following steps will be performed:
- Create VPC and networking resources
- Provision the existing workload-specific node groups via CloudFormation, plus the optional refinement pool when enabled:
  - 1x `g6.2xlarge` in `cosmos-embed-gpu`
  - 1x `g6.xlarge` in `cradio-gpu`
  - 1x `g6e.xlarge` in `caption-embedding-gpu`
  - 2x `g6.xlarge` in `cvs-gpu` for Milvus
  - When refinement uses Qwen, 1x `g7e.4xlarge` with one RTX PRO 6000 in `qwen-refinement-pool`
  - 1x `g6e.4xlarge` with one L40S in `cosmos-reason-pool` for shared CR3 Nano, with an 8K context; retained when refinement is disabled unless `COSMOS_REASON_ENABLED=false`
  - 5x m6i.2xlarge (general compute)
  - 1x c6i.2xlarge (optimized compute)
- Configure high-performance GP3 storage class
- Install EBS CSI driver
- Install NVIDIA device plugin

For local bring-up, if RTX PRO 6000 capacity is unavailable, select
`REFINEMENT_LLM_VARIANT=cr3-nano` before provisioning to omit the Qwen pool and
use Nano for all refinement roles. See the
[Nano fallback instructions](refinement-guide.md)
for the corresponding Kubernetes setting and retry behavior.

#### Verifying the Nodes are Ready

To verify the nodes are ready, use the following command:

```bash
docker exec cds-deployment bash -c "kubectl get nodes"
```

All provisioned nodes should show "Ready" status. Dedicated GPU node groups
are selected by workload-specific labels; tainted groups require matching
tolerations.

#### Troubleshooting

Here are solutions to common issues you may encounter when creating the EKS cluster:

- "Cluster already exists" messages: The script will skip the creation steps and use the existing cluster.
- CloudFormation errors: Check the AWS console for details.
- Quota errors: Request service quota increases from AWS.

### Step 5: Set up S3 Bucket and Permissions

Create the S3 bucket and configure the IAM policy:

```bash
docker exec cds-deployment ./infra/blueprint/bringup/s3_up.sh -y
```

This process will take approximately 2-3 minutes to complete. The following steps will be performed:
- Create the S3 bucket in your region.
- Set up the OIDC provider for EKS.
- Create the IAM policy for S3 access.
- Create the Kubernetes service account with IAM role.

To verify the S3 bucket and permissions are set up correctly, use the following command:

```bash
docker exec cds-deployment bash -c "kubectl describe serviceaccount s3-access-sa"
```

The output should show the IAM role ARN annotation.

### Step 6: Deploy Kubernetes Services

The standard Blueprint uses the `default` namespace. Check the target cluster, create its private-registry pull secret, and seed the model PVC before running the Helm bring-up. On the host, set `PULL_CONFIG` to your pull-only Docker config file. Skip the secret creation command if cluster nodes already have pull access.

```bash
docker exec cds-deployment kubectl config current-context
docker exec -i cds-deployment kubectl -n default create secret generic cds-registry \
  --type=kubernetes.io/dockerconfigjson --from-file=.dockerconfigjson=/dev/stdin \
  --dry-run=client -o yaml < "${PULL_CONFIG:?Set PULL_CONFIG to your pull-only Docker config}" | \
  docker exec -i cds-deployment kubectl apply -f -
```

Seed the CE1 PVC if it does not already contain the release snapshot. The seeder verifies the revision and file checksums against the manifest in the checkout.

```bash
CE1_REVISION=$(python3 -c 'import json; print(json.load(open("src/cosmos_embed_oss/model_manifest.json"))["revision"])')
docker exec -e COSMOS_EMBED_OSS_MODEL_HF_REVISION="$CE1_REVISION" cds-deployment \
  ./infra/blueprint/bringup/seed_ce1_oss_model.sh
```

Install the stack using the images configured in Step 2. The script invokes Helm for the local charts. When updating a running deployment, re-create the deployment shell with the updated environment file first so it sees the new image references.

```bash
docker exec cds-deployment ./infra/blueprint/bringup/k8s_up.sh -y
```

This process will take approximately 30-40 minutes to complete. The following services will be deployed:
- Application secrets and service configuration
- CE1 OSS PyTorch and C-Radio v4 embedding services
- PostgreSQL metadata database
- Qwen3.5-35B-A3B model server (when refinement is enabled)
- Shared CR3 Nano model server
- Milvus vector database (15 pods)
- CDS API service and refinement worker
- Nginx ingress controller with TLS

To monitor the progress, use the following command in another terminal:

```bash
# Watch pods come up
docker exec cds-deployment bash -c "kubectl get pods -w"

# Check specific service
docker exec cds-deployment bash -c "kubectl get pods -l app.kubernetes.io/name=cosmos-embed"

# Check refinement services
docker exec cds-deployment bash -c "kubectl get deployments qwen-refinement cosmos-reason refinement-worker"
```

**Key stages**:
1. Milvus components start (~5 min)
2. CDS API starts (~2-3 min)
3. Model services load their prepared snapshots and caches
4. The refinement worker starts after both private model endpoints are reachable
5. Ingress controller creates AWS load balancer (~2-3 min)

#### Verifying All Pods are Ready

To verify all pods are ready, use the following command:

```bash
docker exec cds-deployment bash -c "kubectl get pods"
```

Check the four core Deployments and their configured images against the references you pushed. Completed initialization jobs can appear alongside the running services.

```bash
(
set -e
for name in visual-search cosmos-embed cradio-v4-nim metadata-db; do
    docker exec cds-deployment kubectl -n default rollout status "deployment/$name" --timeout=45m
    docker exec cds-deployment kubectl -n default get deployment "$name" \
        -o 'jsonpath={.metadata.name}{" "}{.spec.template.spec.containers[*].image}{"\n"}'
done
)
```

#### Refinement access to external media

Refinement reads the videos returned by search through a separate worker. The
worker uses a fail-closed S3 prefix allowlist, so a collection can be ingested
from an approved external location while refinement still requires that location
to be explicitly permitted.

Before running `k8s_up.sh`, set `REFINEMENT_MEDIA_S3_ALLOWLIST` to a
comma-separated list of the exact S3 prefixes that refinement may read. Keep
each entry as narrow as practical and include a trailing slash:

```bash
export REFINEMENT_MEDIA_S3_ALLOWLIST='s3://<deployment-storage-prefix>/,s3://<approved-external-bucket>/<approved-prefix>/'
export REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST='s3-access-sa,<customer-s3-secret-name>'
```

When this variable is not set, the deployment permits only its bootstrap
storage prefix and the `s3-access-sa` Secret. Every collection's
`storage-secrets` tag must also appear in
`REFINEMENT_MEDIA_CREDENTIALS_ALLOWLIST`; this both adds the worker RBAC
permission to read that Kubernetes Secret and permits it at runtime. The
credentials in that Secret must have read permission for the approved prefix.
Do not grant a wildcard bucket policy or broad Kubernetes Secret access merely
to support refinement.

After deploying, submit one small refinement request and confirm that the
result contains scored candidates and a refined order. A result containing
`REFINEMENT_MEDIA_LOCATION_NOT_ALLOWED`, failed candidates, or an unchanged
coarse order indicates that the S3 prefix or credential-source policy still
needs adjustment.

#### Troubleshooting

Here are solutions to common issues you may encounter when deploying CDS services:

- **CE1 pod is pending or not ready**: Check its events, the model PVC, image access, GPU node and model cache as described in the [CE1 setup](ce1-oss-deployment.md) and [Kubernetes troubleshooting guide](troubleshooting-kubernetes.md).
- **Milvus-querynode pod pending**: Check if scheduled on r7i.4xlarge node.
- **Image pull errors**: Verify the pushed image reference and the `cds-registry` pull secret in the workload namespace.

### Step 7: Get Deployment URLs

Get your ingress URL as follows:

```bash
docker exec cds-deployment bash -c "kubectl get ingress simple-ingress -o jsonpath='{.status.loadBalancer.ingress[0].hostname}'"
```

The CDS API is available at `https://<hostname>/api`.

To test the API, use the following commands:
```bash
# Get hostname
HOSTNAME=$(docker exec cds-deployment bash -c "kubectl get ingress simple-ingress -o jsonpath='{.status.loadBalancer.ingress[0].hostname}'")

# Test health endpoint
curl -k https://$HOSTNAME/api/v1/health

# Test pipelines endpoint
curl -k https://$HOSTNAME/api/v1/pipelines
```

### Step 8: Install and Configure CDS CLI on Your Local Machine

Use the following commands to install and configure the CDS CLI on your local machine:

```bash
# From the root of your local checkout
bash infra/blueprint/bringup/client_up.sh -y
```

This process will take approximately 2-3 minutes to complete. The following steps will be performed:
- Install CDS CLI from packaged source.
- Create Python virtual environment with dependencies.
- Automatically configure CLI with your deployment's API endpoint.
- Validate deployment by listing pipelines.

The following is the  expected output:
```
Installing CDS CLI from source...
CDS CLI installed successfully!
CDS CLI version 0.6.0
Configuring CDS CLI...
Pipelines:
{
  "pipelines": [
    {
      "id": "cosmos_video_search_milvus",
      "enabled": true,
      "missing": []
    }
  ]
}
CDS blueprint running at <cluster-name>. Installation complete.
```

#### Verifying the CLI works

To verify the CLI works, use the following commands:

```bash
# Activate the virtual environment
source .venv/bin/activate

# List pipelines
cds pipelines list

# List collections (will be empty initially)
cds collections list
```

If you see duplicate section error, edit the config file as follows:

```bash
# Edit the config file if you have duplicates in [default] profile
nano ~/.config/cds/config # or on your preferred editor

# Should have only one [default] section with your API endpoint
```

## Data Ingestion

After deployment, you can ingest videos into CDS. This section describes how to ingest the MSR-VTT sample dataset.

### Setup: Source Environment Variables

Before starting data ingestion, source your environment variables once:

```bash
# Source environment variables (sets all AWS credentials and S3 bucket info)
set -a && source "$CDS_ENV_FILE" && set +a

# Activate virtual environment
source .venv/bin/activate
```

This makes all variables available for the remaining steps (AWS credentials, S3 bucket, `CUSTOM_*` variables).

### Step 1: Prepare the Dataset

Download and prepare the MSR-VTT dataset using the provided configuration. The sample config in scripts has `max_records` set to 100, so 100 videos will be downloaded. 

```bash
# Download and prepare videos
make prepare-dataset CONFIG=scripts/msrvtt_test_100.yaml
```

The `scripts/msrvtt_test_100.yaml` configuration contains the following:
```yaml
source: hf
hf_repo: friedrichor/MSR-VTT
hf_config: test_1k
split: test
video_zip_filename: MSRVTT_Videos.zip
max_records: 100
id_field: video_id
video_field: video
text_field: caption
output_jsonl: ~/datasets/msrvtt_test_100.jsonl
copy_videos_to: ~/datasets/msrvtt/videos
```

**Duration**: 5-10 minutes (downloads ~22MB of videos)

The following steps will be performed:
- Download `MSRVTT_Videos.zip` from HuggingFace
- Extract videos to `/tmp/msr_vtt_videos`
- Copy 100 videos to `~/datasets/msrvtt/videos/`

:::{note}
The `prepare-dataset` script only supports HuggingFace datasets that provide videos as a downloadable ZIP file. For datasets without ZIPs, you'll need to download videos separately or provide them locally.
:::

### Step 2: Upload Videos to S3

This step configures an AWS profile using `CUSTOM_*` credentials and uploads videos to the S3 bucket.

:::{important}
You MUST configure `CUSTOM_*` variables in `my-env.sh`:
:::

**Scenario 1**: Same bucket as deployment (most common):
```bash
# In my-env.sh, set CUSTOM_* to reference main credentials:
CUSTOM_AWS_ACCESS_KEY_ID=... # Same as AWS_ACCESS_KEY_ID
CUSTOM_AWS_SECRET_ACCESS_KEY=... # Same as AWS_SECRET_ACCESS_KEY
CUSTOM_AWS_REGION=... # Same as AWS_REGION
CUSTOM_S3_BUCKET_NAME=...  # Same bucket configured
CUSTOM_S3_FOLDER=msrvtt-videos  # Folder where you uploaded videos
```

**Scenario 2**: Different dataset bucket with different credentials:
```bash
# In my-env.sh, set CUSTOM_* to different values:
CUSTOM_AWS_ACCESS_KEY_ID=AKIA...  # Different AWS key
CUSTOM_AWS_SECRET_ACCESS_KEY=...  # Different secret
CUSTOM_AWS_REGION=us-west-2  # Different region
CUSTOM_S3_BUCKET_NAME=my-other-bucket  # Different bucket
CUSTOM_S3_FOLDER=videos  # Folder in that bucket
```

#### Re-source the Environment

After configuring `CUSTOM_*` variables, re-source the environment as follows:

```bash
set -a && source "$CDS_ENV_FILE" && set +a
source .venv/bin/activate
```

#### Install and Configure the AWS CLI

Make sure you have the AWS CLI installed on your machine. If not, install it by following [AWS CLI installation guide](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html).

To verify your installation, use the following command:

```bash
aws --version
```

The following steps *require* that your `aws` CLI is available and on your PATH.

#### Configure AWS CLI Credentials

The profile you create below using `aws configure set ... --profile ...` works locally and does not touch your default AWS credentials. If you have not previously used the AWS CLI, you may need to run the following to set up your default credentials:

```bash
aws configure
```

:::{note}
All `aws` commands that follow use the profile derived from your `CUSTOM_*` variables.
:::

#### Configure AWS Profile for S3 Access

Use the following commands to configure the AWS profile for S3 access:

```bash
# Create AWS profile for the S3 bucket
export PROFILE_NAME="${CUSTOM_S3_BUCKET_NAME}-profile"

aws configure set aws_access_key_id "${CUSTOM_AWS_ACCESS_KEY_ID}" --profile "${PROFILE_NAME}"
aws configure set aws_secret_access_key "${CUSTOM_AWS_SECRET_ACCESS_KEY}" --profile "${PROFILE_NAME}"
aws configure set region "${CUSTOM_AWS_REGION}" --profile "${PROFILE_NAME}"
```

#### Verify the S3 Bucket

To verify the S3 bucket exists, use the following command:

```bash
# Check if bucket exists
aws s3 ls s3://$CUSTOM_S3_BUCKET_NAME/$CUSTOM_S3_FOLDER --profile $PROFILE_NAME
```

If bucket doesn't exist, create it and set the environment variables for bucket.

#### Upload Videos

To upload videos to S3, use the following command:

```bash
# Upload videos to the bucket - Adjust where the videos are saved
aws s3 cp ~/datasets/msrvtt/videos/ s3://$CUSTOM_S3_BUCKET_NAME/$CUSTOM_S3_FOLDER/ --recursive --profile $PROFILE_NAME

# Verify upload
echo "Videos uploaded. Checking count:"
aws s3 ls s3://$CUSTOM_S3_BUCKET_NAME/$CUSTOM_S3_FOLDER/ --profile $PROFILE_NAME | wc -l
```

**Duration**: 1-2 minutes

### Step 3: Ingest Videos into CDS

The `ingest_custom_videos.sh` script requires `CUSTOM_*` variables to be set. These variables specify which S3 bucket has the videos to ingest.

To run ingestion, use the following commands:

```bash
cd infra/blueprint
bash ingest_custom_videos.sh
```

The following steps will be performed using `CUSTOM_*` variables:
- Create AWS profile using `CUSTOM_AWS_ACCESS_KEY_ID` and `CUSTOM_AWS_SECRET_ACCESS_KEY`
- Verify and create a Kubernetes secret with these credentials.
- Use `CUSTOM_S3_BUCKET_NAME` and `CUSTOM_S3_FOLDER` to locate videos
- Ingest from `s3://CUSTOM_S3_BUCKET_NAME/CUSTOM_S3_FOLDER/`

**Duration**: 2-5 minutes for 5 videos (default limit)

The following is the expected output:
```bash
Status code 200: 5/5 100%
Processed 5 files successfully
```

### Step 4: Verify Ingestion

To verify ingestion, use the following commands:

```bash
# List collections
cds collections list
```

### Step 5: Ingest your Videos

Follow these steps to ingest your own videos:

1. Upload your videos to S3:

   ```bash
   aws s3 cp /path/to/your/videos/ s3://$CUSTOM_S3_BUCKET_NAME/$CUSTOM_S3_FOLDER/ --recursive
   ```

2. Update the folder name in `my-env.sh`:

   ```bash
      # Edit my-env.sh and change:
      CUSTOM_AWS_ACCESS_KEY_ID=<>
      CUSTOM_AWS_SECRET_ACCESS_KEY=<>
      CUSTOM_AWS_REGION=<>
      CUSTOM_S3_BUCKET_NAME=<>
      CUSTOM_S3_FOLDER=my-videos

      # Then re-source:
      set -a && source "$CDS_ENV_FILE" && set +a
   ```

3. Run ingestion using the `ingest_custom_videos.sh` script:

   ```bash
      cd infra/blueprint
      bash ingest_custom_videos.sh
   ```

:::{note}
The `ingest_custom_videos.sh` script creates a collection with proper S3 storage configuration, creates Kubernetes secrets for S3 access, and then ingests the videos. This is the recommended workflow for AWS EKS deployments.
:::

## Advanced Options and Configurations

### Managing Secrets

CDS uses Kubernetes secrets to store sensitive credentials (like S3 access keys) that collections need to access videos in different buckets.

#### Create a Secret for S3 Access

```bash
docker exec cds-deployment kubectl create secret generic my-s3-creds \
  --from-literal=aws_access_key_id=... \
  --from-literal=aws_secret_access_key=secret... \
  --from-literal=aws_region=us-east-2
```

#### List Secrets

```bash
docker exec cds-deployment kubectl get secrets
```

#### Use the Secret in a Collection

When creating a collection that references videos in S3, specify the secret in the collection configuration:

```bash
cds collections create --pipeline cosmos_video_search_milvus \
  --name "My Collection" \
  --config-yaml <(echo "
tags:
  storage-template: 's3://my-bucket/videos/{{filename}}'
  storage-secrets: 'my-s3-creds'
")
```

For more details on using secrets with collections, refer to the [CLI User Guide](cli-user-guide.md#managing-secrets).

## Monitoring and Debugging

### Check Pod Status

```bash
docker exec cds-deployment bash -c "kubectl get pods"
```

### View Logs

```bash
# CDS logs
docker exec cds-deployment bash -c "kubectl logs deployment/visual-search --tail=100"

# CE1 OSS service logs
docker exec cds-deployment bash -c "kubectl logs deployment/cosmos-embed --tail=100"

# Milvus query node logs
docker exec cds-deployment bash -c "kubectl logs deployment/milvus-querynode --tail=100"
```

### Check Resources

```bash
# Node status
docker exec cds-deployment bash -c "kubectl get nodes"

# Services and ingress
docker exec cds-deployment bash -c "kubectl get svc,ingress"

# Persistent volumes
docker exec cds-deployment bash -c "kubectl get pv,pvc"
```

## Troubleshooting

### Pods Not Starting

To check pod details, use the following command:

```bash
docker exec cds-deployment bash -c "kubectl describe pod <pod-name>"
```

The following are common causes of pods not starting:

- Insufficient resources: Check node capacity.
- Image pull errors: Compare the Pod image with the pushed registry reference and check the namespace pull credentials.
- Volume mounting issues: Check PVC status.

### CE1 OSS Service Issues

Check the pod and its assigned GPU node:

```bash
docker exec cds-deployment bash -c "kubectl describe pod -l app.kubernetes.io/name=cosmos-embed"
docker exec cds-deployment bash -c "kubectl get nodes -l role=cosmos-embed-gpu"
docker exec cds-deployment bash -c "kubectl logs -l app.kubernetes.io/name=cosmos-embed --tail=100"
```

Check image access, model PVC binding, the verified snapshot and writable cache.
The default chart does not download model weights at runtime. See the
[CE1 setup](ce1-oss-deployment.md) and
[Kubernetes troubleshooting guide](troubleshooting-kubernetes.md).

### Ingress Not Accessible

**Check ingress status**:
```bash
docker exec cds-deployment bash -c "kubectl get ingress simple-ingress"
```

**Check load balancer**:
```bash
docker exec cds-deployment bash -c "kubectl get svc -n ingress-nginx"
```

:::{note}
AWS ALB takes 2-3 minutes to become accessible after creation.
:::

### Service Health Checks

```bash
# Get ingress hostname
docker exec cds-deployment bash -c "kubectl get ingress simple-ingress -o jsonpath='{.status.loadBalancer.ingress[0].hostname}'"

# Test API (replace <hostname> with actual hostname)
curl -k https://<hostname>/api/v1/health
```

## Cleanup

### Complete Removal

When you're done, use the following command to delete all resources:

```bash
docker exec cds-deployment ./infra/blueprint/teardown/shutdown_sequence.sh -y
```

**Duration**: 10-15 minutes

The following resources will be deleted:
- All Kubernetes resources
- EKS cluster and node groups
- S3 bucket (optional - you'll be prompted)
- IAM roles and policies
- CloudFormation stacks

### Verify Cleanup

To verify the cleanup, use the following command:

```bash
# Check cluster is gone
docker exec cds-deployment bash -c "eksctl get cluster --name \$CLUSTER_NAME"
# Should return: No clusters found
```

## Quick Reference

### Essential Commands

```bash
# Check all pods
docker exec cds-deployment bash -c "kubectl get pods"

# Check nodes
docker exec cds-deployment bash -c "kubectl get nodes"

# Get ingress URL
docker exec cds-deployment bash -c "kubectl get ingress simple-ingress"

# View logs
docker exec cds-deployment bash -c "kubectl logs <pod-name> --tail=100"

# Describe problematic pod
docker exec cds-deployment bash -c "kubectl describe pod <pod-name>"
```

### Deployment Checklist

- [ ] AWS account with required permissions
- [ ] Four service images built, pushed and verified in a registry accessible to EKS
- [ ] Pull credentials prepared for private images
- [ ] Docker installed and running
- [ ] Host-setup container built (`make build-host-setup`)
- [ ] Environment variables configured in `my-env.sh`
- [ ] Deployment container started
- [ ] AWS credentials validated
- [ ] EKS cluster created (`cluster_up.sh -y`)
- [ ] S3 bucket configured (`s3_up.sh -y`)
- [ ] Registry pull access verified in the deployment namespace
- [ ] CE1 PVC populated with the verified model snapshot
- [ ] Kubernetes services deployed (`k8s_up.sh -y`)
- [ ] Required pods are ready
- [ ] Deployment URLs obtained
- [ ] CDS CLI installed on local machine
- [ ] CLI configured and tested

## Next Steps

Next steps include installing the CDS CLI locally, configuring your API endpoint, and starting ingesting videos.
