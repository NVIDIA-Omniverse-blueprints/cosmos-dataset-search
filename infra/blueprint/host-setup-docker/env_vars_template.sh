# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# CDS Deployment Environment Variables Template
# Use literal NAME=value entries for Docker. To export in Bash, source this file with set -a.

# ============================================
# Set the exact images pushed to your registry.
VISUAL_SEARCH_IMAGE_REPOSITORY=registry.example.com/team/cds/cosmos-dataset-search
VISUAL_SEARCH_IMAGE_TAG=2.0.0
COSMOS_EMBED_OSS_IMAGE_REPOSITORY=registry.example.com/team/cds/cosmos-embed1-oss
COSMOS_EMBED_OSS_IMAGE_TAG=2.0.0
# Name of the populated CE1 model PVC in the deployment namespace.
COSMOS_EMBED_OSS_MODEL_PVC=ce1-oss-model
METADATA_POSTGRES_IMAGE=registry.example.com/team/cds/cds-postgres:2.0.0
CRADIO_V4_NIM_IMAGE=registry.example.com/team/cds/cvds-cradio-v4:2.0.0

# Both caption providers use public vLLM. Set qwen3 to use Qwen3-Embedding-8B.
CAPTION_EMBED_PROVIDER=nemotron3

# Deployment Configuration
# ============================================
# Cluster name (max 20 characters, alphanumeric and hyphens only)
CLUSTER_NAME=<your-cluster-name>

# AWS Region (e.g., us-east-2, us-west-2)
AWS_REGION=us-east-2

# S3 Bucket name (must be globally unique, lowercase)
S3_BUCKET_NAME=<your-unique-bucket-name>

# PostgreSQL password used by the CDS metadata database. Generate and retain a
# strong value; it is required by k8s_up.sh even for a fresh deployment.
METADATA_POSTGRES_PASSWORD=<generate-with-openssl-rand-hex-32>

# Optional asynchronous refinement. Set false to omit the Qwen refinement GPU
# pool, Qwen model server, and refinement worker.
REFINEMENT_ENABLED=true
# Qwen uses one RTX PRO 6000. If that capacity is unavailable, set cr3-nano
# before cluster and Kubernetes bring-up to share the Nano L40S for all roles.
REFINEMENT_LLM_VARIANT=qwen

# ============================================
# AWS Credentials
# ============================================
# Use ONE of the following credential types:

# Option A: Permanent Credentials (Recommended for Development)
# - Access Key ID starts with AKIA
# - Leave AWS_SESSION_TOKEN empty
AWS_ACCESS_KEY_ID=<AKIA...>
AWS_SECRET_ACCESS_KEY=<your-secret-access-key>
AWS_SESSION_TOKEN=

# Option B: Temporary Session Credentials (SSO/STS)
# - Access Key ID starts with ASIA
# - Uncomment and set all three variables
# AWS_ACCESS_KEY_ID=<ASIA...>
# AWS_SECRET_ACCESS_KEY=<your-secret-access-key>
# AWS_SESSION_TOKEN=<your-session-token>

# ============================================
# Custom S3 Credentials (For Data Ingestion)
# ============================================
# Optional: Use if ingesting from a different S3 bucket
# Fill in these optional entries when using the custom-video ingestion recipe.
CUSTOM_AWS_ACCESS_KEY_ID=
CUSTOM_AWS_SECRET_ACCESS_KEY=
CUSTOM_AWS_REGION=
CUSTOM_S3_BUCKET_NAME=
CUSTOM_S3_FOLDER=
