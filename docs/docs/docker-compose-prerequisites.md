# Docker Compose Deployment Prerequisites

Prepare the customer images using the [build and registry guide](build-images.md).

This guide covers the prerequisites for deploying CDS using Docker Compose. This deployment method is best for local development, testing, and small-scale deployments.

## System Requirements

### Hardware Requirements

Provision resources for the model services and vector database you enable.
Use the configurations below as per-service sizing starting points. Allow
additional capacity for your dataset and concurrent requests. GPU memory is
listed per GPU.
For remote model endpoints, provision these resources on the serving hosts.

#### Search and Refinement Models

| Model / service | Reference GPU configuration | CPU and RAM reference |
|-----------------|-----------------------------|-----------------------|
| CE1 video embeddings | 1 × L4, 24 GB; NVDEC required | Host: 8 vCPUs, 32 GiB RAM |
| C-Radio image embeddings | 1 × L4, 24 GB | Host: 4 vCPUs, 16 GiB RAM |
| Qwen3-Embedding-8B caption embeddings (explicit opt-in) | 1 × L40S, 48 GB | Host: 4 vCPUs, 32 GiB RAM |
| Nemotron-3-Embed-8B caption embeddings (default) | 1 × L40S, 48 GB | Nemotron host profile: 16 vCPUs, 128 GiB RAM |
| Cosmos3-Nano captions and visual reasoning | 1 × L40S, 48 GB | Host: 16 vCPUs, 128 GiB RAM |
| Qwen3.5-35B-A3B refinement planning and judging | 1 × RTX PRO 6000 Blackwell, 96 GB | Container: 6 CPUs / 32 GiB requested; 14 CPUs / 110 GiB limit |
| Cosmos3-Super standard refinement option | 1 × RTX PRO 6000 Blackwell, 96 GB | Container: 6 CPUs / 32 GiB requested; 14 CPUs / 110 GiB limit |

Host entries describe separate EKS model hosts. Container entries are Helm
allocations; allow additional capacity for the operating system and other
services when sizing a Compose host. The Qwen3 caption service downloads public weights on first start. Provide a writable model cache and network access to Hugging Face.
Nemotron is selected by default; see [caption provider migration](docker-compose-deployment.md#caption-embedding-provider-and-existing-collections)
for Qwen opt-in and existing-index compatibility.

When running multiple services on one host, budget for their combined CPU,
RAM and GPU memory usage. [Prepare the CE1 model and container](ce1-oss-deployment.md#local-compose)
before starting the stack. To enable visual reranking,
[configure the model endpoints, media access and refinement worker](docker-compose-deployment.md#enable-hosted-models-for-query-conditioned-refinement).

#### Adaptive Search Models

Adaptive scoring uses separate evidence and text services. The BF16 scoring
presets use RTX PRO 6000 Blackwell GPUs with 96 GB each as their sizing
reference. Choose the configuration for your selected models. Check model
loading and GPU memory use at the configured context and concurrency before
serving requests.

| Scoring configuration | Evidence GPUs | Text GPUs | Total scoring GPUs |
|-----------------------|---------------|-----------|--------------------|
| Cosmos3-Nano + Qwen3.5 | 1 | 1 | 2 |
| Cosmos3-Nano + Qwen3.8 | 1 | 2 | 3 |
| Cosmos3-Super + Qwen3.5 | 2 | 1 | 3 |
| Cosmos3-Super + Qwen3.8 | 2 | 2 | 4 |
| Nemotron Omni + Qwen3.5 | 2 | 1 | 3 |
| Nemotron Omni + Qwen3.8 | 2 | 2 | 4 |

Each scoring service's Helm allocation requests 4 CPUs and 64 GiB RAM, allows
up to 16 CPUs and 192 GiB RAM, and provisions a 250 GiB model-cache volume.
These allocations are per service, including a service spanning multiple GPUs.

The supplied Cosmos3-Super generator configuration uses a separate GB300 GPU
and persistent model-cache storage. Retrieval services are also additional.
Follow the [scoring-model setup](adaptive-search-deployment.md#optional-upstream-vllm-services-in-compose)
to select models and assign GPUs, and the
[generator setup](adaptive-search-serving.md#separate-vllm-omni-generator) to start
the generation endpoint. Complete a generation request before submitting
adaptive-search jobs.

#### Application and Storage Resources

- **LanceDB:** The combined API/database container uses a starting budget of 4 CPUs and 8 GiB RAM, with one worker. Compose stores vectors and indexes in the `lancedb_data` volume; Helm defaults to a 100 GiB volume. PostgreSQL, model services and host overhead need additional capacity.
- **Milvus:** The default Compose service uses GPU indexing and search. Allocate GPU memory alongside the model services, persistent database storage and S3-compatible object storage. Capacity depends on the selected index and dataset.
- **Model and data storage:** Allow space for model snapshots and caches, media, metadata, indexes, job results and temporary files. CE1 snapshot repair temporarily needs space for both the existing and replacement snapshots.

Follow the [vector database setup](vector-database-deployment.md#docker-compose)
to select the backend and configure LanceDB's resource budget and data volume.

### Software Requirements

#### Operating System

CDS has been tested on the following operating systems:

- **Ubuntu 22.04 LTS**
- **Ubuntu 24.04 LTS**

> **Other platforms**: WSL2, Windows (native), and macOS are not officially supported. For non-Ubuntu environments, we recommend using an Ubuntu 22.04 VM or cloud-based deployment.

#### Required Software

| Package                                                        | Version     | Purpose                          |
|----------------------------------------------------------------|-------------|----------------------------------|
| [Docker](https://www.docker.com/)                              | 20.10+      | Container runtime                |
| [Docker Compose](https://docs.docker.com/compose/)             | 2.0+; 2.24.4+ for LanceDB or adaptive Super, Nemotron or Qwen3.8 overlays | Multi-container orchestration |
| [Python](https://www.python.org/)                              | 3.10        | Development and CLI tools        |
| [Git LFS](https://git-lfs.com/)                                | 3.0+        | Model weights and large files    |
| [UV](https://github.com/astral-sh/uv)                          | 0.8.17+     | Python dependency management     |
| [NVIDIA Drivers](https://www.nvidia.com/download/index.aspx) | Compatible with deployed model containers | GPU runtime support |

#### Container and Model Access

Prepare access to the container registries and model artifacts required by the selected deployment. Follow the [CE1 setup instructions](ce1-oss-deployment.md#local-compose) to download and verify the embedding model before startup.

## Pre-Installation Setup

### Install Docker and Docker Compose

The following commands install Docker and Docker Compose on Ubuntu/Debian. For other platforms, refer to the [Docker installation guide](https://docs.docker.com/engine/install/).

```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Add user to docker group
sudo usermod -aG docker $USER
newgrp docker

# Verify installation
docker --version
docker compose version
```

### Install NVIDIA Container Toolkit

The NVIDIA Container Toolkit enables Docker containers to access the system GPU. The following commands install the NVIDIA Container Toolkit on Ubuntu/Debian.

```bash
# Configure the repository
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install the toolkit
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Configure Docker to use the NVIDIA runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify GPU access
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

For more detailed instructions, refer to the [NVIDIA Container Toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

### Install Python and UV Package Manager

:::{note}
CDS requires Python 3.12; other versions have not been evaluated.
:::

```bash
# Install Python 3.12 (if not already installed)
sudo apt-get update
sudo apt-get install -y python3.12 python3-pip

# Install UV package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Verify installations
python --version
# Should show Python 3.12.x

# Note: On older distributions, python may not be linked to python3
# If the above command fails, create an alias:
# sudo apt-get install -y python-is-python3
# Or manually create a symlink:
# sudo ln -s /usr/bin/python3 /usr/bin/python

# For uv to be available, you need to either:
# Option 1: Restart your shell (logout and login)
# Option 2: Source your shell's RC file
source ~/.bashrc  # For bash users
# source ~/.zshrc  # For zsh users

# Verify uv is now on PATH
uv --version
```

### Install Git LFS

Git LFS is required for downloading model weights and large files.

```bash
# Ubuntu/Debian
sudo apt-get install git-lfs
git lfs install

# Verify installation
git lfs version
```

## Registry authentication

Local builds use your Docker image store. For private registry images, log in to your registry before pulling or pushing.

## Network Requirements

### LocalStack Hostname Mapping

When using the bundled LocalStack service, add `localstack` as an alias for
localhost in `/etc/hosts`. The following command adds the mapping if missing
(requires `sudo` privileges).

```bash
# Check-then-append pattern - safe to run multiple times, prevents duplicates
grep -qxF "127.0.0.1 localstack" /etc/hosts || echo "127.0.0.1 localstack" | sudo tee -a /etc/hosts
```

Verify the mapping:

```bash
grep localstack /etc/hosts
# Expected output: 127.0.0.1 localstack
```

Clients must be able to resolve the hostname used in their configured storage URLs.

### Firewall and Port Requirements

Reserve the host ports published by the services you start. The Compose
configuration uses these defaults:

| Host Port | Service | Purpose |
|-----------|---------|---------|
| 8888 | CDS API | REST API endpoint |
| 9000 | CE1 | Embedding service |
| 8001 | C-Radio | Image embedding service |
| 8002 | Cosmos Reason | Reasoning service |
| 8003 | Caption embedding | Caption embedding service |
| 5432 | PostgreSQL | Metadata and job storage |
| 19530, 9091 | Milvus | Vector database and health endpoint; omitted with LanceDB |
| 4566 | LocalStack | Local S3-compatible storage |

Check for conflicts with the enabled services:

```bash
# Inspect listeners on the default service ports
ss -tuln | grep -E ':(8888|9000|8001|8002|8003|5432|19530|9091|4566)[[:space:]]'
```

If a required port is already in use:

- Stop the services using those ports.
- Modify the port mappings in Docker Compose (refer to the following section).


#### Remapping Ports for Conflicts

If you have port conflicts, you can remap the host-side ports in `deploy/standalone/docker-compose.build.yml`. Edit the `ports` section for the conflicting service:

**Example: Change CDS API from port 8888 to 8889**

```yaml
visual-search:
  ports:
    - "8889:8888"  # Changed from "8888:8888"
```

The format is `"HOST_PORT:CONTAINER_PORT"`. Only change the HOST_PORT (left side).

After changing ports, update the corresponding client URLs and environment
variables. From the repository root, reapply the configuration with the same
backend and profile selection:

```bash
deploy/standalone/compose.sh up -d
```

This recreates services whose configuration changed while preserving their
persistent volumes. `deploy/standalone/compose.sh down` deletes test volumes and should
not be used to apply a configuration change to data you intend to retain.

## Storage Requirements

### Disk Space

Size disk capacity for the selected models and dataset:

- Container images, downloaded model snapshots and runtime caches.
- Media, vector indexes, metadata, annotations and job results.
- Temporary processing files, index builds and dataset growth.

Download the CE1 model before startup. Snapshot repair temporarily retains both
the existing and replacement copies, so allow space for both. See
[CE1 setup](ce1-oss-deployment.md#local-compose) for cache and model-volume configuration.

### Storage Performance

- High-performance SSDs are recommended for the model cache and vector database.
- For production workloads, consider using NVMe storage.

## Environment Variables

CDS uses a `.env` file to manage all required environment variables. The `.env` file is located in the `deploy/standalone/` directory and is automatically loaded by Docker Compose during deployment.

Set service endpoints, required credentials and data paths using the
[environment configuration](docker-compose-deployment.md#step-3-configure-environment-variables).

## Next Steps

After completing all prerequisites, proceed to the [Docker Compose Deployment Guide](docker-compose-deployment.md) to deploy CDS.

For troubleshooting issues during prerequisite setup or deployment, refer to [Docker Compose Troubleshooting](troubleshooting-docker-compose.md).
