# Docker Compose Troubleshooting Guide

This guide covers common issues and solutions when deploying CDS with Docker Compose.

Run commands from the repository root with the same environment, backend and
profile selection used for deployment. The `compose.sh` launcher selects the
configured Milvus or LanceDB override.

## General Troubleshooting Steps

### Checking Service Status

Check the status of all services:

```bash
# View all running containers
deploy/standalone/compose.sh ps

# View specific service status
deploy/standalone/compose.sh ps visual-search
```

### Viewing Logs

Monitor service logs for debugging:

```bash
# View all service logs
deploy/standalone/compose.sh logs -f

# View specific service logs
deploy/standalone/compose.sh logs visual-search
deploy/standalone/compose.sh logs cosmos-embed
deploy/standalone/compose.sh logs milvus

# Follow logs in real-time
deploy/standalone/compose.sh logs -f visual-search
```

### Restarting Services

Restart services to resolve transient issues, or recreate them after changing configuration:

```bash
# Restart existing services without removing volumes
deploy/standalone/compose.sh restart

# Apply configuration changes while retaining persistent volumes
deploy/standalone/compose.sh up -d

# Restart specific service only
deploy/standalone/compose.sh restart visual-search
```

## Common Issues

### Prerequisite Setup Issues

#### Docker Permission Denied

If you get permission denied errors when running Docker commands:

**Solution:**
```bash
sudo usermod -aG docker $USER
newgrp docker
```

Log out and back in, then try again. This adds your user to the docker group, allowing you to run Docker commands without sudo.

#### NGC Authentication Failed

If you cannot authenticate with NGC or pull images from nvcr.io:

**Solution:**
```bash
# Re-authenticate with NGC
docker logout nvcr.io
docker login nvcr.io
Username: $oauthtoken
Password: <your-NGC-API-key>
```

Ensure you're using `$oauthtoken` as the username and your NGC API key as the password.

### Services Won't Start

#### Docker Daemon Not Running

**Problem**: Docker service is not running.

**Solution:**
```bash
# Check if Docker is running
docker ps

# If not running, start Docker service
sudo systemctl start docker

# Verify Docker is running
docker --version
```

#### Environment Variables Not Set

**Problem**: Required environment variables are missing or incorrect.

**Solution:**
```bash
# Re-validate environment configuration
deploy/standalone/compose.sh run --rm validate-env

# If validation fails, edit your .env file
nano deploy/standalone/.env

# Re-run validation
deploy/standalone/compose.sh run --rm validate-env
```

#### Port Conflicts

**Problem**: Required ports are already in use by other services.

**Solution:**
```bash
# Check for conflicts with the default service ports
ss -tuln | grep -E ':(8888|9000|8001|8002|8003|5432|19530|9091|4566)[[:space:]]'

# Inspect the enabled services
deploy/standalone/compose.sh ps
```

Adjust the host-side port mappings for the services you start, then update
client URLs and reapply the configuration. See
[port configuration](docker-compose-prerequisites.md).

#### Insufficient Resources

**Problem**: Not enough system resources (memory, disk space) available.

**Solution:**
```bash
# Check available disk space
df -h

# Check available memory
free -h

# Inspect Docker disk use
docker system df
```

Provide capacity for the selected model services, database, caches and dataset.
Remove only data or images you have identified as disposable.

### GPU Not Detected

#### NVIDIA Driver Issues

**Solution:**
```bash
# Verify NVIDIA driver is installed and working
nvidia-smi

```

If this fails, repair the host driver installation. Use a driver compatible with
the deployed model containers, then verify again with `nvidia-smi`. See
[deployment prerequisites](docker-compose-prerequisites.md).

#### NVIDIA Container Toolkit Not Installed

**Solution:**
```bash
# Reinstall NVIDIA Container Toolkit
sudo apt-get install --reinstall nvidia-container-toolkit

# Reconfigure Docker runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify GPU access from Docker
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

#### Docker Not Configured for GPU

**Solution:**
```bash
# Configure Docker to use NVIDIA runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Test GPU access
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

### Network Issues

#### Services Cannot Communicate

**Problem**: CDS cannot reach a configured database or model service.

**Solution:**
```bash
# Inspect the CE1 container's network membership
docker inspect cosmos-embed --format '{{json .NetworkSettings.Networks}}'

# Verify all services are on the same network
deploy/standalone/compose.sh ps

# Reapply the selected deployment configuration
deploy/standalone/compose.sh up -d
```

Verify service hostnames and ports in `deploy/standalone/.env`.
`COSMOS_EMBED_URI` selects the embedding endpoint; `COSMOS_EMBED_NIM_URI` is
the compatibility fallback. The local Compose endpoint is
`http://cosmos-embed:8000` inside the Docker network.

### Storage Issues

#### Disk Space Exhausted

**Problem**: Running out of disk space during deployment or operation.

**Solution:**
```bash
# Check available disk space
df -h

# Inspect image and volume usage
docker system df -v
```

Expand storage or remove identified disposable data. Preserve model snapshots,
database volumes and backups needed to recover the deployment.

#### Volume Mount Issues

**Problem**: Container fails to start due to volume mount errors.

**Solution:**
```bash
# Verify DATA_DIR exists and is accessible
ls -la $DATA_DIR

# Create if missing
mkdir -p $DATA_DIR

# Ensure correct permissions
chmod 755 $DATA_DIR

# Reapply the configuration after correcting the mount
deploy/standalone/compose.sh up -d
```

### Model Loading Issues

#### CE1 Model Snapshot Errors

**Problem**: CE1 reports missing, unreadable or invalid model files during startup.

Configure `COSMOS_EMBED_MODEL_HOST_PATH` in `deploy/standalone/.env`, then use
the downloader to prepare the pinned model. It verifies every required file
and replaces an invalid snapshot only after the replacement passes verification.
Allow temporary disk space for both copies during repair.

**Solution:**
```bash
# Prepare or repair the configured model snapshot
make download-ce1-model

# Validate the configured model and data mounts
deploy/standalone/compose.sh run --rm validate-env

# Recreate CE1 to pick up a replaced bind-mounted snapshot
deploy/standalone/compose.sh up -d --force-recreate cosmos-embed

# Inspect startup and readiness
deploy/standalone/compose.sh logs --tail=100 cosmos-embed
curl --fail http://localhost:9000/v1/health/ready
```

An empty Hugging Face cache can still require a network request for BERT
configuration metadata. Mounted weights and `COSMOS_EMBED_LOCAL_FILES_ONLY=true`
do not guarantee offline startup. Keep the runtime cache writable and validate
a prepopulated cache before deploying without outbound access. See
[CE1 deployment](ce1-oss-deployment.md) for model, cache and image setup.

#### Out of Memory When Loading Models

**Problem**: GPU runs out of memory when loading models.

**Solution:**
```bash
# Check GPU memory usage
nvidia-smi

# Check host memory as well as GPU memory
free -h
```

Review GPU placement, other GPU workloads and the selected model's resource
requirements. Reduce supported request concurrency or provision additional
capacity, then reapply the configuration with `deploy/standalone/compose.sh up -d`.
A container host-memory limit does not increase GPU VRAM.

### Database Issues

#### Milvus Connection Errors

**Problem**: Services cannot connect to Milvus or Milvus fails to start.

These checks apply when `VECTOR_DB_BACKEND=milvus`. A LanceDB deployment omits
Milvus and etcd; see the [vector database guide](vector-database-deployment.md).

**Solution:**
```bash
# Check Milvus container status
deploy/standalone/compose.sh ps milvus

# Check Milvus logs
deploy/standalone/compose.sh logs milvus

# Verify etcd is running (Milvus dependency)
deploy/standalone/compose.sh ps etcd

# Restart the existing database services without deleting their volumes
deploy/standalone/compose.sh restart etcd milvus
```

#### Milvus Data Corruption

**Problem**: Milvus reports data corruption or index errors.

Inspect the Milvus logs and preserve the affected storage before recovery.
Restore from a known backup or rebuild the affected collection from retained
source data using the backend's recovery procedure. Deleting all deployment
volumes also removes unrelated persistent state.

## Debugging Techniques

### Viewing Service Logs

View detailed logs for debugging:

```bash
# View all service logs
deploy/standalone/compose.sh logs -f

# View specific service with timestamps
deploy/standalone/compose.sh logs -f --timestamps visual-search

# View last 100 lines of logs
deploy/standalone/compose.sh logs --tail=100 cosmos-embed
```

### Inspecting Container State

Check container configuration and state:

```bash
# Inspect container state
docker inspect cosmos-embed --format '{{json .State}}'

# Check container resource usage
docker stats

# View configured service names
deploy/standalone/compose.sh config --services
```

### Resource Monitoring

Monitor system resources:

```bash
# Monitor GPU in real-time
watch -n 1 nvidia-smi

# Monitor CPU and memory
htop

# Check Docker disk usage
docker system df
```

## Data Issues

### Cannot Ingest Data

**Problem**: Data ingestion fails or hangs.

**Solution:**
```bash
# Verify LocalStack hostname mapping
grep localstack /etc/hosts
# Expected: 127.0.0.1 localstack

# If missing, add it (safe to run multiple times - prevents duplicates)
grep -qxF "127.0.0.1 localstack" /etc/hosts || echo "127.0.0.1 localstack" | sudo tee -a /etc/hosts

# Check the configured LocalStack bucket
deploy/standalone/compose.sh exec localstack awslocal s3 ls

# Verify S3 credentials in .env file
deploy/standalone/compose.sh run --rm validate-env

# Check CDS service logs
deploy/standalone/compose.sh logs visual-search
```

### Search Returns No Results

**Problem**: Search queries return no results even after data ingestion.

**Solution:**
```bash
# Verify collection exists and has data
curl http://localhost:8888/v1/collections

# Check collection details
cds collections get <id> --profile local

# Verify embedding pipeline is working
curl http://localhost:9000/v1/health/ready

# Inspect search and storage errors
deploy/standalone/compose.sh logs --tail=100 visual-search
```

### Corrupted Index

**Problem**: A vector index reports errors or prevents search.

Inspect API and database logs, preserve the data, and use the selected backend's
recovery procedure. See [Milvus and LanceDB deployment](vector-database-deployment.md)
for persistence and recovery considerations.

## Recovery Procedures

### Important Note on Data Persistence

Persistent data is stored in the configured volumes and external storage.
Ordinary restarts and `up -d` preserve named volumes. The test cleanup commands
`deploy/standalone/compose.sh down` and `deploy/standalone/compose.sh down --volumes` remove volumes;
use them only when intentionally discarding test data.

The bundled LocalStack service does not configure persistent object storage.
Its stored objects may need to be reloaded when the container is recreated.

### Restart Services

To restart the deployment:

```bash
deploy/standalone/compose.sh restart
```

### Apply New Images or Configuration

Build or pull the selected images using the deployment guide, update their
references in `.env`, and reapply the configuration:

```bash
deploy/standalone/compose.sh up -d
```

If an image was rebuilt with the same tag, add `--force-recreate` for the
affected service. Preserve persistent volumes during this operation.

## Getting Help

### Collecting Diagnostic Information

When reporting issues, collect the following information:

```bash
# System information
uname -a
docker --version
docker compose version
nvidia-smi

# Service status
deploy/standalone/compose.sh ps

# Service logs (last 200 lines)
deploy/standalone/compose.sh logs --tail=200 > cds-logs.txt

# Environment validation
deploy/standalone/compose.sh run --rm validate-env
```

### Additional Resources

- [Docker Compose Deployment Guide](docker-compose-deployment.md) - Complete deployment instructions
- [Docker Compose Prerequisites](docker-compose-prerequisites.md) - System requirements
- [CDS User Guide](user-guide.md) - Using CDS after deployment
- [API Reference](api-reference.rst) - REST API documentation
