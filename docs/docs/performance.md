# Performance Benchmarks

## Overview

This document provides comprehensive performance benchmarks for the Cosmos Dataset Search (CDS) system, covering three key performance areas:

1. **Bulk Ingestion Performance**: GPU-accelerated embedding ingestion using Milvus GPU_CAGRA indexing
2. **Video Ingestion Performance**: End-to-end video processing and embedding generation
3. **Text Search Latency Performance**: Query response times for semantic search

These historical measurements used an NVIDIA L40 GPU, the software versions listed below and a benchmark-specific Milvus configuration named `milvus_l40_standalone_optimized.yaml`, mounted at `/milvus/configs/milvus.yaml` in the Milvus container. Reproducing the measurements requires that configuration and the ingestion and latency drivers referenced below. Those files are absent from the release checkout. For the supported Compose setup, use the [deployment guide](docker-compose-deployment.md) and its [Milvus configuration](../../deploy/standalone/milvus_localstack.yaml).

## Reference Documentation

Refer to the following more information about the technologies used in these benchmarks:

- **GPU_CAGRA Index**: [Milvus GPU_CAGRA Documentation](https://milvus.io/docs/gpu-cagra.md): Official documentation for `GPU_CAGRA` index configuration and usage
- **GPU_CAGRA Technical Overview**: [Milvus Introduces GPU Index CAGRA](https://zilliz.com/blog/Milvus-introduces-GPU-index-CAGRA): Technical deep dive into CAGRA architecture and performance.
- **Milvus GPU Configuration**: [Install Milvus Standalone with Docker Compose (GPU)](https://milvus.io/docs/install_standalone-docker-compose-gpu.md): GPU setup and configuration guide
- **CAGRA Parameter Tuning**: [cuVS Automated Tuning Guide](https://docs.nvidia.com/cuvs/getting-started/introduction/tuning-indexes): Guide for automated hyper-parameter optimization (HPO) of CAGRA graph parameters using GPU-accelerated tuning
- **Comparing Vector Indexes**: [cuVS Comparing Performance of Vector Indexes](https://docs.nvidia.com/cuvs/user-guide/benchmarking-guide/methodologies): Methodology for recall-aware performance comparison and benchmarking of vector search indexes

## Test Environment

### Hardware Configuration

| Component | Specification |
|-----------|--------------|
| **GPU** | NVIDIA L40 (46GB VRAM) |
| **CPU** | AMD EPYC 7313P 16-Core Processor (32 threads) |
| **RAM** | 125GB DDR4 |
| **Storage** | 1.8TB NVMe SSD |
| **OS** | Ubuntu 22.04 LTS |

### Software Stack

| Component | Version |
|-----------|---------|
| **Milvus** | 2.6.4-gpu (standalone mode) |
| **Cosmos-embed NIM** | 1.1.0 (with L40 GPU support) |
| **CUDA** | 13.0 |
| **NVIDIA Driver** | 580 |
| **Index Type** | GPU_CAGRA |
| **Storage Backend** | LocalStack S3 (development) |

---

## 1. Bulk Ingestion Performance

### Overview

Bulk ingestion benchmarks measure the throughput of loading pre-computed embeddings into Milvus with `GPU_CAGRA` indexing. This is useful for initial dataset loading or batch updates.

### How to Run Bulk Ingestion Benchmarks

#### Step 1: Generate Embedding Data

```bash
source .venv/bin/activate
```

Use the `generate_data.py` script to create synthetic embedding datasets in Parquet format:

```bash
# Generate 10M vectors (256-dim, float32)
python3 scripts/evals/bulk_ingestion_performance/generate_data.py \
  --output benchmark_data/embeddings_10m.parquet \
  --num-vectors 10000000 \
  --embedding-dim 256 \
  --batch-size 250000
```

**Parameters**:
- `--output`: The output Parquet file path
- `--num-vectors`: The number of vectors to generate (default: 1M)
- `--embedding-dim`: The embedding dimension (default: 256)
- `--batch-size`: The batch size for writing (default: 100K)

**Output**: A parquet file with the following schema:
- `id` (string): A unique vector ID
- `embedding` (list of float32): A normalized embedding vector
- `$meta` (string): JSON metadata for each vector

#### Step 2: Run the Benchmark

Use the `run_benchmark.py` script to upload data to S3 and measure ingestion throughput:

```bash
# Full benchmark (upload to localstack + create collection + ingest)
python3 scripts/evals/bulk_ingestion_performance/run_benchmark.py \
  --parquet-file benchmark_data/embeddings_10m.parquet \
  --num-vectors 10000000

# Skip upload if data already in S3
python3 scripts/evals/bulk_ingestion_performance/run_benchmark.py \
  --parquet-file benchmark_data/embeddings_10m.parquet \
  --num-vectors 10000000 \
  --skip-upload

# Use existing collection
python3 scripts/evals/bulk_ingestion_performance/run_benchmark.py \
  --parquet-file benchmark_data/embeddings_10m.parquet \
  --num-vectors 10000000 \
  --skip-upload \
  --skip-create \
  --collection-id <collection_id>
```

**The benchmark will:**
1. Upload the Parquet file to LocalStack S3 (if not skipped).
2. Create a `GPU_CAGRA` collection (if not skipped).
3. Initiate bulk insert via `/v1/insert-data` API.
4. Monitor progress every 5 seconds.
5. Report final throughput metrics.

#### Step 3: Configuration

**Key Settings**:
- **GPU Memory Pool**: 16GB init / 30GB max (optimized for L40 48GB VRAM)
- **Segment Size**: 2GB (optimal for GPU_CAGRA indexing)
- **Build Parallel**: 1 (CUVS team recommendation for single GPU)
- **Concurrent Import Tasks**: 16 (balanced for S3 I/O)
- **Storage V2**: Disabled (required for Milvus 2.4.4 bulk import compatibility)

### 10 Million Embeddings Benchmark

**Test Configuration:**
- **Dataset Size**: 10,000,000 vectors
- **Embedding Dimension**: 256-dimensional float32
- **File Size**: 9.9 GB (parquet format)
- **Batch Size**: 250,000 vectors per batch
- **Segment Size**: 2GB (optimized)

**Results:**

| Metric | Value |
|--------|-------|
| **Total Time** | 191.65 seconds (3.19 minutes) |
| **Average Throughput** | **52,180 vectors/second** |
| **Throughput (per minute)** | 3,130,786 vectors/minute |
| **Throughput (per hour)** | 187,847,142 vectors/hour |

### Performance Breakdown

The bulk ingestion process consists of three main phases:

1. **Data Upload to S3**: ~20 seconds (S3 transfer)
2. **Data Loading**: ~280 seconds (61% of total time)
3. **GPU Index Building**: ~140 seconds (32% of total time)

### GPU Indexing Performance (Isolated)

When measured independently (without S3 I/O overhead), the `GPU_CAGRA` indexing performance for the setup is significantly higher:

| Metric | Value |
|--------|-------|
| **Pure GPU Indexing Throughput** | **~36,966 vectors/second** |

**Key Insight**: The GPU can index vectors 2x faster than the end-to-end throughput, confirming that **S3 I/O is the primary bottleneck**, not GPU compute capacity. The GPU spends significant time idle, waiting for data to arrive from storage.

### GPU Memory Allocation

The system uses a conservative GPU memory allocation strategy:

- **Cosmos-embed NIM**: ~12 GB (embedding model)
- **Milvus GPU Pool**: 13.4 GB active (configured: 16GB init / 30GB max)
- **Available Headroom**: ~28 GB unused

## Performance Analysis

### Current Scenario

**S3 I/O Throughput** (Primary Bottleneck)
- LocalStack adds significant overhead compared to production S3.
- The data loading phase dominates the total processing time (61%).
- There is network transfer and deserialization overhead.

### Optimization Opportunities

#### High-Impact Optimizations

1. **Production S3 Backend**
   - **Expected Improvement**: 2-3x throughput
   - Replaces LocalStack with AWS S3 or MinIO cluster
   - Reduces I/O bottleneck significantly

2. **Increase Segment Size**
   - **Current**: 2GB segments (~2M vectors)
   - **Recommended**: 4GB segments (~4M vectors)
   - **Benefit**: Better GPU batching, fewer index builds

3. **Pipeline Parallelism**
   - **Build parallel**: `buildParallel=2`
   - **Benefit**: Overlap data loading with index building
   - **Risk**: Potential GPU memory contention

4. **Increase Concurrent Tasks**
   - **Current**: 16 concurrent import tasks
   - **Recommended**: 32-64 concurrent tasks
   - **Benefit**: Better S3 parallelization, keeps GPU fed

#### Medium-Impact Optimizations

5. **Larger Read Buffers**
   - Increases from 16MB to 64-128MB
   - Reduces number of S3 requests

6. **Pre-stage Data**
   - Uploads data to S3 before benchmarking
   - Measures pure indexing performance

7. **Multiple Parquet Files**
   - Splits 10M vectors into multiple files
   - Enables parallel file processing

### Expected Performance with Optimizations

| Optimization Level | Expected Throughput | Estimated Time (10M) |
|-------------------|---------------------|---------------------|
| **Current** | 52,180 vec/s | 3.19 minutes

---

## 2. Video Ingestion Performance

### Overview

Video ingestion benchmarks measure the end-to-end performance of processing video files, generating embeddings using Cosmos Embed1 NIM, and storing them in Milvus. This represents the real-world use case of ingesting video datasets.

### How to Run Video Ingestion Benchmarks

#### Step 1: Download Video Dataset

Download the MSR-VTT test dataset, which contains 1000 videos:

```bash
# Download using prepared configuration
make prepare-dataset CONFIG=scripts/msrvtt_test_1000.yaml

# Videos will be downloaded to: ~/datasets/msrvtt/videos/
```

#### Step 2: Host Videos via HTTP

Start a local HTTP server to serve the video files:

```bash
# Host videos on local network interface
python3 scripts/evals/video_ingestion_performance/http_file_host.py \
  --url-host-mode interface \
  --interface enp2s0f0np0 \
  --root ~/datasets/msrvtt/videos \
  --port 8234 \
  --csv-path hosted_files.csv
```

This will perform the following steps:
- Start an HTTP server on port 8234.
- Generate a CSV file (`hosted_files.csv`) with video URLs.
- Output the base URL (e.g. `http://10.63.179.185:8234`).

**Parameters**:
- `--url-host-mode`: The method for determining the host URL (`interface`, `localhost`, or `ip`)
- `--interface`: The network interface name (e.g., `enp2s0f0np0`)
- `--root`: The root directory containing videos
- `--port`: The HTTP server port
- `--csv-path`: The output CSV file with video URLs

#### Step 3: Create Collection

Create a new collection for video ingestion:

```bash
cds collections create \
  --pipeline cosmos_video_search_milvus \
  --name "MSR-VTT Performance Test"
```

Note the returned `collection_id` value for the next step.

#### Step 4: Run Ingestion Benchmark

Ingest the videos using the `url_ingestion.py` script:

```bash
# Run video ingestion benchmark
python3 scripts/evals/video_ingestion_performance/url_ingestion.py \
  --collection-id <collection_id> \
  --csv hosted_files.csv \
  --verbose \
  --max-videos 1000 \
  --batch-size 64 \
  --base-url http://localhost:8888 \
  --nim-base-url http://localhost:9000 \
  --measure-embed-delta \
  --csv-out report.csv
```

**Parameters**:
- `--collection-id`: The target collection ID
- `--csv`: A CSV file with video URLs (generated in Step 2)
- `--max-videos`: The maximum number of videos to process
- `--batch-size`: The number of videos per batch sent to the embedding service
- `--base-url`: The CDS API endpoint
- `--nim-base-url`: The Cosmos Embed1 embeddings endpoint
- `--measure-embed-delta`: A flag that enables measuring the NIM embedding latency separately
- `--csv-out`: The output CSV file for detailed per-batch metrics

### MSR-VTT 1000 Videos Benchmark

**Test Configuration**:
- **Dataset**: MSR-VTT test set (1000 videos)
- **Video Format**: MP4
- **Embedding Model**: Cosmos Embed1 NIM (running on the same L40 GPU)
- **Batch Size**: 64 videos per batch
- **Total Batches**: 16 batches (15 full batches of 64, plus 1 partial batch of 40)
- **Video Hosting**: Local HTTP server (port 8234)

**Results**:

| Metric | Value |
|--------|-------|
| **Total Videos** | 1000 |
| **Total Time** | 42.44 seconds |
| **Average Throughput** | **23.56 videos/second** |
| **Throughput (per minute)** | 1,414 videos/minute |
| **Throughput (per hour)** | 84,816 videos/hour |
| **Per-Video Processing Time** | 0.042 seconds |
| **Success Rate** | 100% (1000/1000) |

### Per-Batch Performance Breakdown

**CDS API (End-to-End):**

| Metric | Value |
|--------|-------|
| **Min Latency** | 1.66 seconds |
| **Avg Latency** | 2.62 seconds |
| **Max Latency** | 3.32 seconds |

**Cosmos-embed NIM (Embedding Generation):**

| Metric | Value |
|--------|-------|
| **Min Latency** | 1.5 seconds |
| **Avg Latency** | 2.5 seconds |
| **Max Latency** | 3.2 seconds |

**CDS Overhead (CDS API - NIM):**

| Metric | Value |
|--------|-------|
| **Avg Overhead** | ~0.12 seconds |
| **Overhead Percentage** | ~5% (NIM-dominated) |

### Performance Analysis

**Key Insights:**

1. **Embedding generation dominates the processing time**: The Cosmos-embed NIM takes ~2.5s per batch (64 videos), which is the primary bottleneck.

2. **CDS API overhead is minimal**: The CDS overhead (video download from HTTP, Milvus insertion, orchestration) is negligible (~5%) compared to NIM processing time.

3. **Batch processing is consistent**: Processing 64 videos in ~2.62s shows stable performance across batches.

4. **Consistent performance**: Low latency variance (1.66s - 3.32s) indicates stable processing across all batches.

5. **Throughput**: At **23.56 videos/second**, the system can process approximately **85K videos per hour**.

### Detailed Batch Statistics

The following are samples of per-batch performance:

| Batch | Size | CDS Latency (s) | NIM Latency (s) | Overhead (s) |
|-------|------|-----------------|-----------------|--------------|
| 1 | 64 | 3.32 | 3.20 | 0.12 |
| 2 | 64 | 2.62 | 2.50 | 0.12 |
| 3 | 64 | 2.61 | 2.49 | 0.12 |
| 8 | 64 | 2.65 | 2.53 | 0.12 |
| 15 | 64 | 2.67 | 2.55 | 0.12 |
| 16 | 40 | 1.66 | 1.54 | 0.12 |

**Observations**:
- The first batch has slightly higher latency (3.32s) due to cold start / initialization.
- Subsequent batches stabilize around 2.6-2.7s.
- The last batch of 40 videos is proportionally faster (1.66s).
- The NIM latency is very consistent (~2.5s ± 0.1s).

### Video Ingestion Performance Notes

**Important:** Video ingestion throughput is highly dependent on correct GPU detection and worker configuration. The Cosmos-embed NIM automatically detects GPU type and configures optimal worker counts:

| GPU SKU | Download Workers | Decode Workers | Preprocessing Workers | Embedding Workers |
|---------|-----------------|----------------|----------------------|-------------------|
| **L40S** | 12 | 12 | 4 | 2 |
| L4 | 6 | 6 | 2 | 1 |
| H100 | 16 | 16 | 8 | 4 |

**Note:** Ensure correct GPU SKU detection in NIM logs. If NIM incorrectly detects your GPU (e.g., L40 detected as L4), set the `PIPELINE_GPU_SKU` environment variable to override:

```bash
PIPELINE_GPU_SKU=l40s  # Force L40S worker configuration
```

### Video Ingestion Optimization Opportunities

1. **GPU SKU Configuration**
   - Set `PIPELINE_GPU_SKU` environment variable for optimal worker configuration
   - NIM may incorrectly detect GPU SKU (e.g., L40 detected as L4)
   - Valid SKUs: `l40s`, `h100`, `a100`, `l4`, etc.

2. **Optimize Batch Size**
   - Current: 64 videos/batch
   - Trade-off: Larger batches = better GPU utilization but longer latency per batch
   - Smaller batches = more frequent progress updates but potential GPU underutilization
   - Recommendation: Test batch sizes 16, 32, 64 to find optimal balance

3. **Dedicated GPU for Embedding**
   - Current: Cosmos-embed NIM shares L40 GPU with Milvus
   - Alternative: Dedicated GPU for embeddings
   - Benefit: Eliminate GPU contention, potentially 20-30% throughput improvement

4. **Parallel Processing**
   - Current: Single-threaded batch processing
   - Alternative: Multiple parallel workers with smaller batches, `cds` cli implements Ray workers for ingestion
   - Benefit: Better utilization of multi-core CPU for video decoding and HTTP downloads

---

## 3. Text Search Latency Performance

### Overview

Search latency benchmarks measure the query response time for semantic text-to-video search over large collections. This represents the end-user experience when searching the video dataset.

### How to Run Search Latency Benchmarks

Use the `latency_test.py` script to measure search performance:

```bash
# Run 60-second latency test with 200 diverse queries
python3 scripts/evals/video_ingestion_performance/latency_test.py \
  --base-url http://localhost:8888 \
  --latency-test \
  --verbose \
  --collection-id <collection_id> \
  --csv-out latency_report.csv \
  --nim-base-url http://localhost:9000 \
  --query-pool-size 200 \
  --duration 60 \
  --top-k 20
```

**Parameters**:
- `--base-url`: The CDS API endpoint
- `--collection-id`: The target collection ID
- `--nim-base-url`: The Cosmos Embed1 embeddings endpoint
- `--query-pool-size`: The number of diverse queries to generate (default: 200)
- `--duration`: The test duration in seconds (default: 60)
- `--top-k`: The number of results to retrieve per query (default: 20)
- `--csv-out`: The output CSV file for detailed results

The benchmark will perform the following steps:
1. Generate a diverse pool of text queries.
2. Measure baseline API latency (i.e. health checks).
3. Run continuous searches for the specified duration.
4. Measure NIM embedding latency separately.
5. Report detailed latency statistics and breakdowns.

### 10 Million Embeddings Search Benchmark

**Test Configuration**:
- **Collection Size**: 10,000,000 embeddings (256-dim)
- **Index Type**: `GPU_CAGRA`
- **Query Pool**: 200 diverse text queries
- **Test Duration**: 60 seconds
- **Top-K**: 20 results per query
- **Pattern**: Continuous (no delays between queries)

**Results**:

| Metric | Value |
|--------|-------|
| **Total Searches** | 1,527 queries |
| **Test Duration** | 60 seconds |
| **Throughput** | **25.45 searches/second** |
| **Min Latency** | 0.029 seconds |
| **Avg Latency** | 0.039 seconds |
| **Max Latency** | 0.191 seconds |

### Latency Breakdown

| Component | Avg Latency | Percentage |
|-----------|-------------|------------|
| **Total End-to-End** | 0.039 seconds | 100% |
| **Milvus Search** | 0.018 seconds | 46% |
| **Cosmos-embed NIM** | 0.019 seconds | 49% |
| **Network/API Overhead** | 0.002 seconds | 5% |

**Key Insights:**

1. **Dramatically improved with Milvus 2.6.4**: Search latency improved 8x compared to Milvus 2.4.4, with average latency dropping from 0.317s to 0.039s.

2. **Balanced latency distribution**: Milvus search (46%) and NIM embedding (49%) now contribute roughly equally to total latency, indicating well-balanced system performance.

3. **Low API Overhead**: The CDS API adds minimal overhead (0.002s or 5%).

4. **Consistent performance**: Latency variance is very low (0.029s-0.191s), with most queries completing under 50ms.

5. **Sub-50ms response times**: The average end-to-end latency of 39ms provides excellent user experience for real-time semantic search.

### Query Performance Distribution

The following are samples of query latencies from the benchmark:

| Query | Count | Min (s) | Avg (s) | Max (s) |
|-------|-------|---------|---------|---------|
| koala sleeping on branch | 11 | 0.034 | 0.039 | 0.045 |
| ice cream scooped into cone | 16 | 0.030 | 0.038 | 0.043 |
| rowing machine exercise | 13 | 0.034 | 0.039 | 0.046 |
| parrot speaking on perch | 16 | 0.032 | 0.039 | 0.046 |
| drone inspecting wind turbine | 8 | 0.037 | 0.053 | 0.108 |
| bear catching salmon in river | 6 | 0.036 | 0.039 | 0.043 |

**Observations**:
- All queries complete in under 50ms on average.
- Latency variance is minimal (0.029s-0.191s range).
- Repeated queries show highly consistent latency.
- Complex queries occasionally spike to ~100ms but remain sub-200ms.

### Search Latency Optimization Opportunities

1. **Increase GPU Memory Allocation**
   - Current: 13.4GB active (29% of 46GB available)
   - Recommended: Increase to 20-25GB
   - Benefit: More index data cached on GPU, faster searches

2. **Tune GPU_CAGRA Parameters**
   - Current: Default settings
   - Optimize: `intermediate_graph_degree`, `graph_degree`, `itopk_size`
   - Trade-off: Search speed vs. recall accuracy

3. **Query Batching**
   - Current: Single query per request
   - Alternative: Batch multiple queries
   - Benefit: Better GPU utilization, higher throughput

4. **Index Optimization**
   - Current: GPU_CAGRA with default build parameters
   - Tune: Build-time parameters for search performance
   - Benefit: Faster searches at cost of longer index build time

---

## 4. Configuration Parameters

### Key Milvus Settings

```yaml
# GPU Memory Pool (L40 48GB)
gpu:
  initMemSize: 16384  # 16GB initial
  maxMemSize: 30720   # 30GB maximum

# Segment Configuration
dataCoord:
  segment:
    maxSize: 2048  # 2GB segments

# Index Building
indexNode:
  scheduler:
    buildParallel: 1  # Conservative for stability

# Data Import
dataNode:
  import:
    maxConcurrentTaskNum: 16
    maxImportFileSizeInGB: 16
    readBufferSizeInMB: 16
```

### Recommended Production Settings

For production deployments with real S3:

```yaml
# Aggressive segment sizing
dataCoord:
  segment:
    maxSize: 4096  # 4GB segments

# Increased parallelism
dataNode:
  import:
    maxConcurrentTaskNum: 32
    readBufferSizeInMB: 64

# Experimental: Pipeline overlap
indexNode:
  scheduler:
    buildParallel: 2  # Test carefully
```

## Scaling Considerations

### GPU Memory Capacity

The L40 GPU with 48GB of VRAM can accommodate the following (approximately):
- **With 30GB allocated to Milvus**: ~25-30M vectors (256-dim) with `GPU_CAGRA` index
- **Theoretical maximum**: ~40M vectors before requiring batch processing

### Distributed vs. Standalone

#### Standalone Mode (Current)

- Simpler configuration
- Lower overhead
- Suitable for <30M vectors
- Single point of failure
- Limited by single GPU

#### Distributed Mode (Multi-node: DataNode and IndexNode)

- Allows horizontal scaling by deploying multiple DataNode and IndexNode processes.
- Enables parallel data ingestion and simultaneous GPU index building across nodes.
- Allows higher throughput with multiple GPUs, as DataNode and IndexNode workloads are distributed.
- Includes built-in fault tolerance, since node failures don't halt the cluster.
- Includes more complex cluster management and monitoring.
- Includes higher operational and infrastructure overhead, but supports >50M or 100M+ vectors and production-scale workloads.

## 5. Summary and Recommendations

### Performance Summary

| Benchmark Type | Key Metric | Value | Notes |
|---------------|------------|-------|-------|
| **Bulk Ingestion** | Throughput | 52,180 vectors/s | 10M embeddings in 3.19 min |
| **Video Ingestion** | Throughput | 23.56 videos/s | 1000 videos in 42.4 seconds |
| **Search Latency** | Avg Response | 0.039 seconds | 10M collection, top-20 |

### For Development/Testing
- **Current configuration is optimal.**
- Focus on application development.
- LocalStack S3 is sufficient.

### For Production Deployment

1. **Immediate Actions**
   - Switch to production S3 (AWS/MinIO cluster).
   - Increase segment size to 4GB.
   - Increase concurrent tasks to 32.

2. **Performance Tuning**
   - Monitor GPU utilization during bulk imports.
   - Adjust `buildParallel` based on memory usage.
   - Tune read buffer sizes based on S3 latency.

3. **Scaling Strategy**
   - Use standalone mode for <30M vectors.
   - Consider using distributed mode for >50M vectors.
   - Plan to use multiple L40 GPUs for >100M vectors.


---

*Last Updated: February 14, 2026*  
*Benchmark Version: 2.1*  
*Software: Milvus 2.6.4-gpu, Cosmos-embed NIM 1.1.0 (with L40 support)*

