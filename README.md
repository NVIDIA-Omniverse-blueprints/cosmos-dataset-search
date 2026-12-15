# NVIDIA Cosmos Dataset Search (CDS)

Cosmos Dataset Search (CDS) helps developers find and curate relevant images and video clips using text, video, images, captions and metadata.

REST APIs provide search, ingestion, collection management and curation workflows. The CLI supports common collection, ingestion and search operations.

![CDS 2.0 architecture. The API connects embedding services, advanced search and reranking, object storage, a vector index, and PostgreSQL.](docs/docs/images/cds-2.0-architecture.png)

## Key Features

### Search and Retrieval
- Multimodal search with text, video, image and frame-bundle queries
- Keyword and semantic-caption search with metadata and annotation filters
- Visual reranking, adaptive search and camera-aware retrieval
- GPU-accelerated embedding generation using the CE1 OSS PyTorch container
- Milvus for distributed vector storage with NVIDIA cuVS acceleration
- LanceDB for embedded, single-node vector storage
- Support for multiple collections and cross-modal retrieval
- Optional [event reranking](docs/event-reranking.md) using stored action observations

### Data Management
- Automated video ingestion pipeline with frame extraction and metadata indexing
- S3-compatible object storage (LocalStack, MinIO, AWS S3)
- Batch and incremental data ingestion with Ray-based parallel processing
- Support for various video formats and frame rates

### Curation and Integration
- Projects and saved search results
- Persistent labels, temporal annotations and classifier-assisted search
- CSV export of saved results
- REST APIs for supported workflows
- CLI commands for collection management, ingestion and search

### Deployment and Operations
- Flexible deployment: Docker Compose for local development, Helm for production
- Production-ready Helm charts for AWS EKS and generic Kubernetes
- Comprehensive monitoring, logging, and observability
- Modular architecture enabling independent scaling of components

## Software Components

### Embedding Microservices
- **[CE1 OSS container](docs/docs/ce1-oss-deployment.md)** - Cosmos-Embed1 text and video embeddings served by a separate PyTorch container with a pinned, verified model snapshot. The API remains `/v1/embeddings` with 256-dimensional output.
- **[C-Radio v4](docs/docs/cradio-v4.md)** serves image and text embeddings for simple and pyramid image search.

### Integration and Orchestration Layer
- **Visual Search Service** - FastAPI-based REST API orchestrating ingestion and search operations
- **Vector Storage** - Milvus for distributed deployment or LanceDB for embedded, single-node deployment
- **Object Storage** - S3-compatible storage for video files, frames, and metadata (LocalStack, MinIO, or AWS S3)

## Build the CDS images

From the repository root, fetch the Git LFS files and run `make build-docker` to build CDS, CE1 OSS, C-Radio v4 and PostgreSQL. For Kubernetes, tag and push all four images to a registry your cluster can pull from. Follow the [build and push instructions](docs/docs/build-images.md) and [chart paths and image values](docs/docs/build-images.md#chart-paths-and-image-values) to configure Helm.

## Workflow

1. **Install Prerequisites** - Set up required software and dependencies for your chosen deployment method.
2. **Deploy Services** - Launch CDS using Docker Compose for local deployment or Helm charts for Kubernetes deployment.
3. **Create and Manage Collections** - Use the CDS CLI or REST API to create vector collections for organizing your video datasets.
4. **Ingest Video Data** - Upload videos using the ingestion pipeline or bulk indexing, which processes videos and extracts embeddings.
5. **Search via API or CLI** - Query collections and inspect ranked results.
6. **Curate Results** - Save candidates to projects, apply labels or annotations, train classifiers and export selected results through the API.

## Deployment Options
CDS supports two primary deployment methods: Docker Compose for local or small-scale setups, and Kubernetes with Helm charts for scalable, production-grade environments. Easy setup and deployment guides for both methods are provided below.

### Docker Compose Deployment

Best for local development, testing, and small-scale deployments. All services run on a single node with simplified configuration.

- **[Docker Compose Deployment Prerequisites](docs/docs/docker-compose-prerequisites.md)** - System requirements and setup
- **[Docker Compose Deployment Guide](docs/docs/docker-compose-deployment.md)** - Step-by-step deployment instructions
- **[Docker Compose Troubleshooting](docs/docs/troubleshooting-docker-compose.md)** - Common issues and solutions

### Kubernetes Deployment with Helm

Use Kubernetes for production orchestration. Scaling and availability depend
on the database and storage topology. The LanceDB preset uses
one API pod and provides no automatic database failover. See the
[vector database deployment guide](docs/docs/vector-database-deployment.md)
for backend-specific limits and recovery requirements.


#### Deployment Guides

- **[AWS EKS Deployment](docs/docs/aws-eks-deployment.md#deployment-steps)** - Configure registry access, prepare the model PVC, install the charts and verify the running images.

## Using CDS

Use the REST API for supported workflows and the CLI for common collection, ingestion and search operations.

### User Guide

**[CDS User Guide](docs/docs/user-guide.md)** - API and CLI workflows

## Documentation

For comprehensive documentation, see the **[Complete Documentation Index](docs/docs/documentation.md)**.

## License

The NVIDIA-owned source code in this repository is licensed under the [Apache License 2.0](LICENSE). Third-party software and separately downloaded model weights retain their respective licenses. NGC container distributions are subject to the terms listed on their NGC catalog pages.

See [OSS_SOURCES.txt](OSS_SOURCES.txt) for the third-party notices and corresponding source included with this release.

Component-specific terms retained in this repository:

- `infra/blueprint/bringup/triton-cosmos-embed`: the NIM container is governed by the NVIDIA Software License Agreement and AI product-specific terms identified in its [LICENSE](infra/blueprint/bringup/triton-cosmos-embed/LICENSE).
- `infra/blueprint/bringup/triton-cosmos-embed/charts/library_chart`: `nim-library` retains its [Apache License 2.0](infra/blueprint/bringup/triton-cosmos-embed/charts/library_chart/LICENSE) because Helm packages this chart as a dependency without the repository-root license. Its license must accompany the packaged chart.
- `src/models/cradio_v4`: C-RADIO v4 model weights are governed by the [NVIDIA Open Model License Agreement](src/models/cradio_v4/licenses/LICENSE-C-RADIO-v4-model.pdf).
- `src/models/cradio_v4`: SigLIP2 retains its [Apache License 2.0](src/models/cradio_v4/licenses/LICENSE-SigLIP2-Apache-2.0.txt).

### External materials

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with
external materials. Those retrieved materials are not distributed with this software and
are governed solely by separate terms, conditions and licenses. You are solely
responsible for finding, reviewing and complying with all applicable terms, conditions,
and licenses, and for verifying the security, integrity and suitability of any retrieved
materials for your specific use case. This software is provided "AS IS", without
warranty of any kind. The author makes no representations or warranties regarding any
retrieved materials, and assumes no liability for any losses, damages, liabilities or
legal consequences from your use or inability to use this software or any retrieved
materials. Use this software and the retrieved materials at your own risk.

## Security

For security concerns, please refer to our [Security Policy](SECURITY.md).

## Security Considerations
The Cosmos Dataset Search Blueprint is shared as a reference and is provided "as is". The security in the production environment is the responsibility of the end users deploying it. When deploying in a production environment, please have security experts review any potential risks and threats; define the trust boundaries, implement logging and monitoring capabilities, secure the communication channels, integrate AuthN & AuthZ with appropriate access controls, keep the deployment up to date, ensure the containers/source code are secure and free of known  vulnerabilities,
