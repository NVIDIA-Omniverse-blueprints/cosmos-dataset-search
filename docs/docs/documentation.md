# CDS Documentation

Documentation for deploying and integrating CDS GA 2.0 through REST APIs and supported CLI workflows.

## Overview

- **[Introduction](introduction.md)**: Overview of CDS architecture and capabilities
- **[REST API User Guide](api-user-guide.md)**: Create a collection, ingest data and run a first search

## Quick Start Deployment

Get CDS up and running quickly with the following deployment guides.

### Docker Compose Deployment

Recommended for local development, testing, and evaluation:

- **[Docker Compose Prerequisites](docker-compose-prerequisites.md)**: System requirements and setup
- **[Docker Compose Deployment Guide](docker-compose-deployment.md)**: Step-by-step deployment
- **[Docker Compose Troubleshooting](troubleshooting-docker-compose.md)**: Common issues and solutions

### Kubernetes Deployment

Start with [Build and push the service images](build-images.md), then [map your image references to the Helm charts](build-images.md#chart-paths-and-image-values).

- **[AWS EKS Quickstart Deployment Guide](aws-eks-deployment.md)**: Deploy on Amazon EKS
- **[CE1 Setup](ce1-oss-deployment.md)**: Prepare the embedding model and service
- **[Milvus and LanceDB](vector-database-deployment.md)**: Select and configure vector storage
- **[Adaptive Search Deployment](adaptive-search-deployment.md)**: Configure application and model services
- **[Adaptive Search Serving](adaptive-search-serving.md)**: Model-serving configuration and resources

## User Guides

Learn how to interact with CDS after deployment:

### Quick Start Guides

- **[CDS User Guide](user-guide.md)**: API and CLI workflows
  - **[CLI User Guide](cli-user-guide.md)**: Command-line interface tutorial
  - **[REST API User Guide](api-user-guide.md)**: REST API hands-on tutorial

### Search and Refinement

- **[Search and Filtering](search-and-filtering.md)**: Query inputs and filters
- **[Temporal-Pyramid Search](pyramidal-video-search.md)**: Search video at multiple temporal scales
- **[Multicamera Search](multicamera.md)**: Configure camera layouts, query guidance and grouped refinement
- **[Query-Conditioned Refinement](refinement-guide.md)**: Submit, monitor and cancel visual-refinement jobs
- **[Event Reranking](event-reranking.md)**: Refine results using stored event observations
- **[Adaptive Search](adaptive-search.md)**: Text and generated-video retrieval with iterative fusion
- **[Adaptive Multi-Embedding Search](adaptive-search-multi-embedding-oss.md)**: Combine caption and video retrieval

### Curation and Data Management

- **[API Overview](api-overview.md)**: Projects, saved results, annotations, classifiers and CSV export
- **[Metadata Updates](metadata-updates.md)**: Update indexed metadata without replacing vectors

## Configuration and Tuning

Customize and optimize your CDS deployment:

- **GPU Memory Management (`/docs/guides/gpu-memory-management.md`)**: GPU configuration and optimization
- **MinIO Support (`/docs/guides/minio-support.md`)**: MinIO configured as object storage backend

## Reference Documentation

### API References

- **[REST API User Guide](api-user-guide.md)**: A hands-on API tutorial with both curl and Python examples.
- **[CDS REST API Examples](guides/api-examples.md)**: Examples of advanced API operations
- **[OpenAPI Specification](api-reference.rst)**: API schema and specification
- **[OpenAPI Schema (JSON)](http://localhost:8888/v1/openapi.json)**: Machine-readable schema from the running service; replace localhost with the deployment address

### Performance and Evaluation

- **[Performance Guide](performance.md)**: Performance benchmarks and optimization

### Security

- **Security Policy (`/SECURITY.md`)**: Security guidelines and reporting

## Troubleshooting

- **[Docker Compose Troubleshooting](troubleshooting-docker-compose.md)**: Local deployment issues
- **[Kubernetes Troubleshooting](troubleshooting-kubernetes.md)**: Kubernetes deployment issues
- **General Troubleshooting (`/docs/guides/troubleshooting.md`)**: Additional troubleshooting resources

## Support and Community

- **Contributing Guidelines (`/CONTRIBUTING.md`)**: How to contribute (if applicable)
- **[GitHub Repository](https://github.com/NVIDIA-Omniverse-blueprints/cosmos-dataset-search)**: Source code and issues
