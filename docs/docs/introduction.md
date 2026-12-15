# Introduction

Cosmos Dataset Search (CDS) is a suite of visual search and analytics micro-services to ingest, index,
search and curate multi-modal data with a focus on video understanding and temporal reasoning.

CDS provides REST APIs for ingestion, search and curation, with CLI commands for common operations. It has the following main components:

* A Core Service orchestrating ingestion and search queries
* **CE1 OSS Service**: A separate PyTorch service providing text and video embeddings in a common semantic space
* A vector database (Milvus or LanceDB) to store embeddings and perform embedding-space search
* A Postgres service to store the metadata associated with a collection, including external storage secrets
* S3-compatible object storage for media and other dataset assets

*Architecture diagram placeholder.*

<!-- Replace the diagram at this path when the updated image is ready:

-->

The services work together as follows:

* The indexing service processes videos and associated text, then stores their embeddings and metadata for retrieval.
* A retrieval service queries the index and returns matching assets through the REST API or CLI.
* The CE1 OSS service embeds video and text data into a shared embedding space
  optimized for temporal understanding and cross-modal search.

See [CE1 deployment](ce1-oss-deployment.md) for model setup and
[vector database deployment](vector-database-deployment.md) for storage options.
