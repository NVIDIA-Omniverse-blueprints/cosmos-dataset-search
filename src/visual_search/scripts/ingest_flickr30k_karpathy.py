#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Ingest Flickr30k Karpathy 1K split using C-Radio pyramid pipeline.

This script:
1. Loads Flickr30k 1K test split from HuggingFace (nlphuji/flickr_1k_test_image_text_retrieval)
2. Creates a collection with proper schema for grouping search
3. Ingests images using the C-Radio pyramid pipeline
4. Verifies the ingestion and tests grouping search

Prerequisites:
- Docker Compose stack running (visual-search, cradio-v4-nim, milvus, localstack)
- HuggingFace datasets library installed

Usage:
    # Ingest with default settings (50 images)
    python src/visual_search/scripts/ingest_flickr30k_karpathy.py --limit 50

    # Ingest all 1K images
    python src/visual_search/scripts/ingest_flickr30k_karpathy.py --limit 1000

    # Upload to S3 first (for presigned URL testing)
    python src/visual_search/scripts/ingest_flickr30k_karpathy.py --upload-to-s3 --limit 100
"""

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import requests
import time

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../.."))


class Flickr30kDataset:
    """Load Flickr30k 1K test split from HuggingFace."""
    
    def __init__(self, max_images: int = 1000):
        from datasets import load_dataset
        
        print("Loading Flickr30k 1K test split from HuggingFace...")
        print("  Dataset: nlphuji/flickr_1k_test_image_text_retrieval")
        
        dataset = load_dataset("nlphuji/flickr_1k_test_image_text_retrieval", split="test")
        
        self.images: Dict[str, Any] = {}  # image_id -> PIL Image
        self.captions: Dict[str, List[str]] = {}  # image_id -> list of captions
        self.image_ids: List[str] = []
        self.flickr_ids: Dict[str, str] = {}  # image_id -> flickr_id (for recall testing)
        
        for i, sample in enumerate(dataset):
            if i >= max_images:
                break
            
            # Use imgid from the dataset - it's a list like [25, 25, 25, 25, 25]
            imgid_raw = sample.get("imgid", [i])
            if isinstance(imgid_raw, list):
                flickr_id = str(imgid_raw[0])
            else:
                flickr_id = str(imgid_raw)
            
            # Use index as internal image_id
            image_id = str(i)
            self.image_ids.append(image_id)
            self.images[image_id] = sample["image"]
            self.flickr_ids[image_id] = flickr_id
            
            # Each image has 5 captions
            captions = sample.get("caption", [])
            if isinstance(captions, str):
                captions = [captions]
            self.captions[image_id] = captions
        
        print(f"  Loaded {len(self.image_ids)} images with {sum(len(c) for c in self.captions.values())} captions")
        
        # Log sample image sizes
        if self.image_ids:
            sample_sizes = []
            for img_id in self.image_ids[:5]:
                img = self.images[img_id]
                sample_sizes.append(f"{img.size[0]}x{img.size[1]}")
            print(f"  Sample image sizes: {', '.join(sample_sizes)}")
    
    def get_image_as_base64(self, image_id: str, max_size: int = 1024) -> str:
        """Convert PIL image to base64 data URI, optionally resizing."""
        img = self.images[image_id]
        
        # Resize if too large (to reduce embedding time)
        if max_size and (img.size[0] > max_size or img.size[1] > max_size):
            img = img.copy()
            img.thumbnail((max_size, max_size))
        
        # Convert to JPEG bytes
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=90)
        img_bytes = buffer.getvalue()
        
        # Encode as base64 data URI
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"
    
    def get_sample_captions(self, n: int = 5) -> List[Tuple[str, str, str]]:
        """Get sample captions for testing search. Returns (image_id, flickr_id, caption)."""
        result = []
        for image_id in self.image_ids[:n]:
            if self.captions.get(image_id):
                flickr_id = self.flickr_ids.get(image_id, image_id)
                result.append((image_id, flickr_id, self.captions[image_id][0]))
        return result


def check_service_health(api_endpoint: str) -> bool:
    """Check if the visual-search API is healthy."""
    try:
        resp = requests.get(f"{api_endpoint}/health", timeout=5)
        return resp.status_code == 200
    except Exception as e:
        print(f"  Service not healthy: {e}")
        return False


def create_pyramid_collection(
    api_endpoint: str,
    collection_name: str,
    pipeline: str = "cradio_pyramid_v4_image_search_milvus",
) -> Dict[str, Any]:
    """Create a collection with proper pyramid schema for grouping search."""
    print(f"\nCreating collection: {collection_name}")
    print(f"   Pipeline: {pipeline}")
    
    # Pyramid config with required image_id static field for grouping search
    config = {
        "index_config": {
            "index_type": "GPU_CAGRA",
            "params": {
                "intermediate_graph_degree": 64,
                "graph_degree": 32,
                "build_algo": "IVF_PQ",
                "cache_dataset_on_device": "true",
                "adapt_for_cpu": "true",
            },
            "metric_type": "IP",
        },
        "collection_config": {"properties": {"mmap.enabled": True}},
        "tags": {
            "storage-secrets": "local-env",
            "embedding_type": "cradio_pyramid",
            "dataset": "flickr30k_karpathy_1k",
        },
        "metadata_config": {
            "allow_dynamic_schema": True,
            "fields": [
                # REQUIRED for Milvus grouping search - must be static VARCHAR field
                {"name": "image_id", "dtype": "VARCHAR", "max_length": 64},
                {"name": "source_id", "dtype": "VARCHAR", "max_length": 255},
                {"name": "source_url", "dtype": "VARCHAR", "max_length": 2048},
                {"name": "pyramid_level", "dtype": "INT64"},
                {"name": "patch_row", "dtype": "INT64"},
                {"name": "patch_col", "dtype": "INT64"},
                {"name": "patch_index", "dtype": "INT64"},
                {"name": "total_patches", "dtype": "INT64"},
            ],
        },
    }
    
    payload = {
        "pipeline": pipeline,
        "name": collection_name,
        "collection_config": config["collection_config"],
        "index_config": config["index_config"],
        "tags": config["tags"],
        "metadata_config": config["metadata_config"],
    }
    
    print(f"   Metadata fields: {[f['name'] for f in payload['metadata_config']['fields']]}")
    
    try:
        resp = requests.post(
            f"{api_endpoint}/v1/collections",
            json=payload,
            timeout=30,
        )
        
        if resp.status_code == 200:
            result = resp.json()
            collection = result.get("collection", result)
            print(f"   Created collection ID: {collection.get('id')}")
            return collection
        else:
            print(f"   Failed: {resp.status_code} - {resp.text}")
            return {}
    except Exception as e:
        print(f"   Error: {e}")
        return {}


def upload_images_to_s3(
    dataset: Flickr30kDataset,
    image_ids: List[str],
    s3_bucket: str = "visual-search",
    s3_endpoint: str = "http://localstack:4566",
) -> Dict[str, str]:
    """Upload images to S3 and return mapping of ID -> presigned URL."""
    import boto3
    from botocore.config import Config
    
    print(f"\nUploading {len(image_ids)} images to S3...")
    
    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "test"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "test"),
        config=Config(signature_version="s3v4"),
    )
    
    # Create bucket if needed
    try:
        s3.head_bucket(Bucket=s3_bucket)
    except:
        s3.create_bucket(Bucket=s3_bucket)
        print(f"   Created bucket: {s3_bucket}")
    
    url_map = {}
    for i, img_id in enumerate(image_ids):
        img = dataset.images.get(img_id)
        if img is None:
            print(f"   Image not found: {img_id}")
            continue
        
        # Convert PIL image to JPEG bytes
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=90)
        img_bytes = buffer.getvalue()
        
        # Upload with flickr_id in filename for traceability
        flickr_id = dataset.flickr_ids.get(img_id, img_id)
        s3_key = f"flickr30k/{flickr_id}.jpg"
        s3.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=img_bytes,
            ContentType="image/jpeg",
        )
        
        # Generate presigned URL
        url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": s3_bucket, "Key": s3_key},
            ExpiresIn=86400,  # 24 hours
        )
        url_map[img_id] = url
        
        if (i + 1) % 50 == 0:
            print(f"   Uploaded {i + 1}/{len(image_ids)}...")
    
    print(f"   Uploaded {len(url_map)} images")
    return url_map


def ingest_images_via_ray_client(
    api_endpoint: str,
    collection_id: str,
    dataset: Flickr30kDataset,
    image_ids: List[str],
    s3_bucket: str = "visual-search",
    s3_endpoint: str = "http://localstack:4566",
    max_image_size: int = 1024,
) -> int:
    """Upload images to S3 and ingest via Ray client (like integration test)."""
    import boto3
    from botocore.config import Config
    import uuid
    
    print(f"\nIngesting {len(image_ids)} images via Ray client...")
    print(f"   Max image size: {max_image_size}px")
    
    # Initialize S3 client
    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "test"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "test"),
        config=Config(signature_version="s3v4"),
    )
    
    # Create bucket if needed
    try:
        s3.head_bucket(Bucket=s3_bucket)
    except:
        s3.create_bucket(Bucket=s3_bucket)
        print(f"   Created bucket: {s3_bucket}")
    
    # Upload images to S3
    key_prefix = f"flickr30k-{uuid.uuid4()}"
    uploaded_count = 0
    
    for i, img_id in enumerate(image_ids):
        img = dataset.images.get(img_id)
        if img is None:
            continue
        
        # Resize if needed
        if max_image_size and (img.size[0] > max_image_size or img.size[1] > max_image_size):
            img = img.copy()
            img.thumbnail((max_image_size, max_image_size))
        
        # Convert to JPEG bytes
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=90)
        img_bytes = buffer.getvalue()
        
        # Upload with flickr_id in filename
        flickr_id = dataset.flickr_ids.get(img_id, img_id)
        s3_key = f"{key_prefix}/{flickr_id}.jpg"
        s3.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=img_bytes,
            ContentType="image/jpeg",
        )
        uploaded_count += 1
        
        if (i + 1) % 20 == 0:
            print(f"   Uploaded {i + 1}/{len(image_ids)}...")
    
    s3_path = f"s3://{s3_bucket}/{key_prefix}"
    print(f"   Uploaded {uploaded_count} images to {s3_path}")
    
    # Ingest via Ray client
    print(f"\n   Ingesting via Ray client...")
    try:
        from src.visual_search.client import Client
        
        client = Client()
        
        ingest_stats = client.ingest.files(
            directory_path=s3_path,
            collection_id=collection_id,
            num_workers=1,
            batch_size=1,
            extensions=[".jpg", ".jpeg", ".png"],
            profile="default",
            timeout=300,
        )
        
        success_count = ingest_stats.get(200, 0)
        print(f"   Ingest completed: {dict(ingest_stats)}")
        return success_count
    except Exception as e:
        print(f"   Ray client error: {e}")
        return 0


def ingest_images_via_s3(
    api_endpoint: str,
    collection_id: str,
    dataset: Flickr30kDataset,
    image_ids: List[str],
    s3_bucket: str = "visual-search",
    s3_endpoint: str = "http://localstack:4566",
    max_image_size: int = 1024,
) -> int:
    """Upload images to S3 and ingest via file endpoint."""
    import boto3
    from botocore.config import Config
    import uuid
    
    print(f"\nUploading {len(image_ids)} images to S3 for ingestion...")
    
    s3 = boto3.client(
        "s3",
        endpoint_url=s3_endpoint,
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "test"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "test"),
        config=Config(signature_version="s3v4"),
    )
    
    # Create bucket if needed
    try:
        s3.head_bucket(Bucket=s3_bucket)
    except:
        s3.create_bucket(Bucket=s3_bucket)
        print(f"   Created bucket: {s3_bucket}")
    
    # Upload all images
    key_prefix = f"flickr30k-{uuid.uuid4()}"
    uploaded_count = 0
    
    for i, img_id in enumerate(image_ids):
        img = dataset.images.get(img_id)
        if img is None:
            continue
        
        # Resize if needed
        if max_image_size and (img.size[0] > max_image_size or img.size[1] > max_image_size):
            img = img.copy()
            img.thumbnail((max_image_size, max_image_size))
        
        # Convert to JPEG bytes
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=90)
        img_bytes = buffer.getvalue()
        
        # Upload with flickr_id in filename
        flickr_id = dataset.flickr_ids.get(img_id, img_id)
        s3_key = f"{key_prefix}/{flickr_id}.jpg"
        s3.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=img_bytes,
            ContentType="image/jpeg",
        )
        uploaded_count += 1
        
        if (i + 1) % 50 == 0:
            print(f"   Uploaded {i + 1}/{len(image_ids)}...")
    
    print(f"   Uploaded {uploaded_count} images to s3://{s3_bucket}/{key_prefix}/")
    
    # Now ingest via the file endpoint
    s3_path = f"s3://{s3_bucket}/{key_prefix}"
    print(f"\nIngesting from {s3_path}...")
    
    # Use direct API call for file ingestion
    ingest_payload = {
        "directory_path": s3_path,
        "extensions": [".jpg", ".jpeg", ".png"],
    }
    
    try:
        resp = requests.post(
            f"{api_endpoint}/v1/collections/{collection_id}/ingest/files",
            json=ingest_payload,
            timeout=1200,  # 20 min timeout
        )
        
        if resp.status_code == 200:
            result = resp.json()
            print(f"   Ingest response: {result}")
            return uploaded_count
        else:
            print(f"   Ingest API failed: {resp.status_code} - {resp.text[:300]}")
            
            # Fallback: try using the Ray client
            print("\n   Trying Ray client ingestion...")
            return ingest_via_ray_client(
                api_endpoint=api_endpoint,
                collection_id=collection_id,
                s3_path=s3_path,
            )
    except Exception as e:
        print(f"   Ingest error: {e}")
        return 0


def ingest_via_ray_client(
    api_endpoint: str,
    collection_id: str,
    s3_path: str,
) -> int:
    """Ingest using the Ray-based CDS client."""
    try:
        from src.visual_search.client.client import Client
        
        client = Client()
        
        # Configure profile for local testing
        os.environ.setdefault("CVDS_API_ENDPOINT", api_endpoint)
        
        ingest_stats = client.ingest.files(
            directory_path=s3_path,
            collection_id=collection_id,
            num_workers=1,
            batch_size=1,
            extensions=[".jpg", ".jpeg", ".png"],
            timeout=300,
        )
        
        success_count = ingest_stats.get(200, 0)
        print(f"   Ray client ingest: {dict(ingest_stats)}")
        return success_count
    except Exception as e:
        print(f"   Ray client error: {e}")
        return 0


def ingest_images_presigned(
    api_endpoint: str,
    collection_id: str,
    dataset: Flickr30kDataset,
    image_urls: Dict[str, str],
    batch_size: int = 5,
) -> int:
    """Ingest images using presigned URLs."""
    print(f"\nIngesting {len(image_urls)} images via presigned URLs...")
    
    total_ingested = 0
    image_ids = list(image_urls.keys())
    
    for i in range(0, len(image_ids), batch_size):
        batch_ids = image_ids[i:i + batch_size]
        
        documents = []
        for img_id in batch_ids:
            url = image_urls[img_id]
            flickr_id = dataset.flickr_ids.get(img_id, img_id)
            documents.append({
                "id": img_id,
                "content": url,
                "content_type": "image/jpeg",
                "meta": {
                    "flickr_id": flickr_id,
                    "dataset": "flickr30k_karpathy_1k",
                },
            })
        
        try:
            resp = requests.post(
                f"{api_endpoint}/v1/collections/{collection_id}/documents",
                json=documents,
                timeout=600,
            )
            
            if resp.status_code == 200:
                result = resp.json()
                count = result.get("count", len(batch_ids))
                total_ingested += count
                print(f"   Batch {i // batch_size + 1}: {count} images -> {count * 35} patches")
            else:
                print(f"   Batch failed: {resp.status_code} - {resp.text[:200]}")
        except Exception as e:
            print(f"   Batch error: {e}")
    
    print(f"\n   Total ingested: {total_ingested} images -> {total_ingested * 35} patches")
    return total_ingested


def test_grouping_search(
    api_endpoint: str,
    collection_id: str,
    query_text: str = "a dog playing in the park",
    top_k: int = 10,
) -> bool:
    """Test grouping search returns unique images."""
    print(f"\nTesting grouping search...")
    print(f"   Query: '{query_text}'")
    print(f"   top_k: {top_k}")
    
    try:
        # Use structured query format: {"query": {"text": "..."}}
        resp = requests.post(
            f"{api_endpoint}/v1/collections/{collection_id}/search",
            json={
                "query": {"text": query_text},
                "top_k": top_k,
            },
            timeout=60,
        )
        
        if resp.status_code != 200:
            print(f"   Search failed: {resp.status_code} - {resp.text[:200]}")
            return False
        
        results = resp.json()
        retrievals = results.get("retrievals", [])
        
        print(f"   Got {len(retrievals)} results")
        
        # Check for unique image_ids
        image_ids = []
        for r in retrievals:
            meta = r.get("metadata", {})
            img_id = meta.get("image_id")
            if img_id:
                image_ids.append(img_id)
        
        unique_ids = set(image_ids)
        
        print(f"   Image IDs: {len(image_ids)}, Unique: {len(unique_ids)}")
        
        if len(unique_ids) == len(image_ids) and len(image_ids) > 0:
            print(f"   All results have unique IDs - grouping search WORKS!")
            return True
        else:
            print(f"   Duplicate IDs found - grouping may not be working")
            return False
            
    except Exception as e:
        print(f"   Error: {e}")
        return False


def test_with_dataset_captions(
    api_endpoint: str,
    collection_id: str,
    dataset: Flickr30kDataset,
    n_queries: int = 5,
    top_k: int = 10,
) -> None:
    """Test search using actual captions from the dataset."""
    print(f"\nTesting search with dataset captions...")
    
    sample_captions = dataset.get_sample_captions(n_queries)
    
    correct_in_top_k = 0
    for image_id, flickr_id, caption in sample_captions:
        try:
            # Use structured query format: {"query": {"text": "..."}}
            resp = requests.post(
                f"{api_endpoint}/v1/collections/{collection_id}/search",
                json={"query": {"text": caption}, "top_k": top_k},
                timeout=60,
            )
            
            if resp.status_code == 200:
                results = resp.json()
                retrievals = results.get("retrievals", [])
                
                # Check if flickr_id is in results metadata
                # The flickr_id is embedded in the filename (e.g., "133.jpg" -> flickr_id="133")
                found = False
                rank = -1
                for idx, r in enumerate(retrievals):
                    meta = r.get("metadata", {})
                    # Check filename field (e.g., "133.jpg")
                    filename = meta.get("filename", "")
                    result_flickr_id = filename.replace(".jpg", "").replace(".jpeg", "").replace(".png", "")
                    if result_flickr_id == flickr_id:
                        found = True
                        rank = idx + 1
                        break
                
                if found:
                    correct_in_top_k += 1
                    print(f"   Caption for flickr_id={flickr_id}: found at rank {rank}")
                else:
                    print(f"   Caption for flickr_id={flickr_id}: NOT in top {top_k}")
            else:
                print(f"   Search failed for {flickr_id}")
        except Exception as e:
            print(f"   Error for {flickr_id}: {e}")
    
    recall = 100 * correct_in_top_k / len(sample_captions) if sample_captions else 0
    print(f"\n   Recall@{top_k}: {correct_in_top_k}/{len(sample_captions)} ({recall:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Ingest Flickr30k Karpathy 1K split")
    parser.add_argument("--api-endpoint", default="http://localhost:8080", help="Visual Search API endpoint")
    parser.add_argument("--upload-to-s3", action="store_true", help="Upload images to LocalStack S3 first")
    parser.add_argument("--s3-endpoint", default="http://localstack:4566", help="S3 endpoint URL")
    parser.add_argument("--limit", type=int, default=50, help="Number of images to ingest")
    parser.add_argument("--collection-name", default="flickr30k_pyramid_test", help="Collection name")
    parser.add_argument("--batch-size", type=int, default=5, help="Ingestion batch size")
    parser.add_argument("--max-image-size", type=int, default=1024, help="Max image dimension (for resizing)")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip ingestion, just test search")
    parser.add_argument("--test-captions", action="store_true", help="Test search with dataset captions")
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print("Flickr30k Karpathy 1K Ingestion Script")
    print(f"{'='*60}")
    
    # Check service health
    print(f"\nChecking service health...")
    if not check_service_health(args.api_endpoint):
        print("   Visual Search API is not healthy. Is the Docker stack running?")
        sys.exit(1)
    print("   Service is healthy")
    
    # Load dataset from HuggingFace
    dataset = Flickr30kDataset(max_images=args.limit)
    image_ids = dataset.image_ids
    
    print(f"\nUsing {len(image_ids)} images from Flickr30k Karpathy 1K split")
    
    if not args.skip_ingest:
        # Create collection
        collection = create_pyramid_collection(
            args.api_endpoint,
            args.collection_name,
        )
        
        if not collection:
            print("   Failed to create collection")
            sys.exit(1)
        
        collection_id = collection.get("id")
        
        # Ingest images via Ray client (upload to S3, then ingest)
        ingest_images_via_ray_client(
            args.api_endpoint,
            collection_id,
            dataset,
            image_ids,
            s3_bucket="flickr30k-test",
            s3_endpoint=args.s3_endpoint,
            max_image_size=args.max_image_size,
        )
        
        # Wait for indexing
        print("\nWaiting for indexing to complete...")
        time.sleep(5)
    else:
        # Find existing collection
        resp = requests.get(f"{args.api_endpoint}/v1/collections")
        collections = resp.json().get("collections", [])
        collection = next((c for c in collections if c.get("name") == args.collection_name), None)
        if not collection:
            print(f"   Collection '{args.collection_name}' not found")
            sys.exit(1)
        collection_id = collection.get("id")
    
    # Test grouping search
    test_grouping_search(
        args.api_endpoint,
        collection_id,
        query_text="a person walking a dog",
        top_k=10,
    )
    
    # Test with actual dataset captions
    if args.test_captions:
        test_with_dataset_captions(
            args.api_endpoint,
            collection_id,
            dataset,
            n_queries=10,
            top_k=10,
        )
    
    print(f"\n{'='*60}")
    print("Done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
