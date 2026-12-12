# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
FastAPI Application for C-RADIO v4.

Provides OpenAI-compatible embeddings API with:
- query: Single image with pyramidal patching (per-level batched inference)
- bulk_text: Multiple text strings batched together
- bulk_image: Multiple same-size images with per-level batched inference
"""

import base64
import logging
import time
from contextlib import asynccontextmanager, nullcontext
from typing import Dict, List, Tuple

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.utils import nvtx_range

from . import __version__
from .data_models import (
    Embedding,
    EmbeddingsRequest,
    EmbeddingsResponse,
    EncodingFormat,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelCard,
    ModelsResponse,
    RequestType,
    Usage,
)
from .errors import (
    CRadioError,
    ImageDecodeError,
    ImageSizeMismatchError,
    InferenceError,
    ModelNotLoadedError,
)
from .model import CRadioModel, get_model
from .preprocessing import (
    create_bulk_pyramid_batches,
    create_pyramid_patches_batched,
    decode_base64_to_tensor,
    decode_base64_uris,
    decode_bytes_to_tensor,
    preprocess_tensor,
    preprocess_tensors_batch,
)
from .profiles import get_profile

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("cradio.inference")

# Global model instance
model: CRadioModel = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan for model loading/unloading."""
    global model
    logger.info("[STARTUP] Starting C-RADIO v4...")
    model = get_model()
    model.load()
    logger.info("[STARTUP] Model loaded successfully")
    yield
    if model is not None:
        model.unload()
    logger.info("[SHUTDOWN] C-RADIO v4 stopped")


app = FastAPI(
    title="C-RADIO v4",
    description="NVIDIA Inference Microservice for C-RADIO Vision Foundation Models",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Error handler for CRadioError
@app.exception_handler(CRadioError)
async def cradio_error_handler(request: Request, exc: CRadioError):
    logger.error(
        f"[ERROR] {exc.code.value}: {exc.message}",
        extra={"code": exc.code.value, "details": exc.details},
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=ErrorDetail(
                code=exc.code.value, message=exc.message, details=exc.details
            )
        ).model_dump(),
    )


def encode_embedding(embedding: np.ndarray, format: EncodingFormat) -> list | str:
    """Encode embedding to requested format."""
    if format == EncodingFormat.base64:
        return base64.b64encode(embedding.astype(np.float32).tobytes()).decode("utf-8")
    return embedding.tolist()


def model_autocast():
    """Use CUDA mixed precision only when the loaded model runs on CUDA."""
    if torch.device(model.device).type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


async def process_query_image(
    image_data: str,
    pyramid: List[List[int]],
    max_pixels: int,
    encoding_format: EncodingFormat,
    adaptor_name: str = None,
) -> Tuple[List[Embedding], Usage]:
    """Process single image query with pyramidal patching.

    Creates batched tensors per pyramid level for efficient inference.
    """
    logger.info(
        f"[QUERY] Processing image with {len(pyramid)} pyramid levels, adaptor={adaptor_name or 'default'}"
    )
    start = time.time()

    try:
        img_tensor = decode_base64_to_tensor(image_data, device=model.device)
    except CRadioError:
        raise
    except Exception as exc:
        logger.exception("[QUERY] Failed to decode image")
        raise ImageDecodeError(f"Failed to decode query image: {exc}") from exc
    img_tensor = preprocess_tensor(img_tensor, max_pixels=max_pixels)
    logger.debug(f"[QUERY] Preprocessed: {img_tensor.shape}")

    # Create batched patches per level
    patches_by_level, meta_by_level = create_pyramid_patches_batched(
        img_tensor, pyramid, max_pixels=max_pixels
    )

    results = []
    usage = Usage(num_images=1, num_patches=0)

    # Process each level as a batch
    for level_idx in sorted(patches_by_level.keys()):
        batch = patches_by_level[level_idx]
        level_meta = meta_by_level[level_idx]
        logger.info(f"[QUERY] Level {level_idx}: inferring batch of {batch.shape[0]}")

        try:
            with nvtx_range(
                f"process_query_image[batch={batch.shape[0]},level={level_idx}]"
            ):
                with (
                    torch.inference_mode(),
                    model_autocast(),
                ):
                    embeddings = model.encode_images(batch, adaptor_name=adaptor_name)
                    usage.num_patches += batch.shape[0]
                    embeddings_np = embeddings.cpu().numpy()
        except CRadioError:
            raise
        except Exception as e:
            logger.exception(f"[QUERY] Inference failed at level {level_idx}")
            raise InferenceError(
                str(e), {"level": level_idx, "batch_size": batch.shape[0]}
            )

        for emb, meta in zip(embeddings_np, level_meta):
            meta["image_index"] = 0
            results.append(
                Embedding(
                    index=len(results),
                    embedding=encode_embedding(emb, encoding_format),
                    patch_metadata=meta,
                )
            )

    elapsed = time.time() - start
    logger.info(f"[QUERY] Complete: {len(results)} embeddings in {elapsed:.2f}s")
    return results, usage


async def process_bulk_image(
    image_data_list: List[str],
    pyramid: List[List[int]],
    max_pixels: int,
    encoding_format: EncodingFormat,
    adaptor_name: str = None,
) -> Tuple[List[Embedding], Usage]:
    """Process bulk images with pyramidal patching.

    All images must have the same dimensions. Batches all patches per level.
    """
    logger.info(
        f"[BULK_IMAGE] Processing {len(image_data_list)} images with {len(pyramid)} levels, adaptor={adaptor_name or 'default'}"
    )
    start = time.time()

    # Decode all images
    try:
        image_bytes_list = decode_base64_uris(image_data_list)
        # Batch decode bytes for all images simultaneously
        raw_tensors = decode_bytes_to_tensor(image_bytes_list, device=model.device)
    except CRadioError:
        raise
    except Exception as e:
        logger.exception(f"[BULK_IMAGE] Failed to decode image: {e}")
        raise ImageDecodeError(f"Failed to decode batch images: {str(e)}")

    tensors, _, processed_sizes = preprocess_tensors_batch(
        raw_tensors, max_pixels=max_pixels
    )

    # Validate all same size
    sizes = set(processed_sizes)
    if len(sizes) > 1:
        logger.error(f"[BULK_IMAGE] Size mismatch: {sizes}")
        raise ImageSizeMismatchError([list(s) for s in sizes])

    logger.info(f"[BULK_IMAGE] All images: {processed_sizes[0]}")

    # Create mega-batches per level
    patches_by_level, meta_by_level = create_bulk_pyramid_batches(
        tensors, pyramid, max_pixels=max_pixels
    )

    results = []
    usage = Usage(num_images=len(image_data_list), num_patches=0)

    # Process each level as a mega-batch
    for level_idx in sorted(patches_by_level.keys()):
        batch = patches_by_level[level_idx]
        level_meta = meta_by_level[level_idx]
        logger.info(
            f"[BULK_IMAGE] Level {level_idx}: inferring mega-batch of {batch.shape[0]}"
        )

        with nvtx_range(
            f"process_bulk_image[batch={batch.shape[0]},level={level_idx}]"
        ):
            try:
                with (
                    torch.inference_mode(),
                    model_autocast(),
                ):
                    embeddings = model.encode_images(batch, adaptor_name=adaptor_name)
                    usage.num_patches += batch.shape[0]
                    embeddings_np = embeddings.cpu().numpy()
            except CRadioError:
                raise
            except Exception as e:
                logger.exception(f"[BULK_IMAGE] Inference failed at level {level_idx}")
                raise InferenceError(
                    str(e), {"level": level_idx, "batch_size": batch.shape[0]}
                )

        for emb, meta in zip(embeddings_np, level_meta):
            results.append(
                Embedding(
                    index=len(results),
                    embedding=encode_embedding(emb, encoding_format),
                    patch_metadata=meta,
                )
            )

    elapsed = time.time() - start
    logger.info(f"[BULK_IMAGE] Complete: {len(results)} embeddings in {elapsed:.2f}s")
    return results, usage


async def process_bulk_text(
    texts: List[str],
    encoding_format: EncodingFormat,
    adaptor_name: str = None,
) -> Tuple[List[Embedding], Usage]:
    """Process multiple text strings."""
    logger.info(
        f"[BULK_TEXT] Processing {len(texts)} texts, adaptor={adaptor_name or 'default'}"
    )
    start = time.time()

    try:
        with torch.inference_mode(), model_autocast():
            embeddings = model.encode_text(texts, adaptor_name=adaptor_name)
    except CRadioError:
        raise
    except Exception as e:
        logger.exception("[BULK_TEXT] Inference failed")
        raise InferenceError(str(e), {"num_texts": len(texts)})

    embeddings_np = embeddings.cpu().numpy()

    results = []
    usage = Usage(prompt_tokens=sum(len(t.split()) for t in texts))
    usage.total_tokens = usage.prompt_tokens

    for i, emb in enumerate(embeddings_np):
        results.append(
            Embedding(
                index=i,
                embedding=encode_embedding(emb, encoding_format),
            )
        )

    elapsed = time.time() - start
    logger.info(f"[BULK_TEXT] Complete: {len(results)} embeddings in {elapsed:.2f}s")
    return results, usage


@app.post("/v1/embeddings")
async def create_embeddings(request: EmbeddingsRequest) -> Response:
    """Create embeddings for text or images."""
    if model is None or not model.is_loaded:
        raise ModelNotLoadedError()

    if request.model != model.profile.model_id:
        raise HTTPException(
            status_code=400, detail=f"This service serves {model.profile.model_id}"
        )
    start_time = time.time()
    adaptor_name = request.adaptor.value if request.adaptor else None
    try:
        model._resolve_adaptor(adaptor_name)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info(
        f"[REQUEST] type={request.request_type.value}, adaptor={adaptor_name or 'default'}, pyramid={request.pyramid}, max_pixels={request.max_pixels}"
    )

    inputs = request.input if isinstance(request.input, list) else [request.input]

    # Check input types - use all() for strict validation
    all_images = all(inp.startswith("data:image/") for inp in inputs)
    any_images = any(inp.startswith("data:image/") for inp in inputs)
    has_mixed = any_images and not all_images

    # Reject mixed inputs early with clear error
    if has_mixed:
        logger.warning("[REQUEST] Mixed text and image inputs detected")
        raise HTTPException(
            status_code=400,
            detail="Mixed text and image inputs not supported. Use all images or all text.",
        )

    try:
        if request.request_type == RequestType.query:
            # Query type only accepts a single input - reject multiple inputs explicitly
            if len(inputs) > 1:
                logger.warning(
                    f"[REQUEST] query type received {len(inputs)} inputs, rejecting"
                )
                raise HTTPException(
                    status_code=400,
                    detail=f"query request type accepts only a single input, got {len(inputs)}. Use bulk_image or bulk_text for multiple inputs.",
                )

            if all_images:
                pyramid = request.pyramid or [[1, 1]]
                results, usage = await process_query_image(
                    inputs[0],
                    pyramid,
                    request.max_pixels,
                    request.encoding_format,
                    adaptor_name=adaptor_name,
                )
            else:
                # Single text
                results, usage = await process_bulk_text(
                    inputs, request.encoding_format, adaptor_name=adaptor_name
                )

        elif request.request_type == RequestType.bulk_image:
            if not all_images:
                raise HTTPException(
                    status_code=400, detail="bulk_image requires image inputs"
                )
            pyramid = request.pyramid or [[1, 1]]
            results, usage = await process_bulk_image(
                inputs,
                pyramid,
                request.max_pixels,
                request.encoding_format,
                adaptor_name=adaptor_name,
            )

        elif request.request_type == RequestType.bulk_text:
            if any_images:
                raise HTTPException(
                    status_code=400, detail="bulk_text requires text inputs"
                )
            results, usage = await process_bulk_text(
                inputs, request.encoding_format, adaptor_name=adaptor_name
            )

        else:
            raise HTTPException(
                status_code=400, detail=f"Unknown request type: {request.request_type}"
            )

    except CRadioError:
        raise
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[ERROR] Unexpected: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    elapsed = time.time() - start_time
    logger.info(f"[RESPONSE] {len(results)} embeddings in {elapsed:.2f}s")

    response_data = EmbeddingsResponse(
        data=results,
        model=model.profile.model_id,
        usage=usage,
        adaptor=model.default_adaptor,
        model_revision=model.profile.model_revision,
        text_model_revision=model.profile.text_model_revision,
        embedding_dim=model.EMBEDDING_DIM,
    )
    return Response(
        content=response_data.model_dump_json(), media_type="application/json"
    )


# Health endpoints
@app.get("/v1/health/live", response_model=HealthResponse)
async def health_live() -> HealthResponse:
    return HealthResponse(status="ok", message="Service is running")


@app.get("/v1/health/ready", response_model=HealthResponse)
async def health_ready() -> HealthResponse:
    if model is None or not model.is_loaded:
        raise HTTPException(status_code=503, detail="Model not ready")
    return HealthResponse(status="ok", message="Model is ready")


@app.get("/health")
async def health() -> dict:
    return {"status": "healthy"}


# Model info endpoints
@app.get("/v1/models", response_model=ModelsResponse)
async def list_models() -> ModelsResponse:
    return ModelsResponse(
        data=[
            ModelCard(
                id=(model.profile if model else get_profile()).model_id,
                owned_by="nvidia",
            )
        ]
    )


@app.get("/v1/models/{model_id:path}")
async def get_model_info(model_id: str) -> ModelCard:
    if model_id != (model.profile if model else get_profile()).model_id:
        raise HTTPException(status_code=404, detail="Model not found")
    return ModelCard(
        id=(model.profile if model else get_profile()).model_id, owned_by="nvidia"
    )


@app.get("/v1/metadata")
async def get_metadata() -> dict:
    available = model.available_adaptors if model and model.is_loaded else []
    profile = model.profile if model else get_profile()
    default = model.default_adaptor if model else profile.default_adaptor
    return {
        "object": "metadata",
        "version": __version__,
        "model": profile.model_id,
        "model_version": profile.version,
        "embedding_dim": profile.embedding_dim,
        "patch_size": CRadioModel.PATCH_SIZE,
        "capabilities": ["image_embedding", "text_embedding", "pyramidal_patching"],
        "request_types": ["query", "bulk_text", "bulk_image"],
        "adaptors": available,
        "default_adaptor": default,
        "runtime": (
            str(model.device)
            if model
            else (
                f"cuda:{torch.cuda.current_device()}"
                if torch.cuda.is_available()
                else "cpu"
            )
        ),
        "model_revision": profile.model_revision,
        "radio_revision": profile.radio_revision,
        "text_model_revision": profile.text_model_revision,
        "normalized": profile.normalized,
    }
