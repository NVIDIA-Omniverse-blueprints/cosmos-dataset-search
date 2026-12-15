# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the pinned C-RADIOv4-H model and its aligned SigLIP2-g text adaptor."""

import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from src.artifacts import verify_v4_runtime
from src.local_assets import CHECKPOINT_FILENAME, PCA_FILENAME
from src.profiles import AV_CHECKPOINT, AV_PCA, AV_PROFILE, get_profile
from src.utils import nvtx_range

logger = logging.getLogger(__name__)
DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models/c-radio_v4-h_half.pth.tar"


def load_pca_eigenvectors(path: Path, input_dimension: int = 1536) -> torch.Tensor:
    """Load a finite numeric PCA matrix without pickle before model execution."""
    try:
        values = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError("Cannot load the required local eigenvectors.npy") from exc
    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 2
        or values.shape[0] != input_dimension
        or values.shape[1] < 512
        or not np.issubdtype(values.dtype, np.number)
        or np.iscomplexobj(values)
    ):
        raise ValueError(f"PCA must be a numeric [{input_dimension}, >=512] matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("PCA eigenvectors must be finite in FP32")
    return torch.from_numpy(values)


@torch.no_grad()
def fold_pca_heads(adaptor, eigenvectors: torch.Tensor) -> None:
    """Fold E.T into both modality heads in FP32 before the model precision cast."""
    if (
        eigenvectors.ndim != 2
        or eigenvectors.shape[1] < 512
        or not torch.isfinite(eigenvectors).all()
    ):
        raise ValueError(
            "PCA eigenvectors must be a finite matrix with at least 512 columns"
        )
    try:
        layers = (adaptor.head_mlp.final[2], adaptor.text_model.head)
    except (AttributeError, IndexError, KeyError) as exc:
        raise ValueError("Fine-tuned SigLIP2 image and text heads are missing") from exc
    updates = []
    for layer in layers:
        weight, bias = getattr(layer, "weight", None), getattr(layer, "bias", None)
        if (
            weight is None
            or bias is None
            or weight.ndim != 2
            or bias.ndim != 1
            or weight.shape[0] != eigenvectors.shape[0]
            or bias.shape[0] != eigenvectors.shape[0]
        ):
            raise ValueError(
                "PCA input dimension must match image and text head weights and biases"
            )
        projection = eigenvectors.to(device=weight.device, dtype=torch.float32).T
        new_weight = (projection @ weight.float()).to(weight.dtype)
        new_bias = (projection @ bias.float()).to(bias.dtype)
        if not torch.isfinite(new_weight).all() or not torch.isfinite(new_bias).all():
            raise ValueError("PCA projection produced non-finite head parameters")
        updates.append((layer, new_weight, new_bias))
    for layer, weight, bias in updates:
        layer.weight.data = weight
        layer.bias.data = bias
        if hasattr(layer, "out_features"):
            layer.out_features = eigenvectors.shape[1]


class CRadioModel:
    """Offline v4 inference with pinned base and AV embedding profiles."""

    MODEL_VERSION = "c-radio_v4-h"
    EMBEDDING_DIM = 1536
    PATCH_SIZE = 16

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        default_adaptor: Optional[str] = None,
        model_version: Optional[str] = None,
    ):
        self.profile = get_profile(model_version)
        self.MODEL_VERSION = self.profile.version
        self.EMBEDDING_DIM = self.profile.embedding_dim
        self.supported_adaptors = set(self.profile.adaptors)
        self.default_adaptor = default_adaptor or self.profile.default_adaptor
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = None
        self.is_loaded = False
        self._resolve_adaptor(self.default_adaptor)
        if self.profile.local_assets:
            directory = Path(os.environ["CRADIO_V4_LOCAL_ASSETS"]).resolve()
            self.model_path = directory / CHECKPOINT_FILENAME
            if model_path and Path(model_path).resolve() != self.model_path:
                raise ValueError(
                    "Local profile checkpoint must match its staged asset receipt"
                )
            self.pca_path = directory / PCA_FILENAME
        elif self.profile.version == AV_PROFILE.version:
            root = Path(__file__).resolve().parents[1]
            self.model_path = Path(
                model_path or os.environ.get("MODEL_PATH", root / AV_CHECKPOINT)
            )
            self.pca_path = root / AV_PCA
        else:
            self.model_path = Path(
                model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
            )
            self.pca_path = None

    @property
    def available_adaptors(self) -> List[str]:
        if self.model is not None and hasattr(self.model, "adaptors"):
            return list(self.model.adaptors.keys())
        return []

    def _resolve_adaptor(self, adaptor_name: Optional[str] = None) -> str:
        name = adaptor_name or self.default_adaptor
        if name not in self.supported_adaptors:
            raise ValueError(
                f"Unsupported adaptor '{name}'. Must be one of: {self.supported_adaptors}"
            )
        if self.is_loaded and name not in self.model.adaptors:
            raise RuntimeError(
                f"Adaptor '{name}' not loaded. Available: {self.available_adaptors}"
            )
        return name

    def load(self) -> None:
        """Verify every executing/model artifact before loading from local files."""
        if self.is_loaded:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                "V4 requires verified local weights; set MODEL_PATH"
            )
        local_radio_repo = Path(
            os.environ.get("RADIO_REPO", str(Path(__file__).parent.parent / "radio"))
        )
        verify_v4_runtime(self.model_path, local_radio_repo, profile=self.profile)
        eigenvectors = load_pca_eigenvectors(self.pca_path) if self.pca_path else None
        logger.info("Loading %s on %s", self.MODEL_VERSION, self.device)
        self.model = torch.hub.load(
            str(local_radio_repo),
            "radio_model",
            version=str(self.model_path),
            adaptor_names=list(self.profile.adaptors),
            source="local",
            trust_repo=True,
        )
        if eigenvectors is not None:
            fold_pca_heads(self.model.adaptors["siglip2-g"], eigenvectors)
        dtype = torch.float16 if self.device != "cpu" else torch.float32
        self.model = self.model.to(device=self.device, dtype=dtype)
        self.model.input_conditioner.dtype = dtype
        self.model.eval()
        # V4 uses eager inference.
        self.is_loaded = True
        logger.info("Loaded adaptors: %s", self.available_adaptors)

    @torch.no_grad()
    def encode_images(
        self, images: torch.Tensor, adaptor_name: Optional[str] = None
    ) -> torch.Tensor:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        resolved = self._resolve_adaptor(adaptor_name)
        if self.profile.min_input_dimension:
            from .preprocessing import ensure_minimum_model_input

            images = ensure_minimum_model_input(
                images,
                self.profile.min_input_dimension,
                max_inference_pixels=self.profile.max_inference_pixels,
            )
        images = images.to(self.device)
        h, w = images.shape[-2:]
        if h % self.PATCH_SIZE != 0 or w % self.PATCH_SIZE != 0:
            raise ValueError(
                f"Image dimensions ({h}x{w}) must be multiples of {self.PATCH_SIZE}. "
                "This indicates a preprocessing bug."
            )
        with nvtx_range(f"CRadioModel.encode_images[{resolved}]"):
            output = self.model(images)
        if not isinstance(output, dict) or resolved not in output:
            raise RuntimeError(f"Missing required {resolved} image adaptor output")
        return self._validate_embedding(output[resolved].summary, len(images))

    @torch.no_grad()
    def encode_text(
        self, texts: List[str], adaptor_name: Optional[str] = None
    ) -> torch.Tensor:
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        resolved = self._resolve_adaptor(adaptor_name)
        adaptor = self.model.adaptors[resolved]
        with nvtx_range(f"CRadioModel.encode_text.tokenize[{resolved}]"):
            tokens = adaptor.tokenizer(texts).to(self.device)
        with nvtx_range(f"CRadioModel.encode_text.encode[{resolved}]"):
            embeddings = adaptor.encode_text(tokens)
        return self._validate_embedding(embeddings, len(texts))

    def _validate_embedding(
        self, embeddings: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        embeddings = embeddings.float()
        if self.pca_path is not None:
            if embeddings.ndim != 2 or embeddings.shape[1] < self.EMBEDDING_DIM:
                raise RuntimeError(
                    f"Expected at least {self.EMBEDDING_DIM} PCA dimensions"
                )
            # Projection can retain more components; the served space is always
            # the first 512, and its own norm must be computed after truncation.
            embeddings = embeddings[:, : self.EMBEDDING_DIM]
        if embeddings.ndim != 2 or embeddings.shape != (batch_size, self.EMBEDDING_DIM):
            raise RuntimeError(f"Expected [batch, {self.EMBEDDING_DIM}] v4 embeddings")
        norms = torch.linalg.vector_norm(embeddings, dim=-1, keepdim=True)
        if (
            not torch.isfinite(embeddings).all()
            or not torch.isfinite(norms).all()
            or (norms <= 0).any()
        ):
            raise RuntimeError("V4 produced non-finite or zero embeddings")
        return embeddings / norms

    def get_nearest_supported_resolution(
        self, height: int, width: int
    ) -> Tuple[int, int]:
        step = self.PATCH_SIZE
        return max(step, round(height / step) * step), max(
            step, round(width / step) * step
        )

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
            self.is_loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


_model_instance: Optional[CRadioModel] = None


def get_model() -> CRadioModel:
    global _model_instance
    if _model_instance is None:
        default_adaptor = os.environ.get("ADAPTOR_NAME", get_profile().default_adaptor)
        _model_instance = CRadioModel(default_adaptor=default_adaptor)
    return _model_instance
