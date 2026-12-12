# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed model profiles for the shared C-RADIO simple and pyramid graphs.

The public pipeline ID selects a profile when a collection is created. Profiles
do not permit changing an existing collection's embedding space or selecting a
model from a search request. Model identity and response validation remain in
the corresponding embedding clients.
"""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

from src.haystack.components.image.cradio_v4_contract import FINETUNED_DIM


@dataclass(frozen=True)
class CRadioProfile:
    template_id: str

    def prepare_template(self, template: str) -> str:
        return template.replace("CRADIO_V4_NIM_URI", "CRADIO_V4_FINETUNED_NIM_URI").replace(
            "CRADIO_V4_MAX_PIXELS", "CRADIO_V4_FINETUNED_MAX_PIXELS"
        )

    def bind(self, config: Dict[str, Any], context: Dict[str, str]) -> Dict[str, Any]:
        """Bind the AV model, dimension and optional local receipt to the base v4 graph."""
        config = deepcopy(config)
        manifest = context.get("CRADIO_V4_FINETUNED_MANIFEST")
        name = "Local AV-Finetuned" if manifest else "AV-Finetuned"
        config["index"]["description"] = config["index"]["description"].replace(
            "C-RADIO v4 microservice", f"C-RADIO v4 {name} model service"
        )
        pyramid = "pyramid" in self.template_id
        index_component = (
            ("pyramid_embedder", "PyramidDocumentEmbedder") if pyramid
            else ("embedder", "SimpleDocumentEmbedder")
        )
        module = "src.haystack.components.image.cradio_v4_embedder"
        for phase, store, embedders in (
            ("index", "writer", (index_component,)),
            ("query", "retriever", (("text_embedder", "TextEmbedder"), ("image_embedder", "ImageEmbedder"))),
        ):
            components = config[phase]["pipeline"]["components"]
            for key, suffix in embedders:
                embedder = components[key]
                if embedder["type"] != f"{module}.CRadioV4{suffix}":
                    raise ValueError(f"{self.template_id} requires a v4 {suffix} at {phase}.{key}")
                embedder["type"] = f"{module}.CRadioV4Finetuned{suffix}"
                if manifest:
                    embedder["init_parameters"]["manifest_path"] = manifest
            document_store = components[store]["init_parameters"]["document_store"]
            document_store["init_parameters"]["embedding_dim"] = FINETUNED_DIM
        return config


CRADIO_PROFILES = {
    f"cradio_{shape}_v4_finetuned_image_search_milvus": CRadioProfile(
        template_id=f"cradio_{shape}_v4_image_search_milvus",
    )
    for shape in ("simple", "pyramid")
}


def discover_cradio_profiles(template_ids: Iterable[str]) -> Set[str]:
    """Expose aliases only when their canonical template exists in PIPELINES_DIR."""
    names = set(template_ids)
    return names | {
        name
        for name, profile in CRADIO_PROFILES.items()
        if profile.template_id in names
    }


def resolve_cradio_template(
    pipeline_id: str, pipelines_dir: str
) -> Tuple[Path, Optional[CRadioProfile]]:
    """Respect explicit custom templates; otherwise resolve a fixed model alias."""
    path = Path(pipelines_dir) / f"{pipeline_id}.mustache"
    profile = CRADIO_PROFILES.get(pipeline_id)
    if path.is_file() or profile is None:
        return path, None
    return Path(pipelines_dir) / f"{profile.template_id}.mustache", profile
