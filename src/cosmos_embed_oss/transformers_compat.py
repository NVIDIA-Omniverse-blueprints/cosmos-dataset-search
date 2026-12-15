# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapt the checksum-pinned CE1 model's v4 interfaces to Transformers v5.

The model files remain unchanged. Adapt only the approved dynamic model classes,
not Transformers' global initialization or security checks.
"""

from __future__ import annotations

import importlib
import threading
from functools import wraps
from unittest.mock import patch

_IMPORT_LOCK = threading.Lock()


def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    """Return original head IDs and current flattened indices to retain."""
    import torch

    heads = set(heads) - set(already_pruned_heads)
    keep = torch.ones((n_heads, head_size), dtype=torch.bool)
    for head in heads:
        offset = sum(previous < head for previous in already_pruned_heads)
        keep[head - offset] = False
    return heads, torch.arange(n_heads * head_size)[keep.flatten()]


def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
    if head_mask is None:
        return [None] * num_hidden_layers
    if head_mask.dim() == 1:
        head_mask = head_mask[None, None, :, None, None].expand(
            num_hidden_layers, -1, -1, -1, -1
        )
    elif head_mask.dim() == 2:
        head_mask = head_mask[:, None, :, None, None]
    if head_mask.dim() != 5:
        raise ValueError("CE1 head mask must have one, two or five dimensions")
    head_mask = head_mask.to(dtype=self.dtype)
    return head_mask.unsqueeze(-1) if is_attention_chunked else head_mask


def _invert_attention_mask(self, encoder_attention_mask):
    import torch

    if encoder_attention_mask.dim() == 2:
        encoder_attention_mask = encoder_attention_mask[:, None, None, :]
    elif encoder_attention_mask.dim() == 3:
        encoder_attention_mask = encoder_attention_mask[:, None, :, :]
    else:
        raise ValueError("CE1 encoder attention mask must have two or three dimensions")
    mask = encoder_attention_mask.to(dtype=self.dtype)
    return (1.0 - mask) * torch.finfo(self.dtype).min


def _adapt_model_classes(model_class, qformer_module):
    """Install v5 lifecycle/mask adapters only on CE1's own model classes."""
    from transformers import BertConfig, PreTrainedModel

    bert_base = qformer_module.BertPreTrainedModel
    if getattr(bert_base, "_cvds_v5_compat", False):
        return model_class

    class LocalQFormerConfig(BertConfig):
        @classmethod
        def from_pretrained(cls, model_id):
            if model_id != "bert-base-uncased":
                raise ValueError(f"Unexpected CE1 Q-Former config: {model_id!r}")
            # The pinned checkpoint constructs its Q-Former with the original
            # BERT base architecture and then applies its own settings and weights.
            # Construct the config locally so a cold pod needs no Hub access.
            return BertConfig(
                vocab_size=30522,
                hidden_size=768,
                num_hidden_layers=12,
                num_attention_heads=12,
                intermediate_size=3072,
                hidden_act="gelu",
                hidden_dropout_prob=0.1,
                attention_probs_dropout_prob=0.1,
                max_position_embeddings=512,
                type_vocab_size=2,
                initializer_range=0.02,
                layer_norm_eps=1e-12,
                pad_token_id=0,
                position_embedding_type="absolute",
            )

    qformer_module.BertConfig = LocalQFormerConfig

    def init_weights(self):
        # CE1's legacy constructors call init_weights directly. In v5,
        # post_init must first collect weight ties and other model metadata.
        if not hasattr(self, "all_tied_weights_keys"):
            return self.post_init()
        return PreTrainedModel.init_weights(self)

    bert_base.init_weights = init_weights
    bert_base.get_head_mask = _get_head_mask
    bert_base.invert_attention_mask = _invert_attention_mask
    # v4 inferred these aliases from get_input/output_embeddings; v5 requires
    # an explicit target-to-source mapping, including the shared output bias.
    qformer_module.BertLMHeadModel._tied_weights_keys = {
        "cls.predictions.decoder.weight": "bert.embeddings.word_embeddings.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }
    original_init_weights = model_class._init_weights

    def init_model_weights(self, module):
        original_init_weights(self, module)
        if module is self:
            # v5 constructs on meta and materializes non-persistent buffers
            # with empty_like. CE1's constructor constants are not checkpoint
            # weights, so restore them through the normal initialization hook.
            from transformers import initialization as init

            for name, values in (
                ("normalization_mean", (0.485, 0.456, 0.406)),
                ("normalization_std", (0.229, 0.224, 0.225)),
            ):
                buffer = getattr(module, name)
                init.copy_(buffer, buffer.new_tensor(values).view(1, 1, 3, 1, 1))

    model_class._init_weights = init_model_weights
    original_init = model_class.__init__

    @wraps(original_init)
    def model_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.post_init()

    model_class.__init__ = model_init
    bert_base._cvds_v5_compat = True
    return model_class


def prepare_model_class(model_dir):
    """Load and adapt CE1 code only AFTER verify_model_snapshot succeeds."""
    import transformers.pytorch_utils as pytorch_utils
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    with _IMPORT_LOCK:
        # The pinned Q-Former imports this removed symbol at module load time.
        # Keep the compatibility export scoped to that import; the model binds
        # the helper locally, and the Transformers module is restored afterward.
        with patch.object(
            pytorch_utils,
            "find_pruneable_heads_and_indices",
            find_pruneable_heads_and_indices,
            create=True,
        ):
            model_class = get_class_from_dynamic_module(
                "modeling_embed1.CosmosEmbed1", model_dir, local_files_only=True
            )
        package = model_class.__module__.rsplit(".", 1)[0]
        qformer_module = importlib.import_module(f"{package}.modeling_qformer")
        return _adapt_model_classes(model_class, qformer_module)
