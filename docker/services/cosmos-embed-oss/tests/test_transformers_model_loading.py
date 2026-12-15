# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint compatibility checks for CE1's isolated Torch runtime."""

from types import SimpleNamespace

import pytest
import torch
import transformers
from src.cosmos_embed_oss import transformers_compat as compat


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_legacy_constructors_collect_and_restore_tied_checkpoint_weights(
    tmp_path, dtype, monkeypatch
):
    # Reproduce CE1's legacy constructors and check a real v5 checkpoint round trip.
    config = transformers.BertConfig(
        vocab_size=8, hidden_size=4, num_hidden_layers=1, num_attention_heads=1
    )

    class BertPreTrainedModel(transformers.PreTrainedModel):
        config_class = transformers.BertConfig
        base_model_prefix = "bert"

    class BertModel(BertPreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.embeddings = torch.nn.Module()
            self.embeddings.word_embeddings = torch.nn.Embedding(8, 4)
            self.init_weights()

        def get_input_embeddings(self):
            return self.embeddings.word_embeddings

    class BertLMHeadModel(BertPreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.bert = BertModel(config)
            self.cls = torch.nn.Module()
            self.cls.predictions = torch.nn.Module()
            self.cls.predictions.decoder = torch.nn.Linear(4, 8)
            self.cls.predictions.bias = self.cls.predictions.decoder.bias
            self.init_weights()

        def get_output_embeddings(self):
            return self.cls.predictions.decoder

    class CosmosEmbed1(transformers.PreTrainedModel):
        config_class = transformers.BertConfig

        def __init__(self, config):
            super().__init__(config)
            self.register_buffer(
                "normalization_mean",
                torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "normalization_std",
                torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1),
                persistent=False,
            )
            self.qformer = BertLMHeadModel(config)

    module = SimpleNamespace(
        BertPreTrainedModel=BertPreTrainedModel, BertLMHeadModel=BertLMHeadModel
    )
    def unexpected_hub_lookup(*args, **kwargs):
        pytest.fail("CE1 Q-Former configuration must be available offline")

    monkeypatch.setattr(
        transformers.BertConfig, "from_pretrained", unexpected_hub_lookup
    )
    compat._adapt_model_classes(CosmosEmbed1, module)
    base_config = module.BertConfig.from_pretrained("bert-base-uncased")
    assert type(base_config) is transformers.BertConfig
    assert (
        base_config.vocab_size,
        base_config.hidden_size,
        base_config.num_hidden_layers,
        base_config.num_attention_heads,
        base_config.intermediate_size,
        base_config.layer_norm_eps,
    ) == (30522, 768, 12, 12, 3072, 1e-12)
    with pytest.raises(ValueError, match="Unexpected CE1 Q-Former config"):
        module.BertConfig.from_pretrained("unexpected/model")

    first_init = CosmosEmbed1.__init__
    compat._adapt_model_classes(CosmosEmbed1, module)
    assert CosmosEmbed1.__init__ is first_init
    model = CosmosEmbed1(config).to(dtype=dtype).eval()
    for mask, expected_shape in (
        (torch.tensor([[1, 0]]), (1, 1, 1, 2)),
        (torch.tensor([[[1, 0], [0, 1]]]), (1, 1, 2, 2)),
    ):
        inverted = model.qformer.invert_attention_mask(mask)
        assert inverted.shape == expected_shape
        assert inverted.dtype == dtype
        torch.testing.assert_close(
            inverted.flatten(),
            (1 - mask.flatten()).to(dtype) * torch.finfo(dtype).min,
        )
    assert model.all_tied_weights_keys == {
        "qformer.cls.predictions.decoder.weight": "qformer.bert.embeddings.word_embeddings.weight",
        "qformer.cls.predictions.decoder.bias": "qformer.cls.predictions.bias",
    }
    model.save_pretrained(tmp_path)
    restored = CosmosEmbed1.from_pretrained(
        tmp_path, config=config, local_files_only=True, dtype=dtype
    )
    # These constants are absent from safetensors. v5 materializes them with
    # empty_like after constructing on meta, so they need an explicit init hook.
    assert "normalization_std" not in model.state_dict()
    torch.testing.assert_close(restored.normalization_mean, model.normalization_mean)
    torch.testing.assert_close(restored.normalization_std, model.normalization_std)
    assert restored.normalization_std.dtype == dtype
    pixels = torch.full((1, 8, 3, 2, 2), 0.5, dtype=dtype)
    normalized = (pixels - restored.normalization_mean) / restored.normalization_std
    assert torch.isfinite(normalized).all()
    torch.testing.assert_close(
        normalized,
        (pixels - model.normalization_mean) / model.normalization_std,
    )
    assert (
        restored.qformer.cls.predictions.decoder.weight
        is restored.qformer.bert.embeddings.word_embeddings.weight
    )
    assert (
        restored.qformer.cls.predictions.decoder.bias
        is restored.qformer.cls.predictions.bias
    )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value)
