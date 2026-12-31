from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

from vllm_hust_vspec.models import qwen2_eagle, register_models


def test_qwen2_eagle_records_target_layer_count() -> None:
    draft_config = SimpleNamespace(
        draft_vocab_size=None,
        vocab_size=151936,
    )
    vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft_config),
        ),
        model_config=SimpleNamespace(get_num_layers=lambda parallel_config: 48),
        parallel_config=SimpleNamespace(),
    )

    with (
        mock.patch.object(qwen2_eagle, "Qwen2Model", return_value=nn.Identity()),
        mock.patch.object(qwen2_eagle, "LogitsProcessor", return_value=nn.Identity()),
    ):
        model = qwen2_eagle.Qwen2ForCausalLMEagle(vllm_config=vllm_config)

    assert model.config.target_layer_count == 48
    assert model.config.draft_vocab_size == model.config.vocab_size


def test_qwen2_eagle_is_importable_through_model_registry() -> None:
    from vllm import ModelRegistry

    register_models()
    model_info = ModelRegistry._try_inspect_model_cls("EagleQwen2ForCausalLM")

    assert model_info is not None


def test_qwen2_eagle_loads_stacked_projections() -> None:
    # Avoid loading a checkpoint or initializing a distributed device group.
    model = qwen2_eagle.Qwen2Model.__new__(qwen2_eagle.Qwen2Model)
    nn.Module.__init__(model)
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = nn.Linear(1, 3)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(1, 2, bias=False)
    model.layers = nn.ModuleList([layer])
    qkv = layer.self_attn.qkv_proj
    nn.init.ones_(qkv.bias)
    shards = []

    def record(param, weight, shard_id=None):
        # Old vLLM passes the shard explicitly. New vLLM annotates the tensor.
        shards.append((param is qkv.weight, weight.item(), getattr(weight, "shard_id", shard_id)))

    qkv.weight.weight_loader = record
    layer.mlp.gate_up_proj.weight.weight_loader = record
    names = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
    ]
    loaded = model.load_weights(
        (f"layers.0.{name}.weight", torch.tensor(i)) for i, name in enumerate(names)
    )

    assert loaded == {"layers.0.self_attn.qkv_proj.weight", "layers.0.mlp.gate_up_proj.weight"}
    assert shards == [(True, 0, "q"), (True, 1, "k"), (True, 2, "v"), (False, 3, 0), (False, 4, 1)]
    assert torch.count_nonzero(qkv.bias).item() == 0
