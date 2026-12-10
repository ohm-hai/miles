from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.utils.arguments import _validate_k3_bi_invariant_megatron_args


def _megatron_args(**overrides):
    return Namespace(
        **(
            {
                "tensor_model_parallel_size": 8,
                "context_parallel_size": 1,
                "expert_tensor_parallel_size": 1,
                "cuda_graph_impl": "none",
                "fp16": False,
                "use_precision_aware_optimizer": False,
                "main_params_dtype": torch.float32,
                "fp8_param_gather": False,
                "lora_rank": 0,
                "lora_adapter_path": None,
            }
            | overrides
        )
    )


_KIMI_K3 = SimpleNamespace(model_type="kimi_k3")


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_k3_bi_invariant_accepts_the_validated_megatron_layouts(tp):
    _validate_k3_bi_invariant_megatron_args(_megatron_args(tensor_model_parallel_size=tp), _KIMI_K3)


def test_k3_bi_invariant_accepts_fp32_masters_of_a_precision_aware_optimizer():
    _validate_k3_bi_invariant_megatron_args(_megatron_args(use_precision_aware_optimizer=True), _KIMI_K3)


@pytest.mark.parametrize(
    ("overrides", "model_type", "message"),
    [
        ({}, "deepseek_v4", "supports model type 'kimi_k3'"),
        ({"tensor_model_parallel_size": 16}, "kimi_k3", "--tensor-model-parallel-size in"),
        ({"context_parallel_size": 2}, "kimi_k3", "context parallelism"),
        ({"expert_tensor_parallel_size": 2}, "kimi_k3", "--expert-tensor-parallel-size 1"),
        ({"expert_tensor_parallel_size": None}, "kimi_k3", "--expert-tensor-parallel-size 1"),
        ({"cuda_graph_impl": "local"}, "kimi_k3", "CUDA graphs"),
        ({"enable_cuda_graph": True}, "kimi_k3", "CUDA graphs"),
        ({"fp16": True}, "kimi_k3", "bf16 training"),
        (
            {"use_precision_aware_optimizer": True, "main_params_dtype": torch.float16},
            "kimi_k3",
            "--main-params-dtype fp32",
        ),
        ({"fp8_param_gather": True}, "kimi_k3", "FP8 primary weights"),
        ({"lora_rank": 8}, "kimi_k3", "LoRA"),
    ],
    ids=[
        "other-model",
        "tp16",
        "context-parallel",
        "expert-tp",
        "expert-tp-defaults-to-tp",
        "cuda-graph",
        "legacy-cuda-graph",
        "fp16",
        "fp16-masters",
        "fp8-primary-weights",
        "lora",
    ],
)
def test_k3_bi_invariant_rejects_unvalidated_megatron_configs(overrides, model_type, message):
    with pytest.raises(ValueError, match=message):
        _validate_k3_bi_invariant_megatron_args(_megatron_args(**overrides), SimpleNamespace(model_type=model_type))
