"""Kimi-K3 bitwise train/infer invariance (``--k3-bi-invariant``) via ``k3_bi_kernels``.

The trainer forward runs the same kernels as SGLang ``BI=1`` rollout, and Megatron's native backward is
left untouched. Routed-expert BF16 weights are kept on the MXFP4 grid so the MXFP4 weights SGLang receives
dequantize back to exactly the weights the trainer computes with.
"""

import logging
from collections.abc import Sequence

from megatron.core import parallel_state as mpu
from megatron.core.utils import unwrap_model

logger = logging.getLogger(__name__)


def patch_model_for_k3_bi(model_chunks: Sequence) -> None:
    from k3_bi_kernels.megatron_patch import patch_kimi_k3_model_for_bi

    tp_group = mpu.get_tensor_model_parallel_group()
    ep_group = mpu.get_expert_model_parallel_group()
    for chunk in unwrap_model(list(model_chunks)):
        patch_kimi_k3_model_for_bi(
            chunk,
            tp_group=tp_group,
            ep_group=ep_group,
            bf16_moe_backend="bf16_tcgen05",
            backward_mode="native_megatron",
        )
    logger.info(f"k3-bi-invariant: patched {len(model_chunks)} Megatron model chunk(s) for SGLang BI=1 parity")


def fake_quant_k3_bi_experts(model_chunks: Sequence) -> int:
    """Round local routed-expert BF16 weights onto the MXFP4 grid in place; idempotent.

    Must run only when every rank holds fully gathered parameters: with the distributed optimizer each
    rank updates a flat shard whose boundaries can split an MXFP4 32-element scale group.
    """
    from k3_bi_kernels.megatron_patch import apply_mxfp4_fake_quant_to_megatron_experts

    return sum(apply_mxfp4_fake_quant_to_megatron_experts(chunk) for chunk in unwrap_model(list(model_chunks)))
