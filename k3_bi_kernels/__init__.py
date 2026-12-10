"""Kimi-K3 Zero-Mismatch Batch-Invariant, TP/EP-Invariant, & Training-Exact Kernels."""

import os

# Prefer system CUDA toolkit (matching torch+cu130) over newer pip nvidia-cuda-nvcc shims
if "CUDA_HOME" not in os.environ and os.path.exists("/usr/local/cuda/bin/nvcc"):
    os.environ["CUDA_HOME"] = "/usr/local/cuda"

from k3_bi_kernels.bi_gemm import (
    bi_linear,
    bi_router,
    chunk_partial,
    chunk_partials_batched,
    chunks,
    linear_f32,
    ordered_sum,
    plan,
    split_count,
)
from k3_bi_kernels.kda_cfbi import (
    KdaCfbiAuxPool,
    kda_cfbi_decode_slots,
    kda_cfbi_prefill_varlen,
)
from k3_bi_kernels.moe_bf16 import (
    Bf16ExpertPtrs,
    pack_bf16_expert_ptrs,
    run_bf16_moe,
    run_bf16_moe_a2a,
    run_bf16_moe_autograd,
)
from k3_bi_kernels.moe_fi_w4a16 import (
    W4A16PackedExperts,
    repack_bf16_experts_for_fi_w4a16,
    repack_mxfp4_for_fi_w4a16,
    run_w4a16_moe,
    run_w4a16_moe_from_bf16,
)
from k3_bi_kernels.ops import (
    bi_absorbed_mla,
    bi_attn_res_aggregate,
    bi_bmm,
    bi_kda_cfbi_varlen_autograd,
    bi_kda_conv1d_step_fp32,
    bi_kda_short_conv_varlen,
    bi_kda_short_conv_varlen_autograd,
    bi_log_softmax,
    bi_moe_router,
    bi_rmsnorm,
    bi_rmsnorm_gated,
    bi_situ_and_mul,
)
from k3_bi_kernels.tree_reduce import K31TpOrdered, K31TreeAllReduce

__all__ = [
    "Bf16ExpertPtrs",
    "K31TpOrdered",
    "K31TreeAllReduce",
    "KdaCfbiAuxPool",
    "W4A16PackedExperts",
    "bi_absorbed_mla",
    "bi_attn_res_aggregate",
    "bi_bmm",
    "bi_kda_cfbi_varlen_autograd",
    "bi_kda_conv1d_step_fp32",
    "bi_kda_short_conv_varlen",
    "bi_kda_short_conv_varlen_autograd",
    "bi_linear",
    "bi_log_softmax",
    "bi_moe_router",
    "bi_rmsnorm",
    "bi_rmsnorm_gated",
    "bi_router",
    "bi_situ_and_mul",
    "chunk_partial",
    "chunk_partials_batched",
    "chunks",
    "kda_cfbi_decode_slots",
    "kda_cfbi_prefill_varlen",
    "linear_f32",
    "ordered_sum",
    "pack_bf16_expert_ptrs",
    "plan",
    "repack_bf16_experts_for_fi_w4a16",
    "repack_mxfp4_for_fi_w4a16",
    "run_bf16_moe",
    "run_bf16_moe_a2a",
    "run_bf16_moe_autograd",
    "run_w4a16_moe",
    "run_w4a16_moe_from_bf16",
    "split_count",
]
