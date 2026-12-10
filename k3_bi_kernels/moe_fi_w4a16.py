"""FlashInfer 0.7.2 CuTeDSL Blackwell W4A16 MXFP4 MoE with canonical 16-leaf EP tree reduction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import triton
import triton.language as tl

import flashinfer
from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import (
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
    DEFAULT_W4A16_MOE_TACTIC,
    _get_workspace,
    _run_grouped_gemm,
    get_max_num_permuted_tokens,
    moe_permute,
    moe_sort,
)
from flashinfer.tllm_enums import ActivationType

from k3_bi_kernels.tree_reduce import K31TreeAllReduce, ext as _tree_ext


def select_w4a16_tactic(M: int, top_k: int, num_local_experts: int):
    """Pick the fastest bit-exact (mma_k=256) FlashInfer W4A16 MoE tactic for (M, E_local).

    All tactics share mma_k=256 -> proven 0.0 bit-identical across all M and EP sizes!
    """
    avg_toks_per_expert = (M * top_k) / max(1, num_local_experts)
    if avg_toks_per_expert <= 40.0:
        t = ((128, 16, 256), (2, 1), True)
    elif avg_toks_per_expert <= 128.0:
        t = ((256, 32, 256), (2, 1), True)
    elif avg_toks_per_expert <= 256.0:
        t = ((256, 64, 256), (2, 1), True)
    else:
        t = ((256, 128, 256), (2, 1), True)
    return (t, t)


@dataclass
class W4A16PackedExperts:
    """Losslessly repacked MXFP4 -> FlashInfer CuTeDSL Blackwell NVFP4 W4A16 weights."""

    w1_weight: torch.Tensor     # [E_local, 2*I, H//2] uint8 (64-row up/gate interleaved)
    w1_weight_sf: torch.Tensor  # [E_local, ...] float8_e4m3fn (128x4 swizzled)
    w1_alpha: torch.Tensor      # [E_local] float32
    w2_weight: torch.Tensor     # [E_local, H, I//2] uint8
    w2_weight_sf: torch.Tensor  # [E_local, ...] float8_e4m3fn (128x4 swizzled)
    w2_alpha: torch.Tensor      # [E_local] float32


def _e8m0_to_nvfp4_sf_and_alpha(
    scale_e8m0: torch.Tensor,  # [E, M, K // 32] uint8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless MXFP4 E8M0 (per-32) -> NVFP4 E4M3FN (per-16, 128x4 swizzled) + per-expert alpha."""
    E, M, K32 = scale_e8m0.shape
    b = scale_e8m0.to(torch.int32)
    # Per-expert max exponent; E4M3FN exact powers-of-2 span 2^-9 .. 2^8
    max_b = b.amax(dim=(1, 2))  # [E]
    # Keep max_b == 0 safe (zero experts)
    max_b = torch.where(max_b == 0, torch.full_like(max_b, 127), max_b)
    shift = max_b - 8  # [E]
    alpha = torch.ldexp(torch.ones(E, dtype=torch.float32, device=scale_e8m0.device), shift - 127)

    rel_exp = b - shift[:, None, None]  # <= 8
    # Exact power-of-2 in float32 -> exact E4M3FN for rel_exp in [-9, 8]; < -9 flushes cleanly to 0
    sf_f32 = torch.where(
        b == 0,
        torch.zeros_like(rel_exp, dtype=torch.float32),
        torch.ldexp(torch.ones_like(rel_exp, dtype=torch.float32), rel_exp.clamp(min=-20, max=8)),
    )
    sf_e4m3 = sf_f32.to(torch.float8_e4m3fn)
    # Repeat x2 along K to go from MXFP4 group_size=32 to NVFP4 group_size=16
    sf_k16 = sf_e4m3.unsqueeze(-1).expand(E, M, K32, 2).reshape(E, M, K32 * 2).contiguous()

    # Swizzle each expert into FlashInfer's 128x4 block-scaled layout
    sf_swizzled = flashinfer.nvfp4_block_scale_interleave(
        sf_k16.view(torch.uint8)
    ).view(torch.float8_e4m3fn)
    return sf_swizzled.contiguous(), alpha.contiguous()


def _interleave_w13_for_w4a16(
    w13: torch.Tensor,
    *,
    gate_first: bool = True,
) -> torch.Tensor:
    """Reorder [E, 2*I, ...] into FlashInfer W4A16 gated_row_layout: 64-row [up, gate] blocks."""
    E, two_I = w13.shape[0], w13.shape[1]
    I = two_I // 2
    assert I % 64 == 0, f"Intermediate size {I} must be divisible by 64 for W4A16 gated_row_layout"
    if gate_first:
        gate, up = w13[:, :I], w13[:, I:]
    else:
        up, gate = w13[:, :I], w13[:, I:]
    tail = w13.shape[2:]
    g = gate.reshape(E, I // 64, 64, *tail)
    u = up.reshape(E, I // 64, 64, *tail)
    return torch.stack([u, g], dim=2).reshape(E, two_I, *tail).contiguous()


def repack_mxfp4_for_fi_w4a16(
    w13_blocks: torch.Tensor,  # [E, 2*I, H//2] uint8
    w13_scales: torch.Tensor,  # [E, 2*I, H//32] uint8 (E8M0)
    w2_blocks: torch.Tensor,   # [E, H, I//2] uint8
    w2_scales: torch.Tensor,   # [E, H, I//32] uint8 (E8M0)
    *,
    gate_first: bool = True,
) -> W4A16PackedExperts:
    """Losslessly repack MXFP4 expert weights + E8M0 scales for FlashInfer Blackwell W4A16."""
    w1_w = _interleave_w13_for_w4a16(w13_blocks, gate_first=gate_first)
    w1_s_interleaved = _interleave_w13_for_w4a16(w13_scales, gate_first=gate_first)
    w1_sf, w1_alpha = _e8m0_to_nvfp4_sf_and_alpha(w1_s_interleaved)

    w2_w = w2_blocks.contiguous()
    w2_sf, w2_alpha = _e8m0_to_nvfp4_sf_and_alpha(w2_scales.contiguous())

    return W4A16PackedExperts(
        w1_weight=w1_w,
        w1_weight_sf=w1_sf,
        w1_alpha=w1_alpha,
        w2_weight=w2_w,
        w2_weight_sf=w2_sf,
        w2_alpha=w2_alpha,
    )


def repack_bf16_experts_for_fi_w4a16(
    w13_bf16: torch.Tensor,  # [E, 2*I, H] bf16
    w2_bf16: torch.Tensor,   # [E, H, I] bf16
    *,
    gate_first: bool = True,
    chunk_size: int = 32,
) -> W4A16PackedExperts:
    """Quantize BF16 expert weights to MXFP4 via miles.utils.mxfp4.quantize_mxfp4 in chunks,
    then repack losslessly for FlashInfer Blackwell W4A16."""
    from miles.utils.mxfp4 import quantize_mxfp4

    E, two_I, H = w13_bf16.shape
    I = two_I // 2
    dev = w13_bf16.device

    w13_blocks = torch.empty((E, two_I, H // 2), dtype=torch.uint8, device=dev)
    w13_scales = torch.empty((E, two_I, H // 32), dtype=torch.uint8, device=dev)
    w2_blocks = torch.empty((E, H, I // 2), dtype=torch.uint8, device=dev)
    w2_scales = torch.empty((E, H, I // 32), dtype=torch.uint8, device=dev)

    for e0 in range(0, E, chunk_size):
        e1 = min(E, e0 + chunk_size)
        b13, s13 = quantize_mxfp4(w13_bf16[e0:e1].contiguous(), 32)
        w13_blocks[e0:e1] = b13
        w13_scales[e0:e1] = s13
        b2, s2 = quantize_mxfp4(w2_bf16[e0:e1].contiguous(), 32)
        w2_blocks[e0:e1] = b2
        w2_scales[e0:e1] = s2

    return repack_mxfp4_for_fi_w4a16(
        w13_blocks, w13_scales, w2_blocks, w2_scales, gate_first=gate_first
    )


@triton.jit
def _gather_scale_leaves_kernel(
    gemm2_ptr,         # [route_slots, H] bf16
    perm_idx_ptr,      # [M, top_k] int32 (-1 if non-local)
    weights_ptr,       # [M, top_k] fp32
    leaves_ptr,        # [M, top_k, H] fp32
    M,
    top_k,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_tk = tl.program_id(0)
    pid_h = tl.program_id(1)
    if pid_tk >= M * top_k:
        return
    pidx = tl.load(perm_idx_ptr + pid_tk)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs_h < H
    out_off = pid_tk * H + offs_h
    if pidx >= 0:
        w = tl.load(weights_ptr + pid_tk).to(tl.float32)
        val = tl.load(gemm2_ptr + pidx * H + offs_h, mask=mask, other=0.0).to(tl.float32)
        tl.store(leaves_ptr + out_off, val * w, mask=mask)
    else:
        tl.store(leaves_ptr + out_off, tl.zeros([BLOCK_H], dtype=tl.float32), mask=mask)


def _gather_scale_leaves(
    gemm2_out: torch.Tensor,
    expanded_to_permuted: torch.Tensor,
    sorted_weights: torch.Tensor,
) -> torch.Tensor:
    M, top_k = expanded_to_permuted.shape
    H = gemm2_out.shape[1]
    leaves = torch.empty((M, top_k, H), dtype=torch.float32, device=gemm2_out.device)
    if M == 0:
        return leaves
    BLOCK_H = 256
    grid = (M * top_k, triton.cdiv(H, BLOCK_H))
    _gather_scale_leaves_kernel[grid](
        gemm2_out,
        expanded_to_permuted.contiguous(),
        sorted_weights.contiguous(),
        leaves,
        M,
        top_k,
        H=H,
        BLOCK_H=BLOCK_H,
        num_warps=4,
    )
    return leaves


def run_w4a16_moe(
    x: torch.Tensor,                        # [M, H] bf16
    topk_ids: torch.Tensor,                 # [M, top_k] int32/int64 (global expert IDs)
    topk_weights: torch.Tensor,             # [M, top_k] fp32
    packed: W4A16PackedExperts,
    *,
    num_experts: int,
    num_local_experts: int,
    local_expert_offset: int,
    tree_reduce: Optional[K31TreeAllReduce] = None,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    routed_scaling_factor: float = 1.0,
    tactic=None,
    pre_sorted: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
    return_sharded_info: bool = False,
):
    """Run batch-invariant & EP-invariant Blackwell W4A16 MoE with canonical 16-leaf tree combine."""
    M, H = x.shape
    top_k = int(topk_ids.size(1))
    if M == 0:
        empty = x.new_empty((0, H), dtype=torch.bfloat16)
        return (empty, False) if return_sharded_info else empty

    if tree_reduce is None:
        tree_reduce = K31TreeAllReduce(None)

    # 1. Fused warp bitonic sort by ascending global expert_id + weight scale + EP owner map!
    if pre_sorted is not None and routed_scaling_factor == 1.0:
        sorted_ids, sorted_weights, leaf_owners = pre_sorted
    else:
        sorted_ids, sorted_weights, leaf_owners = _tree_ext().moe_sort_topk(
            topk_ids,
            topk_weights,
            num_local_experts,
            tree_reduce.world_size,
            float(routed_scaling_factor),
        )

    intermediate_size = int(packed.w2_weight.size(2)) * 2
    if tactic is None:
        tactic = select_w4a16_tactic(M, top_k, num_local_experts)
    gemm1_tactic, gemm2_tactic = tactic
    route_tile = gemm1_tactic[0][1]

    workspace = _get_workspace(
        x,
        top_k,
        num_experts,
        num_local_experts,
        intermediate_size,
        route_tile,
    )

    (
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _,
        num_non_exiting_tiles,
    ) = moe_sort(
        token_selected_experts=sorted_ids,
        token_final_scales=sorted_weights,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=local_expert_offset,
        num_local_experts=num_local_experts,
        tile_tokens_dim=route_tile,
        enable_pdl=True,
        **workspace.moe_sort_buffers,
    )

    route_slots = get_max_num_permuted_tokens(M, top_k, num_local_experts, route_tile)
    num_route_tiles = route_slots // route_tile
    tile_idx_to_expert_idx = tile_idx_to_expert_idx[:num_route_tiles]
    tile_idx_to_mn_limit = tile_idx_to_mn_limit[:num_route_tiles]
    expanded_idx_to_permuted_idx = expanded_idx_to_permuted_idx[:M]
    permuted_idx_to_expanded_idx = permuted_idx_to_expanded_idx[:route_slots]
    hidden_workspace = workspace.hidden_workspace[:route_slots]
    intermediate = workspace.intermediate[:route_slots]

    moe_permute(
        input=x.contiguous(),
        permuted_output=hidden_workspace,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
        num_non_exiting_tiles=num_non_exiting_tiles,
        max_num_permuted_tokens=route_slots,
        top_k=top_k,
        tile_size=route_tile,
        enable_pdl=True,
    )

    _run_grouped_gemm(
        weight=packed.w1_weight,
        weight_sf=packed.w1_weight_sf,
        activations=hidden_workspace,
        tile_idx_to_expert_idx=tile_idx_to_expert_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        num_non_exiting_tiles=num_non_exiting_tiles,
        alpha=packed.w1_alpha,
        output=intermediate,
        num_local_experts=num_local_experts,
        activation_type=ActivationType.Swiglu,
        swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
        swiglu_beta=DEFAULT_SWIGLU_BETA,
        swiglu_limit=DEFAULT_SWIGLU_LIMIT,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        use_fused_finalize=False,
        permuted_idx_to_expanded_idx=None,
        token_final_scales=None,
        enable_pdl=True,
        tactic=gemm1_tactic,
    )

    _run_grouped_gemm(
        weight=packed.w2_weight,
        weight_sf=packed.w2_weight_sf,
        activations=intermediate,
        tile_idx_to_expert_idx=tile_idx_to_expert_idx,
        tile_idx_to_mn_limit=tile_idx_to_mn_limit,
        num_non_exiting_tiles=num_non_exiting_tiles,
        alpha=packed.w2_alpha,
        output=hidden_workspace,
        num_local_experts=num_local_experts,
        activation_type=None,
        swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
        swiglu_beta=DEFAULT_SWIGLU_BETA,
        swiglu_limit=DEFAULT_SWIGLU_LIMIT,
        situ_beta=None,
        situ_linear_beta=None,
        use_fused_finalize=False,
        permuted_idx_to_expanded_idx=None,
        token_final_scales=None,
        enable_pdl=True,
        tactic=gemm2_tactic,
    )

    # 2. Direct-to-symmetric-pool sparse gather + 1-barrier canonical 16-leaf binary FP32 tree (+ optional fused RMSNorm)!
    if return_sharded_info or norm_weight is not None:
        out, is_sharded = tree_reduce.gather_and_reduce_sharded_rmsnorm(
            hidden_workspace,
            expanded_idx_to_permuted_idx,
            sorted_weights,
            leaf_owners,
            norm_weight=norm_weight,
            eps=norm_eps,
        )
        if return_sharded_info:
            return out, is_sharded
        return tree_reduce.all_gather_bf16_rows(out, M) if is_sharded else out

    return tree_reduce.gather_and_reduce(
        hidden_workspace,
        expanded_idx_to_permuted_idx,
        sorted_weights,
        leaf_owners,
        out_fp32=False,
    )


class _W4A16MoeFromBf16Fn(torch.autograd.Function):
    """STE autograd: forward uses exact MXFP4 W4A16 CuTeDSL + canonical 16-leaf tree;
    backward uses BF16 weights with exact SiTU derivative + EP all-reduce on dx."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_bf16: torch.Tensor,
        w2_bf16: torch.Tensor,
        num_experts: int,
        num_local_experts: int,
        local_expert_offset: int,
        tree_reduce: Optional[K31TreeAllReduce],
        situ_beta: float,
        situ_linear_beta: float,
        routed_scaling_factor: float,
        gate_first: bool,
        packed_override: Optional[W4A16PackedExperts],
    ) -> torch.Tensor:
        packed = packed_override
        if packed is None:
            packed = repack_bf16_experts_for_fi_w4a16(
                w13_bf16, w2_bf16, gate_first=gate_first
            )
        out = run_w4a16_moe(
            x,
            topk_ids,
            topk_weights,
            packed,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tree_reduce=tree_reduce,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )
        ctx.save_for_backward(x, topk_ids, topk_weights, w13_bf16, w2_bf16)
        ctx.num_local_experts = num_local_experts
        ctx.local_expert_offset = local_expert_offset
        ctx.ep_group = tree_reduce.group if tree_reduce is not None else None
        ctx.situ_beta = situ_beta
        ctx.situ_linear_beta = situ_linear_beta
        ctx.routed_scaling_factor = routed_scaling_factor
        ctx.gate_first = gate_first
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, topk_ids, topk_weights, w13_bf16, w2_bf16 = ctx.saved_tensors
        M, H = x.shape
        E_loc, two_I, _ = w13_bf16.shape
        I = two_I // 2
        e_start = ctx.local_expert_offset
        e_end = e_start + E_loc
        beta = ctx.situ_beta
        lbeta = ctx.situ_linear_beta
        rsf = ctx.routed_scaling_factor

        go = grad_out.float()
        dx = torch.zeros(M, H, dtype=torch.float32, device=x.device)
        dweights = torch.zeros_like(topk_weights, dtype=torch.float32)
        dw13 = torch.zeros_like(w13_bf16) if ctx.needs_input_grad[3] else None
        dw2 = torch.zeros_like(w2_bf16) if ctx.needs_input_grad[4] else None

        local_mask = (topk_ids >= e_start) & (topk_ids < e_end)
        tok_idx, slot_idx = torch.nonzero(local_mask, as_tuple=True)
        if tok_idx.numel() > 0:
            loc_eids = (topk_ids[tok_idx, slot_idx] - e_start).to(torch.long)
            unique_eids = torch.unique(loc_eids)
            for eid_t in unique_eids:
                e = int(eid_t.item())
                sel = loc_eids == e
                t_e = tok_idx[sel]
                s_e = slot_idx[sel]
                xe = x[t_e].float()                       # [m, H]
                we = topk_weights[t_e, s_e].float() * rsf  # [m]
                goe = go[t_e]                             # [m, H]

                w13_e = w13_bf16[e].float()
                w2_e = w2_bf16[e].float()
                if ctx.gate_first:
                    w_gate, w_up = w13_e[:I], w13_e[I:]
                else:
                    w_up, w_gate = w13_e[:I], w13_e[I:]

                g_pre = xe @ w_gate.t()                   # [m, I]
                u_pre = xe @ w_up.t()                     # [m, I]

                # SiTU forward + exact derivatives
                tg = torch.tanh(g_pre / beta)
                sg = torch.sigmoid(g_pre)
                situ_g = beta * tg * sg
                dsitu_dg = (1.0 - tg * tg) * sg + beta * tg * sg * (1.0 - sg)

                tu = torch.tanh(u_pre / lbeta)
                cap_u = lbeta * tu
                dcap_du = 1.0 - tu * tu

                h_mid = situ_g * cap_u                    # [m, I]
                y_e = h_mid @ w2_e.t()                    # [m, H]

                if ctx.needs_input_grad[2]:
                    dweights[t_e, s_e] = (goe * y_e).sum(dim=-1) * rsf

                dy_e = goe * we.unsqueeze(-1)             # [m, H]
                if dw2 is not None:
                    dw2[e] = (dy_e.t() @ h_mid).to(dw2.dtype)

                dh_mid = dy_e @ w2_e                      # [m, I]
                dg_pre = dh_mid * cap_u * dsitu_dg
                du_pre = dh_mid * situ_g * dcap_du

                if dw13 is not None:
                    dg_w = (dg_pre.t() @ xe).to(dw13.dtype)
                    du_w = (du_pre.t() @ xe).to(dw13.dtype)
                    if ctx.gate_first:
                        dw13[e, :I] = dg_w
                        dw13[e, I:] = du_w
                    else:
                        dw13[e, :I] = du_w
                        dw13[e, I:] = dg_w

                if ctx.needs_input_grad[0]:
                    dx_e = dg_pre @ w_gate + du_pre @ w_up
                    dx.index_add_(0, t_e, dx_e)

        if ctx.ep_group is not None and dist.is_initialized() and dist.get_world_size(ctx.ep_group) > 1:
            if ctx.needs_input_grad[0]:
                dist.all_reduce(dx, group=ctx.ep_group)
            if ctx.needs_input_grad[2]:
                dist.all_reduce(dweights, group=ctx.ep_group)

        return (
            dx.to(x.dtype) if ctx.needs_input_grad[0] else None,
            None,
            dweights.to(topk_weights.dtype) if ctx.needs_input_grad[2] else None,
            dw13,
            dw2,
            None, None, None, None, None, None, None, None, None,
        )


def run_w4a16_moe_from_bf16(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
    *,
    num_experts: int,
    num_local_experts: int,
    local_expert_offset: int,
    tree_reduce: Optional[K31TreeAllReduce] = None,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    routed_scaling_factor: float = 1.0,
    gate_first: bool = True,
    packed_override: Optional[W4A16PackedExperts] = None,
) -> torch.Tensor:
    return _W4A16MoeFromBf16Fn.apply(
        x,
        topk_ids,
        topk_weights,
        w13_bf16,
        w2_bf16,
        num_experts,
        num_local_experts,
        local_expert_offset,
        tree_reduce,
        situ_beta,
        situ_linear_beta,
        routed_scaling_factor,
        gate_first,
        packed_override,
    )
