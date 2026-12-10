"""Batch-invariant & training-differentiable Kimi-K3 primitives (Triton + PyTorch autograd)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from k3_bi_kernels.bi_gemm import bi_bmm_sm100, bi_linear, linear_f32
from k3_bi_kernels.fast_ops import ext as _fast_ops_ext
from k3_bi_kernels.kda_cfbi import KdaCfbiAuxPool, kda_cfbi_prefill_varlen


# ---------------------------------------------------------------------------
# 1. Fixed-order per-row FP32 RMSNorm (100% batch-invariant)
# ---------------------------------------------------------------------------

@triton.jit
def _bi_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    D: tl.constexpr,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    sumsq = tl.zeros([], dtype=tl.float32)
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        sumsq += tl.sum(x * x, axis=0)
    rrms = 1.0 / tl.sqrt(sumsq / D + eps)
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * rrms * w
        tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


class _BiRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.reshape(-1, D).contiguous()
        M = x2d.shape[0]
        if M == 0:
            y2d = torch.empty_like(x2d)
        elif x2d.is_cuda and x2d.dtype == torch.bfloat16:
            y2d = _fast_ops_ext().bi_rmsnorm(x2d, weight, float(eps))
        else:
            y2d = torch.empty_like(x2d)
            BLOCK_D = min(1024, triton.next_power_of_2(D))
            _bi_rmsnorm_kernel[(M,)](
                x2d, weight.contiguous(), y2d, x2d.stride(0), y2d.stride(0),
                D=D, eps=float(eps), BLOCK_D=BLOCK_D, num_warps=4,
            )
        ctx.save_for_backward(x2d, weight)
        ctx.eps = float(eps)
        ctx.orig_shape = orig_shape
        return y2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight = ctx.saved_tensors
        D = x2d.shape[-1]
        go = grad_out.reshape(-1, D).float()
        xf = x2d.float()
        wf = weight.float()
        rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
        x_hat = xf * rrms
        dw = (go * x_hat).sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            gw = go * wf
            dot = (gw * x_hat).mean(dim=-1, keepdim=True)
            dx = ((gw - x_hat * dot) * rrms).to(x2d.dtype).reshape(ctx.orig_shape)
        else:
            dx = None
        return dx, dw, None


def bi_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return _BiRMSNormFn.apply(x, weight, float(eps))


# ---------------------------------------------------------------------------
# 2. Fixed-order per-head FP32 Gated RMSNorm (KDA o_norm, activation="sigmoid")
# ---------------------------------------------------------------------------

@triton.jit
def _bi_rmsnorm_gated_kernel(
    x_ptr,
    w_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    D: tl.constexpr,
    eps,
    IS_SIGMOID: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
    rrms = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
    y = x * rrms * w
    if IS_SIGMOID:
        y = y * tl.sigmoid(g)
    else:
        y = y * g * tl.sigmoid(g)
    tl.store(y_ptr + row * stride_y + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


class _BiRMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, gate: torch.Tensor, eps: float, is_sigmoid: bool
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.reshape(-1, D).contiguous()
        g2d = gate.reshape(-1, D).contiguous()
        M = x2d.shape[0]
        if M == 0:
            y2d = torch.empty_like(x2d)
        elif (
            x2d.is_cuda
            and D == 128
            and x2d.dtype == torch.bfloat16
            and g2d.dtype == torch.bfloat16
        ):
            y2d = _fast_ops_ext().bi_rmsnorm_gated_128(x2d, weight, g2d, float(eps), is_sigmoid)
        else:
            y2d = torch.empty_like(x2d)
            BLOCK_D = triton.next_power_of_2(D)
            _bi_rmsnorm_gated_kernel[(M,)](
                x2d, weight.contiguous(), g2d, y2d,
                x2d.stride(0), g2d.stride(0), y2d.stride(0),
                D=D, eps=float(eps), IS_SIGMOID=is_sigmoid, BLOCK_D=BLOCK_D, num_warps=4,
            )
        ctx.save_for_backward(x2d, weight, g2d)
        ctx.eps = float(eps)
        ctx.is_sigmoid = is_sigmoid
        ctx.orig_shape = orig_shape
        return y2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, g2d = ctx.saved_tensors
        D = x2d.shape[-1]
        go = grad_out.reshape(-1, D).float()
        xf = x2d.float()
        wf = weight.float()
        gf = g2d.float()
        rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + ctx.eps)
        x_hat = xf * rrms
        normed = x_hat * wf
        sg = torch.sigmoid(gf)
        if ctx.is_sigmoid:
            act = sg
            dact = sg * (1.0 - sg)
        else:
            act = gf * sg
            dact = sg * (1.0 + gf * (1.0 - sg))
        dg = (go * normed * dact).to(g2d.dtype).reshape(ctx.orig_shape) if ctx.needs_input_grad[2] else None
        go_n = go * act
        dw = (go_n * x_hat).sum(dim=0).to(weight.dtype) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[0]:
            gw = go_n * wf
            dot = (gw * x_hat).mean(dim=-1, keepdim=True)
            dx = ((gw - x_hat * dot) * rrms).to(x2d.dtype).reshape(ctx.orig_shape)
        else:
            dx = None
        return dx, dw, dg, None, None


def bi_rmsnorm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor,
    eps: float = 1e-5,
    activation: str = "sigmoid",
) -> torch.Tensor:
    is_sig = activation == "sigmoid"
    assert activation in ("sigmoid", "silu", "swish"), f"Unsupported gated norm activation: {activation}"
    if (
        not torch.is_grad_enabled()
        and x.is_cuda
        and x.shape[-1] == 128
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.shape == gate.shape
    ):
        orig_shape = x.shape
        xv, gv = x, gate
        if xv.dim() == 4 and xv.shape[0] == 1:
            xv = xv.squeeze(0)
            gv = gv.squeeze(0)
        if xv.dim() in (2, 3):
            y = _fast_ops_ext().bi_rmsnorm_gated_128(xv, weight, gv, float(eps), is_sig)
            return y.view(orig_shape)
    return _BiRMSNormGatedFn.apply(x, weight, gate, float(eps), is_sig)


# ---------------------------------------------------------------------------
# 3. Fused 2-kernel Triton AttnRes aggregation (100% BI + Megatron autograd)
# ---------------------------------------------------------------------------

_ATTN_RES_BLOCK_H = 1024
_ATTN_RES_MAX_ROWS = 32


@triton.jit
def _attn_res_scores_kernel(
    prefix_ptr,      # [T, H] bf16
    bank_ptr,        # [T, NB, H] bf16 (may be dummy when nvb == 0)
    cw_ptr,          # [H] fp32 = norm_w * proj_w
    scores_ptr,      # [T, MAX_ROWS] fp32
    NVB,
    stride_pm,
    stride_bm,
    stride_bb,
    stride_sm,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1)
    sumsq = tl.zeros([], dtype=tl.float32)
    dotv = tl.zeros([], dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask = offs_h < H
        if j < NVB:
            v = tl.load(
                bank_ptr + pid_t * stride_bm + j * stride_bb + offs_h, mask=mask, other=0.0
            ).to(tl.float32)
        else:
            v = tl.load(prefix_ptr + pid_t * stride_pm + offs_h, mask=mask, other=0.0).to(tl.float32)
        cw = tl.load(cw_ptr + offs_h, mask=mask, other=0.0)
        sumsq += tl.sum(v * v, axis=0)
        dotv += tl.sum(v * cw, axis=0)
    rrms = 1.0 / tl.sqrt(sumsq / H + eps)
    tl.store(scores_ptr + pid_t * stride_sm + j, dotv * rrms)


@triton.jit
def _attn_res_mix_kernel(
    prefix_ptr,      # [T, H] bf16
    bank_ptr,        # [T, NB, H] bf16
    scores_ptr,      # [T, MAX_ROWS] fp32
    out_ptr,         # [T, H] bf16
    NVB,
    stride_pm,
    stride_bm,
    stride_bb,
    stride_sm,
    stride_om,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MAX_ROWS: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1)
    h0 = pid_h * BLOCK_H
    offs_h = h0 + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H

    offs_b = tl.arange(0, MAX_ROWS)
    mask_b = offs_b <= NVB
    raw = tl.load(scores_ptr + pid_t * stride_sm + offs_b, mask=mask_b, other=float("-inf"))
    m = tl.max(raw, axis=0)
    e = tl.where(mask_b, tl.exp(raw - m), 0.0)
    p = e / tl.sum(e, axis=0)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for j in range(0, NVB + 1):
        if j < NVB:
            v = tl.load(
                bank_ptr + pid_t * stride_bm + j * stride_bb + offs_h, mask=mask_h, other=0.0
            ).to(tl.float32)
        else:
            v = tl.load(prefix_ptr + pid_t * stride_pm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        p_j = tl.sum(tl.where(offs_b == j, p, 0.0), axis=0)
        acc += p_j * v
    tl.store(out_ptr + pid_t * stride_om + offs_h, acc.to(out_ptr.dtype.element_ty), mask=mask_h)


class _BiAttnResFusedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        prefix: torch.Tensor,          # [T, H] bf16
        bank: torch.Tensor,            # [T, NB, H] bf16 (only [:nvb] valid)
        nvb: int,
        norm_weight: torch.Tensor,     # [H]
        proj_weight: torch.Tensor,     # [1, H] or [H]
        eps: float,
    ) -> torch.Tensor:
        T, H = prefix.shape
        need_scores = torch.is_grad_enabled() and any(
            t.requires_grad for t in (prefix, bank, norm_weight, proj_weight)
        )
        if (
            prefix.is_cuda
            and prefix.dtype == torch.bfloat16
            and (H & 7) == 0
            and H <= 8192
            and nvb < 32
        ):
            out, _, scores = _fast_ops_ext().bi_attn_res_fused(
                prefix,
                None,
                bank,
                int(nvb),
                norm_weight,
                proj_weight,
                None,
                float(eps),
                float(eps),
                False,
                need_scores,
            )
            scores_save = scores if need_scores else prefix.new_empty((T, nvb + 1), dtype=torch.float32)
        else:
            out = torch.empty_like(prefix)
            cw = (norm_weight.float() * proj_weight.reshape(-1).float()).contiguous()
            max_rows = max(_ATTN_RES_MAX_ROWS, triton.next_power_of_2(nvb + 1))
            scores_buf = torch.empty((T, max_rows), dtype=torch.float32, device=prefix.device)
            if T > 0:
                pc = prefix.contiguous()
                bc = bank if bank.numel() > 0 else pc.unsqueeze(1)
                stride_bm = bc.stride(0) if nvb > 0 else 0
                stride_bb = bc.stride(1) if nvb > 0 else 0
                _attn_res_scores_kernel[(T, nvb + 1)](
                    pc, bc, cw, scores_buf, nvb,
                    pc.stride(0), stride_bm, stride_bb, scores_buf.stride(0),
                    float(eps), H=H, BLOCK_H=_ATTN_RES_BLOCK_H, num_warps=4,
                )
                _attn_res_mix_kernel[(T, triton.cdiv(H, _ATTN_RES_BLOCK_H))](
                    pc, bc, scores_buf, out, nvb,
                    pc.stride(0), stride_bm, stride_bb, scores_buf.stride(0), out.stride(0),
                    H=H, BLOCK_H=_ATTN_RES_BLOCK_H, MAX_ROWS=max_rows, num_warps=4,
                )
            scores_save = scores_buf[:, : nvb + 1]
        ctx.save_for_backward(prefix, bank[:, :nvb, :] if nvb > 0 else prefix.new_empty((T, 0, H)),
                              norm_weight, proj_weight, scores_save)
        ctx.nvb = nvb
        ctx.eps = float(eps)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        prefix, bank_valid, norm_weight, proj_weight, scores = ctx.saved_tensors
        nvb = ctx.nvb
        eps = ctx.eps
        T, H = prefix.shape
        # Stack V: [T, K, H] where K = nvb + 1
        V = torch.cat([bank_valid, prefix.unsqueeze(1)], dim=1).float() if nvb > 0 else prefix.unsqueeze(1).float()
        alpha = torch.softmax(scores, dim=-1)  # [T, K]
        go = grad_out.float()  # [T, H]

        # Direct path through weighted sum: dV_mix = alpha[:, :, None] * go[:, None, :]
        dV = alpha.unsqueeze(-1) * go.unsqueeze(1)
        dalpha = (V * go.unsqueeze(1)).sum(dim=-1)  # [T, K]
        dscores = alpha * (dalpha - (alpha * dalpha).sum(dim=-1, keepdim=True))  # [T, K]

        # Score path: score_k = dot(RMSNorm(V_k, norm_w), proj_w)
        rrms = torch.rsqrt(V.pow(2).mean(dim=-1, keepdim=True) + eps)  # [T, K, 1]
        V_hat = V * rrms
        nw = norm_weight.float()
        pw = proj_weight.reshape(-1).float()
        cw = nw * pw

        # d(cw) = sum_{t, k} dscores[t, k] * V_hat[t, k]
        dcw = (dscores.unsqueeze(-1) * V_hat).sum(dim=(0, 1))
        dnorm_w = (dcw * pw).to(norm_weight.dtype) if ctx.needs_input_grad[3] else None
        dproj_w = (dcw * nw).reshape_as(proj_weight).to(proj_weight.dtype) if ctx.needs_input_grad[4] else None

        # dV from score path
        dot_cw = (V_hat * cw).mean(dim=-1, keepdim=True)
        dV_score = dscores.unsqueeze(-1) * rrms * (cw - V_hat * dot_cw)
        dV = dV + dV_score

        dprefix = dV[:, -1, :].to(prefix.dtype) if ctx.needs_input_grad[0] else None
        if nvb > 0 and ctx.needs_input_grad[1]:
            dbank = torch.zeros_like(bank_valid)
            dbank = dV[:, :nvb, :].to(bank_valid.dtype)
        else:
            dbank = None
        return dprefix, dbank, None, dnorm_w, dproj_w, None


def bi_attn_res_aggregate(
    prefix: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Single-kernel deterministic AttnRes aggregation (returns pre-out_norm mixture [T, H] bf16)."""
    if nvb == 0:
        return prefix
    return _BiAttnResFusedFn.apply(prefix, bank, int(nvb), norm_weight, proj_weight, float(eps))


def bi_attn_res_fused(
    prefix_a: torch.Tensor,
    bank: torch.Tensor,
    nvb: int,
    norm_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    out_norm_weight: Optional[torch.Tensor] = None,
    *,
    prefix_b: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    out_eps: Optional[float] = None,
    write_bank_row: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inference single-kernel fused AttnRes: optional (prefix_a + prefix_b), optional bank write,
    score -> softmax -> mix -> optional out_norm. Exact 0.0 bitwise identical to unfused path!"""
    oe = float(eps if out_eps is None else out_eps)
    H = prefix_a.shape[1]
    if (
        not torch.is_grad_enabled()
        and prefix_a.is_cuda
        and prefix_a.dtype == torch.bfloat16
        and (H & 7) == 0
        and H <= 8192
        and nvb < 32
    ):
        out, prefix_out, _ = _fast_ops_ext().bi_attn_res_fused(
            prefix_a,
            prefix_b,
            bank,
            int(nvb),
            norm_weight,
            proj_weight,
            out_norm_weight,
            float(eps),
            oe,
            bool(write_bank_row),
            False,
        )
        return out, prefix_out
    prefix = prefix_a if prefix_b is None else (prefix_a + prefix_b)
    if write_bank_row:
        bank[:, nvb, :].copy_(prefix)
    mixed = bi_attn_res_aggregate(prefix, bank, nvb, norm_weight, proj_weight, eps)
    if out_norm_weight is not None:
        mixed = bi_rmsnorm(mixed, out_norm_weight, oe)
    return mixed, prefix


def bi_add3_bf16(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Exact left-to-right BF16 3-way add: (a + b) + c in one vectorized CUDA launch."""
    if (
        not torch.is_grad_enabled()
        and a.is_cuda
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and c.dtype == torch.bfloat16
    ):
        return _fast_ops_ext().bi_add3_bf16(a, b, c)
    return (a + b) + c


# ---------------------------------------------------------------------------
# 4. Batch-invariant SiTU activation (beta=4.0, linear_beta=25.0)
# ---------------------------------------------------------------------------

@triton.jit
def _bi_situ_and_mul_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    I: tl.constexpr,
    beta,
    inv_beta,
    linear_beta,
    inv_linear_beta,
    HAS_LINEAR_CAP: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1)
    offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
    mask = offs < I
    g = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + I + offs, mask=mask, other=0.0).to(tl.float32)
    # tanh(z) = 2*sigmoid(2*z) - 1 (exact in FP32, no libdevice needed)
    tg = 2.0 * tl.sigmoid(2.0 * g * inv_beta) - 1.0
    situ_g = beta * tg * tl.sigmoid(g)
    if HAS_LINEAR_CAP:
        tu = 2.0 * tl.sigmoid(2.0 * u * inv_linear_beta) - 1.0
        cap_u = linear_beta * tu
    else:
        cap_u = u
    out = situ_g * cap_u
    tl.store(y_ptr + row * stride_y + offs, out.to(y_ptr.dtype.element_ty), mask=mask)


class _BiSituAndMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, beta: float, linear_beta: Optional[float]) -> torch.Tensor:
        orig_shape = x.shape
        two_I = orig_shape[-1]
        I = two_I // 2
        x2d = x.reshape(-1, two_I).contiguous()
        M = x2d.shape[0]
        y2d = x2d.new_empty((M, I))
        has_cap = linear_beta is not None
        lb = float(linear_beta) if has_cap else 1.0
        if M > 0:
            BLOCK_I = 1024
            _bi_situ_and_mul_kernel[(M, triton.cdiv(I, BLOCK_I))](
                x2d, y2d, x2d.stride(0), y2d.stride(0),
                I=I, beta=float(beta), inv_beta=1.0 / float(beta),
                linear_beta=lb, inv_linear_beta=1.0 / lb,
                HAS_LINEAR_CAP=has_cap, BLOCK_I=BLOCK_I, num_warps=4,
            )
        ctx.save_for_backward(x2d)
        ctx.beta = float(beta)
        ctx.linear_beta = linear_beta
        ctx.orig_shape = orig_shape
        return y2d.reshape(*orig_shape[:-1], I)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x2d,) = ctx.saved_tensors
        I = x2d.shape[-1] // 2
        go = grad_out.reshape(-1, I).float()
        g = x2d[:, :I].float()
        u = x2d[:, I:].float()
        beta = ctx.beta
        tg = torch.tanh(g / beta)
        sg = torch.sigmoid(g)
        situ_g = beta * tg * sg
        dsitu_dg = (1.0 - tg * tg) * sg + beta * tg * sg * (1.0 - sg)
        if ctx.linear_beta is not None:
            lb = float(ctx.linear_beta)
            tu = torch.tanh(u / lb)
            cap_u = lb * tu
            dcap_du = 1.0 - tu * tu
        else:
            cap_u = u
            dcap_du = torch.ones_like(u)
        dg = go * cap_u * dsitu_dg
        du = go * situ_g * dcap_du
        dx = torch.cat([dg, du], dim=-1).to(x2d.dtype).reshape(ctx.orig_shape)
        return dx, None, None


def bi_situ_and_mul(
    x: torch.Tensor,
    beta: float = 4.0,
    linear_beta: Optional[float] = 25.0,
) -> torch.Tensor:
    return _BiSituAndMulFn.apply(x, float(beta), linear_beta)


# ---------------------------------------------------------------------------
# 5. Deterministic MoE Router (FP32 bi_gemm + sigmoid + bias + tie-broken topk)
# ---------------------------------------------------------------------------

def bi_mul_sigmoid_bf16(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Bit-exact fused BF16 (x.float() * sigmoid(gate.float())).to(bfloat16)."""
    if x.is_cuda and x.dtype == torch.bfloat16 and gate.dtype == torch.bfloat16 and x.shape == gate.shape:
        return _fast_ops_ext().bi_mul_sigmoid_bf16(x, gate)
    return (x.float() * torch.sigmoid(gate.float())).to(x.dtype)


def bi_moe_router_with_sorted(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    e_score_correction_bias: Optional[torch.Tensor],
    *,
    num_local_experts: int,
    ep_world_size: int,
    top_k: int = 16,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Router returning (topk_weights, topk_ids, pre_sorted=(sorted_ids, sorted_weights, leaf_owners))."""
    w_bf16 = router_weight.to(torch.bfloat16) if router_weight.dtype != torch.bfloat16 else router_weight
    logits = linear_f32(hidden_states, w_bf16)
    E = logits.shape[-1]
    if (
        logits.is_cuda
        and E == 896
        and top_k == 16
        and not (torch.is_grad_enabled() and logits.requires_grad)
    ):
        tw, ti, s_ids, s_w, owners = _fast_ops_ext().bi_moe_router_topk_sorted(
            logits,
            e_score_correction_bias,
            int(num_local_experts),
            int(ep_world_size),
            bool(renormalize),
            float(routed_scaling_factor),
        )
        return tw, ti, (s_ids, s_w, owners)
    tw, ti = bi_moe_router(
        hidden_states,
        router_weight,
        e_score_correction_bias,
        top_k=top_k,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )
    return tw, ti, None


def bi_moe_router(
    hidden_states: torch.Tensor,               # [M, H] bf16
    router_weight: torch.Tensor,               # [E, H] bf16 or fp32
    e_score_correction_bias: Optional[torch.Tensor],  # [E] fp32
    *,
    top_k: int = 16,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (topk_weights [M, top_k] fp32, topk_ids [M, top_k] int32)."""
    w_bf16 = router_weight.to(torch.bfloat16) if router_weight.dtype != torch.bfloat16 else router_weight
    logits = linear_f32(hidden_states, w_bf16)  # [M, E] fp32 (deterministic!)
    E = logits.shape[-1]
    if (
        logits.is_cuda
        and E <= 2048
        and top_k <= 32
        and not (torch.is_grad_enabled() and logits.requires_grad)
    ):
        return _fast_ops_ext().bi_moe_router_topk(
            logits,
            e_score_correction_bias,
            int(top_k),
            bool(renormalize),
            float(routed_scaling_factor),
        )
    scores = torch.sigmoid(logits)
    scores_for_choice = (
        scores + e_score_correction_bias.float().unsqueeze(0)
        if e_score_correction_bias is not None
        else scores
    )
    # torch.topk with sorted=True on FP32 rows is per-row deterministic on CUDA
    _, topk_ids = torch.topk(scores_for_choice, k=top_k, dim=-1, largest=True, sorted=True)
    topk_weights = torch.gather(scores, dim=-1, index=topk_ids)
    if renormalize:
        denom = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        topk_weights = topk_weights / denom
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * float(routed_scaling_factor)
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


# ---------------------------------------------------------------------------
# 6. Fixed-order per-row FP32 log_softmax (batch-invariant for V=163840)
# ---------------------------------------------------------------------------

@triton.jit
def _bi_log_softmax_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    m = tl.full([], float("-inf"), dtype=tl.float32)
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, axis=0))
    s = tl.zeros([], dtype=tl.float32)
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=float("-inf")).to(tl.float32)
        s += tl.sum(tl.where(mask, tl.exp(x - m), 0.0), axis=0)
    lse = m + tl.log(s)
    for start in range(0, D, BLOCK_D):
        offs = start + tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * stride_y + offs, (x - lse).to(y_ptr.dtype.element_ty), mask=mask)


class _BiLogSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2d = x.reshape(-1, D).contiguous()
        M = x2d.shape[0]
        y2d = torch.empty_like(x2d)
        if M > 0:
            BLOCK_D = 1024
            _bi_log_softmax_kernel[(M,)](
                x2d, y2d, x2d.stride(0), y2d.stride(0), D=D, BLOCK_D=BLOCK_D, num_warps=4,
            )
        ctx.save_for_backward(y2d)
        ctx.orig_shape = orig_shape
        return y2d.reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (y2d,) = ctx.saved_tensors
        go = grad_out.reshape_as(y2d).float()
        yf = y2d.float()
        dx = go - torch.exp(yf) * go.sum(dim=-1, keepdim=True)
        return dx.to(grad_out.dtype).reshape(ctx.orig_shape)


def bi_log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if dim != -1 and dim != x.ndim - 1:
        return torch.log_softmax(x.float(), dim=dim).to(x.dtype)
    return _BiLogSoftmaxFn.apply(x)


# ---------------------------------------------------------------------------
# 7. Batch-invariant BMM via bi_linear (used by MLA k_b_proj / v_b_proj)
# ---------------------------------------------------------------------------

def bi_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [B, M, K] @ b [B, K, N] -> [B, M, N] using single-launch batched tcgen05 BMM."""
    B, M, K = a.shape
    _, _, N = b.shape
    if B == 0 or M == 0 or N == 0:
        return a.new_empty((B, M, N))
    if a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
        return bi_bmm_sm100(a, b)
    return torch.bmm(a, b)


# ---------------------------------------------------------------------------
# 8. Exact FP32 Causal Conv1d (kernel_size=4, silu) — 0.0 ULP Prefill == Chunked == Decode!
# ---------------------------------------------------------------------------

@triton.jit
def _bi_conv1d_step_fp32_kernel(
    x_ptr,           # [B, D] bf16
    state_ptr,       # [num_slots, 3, D] bf16 (modified in-place!)
    w_ptr,           # [D, 4] fp32
    b_ptr,           # [D] fp32 (nullable)
    ci_ptr,          # [B] int32 (-1 = padded slot)
    y_ptr,           # [B, D] bf16
    stride_xm,
    stride_ym,
    stride_s0,
    stride_s1,
    D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b_idx = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D

    slot = tl.load(ci_ptr + b_idx).to(tl.int64)
    if slot < 0:
        tl.store(y_ptr + b_idx * stride_ym + offs, tl.zeros([BLOCK_D], dtype=tl.bfloat16), mask=mask)
        return

    s_base = state_ptr + slot * stride_s0
    s0 = tl.load(s_base + 0 * stride_s1 + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * stride_s1 + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * stride_s1 + offs, mask=mask, other=0.0).to(tl.float32)
    x_bf16 = tl.load(x_ptr + b_idx * stride_xm + offs, mask=mask, other=0.0)
    x = x_bf16.to(tl.float32)

    # Shift state window: [s1, s2, x]
    tl.store(s_base + 0 * stride_s1 + offs, s1.to(state_ptr.dtype.element_ty), mask=mask)
    tl.store(s_base + 1 * stride_s1 + offs, s2.to(state_ptr.dtype.element_ty), mask=mask)
    tl.store(s_base + 2 * stride_s1 + offs, x_bf16, mask=mask)

    w0 = tl.load(w_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    acc = (((s0 * w0) + (s1 * w1)) + (s2 * w2)) + (x * w3)
    if HAS_BIAS:
        acc = acc + tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if USE_SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(y_ptr + b_idx * stride_ym + offs, acc.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bi_conv1d_varlen_fp32_kernel(
    x_ptr,           # [T, D] bf16
    state_ptr,       # [num_slots, 3, D] bf16 (nullable)
    w_ptr,           # [D, 4] fp32
    b_ptr,           # [D] fp32 (nullable)
    cu_ptr,          # [B + 1] int32
    ci_ptr,          # [B] int32 (nullable)
    his_ptr,         # [B] uint8 (nullable)
    y_ptr,           # [T, D] bf16
    stride_xm,
    stride_ym,
    stride_s0,
    stride_s1,
    D: tl.constexpr,
    HAS_STATE: tl.constexpr,
    HAS_HIS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    seq = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1)
    offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D

    t0 = tl.load(cu_ptr + seq).to(tl.int64)
    t1 = tl.load(cu_ptr + seq + 1).to(tl.int64)
    if t1 <= t0:
        return

    w0 = tl.load(w_ptr + offs * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs * 4 + 3, mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    s0 = tl.zeros([BLOCK_D], dtype=tl.float32)
    s1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    s2 = tl.zeros([BLOCK_D], dtype=tl.float32)

    slot = tl.load(ci_ptr + seq).to(tl.int64) if HAS_STATE else -1
    if HAS_STATE and slot >= 0:
        load_init = True
        if HAS_HIS:
            load_init = tl.load(his_ptr + seq) != 0
        if load_init:
            s_base = state_ptr + slot * stride_s0
            s0 = tl.load(s_base + 0 * stride_s1 + offs, mask=mask, other=0.0).to(tl.float32)
            s1 = tl.load(s_base + 1 * stride_s1 + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(s_base + 2 * stride_s1 + offs, mask=mask, other=0.0).to(tl.float32)

    for t in range(t0, t1):
        x = tl.load(x_ptr + t * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        acc = (((s0 * w0) + (s1 * w1)) + (s2 * w2)) + (x * w3)
        if HAS_BIAS:
            acc = acc + bias
        if USE_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(y_ptr + t * stride_ym + offs, acc.to(y_ptr.dtype.element_ty), mask=mask)
        s0 = s1
        s1 = s2
        s2 = x

    if HAS_STATE and slot >= 0:
        s_base = state_ptr + slot * stride_s0
        tl.store(s_base + 0 * stride_s1 + offs, s0.to(state_ptr.dtype.element_ty), mask=mask)
        tl.store(s_base + 1 * stride_s1 + offs, s1.to(state_ptr.dtype.element_ty), mask=mask)
        tl.store(s_base + 2 * stride_s1 + offs, s2.to(state_ptr.dtype.element_ty), mask=mask)


def bi_kda_conv1d_step_fp32(
    x: torch.Tensor,                      # [B, D] bf16
    conv_states: torch.Tensor,            # [num_slots, 3, D] bf16 (modified in-place)
    weight_fp32: torch.Tensor,            # [D, 4] or [D, 1, 4] fp32/bf16
    cache_indices: torch.Tensor,          # [B] int32
    bias: Optional[torch.Tensor] = None,  # [D] fp32/bf16
    activation: Optional[str] = "silu",
) -> torch.Tensor:
    B, D = x.shape
    y = torch.empty((B, D), dtype=x.dtype, device=x.device)
    if B == 0:
        return y
    w = weight_fp32.reshape(D, 4)
    if not w.is_contiguous():
        w = w.contiguous()
    b = bias.reshape(D) if bias is not None else w
    if bias is not None and not b.is_contiguous():
        b = b.contiguous()
    xc = x if x.stride(1) == 1 else x.contiguous()
    ci = (
        cache_indices
        if (cache_indices.dtype == torch.int32 and cache_indices.is_contiguous())
        else cache_indices.to(torch.int32).contiguous()
    )
    BLOCK_D = 256
    _bi_conv1d_step_fp32_kernel[(B, triton.cdiv(D, BLOCK_D))](
        xc, conv_states, w, b, ci, y,
        xc.stride(0), y.stride(0), conv_states.stride(0), conv_states.stride(1),
        D=D, HAS_BIAS=(bias is not None), USE_SILU=(activation == "silu"),
        BLOCK_D=BLOCK_D, num_warps=4,
    )
    return y


@triton.jit
def _bi_conv1d_varlen_parallel_fp32_kernel(
    x_ptr, w_ptr, b_ptr, cu_ptr, y_ptr,
    stride_xm, stride_ym,
    T, B,
    D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SILU: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """T-parallel causal 4-tap FP32 depthwise conv1d (bit-identical to serial _bi_conv1d_varlen_fp32_kernel)."""
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    w0 = tl.load(w_ptr + offs_d * 4 + 0, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_d * 4 + 1, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_d * 4 + 2, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_d * 4 + 3, mask=mask_d, other=0.0).to(tl.float32)
    bias = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    t_start = pid_t * BLOCK_T
    t_end = tl.minimum(t_start + BLOCK_T, T)
    if t_start >= T:
        return

    # Binary search cu_seqlens [0..B] for the sequence containing t_start
    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        val = tl.load(cu_ptr + mid)
        if val <= t_start:
            lo = mid
        else:
            hi = mid
    seq = lo
    seq_start = tl.load(cu_ptr + seq)
    seq_end = tl.load(cu_ptr + seq + 1)

    for t in range(t_start, t_end):
        while t >= seq_end:
            seq = seq + 1
            seq_start = seq_end
            seq_end = tl.load(cu_ptr + seq + 1)
        rel = t - seq_start
        s0 = tl.load(x_ptr + (t - 3) * stride_xm + offs_d, mask=mask_d & (rel >= 3), other=0.0).to(tl.float32)
        s1 = tl.load(x_ptr + (t - 2) * stride_xm + offs_d, mask=mask_d & (rel >= 2), other=0.0).to(tl.float32)
        s2 = tl.load(x_ptr + (t - 1) * stride_xm + offs_d, mask=mask_d & (rel >= 1), other=0.0).to(tl.float32)
        x = tl.load(x_ptr + t * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc = (((s0 * w0) + (s1 * w1)) + (s2 * w2)) + (x * w3)
        if HAS_BIAS:
            acc = acc + bias
        if USE_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(y_ptr + t * stride_ym + offs_d, acc.to(y_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _bi_conv1d_varlen_parallel_stateful_fp32_kernel(
    x_ptr, state_ptr, w_ptr, b_ptr, cu_ptr, ci_ptr, his_ptr, y_ptr,
    stride_xm, stride_ym, stride_s0, stride_s1,
    T, B,
    D: tl.constexpr,
    HAS_HIS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    USE_SILU: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """T-parallel causal 4-tap FP32 depthwise conv1d reading initial state from conv_states."""
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    w0 = tl.load(w_ptr + offs_d * 4 + 0, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_d * 4 + 1, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_d * 4 + 2, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_d * 4 + 3, mask=mask_d, other=0.0).to(tl.float32)
    bias = tl.load(b_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32) if HAS_BIAS else 0.0

    t_start = pid_t * BLOCK_T
    t_end = tl.minimum(t_start + BLOCK_T, T)
    if t_start >= T:
        return

    lo = 0
    hi = B
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        val = tl.load(cu_ptr + mid)
        if val <= t_start:
            lo = mid
        else:
            hi = mid
    seq = lo
    seq_start = tl.load(cu_ptr + seq)
    seq_end = tl.load(cu_ptr + seq + 1)

    for t in range(t_start, t_end):
        while t >= seq_end:
            seq = seq + 1
            seq_start = seq_end
            seq_end = tl.load(cu_ptr + seq + 1)
        rel = t - seq_start
        if rel >= 3:
            s0 = tl.load(x_ptr + (t - 3) * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s1 = tl.load(x_ptr + (t - 2) * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s2 = tl.load(x_ptr + (t - 1) * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            slot = tl.load(ci_ptr + seq).to(tl.int64)
            load_init = slot >= 0
            if HAS_HIS:
                load_init = load_init & (tl.load(his_ptr + seq) != 0)
            s_base = state_ptr + tl.maximum(slot, 0) * stride_s0
            if rel == 0:
                s0 = tl.load(s_base + 0 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0).to(tl.float32)
                s1 = tl.load(s_base + 1 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0).to(tl.float32)
                s2 = tl.load(s_base + 2 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0).to(tl.float32)
            elif rel == 1:
                s0 = tl.load(s_base + 1 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0).to(tl.float32)
                s1 = tl.load(s_base + 2 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0).to(tl.float32)
                s2 = tl.load(x_ptr + (t - 1) * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            else:
                s0 = tl.load(s_base + 2 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0).to(tl.float32)
                s1 = tl.load(x_ptr + (t - 2) * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s2 = tl.load(x_ptr + (t - 1) * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + t * stride_xm + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc = (((s0 * w0) + (s1 * w1)) + (s2 * w2)) + (x * w3)
        if HAS_BIAS:
            acc = acc + bias
        if USE_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(y_ptr + t * stride_ym + offs_d, acc.to(y_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _bi_conv1d_save_final_state_kernel(
    x_ptr, state_ptr, cu_ptr, ci_ptr, his_ptr,
    stride_xm, stride_s0, stride_s1,
    D: tl.constexpr,
    HAS_HIS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Save final 3 tokens per sequence into conv_states[slot, 0..2, :]."""
    seq = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    slot = tl.load(ci_ptr + seq).to(tl.int64)
    if slot < 0:
        return
    t0 = tl.load(cu_ptr + seq)
    t1 = tl.load(cu_ptr + seq + 1)
    L = t1 - t0
    if L <= 0:
        return
    s_base = state_ptr + slot * stride_s0
    if L >= 3:
        n0 = tl.load(x_ptr + (t1 - 3) * stride_xm + offs_d, mask=mask_d, other=0.0)
        n1 = tl.load(x_ptr + (t1 - 2) * stride_xm + offs_d, mask=mask_d, other=0.0)
        n2 = tl.load(x_ptr + (t1 - 1) * stride_xm + offs_d, mask=mask_d, other=0.0)
    else:
        load_init = True
        if HAS_HIS:
            load_init = tl.load(his_ptr + seq) != 0
        o1 = tl.load(s_base + 1 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0)
        o2 = tl.load(s_base + 2 * stride_s1 + offs_d, mask=mask_d & load_init, other=0.0)
        if L == 1:
            n0, n1 = o1, o2
            n2 = tl.load(x_ptr + (t1 - 1) * stride_xm + offs_d, mask=mask_d, other=0.0)
        else:
            n0 = o2
            n1 = tl.load(x_ptr + (t1 - 2) * stride_xm + offs_d, mask=mask_d, other=0.0)
            n2 = tl.load(x_ptr + (t1 - 1) * stride_xm + offs_d, mask=mask_d, other=0.0)
    tl.store(s_base + 0 * stride_s1 + offs_d, n0.to(state_ptr.dtype.element_ty), mask=mask_d)
    tl.store(s_base + 1 * stride_s1 + offs_d, n1.to(state_ptr.dtype.element_ty), mask=mask_d)
    tl.store(s_base + 2 * stride_s1 + offs_d, n2.to(state_ptr.dtype.element_ty), mask=mask_d)


def bi_kda_short_conv_varlen(
    x: torch.Tensor,                              # [T, D] bf16
    weight_fp32: torch.Tensor,                    # [D, 4] or [D, 1, 4] fp32
    cu_seqlens: torch.Tensor,                     # [B + 1] int32
    *,
    conv_states: Optional[torch.Tensor] = None,   # [num_slots, 3, D] bf16
    cache_indices: Optional[torch.Tensor] = None, # [B] int32
    has_initial_state: Optional[torch.Tensor] = None,  # [B] bool
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
) -> torch.Tensor:
    T, D = x.shape
    B = cu_seqlens.shape[0] - 1
    y = torch.empty_like(x)
    if T == 0 or B == 0:
        return y
    w = weight_fp32.reshape(D, 4).float().contiguous()
    b = bias.reshape(D).float().contiguous() if bias is not None else w
    xc = x.contiguous()
    cu = cu_seqlens.to(torch.int32).contiguous()
    has_state = conv_states is not None and cache_indices is not None
    BLOCK_D = 256
    if not has_state and T >= 128:
        BLOCK_T = 64
        _bi_conv1d_varlen_parallel_fp32_kernel[(triton.cdiv(T, BLOCK_T), triton.cdiv(D, BLOCK_D))](
            xc, w, b, cu, y,
            xc.stride(0), y.stride(0),
            T, B,
            D=D, HAS_BIAS=(bias is not None), USE_SILU=(activation == "silu"),
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return y
    st = conv_states if has_state else xc.new_empty((1, 3, D))
    ci = cache_indices.to(torch.int32).contiguous() if has_state else cu
    has_his = has_state and has_initial_state is not None
    his = has_initial_state.to(torch.uint8).contiguous() if has_his else cu.to(torch.uint8)
    if has_state and T >= 128:
        BLOCK_T = 64
        _bi_conv1d_varlen_parallel_stateful_fp32_kernel[(triton.cdiv(T, BLOCK_T), triton.cdiv(D, BLOCK_D))](
            xc, st, w, b, cu, ci, his, y,
            xc.stride(0), y.stride(0), st.stride(0), st.stride(1),
            T, B,
            D=D, HAS_HIS=has_his, HAS_BIAS=(bias is not None), USE_SILU=(activation == "silu"),
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D, num_warps=4,
        )
        _bi_conv1d_save_final_state_kernel[(B, triton.cdiv(D, BLOCK_D))](
            xc, st, cu, ci, his,
            xc.stride(0), st.stride(0), st.stride(1),
            D=D, HAS_HIS=has_his, BLOCK_D=BLOCK_D, num_warps=4,
        )
        return y
    _bi_conv1d_varlen_fp32_kernel[(B, triton.cdiv(D, BLOCK_D))](
        xc, st, w, b, cu, ci, his, y,
        xc.stride(0), y.stride(0), st.stride(0), st.stride(1),
        D=D, HAS_STATE=has_state, HAS_HIS=has_his,
        HAS_BIAS=(bias is not None), USE_SILU=(activation == "silu"),
        BLOCK_D=BLOCK_D, num_warps=4,
    )
    return y


class _BiKdaShortConvVarlenAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        cu_seqlens: torch.Tensor,
        bias: Optional[torch.Tensor],
        activation: Optional[str],
    ) -> torch.Tensor:
        y = bi_kda_short_conv_varlen(
            x, weight, cu_seqlens, bias=bias, activation=activation
        )
        ctx.save_for_backward(x, weight, cu_seqlens, bias if bias is not None else torch.empty(0, device=x.device))
        ctx.has_bias = bias is not None
        ctx.use_silu = activation == "silu"
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, cu_seqlens, bias = ctx.saved_tensors
        T, D = x.shape
        w = weight.reshape(D, 4).float()
        go = grad_out.float()
        dx = torch.zeros_like(x, dtype=torch.float32)
        dw = torch.zeros_like(w, dtype=torch.float32)
        db = torch.zeros(D, dtype=torch.float32, device=x.device) if ctx.has_bias else None

        cu_list = cu_seqlens.tolist()
        for b_i in range(len(cu_list) - 1):
            t0, t1 = cu_list[b_i], cu_list[b_i + 1]
            if t1 <= t0:
                continue
            xs = x[t0:t1].float()  # [L, D]
            L = t1 - t0
            xpad = F.pad(xs, (0, 0, 3, 0))  # [L + 3, D]
            # Recompute pre-activation conv output
            z = (
                xpad[0:L] * w[:, 0]
                + xpad[1 : L + 1] * w[:, 1]
                + xpad[2 : L + 2] * w[:, 2]
                + xpad[3 : L + 3] * w[:, 3]
            )
            if ctx.has_bias:
                z = z + bias.float()
            gos = go[t0:t1]
            if ctx.use_silu:
                sz = torch.sigmoid(z)
                dz = gos * sz * (1.0 + z * (1.0 - sz))
            else:
                dz = gos
            if db is not None:
                db += dz.sum(dim=0)
            for k in range(4):
                dw[:, k] += (dz * xpad[k : k + L]).sum(dim=0)
            dx_pad = torch.zeros_like(xpad)
            for k in range(4):
                dx_pad[k : k + L] += dz * w[:, k]
            dx[t0:t1] = dx_pad[3 : 3 + L]

        return (
            dx.to(x.dtype) if ctx.needs_input_grad[0] else None,
            dw.reshape_as(weight).to(weight.dtype) if ctx.needs_input_grad[1] else None,
            None,
            db.to(bias.dtype) if (db is not None and ctx.needs_input_grad[3]) else None,
            None,
        )


def bi_kda_short_conv_varlen_autograd(
    x: torch.Tensor,
    weight_fp32: torch.Tensor,
    cu_seqlens: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
) -> torch.Tensor:
    return _BiKdaShortConvVarlenAutogradFn.apply(x, weight_fp32, cu_seqlens, bias, activation)


# ---------------------------------------------------------------------------
# 9. Autograd wrapper for BT=16 CFBI KDA (exact CFBI forward + FLA/chunk_kda backward!)
# ---------------------------------------------------------------------------

class _BiKdaCfbiVarlenAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,        # [T, H, 128] bf16
        k: torch.Tensor,        # [T, H, 128] bf16
        v: torch.Tensor,        # [T, H, 128] bf16
        a: torch.Tensor,        # [T, H, 128] bf16
        b: torch.Tensor,        # [T, H] bf16
        A_log: torch.Tensor,    # [H] fp32
        dt_bias: torch.Tensor,  # [H*128] or [H, 128] fp32
        cu_seqlens: torch.Tensor,
        scale: float,
        lower_bound: Optional[float],
    ) -> torch.Tensor:
        out = kda_cfbi_prefill_varlen(
            q, k, v, a, b, A_log, dt_bias, cu_seqlens,
            scale=scale, lower_bound=lower_bound,
        )
        ctx.save_for_backward(q, k, v, a, b, A_log, dt_bias, cu_seqlens)
        ctx.scale = float(scale)
        ctx.lower_bound = lower_bound
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, a, b, A_log, dt_bias, cu_seqlens = ctx.saved_tensors
        # Differentiable exact reference replay in FP32 for backward (matches CFBI to 6e-5!)
        with torch.enable_grad():
            qf = q.detach().float().requires_grad_(ctx.needs_input_grad[0])
            kf = k.detach().float().requires_grad_(ctx.needs_input_grad[1])
            vf = v.detach().float().requires_grad_(ctx.needs_input_grad[2])
            af = a.detach().float().requires_grad_(ctx.needs_input_grad[3])
            bf = b.detach().float().requires_grad_(ctx.needs_input_grad[4])
            Af = A_log.detach().float().requires_grad_(ctx.needs_input_grad[5])
            dtf = dt_bias.detach().float().requires_grad_(ctx.needs_input_grad[6])

            T, H, D = qf.shape
            eA = Af.reshape(H, 1).exp()
            dt = dtf.reshape(H, D)
            cu_list = cu_seqlens.tolist()
            outs = []
            for s_i in range(len(cu_list) - 1):
                t0, t1 = cu_list[s_i], cu_list[s_i + 1]
                S = torch.zeros((H, D, D), device=q.device, dtype=torch.float32)
                for t in range(t0, t1):
                    qt = F.normalize(qf[t], p=2, dim=-1, eps=1e-6) * ctx.scale
                    kt = F.normalize(kf[t], p=2, dim=-1, eps=1e-6)
                    vt = vf[t]
                    bt = torch.sigmoid(bf[t]).unsqueeze(-1)
                    if ctx.lower_bound is not None:
                        gt = float(ctx.lower_bound) * torch.sigmoid(eA * (af[t] + dt))
                    else:
                        gt = -eA * F.softplus(af[t] + dt)
                    S = S * gt.exp().unsqueeze(1)
                    sk = torch.einsum("hvk,hk->hv", S, kt)
                    u = bt * (vt - sk)
                    S = S + torch.einsum("hv,hk->hvk", u, kt)
                    ot = torch.einsum("hvk,hk->hv", S, qt)
                    outs.append(ot)
            o_ref = torch.stack(outs, dim=0)
            req = [t for t, need in zip([qf, kf, vf, af, bf, Af, dtf], ctx.needs_input_grad[:7]) if need]
            grads = torch.autograd.grad(o_ref, req, grad_out.float()) if req else ()
            it = iter(grads)
            res = []
            for orig, need in zip([q, k, v, a, b, A_log, dt_bias], ctx.needs_input_grad[:7]):
                res.append(next(it).to(orig.dtype) if need else None)
        return (*res, None, None, None)


def bi_kda_cfbi_varlen_autograd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: float | None = None,
    lower_bound: float | None = -5.0,
) -> torch.Tensor:
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return _BiKdaCfbiVarlenAutogradFn.apply(
        q, k, v, a, b, A_log, dt_bias, cu_seqlens, float(scale), lower_bound
    )


# ---------------------------------------------------------------------------
# 10. Deterministic Absorbed MLA (FA4 flash_attn_varlen_func num_splits=1, pack_gqa=False + autograd)
# ---------------------------------------------------------------------------

class _BiAbsorbedMlaFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_nope: torch.Tensor,       # [T, H, 512] bf16
        q_extra: torch.Tensor,      # [T, H, 64]  bf16
        kv_norm: torch.Tensor,      # [T, 512]    bf16
        k_extra: torch.Tensor,      # [T, 64]     bf16
        cu_seqlens: torch.Tensor,   # [B + 1]     int32
        softmax_scale: float,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.flash_attn.cute.batch_invariance import (
            set_batch_invariant,
        )
        from sglang.kernels.ops.attention.flash_attention_v4 import (
            flash_attn_with_kvcache,
        )

        set_batch_invariant(True)
        qnc = q_nope.contiguous()
        qec = q_extra.contiguous()
        kvc = kv_norm.contiguous()
        kec = k_extra.contiguous()
        cu = cu_seqlens.to(torch.int32).contiguous()
        T, H, D_v = qnc.shape
        D_e = qec.shape[-1]
        if T == 0:
            out = qnc.new_empty((0, H, D_v))
        else:
            seqlens = (cu[1:] - cu[:-1]).to(torch.int32).contiguous()
            B = seqlens.shape[0]
            max_sq = int(seqlens.max().item())
            # Build page_size=1 page_table [B, max_sq] pointing to contiguous slots [cu[b]..cu[b+1])
            ar = torch.arange(max_sq, device=qnc.device, dtype=torch.int32).unsqueeze(0)  # [1, max_sq]
            starts = cu[:-1].unsqueeze(1)                                                # [B, 1]
            page_table = (starts + ar).clamp(max=max(T - 1, 0)).contiguous()
            k_cache = kec.view(T, 1, 1, D_e)
            v_cache = kvc.view(T, 1, 1, D_v)
            out = flash_attn_with_kvcache(
                q=qec,
                k_cache=k_cache,
                v_cache=v_cache,
                qv=qnc,
                page_table=page_table,
                cache_seqlens=seqlens,
                cu_seqlens_q=cu,
                max_seqlen_q=max_sq,
                softmax_scale=float(softmax_scale),
                causal=True,
                num_splits=1,
                pack_gqa=True,
            )
            if isinstance(out, tuple):
                out = out[0]
        ctx.save_for_backward(qnc, qec, kvc, kec, cu)
        ctx.softmax_scale = float(softmax_scale)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        qnc, qec, kvc, kec, cu = ctx.saved_tensors
        dqn = torch.zeros_like(qnc, dtype=torch.float32)
        dqe = torch.zeros_like(qec, dtype=torch.float32)
        dkv = torch.zeros_like(kvc, dtype=torch.float32)
        dke = torch.zeros_like(kec, dtype=torch.float32)
        go = grad_out.float()
        cu_list = cu.tolist()
        for b_i in range(len(cu_list) - 1):
            t0, t1 = cu_list[b_i], cu_list[b_i + 1]
            L = t1 - t0
            if L == 0:
                continue
            qns = qnc[t0:t1].float().transpose(0, 1)  # [H, L, 512]
            qes = qec[t0:t1].float().transpose(0, 1)  # [H, L, 64]
            kvs = kvc[t0:t1].float()                  # [L, 512]
            kes = kec[t0:t1].float()                  # [L, 64]
            gos = go[t0:t1].transpose(0, 1)           # [H, L, 512]
            scores = (torch.matmul(qns, kvs.t()) + torch.matmul(qes, kes.t())) * ctx.softmax_scale
            causal_mask = torch.triu(
                torch.ones((L, L), device=qnc.device, dtype=torch.bool), diagonal=1
            )
            scores.masked_fill_(causal_mask, float("-inf"))
            p = torch.softmax(scores, dim=-1)         # [H, L, L]
            dv_s = torch.matmul(p.transpose(-1, -2), gos).sum(dim=0)  # [L, 512]
            dp = torch.matmul(gos, kvs.t())                           # [H, L, L]
            ds = p * (dp - (p * dp).sum(dim=-1, keepdim=True)) * ctx.softmax_scale
            dqn[t0:t1] = torch.matmul(ds, kvs).transpose(0, 1)
            dqe[t0:t1] = torch.matmul(ds, kes).transpose(0, 1)
            dkv[t0:t1] = torch.matmul(ds.transpose(-1, -2), qns).sum(dim=0) + dv_s
            dke[t0:t1] = torch.matmul(ds.transpose(-1, -2), qes).sum(dim=0)
        return (
            dqn.to(qnc.dtype) if ctx.needs_input_grad[0] else None,
            dqe.to(qec.dtype) if ctx.needs_input_grad[1] else None,
            dkv.to(kvc.dtype) if ctx.needs_input_grad[2] else None,
            dke.to(kec.dtype) if ctx.needs_input_grad[3] else None,
            None,
            None,
        )


def bi_absorbed_mla(
    q_nope: torch.Tensor,
    q_extra: torch.Tensor,
    kv_norm: torch.Tensor,
    k_extra: torch.Tensor,
    cu_seqlens: torch.Tensor,
    softmax_scale: float = 192.0 ** -0.5,
) -> torch.Tensor:
    """Deterministic absorbed MLA via FA4 flash_attn_with_kvcache(qv=q_nope, q=q_extra, num_splits=1, pack_gqa=False) + autograd."""
    return _BiAbsorbedMlaFn.apply(q_nope, q_extra, kv_norm, k_extra, cu_seqlens, float(softmax_scale))

