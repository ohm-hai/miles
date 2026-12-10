"""Fixed split-K SM100 tcgen05 batch-invariant & TP-invariant BF16 GEMM."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_CSRC = Path(__file__).parent / "csrc" / "bi_gemm_sm100.cu"


def _find_cutlass_includes() -> list[str]:
    import flashinfer

    base = Path(flashinfer.__file__).parent / "data" / "cutlass"
    incs = [str(base / "include"), str(base / "tools" / "util" / "include")]
    if not (base / "include").exists():
        raise RuntimeError(f"Could not locate CUTLASS SM100 headers at {base}")
    return incs


@lru_cache(maxsize=1)
def ext():
    cutlass_incs = _find_cutlass_includes()
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}a"
    build_dir = Path(f"/tmp/k3_bi_ext_build/bi_gemm_sm{arch}")
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=f"k3bi_gemm_sm{arch}",
        sources=[str(_CSRC)],
        extra_include_paths=cutlass_incs,
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-std=c++20",
            "--expt-relaxed-constexpr",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )


def split_count(K: int, N: int) -> int:
    """Deterministic global split-K count S(K, N).
    For all Kimi-K3 row-parallel projections (K in {3584, 4096, 6144, 7168, 8192, 12288, 33792}),
    K % 512 == 0 and S = 8 so every TP in {1, 2, 4, 8} owns an exact integer multiple of chunks!"""
    if K >= 3584 and K % 512 == 0:
        return 8
    return 1


def plan(K: int, N: int) -> tuple[int, int]:
    s, kc = ext().plan(int(K), split_count(int(K), int(N)))
    return int(s), int(kc)


def chunks(K: int, N: int) -> list[tuple[int, int]]:
    s, kc = plan(K, N)
    return [(j * kc, min(K, (j + 1) * kc)) for j in range(s) if j * kc < K]


def route(K: int, N: int) -> str:
    return "tcgen05"


def _launch(x: torch.Tensor, w: torch.Tensor, S: int, out_fp32: bool) -> torch.Tensor:
    return ext().gemm_sm100(x, w, int(S), bool(out_fp32))


@torch.library.custom_op("k3bi::gemm", mutates_args=())
def _gemm_op(x: torch.Tensor, w: torch.Tensor, S: int, out_fp32: bool) -> torch.Tensor:
    K, N = x.shape[1], w.shape[0]
    xc = x.contiguous()
    wc = w.contiguous()
    if K % 8 != 0:
        kpad = 8 - (K % 8)
        xc = torch.cat([xc, xc.new_zeros((xc.shape[0], kpad))], dim=1)
        wc = torch.cat([wc, wc.new_zeros((wc.shape[0], kpad))], dim=1)
    if N % 8 != 0:
        npad = 8 - (N % 8)
        wc = torch.cat([wc, wc.new_zeros((npad, wc.shape[1]))], dim=0)
        return _launch(xc, wc, S, out_fp32)[:, :N].contiguous()
    return _launch(xc, wc, S, out_fp32)


@_gemm_op.register_fake
def _(x, w, S, out_fp32):
    return x.new_empty(
        (x.shape[0], w.shape[0]),
        dtype=torch.float32 if out_fp32 else torch.bfloat16,
    )


def _gemm_setup_context(ctx, inputs, output):
    x, w, _S, _out_fp32 = inputs
    ctx.save_for_backward(x, w)


def _gemm_backward(ctx, grad_out):
    x, w = ctx.saved_tensors
    go = grad_out.to(x.dtype)
    gx = torch.matmul(go, w) if ctx.needs_input_grad[0] else None
    gw = torch.matmul(go.t(), x).to(w.dtype) if ctx.needs_input_grad[1] else None
    return gx, gw, None, None


_gemm_op.register_autograd(_gemm_backward, setup_context=_gemm_setup_context)


def _non_tp_split_count(K: int, N: int) -> int:
    """Split-K count for non-row-parallel (ColumnParallel / Replicated) projections.
    Default S=1 eliminates Split-K partial writes & ordered_sum_chunks_s8 while preserving
    exact 0.0 BI, PD, TP, and SGLang==Megatron invariance (set K3BI_GEMM_S1=0 for legacy S=8)."""
    if os.environ.get("K3BI_GEMM_S1", "1") != "0":
        return 1
    return split_count(K, N)


def bi_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    force_tcgen05: bool = True,
) -> torch.Tensor:
    """x [..., K] bf16 @ w[N, K].T -> bf16 [..., N]."""
    K, N = x.shape[-1], w.shape[0]
    y = _gemm_op(x.reshape(-1, K), w, _non_tp_split_count(K, N), False)
    return y.reshape(*x.shape[:-1], N)


def linear_f32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp32 [..., N] sum of the (K, N) split plan, no bf16 rounding."""
    K, N = x.shape[-1], w.shape[0]
    y = _gemm_op(x.reshape(-1, K), w, _non_tp_split_count(K, N), True)
    return y.reshape(*x.shape[:-1], N)


def bi_router(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return linear_f32(x, w)


def _bmm_launch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ext().bmm_sm100(a, b)


@torch.library.custom_op("k3bi::bmm", mutates_args=())
def _bmm_op(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    B, M, K = a.shape
    N = b.shape[2]
    if B == 0 or M == 0 or N == 0:
        return a.new_empty((B, M, N))
    if _non_tp_split_count(K, N) != 1 or K % 8 != 0 or N % 8 != 0:
        bt = b.transpose(1, 2).contiguous()
        return torch.stack([bi_linear(a[i], bt[i]) for i in range(B)], dim=0)
    return _bmm_launch(a, b)


@_bmm_op.register_fake
def _(a, b):
    return a.new_empty((a.shape[0], a.shape[1], b.shape[2]))


def _bmm_setup_context(ctx, inputs, output):
    a, b = inputs
    ctx.save_for_backward(a, b)


def _bmm_backward(ctx, grad_out):
    a, b = ctx.saved_tensors
    go = grad_out.to(a.dtype)
    ga = torch.bmm(go, b.transpose(1, 2)) if ctx.needs_input_grad[0] else None
    gb = torch.bmm(a.transpose(1, 2), go) if ctx.needs_input_grad[1] else None
    return ga, gb


_bmm_op.register_autograd(_bmm_backward, setup_context=_bmm_setup_context)


def bi_bmm_sm100(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Single-launch batched SM100 tcgen05 BF16 BMM: a [B, M, K] @ b [B, K, N] -> [B, M, N]."""
    return _bmm_op(a, b)


def chunk_partial(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """fp32 [M, N] partial of ONE chunk: x [M, kc] and w [N, kc] (S=1)."""
    return _gemm_op(x.contiguous(), w.contiguous(), 1, True)


def chunk_partials_batched(x: torch.Tensor, w: torch.Tensor, S: int) -> torch.Tensor:
    """Compute S equal K-chunk FP32 partials [S, M, N] in ONE batched tcgen05 launch."""
    K, N = x.shape[1], w.shape[0]
    xc = x.contiguous()
    wc = w.contiguous()
    if N % 8 != 0:
        npad = 8 - (N % 8)
        wc = torch.cat([wc, wc.new_zeros((npad, wc.shape[1]))], dim=0)
        return ext().gemm_sm100_chunks(xc, wc, int(S))[:, :, :N].contiguous()
    return ext().gemm_sm100_chunks(xc, wc, int(S))


def chunk_partials_batched_into(x: torch.Tensor, w: torch.Tensor, S: int, out: torch.Tensor) -> None:
    """Write S equal K-chunk FP32 partials directly into pre-allocated contiguous FP32 buffer."""
    ext().gemm_sm100_chunks_into(x.contiguous(), w.contiguous(), int(S), out)


def ordered_sum(
    partials: list[torch.Tensor],
    delta: torch.Tensor | None = None,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Left-to-right fp32 sum of chunk partials in global chunk order, single bf16 round."""
    run = partials[0].clone()
    for p in partials[1:]:
        run += p
    if delta is not None:
        run += delta.float()
    return run if out_fp32 else run.to(torch.bfloat16)
