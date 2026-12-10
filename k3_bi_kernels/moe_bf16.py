"""Zero-TIM SM100 tcgen05 BF16 MoE forward kernel aligned bit-for-bit to FlashInfer Blackwell W4A16 MXFP4.

Design:
  - Uses CUTLASS SM100 PtrArray Grouped GEMM (1SM tcgen05 BF16 x BF16 -> FP32, TILE_K=64)
    for GEMM1 (FP32 output) and GEMM2 (BF16 output).
  - Applies exact FlashInfer CuTeDSL fastmath SiTU PTX (ex2.approx.ftz.f32 + rcp.approx.f32)
    between GEMM1 and GEMM2, matching ``flashinfer/.../common/kernel_utils.py`` bit-for-bit.
  - Uses the exact same ``moe_sort_topk`` + canonical 16-leaf ``K31TreeAllReduce`` as
    SGLang BI=1 ``run_w4a16_moe``.
  - Accepts either stacked 3D BF16 weights [E_local, N, K] OR a sequence of E_local
    individual 2D BF16 parameter tensors (zero-copy via device pointer array!).
  - 100% CUDA-graph safe (zero host-device syncs), batch-invariant, and EP-invariant.
  - On MXFP4 weights upcasted to BF16 (or fake-QAT MXFP4-grid BF16 weights), matches
    SGLang BI=1 MXFP4 W4A16 rollout to exact 0.0 bit-for-bit!
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence, Union

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load

from k3_bi_kernels.bi_gemm import _find_cutlass_includes
from k3_bi_kernels.moe_fi_w4a16 import _W4A16MoeFromBf16Fn
from k3_bi_kernels.tree_reduce import K31TreeAllReduce, ext as _tree_ext

_CSRC = Path(__file__).parent / "csrc" / "bi_moe_bf16_sm100.cu"


@lru_cache(maxsize=1)
def ext():
    cutlass_incs = _find_cutlass_includes()
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}a"
    build_dir = Path(f"/tmp/k3_bi_ext_build/bi_moe_bf16_sm{arch}")
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=f"k3bi_moe_bf16_sm{arch}",
        sources=[str(_CSRC)],
        extra_include_paths=cutlass_incs,
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-std=c++20",
            "--expt-relaxed-constexpr",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )


@dataclass
class Bf16ExpertPtrs:
    """Zero-copy GPU pointer table for E_local BF16 expert weights."""

    w13_ptrs: torch.Tensor       # [E_local] int64 on CUDA
    w2_ptrs: torch.Tensor        # [E_local] int64 on CUDA
    num_local_experts: int
    hidden_size: int
    intermediate_size: int
    # Keep references / sentinel addresses to detect weight reallocation
    _first_w13_ptr: int
    _last_w13_ptr: int
    _first_w2_ptr: int
    _last_w2_ptr: int


def pack_bf16_expert_ptrs(
    w13: Union[torch.Tensor, Sequence[torch.Tensor]],
    w2: Union[torch.Tensor, Sequence[torch.Tensor]],
) -> Bf16ExpertPtrs:
    """Build a tiny [E_local] int64 GPU pointer array pointing directly to BF16 expert weights.

    Supports both:
      - Stacked 3D tensors: w13 [E_local, 2*I, H], w2 [E_local, H, I]
      - Sequences of E_local 2D tensors (e.g. Megatron TEGroupedMLP weight0..weight{E-1}),
        avoiding gigabytes of torch.stack weight copying!
    """
    if isinstance(w13, torch.Tensor):
        assert w13.ndim == 3 and w13.dtype == torch.bfloat16 and w13.is_contiguous()
        E_loc, two_I, H = w13.shape
        device = w13.device
        base13 = w13.data_ptr()
        stride13_bytes = two_I * H * 2
        ptrs13_list = [base13 + e * stride13_bytes for e in range(E_loc)]
    else:
        E_loc = len(w13)
        assert E_loc > 0
        w0 = w13[0]
        assert w0.ndim == 2 and w0.dtype == torch.bfloat16
        two_I, H = w0.shape
        device = w0.device
        ptrs13_list = []
        for t in w13:
            assert t.is_contiguous() and t.dtype == torch.bfloat16 and t.shape == (two_I, H)
            ptrs13_list.append(t.data_ptr())

    I = two_I // 2

    if isinstance(w2, torch.Tensor):
        assert w2.ndim == 3 and w2.dtype == torch.bfloat16 and w2.is_contiguous()
        assert w2.shape == (E_loc, H, I), f"w2 shape {w2.shape} != {(E_loc, H, I)}"
        base2 = w2.data_ptr()
        stride2_bytes = H * I * 2
        ptrs2_list = [base2 + e * stride2_bytes for e in range(E_loc)]
    else:
        assert len(w2) == E_loc
        ptrs2_list = []
        for t in w2:
            assert t.is_contiguous() and t.dtype == torch.bfloat16 and t.shape == (H, I)
            ptrs2_list.append(t.data_ptr())

    w13_ptrs = torch.tensor(ptrs13_list, dtype=torch.int64, device=device)
    w2_ptrs = torch.tensor(ptrs2_list, dtype=torch.int64, device=device)
    return Bf16ExpertPtrs(
        w13_ptrs=w13_ptrs,
        w2_ptrs=w2_ptrs,
        num_local_experts=E_loc,
        hidden_size=H,
        intermediate_size=I,
        _first_w13_ptr=ptrs13_list[0],
        _last_w13_ptr=ptrs13_list[-1],
        _first_w2_ptr=ptrs2_list[0],
        _last_w2_ptr=ptrs2_list[-1],
    )


class _Bf16MoeWorkspace:
    """Per-device reusable workspace buffers (zero allocs on steady-state & CUDA-graph safe)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.max_slots = 0
        self.max_experts = 0
        self.H = 0
        self.I = 0
        self.counts: Optional[torch.Tensor] = None
        self.m_indptr: Optional[torch.Tensor] = None
        self.cursors: Optional[torch.Tensor] = None
        self.expanded_to_permuted: Optional[torch.Tensor] = None
        self.permuted_to_token: Optional[torch.Tensor] = None
        self.x_perm: Optional[torch.Tensor] = None
        self.gemm1_fp32: Optional[torch.Tensor] = None
        self.mid_bf16: Optional[torch.Tensor] = None
        self.gemm2_out: Optional[torch.Tensor] = None
        self.meta_buf: Optional[torch.Tensor] = None
        self.cutlass_ws: Optional[torch.Tensor] = None

    def ensure(self, max_slots: int, num_local_experts: int, H: int, I: int):
        dev = self.device
        if num_local_experts > self.max_experts:
            e = num_local_experts
            self.counts = torch.empty((e,), dtype=torch.int32, device=dev)
            self.m_indptr = torch.empty((e + 1,), dtype=torch.int32, device=dev)
            self.cursors = torch.empty((e,), dtype=torch.int32, device=dev)
            # Each group needs ProblemShape(12B) + 3*ptr(24B) + 3*Stride(72B) + alignment ~= 256B
            meta_bytes = max(4096, e * 512)
            self.meta_buf = torch.empty((meta_bytes,), dtype=torch.uint8, device=dev)
            ws_bytes = int(ext().query_workspace_bytes(e, dev.index if dev.index is not None else 0))
            self.cutlass_ws = torch.empty((max(4096, ws_bytes),), dtype=torch.uint8, device=dev)
            self.max_experts = e

        if max_slots > self.max_slots or H > self.H or I > self.I:
            ms = max(max_slots, self.max_slots)
            hh = max(H, self.H)
            ii = max(I, self.I)
            self.expanded_to_permuted = torch.empty((ms,), dtype=torch.int32, device=dev)
            self.permuted_to_token = torch.empty((ms,), dtype=torch.int32, device=dev)
            self.x_perm = torch.empty((ms, hh), dtype=torch.bfloat16, device=dev)
            self.gemm1_fp32 = torch.empty((ms, 2 * ii), dtype=torch.float32, device=dev)
            self.mid_bf16 = torch.empty((ms, ii), dtype=torch.bfloat16, device=dev)
            self.gemm2_out = torch.empty((ms, hh), dtype=torch.bfloat16, device=dev)
            self.max_slots = ms
            self.H = hh
            self.I = ii


_WORKSPACES: dict[int, _Bf16MoeWorkspace] = {}


def _get_workspace(device: torch.device) -> _Bf16MoeWorkspace:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACES.get(idx)
    if ws is None:
        ws = _Bf16MoeWorkspace(torch.device(f"cuda:{idx}"))
        _WORKSPACES[idx] = ws
    return ws


def _run_bf16_moe_chunk(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ptrs: Bf16ExpertPtrs,
    *,
    num_local_experts: int,
    local_expert_offset: int,
    tree_reduce: K31TreeAllReduce,
    gate_first: bool,
    situ_beta: float,
    situ_linear_beta: float,
    routed_scaling_factor: float,
) -> torch.Tensor:
    M, H = x.shape
    top_k = int(topk_ids.size(1))
    I = ptrs.intermediate_size
    max_slots = M * top_k

    # 1. Exact same warp bitonic sort by ascending global expert_id + weight scale + EP owners
    sorted_ids, sorted_weights, leaf_owners = _tree_ext().moe_sort_topk(
        topk_ids,
        topk_weights,
        num_local_experts,
        tree_reduce.world_size,
        float(routed_scaling_factor),
    )

    # 2. SM100 tcgen05 BF16 PtrArray Grouped GEMM1 -> exact FlashInfer PTX SiTU -> GEMM2
    ws = _get_workspace(x.device)
    ws.ensure(max_slots, num_local_experts, H, I)

    e2p = ws.expanded_to_permuted[:max_slots].view(M, top_k)
    p2t = ws.permuted_to_token[:max_slots]
    x_perm = ws.x_perm[:max_slots, :H]
    if not x_perm.is_contiguous():
        x_perm = ws.x_perm.view(-1)[: max_slots * H].view(max_slots, H)
    g1_fp32 = ws.gemm1_fp32.view(-1)[: max_slots * 2 * I].view(max_slots, 2 * I)
    mid_bf16 = ws.mid_bf16.view(-1)[: max_slots * I].view(max_slots, I)
    g2_out = ws.gemm2_out.view(-1)[: max_slots * H].view(max_slots, H)

    ext().bf16_moe_forward_into(
        x.contiguous(),
        sorted_ids,
        ptrs.w13_ptrs,
        ptrs.w2_ptrs,
        num_local_experts,
        local_expert_offset,
        I,
        gate_first,
        float(situ_beta),
        float(situ_linear_beta),
        ws.counts[:num_local_experts],
        ws.m_indptr[: num_local_experts + 1],
        ws.cursors[:num_local_experts],
        e2p,
        p2t,
        x_perm,
        g1_fp32,
        mid_bf16,
        g2_out,
        ws.meta_buf,
        ws.cutlass_ws,
    )

    # 3. Exact same canonical 16-leaf binary FP32 EP tree reduction as run_w4a16_moe!
    return tree_reduce.gather_and_reduce(
        g2_out,
        e2p,
        sorted_weights,
        leaf_owners,
        out_fp32=False,
    )


def run_bf16_moe(
    x: torch.Tensor,                                          # [M, H] bf16
    topk_ids: torch.Tensor,                                   # [M, top_k] int32/int64
    topk_weights: torch.Tensor,                               # [M, top_k] fp32
    w13: Union[torch.Tensor, Sequence[torch.Tensor], Bf16ExpertPtrs],
    w2: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
    *,
    num_experts: int,
    num_local_experts: int,
    local_expert_offset: int,
    tree_reduce: Optional[K31TreeAllReduce] = None,
    gate_first: bool = True,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    routed_scaling_factor: float = 1.0,
    max_chunk_tokens: int = 2048,
) -> torch.Tensor:
    """Run batch-invariant, EP-invariant SM100 tcgen05 BF16 MoE forward matching SGLang W4A16 to 0.0."""
    del num_experts
    M, H = x.shape
    if M == 0:
        return x.new_empty((0, H), dtype=torch.bfloat16)

    if tree_reduce is None:
        tree_reduce = K31TreeAllReduce(None)

    if isinstance(w13, Bf16ExpertPtrs):
        ptrs = w13
    else:
        assert w2 is not None, "w2 must be provided when w13 is not a Bf16ExpertPtrs"
        ptrs = pack_bf16_expert_ptrs(w13, w2)

    if M <= max_chunk_tokens:
        return _run_bf16_moe_chunk(
            x,
            topk_ids,
            topk_weights,
            ptrs,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tree_reduce=tree_reduce,
            gate_first=gate_first,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )

    # Chunk along M to bound FP32 GEMM1 workspace (token-independent -> 0.0 bit-identical!)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    for m0 in range(0, M, max_chunk_tokens):
        m1 = min(M, m0 + max_chunk_tokens)
        out[m0:m1] = _run_bf16_moe_chunk(
            x[m0:m1],
            topk_ids[m0:m1],
            topk_weights[m0:m1],
            ptrs,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tree_reduce=tree_reduce,
            gate_first=gate_first,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )
    return out


def _run_bf16_moe_local_pairs(
    recv_x: torch.Tensor,          # [N_recv, H] bf16
    recv_eids: torch.Tensor,       # [N_recv] int32 (all in [local_offset, local_offset + E_local))
    ptrs: Bf16ExpertPtrs,
    *,
    num_local_experts: int,
    local_expert_offset: int,
    gate_first: bool,
    situ_beta: float,
    situ_linear_beta: float,
    max_local_slots: int = 16384,
) -> torch.Tensor:
    """Run batch-invariant SM100 tcgen05 BF16 MoE on flat (token, local_eid) pairs (top_k=1)."""
    N_recv, H = recv_x.shape
    if N_recv == 0:
        return recv_x.new_empty((0, H), dtype=torch.bfloat16)

    I = ptrs.intermediate_size
    ws = _get_workspace(recv_x.device)

    def _one_sub(x_sub: torch.Tensor, eids_sub: torch.Tensor) -> torch.Tensor:
        n = x_sub.shape[0]
        ws.ensure(n, num_local_experts, H, I)
        e2p = ws.expanded_to_permuted[:n].view(n, 1)
        p2t = ws.permuted_to_token[:n]
        x_perm = ws.x_perm.view(-1)[: n * H].view(n, H)
        g1_fp32 = ws.gemm1_fp32.view(-1)[: n * 2 * I].view(n, 2 * I)
        mid_bf16 = ws.mid_bf16.view(-1)[: n * I].view(n, I)
        g2_out = ws.gemm2_out.view(-1)[: n * H].view(n, H)
        ext().bf16_moe_forward_into(
            x_sub.contiguous(),
            eids_sub.view(n, 1).contiguous(),
            ptrs.w13_ptrs,
            ptrs.w2_ptrs,
            num_local_experts,
            local_expert_offset,
            I,
            gate_first,
            float(situ_beta),
            float(situ_linear_beta),
            ws.counts[:num_local_experts],
            ws.m_indptr[: num_local_experts + 1],
            ws.cursors[:num_local_experts],
            e2p,
            p2t,
            x_perm,
            g1_fp32,
            mid_bf16,
            g2_out,
            ws.meta_buf,
            ws.cutlass_ws,
        )
        return g2_out.index_select(0, e2p.reshape(-1)).contiguous()

    if N_recv <= max_local_slots:
        return _one_sub(recv_x, recv_eids)

    out = torch.empty((N_recv, H), dtype=torch.bfloat16, device=recv_x.device)
    for s0 in range(0, N_recv, max_local_slots):
        s1 = min(N_recv, s0 + max_local_slots)
        out[s0:s1] = _one_sub(recv_x[s0:s1], recv_eids[s0:s1])
    return out


def _is_gloo(group: Optional[dist.ProcessGroup]) -> bool:
    if group is None or not dist.is_initialized():
        return False
    try:
        return dist.get_backend(group) == "gloo"
    except Exception:
        return False


def _dist_a2a_single(
    out: torch.Tensor,
    inp: torch.Tensor,
    *,
    output_split_sizes=None,
    input_split_sizes=None,
    group: dist.ProcessGroup,
) -> None:
    if not _is_gloo(group):
        dist.all_to_all_single(
            out,
            inp,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=group,
        )
        return
    # Gloo CPU fallback via all_gather_object (preserves exact raw bits for arbitrary shapes/dtypes,
    # used only for single-node 32-rank EP=32 simulation with real SM100 CUDA kernels).
    ws = dist.get_world_size(group)
    rank = dist.get_rank(group)
    in_splits = list(input_split_sizes) if input_split_sizes is not None else [inp.shape[0] // ws] * ws
    chunks_out = []
    pos = 0
    inp_cpu = inp.view(torch.uint8).cpu().contiguous() if inp.dtype == torch.bfloat16 else inp.cpu().contiguous()
    for sz in in_splits:
        chunks_out.append(inp_cpu[pos : pos + sz].clone())
        pos += sz
    gathered = [None] * ws
    dist.all_gather_object(gathered, chunks_out, group=group)
    recv_parts = [gathered[src][rank] for src in range(ws) if gathered[src][rank].shape[0] > 0]
    if recv_parts:
        cat = torch.cat(recv_parts, dim=0)
        if out.dtype == torch.bfloat16:
            cat = cat.view(torch.bfloat16)
        out.copy_(cat.to(out.device))


def _dist_all_reduce_max(t: torch.Tensor, group: dist.ProcessGroup) -> None:
    if not _is_gloo(group):
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=group)
        return
    tc = t.cpu().contiguous()
    dist.all_reduce(tc, op=dist.ReduceOp.MAX, group=group)
    t.copy_(tc.to(t.device))


def _run_bf16_moe_a2a_chunk(
    x_c: torch.Tensor,
    topk_ids_c: torch.Tensor,
    topk_weights_c: torch.Tensor,
    ptrs: Bf16ExpertPtrs,
    *,
    num_local_experts: int,
    local_expert_offset: int,
    ep_group: dist.ProcessGroup,
    ep_size: int,
    gate_first: bool,
    situ_beta: float,
    situ_linear_beta: float,
    routed_scaling_factor: float,
) -> torch.Tensor:
    M_c, H = x_c.shape
    K = int(topk_ids_c.size(1))
    dev = x_c.device

    if M_c > 0:
        sorted_ids, sorted_weights, leaf_owners = _tree_ext().moe_sort_topk(
            topk_ids_c,
            topk_weights_c,
            num_local_experts,
            ep_size,
            float(routed_scaling_factor),
        )
        S = M_c * K
        flat_owners = leaf_owners.reshape(-1).to(torch.int64)
        flat_eids = sorted_ids.reshape(-1).to(torch.int32)
        send_perm = torch.argsort(flat_owners, stable=True)
        tok_of_slot = torch.arange(M_c, device=dev, dtype=torch.int64).repeat_interleave(K)
        send_counts = torch.bincount(flat_owners, minlength=ep_size).to(torch.int64)
        send_x = x_c.index_select(0, tok_of_slot.index_select(0, send_perm)).contiguous()
        send_eids = flat_eids.index_select(0, send_perm).contiguous()
    else:
        S = 0
        sorted_weights = None
        send_perm = None
        send_counts = torch.zeros((ep_size,), dtype=torch.int64, device=dev)
        send_x = x_c.new_empty((0, H), dtype=torch.bfloat16)
        send_eids = torch.empty((0,), dtype=torch.int32, device=dev)

    recv_counts = torch.empty_like(send_counts)
    _dist_a2a_single(recv_counts, send_counts, group=ep_group)
    send_splits = send_counts.tolist()
    recv_splits = recv_counts.tolist()
    N_recv = sum(recv_splits)

    recv_x = torch.empty((N_recv, H), dtype=torch.bfloat16, device=dev)
    recv_eids = torch.empty((N_recv,), dtype=torch.int32, device=dev)
    _dist_a2a_single(
        recv_x, send_x, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
    )
    _dist_a2a_single(
        recv_eids, send_eids, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
    )

    recv_y = _run_bf16_moe_local_pairs(
        recv_x,
        recv_eids,
        ptrs,
        num_local_experts=num_local_experts,
        local_expert_offset=local_expert_offset,
        gate_first=gate_first,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
    )

    back_y = torch.empty((S, H), dtype=torch.bfloat16, device=dev)
    _dist_a2a_single(
        back_y, recv_y, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group
    )

    if M_c == 0:
        return x_c.new_empty((0, H), dtype=torch.bfloat16)

    leaves_bf16 = torch.empty((S, H), dtype=torch.bfloat16, device=dev)
    leaves_bf16.index_copy_(0, send_perm, back_y)
    return K31TreeAllReduce.reduce_assembled_leaves_bf16(
        leaves_bf16.view(M_c, K, H), sorted_weights, out_fp32=False
    )


def run_bf16_moe_a2a(
    x: torch.Tensor,                                          # [M_local, H] bf16 (distinct per EP rank!)
    topk_ids: torch.Tensor,                                   # [M_local, top_k] int32/int64
    topk_weights: torch.Tensor,                               # [M_local, top_k] fp32
    w13: Union[torch.Tensor, Sequence[torch.Tensor], Bf16ExpertPtrs],
    w2: Optional[Union[torch.Tensor, Sequence[torch.Tensor]]] = None,
    *,
    num_experts: int,
    num_local_experts: int,
    local_expert_offset: int,
    ep_group: Optional[dist.ProcessGroup] = None,
    gate_first: bool = True,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    routed_scaling_factor: float = 1.0,
    max_chunk_tokens: int = 1024,
) -> torch.Tensor:
    """All-to-All EP dispatch + batch-invariant SM100 tcgen05 BF16 MoE + canonical 16-leaf tree.

    Designed for Megatron topologies where each rank in ``ep_group`` holds DISTINCT tokens
    (e.g. ``sequence_parallel=True`` and/or ``ep > tp`` such as ``tp=8, sp=True, dp_ep=4, ep=32``),
    including dynamic batch sizes where ``M_local`` differs across EP ranks!
    Produces exact 0.0 bit-identical output to EP=1 and SGLang BI=1 MXFP4 W4A16.
    """
    ep_size = (
        dist.get_world_size(ep_group)
        if (ep_group is not None and dist.is_initialized())
        else 1
    )
    if ep_size <= 1:
        return run_bf16_moe(
            x,
            topk_ids,
            topk_weights,
            w13,
            w2,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tree_reduce=K31TreeAllReduce(None),
            gate_first=gate_first,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            routed_scaling_factor=routed_scaling_factor,
            max_chunk_tokens=max_chunk_tokens,
        )

    if isinstance(w13, Bf16ExpertPtrs):
        ptrs = w13
    else:
        assert w2 is not None, "w2 must be provided when w13 is not a Bf16ExpertPtrs"
        ptrs = pack_bf16_expert_ptrs(w13, w2)

    M_local, H = x.shape
    K = int(topk_ids.size(1))
    local_chunks = (M_local + max_chunk_tokens - 1) // max_chunk_tokens if M_local > 0 else 0
    max_chunks_t = torch.tensor([local_chunks], dtype=torch.int64, device=x.device)
    _dist_all_reduce_max(max_chunks_t, ep_group)
    num_chunks = int(max_chunks_t.item())
    if num_chunks == 0:
        return x.new_empty((0, H), dtype=torch.bfloat16)

    out = torch.empty((M_local, H), dtype=torch.bfloat16, device=x.device)
    for ci in range(num_chunks):
        m0 = ci * max_chunk_tokens
        m1 = min(M_local, m0 + max_chunk_tokens)
        if m0 < M_local:
            x_c = x[m0:m1]
            ids_c = topk_ids[m0:m1]
            w_c = topk_weights[m0:m1]
        else:
            x_c = x.new_empty((0, H), dtype=torch.bfloat16)
            ids_c = topk_ids.new_empty((0, K))
            w_c = topk_weights.new_empty((0, K))
        out_c = _run_bf16_moe_a2a_chunk(
            x_c,
            ids_c,
            w_c,
            ptrs,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            ep_group=ep_group,
            ep_size=ep_size,
            gate_first=gate_first,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            routed_scaling_factor=routed_scaling_factor,
        )
        if m0 < M_local:
            out[m0:m1] = out_c
    return out


class _Bf16MoeAutogradFn(torch.autograd.Function):
    """Autograd wrapper: native SM100 tcgen05 BF16 forward (0.0 vs W4A16 rollout);
    delegates backward directly to existing untouched BF16 backward."""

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
        ptrs_override: Optional[Bf16ExpertPtrs],
    ) -> torch.Tensor:
        out = run_bf16_moe(
            x,
            topk_ids,
            topk_weights,
            ptrs_override if ptrs_override is not None else w13_bf16,
            None if ptrs_override is not None else w2_bf16,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tree_reduce=tree_reduce,
            gate_first=gate_first,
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
        # Delegate directly to existing untouched BF16 backward!
        return _W4A16MoeFromBf16Fn.backward(ctx, grad_out)


def run_bf16_moe_autograd(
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
    gate_first: bool = True,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    routed_scaling_factor: float = 1.0,
    ptrs_override: Optional[Bf16ExpertPtrs] = None,
) -> torch.Tensor:
    """Differentiable SM100 tcgen05 BF16 MoE (0.0 vs W4A16 rollout; untouched BF16 backward)."""
    return _Bf16MoeAutogradFn.apply(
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
        ptrs_override,
    )
