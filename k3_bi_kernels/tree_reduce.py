"""CUDA-graph-safe deterministic TP & EP tree reductions (single-node NVLink symm_mem + multi-node NCCL).

Single-node (world_size <= 8 with NVLink P2P):
  - Uses 1-barrier double-buffered NVLink symmetric memory kernels (zero NCCL overhead).

Multi-node / arbitrary world_size (e.g., 4-node EP=32 or cross-node TP):
  - Automatically falls back to bit-exact NCCL collectives:
      * EP tree: each rank scatters ONLY its owned BF16 leaves into a zeroed [M, K_slots, H]
        buffer; since every leaf has at most ONE owner across all EP ranks,
        ``dist.all_reduce(leaves.view(int32), op=SUM)`` is 100% bit-exact (preserves all BF16
        bits including -0.0, zero FP rounding, CUDA-graph safe, 2x less IB traffic than FP32!),
        followed by the exact same local 4-level binary FP32 reduction tree!
      * TP ordered: ``dist.all_gather_into_tensor`` of [S_local, M, N] FP32 partials followed by
        the exact same fixed 0..S_total-1 left-to-right FP32 sum!
  - Set ``K3BI_FORCE_NCCL_TREE=1`` or ``K3BI_FORCE_NCCL_TP=1`` to force the multi-node path on
    single-node hardware for bit-exact equivalence testing.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.utils.cpp_extension import load

from k3_bi_kernels.bi_gemm import (
    bi_linear,
    chunk_partials_batched,
    chunk_partials_batched_into,
    split_count,
)

_CSRC = Path(__file__).parent / "csrc" / "tree_reduce.cu"

# NVLink symmetric pools. The EP slot fits ceil(32768 / 8) * 16 * 3584 BF16
# leaves, so 32k prefill stays on the row-sharded combine path.
# - TP: 16M*2 (128 MB double-buffered decode/small-M) + 128M (512 MB prefill_in, fits 16k untiled!)
#       + 8M (32 MB L2-hot prefill_out BF16 shard) = 168M floats (672 MB).
# - EP: 224M floats (896 MiB = two slots of 112M floats / 224M BF16).
_TP_1BAR_SLOT_FLOATS = 16 * 1024 * 1024
_TP_PREFILL_IN_FLOATS = 128 * 1024 * 1024
_TP_PREFILL_OUT_FLOATS = 8 * 1024 * 1024
_TP_SYMM_FLOATS = 2 * _TP_1BAR_SLOT_FLOATS + _TP_PREFILL_IN_FLOATS + _TP_PREFILL_OUT_FLOATS
_EP_SYMM_FLOATS = 224 * 1024 * 1024
_DEFAULT_SYMM_FLOATS = _EP_SYMM_FLOATS
_MAX_SYMM_RANKS = 8
_NCCL_MOE_CHUNK_M = 2048


@lru_cache(maxsize=1)
def ext():
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    build_dir = Path(f"/tmp/k3_bi_ext_build/tree_reduce_sm{arch}")
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=f"k3bi_tree_reduce_sm{arch}",
        sources=[str(_CSRC)],
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-std=c++20",
        ],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )


def _is_gloo(group: Optional[dist.ProcessGroup]) -> bool:
    if group is None or not dist.is_initialized():
        return False
    try:
        return dist.get_backend(group) == "gloo"
    except Exception:
        return False


def _dist_all_gather_into(
    gathered: torch.Tensor, local: torch.Tensor, group: Optional[dist.ProcessGroup]
) -> None:
    if not _is_gloo(group):
        dist.all_gather_into_tensor(gathered, local, group=group)
        return
    # Gloo CPU staging for single-node multi-rank (e.g. world_size=32) verification
    # View bf16 as int16 so gloo preserves exact raw bits on CPU.
    if local.dtype == torch.bfloat16:
        lc_cpu = local.view(torch.uint8).cpu().contiguous()
        parts = [torch.empty_like(lc_cpu) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, lc_cpu, group=group)
        gathered.copy_(torch.stack(parts, dim=0).view(torch.bfloat16).to(gathered.device))
    else:
        lc_cpu = local.cpu().contiguous()
        parts = [torch.empty_like(lc_cpu) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, lc_cpu, group=group)
        gathered.copy_(torch.stack(parts, dim=0).to(gathered.device))


def _dist_all_reduce_sum(tensor: torch.Tensor, group: Optional[dist.ProcessGroup]) -> None:
    if not _is_gloo(group):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        return
    t_cpu = tensor.cpu().contiguous()
    dist.all_reduce(t_cpu, op=dist.ReduceOp.SUM, group=group)
    tensor.copy_(t_cpu.to(tensor.device))


class _SymmPool:
    """Per-ProcessGroup NVLink symmetric-memory pool with automatic multi-node NCCL fallback."""

    def __init__(
        self,
        group: Optional[dist.ProcessGroup],
        kind: str,
        num_floats: Optional[int] = None,
    ):
        if num_floats is None:
            num_floats = _TP_SYMM_FLOATS if kind == "tp" else _EP_SYMM_FLOATS
        self.group = group
        self.kind = kind
        if kind == "tp":
            self.slot_capacity = _TP_1BAR_SLOT_FLOATS
            self.prefill_in_off = 2 * _TP_1BAR_SLOT_FLOATS
            self.prefill_in_floats = _TP_PREFILL_IN_FLOATS
            self.prefill_out_off = self.prefill_in_off + _TP_PREFILL_IN_FLOATS
            self.prefill_out_floats = _TP_PREFILL_OUT_FLOATS
        else:
            self.slot_capacity = num_floats // 2
            self.prefill_in_off = 0
            self.prefill_in_floats = 0
            self.prefill_out_off = 0
            self.prefill_out_floats = 0
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.buf = None
        self.hdl = None
        self.buf_ptrs: list[int] = []
        self.sig_ptrs: list[int] = []
        self.dev_epoch = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.capacity = num_floats
        self.use_nccl = False

        if group is None or not dist.is_initialized() or dist.get_world_size(group) == 1:
            self.world_size = 1
            self.rank = 0
            return

        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)

        force_nccl = (
            (kind == "ep" and os.environ.get("K3BI_FORCE_NCCL_TREE", "0") == "1")
            or (kind == "tp" and os.environ.get("K3BI_FORCE_NCCL_TP", "0") == "1")
            or os.environ.get("K3BI_FORCE_NCCL", "0") == "1"
        )
        if force_nccl or self.world_size > _MAX_SYMM_RANKS or _is_gloo(group):
            self.use_nccl = True
            return

        # Attempt NVLink symmetric memory rendezvous; gracefully fall back to multi-node NCCL
        # when the ProcessGroup spans multiple nodes (no NVLink P2P access).
        try:
            buf = symm_mem.empty(num_floats, dtype=torch.float32, device=self.device)
            hdl = symm_mem.rendezvous(buf, group)
            buf_ptrs = [int(p) for p in hdl.buffer_ptrs]
            sig_ptrs = [int(p) for p in hdl.signal_pad_ptrs]
            if len(buf_ptrs) != self.world_size or any(p == 0 for p in buf_ptrs):
                self.use_nccl = True
            else:
                self.buf = buf
                self.hdl = hdl
                self.buf_ptrs = buf_ptrs
                self.sig_ptrs = sig_ptrs
        except Exception:
            self.use_nccl = True


# Cache one pool per (id(group), kind, force_nccl_flag)
_POOLS: dict[tuple[int, str, bool], _SymmPool] = {}


def _get_pool(group: Optional[dist.ProcessGroup], kind: str) -> _SymmPool:
    force_flag = (
        (kind == "ep" and os.environ.get("K3BI_FORCE_NCCL_TREE", "0") == "1")
        or (kind == "tp" and os.environ.get("K3BI_FORCE_NCCL_TP", "0") == "1")
        or os.environ.get("K3BI_FORCE_NCCL", "0") == "1"
    )
    key = (id(group) if group is not None else 0, kind, force_flag)
    pool = _POOLS.get(key)
    if pool is None:
        pool = _SymmPool(group, kind)
        _POOLS[key] = pool
    return pool


class K31TpOrdered:
    """TP-invariant RowParallelLinear collective (NVLink symm_mem intra-node + NCCL multi-node).

    Guarantees exact max|Δ| == 0.0 across tp in {1, 2, 4, 8} (and arbitrary multi-node TP),
    and is 100% CUDA-graph safe.
    """

    def __init__(self, group: Optional[dist.ProcessGroup] = None):
        self.group = group
        self.pool = _get_pool(group, "tp")
        self.world_size = self.pool.world_size
        self.rank = self.pool.rank

    def _reduce_partials_nccl(
        self, local_partials: torch.Tensor, *, out_fp32: bool = False
    ) -> torch.Tensor:
        S_local, M, N = local_partials.shape
        lc = local_partials.contiguous()
        ws = self.world_size
        # Bound gathered buffer to <= 256 MB (64M floats) by tiling along M when large
        max_m = max(1, (64 * 1024 * 1024) // max(1, ws * S_local * N))
        if M <= max_m:
            gathered = torch.empty((ws, S_local, M, N), dtype=torch.float32, device=lc.device)
            _dist_all_gather_into(gathered, lc, self.group)
            return ext().tp_ordered_reduce_gathered(
                gathered.view(ws * S_local, M, N), out_fp32
            )
        outs = []
        for m0 in range(0, M, max_m):
            m1 = min(M, m0 + max_m)
            sub = lc[:, m0:m1, :].contiguous()
            gathered = torch.empty((ws, S_local, m1 - m0, N), dtype=torch.float32, device=lc.device)
            _dist_all_gather_into(gathered, sub, self.group)
            outs.append(
                ext().tp_ordered_reduce_gathered(
                    gathered.view(ws * S_local, m1 - m0, N), out_fp32
                )
            )
        return torch.cat(outs, dim=0)

    def reduce_partials(self, local_partials: torch.Tensor, *, out_fp32: bool = False) -> torch.Tensor:
        """Reduce [S_local, M, N] FP32 partials in fixed global order 0..S_total-1."""
        S_local, M, N = local_partials.shape
        if M == 0 or N == 0:
            return local_partials.new_empty(
                (M, N), dtype=torch.float32 if out_fp32 else torch.bfloat16
            )
        MN = M * N
        if self.world_size == 1:
            lc = local_partials.contiguous()
            ptrs = [int(lc.data_ptr())]
            return ext().tp_ordered_reduce_db(
                lc, ptrs, ptrs, self.pool.dev_epoch, 0, 0, M, N, S_local, MN, out_fp32
            )

        if self.pool.use_nccl:
            return self._reduce_partials_nccl(local_partials, out_fp32=out_fp32)

        need = S_local * MN
        slot_cap = self.pool.slot_capacity
        if need <= slot_cap:
            return ext().tp_ordered_reduce_db(
                local_partials,
                self.pool.buf_ptrs,
                self.pool.sig_ptrs,
                self.pool.dev_epoch,
                self.rank,
                slot_cap,
                M,
                N,
                S_local,
                MN,
                out_fp32,
            )

        # Large prefill fallback: tile along M so we never exceed one double-buffer slot
        max_m = max(1, slot_cap // (S_local * N))
        outs = []
        for m0 in range(0, M, max_m):
            m1 = min(M, m0 + max_m)
            sub = local_partials[:, m0:m1, :].contiguous()
            sub_mn = (m1 - m0) * N
            outs.append(
                ext().tp_ordered_reduce_db(
                    sub,
                    self.pool.buf_ptrs,
                    self.pool.sig_ptrs,
                    self.pool.dev_epoch,
                    self.rank,
                    slot_cap,
                    m1 - m0,
                    N,
                    S_local,
                    sub_mn,
                    out_fp32,
                )
            )
        return torch.cat(outs, dim=0)

    def row_parallel_linear(
        self,
        x_local: torch.Tensor,
        w_local: torch.Tensor,
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        """Compute x_local [..., K_local] @ w_local[N, K_local].T and reduce across TP in global K order."""
        orig_shape = x_local.shape[:-1]
        K_local = x_local.shape[-1]
        N = w_local.shape[0]
        K_global = K_local * self.world_size
        S_global = split_count(K_global, N)
        if S_global >= self.world_size:
            assert S_global % self.world_size == 0, (
                f"S_global={S_global} not divisible by tp={self.world_size} for K_global={K_global}"
            )
            S_local = S_global // self.world_size
        else:
            # Multi-node TP > S_global (e.g. tp=32 on dense MLP): 1 local partial per rank
            S_local = 1
        x2d = x_local.reshape(-1, K_local).contiguous()
        M = x2d.shape[0]
        if M == 0 or N == 0:
            return x_local.new_empty(
                (*orig_shape, N), dtype=torch.float32 if out_fp32 else torch.bfloat16
            )

        wc = w_local.contiguous()

        # Fast path 1: Prefill (M >= 512, NVLink, BF16, N%8==0) — zero-copy write directly into
        # prefill_in (fits 16k untiled!), 2-barrier L2-hot ring-reduce-shard + ring-pull directly into out!
        if (
            self.world_size > 1
            and not self.pool.use_nccl
            and not out_fp32
            and M >= 512
            and (N & 7) == 0
            and os.environ.get("K3BI_TP_RING_PREFILL", "1") != "0"
        ):
            in_cap = self.pool.prefill_in_floats
            out_bf16_cap = self.pool.prefill_out_floats * 2  # 2 bf16 per fp32
            max_m_in = in_cap // max(1, S_local * N)
            max_m_out = (out_bf16_cap // max(1, N)) * self.world_size
            max_m = min(max_m_in, max_m_out)
            if max_m >= 512:
                out = x2d.new_empty((M, N), dtype=torch.bfloat16)
                in_slice = self.pool.buf.narrow(0, self.pool.prefill_in_off, in_cap)
                for m0 in range(0, M, max_m):
                    m1 = min(M, m0 + max_m)
                    mc = m1 - m0
                    in_view = in_slice.narrow(0, 0, S_local * mc * N)
                    chunk_partials_batched_into(x2d[m0:m1], wc, S_local, in_view)
                    out_tile = out[m0:m1]
                    ext().tp_ordered_reduce_prefill_into(
                        self.pool.buf_ptrs,
                        self.pool.sig_ptrs,
                        self.pool.dev_epoch,
                        self.rank,
                        self.pool.prefill_in_off,
                        self.pool.prefill_out_off,
                        mc,
                        N,
                        S_local,
                        out_tile,
                    )
                return out.reshape(*orig_shape, N)

        # Fast path 2: Decode (4 <= M <= 64, ws=8, S_local=1, NVLink) — 1-shot push into peer L2/HBM!
        partials = chunk_partials_batched(x2d, wc, S_local)
        if (
            self.world_size == 8
            and S_local == 1
            and not self.pool.use_nccl
            and 4 <= M <= 64
            and (M * N & 3) == 0
            and 8 * M * N <= self.pool.slot_capacity
            and os.environ.get("K3BI_TP_PUSH_DECODE", "1") != "0"
        ):
            out = ext().tp_ordered_push_s8(
                partials,
                self.pool.buf_ptrs,
                self.pool.sig_ptrs,
                self.pool.dev_epoch,
                self.rank,
                self.pool.slot_capacity,
                M,
                N,
                out_fp32,
            )
            return out.reshape(*orig_shape, N)

        out = self.reduce_partials(partials, out_fp32=out_fp32)
        return out.reshape(*orig_shape, N)

    def all_reduce_bf16(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic BF16 all-reduce in fixed rank order 0..ws-1 (NVLink or multi-node NCCL)."""
        if self.world_size <= 1 or x.numel() == 0:
            return x
        if self.pool.use_nccl:
            flat = x.contiguous().reshape(-1)
            numel = flat.numel()
            ws = self.world_size
            # Chunk at 128 MB gathered bf16 (64M bf16)
            chunk = max(1, (64 * 1024 * 1024) // ws)
            if numel <= chunk:
                gathered = torch.empty((ws, numel), dtype=torch.bfloat16, device=flat.device)
                _dist_all_gather_into(gathered, flat, self.group)
                return ext().tp_bf16_sum_gathered(gathered).reshape(x.shape)
            outs = []
            for s0 in range(0, numel, chunk):
                s1 = min(numel, s0 + chunk)
                gathered = torch.empty((ws, s1 - s0), dtype=torch.bfloat16, device=flat.device)
                _dist_all_gather_into(gathered, flat[s0:s1], self.group)
                outs.append(ext().tp_bf16_sum_gathered(gathered))
            return torch.cat(outs, dim=0).reshape(x.shape)

        bf16_cap = self.pool.slot_capacity * 2  # 2 bf16 per fp32
        if x.numel() <= bf16_cap:
            return ext().tp_bf16_allreduce_db(
                x,
                self.pool.buf_ptrs,
                self.pool.sig_ptrs,
                self.pool.dev_epoch,
                self.rank,
                self.pool.slot_capacity,
            )
        # Large prefill fallback: tile flat
        flat = x.reshape(-1)
        outs = []
        for s0 in range(0, flat.numel(), bf16_cap):
            s1 = min(flat.numel(), s0 + bf16_cap)
            outs.append(
                ext().tp_bf16_allreduce_db(
                    flat[s0:s1],
                    self.pool.buf_ptrs,
                    self.pool.sig_ptrs,
                    self.pool.dev_epoch,
                    self.rank,
                    self.pool.slot_capacity,
                )
            )
        return torch.cat(outs, dim=0).reshape(x.shape)


class K31TreeAllReduce:
    """Canonical 16-leaf binary FP32 reduction tree across arbitrary EP (ep in {1, 2, 4, 8, 16, 32, ...}).

    - Single-node (ep <= 8 with NVLink): 1-barrier double-buffered NVLink symmetric memory.
    - Multi-node / ep > 8 (e.g. 4-node EP=32): bit-exact int32-view BF16 leaf all-reduce over
      NCCL followed by the identical local 4-level binary FP32 reduction tree.
    - Guarantees exact max|Δ| == 0.0 across ALL EP sizes and is 100% CUDA-graph safe.
    """

    def __init__(self, group: Optional[dist.ProcessGroup] = None):
        self.shard_rows = os.environ.get("K3BI_EP_SHARD_ROWS", "1") != "0"
        self.group = group
        self.pool = _get_pool(group, "ep")
        self.world_size = self.pool.world_size
        self.rank = self.pool.rank

    def all_gather_bf16_rows(self, local_shard: torch.Tensor, total_rows: int) -> torch.Tensor:
        """All-gather contiguous [local_m, N] BF16 row shards into [total_rows, N]."""
        if self.world_size <= 1:
            return local_shard
        N = local_shard.shape[1]
        if total_rows == 0 or N == 0:
            return local_shard.new_empty((total_rows, N))
        per_rank = (total_rows + self.world_size - 1) // self.world_size
        if (
            not self.pool.use_nccl
            and local_shard.dtype == torch.bfloat16
            and (N & 7) == 0
            and per_rank * N <= self.pool.slot_capacity * 2
        ):
            return ext().symm_all_gather_bf16_rows(
                local_shard,
                total_rows,
                self.pool.buf_ptrs,
                self.pool.sig_ptrs,
                self.pool.dev_epoch,
                self.rank,
                self.pool.slot_capacity,
            )
        lc = local_shard.contiguous()
        if lc.shape[0] < per_rank:
            lc = torch.nn.functional.pad(lc, (0, 0, 0, per_rank - lc.shape[0]))
        output = lc.new_empty((self.world_size * per_rank, N))
        _dist_all_gather_into(output, lc, self.group)
        return output[:total_rows]

    def gather_and_reduce_sharded_rmsnorm(
        self,
        gemm2_out: torch.Tensor,
        expanded_to_permuted: torch.Tensor,
        sorted_weights: torch.Tensor,
        leaf_owners: torch.Tensor,
        norm_weight: Optional[torch.Tensor] = None,
        eps: float = 1e-5,
    ) -> tuple[torch.Tensor, bool]:
        """Fused MoE EP combine + optional exact bi_rmsnorm.

        Returns (tensor, is_row_sharded):
        - Prefill (M >= 256, NVLink, shard_rows): 1-barrier contiguous row shard [local_m, H] + fused RMSNorm -> True.
        - Decode (M <= 16, NVLink, norm_weight): single-launch 1-shot combine + fused RMSNorm -> False.
        - Multi-node NCCL prefill (M >= 128): sparse all_to_all_single to row-owners + local tree + RMSNorm -> False.
        """
        M, K_slots = expanded_to_permuted.shape
        H = gemm2_out.shape[1]
        if M == 0 or H == 0:
            return gemm2_out.new_empty((M, H), dtype=torch.bfloat16), False

        if self.world_size > 1 and not self.pool.use_nccl and (H & 7) == 0 and H <= 8192:
            if self.shard_rows and M >= 256:
                rows_per_rank = (M + self.world_size - 1) // self.world_size
                if rows_per_rank * K_slots * H <= self.pool.slot_capacity * 2:
                    shard = ext().moe_gather_reduce_sharded_rmsnorm(
                        gemm2_out,
                        expanded_to_permuted,
                        sorted_weights,
                        leaf_owners,
                        norm_weight,
                        float(eps),
                        self.pool.buf_ptrs,
                        self.pool.sig_ptrs,
                        self.pool.dev_epoch,
                        self.rank,
                        self.pool.slot_capacity,
                    )
                    return shard, True
            if (
                norm_weight is not None
                and 2 <= M <= 16
                and M * K_slots * H <= self.pool.slot_capacity * 2
                and os.environ.get("K3BI_MOE_DECODE_FUSED_NORM", "1") != "0"
            ):
                out = ext().moe_gather_tree16_fused_rmsnorm(
                    gemm2_out,
                    expanded_to_permuted,
                    sorted_weights,
                    leaf_owners,
                    norm_weight,
                    float(eps),
                    self.pool.buf_ptrs,
                    self.pool.sig_ptrs,
                    self.pool.dev_epoch,
                    self.rank,
                    self.pool.slot_capacity,
                )
                return out, False

        if (
            self.world_size > 1
            and self.pool.use_nccl
            and M >= 128
            and not torch.cuda.is_current_stream_capturing()
            and os.environ.get("K3BI_EP_NCCL_A2A", "1") != "0"
        ):
            out = self._gather_and_reduce_nccl_a2a(
                gemm2_out,
                expanded_to_permuted,
                sorted_weights,
                leaf_owners,
                norm_weight=norm_weight,
                eps=float(eps),
                out_fp32=False,
            )
            return out, False

        out = self.gather_and_reduce(
            gemm2_out, expanded_to_permuted, sorted_weights, leaf_owners, out_fp32=False
        )
        if norm_weight is not None:
            from k3_bi_kernels.ops import bi_rmsnorm

            out = bi_rmsnorm(out, norm_weight, eps)
        return out, False

    @staticmethod
    def reduce_assembled_leaves_bf16(
        leaves_bf16: torch.Tensor,     # [M, K_slots, H] bf16
        sorted_weights: torch.Tensor,  # [M, K_slots] fp32
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        """Run the canonical 16-leaf binary FP32 tree on locally-assembled [M, K_slots, H] BF16 leaves."""
        return ext().moe_tree16_from_leaves_bf16(leaves_bf16, sorted_weights, out_fp32)

    def _gather_and_reduce_nccl_a2a(
        self,
        gemm2_out: torch.Tensor,
        expanded_to_permuted: torch.Tensor,
        sorted_weights: torch.Tensor,
        leaf_owners: torch.Tensor,
        *,
        norm_weight: Optional[torch.Tensor] = None,
        eps: float = 1e-5,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        """Bit-exact sparse All-to-All EP combine for multi-node NCCL (e.g. 4-node EP=32)."""
        M, K_slots = expanded_to_permuted.shape
        H = gemm2_out.shape[1]
        ws = self.world_size
        per_rank = (M + ws - 1) // ws
        m0 = min(M, self.rank * per_rank)
        m1 = min(M, m0 + per_rank)
        local_m = m1 - m0

        owned = (leaf_owners == self.rank) & (expanded_to_permuted >= 0)
        pad_m = ws * per_rank - M
        owned_pad = (
            torch.nn.functional.pad(owned, (0, 0, 0, pad_m), value=False)
            if pad_m > 0
            else owned
        )
        send_counts_t = owned_pad.view(ws, per_rank * K_slots).sum(dim=1, dtype=torch.int64)
        send_idx = expanded_to_permuted[owned]
        send_buf = (
            gemm2_out.index_select(0, send_idx)
            if send_idx.numel() > 0
            else gemm2_out.new_empty((0, H))
        )

        if local_m > 0:
            local_owners = leaf_owners[m0:m1].reshape(-1)
            valid_recv = (local_owners >= 0) & (local_owners < ws)
            valid_owners = local_owners[valid_recv].to(torch.int64)
            recv_counts_t = torch.bincount(valid_owners, minlength=ws)
        else:
            valid_recv = None
            valid_owners = None
            recv_counts_t = torch.zeros(ws, dtype=torch.int64, device=gemm2_out.device)

        counts_host = torch.stack([send_counts_t, recv_counts_t]).cpu().tolist()
        send_counts, recv_counts = counts_host[0], counts_host[1]
        total_recv = sum(recv_counts)

        recv_buf = gemm2_out.new_empty((total_recv, H))
        dist.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=recv_counts,
            input_split_sizes=send_counts,
            group=self.group,
        )

        if local_m > 0:
            total_slots = local_m * K_slots
            if total_recv == total_slots:
                leaves_flat = gemm2_out.new_empty((total_slots, H))
                order = torch.argsort(valid_owners, stable=True)
                leaves_flat.index_copy_(0, order, recv_buf)
            else:
                leaves_flat = gemm2_out.new_zeros((total_slots, H))
                if total_recv > 0:
                    valid_pos = torch.nonzero(valid_recv, as_tuple=False).squeeze(1)
                    order = torch.argsort(valid_owners, stable=True)
                    dst_idx = valid_pos.index_select(0, order)
                    leaves_flat.index_copy_(0, dst_idx, recv_buf)
            local_out = ext().moe_tree16_from_leaves_bf16(
                leaves_flat.view(local_m, K_slots, H),
                sorted_weights[m0:m1].contiguous(),
                out_fp32,
            )
            if norm_weight is not None and not out_fp32:
                from k3_bi_kernels.ops import bi_rmsnorm

                local_out = bi_rmsnorm(local_out, norm_weight, eps)
        else:
            local_out = gemm2_out.new_empty(
                (0, H), dtype=torch.float32 if out_fp32 else torch.bfloat16
            )

        return self.all_gather_bf16_rows(local_out, M)

    def _gather_and_reduce_nccl(
        self,
        gemm2_out: torch.Tensor,
        expanded_to_permuted: torch.Tensor,
        sorted_weights: torch.Tensor,
        leaf_owners: Optional[torch.Tensor] = None,
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        M, K_slots = expanded_to_permuted.shape
        if (
            leaf_owners is not None
            and M >= 128
            and not torch.cuda.is_current_stream_capturing()
            and os.environ.get("K3BI_EP_NCCL_A2A", "1") != "0"
        ):
            return self._gather_and_reduce_nccl_a2a(
                gemm2_out,
                expanded_to_permuted,
                sorted_weights,
                leaf_owners,
                out_fp32=out_fp32,
            )
        H = gemm2_out.shape[1]
        assert H % 2 == 0, f"H={H} must be even for bit-exact int32-view BF16 all-reduce"

        def _one_chunk(e2p_sub: torch.Tensor, sw_sub: torch.Tensor) -> torch.Tensor:
            leaves_bf16 = ext().moe_scatter_owned_leaves_bf16(gemm2_out, e2p_sub)
            # Every (m, k) leaf is non-zero on AT MOST ONE rank across all EP ranks;
            # 0 + x + 0 + ... + 0 in int32 SUM is 100% bit-exact (preserves -0.0, zero FP rounding!).
            leaves_i32 = leaves_bf16.view(torch.int32)
            _dist_all_reduce_sum(leaves_i32, self.group)
            return ext().moe_tree16_from_leaves_bf16(leaves_bf16, sw_sub, out_fp32)

        if M <= _NCCL_MOE_CHUNK_M:
            return _one_chunk(expanded_to_permuted, sorted_weights)

        outs = []
        for m0 in range(0, M, _NCCL_MOE_CHUNK_M):
            m1 = min(M, m0 + _NCCL_MOE_CHUNK_M)
            outs.append(_one_chunk(expanded_to_permuted[m0:m1], sorted_weights[m0:m1]))
        return torch.cat(outs, dim=0)

    def gather_and_reduce(
        self,
        gemm2_out: torch.Tensor,             # [route_slots, H] bf16
        expanded_to_permuted: torch.Tensor,  # [M, K_slots] int32 (-1 if non-local)
        sorted_weights: torch.Tensor,        # [M, K_slots] fp32
        leaf_owners: torch.Tensor,           # [M, K_slots] int32
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        """Sparse gather + canonical 16-leaf binary FP32 tree across arbitrary EP."""
        M, K_slots = expanded_to_permuted.shape
        H = gemm2_out.shape[1]
        if M == 0 or H == 0:
            return gemm2_out.new_empty(
                (M, H), dtype=torch.float32 if out_fp32 else torch.bfloat16
            )

        if self.world_size == 1:
            ptrs = [0]
            return ext().moe_gather_tree16_reduce(
                gemm2_out,
                expanded_to_permuted,
                sorted_weights,
                leaf_owners,
                ptrs,
                ptrs,
                self.pool.dev_epoch,
                0,
                0,
                out_fp32,
            )

        if self.pool.use_nccl:
            return self._gather_and_reduce_nccl(
                gemm2_out,
                expanded_to_permuted,
                sorted_weights,
                leaf_owners,
                out_fp32=out_fp32,
            )

        slot_cap = self.pool.slot_capacity
        if not out_fp32 and self.shard_rows and M >= 256 and (H & 7) == 0 and H <= 8192:
            rows_per_rank = (M + self.world_size - 1) // self.world_size
            if rows_per_rank * K_slots * H <= slot_cap * 2:
                shard = ext().moe_gather_reduce_sharded_rmsnorm(
                    gemm2_out,
                    expanded_to_permuted,
                    sorted_weights,
                    leaf_owners,
                    None,
                    0.0,
                    self.pool.buf_ptrs,
                    self.pool.sig_ptrs,
                    self.pool.dev_epoch,
                    self.rank,
                    slot_cap,
                )
                return self.all_gather_bf16_rows(shard, M)
        need = M * K_slots * H
        if need <= slot_cap:
            return ext().moe_gather_tree16_reduce(
                gemm2_out,
                expanded_to_permuted,
                sorted_weights,
                leaf_owners,
                self.pool.buf_ptrs,
                self.pool.sig_ptrs,
                self.pool.dev_epoch,
                self.rank,
                slot_cap,
                out_fp32,
            )

        # Large prefill fallback: tile along M
        max_m = max(1, slot_cap // (K_slots * H))
        outs = []
        for m0 in range(0, M, max_m):
            m1 = min(M, m0 + max_m)
            outs.append(
                ext().moe_gather_tree16_reduce(
                    gemm2_out,
                    expanded_to_permuted[m0:m1],
                    sorted_weights[m0:m1],
                    leaf_owners[m0:m1],
                    self.pool.buf_ptrs,
                    self.pool.sig_ptrs,
                    self.pool.dev_epoch,
                    self.rank,
                    slot_cap,
                    out_fp32,
                )
            )
        return torch.cat(outs, dim=0)

    def reduce_leaves(
        self,
        local_leaves: torch.Tensor,   # [M, K_slots, H] fp32 (only owned leaves need valid values)
        leaf_owners: torch.Tensor,    # [M, K_slots] int32 (owner EP rank in [0, ep), or -1)
        *,
        out_fp32: bool = False,
    ) -> torch.Tensor:
        M, K_slots, H = local_leaves.shape
        if M == 0 or H == 0:
            return local_leaves.new_empty(
                (M, H), dtype=torch.float32 if out_fp32 else torch.bfloat16
            )

        if self.world_size == 1:
            lc = local_leaves.contiguous()
            ptrs = [int(lc.data_ptr())]
            return ext().moe_tree16_reduce_db(
                lc, ptrs, ptrs, self.pool.dev_epoch, 0, 0, leaf_owners, H, out_fp32
            )

        if self.pool.use_nccl:
            # Mask non-owned leaves to exact 0x00000000 bits, int32 SUM across EP, then local 16-leaf tree
            owned = (leaf_owners == self.rank).unsqueeze(-1)
            masked = torch.where(owned, local_leaves.contiguous(), torch.zeros_like(local_leaves))
            dist.all_reduce(masked.view(torch.int32), op=dist.ReduceOp.SUM, group=self.group)
            # Local single-rank 16-leaf binary FP32 tree!
            zeros_owner = torch.zeros_like(leaf_owners, dtype=torch.int32)
            ptrs = [int(masked.data_ptr())]
            return ext().moe_tree16_reduce_db(
                masked, ptrs, ptrs, self.pool.dev_epoch, 0, 0, zeros_owner, H, out_fp32
            )

        slot_cap = self.pool.slot_capacity
        need = M * K_slots * H
        if need <= slot_cap:
            return ext().moe_tree16_reduce_db(
                local_leaves,
                self.pool.buf_ptrs,
                self.pool.sig_ptrs,
                self.pool.dev_epoch,
                self.rank,
                slot_cap,
                leaf_owners,
                H,
                out_fp32,
            )

        # Large prefill fallback: tile along M
        max_m = max(1, slot_cap // (K_slots * H))
        outs = []
        for m0 in range(0, M, max_m):
            m1 = min(M, m0 + max_m)
            sub = local_leaves[m0:m1].contiguous()
            outs.append(
                ext().moe_tree16_reduce_db(
                    sub,
                    self.pool.buf_ptrs,
                    self.pool.sig_ptrs,
                    self.pool.dev_epoch,
                    self.rank,
                    slot_cap,
                    leaf_owners[m0:m1],
                    H,
                    out_fp32,
                )
            )
        return torch.cat(outs, dim=0)


def project_replicated_rows(
    x: torch.Tensor, weight: torch.Tensor, ep: Optional[K31TreeAllReduce]
) -> torch.Tensor:
    """Project replicated [M, K] @ weight[N, K].T with bit-exact row sharding over NVLink."""
    m = x.shape[0]
    N = weight.shape[0]
    min_m = 2048 if N <= 4096 else 4096
    if ep is None or not ep.shard_rows or ep.world_size == 1 or ep.pool.use_nccl or m < min_m:
        return bi_linear(x, weight)

    ws = ep.world_size
    per_rank = (m + ws - 1) // ws
    start = min(m, ep.rank * per_rank)
    end = min(m, start + per_rank)
    if end > start:
        local = bi_linear(x[start:end], weight)
    else:
        local = x.new_empty((0, N), dtype=torch.bfloat16)
    return ep.all_gather_bf16_rows(local, m)


def project_sharded_rows_and_gather(
    x_shard: torch.Tensor, total_rows: int, weight: torch.Tensor, ep: K31TreeAllReduce
) -> torch.Tensor:
    """Project an already row-sharded [local_m, K] tensor and All-Gather [total_rows, N] over NVLink."""
    N = weight.shape[0]
    if x_shard.shape[0] > 0:
        local = bi_linear(x_shard, weight)
    else:
        local = x_shard.new_empty((0, N), dtype=torch.bfloat16)
    return ep.all_gather_bf16_rows(local, total_rows)
