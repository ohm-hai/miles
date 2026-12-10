"""BT=16 Chunkwise Fixed-Order Batch-Invariant (CFBI) KDA kernel."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_CSRC = Path(__file__).parent / "csrc" / "kda_cfbi.cu"

BT = 16
HEAD_DIM = 128
NUM_BV_BLOCKS = 16


@lru_cache(maxsize=1)
def ext():
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    build_dir = Path(f"/tmp/k3_bi_ext_build/kda_cfbi_sm{arch}")
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=f"k3bi_kda_cfbi_sm{arch}",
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


@dataclass
class KdaCfbiAuxPool:
    """Auxiliary partial-chunk buffers paired with SGLang's ssm_states pool [num_slots, H, V, K]."""

    K_buf: torch.Tensor  # [2, num_slots, H, 16, 128] fp32
    G_buf: torch.Tensor  # [2, num_slots, H, 16, 128] fp32
    U_buf: torch.Tensor  # [num_slots, H, 16, 128] fp32
    P_buf: torch.Tensor  # [num_slots, H, 16] int32

    @classmethod
    def allocate(cls, num_slots: int, num_heads: int, device: torch.device) -> "KdaCfbiAuxPool":
        return cls(
            K_buf=torch.zeros((2, num_slots, num_heads, BT, HEAD_DIM), dtype=torch.float32, device=device),
            G_buf=torch.zeros((2, num_slots, num_heads, BT, HEAD_DIM), dtype=torch.float32, device=device),
            U_buf=torch.zeros((num_slots, num_heads, BT, HEAD_DIM), dtype=torch.float32, device=device),
            P_buf=torch.zeros((num_slots, num_heads, NUM_BV_BLOCKS), dtype=torch.int32, device=device),
        )

    def reset_slots(self, slots: torch.Tensor) -> None:
        if slots.numel() == 0:
            return
        self.P_buf.index_fill_(0, slots.to(torch.long), 0)

    def copy_slot(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        if src.numel() == 0:
            return
        s = src.to(torch.long)
        d = dst.to(torch.long)
        # Clone source slices so overlapping src/dst (e.g. pool compaction) is race-free
        self.K_buf[:, d] = self.K_buf[:, s].clone()
        self.G_buf[:, d] = self.G_buf[:, s].clone()
        self.U_buf[d] = self.U_buf[s].clone()
        self.P_buf[d] = self.P_buf[s].clone()

    def get_cpu_slots(self, slots: torch.Tensor) -> tuple[torch.Tensor, ...]:
        s = slots.to(torch.long)
        return (
            self.K_buf[:, s].to("cpu", non_blocking=True),
            self.G_buf[:, s].to("cpu", non_blocking=True),
            self.U_buf[s].to("cpu", non_blocking=True),
            self.P_buf[s].to("cpu", non_blocking=True),
        )

    def load_cpu_slots(self, data: tuple[torch.Tensor, ...], slots: torch.Tensor) -> None:
        if data is None or slots.numel() == 0:
            return
        d = slots.to(torch.long)
        k_cpu, g_cpu, u_cpu, p_cpu = data
        self.K_buf[:, d] = k_cpu.to(self.K_buf.device, non_blocking=True)
        self.G_buf[:, d] = g_cpu.to(self.G_buf.device, non_blocking=True)
        self.U_buf[d] = u_cpu.to(self.U_buf.device, non_blocking=True)
        self.P_buf[d] = p_cpu.to(self.P_buf.device, non_blocking=True)


def kda_cfbi_track_aux_slots(
    aux_pool: KdaCfbiAuxPool,
    src_slots: torch.Tensor,
    track_mask: torch.Tensor,
    dst_slots: torch.Tensor,
    batch_size: int,
) -> None:
    """CUDA-graph-safe copy of CFBI aux state for tracked decode rows."""
    if batch_size <= 0:
        return
    ext().track_aux_slots(
        aux_pool.K_buf,
        aux_pool.G_buf,
        aux_pool.U_buf,
        aux_pool.P_buf,
        src_slots,
        track_mask,
        dst_slots,
        int(batch_size),
    )


def kda_cfbi_prefill_varlen(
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
    ssm_states: torch.Tensor | None = None,
    aux_pool: KdaCfbiAuxPool | None = None,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    track_offsets: torch.Tensor | None = None,
    track_dst_slots: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run BT=16 CFBI KDA prefill on packed [T, H, 128] (or [1, T, H, 128]) tensors.

    Full chunks use precomputed factors for long batches. Set
    ``K3BI_KDA_PREPARE_CHUNKS=0`` to run the scalar prefill path for comparison.
    """
    squeeze_out = False
    if q.dim() == 4:
        assert q.shape[0] == 1
        squeeze_out = True
        q = q.squeeze(0)
        k = k.squeeze(0)
        v = v.squeeze(0)
    if a.dim() == 4:
        a = a.squeeze(0)
    elif a.dim() == 2:
        a = a.unflatten(-1, (q.shape[1], HEAD_DIM))
    if b.dim() == 3:
        b = b.squeeze(0)
    if scale is None:
        scale = HEAD_DIM ** -0.5

    use_lb = lower_bound is not None
    lb = float(lower_bound) if use_lb else 0.0
    out = ext().prefill_varlen(
        q,
        k,
        v,
        a,
        b,
        A_log.reshape(-1).float(),
        dt_bias.reshape(-1).float(),
        cu_seqlens,
        cache_indices,
        has_initial_state,
        ssm_states,
        aux_pool.K_buf if aux_pool is not None else None,
        aux_pool.G_buf if aux_pool is not None else None,
        aux_pool.U_buf if aux_pool is not None else None,
        aux_pool.P_buf if aux_pool is not None else None,
        float(scale),
        lb,
        use_lb,
        track_offsets,
        track_dst_slots,
    )
    return out.unsqueeze(0) if squeeze_out else out


def kda_cfbi_decode_slots(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cache_indices: torch.Tensor,
    ssm_states: torch.Tensor,
    aux_pool: KdaCfbiAuxPool,
    *,
    scale: float | None = None,
    lower_bound: float | None = -5.0,
) -> torch.Tensor:
    """Run BT=16 CFBI KDA decode on [B, H, 128] (or [1, B, H, 128]). Returns same rank as q."""
    squeeze_out = False
    if q.dim() == 4:
        assert q.shape[0] == 1
        squeeze_out = True
        q = q.squeeze(0)
        k = k.squeeze(0)
        v = v.squeeze(0)
    if a.dim() == 4:
        a = a.squeeze(0)
    elif a.dim() == 2:
        a = a.unflatten(-1, (q.shape[1], HEAD_DIM))
    if b.dim() == 3:
        b = b.squeeze(0)
    if scale is None:
        scale = HEAD_DIM ** -0.5

    use_lb = lower_bound is not None
    lb = float(lower_bound) if use_lb else 0.0
    out = ext().decode_slots(
        q,
        k,
        v,
        a,
        b,
        A_log.reshape(-1).float(),
        dt_bias.reshape(-1).float(),
        cache_indices,
        ssm_states,
        aux_pool.K_buf,
        aux_pool.G_buf,
        aux_pool.U_buf,
        aux_pool.P_buf,
        float(scale),
        lb,
        use_lb,
    )
    return out.unsqueeze(0) if squeeze_out else out
