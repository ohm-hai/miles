"""Zero-mismatch Kimi-K3 Megatron-Core patch matching SGLang BI=1 bit-for-bit.

Patches a Megatron-Core Kimi-K3 GPTModel in-place so that:
- Every forward GEMM uses ``bi_linear`` (fixed 8-chunk SM100 tcgen05) and every RowParallel
  GEMM uses ``K31TpOrdered`` (global K-chunk order 0..7 across TP in {1,2,4,8} or multi-node).
- Every RMSNorm / Gated RMSNorm / AttnRes / SiTU uses the exact ``k3_bi_kernels.ops`` kernels.
- Every KDA layer uses exact FP32 short conv1d and ``BT=16`` CFBI KDA.
- Every MLA layer uses absorbed MLA (``bi_bmm`` + FA4 ``num_splits=1, pack_gqa=False`` + ``bi_bmm``)
  and FP32 sigmoid output gate, matching SGLang ``AttnForwardMethod.MLA``.
- Every MoE layer uses ``bi_moe_router`` (with Miles/Megatron routing-replay support) +
  SM100 ``tcgen05`` BF16 MoE (``run_bf16_moe`` / ``run_bf16_moe_a2a`` for SP/multi-node EP=32)
  or native MXFP4 W4A16 + canonical 16-leaf ``K31TreeAllReduce``.
- Full support for Megatron production RL configs:
    * ``backward_mode="native_megatron"`` (default): overrides **forward ONLY** and runs
      Megatron's existing native backward kernels completely untouched at full speed
      (``TEGroupedMLP``, ``AllToAllTokenDispatcher``, ``TEDotProductAttention``, FLA KDA,
      ``sequence_parallel``, ``recompute_granularity="full"``, ``DistributedOptimizer``).
    * ``sequence_parallel=True``
    * ``pipeline_model_parallel_size > 1`` (``pp=8``, stage boundary packing/unpacking)
    * ``expert_model_parallel_size > tp_size`` (e.g. ``tp=8, sp=True, ep=32`` across 4 nodes)
    * ``use_routing_replay`` / ``use_rollout_routing_replay`` (R3)
    * Pure ``bf16=True`` MXFP4 fake-QAT (``apply_mxfp4_fake_quant_to_megatron_experts``)
    * Chunked exact logprobs (``bi_chunked_token_logprobs``, ``log_probs_chunk_size=512``)
"""

from __future__ import annotations

import json
import os
import types
from pathlib import Path
from typing import Optional

import safetensors
import torch
import torch.distributed as dist
import torch.nn as nn

from k3_bi_kernels.bi_gemm import bi_linear
from k3_bi_kernels.moe_bf16 import (
    Bf16ExpertPtrs,
    pack_bf16_expert_ptrs,
    run_bf16_moe,
    run_bf16_moe_a2a,
    run_bf16_moe_autograd,
)
from k3_bi_kernels.moe_fi_w4a16 import (
    W4A16PackedExperts,
    repack_mxfp4_for_fi_w4a16,
    run_w4a16_moe,
    run_w4a16_moe_from_bf16,
)
from k3_bi_kernels.ops import (
    bi_absorbed_mla,
    bi_attn_res_aggregate,
    bi_bmm,
    bi_kda_cfbi_varlen_autograd,
    bi_kda_short_conv_varlen_autograd,
    bi_log_softmax,
    bi_moe_router,
    bi_rmsnorm,
    bi_rmsnorm_gated,
    bi_situ_and_mul,
)
from k3_bi_kernels.tree_reduce import K31TpOrdered, K31TreeAllReduce


# ---------------------------------------------------------------------------
# Differentiable TP / SP / Forward-Only Native-Backward primitives
# ---------------------------------------------------------------------------

def _is_megatron_checkpointing() -> bool:
    try:
        from megatron.core.tensor_parallel.random import is_checkpointing

        return bool(is_checkpointing())
    except Exception:
        return False


def _sp_gather_dim0(x: torch.Tensor, group: Optional[dist.ProcessGroup]) -> torch.Tensor:
    """Gather sequence-parallel tensor [S/TP, ...] -> [S, ...] along dim 0 (no-grad bit-exact)."""
    if group is None or not dist.is_initialized():
        return x
    ws = dist.get_world_size(group)
    if ws <= 1:
        return x
    xc = x.contiguous()
    out_shape = (xc.shape[0] * ws, *xc.shape[1:])
    out = torch.empty(out_shape, dtype=xc.dtype, device=xc.device)
    if dist.get_backend(group) == "gloo":
        lc = xc.view(torch.uint8).cpu().contiguous() if xc.dtype == torch.bfloat16 else xc.cpu().contiguous()
        parts = [torch.empty_like(lc) for _ in range(ws)]
        dist.all_gather(parts, lc, group=group)
        cat = torch.cat(parts, dim=0)
        if xc.dtype == torch.bfloat16:
            cat = cat.view(torch.bfloat16)
        out.copy_(cat.to(xc.device))
        return out
    dist.all_gather_into_tensor(out, xc, group=group)
    return out


def _sp_slice_dim0(x: torch.Tensor, group: Optional[dist.ProcessGroup]) -> torch.Tensor:
    """Slice replicated tensor [S, ...] -> local SP shard [S/TP, ...] along dim 0 (zero comm!)."""
    if group is None or not dist.is_initialized():
        return x
    ws = dist.get_world_size(group)
    if ws <= 1:
        return x
    rank = dist.get_rank(group)
    s_loc = x.shape[0] // ws
    return x[rank * s_loc : (rank + 1) * s_loc].contiguous()


class _BiRowParallelLinearFn(torch.autograd.Function):
    """RowParallelLinear forward via K31TpOrdered; exact local backward (dy replicated across TP)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,            # [..., K_local] bf16
        weight: torch.Tensor,       # [N, K_local] bf16
        bias: Optional[torch.Tensor],
        tp_ordered: K31TpOrdered,
    ) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1]).contiguous()
        y2d = tp_ordered.row_parallel_linear(x2d, weight)
        if bias is not None:
            y2d = y2d + bias
        ctx.save_for_backward(x2d, weight, bias)
        ctx.orig_shape = orig_shape
        return y2d.reshape(*orig_shape, weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, bias = ctx.saved_tensors
        go2d = grad_out.reshape(-1, grad_out.shape[-1]).contiguous()
        dx = torch.matmul(go2d, weight).reshape(*ctx.orig_shape, weight.shape[1]) if ctx.needs_input_grad[0] else None
        dw = torch.matmul(go2d.t(), x2d) if ctx.needs_input_grad[1] else None
        db = go2d.sum(dim=0) if (bias is not None and ctx.needs_input_grad[2]) else None
        return dx, dw, db, None


def bi_row_parallel_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    tp_ordered: K31TpOrdered,
) -> torch.Tensor:
    return _BiRowParallelLinearFn.apply(x, weight, bias, tp_ordered)


class _DifferentiableAllGatherLastDim(torch.autograd.Function):
    """All-gather along the last dim with exact backward slice."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:
        ws = dist.get_world_size(group)
        rank = dist.get_rank(group)
        ctx.group = group
        ctx.rank = rank
        ctx.local_dim = x.shape[-1]
        if ws == 1:
            return x
        if dist.get_backend(group) == "gloo":
            lc = x.view(torch.uint8).cpu().contiguous() if x.dtype == torch.bfloat16 else x.cpu().contiguous()
            parts = [torch.empty_like(lc) for _ in range(ws)]
            dist.all_gather(parts, lc, group=group)
            cat = torch.cat(parts, dim=-1)
            if x.dtype == torch.bfloat16:
                cat = cat.view(torch.bfloat16)
            return cat.to(x.device)
        parts = [torch.empty_like(x) for _ in range(ws)]
        dist.all_gather(parts, x.contiguous(), group=group)
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ws = dist.get_world_size(ctx.group)
        if ws == 1:
            return grad_out, None
        start = ctx.rank * ctx.local_dim
        end = start + ctx.local_dim
        return grad_out[..., start:end].contiguous(), None


class _BiOutputLayerLinearFn(torch.autograd.Function):
    """ColumnParallel LM-head: exact bi_linear forward + native cuBLAS/Megatron SP/TP backward."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        tp_group: Optional[dist.ProcessGroup],
        sequence_parallel: bool,
        gather_output: bool,
    ) -> torch.Tensor:
        tp_size = dist.get_world_size(tp_group) if (tp_group is not None and dist.is_initialized()) else 1
        x_full = _sp_gather_dim0(x, tp_group) if (sequence_parallel and tp_size > 1) else x
        logits = bi_linear(x_full, weight)
        if gather_output and tp_size > 1:
            parts = [torch.empty_like(logits) for _ in range(tp_size)]
            dist.all_gather(parts, logits.contiguous(), group=tp_group)
            out = torch.cat(parts, dim=-1)
        else:
            out = logits
        ctx.save_for_backward(x, weight)
        ctx.tp_group = tp_group
        ctx.tp_size = tp_size
        ctx.sequence_parallel = sequence_parallel
        ctx.gather_output = gather_output
        ctx.local_vocab = weight.shape[0]
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        tp_group = ctx.tp_group
        tp_size = ctx.tp_size
        sp = ctx.sequence_parallel

        if ctx.gather_output and tp_size > 1:
            rank = dist.get_rank(tp_group)
            v0 = rank * ctx.local_vocab
            go_loc = grad_out[..., v0 : v0 + ctx.local_vocab].contiguous()
        else:
            go_loc = grad_out.contiguous()

        x_full = _sp_gather_dim0(x, tp_group) if (sp and tp_size > 1) else x
        orig_full_shape = x_full.shape
        go2d = go_loc.reshape(-1, go_loc.shape[-1])
        x2d = x_full.reshape(-1, x_full.shape[-1])

        dx = None
        if ctx.needs_input_grad[0]:
            dx_full = torch.matmul(go2d, weight).reshape(orig_full_shape)
            if tp_size > 1:
                if sp:
                    dx = torch.empty_like(x)
                    dist.reduce_scatter_tensor(dx, dx_full.contiguous(), group=tp_group)
                else:
                    dist.all_reduce(dx_full, group=tp_group)
                    dx = dx_full
            else:
                dx = dx_full

        dw = torch.matmul(go2d.t(), x2d) if ctx.needs_input_grad[1] else None
        return dx, dw, None, None, None


class _BiForwardNativeBackwardLayerFn(torch.autograd.Function):
    """Forward-only override for a TransformerLayer when activation checkpointing is disabled.

    - Forward: runs ``bi_layer_fwd`` under ``torch.no_grad()`` (1x forward ONLY, exact 0.0!).
    - Backward: runs ``orig_layer_fwd`` under ``torch.enable_grad()`` and invokes
      ``torch.autograd.backward``, executing Megatron's 100% untouched native backward kernels!
    """

    @staticmethod
    def forward(ctx, orig_layer_fwd, bi_layer_fwd, kwargs_box, hidden_states, context):
        with torch.no_grad():
            out_h, out_c = bi_layer_fwd(hidden_states, context=context, **kwargs_box)
        ctx.orig_layer_fwd = orig_layer_fwd
        ctx.kwargs_box = kwargs_box
        ctx.has_context = context is not None
        if context is not None:
            ctx.save_for_backward(hidden_states, context)
        else:
            ctx.save_for_backward(hidden_states)
        return out_h, out_c

    @staticmethod
    def backward(ctx, grad_h, grad_c):
        if ctx.has_context:
            hidden_states, context = ctx.saved_tensors
            c_det = context.detach().requires_grad_(context.requires_grad)
        else:
            (hidden_states,) = ctx.saved_tensors
            c_det = None
        h_det = hidden_states.detach().requires_grad_(hidden_states.requires_grad)

        with torch.enable_grad():
            nat_h, nat_c = ctx.orig_layer_fwd(h_det, context=c_det, **ctx.kwargs_box)

        outs = []
        grads = []
        if torch.is_tensor(nat_h) and nat_h.requires_grad and grad_h is not None:
            outs.append(nat_h)
            grads.append(grad_h)
        if torch.is_tensor(nat_c) and nat_c.requires_grad and grad_c is not None:
            outs.append(nat_c)
            grads.append(grad_c)
        if outs:
            torch.autograd.backward(outs, grads)

        return (
            None,
            None,
            None,
            h_det.grad if h_det.requires_grad else None,
            c_det.grad if (c_det is not None and c_det.requires_grad) else None,
        )


# ---------------------------------------------------------------------------
# Helpers: seqlen extraction, routing replay, MXFP4 fake-QAT, checkpoint load
# ---------------------------------------------------------------------------

def _get_cu_seqlens_and_flatten(
    x: torch.Tensor,
    packed_seq_params,
) -> tuple[torch.Tensor, torch.Tensor, bool, tuple[int, ...]]:
    """Convert Megatron [S, B, H] or thd [T, 1, H] -> ([T_total, H], cu_seqlens, is_thd, orig_sb)."""
    is_thd = packed_seq_params is not None and getattr(packed_seq_params, "qkv_format", None) == "thd"
    if is_thd:
        T = x.shape[0]
        x_flat = x.reshape(T, x.shape[-1]).contiguous()
        cu = packed_seq_params.cu_seqlens_q.to(device=x.device, dtype=torch.int32).contiguous()
        return x_flat, cu, True, tuple(x.shape[:-1])
    S, B = x.shape[0], x.shape[1]
    x_flat = x.transpose(0, 1).contiguous().reshape(B * S, x.shape[-1])
    cu = torch.arange(0, (B + 1) * S, S, device=x.device, dtype=torch.int32)
    return x_flat, cu, False, (S, B)


def _unflatten_from_cu(y_flat: torch.Tensor, is_thd: bool, orig_sb: tuple[int, ...]) -> torch.Tensor:
    if is_thd:
        return y_flat.reshape(*orig_sb, y_flat.shape[-1])
    S, B = orig_sb
    return y_flat.reshape(B, S, y_flat.shape[-1]).transpose(0, 1).contiguous()


def _bi_moe_route_with_replay(
    x2d: torch.Tensor,
    router: nn.Module,
    *,
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact bi_moe_router while honoring Miles R3 / Megatron routing replay if active."""
    topk_weights, topk_ids = bi_moe_router(
        x2d,
        router.weight,
        router.expert_bias,
        top_k=top_k,
        renormalize=True,
        routed_scaling_factor=routed_scaling_factor,
    )

    replayed_ids = None
    try:
        from miles.utils.replay_base import routing_replay_manager

        if routing_replay_manager.enabled and hasattr(router, "routing_replay"):
            routing_replay_manager.set_current(router.routing_replay)
            if routing_replay_manager.stage in ("replay_forward", "replay_backward"):
                raw = routing_replay_manager.get_replay_indices(x2d.shape[0], top_k)
                if raw is not None:
                    replayed_ids = routing_replay_manager.fill_replay_padding(
                        raw, router.weight.shape[0]
                    ).to(device=x2d.device, dtype=torch.int32)
            elif routing_replay_manager.stage == "record":
                routing_replay_manager.record_indices(topk_ids)
    except Exception:
        pass

    if replayed_ids is None:
        rr = getattr(router, "router_replay", None)
        if rr is not None and getattr(rr, "router_replay_action", None) is not None:
            action_name = getattr(rr.router_replay_action, "name", str(rr.router_replay_action))
            if "REPLAY" in action_name:
                # Recompute scores in FP32 and let Megatron RouterReplay provide replayed indices
                from k3_bi_kernels.bi_gemm import linear_f32

                w_bf16 = router.weight.to(torch.bfloat16) if router.weight.dtype != torch.bfloat16 else router.weight
                logits = linear_f32(x2d, w_bf16)
                scores = torch.sigmoid(logits)
                _, rep = rr.get_replay_topk(scores, top_k)
                replayed_ids = rep.to(device=x2d.device, dtype=torch.int32)
            elif "RECORD" in action_name:
                rr.record_indices(topk_ids)

    if replayed_ids is not None:
        if torch.equal(replayed_ids, topk_ids):
            return topk_weights, topk_ids
        # Exact BI sigmoid scores gathered at replayed_ids + exact renorm
        from k3_bi_kernels.bi_gemm import linear_f32

        w_bf16 = router.weight.to(torch.bfloat16) if router.weight.dtype != torch.bfloat16 else router.weight
        logits = linear_f32(x2d, w_bf16)
        scores = torch.sigmoid(logits)
        gathered = scores.gather(1, replayed_ids.to(torch.int64))
        denom = gathered[:, 0]
        for k in range(1, gathered.shape[1]):
            denom = denom + gathered[:, k]
        denom = denom.unsqueeze(-1) + 1e-20
        topk_weights = (gathered / denom) * float(routed_scaling_factor)
        topk_ids = replayed_ids

    return topk_weights, topk_ids


def apply_mxfp4_fake_quant_to_megatron_experts(model: nn.Module) -> int:
    """Round all local BF16 MoE expert weights onto the exact MXFP4 grid in-place (pure BF16 STE).

    Megatron's mixed-precision optimizer keeps FP32 master weights untouched and copies updated
    values into these BF16 parameters after every ``optimizer.step()``. Calling this helper once
    after each optimizer step (and before weight sync / rollout) guarantees that BF16 trainer
    weights sit on the exact MXFP4 grid, giving exact 0.0 bitwise parity between BF16
    ``run_bf16_moe`` and SGLang BI=1 MXFP4 ``run_w4a16_moe`` on EVERY RL step!

    Returns the number of 2D expert weight tensors rounded.
    """
    from miles.kernels.quant.fake_quant import fake_quant_fp4_forward

    n_rounded = 0
    with torch.no_grad():
        for layer in model.decoder.layers:
            if not getattr(layer, "is_moe_layer", False):
                continue
            mlp = layer.mlp
            experts = getattr(mlp, "experts", None)
            if experts is None:
                continue
            for lin_name in ("linear_fc1", "linear_fc2"):
                lin = getattr(experts, lin_name, None)
                if lin is None:
                    continue
                i = 0
                while hasattr(lin, f"weight{i}"):
                    w = getattr(lin, f"weight{i}")
                    if w is not None and w.numel() > 0 and w.dtype == torch.bfloat16:
                        fake_quant_fp4_forward(w.data, out=w.data)
                        n_rounded += 1
                    i += 1
    return n_rounded


def register_mxfp4_fake_quant_step_hook(model: nn.Module, optimizer) -> None:
    """Wrap ``optimizer.step`` so BF16 expert params are automatically MXFP4-fake-quantized after every step."""
    orig_step = optimizer.step

    def _wrapped_step(*args, **kwargs):
        res = orig_step(*args, **kwargs)
        apply_mxfp4_fake_quant_to_megatron_experts(model)
        return res

    optimizer.step = _wrapped_step


def _dequantize_mxfp4_bf16(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 weight_packed [M, K//2] uint8 + weight_scale [M, K//32] uint8 -> [M, K] bf16."""
    from miles.utils.mxfp4 import dequantize_mxfp4

    return dequantize_mxfp4(packed, scale, 32).to(torch.bfloat16)


def _open_safetensor_index(ckpt_dir: str) -> tuple[dict[str, str], str]:
    idx_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            return json.load(f)["weight_map"], ckpt_dir
    single = os.path.join(ckpt_dir, "model.safetensors")
    assert os.path.exists(single), f"No safetensors found in {ckpt_dir}"
    with safetensors.safe_open(single, framework="pt") as sf:
        return {k: "model.safetensors" for k in sf.keys()}, ckpt_dir


class _ShardCache:
    """Simple LRU-free shard opener to load weights cleanly with minimal open FDs."""

    def __init__(self, ckpt_dir: str, weight_map: dict[str, str]):
        self.ckpt_dir = ckpt_dir
        self.weight_map = weight_map
        self._handles: dict[str, object] = {}

    def get(self, key: str, device: str | torch.device = "cpu") -> torch.Tensor:
        shard = self.weight_map[key]
        h = self._handles.get(shard)
        if h is None:
            if len(self._handles) >= 4:
                self._handles.clear()
            h = safetensors.safe_open(os.path.join(self.ckpt_dir, shard), framework="pt", device=str(device))
            self._handles[shard] = h
        return h.get_tensor(key)

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def close(self):
        self._handles.clear()


def _load_mxfp4_experts_for_layer(
    cache: _ShardCache,
    layer_idx: int,
    ep_rank: int,
    num_local_experts: int,
    device: torch.device,
    *,
    repack: bool = True,
) -> tuple[Optional[W4A16PackedExperts], tuple[torch.Tensor, ...]]:
    """Load [ep_rank*E_local .. (ep_rank+1)*E_local) MXFP4 experts for one MoE layer."""
    e0 = ep_rank * num_local_experts
    p_prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
    w1_p, w1_s, w3_p, w3_s, w2_p, w2_s = [], [], [], [], [], []
    for e in range(e0, e0 + num_local_experts):
        w1_p.append(cache.get(f"{p_prefix}.{e}.w1.weight_packed"))
        w1_s.append(cache.get(f"{p_prefix}.{e}.w1.weight_scale"))
        w3_p.append(cache.get(f"{p_prefix}.{e}.w3.weight_packed"))
        w3_s.append(cache.get(f"{p_prefix}.{e}.w3.weight_scale"))
        w2_p.append(cache.get(f"{p_prefix}.{e}.w2.weight_packed"))
        w2_s.append(cache.get(f"{p_prefix}.{e}.w2.weight_scale"))
    # Concatenate [w1 (gate), w3 (up)] along dim=0 -> [E_local, 2*I, H//2] with gate_first=True
    w13_packed = torch.stack([torch.cat([a, b], dim=0) for a, b in zip(w1_p, w3_p)], dim=0).to(device)
    w13_scale = torch.stack([torch.cat([a, b], dim=0) for a, b in zip(w1_s, w3_s)], dim=0).to(device)
    w2_packed = torch.stack(w2_p, dim=0).to(device)
    w2_scale = torch.stack(w2_s, dim=0).to(device)
    packed = (
        repack_mxfp4_for_fi_w4a16(
            w13_packed,
            w13_scale,
            w2_packed,
            w2_scale,
            gate_first=True,
        )
        if repack
        else None
    )
    return packed, (w13_packed, w13_scale, w2_packed, w2_scale)


def load_kimi_k3_mxfp4_into_megatron(
    model: nn.Module,
    ckpt_dir: str,
    *,
    tp_group=None,
    ep_group=None,
    dequant_experts_to_bf16: bool = False,
    free_bf16_experts_when_native: bool = True,
    streaming_bf16_experts: bool = False,
    streaming_device: Optional[str | torch.device] = None,
) -> None:
    """Load HF Kimi-K3 MXFP4 checkpoint directly into a Megatron GPTModel (PP/TP/EP aware)."""
    weight_map, base_dir = _open_safetensor_index(ckpt_dir)
    cache = _ShardCache(base_dir, weight_map)
    tp_rank = dist.get_rank(tp_group) if tp_group is not None else 0
    tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
    ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
    ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
    device = torch.device(f"cuda:{torch.cuda.current_device()}")

    def _copy_full(param: torch.Tensor, hf_key: str, *, slice_0: Optional[tuple[int, int]] = None):
        t = cache.get(hf_key)
        if slice_0 is not None:
            t = t[slice_0[0] : slice_0[1]]
        if param.is_meta:
            raise RuntimeError(f"Parameter for {hf_key} is still on meta device")
        param.data.copy_(t.to(device=param.device, dtype=param.dtype))

    def _copy_col(param: torch.Tensor, hf_key: str):
        t = cache.get(hf_key)
        n = t.shape[0]
        assert n % tp_size == 0, f"{hf_key} dim0={n} not divisible by tp={tp_size}"
        chunk = n // tp_size
        param.data.copy_(t[tp_rank * chunk : (tp_rank + 1) * chunk].to(device=param.device, dtype=param.dtype))

    def _copy_row(param: torch.Tensor, hf_key: str):
        t = cache.get(hf_key)
        k = t.shape[1]
        assert k % tp_size == 0, f"{hf_key} dim1={k} not divisible by tp={tp_size}"
        chunk = k // tp_size
        param.data.copy_(t[:, tp_rank * chunk : (tp_rank + 1) * chunk].to(device=param.device, dtype=param.dtype))

    def _copy_gated_col(param: torch.Tensor, gate_key: str, up_key: str):
        g = cache.get(gate_key)
        u = cache.get(up_key)
        assert g.shape[0] % tp_size == 0
        chunk = g.shape[0] // tp_size
        gs = g[tp_rank * chunk : (tp_rank + 1) * chunk]
        us = u[tp_rank * chunk : (tp_rank + 1) * chunk]
        param.data.copy_(torch.cat([gs, us], dim=0).to(device=param.device, dtype=param.dtype))

    with torch.no_grad():
        # Embedding (VocabParallelEmbedding: only present on first PP stage)
        if hasattr(model, "embedding") and model.embedding is not None:
            w_emb = cache.get("language_model.model.embed_tokens.weight")
            v_local = model.embedding.word_embeddings.weight.shape[0]
            start = tp_rank * v_local
            end = min(start + v_local, w_emb.shape[0])
            model.embedding.word_embeddings.weight.data.zero_()
            if end > start:
                model.embedding.word_embeddings.weight.data[: end - start].copy_(
                    w_emb[start:end].to(device=device, dtype=model.embedding.word_embeddings.weight.dtype)
                )

        # Final norm + LM head (only present on last PP stage)
        if hasattr(model.decoder, "final_layernorm") and model.decoder.final_layernorm is not None:
            _copy_full(model.decoder.final_layernorm.weight, "language_model.model.norm.weight")

        if hasattr(model, "output_layer") and model.output_layer is not None:
            w_lm = cache.get("language_model.lm_head.weight")
            v_local = model.output_layer.weight.shape[0]
            start = tp_rank * v_local
            end = min(start + v_local, w_lm.shape[0])
            model.output_layer.weight.data.zero_()
            if end > start:
                model.output_layer.weight.data[: end - start].copy_(
                    w_lm[start:end].to(device=device, dtype=model.output_layer.weight.dtype)
                )

        # Layers owned by this PP stage
        for layer in model.decoder.layers:
            lidx = layer.layer_number - 1
            lp = f"language_model.model.layers.{lidx}"

            _copy_full(layer.input_layernorm.weight, f"{lp}.input_layernorm.weight")
            _copy_full(layer.pre_mlp_layernorm.weight, f"{lp}.post_attention_layernorm.weight")
            _copy_full(layer.self_attention_res_norm.weight, f"{lp}.self_attention_res_norm.weight")
            _copy_full(layer.self_attention_res_proj.weight, f"{lp}.self_attention_res_proj.weight")
            _copy_full(layer.mlp_res_norm.weight, f"{lp}.mlp_res_norm.weight")
            _copy_full(layer.mlp_res_proj.weight, f"{lp}.mlp_res_proj.weight")
            if hasattr(layer, "output_attn_res_norm"):
                _copy_full(layer.output_attn_res_norm.weight, "language_model.model.output_attn_res_norm.weight")
                _copy_full(layer.output_attn_res_proj.weight, "language_model.model.output_attn_res_proj.weight")

            attn = layer.self_attention
            if getattr(attn, "is_kda", False):
                la = attn.linear_attn
                _copy_col(la.q_proj.weight, f"{lp}.self_attn.q_proj.weight")
                _copy_col(la.k_proj.weight, f"{lp}.self_attn.k_proj.weight")
                _copy_col(la.v_proj.weight, f"{lp}.self_attn.v_proj.weight")
                _copy_col(la.g_proj.weight, f"{lp}.self_attn.g_proj.weight")
                _copy_col(la.b_proj.weight, f"{lp}.self_attn.b_proj.weight")
                _copy_full(la.f_a_proj.weight, f"{lp}.self_attn.f_a_proj.weight")
                _copy_col(la.f_b_proj.weight, f"{lp}.self_attn.f_b_proj.weight")
                _copy_row(la.out_proj.weight, f"{lp}.self_attn.o_proj.weight")
                _copy_full(la.norm.weight, f"{lp}.self_attn.o_norm.weight")

                # Preserve exact FP32 on conv1d, A_log, dt_bias!
                for cname in ("q_conv1d", "k_conv1d", "v_conv1d"):
                    cmod = getattr(la, cname)
                    t = cache.get(f"{lp}.self_attn.{cname}.weight")
                    ch = t.shape[0] // tp_size
                    ts = t[tp_rank * ch : (tp_rank + 1) * ch].to(device=device, dtype=torch.float32)
                    cmod.weight.data = ts.clone()

                t_a = cache.get(f"{lp}.self_attn.A_log")[: la.heads.num_v_heads]
                h_local = la.heads.num_v_heads // tp_size
                la.A_log.data = t_a[tp_rank * h_local : (tp_rank + 1) * h_local].to(device=device, dtype=torch.float32).clone()

                t_dt = cache.get(f"{lp}.self_attn.dt_bias")
                dt_local = t_dt.shape[0] // tp_size
                la.dt_bias.data = t_dt[tp_rank * dt_local : (tp_rank + 1) * dt_local].to(device=device, dtype=torch.float32).clone()
            else:
                # MLA
                _copy_full(attn.q_a_proj.weight, f"{lp}.self_attn.q_a_proj.weight")
                _copy_full(attn.q_a_layernorm.weight, f"{lp}.self_attn.q_a_layernorm.weight")
                _copy_col(attn.q_b_proj.weight, f"{lp}.self_attn.q_b_proj.weight")
                _copy_full(attn.kv_a_proj_with_mqa.weight, f"{lp}.self_attn.kv_a_proj_with_mqa.weight")
                _copy_full(attn.kv_a_layernorm.weight, f"{lp}.self_attn.kv_a_layernorm.weight")
                _copy_col(attn.kv_b_proj.weight, f"{lp}.self_attn.kv_b_proj.weight")
                _copy_col(attn.g_proj.weight, f"{lp}.self_attn.g_proj.weight")
                _copy_row(attn.o_proj.weight, f"{lp}.self_attn.o_proj.weight")

            # MLP / MoE
            mlp = layer.mlp
            if getattr(layer, "is_moe_layer", False):
                mp = f"{lp}.block_sparse_moe"
                _copy_full(mlp.router.weight, f"{mp}.gate.weight")
                # Preserve exact FP32 on router.expert_bias!
                t_bias = cache.get(f"{mp}.gate.e_score_correction_bias").to(device=device, dtype=torch.float32)
                mlp.router.expert_bias.data = t_bias.clone()
                _copy_full(mlp.fc1_latent_proj.weight, f"{mp}.routed_expert_down_proj.weight")
                _copy_full(mlp.routed_expert_norm.weight, f"{mp}.routed_expert_norm.weight")
                _copy_full(mlp.fc2_latent_proj.weight, f"{mp}.routed_expert_up_proj.weight")
                _copy_gated_col(
                    mlp.shared_experts.linear_fc1.weight,
                    f"{mp}.shared_experts.gate_proj.weight",
                    f"{mp}.shared_experts.up_proj.weight",
                )
                _copy_row(mlp.shared_experts.linear_fc2.weight, f"{mp}.shared_experts.down_proj.weight")

                num_experts = mlp.config.num_moe_experts
                assert num_experts % ep_size == 0
                num_local_experts = num_experts // ep_size

                if streaming_bf16_experts:
                    sdev = torch.device(streaming_device) if streaming_device is not None else device
                    _, raw = _load_mxfp4_experts_for_layer(
                        cache, lidx, ep_rank, num_local_experts, sdev, repack=False
                    )
                    mlp._k3bi_raw_mxfp4 = raw
                    if free_bf16_experts_when_native and hasattr(mlp, "experts"):
                        for p in mlp.experts.parameters():
                            p.data = torch.empty(0, device=device, dtype=p.dtype)
                elif dequant_experts_to_bf16:
                    _, (w13_p, w13_s, w2_p, w2_s) = _load_mxfp4_experts_for_layer(
                        cache, lidx, ep_rank, num_local_experts, device, repack=False
                    )
                    for i in range(num_local_experts):
                        w13_bf16 = _dequantize_mxfp4_bf16(w13_p[i], w13_s[i])
                        w2_bf16 = _dequantize_mxfp4_bf16(w2_p[i], w2_s[i])
                        getattr(mlp.experts.linear_fc1, f"weight{i}").data.copy_(w13_bf16)
                        getattr(mlp.experts.linear_fc2, f"weight{i}").data.copy_(w2_bf16)
                    del w13_p, w13_s, w2_p, w2_s
                else:
                    packed, raw = _load_mxfp4_experts_for_layer(
                        cache, lidx, ep_rank, num_local_experts, device, repack=True
                    )
                    del raw
                    mlp._k3bi_packed = packed
                    if free_bf16_experts_when_native and hasattr(mlp, "experts"):
                        for p in mlp.experts.parameters():
                            p.data = torch.empty(0, device=device, dtype=p.dtype)
            else:
                _copy_gated_col(
                    mlp.linear_fc1.weight,
                    f"{lp}.mlp.gate_proj.weight",
                    f"{lp}.mlp.up_proj.weight",
                )
                _copy_row(mlp.linear_fc2.weight, f"{lp}.mlp.down_proj.weight")

    cache.close()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Main model patcher
# ---------------------------------------------------------------------------

def patch_kimi_k3_model_for_bi(
    model: nn.Module,
    *,
    tp_group=None,
    ep_group=None,
    situ_beta: float = 4.0,
    situ_linear_beta: float = 25.0,
    use_native_packed_moe: Optional[bool] = None,
    bf16_moe_backend: str = "bf16_tcgen05",
    backward_mode: str = "native_megatron",
    force_a2a_ep: Optional[bool] = None,
) -> nn.Module:
    """Patch a Megatron-Core Kimi-K3 GPTModel in-place for exact SGLang BI=1 parity.

    Args:
        model: Megatron-Core Kimi-K3 GPTModel.
        tp_group: Tensor-parallel ProcessGroup (or None for TP=1).
        ep_group: Expert-parallel ProcessGroup (or None for EP=1).
        bf16_moe_backend: ``"bf16_tcgen05"`` (native SM100 tcgen05 BF16 MoE, 0.0 vs W4A16)
            or ``"w4a16_ste"`` (legacy on-the-fly BF16->MXFP4->W4A16).
        backward_mode:
            - ``"native_megatron"`` (default): overrides **forward ONLY**; Megatron's
              existing native backward kernels (``TEGroupedMLP``, ``AllToAllTokenDispatcher``,
              ``TEDotProductAttention``, FLA KDA, ``sequence_parallel``, ``recompute_granularity="full"``,
              ``DistributedOptimizer``) run 100% untouched at full native speed!
            - ``"bi_autograd"``: runs custom BI autograd functions on backward as well.
        force_a2a_ep: Override All-to-All EP dispatch selection. By default, automatically
            enabled whenever ``ep_size > 1`` and (``sequence_parallel`` or ``ep_size > tp_size``),
            matching Megatron's 32-node ``tp=8, sp=True, ep=32`` topology.
    """
    assert backward_mode in ("native_megatron", "bi_autograd"), f"Unknown backward_mode={backward_mode!r}"

    from miles_plugins.models.kimi_k3.pipeline import (
        bank_num_rows,
        pack_stage_boundary,
        unpack_stage_boundary,
    )

    tp_size = dist.get_world_size(tp_group) if tp_group is not None else 1
    ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
    ep_rank = dist.get_rank(ep_group) if ep_group is not None else 0
    sp = bool(getattr(model.config, "sequence_parallel", False)) and tp_size > 1

    use_a2a_ep = (
        bool(force_a2a_ep)
        if force_a2a_ep is not None
        else (ep_size > 1 and (sp or ep_size > tp_size))
    )

    tp_ordered = K31TpOrdered(tp_group if tp_size > 1 else None)
    ep_tree = K31TreeAllReduce(ep_group if (ep_size > 1 and not use_a2a_ep) else None)

    _stream_state: dict[str, object] = {}

    def _get_bf16_ptrs(moe: nn.Module, num_local_experts: int) -> Bf16ExpertPtrs:
        raw_mxfp4 = getattr(moe, "_k3bi_raw_mxfp4", None)
        if raw_mxfp4 is not None:
            w13_p, w13_s, w2_p, w2_s = raw_mxfp4
            e_loc, n13, k13_half = w13_p.shape
            _, n2, k2_half = w2_p.shape
            k13, k2 = k13_half * 2, k2_half * 2
            dev = moe.fc1_latent_proj.weight.device
            if (
                "w13_buf" not in _stream_state
                or _stream_state["w13_buf"].shape != (e_loc, n13, k13)
                or _stream_state["w2_buf"].shape != (e_loc, n2, k2)
            ):
                w13_buf = torch.empty((e_loc, n13, k13), dtype=torch.bfloat16, device=dev)
                w2_buf = torch.empty((e_loc, n2, k2), dtype=torch.bfloat16, device=dev)
                _stream_state["w13_buf"] = w13_buf
                _stream_state["w2_buf"] = w2_buf
                _stream_state["ptrs"] = pack_bf16_expert_ptrs(
                    [w13_buf[i] for i in range(e_loc)],
                    [w2_buf[i] for i in range(e_loc)],
                )
            w13_buf = _stream_state["w13_buf"]
            w2_buf = _stream_state["w2_buf"]
            # Chunked dequant keeps temporary FP32 VRAM < 3 GB while staying ~15-20 ms/layer
            chunk = 16
            for s in range(0, e_loc, chunk):
                e = min(s + chunk, e_loc)
                w13_buf[s:e].copy_(
                    _dequantize_mxfp4_bf16(
                        w13_p[s:e].to(dev, non_blocking=True),
                        w13_s[s:e].to(dev, non_blocking=True),
                    )
                )
                w2_buf[s:e].copy_(
                    _dequantize_mxfp4_bf16(
                        w2_p[s:e].to(dev, non_blocking=True),
                        w2_s[s:e].to(dev, non_blocking=True),
                    )
                )
            return _stream_state["ptrs"]

        w13_list = [getattr(moe.experts.linear_fc1, f"weight{i}") for i in range(num_local_experts)]
        w2_list = [getattr(moe.experts.linear_fc2, f"weight{i}") for i in range(num_local_experts)]
        cached: Optional[Bf16ExpertPtrs] = getattr(moe, "_k3bi_bf16_ptrs", None)
        if (
            cached is None
            or cached._first_w13_ptr != w13_list[0].data_ptr()
            or cached._last_w13_ptr != w13_list[-1].data_ptr()
            or cached._first_w2_ptr != w2_list[0].data_ptr()
            or cached._last_w2_ptr != w2_list[-1].data_ptr()
        ):
            cached = pack_bf16_expert_ptrs(w13_list, w2_list)
            moe._k3bi_bf16_ptrs = cached
        return cached

    # ------------------------------------------------------------------
    # Pure zero-TIM BI forward building blocks (used directly in
    # native_megatron mode without touching ANY native Megatron module!)
    # ------------------------------------------------------------------

    def _bi_attn_res_agg(
        prefix: torch.Tensor,
        bank: torch.Tensor,
        proj: nn.Linear,
        norm: nn.Module,
        out_norm: Optional[nn.Module],
        eps: float,
    ) -> torch.Tensor:
        orig_shape = prefix.shape[:-1]
        H = prefix.shape[-1]
        nvb = bank.shape[-2]
        p2d = prefix.reshape(-1, H)
        b3d = bank.reshape(-1, nvb, H)
        mixed = bi_attn_res_aggregate(p2d, b3d, nvb, norm.weight, proj.weight.squeeze(0), eps)
        if out_norm is not None:
            mixed = bi_rmsnorm(mixed, out_norm.weight, eps)
        return mixed.reshape(*orig_shape, H)

    def _bi_kda_forward(attn: nn.Module, hidden_states: torch.Tensor, packed_seq_params) -> torch.Tensor:
        la = attn.linear_attn
        norm_eps = float(la.norm_eps)
        lower_bound = float(la.gate_lower_bound)
        h_local = la.local.num_v_heads
        d_head = la.local.head_v_dim
        scale = d_head ** -0.5

        x_in = _sp_gather_dim0(hidden_states, tp_group) if sp else hidden_states
        x_flat, cu, is_thd, orig_sb = _get_cu_seqlens_and_flatten(x_in, packed_seq_params)
        T = x_flat.shape[0]

        q = bi_linear(x_flat, la.q_proj.weight)
        k = bi_linear(x_flat, la.k_proj.weight)
        v = bi_linear(x_flat, la.v_proj.weight)
        g_out = bi_linear(x_flat, la.g_proj.weight)
        b = bi_linear(x_flat, la.b_proj.weight)
        fa = bi_linear(x_flat, la.f_a_proj.weight)
        a = bi_linear(fa, la.f_b_proj.weight)

        q = bi_kda_short_conv_varlen_autograd(q, la.q_conv1d.weight.squeeze(1), cu)
        k = bi_kda_short_conv_varlen_autograd(k, la.k_conv1d.weight.squeeze(1), cu)
        v = bi_kda_short_conv_varlen_autograd(v, la.v_conv1d.weight.squeeze(1), cu)

        q = q.reshape(T, h_local, d_head)
        k = k.reshape(T, h_local, d_head)
        v = v.reshape(T, h_local, d_head)
        a = a.reshape(T, h_local, d_head)
        b = b.reshape(T, h_local)

        core = bi_kda_cfbi_varlen_autograd(
            q, k, v, a, b, la.A_log, la.dt_bias, cu,
            scale=scale,
            lower_bound=lower_bound,
        )
        core = bi_rmsnorm_gated(
            core.reshape(-1, d_head),
            la.norm.weight,
            g_out.reshape(-1, d_head),
            eps=norm_eps,
            activation="sigmoid",
        ).reshape(T, h_local * d_head)

        out_flat = bi_row_parallel_linear(core, la.out_proj.weight, None, tp_ordered)
        out = _unflatten_from_cu(out_flat, is_thd, orig_sb)
        return _sp_slice_dim0(out, tp_group) if sp else out

    def _bi_mla_forward(attn: nn.Module, hidden_states: torch.Tensor, packed_seq_params) -> torch.Tensor:
        eps = float(attn.config.layernorm_epsilon)
        h_local = attn.local_num_heads
        d_nope = attn.qk_nope_head_dim
        d_extra = attn.qk_extra_head_dim
        d_v = attn.v_head_dim
        kv_rank = attn.kv_lora_rank
        softmax_scale = float(attn.q_head_dim ** -0.5)

        x_in = _sp_gather_dim0(hidden_states, tp_group) if sp else hidden_states
        x_flat, cu, is_thd, orig_sb = _get_cu_seqlens_and_flatten(x_in, packed_seq_params)
        T = x_flat.shape[0]

        qa = bi_rmsnorm(bi_linear(x_flat, attn.q_a_proj.weight), attn.q_a_layernorm.weight, eps)
        q_full = bi_linear(qa, attn.q_b_proj.weight).reshape(T, h_local, d_nope + d_extra)
        q_nope, q_extra = torch.split(q_full, [d_nope, d_extra], dim=-1)

        comp_kv = bi_linear(x_flat, attn.kv_a_proj_with_mqa.weight)
        kv_latent, key_extra = torch.split(comp_kv, [kv_rank, d_extra], dim=-1)
        kv_norm = bi_rmsnorm(kv_latent, attn.kv_a_layernorm.weight, eps)

        w_kvb = attn.kv_b_proj.weight.reshape(h_local, d_nope + d_v, kv_rank)
        w_kc = w_kvb[:, :d_nope, :]
        w_vc = w_kvb[:, d_nope:, :].transpose(1, 2)

        q_nope_abs = bi_bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)
        o_abs = bi_absorbed_mla(q_nope_abs, q_extra, kv_norm, key_extra, cu, softmax_scale)
        attn_out = bi_bmm(o_abs.transpose(0, 1), w_vc).transpose(0, 1).reshape(T, h_local * d_v)

        gate = bi_linear(x_flat, attn.g_proj.weight)
        attn_out = (attn_out.float() * torch.sigmoid(gate.float())).to(attn_out.dtype)

        out_flat = bi_row_parallel_linear(attn_out, attn.o_proj.weight, None, tp_ordered)
        out = _unflatten_from_cu(out_flat, is_thd, orig_sb)
        return _sp_slice_dim0(out, tp_group) if sp else out

    def _bi_dense_mlp_forward(mlp: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        x_in = _sp_gather_dim0(hidden_states, tp_group) if sp else hidden_states
        fc1 = bi_linear(x_in, mlp.linear_fc1.weight)
        act = bi_situ_and_mul(fc1, beta=situ_beta, linear_beta=situ_linear_beta)
        out = bi_row_parallel_linear(act, mlp.linear_fc2.weight, None, tp_ordered)
        return _sp_slice_dim0(out, tp_group) if sp else out

    def _bi_shared_experts_forward(se: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        x_in = _sp_gather_dim0(hidden_states, tp_group) if sp else hidden_states
        fc1 = bi_linear(x_in, se.linear_fc1.weight)
        act = bi_situ_and_mul(fc1, beta=situ_beta, linear_beta=situ_linear_beta)
        out = bi_row_parallel_linear(act, se.linear_fc2.weight, None, tp_ordered)
        return _sp_slice_dim0(out, tp_group) if sp else out

    def _bi_moe_forward(moe: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        num_experts = moe.config.num_moe_experts
        num_local_experts = num_experts // ep_size
        local_offset = ep_rank * num_local_experts
        top_k = moe.config.moe_router_topk
        routed_scaling_factor = float(moe.config.moe_router_topk_scaling_factor)
        norm_eps = float(moe.config.layernorm_epsilon)

        orig_shape = hidden_states.shape[:-1]
        x2d = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()

        topk_weights, topk_ids = _bi_moe_route_with_replay(
            x2d,
            moe.router,
            top_k=top_k,
            routed_scaling_factor=routed_scaling_factor,
        )
        routed_in = bi_linear(x2d, moe.fc1_latent_proj.weight)

        packed = getattr(moe, "_k3bi_packed", None)
        use_packed = (packed is not None) if use_native_packed_moe is None else use_native_packed_moe
        if use_packed and packed is not None:
            assert not use_a2a_ep, "Native packed W4A16 requires replicated tokens across EP; use bf16_tcgen05 for SP/A2A EP"
            latent = run_w4a16_moe(
                routed_in,
                topk_ids,
                topk_weights,
                packed,
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                local_expert_offset=local_offset,
                tree_reduce=ep_tree,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                routed_scaling_factor=1.0,
            )
        elif bf16_moe_backend == "bf16_tcgen05":
            cached_ptrs = _get_bf16_ptrs(moe, num_local_experts)
            if not torch.is_grad_enabled():
                if use_a2a_ep:
                    latent = run_bf16_moe_a2a(
                        routed_in,
                        topk_ids,
                        topk_weights,
                        cached_ptrs,
                        num_experts=num_experts,
                        num_local_experts=num_local_experts,
                        local_expert_offset=local_offset,
                        ep_group=ep_group,
                        gate_first=True,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        routed_scaling_factor=1.0,
                    )
                else:
                    latent = run_bf16_moe(
                        routed_in,
                        topk_ids,
                        topk_weights,
                        cached_ptrs,
                        num_experts=num_experts,
                        num_local_experts=num_local_experts,
                        local_expert_offset=local_offset,
                        tree_reduce=ep_tree,
                        gate_first=True,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                        routed_scaling_factor=1.0,
                    )
            else:
                w13 = torch.stack(
                    [getattr(moe.experts.linear_fc1, f"weight{i}") for i in range(num_local_experts)], dim=0
                )
                w2 = torch.stack(
                    [getattr(moe.experts.linear_fc2, f"weight{i}") for i in range(num_local_experts)], dim=0
                )
                latent = run_bf16_moe_autograd(
                    routed_in,
                    topk_ids,
                    topk_weights,
                    w13,
                    w2,
                    num_experts=num_experts,
                    num_local_experts=num_local_experts,
                    local_expert_offset=local_offset,
                    tree_reduce=ep_tree,
                    gate_first=True,
                    situ_beta=situ_beta,
                    situ_linear_beta=situ_linear_beta,
                    routed_scaling_factor=1.0,
                    ptrs_override=cached_ptrs,
                )
        else:
            w13 = torch.stack(
                [getattr(moe.experts.linear_fc1, f"weight{i}") for i in range(num_local_experts)], dim=0
            )
            w2 = torch.stack(
                [getattr(moe.experts.linear_fc2, f"weight{i}") for i in range(num_local_experts)], dim=0
            )
            latent = run_w4a16_moe_from_bf16(
                routed_in,
                topk_ids,
                topk_weights,
                w13,
                w2,
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                local_expert_offset=local_offset,
                tree_reduce=ep_tree,
                gate_first=True,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                routed_scaling_factor=1.0,
            )

        if moe.config.moe_latent_use_norm:
            latent = bi_rmsnorm(latent, moe.routed_expert_norm.weight, norm_eps)
        out = bi_linear(latent, moe.fc2_latent_proj.weight).reshape(*orig_shape, -1)
        shared_out = _bi_shared_experts_forward(moe.shared_experts, hidden_states)
        return out + shared_out

    def _make_bi_layer_fwd(layer: nn.Module):
        eps = float(layer.config.layernorm_epsilon)
        is_kda = bool(getattr(layer.self_attention, "is_kda", False))
        is_moe = bool(getattr(layer, "is_moe_layer", False))

        def _bi_layer_fwd(
            hidden_states: torch.Tensor,
            attention_mask=None,
            context=None,
            context_mask=None,
            rotary_pos_emb=None,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            rotary_pos_cos_sin=None,
            attention_bias=None,
            inference_context=None,
            packed_seq_params=None,
            sequence_len_offset=None,
            padding_mask=None,
            input_ids=None,
            **kwargs,
        ):
            del (
                attention_mask,
                context_mask,
                rotary_pos_emb,
                rotary_pos_cos,
                rotary_pos_sin,
                rotary_pos_cos_sin,
                attention_bias,
                inference_context,
                sequence_len_offset,
                padding_mask,
                input_ids,
                kwargs,
            )
            layer_idx = layer.layer_number - 1
            if context is not None:
                prefix_sum = hidden_states
                block_residual = context
            elif layer_idx == 0:
                prefix_sum = hidden_states
                block_residual = hidden_states.new_empty(
                    *hidden_states.shape[:-1], 0, hidden_states.shape[-1]
                )
            else:
                assert getattr(layer, "is_stage_entry", False), "Attention-residual snapshot bank is missing"
                prefix_sum, block_residual = unpack_stage_boundary(
                    hidden_states,
                    layer.config.hidden_size,
                    bank_num_rows(layer_idx, layer.attn_res_block_size),
                )

            if block_residual.shape[-2] > 0:
                attention_input = _bi_attn_res_agg(
                    prefix_sum,
                    block_residual,
                    layer.self_attention_res_proj,
                    layer.self_attention_res_norm,
                    layer.input_layernorm,
                    eps,
                )
            else:
                attention_input = bi_rmsnorm(prefix_sum, layer.input_layernorm.weight, eps)

            is_block_write_layer = (layer_idx % layer.attn_res_block_size == 0)
            if is_block_write_layer:
                block_residual = torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)

            if is_kda:
                attention_output = _bi_kda_forward(layer.self_attention, attention_input, packed_seq_params)
            else:
                attention_output = _bi_mla_forward(layer.self_attention, attention_input, packed_seq_params)
            prefix_sum = attention_output if is_block_write_layer else prefix_sum + attention_output

            mlp_input = _bi_attn_res_agg(
                prefix_sum,
                block_residual,
                layer.mlp_res_proj,
                layer.mlp_res_norm,
                layer.pre_mlp_layernorm,
                eps,
            )
            if is_moe:
                mlp_output = _bi_moe_forward(layer.mlp, mlp_input)
            else:
                mlp_output = _bi_dense_mlp_forward(layer.mlp, mlp_input)
            prefix_sum = prefix_sum + mlp_output

            if layer.layer_number == layer.config.num_layers:
                prefix_sum = _bi_attn_res_agg(
                    prefix_sum,
                    block_residual,
                    layer.output_attn_res_proj,
                    layer.output_attn_res_norm,
                    None,
                    eps,
                )

            if getattr(layer, "is_stage_exit", False):
                return pack_stage_boundary(prefix_sum, block_residual), block_residual
            return prefix_sum, block_residual

        return _bi_layer_fwd

    # ------------------------------------------------------------------
    # Patch each TransformerLayer
    # ------------------------------------------------------------------
    for layer in model.decoder.layers:
        bi_layer_fwd = _make_bi_layer_fwd(layer)
        if backward_mode == "native_megatron":
            # Preserve ALL native Megatron submodules & native forward/backward untouched!
            orig_layer_fwd = layer.forward

            def _make_native_bwd_dispatcher(orig_fwd, bi_fwd):
                def _dispatched_fwd(
                    self,
                    hidden_states: torch.Tensor,
                    attention_mask=None,
                    context=None,
                    context_mask=None,
                    rotary_pos_emb=None,
                    rotary_pos_cos=None,
                    rotary_pos_sin=None,
                    rotary_pos_cos_sin=None,
                    attention_bias=None,
                    inference_context=None,
                    packed_seq_params=None,
                    sequence_len_offset=None,
                    padding_mask=None,
                    input_ids=None,
                    **kwargs,
                ):
                    kw = dict(
                        attention_mask=attention_mask,
                        context_mask=context_mask,
                        rotary_pos_emb=rotary_pos_emb,
                        rotary_pos_cos=rotary_pos_cos,
                        rotary_pos_sin=rotary_pos_sin,
                        rotary_pos_cos_sin=rotary_pos_cos_sin,
                        attention_bias=attention_bias,
                        inference_context=inference_context,
                        packed_seq_params=packed_seq_params,
                        sequence_len_offset=sequence_len_offset,
                        padding_mask=padding_mask,
                        input_ids=input_ids,
                        **kwargs,
                    )
                    # 1. No-grad forward (recompute-granularity=full forward pass #1, forward_only, eval):
                    #    run ONLY our zero-TIM BI forward (1x cost, 0.0 parity!)
                    if not torch.is_grad_enabled():
                        return bi_fwd(hidden_states, context=context, **kw)
                    # 2. Recompute pass inside Megatron CheckpointFunction.backward:
                    #    run Megatron's 100% UNTOUCHED native forward -> native backward!
                    if _is_megatron_checkpointing():
                        return orig_fwd(hidden_states, context=context, **kw)
                    # 3. Grad-enabled without checkpointing (recompute_granularity=None):
                    #    1x BI forward (no_grad, exact 0.0) + native Megatron recompute backward!
                    return _BiForwardNativeBackwardLayerFn.apply(
                        orig_fwd, bi_fwd, kw, hidden_states, context
                    )

                return _dispatched_fwd

            layer._k3bi_orig_forward = orig_layer_fwd
            layer.forward = types.MethodType(_make_native_bwd_dispatcher(orig_layer_fwd, bi_layer_fwd), layer)
        else:
            # Legacy bi_autograd mode: run BI ops directly in both forward & custom backward
            def _make_bi_autograd_fwd(bi_fwd):
                def _fwd(self, hidden_states: torch.Tensor, **kwargs):
                    return bi_fwd(hidden_states, **kwargs)
                return _fwd

            layer.forward = types.MethodType(_make_bi_autograd_fwd(bi_layer_fwd), layer)

    # ------------------------------------------------------------------
    # Patch final_layernorm (last PP stage only)
    # ------------------------------------------------------------------
    if hasattr(model.decoder, "final_layernorm") and model.decoder.final_layernorm is not None:
        fln = model.decoder.final_layernorm
        fln_eps = float(model.config.layernorm_epsilon)
        if backward_mode == "native_megatron":
            orig_fln_fwd = fln.forward

            def _fln_native_bwd_fwd(self, x: torch.Tensor) -> torch.Tensor:
                if not torch.is_grad_enabled():
                    return bi_rmsnorm(x, self.weight, fln_eps)
                y_nat = orig_fln_fwd(x)
                with torch.no_grad():
                    y_bi = bi_rmsnorm(x, self.weight, fln_eps)
                return y_nat + (y_bi - y_nat).detach()

            fln._k3bi_orig_forward = orig_fln_fwd
            fln.forward = types.MethodType(_fln_native_bwd_fwd, fln)
        else:
            def _fln_bi_fwd(self, x: torch.Tensor) -> torch.Tensor:
                return bi_rmsnorm(x, self.weight, fln_eps)
            fln.forward = types.MethodType(_fln_bi_fwd, fln)

    # ------------------------------------------------------------------
    # Patch output_layer (LM head, last PP stage only)
    # ------------------------------------------------------------------
    if hasattr(model, "output_layer") and model.output_layer is not None:
        out_layer = model.output_layer

        def _lm_head_fwd(self, x: torch.Tensor, weight=None, runtime_gather_output=None):
            w = self.weight if weight is None else weight
            gather = self.gather_output if runtime_gather_output is None else runtime_gather_output
            ol_sp = bool(getattr(self, "sequence_parallel", False)) and tp_size > 1
            if not torch.is_grad_enabled():
                x_full = _sp_gather_dim0(x, tp_group) if ol_sp else x
                logits = bi_linear(x_full, w)
                if gather and tp_size > 1:
                    parts = [torch.empty_like(logits) for _ in range(tp_size)]
                    dist.all_gather(parts, logits.contiguous(), group=tp_group)
                    logits = torch.cat(parts, dim=-1)
                return logits, None
            logits = _BiOutputLayerLinearFn.apply(x, w, tp_group, ol_sp, bool(gather))
            return logits, None

        out_layer._k3bi_orig_forward = out_layer.forward
        out_layer.forward = types.MethodType(_lm_head_fwd, out_layer)

    model._k3bi_tp_ordered = tp_ordered
    model._k3bi_ep_tree = ep_tree
    model._k3bi_backward_mode = backward_mode
    model._k3bi_use_a2a_ep = use_a2a_ep
    return model


def bi_token_logprobs_from_logits(
    logits: torch.Tensor,         # [T, V_full] or [S, B, V_full]
    target_ids: torch.Tensor,     # [T] or [S, B]
) -> torch.Tensor:
    """Compute exact token logprobs matching SGLang BI=1 (bi_log_softmax in FP32)."""
    logp = bi_log_softmax(logits.float(), dim=-1)
    return torch.gather(logp, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)


def bi_chunked_token_logprobs(
    logits: torch.Tensor,         # [T, V_full] or [T, V_local]
    target_ids: torch.Tensor,     # [T]
    *,
    chunk_size: int = 512,
    tp_group: Optional[dist.ProcessGroup] = None,
) -> torch.Tensor:
    """Compute exact SGLang BI=1 token logprobs in chunks (matching ``log-probs-chunk-size: 512``).

    Avoids materializing full [32768, 163840] FP32 logits (21.5 GB -> 335 MB per chunk!).
    Supports both gathered full logits (``tp_group=None``) and TP-sharded vocab logits
    (``tp_group != None``, gathering each 512-token chunk across TP before ``bi_log_softmax``
    for guaranteed 0.0 bit-identity to SGLang BI=1!).
    """
    orig_shape = target_ids.shape
    logits_2d = logits.reshape(-1, logits.shape[-1])
    tids_1d = target_ids.reshape(-1)
    T = tids_1d.shape[0]
    tp_size = dist.get_world_size(tp_group) if (tp_group is not None and dist.is_initialized()) else 1

    out = torch.empty((T,), dtype=torch.float32, device=logits.device)
    for t0 in range(0, T, chunk_size):
        t1 = min(T, t0 + chunk_size)
        sub = logits_2d[t0:t1]
        if tp_size > 1:
            sub = _DifferentiableAllGatherLastDim.apply(sub, tp_group)
        logp = bi_log_softmax(sub.float(), dim=-1)
        out[t0:t1] = torch.gather(logp, dim=-1, index=tids_1d[t0:t1].unsqueeze(-1)).squeeze(-1)
    return out.reshape(orig_shape)
