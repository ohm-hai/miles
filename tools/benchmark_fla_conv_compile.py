"""CUDA-only diagnostic for FLA/KDA cold compilation and cache reuse.

Run in the selected training image with an isolated FLA source on PYTHONPATH:
    python tools/benchmark_fla_conv_compile.py --output /tmp/result \
        --cache-dir /tmp/isolated-triton --channels 1536 --lengths 8192 9216 10001

The optional --operation kda exercises the native KimiDeltaAttention module with
TP8 rank-local head dimensions and TP1 communication. The l2norm mode isolates
row-count bucketing. None of these modes is a full model update.
It never changes installed sources, optimizer state, or another run's caches.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import socket
import time
from collections import Counter
from pathlib import Path


def cache_inventory(root: Path) -> dict[str, int]:
    return {str(p.relative_to(root)): p.stat().st_mtime_ns for p in root.rglob("*.cubin")}


def jit_variants(kernel) -> int:
    while not hasattr(kernel, "device_caches"):
        kernel = kernel.fn
    return sum(len(value[0]) for value in kernel.device_caches.values())


def autotune_keys(kernel) -> int:
    while not hasattr(kernel, "cache"):
        kernel = kernel.fn
    return len(kernel.cache)


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def tensor_digest(tensor) -> str:
    import torch

    return hashlib.sha256(tensor.detach().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def prepare_case(args, backend: str, length: int, conv):
    import torch

    torch.manual_seed(args.seed + length)
    cuts = [0, length // 5, length // 2, length - 7, length]
    cu_cpu = torch.tensor(cuts, dtype=torch.int32)
    cu = cu_cpu.to(device="cuda")
    if args.operation == "l2norm":
        from fla.modules.l2norm import l2norm

        x = torch.randn(1, length, args.channels // 128, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        return x, {}, lambda: l2norm(x), cuts
    if args.operation == "conv":
        x = torch.randn(1, length, args.channels, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = (torch.randn(args.channels, args.width, device="cuda", dtype=torch.float32) * 0.1).requires_grad_()

        def forward():
            return conv(x=x, weight=weight, activation="silu", backend=backend, cu_seqlens=cu, cu_seqlens_cpu=cu_cpu)[
                0
            ]

        return x, {"dw": weight}, forward, cuts

    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_config import TransformerConfig

    from miles.backends.megatron_utils.fp32_param_utils import enforce_marked_param_dtypes
    from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import LinearAttnHeads
    from miles_plugins.models.linear_attn import KimiDeltaAttention

    heads = args.channels // 128
    config = TransformerConfig(
        num_layers=1,
        hidden_size=args.hidden_size,
        num_attention_heads=heads,
        kv_channels=128,
        params_dtype=torch.bfloat16,
        bf16=True,
        tensor_model_parallel_size=1,
    )
    model_parallel_cuda_manual_seed(args.seed + length)
    module = KimiDeltaAttention(
        config,
        LinearAttnHeads(heads, heads, 128, 128),
        args.width,
        1e-5,
        parallel_state.get_tensor_model_parallel_group(),
        gate_lower_bound=-5.0,
    )
    enforce_marked_param_dtypes([module])
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        getattr(module, name).backend = backend
    x = torch.randn(1, length, args.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def forward():
        return module.out_proj(module(x, cu))

    return x, dict(module.named_parameters()), forward, cuts


def run_case(args, backend: str, length: int, repeat: int, kernels: tuple, conv) -> dict:
    import torch

    torch.cuda.reset_peak_memory_stats()
    x, parameters, execute, cuts = prepare_case(args, backend, length, conv)
    grad = torch.randn_like(x)
    before_files = cache_inventory(args.cache_dir)
    before_variants = [jit_variants(k) for k in kernels]
    before_keys = [autotune_keys(k) for k in kernels]
    torch.cuda.synchronize()
    started = time.perf_counter()
    y = execute()
    torch.cuda.synchronize()
    forward = time.perf_counter() - started
    started = time.perf_counter()
    y.backward(grad)
    torch.cuda.synchronize()
    backward = time.perf_counter() - started
    values = {"y": y.detach().cpu(), "dx": x.grad.detach().cpu()}
    values.update({name: p.grad.detach().cpu() for name, p in parameters.items() if p.grad is not None})
    assert all(torch.isfinite(v).all().item() for v in values.values())
    name = f"{backend}-{length}"
    comparison = {}
    if args.reference is not None:
        original = torch.load(args.reference / f"{name}.pt", weights_only=True)
        assert values.keys() == original.keys(), "Output/gradient populations differ"
        for key, value in values.items():
            baseline = original[key]
            diff = (value.float() - baseline.float()).abs()
            comparison[key] = {
                "bit_equal": torch.equal(value, baseline),
                "max_abs": diff.max().item(),
                "relative_l2": (diff.norm() / baseline.float().norm().clamp_min(1e-12)).item(),
            }
            torch.testing.assert_close(value, baseline, rtol=1e-2, atol=1e-2)
    if repeat == 0 and args.save_tensors:
        torch.save(values, args.output / f"{name}.pt")
    after_files = cache_inventory(args.cache_dir)
    return {
        "operation": args.operation,
        "kda_tilelang": os.environ.get("FLA_TILELANG"),
        "backend": backend,
        "length": length,
        "channels": args.channels,
        "conv_width": args.width,
        "input_dtype": str(x.dtype),
        "parameter_dtypes": sorted({str(p.dtype) for p in parameters.values()}),
        "cu_seqlens": cuts,
        "repeat": repeat,
        "forward_seconds": forward,
        "backward_seconds": backward,
        "total_seconds": forward + backward,
        "new_cubin_files": len(after_files.keys() - before_files.keys()),
        "compiled_kernel_names": dict(Counter(Path(k).name for k in after_files.keys() - before_files.keys())),
        "rewritten_cubin_files": sum(after_files[k] != v for k, v in before_files.items() if k in after_files),
        "new_jit_variants": [jit_variants(k) - n for k, n in zip(kernels, before_variants, strict=True)],
        "new_autotune_keys": [autotune_keys(k) - n for k, n in zip(kernels, before_keys, strict=True)],
        "digests": {key: tensor_digest(value) for key, value in values.items()},
        "comparison": comparison,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--save-tensors", action="store_true")
    parser.add_argument("--channels", type=int, default=1536)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--operation", choices=["conv", "kda", "l2norm"], default="conv")
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument(
        "--lengths", type=int, nargs="+", default=[8192, 9216, 12288, 16384, 10001, 15003, 24576, 32768]
    )
    parser.add_argument("--backends", nargs="+", choices=["triton", "mix"], default=["triton", "mix"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(args.cache_dir.resolve())
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(args.cache_dir.resolve().parent / "inductor")
    os.environ["FLA_CACHE_RESULTS"] = "1"
    # All heavy imports must follow cache selection; backend code reads it at import time.
    import fla
    import torch
    from fla.modules.conv.causal_conv1d import causal_conv1d
    from fla.modules.conv.triton.kernels import causal_conv1d_bwd_kernel, causal_conv1d_fwd_kernel
    from fla.utils import FLA_CACHE_RESULTS, autotune_cache_kwargs

    if args.operation == "kda":
        import torch.distributed as dist
        from megatron.core import parallel_state

        dist.init_process_group(
            "nccl", init_method=f"file://{args.output.resolve() / 'dist-init'}", rank=0, world_size=1
        )
        parallel_state.initialize_model_parallel(tensor_model_parallel_size=1)
    kernels = (causal_conv1d_fwd_kernel, causal_conv1d_bwd_kernel)
    if args.operation == "l2norm":
        from fla.modules.l2norm import l2norm_bwd_kernel, l2norm_fwd_kernel

        kernels = (l2norm_fwd_kernel, l2norm_bwd_kernel)
    info = {
        "pid": os.getpid(),
        "operation": args.operation,
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "hostname": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(),
        "device_capability": torch.cuda.get_device_capability(),
        "fla_source": str(Path(fla.__file__).resolve()),
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "triton", "fla-core")},
        "cache_dir": str(args.cache_dir.resolve()),
        "cache_results": FLA_CACHE_RESULTS,
        "autotune_cache_kwargs": autotune_cache_kwargs,
        "cases": [],
    }
    if args.operation == "kda":
        import megatron.core
        from miles_plugins.models import linear_attn

        info["native_default_conv_backend"] = linear_attn.short_conv_backend()
        info["native_model_source"] = str(Path(linear_attn.__file__).resolve())
        info["megatron_source"] = str(Path(megatron.core.__file__).resolve())
    atomic_json(args.output / "STARTED.json", info)
    print(json.dumps({"state": "STARTED", **info}), flush=True)
    for backend in args.backends:
        for repeat in range(args.repeats):
            for length in args.lengths:
                case = run_case(args, backend, length, repeat, kernels, causal_conv1d)
                info["cases"].append(case)
                atomic_json(args.output / "progress.json", info)
                print(json.dumps(case), flush=True)
    if args.operation == "kda":
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
    info["state"] = "PASSED"
    atomic_json(args.output / "result.json", info)
    print(json.dumps({"state": "PASSED", "cases": len(info["cases"])}), flush=True)


if __name__ == "__main__":
    main()
