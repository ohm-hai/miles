"""Fast deterministic CUDA extensions for RMSNorm, AttnRes, MoE Router, Gated RMSNorm, and Add3."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_CSRC = Path(__file__).parent / "csrc" / "bi_fast_ops.cu"


@lru_cache(maxsize=1)
def ext():
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}a" if major >= 9 else f"{major}{minor}"
    build_dir = Path(f"/tmp/k3_bi_ext_build/bi_fast_ops_sm{arch}")
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=f"k3bi_fast_ops_sm{arch}",
        sources=[str(_CSRC)],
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
