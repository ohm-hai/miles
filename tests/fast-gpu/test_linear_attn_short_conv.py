"""The head-sharded short conv splits inputs past fla's int32 indexing limit into channel chunks. The
conv is per channel, so the chunked forward matches the single call bit for bit. fla picks its backward
tiling from the channel count, so on Blackwell the gradients differ from the single call by fp32
accumulation order (~1e-6 relative); a wrong channel mapping is off by ~1. The conv, on whichever
backend the layer selects, also matches a float64 torch reference to bf16 rounding (< 5e-3)."""

import sys

import pytest
import torch
import torch.nn.functional as F
from tests.ci.ci_register import register_cuda_ci, register_rocm_ci

register_cuda_ci(
    est_time=180, suite="stage-b-2-gpu-h200", labels=["precision"], hardware=["hopper", "blackwell"], num_gpus=1
)

register_rocm_ci(est_time=90, suite="stage-c-2-gpu-mi350", labels=["precision"])

pytest.importorskip("fla")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from miles_plugins.models import linear_attn  # noqa: E402


def _conv(channels):
    return linear_attn.ShardedShortConv(channels, 4, tp_group=None, device="cuda", dtype=torch.bfloat16)


def _kernel_cache_sizes(kernels):
    sizes = []
    for kernel in kernels:
        while not hasattr(kernel, "cache"):
            kernel = kernel.fn
        jit = kernel.fn
        while not hasattr(jit, "device_caches"):
            jit = jit.fn
        sizes.append((len(kernel.cache), sum(len(v[0]) for v in jit.device_caches.values())))
    return tuple(sizes)


def _reference(x, weight, cu_seqlens):
    x = x.double().transpose(1, 2)
    weight = weight.double()
    segments = [
        F.silu(F.conv1d(F.pad(x[..., start:end], (weight.shape[-1] - 1, 0)), weight, groups=weight.shape[0]))
        for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True)
    ]
    return torch.cat(segments, dim=-1).transpose(1, 2)


@pytest.mark.parametrize("backend", sorted({"triton", linear_attn.short_conv_backend()}))
def test_conv_matches_float64_reference(backend):
    torch.manual_seed(0)
    tokens, channels = 2048, 768
    conv = _conv(channels)
    conv.backend = backend
    x = torch.randn(1, tokens, channels, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn_like(x)
    cu_seqlens = torch.tensor([0, 700, tokens], device="cuda", dtype=torch.int32)
    xi = x.clone().requires_grad_()
    conv(xi, cu_seqlens=cu_seqlens).backward(grad)
    xr = x.double().requires_grad_()
    wr = conv.weight.detach().double().requires_grad_()
    out_ref = _reference(xr, wr, cu_seqlens)
    out_ref.backward(grad.double())
    out = conv(x, cu_seqlens=cu_seqlens)
    for actual, expected in ((out, out_ref), (xi.grad, xr.grad), (conv.weight.grad, wr.grad)):
        assert ((actual.double() - expected).norm() / expected.norm()).item() < 5e-3


@pytest.mark.parametrize("channels", [768, 1000])
def test_chunked_conv_matches_single_call(monkeypatch, channels):
    torch.manual_seed(0)
    tokens = 2048
    conv = _conv(channels)
    x = torch.randn(1, tokens, channels, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn_like(x)
    cu_seqlens = torch.tensor([0, 700, tokens], device="cuda", dtype=torch.int32)

    def run():
        conv.weight.grad = None
        xi = x.clone().requires_grad_()
        out = conv(xi, cu_seqlens=cu_seqlens)
        out.backward(grad)
        return out.detach(), xi.grad, conv.weight.grad.clone()

    whole = run()
    monkeypatch.setattr(linear_attn, "INT32_ELEMENTS", tokens * 300)
    monkeypatch.setattr(linear_attn, "_CHUNK_ELEMENTS", tokens * 300)
    chunked = run()
    assert torch.equal(whole[0], chunked[0])
    for a, b in zip(whole[1:], chunked[1:], strict=True):
        assert ((a.float() - b.float()).norm() / b.float().norm()).item() < 1e-4


@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA image backport qualification")
def test_new_packed_lengths_reuse_convolution_specializations():
    """A new 1024-token bucket must not retune/recompile unchanged D/W kernels."""
    from fla.modules.conv.triton.kernels import causal_conv1d_bwd_kernel, causal_conv1d_fwd_kernel

    kernels = (causal_conv1d_fwd_kernel, causal_conv1d_bwd_kernel)
    conv = _conv(768)
    conv.backend = "triton"

    sizes = []
    for length in (2048, 3072):
        conv.weight.grad = None
        x = torch.randn(1, length, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cu = torch.tensor([0, length // 2, length], device="cuda", dtype=torch.int32)
        output = conv(x, cu_seqlens=cu)
        output.backward(torch.ones_like(output))
        torch.cuda.synchronize()
        assert torch.isfinite(output).all() and torch.isfinite(x.grad).all()
        sizes.append(_kernel_cache_sizes(kernels))
    assert all(tuned > 0 and compiled > 0 for tuned, compiled in sizes[0])
    assert sizes[0] == sizes[1]


@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA image backport qualification")
def test_kda_l2norm_reuses_a_power_of_two_row_bucket():
    from fla.modules.l2norm import l2norm, l2norm_bwd_kernel, l2norm_fwd_kernel

    sizes = []
    for rows in (3 * 65536, 4 * 65536):
        x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        output = l2norm(x)
        output.backward(torch.ones_like(output))
        torch.cuda.synchronize()
        assert torch.isfinite(output).all() and torch.isfinite(x.grad).all()
        sizes.append(_kernel_cache_sizes((l2norm_fwd_kernel, l2norm_bwd_kernel)))
    assert all(tuned > 0 and compiled > 0 for tuned, compiled in sizes[0])
    assert sizes[0] == sizes[1]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
