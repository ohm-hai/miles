import sys
import types

import pytest
import torch
import torch.distributed as dist
from tests.fast.backends.training_utils.loss.loss_test_utils import make_args, make_parallel_state

from miles.backends.training_utils.loss.hub import math_utils
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy

MODEL_DTYPES = [torch.bfloat16, torch.float16]


@pytest.mark.parametrize("model_dtype", MODEL_DTYPES)
def test_chunked_log_probs_upcast_only_each_chunk(monkeypatch, model_dtype):
    kernel_inputs = []

    def fake_compute_log_probs(
        logits, tokens, _tp_group, *, sampling_mask=None, debug_unified_grad_fused_logprob=False
    ):
        assert sampling_mask is None
        assert debug_unified_grad_fused_logprob is False
        kernel_inputs.append((logits.shape, logits.dtype))
        return torch.zeros((tokens.size(0), 1), dtype=logits.dtype)

    monkeypatch.setattr(math_utils, "compute_log_probs", fake_compute_log_probs)
    logits = torch.zeros((5, 8), dtype=model_dtype)
    tokens = torch.zeros(5, dtype=torch.long)

    math_utils.calculate_log_probs_and_entropy(logits, tokens, None, chunk_size=2)

    assert kernel_inputs == [
        (torch.Size([2, 8]), torch.float32),
        (torch.Size([2, 8]), torch.float32),
        (torch.Size([1, 8]), torch.float32),
    ]


def _reference_bi_chunked_token_logprobs(logits, target_ids, *, chunk_size, tp_group=None):
    assert tp_group is None
    rows = [
        torch.log_softmax(chunk.float(), dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        for chunk, tokens in zip(logits.split(chunk_size), target_ids.split(chunk_size), strict=True)
    ]
    return torch.cat(rows) if rows else logits.new_zeros((0,), dtype=torch.float32)


@pytest.fixture
def k3_bi_kernels_stub(monkeypatch):
    calls = []

    def bi_chunked_token_logprobs(logits, target_ids, *, chunk_size, tp_group=None):
        calls.append((logits.shape, chunk_size, tp_group))
        return _reference_bi_chunked_token_logprobs(logits, target_ids, chunk_size=chunk_size, tp_group=tp_group)

    module = types.ModuleType("k3_bi_kernels.megatron_patch")
    module.bi_chunked_token_logprobs = bi_chunked_token_logprobs
    monkeypatch.setitem(sys.modules, "k3_bi_kernels", types.ModuleType("k3_bi_kernels"))
    monkeypatch.setitem(sys.modules, "k3_bi_kernels.megatron_patch", module)
    return calls


@pytest.fixture
def single_rank_group(tmp_path):
    if dist.is_initialized():
        yield dist.group.WORLD
        return
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'process-group'}", rank=0, world_size=1)
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("chunk_size", [-1, 2])
@pytest.mark.parametrize("num_rows", [0, 1, 5])
def test_k3_bi_log_probs_keep_the_compute_log_probs_shape(
    k3_bi_kernels_stub, single_rank_group, chunk_size, num_rows
):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn((num_rows, 16), generator=g)
    tokens = torch.randint(0, 16, (num_rows,), generator=g)

    log_prob, entropy = math_utils.calculate_log_probs_and_entropy(
        logits, tokens, single_rank_group, with_entropy=True, chunk_size=chunk_size, k3_bi_invariant=True
    )
    _, reference_entropy = math_utils.calculate_log_probs_and_entropy(
        logits, tokens, single_rank_group, with_entropy=True, chunk_size=chunk_size
    )

    assert log_prob.shape == (num_rows, 1)
    torch.testing.assert_close(
        log_prob.squeeze(-1), _reference_bi_chunked_token_logprobs(logits, tokens, chunk_size=max(num_rows, 1))
    )
    torch.testing.assert_close(entropy, reference_entropy)
    assert [call[1] for call in k3_bi_kernels_stub] == [chunk_size if chunk_size > 0 else max(num_rows, 1)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sampling_mask": torch.ones((3, 16), dtype=torch.bool)}, "sampling-support replay"),
        ({"temperature": 0.7}, "--rollout-temperature 1.0"),
    ],
    ids=["sampling_mask", "temperature"],
)
def test_k3_bi_log_probs_reject_scaled_or_masked_scoring(k3_bi_kernels_stub, kwargs, message):
    with pytest.raises(AssertionError, match=message):
        math_utils.calculate_log_probs_and_entropy(
            torch.zeros((3, 16)), torch.zeros(3, dtype=torch.long), None, k3_bi_invariant=True, **kwargs
        )


@pytest.mark.parametrize("model_dtype", MODEL_DTYPES)
def test_temperature_is_applied_in_fp32(monkeypatch, model_dtype):
    def naive_compute_log_probs(
        logits, tokens, _tp_group, *, sampling_mask=None, debug_unified_grad_fused_logprob=False
    ):
        assert sampling_mask is None
        assert debug_unified_grad_fused_logprob is False
        return torch.log_softmax(logits, dim=-1).gather(-1, tokens.unsqueeze(-1))

    monkeypatch.setattr(math_utils, "compute_log_probs", naive_compute_log_probs)
    make_parallel_state()
    args = make_args(true_on_policy_mode=False, rollout_temperature=0.7, log_probs_chunk_size=4)

    g = torch.Generator().manual_seed(0)
    logits = (torch.randn((1, 12, 32), generator=g) * 10).to(model_dtype)
    tokens = [torch.randint(0, 32, (12,), generator=g)]

    kwargs = dict(args=args, unconcat_tokens=tokens, total_lengths=[12], response_lengths=[6])
    out_model = get_log_probs_and_entropy(logits, **kwargs)
    out_fp32 = get_log_probs_and_entropy(logits.float(), **kwargs)

    # Model-precision and fp32 inputs carry identical information, so any
    # difference comes from arithmetic done before the fp32 upcast.
    torch.testing.assert_close(out_model["log_probs"][0], out_fp32["log_probs"][0], rtol=0, atol=1e-6)


def test_graph_placeholder_sums_in_fp32():
    # An fp16 sum overflows to inf and 0 * inf is nan; the fp32 sum stays finite.
    logits = torch.full((70_000,), 2.0, dtype=torch.float16)

    assert torch.isinf(logits.sum())
    placeholder = 0 * logits.sum(dtype=torch.float32)
    assert placeholder == 0
