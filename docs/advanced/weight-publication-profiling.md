---
title: Weight Publication Profiling
description: Measure colocated weight publication without changing training semantics.
---

The clocks below
measure host wall time without adding a device synchronization, collective, hash,
or tensor copy. Existing synchronization and ownership rules remain in place.

## Colocated weight publication

Miles emits these metrics through its existing training metrics path. Times are
seconds accumulated between metric drains; counts and bytes cover that interval.
They are local to the logged training rank, not a reduction over all ranks.

| Metric | Boundary |
| --- | --- |
| `perf/weight_publication/prepare_time` | Advancing the HF bucket iterator, including its gathers and conversions. |
| `perf/weight_publication/ipc_pack_time` | Constructing flattened CUDA-IPC buckets and their metadata. |
| `perf/weight_publication/ipc_serialize_time` | Serializing CUDA-IPC handles. |
| `perf/weight_publication/ipc_gather_time` | The existing producer `gather_object`. |
| `perf/weight_publication/receiver_ack_time` | Waiting for receiver RPC acknowledgments and checking results. |
| `perf/weight_publication/producer_barrier_time` | The existing producer barrier protecting sender-owned storage. |
| `weight_publication/local_tensor_bytes` | Logical bytes handed to the sender; excludes replicas, metadata and transport overhead. |
| `weight_publication/local_buckets` | Buckets handed to that sender. |

Preparation applies to base-weight bucket iteration. IPC stages apply to the
colocated CUDA-IPC protocol, not every transfer mode. A gather-source rank waits
for the receiver RPC; other producers may spend that time at the barrier instead.
Do not sum timings across ranks or interpret logical bytes divided by ACK time as
network bandwidth. Parent timers overlap these substages.

With SGLang metrics enabled (`--sglang-enable-metrics` in Miles), the patched
receiver exposes `sglang:weight_load_stage_seconds` as a histogram, labeled by
`stage` and the scheduler's existing labels:

- `tensor_deserialize`: importing the producer payload.
- `tensor_unwrap`: resolving non-flattened tensors, when applicable.
- `tensor_reconstruct`: reconstructing flattened-bucket tensor views.
- `tensor_model_load`: calling the model loader, including host quantization work
  and device work it waits for internally.
- `tensor_device_wait`: the existing final device fence.
- `session_post_load`: the session-finalization call, including post-load work
  when required.

Use differences of `_sum` and `_count` over one publication interval. The existing
`sglang:weight_load_duration_seconds` gauge remains the most recent whole call;
it is not cumulative across buckets. Receiver host timings do not independently
isolate GPU quantization kernels, and scraping rank labels does not reconstruct
the distributed critical path. Keep complete-version checks and acknowledgments
when profiling.

### K3 buffer-size qualification

The existing `--update-weight-buffer-size` flag takes bytes. A **candidate**
3 GiB setting is `--update-weight-buffer-size 3221225472`; it changes bucket
packing, not weight precision, tensor completeness, acknowledgments or producer
storage lifetime. The framework default and training recipes remain unchanged.

A four-node K3 CUDA-IPC diagnostic published the complete original MXFP4 payload
(497,220 HF tensors, 1.56086 TB per frame) in 768/3072/3072/768 MiB order:

| Warm rank-0 measurement | 768 MiB | 3072 MiB, mean of two frames |
| --- | ---: | ---: |
| Buckets | 1,952 | 487 |
| IPC pack/serialize/gather/ACK/barrier time, summed on that rank | 169.291 s | 90.517 s |
| File-backed frame wall time | 530.954 s | 470.167 s |
| Rank-0 peak allocated donor GPU memory | 4.375 GiB | 6.001 GiB |
| Maximum allocated donor GPU memory across all 32 ranks | 4.375 GiB | 8.998 GiB |

The current candidate was retested on a fresh four-node B300 allocation. The
first cold file-backed frame is excluded. These warm measurements show about
46.5% less IPC-stage time and 11.4% less file-backed wall time. Receiver ACK wait
fell from 118.260 to 59.369 seconds; producer gather from 45.706 to 25.016 seconds.
Preparation remained the largest file-backed cost (359.339 versus 378.091 seconds);
it includes source I/O/H2D and is not the native trainer export path.
All 32 receiver ranks retained
identical parameter bytes after each of the four publications, and a changed
dense-weight sentinel was installed and restored. Audits were outside transport
timing. These numbers cover streamed HF input, not native trainer TP/EP/PP
export, gather and quantization; they do not establish ordinary training speed.

A separate two-frame test on the original serving settings installed a GPU-only
dense norm change, verified that only that parameter changed on all 32 ranks,
and observed its repeatable effect on a one-token prediction. Restoring the
original payload restored all parameter bytes and six exact original one-token
predictions. This is a one-step functional check, not decode qualification.
Repeated 64-token generations and longer fixed-prefix scores also varied before
publication, including under native deterministic, eager and uncached controls.
That existing serving-repeatability limitation remains unresolved.

The local candidate also releases the sender loop's and timing wrapper's
completed bucket references before preparing a successor. A CPU lifetime
regression reproduced retention in the old wrapper. Protocol-owned in-flight
storage and the CUDA-IPC ACK/barrier remain unchanged. The table includes this
lifetime fix, with no isolated before/after comparison for the fix itself. The
rank-0 peaks are unchanged from the earlier diagnostic; do not claim a measured
memory or timing improvement from reference release alone.

