#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace k3bi {

constexpr int MAX_RANKS = 8;

struct PeerPtrs {
  void* ptr[MAX_RANKS];
};

__device__ __forceinline__ void st_release_sys_u32(uint32_t* addr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(uint32_t* addr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
  return val;
}

__global__ void symm_barrier_kernel(
    PeerPtrs sig_ptrs,
    uint32_t* dev_epoch,
    int self_rank,
    int world_size) {
  int tid = threadIdx.x;
  uint32_t target = (*dev_epoch) + 1u;
  if (tid < world_size) {
    uint32_t* remote_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[tid]) + self_rank;
    st_release_sys_u32(remote_flag, target);
    uint32_t* local_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[self_rank]) + tid;
    while (static_cast<int32_t>(ld_acquire_sys_u32(local_flag) - target) < 0) {
    }
  }
  __syncthreads();
  if (tid == 0) {
    *dev_epoch = target;
  }
}

// Copy [numel] FP32 from src into double-buffered symmetric slot: dst_base + ((*dev_epoch) & 1) * slot_stride.
__global__ void copy_to_symm_slot_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst_base,
    const uint32_t* __restrict__ dev_epoch,
    int64_t slot_stride,
    int64_t numel) {
  uint32_t slot = (*dev_epoch) & 1u;
  float* dst = dst_base + static_cast<int64_t>(slot) * slot_stride;
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 < numel) {
    reinterpret_cast<float4*>(dst + idx)[0] = reinterpret_cast<const float4*>(src + idx)[0];
  } else {
    for (int64_t i = idx; i < numel && i < idx + 4; ++i) {
      dst[i] = src[i];
    }
  }
}

// Ordered left-to-right FP32 sum of S_total = world_size * S_local chunks across TP ranks.
// Reads double-buffered slot = ((*dev_epoch) - 1) & 1 when world_size > 1 (1-barrier protocol!).
template <typename OutT>
__global__ void tp_ordered_reduce_kernel(
    PeerPtrs buf_ptrs,
    const uint32_t* __restrict__ dev_epoch,
    int64_t slot_stride,
    OutT* __restrict__ out,
    int64_t MN,
    int world_size,
    int S_local,
    int64_t chunk_stride) {
  int64_t slot_off = (world_size > 1)
                         ? (static_cast<int64_t>(((*dev_epoch) - 1u) & 1u) * slot_stride)
                         : 0;
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 < MN) {
    float4 acc;
    if (world_size * S_local == 8) {
      // Issue all 8 NVLink float4 loads in parallel before fixed left-to-right accumulation!
      float4 vals[8];
      int c = 0;
      for (int r = 0; r < world_size; ++r) {
        const float* base = reinterpret_cast<const float*>(buf_ptrs.ptr[r]) + slot_off;
        for (int s = 0; s < S_local; ++s) {
          vals[c++] = reinterpret_cast<const float4*>(
              base + static_cast<int64_t>(s) * chunk_stride + idx)[0];
        }
      }
      acc = vals[0];
      #pragma unroll
      for (int i = 1; i < 8; ++i) {
        acc.x += vals[i].x;
        acc.y += vals[i].y;
        acc.z += vals[i].z;
        acc.w += vals[i].w;
      }
    } else {
      acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      bool first = true;
      for (int r = 0; r < world_size; ++r) {
        const float* base = reinterpret_cast<const float*>(buf_ptrs.ptr[r]) + slot_off;
        for (int s = 0; s < S_local; ++s) {
          float4 v = reinterpret_cast<const float4*>(
              base + static_cast<int64_t>(s) * chunk_stride + idx)[0];
          if (first) {
            acc = v;
            first = false;
          } else {
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
          }
        }
      }
    }
    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + idx)[0] = acc;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
      reinterpret_cast<uint2*>(out + idx)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  } else {
    for (int64_t i = idx; i < MN && i < idx + 4; ++i) {
      float acc = 0.0f;
      bool first = true;
      for (int r = 0; r < world_size; ++r) {
        const float* base = reinterpret_cast<const float*>(buf_ptrs.ptr[r]) + slot_off;
        for (int s = 0; s < S_local; ++s) {
          float v = base[static_cast<int64_t>(s) * chunk_stride + i];
          if (first) {
            acc = v;
            first = false;
          } else {
            acc += v;
          }
        }
      }
      if constexpr (std::is_same_v<OutT, float>) {
        out[i] = acc;
      } else {
        out[i] = __float2bfloat16_rn(acc);
      }
    }
  }
}

// Fused warp bitonic sort of [M, top_k] (top_k <= 32) by ascending global expert_id (stable),
// scales weights by routed_scaling_factor, and computes leaf_owners = sorted_id / num_local_experts.
template <typename IdT>
__global__ void moe_sort_topk_kernel(
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ sorted_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ leaf_owners,
    int64_t M,
    int top_k,
    int num_local_experts,
    int world_size,
    float routed_scaling_factor) {
  int warp_in_block = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int64_t t = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp_in_block;
  if (t >= M) return;

  uint64_t key = UINT64_MAX;
  float w = 0.0f;
  if (lane < top_k) {
    int32_t id = static_cast<int32_t>(topk_ids[t * top_k + lane]);
    key = (static_cast<uint64_t>(static_cast<uint32_t>(id)) << 5) | static_cast<uint64_t>(lane);
    w = topk_weights[t * top_k + lane] * routed_scaling_factor;
  }

  constexpr unsigned FULL_MASK = 0xffffffffu;
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    bool want_asc = (lane & k) == 0;
    #pragma unroll
    for (int j = k >> 1; j >= 1; j >>= 1) {
      uint64_t pkey = __shfl_xor_sync(FULL_MASK, key, j);
      float pw = __shfl_xor_sync(FULL_MASK, w, j);
      bool is_upper = (lane & j) != 0;
      bool swap = want_asc
                      ? (is_upper ? (pkey > key) : (pkey < key))
                      : (is_upper ? (pkey < key) : (pkey > key));
      if (swap) {
        key = pkey;
        w = pw;
      }
    }
  }

  if (lane < top_k) {
    int32_t sid = static_cast<int32_t>(key >> 5);
    int64_t out_idx = t * top_k + lane;
    sorted_ids[out_idx] = sid;
    sorted_weights[out_idx] = w;
    leaf_owners[out_idx] = (world_size == 1) ? 0 : (sid / num_local_experts);
  }
}

// Gather ONLY locally-owned slots (pidx >= 0) directly from gemm2_out [route_slots, H] bf16,
// scale by sorted_weights [M, top_k] fp32, and write directly into double-buffered symmetric
// pool slot = (*dev_epoch) & 1 at [M, top_k, H] fp32!
// Skips all non-local slots (87.5% fewer writes at EP=8) and eliminates the full copy_!
__global__ void moe_gather_scale_to_slot_kernel(
    const __nv_bfloat16* __restrict__ gemm2_out,
    const int32_t* __restrict__ expanded_to_permuted,  // [M, top_k]
    const float* __restrict__ sorted_weights,          // [M, top_k]
    float* __restrict__ symm_buf_base,
    const uint32_t* __restrict__ dev_epoch,
    int64_t slot_stride,
    int64_t M,
    int top_k,
    int64_t H) {
  int64_t tk = static_cast<int64_t>(blockIdx.y);
  if (tk >= M * top_k) return;

  int32_t pidx = expanded_to_permuted[tk];
  if (pidx < 0) return;  // Non-local expert: owned by another rank, skip completely!

  uint32_t slot = (*dev_epoch) & 1u;
  float* dst_row = symm_buf_base + static_cast<int64_t>(slot) * slot_stride + tk * H;
  const __nv_bfloat16* src_row = gemm2_out + static_cast<int64_t>(pidx) * H;
  float w = sorted_weights[tk];

  int64_t h = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (h + 3 < H) {
    uint2 raw = reinterpret_cast<const uint2*>(src_row + h)[0];
    __nv_bfloat162 b0 = *reinterpret_cast<__nv_bfloat162*>(&raw.x);
    __nv_bfloat162 b1 = *reinterpret_cast<__nv_bfloat162*>(&raw.y);
    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    float4 out4 = make_float4(f0.x * w, f0.y * w, f1.x * w, f1.y * w);
    reinterpret_cast<float4*>(dst_row + h)[0] = out4;
  } else {
    for (int64_t i = h; i < H && i < h + 4; ++i) {
      dst_row[i] = __bfloat162float(src_row[i]) * w;
    }
  }
}

// Single-GPU (EP=1) fused gather + scale + canonical 16-leaf binary FP32 reduction tree!
// Zero intermediate [M, top_k, H] FP32 buffer!
template <typename OutT>
__global__ void moe_gather_tree16_ep1_kernel(
    const __nv_bfloat16* __restrict__ gemm2_out,
    const int32_t* __restrict__ expanded_to_permuted,  // [M, top_k]
    const float* __restrict__ sorted_weights,          // [M, top_k]
    OutT* __restrict__ out,                            // [M, H]
    int64_t M,
    int64_t H,
    int K_slots) {
  int64_t elem = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  int64_t total = M * H;
  if (elem >= total) return;

  int64_t t = elem / H;
  int64_t h = elem - t * H;
  const int32_t* pidxs = expanded_to_permuted + t * K_slots;
  const float* ws = sorted_weights + t * K_slots;

  if (h + 3 < H) {
    float4 leaf[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (s < K_slots) {
        int32_t pidx = pidxs[s];
        if (pidx >= 0) {
          float w = ws[s];
          uint2 raw = reinterpret_cast<const uint2*>(
              gemm2_out + static_cast<int64_t>(pidx) * H + h)[0];
          __nv_bfloat162 b0 = *reinterpret_cast<__nv_bfloat162*>(&raw.x);
          __nv_bfloat162 b1 = *reinterpret_cast<__nv_bfloat162*>(&raw.y);
          float2 f0 = __bfloat1622float2(b0);
          float2 f1 = __bfloat1622float2(b1);
          leaf[s] = make_float4(f0.x * w, f0.y * w, f1.x * w, f1.y * w);
        } else {
          leaf[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      } else {
        leaf[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    auto add4 = [](float4 a, float4 b) -> float4 {
      return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    };
    float4 l1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) l1[i] = add4(leaf[2 * i], leaf[2 * i + 1]);
    float4 l2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) l2[i] = add4(l1[2 * i], l1[2 * i + 1]);
    float4 res = add4(add4(l2[0], l2[1]), add4(l2[2], l2[3]));
    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + elem)[0] = res;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(res.x, res.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(res.z, res.w);
      reinterpret_cast<uint2*>(out + elem)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  } else {
    for (int64_t i = 0; i < 4 && (h + i) < H; ++i) {
      float leaf[16];
      #pragma unroll
      for (int s = 0; s < 16; ++s) {
        if (s < K_slots && pidxs[s] >= 0) {
          leaf[s] = __bfloat162float(
              gemm2_out[static_cast<int64_t>(pidxs[s]) * H + (h + i)]) * ws[s];
        } else {
          leaf[s] = 0.0f;
        }
      }
      float l1[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) l1[k] = leaf[2 * k] + leaf[2 * k + 1];
      float l2[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) l2[k] = l1[2 * k] + l1[2 * k + 1];
      float res = (l2[0] + l2[1]) + (l2[2] + l2[3]);
      if constexpr (std::is_same_v<OutT, float>) {
        out[elem + i] = res;
      } else {
        out[elem + i] = __float2bfloat16_rn(res);
      }
    }
  }
}

// Canonical 16-leaf binary FP32 reduction tree across EP ranks (ep in {1, 2, 4, 8}).
// Reads double-buffered slot = ((*dev_epoch) - 1) & 1 when world_size > 1 (1-barrier protocol!).
template <typename OutT>
__global__ void moe_tree16_reduce_kernel(
    PeerPtrs buf_ptrs,
    const uint32_t* __restrict__ dev_epoch,
    int64_t slot_stride,
    const int32_t* __restrict__ leaf_owners,  // [M, K_slots]
    OutT* __restrict__ out,                   // [M, H]
    int64_t M,
    int64_t H,
    int K_slots,
    int world_size) {
  int64_t t = static_cast<int64_t>(blockIdx.y);
  if (t >= M) return;

  __shared__ int s_owners[16];
  if (threadIdx.x < 16) {
    s_owners[threadIdx.x] = (threadIdx.x < K_slots)
                                ? leaf_owners[t * K_slots + threadIdx.x]
                                : -1;
  }
  __syncthreads();

  int64_t h = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (h >= H) return;

  int64_t slot_off = (world_size > 1)
                         ? (static_cast<int64_t>(((*dev_epoch) - 1u) & 1u) * slot_stride)
                         : 0;
  int64_t elem = t * H + h;

  if (h + 3 < H) {
    float4 leaf[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
      int owner = s_owners[s];
      if (owner >= 0 && owner < world_size) {
        const float* base = reinterpret_cast<const float*>(buf_ptrs.ptr[owner]) + slot_off;
        leaf[s] = reinterpret_cast<const float4*>(
            base + (t * K_slots + s) * H + h)[0];
      } else {
        leaf[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    auto add4 = [](float4 a, float4 b) -> float4 {
      return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    };
    float4 l1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) l1[i] = add4(leaf[2 * i], leaf[2 * i + 1]);
    float4 l2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) l2[i] = add4(l1[2 * i], l1[2 * i + 1]);
    float4 l3_0 = add4(l2[0], l2[1]);
    float4 l3_1 = add4(l2[2], l2[3]);
    float4 res = add4(l3_0, l3_1);

    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + elem)[0] = res;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(res.x, res.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(res.z, res.w);
      reinterpret_cast<uint2*>(out + elem)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  } else {
    for (int64_t i = 0; i < 4 && (h + i) < H; ++i) {
      float leaf[16];
      #pragma unroll
      for (int s = 0; s < 16; ++s) {
        int owner = s_owners[s];
        if (owner >= 0 && owner < world_size) {
          const float* base = reinterpret_cast<const float*>(buf_ptrs.ptr[owner]) + slot_off;
          leaf[s] = base[(t * K_slots + s) * H + (h + i)];
        } else {
          leaf[s] = 0.0f;
        }
      }
      float l1[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) l1[k] = leaf[2 * k] + leaf[2 * k + 1];
      float l2[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) l2[k] = l1[2 * k] + l1[2 * k + 1];
      float res = (l2[0] + l2[1]) + (l2[2] + l2[3]);
      if constexpr (std::is_same_v<OutT, float>) {
        out[elem + i] = res;
      } else {
        out[elem + i] = __float2bfloat16_rn(res);
      }
    }
  }
}

// Fast 1-barrier NVLink BF16 ordered all-reduce (used by VocabParallelEmbedding to replace 68us NCCL!)
__global__ void copy_bf16_to_symm_slot_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst_base,
    const uint32_t* __restrict__ dev_epoch,
    int64_t slot_stride_f32,
    int64_t numel) {
  uint32_t slot = (*dev_epoch) & 1u;
  __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(
      dst_base + static_cast<int64_t>(slot) * slot_stride_f32);
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (idx + 7 < numel) {
    reinterpret_cast<uint4*>(dst + idx)[0] = reinterpret_cast<const uint4*>(src + idx)[0];
  } else {
    for (int64_t i = idx; i < numel && i < idx + 8; ++i) {
      dst[i] = src[i];
    }
  }
}

__global__ void tp_bf16_sum_kernel(
    PeerPtrs buf_ptrs,
    const uint32_t* __restrict__ dev_epoch,
    int64_t slot_stride_f32,
    __nv_bfloat16* __restrict__ out,
    int64_t numel,
    int world_size) {
  int64_t slot_off_f32 = static_cast<int64_t>(((*dev_epoch) - 1u) & 1u) * slot_stride_f32;
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (idx + 7 < numel) {
    uint4 raw[MAX_RANKS];
    for (int r = 0; r < world_size; ++r) {
      const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(
          reinterpret_cast<const float*>(buf_ptrs.ptr[r]) + slot_off_f32);
      raw[r] = reinterpret_cast<const uint4*>(base + idx)[0];
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < world_size; ++r) {
      __nv_bfloat162 b0 = *reinterpret_cast<__nv_bfloat162*>(&raw[r].x);
      __nv_bfloat162 b1 = *reinterpret_cast<__nv_bfloat162*>(&raw[r].y);
      __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&raw[r].z);
      __nv_bfloat162 b3 = *reinterpret_cast<__nv_bfloat162*>(&raw[r].w);
      float2 f0 = __bfloat1622float2(b0);
      float2 f1 = __bfloat1622float2(b1);
      float2 f2 = __bfloat1622float2(b2);
      float2 f3 = __bfloat1622float2(b3);
      acc[0] += f0.x; acc[1] += f0.y;
      acc[2] += f1.x; acc[3] += f1.y;
      acc[4] += f2.x; acc[5] += f2.y;
      acc[6] += f3.x; acc[7] += f3.y;
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0], acc[1]);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2], acc[3]);
    __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4], acc[5]);
    __nv_bfloat162 o3 = __floats2bfloat162_rn(acc[6], acc[7]);
    reinterpret_cast<uint4*>(out + idx)[0] = make_uint4(
        *reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
        *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3));
  } else {
    for (int64_t i = idx; i < numel && i < idx + 8; ++i) {
      float acc = 0.0f;
      for (int r = 0; r < world_size; ++r) {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const float*>(buf_ptrs.ptr[r]) + slot_off_f32);
        acc += __bfloat162float(base[i]);
      }
      out[i] = __float2bfloat16_rn(acc);
    }
  }
}

static PeerPtrs parse_ptrs(const std::vector<int64_t>& ptrs) {
  TORCH_CHECK(ptrs.size() >= 1 && ptrs.size() <= MAX_RANKS, "world_size must be in [1, 8]");
  PeerPtrs p{};
  for (size_t i = 0; i < ptrs.size(); ++i) {
    p.ptr[i] = reinterpret_cast<void*>(ptrs[i]);
  }
  return p;
}

void symm_barrier(
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank) {
  int ws = static_cast<int>(sig_ptrs.size());
  if (ws <= 1) return;
  c10::cuda::CUDAGuard guard(dev_epoch.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_epoch.device().index()).stream();
  symm_barrier_kernel<<<1, 32, 0, stream>>>(
      parse_ptrs(sig_ptrs),
      reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>()),
      static_cast<int>(self_rank),
      ws);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_sort_topk(
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    int64_t num_local_experts,
    int64_t world_size,
    double routed_scaling_factor) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_weights.is_cuda(), "must be CUDA tensors");
  TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.dim() == 2, "must be 2D");
  int64_t M = topk_ids.size(0);
  int64_t top_k = topk_ids.size(1);
  TORCH_CHECK(top_k <= 32, "moe_sort_topk supports top_k <= 32");

  c10::cuda::CUDAGuard guard(topk_ids.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(topk_ids.device().index()).stream();

  auto ids_c = topk_ids.contiguous();
  auto w_c = topk_weights.to(torch::kFloat32).contiguous();
  auto sorted_ids = torch::empty({M, top_k}, topk_ids.options().dtype(torch::kInt32));
  auto sorted_weights = torch::empty({M, top_k}, topk_ids.options().dtype(torch::kFloat32));
  auto leaf_owners = torch::empty({M, top_k}, topk_ids.options().dtype(torch::kInt32));
  if (M == 0 || top_k == 0) {
    return {sorted_ids, sorted_weights, leaf_owners};
  }

  constexpr int WARPS_PER_BLOCK = 4;
  int threads = WARPS_PER_BLOCK * 32;
  int blocks = static_cast<int>((M + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
  if (ids_c.dtype() == torch::kInt32) {
    moe_sort_topk_kernel<int32_t><<<blocks, threads, 0, stream>>>(
        ids_c.data_ptr<int32_t>(), w_c.data_ptr<float>(),
        sorted_ids.data_ptr<int32_t>(), sorted_weights.data_ptr<float>(),
        leaf_owners.data_ptr<int32_t>(), M, static_cast<int>(top_k),
        static_cast<int>(num_local_experts), static_cast<int>(world_size),
        static_cast<float>(routed_scaling_factor));
  } else {
    auto ids_i64 = ids_c.to(torch::kInt64).contiguous();
    moe_sort_topk_kernel<int64_t><<<blocks, threads, 0, stream>>>(
        ids_i64.data_ptr<int64_t>(), w_c.data_ptr<float>(),
        sorted_ids.data_ptr<int32_t>(), sorted_weights.data_ptr<float>(),
        leaf_owners.data_ptr<int32_t>(), M, static_cast<int>(top_k),
        static_cast<int>(num_local_experts), static_cast<int>(world_size),
        static_cast<float>(routed_scaling_factor));
  }
  return {sorted_ids, sorted_weights, leaf_owners};
}

// Single-launch fused TP ordered all-reduce:
//   Phase 1: copy local_partials slice -> self_buf[slot]
//   Phase 2: per-block NVLink release-acquire barrier (block b syncs ONLY with peer block b!)
//   Phase 3: compile-time-unrolled parallel NVLink float4 loads + exact left-to-right FP32 sum -> out
//   Phase 4: last block advances dev_epoch[0] = target (dev_epoch[1] = arrival counter)
// Guaranteed gridDim.x <= 128 (<= 148 B300 SMs -> 100% co-resident, zero deadlock!) and
// uses <= 128 * 8 * 4 = 4096 B of PyTorch's 9216 B signal pad!
template <typename OutT, int WS, int S_LOCAL>
__global__ void tp_ordered_allreduce_fused_s8_kernel(
    const float* __restrict__ local_partials,
    PeerPtrs buf_ptrs,
    PeerPtrs sig_ptrs,
    uint32_t* __restrict__ dev_epoch,
    int self_rank,
    int64_t slot_stride,
    OutT* __restrict__ out,
    int64_t MN,
    int64_t chunk_stride) {
  static_assert(WS * S_LOCAL == 8, "Specialized for S_total == 8");
  uint32_t ep = dev_epoch[0];
  uint32_t slot = ep & 1u;
  uint32_t target = ep + 1u;
  int64_t slot_off = static_cast<int64_t>(slot) * slot_stride;

  int b = static_cast<int>(blockIdx.x);
  int G = static_cast<int>(gridDim.x);
  int tid = static_cast<int>(threadIdx.x);
  int64_t nvec = MN >> 2;  // MN % 4 == 0 guaranteed by launcher
  int64_t stride_v = static_cast<int64_t>(G) * 256;
  int64_t v0 = static_cast<int64_t>(b) * 256 + tid;

  float* self_base = reinterpret_cast<float*>(buf_ptrs.ptr[self_rank]) + slot_off;

  // Phase 1: copy this block's slice of all S_LOCAL chunks to self symmetric slot
  for (int64_t v = v0; v < nvec; v += stride_v) {
    int64_t idx = v << 2;
    #pragma unroll
    for (int s = 0; s < S_LOCAL; ++s) {
      int64_t off = static_cast<int64_t>(s) * chunk_stride + idx;
      reinterpret_cast<float4*>(self_base + off)[0] =
          reinterpret_cast<const float4*>(local_partials + off)[0];
    }
  }
  __syncthreads();

  // Phase 2: per-block NVLink release-acquire barrier (block b <-> peer block b)
  if (tid < WS) {
    int flag_off = b * MAX_RANKS;
    uint32_t* remote_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[tid]) + flag_off + self_rank;
    st_release_sys_u32(remote_flag, target);
    uint32_t* local_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[self_rank]) + flag_off + tid;
    while (static_cast<int32_t>(ld_acquire_sys_u32(local_flag) - target) < 0) {
    }
  }
  __syncthreads();

  // Phase 3: compile-time-unrolled parallel NVLink float4 loads into registers (ZERO local-mem spill!)
  // + exact left-to-right 0..7 FP32 sum -> 0.0 bit-identical!
  for (int64_t v = v0; v < nvec; v += stride_v) {
    int64_t idx = v << 2;
    float4 vals[8];
    #pragma unroll
    for (int r = 0; r < WS; ++r) {
      const float* base = reinterpret_cast<const float*>(buf_ptrs.ptr[r]) + slot_off;
      #pragma unroll
      for (int s = 0; s < S_LOCAL; ++s) {
        vals[r * S_LOCAL + s] =
            reinterpret_cast<const float4*>(base + static_cast<int64_t>(s) * chunk_stride + idx)[0];
      }
    }
    float4 acc = vals[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
      acc.x += vals[i].x;
      acc.y += vals[i].y;
      acc.z += vals[i].z;
      acc.w += vals[i].w;
    }
    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + idx)[0] = acc;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
      reinterpret_cast<uint2*>(out + idx)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  }

  // Phase 4: last exiting block advances dev_epoch[0] = target (safe: all blocks already read ep)
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&dev_epoch[1], 1u) == static_cast<uint32_t>(G - 1)) {
      dev_epoch[1] = 0u;
      dev_epoch[0] = target;
    }
  }
}

// Single-launch fused MoE sparse gather + per-block NVLink barrier + canonical 16-leaf FP32 tree!
// Transfers raw BF16 (uint4 = 8 elems) over NVLink (2x less NVLink traffic!) and multiplies by
// replicated sorted_weights on receiver -> 100% bit-identical 0.0 to FP32 transfer!
// Grid = (blocks_x, M) with blocks_x * M <= 128 (<= 148 B300 SMs -> 100% co-resident!).
template <typename OutT>
__global__ void moe_gather_tree16_fused_kernel(
    const __nv_bfloat16* __restrict__ gemm2_out,
    const int32_t* __restrict__ expanded_to_permuted,  // [M, K_slots]
    const float* __restrict__ sorted_weights,          // [M, K_slots]
    const int32_t* __restrict__ leaf_owners,           // [M, K_slots]
    PeerPtrs buf_ptrs,
    PeerPtrs sig_ptrs,
    uint32_t* __restrict__ dev_epoch,
    int self_rank,
    int ws,
    int64_t slot_stride,
    OutT* __restrict__ out,
    int64_t M,
    int64_t H,
    int K_slots) {
  int64_t t = static_cast<int64_t>(blockIdx.y);
  int bx = static_cast<int>(blockIdx.x);
  int blocks_x = static_cast<int>(gridDim.x);
  int tid = static_cast<int>(threadIdx.x);

  uint32_t ep = dev_epoch[0];
  uint32_t slot = ep & 1u;
  uint32_t target = ep + 1u;
  int64_t slot_off = static_cast<int64_t>(slot) * slot_stride;

  __shared__ int s_owners[16];
  __shared__ int s_pidxs[16];
  __shared__ float s_weights[16];
  if (tid < 16) {
    if (tid < K_slots) {
      int64_t tk = t * K_slots + tid;
      s_owners[tid] = leaf_owners[tk];
      s_pidxs[tid] = expanded_to_permuted[tk];
      s_weights[tid] = sorted_weights[tk];
    } else {
      s_owners[tid] = -1;
      s_pidxs[tid] = -1;
      s_weights[tid] = 0.0f;
    }
  }
  __syncthreads();

  int64_t nvec4 = H >> 2;  // H % 4 == 0 guaranteed by launcher
  int64_t stride_v4 = static_cast<int64_t>(blocks_x) * 256;
  int64_t v4_0 = static_cast<int64_t>(bx) * 256 + tid;
  __nv_bfloat16* self_bf16 =
      reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<float*>(buf_ptrs.ptr[self_rank]) + slot_off);

  // Phase 1: Copy ONLY locally-owned slots as raw BF16 (uint2 = 4 elems) for this block's EXACT slice
  #pragma unroll
  for (int s = 0; s < 16; ++s) {
    int32_t pidx = s_pidxs[s];
    if (pidx >= 0) {
      const __nv_bfloat16* src_row = gemm2_out + static_cast<int64_t>(pidx) * H;
      __nv_bfloat16* dst_row = self_bf16 + (t * K_slots + s) * H;
      for (int64_t v4 = v4_0; v4 < nvec4; v4 += stride_v4) {
        int64_t h = v4 << 2;
        reinterpret_cast<uint2*>(dst_row + h)[0] =
            reinterpret_cast<const uint2*>(src_row + h)[0];
      }
    }
  }
  __syncthreads();

  // Phase 2: Per-block NVLink release-acquire barrier (block b <-> peer block b)
  int b = static_cast<int>(t) * blocks_x + bx;
  if (tid < ws) {
    int flag_off = b * MAX_RANKS;
    uint32_t* remote_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[tid]) + flag_off + self_rank;
    st_release_sys_u32(remote_flag, target);
    uint32_t* local_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[self_rank]) + flag_off + tid;
    while (static_cast<int32_t>(ld_acquire_sys_u32(local_flag) - target) < 0) {
    }
  }
  __syncthreads();

  // Phase 3: Issue ALL 16 BF16 NVLink uint2 loads in parallel (1 RTT, 2x less NVLink traffic,
  // only 32 regs for raw[16] -> ZERO spill!) then unpack + scale + canonical 16-leaf FP32 tree!
  auto add4 = [](float4 a, float4 b) -> float4 {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
  };
  auto decode_leaf4 = [&](int s, uint2 raw) -> float4 {
    int owner = s_owners[s];
    if (owner >= 0 && owner < ws) {
      float w = s_weights[s];
      float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
      return make_float4(f0.x * w, f0.y * w, f1.x * w, f1.y * w);
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  };

  for (int64_t v4 = v4_0; v4 < nvec4; v4 += stride_v4) {
    int64_t h = v4 << 2;
    uint2 raw[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
      int owner = s_owners[s];
      if (owner >= 0 && owner < ws) {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(
            reinterpret_cast<const float*>(buf_ptrs.ptr[owner]) + slot_off);
        raw[s] = reinterpret_cast<const uint2*>(base + (t * K_slots + s) * H + h)[0];
      } else {
        raw[s] = make_uint2(0u, 0u);
      }
    }
    float4 l1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      l1[i] = add4(decode_leaf4(2 * i, raw[2 * i]), decode_leaf4(2 * i + 1, raw[2 * i + 1]));
    }
    float4 l2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) l2[i] = add4(l1[2 * i], l1[2 * i + 1]);
    float4 res = add4(add4(l2[0], l2[1]), add4(l2[2], l2[3]));

    int64_t elem = t * H + h;
    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + elem)[0] = res;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(res.x, res.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(res.z, res.w);
      reinterpret_cast<uint2*>(out + elem)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  }

  // Phase 4: last exiting block advances dev_epoch[0] = target
  __syncthreads();
  if (tid == 0) {
    uint32_t total_blocks = static_cast<uint32_t>(blocks_x) * static_cast<uint32_t>(M);
    if (atomicAdd(&dev_epoch[1], 1u) == total_blocks - 1u) {
      dev_epoch[1] = 0u;
      dev_epoch[0] = target;
    }
  }
}

// Double-buffered 1-barrier TP ordered reduce!
torch::Tensor tp_ordered_reduce_db(
    const torch::Tensor& local_partials,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride,
    int64_t M,
    int64_t N,
    int64_t S_local,
    int64_t chunk_stride,
    bool out_fp32) {
  int ws = static_cast<int>(buf_ptrs.size());
  c10::cuda::CUDAGuard guard(dev_epoch.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_epoch.device().index()).stream();

  auto opts = dev_epoch.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16);
  torch::Tensor out = torch::empty({M, N}, opts);
  int64_t MN = M * N;
  if (MN == 0) return out;

  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);

  int threads = 256;
  // Fast single-launch fused path for aligned S_total == 8 (tp=8/4/2, dev_epoch has >=2 ints)
  if (ws > 1 && (MN & 3) == 0 && (chunk_stride & 3) == 0 && dev_epoch.numel() >= 2 &&
      ((ws == 8 && S_local == 1) || (ws == 4 && S_local == 2) || (ws == 2 && S_local == 4))) {
    auto lp_c = local_partials.contiguous();
    int64_t vec_elems = MN >> 2;
    int blocks = static_cast<int>(std::min<int64_t>(128, (vec_elems + threads - 1) / threads));
    auto launch_s8 = [&](auto tag_ws, auto tag_sl) {
      constexpr int CWS = decltype(tag_ws)::value;
      constexpr int CSL = decltype(tag_sl)::value;
      if (out_fp32) {
        tp_ordered_allreduce_fused_s8_kernel<float, CWS, CSL><<<blocks, threads, 0, stream>>>(
            lp_c.data_ptr<float>(), bptrs, sptrs, epoch_ptr, static_cast<int>(self_rank),
            slot_stride, out.data_ptr<float>(), MN, chunk_stride);
      } else {
        tp_ordered_allreduce_fused_s8_kernel<__nv_bfloat16, CWS, CSL><<<blocks, threads, 0, stream>>>(
            lp_c.data_ptr<float>(), bptrs, sptrs, epoch_ptr, static_cast<int>(self_rank),
            slot_stride, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            MN, chunk_stride);
      }
    };
    if (ws == 8) {
      launch_s8(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
    } else if (ws == 4) {
      launch_s8(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    } else {
      launch_s8(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    }
    return out;
  }

  if (ws > 1) {
    auto lp_c = local_partials.contiguous();
    int64_t need = S_local * MN;
    int copy_blocks = static_cast<int>(((need + 3) / 4 + threads - 1) / threads);
    copy_to_symm_slot_kernel<<<copy_blocks, threads, 0, stream>>>(
        lp_c.data_ptr<float>(),
        reinterpret_cast<float*>(bptrs.ptr[self_rank]),
        epoch_ptr,
        slot_stride,
        need);
    // SINGLE barrier: guarantees all peers wrote current slot AND finished reading previous slot!
    symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);
  }

  int64_t vec_elems = (MN + 3) / 4;
  int blocks = static_cast<int>((vec_elems + threads - 1) / threads);
  if (out_fp32) {
    tp_ordered_reduce_kernel<float><<<blocks, threads, 0, stream>>>(
        bptrs, epoch_ptr, slot_stride, out.data_ptr<float>(),
        MN, ws, static_cast<int>(S_local), chunk_stride);
  } else {
    tp_ordered_reduce_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        bptrs, epoch_ptr, slot_stride,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        MN, ws, static_cast<int>(S_local), chunk_stride);
  }
  return out;
}

// Double-buffered 1-barrier direct-from-GEMM2 MoE gather + canonical 16-leaf EP tree reduce!
torch::Tensor moe_gather_tree16_reduce(
    const torch::Tensor& gemm2_out,
    const torch::Tensor& expanded_to_permuted,
    const torch::Tensor& sorted_weights,
    const torch::Tensor& leaf_owners,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride,
    bool out_fp32) {
  int ws = static_cast<int>(buf_ptrs.size());
  int64_t M = expanded_to_permuted.size(0);
  int64_t K_slots = expanded_to_permuted.size(1);
  int64_t H = gemm2_out.size(1);
  TORCH_CHECK(K_slots <= 16, "K_slots must be <= 16");

  c10::cuda::CUDAGuard guard(gemm2_out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(gemm2_out.device().index()).stream();

  auto opts = gemm2_out.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16);
  torch::Tensor out = torch::empty({M, H}, opts);
  if (M == 0 || H == 0) return out;

  auto e2p_c = expanded_to_permuted.to(torch::kInt32).contiguous();
  auto sw_c = sorted_weights.to(torch::kFloat32).contiguous();
  const auto* g2_ptr = reinterpret_cast<const __nv_bfloat16*>(gemm2_out.data_ptr<at::BFloat16>());

  int threads = 256;
  if (ws == 1) {
    int64_t vec_elems = (M * H + 3) / 4;
    int blocks = static_cast<int>((vec_elems + threads - 1) / threads);
    if (out_fp32) {
      moe_gather_tree16_ep1_kernel<float><<<blocks, threads, 0, stream>>>(
          g2_ptr, e2p_c.data_ptr<int32_t>(), sw_c.data_ptr<float>(),
          out.data_ptr<float>(), M, H, static_cast<int>(K_slots));
    } else {
      moe_gather_tree16_ep1_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          g2_ptr, e2p_c.data_ptr<int32_t>(), sw_c.data_ptr<float>(),
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          M, H, static_cast<int>(K_slots));
    }
    return out;
  }

  auto owners_c = leaf_owners.to(torch::kInt32).contiguous();
  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);

  // Fast single-launch fused path when M <= 128 and H % 4 == 0 (total blocks <= 128 <= 148 B300 SMs!)
  if (M <= 128 && (H & 3) == 0 && dev_epoch.numel() >= 2) {
    int max_bx = static_cast<int>(((H >> 2) + threads - 1) / threads);
    int cap_bx = std::max(1, static_cast<int>(128 / M));
    int blocks_x = std::min(max_bx, cap_bx);
    dim3 fused_grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(M));
    if (out_fp32) {
      moe_gather_tree16_fused_kernel<float><<<fused_grid, threads, 0, stream>>>(
          g2_ptr, e2p_c.data_ptr<int32_t>(), sw_c.data_ptr<float>(),
          owners_c.data_ptr<int32_t>(), bptrs, sptrs, epoch_ptr,
          static_cast<int>(self_rank), ws, slot_stride,
          out.data_ptr<float>(), M, H, static_cast<int>(K_slots));
    } else {
      moe_gather_tree16_fused_kernel<__nv_bfloat16><<<fused_grid, threads, 0, stream>>>(
          g2_ptr, e2p_c.data_ptr<int32_t>(), sw_c.data_ptr<float>(),
          owners_c.data_ptr<int32_t>(), bptrs, sptrs, epoch_ptr,
          static_cast<int>(self_rank), ws, slot_stride,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          M, H, static_cast<int>(K_slots));
    }
    return out;
  }

  // 1. Write ONLY owned slots directly into self_buf[slot]
  int gx = static_cast<int>(((H + 3) / 4 + threads - 1) / threads);
  dim3 gather_grid(gx, static_cast<unsigned int>(M * K_slots));
  moe_gather_scale_to_slot_kernel<<<gather_grid, threads, 0, stream>>>(
      g2_ptr,
      e2p_c.data_ptr<int32_t>(),
      sw_c.data_ptr<float>(),
      reinterpret_cast<float*>(bptrs.ptr[self_rank]),
      epoch_ptr,
      slot_stride,
      M,
      static_cast<int>(K_slots),
      H);

  // 2. SINGLE NVLink release-acquire barrier
  symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);

  // 3. Canonical 16-leaf binary FP32 reduction tree from peers' buf[slot]
  int blocks_x = static_cast<int>(((H + 3) / 4 + threads - 1) / threads);
  dim3 red_grid(blocks_x, static_cast<unsigned int>(M));
  if (out_fp32) {
    moe_tree16_reduce_kernel<float><<<red_grid, threads, 0, stream>>>(
        bptrs, epoch_ptr, slot_stride, owners_c.data_ptr<int32_t>(),
        out.data_ptr<float>(), M, H, static_cast<int>(K_slots), ws);
  } else {
    moe_tree16_reduce_kernel<__nv_bfloat16><<<red_grid, threads, 0, stream>>>(
        bptrs, epoch_ptr, slot_stride, owners_c.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, H, static_cast<int>(K_slots), ws);
  }
  return out;
}

// Backward-compatible pre-built leaves entry point (also 1-barrier double-buffered!).
torch::Tensor moe_tree16_reduce_db(
    const torch::Tensor& local_leaves,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride,
    const torch::Tensor& leaf_owners,
    int64_t H,
    bool out_fp32) {
  int ws = static_cast<int>(buf_ptrs.size());
  int64_t M = leaf_owners.size(0);
  int64_t K_slots = leaf_owners.size(1);
  TORCH_CHECK(K_slots <= 16, "K_slots must be <= 16");
  c10::cuda::CUDAGuard guard(dev_epoch.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_epoch.device().index()).stream();

  auto opts = dev_epoch.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16);
  torch::Tensor out = torch::empty({M, H}, opts);
  if (M == 0 || H == 0) return out;

  auto owners_i32 = leaf_owners.to(torch::kInt32).contiguous();
  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);

  int threads = 256;
  if (ws > 1) {
    auto lc = local_leaves.contiguous();
    int64_t need = M * K_slots * H;
    int copy_blocks = static_cast<int>(((need + 3) / 4 + threads - 1) / threads);
    copy_to_symm_slot_kernel<<<copy_blocks, threads, 0, stream>>>(
        lc.data_ptr<float>(),
        reinterpret_cast<float*>(bptrs.ptr[self_rank]),
        epoch_ptr,
        slot_stride,
        need);
    symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);
  }

  int blocks_x = static_cast<int>(((H + 3) / 4 + threads - 1) / threads);
  dim3 red_grid(blocks_x, static_cast<unsigned int>(M));
  if (out_fp32) {
    moe_tree16_reduce_kernel<float><<<red_grid, threads, 0, stream>>>(
        bptrs, epoch_ptr, slot_stride, owners_i32.data_ptr<int32_t>(),
        out.data_ptr<float>(), M, H, static_cast<int>(K_slots), ws);
  } else {
    moe_tree16_reduce_kernel<__nv_bfloat16><<<red_grid, threads, 0, stream>>>(
        bptrs, epoch_ptr, slot_stride, owners_i32.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, H, static_cast<int>(K_slots), ws);
  }
  return out;
}

torch::Tensor tp_bf16_allreduce_db(
    const torch::Tensor& x,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride_f32) {
  int ws = static_cast<int>(buf_ptrs.size());
  if (ws <= 1 || x.numel() == 0) return x;
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16, "x must be CUDA bf16");
  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

  auto xc = x.contiguous();
  auto out = torch::empty_like(xc);
  int64_t numel = xc.numel();
  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);

  int threads = 256;
  int blocks = static_cast<int>(((numel + 7) / 8 + threads - 1) / threads);
  copy_bf16_to_symm_slot_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
      reinterpret_cast<float*>(bptrs.ptr[self_rank]),
      epoch_ptr, slot_stride_f32, numel);
  symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);
  tp_bf16_sum_kernel<<<blocks, threads, 0, stream>>>(
      bptrs, epoch_ptr, slot_stride_f32,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      numel, ws);
  return out;
}

// =========================================================================
// Multi-node / arbitrary-EP & arbitrary-TP NCCL-backed bit-exact kernels
// =========================================================================

// Scatter ONLY locally-owned slots (pidx >= 0) as raw BF16 into [M, K_slots, H] bf16;
// write exact 0x0000 bits for non-owned slots so int32 SUM all-reduce across EP is 100% bit-exact!
__global__ void moe_scatter_owned_leaves_bf16_kernel(
    const __nv_bfloat16* __restrict__ gemm2_out,
    const int32_t* __restrict__ expanded_to_permuted,  // [M, K_slots]
    __nv_bfloat16* __restrict__ leaves_bf16,           // [M, K_slots, H]
    int64_t M_K,
    int64_t H) {
  int64_t tk = static_cast<int64_t>(blockIdx.y);
  if (tk >= M_K) return;

  int32_t pidx = expanded_to_permuted[tk];
  __nv_bfloat16* dst_row = leaves_bf16 + tk * H;
  int64_t h = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (h >= H) return;

  if (pidx >= 0) {
    const __nv_bfloat16* src_row = gemm2_out + static_cast<int64_t>(pidx) * H;
    if (h + 7 < H) {
      reinterpret_cast<uint4*>(dst_row + h)[0] = reinterpret_cast<const uint4*>(src_row + h)[0];
    } else {
      for (int64_t i = h; i < H && i < h + 8; ++i) {
        dst_row[i] = src_row[i];
      }
    }
  } else {
    if (h + 7 < H) {
      reinterpret_cast<uint4*>(dst_row + h)[0] = make_uint4(0u, 0u, 0u, 0u);
    } else {
      uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_row);
      for (int64_t i = h; i < H && i < h + 8; ++i) {
        dst16[i] = 0u;
      }
    }
  }
}

// Local canonical 16-leaf binary FP32 reduction tree from assembled [M, K_slots, H] BF16 leaves
// + [M, K_slots] FP32 sorted_weights. Proven 0.0 bit-identical to NVLink & EP=1 kernels!
template <typename OutT>
__global__ void moe_tree16_from_leaves_bf16_kernel(
    const __nv_bfloat16* __restrict__ leaves_bf16,  // [M, K_slots, H]
    const float* __restrict__ sorted_weights,       // [M, K_slots]
    OutT* __restrict__ out,                         // [M, H]
    int64_t M,
    int64_t H,
    int K_slots) {
  int64_t t = static_cast<int64_t>(blockIdx.y);
  if (t >= M) return;

  __shared__ float s_weights[16];
  if (threadIdx.x < 16) {
    s_weights[threadIdx.x] = (threadIdx.x < K_slots) ? sorted_weights[t * K_slots + threadIdx.x] : 0.0f;
  }
  __syncthreads();

  int64_t h = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (h >= H) return;

  int64_t elem = t * H + h;
  if (h + 3 < H) {
    auto add4 = [](float4 a, float4 b) -> float4 {
      return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    };
    float4 leaf[16];
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (s < K_slots) {
        float w = s_weights[s];
        uint2 raw = reinterpret_cast<const uint2*>(leaves_bf16 + (t * K_slots + s) * H + h)[0];
        float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
        leaf[s] = make_float4(f0.x * w, f0.y * w, f1.x * w, f1.y * w);
      } else {
        leaf[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    float4 l1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) l1[i] = add4(leaf[2 * i], leaf[2 * i + 1]);
    float4 l2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) l2[i] = add4(l1[2 * i], l1[2 * i + 1]);
    float4 res = add4(add4(l2[0], l2[1]), add4(l2[2], l2[3]));
    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + elem)[0] = res;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(res.x, res.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(res.z, res.w);
      reinterpret_cast<uint2*>(out + elem)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  } else {
    for (int64_t i = 0; i < 4 && (h + i) < H; ++i) {
      float leaf[16];
      #pragma unroll
      for (int s = 0; s < 16; ++s) {
        if (s < K_slots) {
          leaf[s] = __bfloat162float(leaves_bf16[(t * K_slots + s) * H + (h + i)]) * s_weights[s];
        } else {
          leaf[s] = 0.0f;
        }
      }
      float l1[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) l1[k] = leaf[2 * k] + leaf[2 * k + 1];
      float l2[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) l2[k] = l1[2 * k] + l1[2 * k + 1];
      float res = (l2[0] + l2[1]) + (l2[2] + l2[3]);
      if constexpr (std::is_same_v<OutT, float>) {
        out[elem + i] = res;
      } else {
        out[elem + i] = __float2bfloat16_rn(res);
      }
    }
  }
}

// Left-to-right ordered FP32 sum of [S_total, MN] gathered partials (multi-node TP fallback).
template <typename OutT>
__global__ void tp_ordered_reduce_gathered_kernel(
    const float* __restrict__ gathered,  // [S_total, MN]
    OutT* __restrict__ out,              // [MN]
    int S_total,
    int64_t MN) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 < MN) {
    float4 acc = reinterpret_cast<const float4*>(gathered + idx)[0];
    for (int s = 1; s < S_total; ++s) {
      float4 v = reinterpret_cast<const float4*>(gathered + static_cast<int64_t>(s) * MN + idx)[0];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + idx)[0] = acc;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
      reinterpret_cast<uint2*>(out + idx)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  } else {
    for (int64_t i = idx; i < MN && i < idx + 4; ++i) {
      float acc = gathered[i];
      for (int s = 1; s < S_total; ++s) {
        acc += gathered[static_cast<int64_t>(s) * MN + i];
      }
      if constexpr (std::is_same_v<OutT, float>) {
        out[i] = acc;
      } else {
        out[i] = __float2bfloat16_rn(acc);
      }
    }
  }
}

// Left-to-right ordered FP32 sum of [ws, numel] gathered BF16 (multi-node TP embedding fallback).
__global__ void tp_bf16_sum_gathered_kernel(
    const __nv_bfloat16* __restrict__ gathered,  // [ws, numel]
    __nv_bfloat16* __restrict__ out,             // [numel]
    int ws,
    int64_t numel) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (idx + 7 < numel) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < ws; ++r) {
      uint4 raw = reinterpret_cast<const uint4*>(gathered + static_cast<int64_t>(r) * numel + idx)[0];
      float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
      float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.z));
      float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.w));
      acc[0] += f0.x; acc[1] += f0.y;
      acc[2] += f1.x; acc[3] += f1.y;
      acc[4] += f2.x; acc[5] += f2.y;
      acc[6] += f3.x; acc[7] += f3.y;
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0], acc[1]);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2], acc[3]);
    __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4], acc[5]);
    __nv_bfloat162 o3 = __floats2bfloat162_rn(acc[6], acc[7]);
    reinterpret_cast<uint4*>(out + idx)[0] = make_uint4(
        *reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1),
        *reinterpret_cast<uint32_t*>(&o2), *reinterpret_cast<uint32_t*>(&o3));
  } else {
    for (int64_t i = idx; i < numel && i < idx + 8; ++i) {
      float acc = 0.0f;
      for (int r = 0; r < ws; ++r) {
        acc += __bfloat162float(gathered[static_cast<int64_t>(r) * numel + i]);
      }
      out[i] = __float2bfloat16_rn(acc);
    }
  }
}

torch::Tensor moe_scatter_owned_leaves_bf16(
    const torch::Tensor& gemm2_out,
    const torch::Tensor& expanded_to_permuted) {
  int64_t M = expanded_to_permuted.size(0);
  int64_t K_slots = expanded_to_permuted.size(1);
  int64_t H = gemm2_out.size(1);
  c10::cuda::CUDAGuard guard(gemm2_out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(gemm2_out.device().index()).stream();

  torch::Tensor leaves = torch::empty({M, K_slots, H}, gemm2_out.options().dtype(torch::kBFloat16));
  if (M == 0 || K_slots == 0 || H == 0) return leaves;

  auto e2p_c = expanded_to_permuted.to(torch::kInt32).contiguous();
  int threads = 256;
  int gx = static_cast<int>(((H + 7) / 8 + threads - 1) / threads);
  dim3 grid(gx, static_cast<unsigned int>(M * K_slots));
  moe_scatter_owned_leaves_bf16_kernel<<<grid, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gemm2_out.data_ptr<at::BFloat16>()),
      e2p_c.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(leaves.data_ptr<at::BFloat16>()),
      M * K_slots,
      H);
  return leaves;
}

torch::Tensor moe_tree16_from_leaves_bf16(
    const torch::Tensor& leaves_bf16,
    const torch::Tensor& sorted_weights,
    bool out_fp32) {
  int64_t M = leaves_bf16.size(0);
  int64_t K_slots = leaves_bf16.size(1);
  int64_t H = leaves_bf16.size(2);
  TORCH_CHECK(K_slots <= 16, "K_slots must be <= 16");
  c10::cuda::CUDAGuard guard(leaves_bf16.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(leaves_bf16.device().index()).stream();

  auto opts = leaves_bf16.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16);
  torch::Tensor out = torch::empty({M, H}, opts);
  if (M == 0 || H == 0) return out;

  auto lc = leaves_bf16.contiguous();
  auto sw_c = sorted_weights.to(torch::kFloat32).contiguous();
  int threads = 256;
  int blocks_x = static_cast<int>(((H + 3) / 4 + threads - 1) / threads);
  dim3 grid(blocks_x, static_cast<unsigned int>(M));
  if (out_fp32) {
    moe_tree16_from_leaves_bf16_kernel<float><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
        sw_c.data_ptr<float>(),
        out.data_ptr<float>(),
        M, H, static_cast<int>(K_slots));
  } else {
    moe_tree16_from_leaves_bf16_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
        sw_c.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, H, static_cast<int>(K_slots));
  }
  return out;
}

torch::Tensor tp_ordered_reduce_gathered(
    const torch::Tensor& gathered_partials,  // [S_total, M, N] fp32
    bool out_fp32) {
  TORCH_CHECK(gathered_partials.is_cuda() && gathered_partials.dtype() == torch::kFloat32,
              "gathered_partials must be CUDA float32");
  int64_t S_total = gathered_partials.size(0);
  int64_t M = gathered_partials.size(1);
  int64_t N = gathered_partials.size(2);
  c10::cuda::CUDAGuard guard(gathered_partials.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(gathered_partials.device().index()).stream();

  auto opts = gathered_partials.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16);
  torch::Tensor out = torch::empty({M, N}, opts);
  int64_t MN = M * N;
  if (MN == 0 || S_total == 0) return out;

  auto gc = gathered_partials.contiguous();
  int threads = 256;
  int blocks = static_cast<int>(((MN + 3) / 4 + threads - 1) / threads);
  if (out_fp32) {
    tp_ordered_reduce_gathered_kernel<float><<<blocks, threads, 0, stream>>>(
        gc.data_ptr<float>(), out.data_ptr<float>(), static_cast<int>(S_total), MN);
  } else {
    tp_ordered_reduce_gathered_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        gc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        static_cast<int>(S_total), MN);
  }
  return out;
}

torch::Tensor tp_bf16_sum_gathered(const torch::Tensor& gathered_bf16) {
  TORCH_CHECK(gathered_bf16.is_cuda() && gathered_bf16.dtype() == torch::kBFloat16,
              "gathered_bf16 must be CUDA bf16");
  int64_t ws = gathered_bf16.size(0);
  int64_t numel = gathered_bf16.numel() / ws;
  c10::cuda::CUDAGuard guard(gathered_bf16.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(gathered_bf16.device().index()).stream();

  torch::Tensor out = torch::empty({numel}, gathered_bf16.options());
  if (numel == 0 || ws == 0) return out;

  auto gc = gathered_bf16.contiguous();
  int threads = 256;
  int blocks = static_cast<int>(((numel + 7) / 8 + threads - 1) / threads);
  tp_bf16_sum_gathered_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      static_cast<int>(ws), numel);
  return out;
}

// ---------------------------------------------------------------------------
// Unit 3 Kernels:
//   1. Zero-copy 2-barrier L2-resident prefill TP ring-reduce-shard + ring-pull
//   2. 1-shot push decode TP ordered reduce (ws=8, S_local=1)
//   3. Prefill sharded MoE combine + fused exact bi_rmsnorm (1 barrier)
//   4. Decode single-launch MoE gather + 16-leaf tree + fused exact bi_rmsnorm
//   5. 1-barrier ring-pull NVLink BF16 row All-Gather
// ---------------------------------------------------------------------------

__device__ __forceinline__ float tr_warp_sum_fixed(float v) {
  constexpr unsigned FULL = 0xffffffffu;
  v += __shfl_xor_sync(FULL, v, 16);
  v += __shfl_xor_sync(FULL, v, 8);
  v += __shfl_xor_sync(FULL, v, 4);
  v += __shfl_xor_sync(FULL, v, 2);
  v += __shfl_xor_sync(FULL, v, 1);
  return v;
}

__device__ __forceinline__ float tr_block_sum_256(float v, float* smem) {
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  float ws = tr_warp_sum_fixed(v);
  if (lane == 0) smem[warp] = ws;
  __syncthreads();
  if (warp == 0) {
    float x = (lane < 8) ? smem[lane] : 0.0f;
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    if (lane == 0) smem[0] = x;
  }
  __syncthreads();
  return smem[0];
}

// 1a. Prefill row-sharded ring-reduce (ws=8, S_local=1):
//     Rank self_rank reads its 1/8th row slice from all 8 peers' prefill_in (ring-rotated loads
//     for 8-port NVLink saturation, exact 0..7 FP32 sum order!), writes BF16 directly to BOTH
//     out[m0:m1] AND own prefill_out[0:local_m*N] (stays hot in B300 128 MB L2 cache!).
__global__ void tp_prefill_ring_reduce_shard_ws8_kernel(
    PeerPtrs bptrs,
    int64_t in_off,
    int64_t out_off,
    __nv_bfloat16* __restrict__ out,
    int self_rank,
    int64_t start_elem,
    int64_t shard_elems) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * 4;
  __nv_bfloat16* my_shard =
      reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<float*>(bptrs.ptr[self_rank]) + out_off);

  for (; idx + 3 < shard_elems; idx += stride) {
    int64_t g_elem = start_elem + idx;
    float4 v[8];
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      int r = (self_rank + step) & 7;
      const float* p = reinterpret_cast<const float*>(bptrs.ptr[r]) + in_off + g_elem;
      v[r] = reinterpret_cast<const float4*>(p)[0];
    }
    float4 acc = v[0];
    #pragma unroll
    for (int r = 1; r < 8; ++r) {
      acc.x += v[r].x;
      acc.y += v[r].y;
      acc.z += v[r].z;
      acc.w += v[r].w;
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 packed = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    reinterpret_cast<uint2*>(out + g_elem)[0] = packed;
    reinterpret_cast<uint2*>(my_shard + idx)[0] = packed;
  }
}

// 1b. Generic prefill row-sharded ring-reduce (any ws <= 8, any S_local >= 1)
__global__ void tp_prefill_ring_reduce_shard_kernel(
    PeerPtrs bptrs,
    int64_t in_off,
    int64_t out_off,
    __nv_bfloat16* __restrict__ out,
    int self_rank,
    int ws,
    int S_local,
    int64_t chunk_stride,
    int64_t start_elem,
    int64_t shard_elems) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * 4;
  __nv_bfloat16* my_shard =
      reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<float*>(bptrs.ptr[self_rank]) + out_off);

  for (; idx + 3 < shard_elems; idx += stride) {
    int64_t g_elem = start_elem + idx;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int r = 0; r < ws; ++r) {
      const float* base = reinterpret_cast<const float*>(bptrs.ptr[r]) + in_off;
      for (int s = 0; s < S_local; ++s) {
        float4 v = reinterpret_cast<const float4*>(base + static_cast<int64_t>(s) * chunk_stride + g_elem)[0];
        if (r == 0 && s == 0) {
          acc = v;
        } else {
          acc.x += v.x;
          acc.y += v.y;
          acc.z += v.z;
          acc.w += v.w;
        }
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 packed = make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    reinterpret_cast<uint2*>(out + g_elem)[0] = packed;
    reinterpret_cast<uint2*>(my_shard + idx)[0] = packed;
  }
}

// 1c. Prefill ring-pull peer BF16 shards directly into out (reads peer L2-hot prefill_out -> out)
__global__ void tp_prefill_ring_pull_shards_kernel(
    PeerPtrs bptrs,
    int64_t out_off,
    __nv_bfloat16* __restrict__ out,
    int self_rank,
    int ws,
    int64_t per_rank_elems,
    int64_t total_elems) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * 8;
  for (int step = 1; step < ws; ++step) {
    int peer = (self_rank + step) % ws;
    int64_t start = static_cast<int64_t>(peer) * per_rank_elems;
    if (start >= total_elems) continue;
    int64_t count = total_elems - start;
    if (count > per_rank_elems) count = per_rank_elems;
    const __nv_bfloat16* peer_shard =
        reinterpret_cast<const __nv_bfloat16*>(reinterpret_cast<const float*>(bptrs.ptr[peer]) + out_off);
    for (int64_t i = idx; i + 7 < count; i += stride) {
      reinterpret_cast<uint4*>(out + start + i)[0] =
          reinterpret_cast<const uint4*>(peer_shard + i)[0];
    }
  }
}

void tp_ordered_reduce_prefill_into(
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t in_off,
    int64_t out_off,
    int64_t M,
    int64_t N,
    int64_t S_local,
    torch::Tensor& out) {
  int ws = static_cast<int>(buf_ptrs.size());
  c10::cuda::CUDAGuard guard(dev_epoch.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_epoch.device().index()).stream();
  int64_t MN = M * N;
  if (MN == 0) return;
  TORCH_CHECK(out.is_contiguous() && out.dtype() == torch::kBFloat16 && out.numel() == MN);
  TORCH_CHECK((N & 7) == 0, "N must be multiple of 8");

  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);
  __nv_bfloat16* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  // Barrier A: all peers finished chunk_partials_batched_into(prefill_in) AND previous call's ring_pull
  symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);

  int64_t rows_per_rank = (M + ws - 1) / ws;
  int64_t per_rank_elems = rows_per_rank * N;
  int64_t start_elem = std::min<int64_t>(MN, self_rank * per_rank_elems);
  int64_t end_elem = std::min<int64_t>(MN, start_elem + per_rank_elems);
  int64_t shard_elems = end_elem - start_elem;

  int threads = 256;
  if (shard_elems > 0) {
    int blocks = static_cast<int>(std::min<int64_t>(512, ((shard_elems >> 2) + threads - 1) / threads));
    if (ws == 8 && S_local == 1) {
      tp_prefill_ring_reduce_shard_ws8_kernel<<<blocks, threads, 0, stream>>>(
          bptrs, in_off, out_off, out_ptr, static_cast<int>(self_rank), start_elem, shard_elems);
    } else {
      tp_prefill_ring_reduce_shard_kernel<<<blocks, threads, 0, stream>>>(
          bptrs, in_off, out_off, out_ptr, static_cast<int>(self_rank), ws,
          static_cast<int>(S_local), MN, start_elem, shard_elems);
    }
  }

  // Barrier B: all peers finished reading prefill_in AND writing their L2-hot prefill_out shards
  symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);

  int pull_blocks = static_cast<int>(std::min<int64_t>(512, ((per_rank_elems >> 3) + threads - 1) / threads));
  tp_prefill_ring_pull_shards_kernel<<<pull_blocks, threads, 0, stream>>>(
      bptrs, out_off, out_ptr, static_cast<int>(self_rank), ws, per_rank_elems, MN);
}

// 2. Decode 1-shot push TP ordered reduce (ws=8, S_local=1, small M <= 64):
//    Pushes local [M, N] FP32 partial directly to all 8 peers' symm slot -> per-block barrier ->
//    sums 0..7 locally from own L2/HBM! Only 1 NVLink RTT vs 2 RTT for pull!
template <typename OutT>
__global__ void tp_ordered_push_s8_kernel(
    const float* __restrict__ local_partial,
    PeerPtrs buf_ptrs,
    PeerPtrs sig_ptrs,
    uint32_t* __restrict__ dev_epoch,
    int self_rank,
    int64_t slot_stride,
    OutT* __restrict__ out,
    int64_t MN) {
  int tid = threadIdx.x;
  int bx = blockIdx.x;
  int G = gridDim.x;

  uint32_t ep = dev_epoch[0];
  uint32_t slot = ep & 1u;
  uint32_t target = ep + 1u;
  int64_t slot_off = static_cast<int64_t>(slot) * slot_stride;
  int64_t rank_off = slot_off + static_cast<int64_t>(self_rank) * MN;

  // Phase 1: push this block's slice of local_partial to ALL 8 peers (ring-rotated store order)
  int64_t vec_start = static_cast<int64_t>(bx) * 256 + tid;
  int64_t vec_stride = static_cast<int64_t>(G) * 256;
  int64_t total_vec = MN >> 2;
  for (int64_t v = vec_start; v < total_vec; v += vec_stride) {
    int64_t idx = v << 2;
    float4 val = reinterpret_cast<const float4*>(local_partial + idx)[0];
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
      int peer = (self_rank + step) & 7;
      float* dst = reinterpret_cast<float*>(buf_ptrs.ptr[peer]) + rank_off + idx;
      reinterpret_cast<float4*>(dst)[0] = val;
    }
  }
  __syncthreads();

  // Phase 2: per-block release-acquire barrier
  if (tid < 8) {
    int flag_off = bx * MAX_RANKS;
    uint32_t* remote_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[tid]) + flag_off + self_rank;
    st_release_sys_u32(remote_flag, target);
    uint32_t* local_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[self_rank]) + flag_off + tid;
    while (static_cast<int32_t>(ld_acquire_sys_u32(local_flag) - target) < 0) {
    }
  }
  __syncthreads();

  // Phase 3: read all 8 partials LOCALLY from own L2/HBM & sum in exact 0..7 order
  const float* self_base = reinterpret_cast<const float*>(buf_ptrs.ptr[self_rank]) + slot_off;
  for (int64_t v = vec_start; v < total_vec; v += vec_stride) {
    int64_t idx = v << 2;
    float4 vals[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      vals[r] = reinterpret_cast<const float4*>(self_base + static_cast<int64_t>(r) * MN + idx)[0];
    }
    float4 acc = vals[0];
    #pragma unroll
    for (int r = 1; r < 8; ++r) {
      acc.x += vals[r].x;
      acc.y += vals[r].y;
      acc.z += vals[r].z;
      acc.w += vals[r].w;
    }
    if constexpr (std::is_same_v<OutT, float>) {
      reinterpret_cast<float4*>(out + idx)[0] = acc;
    } else {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
      __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
      reinterpret_cast<uint2*>(out + idx)[0] =
          make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
    }
  }

  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&dev_epoch[1], 1u) == static_cast<uint32_t>(G - 1)) {
      dev_epoch[1] = 0u;
      dev_epoch[0] = target;
    }
  }
}

torch::Tensor tp_ordered_push_s8(
    const torch::Tensor& local_partial,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride,
    int64_t M,
    int64_t N,
    bool out_fp32) {
  c10::cuda::CUDAGuard guard(dev_epoch.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_epoch.device().index()).stream();
  auto opts = dev_epoch.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16);
  torch::Tensor out = torch::empty({M, N}, opts);
  int64_t MN = M * N;
  if (MN == 0) return out;

  auto lp_c = local_partial.contiguous();
  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);
  int threads = 256;
  int64_t vec_elems = MN >> 2;
  int blocks = static_cast<int>(std::min<int64_t>(128, (vec_elems + threads - 1) / threads));
  if (out_fp32) {
    tp_ordered_push_s8_kernel<float><<<blocks, threads, 0, stream>>>(
        lp_c.data_ptr<float>(), bptrs, sptrs, epoch_ptr, static_cast<int>(self_rank),
        slot_stride, out.data_ptr<float>(), MN);
  } else {
    tp_ordered_push_s8_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        lp_c.data_ptr<float>(), bptrs, sptrs, epoch_ptr, static_cast<int>(self_rank),
        slot_stride, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), MN);
  }
  return out;
}

// 3. Prefill sharded MoE combine + optional fused exact bi_rmsnorm (1 barrier, returns [local_m, H])
__global__ void moe_scatter_to_row_owners_bf16_kernel(
    const __nv_bfloat16* __restrict__ gemm2_out,
    const int32_t* __restrict__ expanded_to_permuted,
    PeerPtrs bptrs,
    const uint32_t* __restrict__ dev_epoch,
    int64_t slot_stride,
    int64_t M,
    int64_t rows_per_rank,
    int K_slots,
    int64_t H) {
  int64_t tk = static_cast<int64_t>(blockIdx.x);
  if (tk >= M * K_slots) return;
  int32_t pidx = expanded_to_permuted[tk];
  if (pidx < 0) return;

  int64_t t = tk / K_slots;
  int k = static_cast<int>(tk - t * K_slots);
  int owner_rank = static_cast<int>(t / rows_per_rank);
  int64_t lt = t - static_cast<int64_t>(owner_rank) * rows_per_rank;

  uint32_t slot = dev_epoch[0] & 1u;
  __nv_bfloat16* dst_base = reinterpret_cast<__nv_bfloat16*>(
      reinterpret_cast<float*>(bptrs.ptr[owner_rank]) + static_cast<int64_t>(slot) * slot_stride);
  __nv_bfloat16* dst_row = dst_base + (lt * K_slots + k) * H;
  const __nv_bfloat16* src_row = gemm2_out + static_cast<int64_t>(pidx) * H;

  int64_t nvec = H >> 3;
  for (int64_t v = threadIdx.x; v < nvec; v += blockDim.x) {
    reinterpret_cast<uint4*>(dst_row)[v] = reinterpret_cast<const uint4*>(src_row)[v];
  }
}

template <bool HAS_NORM, bool W_IS_FP32>
__global__ void moe_tree16_sharded_rmsnorm_kernel(
    PeerPtrs bptrs,
    const uint32_t* __restrict__ dev_epoch,
    int self_rank,
    int64_t slot_stride,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ leaf_owners,
    const void* __restrict__ norm_w,
    float eps,
    __nv_bfloat16* __restrict__ out,
    int64_t m0,
    int64_t local_m,
    int K_slots,
    int64_t H) {
  int64_t lt = static_cast<int64_t>(blockIdx.x);
  if (lt >= local_m) return;
  int64_t t = m0 + lt;
  int tid = threadIdx.x;

  // Note: dev_epoch was already incremented by symm_barrier -> data is in slot = (dev_epoch[0] - 1) & 1
  uint32_t slot = (dev_epoch[0] - 1u) & 1u;
  const __nv_bfloat16* local_leaves = reinterpret_cast<const __nv_bfloat16*>(
      reinterpret_cast<const float*>(bptrs.ptr[self_rank]) + static_cast<int64_t>(slot) * slot_stride);

  __shared__ float s_w[16];
  __shared__ int s_own[16];
  __shared__ float s_smem[8];
  if (tid < 16) {
    if (tid < K_slots) {
      s_w[tid] = sorted_weights[t * K_slots + tid];
      s_own[tid] = leaf_owners[t * K_slots + tid];
    } else {
      s_w[tid] = 0.0f;
      s_own[tid] = -1;
    }
  }
  __syncthreads();

  int64_t nvec = H >> 3;  // H <= 8192 -> at most 4 iters per 256 threads!
  float v_reg[4][8];
  float sumsq = 0.0f;

  auto reduce_leaf8 = [&](int64_t vidx, float out8[8]) {
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    float l1[8][8];
    #pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      int s0 = 2 * pair;
      int s1 = s0 + 1;
      float f0[8] = {0}, f1[8] = {0};
      if (s_own[s0] >= 0) {
        uint4 raw = reinterpret_cast<const uint4*>(local_leaves + (lt * K_slots + s0) * H)[vidx];
        float w = s_w[s0];
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        f0[0] = p0.x * w; f0[1] = p0.y * w; f0[2] = p1.x * w; f0[3] = p1.y * w;
        f0[4] = p2.x * w; f0[5] = p2.y * w; f0[6] = p3.x * w; f0[7] = p3.y * w;
      }
      if (s_own[s1] >= 0) {
        uint4 raw = reinterpret_cast<const uint4*>(local_leaves + (lt * K_slots + s1) * H)[vidx];
        float w = s_w[s1];
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        f1[0] = p0.x * w; f1[1] = p0.y * w; f1[2] = p1.x * w; f1[3] = p1.y * w;
        f1[4] = p2.x * w; f1[5] = p2.y * w; f1[6] = p3.x * w; f1[7] = p3.y * w;
      }
      #pragma unroll
      for (int k = 0; k < 8; ++k) l1[pair][k] = f0[k] + f1[k];
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float a0 = (l1[0][k] + l1[1][k]) + (l1[2][k] + l1[3][k]);
      float a1 = (l1[4][k] + l1[5][k]) + (l1[6][k] + l1[7][k]);
      out8[k] = a0 + a1;
    }
  };

  __nv_bfloat16* out_row = out + lt * H;
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int64_t vidx = tid + iter * 256;
    if (vidx < nvec) {
      float r8[8];
      reduce_leaf8(vidx, r8);
      // Round to BF16 first (exact match to unfused tree -> bf16 -> bi_rmsnorm!)
      __nv_bfloat162 b0 = __floats2bfloat162_rn(r8[0], r8[1]);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(r8[2], r8[3]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(r8[4], r8[5]);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(r8[6], r8[7]);
      if constexpr (!HAS_NORM) {
        reinterpret_cast<uint4*>(out_row)[vidx] = make_uint4(
            *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
            *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3));
      } else {
        float2 q0 = __bfloat1622float2(b0);
        float2 q1 = __bfloat1622float2(b1);
        float2 q2 = __bfloat1622float2(b2);
        float2 q3 = __bfloat1622float2(b3);
        v_reg[iter][0] = q0.x; v_reg[iter][1] = q0.y;
        v_reg[iter][2] = q1.x; v_reg[iter][3] = q1.y;
        v_reg[iter][4] = q2.x; v_reg[iter][5] = q2.y;
        v_reg[iter][6] = q3.x; v_reg[iter][7] = q3.y;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sumsq += v_reg[iter][k] * v_reg[iter][k];
      }
    }
  }

  if constexpr (HAS_NORM) {
    float total_sq = tr_block_sum_256(sumsq, s_smem);
    float rrms = 1.0f / sqrtf(total_sq / static_cast<float>(H) + eps);
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int64_t vidx = tid + iter * 256;
      if (vidx < nvec) {
        float w8[8];
        if constexpr (W_IS_FP32) {
          const float* wp = reinterpret_cast<const float*>(norm_w) + vidx * 8;
          float4 w0 = reinterpret_cast<const float4*>(wp)[0];
          float4 w1 = reinterpret_cast<const float4*>(wp)[1];
          w8[0] = w0.x; w8[1] = w0.y; w8[2] = w0.z; w8[3] = w0.w;
          w8[4] = w1.x; w8[5] = w1.y; w8[6] = w1.z; w8[7] = w1.w;
        } else {
          uint4 raw = reinterpret_cast<const uint4*>(norm_w)[vidx];
          float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
          float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
          float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
          float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
          w8[0] = p0.x; w8[1] = p0.y; w8[2] = p1.x; w8[3] = p1.y;
          w8[4] = p2.x; w8[5] = p2.y; w8[6] = p3.x; w8[7] = p3.y;
        }
        float o8[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) o8[k] = v_reg[iter][k] * rrms * w8[k];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(o8[0], o8[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(o8[2], o8[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(o8[4], o8[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(o8[6], o8[7]);
        reinterpret_cast<uint4*>(out_row)[vidx] = make_uint4(
            *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
            *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3));
      }
    }
  }
}

torch::Tensor moe_gather_reduce_sharded_rmsnorm(
    const torch::Tensor& gemm2_out,
    const torch::Tensor& expanded_to_permuted,
    const torch::Tensor& sorted_weights,
    const torch::Tensor& leaf_owners,
    const c10::optional<torch::Tensor>& norm_w_opt,
    double eps,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride) {
  int ws = static_cast<int>(buf_ptrs.size());
  c10::cuda::CUDAGuard guard(gemm2_out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(gemm2_out.device().index()).stream();

  int64_t M = expanded_to_permuted.size(0);
  int K_slots = static_cast<int>(expanded_to_permuted.size(1));
  int64_t H = gemm2_out.size(1);
  int64_t rows_per_rank = (M + ws - 1) / ws;
  int64_t m0 = std::min<int64_t>(M, self_rank * rows_per_rank);
  int64_t m1 = std::min<int64_t>(M, m0 + rows_per_rank);
  int64_t local_m = m1 - m0;

  torch::Tensor out = torch::empty({local_m, H}, gemm2_out.options());
  if (M == 0 || H == 0) return out;

  auto g2 = gemm2_out.contiguous();
  auto e2p = expanded_to_permuted.contiguous();
  auto sw = sorted_weights.contiguous();
  auto lo = leaf_owners.contiguous();

  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);

  moe_scatter_to_row_owners_bf16_kernel<<<static_cast<int>(M * K_slots), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr<at::BFloat16>()),
      e2p.data_ptr<int32_t>(),
      bptrs,
      epoch_ptr,
      slot_stride,
      M,
      rows_per_rank,
      K_slots,
      H);
  symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);

  if (local_m > 0) {
    bool has_norm = norm_w_opt.has_value() && norm_w_opt->defined();
    torch::Tensor nw;
    bool w_fp32 = false;
    if (has_norm) {
      nw = norm_w_opt->contiguous();
      w_fp32 = (nw.dtype() == torch::kFloat32);
      if (!w_fp32 && nw.dtype() != torch::kBFloat16) nw = nw.to(torch::kBFloat16).contiguous();
    }
    auto launch = [&](auto has_n, auto is_f32) {
      moe_tree16_sharded_rmsnorm_kernel<decltype(has_n)::value, decltype(is_f32)::value>
          <<<static_cast<int>(local_m), 256, 0, stream>>>(
              bptrs, epoch_ptr, static_cast<int>(self_rank), slot_stride,
              sw.data_ptr<float>(), lo.data_ptr<int32_t>(),
              has_norm ? nw.data_ptr() : nullptr, static_cast<float>(eps),
              reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
              m0, local_m, K_slots, H);
    };
    if (!has_norm) launch(std::false_type{}, std::false_type{});
    else if (w_fp32) launch(std::true_type{}, std::true_type{});
    else launch(std::true_type{}, std::false_type{});
  }
  return out;
}

// 4. Decode single-launch 1-shot MoE gather + per-token barrier + 16-leaf tree + fused exact bi_rmsnorm!
//    Eliminates 92 bi_rmsnorm launches/step in decode (M <= 16, H <= 8192, H % 8 == 0).
template <bool W_IS_FP32>
__global__ void moe_gather_tree16_fused_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ gemm2_out,
    const int32_t* __restrict__ expanded_to_permuted,
    const float* __restrict__ sorted_weights,
    const int32_t* __restrict__ leaf_owners,
    const void* __restrict__ norm_w,
    float eps,
    PeerPtrs buf_ptrs,
    PeerPtrs sig_ptrs,
    uint32_t* __restrict__ dev_epoch,
    int self_rank,
    int ws,
    int64_t slot_stride,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int64_t H,
    int K_slots) {
  int64_t t = static_cast<int64_t>(blockIdx.x);
  int tid = threadIdx.x;

  uint32_t ep = dev_epoch[0];
  uint32_t slot = ep & 1u;
  uint32_t target = ep + 1u;
  int64_t slot_off = static_cast<int64_t>(slot) * slot_stride;

  __shared__ int s_owners[16];
  __shared__ int s_pidxs[16];
  __shared__ float s_weights[16];
  __shared__ float s_smem[8];
  if (tid < 16) {
    if (tid < K_slots) {
      int64_t tk = t * K_slots + tid;
      s_owners[tid] = leaf_owners[tk];
      s_pidxs[tid] = expanded_to_permuted[tk];
      s_weights[tid] = sorted_weights[tk];
    } else {
      s_owners[tid] = -1;
      s_pidxs[tid] = -1;
      s_weights[tid] = 0.0f;
    }
  }
  __syncthreads();

  int64_t nvec = H >> 3;
  __nv_bfloat16* self_bf16 =
      reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<float*>(buf_ptrs.ptr[self_rank]) + slot_off);

  // Phase 1: copy locally-owned BF16 leaves into own symmetric slot
  #pragma unroll
  for (int s = 0; s < 16; ++s) {
    int32_t pidx = s_pidxs[s];
    if (pidx >= 0) {
      const __nv_bfloat16* src_row = gemm2_out + static_cast<int64_t>(pidx) * H;
      __nv_bfloat16* dst_row = self_bf16 + (t * K_slots + s) * H;
      for (int64_t v = tid; v < nvec; v += 256) {
        reinterpret_cast<uint4*>(dst_row)[v] = reinterpret_cast<const uint4*>(src_row)[v];
      }
    }
  }
  __syncthreads();

  // Phase 2: per-token NVLink release-acquire barrier
  if (tid < ws) {
    int flag_off = static_cast<int>(t) * MAX_RANKS;
    uint32_t* remote_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[tid]) + flag_off + self_rank;
    st_release_sys_u32(remote_flag, target);
    uint32_t* local_flag = reinterpret_cast<uint32_t*>(sig_ptrs.ptr[self_rank]) + flag_off + tid;
    while (static_cast<int32_t>(ld_acquire_sys_u32(local_flag) - target) < 0) {
    }
  }
  __syncthreads();

  // Phase 3: pull 16 BF16 leaves, canonical 16-leaf FP32 tree -> BF16 round -> exact bi_rmsnorm!
  float v_reg[4][8];
  float sumsq = 0.0f;
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int64_t vidx = tid + iter * 256;
    if (vidx < nvec) {
      uint4 raw[16];
      #pragma unroll
      for (int s = 0; s < 16; ++s) {
        int owner = s_owners[s];
        if (owner >= 0 && owner < ws) {
          const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(
              reinterpret_cast<const float*>(buf_ptrs.ptr[owner]) + slot_off);
          raw[s] = reinterpret_cast<const uint4*>(base + (t * K_slots + s) * H)[vidx];
        } else {
          raw[s] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      float l1[8][8];
      #pragma unroll
      for (int pair = 0; pair < 8; ++pair) {
        int s0 = 2 * pair;
        int s1 = s0 + 1;
        float f0[8] = {0}, f1[8] = {0};
        if (s_owners[s0] >= 0 && s_owners[s0] < ws) {
          float w = s_weights[s0];
          float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s0].x));
          float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s0].y));
          float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s0].z));
          float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s0].w));
          f0[0] = p0.x * w; f0[1] = p0.y * w; f0[2] = p1.x * w; f0[3] = p1.y * w;
          f0[4] = p2.x * w; f0[5] = p2.y * w; f0[6] = p3.x * w; f0[7] = p3.y * w;
        }
        if (s_owners[s1] >= 0 && s_owners[s1] < ws) {
          float w = s_weights[s1];
          float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s1].x));
          float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s1].y));
          float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s1].z));
          float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw[s1].w));
          f1[0] = p0.x * w; f1[1] = p0.y * w; f1[2] = p1.x * w; f1[3] = p1.y * w;
          f1[4] = p2.x * w; f1[5] = p2.y * w; f1[6] = p3.x * w; f1[7] = p3.y * w;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) l1[pair][k] = f0[k] + f1[k];
      }
      float r8[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        float a0 = (l1[0][k] + l1[1][k]) + (l1[2][k] + l1[3][k]);
        float a1 = (l1[4][k] + l1[5][k]) + (l1[6][k] + l1[7][k]);
        r8[k] = a0 + a1;
      }
      __nv_bfloat162 b0 = __floats2bfloat162_rn(r8[0], r8[1]);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(r8[2], r8[3]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(r8[4], r8[5]);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(r8[6], r8[7]);
      float2 q0 = __bfloat1622float2(b0);
      float2 q1 = __bfloat1622float2(b1);
      float2 q2 = __bfloat1622float2(b2);
      float2 q3 = __bfloat1622float2(b3);
      v_reg[iter][0] = q0.x; v_reg[iter][1] = q0.y;
      v_reg[iter][2] = q1.x; v_reg[iter][3] = q1.y;
      v_reg[iter][4] = q2.x; v_reg[iter][5] = q2.y;
      v_reg[iter][6] = q3.x; v_reg[iter][7] = q3.y;
      #pragma unroll
      for (int k = 0; k < 8; ++k) sumsq += v_reg[iter][k] * v_reg[iter][k];
    }
  }

  float total_sq = tr_block_sum_256(sumsq, s_smem);
  float rrms = 1.0f / sqrtf(total_sq / static_cast<float>(H) + eps);
  __nv_bfloat16* out_row = out + t * H;
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int64_t vidx = tid + iter * 256;
    if (vidx < nvec) {
      float w8[8];
      if constexpr (W_IS_FP32) {
        const float* wp = reinterpret_cast<const float*>(norm_w) + vidx * 8;
        float4 w0 = reinterpret_cast<const float4*>(wp)[0];
        float4 w1 = reinterpret_cast<const float4*>(wp)[1];
        w8[0] = w0.x; w8[1] = w0.y; w8[2] = w0.z; w8[3] = w0.w;
        w8[4] = w1.x; w8[5] = w1.y; w8[6] = w1.z; w8[7] = w1.w;
      } else {
        uint4 raw = reinterpret_cast<const uint4*>(norm_w)[vidx];
        float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float2 p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        float2 p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        w8[0] = p0.x; w8[1] = p0.y; w8[2] = p1.x; w8[3] = p1.y;
        w8[4] = p2.x; w8[5] = p2.y; w8[6] = p3.x; w8[7] = p3.y;
      }
      float o8[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) o8[k] = v_reg[iter][k] * rrms * w8[k];
      __nv_bfloat162 b0 = __floats2bfloat162_rn(o8[0], o8[1]);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(o8[2], o8[3]);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(o8[4], o8[5]);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(o8[6], o8[7]);
      reinterpret_cast<uint4*>(out_row)[vidx] = make_uint4(
          *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1),
          *reinterpret_cast<uint32_t*>(&b2), *reinterpret_cast<uint32_t*>(&b3));
    }
  }

  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&dev_epoch[1], 1u) == static_cast<uint32_t>(M - 1)) {
      dev_epoch[1] = 0u;
      dev_epoch[0] = target;
    }
  }
}

torch::Tensor moe_gather_tree16_fused_rmsnorm(
    const torch::Tensor& gemm2_out,
    const torch::Tensor& expanded_to_permuted,
    const torch::Tensor& sorted_weights,
    const torch::Tensor& leaf_owners,
    const torch::Tensor& norm_w,
    double eps,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride) {
  int ws = static_cast<int>(buf_ptrs.size());
  c10::cuda::CUDAGuard guard(gemm2_out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(gemm2_out.device().index()).stream();

  int64_t M = expanded_to_permuted.size(0);
  int K_slots = static_cast<int>(expanded_to_permuted.size(1));
  int64_t H = gemm2_out.size(1);
  torch::Tensor out = torch::empty({M, H}, gemm2_out.options());
  if (M == 0 || H == 0) return out;

  auto g2 = gemm2_out.contiguous();
  auto e2p = expanded_to_permuted.contiguous();
  auto sw = sorted_weights.contiguous();
  auto lo = leaf_owners.contiguous();
  auto nw = norm_w.contiguous();
  bool w_fp32 = (nw.dtype() == torch::kFloat32);
  if (!w_fp32 && nw.dtype() != torch::kBFloat16) nw = nw.to(torch::kBFloat16).contiguous();

  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);

  if (w_fp32) {
    moe_gather_tree16_fused_rmsnorm_kernel<true><<<static_cast<int>(M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr<at::BFloat16>()),
        e2p.data_ptr<int32_t>(), sw.data_ptr<float>(), lo.data_ptr<int32_t>(),
        nw.data_ptr(), static_cast<float>(eps),
        bptrs, sptrs, epoch_ptr, static_cast<int>(self_rank), ws, slot_stride,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, H, K_slots);
  } else {
    moe_gather_tree16_fused_rmsnorm_kernel<false><<<static_cast<int>(M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(g2.data_ptr<at::BFloat16>()),
        e2p.data_ptr<int32_t>(), sw.data_ptr<float>(), lo.data_ptr<int32_t>(),
        nw.data_ptr(), static_cast<float>(eps),
        bptrs, sptrs, epoch_ptr, static_cast<int>(self_rank), ws, slot_stride,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), M, H, K_slots);
  }
  return out;
}

// 5. 1-barrier ring-pull NVLink BF16 row All-Gather
__global__ void symm_ag_stage_local_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ out,
    PeerPtrs bptrs,
    const uint32_t* __restrict__ dev_epoch,
    int self_rank,
    int64_t slot_stride,
    int64_t dst_start_elem,
    int64_t local_elems) {
  uint32_t slot = dev_epoch[0] & 1u;
  __nv_bfloat16* slot_dst = reinterpret_cast<__nv_bfloat16*>(
      reinterpret_cast<float*>(bptrs.ptr[self_rank]) + static_cast<int64_t>(slot) * slot_stride);
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * 8;
  for (; idx + 7 < local_elems; idx += stride) {
    uint4 v = reinterpret_cast<const uint4*>(src + idx)[0];
    reinterpret_cast<uint4*>(slot_dst + idx)[0] = v;
    reinterpret_cast<uint4*>(out + dst_start_elem + idx)[0] = v;
  }
}

__global__ void symm_ag_ring_pull_bf16_kernel(
    PeerPtrs bptrs,
    const uint32_t* __restrict__ dev_epoch,
    __nv_bfloat16* __restrict__ out,
    int self_rank,
    int ws,
    int64_t slot_stride,
    int64_t per_rank_elems,
    int64_t total_elems) {
  uint32_t slot = (dev_epoch[0] - 1u) & 1u;
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x * 8;
  for (int step = 1; step < ws; ++step) {
    int peer = (self_rank + step) % ws;
    int64_t start = static_cast<int64_t>(peer) * per_rank_elems;
    if (start >= total_elems) continue;
    int64_t count = total_elems - start;
    if (count > per_rank_elems) count = per_rank_elems;
    const __nv_bfloat16* peer_src = reinterpret_cast<const __nv_bfloat16*>(
        reinterpret_cast<const float*>(bptrs.ptr[peer]) + static_cast<int64_t>(slot) * slot_stride);
    for (int64_t i = idx; i + 7 < count; i += stride) {
      reinterpret_cast<uint4*>(out + start + i)[0] = reinterpret_cast<const uint4*>(peer_src + i)[0];
    }
  }
}

torch::Tensor symm_all_gather_bf16_rows(
    const torch::Tensor& local_shard,
    int64_t total_rows,
    const std::vector<int64_t>& buf_ptrs,
    const std::vector<int64_t>& sig_ptrs,
    torch::Tensor& dev_epoch,
    int64_t self_rank,
    int64_t slot_stride) {
  int ws = static_cast<int>(buf_ptrs.size());
  c10::cuda::CUDAGuard guard(local_shard.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(local_shard.device().index()).stream();

  int64_t N = local_shard.size(1);
  torch::Tensor out = torch::empty({total_rows, N}, local_shard.options());
  if (total_rows == 0 || N == 0) return out;

  auto lc = local_shard.contiguous();
  int64_t per_rank = (total_rows + ws - 1) / ws;
  int64_t per_rank_elems = per_rank * N;
  int64_t total_elems = total_rows * N;
  int64_t start_elem = std::min<int64_t>(total_elems, self_rank * per_rank_elems);
  int64_t local_elems = lc.numel();

  uint32_t* epoch_ptr = reinterpret_cast<uint32_t*>(dev_epoch.data_ptr<int32_t>());
  PeerPtrs bptrs = parse_ptrs(buf_ptrs);
  PeerPtrs sptrs = parse_ptrs(sig_ptrs);

  int threads = 256;
  if (local_elems > 0) {
    int sb = static_cast<int>(std::min<int64_t>(512, ((local_elems >> 3) + threads - 1) / threads));
    symm_ag_stage_local_bf16_kernel<<<sb, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        bptrs, epoch_ptr, static_cast<int>(self_rank), slot_stride, start_elem, local_elems);
  }
  symm_barrier_kernel<<<1, 32, 0, stream>>>(sptrs, epoch_ptr, static_cast<int>(self_rank), ws);

  int pb = static_cast<int>(std::min<int64_t>(512, ((per_rank_elems >> 3) + threads - 1) / threads));
  symm_ag_ring_pull_bf16_kernel<<<pb, threads, 0, stream>>>(
      bptrs, epoch_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      static_cast<int>(self_rank), ws, slot_stride, per_rank_elems, total_elems);
  return out;
}

}  // namespace k3bi

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("symm_barrier", &k3bi::symm_barrier, "NVLink symmetric-memory barrier");
  m.def("moe_sort_topk", &k3bi::moe_sort_topk, "Fused warp bitonic sort + scale + owner map");
  m.def("tp_ordered_reduce_db", &k3bi::tp_ordered_reduce_db, "1-barrier double-buffered ordered TP chunk reduce");
  m.def("tp_ordered_reduce_prefill_into", &k3bi::tp_ordered_reduce_prefill_into, "2-barrier zero-copy L2-hot prefill TP row-sharded reduce + ring-pull");
  m.def("tp_ordered_push_s8", &k3bi::tp_ordered_push_s8, "1-shot push decode TP ordered reduce (ws=8, S_local=1)");
  m.def("tp_bf16_allreduce_db", &k3bi::tp_bf16_allreduce_db, "1-barrier double-buffered NVLink BF16 allreduce");
  m.def("moe_gather_tree16_reduce", &k3bi::moe_gather_tree16_reduce, "1-barrier direct-to-pool MoE gather + 16-leaf tree reduce");
  m.def("moe_gather_reduce_sharded_rmsnorm", &k3bi::moe_gather_reduce_sharded_rmsnorm, "1-barrier sharded MoE combine + fused exact bi_rmsnorm");
  m.def("moe_gather_tree16_fused_rmsnorm", &k3bi::moe_gather_tree16_fused_rmsnorm, "Decode single-launch MoE gather + 16-leaf tree + fused exact bi_rmsnorm");
  m.def("symm_all_gather_bf16_rows", &k3bi::symm_all_gather_bf16_rows, "1-barrier ring-pull NVLink BF16 row All-Gather");
  m.def("moe_tree16_reduce_db", &k3bi::moe_tree16_reduce_db, "1-barrier double-buffered 16-leaf EP tree reduce");
  m.def("moe_scatter_owned_leaves_bf16", &k3bi::moe_scatter_owned_leaves_bf16, "Scatter locally-owned BF16 MoE leaves (0x0000 elsewhere) for multi-node EP");
  m.def("moe_tree16_from_leaves_bf16", &k3bi::moe_tree16_from_leaves_bf16, "Canonical 16-leaf binary FP32 tree reduce from assembled BF16 leaves");
  m.def("tp_ordered_reduce_gathered", &k3bi::tp_ordered_reduce_gathered, "Ordered left-to-right FP32 sum of gathered TP partials (multi-node fallback)");
  m.def("tp_bf16_sum_gathered", &k3bi::tp_bf16_sum_gathered, "Ordered FP32 sum of gathered BF16 tensors (multi-node fallback)");
}
