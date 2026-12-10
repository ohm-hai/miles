#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

namespace k3bi {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define K3BI_SM100_TMA_TMEM 1
#else
#define K3BI_SM100_TMA_TMEM 0
#endif

__device__ __forceinline__ uint32_t to_smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(to_smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void fence_mbar_init() {
  asm volatile("fence.mbarrier_init.release.cluster;");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
               ::"r"(to_smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];"
               ::"r"(to_smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}\n"
      ::"r"(to_smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void cp_async_bulk_1d_load(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(to_smem_u32(smem_dst)), "l"(gmem_src), "r"(bytes), "r"(to_smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void named_bar_sync(uint32_t id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(num_threads) : "memory");
}

__device__ __forceinline__ bool elect_one_sync() {
  uint32_t pred;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "elect.sync _|p, 0xffffffff;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t}\n"
      : "=r"(pred));
  return pred != 0;
}

template <int N>
__device__ __forceinline__ void setmaxnreg_dec() {
#if K3BI_SM100_TMA_TMEM
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(N));
#endif
}

template <int N>
__device__ __forceinline__ void setmaxnreg_inc() {
#if K3BI_SM100_TMA_TMEM
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void tcgen05_alloc(uint32_t smem_addr, uint32_t n_cols) {
#if K3BI_SM100_TMA_TMEM
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
               ::"r"(smem_addr), "r"(n_cols));
#endif
}

__device__ __forceinline__ void tcgen05_dealloc(uint32_t taddr, uint32_t n_cols) {
#if K3BI_SM100_TMA_TMEM
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(n_cols));
#endif
}

__device__ __forceinline__ void tcgen05_relinquish() {
#if K3BI_SM100_TMA_TMEM
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
#endif
}

__device__ __forceinline__ void tcgen05_ld_x8(uint32_t taddr, uint32_t* dst) {
#if K3BI_SM100_TMA_TMEM
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]),
        "=r"(dst[4]), "=r"(dst[5]), "=r"(dst[6]), "=r"(dst[7])
      : "r"(taddr));
#endif
}

__device__ __forceinline__ void tcgen05_st_x8(uint32_t taddr, const uint32_t* src) {
#if K3BI_SM100_TMA_TMEM
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%8], {%0, %1, %2, %3, %4, %5, %6, %7};"
      :
      : "r"(src[0]), "r"(src[1]), "r"(src[2]), "r"(src[3]),
        "r"(src[4]), "r"(src[5]), "r"(src[6]), "r"(src[7]),
        "r"(taddr));
#endif
}

__device__ __forceinline__ void tcgen05_wait_st() {
#if K3BI_SM100_TMA_TMEM
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
#endif
}

__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
#if K3BI_SM100_TMA_TMEM
  const uint64_t a_bits = reinterpret_cast<const uint64_t&>(a);
  const uint64_t b_bits = reinterpret_cast<const uint64_t&>(b);
  const uint64_t c_bits = reinterpret_cast<const uint64_t&>(c);
  uint64_t res;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(res) : "l"(a_bits), "l"(b_bits), "l"(c_bits));
  return reinterpret_cast<const float2&>(res);
#else
  return make_float2(__fmaf_rn(a.x, b.x, c.x), __fmaf_rn(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
#if K3BI_SM100_TMA_TMEM
  const uint64_t a_bits = reinterpret_cast<const uint64_t&>(a);
  const uint64_t b_bits = reinterpret_cast<const uint64_t&>(b);
  uint64_t res;
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(res) : "l"(a_bits), "l"(b_bits));
  return reinterpret_cast<const float2&>(res);
#else
  return make_float2(a.x * b.x, a.y * b.y);
#endif
}

// Fixed-order deterministic warp sum (tree order: xor 16 -> 8 -> 4 -> 2 -> 1)
__device__ __forceinline__ float warp_sum_fixed(float v) {
  constexpr unsigned FULL = 0xffffffffu;
  v += __shfl_xor_sync(FULL, v, 16);
  v += __shfl_xor_sync(FULL, v, 8);
  v += __shfl_xor_sync(FULL, v, 4);
  v += __shfl_xor_sync(FULL, v, 2);
  v += __shfl_xor_sync(FULL, v, 1);
  return v;
}

// Fixed-order deterministic 8-warp (256-thread) block sum via smem binary tree
__device__ __forceinline__ float block_sum_256(float v, float* smem) {
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  float ws = warp_sum_fixed(v);
  if (lane == 0) smem[warp] = ws;
  __syncthreads();
  float total = 0.0f;
  if (warp == 0) {
    float x = (lane < 8) ? smem[lane] : 0.0f;
    // Fixed binary tree over 8 warps: (0+1),(2+3),(4+5),(6+7) -> ...
    x += __shfl_xor_sync(0xffu, x, 1);
    x += __shfl_xor_sync(0xffu, x, 2);
    x += __shfl_xor_sync(0xffu, x, 4);
    if (lane == 0) smem[0] = x;
  }
  __syncthreads();
  total = smem[0];
  return total;
}

// Helper: unpack uint4 (8 bf16) -> 8 floats
__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float out[8]) {
  __nv_bfloat162 b0 = *reinterpret_cast<__nv_bfloat162*>(&raw.x);
  __nv_bfloat162 b1 = *reinterpret_cast<__nv_bfloat162*>(&raw.y);
  __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&raw.z);
  __nv_bfloat162 b3 = *reinterpret_cast<__nv_bfloat162*>(&raw.w);
  float2 f0 = __bfloat1622float2(b0);
  float2 f1 = __bfloat1622float2(b1);
  float2 f2 = __bfloat1622float2(b2);
  float2 f3 = __bfloat1622float2(b3);
  out[0] = f0.x; out[1] = f0.y;
  out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y;
  out[6] = f3.x; out[7] = f3.y;
}

// Helper: pack 8 floats -> uint4 (8 bf16, round-to-nearest-even)
__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
  __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
  __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
  return make_uint4(
      *reinterpret_cast<uint32_t*>(&b0),
      *reinterpret_cast<uint32_t*>(&b1),
      *reinterpret_cast<uint32_t*>(&b2),
      *reinterpret_cast<uint32_t*>(&b3));
}

// ---------------------------------------------------------------------------
// 1. Vectorized Single-Read Fixed-Tree CUDA RMSNorm (D <= 8192 register-cached, fallback for larger D)
// ---------------------------------------------------------------------------
// Exact same reduction order regardless of batch size M!
template <bool W_IS_FP32>
__global__ void bi_rmsnorm_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_void,
    __nv_bfloat16* __restrict__ y,
    int64_t D,
    float eps) {
  int64_t row = static_cast<int64_t>(blockIdx.x);
  int tid = threadIdx.x;
  const __nv_bfloat16* x_row = x + row * D;
  __nv_bfloat16* y_row = y + row * D;

  __shared__ float smem[8];

  // Fast vectorized register-cached path for D % 8 == 0 and D <= 8192 (up to 4 uint4/thread)
  if ((D & 7) == 0 && D <= 8192) {
    int nvec = static_cast<int>(D >> 3);
    float reg[4][8];
    float sumsq = 0.0f;
    int cnt = 0;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        uint4 raw = reinterpret_cast<const uint4*>(x_row)[vidx];
        unpack_bf16x8(raw, reg[iter]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          sumsq += reg[iter][k] * reg[iter][k];
        }
        cnt = iter + 1;
      }
    }
    float total_sq = block_sum_256(sumsq, smem);
    float rrms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (iter < cnt) {
        float wv[8];
        if constexpr (W_IS_FP32) {
          const float* wp = reinterpret_cast<const float*>(w_void) + vidx * 8;
          float4 w0 = reinterpret_cast<const float4*>(wp)[0];
          float4 w1 = reinterpret_cast<const float4*>(wp)[1];
          wv[0] = w0.x; wv[1] = w0.y; wv[2] = w0.z; wv[3] = w0.w;
          wv[4] = w1.x; wv[5] = w1.y; wv[6] = w1.z; wv[7] = w1.w;
        } else {
          uint4 wraw = reinterpret_cast<const uint4*>(w_void)[vidx];
          unpack_bf16x8(wraw, wv);
        }
        float outv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          outv[k] = reg[iter][k] * rrms * wv[k];
        }
        reinterpret_cast<uint4*>(y_row)[vidx] = pack_bf16x8(outv);
      }
    }
    return;
  }

  // General fallback for arbitrary D
  float sumsq = 0.0f;
  for (int64_t i = tid; i < D; i += 256) {
    float v = __bfloat162float(x_row[i]);
    sumsq += v * v;
  }
  float total_sq = block_sum_256(sumsq, smem);
  float rrms = 1.0f / sqrtf(total_sq / static_cast<float>(D) + eps);
  for (int64_t i = tid; i < D; i += 256) {
    float v = __bfloat162float(x_row[i]);
    float wv = W_IS_FP32
                   ? reinterpret_cast<const float*>(w_void)[i]
                   : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w_void)[i]);
    y_row[i] = __float2bfloat16_rn(v * rrms * wv);
  }
}

// ---------------------------------------------------------------------------
// 2a. Warp-Specialized SM100+ TMA + TMEM Single-Pass Online-Softmax AttnRes
//     Fixed chunk_rows per nvb (0% dependence on T -> bit-exact across ALL batch sizes,
//     prefill == decode, and SGLang == Megatron!).
// ---------------------------------------------------------------------------
struct BiAttnResTMAParams {
  const __nv_bfloat16* __restrict__ prefix_a;   // [T, H]
  const __nv_bfloat16* __restrict__ prefix_b;   // [T, H] or nullptr
  __nv_bfloat16* __restrict__ prefix_out;       // [T, H] or nullptr
  const __nv_bfloat16* __restrict__ bank;       // [T, NB, H]
  __nv_bfloat16* __restrict__ prefix_dst;       // bank + nvb * stride_bb or nullptr
  const __nv_bfloat16* __restrict__ norm_w;     // [H]
  const __nv_bfloat16* __restrict__ proj_w;     // [H]
  const void* __restrict__ ow;                  // [H] bf16 or fp32 or nullptr
  __nv_bfloat16* __restrict__ out;              // [T, H]
  float* __restrict__ scores_out;               // [T, nvb+1] or nullptr
  int64_t stride_bm;
  int64_t stride_bb;
  float eps;
  float out_eps;
  uint32_t num_tokens;
  uint32_t ow_is_fp32;
};

template <int64_t kDim_, uint32_t kNumBankRows_, uint32_t kChunkRows_, uint32_t kConsumerRegs_>
struct BiAttnResTMATrait {
  static constexpr int64_t kDim = kDim_;
  static constexpr int64_t kTile = 1024;
  static constexpr uint32_t kNumRows = kNumBankRows_;
  static constexpr uint32_t kChunkRows = kChunkRows_;
  static constexpr uint32_t kNumStages = 2;
  static constexpr uint32_t kNumChunks = (kNumRows + 1 + kChunkRows - 1) / kChunkRows;
  static constexpr uint32_t kNumConsumerWarps = 8;
  static constexpr uint32_t kConsumerRegs = kConsumerRegs_;
  static constexpr uint32_t kProducerRegs = 40;
  static constexpr uint32_t kNumProducerWarps = kConsumerRegs > 0 ? 4 : 1;
  static constexpr uint32_t kNumWarps = kNumConsumerWarps + kNumProducerWarps;
  static constexpr uint32_t kNumThreads = kNumWarps * 32;
  static constexpr uint32_t kNumConsumerThreads = kNumConsumerWarps * 32;

  static constexpr uint32_t kNumGroups = 2;
  static constexpr uint32_t kGroupThreads = kNumConsumerThreads / kNumGroups;  // 128
  static constexpr uint32_t kVecElems = 8;                                   // 16B = 8 bf16
  static constexpr uint32_t kNumTiles = kDim / kTile;                        // 7
  static constexpr uint32_t kSlicesPerGroup = (kNumTiles + kNumGroups - 1) / kNumGroups;  // 4
  static constexpr uint32_t kAccPerThread = kSlicesPerGroup * kVecElems;     // 32

  static constexpr uint32_t kTmemColsPerGroup = 32;
  static constexpr uint32_t kTmemCols = 2 * kNumGroups * kTmemColsPerGroup;  // 128
  static constexpr uint32_t kConsumerBarId = 1;

  struct Smem {
    uint64_t bar_full[kNumStages];
    uint64_t bar_free[kNumStages];
    float warp_rms[kNumConsumerWarps][kChunkRows];
    float warp_dot[kNumConsumerWarps][kChunkRows];
    float warp_ssq[kNumConsumerWarps];
    uint32_t tmem_base;
    alignas(128) __nv_bfloat16 buf[kNumStages][kChunkRows][kDim];
  };

  static __device__ void forward(const BiAttnResTMAParams& params, Smem* smem) {
#if K3BI_SM100_TMA_TMEM
    const uint32_t tx = threadIdx.x;
    const uint32_t warp_id = tx >> 5;
    const uint32_t lane_id = tx & 31u;
    const bool has_addend = (params.prefix_b != nullptr);
    const bool has_out_norm = (params.ow != nullptr);

    if (warp_id == 0 && lane_id < kNumStages) {
      mbar_init(&smem->bar_full[lane_id], 1);
      mbar_init(&smem->bar_free[lane_id], kNumConsumerThreads);
      fence_mbar_init();
    } else if (warp_id == 1) {
      tcgen05_alloc(to_smem_u32(&smem->tmem_base), kTmemCols);
      tcgen05_relinquish();
    }
    __syncthreads();

    if (warp_id >= kNumConsumerWarps) {
      if constexpr (kConsumerRegs > 0) setmaxnreg_dec<kProducerRegs>();
      if (warp_id == kNumConsumerWarps && elect_one_sync()) {
        uint32_t global_chunks = 0;
        constexpr uint32_t kRowBytes = static_cast<uint32_t>(kDim * sizeof(__nv_bfloat16));
        for (uint32_t token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
          #pragma unroll
          for (uint32_t ci = 0; ci < kNumChunks; ++ci, ++global_chunks) {
            const uint32_t base_row = ci * kChunkRows;
            const uint32_t an = (kNumRows + 1 - base_row) < kChunkRows
                                    ? (kNumRows + 1 - base_row)
                                    : kChunkRows;
            const uint32_t slot = global_chunks % kNumStages;
            const uint32_t phase = (global_chunks / kNumStages) & 1u;
            if (global_chunks >= kNumStages) {
              mbar_wait_parity(&smem->bar_free[slot], phase ^ 1u);
            }
            const bool skip_last = has_addend && (base_row + an == kNumRows + 1);
            const uint32_t tma_rows = skip_last ? (an - 1) : an;
            mbar_arrive_expect_tx(&smem->bar_full[slot], tma_rows * kRowBytes);
            #pragma unroll
            for (uint32_t r = 0; r < an; ++r) {
              if (r >= tma_rows) break;
              const uint32_t row = base_row + r;
              const __nv_bfloat16* src =
                  (row == kNumRows)
                      ? (params.prefix_a + static_cast<int64_t>(token) * kDim)
                      : (params.bank + static_cast<int64_t>(token) * params.stride_bm +
                         static_cast<int64_t>(row) * params.stride_bb);
              cp_async_bulk_1d_load(&smem->buf[slot][r][0], src, kRowBytes, &smem->bar_full[slot]);
            }
          }
        }
      }
    } else {
      if constexpr (kConsumerRegs > 0) setmaxnreg_inc<kConsumerRegs>();
      const uint32_t group = warp_id / (kNumConsumerWarps / kNumGroups);
      const uint32_t tid_in_group = tx % kGroupThreads;
      const uint32_t tmem_cw = smem->tmem_base + group * kTmemColsPerGroup;
      const uint32_t tmem_ow = tmem_cw + kNumGroups * kTmemColsPerGroup;

      {
        float staged[kAccPerThread];
        #pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          const uint32_t tile = si * kNumGroups + group;
          if (tile >= kNumTiles) continue;
          const int64_t vidx = static_cast<int64_t>(tile) * (kTile / kVecElems) + tid_in_group;
          float nw[8], pw[8];
          unpack_bf16x8(reinterpret_cast<const uint4*>(params.norm_w)[vidx], nw);
          unpack_bf16x8(reinterpret_cast<const uint4*>(params.proj_w)[vidx], pw);
          #pragma unroll
          for (uint32_t j = 0; j < kVecElems; ++j) {
            staged[si * kVecElems + j] = nw[j] * pw[j];
          }
        }
        #pragma unroll
        for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
          tcgen05_st_x8(tmem_cw + si * kVecElems,
                        reinterpret_cast<const uint32_t*>(&staged[si * kVecElems]));
        }
        if (has_out_norm) {
          #pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const uint32_t tile = si * kNumGroups + group;
            if (tile >= kNumTiles) continue;
            const int64_t vidx = static_cast<int64_t>(tile) * (kTile / kVecElems) + tid_in_group;
            if (params.ow_is_fp32) {
              const float* wp = reinterpret_cast<const float*>(params.ow) + vidx * 8;
              float4 w0 = reinterpret_cast<const float4*>(wp)[0];
              float4 w1 = reinterpret_cast<const float4*>(wp)[1];
              staged[si * kVecElems + 0] = w0.x; staged[si * kVecElems + 1] = w0.y;
              staged[si * kVecElems + 2] = w0.z; staged[si * kVecElems + 3] = w0.w;
              staged[si * kVecElems + 4] = w1.x; staged[si * kVecElems + 5] = w1.y;
              staged[si * kVecElems + 6] = w1.z; staged[si * kVecElems + 7] = w1.w;
            } else {
              float owv[8];
              unpack_bf16x8(reinterpret_cast<const uint4*>(params.ow)[vidx], owv);
              #pragma unroll
              for (uint32_t j = 0; j < kVecElems; ++j) {
                staged[si * kVecElems + j] = owv[j];
              }
            }
          }
          #pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            tcgen05_st_x8(tmem_ow + si * kVecElems,
                          reinterpret_cast<const uint32_t*>(&staged[si * kVecElems]));
          }
        }
        tcgen05_wait_st();
      }

      uint32_t global_chunks = 0;
      constexpr float kLog2e = 1.44269504088896340736f;
      constexpr float kInvDim = 1.0f / static_cast<float>(kDim);

      for (uint32_t token = blockIdx.x; token < params.num_tokens; token += gridDim.x) {
        float run_max = -FLT_MAX;
        float run_sum = 0.0f;
        float2 acc[kAccPerThread / 2];
        #pragma unroll
        for (uint32_t j = 0; j < kAccPerThread / 2; ++j) acc[j] = make_float2(0.0f, 0.0f);

        #pragma unroll
        for (uint32_t ci = 0; ci < kNumChunks; ++ci, ++global_chunks) {
          const uint32_t base_row = ci * kChunkRows;
          const uint32_t an = (kNumRows + 1 - base_row) < kChunkRows
                                  ? (kNumRows + 1 - base_row)
                                  : kChunkRows;
          const uint32_t slot = global_chunks % kNumStages;
          const uint32_t phase = (global_chunks / kNumStages) & 1u;
          mbar_wait_parity(&smem->bar_full[slot], phase);

          uint4 rows[kSlicesPerGroup][kChunkRows];
          float2 acc_rms2[kChunkRows];
          float2 acc_dot2[kChunkRows];
          #pragma unroll
          for (uint32_t r = 0; r < kChunkRows; ++r) {
            acc_rms2[r] = make_float2(0.0f, 0.0f);
            acc_dot2[r] = make_float2(0.0f, 0.0f);
          }

          const bool chunk_has_prefix = (base_row + an == kNumRows + 1);
          const uint32_t pr = kNumRows - base_row;

          #pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const uint32_t tile = si * kNumGroups + group;
            if (tile >= kNumTiles) continue;
            float q[kVecElems];
            tcgen05_ld_x8(tmem_cw + si * kVecElems, reinterpret_cast<uint32_t*>(q));
            const float2* q2 = reinterpret_cast<const float2*>(q);
            const uint32_t row_vid = tile * (kTile / kVecElems) + tid_in_group;
            const uint32_t offset = row_vid * kVecElems;

            #pragma unroll
            for (uint32_t r = 0; r < an; ++r) {
              if (has_addend && chunk_has_prefix && r == pr) {
                uint4 raw_a = reinterpret_cast<const uint4*>(
                    params.prefix_a + static_cast<int64_t>(token) * kDim)[row_vid];
                uint4 raw_b = reinterpret_cast<const uint4*>(
                    params.prefix_b + static_cast<int64_t>(token) * kDim)[row_vid];
                const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&raw_a);
                const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&raw_b);
                uint32_t packed[4];
                #pragma unroll
                for (uint32_t j = 0; j < 4; ++j) {
                  float2 fa = __bfloat1622float2(ba[j]);
                  float2 fb = __bfloat1622float2(bb[j]);
                  __nv_bfloat162 s = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
                  packed[j] = *reinterpret_cast<uint32_t*>(&s);
                }
                uint4 pvec = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                reinterpret_cast<uint4*>(
                    params.prefix_out + static_cast<int64_t>(token) * kDim)[row_vid] = pvec;
                rows[si][r] = pvec;
              } else {
                rows[si][r] = *reinterpret_cast<const uint4*>(&smem->buf[slot][r][offset]);
              }
            }

            #pragma unroll
            for (uint32_t r = 0; r < an; ++r) {
              const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rows[si][r]);
              #pragma unroll
              for (uint32_t j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc_rms2[r] = fma_f32x2(f, f, acc_rms2[r]);
                acc_dot2[r] = fma_f32x2(f, q2[j], acc_dot2[r]);
              }
            }
          }
          mbar_arrive(&smem->bar_free[slot]);

          if (params.prefix_dst != nullptr && chunk_has_prefix) {
            __nv_bfloat16* dst = params.prefix_dst + static_cast<int64_t>(token) * params.stride_bm;
            #pragma unroll
            for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
              const uint32_t tile = si * kNumGroups + group;
              if (tile >= kNumTiles) continue;
              const uint32_t row_vid = tile * (kTile / kVecElems) + tid_in_group;
              reinterpret_cast<uint4*>(dst)[row_vid] = rows[si][pr];
            }
          }

          float acc_rms[kChunkRows];
          float acc_dot[kChunkRows];
          #pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            acc_rms[r] = warp_sum_fixed(acc_rms2[r].x + acc_rms2[r].y);
            acc_dot[r] = warp_sum_fixed(acc_dot2[r].x + acc_dot2[r].y);
          }
          if (lane_id == 0) {
            #pragma unroll
            for (uint32_t r = 0; r < an; ++r) {
              smem->warp_rms[warp_id][r] = acc_rms[r];
              smem->warp_dot[warp_id][r] = acc_dot[r];
            }
          }
          named_bar_sync(kConsumerBarId, kNumConsumerThreads);

          float lane_logit = 0.0f;
          if (lane_id < an) {
            float total_rms = 0.0f;
            float total_dot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0; w < kNumConsumerWarps; ++w) {
              total_rms += smem->warp_rms[w][lane_id];
              total_dot += smem->warp_dot[w][lane_id];
            }
            lane_logit = total_dot * rsqrtf(total_rms * kInvDim + params.eps);
            if (params.scores_out != nullptr && warp_id == 0) {
              params.scores_out[static_cast<int64_t>(token) * (kNumRows + 1) + base_row + lane_id] =
                  lane_logit;
            }
          }
          float logit[kChunkRows];
          #pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            logit[r] = __shfl_sync(0xffffffffu, lane_logit, r);
          }

          float chunk_max = logit[0];
          #pragma unroll
          for (uint32_t r = 1; r < an; ++r) chunk_max = fmaxf(chunk_max, logit[r]);
          const float new_max = (ci == 0) ? chunk_max : fmaxf(run_max, chunk_max);
          const float correction = (ci == 0) ? 0.0f : exp2f((run_max - new_max) * kLog2e);
          float weight[kChunkRows];
          float weight_sum = 0.0f;
          #pragma unroll
          for (uint32_t r = 0; r < an; ++r) {
            weight[r] = exp2f((logit[r] - new_max) * kLog2e);
            weight_sum += weight[r];
          }
          run_sum = (ci == 0) ? weight_sum : (run_sum * correction + weight_sum);
          run_max = new_max;

          const float2 correction2 = make_float2(correction, correction);
          float2 weight2[kChunkRows];
          #pragma unroll
          for (uint32_t r = 0; r < an; ++r) weight2[r] = make_float2(weight[r], weight[r]);

          #pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const uint32_t tile = si * kNumGroups + group;
            if (tile >= kNumTiles) continue;
            float2 a[4];
            if (ci == 0) {
              #pragma unroll
              for (uint32_t j = 0; j < 4; ++j) a[j] = make_float2(0.0f, 0.0f);
            } else {
              #pragma unroll
              for (uint32_t j = 0; j < 4; ++j) {
                a[j] = mul_f32x2(acc[si * 4 + j], correction2);
              }
            }
            #pragma unroll
            for (uint32_t r = 0; r < an; ++r) {
              const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rows[si][r]);
              #pragma unroll
              for (uint32_t j = 0; j < 4; ++j) {
                a[j] = fma_f32x2(weight2[r], __bfloat1622float2(b2[j]), a[j]);
              }
            }
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) acc[si * 4 + j] = a[j];
          }
        }

        const float inv_sum = 1.0f / run_sum;
        __nv_bfloat16* out_ptr = params.out + static_cast<int64_t>(token) * kDim;

        if (has_out_norm) {
          const float2 inv_sum2 = make_float2(inv_sum, inv_sum);
          float mix_f[kSlicesPerGroup][8];
          float sumsq = 0.0f;
          #pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const uint32_t tile = si * kNumGroups + group;
            if (tile < kNumTiles) {
              #pragma unroll
              for (uint32_t j = 0; j < 4; ++j) {
                float2 outf = mul_f32x2(acc[si * 4 + j], inv_sum2);
                __nv_bfloat162 b = __floats2bfloat162_rn(outf.x, outf.y);
                float2 r = __bfloat1622float2(b);
                mix_f[si][2 * j + 0] = r.x;
                mix_f[si][2 * j + 1] = r.y;
                sumsq += r.x * r.x;
                sumsq += r.y * r.y;
              }
            }
          }
          float ws = warp_sum_fixed(sumsq);
          if (lane_id == 0) smem->warp_ssq[warp_id] = ws;
          named_bar_sync(kConsumerBarId, kNumConsumerThreads);
          if (warp_id == 0) {
            float x = (lane_id < 8) ? smem->warp_ssq[lane_id] : 0.0f;
            x += __shfl_xor_sync(0xffffffffu, x, 1);
            x += __shfl_xor_sync(0xffffffffu, x, 2);
            x += __shfl_xor_sync(0xffffffffu, x, 4);
            if (lane_id == 0) smem->warp_ssq[0] = x;
          }
          named_bar_sync(kConsumerBarId, kNumConsumerThreads);
          const float rrms = 1.0f / sqrtf(smem->warp_ssq[0] / static_cast<float>(kDim) + params.out_eps);

          #pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const uint32_t tile = si * kNumGroups + group;
            if (tile >= kNumTiles) continue;
            float q[kVecElems];
            tcgen05_ld_x8(tmem_ow + si * kVecElems, reinterpret_cast<uint32_t*>(q));
            float outv[8];
            #pragma unroll
            for (uint32_t k = 0; k < 8; ++k) {
              outv[k] = mix_f[si][k] * rrms * q[k];
            }
            const uint32_t row_vid = tile * (kTile / kVecElems) + tid_in_group;
            reinterpret_cast<uint4*>(out_ptr)[row_vid] = pack_bf16x8(outv);
          }
        } else {
          const float2 inv_sum2 = make_float2(inv_sum, inv_sum);
          #pragma unroll
          for (uint32_t si = 0; si < kSlicesPerGroup; ++si) {
            const uint32_t tile = si * kNumGroups + group;
            if (tile >= kNumTiles) continue;
            uint32_t packed[4];
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
              float2 outf = mul_f32x2(acc[si * 4 + j], inv_sum2);
              __nv_bfloat162 b = __floats2bfloat162_rn(outf.x, outf.y);
              packed[j] = *reinterpret_cast<uint32_t*>(&b);
            }
            const uint32_t row_vid = tile * (kTile / kVecElems) + tid_in_group;
            reinterpret_cast<uint4*>(out_ptr)[row_vid] =
                make_uint4(packed[0], packed[1], packed[2], packed[3]);
          }
        }
      }
      named_bar_sync(kConsumerBarId, kNumConsumerThreads);
      if (warp_id == 1) {
        tcgen05_dealloc(smem->tmem_base, kTmemCols);
      }
    }
#endif
  }
};

template <typename Trait, uint32_t kOccupancy>
__global__ void __launch_bounds__(Trait::kNumThreads, kOccupancy)
    bi_attn_res_tma_kernel(const __grid_constant__ BiAttnResTMAParams params) {
  extern __shared__ char smem_raw[];
  Trait::forward(params, reinterpret_cast<typename Trait::Smem*>(smem_raw));
}

template <uint32_t kNvb>
constexpr uint32_t bi_tma_chunk_rows() {
  if constexpr (kNvb == 1) return 2;
  else if constexpr (kNvb == 4 || kNvb == 8) return 5;
  else if constexpr (kNvb == 5) return 3;
  else return 4;
}

template <uint32_t kNvb>
constexpr uint32_t bi_tma_occupancy() {
  return (kNvb == 1) ? 2 : 1;
}

template <uint32_t kNvb>
constexpr uint32_t bi_tma_consumer_regs() {
  return (kNvb == 1) ? 0 : 200;
}

template <uint32_t kNvb>
static void launch_bi_attn_res_tma_nvb(
    const BiAttnResTMAParams& params, int sm_count, cudaStream_t stream) {
  using Trait = BiAttnResTMATrait<
      7168, kNvb, bi_tma_chunk_rows<kNvb>(), bi_tma_consumer_regs<kNvb>()>;
  constexpr uint32_t kOcc = bi_tma_occupancy<kNvb>();
  constexpr size_t kSmem = sizeof(typename Trait::Smem);
  static const bool attr_init = []() {
    cudaFuncSetAttribute(
        bi_attn_res_tma_kernel<Trait, kOcc>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmem));
    return true;
  }();
  (void)attr_init;
  uint32_t max_ctas = static_cast<uint32_t>(sm_count) * kOcc;
  uint32_t grid = (params.num_tokens < max_ctas) ? params.num_tokens : max_ctas;
  bi_attn_res_tma_kernel<Trait, kOcc><<<grid, Trait::kNumThreads, kSmem, stream>>>(params);
}

static void launch_bi_attn_res_tma(
    int nvb, const BiAttnResTMAParams& params, int sm_count, cudaStream_t stream) {
  switch (nvb) {
    case 1: launch_bi_attn_res_tma_nvb<1>(params, sm_count, stream); break;
    case 2: launch_bi_attn_res_tma_nvb<2>(params, sm_count, stream); break;
    case 3: launch_bi_attn_res_tma_nvb<3>(params, sm_count, stream); break;
    case 4: launch_bi_attn_res_tma_nvb<4>(params, sm_count, stream); break;
    case 5: launch_bi_attn_res_tma_nvb<5>(params, sm_count, stream); break;
    case 6: launch_bi_attn_res_tma_nvb<6>(params, sm_count, stream); break;
    case 7: launch_bi_attn_res_tma_nvb<7>(params, sm_count, stream); break;
    case 8: launch_bi_attn_res_tma_nvb<8>(params, sm_count, stream); break;
    case 9: launch_bi_attn_res_tma_nvb<9>(params, sm_count, stream); break;
    case 10: launch_bi_attn_res_tma_nvb<10>(params, sm_count, stream); break;
    case 11: launch_bi_attn_res_tma_nvb<11>(params, sm_count, stream); break;
    case 12: launch_bi_attn_res_tma_nvb<12>(params, sm_count, stream); break;
    case 13: launch_bi_attn_res_tma_nvb<13>(params, sm_count, stream); break;
    case 14: launch_bi_attn_res_tma_nvb<14>(params, sm_count, stream); break;
    case 15: launch_bi_attn_res_tma_nvb<15>(params, sm_count, stream); break;
    case 16: launch_bi_attn_res_tma_nvb<16>(params, sm_count, stream); break;
    default: break;
  }
}

// ---------------------------------------------------------------------------
// 2. Single-Kernel Fused AttnRes: optional (prefix_a + prefix_b), optional bank write,
//    on-the-fly cw = norm_w * proj_w, score -> softmax -> mix -> optional fused out_norm!
//    Guaranteed EXACT 0.0 match with unfused bi_attn_res_aggregate + bi_rmsnorm!
// ---------------------------------------------------------------------------
constexpr int MAX_ATTN_RES_ROWS = 32;

template <bool HAS_ADDEND, bool WRITE_BANK, bool HAS_OUT_NORM, bool OUT_W_IS_FP32>
__global__ void bi_attn_res_fused_kernel(
    const __nv_bfloat16* __restrict__ prefix_a,     // [T, H]
    const __nv_bfloat16* __restrict__ prefix_b,     // [T, H] (if HAS_ADDEND)
    __nv_bfloat16* __restrict__ prefix_out,         // [T, H] (if HAS_ADDEND)
    __nv_bfloat16* __restrict__ bank,               // [T, NB, H] (writable if WRITE_BANK)
    const __nv_bfloat16* __restrict__ norm_w,       // [H]
    const __nv_bfloat16* __restrict__ proj_w,       // [H]
    const void* __restrict__ out_norm_w,            // [H] (if HAS_OUT_NORM)
    __nv_bfloat16* __restrict__ out,                // [T, H]
    float* __restrict__ scores_out,                 // [T, nvb+1] (optional, for autograd)
    int nvb,
    int64_t stride_bm,
    int64_t stride_bb,
    int64_t H,
    float eps,
    float out_eps) {
  int64_t t = static_cast<int64_t>(blockIdx.x);
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  int nvec = static_cast<int>(H >> 3);  // H % 8 == 0 and H <= 8192 (fast path: 7168 -> 896 vecs -> <=4 iters/thread)

  // Ping-pong shared reduction buffer: 2 buffers x 8 slots x 8 warps = 512 B.
  // Allows 1 __syncthreads() per 4 bank rows (zero hazard between warp-0 read and warps 1..7 next-buf write)!
  __shared__ float smem[2][8][8];
  __shared__ float s_scores[MAX_ATTN_RES_ROWS];
  __shared__ float s_probs[MAX_ATTN_RES_ROWS];

  const __nv_bfloat16* pa_row = prefix_a + t * H;
  __nv_bfloat16* bank_t = bank + t * stride_bm;

  // Step 0: Load/compute prefix row into registers (and optionally write prefix_out + bank[:, nvb, :])
  // Also precompute cw = norm_w * proj_w in registers (reused across all nvb+1 score passes!)
  float p_reg[4][8];
  float cw_reg[4][8];
  float p_sumsq = 0.0f;
  float p_dot = 0.0f;

  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int vidx = tid + iter * 256;
    if (vidx < nvec) {
      float va[8];
      unpack_bf16x8(reinterpret_cast<const uint4*>(pa_row)[vidx], va);
      if constexpr (HAS_ADDEND) {
        float vb[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(prefix_b + t * H)[vidx], vb);
        float sumv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) sumv[k] = va[k] + vb[k];
        uint4 p_packed = pack_bf16x8(sumv);
        reinterpret_cast<uint4*>(prefix_out + t * H)[vidx] = p_packed;
        if constexpr (WRITE_BANK) {
          reinterpret_cast<uint4*>(bank_t + static_cast<int64_t>(nvb) * stride_bb)[vidx] = p_packed;
        }
        // Unpack rounded BF16 prefix so subsequent ops match unfused prefix = a + b to 0.0!
        unpack_bf16x8(p_packed, p_reg[iter]);
      } else {
        if constexpr (WRITE_BANK) {
          reinterpret_cast<uint4*>(bank_t + static_cast<int64_t>(nvb) * stride_bb)[vidx] =
              reinterpret_cast<const uint4*>(pa_row)[vidx];
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) p_reg[iter][k] = va[k];
      }

      float nw[8], pw[8];
      unpack_bf16x8(reinterpret_cast<const uint4*>(norm_w)[vidx], nw);
      unpack_bf16x8(reinterpret_cast<const uint4*>(proj_w)[vidx], pw);
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        float c = nw[k] * pw[k];
        cw_reg[iter][k] = c;
        p_sumsq += p_reg[iter][k] * p_reg[iter][k];
        p_dot += p_reg[iter][k] * c;
      }
    }
  }

  // Score for prefix row (j == nvb) using smem[1] (1 barrier, exact same 8-warp binary tree!)
  {
    float ws_sq = warp_sum_fixed(p_sumsq);
    float ws_dot = warp_sum_fixed(p_dot);
    if (lane == 0) {
      smem[1][0][warp] = ws_sq;
      smem[1][1][warp] = ws_dot;
    }
    __syncthreads();
    if (warp == 0) {
      float x = (lane < 8) ? smem[1][0][lane] : ((lane < 16) ? smem[1][1][lane - 8] : 0.0f);
      x += __shfl_xor_sync(0xffffffffu, x, 1);
      x += __shfl_xor_sync(0xffffffffu, x, 2);
      x += __shfl_xor_sync(0xffffffffu, x, 4);
      float tot_dot = __shfl_down_sync(0xffffffffu, x, 8);
      if (lane == 0) {
        float sc = tot_dot / sqrtf(x / static_cast<float>(H) + eps);
        s_scores[nvb] = sc;
        if (scores_out != nullptr) scores_out[t * (nvb + 1) + nvb] = sc;
      }
    }
  }

  // Score for bank rows j = 0 .. nvb - 1 in batches of 4 rows (4x MLP, 1 barrier per 4 rows!)
  int buf_idx = 0;
  int j = 0;
  for (; j + 3 < nvb; j += 4) {
    const __nv_bfloat16* b0 = bank_t + static_cast<int64_t>(j + 0) * stride_bb;
    const __nv_bfloat16* b1 = bank_t + static_cast<int64_t>(j + 1) * stride_bb;
    const __nv_bfloat16* b2 = bank_t + static_cast<int64_t>(j + 2) * stride_bb;
    const __nv_bfloat16* b3 = bank_t + static_cast<int64_t>(j + 3) * stride_bb;
    float sq0 = 0.0f, dt0 = 0.0f;
    float sq1 = 0.0f, dt1 = 0.0f;
    float sq2 = 0.0f, dt2 = 0.0f;
    float sq3 = 0.0f, dt3 = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        // Issue all 4 bank row loads concurrently
        uint4 r0 = reinterpret_cast<const uint4*>(b0)[vidx];
        uint4 r1 = reinterpret_cast<const uint4*>(b1)[vidx];
        uint4 r2 = reinterpret_cast<const uint4*>(b2)[vidx];
        uint4 r3 = reinterpret_cast<const uint4*>(b3)[vidx];
        float v0[8], v1[8], v2[8], v3[8];
        unpack_bf16x8(r0, v0);
        unpack_bf16x8(r1, v1);
        unpack_bf16x8(r2, v2);
        unpack_bf16x8(r3, v3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float c = cw_reg[iter][k];
          sq0 += v0[k] * v0[k]; dt0 += v0[k] * c;
          sq1 += v1[k] * v1[k]; dt1 += v1[k] * c;
          sq2 += v2[k] * v2[k]; dt2 += v2[k] * c;
          sq3 += v3[k] * v3[k]; dt3 += v3[k] * c;
        }
      }
    }

    float w_sq0 = warp_sum_fixed(sq0), w_dt0 = warp_sum_fixed(dt0);
    float w_sq1 = warp_sum_fixed(sq1), w_dt1 = warp_sum_fixed(dt1);
    float w_sq2 = warp_sum_fixed(sq2), w_dt2 = warp_sum_fixed(dt2);
    float w_sq3 = warp_sum_fixed(sq3), w_dt3 = warp_sum_fixed(dt3);
    if (lane == 0) {
      smem[buf_idx][0][warp] = w_sq0;
      smem[buf_idx][1][warp] = w_dt0;
      smem[buf_idx][2][warp] = w_sq1;
      smem[buf_idx][3][warp] = w_dt1;
      smem[buf_idx][4][warp] = w_sq2;
      smem[buf_idx][5][warp] = w_dt2;
      smem[buf_idx][6][warp] = w_sq3;
      smem[buf_idx][7][warp] = w_dt3;
    }
    __syncthreads();
    if (warp == 0) {
      // Pass 0: rows j+0 (lanes 0..15) and j+1 (lanes 16..31)
      int grp = lane >> 3;  // 0..3 -> smem slot 0..3
      float x0 = smem[buf_idx][grp][lane & 7];
      x0 += __shfl_xor_sync(0xffffffffu, x0, 1);
      x0 += __shfl_xor_sync(0xffffffffu, x0, 2);
      x0 += __shfl_xor_sync(0xffffffffu, x0, 4);
      float d0 = __shfl_down_sync(0xffffffffu, x0, 8);
      if (lane == 0 || lane == 16) {
        int ridx = j + (lane >> 4);
        float sc = d0 / sqrtf(x0 / static_cast<float>(H) + eps);
        s_scores[ridx] = sc;
        if (scores_out != nullptr) scores_out[t * (nvb + 1) + ridx] = sc;
      }
      // Pass 1: rows j+2 (lanes 0..15) and j+3 (lanes 16..31)
      float x1 = smem[buf_idx][grp + 4][lane & 7];
      x1 += __shfl_xor_sync(0xffffffffu, x1, 1);
      x1 += __shfl_xor_sync(0xffffffffu, x1, 2);
      x1 += __shfl_xor_sync(0xffffffffu, x1, 4);
      float d1 = __shfl_down_sync(0xffffffffu, x1, 8);
      if (lane == 0 || lane == 16) {
        int ridx = j + 2 + (lane >> 4);
        float sc = d1 / sqrtf(x1 / static_cast<float>(H) + eps);
        s_scores[ridx] = sc;
        if (scores_out != nullptr) scores_out[t * (nvb + 1) + ridx] = sc;
      }
    }
    buf_idx ^= 1;
  }

  // Remainder bank rows (0..3 rows)
  for (; j < nvb; ++j) {
    const __nv_bfloat16* bj_row = bank_t + static_cast<int64_t>(j) * stride_bb;
    float sumsq = 0.0f;
    float dot = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        float v[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(bj_row)[vidx], v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          sumsq += v[k] * v[k];
          dot += v[k] * cw_reg[iter][k];
        }
      }
    }
    float ws_sq = warp_sum_fixed(sumsq);
    float ws_dot = warp_sum_fixed(dot);
    if (lane == 0) {
      smem[buf_idx][0][warp] = ws_sq;
      smem[buf_idx][1][warp] = ws_dot;
    }
    __syncthreads();
    if (warp == 0) {
      float x = (lane < 8) ? smem[buf_idx][0][lane] : ((lane < 16) ? smem[buf_idx][1][lane - 8] : 0.0f);
      x += __shfl_xor_sync(0xffffffffu, x, 1);
      x += __shfl_xor_sync(0xffffffffu, x, 2);
      x += __shfl_xor_sync(0xffffffffu, x, 4);
      float tot_dot = __shfl_down_sync(0xffffffffu, x, 8);
      if (lane == 0) {
        float sc = tot_dot / sqrtf(x / static_cast<float>(H) + eps);
        s_scores[j] = sc;
        if (scores_out != nullptr) scores_out[t * (nvb + 1) + j] = sc;
      }
    }
    buf_idx ^= 1;
  }
  __syncthreads();

  // Exact FP32 softmax over nvb + 1 scores (thread 0, <= 32 rows -> ~20 ns!)
  if (tid == 0) {
    float m = s_scores[0];
    for (int jj = 1; jj <= nvb; ++jj) m = fmaxf(m, s_scores[jj]);
    float s = 0.0f;
    for (int jj = 0; jj <= nvb; ++jj) {
      float e = expf(s_scores[jj] - m);
      s_probs[jj] = e;
      s += e;
    }
    for (int jj = 0; jj <= nvb; ++jj) {
      s_probs[jj] /= s;
    }
  }
  __syncthreads();

  // Weighted sum in EXACT fixed order j = 0 .. nvb (4-row unrolled loads for 4x MLP, exact sequential FMA!)
  float acc[4][8];
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[iter][k] = 0.0f;
  }

  int jm = 0;
  for (; jm + 3 < nvb; jm += 4) {
    float p0 = s_probs[jm + 0];
    float p1 = s_probs[jm + 1];
    float p2 = s_probs[jm + 2];
    float p3 = s_probs[jm + 3];
    const __nv_bfloat16* b0 = bank_t + static_cast<int64_t>(jm + 0) * stride_bb;
    const __nv_bfloat16* b1 = bank_t + static_cast<int64_t>(jm + 1) * stride_bb;
    const __nv_bfloat16* b2 = bank_t + static_cast<int64_t>(jm + 2) * stride_bb;
    const __nv_bfloat16* b3 = bank_t + static_cast<int64_t>(jm + 3) * stride_bb;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        uint4 r0 = reinterpret_cast<const uint4*>(b0)[vidx];
        uint4 r1 = reinterpret_cast<const uint4*>(b1)[vidx];
        uint4 r2 = reinterpret_cast<const uint4*>(b2)[vidx];
        uint4 r3 = reinterpret_cast<const uint4*>(b3)[vidx];
        float v0[8], v1[8], v2[8], v3[8];
        unpack_bf16x8(r0, v0);
        unpack_bf16x8(r1, v1);
        unpack_bf16x8(r2, v2);
        unpack_bf16x8(r3, v3);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc[iter][k] += p0 * v0[k];
          acc[iter][k] += p1 * v1[k];
          acc[iter][k] += p2 * v2[k];
          acc[iter][k] += p3 * v3[k];
        }
      }
    }
  }
  for (; jm < nvb; ++jm) {
    float pj = s_probs[jm];
    const __nv_bfloat16* bj_row = bank_t + static_cast<int64_t>(jm) * stride_bb;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        float v[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(bj_row)[vidx], v);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc[iter][k] += pj * v[k];
        }
      }
    }
  }
  {
    float pn = s_probs[nvb];
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          acc[iter][k] += pn * p_reg[iter][k];
        }
      }
    }
  }

  __nv_bfloat16* out_row = out + t * H;
  if constexpr (!HAS_OUT_NORM) {
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        reinterpret_cast<uint4*>(out_row)[vidx] = pack_bf16x8(acc[iter]);
      }
    }
  } else {
    // Round mixed to BF16 then apply exact same fixed-tree RMSNorm as bi_rmsnorm_fast_kernel!
    // Guarantees EXACT 0.0 bitwise identity with bi_rmsnorm(bi_attn_res_aggregate(...))!
    float mix_f[4][8];
    float out_sumsq = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        uint4 mp = pack_bf16x8(acc[iter]);
        unpack_bf16x8(mp, mix_f[iter]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          out_sumsq += mix_f[iter][k] * mix_f[iter][k];
        }
      }
    }
    float total_sq = block_sum_256(out_sumsq, smem[0][0]);
    float rrms = 1.0f / sqrtf(total_sq / static_cast<float>(H) + out_eps);

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      int vidx = tid + iter * 256;
      if (vidx < nvec) {
        float ow[8];
        if constexpr (OUT_W_IS_FP32) {
          const float* wp = reinterpret_cast<const float*>(out_norm_w) + vidx * 8;
          float4 w0 = reinterpret_cast<const float4*>(wp)[0];
          float4 w1 = reinterpret_cast<const float4*>(wp)[1];
          ow[0] = w0.x; ow[1] = w0.y; ow[2] = w0.z; ow[3] = w0.w;
          ow[4] = w1.x; ow[5] = w1.y; ow[6] = w1.z; ow[7] = w1.w;
        } else {
          unpack_bf16x8(reinterpret_cast<const uint4*>(out_norm_w)[vidx], ow);
        }
        float outv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          outv[k] = mix_f[iter][k] * rrms * ow[k];
        }
        reinterpret_cast<uint4*>(out_row)[vidx] = pack_bf16x8(outv);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3a. 5x Faster Deterministic 8-bit Radix Top-K Router for E=896, top_k=16
//     Bit-exact 0.0 identical to bi_moe_router_topk_fast_kernel AND optionally emits
//     ascending-expert-id (sorted_ids, sorted_weights, leaf_owners) in the same pass!
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t make_router_ord(float c) {
  if (isnan(c)) return 0u;
  uint32_t u = __float_as_uint(c);
  uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
  return (u ^ mask) + 1u;
}

template <bool EMIT_SORTED>
__device__ __forceinline__ void write_router_top16(
    int64_t row, int lane, int32_t id, float score,
    float* weights, int32_t* ids, int32_t* sorted_ids,
    float* sorted_weights, int32_t* leaf_owners,
    int num_local_experts, int ep_world_size, bool renormalize, float scale) {
  constexpr unsigned mask = 0xffffu;
  float sum = 0.f;
  if (renormalize) {
    #pragma unroll
    for (int i = 0; i < 16; ++i) sum += __shfl_sync(mask, score, i);
  }
  float weight = (renormalize ? score / (sum + 1e-20f) : score) * scale;
  const int64_t index = row * 16 + lane;
  weights[index] = weight;
  ids[index] = id;
  if constexpr (EMIT_SORTED) {
    #pragma unroll
    for (int size = 2; size <= 16; size <<= 1) {
      const bool asc = (lane & size) == 0;
      #pragma unroll
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        const int32_t peer_id = __shfl_xor_sync(mask, id, stride);
        const float peer_weight = __shfl_xor_sync(mask, weight, stride);
        const bool hi = (lane & stride) != 0;
        if ((asc != hi) ? peer_id < id : peer_id > id) {
          id = peer_id;
          weight = peer_weight;
        }
      }
    }
    sorted_ids[index] = id;
    sorted_weights[index] = weight;
    leaf_owners[index] = ep_world_size <= 1 ? 0 : id / num_local_experts;
  }
}

template <bool HAS_BIAS>
__global__ void bi_route_block_sort_896_16_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    float* __restrict__ weights, int32_t* __restrict__ ids,
    int32_t* __restrict__ sorted_ids, float* __restrict__ sorted_weights,
    int32_t* __restrict__ leaf_owners, int num_local_experts, int ep_world_size,
    bool renormalize, float scale) {
  struct Route {
    float score;
    int id;
  };
  using Sort = cub::BlockRadixSort<uint32_t, 256, 4, Route>;
  __shared__ typename Sort::TempStorage storage;
  const int64_t row = blockIdx.x;
  const int lane = threadIdx.x;
  uint32_t keys[4];
  Route routes[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int id = lane * 4 + i;
    float score = 0.f;
    uint32_t key = 0;
    if (id < 896) {
      score = 1.f / (1.f + expf(-logits[row * 896 + id]));
      key = make_router_ord(HAS_BIAS ? score + bias[id] : score);
    }
    keys[i] = key;
    routes[i] = {score, id};
  }
  // CUB's stable sort preserves smaller expert IDs on ties. Padding follows
  // every real expert in blocked input order, including for all-NaN choice scores.
  Sort(storage).SortDescendingBlockedToStriped(keys, routes);
  if (lane < 16) {
    write_router_top16<true>(row, lane, routes[0].id, routes[0].score, weights, ids,
                            sorted_ids, sorted_weights, leaf_owners,
                            num_local_experts, ep_world_size, renormalize, scale);
  }
}

template <bool HAS_BIAS, bool EMIT_SORTED>
__global__ void __launch_bounds__(224) bi_route_radix_896_16_kernel(
    const float* __restrict__ logits,       // [M, 896] fp32
    const float* __restrict__ bias,         // [896] fp32 (if HAS_BIAS)
    float* __restrict__ topk_weights,       // [M, 16] fp32
    int32_t* __restrict__ topk_ids,         // [M, 16] int32
    int32_t* __restrict__ sorted_ids,       // [M, 16] int32 (if EMIT_SORTED)
    float* __restrict__ sorted_weights,     // [M, 16] fp32  (if EMIT_SORTED)
    int32_t* __restrict__ leaf_owners,      // [M, 16] int32 (if EMIT_SORTED)
    int num_local_experts,
    int ep_world_size,
    bool renormalize,
    float rsf) {
  constexpr int kE = 896;
  constexpr int kTopK = 16;
  const int64_t bx = static_cast<int64_t>(blockIdx.x);
  const int tx = threadIdx.x;
  const float* row = logits + bx * kE;

  float sig[4];
  uint32_t ord[4];
  int eid[4];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    int e = tx + r * 224;
    eid[r] = e;
    float s = 1.0f / (1.0f + expf(-row[e]));
    sig[r] = s;
    float c = HAS_BIAS ? (s + bias[e]) : s;
    ord[r] = make_router_ord(c);
  }

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_gt_cnt;
  __shared__ uint32_t s_eq_cnt;
  __shared__ uint64_t s_gt_keys[kTopK];
  __shared__ float s_gt_scores[kTopK];
  __shared__ uint64_t s_eq_keys[kE];
  __shared__ float s_eq_scores[kE];

  if (tx == 0) {
    s_prefix = 0u;
    s_rem = kTopK;
  }
  __syncthreads();

  // 4-pass 8-bit MSB radix descent to locate the exact 16th-largest ord value
  #pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const uint32_t pmask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
    const uint32_t pref = s_prefix;
    const uint32_t rem = s_rem;

    if (tx < 256) s_hist[tx] = 0u;
    if (tx + 224 < 256) s_hist[tx + 224] = 0u;
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      if ((ord[r] & pmask) == pref) {
        uint32_t bucket = (ord[r] >> shift) & 0xffu;
        atomicAdd(&s_hist[bucket], 1u);
      }
    }
    __syncthreads();

    if (tx == 0) {
      uint32_t acc = 0u;
      for (int b = 255; b >= 0; --b) {
        uint32_t c = s_hist[b];
        if (acc + c >= rem) {
          s_prefix = pref | (static_cast<uint32_t>(b) << shift);
          s_rem = rem - acc;
          break;
        }
        acc += c;
      }
    }
    __syncthreads();
  }

  const uint32_t thresh = s_prefix;
  if (tx == 0) {
    s_gt_cnt = 0u;
    s_eq_cnt = 0u;
  }
  __syncthreads();

  #pragma unroll
  for (int r = 0; r < 4; ++r) {
    if (ord[r] > thresh) {
      uint32_t slot = atomicAdd(&s_gt_cnt, 1u);
      s_gt_keys[slot] = (static_cast<uint64_t>(ord[r]) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(eid[r]));
      s_gt_scores[slot] = sig[r];
    } else if (ord[r] == thresh) {
      uint32_t slot = atomicAdd(&s_eq_cnt, 1u);
      s_eq_keys[slot] = (static_cast<uint64_t>(ord[r]) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(eid[r]));
      s_eq_scores[slot] = sig[r];
    }
  }
  __syncthreads();

  // Warp 0 completes deterministic tie-broken top-16 selection & descending key sort
  if (tx < kTopK) {
    const uint32_t gt_n = s_gt_cnt;
    const uint32_t eq_n = s_eq_cnt;
    const uint32_t need_eq = kTopK - gt_n;

    uint64_t my_k = 0ULL;
    float my_s = 0.0f;
    if (tx < static_cast<int>(gt_n)) {
      my_k = s_gt_keys[tx];
      my_s = s_gt_scores[tx];
    } else {
      // Pick the (tx - gt_n)-th smallest eid (largest key) among equal-ord entries
      int rank_in_eq = tx - static_cast<int>(gt_n);
      // Small deterministic selection for ties (eq_n is almost always 1..4)
      uint64_t best_k = 0ULL;
      float best_s = 0.0f;
      if (eq_n <= kTopK) {
        // Count how many eq entries have strictly larger key
        for (uint32_t i = 0; i < eq_n; ++i) {
          uint64_t ki = s_eq_keys[i];
          int higher = 0;
          for (uint32_t j = 0; j < eq_n; ++j) {
            if (s_eq_keys[j] > ki) ++higher;
          }
          if (higher == rank_in_eq) {
            best_k = ki;
            best_s = s_eq_scores[i];
            break;
          }
        }
      } else {
        // Fallback for pathological all-equal logits (e.g. zeros): smallest eids are 0..need_eq-1
        uint32_t best_e = 0xffffffffu;
        for (uint32_t i = 0; i < eq_n; ++i) {
          uint32_t ei = ~static_cast<uint32_t>(s_eq_keys[i] & 0xffffffffULL);
          int smaller = 0;
          for (uint32_t j = 0; j < eq_n; ++j) {
            uint32_t ej = ~static_cast<uint32_t>(s_eq_keys[j] & 0xffffffffULL);
            if (ej < ei) ++smaller;
          }
          if (smaller == rank_in_eq && ei < best_e) {
            best_e = ei;
            best_k = s_eq_keys[i];
            best_s = s_eq_scores[i];
          }
        }
      }
      my_k = best_k;
      my_s = best_s;
    }

    // 16-lane descending bitonic sort by uint64_t key (exact match to iterative argmax!)
    constexpr unsigned M16 = 0xffffu;
    #pragma unroll
    for (int sz = 2; sz <= kTopK; sz <<= 1) {
      bool dir = ((tx & sz) == 0);  // descending for sz==16
      #pragma unroll
      for (int st = sz >> 1; st > 0; st >>= 1) {
        uint64_t pk = __shfl_xor_sync(M16, my_k, st);
        float ps = __shfl_xor_sync(M16, my_s, st);
        bool is_hi = ((tx & st) != 0);
        // For descending: lower lane wants LARGER key; for ascending: lower lane wants SMALLER key
        bool swap = dir ? (is_hi ? (pk < my_k) : (pk > my_k))
                        : (is_hi ? (pk > my_k) : (pk < my_k));
        if (swap) { my_k = pk; my_s = ps; }
      }
    }

    const int32_t my_id = static_cast<int32_t>(~static_cast<uint32_t>(my_k & 0xffffffffULL));
    write_router_top16<EMIT_SORTED>(bx, tx, my_id, my_s, topk_weights, topk_ids,
                                   sorted_ids, sorted_weights, leaf_owners,
                                   num_local_experts, ep_world_size, renormalize, rsf);
  }
}

// ---------------------------------------------------------------------------
// 3. Fused Deterministic MoE Router Post-GEMM: sigmoid + bias + tie-broken topk + renorm + scale
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool is_better(float v_a, int idx_a, float v_b, int idx_b, int E) {
  if (idx_a >= E) return false;
  if (idx_b >= E) return true;
  bool na = isnan(v_a);
  bool nb = isnan(v_b);
  if (na != nb) return !na;
  if (na && nb) return idx_a < idx_b;
  return (v_a > v_b) || (v_a == v_b && idx_a < idx_b);
}

// Pack (float score, int idx) into a single sortable uint64_t key:
// - Higher finite/inf score -> higher key
// - Ties broken by smaller idx -> higher (~idx)
// - NaN sorts below -inf (upper 32 bits == 0), still deterministic by smaller idx
// - Sentinel 0ULL is strictly below all valid experts (since ~e >= 0xfffff800 for e < 2048 -> key > 0)
__device__ __forceinline__ uint64_t make_router_key(float c, int e) {
  uint32_t ord;
  if (isnan(c)) {
    ord = 0u;
  } else {
    uint32_t u = __float_as_uint(c);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    ord = (u ^ mask) + 1u;  // +inf -> 0xff800001 (no overflow), -inf -> 0x00800000
  }
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(e));
}

// Ultra-fast 256-thread (8-warp) register-only uint64_t top-k kernel for E <= 1024 (4 regs/thread, 0 spills!)
template <bool HAS_BIAS>
__global__ void bi_moe_router_topk_fast_kernel(
    const float* __restrict__ logits,       // [M, E] fp32
    const float* __restrict__ bias,         // [E] fp32 (if HAS_BIAS)
    float* __restrict__ topk_weights,       // [M, top_k] fp32
    int32_t* __restrict__ topk_ids,         // [M, top_k] int32
    int E,
    int top_k,
    bool renormalize,
    float rsf) {
  int64_t t = static_cast<int64_t>(blockIdx.x);
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  const float* row = logits + t * E;
  uint64_t k0 = 0ULL, k1 = 0ULL, k2 = 0ULL, k3 = 0ULL;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

  int e0 = tid;
  if (e0 < E) {
    s0 = 1.0f / (1.0f + expf(-row[e0]));
    k0 = make_router_key(HAS_BIAS ? (s0 + bias[e0]) : s0, e0);
  }
  int e1 = tid + 256;
  if (e1 < E) {
    s1 = 1.0f / (1.0f + expf(-row[e1]));
    k1 = make_router_key(HAS_BIAS ? (s1 + bias[e1]) : s1, e1);
  }
  int e2 = tid + 512;
  if (e2 < E) {
    s2 = 1.0f / (1.0f + expf(-row[e2]));
    k2 = make_router_key(HAS_BIAS ? (s2 + bias[e2]) : s2, e2);
  }
  int e3 = tid + 768;
  if (e3 < E) {
    s3 = 1.0f / (1.0f + expf(-row[e3]));
    k3 = make_router_key(HAS_BIAS ? (s3 + bias[e3]) : s3, e3);
  }

  __shared__ uint64_t smem_key[8];
  __shared__ float smem_score[8];
  __shared__ float sel_w[32];
  __shared__ int32_t sel_id[32];

  constexpr unsigned FULL = 0xffffffffu;
  for (int k = 0; k < top_k; ++k) {
    // 4-way register max (3 instructions, zero branches!)
    uint64_t bk = k0; float bs = s0;
    if (k1 > bk) { bk = k1; bs = s1; }
    if (k2 > bk) { bk = k2; bs = s2; }
    if (k3 > bk) { bk = k3; bs = s3; }

    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      uint64_t pk = __shfl_xor_sync(FULL, bk, offset);
      float ps = __shfl_xor_sync(FULL, bs, offset);
      if (pk > bk) { bk = pk; bs = ps; }
    }
    if (lane == 0) {
      smem_key[warp] = bk;
      smem_score[warp] = bs;
    }
    __syncthreads();

    if (warp == 0) {
      uint64_t wk = (lane < 8) ? smem_key[lane] : 0ULL;
      float ws = (lane < 8) ? smem_score[lane] : 0.0f;
      #pragma unroll
      for (int offset = 4; offset >= 1; offset >>= 1) {
        uint64_t pk = __shfl_xor_sync(0xffu, wk, offset);
        float ps = __shfl_xor_sync(0xffu, ws, offset);
        if (pk > wk) { wk = pk; ws = ps; }
      }
      if (lane == 0) {
        int32_t wid = static_cast<int32_t>(~static_cast<uint32_t>(wk & 0xffffffffULL));
        sel_id[k] = wid;
        sel_w[k] = ws;
        smem_key[0] = wk;
      }
    }
    __syncthreads();

    uint64_t win_k = smem_key[0];
    if (k0 == win_k) k0 = 0ULL;
    if (k1 == win_k) k1 = 0ULL;
    if (k2 == win_k) k2 = 0ULL;
    if (k3 == win_k) k3 = 0ULL;
  }

  // Exact left-to-right denom sum and coalesced write
  if (warp == 0 && lane < top_k) {
    float denom = 1.0f;
    if (renormalize) {
      float s = 0.0f;
      for (int k = 0; k < top_k; ++k) s += sel_w[k];
      denom = s + 1e-20f;
    }
    float w = renormalize ? (sel_w[lane] / denom) : sel_w[lane];
    topk_weights[t * top_k + lane] = w * rsf;
    topk_ids[t * top_k + lane] = sel_id[lane];
  }
}

template <bool HAS_BIAS>
__global__ void bi_moe_router_topk_kernel(
    const float* __restrict__ logits,       // [M, E] fp32
    const float* __restrict__ bias,         // [E] fp32 (if HAS_BIAS)
    float* __restrict__ topk_weights,       // [M, top_k] fp32
    int32_t* __restrict__ topk_ids,         // [M, top_k] int32
    int E,
    int top_k,
    bool renormalize,
    float rsf) {
  int64_t t = static_cast<int64_t>(blockIdx.x);
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;

  // Supports E <= 2048 (8 elems/thread with 256 threads); Kimi-K3 has E = 896 (4 elems/thread)
  float s_loc[8];
  float c_loc[8];
  int idx_loc[8];
  int n_loc = 0;

  const float* row = logits + t * E;
  for (int e = tid; e < E; e += 256) {
    float lg = row[e];
    float s = 1.0f / (1.0f + expf(-lg));
    float c = HAS_BIAS ? (s + bias[e]) : s;
    s_loc[n_loc] = s;
    c_loc[n_loc] = c;
    idx_loc[n_loc] = e;
    n_loc++;
  }

  __shared__ float smem_val[8];
  __shared__ int smem_idx[8];
  __shared__ float smem_score[8];
  __shared__ float sel_w[32];
  __shared__ int32_t sel_id[32];

  constexpr unsigned FULL = 0xffffffffu;
  for (int k = 0; k < top_k; ++k) {
    float best_v = -INFINITY;
    int best_i = E;
    float best_s = 0.0f;
    for (int j = 0; j < n_loc; ++j) {
      if (is_better(c_loc[j], idx_loc[j], best_v, best_i, E)) {
        best_v = c_loc[j];
        best_i = idx_loc[j];
        best_s = s_loc[j];
      }
    }
    // Warp argmax (deterministic tie-break: smaller idx wins)
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
      float pv = __shfl_xor_sync(FULL, best_v, offset);
      int pi = __shfl_xor_sync(FULL, best_i, offset);
      float ps = __shfl_xor_sync(FULL, best_s, offset);
      if (is_better(pv, pi, best_v, best_i, E)) {
        best_v = pv;
        best_i = pi;
        best_s = ps;
      }
    }
    if (lane == 0) {
      smem_val[warp] = best_v;
      smem_idx[warp] = best_i;
      smem_score[warp] = best_s;
    }
    __syncthreads();

    if (warp == 0) {
      float wv = (lane < 8) ? smem_val[lane] : -INFINITY;
      int wi = (lane < 8) ? smem_idx[lane] : E;
      float ws = (lane < 8) ? smem_score[lane] : 0.0f;
      #pragma unroll
      for (int offset = 4; offset >= 1; offset >>= 1) {
        float pv = __shfl_xor_sync(0xffu, wv, offset);
        int pi = __shfl_xor_sync(0xffu, wi, offset);
        float ps = __shfl_xor_sync(0xffu, ws, offset);
        if (is_better(pv, pi, wv, wi, E)) {
          wv = pv;
          wi = pi;
          ws = ps;
        }
      }
      if (lane == 0) {
        sel_id[k] = wi;
        sel_w[k] = ws;
        smem_idx[0] = wi;
      }
    }
    __syncthreads();

    int winner = smem_idx[0];
    for (int j = 0; j < n_loc; ++j) {
      if (idx_loc[j] == winner) {
        idx_loc[j] = E;
      }
    }
  }

  // Exact left-to-right denom sum and write [M, top_k]
  if (tid == 0) {
    float denom = 1.0f;
    if (renormalize) {
      float s = 0.0f;
      for (int k = 0; k < top_k; ++k) s += sel_w[k];
      denom = s + 1e-20f;
    }
    for (int k = 0; k < top_k; ++k) {
      float w = renormalize ? (sel_w[k] / denom) : sel_w[k];
      topk_weights[t * top_k + k] = w * rsf;
      topk_ids[t * top_k + k] = sel_id[k];
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Fused Exact Left-to-Right BF16 3-Way Add: ((a + b) + c)
// ---------------------------------------------------------------------------
__global__ void bi_add3_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ c,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (idx + 7 < numel) {
    float fa[8], fb[8], fc[8], fo[8];
    unpack_bf16x8(reinterpret_cast<const uint4*>(a + idx)[0], fa);
    unpack_bf16x8(reinterpret_cast<const uint4*>(b + idx)[0], fb);
    unpack_bf16x8(reinterpret_cast<const uint4*>(c + idx)[0], fc);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      // Exact BF16 rounding between (a + b) and + c so bit-identical to (a + b) + c!
      float ab = __bfloat162float(__float2bfloat16_rn(fa[k] + fb[k]));
      fo[k] = ab + fc[k];
    }
    reinterpret_cast<uint4*>(out + idx)[0] = pack_bf16x8(fo);
  } else {
    for (int64_t i = idx; i < numel && i < idx + 8; ++i) {
      float ab = __bfloat162float(__float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i])));
      out[i] = __float2bfloat16_rn(ab + __bfloat162float(c[i]));
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Fast Warp-Per-Row Gated RMSNorm (KDA o_norm, D = 128)
// ---------------------------------------------------------------------------
template <bool IS_SIGMOID, bool W_IS_FP32>
__global__ void bi_rmsnorm_gated_128_kernel(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_void,
    const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ y,
    int64_t B,
    int64_t H,
    int64_t stride_xb,
    int64_t stride_xh,
    int64_t stride_gb,
    int64_t stride_gh,
    float eps) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
  int64_t M = B * H;
  if (row >= M) return;

  int64_t bi = row / H;
  int64_t hi = row - bi * H;
  // Each lane owns 4 contiguous elements (32 * 4 = 128) -> 1 uint2 load!
  uint2 xraw = reinterpret_cast<const uint2*>(x + bi * stride_xb + hi * stride_xh)[lane];
  uint2 graw = reinterpret_cast<const uint2*>(g + bi * stride_gb + hi * stride_gh)[lane];
  __nv_bfloat162 xb0 = *reinterpret_cast<__nv_bfloat162*>(&xraw.x);
  __nv_bfloat162 xb1 = *reinterpret_cast<__nv_bfloat162*>(&xraw.y);
  __nv_bfloat162 gb0 = *reinterpret_cast<__nv_bfloat162*>(&graw.x);
  __nv_bfloat162 gb1 = *reinterpret_cast<__nv_bfloat162*>(&graw.y);
  float2 xf0 = __bfloat1622float2(xb0);
  float2 xf1 = __bfloat1622float2(xb1);
  float2 gf0 = __bfloat1622float2(gb0);
  float2 gf1 = __bfloat1622float2(gb1);

  float sumsq = xf0.x * xf0.x + xf0.y * xf0.y + xf1.x * xf1.x + xf1.y * xf1.y;
  float tot = warp_sum_fixed(sumsq);
  float rrms = 1.0f / sqrtf(tot / 128.0f + eps);

  float w0, w1, w2, w3;
  if constexpr (W_IS_FP32) {
    float4 wf = reinterpret_cast<const float4*>(w_void)[lane];
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    uint2 wraw = reinterpret_cast<const uint2*>(w_void)[lane];
    float2 wf0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wraw.x));
    float2 wf1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wraw.y));
    w0 = wf0.x; w1 = wf0.y; w2 = wf1.x; w3 = wf1.y;
  }

  auto gate_fn = [](float gv) -> float {
    float s = 1.0f / (1.0f + expf(-gv));
    return IS_SIGMOID ? s : (gv * s);
  };
  float o0 = xf0.x * rrms * w0 * gate_fn(gf0.x);
  float o1 = xf0.y * rrms * w1 * gate_fn(gf0.y);
  float o2 = xf1.x * rrms * w2 * gate_fn(gf1.x);
  float o3 = xf1.y * rrms * w3 * gate_fn(gf1.y);
  __nv_bfloat162 ob0 = __floats2bfloat162_rn(o0, o1);
  __nv_bfloat162 ob1 = __floats2bfloat162_rn(o2, o3);
  reinterpret_cast<uint2*>(y + row * 128)[lane] =
      make_uint2(*reinterpret_cast<uint32_t*>(&ob0), *reinterpret_cast<uint32_t*>(&ob1));
}

// ---------------------------------------------------------------------------
// C++ Entry Points
// ---------------------------------------------------------------------------

torch::Tensor bi_rmsnorm_cuda(
    const torch::Tensor& x2d,
    const torch::Tensor& weight,
    double eps) {
  TORCH_CHECK(x2d.is_cuda() && weight.is_cuda(), "must be CUDA");
  TORCH_CHECK(x2d.dtype() == torch::kBFloat16, "x2d must be bf16");
  c10::cuda::CUDAGuard guard(x2d.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x2d.device().index()).stream();

  int64_t M = x2d.size(0);
  int64_t D = x2d.size(1);
  auto xc = x2d.contiguous();
  auto wc = weight.contiguous();
  auto y = torch::empty_like(xc);
  if (M == 0) return y;

  if (wc.dtype() == torch::kFloat32) {
    bi_rmsnorm_fast_kernel<true><<<static_cast<int>(M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
        wc.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        D, static_cast<float>(eps));
  } else {
    auto wb = wc.to(torch::kBFloat16).contiguous();
    bi_rmsnorm_fast_kernel<false><<<static_cast<int>(M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
        wb.data_ptr<at::BFloat16>(),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        D, static_cast<float>(eps));
  }
  return y;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bi_attn_res_fused_cuda(
    const torch::Tensor& prefix_a,
    const c10::optional<torch::Tensor>& prefix_b_opt,
    torch::Tensor& bank,
    int64_t nvb,
    const torch::Tensor& norm_w,
    const torch::Tensor& proj_w,
    const c10::optional<torch::Tensor>& out_norm_w_opt,
    double eps,
    double out_eps,
    bool write_bank_row,
    bool return_scores) {
  TORCH_CHECK(prefix_a.is_cuda() && prefix_a.dtype() == torch::kBFloat16, "prefix_a must be CUDA bf16");
  int64_t T = prefix_a.size(0);
  int64_t H = prefix_a.size(1);
  TORCH_CHECK((H & 7) == 0 && H <= 8192, "H must be multiple of 8 and <= 8192");
  TORCH_CHECK(nvb >= 0 && nvb < MAX_ATTN_RES_ROWS, "nvb out of range");

  c10::cuda::CUDAGuard guard(prefix_a.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(prefix_a.device().index()).stream();

  auto pa = prefix_a.contiguous();
  bool has_addend = prefix_b_opt.has_value();
  torch::Tensor pb;
  torch::Tensor p_out;
  if (has_addend) {
    pb = prefix_b_opt->contiguous();
    p_out = torch::empty_like(pa);
  } else {
    p_out = pa;
  }
  auto out = torch::empty_like(pa);
  auto scores = return_scores
                    ? torch::empty({T, nvb + 1}, pa.options().dtype(torch::kFloat32))
                    : torch::empty({0}, pa.options().dtype(torch::kFloat32));
  if (T == 0) {
    return {out, p_out, scores};
  }

  auto nw = norm_w.to(torch::kBFloat16).contiguous();
  auto pw = proj_w.reshape({H}).to(torch::kBFloat16).contiguous();
  bool has_out_norm = out_norm_w_opt.has_value();
  torch::Tensor ow;
  bool ow_fp32 = false;
  if (has_out_norm) {
    ow = out_norm_w_opt->contiguous();
    ow_fp32 = (ow.dtype() == torch::kFloat32);
    if (!ow_fp32 && ow.dtype() != torch::kBFloat16) {
      ow = ow.to(torch::kBFloat16).contiguous();
    }
  }

  __nv_bfloat16* bank_ptr = (nvb > 0 || write_bank_row)
                                ? reinterpret_cast<__nv_bfloat16*>(bank.data_ptr<at::BFloat16>())
                                : reinterpret_cast<__nv_bfloat16*>(pa.data_ptr<at::BFloat16>());
  int64_t stride_bm = (nvb > 0 || write_bank_row) ? bank.stride(0) : 0;
  int64_t stride_bb = (nvb > 0 || write_bank_row) ? bank.stride(1) : 0;
  float* scores_ptr = return_scores ? scores.data_ptr<float>() : nullptr;

  // SM100+ warp-specialized TMA + TMEM fast path (single-pass online softmax, fixed chunk_rows per nvb -> 0.0 BI!)
  static int cached_cc_major[16] = {0};
  static int cached_sm_count[16] = {0};
  int dev_id = prefix_a.device().index();
  if (dev_id >= 0 && dev_id < 16 && cached_sm_count[dev_id] == 0) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev_id);
    cached_cc_major[dev_id] = prop.major;
    cached_sm_count[dev_id] = prop.multiProcessorCount;
  }
  int cc_maj = (dev_id >= 0 && dev_id < 16) ? cached_cc_major[dev_id] : 0;
  int sm_cnt = (dev_id >= 0 && dev_id < 16) ? cached_sm_count[dev_id] : 0;
  static const bool enable_tma = []() {
    const char* env = getenv("K3BI_ATTN_RES_TMA");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();

  if (enable_tma && cc_maj >= 10 && cc_maj != 12 && H == 7168 && nvb >= 1 && nvb <= 16 &&
      (stride_bm & 7) == 0 && (stride_bb & 7) == 0) {
    BiAttnResTMAParams tma_params{
        reinterpret_cast<const __nv_bfloat16*>(pa.data_ptr<at::BFloat16>()),
        has_addend ? reinterpret_cast<const __nv_bfloat16*>(pb.data_ptr<at::BFloat16>()) : nullptr,
        has_addend ? reinterpret_cast<__nv_bfloat16*>(p_out.data_ptr<at::BFloat16>()) : nullptr,
        bank_ptr,
        write_bank_row ? (bank_ptr + static_cast<int64_t>(nvb) * stride_bb) : nullptr,
        reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr<at::BFloat16>()),
        has_out_norm ? ow.data_ptr() : nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        scores_ptr,
        stride_bm,
        stride_bb,
        static_cast<float>(eps),
        static_cast<float>(out_eps),
        static_cast<uint32_t>(T),
        ow_fp32 ? 1u : 0u,
    };
    launch_bi_attn_res_tma(static_cast<int>(nvb), tma_params, sm_cnt, stream);
    return {out, p_out, scores};
  }

  auto launch = [&](auto has_add_tag, auto write_b_tag, auto has_on_tag, auto ow_f32_tag) {
    bi_attn_res_fused_kernel<
        decltype(has_add_tag)::value,
        decltype(write_b_tag)::value,
        decltype(has_on_tag)::value,
        decltype(ow_f32_tag)::value><<<static_cast<int>(T), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(pa.data_ptr<at::BFloat16>()),
        has_addend ? reinterpret_cast<const __nv_bfloat16*>(pb.data_ptr<at::BFloat16>()) : nullptr,
        has_addend ? reinterpret_cast<__nv_bfloat16*>(p_out.data_ptr<at::BFloat16>()) : nullptr,
        bank_ptr,
        reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr<at::BFloat16>()),
        has_out_norm ? ow.data_ptr() : nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        scores_ptr,
        static_cast<int>(nvb),
        stride_bm,
        stride_bb,
        H,
        static_cast<float>(eps),
        static_cast<float>(out_eps));
  };

  auto dispatch_ow = [&](auto a, auto w, auto o) {
    if (ow_fp32) launch(a, w, o, std::true_type{});
    else launch(a, w, o, std::false_type{});
  };
  auto dispatch_on = [&](auto a, auto w) {
    if (has_out_norm) dispatch_ow(a, w, std::true_type{});
    else dispatch_ow(a, w, std::false_type{});
  };
  auto dispatch_wb = [&](auto a) {
    if (write_bank_row) dispatch_on(a, std::true_type{});
    else dispatch_on(a, std::false_type{});
  };
  if (has_addend) dispatch_wb(std::true_type{});
  else dispatch_wb(std::false_type{});

  return {out, p_out, scores};
}

std::tuple<torch::Tensor, torch::Tensor> bi_moe_router_topk_cuda(
    const torch::Tensor& logits,
    const c10::optional<torch::Tensor>& bias_opt,
    int64_t top_k,
    bool renormalize,
    double routed_scaling_factor) {
  TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32, "logits must be CUDA fp32");
  int64_t M = logits.size(0);
  int64_t E = logits.size(1);
  TORCH_CHECK(E <= 2048 && top_k <= 32, "router topk supports E <= 2048, top_k <= 32");

  c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index()).stream();

  auto lc = logits.contiguous();
  auto tw = torch::empty({M, top_k}, lc.options().dtype(torch::kFloat32));
  auto ti = torch::empty({M, top_k}, lc.options().dtype(torch::kInt32));
  if (M == 0) return {tw, ti};

  if (E == 896 && top_k == 16) {
    if (bias_opt.has_value()) {
      auto bc = bias_opt->to(torch::kFloat32).contiguous();
      bi_route_radix_896_16_kernel<true, false><<<static_cast<int>(M), 224, 0, stream>>>(
          lc.data_ptr<float>(), bc.data_ptr<float>(),
          tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
          nullptr, nullptr, nullptr, 0, 1,
          renormalize, static_cast<float>(routed_scaling_factor));
    } else {
      bi_route_radix_896_16_kernel<false, false><<<static_cast<int>(M), 224, 0, stream>>>(
          lc.data_ptr<float>(), nullptr,
          tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
          nullptr, nullptr, nullptr, 0, 1,
          renormalize, static_cast<float>(routed_scaling_factor));
    }
    return {tw, ti};
  }

  if (E <= 1024) {
    if (bias_opt.has_value()) {
      auto bc = bias_opt->to(torch::kFloat32).contiguous();
      bi_moe_router_topk_fast_kernel<true><<<static_cast<int>(M), 256, 0, stream>>>(
          lc.data_ptr<float>(), bc.data_ptr<float>(),
          tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
          static_cast<int>(E), static_cast<int>(top_k), renormalize,
          static_cast<float>(routed_scaling_factor));
    } else {
      bi_moe_router_topk_fast_kernel<false><<<static_cast<int>(M), 256, 0, stream>>>(
          lc.data_ptr<float>(), nullptr,
          tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
          static_cast<int>(E), static_cast<int>(top_k), renormalize,
          static_cast<float>(routed_scaling_factor));
    }
  } else if (bias_opt.has_value()) {
    auto bc = bias_opt->to(torch::kFloat32).contiguous();
    bi_moe_router_topk_kernel<true><<<static_cast<int>(M), 256, 0, stream>>>(
        lc.data_ptr<float>(), bc.data_ptr<float>(),
        tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
        static_cast<int>(E), static_cast<int>(top_k), renormalize,
        static_cast<float>(routed_scaling_factor));
  } else {
    bi_moe_router_topk_kernel<false><<<static_cast<int>(M), 256, 0, stream>>>(
        lc.data_ptr<float>(), nullptr,
        tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
        static_cast<int>(E), static_cast<int>(top_k), renormalize,
        static_cast<float>(routed_scaling_factor));
  }
  return {tw, ti};
}

torch::Tensor bi_add3_bf16_cuda(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& c) {
  TORCH_CHECK(a.is_cuda() && a.dtype() == torch::kBFloat16, "a must be CUDA bf16");
  c10::cuda::CUDAGuard guard(a.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.device().index()).stream();
  auto ac = a.contiguous();
  auto bc = b.contiguous();
  auto cc = c.contiguous();
  auto out = torch::empty_like(ac);
  int64_t numel = ac.numel();
  if (numel == 0) return out;
  int threads = 256;
  int blocks = static_cast<int>(((numel + 7) / 8 + threads - 1) / threads);
  bi_add3_bf16_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(cc.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      numel);
  return out;
}

torch::Tensor bi_rmsnorm_gated_128_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& gate,
    double eps,
    bool is_sigmoid) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.size(-1) == 128);
  TORCH_CHECK(gate.is_cuda() && gate.dtype() == torch::kBFloat16 && gate.sizes() == x.sizes());
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "x and gate must be 2D [M, 128] or 3D [B, H, 128]");
  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();

  int64_t B, H, stride_xb, stride_xh, stride_gb, stride_gh;
  torch::Tensor xc, gc;
  if (x.dim() == 2) {
    B = x.size(0);
    H = 1;
    xc = (x.stride(1) == 1 && (x.stride(0) & 3) == 0) ? x : x.contiguous();
    gc = (gate.stride(1) == 1 && (gate.stride(0) & 3) == 0) ? gate : gate.contiguous();
    stride_xb = xc.stride(0);
    stride_xh = 128;
    stride_gb = gc.stride(0);
    stride_gh = 128;
  } else {
    B = x.size(0);
    H = x.size(1);
    xc = (x.stride(2) == 1 && (x.stride(1) & 3) == 0 && (x.stride(0) & 3) == 0) ? x : x.contiguous();
    gc = (gate.stride(2) == 1 && (gate.stride(1) & 3) == 0 && (gate.stride(0) & 3) == 0)
             ? gate
             : gate.contiguous();
    stride_xb = xc.stride(0);
    stride_xh = xc.stride(1);
    stride_gb = gc.stride(0);
    stride_gh = gc.stride(1);
  }
  auto wc = weight.is_contiguous() ? weight : weight.contiguous();
  auto y = torch::empty(x.sizes(), x.options());
  int64_t M = B * H;
  if (M == 0) return y;

  int blocks = static_cast<int>((M + 3) / 4);
  bool w_fp32 = (wc.dtype() == torch::kFloat32);
  auto launch = [&](auto sig_tag, auto wf_tag) {
    bi_rmsnorm_gated_128_kernel<decltype(sig_tag)::value, decltype(wf_tag)::value>
        <<<blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
            wc.data_ptr(),
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            B, H, stride_xb, stride_xh, stride_gb, stride_gh, static_cast<float>(eps));
  };
  if (is_sigmoid) {
    if (w_fp32) launch(std::true_type{}, std::true_type{});
    else {
      if (wc.dtype() != torch::kBFloat16) wc = wc.to(torch::kBFloat16).contiguous();
      launch(std::true_type{}, std::false_type{});
    }
  } else {
    if (w_fp32) launch(std::false_type{}, std::true_type{});
    else {
      if (wc.dtype() != torch::kBFloat16) wc = wc.to(torch::kBFloat16).contiguous();
      launch(std::false_type{}, std::false_type{});
    }
  }
  return y;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
bi_moe_router_topk_sorted_cuda(
    const torch::Tensor& logits,
    const c10::optional<torch::Tensor>& bias_opt,
    int64_t num_local_experts,
    int64_t ep_world_size,
    bool renormalize,
    double routed_scaling_factor) {
  TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32, "logits must be CUDA fp32");
  int64_t M = logits.size(0);
  int64_t E = logits.size(1);
  TORCH_CHECK(E == 896, "bi_moe_router_topk_sorted requires E == 896");

  c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index()).stream();

  auto lc = logits.contiguous();
  auto f32_opt = lc.options().dtype(torch::kFloat32);
  auto i32_opt = lc.options().dtype(torch::kInt32);
  auto tw = torch::empty({M, 16}, f32_opt);
  auto ti = torch::empty({M, 16}, i32_opt);
  auto s_ids = torch::empty({M, 16}, i32_opt);
  auto s_w = torch::empty({M, 16}, f32_opt);
  auto owners = torch::empty({M, 16}, i32_opt);
  if (M == 0) return {tw, ti, s_ids, s_w, owners};

  const char* block_sort = std::getenv("K3BI_ROUTER_BLOCK_SORT");
  if (M <= 16 && !(block_sort && block_sort[0] == '0' && block_sort[1] == '\0')) {
    auto launch = [&](auto has_bias, const float* bias) {
      bi_route_block_sort_896_16_kernel<decltype(has_bias)::value><<<M, 256, 0, stream>>>(
          lc.data_ptr<float>(), bias, tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
          s_ids.data_ptr<int32_t>(), s_w.data_ptr<float>(), owners.data_ptr<int32_t>(),
          num_local_experts, ep_world_size, renormalize, routed_scaling_factor);
    };
    if (bias_opt.has_value()) {
      auto bc = bias_opt->to(torch::kFloat32).contiguous();
      launch(std::true_type{}, bc.data_ptr<float>());
    } else {
      launch(std::false_type{}, nullptr);
    }
    return {tw, ti, s_ids, s_w, owners};
  }

  if (bias_opt.has_value()) {
    auto bc = bias_opt->to(torch::kFloat32).contiguous();
    bi_route_radix_896_16_kernel<true, true><<<static_cast<int>(M), 224, 0, stream>>>(
        lc.data_ptr<float>(), bc.data_ptr<float>(),
        tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
        s_ids.data_ptr<int32_t>(), s_w.data_ptr<float>(), owners.data_ptr<int32_t>(),
        static_cast<int>(num_local_experts), static_cast<int>(ep_world_size),
        renormalize, static_cast<float>(routed_scaling_factor));
  } else {
    bi_route_radix_896_16_kernel<false, true><<<static_cast<int>(M), 224, 0, stream>>>(
        lc.data_ptr<float>(), nullptr,
        tw.data_ptr<float>(), ti.data_ptr<int32_t>(),
        s_ids.data_ptr<int32_t>(), s_w.data_ptr<float>(), owners.data_ptr<int32_t>(),
        static_cast<int>(num_local_experts), static_cast<int>(ep_world_size),
        renormalize, static_cast<float>(routed_scaling_factor));
  }
  return {tw, ti, s_ids, s_w, owners};
}

__global__ void bi_mul_sigmoid_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ out,
    int64_t numel) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
  if (idx + 7 < numel) {
    uint4 vx = reinterpret_cast<const uint4*>(x + idx)[0];
    uint4 vg = reinterpret_cast<const uint4*>(g + idx)[0];
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&vx);
    const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&vg);
    uint32_t res[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fx = __bfloat1622float2(bx[i]);
      float2 fg = __bfloat1622float2(bg[i]);
      float sx = fx.x * (1.0f / (1.0f + expf(-fg.x)));
      float sy = fx.y * (1.0f / (1.0f + expf(-fg.y)));
      __nv_bfloat162 o = __floats2bfloat162_rn(sx, sy);
      res[i] = *reinterpret_cast<uint32_t*>(&o);
    }
    reinterpret_cast<uint4*>(out + idx)[0] = make_uint4(res[0], res[1], res[2], res[3]);
  } else {
    for (int64_t i = idx; i < numel && i < idx + 8; ++i) {
      float fx = __bfloat162float(x[i]);
      float fg = __bfloat162float(g[i]);
      out[i] = __float2bfloat16_rn(fx * (1.0f / (1.0f + expf(-fg))));
    }
  }
}

torch::Tensor bi_mul_sigmoid_bf16_cuda(const torch::Tensor& x, const torch::Tensor& gate) {
  TORCH_CHECK(x.is_cuda() && gate.is_cuda() && x.dtype() == torch::kBFloat16 &&
              gate.dtype() == torch::kBFloat16 && x.sizes() == gate.sizes());
  c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
  auto xc = x.contiguous();
  auto gc = gate.contiguous();
  auto out = torch::empty_like(xc);
  int64_t numel = xc.numel();
  if (numel == 0) return out;
  int threads = 256;
  int blocks = static_cast<int>(((numel + 7) / 8 + threads - 1) / threads);
  bi_mul_sigmoid_bf16_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      numel);
  return out;
}

}  // namespace k3bi

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("bi_rmsnorm", &k3bi::bi_rmsnorm_cuda, "Fast fixed-tree vectorized CUDA RMSNorm");
  m.def("bi_attn_res_fused", &k3bi::bi_attn_res_fused_cuda, "Single-kernel fused AttnRes + optional add/bank-write/out-norm");
  m.def("bi_moe_router_topk", &k3bi::bi_moe_router_topk_cuda, "Fused deterministic MoE router sigmoid + bias + topk + renorm");
  m.def("bi_moe_router_topk_sorted", &k3bi::bi_moe_router_topk_sorted_cuda, "Fused radix topk + sorted MoE routing metadata");
  m.def("bi_add3_bf16", &k3bi::bi_add3_bf16_cuda, "Exact left-to-right BF16 3-way add");
  m.def("bi_mul_sigmoid_bf16", &k3bi::bi_mul_sigmoid_bf16_cuda, "Bit-exact fused BF16 x * sigmoid(gate)");
  m.def("bi_rmsnorm_gated_128", &k3bi::bi_rmsnorm_gated_128_cuda, "Fast warp-per-row gated RMSNorm (D=128)");
}
