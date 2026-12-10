#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <math.h>
#include <stdint.h>

namespace k3bi {

constexpr int BT = 16;
constexpr int HEAD_DIM = 128;
constexpr int BV = 8;          // 8 warps = 256 threads per block, 16 blocks per (seq, head)
constexpr int NUM_BV_BLOCKS = HEAD_DIM / BV;  // 16

__device__ __forceinline__ float warp_sum_fixed(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  return v;
}

__device__ __forceinline__ float dot4_fixed(
    float a0, float a1, float a2, float a3,
    float b0, float b1, float b2, float b3) {
  float p0 = a0 * b0 + a1 * b1;
  float p1 = a2 * b2 + a3 * b3;
  return warp_sum_fixed(p0 + p1);
}

__device__ __forceinline__ float sigmoidf_exact(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float kda_gate_val(
    float a_val, float dt_val, float eA, float lower_bound, bool use_lower_bound) {
  float x = a_val + dt_val;
  if (use_lower_bound) {
    return lower_bound * sigmoidf_exact(eA * x);
  }
  float sp = (x > 20.0f) ? x : log1pf(expf(x));
  return -eA * sp;
}

// Unified single-token step inside a BT=16 chunk.
// Executed identically by prefill_varlen and decode_slots -> 0.0 ULP mismatch!
__device__ __forceinline__ void kda_cfbi_step_token(
    int64_t tok_idx,
    int h,
    int H,
    int warp,
    int lane,
    int v,
    int d0,
    int& p,
    float& s0,
    float& s1,
    float& s2,
    float& s3,
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ dt_bias_h,
    float eA,
    float scale,
    float lower_bound,
    bool use_lower_bound,
    __nv_bfloat16* __restrict__ out_ptr,
    float (*smem_k)[HEAD_DIM],
    float (*smem_G)[HEAD_DIM],
    float* smem_q,
    float* smem_A,
    float* smem_M,
    float (*smem_u)[BT],
    float* smem_beta) {
  const int64_t qkv_base = (tok_idx * H + h) * HEAD_DIM;

  // 1. Warp-parallel preprocessing of token tok_idx into shared memory
  if (warp == 0) {
    float k0 = __bfloat162float(k_ptr[qkv_base + d0 + 0]);
    float k1 = __bfloat162float(k_ptr[qkv_base + d0 + 1]);
    float k2 = __bfloat162float(k_ptr[qkv_base + d0 + 2]);
    float k3 = __bfloat162float(k_ptr[qkv_base + d0 + 3]);
    float sq = dot4_fixed(k0, k1, k2, k3, k0, k1, k2, k3);
    float inv = rsqrtf(sq + 1e-6f);
    smem_k[p][d0 + 0] = k0 * inv;
    smem_k[p][d0 + 1] = k1 * inv;
    smem_k[p][d0 + 2] = k2 * inv;
    smem_k[p][d0 + 3] = k3 * inv;
  } else if (warp == 1) {
    float q0 = __bfloat162float(q_ptr[qkv_base + d0 + 0]);
    float q1 = __bfloat162float(q_ptr[qkv_base + d0 + 1]);
    float q2 = __bfloat162float(q_ptr[qkv_base + d0 + 2]);
    float q3 = __bfloat162float(q_ptr[qkv_base + d0 + 3]);
    float sq = dot4_fixed(q0, q1, q2, q3, q0, q1, q2, q3);
    float inv = rsqrtf(sq + 1e-6f) * scale;
    smem_q[d0 + 0] = q0 * inv;
    smem_q[d0 + 1] = q1 * inv;
    smem_q[d0 + 2] = q2 * inv;
    smem_q[d0 + 3] = q3 * inv;
  } else if (warp == 2) {
    float a0 = __bfloat162float(a_ptr[qkv_base + d0 + 0]);
    float a1 = __bfloat162float(a_ptr[qkv_base + d0 + 1]);
    float a2 = __bfloat162float(a_ptr[qkv_base + d0 + 2]);
    float a3 = __bfloat162float(a_ptr[qkv_base + d0 + 3]);
    float dt0 = dt_bias_h[d0 + 0];
    float dt1 = dt_bias_h[d0 + 1];
    float dt2 = dt_bias_h[d0 + 2];
    float dt3 = dt_bias_h[d0 + 3];
    float g0 = kda_gate_val(a0, dt0, eA, lower_bound, use_lower_bound);
    float g1 = kda_gate_val(a1, dt1, eA, lower_bound, use_lower_bound);
    float g2 = kda_gate_val(a2, dt2, eA, lower_bound, use_lower_bound);
    float g3 = kda_gate_val(a3, dt3, eA, lower_bound, use_lower_bound);
    float prev0 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 0];
    float prev1 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 1];
    float prev2 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 2];
    float prev3 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 3];
    smem_G[p][d0 + 0] = prev0 + g0;
    smem_G[p][d0 + 1] = prev1 + g1;
    smem_G[p][d0 + 2] = prev2 + g2;
    smem_G[p][d0 + 3] = prev3 + g3;
  } else if (warp == 3 && lane == 0) {
    float b_val = __bfloat162float(b_ptr[tok_idx * H + h]);
    *smem_beta = sigmoidf_exact(b_val);
  }
  __syncthreads();

  // 2. Compute intra-chunk inner products A[j] (j < p) and M[j] (j <= p) across 8 warps
  float kp0 = smem_k[p][d0 + 0];
  float kp1 = smem_k[p][d0 + 1];
  float kp2 = smem_k[p][d0 + 2];
  float kp3 = smem_k[p][d0 + 3];
  float qp0 = smem_q[d0 + 0];
  float qp1 = smem_q[d0 + 1];
  float qp2 = smem_q[d0 + 2];
  float qp3 = smem_q[d0 + 3];
  float Gp0 = smem_G[p][d0 + 0];
  float Gp1 = smem_G[p][d0 + 1];
  float Gp2 = smem_G[p][d0 + 2];
  float Gp3 = smem_G[p][d0 + 3];

  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    int j = warp + pass * BV;
    if (j <= p) {
      float kj0 = smem_k[j][d0 + 0];
      float kj1 = smem_k[j][d0 + 1];
      float kj2 = smem_k[j][d0 + 2];
      float kj3 = smem_k[j][d0 + 3];
      float d0e = expf(Gp0 - smem_G[j][d0 + 0]);
      float d1e = expf(Gp1 - smem_G[j][d0 + 1]);
      float d2e = expf(Gp2 - smem_G[j][d0 + 2]);
      float d3e = expf(Gp3 - smem_G[j][d0 + 3]);
      if (j < p) {
        float a_val = dot4_fixed(kj0 * d0e, kj1 * d1e, kj2 * d2e, kj3 * d3e, kp0, kp1, kp2, kp3);
        if (lane == 0) smem_A[j] = a_val;
      }
      float m_val = dot4_fixed(kj0 * d0e, kj1 * d1e, kj2 * d2e, kj3 * d3e, qp0, qp1, qp2, qp3);
      if (lane == 0) smem_M[j] = m_val;
    }
  }
  __syncthreads();

  // 3. Every warp computes u_p[v] and o_p[v] for its assigned row v
  float eGp0 = expf(Gp0);
  float eGp1 = expf(Gp1);
  float eGp2 = expf(Gp2);
  float eGp3 = expf(Gp3);

  float sk = dot4_fixed(s0, s1, s2, s3, kp0 * eGp0, kp1 * eGp1, kp2 * eGp2, kp3 * eGp3);
  float corr = sk;
  for (int j = 0; j < p; ++j) {
    corr += smem_A[j] * smem_u[warp][j];
  }
  float v_val = __bfloat162float(v_ptr[qkv_base + v]);
  float u_val = (*smem_beta) * (v_val - corr);
  if (lane == 0) {
    smem_u[warp][p] = u_val;
  }

  float sq = dot4_fixed(s0, s1, s2, s3, qp0 * eGp0, qp1 * eGp1, qp2 * eGp2, qp3 * eGp3);
  float out_val = sq;
  for (int j = 0; j < p; ++j) {
    out_val += smem_M[j] * smem_u[warp][j];
  }
  out_val += smem_M[p] * u_val;
  if (lane == 0) {
    out_ptr[qkv_base + v] = __float2bfloat16_rn(out_val);
  }
  __syncthreads();

  // 4. Commit completed BT=16 chunk to S in fixed left-to-right order j = 0..15
  if (p == BT - 1) {
    float ns0 = s0 * eGp0;
    float ns1 = s1 * eGp1;
    float ns2 = s2 * eGp2;
    float ns3 = s3 * eGp3;
    #pragma unroll
    for (int j = 0; j < BT; ++j) {
      float uj = smem_u[warp][j];
      ns0 += uj * (smem_k[j][d0 + 0] * expf(Gp0 - smem_G[j][d0 + 0]));
      ns1 += uj * (smem_k[j][d0 + 1] * expf(Gp1 - smem_G[j][d0 + 1]));
      ns2 += uj * (smem_k[j][d0 + 2] * expf(Gp2 - smem_G[j][d0 + 2]));
      ns3 += uj * (smem_k[j][d0 + 3] * expf(Gp3 - smem_G[j][d0 + 3]));
    }
    s0 = ns0;
    s1 = ns1;
    s2 = ns2;
    s3 = ns3;
    p = 0;
  } else {
    p += 1;
  }
  __syncthreads();
}

constexpr int KDA_LANES = HEAD_DIM / 4;

struct KdaPreparedChunk {
  float4 key[BT][KDA_LANES];
  float4 query[BT][KDA_LANES];
  float4 commit_key[BT][KDA_LANES];
  float4 decay[KDA_LANES];
  float a[BT][BT];
  float m[BT][BT];
  float beta[BT];
  int64_t start;
};

// Two complete recurrence chunks cannot start in the same absolute BT-token tile:
// their starts are at least BT apart, even across a packed sequence boundary.
__device__ int64_t complete_chunk_start(
    int64_t tile_start, int batch, int h, int heads,
    const int32_t* cu, const int32_t* slots, const uint8_t* history,
    const int32_t* p_buf) {
  int lo = 0, hi = batch;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (cu[mid + 1] <= tile_start) lo = mid + 1;
    else hi = mid;
  }
  for (int seq = lo; seq < batch && cu[seq] < tile_start + BT; ++seq) {
    const int64_t begin = cu[seq], end = cu[seq + 1];
    if (end - begin < BT) continue;
    const int64_t slot = slots ? slots[seq] : -1;
    const int p = slot >= 0 && (!history || history[seq])
        ? p_buf[(slot * heads + h) * NUM_BV_BLOCKS] & 31
        : 0;
    int64_t start = begin + ((BT - p) % BT);
    if (start < tile_start) start += ((tile_start - start + BT - 1) / BT) * BT;
    if (start < tile_start + BT && start + BT <= end) return start;
  }
  return -1;
}

__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* ptr) {
  return make_float4(__bfloat162float(ptr[0]), __bfloat162float(ptr[1]),
                     __bfloat162float(ptr[2]), __bfloat162float(ptr[3]));
}

__device__ __forceinline__ float4 scale4(float4 a, float b) {
  return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}

__device__ __forceinline__ float4 mul4(float4 a, float4 b) {
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return dot4_fixed(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
}

__global__ void kda_cfbi_prepare_chunks_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* gate, const __nv_bfloat16* beta,
    const float* a_log, const float* dt_bias, const int32_t* cu,
    const int32_t* slots, const uint8_t* history, const int32_t* p_buf,
    int batch, int heads, int first_head, float scale, float lower_bound,
    bool use_lower_bound, KdaPreparedChunk* prepared) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = first_head + blockIdx.y;
  KdaPreparedChunk& dst = prepared[static_cast<int64_t>(blockIdx.x) * gridDim.y + blockIdx.y];
  __shared__ int64_t start;
  if (tid == 0) {
    start = complete_chunk_start(static_cast<int64_t>(blockIdx.x) * BT,
                                 batch, h, heads, cu, slots, history, p_buf);
    dst.start = start;
  }
  __syncthreads();
  if (start < 0) return;

  __shared__ float4 keys[BT][KDA_LANES];
  __shared__ float4 queries[BT][KDA_LANES];
  __shared__ float4 gates[BT][KDA_LANES];
  const float eA = expf(a_log[h]);
  const float* dt_row = dt_bias + h * HEAD_DIM + lane * 4;
  const float4 dt = make_float4(dt_row[0], dt_row[1], dt_row[2], dt_row[3]);
  for (int p = warp; p < BT; p += BV) {
    const int64_t row = (start + p) * heads + h;
    const int64_t off = row * HEAD_DIM + lane * 4;
    const float4 kp = load_bf16x4(k + off);
    const float4 qp = load_bf16x4(q + off);
    const float4 a = load_bf16x4(gate + off);
    keys[p][lane] = scale4(kp, rsqrtf(dot4(kp, kp) + 1e-6f));
    queries[p][lane] = scale4(qp, rsqrtf(dot4(qp, qp) + 1e-6f) * scale);
    gates[p][lane] = make_float4(
        kda_gate_val(a.x, dt.x, eA, lower_bound, use_lower_bound),
        kda_gate_val(a.y, dt.y, eA, lower_bound, use_lower_bound),
        kda_gate_val(a.z, dt.z, eA, lower_bound, use_lower_bound),
        kda_gate_val(a.w, dt.w, eA, lower_bound, use_lower_bound));
    if (lane == 0) dst.beta[p] = sigmoidf_exact(__bfloat162float(beta[row]));
  }
  __syncthreads();

  // Keep the gate prefix sum in the scalar step's original order.
  if (warp == 0) {
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < BT; ++p) {
      const float4 g = gates[p][lane];
      sum = make_float4(sum.x + g.x, sum.y + g.y, sum.z + g.z, sum.w + g.w);
      gates[p][lane] = sum;
    }
  }
  __syncthreads();

  for (int p = warp; p < BT; p += BV) {
    const float4 g = gates[p][lane], last = gates[BT - 1][lane];
    const float4 e = make_float4(expf(g.x), expf(g.y), expf(g.z), expf(g.w));
    dst.key[p][lane] = mul4(keys[p][lane], e);
    dst.query[p][lane] = mul4(queries[p][lane], e);
    dst.commit_key[p][lane] = mul4(
        keys[p][lane], make_float4(expf(last.x - g.x), expf(last.y - g.y),
                                 expf(last.z - g.z), expf(last.w - g.w)));
    if (p == BT - 1) dst.decay[lane] = e;
  }
  // Assign each warp a different (p, j) pair to compute the same scalar dot tree.
  for (int pair = warp; pair < BT * (BT + 1) / 2; pair += BV) {
    int p = 0, j = pair;
    while (j > p) j -= ++p;
    const float4 gp = gates[p][lane], gj = gates[j][lane];
    const float4 kj = mul4(keys[j][lane], make_float4(expf(gp.x - gj.x), expf(gp.y - gj.y),
                                                     expf(gp.z - gj.z), expf(gp.w - gj.w)));
    const float av = j < p ? dot4(kj, keys[p][lane]) : 0.f;
    const float mv = dot4(kj, queries[p][lane]);
    if (lane == 0) {
      dst.a[p][j] = av;
      dst.m[j][p] = mv;
    }
  }
}

__device__ __forceinline__ void apply_kda_prepared_chunk(
    const KdaPreparedChunk& chunk, int64_t base, int64_t stride, int v,
    int warp, int lane, float& s0, float& s1, float& s2, float& s3,
    float (*smem_u)[BT], const __nv_bfloat16* values, __nv_bfloat16* out) {
  const float4 state = make_float4(s0, s1, s2, s3);
  float sk[BT];
  float sq = 0.f;
  #pragma unroll
  for (int p = 0; p < BT; ++p) {
    sk[p] = dot4(state, chunk.key[p][lane]);
    const float query_dot = dot4(state, chunk.query[p][lane]);
    const float lane0_dot = __shfl_sync(0xffffffffu, query_dot, 0);
    if (lane == p) sq = lane0_dot;
  }
  if (lane == 0) {
    float u[BT];
    #pragma unroll
    for (int p = 0; p < BT; ++p) {
      float corr = sk[p];
      #pragma unroll
      for (int j = 0; j < p; ++j) corr += chunk.a[p][j] * u[j];
      const int64_t index = base + p * stride + v;
      u[p] = chunk.beta[p] * (__bfloat162float(values[index]) - corr);
    }
    #pragma unroll
    for (int p = 0; p < BT; ++p) smem_u[warp][p] = u[p];
  }
  __syncwarp();
  if (lane < BT) {
    float y = sq;
    #pragma unroll
    for (int j = 0; j < BT; ++j) {
      if (j <= lane) y += chunk.m[j][lane] * smem_u[warp][j];
    }
    out[base + lane * stride + v] = __float2bfloat16_rn(y);
  }
  float4 next = mul4(state, chunk.decay[lane]);
  #pragma unroll
  for (int j = 0; j < BT; ++j) {
    const float u = smem_u[warp][j];
    const float4 k = chunk.commit_key[j][lane];
    next.x += u * k.x;
    next.y += u * k.y;
    next.z += u * k.z;
    next.w += u * k.w;
  }
  __syncwarp();
  s0 = next.x;
  s1 = next.y;
  s2 = next.z;
  s3 = next.w;
}

template <bool Prepared>
__global__ void kda_cfbi_prefill_varlen_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ cache_indices,       // nullable (if no state pool)
    const uint8_t* __restrict__ has_initial_state,   // nullable
    float* __restrict__ S_pool,                      // [num_slots, H, V, K], nullable
    float* __restrict__ K_buf,                       // [2, num_slots, H, BT, K], nullable
    float* __restrict__ G_buf,                       // [2, num_slots, H, BT, K], nullable
    float* __restrict__ U_buf,                       // [num_slots, H, BT, V], nullable
    int32_t* __restrict__ P_buf,                     // [num_slots, H, NUM_BV_BLOCKS], nullable
    const int32_t* __restrict__ track_offsets,       // [B] nullable: >0 snapshots after track_offsets[seq] tokens
    const int32_t* __restrict__ track_dst_slots,     // [B] nullable: destination slot for snapshot
    int64_t num_slots,
    int H,
    float scale,
    float lower_bound,
    bool use_lower_bound,
    int first_head,
    const KdaPreparedChunk* prepared,
    __nv_bfloat16* __restrict__ out_ptr) {
  const int bv_block = blockIdx.x;
  const int h = first_head + blockIdx.y;
  const int seq = blockIdx.z;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v = bv_block * BV + warp;
  const int d0 = lane * 4;

  const int64_t t_start = cu_seqlens[seq];
  const int64_t t_end = cu_seqlens[seq + 1];
  if (t_end <= t_start) return;

  __shared__ float smem_k[BT][HEAD_DIM];
  __shared__ float smem_G[BT][HEAD_DIM];
  __shared__ float smem_q[HEAD_DIM];
  __shared__ float smem_A[BT];
  __shared__ float smem_M[BT];
  __shared__ float smem_u[BV][BT];
  __shared__ float smem_beta;

  const int64_t slot = (cache_indices != nullptr) ? static_cast<int64_t>(cache_indices[seq]) : -1;
  const bool use_pool = (S_pool != nullptr && slot >= 0);
  const bool load_init = use_pool && (has_initial_state == nullptr || has_initial_state[seq] != 0);

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  int p = 0;
  int prev_bank = 0;

  const int64_t s_row_offset = ((slot * H + h) * HEAD_DIM + v) * HEAD_DIM + d0;
  const int64_t p_idx = (slot * H + h) * NUM_BV_BLOCKS + bv_block;

  if (load_init) {
    float4 sv = *reinterpret_cast<const float4*>(S_pool + s_row_offset);
    s0 = sv.x; s1 = sv.y; s2 = sv.z; s3 = sv.w;
    int32_t packed = P_buf[p_idx];
    prev_bank = (packed >> 5) & 1;
    p = packed & 31;
    if (p > 0) {
      const int64_t kg_base = (((static_cast<int64_t>(prev_bank) * num_slots + slot) * H + h) * BT) * HEAD_DIM;
      // Load K_buf and G_buf across 8 warps
      for (int j = warp; j < p; j += BV) {
        float4 kv = *reinterpret_cast<const float4*>(K_buf + kg_base + j * HEAD_DIM + d0);
        smem_k[j][d0 + 0] = kv.x;
        smem_k[j][d0 + 1] = kv.y;
        smem_k[j][d0 + 2] = kv.z;
        smem_k[j][d0 + 3] = kv.w;
        float4 gv = *reinterpret_cast<const float4*>(G_buf + kg_base + j * HEAD_DIM + d0);
        smem_G[j][d0 + 0] = gv.x;
        smem_G[j][d0 + 1] = gv.y;
        smem_G[j][d0 + 2] = gv.z;
        smem_G[j][d0 + 3] = gv.w;
      }
      if (lane == 0) {
        const int64_t u_base = ((slot * H + h) * BT) * HEAD_DIM + v;
        for (int j = 0; j < p; ++j) {
          smem_u[warp][j] = U_buf[u_base + j * HEAD_DIM];
        }
      }
    }
  }
  __syncthreads();

  const float eA = expf(A_log_ptr[h]);
  const float* dt_bias_h = dt_bias_ptr + static_cast<int64_t>(h) * HEAD_DIM;

  const int64_t track_off =
      (track_offsets != nullptr) ? static_cast<int64_t>(track_offsets[seq]) : 0;
  const int64_t track_dst =
      (track_dst_slots != nullptr) ? static_cast<int64_t>(track_dst_slots[seq]) : -1;
  const int64_t track_t =
      (S_pool != nullptr && track_off > 0 && track_dst >= 0 && track_dst < num_slots)
          ? (t_start + track_off - 1)
          : -1;

  for (int64_t t = t_start; t < t_end; ++t) {
    bool used_prepared = false;
    if constexpr (Prepared) {
      // Interior snapshots expose partial K/G/U, which the unchanged scalar
      // edge path already materializes. End-of-chunk snapshots only need S.
      if (p == 0 && t + BT <= t_end && !(track_t >= t && track_t < t + BT - 1)) {
        const auto& chunk = prepared[(t / BT) * gridDim.y + blockIdx.y];
        if (chunk.start == t) {
          __shared__ KdaPreparedChunk staged;
          static_assert(sizeof(staged) % sizeof(float4) == 0);
          constexpr int vectors = sizeof(staged) / sizeof(float4);
          auto* dst = reinterpret_cast<float4*>(&staged);
          const auto* src = reinterpret_cast<const float4*>(&chunk);
          __syncthreads();
          for (int i = threadIdx.x; i < vectors; i += BV * 32) dst[i] = src[i];
          __syncthreads();
          apply_kda_prepared_chunk(staged, (t * H + h) * HEAD_DIM, H * HEAD_DIM,
                                   v, warp, lane, s0, s1, s2, s3, smem_u, v_ptr, out_ptr);
          t += BT - 1;
          used_prepared = true;
        }
      }
    }
    if (!used_prepared) {
      kda_cfbi_step_token(
          t, h, H, warp, lane, v, d0, p,
          s0, s1, s2, s3,
          q_ptr, k_ptr, v_ptr, a_ptr, b_ptr,
          dt_bias_h, eA, scale, lower_bound, use_lower_bound,
          out_ptr, smem_k, smem_G, smem_q, smem_A, smem_M, smem_u, &smem_beta);
    }

    if (t == track_t) {
      const int64_t dst_s_off = ((track_dst * H + h) * HEAD_DIM + v) * HEAD_DIM + d0;
      *reinterpret_cast<float4*>(S_pool + dst_s_off) = make_float4(s0, s1, s2, s3);
      if (p > 0) {
        if (bv_block == 0) {
          const int64_t dst_kg_base =
              ((track_dst * H + h) * BT) * HEAD_DIM;  // canonical bank 0
          for (int j = warp; j < p; j += BV) {
            *reinterpret_cast<float4*>(K_buf + dst_kg_base + j * HEAD_DIM + d0) =
                make_float4(smem_k[j][d0 + 0], smem_k[j][d0 + 1], smem_k[j][d0 + 2], smem_k[j][d0 + 3]);
            *reinterpret_cast<float4*>(G_buf + dst_kg_base + j * HEAD_DIM + d0) =
                make_float4(smem_G[j][d0 + 0], smem_G[j][d0 + 1], smem_G[j][d0 + 2], smem_G[j][d0 + 3]);
          }
        }
        if (lane == 0) {
          const int64_t dst_u_base = ((track_dst * H + h) * BT) * HEAD_DIM + v;
          for (int j = 0; j < p; ++j) {
            U_buf[dst_u_base + j * HEAD_DIM] = smem_u[warp][j];
          }
        }
      }
      if (lane == 0 && warp == 0) {
        const int64_t dst_p_idx = (track_dst * H + h) * NUM_BV_BLOCKS + bv_block;
        P_buf[dst_p_idx] = p;  // canonical bank 0
      }
    }
  }

  if (use_pool) {
    *reinterpret_cast<float4*>(S_pool + s_row_offset) = make_float4(s0, s1, s2, s3);
    const int next_bank = prev_bank ^ 1;
    if (p > 0) {
      if (bv_block == 0) {
        const int64_t kg_base = (((static_cast<int64_t>(next_bank) * num_slots + slot) * H + h) * BT) * HEAD_DIM;
        for (int j = warp; j < p; j += BV) {
          *reinterpret_cast<float4*>(K_buf + kg_base + j * HEAD_DIM + d0) =
              make_float4(smem_k[j][d0 + 0], smem_k[j][d0 + 1], smem_k[j][d0 + 2], smem_k[j][d0 + 3]);
          *reinterpret_cast<float4*>(G_buf + kg_base + j * HEAD_DIM + d0) =
              make_float4(smem_G[j][d0 + 0], smem_G[j][d0 + 1], smem_G[j][d0 + 2], smem_G[j][d0 + 3]);
        }
      }
      if (lane == 0) {
        const int64_t u_base = ((slot * H + h) * BT) * HEAD_DIM + v;
        for (int j = 0; j < p; ++j) {
          U_buf[u_base + j * HEAD_DIM] = smem_u[warp][j];
        }
      }
    }
    if (lane == 0 && warp == 0) {
      P_buf[p_idx] = (next_bank << 5) | p;
    }
  }
}

// Ultra-fast bit-exact decode kernel: processes V_PER_BLK (32/64/128) V-rows per block,
// eliminating up to 16x redundant K_buf/G_buf/q/k/a/b loads & expf computations and
// fully coalescing U_buf and output accesses while executing the EXACT same FP32 ops as prefill!
template <int V_PER_BLK>
__global__ void kda_cfbi_decode_slots_fast_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    const float* __restrict__ A_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    const int32_t* __restrict__ cache_indices,
    float* __restrict__ S_pool,
    float* __restrict__ K_buf,
    float* __restrict__ G_buf,
    float* __restrict__ U_buf,
    int32_t* __restrict__ P_buf,
    int64_t num_slots,
    int H,
    float scale,
    float lower_bound,
    bool use_lower_bound,
    int64_t stride_qb,
    int64_t stride_kb,
    int64_t stride_vb,
    int64_t stride_ab,
    int64_t stride_bb,
    __nv_bfloat16* __restrict__ out_ptr) {
  constexpr int N_ITERS = V_PER_BLK / BV;  // BV = 8 warps = 256 threads

  const int chunk_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane * 4;
  const int v_start = chunk_idx * V_PER_BLK;
  const int64_t h_off = static_cast<int64_t>(h) * HEAD_DIM;
  const int64_t q_base = static_cast<int64_t>(b) * stride_qb + h_off;
  const int64_t k_base = static_cast<int64_t>(b) * stride_kb + h_off;
  const int64_t v_base = static_cast<int64_t>(b) * stride_vb + h_off;
  const int64_t a_base = static_cast<int64_t>(b) * stride_ab + h_off;
  const int64_t out_base = (static_cast<int64_t>(b) * H + h) * HEAD_DIM;

  const int64_t slot = static_cast<int64_t>(cache_indices[b]);
  if (slot < 0) {
    if (tid < V_PER_BLK) {
      out_ptr[out_base + v_start + tid] = __float2bfloat16_rn(0.0f);
    }
    return;
  }

  __shared__ float smem_k[BT][HEAD_DIM];
  __shared__ float smem_G[BT][HEAD_DIM];
  __shared__ float smem_u[BT][V_PER_BLK];
  __shared__ float smem_q[HEAD_DIM];
  __shared__ float smem_v[V_PER_BLK];
  __shared__ float smem_A[BT];
  __shared__ float smem_M[BT];
  __shared__ __nv_bfloat16 smem_out[V_PER_BLK];
  __shared__ float smem_beta;

  const int64_t p_base = (slot * H + h) * NUM_BV_BLOCKS;
  const int32_t packed = P_buf[p_base];
  const int prev_bank = (packed >> 5) & 1;
  const int p = packed & 31;

  const int64_t kg_base = (((static_cast<int64_t>(prev_bank) * num_slots + slot) * H + h) * BT) * HEAD_DIM;
  const int64_t u_base = ((slot * H + h) * BT) * HEAD_DIM;

  // Coalesced load of v[v_start..v_start+V_PER_BLK-1]
  if (tid < V_PER_BLK) {
    smem_v[tid] = __bfloat162float(v_ptr[v_base + v_start + tid]);
  }

  // Coalesced load of K_buf, G_buf, and U_buf for j = 0..p-1
  if (p > 0) {
    for (int j = warp; j < p; j += BV) {
      float4 kv = *reinterpret_cast<const float4*>(K_buf + kg_base + j * HEAD_DIM + d0);
      smem_k[j][d0 + 0] = kv.x;
      smem_k[j][d0 + 1] = kv.y;
      smem_k[j][d0 + 2] = kv.z;
      smem_k[j][d0 + 3] = kv.w;
      float4 gv = *reinterpret_cast<const float4*>(G_buf + kg_base + j * HEAD_DIM + d0);
      smem_G[j][d0 + 0] = gv.x;
      smem_G[j][d0 + 1] = gv.y;
      smem_G[j][d0 + 2] = gv.z;
      smem_G[j][d0 + 3] = gv.w;
    }
    const int total_u = p * V_PER_BLK;
    for (int idx = tid; idx < total_u; idx += 256) {
      int j = idx / V_PER_BLK;
      int vl = idx - j * V_PER_BLK;
      smem_u[j][vl] = U_buf[u_base + j * HEAD_DIM + v_start + vl];
    }
  }
  __syncthreads();

  // 1. Warp-parallel preprocessing of token b into shared memory (EXACT same ops as prefill!)
  if (warp == 0) {
    float k0 = __bfloat162float(k_ptr[k_base + d0 + 0]);
    float k1 = __bfloat162float(k_ptr[k_base + d0 + 1]);
    float k2 = __bfloat162float(k_ptr[k_base + d0 + 2]);
    float k3 = __bfloat162float(k_ptr[k_base + d0 + 3]);
    float sq = dot4_fixed(k0, k1, k2, k3, k0, k1, k2, k3);
    float inv = rsqrtf(sq + 1e-6f);
    smem_k[p][d0 + 0] = k0 * inv;
    smem_k[p][d0 + 1] = k1 * inv;
    smem_k[p][d0 + 2] = k2 * inv;
    smem_k[p][d0 + 3] = k3 * inv;
  } else if (warp == 1) {
    float q0 = __bfloat162float(q_ptr[q_base + d0 + 0]);
    float q1 = __bfloat162float(q_ptr[q_base + d0 + 1]);
    float q2 = __bfloat162float(q_ptr[q_base + d0 + 2]);
    float q3 = __bfloat162float(q_ptr[q_base + d0 + 3]);
    float sq = dot4_fixed(q0, q1, q2, q3, q0, q1, q2, q3);
    float inv = rsqrtf(sq + 1e-6f) * scale;
    smem_q[d0 + 0] = q0 * inv;
    smem_q[d0 + 1] = q1 * inv;
    smem_q[d0 + 2] = q2 * inv;
    smem_q[d0 + 3] = q3 * inv;
  } else if (warp == 2) {
    const float eA = expf(A_log_ptr[h]);
    const float* dt_bias_h = dt_bias_ptr + static_cast<int64_t>(h) * HEAD_DIM;
    float a0 = __bfloat162float(a_ptr[a_base + d0 + 0]);
    float a1 = __bfloat162float(a_ptr[a_base + d0 + 1]);
    float a2 = __bfloat162float(a_ptr[a_base + d0 + 2]);
    float a3 = __bfloat162float(a_ptr[a_base + d0 + 3]);
    float dt0 = dt_bias_h[d0 + 0];
    float dt1 = dt_bias_h[d0 + 1];
    float dt2 = dt_bias_h[d0 + 2];
    float dt3 = dt_bias_h[d0 + 3];
    float g0 = kda_gate_val(a0, dt0, eA, lower_bound, use_lower_bound);
    float g1 = kda_gate_val(a1, dt1, eA, lower_bound, use_lower_bound);
    float g2 = kda_gate_val(a2, dt2, eA, lower_bound, use_lower_bound);
    float g3 = kda_gate_val(a3, dt3, eA, lower_bound, use_lower_bound);
    float prev0 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 0];
    float prev1 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 1];
    float prev2 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 2];
    float prev3 = (p == 0) ? 0.0f : smem_G[p - 1][d0 + 3];
    smem_G[p][d0 + 0] = prev0 + g0;
    smem_G[p][d0 + 1] = prev1 + g1;
    smem_G[p][d0 + 2] = prev2 + g2;
    smem_G[p][d0 + 3] = prev3 + g3;
  } else if (warp == 3 && lane == 0) {
    float b_val = __bfloat162float(b_ptr[static_cast<int64_t>(b) * stride_bb + h]);
    smem_beta = sigmoidf_exact(b_val);
  }
  __syncthreads();

  // 2. Compute intra-chunk A[j] (j < p) and M[j] (j <= p) across 8 warps.
  // When p == BT-1, reuse ke = k_j * exp(Gp - G_j) directly in smem_G[j] for step 4!
  const float kp0 = smem_k[p][d0 + 0];
  const float kp1 = smem_k[p][d0 + 1];
  const float kp2 = smem_k[p][d0 + 2];
  const float kp3 = smem_k[p][d0 + 3];
  const float qp0 = smem_q[d0 + 0];
  const float qp1 = smem_q[d0 + 1];
  const float qp2 = smem_q[d0 + 2];
  const float qp3 = smem_q[d0 + 3];
  const float Gp0 = smem_G[p][d0 + 0];
  const float Gp1 = smem_G[p][d0 + 1];
  const float Gp2 = smem_G[p][d0 + 2];
  const float Gp3 = smem_G[p][d0 + 3];

  const bool commit = (p == BT - 1);
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    int j = warp + pass * BV;
    if (j <= p) {
      float kj0 = smem_k[j][d0 + 0];
      float kj1 = smem_k[j][d0 + 1];
      float kj2 = smem_k[j][d0 + 2];
      float kj3 = smem_k[j][d0 + 3];
      float ke0 = kj0 * expf(Gp0 - smem_G[j][d0 + 0]);
      float ke1 = kj1 * expf(Gp1 - smem_G[j][d0 + 1]);
      float ke2 = kj2 * expf(Gp2 - smem_G[j][d0 + 2]);
      float ke3 = kj3 * expf(Gp3 - smem_G[j][d0 + 3]);
      if (j < p) {
        float a_val = dot4_fixed(ke0, ke1, ke2, ke3, kp0, kp1, kp2, kp3);
        if (lane == 0) smem_A[j] = a_val;
      }
      float m_val = dot4_fixed(ke0, ke1, ke2, ke3, qp0, qp1, qp2, qp3);
      if (lane == 0) smem_M[j] = m_val;
      if (commit) {
        smem_G[j][d0 + 0] = ke0;
        smem_G[j][d0 + 1] = ke1;
        smem_G[j][d0 + 2] = ke2;
        smem_G[j][d0 + 3] = ke3;
      }
    }
  }
  __syncthreads();

  // 3. Precompute decay-weighted k_p and q_p ONCE across all N_ITERS rows of v!
  const float eGp0 = expf(Gp0);
  const float eGp1 = expf(Gp1);
  const float eGp2 = expf(Gp2);
  const float eGp3 = expf(Gp3);
  const float kpe0 = kp0 * eGp0;
  const float kpe1 = kp1 * eGp1;
  const float kpe2 = kp2 * eGp2;
  const float kpe3 = kp3 * eGp3;
  const float qpe0 = qp0 * eGp0;
  const float qpe1 = qp1 * eGp1;
  const float qpe2 = qp2 * eGp2;
  const float qpe3 = qp3 * eGp3;
  const float beta = smem_beta;
  const float Mp = smem_M[p];

  const int64_t s_head_base = (slot * H + h) * HEAD_DIM * HEAD_DIM + d0;

  // Software-pipeline S_pool float4 load 1 iteration ahead to hide HBM latency!
  float4 sv = *reinterpret_cast<const float4*>(
      S_pool + s_head_base + static_cast<int64_t>(v_start + warp) * HEAD_DIM);

  #pragma unroll 2
  for (int iter = 0; iter < N_ITERS; ++iter) {
    const int vl = iter * BV + warp;
    const int v = v_start + vl;
    const int64_t s_row_offset = s_head_base + static_cast<int64_t>(v) * HEAD_DIM;

    float4 sv_next;
    if (iter + 1 < N_ITERS) {
      sv_next = *reinterpret_cast<const float4*>(
          S_pool + s_head_base + static_cast<int64_t>(v + BV) * HEAD_DIM);
    }

    float sk = dot4_fixed(sv.x, sv.y, sv.z, sv.w, kpe0, kpe1, kpe2, kpe3);
    float corr = sk;
    for (int j = 0; j < p; ++j) {
      corr += smem_A[j] * smem_u[j][vl];
    }
    float u_val = beta * (smem_v[vl] - corr);

    float sq = dot4_fixed(sv.x, sv.y, sv.z, sv.w, qpe0, qpe1, qpe2, qpe3);
    float out_val = sq;
    for (int j = 0; j < p; ++j) {
      out_val += smem_M[j] * smem_u[j][vl];
    }
    out_val += Mp * u_val;

    if (lane == 0) {
      smem_out[vl] = __float2bfloat16_rn(out_val);
      if (!commit) {
        smem_u[p][vl] = u_val;
      }
    }

    if (commit) {
      float ns0 = sv.x * eGp0;
      float ns1 = sv.y * eGp1;
      float ns2 = sv.z * eGp2;
      float ns3 = sv.w * eGp3;
      #pragma unroll
      for (int j = 0; j < BT - 1; ++j) {
        float uj = smem_u[j][vl];
        float4 ke = *reinterpret_cast<const float4*>(&smem_G[j][d0]);
        ns0 += uj * ke.x;
        ns1 += uj * ke.y;
        ns2 += uj * ke.z;
        ns3 += uj * ke.w;
      }
      float4 ke_last = *reinterpret_cast<const float4*>(&smem_G[BT - 1][d0]);
      ns0 += u_val * ke_last.x;
      ns1 += u_val * ke_last.y;
      ns2 += u_val * ke_last.z;
      ns3 += u_val * ke_last.w;
      *reinterpret_cast<float4*>(S_pool + s_row_offset) = make_float4(ns0, ns1, ns2, ns3);
    }

    if (iter + 1 < N_ITERS) {
      sv = sv_next;
    }
  }
  __syncthreads();

  // 4. Coalesced write-back of output, U_buf, K_buf/G_buf, and P_buf
  if (tid < V_PER_BLK) {
    out_ptr[out_base + v_start + tid] = smem_out[tid];
    if (!commit) {
      U_buf[u_base + p * HEAD_DIM + v_start + tid] = smem_u[p][tid];
    }
  }
  if (!commit && chunk_idx == 0 && warp == 0) {
    *reinterpret_cast<float4*>(K_buf + kg_base + p * HEAD_DIM + d0) =
        make_float4(kp0, kp1, kp2, kp3);
    *reinterpret_cast<float4*>(G_buf + kg_base + p * HEAD_DIM + d0) =
        make_float4(Gp0, Gp1, Gp2, Gp3);
  }
  if (chunk_idx == 0 && warp == 0 && lane < NUM_BV_BLOCKS) {
    int next_p = commit ? 0 : (p + 1);
    P_buf[p_base + lane] = (prev_bank << 5) | next_p;
  }
}

// CUDA-graph-safe, zero-CPU-sync copy of CFBI aux state (K_buf, G_buf, U_buf, P_buf)
// from src_slots[b] to dst_slots[b] whenever track_mask[b] is true.
template <typename SrcT, typename DstT>
__global__ void kda_cfbi_track_aux_slots_kernel(
    float* __restrict__ K_buf,       // [2, num_slots, H, BT, HEAD_DIM]
    float* __restrict__ G_buf,       // [2, num_slots, H, BT, HEAD_DIM]
    float* __restrict__ U_buf,       // [num_slots, H, BT, HEAD_DIM]
    int32_t* __restrict__ P_buf,     // [num_slots, H, NUM_BV_BLOCKS]
    const SrcT* __restrict__ src_slots,
    const uint8_t* __restrict__ track_mask,
    const DstT* __restrict__ dst_slots,
    int64_t num_slots,
    int H) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (track_mask[b] == 0) return;

  const int64_t src = static_cast<int64_t>(src_slots[b]);
  const int64_t dst = static_cast<int64_t>(dst_slots[b]);
  if (src < 0 || dst < 0 || src >= num_slots || dst >= num_slots || src == dst) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = lane * 4;

  const int64_t src_p_base = (src * H + h) * NUM_BV_BLOCKS;
  const int64_t dst_p_base = (dst * H + h) * NUM_BV_BLOCKS;
  const int32_t packed = P_buf[src_p_base];
  const int bank = (packed >> 5) & 1;
  const int p = packed & 31;

  if (warp == 0 && lane < NUM_BV_BLOCKS) {
    P_buf[dst_p_base + lane] = p;  // canonical bank 0
  }
  if (p > 0) {
    const int64_t src_kg_base =
        (((static_cast<int64_t>(bank) * num_slots + src) * H + h) * BT) * HEAD_DIM;
    const int64_t dst_kg_base = ((dst * H + h) * BT) * HEAD_DIM;  // bank 0
    const int64_t src_u_base = ((src * H + h) * BT) * HEAD_DIM;
    const int64_t dst_u_base = ((dst * H + h) * BT) * HEAD_DIM;
    for (int j = warp; j < p; j += BV) {
      *reinterpret_cast<float4*>(K_buf + dst_kg_base + j * HEAD_DIM + d0) =
          *reinterpret_cast<const float4*>(K_buf + src_kg_base + j * HEAD_DIM + d0);
      *reinterpret_cast<float4*>(G_buf + dst_kg_base + j * HEAD_DIM + d0) =
          *reinterpret_cast<const float4*>(G_buf + src_kg_base + j * HEAD_DIM + d0);
      *reinterpret_cast<float4*>(U_buf + dst_u_base + j * HEAD_DIM + d0) =
          *reinterpret_cast<const float4*>(U_buf + src_u_base + j * HEAD_DIM + d0);
    }
  }
}

void kda_cfbi_track_aux_slots(
    torch::Tensor& K_buf,
    torch::Tensor& G_buf,
    torch::Tensor& U_buf,
    torch::Tensor& P_buf,
    const torch::Tensor& src_slots,
    const torch::Tensor& track_mask,
    const torch::Tensor& dst_slots,
    int64_t batch_size) {
  if (batch_size <= 0) return;
  c10::cuda::CUDAGuard guard(P_buf.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(P_buf.device().index()).stream();

  const int64_t num_slots = P_buf.size(0);
  const int H = static_cast<int>(P_buf.size(1));
  TORCH_CHECK(track_mask.scalar_type() == torch::kBool || track_mask.scalar_type() == torch::kUInt8,
              "track_mask must be bool or uint8");
  const uint8_t* mask_ptr = reinterpret_cast<const uint8_t*>(track_mask.data_ptr());

  dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(batch_size));
  dim3 block(BV * 32);

  auto launch = [&](auto src_tag, auto dst_tag) {
    using SrcT = typename decltype(src_tag)::type;
    using DstT = typename decltype(dst_tag)::type;
    kda_cfbi_track_aux_slots_kernel<SrcT, DstT><<<grid, block, 0, stream>>>(
        K_buf.data_ptr<float>(),
        G_buf.data_ptr<float>(),
        U_buf.data_ptr<float>(),
        P_buf.data_ptr<int32_t>(),
        src_slots.data_ptr<SrcT>(),
        mask_ptr,
        dst_slots.data_ptr<DstT>(),
        num_slots,
        H);
  };

  const bool src64 = (src_slots.scalar_type() == torch::kInt64);
  const bool dst64 = (dst_slots.scalar_type() == torch::kInt64);
  if (!src64 && dst64) {
    launch(std::type_identity<int32_t>{}, std::type_identity<int64_t>{});
  } else if (!src64 && !dst64) {
    launch(std::type_identity<int32_t>{}, std::type_identity<int32_t>{});
  } else if (src64 && dst64) {
    launch(std::type_identity<int64_t>{}, std::type_identity<int64_t>{});
  } else {
    launch(std::type_identity<int64_t>{}, std::type_identity<int32_t>{});
  }
}

torch::Tensor kda_cfbi_prefill_varlen(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& cu_seqlens,
    c10::optional<torch::Tensor> cache_indices,
    c10::optional<torch::Tensor> has_initial_state,
    c10::optional<torch::Tensor> S_pool,
    c10::optional<torch::Tensor> K_buf,
    c10::optional<torch::Tensor> G_buf,
    c10::optional<torch::Tensor> U_buf,
    c10::optional<torch::Tensor> P_buf,
    double scale,
    double lower_bound,
    bool use_lower_bound,
    c10::optional<torch::Tensor> track_offsets,
    c10::optional<torch::Tensor> track_dst_slots) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3, "q must be [T, H, 128] bf16");
  int64_t T = q.size(0);
  int64_t H = q.size(1);
  TORCH_CHECK(q.size(2) == HEAD_DIM && k.size(2) == HEAD_DIM && v.size(2) == HEAD_DIM, "HEAD_DIM must be 128");
  int64_t B = cu_seqlens.size(0) - 1;
  torch::Tensor out = torch::empty_like(v);
  if (T == 0 || B == 0) return out;

  c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();

  auto qc = q.contiguous();
  auto kc = k.contiguous();
  auto vc = v.contiguous();
  auto ac = a.contiguous();
  auto bc = b.contiguous();
  auto alogc = A_log.contiguous();
  auto dtc = dt_bias.contiguous();
  auto cu = cu_seqlens.to(torch::kInt32).contiguous();

  torch::Tensor ci_t, his_t, toff_t, tdst_t;
  const int32_t* ci_ptr = nullptr;
  const uint8_t* his_ptr = nullptr;
  const int32_t* toff_ptr = nullptr;
  const int32_t* tdst_ptr = nullptr;
  float* S_ptr = nullptr;
  float* K_ptr = nullptr;
  float* G_ptr = nullptr;
  float* U_ptr = nullptr;
  int32_t* P_ptr = nullptr;
  int64_t num_slots = 0;

  if (S_pool.has_value() && cache_indices.has_value()) {
    ci_t = cache_indices->to(torch::kInt32).contiguous();
    ci_ptr = ci_t.data_ptr<int32_t>();
    S_ptr = S_pool->data_ptr<float>();
    K_ptr = K_buf->data_ptr<float>();
    G_ptr = G_buf->data_ptr<float>();
    U_ptr = U_buf->data_ptr<float>();
    P_ptr = P_buf->data_ptr<int32_t>();
    num_slots = S_pool->size(0);
    if (has_initial_state.has_value()) {
      his_t = has_initial_state->to(torch::kUInt8).contiguous();
      his_ptr = his_t.data_ptr<uint8_t>();
    }
    if (track_offsets.has_value() && track_dst_slots.has_value()) {
      toff_t = track_offsets->to(torch::kInt32).contiguous();
      tdst_t = track_dst_slots->to(torch::kInt32).contiguous();
      toff_ptr = toff_t.data_ptr<int32_t>();
      tdst_ptr = tdst_t.data_ptr<int32_t>();
    }
  }

  const auto* q_in = reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>());
  const auto* k_in = reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr<at::BFloat16>());
  const auto* v_in = reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr<at::BFloat16>());
  const auto* a_in = reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>());
  const auto* b_in = reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr<at::BFloat16>());
  const auto* alog = alogc.data_ptr<float>();
  const auto* dt = dtc.data_ptr<float>();
  const auto* lengths = cu.data_ptr<int32_t>();
  auto* output = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  auto apply = [&](auto use_prepared, int first_head, int heads, const KdaPreparedChunk* scratch) {
    const dim3 grid(NUM_BV_BLOCKS, heads, B);
    kda_cfbi_prefill_varlen_kernel<decltype(use_prepared)::value><<<grid, BV * 32, 0, stream>>>(
        q_in, k_in, v_in, a_in, b_in, alog, dt, lengths, ci_ptr, his_ptr,
        S_ptr, K_ptr, G_ptr, U_ptr, P_ptr, toff_ptr, tdst_ptr, num_slots,
        H, scale, lower_bound, use_lower_bound, first_head, scratch, output);
  };

  const char* prepare = std::getenv("K3BI_KDA_PREPARE_CHUNKS");
  if (T < 128 || (prepare && prepare[0] == '0' && prepare[1] == '\0')) {
    apply(std::false_type{}, 0, H, nullptr);
    return out;
  }

  const int64_t tiles = (T + BT - 1) / BT;
  constexpr int64_t scratch_budget = 704LL << 20;
  const int64_t bytes_per_head = tiles * sizeof(KdaPreparedChunk);
  const int heads_per_pass = std::min(H, scratch_budget / bytes_per_head);
  if (heads_per_pass == 0) {
    apply(std::false_type{}, 0, H, nullptr);
    return out;
  }
  // Scratch belongs to this invocation and is reused across head groups on
  // the same stream. It does not consume any persistent cache slots.
  auto work = torch::empty({bytes_per_head * heads_per_pass}, q.options().dtype(torch::kUInt8));
  auto* scratch = reinterpret_cast<KdaPreparedChunk*>(work.data_ptr<uint8_t>());
  for (int h = 0; h < H; h += heads_per_pass) {
    const int count = std::min<int64_t>(heads_per_pass, H - h);
    const dim3 grid(tiles, count);
    kda_cfbi_prepare_chunks_kernel<<<grid, BV * 32, 0, stream>>>(
        q_in, k_in, a_in, b_in, alog, dt, lengths, ci_ptr, his_ptr, P_ptr,
        B, H, h, scale, lower_bound, use_lower_bound, scratch);
    apply(std::true_type{}, h, count, scratch);
  }
  return out;
}

torch::Tensor kda_cfbi_decode_slots(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& A_log,
    const torch::Tensor& dt_bias,
    const torch::Tensor& cache_indices,
    torch::Tensor& S_pool,
    torch::Tensor& K_buf,
    torch::Tensor& G_buf,
    torch::Tensor& U_buf,
    torch::Tensor& P_buf,
    double scale,
    double lower_bound,
    bool use_lower_bound) {
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kBFloat16 && q.dim() == 3, "q must be [B, H, 128] bf16");
  int64_t B = q.size(0);
  int64_t H = q.size(1);
  TORCH_CHECK(q.size(2) == HEAD_DIM, "HEAD_DIM must be 128");
  torch::Tensor out = torch::empty({B, H, HEAD_DIM}, q.options());
  if (B == 0) return out;

  c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index()).stream();

  // Zero-copy strided acceptance for [B, H, 128] views (e.g., qkv.split(...) has stride(0)=3*H*128,
  // stride(1)=128, stride(2)=1) and [B, H] views (stride(1)=1)! Eliminates 5 .contiguous() copies/layer!
  auto ensure_inner3 = [](const torch::Tensor& t) -> torch::Tensor {
    if (t.stride(2) == 1 && (t.size(1) == 1 || t.stride(1) == HEAD_DIM)) {
      return t;
    }
    return t.contiguous();
  };
  auto qc = ensure_inner3(q);
  auto kc = ensure_inner3(k);
  auto vc = ensure_inner3(v);
  auto ac = ensure_inner3(a);
  auto bc = (b.stride(1) == 1) ? b : b.contiguous();
  auto alogc = A_log.is_contiguous() ? A_log : A_log.contiguous();
  auto dtc = dt_bias.is_contiguous() ? dt_bias : dt_bias.contiguous();
  auto ci = (cache_indices.dtype() == torch::kInt32 && cache_indices.is_contiguous())
                ? cache_indices
                : cache_indices.to(torch::kInt32).contiguous();

  int64_t stride_qb = qc.stride(0);
  int64_t stride_kb = kc.stride(0);
  int64_t stride_vb = vc.stride(0);
  int64_t stride_ab = ac.stride(0);
  int64_t stride_bb = bc.stride(0);

  dim3 block(BV * 32);
  auto launch = [&](auto v_per_blk_tag) {
    constexpr int VPB = decltype(v_per_blk_tag)::value;
    dim3 grid(HEAD_DIM / VPB, static_cast<unsigned>(H), static_cast<unsigned>(B));
    kda_cfbi_decode_slots_fast_kernel<VPB><<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qc.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(ac.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr<at::BFloat16>()),
        alogc.data_ptr<float>(),
        dtc.data_ptr<float>(),
        ci.data_ptr<int32_t>(),
        S_pool.data_ptr<float>(),
        K_buf.data_ptr<float>(),
        G_buf.data_ptr<float>(),
        U_buf.data_ptr<float>(),
        P_buf.data_ptr<int32_t>(),
        S_pool.size(0),
        static_cast<int>(H),
        static_cast<float>(scale),
        static_cast<float>(lower_bound),
        use_lower_bound,
        stride_qb,
        stride_kb,
        stride_vb,
        stride_ab,
        stride_bb,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()));
  };
  int64_t bh = B * H;
  if (bh >= 192) {
    launch(std::integral_constant<int, 128>{});
  } else if (bh >= 64) {
    launch(std::integral_constant<int, 64>{});
  } else {
    launch(std::integral_constant<int, 32>{});
  }
  return out;
}

}  // namespace k3bi

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefill_varlen", &k3bi::kda_cfbi_prefill_varlen, "BT=16 CFBI KDA prefill varlen");
  m.def("decode_slots", &k3bi::kda_cfbi_decode_slots, "BT=16 CFBI KDA decode slots");
  m.def("track_aux_slots", &k3bi::kda_cfbi_track_aux_slots, "CUDA-graph-safe CFBI aux track slot copy");
}
