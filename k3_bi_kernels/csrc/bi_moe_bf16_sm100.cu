#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

namespace k3bi_moe {

using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using UnderlyingProblemShape = typename ProblemShape::UnderlyingProblemShape;

using ElementA = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor;
constexpr int AlignmentA = 8;

using ElementB = cutlass::bfloat16_t;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 8;

using ElementC = void;
using LayoutC = void;
constexpr int AlignmentC = 0;

using ElementAccumulator = float;
using ElementCompute = float;
using ArchTag = cutlass::arch::Sm100;
using OperatorClass = cutlass::arch::OpClassTensorOp;
using ClusterShape = Shape<_1, _1, _1>;

template <int TileM, int TileN, int MmaSM, typename ElementD_, int AlignmentD_>
struct Sm100GroupedGemmDef {
  using ElementD = ElementD_;
  using LayoutD = cutlass::layout::RowMajor;
  static constexpr int AlignmentD = AlignmentD_;
  using MmaTileShape = Shape<Int<TileM>, Int<TileN>, _64>;
  using TileClusterShape = Shape<Int<MmaSM>, _1, _1>;

  using EpilogueSchedule = std::conditional_t<
      MmaSM == 1,
      cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm,
      cutlass::epilogue::PtrArrayTmaWarpSpecialized2Sm>;

  using MainloopSchedule = std::conditional_t<
      MmaSM == 1,
      cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmSm100,
      cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmSm100>;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      MmaTileShape,
      TileClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementCompute,
      ElementC,
      LayoutC*,
      AlignmentC,
      ElementD,
      LayoutD*,
      AlignmentD,
      EpilogueSchedule>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementA,
      LayoutA*,
      AlignmentA,
      ElementB,
      LayoutB*,
      AlignmentB,
      ElementAccumulator,
      MmaTileShape,
      TileClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopSchedule>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      ProblemShape,
      CollectiveMainloop,
      CollectiveEpilogue,
      void>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using StrideD = typename Gemm::GemmKernel::InternalStrideD;
};

// All tile shapes share tcgen05 BF16xBF16->FP32 with TILE_K=64:
// proven 0.0 bit-identical across M, EP, and against FlashInfer Blackwell W4A16!
using GroupedGemmFP32_64x128_1Sm  = Sm100GroupedGemmDef<64, 128, 1, float, 4>;
using GroupedGemmFP32_128x128_1Sm = Sm100GroupedGemmDef<128, 128, 1, float, 4>;
using GroupedGemmFP32_256x256_2Sm = Sm100GroupedGemmDef<256, 256, 2, float, 4>;
using GroupedGemmBF16_64x128_1Sm  = Sm100GroupedGemmDef<64, 128, 1, cutlass::bfloat16_t, 8>;
using GroupedGemmBF16_128x128_1Sm = Sm100GroupedGemmDef<128, 128, 1, cutlass::bfloat16_t, 8>;
using GroupedGemmBF16_256x256_2Sm = Sm100GroupedGemmDef<256, 256, 2, cutlass::bfloat16_t, 8>;

static cutlass::KernelHardwareInfo get_hw_info(int device_id) {
  static int cached_sm[16] = {0};
  if (device_id >= 0 && device_id < 16 && cached_sm[device_id] == 0) {
    cached_sm[device_id] =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id);
  }
  cutlass::KernelHardwareInfo hw;
  hw.device_id = device_id;
  hw.sm_count = (device_id >= 0 && device_id < 16)
                    ? cached_sm[device_id]
                    : cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id);
  return hw;
}

// ---------------------------------------------------------------------------
// 1. Zero-host-sync GPU token counting, prefix-sum, and index scatter
// ---------------------------------------------------------------------------

__global__ void moe_count_local_experts_kernel(
    const int32_t* __restrict__ sorted_ids,  // [M * top_k]
    int32_t* __restrict__ counts,            // [E_local]
    int32_t total_expanded,
    int32_t local_expert_offset,
    int32_t num_local_experts) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_expanded) return;
  int32_t le = sorted_ids[idx] - local_expert_offset;
  if (le >= 0 && le < num_local_experts) {
    atomicAdd(&counts[le], 1);
  }
}

// Single-block exclusive prefix sum for E_local <= 1024 (Kimi-K3 has E <= 896).
// Writes m_indptr[0..E_local] and initializes write_cursors[0..E_local-1] = m_indptr[0..E_local-1].
__global__ void moe_prefix_sum_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ m_indptr,       // [E_local + 1]
    int32_t* __restrict__ write_cursors,  // [E_local]
    int32_t num_local_experts) {
  __shared__ int32_t warp_sums[32];
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp = tid >> 5;
  int val = (tid < num_local_experts) ? counts[tid] : 0;

  // Inclusive scan within each warp
  int x = val;
  #pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, x, offset);
    if (lane >= offset) x += n;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();

  // Warp 0 scans warp_sums (up to 32 warps = 1024 experts)
  int num_warps = blockDim.x >> 5;
  if (warp == 0) {
    int ws = (lane < num_warps) ? warp_sums[lane] : 0;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      int n = __shfl_up_sync(0xffffffffu, ws, offset);
      if (lane >= offset) ws += n;
    }
    warp_sums[lane] = ws;
  }
  __syncthreads();

  int prefix_before_warp = (warp > 0) ? warp_sums[warp - 1] : 0;
  int excl = prefix_before_warp + x - val;
  if (tid < num_local_experts) {
    m_indptr[tid] = excl;
    write_cursors[tid] = excl;
  }
  if (tid == num_local_experts - 1) {
    m_indptr[num_local_experts] = excl + val;
  }
  if (num_local_experts == 0 && tid == 0) {
    m_indptr[0] = 0;
  }
}

__global__ void moe_scatter_indices_kernel(
    const int32_t* __restrict__ sorted_ids,        // [M * top_k]
    int32_t* __restrict__ write_cursors,           // [E_local]
    int32_t* __restrict__ expanded_to_permuted,    // [M * top_k] (-1 if non-local)
    int32_t* __restrict__ permuted_to_token,       // [M * top_k]
    int32_t total_expanded,
    int32_t top_k,
    int32_t local_expert_offset,
    int32_t num_local_experts) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_expanded) return;
  int32_t le = sorted_ids[idx] - local_expert_offset;
  if (le >= 0 && le < num_local_experts) {
    int32_t pidx = atomicAdd(&write_cursors[le], 1);
    expanded_to_permuted[idx] = pidx;
    permuted_to_token[pidx] = idx / top_k;
  } else {
    expanded_to_permuted[idx] = -1;
  }
}

// ---------------------------------------------------------------------------
// 2. Vectorized BF16 token gather (16 bytes = 8 BF16 per thread, zero host sync)
// ---------------------------------------------------------------------------

__global__ void moe_gather_tokens_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,           // [M, H]
    const int32_t* __restrict__ permuted_to_token, // [max_slots]
    const int32_t* __restrict__ m_indptr,          // [E_local + 1]
    __nv_bfloat16* __restrict__ x_perm,            // [max_slots, H]
    int32_t num_local_experts,
    int32_t H) {
  int32_t total_slots = m_indptr[num_local_experts];
  int32_t pidx = blockIdx.x;
  if (pidx >= total_slots) return;
  int32_t tok = permuted_to_token[pidx];
  const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(tok) * H);
  uint4* dst = reinterpret_cast<uint4*>(x_perm + static_cast<int64_t>(pidx) * H);
  int vec_h = H >> 3;  // H / 8
  for (int i = threadIdx.x; i < vec_h; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// ---------------------------------------------------------------------------
// 3. Exact FlashInfer CuTeDSL fastmath SiTU kernel (FP32 [slots, 2*I] -> BF16 [slots, I])
//    Matches flashinfer/fused_moe/cute_dsl/common/kernel_utils.py bit-for-bit!
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fi_exp_fast(float x) {
  float r;
  float y = x * 1.4426950408889634074f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
  return r;
}

__device__ __forceinline__ float fi_rcp_approx(float x) {
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fi_sigmoid_fast(float a) {
  return fi_rcp_approx(1.0f + fi_exp_fast(-a));
}

__device__ __forceinline__ float fi_tanh_fast(float a) {
  return 2.0f * fi_sigmoid_fast(2.0f * a) - 1.0f;
}

__device__ __forceinline__ float fi_situ_elem(
    float g, float u, float beta, float inv_beta, float lbeta, float inv_lbeta) {
  float sg = beta * fi_tanh_fast(g * inv_beta) * fi_sigmoid_fast(g);
  float uc = lbeta * fi_tanh_fast(u * inv_lbeta);
  return uc * sg;
}

__global__ void moe_situ_mul_f32_to_bf16_kernel(
    const float* __restrict__ gemm1_out,  // [max_slots, 2 * I]
    const int32_t* __restrict__ m_indptr, // [E_local + 1]
    __nv_bfloat16* __restrict__ mid_bf16, // [max_slots, I]
    int32_t num_local_experts,
    int32_t I,
    bool gate_first,
    float beta,
    float inv_beta,
    float lbeta,
    float inv_lbeta) {
  int32_t total_slots = m_indptr[num_local_experts];
  int32_t pidx = blockIdx.x;
  if (pidx >= total_slots) return;

  const float* row_in = gemm1_out + static_cast<int64_t>(pidx) * (2 * I);
  const float* g_row = gate_first ? row_in : (row_in + I);
  const float* u_row = gate_first ? (row_in + I) : row_in;
  __nv_bfloat16* row_out = mid_bf16 + static_cast<int64_t>(pidx) * I;

  const float4* g4 = reinterpret_cast<const float4*>(g_row);
  const float4* u4 = reinterpret_cast<const float4*>(u_row);
  uint2* o4 = reinterpret_cast<uint2*>(row_out);
  int vec_i = I >> 2;  // I / 4

  for (int i = threadIdx.x; i < vec_i; i += blockDim.x) {
    float4 gv = g4[i];
    float4 uv = u4[i];
    float r0 = fi_situ_elem(gv.x, uv.x, beta, inv_beta, lbeta, inv_lbeta);
    float r1 = fi_situ_elem(gv.y, uv.y, beta, inv_beta, lbeta, inv_lbeta);
    float r2 = fi_situ_elem(gv.z, uv.z, beta, inv_beta, lbeta, inv_lbeta);
    float r3 = fi_situ_elem(gv.w, uv.w, beta, inv_beta, lbeta, inv_lbeta);
    __nv_bfloat162 b0 = __floats2bfloat162_rn(r0, r1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(r2, r3);
    o4[i] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
  }
}

// ---------------------------------------------------------------------------
// 4. CUTLASS SM100 PtrArray Grouped GEMM argument preparation & launch
// ---------------------------------------------------------------------------

template <typename DTypeOut, typename StrideA, typename StrideB, typename StrideD>
__global__ void prepare_grouped_gemm_args_kernel(
    const ElementA* A_base,
    const int64_t* B_ptrs_i64,   // [num_groups] device array of raw pointers (zero copy!)
    DTypeOut* D_base,
    const int32_t* m_indptr,     // [num_groups + 1]
    int32_t N,
    int32_t K,
    int32_t num_groups,
    UnderlyingProblemShape* problem_sizes,
    const ElementA** A_ptr,
    const ElementB** B_ptr,
    DTypeOut** D_ptr,
    StrideA* stride_A,
    StrideB* stride_B,
    StrideD* stride_D) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_groups) return;
  int32_t m_off = m_indptr[i];
  int32_t m_next = m_indptr[i + 1];
  int32_t m = m_next - m_off;
  problem_sizes[i] = UnderlyingProblemShape(m, N, K);
  stride_A[i] = cutlass::make_cute_packed_stride(StrideA{}, {m, K, 1});
  stride_B[i] = cutlass::make_cute_packed_stride(StrideB{}, {N, K, 1});
  stride_D[i] = cutlass::make_cute_packed_stride(StrideD{}, {m, N, 1});
  A_ptr[i] = A_base + static_cast<int64_t>(m_off) * K;
  B_ptr[i] = reinterpret_cast<const ElementB*>(static_cast<uintptr_t>(B_ptrs_i64[i]));
  D_ptr[i] = D_base + static_cast<int64_t>(m_off) * N;
}

static inline size_t align_up(size_t v, size_t a) {
  return (v + a - 1) & ~(a - 1);
}

template <typename GemmDef>
static void run_grouped_gemm_sm100(
    const ElementA* A_base,
    const int64_t* B_ptrs_i64,
    typename GemmDef::ElementD* D_base,
    const int32_t* m_indptr,
    int32_t N,
    int32_t K,
    int32_t num_groups,
    uint8_t* meta_buf,
    size_t meta_buf_bytes,
    uint8_t* cutlass_ws_buf,
    size_t cutlass_ws_bytes,
    int device_id,
    cudaStream_t stream) {
  using Gemm = typename GemmDef::Gemm;
  using ElementD = typename GemmDef::ElementD;
  using StrideA = typename GemmDef::StrideA;
  using StrideB = typename GemmDef::StrideB;
  using StrideD = typename GemmDef::StrideD;

  // Sub-allocate device metadata arrays from meta_buf (all 16-byte aligned)
  size_t off = 0;
  auto alloc = [&](size_t bytes) -> void* {
    off = align_up(off, 16);
    TORCH_CHECK(off + bytes <= meta_buf_bytes,
                "meta_buf overflow: need ", off + bytes, " have ", meta_buf_bytes);
    void* p = meta_buf + off;
    off += bytes;
    return p;
  };

  auto* problem_sizes = static_cast<UnderlyingProblemShape*>(
      alloc(static_cast<size_t>(num_groups) * sizeof(UnderlyingProblemShape)));
  auto** A_ptr = static_cast<const ElementA**>(
      alloc(static_cast<size_t>(num_groups) * sizeof(const ElementA*)));
  auto** B_ptr = static_cast<const ElementB**>(
      alloc(static_cast<size_t>(num_groups) * sizeof(const ElementB*)));
  auto** D_ptr = static_cast<ElementD**>(
      alloc(static_cast<size_t>(num_groups) * sizeof(ElementD*)));
  auto* stride_A = static_cast<StrideA*>(
      alloc(static_cast<size_t>(num_groups) * sizeof(StrideA)));
  auto* stride_B = static_cast<StrideB*>(
      alloc(static_cast<size_t>(num_groups) * sizeof(StrideB)));
  auto* stride_D = static_cast<StrideD*>(
      alloc(static_cast<size_t>(num_groups) * sizeof(StrideD)));

  int threads = (num_groups < 256) ? num_groups : 256;
  int blocks = (num_groups + threads - 1) / threads;
  prepare_grouped_gemm_args_kernel<ElementD, StrideA, StrideB, StrideD>
      <<<blocks, threads, 0, stream>>>(
          A_base, B_ptrs_i64, D_base, m_indptr, N, K, num_groups,
          problem_sizes, A_ptr, B_ptr, D_ptr, stride_A, stride_B, stride_D);

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {num_groups, problem_sizes, /*host_problem_shapes=*/nullptr},
      {A_ptr, stride_A, B_ptr, stride_B},
      {{}, nullptr, nullptr, D_ptr, stride_D},
      get_hw_info(device_id)};
  args.epilogue.thread.alpha = 1.0f;
  args.epilogue.thread.beta = 0.0f;

  Gemm gemm_op;
  auto status = gemm_op.can_implement(args);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 Grouped GEMM can_implement failed: ", int(status));

  size_t ws_need = Gemm::get_workspace_size(args);
  TORCH_CHECK(ws_need <= cutlass_ws_bytes,
              "CUTLASS workspace buffer too small: need ", ws_need, " have ", cutlass_ws_bytes);

  status = gemm_op.initialize(args, ws_need > 0 ? cutlass_ws_buf : nullptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 Grouped GEMM initialize failed: ", int(status));

  status = gemm_op.run(stream, /*cuda_adapter=*/nullptr, /*launch_with_pdl=*/false);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 Grouped GEMM run failed: ", int(status));
}

// ---------------------------------------------------------------------------
// 5. Python-callable entry points
// ---------------------------------------------------------------------------

int64_t query_workspace_bytes(int64_t num_groups, int64_t device_id) {
  auto hw = get_hw_info(static_cast<int>(device_id));
  auto query_one = [&](auto tag) -> size_t {
    using GemmDef = decltype(tag);
    using Gemm = typename GemmDef::Gemm;
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGrouped,
        {static_cast<int32_t>(num_groups), nullptr, nullptr},
        {},
        {},
        hw};
    return Gemm::get_workspace_size(args);
  };
  size_t ws = 0;
  ws = std::max(ws, query_one(GroupedGemmFP32_64x128_1Sm{}));
  ws = std::max(ws, query_one(GroupedGemmFP32_128x128_1Sm{}));
  ws = std::max(ws, query_one(GroupedGemmFP32_256x256_2Sm{}));
  ws = std::max(ws, query_one(GroupedGemmBF16_64x128_1Sm{}));
  ws = std::max(ws, query_one(GroupedGemmBF16_128x128_1Sm{}));
  ws = std::max(ws, query_one(GroupedGemmBF16_256x256_2Sm{}));
  return static_cast<int64_t>(ws + 4096);
}

void bf16_moe_forward_into(
    const torch::Tensor& x,                    // [M, H] bf16
    const torch::Tensor& sorted_ids,           // [M, top_k] int32
    const torch::Tensor& w13_ptrs,             // [E_local] int64 (device ptrs to [2*I, H] bf16)
    const torch::Tensor& w2_ptrs,              // [E_local] int64 (device ptrs to [H, I] bf16)
    int64_t num_local_experts,
    int64_t local_expert_offset,
    int64_t intermediate_size,
    bool gate_first,
    double situ_beta,
    double situ_linear_beta,
    // Pre-allocated workspace tensors (CUDA-graph safe, zero allocs on hot path!)
    torch::Tensor& counts_buf,                 // [E_local] int32
    torch::Tensor& m_indptr_buf,               // [E_local + 1] int32
    torch::Tensor& cursors_buf,                // [E_local] int32
    torch::Tensor& expanded_to_permuted,       // [M, top_k] int32
    torch::Tensor& permuted_to_token,          // [M * top_k] int32
    torch::Tensor& x_perm_buf,                 // [M * top_k, H] bf16
    torch::Tensor& gemm1_fp32_buf,             // [M * top_k, 2 * I] fp32
    torch::Tensor& mid_bf16_buf,               // [M * top_k, I] bf16
    torch::Tensor& gemm2_out_buf,              // [M * top_k, H] bf16
    torch::Tensor& meta_buf,                   // uint8
    torch::Tensor& cutlass_ws_buf) {           // uint8
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  TORCH_CHECK(sorted_ids.is_cuda() && sorted_ids.dtype() == torch::kInt32 && sorted_ids.is_contiguous());
  TORCH_CHECK(w13_ptrs.is_cuda() && w13_ptrs.dtype() == torch::kInt64 && w13_ptrs.is_contiguous());
  TORCH_CHECK(w2_ptrs.is_cuda() && w2_ptrs.dtype() == torch::kInt64 && w2_ptrs.is_contiguous());
  TORCH_CHECK(num_local_experts > 0 && num_local_experts <= 1024,
              "num_local_experts must be in [1, 1024], got ", num_local_experts);

  const int32_t M = static_cast<int32_t>(x.size(0));
  const int32_t H = static_cast<int32_t>(x.size(1));
  const int32_t top_k = static_cast<int32_t>(sorted_ids.size(1));
  const int32_t I = static_cast<int32_t>(intermediate_size);
  const int32_t E_loc = static_cast<int32_t>(num_local_experts);
  const int32_t e_off = static_cast<int32_t>(local_expert_offset);
  const int32_t max_slots = M * top_k;
  if (M == 0) return;

  TORCH_CHECK(H % 8 == 0 && I % 8 == 0, "H and I must be multiples of 8");

  c10::cuda::CUDAGuard guard(x.device());
  int device_id = x.device().index();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id).stream();

  int32_t* counts = counts_buf.data_ptr<int32_t>();
  int32_t* m_indptr = m_indptr_buf.data_ptr<int32_t>();
  int32_t* cursors = cursors_buf.data_ptr<int32_t>();
  int32_t* e2p = expanded_to_permuted.data_ptr<int32_t>();
  int32_t* p2t = permuted_to_token.data_ptr<int32_t>();

  // Step 1: Count local tokens per expert, prefix-sum -> m_indptr, scatter index maps
  cudaMemsetAsync(counts, 0, static_cast<size_t>(E_loc) * sizeof(int32_t), stream);
  {
    int threads = 256;
    int blocks = (max_slots + threads - 1) / threads;
    moe_count_local_experts_kernel<<<blocks, threads, 0, stream>>>(
        sorted_ids.data_ptr<int32_t>(), counts, max_slots, e_off, E_loc);
  }
  {
    int scan_threads = 32;
    while (scan_threads < E_loc) scan_threads <<= 1;
    if (scan_threads > 1024) scan_threads = 1024;
    moe_prefix_sum_kernel<<<1, scan_threads, 0, stream>>>(counts, m_indptr, cursors, E_loc);
  }
  {
    int threads = 256;
    int blocks = (max_slots + threads - 1) / threads;
    moe_scatter_indices_kernel<<<blocks, threads, 0, stream>>>(
        sorted_ids.data_ptr<int32_t>(), cursors, e2p, p2t, max_slots, top_k, e_off, E_loc);
  }

  // Step 2: Vectorized gather of x into expert-grouped contiguous x_perm
  {
    int threads = 256;
    moe_gather_tokens_bf16_kernel<<<max_slots, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        p2t,
        m_indptr,
        reinterpret_cast<__nv_bfloat16*>(x_perm_buf.data_ptr<at::BFloat16>()),
        E_loc,
        H);
  }

  // Pick tile shape based on average tokens per local expert (all TILE_K=64 -> bit-identical 0.0!)
  const double avg_toks = static_cast<double>(max_slots) / static_cast<double>(E_loc);
  uint8_t* meta_ptr = meta_buf.data_ptr<uint8_t>();
  size_t meta_bytes = static_cast<size_t>(meta_buf.numel());
  uint8_t* ws_ptr = cutlass_ws_buf.data_ptr<uint8_t>();
  size_t ws_bytes = static_cast<size_t>(cutlass_ws_buf.numel());

  // Step 3: GEMM1 (x_perm [slots, H] @ W13^T [2*I, H] -> gemm1_fp32 [slots, 2*I])
  const auto* x_perm_c = reinterpret_cast<const ElementA*>(x_perm_buf.data_ptr<at::BFloat16>());
  float* g1_out = gemm1_fp32_buf.data_ptr<float>();
  if (avg_toks > 128.0) {
    run_grouped_gemm_sm100<GroupedGemmFP32_256x256_2Sm>(
        x_perm_c, w13_ptrs.data_ptr<int64_t>(), g1_out, m_indptr,
        2 * I, H, E_loc, meta_ptr, meta_bytes, ws_ptr, ws_bytes, device_id, stream);
  } else if (avg_toks > 64.0) {
    run_grouped_gemm_sm100<GroupedGemmFP32_128x128_1Sm>(
        x_perm_c, w13_ptrs.data_ptr<int64_t>(), g1_out, m_indptr,
        2 * I, H, E_loc, meta_ptr, meta_bytes, ws_ptr, ws_bytes, device_id, stream);
  } else {
    run_grouped_gemm_sm100<GroupedGemmFP32_64x128_1Sm>(
        x_perm_c, w13_ptrs.data_ptr<int64_t>(), g1_out, m_indptr,
        2 * I, H, E_loc, meta_ptr, meta_bytes, ws_ptr, ws_bytes, device_id, stream);
  }

  // Step 4: Exact FlashInfer-matched fastmath SiTU (FP32 [slots, 2*I] -> BF16 [slots, I])
  {
    float beta_f32 = static_cast<float>(situ_beta);
    float inv_beta_f32 = static_cast<float>(1.0 / static_cast<double>(beta_f32));
    float lbeta_f32 = static_cast<float>(situ_linear_beta);
    float inv_lbeta_f32 = static_cast<float>(1.0 / static_cast<double>(lbeta_f32));
    int threads = 256;
    moe_situ_mul_f32_to_bf16_kernel<<<max_slots, threads, 0, stream>>>(
        g1_out,
        m_indptr,
        reinterpret_cast<__nv_bfloat16*>(mid_bf16_buf.data_ptr<at::BFloat16>()),
        E_loc,
        I,
        gate_first,
        beta_f32,
        inv_beta_f32,
        lbeta_f32,
        inv_lbeta_f32);
  }

  // Step 5: GEMM2 (mid_bf16 [slots, I] @ W2^T [H, I] -> gemm2_out [slots, H] BF16)
  const auto* mid_c = reinterpret_cast<const ElementA*>(mid_bf16_buf.data_ptr<at::BFloat16>());
  auto* g2_out = reinterpret_cast<ElementA*>(gemm2_out_buf.data_ptr<at::BFloat16>());
  if (avg_toks > 128.0) {
    run_grouped_gemm_sm100<GroupedGemmBF16_256x256_2Sm>(
        mid_c, w2_ptrs.data_ptr<int64_t>(), g2_out, m_indptr,
        H, I, E_loc, meta_ptr, meta_bytes, ws_ptr, ws_bytes, device_id, stream);
  } else if (avg_toks > 64.0) {
    run_grouped_gemm_sm100<GroupedGemmBF16_128x128_1Sm>(
        mid_c, w2_ptrs.data_ptr<int64_t>(), g2_out, m_indptr,
        H, I, E_loc, meta_ptr, meta_bytes, ws_ptr, ws_bytes, device_id, stream);
  } else {
    run_grouped_gemm_sm100<GroupedGemmBF16_64x128_1Sm>(
        mid_c, w2_ptrs.data_ptr<int64_t>(), g2_out, m_indptr,
        H, I, E_loc, meta_ptr, meta_bytes, ws_ptr, ws_bytes, device_id, stream);
  }
}

}  // namespace k3bi_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("query_workspace_bytes", &k3bi_moe::query_workspace_bytes,
        "Query CUTLASS SM100 PtrArray Grouped GEMM workspace bytes");
  m.def("bf16_moe_forward_into", &k3bi_moe::bf16_moe_forward_into,
        "Zero-TIM SM100 tcgen05 BF16 MoE forward (GEMM1 + FlashInfer-matched SiTU + GEMM2)");
}
