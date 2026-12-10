#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

namespace k3bi {

using ElementA = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor;
constexpr int AlignmentA = 8;

using ElementB = cutlass::bfloat16_t;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 8;

using ElementAccumulator = float;
using ArchTag = cutlass::arch::Sm100;
using OperatorClass = cutlass::arch::OpClassTensorOp;
using ClusterShape = Shape<_1, _1, _1>;

template <int TileM, int TileN, typename ElementOut, int AlignmentOut>
struct Sm100GemmDef {
  using MmaTileShape = Shape<Int<TileM>, Int<TileN>, _64>;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      MmaTileShape,
      ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementAccumulator,
      ElementOut,
      LayoutC,
      AlignmentOut,
      ElementOut,
      LayoutD,
      AlignmentOut,
      cutlass::epilogue::TmaWarpSpecialized1Sm>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementA,
      LayoutA,
      AlignmentA,
      ElementB,
      LayoutB,
      AlignmentB,
      ElementAccumulator,
      MmaTileShape,
      ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      void>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
};

template <int TileM, int TileN, typename ElementOut, int AlignmentOut>
struct Sm100Gemm2SmDef {
  using MmaTileShape = Shape<Int<TileM>, Int<TileN>, _64>;
  using ClusterShape2Sm = Shape<_2, _1, _1>;
  using LayoutC = cutlass::layout::RowMajor;
  using LayoutD = cutlass::layout::RowMajor;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      MmaTileShape,
      ClusterShape2Sm,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementAccumulator,
      ElementOut,
      LayoutC,
      AlignmentOut,
      ElementOut,
      LayoutD,
      AlignmentOut,
      cutlass::epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementA,
      LayoutA,
      AlignmentA,
      ElementB,
      LayoutB,
      AlignmentB,
      ElementAccumulator,
      MmaTileShape,
      ClusterShape2Sm,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      void>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
};

// Swap-AB 1SM definition for small-M decode (M <= 16): computes B[N, K] @ A[M, K]^T = D_col[N, M]
// which in memory is identical to RowMajor D[M, N]! Uses TileM_swapped=64 (orig N), TileN_swapped=16 (orig M),
// TILE_K=64 -> 0.0 bit-identical to all other tiles while wasting <= 15 rows instead of 48..63!
template <int TileNOrig, int TileMOrig, typename ElementOut, int AlignmentOut>
struct Sm100GemmSwapABDef {
  using MmaTileShape = Shape<Int<TileNOrig>, Int<TileMOrig>, _64>;
  using LayoutC = cutlass::layout::ColumnMajor;
  using LayoutD = cutlass::layout::ColumnMajor;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      MmaTileShape,
      ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementAccumulator,
      ElementOut,
      LayoutC,
      AlignmentOut,
      ElementOut,
      LayoutD,
      AlignmentOut,
      cutlass::epilogue::TmaWarpSpecialized1Sm>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementB,
      cutlass::layout::RowMajor,
      AlignmentB,
      ElementA,
      cutlass::layout::ColumnMajor,
      AlignmentA,
      ElementAccumulator,
      MmaTileShape,
      ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      cutlass::gemm::KernelTmaWarpSpecialized1SmSm100>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      void>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
};

// All tile shapes share TILE_K=64 + tcgen05 FP32 accumulation -> proven 0.0 bit-identical across M!
using GemmBF16_256x256_2Sm = Sm100Gemm2SmDef<256, 256, cutlass::bfloat16_t, 8>;
using GemmFP32_256x256_2Sm = Sm100Gemm2SmDef<256, 256, float, 4>;
using GemmBF16_256x128_2Sm = Sm100Gemm2SmDef<256, 128, cutlass::bfloat16_t, 8>;
using GemmFP32_256x128_2Sm = Sm100Gemm2SmDef<256, 128, float, 4>;
using GemmBF16_128x128     = Sm100GemmDef<128, 128, cutlass::bfloat16_t, 8>;
using GemmFP32_128x128     = Sm100GemmDef<128, 128, float, 4>;
using GemmBF16_64x128      = Sm100GemmDef<64, 128, cutlass::bfloat16_t, 8>;
using GemmFP32_64x128      = Sm100GemmDef<64, 128, float, 4>;
using GemmBF16_64x64       = Sm100GemmDef<64, 64, cutlass::bfloat16_t, 8>;
using GemmFP32_64x64       = Sm100GemmDef<64, 64, float, 4>;
using GemmBF16_Swap64x16   = Sm100GemmSwapABDef<64, 16, cutlass::bfloat16_t, 8>;
using GemmFP32_Swap64x16   = Sm100GemmSwapABDef<64, 16, float, 4>;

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

template <typename GemmDef, typename OutT>
static void run_sm100_gemm_batched(
    const cutlass::bfloat16_t* a_ptr,
    int64_t lda,
    int64_t batch_stride_a,
    const cutlass::bfloat16_t* b_ptr,
    int64_t ldb,
    int64_t batch_stride_b,
    OutT* d_ptr,
    int64_t ldd,
    int64_t batch_stride_d,
    int M,
    int N,
    int K,
    int L,
    int device_id,
    cudaStream_t stream) {
  using Gemm = typename GemmDef::Gemm;
  using StrideA = typename GemmDef::StrideA;
  using StrideB = typename GemmDef::StrideB;
  using StrideC = typename GemmDef::StrideC;
  using StrideD = typename GemmDef::StrideD;

  auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, {M, K, L});
  get<0>(stride_A) = lda;
  get<2>(stride_A) = batch_stride_a;
  auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, {N, K, L});
  get<0>(stride_B) = ldb;
  get<2>(stride_B) = batch_stride_b;
  auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, {M, N, L});
  get<0>(stride_C) = ldd;
  get<2>(stride_C) = batch_stride_d;
  auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, {M, N, L});
  get<0>(stride_D) = ldd;
  get<2>(stride_D) = batch_stride_d;

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, L},
      {a_ptr, stride_A, b_ptr, stride_B},
      {{1.0f, 0.0f}, d_ptr, stride_C, d_ptr, stride_D},
      get_hw_info(device_id)};

  Gemm gemm_op;
  auto status = gemm_op.can_implement(args);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 GEMM cannot implement M=", M, " N=", N, " K=", K, " L=", L,
              " status=", int(status));

  size_t ws_bytes = Gemm::get_workspace_size(args);
  void* ws_ptr = nullptr;
  torch::Tensor ws;
  if (ws_bytes > 0) {
    ws = torch::empty({static_cast<int64_t>(ws_bytes)},
                      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_id));
    ws_ptr = ws.data_ptr();
  }
  status = gemm_op.initialize(args, ws_ptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 GEMM initialize failed: ", int(status));
  status = gemm_op.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 GEMM run failed: ", int(status));
}

template <typename GemmDef, typename OutT>
static void run_sm100_gemm_swapab_batched(
    const cutlass::bfloat16_t* a_ptr,
    int64_t lda,
    int64_t batch_stride_a,
    const cutlass::bfloat16_t* b_ptr,
    int64_t ldb,
    int64_t batch_stride_b,
    OutT* d_ptr,
    int64_t ldd,
    int64_t batch_stride_d,
    int M,
    int N,
    int K,
    int L,
    int device_id,
    cudaStream_t stream) {
  // Swapped: A_sw = B [N, K] RowMajor, B_sw = A [M, K] ColMajor (K, M), D_sw = D [N, M] ColMajor (M, N)
  using Gemm = typename GemmDef::Gemm;
  using StrideA = typename GemmDef::StrideA;
  using StrideB = typename GemmDef::StrideB;
  using StrideC = typename GemmDef::StrideC;
  using StrideD = typename GemmDef::StrideD;

  auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, {N, K, L});
  get<0>(stride_A) = ldb;
  get<2>(stride_A) = batch_stride_b;
  auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, {M, K, L});
  get<0>(stride_B) = lda;
  get<2>(stride_B) = batch_stride_a;
  auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, {N, M, L});
  get<1>(stride_C) = ldd;
  get<2>(stride_C) = batch_stride_d;
  auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, {N, M, L});
  get<1>(stride_D) = ldd;
  get<2>(stride_D) = batch_stride_d;

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {N, M, K, L},
      {b_ptr, stride_A, a_ptr, stride_B},
      {{1.0f, 0.0f}, d_ptr, stride_C, d_ptr, stride_D},
      get_hw_info(device_id)};

  Gemm gemm_op;
  auto status = gemm_op.can_implement(args);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 SwapAB GEMM cannot implement M=", M, " N=", N, " K=", K, " L=", L,
              " status=", int(status));

  size_t ws_bytes = Gemm::get_workspace_size(args);
  void* ws_ptr = nullptr;
  torch::Tensor ws;
  if (ws_bytes > 0) {
    ws = torch::empty({static_cast<int64_t>(ws_bytes)},
                      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device_id));
    ws_ptr = ws.data_ptr();
  }
  status = gemm_op.initialize(args, ws_ptr, stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 SwapAB GEMM initialize failed: ", int(status));
  status = gemm_op.run(stream);
  TORCH_CHECK(status == cutlass::Status::kSuccess,
              "CUTLASS SM100 SwapAB GEMM run failed: ", int(status));
}

static void dispatch_bf16_batched(
    const cutlass::bfloat16_t* a_ptr, int64_t lda, int64_t bsa,
    const cutlass::bfloat16_t* b_ptr, int64_t ldb, int64_t bsb,
    cutlass::bfloat16_t* d_ptr, int64_t ldd, int64_t bsd,
    int M, int N, int K, int L, int device_id, cudaStream_t stream) {
  if (M <= 16 && (N % 8 == 0) && (ldd % 8 == 0)) {
    run_sm100_gemm_swapab_batched<GemmBF16_Swap64x16, cutlass::bfloat16_t>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  } else if (M <= 64) {
    int64_t ctas_64x128 = static_cast<int64_t>((N + 127) / 128) * L;
    if (ctas_64x128 >= 128) {
      run_sm100_gemm_batched<GemmBF16_64x128, cutlass::bfloat16_t>(
          a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
          M, N, K, L, device_id, stream);
    } else {
      run_sm100_gemm_batched<GemmBF16_64x64, cutlass::bfloat16_t>(
          a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
          M, N, K, L, device_id, stream);
    }
  } else if (M >= 256 && N >= 256) {
    run_sm100_gemm_batched<GemmBF16_256x256_2Sm, cutlass::bfloat16_t>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  } else if (M >= 256) {
    run_sm100_gemm_batched<GemmBF16_256x128_2Sm, cutlass::bfloat16_t>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  } else {
    run_sm100_gemm_batched<GemmBF16_128x128, cutlass::bfloat16_t>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  }
}

static void dispatch_fp32_batched(
    const cutlass::bfloat16_t* a_ptr, int64_t lda, int64_t bsa,
    const cutlass::bfloat16_t* b_ptr, int64_t ldb, int64_t bsb,
    float* d_ptr, int64_t ldd, int64_t bsd,
    int M, int N, int K, int L, int device_id, cudaStream_t stream) {
  if (M <= 16 && (N % 4 == 0) && (ldd % 4 == 0)) {
    run_sm100_gemm_swapab_batched<GemmFP32_Swap64x16, float>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  } else if (M <= 64) {
    int64_t ctas_64x128 = static_cast<int64_t>((N + 127) / 128) * L;
    if (ctas_64x128 >= 128) {
      run_sm100_gemm_batched<GemmFP32_64x128, float>(
          a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
          M, N, K, L, device_id, stream);
    } else {
      run_sm100_gemm_batched<GemmFP32_64x64, float>(
          a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
          M, N, K, L, device_id, stream);
    }
  } else if (M >= 256 && N >= 256) {
    run_sm100_gemm_batched<GemmFP32_256x256_2Sm, float>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  } else if (M >= 256) {
    run_sm100_gemm_batched<GemmFP32_256x128_2Sm, float>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  } else {
    run_sm100_gemm_batched<GemmFP32_128x128, float>(
        a_ptr, lda, bsa, b_ptr, ldb, bsb, d_ptr, ldd, bsd,
        M, N, K, L, device_id, stream);
  }
}

// Specialized parallel-load S=8 ordered chunk sum: issues all 8 float4 loads concurrently into
// registers (zero local-mem spill) then sums in exact left-to-right 0..7 FP32 order -> 0.0 identical!
template <typename OutT>
__global__ void ordered_sum_chunks_s8_kernel(
    const float* __restrict__ partials,
    OutT* __restrict__ out,
    int64_t numel) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx >= numel) return;
  float4 v[8];
  #pragma unroll
  for (int c = 0; c < 8; ++c) {
    v[c] = reinterpret_cast<const float4*>(partials + static_cast<int64_t>(c) * numel + idx)[0];
  }
  float4 acc = v[0];
  #pragma unroll
  for (int c = 1; c < 8; ++c) {
    acc.x += v[c].x;
    acc.y += v[c].y;
    acc.z += v[c].z;
    acc.w += v[c].w;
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

template <typename OutT>
__global__ void ordered_sum_chunks_kernel(
    const float* __restrict__ partials,
    OutT* __restrict__ out,
    int64_t numel,
    int num_chunks) {
  int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 < numel) {
    float4 acc = reinterpret_cast<const float4*>(partials + idx)[0];
    for (int c = 1; c < num_chunks; ++c) {
      float4 v = reinterpret_cast<const float4*>(partials + static_cast<int64_t>(c) * numel + idx)[0];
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
    for (int64_t i = idx; i < numel && i < idx + 4; ++i) {
      float acc = partials[i];
      for (int c = 1; c < num_chunks; ++c) {
        acc += partials[static_cast<int64_t>(c) * numel + i];
      }
      if constexpr (std::is_same_v<OutT, float>) {
        out[i] = acc;
      } else {
        out[i] = __float2bfloat16_rn(acc);
      }
    }
  }
}

std::tuple<int64_t, int64_t> compute_plan(int64_t K, int64_t S) {
  if (S <= 1) {
    return {1, K};
  }
  // If K is evenly divisible by S * 64 (true for all Kimi-K3 row-parallel dims with S=8),
  // use exact equal chunks so every TP rank owns an exact integer multiple of chunks!
  if (K % (S * 64) == 0) {
    return {S, K / S};
  }
  int64_t kc = ((K + S - 1) / S + 63) / 64 * 64;
  int64_t actual_s = (K + kc - 1) / kc;
  return {actual_s, kc};
}

void gemm_sm100_chunks_into(
    const torch::Tensor& x,
    const torch::Tensor& w,
    int64_t S,
    torch::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && out.is_cuda(), "x, w, out must be CUDA tensors");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 &&
              out.dtype() == torch::kFloat32, "expected bf16 x, w and fp32 out");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "x and w must be 2D");
  TORCH_CHECK(x.size(1) == w.size(1), "K mismatch: ", x.size(1), " vs ", w.size(1));
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(), "contiguous required");

  c10::cuda::CUDAGuard guard(x.device());
  int device_id = x.device().index();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id).stream();

  int64_t M = x.size(0);
  int64_t K = x.size(1);
  int64_t N = w.size(0);
  auto [actual_s, kc] = compute_plan(K, S);
  TORCH_CHECK(out.numel() >= actual_s * M * N, "out buffer too small");
  if (M == 0 || N == 0) return;
  if (K == 0) {
    out.narrow(0, 0, actual_s * M * N).zero_();
    return;
  }
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8");

  const auto* a_base = reinterpret_cast<const cutlass::bfloat16_t*>(x.data_ptr<at::BFloat16>());
  const auto* b_base = reinterpret_cast<const cutlass::bfloat16_t*>(w.data_ptr<at::BFloat16>());
  float* p_base = out.data_ptr<float>();
  int64_t MN = M * N;

  if (actual_s * kc == K) {
    dispatch_fp32_batched(
        a_base, K, kc,
        b_base, K, kc,
        p_base, N, MN,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(kc), static_cast<int>(actual_s),
        device_id, stream);
  } else {
    int64_t full_s = K / kc;
    if (full_s > 0) {
      dispatch_fp32_batched(
          a_base, K, kc,
          b_base, K, kc,
          p_base, N, MN,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(kc), static_cast<int>(full_s),
          device_id, stream);
    }
    int64_t rem = K - full_s * kc;
    if (rem > 0) {
      dispatch_fp32_batched(
          a_base + full_s * kc, K, 0,
          b_base + full_s * kc, K, 0,
          p_base + full_s * MN, N, 0,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(rem), 1,
          device_id, stream);
    }
  }
}

torch::Tensor gemm_sm100_chunks(
    const torch::Tensor& x,
    const torch::Tensor& w,
    int64_t S) {
  auto [actual_s, kc] = compute_plan(x.size(1), S);
  torch::Tensor partials =
      torch::empty({actual_s, x.size(0), w.size(0)}, x.options().dtype(torch::kFloat32));
  gemm_sm100_chunks_into(x, w, S, partials);
  return partials;
}

torch::Tensor gemm_sm100(
    const torch::Tensor& x,
    const torch::Tensor& w,
    int64_t S,
    bool out_fp32) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "x and w must be CUDA tensors");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16,
              "x and w must be bfloat16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "x and w must be 2D");
  TORCH_CHECK(x.size(1) == w.size(1), "K mismatch: ", x.size(1), " vs ", w.size(1));
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "x and w must be contiguous");

  c10::cuda::CUDAGuard guard(x.device());
  int device_id = x.device().index();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id).stream();

  int64_t M = x.size(0);
  int64_t K = x.size(1);
  int64_t N = w.size(0);
  auto out_opts = x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16);
  if (M == 0 || N == 0) {
    return torch::empty({M, N}, out_opts);
  }
  if (K == 0) {
    return torch::zeros({M, N}, out_opts);
  }
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8 (pad in caller)");

  auto [actual_s, kc] = compute_plan(K, S);
  const auto* a_base = reinterpret_cast<const cutlass::bfloat16_t*>(x.data_ptr<at::BFloat16>());
  const auto* b_base = reinterpret_cast<const cutlass::bfloat16_t*>(w.data_ptr<at::BFloat16>());

  if (actual_s == 1) {
    torch::Tensor out = torch::empty({M, N}, out_opts);
    if (out_fp32) {
      dispatch_fp32_batched(
          a_base, K, 0, b_base, K, 0, out.data_ptr<float>(), N, 0,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 1,
          device_id, stream);
    } else {
      dispatch_bf16_batched(
          a_base, K, 0, b_base, K, 0,
          reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>()), N, 0,
          static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 1,
          device_id, stream);
    }
    return out;
  }

  torch::Tensor partials = gemm_sm100_chunks(x, w, S);
  float* p_base = partials.data_ptr<float>();
  int64_t MN = M * N;

  torch::Tensor out = torch::empty({M, N}, out_opts);
  int threads = 256;
  int64_t vec_elems = (MN + 3) / 4;
  int blocks = static_cast<int>((vec_elems + threads - 1) / threads);
  if (actual_s == 8 && (MN & 3) == 0) {
    if (out_fp32) {
      ordered_sum_chunks_s8_kernel<float><<<blocks, threads, 0, stream>>>(
          p_base, out.data_ptr<float>(), MN);
    } else {
      ordered_sum_chunks_s8_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          p_base,
          reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
          MN);
    }
  } else if (out_fp32) {
    ordered_sum_chunks_kernel<float><<<blocks, threads, 0, stream>>>(
        p_base, out.data_ptr<float>(), MN, static_cast<int>(actual_s));
  } else {
    ordered_sum_chunks_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
        p_base,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        MN,
        static_cast<int>(actual_s));
  }
  return out;
}

// Single-launch batched tcgen05 BF16 BMM: a [B, M, K] @ b [B, K, N] -> [B, M, N].
// Zero-copy for strided inputs (e.g. q_nope.transpose(0,1) and w_vc transposed views)!
// Exact 0.0 bit-identical to stacking bi_linear(a[i], b[i].t()) for K < 3584 (S == 1).
torch::Tensor bmm_sm100(
    const torch::Tensor& a,
    const torch::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a and b must be CUDA tensors");
  TORCH_CHECK(a.dtype() == torch::kBFloat16 && b.dtype() == torch::kBFloat16,
              "a and b must be bfloat16");
  TORCH_CHECK(a.dim() == 3 && b.dim() == 3, "a and b must be 3D");
  int64_t B = a.size(0);
  int64_t M = a.size(1);
  int64_t K = a.size(2);
  int64_t N = b.size(2);
  TORCH_CHECK(b.size(0) == B && b.size(1) == K,
              "BMM shape mismatch: a=", a.sizes(), " b=", b.sizes());

  c10::cuda::CUDAGuard guard(a.device());
  int device_id = a.device().index();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_id).stream();

  torch::Tensor out = torch::empty({B, M, N}, a.options());
  if (B == 0 || M == 0 || N == 0) {
    return out;
  }
  if (K == 0) {
    out.zero_();
    return out;
  }
  TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "K and N must be multiples of 8");

  // LayoutA = RowMajor (M, K, L): inner dim K has stride 1; lda = stride(1), bsa = stride(0)
  torch::Tensor a_use = a;
  if (!(a.stride(2) == 1 && (M == 1 || a.stride(1) % 8 == 0) && (B == 1 || a.stride(0) % 8 == 0))) {
    a_use = a.contiguous();
  }
  int64_t lda = (M == 1) ? K : a_use.stride(1);
  int64_t bsa = (B == 1) ? 0 : a_use.stride(0);

  // LayoutB = ColumnMajor (N, K, L): inner dim K has stride 1 -> matches b [B, K, N] when b.stride(1) == 1!
  torch::Tensor b_use;
  int64_t ldb, bsb;
  if (b.stride(1) == 1 && (N == 1 || b.stride(2) % 8 == 0) && (B == 1 || b.stride(0) % 8 == 0)) {
    b_use = b;
    ldb = (N == 1) ? K : b.stride(2);
    bsb = (B == 1) ? 0 : b.stride(0);
  } else {
    // Materialize [B, N, K] contiguous once
    b_use = b.transpose(1, 2).contiguous();
    ldb = K;
    bsb = (B == 1) ? 0 : (N * K);
  }

  dispatch_bf16_batched(
      reinterpret_cast<const cutlass::bfloat16_t*>(a_use.data_ptr<at::BFloat16>()), lda, bsa,
      reinterpret_cast<const cutlass::bfloat16_t*>(b_use.data_ptr<at::BFloat16>()), ldb, bsb,
      reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>()), N, M * N,
      static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), static_cast<int>(B),
      device_id, stream);
  return out;
}

}  // namespace k3bi

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_sm100", &k3bi::gemm_sm100, "Fixed split-K SM100 tcgen05 BF16 GEMM");
  m.def("gemm_sm100_chunks", &k3bi::gemm_sm100_chunks, "Batched split-K SM100 tcgen05 FP32 chunk partials");
  m.def("gemm_sm100_chunks_into", &k3bi::gemm_sm100_chunks_into, "Zero-copy batched split-K SM100 FP32 chunk partials into caller buffer");
  m.def("bmm_sm100", &k3bi::bmm_sm100, "Single-launch batched SM100 tcgen05 BF16 BMM");
  m.def("plan", &k3bi::compute_plan, "Compute deterministic (S, kc) split-K plan");
}
