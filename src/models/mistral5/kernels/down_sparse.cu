// src/models/mistral5/kernels/down_sparse.cu - see basalt/models/mistral5/down_sparse.hpp.
#include "basalt/models/mistral5/down_sparse.hpp"

#include "basalt/kernels/pdl.hpp"
#include "../../../kernels/cuda/mx_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kWarps = 32;       // a block: one tile of rows and a fifth of the columns, which its warps share
constexpr int kParts = 5;        // blocks a tile: 120 for 3,072 rows, one an SM of a 4090
constexpr int kMaxTiles = 32, kSlots = 16;
constexpr int kAhead = 8;        // columns a warp loads at once

// A thread a 32-value group of a row.
__global__ void pack_kernel(const uint8_t* __restrict__ w, int K, int rows, uint8_t* __restrict__ out) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (g >= K / 32) return;
    const uint8_t* const blk = w + ((size_t) r * (K / 128) + g / 4) * 132;
    for (int i = 0; i < 32; ++i) out[((size_t) g * 32 + i) * rows + r] = blk[4 + (g % 4) * 32 + i];
    out[(size_t) K * rows + (size_t) g * rows + r] = blk[g % 4];
}

// A tile's parts meet here: each writes its sums and counts itself in, and the last one adds all of them in their order.
struct Meet {
    float part[kParts][kSparseRows][kSparseTile];
    uint32_t in;
};
__device__ Meet g_meet[kSlots][kMaxTiles];   // a launch's slot: launches side by side take different ones

__device__ __forceinline__ float ue8m0(uint32_t s) { return __uint_as_float(s << 23); }   // 2^(s - 127); no pack holds 0 or 255

// Block (x, y): rows [128 x, + 128), four a lane, and part y of the columns; its warps share the part's 32-column groups, a column a load
// of a warp's lanes.
template <int T>
__global__ void __launch_bounds__(kWarps * 32) down_sparse_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ X,
                                                                  float* __restrict__ Y, int K, int rows, int slot) {
    __shared__ float part[kWarps][kSparseTile];   // a window row at a time
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = blockIdx.x * kSparseTile + 4 * lane, ng = K / 32;
    const uint8_t* const scales = W + (size_t) K * rows;
    float acc[T][4];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    const int at = blockIdx.y * kWarps + warp, all = kParts * kWarps;
    for (int g = at * ng / all, g1 = (at + 1) * ng / all; g < g1; ++g) {
        uint32_t codes = 0;   // this lane's column: its code in each window row, a byte each
        float d[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint8_t* const b = X + ((size_t) t * ng + g) * 36;
            codes |= (uint32_t) b[4 + lane] << (8 * t);
            d[t] = __half2float(*reinterpret_cast<const __half*>(b));
        }
        uint32_t used = __ballot_sync(0xffffffffu, codes != 0u);
        if (!used) continue;
        const uint32_t sw = *reinterpret_cast<const uint32_t*>(scales + (size_t) g * rows + r0);
        float sum[T][4];
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[t][i] = 0.f;
        while (used) {
            uint32_t q[kAhead], v[kAhead];
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                const int c = __ffs(used) - 1;   // -1: none left, a column of zeros
                used &= used - 1u;
                q[a] = c >= 0 ? __shfl_sync(0xffffffffu, codes, c) : 0u;
                v[a] = c >= 0 ? *reinterpret_cast<const uint32_t*>(W + ((size_t) g * 32 + c) * rows + r0) : 0u;
            }
#pragma unroll
            for (int a = 0; a < kAhead; ++a) {
                const uint32_t lo = bk::mxmma::e4m3x2_half2(v[a] & 0xFFFFu), hi = bk::mxmma::e4m3x2_half2(v[a] >> 16);
                const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&lo)), w1 = __half22float2(*reinterpret_cast<const __half2*>(&hi));
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const float x = (float) (int8_t) (q[a] >> (8 * t));
                    sum[t][0] = fmaf(w0.x, x, sum[t][0]);
                    sum[t][1] = fmaf(w0.y, x, sum[t][1]);
                    sum[t][2] = fmaf(w1.x, x, sum[t][2]);
                    sum[t][3] = fmaf(w1.y, x, sum[t][3]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = ue8m0((sw >> (8 * i)) & 0xFFu);
#pragma unroll
            for (int t = 0; t < T; ++t) acc[t][i] = fmaf(sum[t][i], s * d[t], acc[t][i]);
        }
    }
    Meet& meet = g_meet[slot][blockIdx.x];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if (t) __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) part[warp][4 * lane + i] = acc[t][i];
        __syncthreads();
        if (threadIdx.x < kSparseTile) {
            float s = 0.f;
            for (int w = 0; w < kWarps; ++w) s += part[w][threadIdx.x];
            meet.part[blockIdx.y][t][threadIdx.x] = s;
        }
    }
    __threadfence();
    __shared__ bool last;
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(&meet.in, 1u) == kParts - 1;
        if (last) meet.in = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < kSparseTile * T) {
        const int t = threadIdx.x / kSparseTile, r = threadIdx.x % kSparseTile;
        float s = 0.f;
#pragma unroll
        for (int p = 0; p < kParts; ++p) s += __ldcv(&meet.part[p][t][r]);
        Y[(size_t) t * rows + blockIdx.x * kSparseTile + r] = s;
    }
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

size_t down_sparse_bytes(int K, int rows) { return (size_t) K * rows + (size_t) (K / 32) * rows; }

void down_sparse_pack(const void* mxfp8, int K, int rows, void* out, void* stream) {
    pack_kernel<<<dim3((unsigned) (K / 32 + 127) / 128, (unsigned) rows), 128, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(mxfp8), K, rows,
                                                                                                       static_cast<uint8_t*>(out));
    check("down_sparse_pack");
}

void down_sparse(const void* packed, const void* x_q8_1, float* y, int K, int rows, int ncols, void* stream) {
    if (ncols < 1 || ncols > kSparseRows || K % 128 || rows % kSparseTile || rows / kSparseTile > kMaxTiles) throw std::runtime_error("mistral5 down_sparse: the shape");
    static std::atomic<uint32_t> launches{0};
    const int slot = (int) (launches.fetch_add(1, std::memory_order_relaxed) % kSlots);
    const auto launch = [&](auto kernel) {
        bk::launch_pdl(kernel, dim3((unsigned) (rows / kSparseTile), kParts), dim3(kWarps * 32), 0, (cudaStream_t) stream, static_cast<const uint8_t*>(packed),
                       static_cast<const uint8_t*>(x_q8_1), y, K, rows, slot);
    };
    if (ncols == 1) launch(down_sparse_kernel<1>);
    else if (ncols == 2) launch(down_sparse_kernel<2>);
    else if (ncols == 3) launch(down_sparse_kernel<3>);
    else launch(down_sparse_kernel<4>);
    check("down_sparse");
}

}  // namespace basalt::models::mistral5
