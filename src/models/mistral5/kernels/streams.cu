// src/models/mistral5/kernels/streams.cu - the wide residual's step: a sublayer's write into the streams and the next
// reads through their norms, one launch; and the squared ReLU with its q8_1 codes
// (basalt/models/mistral5/kernels.hpp). One block per row (Ada: no cluster launch), a slice of kSplit inside it; a thread
// holds the same values of every stream, so the write and the reads need no other thread until the norms' sums, which
// add in a fixed order: a row's bits do not depend on the rows beside it.
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "basalt/throw.hpp"
#include "../../../kernels/cuda/sm_count_cache.hpp"
#include "q8_1_put.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

constexpr int kSplit = 8;      // slices of a row inside one block
constexpr int kThreads = 128;
constexpr int kPer = 4;        // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

// step_kernel for many rows: a row a block of kSplit * kThreads threads (no cluster), slice b of it threads b * kThreads ..
// and the sums in the same order (a slice's warps in order, then the slices in order), so the same bits.
template <bool MX>
__global__ void __launch_bounds__(kSplit * kThreads) step_rows_kernel(const StepArgs a) {
    __shared__ float2 part[kSplit][kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.x, W = a.width, n = W / kSplit, sl = threadIdx.x / kThreads, tt = threadIdx.x % kThreads;
    const int base = sl * n;
    float* x = a.streams + (size_t) r * kStreams * W;
    float v[kStreams][kPer];
    float wr[kStreams], ret[kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int i = base + tt + k * kThreads;
        if (tt + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float f[2][kStreams];
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float o[2][kPer], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const bool in = tt + k * kThreads < n;
#pragma unroll
        for (int j = 0; j < (MX ? 1 : 2); ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < (MX ? 1 : 2); ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kPer; ++k) {
            if (tt + k * kThreads >= n) break;
            const int i = base + tt + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            const size_t col = (size_t) r * W + i;
            if constexpr (MX) {
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out_bf16) {
                // Each projection rounds the normed value directly, before it leaves the register.
                const uint16_t hi = bk::bf16_from_f32(y);
                rd.out_bf16[col] = hi;
                if (rd.out_bf16_lo) {
                    const float hf = __uint_as_float((uint32_t) hi << 16);
                    rd.out_bf16_lo[col] = __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(y, hf)));
                }
                if (rd.out_mx) prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out_mx) {
                prefill::mxfp8::put_block(y, rd.out_mx, col, gridDim.x, W);
            } else if (rd.out) {
                rd.out[col] = y;
                if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            }
        }
    }
}

// Below sm_90 a window's residual step runs over kSplit blocks a row (the same slices, blocks and sums in the same order, so
// the same bits; the slices' sums through device memory: each block writes its own with the launch's number in the same word
// and reads the others' until they carry it). A launch's blocks are few (kSplit a row, kSplitRows rows at most), so those
// waiting never keep the rest off the card. Port of Basalt-4090 c092fbbe4, adapted to this fork's StepArgs/StreamRead.
constexpr int kSplitRows = 32, kSplitSlots = 64;
struct SplitSync {
    uint2 sum[kSplit][2];   // a slice's sum for each read, and the number of the launch that wrote it, in one 64-bit store
};
__device__ SplitSync g_split[kSplitSlots][kSplitRows];   // a launch's slot: launches side by side take different ones

template <int Width>
__global__ void __launch_bounds__(kThreads) step_split_kernel(const StepArgs a, int slot) {
    constexpr bool full = Width != 0;
    constexpr int per = full ? Width / (kSplit * kThreads) : kPer;
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    bk::pdl_wait();
    const int r = blockIdx.y, slice = blockIdx.x;
    const int W = full ? Width : a.width, n = W / kSplit, base = slice * n;
    float wr[kStreams], ret[kStreams], f[2][kStreams];
    if (a.write) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            wr[s] = 2.0f * sigmoidf(a.write[s]);
            ret[s] = 1.0f - a.max_forget * sigmoidf(-a.retain[s]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int s = 0; s < kStreams; ++s) f[j][s] = j < a.reads ? sigmoidf(a.read[j].logit[s]) : 0.f;
    float* x = a.streams + (size_t) r * kStreams * W;
    SplitSync& sy = g_split[slot][r];
    // a row's slices are launched together every time, so each slice's own number is the row's
    const uint32_t tag = threadIdx.x < kSplit ? *(const volatile uint32_t*) &sy.sum[slice][0].y + 1 : 0;
    float o[2][per], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < per; ++k) {
        o[0][k] = o[1][k] = 0.f;
        if (!full && threadIdx.x + k * kThreads >= n) continue;
        const int i = base + threadIdx.x + k * kThreads;
        float u = 0.f, v[kStreams];
        if (a.write) {
            u = a.update[(size_t) r * W + i];
            if (a.update2) u += a.update2[(size_t) r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t) s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t) s * W + i] = xs;
            }
            v[s] = xs;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
#pragma unroll
            for (int s = 0; s < kStreams; ++s) t += f[j][s] * v[s];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;   // no slice of the row writes its number: they stay the same
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (threadIdx.x < kSplit) {
        const auto word = [](float v, uint32_t t) { return (unsigned long long) t << 32 | __float_as_uint(v); };
        if (threadIdx.x == 0) {
            float2 t = make_float2(0.f, 0.f);
            for (int w = 0; w < kThreads / 32; ++w) t.x += part[w].x, t.y += part[w].y;
            *(volatile unsigned long long*) &sy.sum[slice][1] = word(t.y, tag);
            *(volatile unsigned long long*) &sy.sum[slice][0] = word(t.x, tag);
        }
        unsigned long long p0, p1;
        const auto* p = (const volatile unsigned long long*) sy.sum[threadIdx.x];
        do p0 = p[0]; while ((uint32_t) (p0 >> 32) != tag);
        do p1 = p[1]; while ((uint32_t) (p1 >> 32) != tag);
        slice_sum[threadIdx.x] = make_float2(__uint_as_float((uint32_t) p0), __uint_as_float((uint32_t) p1));
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if (!full && threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
        }
    }
}

// y = relu(cap tanh(x / cap))^2 and its q8_1 codes: a warp a block of 32 values
__global__ void relu2_q8_1_kernel(const float* __restrict__ x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n,
                                  float cap) {
    bk::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: only whole warps return
    const float xi = x[i];
    float r = 0.0f;
    if (xi > 0.0f) {
        const float v = fmaxf(cap * tanhf(xi / cap), 0.0f);
        r = v * v;
    }
    if (y) y[i] = r;
    q8_1_put(r, yq, i);
}

}  // namespace

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) basalt::throw_runtime("mistral5 relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(relu2_q8_1_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream, x, y,
                   static_cast<Q81*>(yq), n, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 relu2_q8_1: %s", cudaGetErrorString(e));
}

void stream_step(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                 float max_forget, const StreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (kSplit * 32) != 0 || width > kSplit * kThreads * kPer || n_reads < 0 || n_reads > 2 ||
        (write && !update))
        basalt::throw_runtime("mistral5 stream_step: width, reads or update");
    StepArgs a{streams, update, update2, write, retain, max_forget, eps, width, n_reads, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    const bool gdp = n_reads && reads[n_reads - 1].out_bf16;
    bool plain_reads = true;   // the split kernel writes FP32 rows and their q8_1 codes only
    for (int j = 0; j < n_reads; ++j)
        if (!reads[j].out || reads[j].out_mx || reads[j].out_bf16) plain_reads = false;
    if (!gdp && n_reads == 1 && reads[0].out_mx)
        bk::launch_pdl(step_rows_kernel<true>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    else if (!gdp && plain_reads && rows <= kSplitRows) {   // a window's: 7.2 -> 5.7 us on a 4090, some 70 of them a window
        static std::atomic<uint32_t> launches{0};
        const int slot = (int) (launches.fetch_add(1, std::memory_order_relaxed) % kSplitSlots);
        auto kernel = width == 3072 ? step_split_kernel<3072> : step_split_kernel<0>;
        bk::launch_pdl(kernel, dim3(kSplit, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a, slot);
    } else
        bk::launch_pdl(step_rows_kernel<false>, dim3((unsigned) rows), dim3(kSplit * kThreads), 0, (cudaStream_t) stream, a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 stream_step: %s", cudaGetErrorString(e));
}

namespace {

__global__ void __launch_bounds__(256) copy_rows_to_ptrs_kernel(const float* __restrict__ src,
                                                                float* const* __restrict__ dsts, int width) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    const float* s = src + (size_t) r * width;
    float* d = dsts[r];
    if ((width & 3) == 0 && (((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
        const int w4 = width >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(s);
        float4* d4 = reinterpret_cast<float4*>(d);
        for (int i = threadIdx.x; i < w4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
    }
}

}  // namespace

void copy_rows_to_ptrs(const float* src, float* const* dsts, int rows, int width, void* stream) {
    if (rows <= 0 || width <= 0) return;
    bk::launch_pdl(copy_rows_to_ptrs_kernel, dim3((unsigned) rows), dim3(256), 0, (cudaStream_t) stream, src, dsts, width);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 copy_rows_to_ptrs: %s", cudaGetErrorString(e));
}

}  // namespace basalt::models::mistral5
