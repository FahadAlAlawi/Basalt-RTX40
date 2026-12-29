// src/kernels/cuda/dense_ops.cu - see include/basalt/kernels/dense_ops.hpp.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "philox.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <type_traits>

#include <algorithm>
#include <cmath>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

// Thread-block clusters exist from compute capability 9.0: below it (the 8.9 build, or a device pass under 9.0) the
// cluster form of the GDN gating product traps and gdn_gating_proj launches its flat form (the same bits).
#define GP_NO_CLUSTER 1

#include "dense_ops_common.cuh"
#include "dense_ops_rows.cuh"
#include "dense_ops_attn_prep.cuh"
#include "dense_ops_candidates.cuh"
#include "dense_ops_attn_gate.cuh"

namespace basalt::kernels {

namespace {

// The flat form, below compute capability 9.0: a block of GP_S warps per 16 tokens, warp q running the cluster form's
// rank q (its K slice: the cluster kernel's loop, copied, so the cluster kernel's own source and its 12.0 code stay
// upstream's) for the same 16 tokens; the GP_S partial sums meet in shared memory and add in rank order, and the gates
// are the same expressions, so every gate is the cluster form's arithmetic.  12.0 runs the cluster form.
template <class In, int GP_HV>
__global__ void __launch_bounds__(32 * GP_S)
    gdn_gating_proj_flat_kernel(const In* __restrict__ x, const uint16_t* __restrict__ w, const float* __restrict__ dt,
                                const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                int64_t T, int64_t K) {
    constexpr int GP_NF = 2 * GP_HV / 8;
    // gate and beta meet in the same buffer one half at a time, so the flat form's partial sums stay under sm_89's
    // 48 KiB (the 64-head form's full 2 x GP_HV slice is 64 KiB, over the limit).
    __shared__ __align__(16) float part[GP_S][16][GP_HV];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int rank = warp;
    const int64_t tile0 = (int64_t) blockIdx.x * 16, t0 = tile0;
    const int64_t kslice = K / GP_S, kbeg = rank * kslice;
    const int64_t ta = min(t0 + g, T - 1), tb = min(t0 + g + 8, T - 1);
    // thread c reads 8 consecutive k per 32 (an mma step takes them as the pairs 0,1 and 2,3: the k order inside a step is
    // free), so the four lanes of a row read 128 contiguous bytes of x and 64 of w, one wide load each
    const In* xa = x + ta * K + kbeg + 8 * c;
    const In* xb = x + tb * K + kbeg + 8 * c;
    const uint16_t* wp = w + (int64_t) g * K + kbeg + 8 * c;   // row 8 j + g of the 96
    float acc[GP_NF][4] = {};
    float4 qx[GP_AHEAD][4];   // the loads run GP_AHEAD steps of 32 k ahead of the products (a register queue)
    uint4 qw[GP_AHEAD][GP_NF];
    auto fetch = [&](int d, int64_t k) {
        if constexpr (sizeof(In) == 4) {
            qx[d][0] = *reinterpret_cast<const float4*>(xa + k);
            qx[d][1] = *reinterpret_cast<const float4*>(xa + k + 4);
            qx[d][2] = *reinterpret_cast<const float4*>(xb + k);
            qx[d][3] = *reinterpret_cast<const float4*>(xb + k + 4);
        } else {   // the eight BF16 values as raw bits in the first two queue slots
            const uint4 ua = *reinterpret_cast<const uint4*>(xa + k), ub = *reinterpret_cast<const uint4*>(xb + k);
            qx[d][0] = *reinterpret_cast<const float4*>(&ua);
            qx[d][2] = *reinterpret_cast<const float4*>(&ub);
        }
#pragma unroll
        for (int j = 0; j < GP_NF; ++j) qw[d][j] = *reinterpret_cast<const uint4*>(wp + (int64_t) 8 * j * K + k);
    };
    auto bf2 = [](float lo, float hi) { return __floats2bfloat162_rn(lo, hi); };
    auto bits = [](__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); };
#pragma unroll
    for (int d = 0; d < GP_AHEAD; ++d) fetch(d, 32 * d);
    for (int64_t k = 0; k < kslice; k += 32 * GP_AHEAD) {
#pragma unroll
        for (int d = 0; d < GP_AHEAD; ++d) {
            float4 fx[4];
            uint4 wv[GP_NF];
#pragma unroll
            for (int i = 0; i < 4; ++i) fx[i] = qx[d][i];
#pragma unroll
            for (int j = 0; j < GP_NF; ++j) wv[j] = qw[d][j];
            if (k + 32 * (GP_AHEAD + d) < kslice) fetch(d, k + 32 * (GP_AHEAD + d));
#pragma unroll
            for (int step = 0; step < 2; ++step) {   // x = hi + lo, both BF16 (about 17 bits of x), one m16n8k16 each
                if constexpr (sizeof(In) == 2) {   // BF16 x: the codes themselves, one term
                    const uint4 ua = *reinterpret_cast<const uint4*>(&fx[0]), ub = *reinterpret_cast<const uint4*>(&fx[2]);
                    const unsigned h0 = step ? ua.z : ua.x, h1 = step ? ub.z : ub.x, h2 = step ? ua.w : ua.y, h3 = step ? ub.w : ub.y;
#pragma unroll
                    for (int j = 0; j < GP_NF; ++j) {
                        const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                     : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(b0), "r"(b1));
                    }
                    continue;
                }
                const float4 xa4 = fx[step], xb4 = fx[2 + step];
                const __nv_bfloat162 ha0 = bf2(xa4.x, xa4.y), ha1 = bf2(xa4.z, xa4.w);
                const __nv_bfloat162 hb0 = bf2(xb4.x, xb4.y), hb1 = bf2(xb4.z, xb4.w);
                const unsigned hi0 = bits(ha0), hi1 = bits(hb0), hi2 = bits(ha1), hi3 = bits(hb1);
                const unsigned lo0 = bits(bf2(xa4.x - __low2float(ha0), xa4.y - __high2float(ha0)));
                const unsigned lo1 = bits(bf2(xb4.x - __low2float(hb0), xb4.y - __high2float(hb0)));
                const unsigned lo2 = bits(bf2(xa4.z - __low2float(ha1), xa4.w - __high2float(ha1)));
                const unsigned lo3 = bits(bf2(xb4.z - __low2float(hb1), xb4.w - __high2float(hb1)));
#pragma unroll
                for (int j = 0; j < GP_NF; ++j) {
                    const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(lo0), "r"(lo1), "r"(lo2), "r"(lo3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(hi0), "r"(hi1), "r"(hi2), "r"(hi3), "r"(b0), "r"(b1));
                }
            }
        }
    }
    // gate and beta in two passes: the gate half (heads 0 .. GP_HV - 1) writes, reduces and emits first, then the beta
    // half reuses the same buffer. Each half sums its GP_S ranks in order, so the bits are the cluster form's.
#pragma unroll
    for (int j = 0; j < GP_NF / 2; ++j) {
        *reinterpret_cast<float2*>(&part[warp][g][8 * j + 2 * c]) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(&part[warp][g + 8][8 * j + 2 * c]) = make_float2(acc[j][2], acc[j][3]);
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * GP_HV; idx += 32 * GP_S) {
        const int tl = idx / GP_HV, h = idx % GP_HV;
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < GP_S; ++q) a += part[q][tl][h];
        const int64_t t = tile0 + tl;
        if (t >= T) continue;
        const float v = a + dt[h];
        gate[t * GP_HV + h] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < GP_NF / 2; ++j) {
        *reinterpret_cast<float2*>(&part[warp][g][8 * j + 2 * c]) = make_float2(acc[GP_NF / 2 + j][0], acc[GP_NF / 2 + j][1]);
        *reinterpret_cast<float2*>(&part[warp][g + 8][8 * j + 2 * c]) = make_float2(acc[GP_NF / 2 + j][2], acc[GP_NF / 2 + j][3]);
    }
    __syncthreads();
    for (int idx = tid; idx < 16 * GP_HV; idx += 32 * GP_S) {
        const int tl = idx / GP_HV, h = idx % GP_HV;
        float b = 0.f;
#pragma unroll
        for (int q = 0; q < GP_S; ++q) b += part[q][tl][h];
        const int64_t t = tile0 + tl;
        if (t >= T) continue;
        beta[t * GP_HV + h] = 1.0f / (1.0f + __expf(-b));
    }
}

}  // namespace

// the current device has thread-block clusters (compute capability 9.0+), per device
static bool gp_clusters() {
    static std::atomic<signed char> known[64];   // per device: 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    signed char k = known[dev].load(std::memory_order_acquire);
    if (k == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        k = major >= 9 ? 2 : 1;
        known[dev].store(k, std::memory_order_release);
    }
    return k == 2;
}

template <class In, int GP_HV>
static void gating_launch(const In* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                          int64_t T, int64_t K, void* stream) {
    if (gp_clusters())
        gdn_gating_proj_kernel<In, GP_HV><<<dim3((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S), 128, 0, (cudaStream_t) stream>>>(
            x, w_ab, dt, ssm_a, gate, beta, T, K);
    else
        gdn_gating_proj_flat_kernel<In, GP_HV><<<(unsigned) ((T + 15) / 16), 32 * GP_S, 0, (cudaStream_t) stream>>>(
            x, w_ab, dt, ssm_a, gate, beta, T, K);
}

void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, out, cols, ld_out > 0 ? ld_out : cols, eps);
    check("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, x, y, scale, n);
    check("add_scaled");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_rows_bf16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), w, out,
                                                                                  cols, eps);
    check("rms_norm_rows");
}
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_bf16_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, reinterpret_cast<__nv_bfloat16*>(x), y,
               scale, n);
    check("add_scaled");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, reinterpret_cast<__nv_bfloat16*>(y), n);
    check("to_bf16");
}
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f32_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), y, n);
    check("to_f32");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0 || scale == nullptr) return;
    scale_values_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(y, scale, n);
    check("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_scaled_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, sg, su, h, rows, width,
               ld_gu);
    check("swiglu_scaled");
}

void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_bf16_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, (uint16_t*) h, rows,
               width, ld_gu);
    check("swiglu_bf16");
}

void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width, int64_t ld_gu,
                    void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_clamped_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, limit, h, rows,
               width, ld_gu);
    check("swiglu_clamped");
}

void swiglu_clamped_q8_1(const float* g, const float* u, float limit, void* x_q8_1, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % 32 != 0) { basalt::log::error("basalt", "swiglu_clamped_q8_1: n %lld", (long long) n); std::exit(1); }
    launch_pdl(swiglu_clamped_q8_1_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, g, u, limit,
               static_cast<Q81Fm*>(x_q8_1), n);
    check("swiglu_clamped_q8_1");
}

void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles) {
    if (T <= 0) return;
    if (K % 8 != 0) { basalt::log::error("basalt", "bf16_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (tiles && N <= 64 && K >= 1024 && K % RT_KC == 0) {   // few outputs over a long K: a warp per 8 outputs, x staged once
        bf16_rows_dot_tiles_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + 8 * RT_W - 1) / (8 * RT_W))), 32 * RT_W, 0,
                                     (cudaStream_t) stream>>>(x, w, y, T, N, K);
        check("bf16_rows_dot");
        return;
    }
    bf16_rows_dot_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + RD_N - 1) / RD_N)), 32, 0,
                           (cudaStream_t) stream>>>(x, w, y, T, N, K);
    check("bf16_rows_dot");
}

namespace {
template <typename W>
void f32_rows_dot_impl(const float* x, const W* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    if (T <= 0) return;
    if (K % FD_K != 0) { basalt::log::error("basalt", "f32_rows_dot: K %lld", (long long) K); std::exit(1); }
    // The larger tiles use grid.y for the token axis, with at most 65,535 blocks.
    if (K % 32 == 0 && T <= 128LL * 65535 && (((uintptr_t) x | (uintptr_t) w) & 15) == 0) {
        if (T < 1024) {
            f32_rows_dot_cpasync_kernel<16, 32, 32, 3, 8, 8, 6, W>
                <<<dim3((unsigned) ((T + 15) / 16), (unsigned) ((N + 31) / 32)), 64, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else if (T < 3072) {
            // Adjacent blocks cover different outputs for the same activation rows.
            f32_rows_dot_cpasync_kernel<64, 64, 16, 3, 16, 8, 3, W, true>
                <<<dim3((unsigned) ((N + 63) / 64), (unsigned) ((T + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else {
            f32_rows_dot_cpasync_kernel<128, 64, 16, 3, 16, 16, 2, W, true>
                <<<dim3((unsigned) ((N + 63) / 64), (unsigned) ((T + 127) / 128)), 256, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        }
    } else {
        f32_rows_dot_kernel<W><<<dim3((unsigned) ((T + FD_T - 1) / FD_T), (unsigned) ((N + FD_N - 1) / FD_N)), 128, 0,
                                 (cudaStream_t) stream>>>(x, w, y, T, N, K);
    }
    check("f32_rows_dot");
}
}  // namespace

void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    f32_rows_dot_impl(x, w, y, T, N, K, stream);
}

void f32_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    f32_rows_dot_impl(x, w, y, T, N, K, stream);
}

void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32 && HV != 64) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    if (HV == 32) gating_launch<float, 32>(x, w_ab, dt, ssm_a, gate, beta, T, K, stream);
    else if (HV == 64) gating_launch<float, 64>(x, w_ab, dt, ssm_a, gate, beta, T, K, stream);
    else gating_launch<float, 48>(x, w_ab, dt, ssm_a, gate, beta, T, K, stream);
    check("gdn_gating_proj");
}
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32 && HV != 64) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    if (HV == 32) gating_launch<__nv_bfloat16, 32>(xb, w_ab, dt, ssm_a, gate, beta, T, K, stream);
    else if (HV == 64) gating_launch<__nv_bfloat16, 64>(xb, w_ab, dt, ssm_a, gate, beta, T, K, stream);
    else gating_launch<__nv_bfloat16, 48>(xb, w_ab, dt, ssm_a, gate, beta, T, K, stream);
    check("gdn_gating_proj");
}

}  // namespace basalt::kernels

#include "dense_ops_attn_prep_entry.cuh"
#include "dense_ops_candidates_entry.cuh"

namespace basalt::kernels {

void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream) {
    const int64_t n = T * n_head * HD;
    if (n <= 0) return;
    attn_gate_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out, n, n_head);
    check("attn_gate");
}

void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<float><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(attn, q_full, n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr,
        nullptr, reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, float, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}

// ---- q8_1 activations back to fp32 ------------------------------------------------------------------------------
// A projection that multiplies fp32 activations by BF16 rows needs the values the q8_1 paths multiply, not the mix's
// own fp32 output: dequantizing the blocks keeps a BF16-weight path comparable with a Q8_0 one bit for bit, at the
// cost of one pass over the rows.
__global__ void dequant_q8_1_rows_kernel(const block_q8_1* __restrict__ xq, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q8_1* b = xq + (i >> 5);
    out[i] = __half2float(b->data.d) * (float) b->qs[i & 31];
}

void dequant_q8_1_rows(const void* xq, float* out, int64_t n, void* stream) {
    if (xq == nullptr || out == nullptr || n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    dequant_q8_1_rows_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q8_1*>(xq), out, (long long) n);
    check("dequant_q8_1_rows");
}


}  // namespace basalt::kernels
