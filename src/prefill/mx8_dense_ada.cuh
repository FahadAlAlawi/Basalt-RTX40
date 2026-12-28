// src/prefill/mx8_dense_ada.cuh - mx8_dense.hpp's dense MXFP8 products below compute capability 10.0, included by mx8_dense.cu: the
// int8 products of mx_i8.cuh, whose steps moe_mxfp8::run takes too, in the same K order, so the bits are that product's.
//
// A block takes 192 or 128 tokens x 128 weight rows through two cp.async stages of 128 K and is one of an SM: a tile's bytes a product
// fall with its sides, so the wide one is the faster, but few of them leave SMs idle in the last round; launch() takes the size whose
// rounds end first. Eight warps, each half the tokens x 32 rows. The blocks go in groups of kGroupTok tokens, each group over all the
// rows before the next: a group's activations and, tile after tile, a row tile's weights are read from the L2 cache, so the card's
// memory gives every matrix once a group.
#pragma once

#include "mx_i8.cuh"

namespace basalt::prefill::mxfp8 {
namespace ada {

constexpr int kBr = 128, kBk = 128, kStages = 2, kGroupTok = 1152;
constexpr int kTm = 2, kTn = 4, kNr = 32 / 8, kNt = kTm * kTn * 32;
constexpr int kBlk = 132, kRow = 144;   // a weight block, and its place in a stage from the 16-byte boundary at or before it
__host__ __device__ constexpr int stage_bytes(int tokens) { return tokens * kBk + tokens * 4 + kBr * kRow; }

enum class Out { F32, BF16, Relu2 };

struct Seg {
    const uint8_t* w;
    void* dst;
    int64_t ld;
    int tile0;
};
struct Args {
    const uint8_t* act;
    const uint8_t* scale;
    Seg seg[kDenseMaxOut];
    int nseg, tokens, cols, tok_tiles, row_tiles, out_rows;
    uint8_t* relu2_scales;
    float cap;
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void ldsm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)));
}
__device__ __forceinline__ int sw(int row, int byte) { return row * kBk + (byte ^ ((row & 7) << 4)); }
__device__ __forceinline__ uint16_t to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

template <Out O, int kBt>
__global__ void __launch_bounds__(kNt, 1) dense_kernel(const __grid_constant__ Args p) {
    constexpr int kWt = kBt / kTm, kMt = kWt / 16, kGroup = kGroupTok / kBt;   // kWt: a warp's tokens
    constexpr int kAct = kBt * kBk, kScl = kBt * 4, kStage = stage_bytes(kBt);
    static_assert(kWt % 32 == 0 && kGroupTok % kBt == 0 && kStages * kStage <= 99 * 1024);
    extern __shared__ __align__(1024) uint8_t sm[];
    const int b = (int) blockIdx.x, grp = b / (kGroup * p.row_tiles), in = b - grp * kGroup * p.row_tiles;
    const int wide = min(kGroup, p.tok_tiles - grp * kGroup), tt = grp * kGroup + in % wide, rt = in / wide;
    int si = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxOut; ++i)
        if (i < p.nseg && rt >= p.seg[i].tile0) si = i;
    const Seg& s = p.seg[si];
    const int tok0 = tt * kBt, live = min(kBt, p.tokens - tok0), row0 = (rt - s.tile0) * kBr, nk = p.cols / kBk;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / kTn, wn = warp % kTn;
    const int g = lane >> 2, t = lane & 3;
    const uint8_t* const w0 = s.w + (size_t) row0 * nk * kBlk;   // on a 16-byte boundary, as every row is (cols a multiple of 512)

    const auto load = [&](int k) {
        uint8_t* const as = sm + (k % kStages) * kStage;
        uint8_t* const bs = as + kAct + kScl;
        for (int i = tid; i < live * 8; i += kNt) {
            const int r = i >> 3, c = (i & 7) << 4;
            cp16(as + sw(r, c), p.act + (size_t) (tok0 + r) * p.cols + (size_t) k * kBk + c);
        }
        if (tid < live) cp4(as + kAct + tid * 4, p.scale + (size_t) (tok0 + tid) * (p.cols >> 5) + (size_t) k * 4);
        const size_t at = ((size_t) k * kBlk) & ~(size_t) 15;
        for (int i = tid; i < kBr * (kRow / 16); i += kNt) {
            const int r = i / (kRow / 16), c = i % (kRow / 16);
            cp16(bs + r * kRow + c * 16, w0 + (size_t) r * nk * kBlk + at + c * 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[kMt][kNr][4] = {};
    const bool works = wm * kWt < live;
    const int a_row = wm * kWt + (lane & 15), a_col = (lane >> 4) * 16;
    load(0);
    for (int k = 0; k < nk; ++k) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();   // stage k is in, and every warp is done with stage k - 1, whose place the next copy takes
        if (k + 1 < nk) load(k + 1);
        if (!works) continue;
        const uint8_t* const as = sm + (k % kStages) * kStage;
        const uint8_t* const bs = as + kAct + kScl + ((k * kBlk) & 15);   // the blocks' first bytes: their scale words
        const uint32_t* const asc = reinterpret_cast<const uint32_t*>(as + kAct);
        uint32_t sa[kMt][2], sb[kNr][2];
#pragma unroll
        for (int mt = 0; mt < kMt; ++mt) sa[mt][0] = asc[wm * kWt + mt * 16 + g], sa[mt][1] = asc[wm * kWt + mt * 16 + g + 8];
#pragma unroll
        for (int r = 0; r < kNr; ++r)
#pragma unroll
            for (int j = 0; j < 2; ++j) sb[r][j] = i8::weight_word(*reinterpret_cast<const uint32_t*>(bs + (wn * 32 + r * 8 + 2 * t + j) * kRow));
        const auto step = [&]<int KS>() {
            unsigned af[kMt][4];
            float fa[kMt][2];
#pragma unroll
            for (int mt = 0; mt < kMt; ++mt) {
                ldsm4(af[mt], as + sw(a_row + mt * 16, KS * 32 + a_col));
                fa[mt][0] = i8::scale_at<KS>(sa[mt][0]), fa[mt][1] = i8::scale_at<KS>(sa[mt][1]);
            }
#pragma unroll
            for (int r = 0; r < kNr; ++r) {
                const uint8_t* const q = bs + (wn * 32 + r * 8 + g) * kRow + 4 + KS * 32 + 4 * t;
                const uint32_t b0 = i8::e4m3x4(*reinterpret_cast<const uint32_t*>(q)), b1 = i8::e4m3x4(*reinterpret_cast<const uint32_t*>(q + 16));
                const float fb0 = i8::scale_at<KS>(sb[r][0]), fb1 = i8::scale_at<KS>(sb[r][1]);
#pragma unroll
                for (int mt = 0; mt < kMt; ++mt) i8::step(acc[mt][r], af[mt], b0, b1, fa[mt][0], fa[mt][1], fb0, fb1);
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    }
    if (!works) return;

#pragma unroll
    for (int mt = 0; mt < kMt; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = wm * kWt + mt * 16 + g + 8 * h, col0 = row0 + wn * 32 + 2 * t;
            const int64_t tok = (int64_t) tok0 + row;
            if constexpr (O == Out::Relu2) {   // moe_mxfp8's epilogue: a warp's 32 rows are a block of the planes
                float v[8], amax = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float c = fmaxf(p.cap * tanhf(acc[mt][i >> 1][2 * h + (i & 1)] * i8::kE4m3Unit / p.cap), 0.0f);
                    v[i] = c * c;
                    amax = fmaxf(amax, code_abs(v[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (row >= live) continue;
                float inv;
                const uint8_t sc = block_scale(amax, inv);
                uint8_t* const o = static_cast<uint8_t*>(s.dst) + tok * p.out_rows + col0;
#pragma unroll
                for (int r = 0; r < kNr; ++r) *reinterpret_cast<uint16_t*>(o + r * 8) = code2(v[2 * r] * inv, v[2 * r + 1] * inv);
                if (t == 0) p.relu2_scales[tok * (p.out_rows >> 5) + ((row0 + wn * 32) >> 5)] = sc;
            } else {
                if (row >= live) continue;
#pragma unroll
                for (int r = 0; r < kNr; ++r) {
                    const float v0 = acc[mt][r][2 * h] * i8::kE4m3Unit, v1 = acc[mt][r][2 * h + 1] * i8::kE4m3Unit;
                    const size_t at = (size_t) tok * s.ld + col0 + r * 8;
                    if constexpr (O == Out::F32) *reinterpret_cast<float2*>(static_cast<float*>(s.dst) + at) = make_float2(v0, v1);
                    else *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(s.dst) + at) = (uint32_t) to_bf16(v0) | (uint32_t) to_bf16(v1) << 16;
                }
            }
        }
}

/// The rounds of blocks over the card's SMs, in the time of a 128-token tile's round (a 192-token one takes 1.39 of it, measured).
inline float rounds(int64_t tokens, int row_tiles, int bt, int sms) {
    const int64_t blocks = (tokens + bt - 1) / bt * row_tiles;
    return (float) ((blocks + sms - 1) / sms) * (bt == 128 ? 1.0f : 1.39f);
}

template <Out O>
void launch(const DenseOut* outs, int n, int64_t cols, const void* act, int64_t tokens, float cap, uint8_t* relu2_scales, void* stream) {
    static std::atomic<int> sms[64];   // a card's SMs, once its kernels may take their shared memory
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        basalt::log::error("basalt", "prefill mxfp8 dense: device %d out of range", dev);
        std::exit(1);
    }
    if (sms[dev].load(std::memory_order_acquire) == 0) {
        int n_sm = 0;
        if (cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n_sm < 1 ||
            cudaFuncSetAttribute(dense_kernel<O, 128>, cudaFuncAttributeMaxDynamicSharedMemorySize, kStages * stage_bytes(128)) != cudaSuccess ||
            cudaFuncSetAttribute(dense_kernel<O, 192>, cudaFuncAttributeMaxDynamicSharedMemorySize, kStages * stage_bytes(192)) != cudaSuccess) {
            basalt::log::error("basalt", "prefill mxfp8 dense: shared-memory opt-in failed");
            std::exit(1);
        }
        sms[dev].store(n_sm, std::memory_order_release);
    }
    Args p{};
    p.act = static_cast<const uint8_t*>(act);
    p.scale = p.act + scale_off(tokens, cols);
    int tiles = 0;
    for (int i = 0; i < n; ++i) {
        p.seg[i] = {static_cast<const uint8_t*>(outs[i].w), outs[i].dst, outs[i].ld_dst, tiles};
        tiles += (int) (outs[i].rows / kBr);
    }
    p.nseg = n;
    p.tokens = (int) tokens;
    p.cols = (int) cols;
    p.row_tiles = tiles;
    p.out_rows = (int) outs[0].rows;
    p.relu2_scales = relu2_scales;
    p.cap = cap;
    const int n_sm = sms[dev].load(std::memory_order_relaxed);
    const auto go = [&]<int Bt>() {
        p.tok_tiles = (int) ((tokens + Bt - 1) / Bt);
        dense_kernel<O, Bt><<<(unsigned) (p.tok_tiles * tiles), kNt, kStages * stage_bytes(Bt), (cudaStream_t) stream>>>(p);
    };
    if (rounds(tokens, tiles, 192, n_sm) < rounds(tokens, tiles, 128, n_sm)) go.template operator()<192>();
    else go.template operator()<128>();
    ck(O == Out::Relu2 ? "gemm_relu2_mxfp8" : "gemm");
}

}  // namespace ada
}  // namespace basalt::prefill::mxfp8
