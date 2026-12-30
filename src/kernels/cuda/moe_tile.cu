// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products over moe_plan's groups, FP32 accumulation. NVFP4 runs on the pipelined kernels of kernels/cuda/expert_tma.cuh
// with f16 activation rows at xh_pos; MXFP8 on expert_tile.cuh's own kernels with bf16 rows at xh_pos. An entry's bits
// do not depend on the tile shape or the pairs beside it (expert_tile.cuh), so the shapes below serve every window.
//
// The pipelined kernels need 9.0's TMA and mbarrier transaction counts; below it (this build's 8.9) the same NVFP4 decode
// and the same MMA chains run from plain global-memory loads (gate_up_plain, down_plain), one work item a tile of entries
// by a block's rows, so every pair count gets the tile kernels' bits without a stage in between. MXFP8 needs no fallback:
// its kernels are expert_tile.cuh's plain ones at every compute capability.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#if BASALT_CUDA_CC >= 90
#include "kernels/cuda/expert_tma.cuh"
#else
#include "kernels/cuda/expert_tile.cuh"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace basalt::kernels::moe {
namespace {

namespace xt = basalt::kernels::xt;

constexpr int kHidden = 2048, kFf = 512;   // the widths the kernels are built for (Qwen3.6-35B-A3B)
constexpr int kOrnWidth = 3072, kOrnFf = 1024;   // Ornith-1.5-122B (NVFP4 only)
[[maybe_unused]] constexpr int kMaxTileDevs = 64;

void check_err(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

void check(const char* what) { check_err(cudaGetLastError(), what); }

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
template<bool PDL>
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    if constexpr (PDL) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const size_t col = xt::xh_pair_first(i);
    const __half2 h = __floats2half2_rn(x[col], x[col + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// the same pairs as one bf16 word (the MXFP8 products' activations)
__global__ void rows_bf16_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const size_t col = xt::xh_pair_first(i);
    const __nv_bfloat162 h = __floats2bfloat162_rn(x[col], x[col + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

#if BASALT_CUDA_CC >= 90

// Gate/up: below kWideGateUp pairs 32 gate and 32 up rows an item by 8 entries over four stages (twice the items: a
// small window's few experts still fill a card of many SMs) on the FP32 rows themselves, from there 64 + 64 rows by 16
// entries over three (a wide window reads an expert's rows once) on the rows kernel's f16 rows. Down (its K is two stages): 64 rows by 8 entries, or 128 rows by 16 from
// kWideDown pairs, where most experts have more than 8 entries.
using GateUpSmall = xt::TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUpSmallBulk = xt::TmaCfg<kHidden, 2, 8, 1, false, kHidden, 1>;
using GateUpMid = xt::TmaCfg<kHidden, 4, 16, 2, false, 512, 4>;
using GateUp = xt::TmaCfg<kHidden, 8, 32, 2, false, 256, 4>;
using GateUpMidCompact = xt::TmaCfg<kHidden, 4, 16, 2, false, 512>;
using GateUpCompact = xt::TmaCfg<kHidden, 8, 16, 3>;
constexpr int kSmallGateUp = 8;
constexpr int kBulkGateUp = 192;
constexpr int kCompactGateUp = 256;
constexpr int kMidGateUp = 1024;

// Down (ff == 512): discrete GPUs stream full-K weight slices via persistent bulk CTA copies with evict-first L2 hint over
// 2 stages, scaling from 64 rows by 8 entries (up to kSmallDown pairs, keeping wide SM counts filled) to 128 rows by 8
// entries (up to kMidDown pairs) and 64 rows by 16 entries above. Compact integrated GPUs use 32 rows by 8 entries
// (full-K bulk) below kCompactDown pairs and 128 rows by 16 entries from there. Tensor-parallel ff == 256 uses Down256
// below kWideDown pairs and DownWide256 from there.
using DownBulk = xt::TmaCfg<kFf, 2, 8, 2, false, kFf, 1>;
using DownBulk64 = xt::TmaCfg<kFf, 4, 8, 2, false, kFf, 1>;
using DownBulk128 = xt::TmaCfg<kFf, 8, 8, 2, false, kFf, 1>;
using DownBulk64T16 = xt::TmaCfg<kFf, 4, 16, 2, false, kFf, 1>;
using DownWide = xt::TmaCfg<kFf, 8, 16, 2>;
using Down256 = xt::TmaCfg<256, 4, 8, 2, false, 256, 1>;
using DownWide256 = xt::TmaCfg<256, 8, 16, 2>;
constexpr int kSmallDown = 16;
constexpr int kMidDown = 128;
constexpr int kCompactDown = 1024;
constexpr int kWideDown = 1024;
// Integrated GPUs up to this SM count keep the narrower compact tile schedule.
constexpr int kCompactSmMax = 64;

#endif  // BASALT_CUDA_CC >= 90

// MXFP8 (expert_tile.cuh's kernels; rows twice NVFP4's bytes): below kMxNarrow pairs 64 weight rows an item by 8 entries
// over three stages (more items: a few experts' rows still fill the card), then 128 rows by 8, 128 rows by 16 over two
// stages from kMxMid, and 64 rows by 32 from kMxWide, where most experts have more than 16 entries.
constexpr int kMxNarrow = 24, kMxMid = 128, kMxWide = 1024;
template<int K> using MxNarrow = xt::Cfg<xt::kMxfp8, K, 8, 64, 3>;
template<int K> using MxSmall = xt::Cfg<xt::kMxfp8, K, 8, 128, 3>;
template<int K> using MxMid = xt::Cfg<xt::kMxfp8, K, 16, 128, 2>;
template<int K> using MxWide = xt::Cfg<xt::kMxfp8, K, 32, 64, 2>;

// down_kernel's finish, never run here (fin is false): the pairs' rows are the call's output
struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

xt::Plan plan_of(const TilePlan& p) {
    xt::Plan x;
    x.ptr = p.ptr;
    x.start = p.start;
    x.n_groups = p.n_groups;
    x.dst = p.dst;
    x.tok = p.tok;
    return x;
}

NativeExpertLayout layout_of(const Experts& e) {
    NativeExpertLayout L;
    const bool mx = e.type == xt::kMxfp8;
    L.gu_type = L.d_type = L.up_type = mx ? xt::kMxfp8 : xt::kNvfp4;
    L.n_embd = e.hidden;
    L.n_ff = e.ff;
    L.gu_row = L.up_row = mx ? (size_t) e.hidden / 128 * 132 : (size_t) e.hidden / 64 * 36;
    L.d_row = mx ? (size_t) e.ff / 128 * 132 : (size_t) e.ff / 64 * 36;
    L.up_off = (size_t) e.ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    // NVFP4: expert_scale reads the FP32 tail (moe_ffn.hpp's tail_offset) at bytes - 16; MXFP8 has none
    L.bytes = L.down_off + (size_t) e.hidden * L.d_row + (mx ? 0 : 16);
    return L;
}

void ensure_smem(const void* kern, size_t smem) {
    if (smem <= 44 * 1024) return;
    static thread_local std::vector<std::pair<const void*, int>> set_kerns;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    for (const auto& kd : set_kerns) {
        if (kd.first == kern && kd.second == dev) return;
    }
    check_err(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "moe tile smem");
    set_kerns.emplace_back(kern, dev);
}

// Launches a kernel in the mode matching the PDL launch state; the kernel's last argument is that mode: launched plain
// it reaches neither the wait nor the trigger.
template<auto Kernel, typename... Args>
void launch_kernel_mode(bool pdl, dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    if (pdl)
        launch_pdl(Kernel, grid, block, smem, s, args..., true);
    else {
        (void) pdl_consume_plain();   // the plain launch takes one plain allowance, as launch_pdl's plain branch does
        Kernel<<<grid, block, smem, s>>>(args..., false);
    }
}

#if BASALT_CUDA_CC >= 90

bool compact_sm() {
    static thread_local int cached_dev = -1;
    static thread_local bool cached = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cached_dev = -1;
        cached = false;
        return false;
    }
    if (cached_dev != dev) {
        int integrated = 0, sms = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) == cudaSuccess
            && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
            cached = integrated != 0 && sms > 0 && sms <= kCompactSmMax;
            cached_dev = dev;
        } else {
            (void) cudaGetLastError();
            cached_dev = -1;
            cached = false;
        }
    }
    return cached;
}

#endif  // BASALT_CUDA_CC >= 90

template<auto Kernel, typename... Args>
void launch_tile(dim3 grid, dim3 block, size_t smem, cudaStream_t s, Args... args) {
    const bool pdl = pdl_will_launch((const void*) Kernel);
    ensure_smem((const void*) Kernel, smem);
    launch_kernel_mode<Kernel>(pdl, grid, block, smem, s, args...);
}

template<class C>
void mx_gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS);
    launch_tile<xt::gate_up_kernel<xt::kMxfp8, kHidden, C>>(
        dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<int K, class C>
void mx_down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile<xt::down_kernel<xt::kMxfp8, K, C, NoFinish>>(
        dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y, NoFinish{}, false);
}

#if BASALT_CUDA_CC >= 90

// the kernel's shared memory set and its persistent grid (resident blocks on every SM), once per device
template<class C>
int grid_of(const void* kern, int items) {
    static thread_local int set_dev = -1, resident = 0;
    int dev = 0;
    check_err(cudaGetDevice(&dev), "moe tile device");
    int resident = 0;
    if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_acquire)) {
        resident = pdl ? res_pdl[dev] : res_plain[dev];
    } else {
        std::lock_guard<std::mutex> lock(mu);
        if (dev >= 0 && dev < kMaxTileDevs && ready[dev].load(std::memory_order_relaxed)) {
            resident = pdl ? res_pdl[dev] : res_plain[dev];
        } else {
            if (C::SMEM > 44 * 1024) {
                check_err(cudaFuncSetAttribute((const void*) KT, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
                check_err(cudaFuncSetAttribute((const void*) KF, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::SMEM),
                          "moe tile smem");
            }
            int sms = 0, per_t = 0, per_f = 0;
            check_err(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "moe tile sms");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_t, (const void*) KT, C::NT, C::SMEM),
                      "moe tile occ");
            check_err(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_f, (const void*) KF, C::NT, C::SMEM),
                      "moe tile occ");
            const int rt = sms * (per_t > 0 ? per_t : 1);
            const int rf = sms * (per_f > 0 ? per_f : 1);
            if (dev >= 0 && dev < kMaxTileDevs) {
                res_pdl[dev] = rt;
                res_plain[dev] = rf;
                ready[dev].store(true, std::memory_order_release);
            }
            resident = pdl ? rt : rf;
        }
    }
    return items < resident ? items : resident;
}

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * e.ff / C::ROWS); }

template<class C>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kt = xt::gate_up_tma<kHidden, C, true>;
    auto* kf = xt::gate_up_tma<kHidden, C, false>;
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::gate_up_tma<kHidden, C, true>, xt::gate_up_tma<kHidden, C, false>>(
        gate_up_items<C>(e, p), pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       xh, h);
}

template<int K, class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kt = xt::down_tma<K, C, true>;
    auto* kf = xt::down_tma<K, C, false>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    const bool pdl = pdl_will_launch((const void*) kt);
    const int grid = persistent_grid<C, xt::down_tma<K, C, true>, xt::down_tma<K, C, false>>(items, pdl);
    launch_kernel_mode(pdl, kt, kf, dim3((unsigned) grid), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e),
                       h, y);
}

#else  // BASALT_CUDA_CC < 90

// The plain path: expert_tile.cuh's decode and MMA chains with no stage between the blob and the registers. A warp holds
// its thread's gate and up row (or its two down channels) of one 64-value block, reads the tile's entries' activation
// words from global memory, and multiplies them with the same m16n8k16 instruction the pipelined kernels issue, so each
// chain's FP32 sum takes the same products in the same order and a pair keeps the tile kernels' bits.
constexpr int kTt = 32;                    // entries a tile carries (find_tile's widest, the MMA's 8 columns four times)
constexpr int kEntryBlocks = kTt / 8;      // the 8-entry blocks a tile's entries come in
constexpr int kWarps = 8;                  // a block's warps
constexpr int kBlockRows = 8 * kWarps;     // gate (and up) rows a block writes
constexpr int kBlockCh = 16 * kWarps;      // down channels a block writes

// Gate/up: a warp's 8 gate rows and the up rows beside them, the tile's entries as the MMA's columns. The arithmetic is
// consume()'s: every 64-value block's four k16 products land in the four FP32 chains m, added (c0 + c1) + (c2 + c3),
// times the expert's gate and up scales, then SwiGLU, h as f16 at xh_pos.
__global__ void __launch_bounds__(256, 1) gate_up_plain(xt::Plan P, NativeExpertLayout L, const uint16_t* __restrict__ X,
                                                       uint16_t* __restrict__ H) {
    __shared__ int s_t[3];
    if (threadIdx.x < 32) xt::find_tile<kTt>(P, (int) blockIdx.x, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    const float sg = xt::expert_scale<xt::kNvfp4>(blob, L, 0), su = xt::expert_scale<xt::kNvfp4>(blob, L, 1);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int i = (int) blockIdx.y * kBlockRows + 8 * w + g;   // gate row i, its up row at the same offset
    if (i >= L.n_ff) return;                                   // a tensor-parallel shard (ff 256) has half the rows
    const uint8_t* grows = blob + (size_t) i * L.gu_row;
    const uint8_t* urows = blob + L.up_off + (size_t) i * L.up_row;
    float acc[kEntryBlocks][4][4];   // [entry block][chain][value]
#pragma unroll
    for (int nb = 0; nb < kEntryBlocks; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int p = 0; p < 4; ++p) acc[nb][m][p] = 0.0f;
    const int nblk = (int) L.n_embd / 64;
#pragma unroll 1
    for (int blk = 0; blk < nblk; ++blk) {
        uint32_t pa[8], pb[8];
        xt::decode_row<xt::kNvfp4>(grows, 0, blk, c, pa);
        xt::decode_row<xt::kNvfp4>(urows, 0, blk, c, pb);
        uint4 b[kEntryBlocks][2];
#pragma unroll
        for (int nb = 0; nb < kEntryBlocks; ++nb) {
            const int t = nb * 8 + g;
            const uint16_t* ar = X + (size_t) (t < n ? P.tok[e0 + t] : 0) * L.n_embd + blk * 64 + 16 * c;
            b[nb][0] = *reinterpret_cast<const uint4*>(ar);
            b[nb][1] = *reinterpret_cast<const uint4*>(ar + 8);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
            for (int nb = 0; nb < kEntryBlocks; ++nb) {
                const uint4& bb = b[nb][m >> 1];
                if (m & 1) xt::mma16816<false>(acc[nb][m], a, bb.z, bb.w);
                else xt::mma16816<false>(acc[nb][m], a, bb.x, bb.y);
            }
        }
    }
    const int pos = xt::xh_pos(i);
#pragma unroll
    for (int nb = 0; nb < kEntryBlocks; ++nb)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = nb * 8 + 2 * c + p;
            if (t >= n) continue;
            const float hv = xt::swiglu(L, __fmul_rn(xt::chains(acc[nb], p), sg), __fmul_rn(xt::chains(acc[nb], 2 + p), su));
            H[(size_t) (e0 + t) * L.n_ff + pos] = __half_as_ushort(__float2half_rn(hv));
        }
}

// Down: a warp's 16 channels, the tile's entries as the MMA's columns; a thread's two channels ch and ch + 1 are its
// fragment's rows g and g + 8, and rows P.dst of y are written as FP32 pairs of adjacent channels.
__global__ void __launch_bounds__(256, 1) down_plain(xt::Plan P, NativeExpertLayout L, const uint16_t* __restrict__ H,
                                                     float* __restrict__ out) {
    __shared__ int s_t[3];
    if (threadIdx.x < 32) xt::find_tile<kTt>(P, (int) blockIdx.x, s_t);
    __syncthreads();
    const int gi = s_t[0];
    if (gi < 0) return;
    const int e0 = s_t[1], n = s_t[2];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(P.ptr[gi]);
    const float sd = xt::expert_scale<xt::kNvfp4>(blob, L, 2);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, c = lane & 3;
    const int ch = (int) blockIdx.y * kBlockCh + 16 * w + 2 * g;   // channels ch and ch + 1
    const uint8_t* w0 = blob + L.down_off + (size_t) ch * L.d_row;
    const uint8_t* w1 = w0 + L.d_row;
    float acc[kEntryBlocks][4][4];
#pragma unroll
    for (int nb = 0; nb < kEntryBlocks; ++nb)
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int p = 0; p < 4; ++p) acc[nb][m][p] = 0.0f;
    const int nblk = (int) L.n_ff / 64;
#pragma unroll 1
    for (int blk = 0; blk < nblk; ++blk) {
        uint32_t pa[8], pb[8];
        xt::decode_row<xt::kNvfp4>(w0, 0, blk, c, pa);
        xt::decode_row<xt::kNvfp4>(w1, 0, blk, c, pb);
        uint4 b[kEntryBlocks][2];
#pragma unroll
        for (int nb = 0; nb < kEntryBlocks; ++nb) {
            const int t = nb * 8 + g;
            const uint16_t* ar = H + (size_t) (e0 + (t < n ? t : 0)) * L.n_ff + blk * 64 + 16 * c;
            b[nb][0] = *reinterpret_cast<const uint4*>(ar);
            b[nb][1] = *reinterpret_cast<const uint4*>(ar + 8);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t a[4] = {pa[2 * m], pb[2 * m], pa[2 * m + 1], pb[2 * m + 1]};
#pragma unroll
            for (int nb = 0; nb < kEntryBlocks; ++nb) {
                const uint4& bb = b[nb][m >> 1];
                if (m & 1) xt::mma16816<false>(acc[nb][m], a, bb.z, bb.w);
                else xt::mma16816<false>(acc[nb][m], a, bb.x, bb.y);
            }
        }
    }
#pragma unroll
    for (int nb = 0; nb < kEntryBlocks; ++nb)
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = nb * 8 + 2 * c + p;
            if (t >= n) continue;
            const float2 v = make_float2(__fmul_rn(xt::chains(acc[nb], p), sd), __fmul_rn(xt::chains(acc[nb], 2 + p), sd));
            *reinterpret_cast<float2*>(out + (size_t) P.dst[e0 + t] * L.n_embd + ch) = v;
        }
}

#endif  // BASALT_CUDA_CC >= 90

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    const bool qwen = e.hidden == kHidden && (e.ff == kFf || e.ff == 256) && (e.type == xt::kNvfp4 || e.type == xt::kMxfp8);
    const bool ornith = e.hidden == kOrnWidth && e.ff == kOrnFf && e.type == xt::kNvfp4;
    if (!(qwen || ornith) || e.n_expert <= 0 || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs) {
        basalt::log::error("basalt", "%s: type %d, hidden %d, width %d, %d experts, %d pairs (built for NVFP4 / MXFP8 %d x %d/256, "
                           "and NVFP4 %d x %d, %d experts)", what, e.type, e.hidden, e.ff, e.n_expert, p.pairs, kHidden, kFf,
                           kOrnWidth, kOrnFf, xt::kMaxGroups);
        std::abort();
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        const int words = rows * kHidden / 2;
        launch_pdl(rows_bf16_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words,
                   reinterpret_cast<uint32_t*>(xh));
        if (p.pairs < kMxNarrow) mx_gate_up_one<MxNarrow<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxMid) mx_gate_up_one<MxSmall<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxWide) mx_gate_up_one<MxMid<kHidden>>(e, p, xh, h, s);
        else mx_gate_up_one<MxWide<kHidden>>(e, p, xh, h, s);
        check("moe gate_up_tile");
        return;
    }
#if BASALT_CUDA_CC >= 90
    const bool small_bulk = p.pairs < kWideGateUp && compact_sm();
    if (p.pairs < kWideGateUp && !small_bulk && !p.packed_xh) {
        gate_up_one<GateUpSmall>(e, p, x, h, s);
    } else {
        if (!p.packed_xh) launch_rows_f16(x, rows, xh, s);
        if (p.pairs <= kBulkGateUp) gate_up_one<GateUpSmallBulk>(e, p, xh, h, s);
        else if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid>(e, p, xh, h, s);
        else gate_up_one<GateUp>(e, p, xh, h, s);
    }
#else
    // the f16 rows at every pair count: the pipelined shapes' FP32 stage packs the same words rows_kernel does.
    // With --packed-xh the paired router already wrote xh in this exact order.
    if (!p.packed_xh) {
        const int words = rows * e.hidden / 2;
        launch_pdl(rows_kernel<true>, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words, reinterpret_cast<uint32_t*>(xh));
    }
    const int tiles = xt::max_tiles(p.pairs, e.n_expert, kTt);
    launch_pdl(gate_up_plain, dim3((unsigned) tiles, (unsigned) ((e.ff + kBlockRows - 1) / kBlockRows)), dim3(256), 0, s,
               plan_of(p), layout_of(e), xh, h);
#endif
    check("moe gate_up_tile");
}

#if BASALT_CUDA_CC >= 90
namespace {
template<int K, class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_tma<K, C, true>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_tile(kern, xt::down_tma<K, C, false>,
                dim3((unsigned) grid_of<C>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p),
                layout_of(e), h, y);
}
}  // namespace
#endif

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        if (e.ff == 256) {
            if (p.pairs < kMxNarrow) mx_down_one<256, MxNarrow<256>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<256, MxSmall<256>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<256, MxMid<256>>(e, p, h, y, s);
            else mx_down_one<256, MxWide<256>>(e, p, h, y, s);
        } else {
            if (p.pairs < kMxNarrow) mx_down_one<kFf, MxNarrow<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxMid) mx_down_one<kFf, MxSmall<kFf>>(e, p, h, y, s);
            else if (p.pairs < kMxWide) mx_down_one<kFf, MxMid<kFf>>(e, p, h, y, s);
            else mx_down_one<kFf, MxWide<kFf>>(e, p, h, y, s);
        }
        check("moe down_tile");
        return;
    }
#if BASALT_CUDA_CC >= 90
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.ff == 256) {
        if (p.pairs < kWideDown) down_one<256, Down256>(e, p, h, y, s);
        else down_one<256, DownWide256>(e, p, h, y, s);
    } else if (compact_sm()) {
        if (p.pairs < kCompactDown) down_one<kFf, DownBulk>(e, p, h, y, s);
        else down_one<kFf, DownWide>(e, p, h, y, s);
    } else if (p.pairs <= kSmallDown) {
        down_one<kFf, DownBulk64>(e, p, h, y, s);
    } else if (p.pairs <= kMidDown) {
        down_one<kFf, DownBulk128>(e, p, h, y, s);
    } else {
        down_one<kFf, DownBulk64T16>(e, p, h, y, s);
    }
#else
    const int tiles = xt::max_tiles(p.pairs, e.n_expert, kTt);
    launch_pdl(down_plain, dim3((unsigned) tiles, e.hidden / kBlockCh), dim3(256), 0, (cudaStream_t) stream, plan_of(p),
               layout_of(e), h, y);
#endif
    check("moe down_tile");
}

// ---- the peer tier's launches: any layout tile_layout_ok accepts, the cp.async kernels of expert_tile.cuh ----------------
namespace {

// the widths the launches are built for: {hidden, expert width}
constexpr int kInkWidth = 2304, kInkFf = 1152;

// The tile shapes by the call's pairs: the fewest take shallow 8-entry tiles, a few more deeper pipelines (NVFP4 gate/up) or
// wider items (MXFP8), more 16-entry tiles, a wide batch 32-entry tiles. Every shape gives an entry the same bits.
constexpr int kLNarrow = 24, kLSmall = 128, kLWide = 1024;
template<int TY, int K> using LNarrow = xt::Cfg<TY, K, 8, 64, 3>;
template<int TY, int K> using LSmall = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, 3>;
template<int TY, int K> using LSmallGu = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, TY == xt::kNvfp4 ? 8 : 3>;
template<int TY, int K> using LMid = xt::Cfg<TY, K, 16, 128, 2>;
template<int TY, int K> using LWide = xt::Cfg<TY, K, 32, TY == xt::kNvfp4 ? 128 : 64, 2>;

template<int TY, int KH, int KF, class C>
void layout_gate_up_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                        cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (2 * KF / C::ROWS);
    launch_tile<xt::gate_up_kernel<TY, KH, C>>(dim3((unsigned) items),
                dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, xh, h);
}

template<int TY, int KH, int KF, class C>
void layout_down_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (KH / C::ROWS);
    launch_tile<xt::down_kernel<TY, KF, C, NoFinish>>(
                dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, h, y, NoFinish{}, false);
}

template<int TY, int KH, int KF>
void layout_gate_up_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                             cudaStream_t s) {
    if (p.pairs < kLNarrow) layout_gate_up_one<TY, KH, KF, LNarrow<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLSmall) layout_gate_up_one<TY, KH, KF, LSmallGu<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLWide) layout_gate_up_one<TY, KH, KF, LMid<TY, KH>>(L, n_expert, p, xh, h, s);
    else layout_gate_up_one<TY, KH, KF, LWide<TY, KH>>(L, n_expert, p, xh, h, s);
}

template<int TY, int KH, int KF>
void layout_down_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y,
                          cudaStream_t s) {
    if (p.pairs < kLNarrow) {   // the NVFP4 down's small shape is the narrow one
        if (TY == xt::kNvfp4) layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
        else layout_down_one<TY, KH, KF, LNarrow<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLSmall) {
        layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLWide) {
        layout_down_one<TY, KH, KF, LMid<TY, KF>>(L, n_expert, p, h, y, s);
    } else {
        layout_down_one<TY, KH, KF, LWide<TY, KF>>(L, n_expert, p, h, y, s);
    }
}

// rows_kernel / rows_bf16_kernel whose blocks past `rblocks` copy `n_words` words from src to dst instead
template<bool BF>
__global__ void rows_xh_copy_kernel(const float* __restrict__ x, int words, unsigned rblocks, const uint32_t* __restrict__ src,
                                    uint32_t* __restrict__ dst, int n_words, uint32_t* __restrict__ xh) {
    if (blockIdx.x >= rblocks) {
        const int w = (int) (blockIdx.x - rblocks) * blockDim.x + threadIdx.x;
        if (w < n_words) dst[w] = src[w];
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const size_t col = xt::xh_pair_first(i);
    uint32_t v;
    if constexpr (BF) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(x[col], x[col + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(x[col], x[col + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    }
    xh[i] = v;
}

bool layout_dims_ok(const NativeExpertLayout& L) {
    return (L.n_embd == kHidden && L.n_ff == kFf) || (L.n_embd == kInkWidth && L.n_ff == kInkFf);
}

}  // namespace

bool tile_layout_ok(const NativeExpertLayout& L) {
    if ((L.gu_type != xt::kNvfp4 && L.gu_type != xt::kMxfp8) || L.up_type != L.gu_type || L.d_type != L.gu_type) return false;
    if (!layout_dims_ok(L) || L.gelu) return false;
    const bool mx = L.gu_type == xt::kMxfp8;
    const size_t gu = mx ? (size_t) L.n_embd / 128 * 132 : (size_t) L.n_embd / 64 * 36;
    const size_t d = mx ? (size_t) L.n_ff / 128 * 132 : (size_t) L.n_ff / 64 * 36;
    return L.gu_row == gu && L.up_row == gu && L.d_row == d && L.up_off == (size_t) L.n_ff * gu && L.down_off == 2 * L.up_off;
}

size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }

void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream) {
    const int words = rows * (int) L.n_embd / 2;
    const unsigned rblocks = (unsigned) ((words + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (rblocks + cblocks == 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == xt::kMxfp8)
        rows_xh_copy_kernel<true><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                    n_words, reinterpret_cast<uint32_t*>(xh));
    else
        rows_xh_copy_kernel<false><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                     n_words, reinterpret_cast<uint32_t*>(xh));
    check("moe rows_xh");
}

void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_gate_up_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, xh, h, s);
    } else {
        if (ink) layout_gate_up_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, xh, h, s);
    }
    check("moe gate_up_layout");
}

void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_down_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, h, y, s);
    } else {
        if (ink) layout_down_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, h, y, s);
    }
    check("moe down_layout");
}

void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream) {
    TilePlan w = p;
    for (const int pairs : {1, kLNarrow, kLSmall, kLWide}) {
        w.pairs = pairs;
        gate_up_layout(L, n_expert, w, xh, h, stream);
        down_layout(L, n_expert, w, h, y, stream);
    }
}

}  // namespace basalt::kernels::moe
