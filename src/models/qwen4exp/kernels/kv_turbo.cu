// src/models/qwen4exp/kernels/kv_turbo.cu - see include/basalt/models/qwen4exp/kernels/kv_turbo3.hpp.
//
// One thread per 128-value group (correctness-first version; the quantizer is the shared kv_turbo.hpp
// arithmetic transcribed to device code bit-for-bit: same accumulation order, same sqrt/sqrtf results,
// same corrected-norm rule, same f16 conversion).
#include "basalt/models/qwen4exp/kernels/kv_turbo3.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/kv_turbo3_tables.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_turbo3: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % TQ_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        basalt::log::error("basalt", "kv_turbo3: %s: head_dim %lld must be a multiple of %d", what,
                           (long long) s.head_dim, TQ_GROUP);
        std::exit(1);
    }
}

// Unit-norm, rotate (the shared tq_rotate: signs1 -> FWHT-128 -> signs2), Lloyd-Max quantize the 128
// group in `buf` and write the block. The same inline core the CPU study uses (tq_rotate/tq_nearest/
// centroids), so the arithmetic and the rounding are identical.
__device__ __forceinline__ void tq3_quantize(float* buf, block_turbo3* blk) {
    float nsq = 0.f;
    for (int j = 0; j < TQ_GROUP; j++) nsq = __fadd_rn(nsq, __fmul_rn(buf[j], buf[j]));   // no FMA: match the CPU core
    const float nrm = __fsqrt_rn(nsq);
    const float inv = nrm > 1e-10f ? __fdiv_rn(1.f, nrm) : 0.f;
    for (int j = 0; j < TQ_GROUP; j++) buf[j] *= inv;
    // rotation: signs1 -> orthonormal FWHT-128 -> signs2 (the tables are __constant__)
    for (int j = 0; j < TQ_GROUP; j++) buf[j] *= TQ3_SIGNS1[j];
    for (int h = 1; h < TQ_GROUP; h *= 2)
        for (int i = 0; i < TQ_GROUP; i += h * 2)
            for (int j = i; j < i + h; j++) {
                const float a = buf[j], b = buf[j + h];
                buf[j] = a + b;
                buf[j + h] = a - b;
            }
    const float sc = 0.08838834764831845f;
    for (int j = 0; j < TQ_GROUP; j++) buf[j] *= sc;
    for (int j = 0; j < TQ_GROUP; j++) buf[j] *= TQ3_SIGNS2[j];
    const float* cen = TQ3_CENTROIDS;
    const float* mids = TQ3_MIDS;
    float rsq = 0.f;
#pragma unroll
    for (int b = 0; b < 32; ++b) blk->qs[b] = 0;
#pragma unroll
    for (int b = 0; b < 16; ++b) blk->signs[b] = 0;
    for (int j = 0; j < TQ_GROUP; j++) {
        int lo = 0, hi = 7;
        const float v = buf[j];
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (v < mids[mid]) hi = mid; else lo = mid + 1;
        }
        const int idx = lo;
        blk->qs[j / 4] |= (uint8_t) (idx & 3) << ((j % 4) * 2);
        if (idx & 4) blk->signs[j / 8] |= (uint8_t) (1 << (j % 8));
        rsq = __fadd_rn(rsq, __fmul_rn(cen[idx], cen[idx]));
    }
    const float rn = __fsqrt_rn(rsq);
    const float corrected = rn > 1e-10f ? __fdiv_rn(nrm, rn) : nrm;
    blk->norm = tq_f32_to_f16(corrected);
}

// One thread per (token/pos, kv_head, group, side) 128-value group.
// side 0 = K, 1 = V; `step` form reads pos from device memory (graph-capturable).
template <bool STEP>
__global__ void kv_append_turbo3_kernel(uint8_t* __restrict__ k_tq, uint8_t* __restrict__ v_tq,
                                        uint8_t* __restrict__ hk_tq, uint8_t* __restrict__ hv_tq,
                                        uint8_t* __restrict__ sk_tq, uint8_t* __restrict__ sv_tq,
                                        const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                        int64_t pos0, const float* __restrict__ K, const float* __restrict__ V,
                                        int kv_heads, int head_dim, int page_size) {
    const int groups = head_dim / TQ_GROUP;
    const int per_pos = kv_heads * groups * 2;
    long long ti = 0;
    int r = 0;
    if (STEP) {
        const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
        if (t >= per_pos) return;
        r = t;
    } else {
        ti = blockIdx.x;
        r = threadIdx.x;
        if (r >= per_pos) return;
    }
    const int side = r & 1;
    const int r2 = r >> 1;
    const int h = r2 / groups, g = r2 % groups;
    const long long pos = STEP ? (long long) __ldg(step + kStepPos) : pos0 + ti;
    const long long blk_i = pos / page_size;
    const int page = table[blk_i];
    uint8_t* const host = side ? hv_tq : hk_tq;
    uint8_t* const stage = side ? sv_tq : sk_tq;
    if (page < 0 && host == nullptr && stage == nullptr) return;
    const long long row = ((long long) page * kv_heads + h) * page_size + (pos % page_size);
    const long long hrow = (blk_i * kv_heads + h) * page_size + (pos % page_size);
    const uint64_t row_bytes = kv_turbo3_side_bytes_per_head(head_dim);
    const float* src = side ? V : K;
    const float* base = src + (long long) ((STEP ? 0 : ti * kv_heads) + h) * head_dim + g * TQ_GROUP;
    float buf[TQ_GROUP];
    for (int j = 0; j < TQ_GROUP; j++) buf[j] = base[j];
    block_turbo3 blk;
    tq3_quantize(buf, &blk);
    // explicit byte stores: no assumption about the destination's alignment or about how the compiler
    // copies the 50-byte struct
    auto store_blk = [](uint8_t* dst, const block_turbo3& b) {
        const uint8_t* s2 = reinterpret_cast<const uint8_t*>(&b);
        volatile uint8_t* d = reinterpret_cast<volatile uint8_t*>(dst);
        for (int i = 0; i < (int) sizeof(block_turbo3); ++i) d[i] = s2[i];
    };
    if (page >= 0) {
        uint8_t* dst = (side ? v_tq : k_tq) + (uint64_t) row * row_bytes + (uint64_t) g * sizeof(block_turbo3);
        store_blk(dst, blk);
    }
    if (host != nullptr) {
        uint8_t* dst = host + (uint64_t) hrow * row_bytes + (uint64_t) g * sizeof(block_turbo3);
        store_blk(dst, blk);
    }
    if (stage != nullptr) {
        uint8_t* dst = stage + (uint64_t) hrow * row_bytes + (uint64_t) g * sizeof(block_turbo3);
        store_blk(dst, blk);
    }
}

// One thread per (id, kv_head, group, side): gather selected cells into fp16 scratch (rotated values).
__global__ void kv_gather_turbo3_kernel(const uint8_t* __restrict__ k_tq, const uint8_t* __restrict__ v_tq,
                                        const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                        const int32_t* __restrict__ step, int64_t max_ids, int kv_heads,
                                        int head_dim, int page_size, uint16_t* __restrict__ k_scratch,
                                        uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    if (n_ids > max_ids) return;   // guard: never exceeds the published width
    const int groups = head_dim / TQ_GROUP;
    const long long total = n_ids * kv_heads * groups * 2;
    const long long t = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const long long per_side = (long long) kv_heads * groups;
    int side = (int) (t % 2); const long long r = t / 2;
    const long long id = r / per_side; const long long r2 = r % per_side;
    const int h = (int) (r2 / groups), g = (int) (r2 % groups);
    const int cell = ids[id];
    const int page = table[cell / page_size];
    const uint64_t row_bytes = kv_turbo3_side_bytes_per_head(head_dim);
    uint16_t* out = (side ? v_scratch : k_scratch) + ((uint64_t) id * kv_heads + h) * head_dim + g * TQ_GROUP;
    if (page < 0) {
        for (int j = 0; j < TQ_GROUP; j++) out[j] = 0;
        return;
    }
    const long long row = ((long long) page * kv_heads + h) * page_size + (cell % page_size);
    const uint8_t* src = (side ? v_tq : k_tq) + (uint64_t) row * row_bytes + (uint64_t) g * sizeof(block_turbo3);
    const block_turbo3 blk = *reinterpret_cast<const block_turbo3*>(src);
    const float* cen = TQ3_CENTROIDS;
    const float norm = f32_from_f16(blk.norm);
    for (int j = 0; j < TQ_GROUP; j++) {
        const int idx = ((blk.qs[j / 4] >> ((j % 4) * 2)) & 3) | (((blk.signs[j / 8] >> (j % 8)) & 1) << 2);
        out[j] = f16_from_f32(cen[idx] * norm);
    }
}

// One warp per 128-group: each lane holds 4 consecutive values (float4). Stages h=1,2 are local butterflies on
// the lane's 4 values; h=4..64 are one __shfl_xor_sync each (lane ^ (h/4)), combining own/partner into the same
// lower/upper slot tq_fwht128 writes - the arithmetic order per element is identical to tq_rotate (the parity test
// checks it bit for bit). Anbeeld's shfl-based inv-FWHT butterfly and spiritbuun's MMA path use the same idea.
template <bool INV>
__global__ void kv_turbo3_rotate_kernel(float* __restrict__ x, long long total_groups, int head_dim) {
    const int lane = threadIdx.x & 31;
    const long long g_all = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (g_all >= total_groups) return;
    const int groups = head_dim / TQ_GROUP;
    const long long row = g_all / groups;
    const int g = (int) (g_all % groups);
    float* p = x + row * head_dim + g * TQ_GROUP + 4 * lane;
    float4 v = *reinterpret_cast<const float4*>(p);
    const float* s_first = INV ? tq_signs2() : tq_signs1();
    const float* s_last = INV ? tq_signs1() : tq_signs2();
    const int j = 4 * lane;
    v.x *= s_first[j + 0]; v.y *= s_first[j + 1]; v.z *= s_first[j + 2]; v.w *= s_first[j + 3];
    {   // h = 1, h = 2
        const float a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
        const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
        v.x = b0 + b2; v.z = b0 - b2; v.y = b1 + b3; v.w = b1 - b3;
    }
    // h = 4, 8, 16, 32, 64 -> partner lanes differ in bits 0..4 of the lane id
#pragma unroll
    for (int st = 1; st <= 16; st <<= 1) {
        const float px = __shfl_xor_sync(0xffffffffu, v.x, st);
        const float py = __shfl_xor_sync(0xffffffffu, v.y, st);
        const float pz = __shfl_xor_sync(0xffffffffu, v.z, st);
        const float pw = __shfl_xor_sync(0xffffffffu, v.w, st);
        if ((lane & st) == 0) {   // lower slot: a + b
            v.x += px; v.y += py; v.z += pz; v.w += pw;
        } else {                  // upper slot: a - b (partner is the lower value)
            v.x = px - v.x; v.y = py - v.y; v.z = pz - v.z; v.w = pw - v.w;
        }
    }
    const float inv = 0.08838834764831845f;
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    v.x *= s_last[j + 0]; v.y *= s_last[j + 1]; v.z *= s_last[j + 2]; v.w *= s_last[j + 3];
    *reinterpret_cast<float4*>(p) = v;
}

}  // namespace

void kv_append_turbo3_step(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, const int32_t* step,
                           const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                           uint8_t* hk_tq, uint8_t* hv_tq) {
    validate(s, "kv_append_turbo3");
    const int total = (int) (s.n_head_kv * (s.head_dim / TQ_GROUP) * 2);
    const unsigned blocks = (unsigned) ((total + 63) / 64);
    kv_append_turbo3_kernel<true><<<blocks, 64, 0, (cudaStream_t) stream>>>(
        k_tq, v_tq, hk_tq, hv_tq, nullptr, nullptr, page_table, step, 0, kcur, vcur,
        (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_turbo3 step launch");
}

void kv_append_turbo3(uint8_t* k_tq, uint8_t* v_tq, const int32_t* page_table, int64_t pos0, int64_t T,
                      const float* K, const float* V, const QsaShapes& s, void* stream,
                      uint8_t* hk_tq, uint8_t* hv_tq, uint8_t* sk_tq, uint8_t* sv_tq) {
    if (T <= 0) return;
    validate(s, "kv_append_turbo3");
    const int per_pos = (int) (s.n_head_kv * (s.head_dim / TQ_GROUP) * 2);
    const unsigned threads = (unsigned) ((per_pos + 31) / 32 * 32);
    kv_append_turbo3_kernel<false><<<(unsigned) T, threads, 0, (cudaStream_t) stream>>>(
        k_tq, v_tq, hk_tq, hv_tq, sk_tq, sv_tq, page_table, nullptr, pos0, K, V,
        (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_turbo3 batch launch");
}

void kv_gather_turbo3_step(const uint8_t* k_tq, const uint8_t* v_tq, const int32_t* page_table, const int32_t* ids,
                           const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                           uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_turbo3");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / TQ_GROUP) * 2;
    const unsigned blocks = (unsigned) ((total + 127) / 128);
    kv_gather_turbo3_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        k_tq, v_tq, page_table, ids, step, max_ids, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_turbo3 launch");
}

void kv_turbo3_rotate_rows(float* x, int64_t n_rows, int64_t head_dim, void* stream) {
    if (n_rows <= 0) return;
    const long long total = n_rows * (head_dim / TQ_GROUP);
    const unsigned blocks = (unsigned) ((total + 3) / 4);   // 4 warps (128 threads), one warp per 128-group
    kv_turbo3_rotate_kernel<false><<<blocks, 128, 0, (cudaStream_t) stream>>>(x, total, (int) head_dim);
    check("kv_turbo3_rotate_rows launch");
}

void kv_turbo3_unrotate_rows(float* x, int64_t n_rows, int64_t head_dim, void* stream) {
    if (n_rows <= 0) return;
    const long long total = n_rows * (head_dim / TQ_GROUP);
    const unsigned blocks = (unsigned) ((total + 3) / 4);
    kv_turbo3_rotate_kernel<true><<<blocks, 128, 0, (cudaStream_t) stream>>>(x, total, (int) head_dim);
    check("kv_turbo3_unrotate_rows launch");
}

}  // namespace basalt::kernels
