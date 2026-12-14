// include/basalt/kernels/kv_turbo.hpp - TurboQuant KV formats (turbo2/3/4): per-128-group direction
// quantisation - L2-normalise the group, rotate it (random signs + fast Walsh-Hadamard + signs), map
// each rotated coordinate to its Lloyd-Max centroid for N(0, 1/128), store the group's CORRECTED norm
// (the group norm divided by the reconstructed direction's norm, so the quantised row carries the
// right length) once per block. 3 bits/value packed as 2-bit index + a separate sign plane, mirroring
// k8v5's fifth-bit layout so the QSA dequant kernels gain a third unpack, not a new class of them.
//
// Basalt's existing tiers stay the reference: INT8 (8.03 b/value), q4_0 (4.5), k8v5 (3.66 K8/V5),
// k8v4 (3.19). Turbo adds the sub-4-bit points with a CODEBOOK - what Basalt does not have. Its WHT
// story (kv_q4.hpp: rotate by H, <Hq,Hk>=<q,k>, rotate the output back) is already the paper's first
// stage, so what ports is: the N(0,1/128) Lloyd-Max codebooks, the corrected-norm quantiser, the
// 2/3-bit packings, and the query-side rotation contract.
//
// Ported from TheTom/llama-cpp-turboquant (MIT): constants and the corrected-norm rule are verbatim
// from ggml/src/ggml-cuda/turbo-quant.cuh and ggml/src/ggml-turbo-quant.c (arXiv 2504.19874,
// ICLR 2026). Shared inline core: the CUDA kernels, the QSA dequant path, and this repo's parity
// test all call THESE functions (kv_reposition.hpp's rule; rope.hpp's test philosophy).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define TQ_HD __host__ __device__
#else
#define TQ_HD
#endif

namespace basalt::kernels {

inline constexpr int TQ_GROUP = 128;          ///< rotation/norm group (== head_dim of the Qwen4exp artifact: two groups per 256)
inline constexpr int QK_TURBO = 128;          ///< one block per group (the fork's final layout)

// ---- Lloyd-Max centroids / midpoints for N(0, 1/128) (the group is unit-normed before the lookup) ----

struct TqCodebook {
    int n;                    ///< levels (4, 8, 16)
    const float * centroids;  ///< n values
    const float * mids;       ///< n-1 boundaries: idx = # of mids below val
};

TQ_HD inline const float * tq_centroids_2() {
    static const float c[4] = { -0.133462f, -0.039994f, 0.039994f, 0.133462f };
    return c;
}
TQ_HD inline const float * tq_mids_2() {
    static const float m[3] = { -0.086728f, 0.0f, 0.086728f };
    return m;
}
TQ_HD inline const float * tq_centroids_3() {
    static const float c[8] = { -0.190685f, -0.117832f, -0.065717f, -0.021460f,
                                 0.021460f,  0.065717f,  0.117832f,  0.190685f };
    return c;
}
TQ_HD inline const float * tq_mids_3() {
    static const float m[7] = { -0.154259f, -0.091775f, -0.043589f, 0.0f,
                                 0.043589f,  0.091775f,  0.154259f };
    return m;
}
TQ_HD inline const float * tq_centroids_4() {
    static const float c[16] = { -0.173926f, -0.117195f, -0.089527f, -0.068756f,
                                 -0.051262f, -0.035597f, -0.020989f, -0.006938f,
                                  0.006938f,  0.020989f,  0.035597f,  0.051262f,
                                  0.068756f,  0.089527f,  0.117195f,  0.173926f };
    return c;
}
TQ_HD inline const float * tq_mids_4() {
    static const float m[15] = { -0.145561f, -0.103361f, -0.079142f, -0.060009f,
                                 -0.043430f, -0.028293f, -0.013964f,  0.000000f,
                                  0.013964f,  0.028293f,  0.043430f,  0.060009f,
                                  0.079142f,  0.103361f,  0.145561f };
    return m;
}

TQ_HD inline int tq_nearest(const float * mids, int n_mids, float v) {
    int lo = 0, hi = n_mids;                 // binary search: idx = count of mids < v
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (v < mids[mid]) hi = mid; else lo = mid + 1;
    }
    return lo;
}

// ---- the fork's random-sign WHT (seed 42; the CUDA constant arrays transcribed) ----

TQ_HD inline const float * tq_signs1() {
    static const float s[TQ_GROUP] = {
        -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
         1.f, -1.f, 1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, -1.f,
        -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f,
         1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, -1.f, 1.f, 1.f, 1.f, 1.f, -1.f, 1.f,
        -1.f, -1.f, 1.f, -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, -1.f, 1.f, 1.f,
         1.f, -1.f, -1.f, 1.f, 1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f,
        -1.f, 1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, 1.f, 1.f, 1.f, -1.f, 1.f, -1.f, 1.f,
         1.f, -1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f
    };
    return s;
}
TQ_HD inline const float * tq_signs2() {
    static const float s[TQ_GROUP] = {
         1.f, 1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, -1.f,
         1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f, 1.f, 1.f,
         1.f, 1.f, -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, -1.f,
         1.f, -1.f, 1.f, 1.f, 1.f, -1.f, -1.f, 1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f,
         1.f, -1.f, 1.f, -1.f, -1.f, -1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f,
        -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f, -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, -1.f,
         1.f, -1.f, 1.f, 1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f,
        -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, -1.f
    };
    return s;
}

/// Orthonormal FWHT of 128 floats in place (self-inverse up to the scale, folded in).
TQ_HD inline void tq_fwht128(float * x) {
    for (int h = 1; h < TQ_GROUP; h *= 2)
        for (int i = 0; i < TQ_GROUP; i += h * 2)
            for (int j = i; j < i + h; j++) {
                const float a = x[j], b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
    const float inv = 0.08838834764831845f;
    for (int i = 0; i < TQ_GROUP; i++) x[i] *= inv;
}

/// Forward rotation: signs1 -> FWHT -> signs2.  (Inverse: signs2 -> FWHT -> signs1 - the transform's
/// own inverse up to the sign flips, which is the attention output's rotate-back path.)
TQ_HD inline void tq_rotate(float * x) {
    const float * s1 = tq_signs1(), * s2 = tq_signs2();
    for (int i = 0; i < TQ_GROUP; i++) x[i] *= s1[i];
    tq_fwht128(x);
    for (int i = 0; i < TQ_GROUP; i++) x[i] *= s2[i];
}
TQ_HD inline void tq_rotate_inv(float * x) {
    const float * s1 = tq_signs1(), * s2 = tq_signs2();
    for (int i = 0; i < TQ_GROUP; i++) x[i] *= s2[i];
    tq_fwht128(x);
    for (int i = 0; i < TQ_GROUP; i++) x[i] *= s1[i];
}

// ---- block rows (the fork's sizes; head rows are contiguous groups) ----
// turbo2: uint16 norm + 32 B of 2-bit indices                 = 34 B / 128 = 2.125 bits/value
// turbo3: uint16 norm + 32 B low-2-bits + 16 B sign plane     = 50 B / 128 = 3.125 bits/value
// turbo4: uint16 norm + 64 B of 4-bit indices                 = 66 B / 128 = 4.125 bits/value

struct block_turbo2 { uint16_t norm; uint8_t qs[32]; };
struct block_turbo3 { uint16_t norm; uint8_t qs[32]; uint8_t signs[16]; };
struct block_turbo4 { uint16_t norm; uint8_t qs[64]; };

// f16 helpers: identical arithmetic to kv_reposition.hpp's (when both land in the repo, keep ONE
// copy in a shared header; duplicated here so this prototype is self-contained).
TQ_HD inline uint16_t tq_f32_to_f16(float x) {
    union { float f; uint32_t u; } v = {x};
    uint32_t u = v.u, sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = (m >> (shift - 1)) & 1u, rem = m & ((1u << (shift - 1)) - 1u);
        uint32_t rr = m >> shift;
        if (half && rem) ++rr;
        return (uint16_t)(sign | rr);
    }
    uint32_t half = (m >> 12) & 1u, rem = m & 0xFFFu;
    uint16_t rr = (uint16_t)(m >> 13);
    if (half && (rem || (rr & 1u))) ++rr;
    return (uint16_t)(sign | ((uint32_t)e << 10) | rr);
}
TQ_HD inline float tq_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    union { float f; uint32_t u; } out;
    if (e == 0) {
        if (m == 0) { out.u = sign; return out.f; }
        while (!(m & 0x400u)) { m <<= 1; e--; }
        e++; m &= 0x3FFu;
        out.u = sign | (((uint32_t)(e + 127 - 15)) << 23) | (m << 13);
        return out.f;
    }
    if (e == 31) { out.u = sign | 0x7F800000u | (m << 13); return out.f; }
    out.u = sign | (((uint32_t)e + 112u) << 23) | (m << 13);
    return out.f;
}

/// Quantise ONE 128-group: f32 in -> block out (bits identical to the reference's arithmetic:
/// f32 norm, f32 rotation, f32 lookup, corrected f16 norm).
template <typename Block, int BITS>
TQ_HD inline void tq_quantize_group(const float * x, Block * blk) {
    float buf[TQ_GROUP];
    float nsq = 0.f;
    for (int j = 0; j < TQ_GROUP; j++) { buf[j] = x[j]; nsq += buf[j] * buf[j]; }
    const float grp_norm = std::sqrt(nsq);
    const float inv = grp_norm > 1e-10f ? 1.f / grp_norm : 0.f;
    for (int j = 0; j < TQ_GROUP; j++) buf[j] *= inv;
    tq_rotate(buf);
    const float * cen = BITS == 2 ? tq_centroids_2() : BITS == 3 ? tq_centroids_3() : tq_centroids_4();
    const float * mids = BITS == 2 ? tq_mids_2() : BITS == 3 ? tq_mids_3() : tq_mids_4();
    constexpr int NM = (1 << BITS) - 1;   // midpoints count
    float rsq = 0.f;
    std::memset(blk->qs, 0, sizeof(blk->qs));
    if constexpr (BITS == 3) std::memset(blk->signs, 0, sizeof(blk->signs));
    for (int j = 0; j < TQ_GROUP; j++) {
        const int idx = tq_nearest(mids, NM, buf[j]);
        if constexpr (BITS == 2) {
            blk->qs[j / 4] |= (uint8_t) (idx & 3) << ((j % 4) * 2);
        } else if constexpr (BITS == 3) {
            blk->qs[j / 4] |= (uint8_t) (idx & 3) << ((j % 4) * 2);
            if (idx & 4) blk->signs[j / 8] |= (uint8_t) (1 << (j % 8));
        } else {
            blk->qs[j / 2] |= (uint8_t) (idx & 0xF) << ((j % 2) * 4);
        }
        rsq += cen[idx] * cen[idx];
    }
    const float rn = std::sqrt(rsq);
    const float corrected = rn > 1e-10f ? grp_norm / rn : grp_norm;
    blk->norm = tq_f32_to_f16(corrected);
}

/// Dequantise ONE group: block -> f32 (still ROTATED; the attention kernel consumes rotated groups
/// and rotates the query the same way - <Rq,Rk>=<q,k> - and rotates the output back).
template <typename Block, int BITS>
TQ_HD inline void tq_dequant_group(const Block * blk, float * x) {
    const float * cen = BITS == 2 ? tq_centroids_2() : BITS == 3 ? tq_centroids_3() : tq_centroids_4();
    const float norm = tq_f16_to_f32(blk->norm);
    for (int j = 0; j < TQ_GROUP; j++) {
        int idx;
        if constexpr (BITS == 2) idx = (blk->qs[j / 4] >> ((j % 4) * 2)) & 3;
        else if constexpr (BITS == 3)
            idx = ((blk->qs[j / 4] >> ((j % 4) * 2)) & 3) | (((blk->signs[j / 8] >> (j % 8)) & 1) << 2);
        else idx = (blk->qs[j / 2] >> ((j % 2) * 4)) & 0xF;
        x[j] = cen[idx] * norm;
    }
    tq_rotate_inv(x);
}

}  // namespace basalt::kernels
