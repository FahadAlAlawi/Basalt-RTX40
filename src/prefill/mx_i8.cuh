// src/prefill/mx_i8.cuh - block-scaled products on the int8 tensor cores (mma m16n8k32 s8), for the compute capabilities below
// 10.0, whose tensor cores take no block scales.
//
// The activation planes hold int8 codes there (mxfp8_scale.cuh). An MXFP4 weight doubled is an integer of at most 12: exact as an
// int8 code. An MXFP8 weight's E4M3 value (at most 448) is rounded once to the int8 code kE4m3Unit apart. Each 32 inputs then sum
// exactly in int32, and that sum times its two block scales is added in FP32, in K order: the rounding a double scaled product has
// too. The sums start on the bits of 1.5 * 2^23, so read as FP32 they are that number plus the sum: no conversion instruction.
#pragma once

#include "basalt/prefill/mxfp8_scale.cuh"

#include "../kernels/cuda/mx_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::prefill::mxfp8::i8 {

constexpr int kSumBits = 0x4B400000;          // 1.5 * 2^23; a 32-value sum is at most 32 * 127 * 127 < 2^22
constexpr float kSumBase = 12582912.0f;
constexpr float kE4m3Step = 0.283447265625f;  // an FP16 number: 448 of it is 126.98
constexpr float kE4m3Unit = 1.0f / kE4m3Step; // what a code of an MXFP8 weight stands for
constexpr float kE2m1Unit = 0.5f;             // ... of an MXFP4 weight

/// prmt itself: a selector's bit 3 fills the byte with the picked byte's sign (__byte_perm clears that bit).
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

/// Eight E2M1 codes (a byte: code j low, code j + 4 high) doubled, as int8: codes 0 to 3 in `lo`, 4 to 7 in `hi`.
__device__ __forceinline__ void e2m1x8(uint32_t x, uint32_t& lo, uint32_t& hi) {
    const auto four = [](uint32_t t, uint32_t sign) {   // t: a code's three magnitude bits a nibble in bytes 0 and 2; sign: a code's in bit 7 of its byte
        const uint32_t sel = prmt(t, 0u, 0x4420) & 0x7777u, neg = prmt(sign, 0u, 0xBA98);
        return (prmt(0x03020100u, 0x0C080604u, sel) & ~neg) | (prmt(0xFDFEFF00u, 0xF4F8FAFCu, sel) & neg);
    };
    const uint32_t up = x >> 4, down = x << 4;
    lo = four((x & 0x0F0F0F0Fu) | (up & 0xF0F0F0F0u), down);
    hi = four((up & 0x0F0F0F0Fu) | ((x >> 8) & 0xF0F0F0F0u), x);
}

/// Four E4M3 codes as int8, each rint(value * kE4m3Step).
__device__ __forceinline__ uint32_t e4m3x4(uint32_t x) {
    const __half2 k = __float2half2_rn(kE4m3Step), base = __float2half2_rn(1536.0f);   // FP16's steps are 1 from 1,024 to 2,048
    const auto two = [&](uint32_t c) {
        const uint32_t h = kernels::mxmma::e4m3x2_half2(c);
        const __half2 v = __hfma2(*reinterpret_cast<const __half2*>(&h), k, base);
        return *reinterpret_cast<const uint32_t*>(&v);
    };
    return __byte_perm(two(x), two(x >> 16), 0x6420);
}

/// Scale byte KS of a word (2^(u - 127)): its bits moved into the exponent. 0 is 0, a block of zeros. 255 is infinite: it marks a
/// block of activations with a value that is not finite, so its rows are not finite either; a weight word goes through weight_word first.
template <int KS>
__device__ __forceinline__ float scale_at(uint32_t w) {
    if constexpr (KS == 3) return __uint_as_float((w >> 1) & 0x7F800000u);
    else return __uint_as_float((w << (23 - 8 * KS)) & 0x7F800000u);
}
/// A weight scale word whose reserved bytes (255; no pack holds one) are 0.
__device__ __forceinline__ uint32_t weight_word(uint32_t w) { return w & ~__vcmpeq4(w, 0xFFFFFFFFu); }

/// acc += (a b) fa fb for one 32-value step: `a` 16 activation rows, b0, b1 8 weight rows, as mma.m16n8k32 lays them out. fa0, fa1: this
/// thread's two rows' scales, fb0, fb1 its two columns'.
__device__ __forceinline__ void step(float (&acc)[4], const unsigned* a, unsigned b0, unsigned b1, float fa0, float fa1, float fb0,
                                     float fb1) {
    int d[4];
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(kSumBits));
    // (base + sum) fa - base fa is sum fa exactly: fa is a power of two
    const float n0 = -kSumBase * fa0, n1 = -kSumBase * fa1;
    acc[0] = fmaf(fmaf(__int_as_float(d[0]), fa0, n0), fb0, acc[0]);
    acc[1] = fmaf(fmaf(__int_as_float(d[1]), fa0, n0), fb1, acc[1]);
    acc[2] = fmaf(fmaf(__int_as_float(d[2]), fa1, n1), fb0, acc[2]);
    acc[3] = fmaf(fmaf(__int_as_float(d[3]), fa1, n1), fb1, acc[3]);
}

}  // namespace basalt::prefill::mxfp8::i8
