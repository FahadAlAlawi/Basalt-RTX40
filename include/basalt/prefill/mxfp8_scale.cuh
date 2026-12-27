// The two activation planes of moe_mxfp8.hpp and the power-of-two scale of each 32-value block. The codes are E4M3 for the
// block-scaled FP8 tensor cores, and int8 below compute capability 10.0, where the products run on the int8 ones (prefill/mx_i8.cuh):
// the same bytes in the same places, and a third of the rounding error (an int8 block has steps of a 64th to a 127th of its largest value,
// E4M3 steps of an eighth of each value's own power of two).
#pragma once

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {

__host__ __device__ inline size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

#if defined(BASALT_CUDA_CC) && BASALT_CUDA_CC < 100
constexpr bool kI8Planes = true;
#else
constexpr bool kI8Planes = false;
#endif
constexpr float kCodeMax = kI8Planes ? 127.0f : 448.0f;   // the largest code's value

/// |v| for a block's largest value; below 10.0 a value that is not finite is infinite here, which block_scale marks.
__device__ __forceinline__ float code_abs(float v) {
    const float a = fabsf(v);
    if constexpr (kI8Planes) return a <= 3.402823466e38f ? a : INFINITY;
    else return a;
}

/// The codes of two values already times block_scale's `inv`, the first in the low byte.
__device__ __forceinline__ uint16_t code2(float a, float b) {
    if constexpr (kI8Planes) {   // rint, half to even: the low byte of 1.5 * 2^23 + v
        const uint32_t x = __float_as_uint(a + 12582912.0f), y = __float_as_uint(b + 12582912.0f);
        return (uint16_t) ((x & 0xFFu) | (y & 0xFFu) << 8);
    } else {
        return (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    }
}
__device__ __forceinline__ uint8_t code1(float v) {
    if constexpr (kI8Planes) return (uint8_t) __float_as_uint(v + 12582912.0f);
    else return (uint8_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint8_t block_scale(float amax, float& inv) {
    uint8_t sb = 0u;
    inv = 0.0f;
    if constexpr (kI8Planes) {
        if (__float_as_uint(amax) == 0x7F800000u) return 255u;   // not finite: the products' scale is infinite
    }
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / kCodeMax);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    return sb;
}

// A warp writes one aligned block of 32 consecutive values to the activation planes.
__device__ __forceinline__ void put_block(float v, void* planes, size_t col, int rows, int width) {
    float amax = code_abs(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    float scale;
    const uint8_t code = block_scale(amax, scale);
    auto* dst = static_cast<uint8_t*>(planes);
    dst[col] = code1(v * scale);
    if ((col & 31) == 0) dst[scale_off(rows, width) + col / 32] = code;
}

}  // namespace basalt::prefill::mxfp8
