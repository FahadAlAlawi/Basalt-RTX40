// src/prefill/fp4_dense_e2m1.cuh - E2M1 code pair for float pairs on the devices without a conversion instruction.
#pragma once

#include <cmath>
#include <cstdint>

namespace basalt::prefill::fp4_dense {

// Two values as a byte of E2M1 codes, `lo` in the low nibble, rounded to nearest with ties to the even code (sm_89 has no
// conversion to E2M1: the same rounding spelled out).
__device__ __forceinline__ uint32_t e2m1_pair(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(lo), "f"(hi));   // the first source is the high nibble
    return (uint32_t) (c & 0xff);
#else
    const auto code = [](float v) -> uint32_t {
        const float a = fabsf(v);
        const uint32_t m = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
        return m | (v < 0.0f && m ? 8u : 0u);
    };
    return code(lo) | (code(hi) << 4);
#endif
}

}  // namespace basalt::prefill::fp4_dense
