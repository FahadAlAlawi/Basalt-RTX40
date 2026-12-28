// src/prefill/fp4_dense_reread.cuh - the block shape of the quantizers that read a row more than once.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::fp4_dense::detail {

// The blocks of a quantizer that reads a row once per reduction (its RMS, its largest value) and once more for its codes.
// When the chunk outgrows a small L2 and all its rows are in flight, the rereads go to memory again: there, smaller blocks
// that ask for unused shared memory bound the blocks resident on an SM, and so the rows in flight, until a reread hits.
struct RereadShape {
    unsigned grid, threads;
    size_t smem;
};
inline RereadShape reread_shape(int64_t rows, int64_t cols) {
    constexpr int64_t kBT = 256;
    const auto padded = [](int64_t t) { return (t + kBT - 1) / kBT * kBT; };
#if BASALT_CUDA_CC == 121
    constexpr int64_t kL2Bytes = 20 << 20;
    if (rows * cols * (int64_t) sizeof(float) > kL2Bytes)
        return {(unsigned) (padded(rows) / 2), 64, 48 << 10};
#endif
    return {(unsigned) (padded(rows) / 8), 256, 0};
}

}  // namespace basalt::prefill::fp4_dense::detail
