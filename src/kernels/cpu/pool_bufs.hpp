// src/kernels/cpu/pool_bufs.hpp - ExpertPool's per-expert buffers, shared by pool.cpp and pool_native.cpp.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <atomic>
#include <cstdint>

namespace basalt::kernels::cpu {

struct alignas(64) ExpertPool::FusedBlocks {
    std::atomic<int> blocks_left{0};
    std::atomic<int> rows_left[kNativeMaxFF / kExl3Had];   // gate and up rows
    std::atomic<int> out_left[kExl3MaxN / kExl3Had];       // down rows
};

}  // namespace basalt::kernels::cpu
