// include/basalt/kernels/kv_turbo3_tables.cuh - device-side constant tables of the turbo3 format
// (the values of kv_turbo.hpp's tq_signs1 / tq_signs2 / tq_centroids_3 / tq_mids_3, as plain arrays so the kernels
// do not depend on function-local statics. The sign planes are __constant__ broadcast tables; the centroids are a
// plain device array: their indices differ per lane, where __constant__ serialises the lookup).
#pragma once

#include <cstdint>

namespace basalt::kernels {

static __constant__ float TQ3_SIGNS1[128] = {
    -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f,
    -1.f, -1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
    1.f, -1.f, 1.f, -1.f, 1.f, -1.f, -1.f, 1.f,
    1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, -1.f,
    -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f,
    -1.f, 1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f,
    1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f, -1.f,
    1.f, -1.f, 1.f, 1.f, 1.f, 1.f, -1.f, 1.f,
    -1.f, -1.f, 1.f, -1.f, -1.f, -1.f, 1.f, -1.f,
    -1.f, -1.f, 1.f, -1.f, -1.f, -1.f, 1.f, 1.f,
    1.f, -1.f, -1.f, 1.f, 1.f, 1.f, -1.f, -1.f,
    1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f,
    -1.f, 1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f,
    1.f, 1.f, 1.f, 1.f, -1.f, 1.f, -1.f, 1.f,
    1.f, -1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f,
    -1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f,
};
static __constant__ float TQ3_SIGNS2[128] = {
    1.f, 1.f, 1.f, 1.f, -1.f, 1.f, 1.f, -1.f,
    1.f, -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, -1.f,
    1.f, 1.f, -1.f, -1.f, 1.f, -1.f, 1.f, -1.f,
    1.f, -1.f, -1.f, 1.f, -1.f, 1.f, 1.f, 1.f,
    1.f, 1.f, -1.f, -1.f, -1.f, 1.f, -1.f, -1.f,
    -1.f, -1.f, -1.f, -1.f, 1.f, 1.f, 1.f, -1.f,
    1.f, -1.f, 1.f, 1.f, 1.f, -1.f, -1.f, 1.f,
    -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, 1.f,
    1.f, -1.f, 1.f, -1.f, -1.f, -1.f, -1.f, 1.f,
    -1.f, 1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f,
    -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f,
    -1.f, -1.f, -1.f, 1.f, -1.f, -1.f, 1.f, -1.f,
    1.f, -1.f, 1.f, 1.f, 1.f, -1.f, -1.f, 1.f,
    -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, -1.f, 1.f,
    -1.f, 1.f, -1.f, 1.f, 1.f, -1.f, 1.f, -1.f,
    1.f, -1.f, -1.f, -1.f, -1.f, -1.f, 1.f, -1.f,
};
static __device__ const float TQ3_CENTROIDS[8] = {
    -0.190685f, -0.117832f, -0.065717f, -0.021460f, 0.021460f, 0.065717f, 0.117832f, 0.190685f,
};
static __constant__ float TQ3_MIDS[7] = {
    -0.154259f, -0.091775f, -0.043589f, 0.0f, 0.043589f, 0.091775f, 0.154259f,
};

}  // namespace basalt::kernels
