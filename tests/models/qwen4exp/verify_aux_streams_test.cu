// tests/models/qwen4exp/verify_aux_streams_test.cu - the verify windows' auxiliary stream sets and the L2 evict-first
// policy: create_verify_aux_streams builds the lazy commit pair on a lazy-capable device and the L2 read-ahead pair on
// an older one, never both (lazy_on() keys off the lazy stream); ptx::evict_first_policy() returns a real policy handle
// on sm_80+. Exit 77 without a GPU.
#include "basalt/kernels/ptx_async.cuh"
#include "basalt/models/qwen4exp/decode/verify_aux_streams.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace q4 = basalt::models::qwen4exp;

namespace {

void release(q4::VerifyAuxStreams& a) {
    if (a.lazy) cudaStreamDestroy(a.lazy);
    if (a.lazy_fork) cudaEventDestroy(a.lazy_fork);
    if (a.lazy_join) cudaEventDestroy(a.lazy_join);
    if (a.ahead) cudaStreamDestroy(a.ahead);
    if (a.ahead_fork) cudaEventDestroy(a.ahead_fork);
    if (a.ahead_join) cudaEventDestroy(a.ahead_join);
    a = q4::VerifyAuxStreams{};
}

bool test_stream_sets() {
    // A lazy-capable device (CC 9.0+): the lazy commit pair only.
    {
        q4::VerifyAuxStreams a;
        std::string err;
        if (!q4::create_verify_aux_streams(true, a, err)) {
            std::printf("FAIL create(lazy): %s\n", err.c_str());
            return false;
        }
        const bool ok = a.lazy != nullptr && a.lazy_fork != nullptr && a.lazy_join != nullptr && a.ahead == nullptr &&
                        a.ahead_fork == nullptr && a.ahead_join == nullptr;
        release(a);
        if (!ok) {
            std::printf("FAIL create(lazy): expected the lazy pair only\n");
            return false;
        }
    }
    // An older device: the L2 read-ahead pair only, so the lazy stream stays null and lazy_on() is false there.
    {
        q4::VerifyAuxStreams a;
        std::string err;
        if (!q4::create_verify_aux_streams(false, a, err)) {
            std::printf("FAIL create(ahead): %s\n", err.c_str());
            return false;
        }
        const bool ok = a.ahead != nullptr && a.ahead_fork != nullptr && a.ahead_join != nullptr && a.lazy == nullptr &&
                        a.lazy_fork == nullptr && a.lazy_join == nullptr;
        release(a);
        if (!ok) {
            std::printf("FAIL create(ahead): expected the L2 read-ahead pair only\n");
            return false;
        }
    }
    return true;
}

__global__ void read_policy_kernel(uint64_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = basalt::kernels::ptx::evict_first_policy();
}

bool test_evict_first_policy(int major) {
    uint64_t* d_pol = nullptr;
    if (cudaMalloc(&d_pol, sizeof(uint64_t)) != cudaSuccess) {
        std::printf("FAIL policy: cudaMalloc\n");
        return false;
    }
    read_policy_kernel<<<1, 1>>>(d_pol);
    uint64_t h_pol = 0;
    const cudaError_t sync = cudaDeviceSynchronize();
    const cudaError_t copy = sync == cudaSuccess ? cudaMemcpy(&h_pol, d_pol, sizeof(uint64_t), cudaMemcpyDeviceToHost)
                                                  : sync;
    cudaFree(d_pol);
    if (sync != cudaSuccess || copy != cudaSuccess) {
        std::printf("FAIL policy: kernel %s / %s\n", cudaGetErrorString(sync), cudaGetErrorString(copy));
        return false;
    }
    if (major >= 8 && h_pol == 0ull) {
        std::printf("FAIL policy: evict_first_policy() is 0 on compute capability %d.x\n", major);
        return false;
    }
    std::printf("evict_first_policy on CC %d.x: 0x%llx\n", major, (unsigned long long) h_pol);
    return true;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) return 77;
    if (!test_stream_sets() || !test_evict_first_policy(major)) return 1;
    std::printf("verify_aux_streams_test: PASS\n");
    return 0;
}
