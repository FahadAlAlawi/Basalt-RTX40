// src/models/museglimmer/kernels/stq_prompt_mxfp8.cu - Ada sm_89 fallback for the STQ prompt entry points.
// On Ada there is no block-scaled MXFP8 MMA; stq_prompt.cu's FP16/Hybrid prompt kernels are the working path.
// These symbols remain only so the shared prompt dispatch and the device-prepare hook link on every architecture.
#include "stq_prompt_internal.cuh"

#include <stdexcept>

namespace basalt::models::museglimmer::stq_detail {

namespace {
[[noreturn]] void mxfp8_unavailable(const char* what) {
    throw std::runtime_error(std::string("museglimmer ") + what + ": MXFP8 prompt kernels need sm_100+; Ada uses the FP16 prompt path");
}
}  // namespace

void stq_prompt_mxfp8_prepare_device() {}

void stq_prompt_mxfp8_gemm(const StqDenseMat&, const void*, bool, float*, int64_t, int,
                           const StqPromptScratch&, cudaStream_t) {
    mxfp8_unavailable("stq_prompt_mxfp8_gemm");
}

void stq_prompt_mxfp8_swiglu(const StqDenseMat&, const StqDenseMat&, const void*, bool, float*,
                             uint16_t*, int, const StqPromptScratch&, cudaStream_t) {
    mxfp8_unavailable("stq_prompt_mxfp8_swiglu");
}

void stq_prompt_mxfp8_mlp(const StqDenseMat&, const StqDenseMat&, const StqDenseMat&, const void*,
                          bool, const float*, float, float*, int64_t, int, const StqPromptScratch&, cudaStream_t) {
    mxfp8_unavailable("stq_prompt_mxfp8_mlp");
}

}  // namespace basalt::models::museglimmer::stq_detail
