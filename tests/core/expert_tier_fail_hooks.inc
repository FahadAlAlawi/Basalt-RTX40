#if defined(BASALT_TEST_BULK_SYNC_FAILURE)
// Report a failed completion after the real sync drains the work, without poisoning the CUDA context for the retry.
static std::atomic_bool fail_bulk_sync = false;
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t stream);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const cudaError_t result = __real_cudaStreamSynchronize(stream);
    if (result == cudaSuccess && fail_bulk_sync.exchange(false)) return cudaErrorUnknown;
    return result;
}
static std::atomic_int fail_event_sync = 0;   // the nth wait from now reports a failure
extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t event);
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event) {
    const cudaError_t result = __real_cudaEventSynchronize(event);
    if (result == cudaSuccess && fail_event_sync > 0 && --fail_event_sync == 0) return cudaErrorUnknown;
    return result;
}
static std::atomic_int fail_h2d = 0;   // the nth host-to-device copy from now is refused at submission
extern "C" cudaError_t __real_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t st);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
    if (kind == cudaMemcpyHostToDevice && fail_h2d > 0 && --fail_h2d == 0) return cudaErrorInvalidValue;
    return __real_cudaMemcpyAsync(dst, src, n, kind, st);
}
#endif
