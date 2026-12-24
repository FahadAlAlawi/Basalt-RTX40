// src/models/mistral5/kernels/gdp_scan_prompt.cuh - the GDP prompt scan kernels of ops.cu: mbarrier/bulk-copy
// helpers and the ring and plain prompt scan kernels (included inside ops.cu's anonymous namespace).
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
#if BASALT_CUDA_CC >= 90
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)), "l"(src),
                 "r"(bytes), "r"(su32(b))
                 : "memory");
}
#else
__device__ __forceinline__ void copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
#endif

template <int N, int kScanBlkWarps_>
__global__ void __launch_bounds__((kScanBlkWarps_ + kScanFeedWarps) * 32)
gdp_scan_prompt_kernel(const float* __restrict__ conv, int64_t ld, const float* __restrict__ ab, int64_t ld_ab,
                       const float* state, float* state_out, int rows, int heads, float* __restrict__ out) {
    constexpr int kScanBlkRows_ = kScanBlkWarps_ * kScanRowsWarp;
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows_;   // a staged row's floats
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows_), v0 = blockIdx.x % (kGdpV / kScanBlkRows_) * kScanBlkRows_;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#if BASALT_CUDA_CC >= 90
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    if (threadIdx.x == 0) {
        // Each producer announces its own copy. Every consumer lane releases the slot after its last read.
        for (int i = 0; i < kScanStages; ++i) {
            mbar_init(full + i, N + 3);
            mbar_init(empty + i, kScanBlkWarps_ * 32);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (wl == kScanBlkWarps_) {
        if (lane >= N + 3) return;
        const float* src;
        int to, n;
        if (lane == 0) {
            src = conv + h * kGdpK, to = 0, n = kGdpK;
        } else if (lane == 1) {
            src = conv + qc + h * N * kGdpK, to = kGdpK, n = N * kGdpK;
        } else if (lane == 2) {
            src = ab + heads * (1 + N) + h * kScanRec, to = REC, n = kScanRec;
        } else {
            const int j = lane - 3;
            src = conv + qc + kc + (h * N + j) * kGdpV + v0, to = VOFF + j * kScanBlkRows_, n = kScanBlkRows_;
        }
        const int64_t stride = lane == 2 ? ld_ab : ld;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            mbar_expect(full + sl, n * 4);
            bulk_copy(stage + (size_t) sl * RS + to, src + (size_t) r * stride, n * 4, full + sl);
        }
        return;
    }
#else
    constexpr int kPieces = RS / 4, kThreads = kScanBlkWarps_ * 32;
    static_assert(kPieces <= 2 * kThreads);
    const float* src[2];   // this thread's pieces of row 0, and the floats from a row to the next
    int64_t step[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int f = 4 * (threadIdx.x + i * kThreads);   // the piece's first float in the staged row
        step[i] = f >= REC && f < VOFF ? ld_ab : ld;
        src[i] = f < kGdpK ? conv + (size_t) h * kGdpK + f
                 : f < REC ? conv + qc + (size_t) h * N * kGdpK + (f - kGdpK)
                 : f < VOFF ? ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec + (f - REC)
                            : conv + qc + kc + ((size_t) h * N + (f - VOFF) / kScanBlkRows_) * kGdpV + v0 + (f - VOFF) % kScanBlkRows_;
    }
    const auto feed = [&](int r) {
        if (r < rows) {
            float* dst = stage + (size_t) (r % kScanStages) * RS + 4 * threadIdx.x;
            if (kPieces >= kThreads || threadIdx.x < kPieces) copy16(dst, src[0] + (size_t) r * step[0]);
            if (threadIdx.x + kThreads < kPieces) copy16(dst + 4 * kThreads, src[1] + (size_t) r * step[1]);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    for (int r = 0; r < kScanStages - 1; ++r) feed(r);
#endif
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
#if BASALT_CUDA_CC >= 90
        mbar_wait(full + sl, (r / kScanStages) & 1);
#else
        asm volatile("cp.async.wait_group %0;" ::"n"(kScanStages - 2) : "memory");
        __syncthreads();
        feed(r + kScanStages - 1);
#endif
        const float* row = stage + (size_t) sl * RS;
        // Read the coefficients with the keys so their latency overlaps the state dots.
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        float values[N];
#pragma unroll
        for (int j = 0; j < N; ++j) values[j] = row[VOFF + j * kScanBlkRows_ + vl];
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (values[j] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
#if BASALT_CUDA_CC >= 90
        // Order every consumer's shared reads before the producer refills this slot.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(empty + sl);
#endif
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// The direct (no shared-memory ring) scan, kept for layouts off the 16-byte staging grid.
template <int N>
__global__ void __launch_bounds__(kScanBlkWarps * 32) gdp_scan_prompt_plain(const float* __restrict__ conv, int64_t ld,
                                                                               const float* __restrict__ ab,
                                                                               int64_t ld_ab, const float* state,
                                                                               float* state_out, int rows, int heads,
                                                                               float* __restrict__ out) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const float* cr = conv + (size_t) r * ld;
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            const float* kp = cr + (j == N ? (size_t) h * kGdpK : qc + ((size_t) h * N + j) * kGdpK);
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(kp + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        float sc[kScanRec];
        const float* abr = ab + (size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec;
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(abr + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            const float vj = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
            d[j] = sc[1 + j] * (vj - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(cr + qc + ((size_t) h * N + j) * kGdpK + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

