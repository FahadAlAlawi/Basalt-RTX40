// GGUF projections and embedding for a single Muse Glimmer slot.
#include "models/museglimmer/model.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

void native_embed(const Mat& m, const int32_t* tokens, int rows, float eps, float* out, cudaStream_t st) {
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), tokens, rows, m.K, out, st);
    if (eps > 0.f) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

// The GGUF token embedding as a mapped page-locked host table: one row read per token, freeing its card slab for a
// resident layer at the 256K boundary (the native path's embedding kernel reads the mapped device pointer in place).
bool MuseGlimmerModel::mat_native_host_mapped(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                              Mat& m, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    const int type = t ? t->type : 0;
    if (!t || !bk::embed_type_supported(type) || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
        t->bytes != (uint64_t) rows * bk::iq_row_bytes(type, K)) {
        err = name + ": invalid native embedding matrix";
        return false;
    }
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, t->bytes, cudaHostAllocMapped) != cudaSuccess || !hp) {
        err = "out of pinned host memory loading " + name;
        return false;
    }
    embd_host_ = hp;
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
        err = "cannot map pinned host memory for " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.host = static_cast<uint8_t*>(hp);
    it.dev = nullptr;
    reads.add(it);
    m = {static_cast<const uint8_t*>(dp), nullptr, rows, K, type, &native_};
    host_weight_bytes_ += t->bytes;
    return true;
}

void native_product(const Mat& m, const void* bf16, float* y, int64_t ld, int rows, cudaStream_t st) {
    auto& b = *m.native;
    const int K = (int) m.K, N = (int) m.rows;
    if (rows <= 0 || rows > kRows || K > 19968 || ld < N || (N != ld && N > 19968))
        throw std::invalid_argument("museglimmer: native window exceeds scratch");
    // Sibling projections on this stream consume the same rows of Q8_1.
    if (bf16) {
        bk::to_f32(static_cast<const uint16_t*>(bf16), b.x, (int64_t) rows * K, st);
        bk::quantize_q8_1_rows(b.x, rows, K, b.q8, st);
    }
    float* dst = N == ld ? y : b.tmp;
    for (int i = 0; i < rows; i += 8) {
        const auto* q = static_cast<const uint8_t*>(b.q8) + i * (K / 32) * 36;
        const int n = std::min(rows - i, 8);
        if (bk::native_mmvq_supported(m.type)) bk::native_mmvq(m.type, m.w, q, dst + i * N, K, N, n, st);
        else bk::iq_mmvq(m.type, m.w, q, dst + i * N, K, N, n, st);
    }
    if (dst != y && cudaMemcpy2DAsync(y, ld * sizeof(float), dst, N * sizeof(float), N * sizeof(float), rows,
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        throw std::runtime_error("museglimmer: cannot assemble native projection");
}

void native_glu(const Mat& gate, const Mat& up, const void* bf16, void* act, float* h, int rows, cudaStream_t st) {
    auto& b = *gate.native;
    native_product(gate, bf16, b.gate, gate.rows, rows, st);
    native_product(up, nullptr, b.up, up.rows, rows, st);
    if (act) bk::swiglu_bf16(b.gate, b.up, act, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(b.gate, b.up, nullptr, nullptr, h, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
