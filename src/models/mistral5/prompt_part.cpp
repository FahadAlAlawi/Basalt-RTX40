// src/models/mistral5/prompt_part.cpp - the prompt path's products: MXFP8 dense and MLP on the FP8 tensor cores, BF16
// on cuBLAS, the router's split products and the latent projection.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <map>


#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

// Four up/down pairs per dequant launch, plus one tile of half inputs and FP32 products.
constexpr int kDq = 4, kTile = 256;

}  // namespace

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8_exl3_buf(const Mx8& m, const uint16_t* x16, int rows, float* y, int64_t ld_y,
                              uint16_t* dq_buf, size_t dq_bytes, cudaStream_t st) {
    int64_t col_off = 0;
    const int64_t chunk_out = std::max<int64_t>(
        128, ((int64_t) (dq_bytes / ((size_t) m.K * sizeof(uint16_t))) / 128) * 128);
    for (int si = 0; si < m.exl3_n; ++si) {
        const auto& sl = m.exl3[si];
        const int k2 = cpu::exl3_k2(sl.type);
        for (int64_t r0 = 0; r0 < sl.n_out; r0 += chunk_out) {
            const int64_t sub = std::min<int64_t>(chunk_out, sl.n_out - r0);
            const auto* tr = static_cast<const uint8_t*>(sl.trellis) + (size_t) r0 * (size_t) m.K * (size_t) k2 / 16;
            const auto* svh = static_cast<const uint16_t*>(sl.svh) + r0;
            bk::exl3_dequant_slice_f16(sl.type, m.K, sub, tr, sl.suh, svh, dq_buf, st);
            gemm_xf16(dq_buf, sub, m.K, x16, rows, y + col_off + r0, ld_y, false, st);
        }
        col_off += sl.n_out;
    }
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (m.is_exl3()) {
        if (!x) throw std::runtime_error("mistral5 prompt exl3_dense: null activation");
        const int strip = std::max(1, (int) (exl3_act_u16_ / (size_t) m.K));
        for (int r0 = 0; r0 < rows; r0 += strip) {
            const int sr = std::min(strip, rows - r0);
            bk::exl3_f32_to_f16(x + (size_t) r0 * m.K, exl3_act_, (int64_t) sr * m.K, st);
            mx8_exl3_buf(m, exl3_act_, sr, y + (size_t) r0 * m.rows, m.rows, dq_, dq_bytes_, st);
        }
        return;
    }
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    if (g.in.is_exl3()) {
        const float* xf = reinterpret_cast<const float*>(xa);
        mx8(g.in, xf, rows, proj, st);
        bk::f32_to_bf16_bulk(xf, exl3_act_, (int64_t) rows * g.ab.K, st);
        gemm_xb(g.ab.w, g.ab.rows, g.ab.K, exl3_act_, rows, ab, ld, false, st);
        return;
    }
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (up.is_exl3() || down.is_exl3()) {
        const size_t half_bytes = dq_bytes_ / 2;
        const int strip = std::max(1, (int) (half_bytes / ((size_t) up.rows * sizeof(float))));
        float* h_f32 = reinterpret_cast<float*>(dq_) + (half_bytes / sizeof(float));
        for (int r0 = 0; r0 < rows; r0 += strip) {
            const int sr = std::min(strip, rows - r0);
            if (up.is_exl3()) {
                bk::exl3_f32_to_f16(w_->xf + (size_t) r0 * up.K, exl3_act_, (int64_t) sr * up.K, st);
                mx8_exl3_buf(up, exl3_act_, sr, h_f32, up.rows, dq_, half_bytes, st);
            } else {
                plan_rows(sr, st);
                mx::quantize_tokens(w_->xf + (size_t) r0 * up.K, sr, up.K, up.K, eb_.xq_h, st);
                mx::Product u = one(up, eb_.xq_h, sr);
                u.dst = h_f32;
                u.ld_dst = up.rows;
                mx::run(u, st);
            }
            relu2(h_f32, h_f32, (int64_t) sr * up.rows, m_.geo().clamp, st);
            float* y_dst = y + (size_t) r0 * down.rows;
            if (down.is_exl3()) {
                bk::exl3_f32_to_f16(h_f32, dq_, (int64_t) sr * down.K, st);
                const size_t h16_u16 = ((size_t) sr * (size_t) down.K + 127) & ~size_t(127);
                mx8_exl3_buf(down, dq_, sr, y_dst, down.rows, dq_ + h16_u16, dq_bytes_ - h16_u16 * 2, st);
            } else {
                plan_rows(sr, st);
                mx::quantize_tokens(h_f32, sr, down.K, down.K, eb_.xq_h, st);
                mx::Product d = one(down, eb_.xq_h, sr);
                d.dst = y_dst;
                d.ld_dst = down.rows;
                mx::run(d, st);
            }
        }
        return;
    }
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::gemm_xf16(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                          bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16F, (int) K,
                                          x, CUDA_R_16F, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt exl3: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    // The routed output is an unused FP32 row per token until the experts
    // have been combined. Both BF16 terms fit there in either work layout.
    auto* hi = reinterpret_cast<uint16_t*>(w_->routed);
    bf16_split(x, hi, n, st);
    gemm_xb(lat_down, g.n_latent, E, hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, hi + n, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

}  // namespace basalt::models::mistral5
