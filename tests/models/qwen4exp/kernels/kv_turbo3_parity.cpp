// tests/models/qwen4exp/kernels/kv_turbo3_parity.cpp - turbo3 KV kernels against the CPU port core
// (kv_turbo.hpp). GPU, synthetic, no model.
//
//   1. step append: the kernel's blocks byte-for-byte vs tq_quantize_group<block_turbo3,3> on the same
//      128-group slices (K and V);
//   2. prompt batch append: same reference over T cells with the identity table;
//   3. gather: fp16 scratch equals the rotated dequant of the stored blocks;
//   4. rotate/unrotate rows: kv_turbo3_rotate_rows == tq_rotate per 128 group, and unrotate(rotate) == x.
// Edge cells cover zeros, a constant, subnormals, a large value and an asymmetric range.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/kv_turbo.hpp"
#include "basalt/models/qwen4exp/kernels/kv_turbo3.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
}  // namespace

int main() {
    std::printf("=== Running kv_turbo3_parity test ===\n");
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int G = D / k::TQ_GROUP;            // 2 groups per head
    const int pages = 24, cells = pages * P;  // 1536
    std::mt19937 rng(29);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 5) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "table");

    std::vector<float> K((size_t) cells * H * D), V((size_t) cells * H * D);
    for (auto& x : K) x = nd(rng) * 0.5f;
    for (auto& x : V) x = nd(rng) * 0.5f;
    for (int h = 0; h < H; ++h)
        for (int d = 0; d < D; ++d) {
            const size_t i0 = ((size_t) 0 * H + h) * D + d, i1 = ((size_t) 1 * H + h) * D + d;
            const size_t i2 = ((size_t) 2 * H + h) * D + d, i3 = ((size_t) 3 * H + h) * D + d;
            const size_t i4 = ((size_t) 4 * H + h) * D + d;
            K[i0] = 0.0f; V[i0] = 0.0f;
            K[i1] = 0.5f; V[i1] = -0.25f;
            K[i2] = (d & 1) ? 1e-8f : -1e-8f; V[i2] = (d % 3 == 0) ? 1e-8f : -2e-8f;
            K[i3] = (d & 1) ? 2e1f : -1.5e1f; V[i3] = (d % 5 == 0) ? 1.8e1f : -2e1f;
            K[i4] = (float) (d - 128) * 0.75f; V[i4] = (float) d * 2.0f - 300.0f;
        }

    // ---- host reference: the port core on the same raw groups
    std::vector<k::block_turbo3> rk((size_t) cells * H * G), rv((size_t) cells * H * G);
    for (int c = 0; c < cells; ++c)
        for (int h = 0; h < H; ++h)
            for (int g = 0; g < G; ++g) {
                k::tq_quantize_group<k::block_turbo3, 3>(&K[((size_t) c * H + h) * D + g * k::TQ_GROUP],
                                                         &rk[((size_t) c * H + h) * G + g]);
                k::tq_quantize_group<k::block_turbo3, 3>(&V[((size_t) c * H + h) * D + g * k::TQ_GROUP],
                                                         &rv[((size_t) c * H + h) * G + g]);
            }

    const int64_t side_row = (int64_t) k::kv_turbo3_side_bytes_per_head(D);   // 100 B
    uint8_t* d_k = dalloc<uint8_t>((size_t) cells * H * side_row);
    uint8_t* d_v = dalloc<uint8_t>((size_t) cells * H * side_row);
    float *d_kcur = dalloc<float>((size_t) H * D), *d_vcur = dalloc<float>((size_t) H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    auto block_eq = [](const k::block_turbo3& a, const k::block_turbo3& b) {
        return a.norm == b.norm && std::memcmp(a.qs, b.qs, sizeof a.qs) == 0 &&
               std::memcmp(a.signs, b.signs, sizeof a.signs) == 0;
    };

    int append_bad = 0, append_k_bad = 0;
    for (int c = 0; c < cells; ++c) {
        ck(cudaMemcpy(d_kcur, &K[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "kcur");
        ck(cudaMemcpy(d_vcur, &V[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "vcur");
        int32_t step[k::kStepCount];
        k::qsa_step_fill(step, c, s);
        ck(cudaMemcpy(d_step, step, sizeof step, cudaMemcpyHostToDevice), "step");
        k::kv_append_turbo3_step(d_k, d_v, d_table, d_step, d_kcur, d_vcur, s, nullptr);
    }
    ck(cudaDeviceSynchronize(), "append sync");
    std::vector<uint8_t> hk((size_t) cells * H * side_row), hv((size_t) cells * H * side_row);
    ck(cudaMemcpy(hk.data(), d_k, hk.size(), cudaMemcpyDeviceToHost), "k");
    ck(cudaMemcpy(hv.data(), d_v, hv.size(), cudaMemcpyDeviceToHost), "v");
    for (int c = 0; c < cells; ++c)
        for (int h = 0; h < H; ++h) {
            const long long row = ((long long) table[c / P] * H + h) * P + c % P;
            const auto* kb = reinterpret_cast<const k::block_turbo3*>(hk.data() + (size_t) row * side_row);
            const auto* vb = reinterpret_cast<const k::block_turbo3*>(hv.data() + (size_t) row * side_row);
            for (int g = 0; g < G; ++g) {
                const k::block_turbo3& r = rk[((size_t) c * H + h) * G + g];
                if (!block_eq(kb[g], r)) {
                    ++append_bad; ++append_k_bad;
                }
                if (!block_eq(vb[g], rv[((size_t) c * H + h) * G + g])) {
                    if (append_bad < 3) {
                        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&vb[g]);
                        const uint8_t* rb = reinterpret_cast<const uint8_t*>(&rv[((size_t) c * H + h) * G + g]);
                        std::printf("  V mismatch c=%d h=%d g=%d diff:", c, h, g);
                        for (int z = 0; z < 50; ++z) if (gb[z] != rb[z]) std::printf(" [%d]%02x/%02x", z, gb[z], rb[z]);
                        std::printf("\n");
                    }
                    ++append_bad;
                }
            }
        }
    std::printf("[1/4] step append (raw K/V -> blocks): %s (%d bad blocks, %d K bad, of %d x2)\n",
                append_bad == 0 ? "PASS" : "FAIL", append_bad, append_k_bad, cells * H * G);
    if (append_bad) g_fail = 1;

    // ---- prompt batch packer over 64 cells at pos 0 with the identity table
    const int T = 64;
    uint8_t* d_kb = dalloc<uint8_t>((size_t) cells * H * side_row);
    uint8_t* d_vb = dalloc<uint8_t>((size_t) cells * H * side_row);
    int32_t* d_ident = dalloc<int32_t>((size_t) cells / P);
    {
        std::vector<int32_t> ident((size_t) cells / P);
        for (int i = 0; i < cells / P; ++i) ident[(size_t) i] = i;
        ck(cudaMemcpy(d_ident, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    float* d_K = dalloc<float>((size_t) T * H * D);
    float* d_V = dalloc<float>((size_t) T * H * D);
    ck(cudaMemcpy(d_K, K.data(), (size_t) T * H * D * 4, cudaMemcpyHostToDevice), "K prompt");
    ck(cudaMemcpy(d_V, V.data(), (size_t) T * H * D * 4, cudaMemcpyHostToDevice), "V prompt");
    k::kv_append_turbo3(d_kb, d_vb, d_ident, 0, T, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "prompt sync");
    int prompt_bad = 0;
    {
        std::vector<uint8_t> bk(hk.size()), bv(hv.size());
        ck(cudaMemcpy(bk.data(), d_kb, bk.size(), cudaMemcpyDeviceToHost), "batch k");
        ck(cudaMemcpy(bv.data(), d_vb, bv.size(), cudaMemcpyDeviceToHost), "batch v");
        for (int c = 0; c < T; ++c)
            for (int h = 0; h < H; ++h) {
                const long long row = ((long long) (c / P) * H + h) * P + c % P;
                const auto* kb = reinterpret_cast<const k::block_turbo3*>(bk.data() + (size_t) row * side_row);
                const auto* vb = reinterpret_cast<const k::block_turbo3*>(bv.data() + (size_t) row * side_row);
                for (int g = 0; g < G; ++g) {
                    if (!block_eq(kb[g], rk[((size_t) c * H + h) * G + g])) ++prompt_bad;
                    if (!block_eq(vb[g], rv[((size_t) c * H + h) * G + g])) ++prompt_bad;
                }
            }
    }
    std::printf("[2/4] prompt batch append: %s (%d bad blocks of %d x2)\n", prompt_bad == 0 ? "PASS" : "FAIL",
                prompt_bad, T * H * G);
    if (prompt_bad) g_fail = 1;

    // ---- gather: 16 selected ids through the permuted table, compared with the rotated dequant
    {
        const int n_ids = 16;
        int32_t step[k::kStepCount] = {0, n_ids, 0, n_ids};
        ck(cudaMemcpy(d_step, step, sizeof step, cudaMemcpyHostToDevice), "gather step");
        std::vector<int32_t> ids(n_ids);
        for (int i = 0; i < n_ids; ++i) ids[(size_t) i] = (int) (rng() % cells);
        int32_t* d_ids = dalloc<int32_t>((size_t) n_ids);
        ck(cudaMemcpy(d_ids, ids.data(), n_ids * 4, cudaMemcpyHostToDevice), "ids");
        const int64_t scratch_n = (int64_t) n_ids * H * D;
        uint16_t* d_ks = dalloc<uint16_t>((size_t) scratch_n);
        uint16_t* d_vs = dalloc<uint16_t>((size_t) scratch_n);
        k::kv_gather_turbo3_step(d_k, d_v, d_table, d_ids, d_step, n_ids, s, d_ks, d_vs, nullptr);
        ck(cudaDeviceSynchronize(), "gather sync");
        std::vector<uint16_t> gk((size_t) scratch_n), gv((size_t) scratch_n);
        ck(cudaMemcpy(gk.data(), d_ks, gk.size() * 2, cudaMemcpyDeviceToHost), "gk");
        ck(cudaMemcpy(gv.data(), d_vs, gv.size() * 2, cudaMemcpyDeviceToHost), "gv");
        int gather_bad = 0;
        for (int id = 0; id < n_ids; ++id) {
            const int cell = ids[(size_t) id];
            const long long row = ((long long) table[cell / P] * H) * P + cell % P;
            for (int h = 0; h < H; ++h) {
                const auto* kb = reinterpret_cast<const k::block_turbo3*>(hk.data() + (size_t) (row + h * P) * side_row);
                const auto* vb = reinterpret_cast<const k::block_turbo3*>(hv.data() + (size_t) (row + h * P) * side_row);
                for (int g = 0; g < G; ++g) {
                    const float kn = k::tq_f16_to_f32(kb[g].norm), vn = k::tq_f16_to_f32(vb[g].norm);
                    const float* cen = k::tq_centroids_3();
                    for (int j = 0; j < k::TQ_GROUP; ++j) {
                        const int ik = ((kb[g].qs[j / 4] >> ((j % 4) * 2)) & 3) | (((kb[g].signs[j / 8] >> (j % 8)) & 1) << 2);
                        const int iv = ((vb[g].qs[j / 4] >> ((j % 4) * 2)) & 3) | (((vb[g].signs[j / 8] >> (j % 8)) & 1) << 2);
                        const size_t at = ((size_t) id * H + h) * D + g * k::TQ_GROUP + j;
                        if (gk[at] != k::f16_from_f32(cen[ik] * kn)) ++gather_bad;
                        if (gv[at] != k::f16_from_f32(cen[iv] * vn)) ++gather_bad;
                    }
                }
            }
        }
        std::printf("[3/4] gather (rotated dequant, fp16): %s (%d bad values of %zu x2)\n",
                    gather_bad == 0 ? "PASS" : "FAIL", gather_bad, (size_t) scratch_n);
        if (gather_bad) g_fail = 1;
        cudaFree(d_ids); cudaFree(d_ks); cudaFree(d_vs);
    }

    // ---- rotate / unrotate rows against the CPU core
    {
        const int R = 8;
        std::vector<float> x((size_t) R * D);
        for (auto& v : x) v = nd(rng);
        float* d_x = dalloc<float>((size_t) R * D);
        ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        k::kv_turbo3_rotate_rows(d_x, R, D, nullptr);
        ck(cudaDeviceSynchronize(), "rot sync");
        std::vector<float> got(x.size());
        ck(cudaMemcpy(got.data(), d_x, got.size() * 4, cudaMemcpyDeviceToHost), "got");
        std::vector<float> want(x);
        for (int r = 0; r < R; ++r)
            for (int g = 0; g < G; ++g) k::tq_rotate(&want[(size_t) r * D + g * k::TQ_GROUP]);
        int rot_bad = 0;
        double maxd = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double dd = std::fabs((double) got[i] - (double) want[i]);
            maxd = std::max(maxd, dd);
            if (got[i] != want[i]) ++rot_bad;
        }
        // and the inverse
        k::kv_turbo3_unrotate_rows(d_x, R, D, nullptr);
        ck(cudaDeviceSynchronize(), "unrot sync");
        ck(cudaMemcpy(got.data(), d_x, got.size() * 4, cudaMemcpyDeviceToHost), "got2");
        double round_err = 0;
        for (size_t i = 0; i < x.size(); ++i) round_err = std::max(round_err, std::fabs((double) got[i] - (double) x[i]));
        std::printf("[4/4] rotate rows vs tq_rotate: %s (%d differing bits-values, max|d| %.3g); unrotate(rotate(x)) max|d| %.3g\n",
                    rot_bad == 0 ? "PASS" : "FAIL", rot_bad, maxd, round_err);
        if (rot_bad != 0 || round_err > 1e-4) g_fail = 1;
        cudaFree(d_x);
    }

    // ---- attention over the stored turbo3 pools (mode 8): decode step, verify batch, prompt tensor cores
    if (!g_fail) {
        const int QH = (int) s.n_head, PER = QH / H;
        std::vector<float> Kdq((size_t) cells * H * D), Vdq((size_t) cells * H * D);
        const float* cen = k::tq_centroids_3();
        auto dec = [&](const k::block_turbo3& b, int j) {
            const int idx = ((b.qs[j / 4] >> ((j % 4) * 2)) & 3) | (((b.signs[j / 8] >> (j % 8)) & 1) << 2);
            return cen[idx] * k::f32_from_f16(b.norm);
        };
        for (int c = 0; c < cells; ++c)
            for (int h = 0; h < H; ++h)
                for (int g = 0; g < G; ++g)
                    for (int j = 0; j < k::TQ_GROUP; ++j) {
                        const k::block_turbo3& kb = rk[((size_t) c * H + h) * G + g];
                        Kdq[((size_t) c * H + h) * D + g * k::TQ_GROUP + j] = dec(kb, j);
                        const k::block_turbo3& vb = rv[((size_t) c * H + h) * G + g];
                        Vdq[((size_t) c * H + h) * D + g * k::TQ_GROUP + j] = dec(vb, j);
                    }
        std::vector<float> Vdq_un(Vdq);
        for (int r = 0; r < cells * H; ++r)
            for (int g = 0; g < G; ++g) k::tq_rotate_inv(Vdq_un.data() + (size_t) r * D + g * k::TQ_GROUP);
        std::vector<float> q((size_t) QH * D), qrot(q);
        for (auto& x : q) x = nd(rng);
        for (int h = 0; h < QH; ++h)
            for (int g = 0; g < G; ++g) k::tq_rotate(qrot.data() + (size_t) h * D + g * k::TQ_GROUP);
        auto host_attn = [&](const std::vector<float>& qa, const std::vector<float>& Keq,
                             const std::vector<float>& Veq, std::vector<float>& out) {
            out.assign((size_t) QH * D, 0.0f);
            for (int h = 0; h < QH; ++h) {
                const int kvh = h / PER;
                std::vector<float> sc(cells);
                float m = -1e30f;
                for (int c = 0; c < cells; ++c) {
                    float dot = 0.0f;
                    for (int t = 0; t < D; ++t) dot += qa[(size_t) h * D + t] * Keq[((size_t) c * H + kvh) * D + t];
                    sc[c] = dot / std::sqrt((float) D);
                    m = std::max(m, sc[c]);
                }
                float l = 0.0f;
                for (int c = 0; c < cells; ++c) { sc[c] = std::exp(sc[c] - m); l += sc[c]; }
                for (int c = 0; c < cells; ++c)
                    for (int t = 0; t < D; ++t)
                        out[(size_t) h * D + t] += sc[c] / l * Veq[((size_t) c * H + kvh) * D + t];
            }
        };
        std::vector<int32_t> ids(cells);
        for (int i = 0; i < cells; ++i) ids[i] = i;
        int32_t* d_ids = dalloc<int32_t>(cells);
        ck(cudaMemcpy(d_ids, ids.data(), cells * 4, cudaMemcpyHostToDevice), "att ids");
        int32_t stp[k::kStepCount];
        k::qsa_step_fill(stp, cells - 1, s);
        stp[k::kStepWidth] = cells;
        ck(cudaMemcpy(d_step, stp, sizeof stp, cudaMemcpyHostToDevice), "att step");
        k::QsaAttnPools pools;
        pools.k_tq = d_k; pools.v_tq = d_v; pools.page_table = d_table;
        float* d_q = dalloc<float>(qrot.size());
        ck(cudaMemcpy(d_q, qrot.data(), qrot.size() * 4, cudaMemcpyHostToDevice), "att q");
        float* d_scr = dalloc<float>(k::qsa_decode_attn_scratch_floats(cells, s) + 16);
        float* d_at = dalloc<float>((size_t) QH * D);
        k::qsa_decode_attn_step(d_q, pools, d_ids, d_step, cells, s, d_scr, d_at, nullptr);
        k::kv_turbo3_unrotate_rows(d_at, QH, D, nullptr);
        ck(cudaDeviceSynchronize(), "att sync");
        std::vector<float> h_at((size_t) QH * D), ref;
        ck(cudaMemcpy(h_at.data(), d_at, h_at.size() * 4, cudaMemcpyDeviceToHost), "att out");
        host_attn(qrot, Kdq, Vdq_un, ref);
        double mx = 0.0, sc0 = 1.0;
        for (size_t i = 0; i < h_at.size(); ++i) {
            mx = std::max(mx, (double) std::fabs(h_at[i] - ref[i]));
            sc0 = std::max(sc0, (double) std::fabs(ref[i]));
        }
        const bool ok_step = mx / sc0 < 5e-3;
        std::printf("[5/7] mode-8 decode attention (step): %s (max %.2e, rel %.2e)\n", ok_step ? "PASS" : "FAIL", mx, mx / sc0);
        if (!ok_step) g_fail = 1;

        // batched form with two queries
        {
            const int nq = 2;
            std::vector<float> q2((size_t) nq * QH * D);
            for (auto& x : q2) x = nd(rng);
            for (int i = 0; i < nq; ++i)
                for (int h = 0; h < QH; ++h)
                    for (int g = 0; g < G; ++g) k::tq_rotate(q2.data() + ((size_t) i * QH + h) * D + g * k::TQ_GROUP);
            float* d_q2 = dalloc<float>(q2.size());
            ck(cudaMemcpy(d_q2, q2.data(), q2.size() * 4, cudaMemcpyHostToDevice), "att q2");
            std::vector<int32_t> ids2((size_t) nq * cells);
            for (int i = 0; i < nq; ++i) for (int c = 0; c < cells; ++c) ids2[(size_t) i * cells + c] = c;
            int32_t* d_ids2 = dalloc<int32_t>((size_t) nq * cells);
            ck(cudaMemcpy(d_ids2, ids2.data(), ids2.size() * 4, cudaMemcpyHostToDevice), "att ids2");
            int32_t* d_st2 = dalloc<int32_t>(nq * k::kStepCount);
            for (int i = 0; i < nq; ++i) {
                int32_t t2[k::kStepCount];
                k::qsa_step_fill(t2, cells - 1 - i, s);
                t2[k::kStepWidth] = cells - i;
                ck(cudaMemcpy(d_st2 + i * k::kStepCount, t2, sizeof t2, cudaMemcpyHostToDevice), "att st2");
            }
            float* d_scr2 = dalloc<float>(k::qsa_decode_attn_scratch_floats(cells, s) * nq + 64);
            float* d_at2 = dalloc<float>((size_t) nq * QH * D);
            k::qsa_decode_attn_batch(d_q2, pools, d_ids2, d_st2, cells, s, d_scr2, d_at2, nq, nullptr);
            k::kv_turbo3_unrotate_rows(d_at2, (int64_t) nq * QH, D, nullptr);
            ck(cudaDeviceSynchronize(), "att2 sync");
            std::vector<float> h2((size_t) nq * QH * D);
            ck(cudaMemcpy(h2.data(), d_at2, h2.size() * 4, cudaMemcpyDeviceToHost), "att2 out");
            double mb = 0.0;
            for (int i = 0; i < nq; ++i) {
                const int w = cells - i;
                std::vector<float> sc(w);
                for (int h = 0; h < QH; ++h) {
                    float m = -1e30f;
                    for (int c = 0; c < w; ++c) {
                        float dot = 0.0f;
                        for (int t = 0; t < D; ++t)
                            dot += q2[((size_t) i * QH + h) * D + t] * Kdq[((size_t) c * H + h / PER) * D + t];
                        sc[c] = dot / std::sqrt((float) D);
                        m = std::max(m, sc[c]);
                    }
                    float l = 0.0f;
                    for (int c = 0; c < w; ++c) { sc[c] = std::exp(sc[c] - m); l += sc[c]; }
                    for (int d = 0; d < D; ++d) {
                        float acc = 0.0f;
                        for (int c = 0; c < w; ++c) acc += sc[c] / l * Vdq_un[((size_t) c * H + h / PER) * D + d];
                        mb = std::max(mb, (double) std::fabs(h2[((size_t) i * QH + h) * D + d] - acc));
                    }
                }
            }
            const bool ok_b = mb / sc0 < 5e-3;
            std::printf("[6/7] mode-8 BATCHED attention: %s (max %.2e, rel %.2e)\n", ok_b ? "PASS" : "FAIL", mb, mb / sc0);
            if (!ok_b) g_fail = 1;
        }

        // prompt tensor-core kernel (KV_MODE 8), same reference with fp16-staged V
        {
            float* d_at3 = dalloc<float>((size_t) QH * D);
            if (!k::qsa_prompt_attn_batch(d_q, pools, d_ids, d_step, cells, s, d_at3, 1, nullptr)) {
                std::printf("[7/7] prompt tensor-core attention (mode 8): FAIL (not launched)\n");
                g_fail = 1;
            } else {
                k::kv_turbo3_unrotate_rows(d_at3, QH, D, nullptr);
                ck(cudaDeviceSynchronize(), "patt sync");
                std::vector<float> h3((size_t) QH * D);
                ck(cudaMemcpy(h3.data(), d_at3, h3.size() * 4, cudaMemcpyDeviceToHost), "patt out");
                std::vector<float> V16(Vdq_un);
                for (auto& x : V16) x = k::f32_from_f16(k::f16_from_f32(x));
                std::vector<float> ref16;
                host_attn(qrot, Kdq, V16, ref16);
                double mxp = 0.0, sp = 1.0;
                for (size_t i = 0; i < h3.size(); ++i) {
                    mxp = std::max(mxp, (double) std::fabs(h3[i] - ref16[i]));
                    sp = std::max(sp, (double) std::fabs(ref16[i]));
                }
                const bool ok_p = mxp / sp < 5e-3;
                std::printf("[7/7] prompt tensor-core attention (mode 8): %s (max %.2e, rel %.2e)\n",
                            ok_p ? "PASS" : "FAIL", mxp, mxp / sp);
                if (!ok_p) g_fail = 1;
            }
        }
    }

    std::printf(g_fail ? "kv_turbo3_parity: FAIL\n" : "kv_turbo3_parity: PASS\n");
    return g_fail ? 1 : 0;
}
