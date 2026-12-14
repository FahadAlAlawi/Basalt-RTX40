// tests/kernels/kv_turbo_parity.cpp - error study: TurboQuant KV formats vs Basalt's existing tiers,
// on Qwen4exp geometry (head_dim 256 = two 128 groups, n_head_kv 2). No CUDA needed.
//
// Distributions: (A) isotropic gaussian [sanity], (B) realistic KV keys: per-channel lognormal
// variance spread + heavy-tailed coordinates - the outlier structure WHT rotation exists to fix.
// Claims about REAL keys rest on this synthetic surrogate; the on-PC phase repeats it on captured
// K rows from a real artifact (gate in the design note).
//
// Formats under test (bits/value include per-block scale/norm overhead):
//   int8@64      Basalt --kv int8: per-64 absmax fp16 scale, symmetric int8          (8.03 b/v)
//   fwht+q4_0    Basalt --kv q4_0: 256-point Hadamard, ggml q4_0 per-32              (4.50 b/v)
//   fwht+q8_0    Basalt --kv k8v5 K side (8.50 b/v, reference upper bound)
//   fwht+uni3    ablation: same rotation, UNIFORM 3-bit per-128 absmax               (3.125 b/v)
//   codebook-nr  ablation: turbo3 pipeline WITHOUT the rotation                      (3.125 b/v)
//   turbo2/3/4   the port (kv_turbo.hpp): rotation + Lloyd-Max + corrected norm      (2.125/3.125/4.125)
#include "basalt/kernels/kv_turbo.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

static const int HEAD = 256, NG = HEAD / TQ_GROUP;

// ---- Basalt-format emulations (f32 arithmetic, ggml-consistent block rules) ----

static void q_int8_64(const float * x, float * r) {   // absmax per 64, fp16 scale, int8 codes
    for (int b = 0; b < HEAD / 64; b++) {
        float amax = 0.f;
        for (int j = 0; j < 64; j++) amax = std::fabs(x[b*64+j]) > amax ? std::fabs(x[b*64+j]) : amax;
        float d = tq_f16_to_f32(tq_f32_to_f16(amax / 127.f));
        for (int j = 0; j < 64; j++) {
            float q = std::roundf(x[b*64+j] / d);
            q = q > 127 ? 127 : q < -127 ? -127 : q;
            r[b*64+j] = q * d;
        }
    }
}

static void fwht256(float * x) {                      // Basalt's kv_q4 fwht256: orthonormal, self-inverse
    for (int h = 1; h < HEAD; h *= 2)
        for (int i = 0; i < HEAD; i += h * 2)
            for (int j = i; j < i + h; j++) {
                float a = x[j], b = x[j + h];
                x[j] = a + b; x[j + h] = a - b;
            }
    for (int i = 0; i < HEAD; i++) x[i] *= (1.f / 16.f);
}

static void q_fwht_q4_0(const float * x, float * r) { // rotate the head, q4_0 per 32 (d=absmax/8, codes -8..7)
    float buf[HEAD];
    std::memcpy(buf, x, sizeof buf);
    fwht256(buf);
    for (int b = 0; b < HEAD / 32; b++) {
        float amax = 0.f;
        for (int j = 0; j < 32; j++) amax = std::fabs(buf[b*32+j]) > amax ? std::fabs(buf[b*32+j]) : amax;
        float d = tq_f16_to_f32(tq_f32_to_f16(amax / 8.f));
        for (int j = 0; j < 32; j++) {
            float q = std::roundf(buf[b*32+j] / d);
            q = q > 7 ? 7 : q < -8 ? -8 : q;
            buf[b*32+j] = q * d;
        }
    }
    fwht256(buf);                                     // rotate back (self-inverse)
    std::memcpy(r, buf, sizeof(float) * HEAD);
}

static void q_fwht_q8_0(const float * x, float * r) { // k8v5's K side
    float buf[HEAD];
    std::memcpy(buf, x, sizeof buf);
    fwht256(buf);
    for (int b = 0; b < HEAD / 32; b++) {
        float amax = 0.f;
        for (int j = 0; j < 32; j++) amax = std::fabs(buf[b*32+j]) > amax ? std::fabs(buf[b*32+j]) : amax;
        float d = tq_f16_to_f32(tq_f32_to_f16(amax / 127.f));
        for (int j = 0; j < 32; j++) buf[b*32+j] = std::roundf(buf[b*32+j] / d) * d;
    }
    fwht256(buf);
    std::memcpy(r, buf, sizeof(float) * HEAD);
}

static void q_fwht_uni3(const float * x, float * r) { // ablation: uniform 3-bit per-128, d=absmax/4 (levels -4..3)
    float buf[HEAD];
    std::memcpy(buf, x, sizeof buf);
    fwht256(buf);
    for (int b = 0; b < NG; b++) {
        float amax = 0.f;
        for (int j = 0; j < TQ_GROUP; j++) amax = std::fabs(buf[b*TQ_GROUP+j]) > amax ? std::fabs(buf[b*TQ_GROUP+j]) : amax;
        float d = tq_f16_to_f32(tq_f32_to_f16(amax / 4.f));
        for (int j = 0; j < TQ_GROUP; j++) {
            float q = std::roundf(buf[b*TQ_GROUP+j] / d);
            q = q > 3 ? 3 : q < -4 ? -4 : q;
            buf[b*TQ_GROUP+j] = q * d;
        }
    }
    fwht256(buf);
    std::memcpy(r, buf, sizeof(float) * HEAD);
}

static void q_codebook_norot(const float * x, float * r) {  // ablation: turbo3 minus the rotation
    for (int g = 0; g < NG; g++) {
        const float * src = x + g * TQ_GROUP;
        float * dst = r + g * TQ_GROUP;
        float nsq = 0.f;
        for (int j = 0; j < TQ_GROUP; j++) nsq += src[j] * src[j];
        float gn = std::sqrt(nsq), inv = gn > 1e-10f ? 1.f / gn : 0.f;
        const float * cen = tq_centroids_3(), * mids = tq_mids_3();
        float rsq = 0.f;
        for (int j = 0; j < TQ_GROUP; j++) {
            int idx = tq_nearest(mids, 7, src[j] * inv);
            dst[j] = cen[idx];
            rsq += cen[idx] * cen[idx];
        }
        float rn = std::sqrt(rsq), corr = rn > 1e-10f ? tq_f16_to_f32(tq_f32_to_f16(gn / rn)) : gn;
        for (int j = 0; j < TQ_GROUP; j++) dst[j] *= corr;
    }
}

template <int BITS>
static void q_turbo(const float * x, float * r) {     // the port, per group
    for (int g = 0; g < NG; g++) {
        float rot[TQ_GROUP];
        if constexpr (BITS == 2) {
            block_turbo2 blk;
            tq_quantize_group<block_turbo2, 2>(x + g * TQ_GROUP, &blk);
            tq_dequant_group<block_turbo2, 2>(&blk, rot);
        } else if constexpr (BITS == 3) {
            block_turbo3 blk;
            tq_quantize_group<block_turbo3, 3>(x + g * TQ_GROUP, &blk);
            tq_dequant_group<block_turbo3, 3>(&blk, rot);
        } else {
            block_turbo4 blk;
            tq_quantize_group<block_turbo4, 4>(x + g * TQ_GROUP, &blk);
            tq_dequant_group<block_turbo4, 4>(&blk, rot);
        }
        std::memcpy(r + g * TQ_GROUP, rot, sizeof rot);
    }
}

// ---- the study ----

struct Acc { double mse, cos_sum, logit_mse, dot_var; float cos_min; int n; };

int main() {
    std::mt19937_64 rng(20261214);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto student_t4 = [&]() {                          // heavy tail: normal / sqrt(chi2_4/4)
        double z = n01(rng), c = 0;
        for (int i = 0; i < 4; i++) { double g = n01(rng); c += g * g; }
        return z / std::sqrt(c / 4.0);
    };

    const int N = 8192;
    const double chan_sig[] = { 0.0, 0.45, 1.1 };      // A isotropic, B mild, C strong channel spread
    const char * dist_name[] = { "A gaussian", "B lognormal 0.45", "C lognormal 1.1" };

    printf("rows: %d keys of head_dim %d (two %d-dim groups); bits/value incl. scale/norm\n", N, HEAD, TQ_GROUP);
    printf("format          b/v   cos(mean/min)     relMSE     logit RMSE/sd\n");

    for (int di = 0; di < 3; di++) {
        const double cs = chan_sig[di];
        // fixed channel scales for this distribution
        std::vector<double> chan(HEAD);
        for (int c = 0; c < HEAD; c++) chan[c] = cs > 0 ? std::exp(cs * n01(rng)) : 1.0;

        struct Res { double mse = 0, cs_sum = 0, l2 = 0, v2 = 0; float cmin = 2.f; };
        Res res[8];
        std::vector<float> x(HEAD), q(HEAD), r(HEAD);

        auto one = [&](int fi, const char * nm, double bv) {};  // names filled below
        const char * fn[8] = { "int8@64", "fwht+q4_0", "fwht+q8_0", "fwht+uni3", "codebook-norot", "turbo2", "turbo3", "turbo4" };
        const double fb[8] = { 8.03, 4.50, 8.50, 3.125, 3.125, 2.125, 3.125, 4.125 };

        std::mt19937_64 qrng(777);                     // queries: independent stream
        std::normal_distribution<double> qn(0.0, 1.0);

        for (int i = 0; i < N; i++) {
            double pw = 0;
            for (int c = 0; c < HEAD; c++) {
                x[c] = (float)(chan[c] * (di == 0 ? n01(rng) : student_t4()));
                pw += (double)x[c] * x[c];
            }
            for (int c = 0; c < HEAD; c++) q[c] = (float)(qn(qrng) / std::sqrt((double)HEAD));

            double dq = 0, dv = 0;
            for (int c = 0; c < HEAD; c++) dq += q[c] * x[c];

            for (int fi = 0; fi < 8; fi++) {
                switch (fi) {
                    case 0: q_int8_64(x.data(), r.data()); break;
                    case 1: q_fwht_q4_0(x.data(), r.data()); break;
                    case 2: q_fwht_q8_0(x.data(), r.data()); break;
                    case 3: q_fwht_uni3(x.data(), r.data()); break;
                    case 4: q_codebook_norot(x.data(), r.data()); break;
                    case 5: q_turbo<2>(x.data(), r.data()); break;
                    case 6: q_turbo<3>(x.data(), r.data()); break;
                    case 7: q_turbo<4>(x.data(), r.data()); break;
                }
                double err = 0, ip = 0, nr = 0;
                for (int c = 0; c < HEAD; c++) { double e = r[c] - x[c]; err += e * e; ip += (double)r[c] * q[c]; nr += (double)r[c] * r[c]; }
                res[fi].mse += err / pw;
                double le = ip - dq;
                res[fi].l2 += le * le; res[fi].v2 += dq * dq;
                double dotc = 0, a2 = 0, b2 = 0;
                for (int c = 0; c < HEAD; c++) { dotc += (double)r[c] * x[c]; a2 += (double)r[c] * r[c]; b2 += (double)x[c] * x[c]; }
                double cv = dotc / (std::sqrt(a2) * std::sqrt(b2) + 1e-30);
                res[fi].cs_sum += cv;
                if (cv < res[fi].cmin) res[fi].cmin = (float)cv;
            }
        }
        printf("--- distribution %s ---\n", dist_name[di]);
        for (int fi = 0; fi < 8; fi++) {
            double rmse_sd = std::sqrt(res[fi].l2 / N) / std::sqrt(res[fi].v2 / N);
            printf("%-14s %5.3f   %.5f / %.4f   %8.2e   %.4f\n", fn[fi], fb[fi],
                   res[fi].cs_sum / N, res[fi].cmin, res[fi].mse / N, rmse_sd);
        }
    }
    return 0;
}
