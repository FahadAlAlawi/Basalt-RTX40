// Compute capability 8.9 test arm for mid_chain_parity (included by mid_chain_parity.cpp).
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

namespace {

// Compute capability 8.9: the mid chain's kernel there against the engine's unfused sequence it runs
// (native_quantize_q8_1, dense_tc qkv, native_mmvq z, gdn_conv_l2_multi, gdn_ab_multi, gdn_step_norm_multi,
// native_quantize_q8_1, dense_tc out), bit for bit on every output, with real geometry, random inputs, the all-Q8_0 and
// all-Q6_K triples, the device's grid and smaller ones, and its z_dense_tc form against that sequence with z on
// dense_tc; then the time per layer in a graph of 48 layers (cold: 8 distinct layers in turn; hot: one) next to the
// engine's sequence, and the pair phase next to its four kernels.
int ada_main(int iters) {
    K::mid_chain_ada_enable(true, false);
    K::mid_chain_init();
    std::mt19937 rng(23);
    auto zf = [&](size_t n) { return upload(std::vector<float>(n)); };
    float* x = upload(randn((size_t) TM * N, 1.f, rng));
    float *qkv = zf((size_t) TM * C), *z = zf((size_t) TM * ZV), *hh = zf((size_t) TM * C), *gate = zf((size_t) TM * HV),
          *beta = zf((size_t) TM * HV), *y = zf((size_t) TM * ZV), *bo = zf((size_t) TM * N);
    const size_t XQB = (size_t) TM * (N / 32) * 36, YQB = (size_t) TM * (ZV / 32) * 36;
    uint8_t* xq = upload(std::vector<uint8_t>(XQB));
    uint8_t* yq = upload(std::vector<uint8_t>(YQB));
    struct AL { uint8_t *wq, *wz, *wo; K::DecRecArgs rec; int t; };
    auto make = [&](int t) {
        AL w{};
        w.t = t;
        w.wq = upload(rand_type_host(t, (size_t) NQ * 10, rng)); w.wz = upload(rand_type_host(t, (size_t) NZ * 10, rng));
        w.wo = upload(rand_type_host(t, (size_t) 2560 * (NO_IN / 256), rng));
        K::DecRecArgs& a = w.rec;
        a.state = upload(randn((size_t) S * HV * S + (size_t) C * 3, 0.1f, rng));
        a.conv_w = upload(randn((size_t) C * 4, 0.5f, rng));
        std::vector<float> dt = randn(HV, 1.f, rng), sa(HV), gm(S);
        for (auto& v : sa) v = -std::exp(randn(1, 1.f, rng)[0]);
        for (auto& v : gm) v = 1.f + randn(1, 0.1f, rng)[0];
        a.dt = upload(dt); a.ssm_a = upload(sa); a.gamma = upload(gm);
        std::vector<uint16_t> wa((size_t) HV * N), wbt((size_t) HV * N);
        std::normal_distribution<float> nd3(0.f, 0.03f);
        for (auto& v : wa) v = bf16(nd3(rng));
        for (auto& v : wbt) v = bf16(nd3(rng));
        a.w_alpha = upload(wa); a.w_beta = upload(wbt);
        a.x = x; a.qkv = qkv; a.z = z; a.h = hh; a.gate = gate; a.beta = beta; a.y = y; a.yq = yq;
        a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
        return w;
    };
    // the unfused sequence; pair: its first four kernels; zd: z on dense_tc
    auto seq = [&](const AL& w, int T, bool pair, bool zd, cudaStream_t s) {
        const K::DecRecArgs& a = w.rec;
        K::native_quantize_q8_1(x, xq, N, T, s);
        K::dense_tc(w.t, w.wq, xq, qkv, N, C, T, s);
        if (!pair) K::gdn_conv_l2_multi(a.state + (size_t) S * HV * S, qkv, a.conv_w, hh, C, 2 * HK, a.eps, T, s, 0);
        K::gdn_ab_multi(x, a.w_alpha, a.w_beta, a.dt, a.ssm_a, gate, beta, N, HV, T, s);
        if (zd) K::dense_tc(w.t, w.wz, xq, z, N, ZV, T, s);
        else K::native_mmvq(w.t, w.wz, xq, z, N, ZV, T, s);
        if (pair) return;
        K::gdn_step_norm_multi(const_cast<float*>(a.state), hh, C, gate, beta, z, a.gamma, a.eps, y, HK, HV, T, nullptr, s, 0);
        K::native_quantize_q8_1(y, yq, ZV, T, s);
        K::dense_tc(w.t, w.wo, yq, bo, ZV, N, T, s);
    };
    int grid = 0;
    auto margs = [&](const AL& w, int T) {
        K::MidChainArgs m;
        m.T = T; m.xq = xq; m.wq = w.wq; m.wz = w.wz; m.wo = w.wo; m.type_q = m.type_z = m.type_o = w.t;
        m.rec = w.rec; m.bo = bo; m.ctas = grid;
        return m;
    };
    auto mid = [&](const AL& w, int T, bool pair_only, int ord, cudaStream_t s) {
        K::MidChainArgs m = margs(w, T);
        m.ord = ord; m.pair_only = pair_only;
        K::mid_chain(m, s);
    };
    const std::pair<void*, size_t> bufs[] = {{xq, XQB}, {qkv, (size_t) TM * C * 4}, {z, (size_t) TM * ZV * 4}, {hh, (size_t) TM * C * 4},
                                             {gate, (size_t) TM * HV * 4}, {beta, (size_t) TM * HV * 4}, {y, (size_t) TM * ZV * 4},
                                             {yq, YQB}, {bo, (size_t) TM * N * 4}};
    const char* names[] = {"xq", "qkv", "z", "h", "gate", "beta", "y", "yq", "bo"};
    // a token row's bytes of each output
    const size_t per_row[] = {(size_t) (N / 32) * 36, (size_t) C * 4, (size_t) ZV * 4, (size_t) C * 4, (size_t) HV * 4,
                              (size_t) HV * 4, (size_t) ZV * 4, (size_t) (ZV / 32) * 36, (size_t) N * 4};
    auto reset = [&] { for (const auto& [p, n] : bufs) CK(cudaMemset(p, 0x7f, n)); };
    auto snap = [&](int T) {
        std::vector<std::vector<uint8_t>> v;
        for (size_t k = 0; k < 9; ++k) {
            std::vector<uint8_t> h(per_row[k] * T);
            CK(cudaMemcpy(h.data(), bufs[k].first, h.size(), cudaMemcpyDeviceToHost));
            v.push_back(h);
        }
        return v;
    };
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    int bad = 0;
    std::vector<AL> layers = {make(8), make(14)};
    {   // the output's q8_1 rows in the read's buffer: not covered (the output projection's cached loads)
        K::MidChainArgs m = margs(layers[0], 1);
        m.rec.yq = xq;
        if (K::mid_chain_supported(m)) { std::printf("sm_89: yq in xq accepted\n"); ++bad; }
    }
    for (const bool zd : {false, true}) for (const int gr : {0, 64, 20}) for (const AL& w : layers) {
        K::mid_chain_ada_enable(true, zd);
        grid = gr;
        const bool ok_grid = K::mid_chain_supported(margs(w, 1));
        if (!ok_grid && gr != 0) continue;   // a fixed test grid can exceed this device's SM count; only grid 0 must work
        if (!ok_grid) { std::printf("sm_89 grid %d types %d: not supported\n", gr, w.t); ++bad; continue; }
        size_t tot = 0;
        std::vector<size_t> perk(9, 0);
        for (int T = 1; T <= TM; ++T) {
            reset(); seq(w, T, false, zd, s); CK(cudaStreamSynchronize(s));
            const auto ref = snap(T);
            for (int it = 0; it < iters; ++it) {
                reset(); mid(w, T, false, 0, s); CK(cudaStreamSynchronize(s));
                const auto g = snap(T);
                for (size_t k = 0; k < ref.size(); ++k)
                    for (size_t j = 0; j < ref[k].size(); ++j) { const size_t d = ref[k][j] != g[k][j]; tot += d; perk[k] += d; }
            }
        }
        std::printf("sm_89 grid %3d types %2d/%2d/%2d z on %s: T1-T%d x%d vs the unfused sequence %zu differing bytes\n", gr,
                    w.t, w.t, w.t, zd ? "dense_tc   " : "native_mmvq", TM, iters, tot);
        if (tot) { std::printf("  differing bytes by output:"); for (size_t k = 0; k < perk.size(); ++k) std::printf(" %s %zu", names[k], perk[k]); std::printf("\n"); }
        bad += (int) tot;
    }
    grid = 0;
    K::mid_chain_ada_enable(true, false);
    if (K::wait_abort_code() != 0) { std::printf("sm_89: abort word %s\n", K::wait_abort_text(K::wait_abort_code()).c_str()); ++bad; }

    // time per layer in a graph of 48 layers
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (const int tt : {8, 14}) {
        std::vector<AL> cold;
        for (int i = 0; i < 8; ++i) cold.push_back(make(tt));
        const AL& hot = tt == 8 ? layers[0] : layers[1];
        const double bytes = ((double) NQ * 10 + (double) NZ * 10 + 2560.0 * (NO_IN / 256)) * sb_bytes(tt);
        for (const int T : {1, 2, 4, 8}) for (int cold_run = 1; cold_run >= 0; --cold_run) {
            enum { kEngine, kMid, kMidZd, kSeqPair, kMidPair, kModes };
            double us[kModes] = {};
            for (int m = 0; m < kModes; ++m) {
                reset();
                K::mid_chain_ada_enable(true, m == kMidZd);
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                for (int i = 0; i < 48; ++i) {
                    const AL& w = cold_run ? cold[(size_t) i % cold.size()] : hot;
                    if (m == kEngine) seq(w, T, false, false, s);
                    else if (m == kSeqPair) seq(w, T, true, false, s);
                    else mid(w, T, m == kMidPair, i, s);
                }
                CK(cudaStreamEndCapture(s, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, s));
                CK(cudaStreamSynchronize(s));
                const int reps = 20;
                CK(cudaEventRecord(e0, s));
                for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(ge, s));
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                us[m] = 1e3 * ms / reps / 48;
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
            }
            std::printf("sm_89 %s T=%d %s (us per layer, graph of 48): engine sequence %.2f, mid_chain %.2f "
                        "(%.1f%% of the engine's, %.0f GB/s of %.1f MB), z on dense_tc %.2f (%.1f%%); pair: 4 kernels %.2f, "
                        "mid_chain %.2f (%.1f%%)\n",
                        tt == 8 ? "Q8_0" : "Q6_K", T, cold_run ? "cold" : "hot ", us[kEngine], us[kMid],
                        100.0 * us[kMid] / us[kEngine], bytes / us[kMid] / 1e3, bytes / 1e6, us[kMidZd],
                        100.0 * us[kMidZd] / us[kEngine], us[kSeqPair], us[kMidPair], 100.0 * us[kMidPair] / us[kSeqPair]);
        }
    }
    if (K::wait_abort_code() != 0) { std::printf("sm_89: abort word %s\n", K::wait_abort_text(K::wait_abort_code()).c_str()); ++bad; }
    K::mid_chain_ada_enable(true, false);
    std::printf(bad == 0 ? "mid_chain_parity (sm_89): bitwise\n" : "mid_chain_parity (sm_89): %d differing\n", bad);
    return bad != 0;
}

// Returns true on sm_89 (handling --hold and the Ada arm); false leaves the caller on the sm_90+ path.
// The a3b parity arm also needs dense_tc_pair (bulk copies, sm_90+); on sm_89 report it as skipped.
bool mid_chain_a3b_skip() {
    if (K::dense_tc_pair_supported(14, 14, 2048)) return false;
    std::printf("mid_chain_parity --a3b-parity: dense_tc_pair needs bulk copies (sm_90+)\n");
    return true;
}

bool mid_chain_ada_dispatch(int iters, int hold_ms, int& rc) {
    int dev = 0, major = 0, minor = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    if (major != 8 || minor != 9) return false;
    if (hold_ms >= 0) {
        std::printf("mid_chain_parity --hold: not on compute capability 8.9\n");
        rc = 77;
        return true;
    }
    rc = ada_main(iters);
    return true;
}
}  // namespace
