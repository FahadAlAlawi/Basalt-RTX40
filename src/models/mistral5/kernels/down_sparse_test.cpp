// src/models/mistral5/kernels/down_sparse_test.cpp - the MLP output product by columns against the row-major one, and the time of both.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/down_sparse.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>
#include <vector>

namespace m5 = basalt::models::mistral5;
namespace bk = basalt::kernels;

static int run_all() {
    int n = 0, bad = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    std::mt19937 rng(3);
    for (const int K : {4096, 12288}) {
        const int R = 3072;
        std::vector<uint8_t> w((size_t) R * (K / 128) * 132);
        for (size_t i = 0; i < w.size(); ++i) w[i] = i % 132 < 4 ? (uint8_t) (110 + rng() % 8) : (uint8_t) (rng() % 2 << 7 | rng() % 127);
        uint8_t *dw, *dp;
        cudaMalloc(&dw, w.size() + 16), cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dp, m5::down_sparse_bytes(K, R));
        m5::down_sparse_pack(dw, K, R, dp, st);
        for (const double keep : {0.0, K == 4096 ? 0.42 : 0.22, 1.0})
            for (int T = 1; T <= 4; ++T) {
                std::vector<float> x((size_t) T * K);
                std::normal_distribution<float> g(0.f, 1.f);
                std::uniform_real_distribution<double> u(0.0, 1.0);
                for (float& v : x) v = u(rng) < keep ? g(rng) * g(rng) : 0.f;
                float *dx, *y0, *y1;
                void* xq;
                cudaMalloc(&dx, x.size() * 4), cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
                cudaMalloc(&xq, (size_t) T * K / 32 * 36), cudaMalloc(&y0, (size_t) T * R * 4), cudaMalloc(&y1, (size_t) T * R * 4);
                cudaDeviceSynchronize();   // (a small copy returns before it has landed)
                bk::native_quantize_q8_1(dx, xq, K, T, st);
                const auto run = [&](bool sparse) {
                    if (sparse) m5::down_sparse(dp, xq, y1, K, R, T, st);
                    else bk::native_mxfp8_mmvq(dw, xq, y0, K, R, T, st);
                };
                const auto us = [&](bool sparse) {
                    double best = 1e9;
                    for (int k = 0; k < 7; ++k) {
                        cudaDeviceSynchronize();
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < 200; ++i) run(sparse);
                        cudaDeviceSynchronize();
                        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
                    }
                    return best;
                };
                const double a = us(false), b = us(true);
                std::vector<float> h0((size_t) T * R), h1(h0.size());
                cudaMemcpy(h0.data(), y0, h0.size() * 4, cudaMemcpyDeviceToHost), cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost);
                double e = 0, s = 0;
                for (size_t i = 0; i < h0.size(); ++i) e += std::pow(h0[i] - h1[i], 2), s += std::pow(h0[i], 2);
                const double rel = s > 0 ? std::sqrt(e / s) : std::sqrt(e);
                const bool ok = rel < 1e-5 && cudaGetLastError() == cudaSuccess;
                bad += !ok;
                std::printf("%s K %5d, %.0f%% of the values, %d rows: relative difference %.1e; by rows %5.1f us, by columns %5.1f us\n", ok ? "ok  " : "FAIL", K,
                            100 * keep, T, rel, a, b);
                for (void* p : {(void*) dx, xq, (void*) y0, (void*) y1}) cudaFree(p);
            }
        cudaFree(dw), cudaFree(dp);
    }
    std::printf("%s\n", bad ? "FAILED" : "all ok");
    return bad != 0;
}

int main() {
    try {
        return run_all();
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
}
