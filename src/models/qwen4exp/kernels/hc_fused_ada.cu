// src/models/qwen4exp/kernels/hc_fused_ada.cu - see include/basalt/models/qwen4exp/kernels/hc_fused_ada.hpp.
//
// Built WITHOUT fast math, like fused_gr.cu, so the hc arithmetic below is fused_gr.cu's expressions compiled the
// same way.  The router part reproduces kernels built WITH fast math (the MMVF GEMV and the native top-10): those
// operations are spelled out as the flush-to-zero PTX instructions that build emits.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused_ada.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::kernels {
#include "hc_fused_ada_stages.cuh"

namespace {
// ---------------------------------------------------------------- the kernel
// The read is a queue of work items in dependency order: the down items, the up slices, the router rows, the top-10.
// A CTA claims one item at a time (in claim order) and waits only on items before its own, all of them claimed by
// running CTAs, so the read finishes however few of its CTAs are resident.  The down items form R' and x of their
// half-stream themselves and wait on nothing; the up slices wait on the down items, the router rows on the up slices,
// and the top-10 item reads the tagged logits as they land.
struct Items {
    int nu, up, rt, t10, end;
    __device__ Items(int nb, int nu_, bool router) {
        nu = nu_ > 0 ? nu_ : (nb - CN_ND > CN_MIN_NU ? nb - CN_ND : CN_MIN_NU);   // CTAs claim several items when the grid is smaller
        up = CN_ND;
        rt = up + nu;
        t10 = rt + (router ? NRT : 0);
        end = t10 + (router ? 1 : 0);
    }
};

constexpr int CAND_WORDS = 2 * NE + 2 * KT;   // hc_top10's shared memory per warp

template <int T, bool DBG>
__global__ void __launch_bounds__(THREADS, 1) hc_fused_ada_kernel(const __grid_constant__ HcLaunch L) {
    extern __shared__ __align__(128) char smem[];
    __shared__ float s_ssp[MAXT * WARPS];   // the sums of squares per (token, warp)
    __shared__ int s_item;
    __shared__ unsigned s_tag;
    const HcFusedArgs& a = L.a;
    const int b = blockIdx.x, tid = threadIdx.x, nb = L.nb;
    unsigned long long* dbg = L.dbg;
    HcSync* sy = &g_hc_sync[L.slot];
    const Items it(nb, L.nu, a.w_router != nullptr);
    stamp<DBG>(dbg, b, 0, tid);
    if (tid == 0) {
        s_item = (int) atomicAdd(&sy->q.v, 1u);
        s_tag = *reinterpret_cast<const volatile unsigned*>(&sy->epoch.v) + 1u;   // the read's tag: its counter set's use count
    }
    __syncthreads();
    int item = s_item;
    const unsigned tag = s_tag;
    bool staged = false;   // the first down item's rows were requested before the wait
    unsigned qpeek = 0;    // an up item: the queue's claim count seen while it runs
    if (item < it.up) {    // the item's weights do not depend on the previous kernel
        cn_issue(a, item, tid, smem);
        staged = true;
    }
    if (L.early) pdl_launch_dependents();
    pdl_wait();
    stamp<DBG>(dbg, b, 1, tid);
    while (item < it.end) {
        if (item < it.up) {
            const int d = item;
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 1;
            if (!staged) cn_issue(a, d, tid, smem);
            const CnRows w = cn_rows(a, d);
            if (w.q != nullptr) {
                cn_x<T>(a, w.hs, tid, smem, s_ssp, L.cns, d < CN_HS);
                stamp<DBG>(dbg, b, 2, tid);
                cn_dot<T>(w, tid, smem, L.cnp);
            }
            cta_signal(&sy->down.v, tid);
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item < it.rt) {
            const UpSlice sl = up_slice(item - it.up, it.nu);
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 2;
            uint16_t* const sc8 = up_smem(smem, sl.nc, T).sc;
            hc_up_copy(a, sl, tid, smem, sc8);   // ahead of R'
            hc_up_pre<T>(a, sl, tid, smem);
            // the down items' sums, once every down item is done, in a copy after the slice's shared memory
            const int lst_off = (((up_smem_bytes<T>(sl.nc) + 15) & ~15) + 127) & ~127;
            const unsigned lst_p = (unsigned) (T * CN_HS * CN_ROWS * 4), lst_s = (unsigned) (T * CN_HS * 4);
            const bool lst = lst_off + (int) (lst_p + lst_s) <= SMEM;
            float* const lsm = reinterpret_cast<float*>(smem + lst_off);
            if (tid == 0) qpeek = *reinterpret_cast<const volatile unsigned*>(&sy->q.v);
            if (lst) {
                cta_wait(&sy->down.v, (unsigned) CN_ND, tid, false);
                const int nch = (int) ((lst_p + lst_s) / 16);
                for (int v = tid; v < nch; v += THREADS) {
                    const unsigned o = (unsigned) v * 16;
                    cp_async16(reinterpret_cast<char*>(lsm) + o,
                               o < lst_p ? reinterpret_cast<const char*>(L.cnp) + o
                                         : reinterpret_cast<const char*>(L.cns) + (o - lst_p));
                }
                cp_commit();
            } else if (tid == 0) {
                while (ld_acquire(&sy->down.v) < (unsigned) CN_ND) {}
            }
            stamp<DBG>(dbg, b, 11, 0);
            cp_wait0();
            stamp<DBG>(dbg, b, 10, tid);
            __syncthreads();
            stamp<DBG>(dbg, b, 2, tid);
            hc_up_main_mma8<T, DBG>(a, sl, tid, smem, dbg, b, lst ? lsm : L.cnp, lst ? lsm + T * CN_HS * CN_ROWS : L.cns,
                                    item == it.up, lst);
            if (a.xq != nullptr && a.w_router == nullptr && !up_q8_inline(a, sl.c0, sl.nc))
                hc_up_q8<T>(a, sl.c0, sl.nc, tid, g_hc_q8cnt[L.slot]);
            if (a.w_router != nullptr) {   // nothing waits on it without a router
                __syncthreads();
                if (tid == 0) {
                    __threadfence();
                    if (atomicAdd(&sy->up.v, 1u) == (unsigned) it.nu - 1u && a.pub_ctr != nullptr) {
                        __threadfence();   // the last slice: mixed is complete
                        atomicAdd(a.pub_ctr + 2, 1u);
                    }
                }
            }
            stamp<DBG>(dbg, b, 3, tid);
        } else if (item >= it.t10) {
            // the top-10 once every router row has stored its logits: warp k takes token k
            if constexpr (DBG) if (tid == 0) dbg[b * 16 + 15] = 3;
            {   // a down CTA may claim the item: its code once on fixed logits while the router runs
                const int warp = tid >> 5;
                if (warp >= 1 && warp <= 3)
                    hc_top10_item<DBG>(L.t10_dummy, reinterpret_cast<int32_t*>(L.t10_scratch + (size_t) b * 2 * KT),
                                       L.t10_scratch + (size_t) b * 2 * KT + KT, tid & 31,
                                       reinterpret_cast<uint32_t*>(smem) + (warp - 1) * CAND_WORDS, nullptr, b, nullptr, 0);
                __syncthreads();
            }
            stamp<DBG>(dbg, b, 8, tid);
            const int k = tid >> 5;
            uint32_t* cand = reinterpret_cast<uint32_t*>(smem) + k * CAND_WORDS;
            if (k < T)
                hc_top10_item<DBG>(a.logits + (size_t) k * NE, a.ids + (size_t) k * KT, a.weights + (size_t) k * KT, tid & 31,
                                   cand, tid < 32 ? dbg : nullptr, b, L.lg64 + (size_t) k * NE, tag);
            if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr + 1, tid);   // the ids are out
            __syncthreads();
            stamp<DBG>(dbg, b, 6, tid);
        } else {
            const int r = item - it.rt, e0 = r * NE / NRT, e1 = (r + 1) * NE / NRT;
            const bool sh = r == 0 && a.w_gate_sh != nullptr;   // item 0's spare row: the shared expert's gate input
            char* const rt_p = smem + RT_MAX_ROWS * N * 2;
            const int ne = e1 - e0;
            {   // the rows into shared memory while the up slices run
                constexpr int RQ = N * 2 / 16;   // 16-byte chunks of a row
                for (int v = tid; v < (ne + (sh ? 1 : 0)) * RQ; v += THREADS) {
                    const int rr = v / RQ, o = v - rr * RQ;
                    cp_async16(smem + (size_t) rr * (N * 2) + o * 16,
                               (rr < ne ? a.w_router + (size_t) (e0 + rr) * N : a.w_gate_sh) + o * 8);
                }
                cp_commit();
            }
            cp_wait0();
            cta_wait(&sy->up.v, (unsigned) it.nu, tid, false);
            stamp<DBG>(dbg, b, 4, tid);
            hc_router_rows<T>(a, reinterpret_cast<const uint16_t*>(smem), e0, e1, tid, reinterpret_cast<float*>(rt_p), L.lg64,
                              tag, sh);
            stamp<DBG>(dbg, b, 5, tid);
            const int nq = T * (N / 32), q0 = r * nq / NRT, q1 = (r + 1) * nq / NRT;
            if (a.xq != nullptr) {   // the item's share of mixed's q8_1 blocks, while the top-10 runs
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq), q, tid & 31);
                if (a.pub_ctr != nullptr) cta_signal(a.pub_ctr, tid);   // its share is out
            }
            if (a.xq_sh != nullptr)   // the same blocks for the shared expert, after the count
                for (int q = q0 + (tid >> 5); q < q1; q += WARPS)
                    hc_q8_1_store_native(__ldcg(a.mixed + (size_t) q * 32 + (tid & 31)), static_cast<HcQ81*>(a.xq_sh), q,
                                         tid & 31);
        }
        staged = false;
        __syncthreads();
        // every item already claimed (an up item saw as many claims as items): the next claim could only return past the end
        if (tid == 0) s_item = item >= it.up && item < it.rt && qpeek >= (unsigned) it.end ? it.end : (int) atomicAdd(&sy->q.v, 1u);
        __syncthreads();
        item = s_item;
    }

    // the next read's weights into L2, then the counters back to zero once every CTA is through
    if (tid == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (a.pf[r] == nullptr || a.pf_bytes[r] < 16) continue;
            const size_t n16 = a.pf_bytes[r] / 16, lo16 = (size_t) b * n16 / nb, hi16 = (size_t) (b + 1) * n16 / nb;
            if (hi16 > lo16) prefetch_l2((const char*) a.pf[r] + lo16 * 16, (hi16 - lo16) * 16);
        }
    }
    stamp<DBG>(dbg, b, 7, tid);
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&sy->exit.v, 1u) == (unsigned) nb - 1) {
            sy->epoch.v += 1u; sy->q.v = 0; sy->down.v = 0; sy->up.v = 0; sy->exit.v = 0;
            __threadfence();
        }
    }
}

using KernelFn = void (*)(HcLaunch);
constexpr KernelFn kKernels[2][MAXT] = {
    {hc_fused_ada_kernel<1, false>, hc_fused_ada_kernel<2, false>, hc_fused_ada_kernel<3, false>, hc_fused_ada_kernel<4, false>,
     hc_fused_ada_kernel<5, false>, hc_fused_ada_kernel<6, false>, hc_fused_ada_kernel<7, false>, hc_fused_ada_kernel<8, false>},
    {hc_fused_ada_kernel<1, true>, hc_fused_ada_kernel<2, true>, hc_fused_ada_kernel<3, true>, hc_fused_ada_kernel<4, true>,
     hc_fused_ada_kernel<5, true>, hc_fused_ada_kernel<6, true>, hc_fused_ada_kernel<7, true>, hc_fused_ada_kernel<8, true>}};

unsigned long long* g_dbg = nullptr;
int g_slot = 0;
}  // namespace

unsigned hc_fused_ada_pub_arrivals() { return NRT; }

namespace {

struct DevInfo {
    std::atomic<bool> checked{false};
    bool ok = false;
    int sms = 0;
    float* t10 = nullptr;                 // [NE] fixed logits for the top-10's dry run, then [sms][2 * KT] float scratch
    unsigned long long* lg = nullptr;     // [NSLOT][MAXT][NE] tagged router logits (zero: no tag)
    float* cn = nullptr;                  // [NSLOT][MAXT * CN_HS * CN_ROWS + MAXT * CN_HS]
};
constexpr size_t CN_SLOT = (size_t) CN_PART + CN_SSN;
DevInfo g_dev[16];
std::mutex g_dev_mu;

const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) {
        static DevInfo none;
        return none;
    }
    DevInfo& d = g_dev[dev];
    if (!d.checked.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_dev_mu);
        if (!d.checked.load(std::memory_order_relaxed)) {
            int major = 0, minor = 0, sms = 0, optin = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            d.sms = sms;
            d.ok = major == 8 && minor == 9 && optin >= SMEM + 1024 &&
                   cudaMalloc((void**) &d.t10, ((size_t) NE + (size_t) sms * 2 * KT) * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.cn, (size_t) NSLOT * CN_SLOT * 4) == cudaSuccess &&
                   cudaMalloc((void**) &d.lg, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess &&
                   cudaMemset(d.lg, 0, (size_t) NSLOT * MAXT * NE * 8) == cudaSuccess;
            if (d.ok) {   // distinct logits with a few ties, so the dry run takes the usual path
                std::vector<float> f(NE);
                for (int e = 0; e < NE; ++e) f[e] = (float) (((e * 389) % NE) / 64.0 - 4.0 + (e % 97 == 0 ? 0.0 : 0.001));
                d.ok = cudaMemcpy(d.t10, f.data(), NE * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            for (int t = 0; t < MAXT && d.ok; ++t)
                d.ok = cudaFuncSetAttribute(kKernels[0][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(kKernels[1][t], cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
            cudaGetLastError();
            d.checked.store(true, std::memory_order_release);
        }
    }
    return d;
}

}  // namespace

bool hc_fused_ada_supported() { return dev_info().ok; }
void hc_fused_ada_init() { (void) dev_info(); }

void hc_fused_ada_set_debug(unsigned long long* dbg) { g_dbg = dbg; }

void hc_fused_ada_read(const HcFusedArgs& a, void* stream) {
    const DevInfo& d = dev_info();
    if (!d.ok || a.T < 1 || a.T > MAXT || !a.R || !a.R_out || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs ||
        !a.mixed || !a.xn || (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev)) ||
        (a.w_router && (!a.logits || !a.ids || !a.weights)) || (a.apply && a.inj_prev == a.inject_out) ||
        (a.pub_ctr && (!a.w_router || !a.xq)) ||
        (a.w_gate_sh && (!a.w_router || !a.gate_sh || (reinterpret_cast<uintptr_t>(a.w_gate_sh) & 15u) != 0)) ||
        (a.xq_sh && !a.w_router)) {
        basalt::log::error("basalt", "hc_fused_ada_read: invalid arguments or unsupported device");
        std::exit(1);
    }
    HcLaunch L{};
    L.a = a;
    L.nb = d.sms;
    L.slot = g_slot;
    g_slot = (g_slot + 1) % NSLOT;
    L.dbg = g_dbg;
    L.t10_dummy = d.t10;
    L.t10_scratch = d.t10 + NE;
    L.early = a.next_early ? 1 : 0;
    // the 8-bit copies of the matrices; the prefetches then take the copies too
    {
        HcFusedArgs& h = L.a;
        bool q8 = false;
        if (h.q_down == nullptr) {
            q8 = hc8_lookup(a.w_down, &h.q_down, &h.s_down) && hc8_lookup(a.w_up, &h.q_up, &h.s_up) &&
                 (a.w_inject == nullptr || hc8_lookup(a.w_inject, &h.q_inject, &h.s_inject));
            for (int r = 0; q8 && r < 4; ++r) {
                const int8_t* q = nullptr;
                const uint16_t* sc = nullptr;
                size_t bytes = 0;
                if (h.pf[r] != nullptr && hc8_lookup(h.pf[r], &q, &sc, &bytes)) { h.pf[r] = q; h.pf_bytes[r] = bytes; }
            }
        } else {
            q8 = h.q_up != nullptr && h.s_down != nullptr && h.s_up != nullptr &&
                 (a.w_inject == nullptr || (h.q_inject != nullptr && h.s_inject != nullptr));
        }
        if (!q8) {
            basalt::log::error("basalt", "hc_fused_ada_read: the matrices need their 8-bit copies (hc8_prepare)");
            std::exit(1);
        }
        if (a.w_inject == nullptr) h.q_inject = nullptr;
    }
    L.cnp = d.cn + (size_t) L.slot * CN_SLOT;
    L.cns = L.cnp + CN_PART;
    L.lg64 = d.lg + (size_t) L.slot * MAXT * NE;
    L.nu = a.xq != nullptr && a.w_router == nullptr ? CN_MIN_NU : 0;   // whole q8_1 blocks
    launch_pdl(kKernels[g_dbg != nullptr ? 1 : 0][a.T - 1], dim3((unsigned) L.nb), dim3(THREADS), (size_t) SMEM,
               (cudaStream_t) stream, L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc_fused_ada_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
