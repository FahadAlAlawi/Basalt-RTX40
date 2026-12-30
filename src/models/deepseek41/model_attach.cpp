// Attach GPU storage and the optional verification head after loading the weights.
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/session.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "models/deepseek41/tp_pair.hpp"
#include "models/deepseek41/tp_heads.hpp"
#include "models/deepseek41/tp_routes.hpp"
#include "models/deepseek41/vhead_policy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::deepseek41 {

model::Result DsModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (tp_ && !tp_->attach(err)) return {model::Status::Error, err};
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        core::OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, err};
    }
    if (routes_) {
        if (shared_tier_.empty() || !shared_tier_[0].tier)
            return {model::Status::Error,"deepseek41 TP routes: RAM tier missing"};
        // All prompt and decode products use TpRoutes or the CPU. Its pinned
        // sources stay owned by the tier, including through live reserve changes.
        const char* retire=std::getenv("BASALT_DS41_TP_RETIRE");
        if (retire && std::strcmp(retire,"1")==0) {
            core::OnDevice here(card_device(0));
            auto& tier=*shared_tier_[0].tier;
            const auto old=tier.slots();
            if (!tier.retire_frozen_copies())
                return {model::Status::Error,"deepseek41 TP routes: cannot release frozen copies"};
            basalt::log::info("basalt deepseek41","TP retired %lld duplicate slots",(long long)old);
        }
        if (!routes_->attach(*shared_tier_[0].tier,prompt_dims(),err)) return {model::Status::Error,err};
    } else if (cards() == 1 && !shared_tier_.empty() && shared_tier_[0].tier)
        warm_cpu_prefill_rates(*this, *shared_tier_[0].tier, card_device(0), tier_lo(0), tier_layers(0));
    // Allocate and pack the optional 2-bit Q6_K verify-head proxy strictly after expert-tier attachment so zero
    // expert slots are ever displaced and tight or partially GPU-resident cards pay 0 bytes.
    const DevTensor* head = tensor("output.weight");
    const bool q6k_head = head && head->ptr && head->type == 14 &&
                          kernels::q6k_vhead_supported((int) pack_.geo.n_embd, pack_.geo.n_vocab, 1);
    const size_t pb = q6k_head ? kernels::q6k_vproxy_bytes((int) pack_.geo.n_embd, pack_.geo.n_vocab) : 0;
    const size_t wsb = q6k_head ? kernels::q6k_vhead_scratch_bytes() : 0;
    const bool explicit_cap = tiers_.expert_cache > 0 || diag_tier_vram_ >= 0;
    const auto can_fit_vhead = [&](int card, uint64_t need_bytes) -> bool {
        if (!q6k_head || card < 0 || card >= cards()) return false;
        core::OnDevice here(card_device(card));
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) return false;
        const core::ExpertTier* t = shared_tier_[(size_t) card].tier.get();
        const int64_t total_exp = (int64_t) tier_n_[(size_t) card] * (int64_t) pack_.geo.n_expert;
        const core::ExpertTier::Reserve tr = tier_reserve(card);
        const core::SharedKvPool& kvp = kv_pool_[(size_t) card];
        const uint64_t kv_credit = core::policy::kv_floor_credit(
            kvp.reservoir.floor_bytes(), kvp.floor_one_conv, tr.caches, tr.copies, tr.modules);
        VheadProxyBudget b;
        b.has_q6k_head = true;
        b.explicit_tier_cap = explicit_cap;
        b.all_experts_on_gpu = (t == nullptr) || (t->gpu_slots() >= total_exp);
        b.free_bytes = free_b;
        b.free_floor = t ? t->free_floor() : ((uint64_t) tiers_.vram_reserve_mib << 20);
        // Preserve remaining KV growth room and kernel-module room beside free_floor.
        b.headroom_bytes = tr.copies > kv_credit ? tr.copies - kv_credit : 0;
        b.proxy_bytes = need_bytes;
        return vhead_proxy_fits(b);
    };
    if (q6k_head) {
        const size_t q8b = session_vhead_bytes((int) pack_.geo.n_embd);
        const uint64_t need = (uint64_t) pb + (uint64_t) wsb + (uint64_t) sessions.size() * (uint64_t) q8b;
        if (can_fit_vhead(head_card(), need)) {
            core::OnDevice here(head->device);
            if (cudaMalloc(&vhead_proxy_, pb) == cudaSuccess && cudaMalloc(&vhead_ws_, wsb) == cudaSuccess &&
                cudaMemset(vhead_ws_, 0, wsb) == cudaSuccess) {
                kernels::q6k_vproxy_pack(head->ptr, (int) pack_.geo.n_embd, pack_.geo.n_vocab, vhead_proxy_, nullptr);
                if (cudaDeviceSynchronize() == cudaSuccess) {
                    basalt::log::info("basalt deepseek41", "q6k_vhead proxy: %.0f MiB on GPU %d",
                                      (double) pb / (1024.0 * 1024.0), head->device);
                    for (auto& s : sessions)
                        if (s) attach_session_vhead(*s);
                } else {
                    cudaFree(vhead_ws_);
                    cudaFree(vhead_proxy_);
                    vhead_ws_ = nullptr;
                    vhead_proxy_ = nullptr;
                    cudaGetLastError();
                }
            } else {
                if (vhead_ws_) {
                    cudaFree(vhead_ws_);
                    vhead_ws_ = nullptr;
                }
                if (vhead_proxy_) {
                    cudaFree(vhead_proxy_);
                    vhead_proxy_ = nullptr;
                }
                cudaGetLastError();
            }
        }
    }
    if (std::shared_ptr<DsparkDrafter> d = shared_drafter_.lock()) {
        const bool allow_owned = drafter_card_ != head_card() && can_fit_vhead(drafter_card_, (uint64_t) pb + (uint64_t) wsb);
        d->attach_vhead_proxy(allow_owned);
    }
    return {};
}

}  // namespace basalt::models::deepseek41
