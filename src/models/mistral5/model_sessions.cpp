// src/models/mistral5/model_sessions.cpp - the Mistral 5 model's session bookkeeping (idle-KV claim and reclaim).
#include "models/mistral5/model.hpp"
#include "models/mistral5/ablate.hpp"
#include "basalt/core/conversation_store.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {

uint64_t Mistral5Model::prompt_room() const {
    if (!prompt_) return 0;   // tensor mode: the pair's prompt path keeps no reserve of its own
    const uint64_t held = prompt_->held_bytes();
    return prompt_reserve_bytes_ > held ? prompt_reserve_bytes_ - held : 0;
}

void Mistral5Model::register_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    sessions_.push_back(s);
}

void Mistral5Model::unregister_session(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    s->clear_idle_kept();
    sessions_.erase(std::remove(sessions_.begin(), sessions_.end(), s), sessions_.end());
}

bool Mistral5Model::claim_idle_kv(Session* s) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    if (!s->idle_kept()) return false;
    s->clear_idle_kept();
    return true;
}

uint64_t Mistral5Model::idle_kept_bytes(const Session* except, const Session* except2) const {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    uint64_t total = 0;
    for (const Session* s : sessions_) {
        if (s == except || s == except2) continue;
        total += s->idle_kept_pool_bytes();
    }
    return total;
}

bool Mistral5Model::reclaim_idle_kv(Session* except, uint64_t need_pool, uint64_t need_vram, uint64_t keep_free,
                                    bool count_reservoir) {
    const std::lock_guard<std::mutex> lk(sessions_mu_);
    bool freed_any = false;
    const auto satisfied = [&] {
        if (need_pool == UINT64_MAX) return false;
        if (need_pool > 0) {
            const std::lock_guard<std::mutex> plk(kv_pool_[0].mu);
            if (kv_pool_[0].pool.free() < need_pool) return false;
        }
        if (need_vram > 0 || keep_free > 0) {
            size_t free_b = 0, total_b = 0;
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (!idle_kv_vram_satisfied(need_vram, keep_free, (uint64_t) free_b, kv_pool_[0].reservoir.free_bytes(),
                                        count_reservoir))
                return false;
        }
        return true;
    };
    for (Session* s : sessions_) {
        if (s == except || !s->idle_kept()) continue;
        if (idle_kv_stop_for_reservoir_floor(count_reservoir, need_pool, need_vram, keep_free,
                                              kv_pool_[0].reservoir.active(), kv_pool_[0].reservoir.owned_pages(),
                                              kv_pool_[0].reservoir.floor_pages()))
            break;
        if (satisfied()) break;
        if (s->release_idle_kv_locked() > 0) freed_any = true;
    }
    return freed_any;
}

}  // namespace basalt::models::mistral5
