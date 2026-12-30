// src/models/mistral5/model_buffers.cpp - Mistral5 draft/buffer helpers and session bookkeeping.
#include "models/mistral5/model.hpp"
#include "models/mistral5/ablate.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/mistral5/down_sparse.hpp"
#include "models/mistral5/residency.hpp"

#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/pass_plan.hpp"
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
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/context_room.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {

void Mistral5Model::draft_ctx(const int32_t* prompt, int64_t n, int32_t pick, void* stream) {
    if (tp2_) {
        draft_ctx_tp2(prompt, n, pick);
        return;
    }
    if (!dctx_.on() || !head_screen_[0]) return;
    const std::lock_guard<std::mutex> lock(dctx_mu_);
    if (prompt) dctx_.prompt(prompt, n);
    if (pick >= 0) dctx_.note(pick);
    const int64_t at = dbase_ + dctx_.rows();
    const std::vector<int32_t> ids = dctx_.take(prompt ? 1 : kDraftCtxMin, 1);
    if (ids.empty()) return;
    const int64_t k = (int64_t) ids.size(), rb = (int64_t) mx8_bytes(1, head_[0].K);
    const cudaStream_t s = (cudaStream_t) stream;
    // the rows first, then the map: a draft read in between scores a token's row as its old token, some token's own row
    // staged in page-locked memory at the rows' own offset, so the copy never holds the host back
    std::copy(ids.begin(), ids.end(), dctx_host_ + (at - dbase_));
    cudaMemcpyAsync(dctx_ids_[0] + (at - dbase_), dctx_host_ + (at - dbase_), (size_t) k * 4, cudaMemcpyHostToDevice, s);
    if (head_[0].is_exl3()) {
        const auto& sl = head_[0].exl3[0];
        kernels::exl3_dequant_rows_to_mx8(sl.type, sl.trellis, sl.suh, sl.svh, head_[0].K, head_[0].rows,
                                           dctx_ids_[0] + (at - dbase_), k, const_cast<uint8_t*>(dhead_[0].w) + at * rb,
                                           nullptr, 0, s);
    } else {
        kernels::gather_rows(head_[0].w, rb, dctx_ids_[0] + (at - dbase_), k, const_cast<uint8_t*>(dhead_[0].w) + at * rb, s);
    }
    basalt::kernels::mx_screen_pack_rows(dhead_[0].w, (int) head_[0].K, dhead_[0].rows, at, k, head_screen_[0], s);
    cudaMemcpyAsync(dmap_[0] + at, dctx_ids_[0] + (at - dbase_), (size_t) k * 4, cudaMemcpyDeviceToDevice, s);
}

void* Mistral5Model::device_buf(uint64_t bytes, int rank) {
    void* p = nullptr;
    if (rank == 0) {
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        dev_[0].push_back(p);
        return p;
    }
    tp_worker_->run([&] {   // the second card's allocations on its own thread
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            p = nullptr;
        }
    });
    if (p) dev_[1].push_back(p);
    return p;
}

void* Mistral5Model::dense_buf(uint64_t bytes) {
    const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
    if (aligned > dense_arena_bytes_ - dense_at_) return nullptr;
    void* p = dense_arena_ + dense_at_;
    dense_at_ += aligned;
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = dense_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

}  // namespace basalt::models::mistral5
