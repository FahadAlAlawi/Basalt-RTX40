// src/models/museglimmer/model_shared.hpp - the small helpers the Muse Glimmer loader and its dry-run planner share.
#pragma once

#include "models/museglimmer/model.hpp"

#include "basalt/program/flag_rules.hpp"

namespace basalt::models::museglimmer {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;

// --kv's word as the cache format (the adapter checked it: fp16, fp8, int8 or nvfp4)
inline KvType kv_type_of(const std::string& kv) {
    return kv == "fp8" ? KvType::F8 : kv == "int8" ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
}

// A cell of a window layer (`window`) or a global one under --kv `kv`
inline uint64_t cell_bytes(const Geometry& g, KvType kv, bool window) { return (uint64_t) kv_cell_bytes(layer_kv(kv, window), g.n_kv, g.hd); }

// One conversation's device caches and fixed region at `context` positions.
inline uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows, bool kv_host_vmm = false) {
    uint64_t n = pool_fixed_bytes(g, drafter, rows);
    for (int l = 0; l < g.n_layers; ++l) {
        if (kv_host_vmm && !g.swa[(size_t) l]) continue;
        n += 2 * cell_bytes(g, kv, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? (uint64_t) ring_cells(g) : (uint64_t) context);
    }
    return n;
}

inline uint64_t conv_host_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) n += 2 * cell_bytes(g, kv, false) * (uint64_t) context;
    return n;
}

// The optional second buffer must leave room for the rest of the requested KV pool.
inline bool staging_fits(uint64_t need, uint64_t free_b, const core::KvFloorPlan& plan, int64_t floor) {
    if (need > free_b) return false;
    if (floor == 0) return true;
    const uint64_t bytes = plan.bytes(floor), held = plan.conv(plan.context);
    return bytes <= held || bytes - held <= free_b - need;
}

// Why this pack or this start takes no adapter; null: it does.
inline bool prompt_aliases_two(const Geometry& g, int64_t context, KvType kv) {
    const size_t kd = (size_t) g.n_kv * g.hd;
    const size_t min_b = host_vmm_alias_bytes(g, context, kv);
    const size_t min_floats = (min_b + sizeof(float) - 1) / sizeof(float);
    const size_t stage_bytes =
        std::max({(size_t) kChunk * (size_t) g.n_embd, ((size_t) context * kd + 1) / 2, min_floats}) * sizeof(float);
    const size_t cell_b = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t stride = (((size_t) context * cell_b) + 255) & ~(size_t) 255;
    return stride + (size_t) context * cell_b <= stage_bytes;
}

// Why this pack or this start takes no adapter; null: it does.
inline const char* no_adapters(const Pack& pack, const model::LoadRequest& req) {
    return pack.mx8 || pack.has_stq ? "--adapter: this pack's 8-bit or STQ projections take no adapter, the NVFP4 pack does"
           : req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1 ? "--adapter: this model's layer split takes no adapter"
                                                                                   : nullptr;
}

}  // namespace basalt::models::museglimmer
