// src/models/museglimmer/model_shared.hpp - the small helpers the Muse Glimmer loader and its dry-run planner share.
#pragma once

#include "models/museglimmer/model.hpp"

#include "basalt/program/flag_rules.hpp"

namespace basalt::models::museglimmer {

// --kv's word as the cache format (the adapter checked it: fp16, fp8, int8 or nvfp4)
inline KvType kv_type_of(const std::string& kv) {
    return kv == "fp8" ? KvType::F8 : kv == "int8" ? KvType::I8 : kv == "nvfp4" ? KvType::N4 : KvType::F16;
}

// Why this pack or this start takes no adapter; null: it does.
inline const char* no_adapters(const Pack& pack, const model::LoadRequest& req) {
    return pack.mx8 || pack.has_stq ? "--adapter: this pack's 8-bit or STQ projections take no adapter, the NVFP4 pack does"
           : req.gpus.mode == program::GpuMode::Split && req.gpus.cards.size() > 1 ? "--adapter: this model's layer split takes no adapter"
                                                                                   : nullptr;
}

}  // namespace basalt::models::museglimmer
