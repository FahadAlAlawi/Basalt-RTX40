// src/models/museglimmer/model_placement.cpp - the dry-run planner and the vision room it reserves.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "models/museglimmer/model_shared.hpp"

namespace basalt::models::museglimmer {

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table and its context check against
// what they leave.
uint64_t vision_room(const Pack& pack, bool vision, bool drafter, int64_t stage_cells) {
    if (!vision) return 0;
    vision::Geometry vg;
    std::string err;
    const core::Json* kv = pack.file.meta().get("gguf_kv");
    if (!kv || !vision::read_geometry(*kv, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 0;
    const uint64_t region = vision::region_bytes(vg);
    const uint64_t lent = PromptPath::bytes(pack.geo, drafter, pack.has_stq, stage_cells, pack.mx8);
    return region > lent ? region - lent : 0;
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split && ask.cards.size() > 1;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "museglimmer: the dry run covers one card or a split";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
    if (!read.ok) {
        p.reason = "museglimmer: " + read.err;
        return;
    }
    Pack pack = read.pack;
    adapter::Cost adapters;
    if (!req.adapters.empty()) {
        std::string why = no_adapters(pack, req) != nullptr ? no_adapters(pack, req) : "";
        if (why.empty() && !adapter::cost(adapter_places(pack.geo), req.adapters, adapters, why)) why = "--adapter: " + why;
        if (!why.empty()) {
            p.why = why;
            return;
        }
        pack.geo.adapter_rank = std::max(1, adapters.rank);
    }
    const Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = kv_type_of(ask.kv);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    if (g.native && (req.sessions > 1 || ask.cards.size() > 1)) {
        p.reason = "native Muse Glimmer requires a single text slot and one card";
        return;
    }
    if (split) {
        plan_split_memory(ask, pack, want, kv, p);
        return;
    }
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    const bool drafter = req.draft && g.draft.layers > 0;
    bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const bool kv_auto = kv_host_vmm && req.kv_host_vmm_auto;
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int rows = verify_rows(pack, req, false);
    int alloc_slots = 0;
    uint64_t shared = 0, need = 0, free_b = 0, spill_stage = 0;
    bool streams = false;
    int globals = 0, spilled = 0;
    core::KvFloorShape shape;
    if (g.native) {
        const program::VramReserve reserve =
            program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
        const std::vector<NativeSlab> slabs = native_slabs_for(pack);
        uint64_t layer_total = 0;
        for (const NativeSlab& s : slabs) layer_total += s.bytes;
        c.weights = core::cuda_malloc_bytes(native_other_bytes(pack, req.draft)) +
                    core::cuda_malloc_bytes(5ull * kRows * g.n_ff * sizeof(float)) +
                    core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
        for (const auto& [name, t] : pack.tensors)
            if ((req.draft || !name.starts_with("dflash.")) && !name.starts_with("v.") &&
                name != "token_embd.weight" && (t.type == 0 || t.type == 30))
                c.weights += core::cuda_malloc_bytes(t.bytes);
        if (const TensorRef* te = pack.find("token_embd.weight")) p.host.pinned += te->bytes;
        c.weights += layer_total;
        c.reserve = (uint64_t) reserve.mib * kMiB;
        const uint64_t conv = kSessionOwn + conv_bytes(g, want, kv, drafter, rows);
        c.kv_full = conv;
        shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, -1, false, false, kSharedSlack);
        need = shared + c.reserve + conv;
        if (!pack.has_stq && c.weights + need > c.free && c.weights >= layer_total) {
            const uint64_t other = c.weights - layer_total;
            for (int r = g.n_layers; r >= 0; --r) {
                uint64_t resident = 0, streamed = 0, stage = 0;
                for (int l = 0; l < r; ++l) resident += slabs[(size_t) l].bytes;
                for (int l = r; l < g.n_layers; ++l) {
                    streamed += slabs[(size_t) l].bytes;
                    stage = std::max(stage, slabs[(size_t) l].bytes);
                }
                if (other + resident + stage + need > c.free) continue;
                if (ask.host_available != 0 && p.host.pinned + streamed > ask.host_available) continue;
                c.weights = other + resident;
                p.host.pinned += streamed;
                spill_stage = stage;
                streams = streamed > 0;
                if (streamed > 0)
                    basalt::log::info("basalt museglimmer", "plan: %d of %d layers on the card, %d streamed from %.2f GiB pinned RAM",
                                      r, g.n_layers, g.n_layers - r, (double) streamed / (double) kGiB);
                break;
            }
        }
        c.workspace = shared + spill_stage;
        free_b = c.free > c.weights + spill_stage ? c.free - c.weights - spill_stage : 0;
        globals = global_layers(g);
        spilled = kv_host_vmm ? globals : 0;
        c.kv_per_token = (uint64_t) (globals - spilled) * 2 * cell_bytes(g, kv, false);
        shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows, gran);
    } else {
        const std::optional<uint64_t> host_pinnable =
            ask.host_pinnable.has_value()
                ? ask.host_pinnable
                : (ask.host_available > 0 ? std::optional<uint64_t>{ask.host_available} : std::nullopt);
        if (kv_auto) {   // plan()'s chunk, beside the weights without the token table where the RAM can hold it
            SingleCardPlacement lean = plan_auto_placement(pack, req, want, kv, c.free, true, host_pinnable, adapters.dense);
            if (const TensorRef* t = pack.find("token_embd.weight")) lean.try_map_embedding(*t, host_pinnable);
            const uint64_t w = lean.gpu_weights;
            const uint64_t spare = (uint64_t) program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib,
                                                                            models::kMuseglimmerReserve.mib, 0).mib * kMiB;
            pack.geo.chunk = auto_chunk(pack, req, want, kv, gran, rows, spare, c.free > w ? c.free - w : 0);
        }
        const SingleCardPlacement pl =
            kv_auto ? plan_auto_placement(pack, req, want, kv, c.free, true, host_pinnable, adapters.dense)
                    : plan_single_card_placement(pack, req, want, kv, c.free, true, host_pinnable, adapters.dense);
        c.weights = pl.gpu_weights;
        c.reserve = pl.reserve;
        c.kv_full = pl.conv;
        p.host.pinned = pl.host_embedding;
        free_b = c.free > c.weights ? c.free - c.weights : 0;
        if (kv_auto) {   // plan()'s choice: every cell in VRAM, else the mixed layout
            kv_host_vmm = !device_kv_fits(kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows, gran), req.kv_floor,
                                          pl.workspace, pl.reserve, pl.conv, free_b);
            if (kv_host_vmm) {
                c.reserve = pl.reserve - vision_room(pack, req.vision, drafter) + vision_room(pack, req.vision, drafter, want, false);
                c.kv_full = kSessionOwn + conv_bytes(g, want, kv, drafter, rows, true);
            }
        }
        const auto need_with = [&](int slots) {
            const uint64_t sh = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, slots);
            return sh + c.reserve + c.kv_full;
        };
        shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows, gran, 0, -1, true, kv_host_vmm);
        alloc_slots = !kv_host_vmm ? 0
                      : (n_sess == 1 && prompt_aliases_two(g, want, kv)) ? 0
                      : (staging_fits(need_with(2), free_b, shape.plan, req.kv_floor) ? 2 : (n_sess == 1 ? 0 : 1));
        shared = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.has_stq, pack.mx8, rows, kv_host_vmm, alloc_slots);
        c.workspace = shared;
        need = shared + c.reserve + c.kv_full;
        globals = global_layers(g);
        spilled = kv_host_vmm ? globals : 0;
        c.kv_per_token = (uint64_t) (globals - spilled) * 2 * cell_bytes(g, kv, false);
        if (!pack.has_stq && !pack.mx8 && c.weights + need > c.free) {   // layers that do not fit stream from pinned RAM through one staging slab
            LayerSlab ls;
            make_layer_slab(pack, 0, ls);
            const uint64_t layer_raw = ls.slab_bytes;
            const uint64_t layer_unit = core::cuda_malloc_bytes(layer_raw);
            const uint64_t layer_total = (uint64_t) g.n_layers * layer_unit;
            if (c.weights >= layer_total) {
                const uint64_t other = c.weights - layer_total;
                const uint64_t deficit = c.weights + need + layer_unit > c.free ? c.weights + need + layer_unit - c.free : 0;
                const uint64_t k = (deficit + layer_unit - 1) / layer_unit;
                if (k <= (uint64_t) g.n_layers) {
                    const uint64_t host_pin = k * layer_raw;
                    if (ask.host_available == 0 || p.host.pinned + host_pin <= ask.host_available) {
                        c.weights = other + ((uint64_t) g.n_layers - k) * layer_unit;
                        p.host.pinned += host_pin;
                        spill_stage = layer_unit;
                        streams = true;
                        if (k > 0)
                            basalt::log::info("basalt museglimmer", "plan: %llu of %d layers on the card, %llu streamed from %.2f GiB pinned RAM",
                                              (unsigned long long) ((uint64_t) g.n_layers - k), g.n_layers, (unsigned long long) k,
                                              (double) host_pin / (double) kGiB);
                    }
                }
            }
            free_b = c.free > c.weights + spill_stage ? c.free - c.weights - spill_stage : 0;
            c.workspace = shared + spill_stage;
        }
    }
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "museglimmer: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                std::to_string(free_b >> 20) + " MiB available; lower --max-context";
    } else {
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        need += laid[0].extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(pack, want, kv, (int) n_sess, drafter, rows, kv_host_vmm, alloc_slots) + c.reserve;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, budget, budget, (uint64_t) shape.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
    p.streams_layers = streams;
    p.host.pinned += (uint64_t) n_sess * (uint64_t) spilled * 2 * cell_bytes(g, kv, false) * (uint64_t) want;
}

uint64_t drafter_card_bytes(const Pack& pack) {
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with("dflash.")) n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    return n;
}

}  // namespace basalt::models::museglimmer
