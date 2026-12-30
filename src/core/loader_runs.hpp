// src/core/loader_runs.hpp - the loader's pieces of work (loader.cpp) and how a large plan's pieces share reads in file order.
#pragma once

#include "basalt/core/loader.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace basalt::core {
namespace {

struct Task {
    uint32_t item;
    uint64_t off, len;   // the piece of the item's file bytes
    std::atomic<size_t>* remaining = nullptr;
};

// One read of up to kChunk file bytes that serves several items: pieces [first, first + n) of the plan's, in file order.
struct Run {
    int file;
    uint64_t off, len;
    size_t first, n;
};

// The pieces (whole or cut at the chunk) in file order, and the reads that cover them.  Unwanted bytes between two pieces are read
// along when they are few.
std::vector<Run> runs_of(std::vector<Task>& pieces, const std::vector<LoadItem>& items, uint64_t chunk) {
    constexpr uint64_t kGap = 256 << 10;
    const auto at = [&](const Task& t) { return items[t.item].off + t.off; };
    std::stable_sort(pieces.begin(), pieces.end(), [&](const Task& a, const Task& b) {
        const int fa = items[a.item].file, fb = items[b.item].file;
        return fa != fb ? fa < fb : at(a) < at(b);
    });
    std::vector<Run> runs;
    for (size_t i = 0; i < pieces.size(); ++i) {
        const uint64_t p = at(pieces[i]), e = p + pieces[i].len;
        if (!runs.empty()) {
            Run& r = runs.back();
            const uint64_t end = r.off + r.len;
            if (r.file == items[pieces[i].item].file && p <= end + kGap && std::max(end, e) - r.off <= chunk) {
                r.len = std::max(end, e) - r.off;
                ++r.n;
                continue;
            }
        }
        runs.push_back({items[pieces[i].item].file, p, pieces[i].len, i, 1});
    }
    return runs;
}

// A host range may be a run of whole device reads. Share their staging buffers
// only when they cover it exactly. Partial hits keep the original host read.
struct Mirror {
    uint8_t* dst = nullptr;
    size_t item = 0;
};

std::vector<Mirror> mirrors(const std::vector<LoadItem>& items) {
    std::map<std::pair<int, uint64_t>, size_t> gpu;
    std::vector<Mirror> result(items.size());
    if (std::none_of(items.begin(), items.end(), [](const LoadItem& it) { return it.host && !it.from; })) return result;
    std::vector<size_t> run;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        if (it.from || it.from_device >= 0 || it.conv != Conv::Copy || it.bytes == 0 || it.off > UINT64_MAX - it.bytes) continue;
        if (it.dev) {
            gpu.emplace(std::make_pair(it.file, it.off), i);
            continue;
        }
        if (it.count != it.bytes || it.span) continue;   // a span may not be backed yet when the device read lands
        run.clear();
        uint64_t offset = 0;
        while (offset < it.bytes) {
            const auto found = gpu.find({it.file, it.off + offset});
            if (found == gpu.end() || result[found->second].dst) break;
            const auto n = items[found->second].bytes;
            if (n > it.bytes - offset) break;
            run.push_back(found->second);
            offset += n;
        }
        if (offset != it.bytes) continue;
        result[i] = {it.host, i};
        for (size_t j : run) result[j] = {it.host + (items[j].off - it.off), i};
    }
    return result;
}

}  // namespace
}  // namespace basalt::core
