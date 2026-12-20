// src/models/museglimmer/model_host.cpp - mapped-host, slab and native layer loaders for Muse Glimmer packs.
#include "models/museglimmer/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_runtime.h>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeNvfp4Planes = 45;
}  // namespace

bool MuseGlimmerModel::mat_host_mapped(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                                       std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, t->bytes, cudaHostAllocMapped) != cudaSuccess || !hp) {
        err = "out of pinned host memory loading " + name;
        return false;
    }
    embd_host_ = hp;
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
        err = "cannot map pinned host memory for " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.host = static_cast<uint8_t*>(hp);
    it.dev = nullptr;
    reads.add(it);
    m.w = static_cast<const uint8_t*>(dp);
    m.rows = rows;
    m.K = K;
    host_weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

bool MuseGlimmerModel::mat_into_dev(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, void* dev_dst,
                                    Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = dev_dst;
    it.device = load_dev_;
    reads.add(it);
    m.w = static_cast<const uint8_t*>(dev_dst);
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

// A streamed layer's projection: the file's bytes land in pinned host RAM, the layer's Mat points at the staging slab
// (stage_layer copies each layer there before it runs).
bool MuseGlimmerModel::mat_streamed(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                    uint8_t* host_dst, const uint8_t* stage_dst, Mat& m, std::string& err) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    if (!t || t->type != kTypeNvfp4Planes || t->bytes != (uint64_t) nvfp4p::bytes(rows, K) || t->shape.size() != 2 ||
        (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || !nvfp4p::fits(rows, K)) {
        err = name + ".weight" + (t ? " is not NVFP4_PLANES [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.host = host_dst;
    it.dev = nullptr;
    reads.add(it);
    m.w = stage_dst;
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    m.scale = small_f32(name + ".scale", reads, file, err);
    return m.scale != nullptr;
}

const LayerWeights& MuseGlimmerModel::stage_layer(int l, cudaStream_t stream) const {
    if (l < resident_) return layers_[(size_t) l];
    // The copy is ordered ahead of the layer's products on the same stream; the following layer reuses the slab.
    cudaMemcpyAsync(spill_stage_, spill_host_ + (size_t) (l - resident_) * spill_slab_, spill_slab_, cudaMemcpyHostToDevice, stream);
    return layers_[(size_t) l];
}

// A GGUF layer matrix in its slab: resident (`host_dst` null, `dev_dst` the slab on the card) or streamed (`host_dst`
// the pinned slab, the Mat pointing at the staging slab at `dev_dst`).
bool MuseGlimmerModel::mat_native_dst(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                      uint8_t* host_dst, const uint8_t* dev_dst, Mat& m, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    const int type = name == "output" ? 14 : name.ends_with("attn_v") ? 12 : 21;
    if (!t || t->type != type || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows ||
        t->bytes != (uint64_t) rows * kernels::iq_row_bytes(type, K)) {
        err = name + ": invalid native matrix";
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    if (host_dst) {
        it.host = host_dst;
        it.dev = nullptr;
    } else {
        it.dev = const_cast<uint8_t*>(dev_dst);
        it.device = load_dev_;
    }
    reads.add(it);
    m = {dev_dst, nullptr, rows, K, type, &native_};
    weight_bytes_ += t->bytes;
    return true;
}


}  // namespace basalt::models::museglimmer
