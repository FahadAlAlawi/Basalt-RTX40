// DeepSeek 1214: two dense ranks, one residual owner. Included only by model.cpp.
// Output B is row parallel. Shared gate/up are column parallel and their down projection is row
// parallel with the same cut. The optional owner placement runs both shared shards on GPU 0
// with the same FP32 sum. Output B stays distributed. The KV owner owns sampling and DSpark.
#pragma once

#include "basalt/core/card_link.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

namespace basalt::models::deepseek41 {

class TpPair {
    friend struct TpProbe;
    friend struct RouteProbe;
    friend class TpHeads;
    bool push_partial=false;
    bool owner_shared=false;
    static constexpr int E = 5120, A = 8192, F = 2304, Cap = 1024, Type = 8; // GGML Q8_0
    enum Part { Output, Gate, Up, Down, Parts };
    static constexpr int width(int rank) { return rank ? 1024 : 1280; } // 9 complete 256-value MMQ tiles
    static constexpr size_t bytes(int cols) { return (size_t) cols / 32 * 34; }
    struct Shard { void* w[Parts]{}; };
    struct Rank {
        int dev = -1;
        cudaEvent_t event = nullptr;
        std::vector<Shard> layers;
        std::unique_ptr<prefill::mmq::Context> mmq;
        std::vector<void*> allocations;
        float *gate = nullptr, *up = nullptr, *partial = nullptr;
        void *q = nullptr, *mid = nullptr;
        int32_t* ids = nullptr;
        int32_t* bounds = nullptr;

        template<class T> bool alloc(T*& ptr, size_t size) {
            void* p = nullptr;
            if (cudaMalloc(&p, size) != cudaSuccess) return false;
            allocations.push_back(p);
            ptr = static_cast<T*>(p);
            return true;
        }
        bool init(int device, int count, int nf) {
            dev = device;
            core::OnDevice here(dev);
            layers.resize(count);
            mmq = std::make_unique<prefill::mmq::Context>();
            if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess ||
                !alloc(q, prefill::mmq::q8_bytes(Cap, E)) || !alloc(mid, prefill::mmq::q8_bytes(Cap, nf)) ||
                !alloc(gate, Cap * nf * sizeof(float)) || !alloc(up, Cap * nf * sizeof(float)) ||
                !alloc(partial, Cap * E * sizeof(float)) || !alloc(ids, Cap * sizeof(int32_t)) ||
                !alloc(bounds, 2 * (Cap + 1) * sizeof(int32_t))) return false;
            std::vector<int32_t> seq(Cap), limits(2 * (Cap + 1));
            for (int t = 0; t < Cap; ++t) seq[t] = t;
            for (int t = 0; t <= Cap; ++t) limits[2*t + 1] = t;
            return cudaMemcpy(ids, seq.data(), seq.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(bounds, limits.data(), limits.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        ~Rank() {
            if (dev < 0) return;
            core::OnDevice here(dev);
            mmq.reset();
            if (event) cudaEventDestroy(event);
            for (auto p : allocations) cudaFree(p);
        }

        void product(const void* w, int n, int k, const void* src, int rows, float* dst, bool prompt, cudaStream_t st,
                     bool half_output=false) {
            if (!prompt) {
                kernels::native_mmvq(Type, w, src, dst, k, n, rows, st);
                return;
            }
            prefill::mmq::Product p;
            p.w = w;
            p.type = Type;
            p.w_rows = p.ld_dst = n;
            p.w_cols = k;
            p.expert_bytes = bytes(k) * n;
            p.n = 1;
            p.xq = src;
            p.ids = ids;
            p.bounds = bounds + 2 * rows;
            p.total_rows = p.max_rows = rows;
            p.half_output = half_output;
            p.dst = dst;
            mmq->run(p, st);
        }

        void run(const Shard& s, int nf, float clamp, bool shared, bool prompt, int rows, float* dst, cudaStream_t st) {
            if (!shared) {
                product(s.w[Output], E, A/2, q, rows, dst, prompt, st);
                return;
            }
            product(s.w[Gate], nf, E, q, rows, gate, prompt, st);
            product(s.w[Up], nf, E, q, rows, up, prompt, st);
            if (prompt) prefill::mmq::swiglu_clamped_quantize(gate, up, mid, Type, rows, nf, clamp, st);
            else kernels::swiglu_clamped_q8_1(gate, up, clamp, mid, (int64_t) nf * rows, st);
            product(s.w[Down], E, nf, mid, rows, dst, prompt, st);
        }
    } rank_[2];

    // Whole device rows for gate and up go directly through LoadPlan. For the two K splits,
    // read each matrix once, then scatter contiguous blocks of every row at attach.
    struct Columns {
        std::unique_ptr<uint8_t[]> raw;
        int layer;
        Part part;
        int cut, cols;
    };
    std::vector<Columns> columns_;
    std::vector<float> clamp_;
    std::set<std::string> names_;
    cudaStream_t remote_ = nullptr;
    void *send_ = nullptr, *full_q_ = nullptr;

    static bool failure(std::string& err, const char* what) {
        err = std::string("deepseek41 TP2: ") + what;
        const auto last = cudaGetLastError();
        if (last != cudaSuccess) err += std::string(": ") + cudaGetErrorString(last);
        return false;
    }

public:
    ~TpPair() {
        if (remote_) {
            core::OnDevice here(rank_[1].dev);
            cudaStreamSynchronize(remote_);
            cudaStreamDestroy(remote_);
        }
    }
    bool owns(const std::string& name) const { return names_.count(name) != 0; }

    bool plan(const Pack& pack, const model::GpuCards& cards, int primary, int file, core::LoadPlan& reads, std::string& err) {
        const auto& g = pack.geo;
        if (cards.cards.size() != 2 || cards.cards[0].device != primary || primary == cards.cards[1].device ||
            !cards.given.empty() || g.n_layers != 40 || g.n_embd != E || g.n_ff_exp != F || g.n_shared != 1 ||
            g.clamp_shexp.size() != (size_t) g.n_layers)
            return failure(err, "requires two distinct cards, default shares and 1214 geometry");
        const int second = cards.cards[1].device;
        const char* push=std::getenv("BASALT_DS41_TP_RETURN");
        push_partial=push && std::strcmp(push,"1")==0;
        const char* owner=std::getenv("BASALT_DS41_TP_SHARED_OWNER");
        owner_shared=owner && std::strcmp(owner,"1")==0;
        if (!core::can_access_peer(primary, second) || !core::can_access_peer(second, primary))
            return failure(err, "bidirectional P2P required");
        clamp_ = g.clamp_shexp;
        for (int r = 0; r < 2; ++r) {
            core::OnDevice here(cards.cards[r].device);
            if (!rank_[r].init(cards.cards[r].device, g.n_layers, width(r))) return failure(err, "rank scratch");
            if (r && cudaStreamCreateWithFlags(&remote_, cudaStreamNonBlocking) != cudaSuccess)
                return failure(err, "peer stream");
        }
        if (!rank_[0].alloc(full_q_, kernels::native_q8_1_bytes(A, 64)) ||
            !rank_[0].alloc(send_, prefill::mmq::q8_bytes(Cap, A/2))) return failure(err, "send buffers");
        const char* suffix[Parts] = {"attn_output_b.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
        for (int l = 0; l < g.n_layers; ++l) {
            for (Part j : {Output, Gate, Up, Down}) {
                const std::string name = "blk." + std::to_string(l) + "." + suffix[j];
                const auto i = pack.tensors.find(name);
                const bool split_k = j == Down || j == Output;
                const int cols = j == Output ? A : j == Down ? F : E, rows = split_k ? E : F;
                if (i == pack.tensors.end() || i->second.type != Type || i->second.shape.size() != 2 ||
                    i->second.shape[0] != (uint64_t) cols || i->second.shape[1] != (uint64_t) rows ||
                    i->second.bytes != rows * bytes(cols))
                    return failure(err, "unsupported dense shard (Q8_0 required)");
                names_.insert(name);
                core::LoadItem it;
                it.file = file;
                it.off = i->second.offset;
                for (int r = 0; r < 2; ++r) {
                    auto& rank = rank_[owner_shared && j!=Output ? 0 : r];
                    core::OnDevice here(rank.dev);
                    const int k = j == Output ? A/2 : j == Down ? width(r) : E;
                    const int n = split_k ? E : width(r);
                    void*& w = rank_[r].layers[l].w[j];
                    if (!rank.alloc(w, n * bytes(k))) return failure(err, "weight allocation");
                    if (!split_k) {
                        it.dev = w;
                        it.device = rank.dev;
                        it.bytes = n * bytes(k);
                        reads.add(it);
                        it.off += it.bytes;
                    }
                }
                if (split_k) {
                    it.bytes = i->second.bytes;
                    columns_.push_back({std::unique_ptr<uint8_t[]>(new uint8_t[it.bytes]), l, j, j == Output ? A/2 : width(0), cols});
                    it.host = columns_.back().raw.get();
                    reads.add(it);
                }
            }
        }
        return true;
    }

    bool attach(std::string& err) {
        const bool audit = std::getenv("BASALT_DS41_TP_CHECK") != nullptr;
        std::vector<uint8_t> back;
        for (auto& c : columns_) {
            for (int r = 0; r < 2; ++r) {
                core::OnDevice here(rank_[owner_shared && c.part==Down ? 0 : r].dev);
                const size_t pitch = bytes(c.cols), off = r ? bytes(c.cut) : 0;
                const size_t span = r ? pitch - off : bytes(c.cut);
                void* w = rank_[r].layers[c.layer].w[c.part];
                const auto* src = c.raw.get() + off;
                if (cudaMemcpy2D(w, span, src, pitch, span, E, cudaMemcpyHostToDevice) != cudaSuccess)
                    return failure(err, "K shard upload");
                if (audit) {
                    back.resize(E * span);
                    if (cudaMemcpy(back.data(), w, back.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
                        return failure(err, "K shard readback");
                    for (int row = 0; row < E; ++row)
                        if (std::memcmp(back.data() + row * span, src + row * pitch, span))
                            return failure(err, "K shard byte mismatch");
                }
            }
            c.raw.reset();
        }
        basalt::log::info("basalt deepseek41", "TP2 CUDA%d+%d: 40 layers, output B 4096+4096, shared 1280+1024, "
                          "FP32 reduce to rank 0, %zu K splits%s", rank_[0].dev, rank_[1].dev, columns_.size(),
                          audit ? " verified" : "");
        columns_.clear();
        if (owner_shared) basalt::log::info("basalt deepseek41","TP shared 1280+1024 on owner");
        return true;
    }

    bool project(int il, bool shared, bool prompt, const float* x, float* out, int rows, cudaStream_t st, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        if (!st || rows <= 0 || rows > (prompt ? Cap : 64) || il < 0 || il >= (int) clamp_.size())
            return failure(err, "invalid projection");
        const kernels::PdlScope no_pdl(false);
        auto& a = rank_[0];
        auto& b = rank_[1];
        const int k = shared ? E : A/2;
        const size_t size = prompt ? mmq::q8_bytes(rows, k) : kernels::native_q8_1_bytes(k, rows);
        const void* tx = shared ? a.q : send_;
        if (prompt) {
            mmq::quantize(shared ? x : x+k, nullptr, shared ? a.q : send_, Type, k, shared ? E : A, rows, st);
        } else if (shared) {
            kernels::native_quantize_q8_1(x, a.q, E, rows, st);
        } else {
            kernels::native_quantize_q8_1(x, full_q_, A, rows, st);
            const size_t stride = size / rows;
            if (cudaMemcpy2DAsync(send_, stride, (char*) full_q_ + stride, 2*stride, stride, rows,
                                  cudaMemcpyDeviceToDevice, st) != cudaSuccess) return failure(err, "right activations");
        }
        if (shared && owner_shared) {
            a.run(a.layers[il],width(0),clamp_[il],true,prompt,rows,out,st);
            a.run(b.layers[il],width(1),clamp_[il],true,prompt,rows,a.partial,st);
            kernels::add_inplace(out,a.partial,(int64_t)rows*E,st);
            return cudaGetLastError()==cudaSuccess || failure(err,"owner shared");
        }
        if (cudaEventRecord(a.event, st) != cudaSuccess) return failure(err, "fork");
        {
            core::OnDevice here(b.dev);
            if (cudaStreamWaitEvent(remote_, a.event) != cudaSuccess) return failure(err, "peer wait");
            // cudaMemcpyPeerAsync is illegal during stream capture on CUDA 13.5. Decode's small
            // messages use verified peer mappings and a capture-safe kernel instead.
            if (prompt) {
                if (cudaMemcpyPeerAsync(b.q, b.dev, tx, a.dev, size, remote_) != cudaSuccess)
                    return failure(err, "activation exchange");
            } else kernels::copy_from_mapped(static_cast<float*>(b.q), static_cast<const float*>(tx), size/4, remote_);
            b.run(b.layers[il], width(1), clamp_[il], shared, prompt, rows, b.partial, remote_);
            // Leave the copy engines to the expert uploads. Finish the
            // local product before pushing the completed FP32 tile.
            if (prompt && shared && push_partial) kernels::copy_from_mapped(a.partial,b.partial,rows*E,remote_);
            else if (prompt && cudaMemcpyPeerAsync(a.partial, a.dev, b.partial, b.dev, rows * E * sizeof(float), remote_) != cudaSuccess)
                return failure(err, "rank 1 partial");
            if (cudaEventRecord(b.event, remote_) != cudaSuccess) return failure(err, "peer signal");
        }
        if (!shared) {
            if (prompt) mmq::quantize(x, nullptr, a.q, Type, k, A, rows, st);
            else if (cudaMemcpy2DAsync(a.q, size/rows, full_q_, 2*size/rows, size/rows, rows,
                                       cudaMemcpyDeviceToDevice, st) != cudaSuccess) return failure(err, "left activations");
        }
        a.run(a.layers[il], width(0), clamp_[il], shared, prompt, rows, out, st);
        if (cudaStreamWaitEvent(st, b.event) != cudaSuccess) return failure(err, "join");
        kernels::add_inplace(out, prompt ? a.partial : b.partial, (int64_t) rows * E, st);
        return true;
    }
};

} // namespace basalt::models::deepseek41
