// src/models/deepseek41/ops_kernels_attn.cpp - KernelOps attention: compressor arguments, attention rows and the tier check.
#include "basalt/log.hpp"
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/tp_busy.hpp"

#include "models/deepseek41/tp_fp16.hpp"
#include "models/deepseek41/tp_heads.hpp"
namespace basalt::models::deepseek41 {

CompressArgs KernelOps::compress_args(int il) {
    const int ratio = g_.compress_ratio[(size_t) il];
    auto T = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wc = T("attn_compressor_kv.weight"), *cn = T("attn_compressor_norm.weight");
    const DevTensor *wg = ratio == 2 ? T("attn_compressor_gate.weight") : nullptr;
    const DevTensor *ik = T("indexer.attn_k.weight"), *ikn = T("indexer.k_norm.weight");
    CompressArgs ca;
    ca.ratio = ratio;
    ca.format = fmt_;
    ca.rms_eps = g_.rms_eps;
    ca.n_embd = kAttnEmbd;
    ca.w_kv = wc ? (const uint16_t*) wc->ptr : nullptr;
    ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
    ca.norm_w = cn ? (const float*) cn->ptr : nullptr;
    ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
    ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
    ca.rope_freq = freq_[1];
    ca.state_kv = st_kv_[il];
    ca.state_score = st_sc_[il];
    ca.comp_kv = comp_kv_[il];
    ca.comp_ik = comp_ik_[il];
    return ca;
}

// Attention of T staged tokens (T == 1: the single-token decode; T > 1 or a window: the verify pass): one segment.
bool KernelOps::attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    KernelOps* self = this;
    const int row0 = 0;
    return attn_rows(il, 1, &self, &row0, &T, T, dpos_ + il * kPosStride, x, out, stream, err);
}

bool KernelOps::attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const int32_t* pos,
                    const float* x, float* out, void* stream, std::string& err, unsigned writer_index) {
    KernelOps* ops[kMaxRows];
    if (n_segs < 1 || n_segs > kMaxRows || rows < 1 || rows > m_.batch_rows()) {
        err = "deepseek41: a batch window of " + std::to_string(rows) + " rows";
        return false;
    }
    int covered = 0;
    for (int i = 0; i < n_segs; ++i) {
        ops[i] = static_cast<KernelOps*>(segs[i]);
        if (n[i] < 1 || row0[i] != covered || covered + n[i] > rows) {
            err = "deepseek41: window attention segment row range out of bounds";
            return false;
        }
        if (n[i] > ops[i]->staged_T_ || n[i] > kMaxT) {
            err = "deepseek41: window attention called for a window that was not staged";
            return false;
        }
        if (writer_index) {
            if (ops[i]->staged_T_!=1 || ops[i]->staged_pos_<0 || ops[i]->ctx_!=ctx_) writer_index=0;
            for (int j=0; j<i; ++j) if (ops[i]==ops[j]) writer_index=0;
        }
        covered += n[i];
    }
    if (covered != rows) {
        err = "deepseek41: window attention segments do not cover every row";
        return false;
    }
    if (n_segs!=rows || rows<8 || rows>16 || fmt_!=CacheFormat::Fp8 || !m_.tp_heads() || !m_.tp_routes())
        writer_index=0;
    return attn_rows(il, n_segs, ops, row0, n, rows, pos, x, out, stream, err, writer_index);
}

const int32_t* KernelOps::window_positions(const int32_t* pos, int rows, void* stream) {
    put_words(pos, sc_->wpos, rows, stream);
    return sc_->wpos;
}

// Attention of a window's rows on the card's scratch: the projections over every row (each row's bits its own:
// native_mmvq's columns), each segment's ring, compressor, indexer and sparse attention through its session's
// state, as its own window of that many rows. `qpos`: the rows' positions on the device.
bool KernelOps::attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t* qpos,
               const float* x, float* out, void* stream, std::string& err, unsigned writer_index) {
    const int ratio = g_.compress_ratio[(size_t) il];
    const int kind = ratio ? 1 : 0;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                    *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"), *oa = W("attn_output_a.weight"),
                    *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
    if (!wkv || !kvn || !qa || !qan || !qb || !oa || !ob || !sk) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    cudaStream_t ms = (cudaStream_t) stream;
    const auto failed = [&](const char* what) {
        err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    const auto dpos = [&](int i) { return seg[i]->dpos_ + il * kPosStride; };   // pos, window start, rows, visible rows

    // window latents, beside the query path: one product over every row, each segment's rows into its ring
    kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, R, stream);
    if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
    const int ks = ratio ? kv_source(il) : -1;
    const bool compressing = ratio && ks == il, indexing = ratio && index_source(il) == il;
    const bool batch_index=indexing && (writer_index&1);
    const bool batch_compress=compressing && (writer_index&2);
    const auto tile_for = [&](int start, int count) {
        WriterTile tile;
        for (int j=0; j<count; ++j) {
            auto* o=seg[start+j];
            tile.key[j]=o->comp_ik_[ks];
            tile.kv[j]=o->comp_kv_[ks];
            tile.state[j]=o->st_kv_[ks];
            tile.score[j]=o->st_sc_[ks];
        }
        return tile;
    };
    IndexerArgs ia;
    const auto index_seg = [&](int i) {   // the indexer's head weights then its selection share one workspace
        ia.comp_ik = seg[i]->comp_ik_[ks];
        ia.cand_ids = cand_ + (size_t) row0[i] * kMaxCandBlocks;
        ia.cand_n = cand_n_ + row0[i];
        ia.out_ids = ids_ + (size_t) row0[i] * kTopK;
        ia.out_n = idn_ + row0[i];
        indexer_weights(ia, x + (size_t) row0[i] * kAttnEmbd, nr[i], iws_, br_[1]);
    };
    {
        const kernels::PdlScope pdl_off(false);
        kernels::native_mmvq(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        adapt(il, {{At::Kv, kvraw_}}, x, R, 1, br_[0]);
        if (n_segs == 1) {
            kv_window(kvraw_, (const float*) kvn->ptr, dpos(0), nr[0], g_.rms_eps, freq_[kind], nullptr,
                      seg[0]->ring_[il], fmt_, br_[0]);
        } else {
            KvWindowBatch kb;
            for (int i = 0; i < n_segs; ++i) {
                kb.ring[i] = seg[i]->ring_[il];
                for (int t = 0; t < nr[i]; ++t) kb.row_seg[row0[i] + t] = (uint8_t) i;
            }
            kv_window_batch(kvraw_, (const float*) kvn->ptr, qpos, R, g_.rms_eps, freq_[kind], kb, fmt_, br_[0]);
        }

        // the compressor and the indexer's head weights read only x: beside the query path as well
        if (compressing || indexing) {
            if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        }
        if (compressing) {
            if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") ||
                (ratio == 2 && !W("attn_compressor_gate.weight"))) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
                return false;
            }
            if (batch_compress) {
                const auto ca=seg[0]->compress_args(il);
                for (int i=0; i<R; i+=kMaxT) {
                    const int count=std::min(kMaxT,R-i);
                    compress_writers(ca,tile_for(i,count),x+(size_t)i*kAttnEmbd,qpos+i,count,cws_,br_[1]);
                }
            } else for (int i = 0; i < n_segs; ++i) {
                const CompressArgs ca = seg[i]->compress_args(il);
                const float* xs = x + (size_t) row0[i] * kAttnEmbd;
                if (nr[i] > 1) compress_window(ca, xs, dpos(i), nr[i], seg[i]->cws_l_[il], br_[1]);
                else compress(ca, xs, dpos(i), 1, cws_, br_[1]);
            }
        }
        if (indexing) {
            const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
            if (!iqb || !ipj) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                return false;
            }
            ia.mode = index_mode(il);
            ia.ratio = ratio;
            ia.format = fmt_;
            ia.n_embd = kAttnEmbd;
            ia.n_comp = ctx_ / ratio + 1;   // the buffers' row capacity; only the visible rows are scored
            ia.w_q = (const uint16_t*) iqb->ptr;
            ia.w_proj = (const uint16_t*) ipj->ptr;
            ia.rope_freq = freq_[1];
            if (!batch_index) index_seg(0);
        }
    }

    // query path; its latent is also the indexer's input
    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
    if (touched(il, At::Qa)) {   // the step comes before the latent's norm
        kernels::native_mmvq(qa->type, qa->ptr, xq_, qr_, kAttnEmbd, kAttnQRank, R, stream);
        adapt(il, {{At::Qa, qr_}}, x, R, 0, stream);
        q_latent_norm(qw, R, qr_, xq2_, stream);
    } else {
        q_latent(xq_, qw, R, qr_, xq2_, stream);
    }
    if (indexing) {
        const kernels::PdlScope pdl_off(false);
        // the selection waits for the latent, the head weights and the layer's index keys; each later segment's
        // head weights follow the last selection on the same branch (one workspace)
        if (!after(ms, br_[1], br_ev_[2])) return failed("attention branch");
        const auto serial = [&] {
            for (int i = 0; i < n_segs; ++i) {
                if (i > 0 || batch_index) index_seg(i);
                indexer_rank(ia, qr_ + (size_t) row0[i] * kAttnQRank, dpos(i), nr[i], iws_, br_[1]);
            }
        };
        if (!batch_index) serial();
        else {
            for (int i=0; i<R; i+=kMaxT) {
                const int count=std::min(kMaxT,R-i);
                auto a=ia;
                a.out_ids=ids_+i*kTopK;
                a.out_n=idn_+i;
                a.cand_ids=cand_+i*kMaxCandBlocks;
                a.cand_n=cand_n_+i;
                // Keep one extra block beyond all visible rows so a compact
                // level-two list takes exactly the original all-blocks test.
                int max_rows=0;
                for (int j=0; j<count; ++j)
                    max_rows=std::max(max_rows,int((seg[i+j]->staged_pos_+1)/ratio));
                a.n_comp=std::min(a.n_comp,((max_rows+7)/8+1)*8);
                index_writers(a,tile_for(i,count),qr_+(size_t)i*kAttnQRank,x+(size_t)i*kAttnEmbd,
                              qpos+i,count,iws_,br_[1]);
            }
            if (core::tp_busy::wide_check && !(checked_index_[il]&(1u<<R))) {
                const auto snapshot = [&](std::vector<int32_t>& dst) {
                    if (cudaStreamSynchronize(br_[1])!=cudaSuccess) return false;
                    const auto add = [&](const int32_t* src, int count) {
                        auto at=dst.size();
                        dst.resize(at+count);
                        return cudaMemcpy(dst.data()+at,src,count*sizeof(int32_t),cudaMemcpyDeviceToHost)==cudaSuccess;
                    };
                    return add(ids_,R*kTopK) && add(idn_,R) && (ia.mode!=IndexMode::Level1 ||
                           (add(cand_,R*kMaxCandBlocks) && add(cand_n_,R)));
                };
                std::vector<int32_t> got,ref;
                if (!snapshot(got)) return failed("writer selection snapshot");
                serial();
                if (!snapshot(ref)) return failed("serial selection snapshot");
                if (got!=ref) { err="grouped index differs from single-session ranking"; return false; }
                checked_index_[il]|=1u<<R;
                basalt::log::info("basalt deepseek41","TP index exact %d layer %d values %zu",R,il,got.size());
            }
        }
    }
    if (m_.tp_heads()) {
        // The two Q-B matrices consume the same normalized latent after the branch join.
    } else if (touched(il, At::Qb)) {   // and before the heads' rotation
        kernels::native_mmvq(qb->type, qb->ptr, xq2_, q_, kAttnQRank, kAttnHeads * kAttnHeadDim, R, stream);
        adapt(il, {{At::Qb, q_}}, qr_, R, 0, stream);
        rope_rows(q_, R * kAttnHeads, kAttnHeadDim, kAttnHeads, qpos, rope_[kind], false, stream);
    } else {
        q_heads(qw, R, qpos, rope_[kind], xq2_, q_, stream);
    }
    if (!after(br_[0], ms, br_ev_[4]) || ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])))
        return failed("attention branch");
    const int sel = ratio ? kTopK : 0;
    if (n_segs == 1 && !m_.tp_heads()) {
        const int32_t* dp = dpos(0);
        MqaArgs a;
        a.n_tokens = nr[0];
        a.q = q_;
        a.win = seg[0]->ring_[il];
        a.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = dp + kMaxT;
        a.win_n = dp + 2 * kMaxT;
        if (ratio) {
            a.comp = seg[0]->comp_kv_[kv_source(il)];
            a.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            a.sel = ids_;
            a.n_sel = sel;
            a.comp_limit = dp + 3 * kMaxT;
        }
        a.sinks = (const float*) sk->ptr;
        a.pos = dp;
        a.rope = rope_[kind];
        a.xq_out = xq_;
        sparse_mqa(a, mws_, stream);
    } else {
        MqaBatchArgs ba;
        ba.n_rows = R;
        ba.n_segs = n_segs;
        ba.pos_stride = kMaxT;
        ba.win_cap = kWindowSlots;
        ba.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        ba.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
        ba.n_sel = sel;
        ba.q = q_;
        ba.sel = ratio ? ids_ : nullptr;
        ba.sinks = (const float*) sk->ptr;
        ba.qpos = qpos;
        ba.rope = rope_[kind];
        ba.xq_out = xq_;
        const int kv_src = ratio ? kv_source(il) : -1;
        for (int i = 0; i < n_segs; ++i) {
            ba.seg[i].win = seg[i]->ring_[il];
            ba.seg[i].comp = ratio ? seg[i]->comp_kv_[kv_src] : nullptr;
            ba.seg[i].dpos = dpos(i);
            for (int t = 0; t < nr[i]; ++t) {
                ba.row_seg[row0[i] + t] = (uint8_t) i;
                ba.row_local[row0[i] + t] = (uint8_t) t;
            }
        }
        if (auto* heads=m_.tp_heads()) {
            // An eligible TP window runs layers 0..39 in order. Until
            // either source changes, the same segment rows see exactly the
            // preceding layer's selected IDs, KV and visibility limits.
            // Always reload at a source layer, including the first in a
            // new window. The sliding ring itself changes at every layer.
            const bool same=(n_segs==2 || (writer_index&4)) && m_.tp_routes() && il>0 && ratio && !indexing && !compressing &&
                index_source(il)>=0 && index_source(il)==index_source(il-1) && ks>=0 && kv_source(il-1)==ks &&
                g_.compress_ratio[(size_t)il-1]==ratio;
            return heads->decode(il,ba,xq2_,out,stream,err,same,batch_index,batch_compress);
        }
        sparse_mqa_batch(ba, kMaxT, mws_, stream);
    }

    AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
    if (m_.tensor_pair()) {
        attn_groups_q8(xq_, ow, R, oa_, stream);
        return m_.tp_project(il, false, false, oa_, out, R, stream, err);
    }
    attn_out_q8(xq_, ow, R, xq_, oa_, out, stream);
    adapt(il, {{At::Out, out}}, oa_, R, 0, stream);
    adapt(il, {{At::OutAfter, out}}, out, R, 0, stream);
    return true;
}

/// Small pinned expert staging buffers for this card, separated so split loads can allocate every card's staging
/// before any card's ExpertTier pins host RAM.
bool KernelOps::ensure_staging(std::string& err) {
    core::OnDevice here(dev_);
    const int rows = m_.batch_rows();
    const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    if (!sc_->experts) {   // the card's expert staging, once for every session
        CardScratch& c = *sc_;
        const Staging st = staging();
        c.has_exl3 = st.exl3;
        c.has_gguf = st.gguf;
        c.has_v8 = st.v8;
        c.share_g.assign((size_t) g_.n_layers * (kMaxK + 1), nullptr);
        if ((c.has_gguf && !c.alloc(&c.ex_xq, st.xq)) || (c.has_exl3 && !c.alloc(&c.ex_xf32, st.xf32)) || !c.alloc(&c.ex_scr, st.scr) ||
            !c.alloc((void**) &c.ex_rows, st.rows) || !c.alloc(&c.ex_plan, st.plan) || !c.alloc(&c.ex_plan2, st.plan))
            return oom(err);
        // the hits plan of a token and the CPU's rows are mapped host memory read by kernels (a captured launch reads
        // the plan at replay): no copy-engine job queues behind the promotion copies, and the host sync at the top of
        // each layer orders their reuse; the other plans travel in a kernel's parameters
        if (!c.host((void**) &c.h_plan, sizeof(ExpertPlan), kMapped) || !c.host((void**) &c.h_ids, kLookupK * 4, kMapped) ||
            !c.host((void**) &c.h_join, 64, kMapped) || cudaHostGetDevicePointer((void**) &c.d_join, c.h_join, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&c.d_plan_host, c.h_plan, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &c.d_ids_host, c.h_ids, 0) != cudaSuccess) {
            err = "deepseek41: cannot allocate the pinned expert staging";
            return false;
        }
        for (int k = 0; k < kLookupK; ++k) c.h_ids[k] = kIdPending;
        *c.h_join = 0;
        const size_t join_off = ((size_t) routed * g_.n_embd * 4 + 255) & ~(size_t) 255;
        c.d_peer_join = (uint32_t*) ((uint8_t*) c.ex_rows + join_off);
        if (cudaMemset(c.d_peer_join, 0, 64) != cudaSuccess) {
            err = "deepseek41: cannot zero peer join word";
            return false;
        }
        c.experts = true;
    }
    ex_xq_ = sc_->ex_xq;
    ex_xf32_ = sc_->ex_xf32;
    ex_scr_ = sc_->ex_scr;
    ex_rows_ = sc_->ex_rows;
    ex_plan_ = sc_->ex_plan;
    ex_plan2_ = sc_->ex_plan2;
    h_plan_ = sc_->h_plan;
    d_plan_host_ = sc_->d_plan_host;
    h_ids_ = sc_->h_ids;
    d_ids_host_ = sc_->d_ids_host;
    h_join_ = sc_->h_join;
    d_join_ = sc_->d_join;
    d_peer_join_ = sc_->d_peer_join;
    DsModel::SharedTier& shared = m_.shared_tier(card_);
    if ((!shared.h_x && cudaHostAlloc((void**) &shared.h_x, (size_t) rows * g_.n_embd * 4, kMapped) != cudaSuccess) ||
        (!shared.h_rows && cudaHostAlloc((void**) &shared.h_rows, (size_t) routed * g_.n_embd * 4, kMapped) != cudaSuccess)) {
        (void) cudaGetLastError();
        err = "deepseek41: cannot allocate the pinned expert staging";
        return false;
    }
    h_x_ = shared.h_x;
    h_rows_ = shared.h_rows;
    if (cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "deepseek41: cannot map the expert rows";
        return false;
    }
    return true;
}

/// The expert staging and the card's tier, built on first use.
bool KernelOps::ensure_tier(std::string& err) {
    if (tier_) return true;
    if (!ensure_staging(err)) return false;
    core::OnDevice here(dev_);
    const int rows = m_.batch_rows();
    const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
    DsModel::SharedTier& shared = m_.shared_tier(card_);
    if (shared.tier) {   // another session opened this card's tier: the sessions run one at a time over the same rows
        tier_ = shared.tier;
        return true;
    }
    core::PeerExperts::set_capacity((int64_t) routed);   // a batch window's entries on a second card
    auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card_));
    const core::ExpertTier::Reserve r = tier_reserve();
    // the tier is opened once, in the start's plan, which reads its experts in the start's pass
    core::LoadPlan* reads = m_.planning();
    if (reads == nullptr) {
        err = "deepseek41: the expert tier opens only while the model starts";
        return false;
    }
    if (!t->open(r, h_rows_, *reads, err)) return false;
    for (const auto& peer : t->peers()) {
        if (peer && peer->enable_p2p_output(dev_, ex_rows_, d_peer_join_)) {
            basalt::log::info("basalt deepseek41", "peer GPU %d: direct P2P expert output scatter enabled", peer->device());
        }
    }
    tier_ = t;
    shared.tier = std::move(t);
    return true;
}

// Kernels write the mapped activation and ids: no copy-engine job queues behind the copies of experts.
void KernelOps::stage_rows(int T, const float* x, void* stream) {
    if (m_.fp16_experts()) {
        fp16_stage(x,d_x_host_,ex_xq_,T*g_.n_embd,stream);
        return;
    }
    if (ex_xq_ && !ex_xf32_) {
        stage_rows_q8_1(x, d_x_host_, ex_xq_, T, g_.n_embd, stream);
        return;
    }
    copy_rows(x, d_x_host_, T * g_.n_embd, stream);
    if (ex_xq_) kernels::quantize_q8_1_rows(x, T, g_.n_embd, ex_xq_, stream);
    if (ex_xf32_) kernels::exl3_copy_rows(x, (float*) ex_xf32_, (int64_t) T * g_.n_embd, stream);
}

bool KernelOps::routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                    std::string& err) {
    if (!ensure_tier(err)) return false;
    stage_rows(1, x, stream);
    stage_ids(1, ids, stream);
    return routed_experts_staged(il, x, ids, w, out, stream, err);
}

bool KernelOps::routed_experts_staged(int il, const float*, const int32_t*, const float* w, float* out, void* stream,
                           std::string& err) {
    return routed_run(il, w, out, nullptr, stream, err);
}

bool KernelOps::routed_and_shared_staged(int il, const float*, const int32_t*, const float* w, float* out, float* shared_out,
                              void* stream, std::string& err) {
    return routed_run(il, w, out, shared_out, stream, err);
}

}  // namespace basalt::models::deepseek41
