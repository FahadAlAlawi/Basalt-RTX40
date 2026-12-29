#include "models/deepseek41/tp_routes.hpp"

namespace basalt::models::deepseek41 {

int TpRoutes::seed(int il,const int* count,unsigned char* fill,int rows) {
    int width=a[0].width(il);
    const int peer=a[1].width(il);
    if (!a[0].mapped(il) || !adaptive || prefetch || a[0].extended || placement==4) return 0;
    int hot[N],n=0,changed=0;
    for (int i=0;i<N;++i) if (count[profile[il][i]]) hot[n++]=profile[il][i];
    std::stable_sort(hot,hot+n,[&](int e,int b){return count[e]>count[b];});
    // A used peer-only slot needs just its missing owner half. An
    // unused one can house a fully cold expert without a peer move.
    int next=0;
    while (width<a[0].mapped(il)) {
        const int v=id[il][width];
        if (count[v]) fill[v]=1;
        else {
            while (next<n && index[il][hot[next]]<peer) ++next;
            if (next==n) break;
            const int e=hot[next++];
            swap_experts(il,e,v);
            fill[e]=3;
        }
        a[0].visible[il]=++width;
        ++changed;
    }
    const int limit=changed+16;
    for (int i=0;i<std::min(width,n) && changed<limit;++i) {
        const int e=hot[i];
        if (index[il][e]<peer) continue;
        int victim=-1;
        for (int j=width-1;j>=0;--j) {
            const int out=id[il][j];
            if (!count[out] && (victim<0 || frequency[il][out]<frequency[il][victim])) victim=out;
        }
        if (victim<0) break;
        fill[e]=3;
        swap_experts(il,e,victim);
        ++changed;
    }
    if (credit_prompt && rows<=256 && placement>=5)
        for (int i=0;i<n;++i) frequency[il][hot[i]]+=std::min(count[hot[i]],4);
    seeded+=changed;
    return changed;
}

bool TpRoutes::exchange(int il,int T,const float* x,const float* w,cudaStream_t st,std::string& err) {
    namespace mq=basalt::prefill::mmq;
    if (incomplete || il<0 || il>=L || T<1 || T>capacity || !x || !w)
        return fail(err,"invalid prompt exchange");
    const kernels::PdlScope scope(false);
    const auto& el=a[0].shape[il].whole;
    if (fp16) fp16_stage(x,nullptr,a[0].xq,T*D,st);
    else mq::quantize(x,nullptr,a[0].xq,el.gu_type,D,D,T,st);
    if (cudaEventRecord(a[0].ready,st)!=cudaSuccess) return fail(err,"prompt fork");
    auto& z=a[1];
    core::OnDevice here(z.dev);
    if (cudaStreamWaitEvent(z.run,a[0].ready)!=cudaSuccess ||
        cudaMemcpyPeerAsync(z.xq,z.dev,a[0].xq,a[0].dev,fp16?(size_t)T*D*2:mq::q8_bytes(T,D),z.run)!=cudaSuccess ||
        cudaMemcpyPeerAsync(z.weights,z.dev,w,a[0].dev,T*K*4,z.run)!=cudaSuccess)
        return fail(err,"prompt exchange");
    return true;
}

bool TpRoutes::prime(int il,int T,std::string& err) {
    if (!prefetch || T<LeadRows) return true;
    if (il<0 || il>=L || T>capacity || incomplete || pending_layer!=-1)
        return fail(err,"invalid prefetch");
    std::fill_n(preview,N,0);
    int choice[Lead], count=0;
    for (bool seen:{true,false}) {
        for (int i=0;i<N && count<Lead;++i) {
            const int e=profile[il][i];
            if (seen_last[il][e]!=seen || a[0].at(il,index[il][e])) continue;
            choice[count]=e;
            preview[e]=++count;
        }
    }
    if (count!=Lead) return fail(err,"insufficient prefetch candidates");
    for (auto& z:a) {
        core::OnDevice here(z.dev);
        const auto& f=z.shape[il];
        if (cudaStreamWaitEvent(z.copy,z.consumed)!=cudaSuccess) return fail(err,"prefetch reuse");
        for (int j=0;j<Lead;j+=B) {
            auto g=f.gather;
            for (int k=0;k<B;++k) {
                g.src[k]=z.source[il][choice[j+k]];
                if (!g.src[k]) return fail(err,"missing prefetch source");
                g.dst[k]=z.ahead+(j+k)*f.shard.bytes;
            }
            if (!z.stage(g,B,transfer)) return fail(err,"prefetch copy");
        }
        if (cudaEventRecord(z.prefetched,z.copy)!=cudaSuccess) return fail(err,"prefetch signal");
    }
    pending_layer=il;
    pending_rows=T;
    predicted+=count;
    return true;
}

bool TpRoutes::prompt(int il,int T,const int* ids,const float* x,const float* w,float* left,float* out,
            cudaStream_t st,std::string& err,bool sent) {
    namespace mq=basalt::prefill::mmq;
    if (a[1].overlay && T>prefillp::kShortChunk) return fail(err,"large prompt overlaps peer cache");
    if (incomplete) return fail(err,"incomplete paired admission");
    if (finishing && il>=Front && !restore_cache(err)) return false;
    if (finishing && il!=finished) return fail(err,"out of order front layer");
    if (a[0].extended && il>=Front) return fail(err,"late layer in prompt cache");
    if (il<0 || il>=L || T<1 || T>capacity) return fail(err,"invalid prompt size");
    const bool primed=pending_layer!=-1;
    if (primed && (pending_layer!=il || pending_rows!=T)) return fail(err,"wrong prefetched layer");
    const kernels::PdlScope scope(false);
    if (sent) {
        if (!ahead(T)) return fail(err,"unexpected early exchange");
        ++early_layers;
        early_rows+=T;
    } else if (!exchange(il,T,x,w,st,err)) return false;
    for (auto& rank:a) {
        core::OnDevice here(rank.dev);
        if (cudaEventSynchronize(rank.uploaded)!=cudaSuccess) return fail(err,"order reuse");
    }
    int count[N]{},start[N]{},next[N]{},used[N],nu=0,sum=0,fetches=0,remote_fetches=0;
    for (int i=0;i<T*K;++i) {
        if (ids[i]<0 || ids[i]>=N) return fail(err,"bad prompt expert");
        ++count[ids[i]];
    }
    unsigned char fill[N]{};
    if (seed_prompt && T<=1024 && seed(il,count,fill,T)) incomplete=true;
    for (int i=0;i<N;++i) {
        const int e=adaptive?profile[il][i]:id[il][i];
        if (!count[e]) continue;
        if (count[e]>capacity) return fail(err,"invalid routing multiplicity");
        used[nu++]=e; next[e]=start[e]=sum; sum+=count[e];
        if ((fill[e]&1) || !a[0].prompt_at(il,index[il][e])) ++fetches;
        if ((fill[e]&2) || !a[1].prompt_at(il,index[il][e])) ++remote_fetches;
    }
    int taken=0;
    if (primed) {
        for (int e=0;e<N;++e) {
            seen_last[il][e]=count[e]>0;
            if (preview[e] && count[e]) {
                if (a[0].at(il,index[il][e])) return fail(err,"placement changed during prefetch");
                ++taken;
            }
        }
        reused+=taken;
    }
    cold+=fetches;
    prompt_rows+=sum;
    static const bool trace=std::getenv("BASALT_DS41_TRACE")!=nullptr;
    if (trace) {
        basalt::log::info("basalt deepseek41","TP feed %d rows %d entries %d experts %d cold %d bytes %zu %zu",
                          il,T,sum,nu,fetches,fetches*a[0].shape[il].shard.bytes,remote_fetches*a[1].shape[il].shard.bytes);
        if (asymmetric) basalt::log::info("basalt deepseek41","TP peer cold %d rows %d loads %d",il,T,remote_fetches);
        if (primed) basalt::log::info("basalt deepseek41","TP prefetch %d rows %d issued %d used %d extra bytes %zu %zu",
                         il,T,Lead,taken,(Lead-taken)*a[0].shape[il].shard.bytes,(Lead-taken)*a[1].shape[il].shard.bytes);
        if (transfer==3)
            basalt::log::info("basalt deepseek41","TP extra down %d bytes %zu %zu",il,
                              (size_t)fetches*D*a[1].shape[il].shard.d_row,
                              (size_t)fetches*D*a[0].shape[il].shard.d_row);
    }
    for (int i=0;i<T*K;++i) {
        const int j=next[ids[i]]++;
        order->tok[j]=i/K; order->dst[j]=i;
    }
    // Short reads are link-bound. Give the larger upload a head start.
    const size_t loads[2]={fetches*a[0].shape[il].shard.bytes,remote_fetches*a[1].shape[il].shard.bytes};
    const int heavy_rank=loads[0]>loads[1]?0:1;
    const int light=1-heavy_rank;
    // The second link can upload and compute part of one group
    // for the busier link. Keep both original shard cuts and the exact
    // grid (including empty experts), so Stream-K fixes up the same tiles.
    int extra_group=-1,moved=0,cost=0;
    bool lent[N]{};
    int reordered=sum;
    if (lend_cold && T<=1024 && T*K<=capacity && transfer==2 && !primed && !a[0].extended && !a[1].extended) {
        const size_t bytes=a[heavy_rank].shape[il].shard.bytes;
        const int limit=std::min({B,int(a[light].bank_bytes/bytes),
            int((loads[heavy_rank]-loads[light]+bytes)/(2*bytes))});
        for (int j=0;limit>=3 && j<nu;j+=B) {
            int rows=0;
            const int end=std::min(nu,j+B);
            // Never migrate a cache fill or dereference the other
            // rank's local VMM. Prefer fewer remote FP32 output rows.
            int candidates[B],size=0;
            for (int k=j;k<end;++k) {
                const int e=used[k];
                if (!a[heavy_rank].at(il,index[il][e]) && !fill[e]) candidates[size++]=k;
            }
            if (size<3) continue;
            std::sort(candidates,candidates+size,[&](int u,int v){
                return count[used[u]]!=count[used[v]]?count[used[u]]<count[used[v]]:u<v;
            });
            const int take=std::min(size,limit);
            for (int k=0;k<take;++k) rows+=count[used[candidates[k]]];
            const int value=take*128-rows;
            if (value>cost) {
                cost=value; extra_group=j; moved=take;
                std::fill_n(lent,nu,false);
                for (int k=0;k<take;++k) lent[candidates[k]]=true;
            }
        }
        if (moved) {
            // The receiver needs its ordinary order as well as the lent
            // entries. Both lists fit after T*K in the 16K workspace.
            int at=sum;
            for (bool remote:{true,false}) {
                if (!remote) reordered=at;
                for (int j=extra_group;j<std::min(nu,extra_group+B);++j) if (lent[j]==remote) {
                    const int e=used[j];
                    std::copy_n(order->tok+start[e],count[e],order->tok+at);
                    std::copy_n(order->dst+start[e],count[e],order->dst+at);
                    at+=count[e];
                }
            }
            sum=at;
        }
    }
    if (trace && lend_cold && T<=1024) {
        const size_t sent=moved*a[heavy_rank].shape[il].shard.bytes;
        basalt::log::info("basalt deepseek41","TP links %d rows %d from %d shards %d bytes %zu",
                          il,T,heavy_rank,moved,sent);
    }
    const int first=moved?light:heavy_first && T<=1024?heavy_rank:1;
    owner_first+=first==0;
    for (int r:{first,1-first}) {
        auto& z=a[r];
        core::OnDevice here(z.dev);
        auto s=r?z.run:st;
        if (cudaMemcpyAsync(z.order->tok,order->tok,sum*4,cudaMemcpyHostToDevice,s)!=cudaSuccess ||
            cudaMemcpyAsync(z.order->dst,order->dst,sum*4,cudaMemcpyHostToDevice,s)!=cudaSuccess ||
            cudaEventRecord(z.uploaded,s)!=cudaSuccess) return fail(err,"prompt indices");
        bool wait_prefetch=primed;
        int turn=0;
        bool assist=moved && r==light;
        for (int next_group=0;next_group<nu;) {
            const int dst_rank=assist?heavy_rank:r;
            auto& owner=a[dst_rank];
            const auto& f=owner.shape[il];
            const auto& b=f.shard;
            int j=assist?extra_group:next_group;
            int q=0,n=0,peak=0,fetch=0;
            int bounds[B+1]{};
            const int buf=turn&1, offset=assist?T*K:dst_rank==heavy_rank && j==extra_group?reordered:start[used[j]];
            auto g=f.gather;
            const uint8_t *gu[B],*down[B];
            bool use_prefetch=false;
            while (q<B && j<nu && n+count[used[j]]<=capacity) {
                const int e=used[j++];
                peak=std::max(peak,count[e]);
                if (moved && dst_rank==heavy_rank && lent[j-1]!=assist) {
                    gu[q]=z.bank[buf]; down[q]=gu[q]+b.down_off;
                    bounds[++q]=n;
                    continue;
                }
                auto* p=owner.prompt_at(il,index[il][e]);
                if (primed && preview[e]) {
                    p=z.ahead+(preview[e]-1)*b.bytes;
                    use_prefetch=true;
                }
                if (!p || (fill[e]&(1<<dst_rank))) {
                    if (!p) p=z.claim(il,index[il][e]);
                    if (!p) p=z.bank[buf]+fetch*b.bytes;
                    g.src[fetch]=z.source[il][e]; g.dst[fetch++]=p;
                }
                gu[q]=p; down[q]=p+b.down_off;
                n+=count[e]; bounds[++q]=n;
            }
            if (!assist) next_group=j;
            if (!n) {
                if (assist) return fail(err,"empty lent group");
                continue;
            }
            if (fetch) {
                if (cudaStreamWaitEvent(z.copy,z.used[buf])!=cudaSuccess) return fail(err,"bank reuse");
                if (!z.stage(g,fetch,transfer)) return fail(err,"cold shard upload");
                if (cudaEventRecord(z.filled[buf],z.copy)!=cudaSuccess) return fail(err,"bank fill");
                ++turn;
            }
            put_words(gu,z.plan,2*q,s);
            put_words(down,z.plan+2*q,2*q,s);
            put_words(bounds,z.plan+4*q,q+1,s);
            if (!fp16) mq::gather_q8(z.xq,T,z.order->tok+offset,z.input,n,D,s);
            if (use_prefetch && wait_prefetch) {
                if (cudaStreamWaitEvent(s,z.prefetched)!=cudaSuccess) return fail(err,"prefetch wait");
                wait_prefetch=false;
            }
            if (fetch && cudaStreamWaitEvent(s,z.filled[buf])!=cudaSuccess) return fail(err,"bank wait");
            if (fp16) {
                const auto product=n>=12*q?fp16_prompt:fp16_group;
                product(b,clamp[il],(const unsigned long long*)z.plan,z.plan+4*q,
                        z.order->dst+offset,z.order->tok+offset,q,n,z.xq,z.gu,z.mid,dst_rank?owner.rows:left,s);
            } else {
                mq::Product p;
                p.type=b.gu_type; p.n=q; p.w_rows=p.ld_dst=2*b.n_ff; p.w_cols=D;
                p.w_ptrs=(const void* const*)z.plan; p.expert_bytes=b.bytes;
                p.xq=z.input; p.ids=z.identity; p.bounds=z.plan+4*q;
                p.total_rows=n; p.max_rows=peak; p.dst=z.gu;
                z.mmq->run(p,s);
                mq::swiglu_clamped_quantize(z.gu,nullptr,z.mid,b.d_type,n,b.n_ff,clamp[il],s);
                p.type=b.d_type; p.w_rows=p.ld_dst=D; p.w_cols=b.n_ff;
                p.w_ptrs=(const void* const*)(z.plan+2*q);
                p.xq=z.mid; p.ids=z.order->dst+offset; p.dst=dst_rank?owner.rows:left;
                z.mmq->run(p,s);
            }
            if (assist) {
                if (cudaEventRecord(z.released,s)!=cudaSuccess) return fail(err,"lent shard ready");
                lent_shards+=moved;
                lent_rows+=n;
                assist=false;
            }
            // An all-resident group touches neither bank. Do not make
            // cold copies wait for its products before reusing a bank.
            if (fetch && cudaEventRecord(z.used[buf],s)!=cudaSuccess) return fail(err,"bank signal");
        }
        if (primed && cudaEventRecord(z.consumed,s)!=cudaSuccess) return fail(err,"prefetch consumed");
        if (moved && r==heavy_rank && cudaStreamWaitEvent(s,a[light].released)!=cudaSuccess)
            return fail(err,"lent shard wait");
        // Publish the remote sum directly into the owner's peer-visible
        // buffer. Its event still precedes the primary's FP32 addition.
        float* dst=r?(direct_return?a[0].partial:z.partial):out;
        weighted_sum_tokens(r?z.rows:left,z.identity,r?z.weights:w,T,K,D,dst,s);
        if (r && !direct_return && cudaMemcpyPeerAsync(a[0].partial,a[0].dev,z.partial,z.dev,(size_t)T*D*4,s)!=cudaSuccess)
            return fail(err,"prompt partial");
        if (r && cudaEventRecord(z.ready,s)!=cudaSuccess) return fail(err,"prompt signal");
        if (finishing) {
            const size_t limit=il+1==Front?z.page_bytes:z.extra_offset(il+1);
            if (cudaEventRecord(z.released,s)!=cudaSuccess || cudaStreamWaitEvent(z.copy,z.released)!=cudaSuccess)
                return fail(err,"release borrowed weights");
            if (!refill(z,limit,err)) return false;
        }
    }
    if (finishing) ++finished;
    if (cudaStreamWaitEvent(st,a[1].ready)!=cudaSuccess) return fail(err,"prompt join");
    kernels::add_inplace(out,a[0].partial,(int64_t)T*D,st);
    pending_layer=-1;
    if (cudaGetLastError()!=cudaSuccess) return fail(err,"prompt reduction");
    incomplete=false;
    return true;
}

}  // namespace basalt::models::deepseek41
