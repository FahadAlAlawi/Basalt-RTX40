// DeepSeek 1214 native routed experts. The RAM tier owns the sole complete
// copy. Decode requires a pair of shards or the original CPU expert. Prompt
// products can also use a longer prefix of local shards on the peer.
#pragma once
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/trial_plan.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace basalt::models::deepseek41 {

class TpRoutes {
    friend struct RouteProbe;
    using Layout=kernels::NativeExpertLayout;
    using Tier=core::ExpertTier;
    static constexpr int L=40, N=384, K=6, D=5120, F=2304, Max=16384;
    static constexpr int B=TpGather::Count, Page=4, MaxCache=96;
    static constexpr int Tail=40, MaxMapped=MaxCache+Tail;
    static constexpr int Front=20;
    static constexpr int Lead=2*B, LeadRows=8192;
    static constexpr size_t MiB=1ull<<20;
    struct Shape {
        Layout whole{}, shard{};
        TpGather gather{};
        size_t offset=0;
        int lanes=Page;
    };
    // Move two slots from layers with consistently short CPU joins to
    // layers with the longest joins in the four 1214 decode traces. Both
    // ranks use the same order, with 160 logical experts per page as before.
    static constexpr int lanes(int il) {
        switch (il) {
        case 0: case 1: case 15: case 19: case 23:
        case 35: case 36: case 37: case 39: return 6;
        case 6: case 8: case 14: case 25: case 26:
        case 28: case 29: case 30: case 31: return 2;
        default: return Page;
        }
    }
    // 1214: a one-slot change per page keeps the working sets of the
    // smaller layers intact. Keep the same 160 logical pairs per page.
    static constexpr int spread_lanes(int il) {
        switch (il) {
        case 0: case 1: case 3: case 4: case 13: case 15:
        case 19: case 23: case 36: case 37: case 38: case 39: return 5;
        case 6: case 8: case 9: case 10: case 16: case 20:
        case 21: case 24: case 25: case 26: case 28: case 31: return 3;
        default: return Page;
        }
    }
    // Exchange complete low/high shards. Never move the 1280/1024 cut
    // through a quant block, or read the other device's VMM allocation.
    static constexpr bool exchange_sides(int il) {
        return il>=24 && !(il&1);
    }
    // Long reads use only the first twenty layers for most chunks. Keep
    // eight slots per page there on the owner, nine on the peer except
    // at the least populated layer. Decode uses the original page layout.
    static constexpr int alias_lanes(int il,int rank) {
        return 8+(rank && il!=14)-spread_lanes(il);
    }
    struct Order {
        int tok[Max*K], dst[Max*K];
    };
    struct Rank {
        int dev=-1;
        Shape shape[L]{};
        const uint8_t* source[L][N]{};
        // Only the local rank reads its weight shards. A peer-visible cudaMalloc
        // for these pages can exhaust the peer mapping before the prompt fits.
        // Keep stable addresses and map physical storage for the live prefix.
        size_t page_bytes=0, stride=0;
        uint8_t* base=nullptr;
        std::vector<unsigned long long> pages;
        cudaStream_t copy=nullptr, run=nullptr;
        cudaEvent_t ready=nullptr, uploaded=nullptr, filled[2]{}, used[2]{};
        // A separate, device-local buffer lets both ordinary banks keep
        // streaming misses when a prediction was wrong.
        cudaEvent_t prefetched=nullptr, consumed=nullptr;
        uint8_t* ahead=nullptr;
        uint64_t ahead_bytes=0;
        unsigned long long ahead_handle=0;
        std::vector<void*> buffers;
        uint8_t* bank[2]{};
        size_t bank_bytes=0;
        uint8_t* spare[L][N]{};
        bool extended=false;
        int restored=Front;
        cudaEvent_t released=nullptr;
        int used_extra[Front]{};
        int alias[Front]{};
        size_t alias_offset[Front+1]{};
        int extra_slots(int il) const {
            return alias[il]?alias[il]*(int)pages.size():width(il);
        }
        size_t extra_offset(int il) const {
            return shape[Front].offset+(alias[0]?alias_offset[il]:shape[il].offset);
        }
        // Only a decode extension on rank 0 may have mapped but unfilled
        // slots. Neither a lookup nor a prompt can see those destinations.
        bool filling=false;
        int visible[L]{};
        int mapped(int il) const { return shape[il].lanes*(int)pages.size(); }
        int width(int il) const { return filling?visible[il]:mapped(il); }
        // A second set of complete shards for each active layer in a page.
        // The corresponding late-layer weights are untouched in pinned RAM.
        uint8_t* claim(int il,int slot) {
            if (!extended || il>=Front || used_extra[il]>=extra_slots(il)) return nullptr;
            const int i=used_extra[il]++;
            const auto& f=shape[il];
            const int n=alias[il]?alias[il]:f.lanes;
            return spare[il][slot]=base+(i/n)*stride+extra_offset(il)+(i%n)*f.shard.bytes;
        }
        uint8_t* down_stage=nullptr;
        Order* order=nullptr;
        void *xq=nullptr, *input=nullptr, *mid=nullptr, *scratch=nullptr;
        float *gu=nullptr, *rows=nullptr, *partial=nullptr, *weights=nullptr;
        int *identity=nullptr, *plan=nullptr;
        std::unique_ptr<prefill::mmq::Context> mmq;

        template<class T> bool alloc(T*& out,size_t bytes) {
            void* p=nullptr;
            if (cudaMalloc(&p,bytes)!=cudaSuccess) return false;
            out=static_cast<T*>(p);
            buffers.push_back(p);
            return true;
        }
        bool grow() {
            if (!base || pages.size()>=MaxMapped/Page) return false;
            const auto h=core::vmm::map(base+pages.size()*stride,stride);
            if (!h) return false;
            pages.push_back(h);
            return true;
        }
        bool trim(size_t count) {
            while (pages.size()>count) {
                if (!core::vmm::unmap(base+(pages.size()-1)*stride,stride,pages.back())) return false;
                pages.pop_back();
            }
            return true;
        }
        ~Rank() {
            if (dev<0) return;
            core::OnDevice here(dev);
            // The primary rank also uses the caller's stream.
            if (base) {
                cudaDeviceSynchronize();
                if (trim(0)) core::vmm::release_range(base,stride*(MaxMapped/Page));
            }
            if (ahead && (!ahead_handle || core::vmm::unmap(ahead,ahead_bytes,ahead_handle)))
                core::vmm::release_range(ahead,ahead_bytes);
            if (copy) cudaStreamSynchronize(copy);
            if (run) cudaStreamSynchronize(run);
            mmq.reset();
            for (auto e:{ready,uploaded,filled[0],filled[1],used[0],used[1],prefetched,consumed,released}) if (e) cudaEventDestroy(e);
            for (auto s:{copy,run}) if (s) cudaStreamDestroy(s);
            for (auto p:buffers) cudaFree(p);
        }
        // The source is pinned and UVA-mapped. Keep a supplied default stream
        // distinct from the separate queue used for prompt and cache fills.
        bool stage(TpGather g,int n,int mode) { return stage(g,n,mode,copy); }
        bool stage(TpGather g,int n,int mode,cudaStream_t queue) {
            if (mode==0) tp_gather(g,n,queue);
            else if (mode==1) tp_gather_small(g,n,queue);
            else {
                const size_t full=(size_t)D*g.pitch;
                for (int j=0;j<n;++j) {
                    const auto* src=g.src[j];
                    auto* dst=g.dst[j];
                    if (cudaMemcpyAsync(dst,src+g.offset,g.half,cudaMemcpyHostToDevice,queue)!=cudaSuccess ||
                        cudaMemcpyAsync(dst+g.half,src+g.up+g.offset,g.half,cudaMemcpyHostToDevice,queue)!=cudaSuccess)
                        return false;
                    g.dst[j]=dst+2*g.half;
                    if (mode==2) {
                        if (cudaMemcpy2DAsync(g.dst[j],g.width,src+g.down+g.col,g.pitch,g.width,D,
                                              cudaMemcpyHostToDevice,queue)!=cudaSuccess) return false;
                    } else {
                        if (!down_stage || mode!=3) return false;
                        auto* local=down_stage+(size_t)j*full;
                        if (cudaMemcpyAsync(local,src+g.down,full,cudaMemcpyHostToDevice,queue)!=cudaSuccess) return false;
                        g.src[j]=local;
                    }
                }
                if (mode==3) {
                    // Down rows are short and strided. Transfer them in one
                    // contiguous DMA per expert, then compact on the device.
                    // One scratch slab suffices: all copies use the same stream.
                    g.half=g.down=0;
                    tp_gather(g,n,queue);
                }
            }
            return cudaGetLastError()==cudaSuccess;
        }
        bool init(int device,int r,const Pack& pack,int cap,bool slab,bool prefetch=false,bool weighted=false,bool spread=false) {
            namespace mq=basalt::prefill::mmq;
            dev=device;
            core::OnDevice here(dev);
            mmq=std::make_unique<mq::Context>();
            size_t largest=0,down_max=0;
            int slots=0;
            for (int il=0;il<L;++il) {
                const auto& e=pack.experts[il];
                if (e.has_per_expert()) return false;
                const int side=r^(spread && exchange_sides(il));
                const int width=((il&1)==side)?1280:1024;
                auto& f=shape[il];
                auto& a=f.whole; auto& b=f.shard;
                a=kernels::native_expert_layout(e.gu_type,e.d_type,D,F);
                b=kernels::native_expert_layout(e.gu_type,e.d_type,D,width);
                if (!kernels::native_expert_supported(e.gu_type,e.d_type,D,width) ||
                    !mq::fits(e.gu_type,2*width) || !mq::fits(e.d_type,D) ||
                    mq::read_past_bytes(e.gu_type,D) || mq::read_past_bytes(e.d_type,width) ||
                    a.bytes!=e.blob_bytes || a.bytes!=a.down_off+D*a.d_row ||
                    b.bytes!=b.down_off+D*b.d_row || b.d_row*F!=a.d_row*width ||
                    b.up_off%16 || b.d_row%2 || a.d_row%2 || b.bytes%256) return false;
                auto& g=f.gather;
                g.up=(int)a.up_off; g.down=(int)a.down_off;
                g.half=(int)b.up_off; g.offset=side?g.up-g.half:0;
                g.pitch=(int)a.d_row; g.width=(int)b.d_row; g.col=side?g.pitch-g.width:0;
                f.lanes=spread?spread_lanes(il):weighted?lanes(il):Page;
                if (f.lanes*(MaxMapped/Page)>N || f.lanes>B) return false;
                slots+=f.lanes;
                f.offset=page_bytes;
                page_bytes+=f.lanes*b.bytes;
                if (spread && il<Front) {
                    alias[il]=alias_lanes(il,r);
                    alias_offset[il+1]=alias_offset[il]+alias[il]*b.bytes;
                }
                largest=std::max(largest,(size_t)b.bytes);
                down_max=std::max(down_max,(size_t)D*a.d_row);
            }
            if (slots!=Page*L || extra_offset(Front)>page_bytes) return false;
            const auto g=core::vmm::supported()?core::vmm::granularity():0;
            if (!g || !page_bytes || g>SIZE_MAX-page_bytes) return false;
            stride=(page_bytes+g-1)/g*g;
            if (stride>SIZE_MAX/(MaxMapped/Page)) return false;
            pages.reserve(MaxMapped/Page);
            base=core::vmm::reserve(stride*(MaxMapped/Page));
            if (!base) return false;
            if (prefetch) {
                ahead_bytes=(Lead*largest+g-1)/g*g;
                ahead=core::vmm::reserve(ahead_bytes);
                if (!ahead || !(ahead_handle=core::vmm::map(ahead,ahead_bytes)) ||
                    cudaEventCreateWithFlags(&prefetched,cudaEventDisableTiming)!=cudaSuccess ||
                    cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming)!=cudaSuccess) return false;
            }
            for (auto ep:{&ready,&uploaded,&filled[0],&filled[1],&used[0],&used[1],&released})
                if (cudaEventCreateWithFlags(ep,cudaEventDisableTiming)!=cudaSuccess) return false;
            if (cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking)!=cudaSuccess ||
                cudaStreamCreateWithFlags(&run,cudaStreamNonBlocking)!=cudaSuccess) return false;
            bank_bytes=B*largest;
            const size_t entries=(size_t)cap*K;
            if (!alloc(order,sizeof(Order)) || !alloc(xq,mq::q8_bytes(cap,D)) ||
                !alloc(input,mq::q8_bytes(cap,D)) || !alloc(mid,mq::q8_bytes(cap,1280)) ||
                !alloc(gu,(size_t)cap*2560*4) || !alloc(identity,entries*4) ||
                !alloc(plan,3072*4) || !alloc(scratch,kernels::native_expert_scratch_bytes(64*K,1280)) ||
                !alloc(partial,(size_t)cap*D*4) || !alloc(weights,entries*4) ||
                !alloc(bank[0],B*largest) || !alloc(bank[1],B*largest) ||
                (slab && !alloc(down_stage,B*down_max)) ||
                (r && !alloc(rows,entries*D*4))) return false;
            mq::iota(identity,entries,run);
            return cudaStreamSynchronize(run)==cudaSuccess;
        }
        uint8_t* destination(int il,int index) const {
            if (index<0 || index>=mapped(il)) return nullptr;
            const auto& f=shape[il];
            return base+(index/f.lanes)*stride+f.offset+(index%f.lanes)*f.shard.bytes;
        }
        uint8_t* at(int il,int index) const {
            return index<width(il)?destination(il,index):nullptr;
        }
        uint8_t* prompt_at(int il,int slot) const {
            if (extended && spare[il][slot]) return spare[il][slot];
            return at(il,slot);
        }
    } a[2];
    int id[L][N]{}, index[L][N]{}, capacity=Max, transfer=0;
    // Keep the launch order fixed even when a slot acquires a new owner.
    int profile[L][N]{};
    unsigned age[L]{}, frequency[L][N]{};
    bool adaptive=false, incomplete=false, early=false;
    bool prefetch=false;
    // Zero means absent. Keep the previous non-empty choices per layer
    // only as a hint; actual router IDs always select every product.
    bool seen_last[L][N]{};
    int preview[N]{}, pending_layer=-1, pending_rows=0;
    int64_t predicted=0, reused=0;
    int64_t promotions=0, early_layers=0, early_rows=0;
    float clamp[L]{};
    Order* order=nullptr;
    int64_t hits=0, misses=0, prompt_rows=0, cold=0;
    uint64_t start_floor=0;
    bool budget=false;
    bool asymmetric=false, decode_pages=false;
    bool early_pages=false;
    bool row_fork=false;
    bool heavy_first=false;
    bool lend_cold=false;
    bool push_rows=false;
    int64_t returned_rows=0;
    int64_t lent_shards=0,lent_rows=0;
    int64_t row_forks=0;
    int64_t owner_first=0;
    int base_pages=0, active_windows=0;
    uint64_t reserve_bytes=0;
    int displaced_slot=-1;
    // When scratch transfers are already budgeted, some can populate
    // permanent slots instead. All destinations are disjoint within a layer.
    struct Replacement { int expert,tail; };
    Replacement extra[6]{};
    int n_extra=0;
    int64_t retained=0,seeded=0;
    unsigned last[L][N]{};
    bool seed_prompt=false;
    bool spread=false,credit_prompt=false;
    bool demand_pages=false;
    bool direct_return=false;
    int scratch_limit=0, load_mode=0;
    unsigned placement=0;
    bool balance_fetch=false;
    bool rare_cpu=false;
    // Private synthetic screen only. Store aggregate expert multiplicities
    // by initial profile rank, never token IDs or activations. Flush after
    // the measurements so the hot loop does no I/O for this replay.
    bool sample=false;
    std::vector<int> samples;
    std::vector<int64_t> spans;
    bool trial_workers=false;
    int profile_rank[L][N]{};
    void sample_layer(int il,int rows,const int* counts,const Tier::Lookup* lk,const int* start) {
        if (!sample || samples.size()>2000000) return;
        samples.push_back(counts?-2:-1);
        samples.push_back(il);
        samples.push_back(rows);
        // Always report the mean width. The per-layer multiplier is fixed
        // for the entire run, including page trims and partial extensions.
        samples.push_back(Page*(int)a[0].pages.size());
        const auto at=samples.size();
        samples.push_back(0);
        if (counts) {
            for (int j=0;j<N;++j) if (int n=counts[profile[il][j]]) samples.push_back(n*512+j);
        } else {
            for (int j=0;j<lk->k;++j) if (!lk->dropped[j])
                samples.push_back((start[j+1]-start[j])*512+profile_rank[il][lk->experts[j]]);
        }
        samples[at]=(int)(samples.size()-at-1);
    }
    int64_t demand=0, cpu_rows=0, cpu_jobs=0, heavy=0;
    int64_t spin_us=0, submit_us=0, join_us=0;
    // Private timing: charge a layer for the following router wait, with
    // no invented wait for the last layer. Compare equal miss counts only.
    int bucket=-1,previous_bucket=-1;
    int64_t previous_us=0,bin_count[6]{},bin_us[6]{};
    int64_t staged=0;
    bool allow_front=false, rolling=false, finishing=false;
    int finished=0;
    prefillp::Dims prompt_dims{};

    static bool fail(std::string& err,const char* reason) {
        err=std::string("deepseek41 TP routes: ")+reason;
        const auto e=cudaGetLastError();
        if (e!=cudaSuccess) err+=": "+std::string(cudaGetErrorString(e));
        return false;
    }
    // The host has the distinct expert IDs for this layer. Never replace
    // one of those hits. In modes 5/6, protect recent ties, and allow
    // already budgeted scratch transfers to stay in the cache.
    bool older(int il,int e,int other) const {
        if (other<0) return true;
        const auto& f=frequency[il];
        return f[e]<f[other] || (placement>=5 && f[e]==f[other] && last[il][e]<last[il][other]);
    }
    void swap_experts(int il,int e,int victim) {
        std::swap(id[il][index[il][victim]],id[il][index[il][e]]);
        std::swap(index[il][victim],index[il][e]);
    }
    // The next empty owner slot already holds a valid half on the peer.
    // Preserve it in the incoming expert's old slot if that too was mapped.
    // The peer performs these moves in order before submitting any uploads.
    int append(int il,int e) {
        auto& z=a[0];
        const int dest=z.visible[il]++,src=index[il][e];
        swap_experts(il,e,id[il][dest]);
        return src!=dest && a[1].at(il,src)?src:-1;
    }
    int candidate(int il,const Tier::Lookup& lk,const int* start=nullptr,int segments=1) {
        n_extra=0;
        displaced_slot=-1;
        const int width=a[0].width(il);
        if (!adaptive || !a[0].mapped(il) || placement==4) return -1;
        auto& f=frequency[il];
        const int mask=placement>=5?(placement==5?15:31):((placement&1)?63:15);
        if ((++age[il]&mask)==0) for (auto& score:f) score>>=1;
        bool live[N]{};
        int incoming=-1,missing=0;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i]) {
            const int e=lk.experts[i], slot=index[il][e];
            ++f[e];
            last[il][e]=age[il];
            if (slot<width) live[slot]=true;
            else {
                // A solo writer can verify several rows. Only two independent
                // segments have the measured CPU/GPU overlap for this policy.
                if (rare_cpu && segments==2 && start) missing+=start[i+1]-start[i];
                if (incoming<0 || f[e]>f[incoming]) incoming=e;
            }
        }
        const unsigned margin=placement>=5 || (placement&2)?1:2;
        if (incoming>=0 && width<a[0].mapped(il)) {
            displaced_slot=append(il,incoming);
            return incoming;
        }
        if (incoming<0 || f[incoming]<margin) return -1;
        // A single cold row can run beside the resident GPU work. Still
        // count the access, and always populate an empty mapped slot first.
        if (missing==1 && f[incoming]<=2) return -1;
        int victim=-1;
        for (int i=width-1;i>=0;--i)
            if (!live[i] && older(il,id[il][i],victim)) victim=id[il][i];
        if (victim<0 || f[incoming]<f[victim]+margin) return -1;
        if (a[1].at(il,index[il][incoming])) displaced_slot=index[il][incoming];
        swap_experts(il,incoming,victim);
        return incoming;
    }
    int retain(int il,Tier::Lookup& lk,const int* start,int fetch) {
        auto& f=frequency[il];
        while (fetch>0) {
            int best=-1,victim=-1;
            for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
                const int e=lk.experts[i];
                if (best<0 || f[e]>f[lk.experts[best]] ||
                    (f[e]==f[lk.experts[best]] && start[i+1]-start[i]>start[best+1]-start[best])) best=i;
            }
            if (best<0) break;
            const int e=lk.experts[best];
            const int width=a[0].width(il);
            if (width<a[0].mapped(il)) {
                extra[n_extra++]={e,append(il,e)};
            } else {
                for (int j=width-1;j>=0;--j) {
                    const int out=id[il][j];
                    if (last[il][out]!=age[il] && older(il,out,victim)) victim=out;
                }
                if (victim<0 || f[e]<=f[victim]) break;
                const int slot=index[il][e];
                extra[n_extra++]={e,a[1].at(il,slot)?slot:-1};
                swap_experts(il,e,victim);
            }
            lk.dev[best]=a[0].at(il,index[il][e]);
            lk.host[best]=nullptr;
            ++promotions; ++retained; --misses; --fetch;
        }
        return fetch;
    }
    // These experts would have been copied from RAM into both banks during
    // this prompt anyway. Use only absent victims and unpaired incoming
    // slots beyond BOTH prefixes. No extra transfer or product reordering.
    int seed(int il,const int* count,unsigned char* fill,int rows) {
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
    // A live replan can keep, release or roll back arbitrary prefixes.
    // Complete any remaining holes before handing the pages to that path.
    bool finish_extension(std::string& err) {
        auto& z=a[0];
        if (!z.filling) return true;
        core::OnDevice here(z.dev);
        for (int il=0;il<L;++il) {
            const int start=z.width(il),width=z.mapped(il);
            for (int j=start;j<width;j+=B) {
                auto g=z.shape[il].gather;
                const int n=std::min(B,width-j);
                for (int k=0;k<n;++k) {
                    g.src[k]=z.source[il][id[il][j+k]];
                    g.dst[k]=z.destination(il,j+k);
                }
                if (!z.stage(g,n,transfer)) { incomplete=true; return fail(err,"finish decode extension"); }
            }
        }
        if (cudaStreamSynchronize(z.copy)!=cudaSuccess) { incomplete=true; return fail(err,"extension fence"); }
        z.filling=false;
        return true;
    }
    // Both ranks keep the same expert permutation. Grow before trimming, so
    // failed allocations can't discard the previous mapping on either rank.
    bool pages(int left,int right,std::string& err,bool restoring=false) {
        const int old[2]={(int)a[0].pages.size(),(int)a[1].pages.size()};
        const int target[2]={left,right};
        if (left<0 || left>(decode_pages?MaxMapped/Page:MaxCache/Page+2*int(spread)) || right<left ||
            right>MaxMapped/Page || right>left+Tail/Page)
            return fail(err,"invalid expert page counts");
        if (!finish_extension(err)) return false;
        bool ok=true;
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            while (ok && (int)x.pages.size()<target[r]) {
                if (!x.grow()) { ok=false; break; }
                for (int il=0;il<L;++il) {
                    const int n=x.shape[il].lanes, start=x.width(il)-n;
                    auto g=x.shape[il].gather;
                    for (int j=0;j<n;++j) {
                        g.src[j]=x.source[il][id[il][start+j]];
                        g.dst[j]=x.at(il,start+j);
                    }
                    tp_gather(g,n,x.copy);
                }
            }
        }
        for (auto& x:a) {
            core::OnDevice here(x.dev);
            if (cudaStreamSynchronize(x.copy)!=cudaSuccess || cudaGetLastError()!=cudaSuccess) ok=false;
        }
        bool released=true;
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            if (!x.trim(ok?target[r]:old[r])) released=false;
        }
        if (!released) {
            if (restoring || !pages(old[0],old[1],err,true)) {
                incomplete=true;
                return fail(err,"expert cache rollback failed");
            }
        }
        if (!released || !ok) return fail(err,"paired cache resize failed");
        return true;
    }
public:
    ~TpRoutes() {
        for (size_t k=0;k<spans.size();k+=3)
            std::fprintf(stderr,"TP span %lld %lld %lld\n",(long long)spans[k],
                         (long long)spans[k+1],(long long)spans[k+2]);
        for (size_t k=0;k<samples.size();) {
            const size_t end=k+5+samples[k+4];
            std::fprintf(stderr,"TP replay");
            while (k<end) std::fprintf(stderr," %d",samples[k++]);
            std::fputc('\n',stderr);
        }
        if (order) {
            for (auto& x:a) if (x.uploaded) {
                core::OnDevice here(x.dev);
                cudaEventSynchronize(x.uploaded);
            }
            cudaFreeHost(order);
        }
        basalt::log::info("basalt deepseek41","TP routed prompt entries %lld cold experts %lld decode hits %lld RAM %lld",
                          (long long)prompt_rows,(long long)cold,(long long)hits,(long long)misses);
        if (adaptive) basalt::log::info("basalt deepseek41","TP paired admissions %lld",(long long)promotions);
        if (retained || seeded) basalt::log::info("basalt pilot","TP retained %lld seeded %lld",
                (long long)retained,(long long)seeded);
        if (row_fork) basalt::log::info("basalt pilot","TP row forks %lld",(long long)row_forks);
        if (heavy_first) basalt::log::info("basalt pilot","TP owner first %lld",(long long)owner_first);
        if (lend_cold) basalt::log::info("basalt pilot","TP lent shards %lld rows %lld",(long long)lent_shards,(long long)lent_rows);
        if (push_rows) basalt::log::info("basalt pilot","TP returned rows %lld",(long long)returned_rows);
        if (scratch_limit) basalt::log::info("basalt pilot","TP decode scratch %d staged %lld",scratch_limit,(long long)staged);
        if (early) basalt::log::info("basalt deepseek41","TP early exchange layers %lld rows %lld",
                                      (long long)early_layers,(long long)early_rows);
        if (prefetch) basalt::log::info("basalt deepseek41","TP prefetch total %lld used %lld mapped %llu %llu",
                    (long long)predicted,(long long)reused,(unsigned long long)a[0].ahead_bytes,
                    (unsigned long long)a[1].ahead_bytes);
    }
    bool init(const Pack& pack,int left,int right,std::string& err,int cap=Max) {
        if (pack.geo.n_expert!=N || pack.geo.n_used!=K || pack.geo.n_ff_exp!=F || pack.geo.n_embd!=D ||
            pack.experts.size()!=L || pack.geo.clamp_exp.size()!=L || cap<64 || cap>Max)
            return fail(err,"unsupported geometry");
        capacity=cap;
        std::copy_n(pack.geo.clamp_exp.data(),L,clamp);
        const char* policy=std::getenv("BASALT_DS41_TP_TRANSFER");
        if (policy) {
            if (*policy<'0' || *policy>'3' || policy[1]) return fail(err,"invalid transfer mode");
            transfer=*policy-'0';
        }
        const auto* adapt=std::getenv("BASALT_DS41_TP_ADAPT");
        adaptive=adapt && std::strcmp(adapt,"1")==0;
        const auto* ahead=std::getenv("BASALT_DS41_TP_EARLY");
        early=ahead && std::strcmp(ahead,"1")==0;
        const auto* lead=std::getenv("BASALT_DS41_TP_PREFETCH");
        prefetch=lead && std::strcmp(lead,"1")==0;
        const auto* push=std::getenv("BASALT_DS41_TP_RETURN");
        direct_return=push && std::strcmp(push,"1")==0;
        if (const auto* value=std::getenv("BASALT_DS41_TP_FETCH")) {
            if (*value<'0' || *value>'6' || value[1]) return fail(err,"invalid decode fetch limit");
            scratch_limit=*value-'0';
        }
        if (const auto* value=std::getenv("BASALT_DS41_TP_LOAD")) {
            if (*value<'0' || *value>'3' || value[1]) return fail(err,"invalid admission schedule");
            load_mode=*value-'0';
        }
        if (const auto* value=std::getenv("BASALT_DS41_TP_PLACEMENT")) {
            if (*value<'0' || *value>'6' || *value=='4' || value[1]) return fail(err,"invalid admission policy");
            placement=*value-'0';
        }
        if (const auto* value=std::getenv("BASALT_DS41_TP_SEED")) seed_prompt=!std::strcmp(value,"1");
        if (const auto* value=std::getenv("BASALT_DS41_TP_DEMAND")) demand_pages=!std::strcmp(value,"1");
        if (const auto* value=std::getenv("BASALT_DS41_TP_BALANCE_FETCH"))
            balance_fetch=!std::strcmp(value,"1");
        if (const auto* value=std::getenv("BASALT_DS41_TP_PAIR_RARE")) rare_cpu=!std::strcmp(value,"1");
        if (rare_cpu && (!adaptive || !balance_fetch || placement<5))
            return fail(err,"rare CPU rows require adaptive retention and balanced transfers");
        if (rare_cpu) basalt::log::info("basalt pilot","TP two writers rare CPU row frequency <= 2");
        if (const auto* value=std::getenv("BASALT_DS41_TP_SAMPLE")) {
            sample=!std::strcmp(value,"1") && std::getenv("BASALT_DS41_POLICY_TEST")!=nullptr;
            if (sample) { samples.reserve(2001024); spans.reserve(3*12000); }
        }
        if (prefetch && (transfer!=2 || !early || !adaptive))
            return fail(err,"prefetch requires pitched DMA, early exchange and adaptive placement");
        const auto* balance=std::getenv("BASALT_DS41_TP_WEIGHTED");
        const bool weighted=balance && std::strcmp(balance,"1")==0;
        if (const auto* value=std::getenv("BASALT_DS41_TP_SPREAD")) spread=!std::strcmp(value,"1");
        if (const auto* value=std::getenv("BASALT_DS41_TP_CREDIT")) credit_prompt=!std::strcmp(value,"1");
        if (spread && weighted) return fail(err,"conflicting page layouts");
        if (const auto* value=std::getenv("BASALT_DS41_TP_EARLY_PAGES")) early_pages=!std::strcmp(value,"1");
        if (const auto* value=std::getenv("BASALT_DS41_TP_ROW_FORK")) row_fork=!std::strcmp(value,"1");
        if (const auto* value=std::getenv("BASALT_DS41_TP_PUSH_ROWS")) push_rows=!std::strcmp(value,"1");
        if (!a[0].init(left,0,pack,cap,transfer==3,prefetch,weighted,spread) ||
            !a[1].init(right,1,pack,cap,transfer==3,prefetch,weighted,spread) ||
            cudaHostAlloc(&order,sizeof(Order),cudaHostAllocPortable)!=cudaSuccess)
            return fail(err,"unsupported native layout, VMM or workspace allocation");
        if (const auto* value=std::getenv("BASALT_DS41_TP_HEAVY_FIRST")) heavy_first=!std::strcmp(value,"1");
        if (const auto* value=std::getenv("BASALT_DS41_TP_LEND")) lend_cold=!std::strcmp(value,"1");
        if (weighted) basalt::log::info("basalt pilot","TP weighted 2/4/6 slots per layer per page");
        if (spread) basalt::log::info("basalt pilot","TP spread 3/4/5 slots per layer per page");
        return true;
    }
    bool attach(Tier& tier,const prefillp::Dims& dims,std::string& err) {
        if (tier.peer()) return fail(err,"whole-expert peer still active");
        const auto* pool=std::getenv("BASALT_DS41_TP_POOL");
        trial_workers=pool && !std::strcmp(pool,"1") && sample;
        if (trial_workers && (!tier.pool() || tier.pool()->workers()!=30 ||
                              tier.pool()->set_active_workers(22)!=22))
            return fail(err,"expected private 30-worker pool");
        const char* fit=std::getenv("BASALT_DS41_TP_BUDGET");
        budget=fit && std::strcmp(fit,"1")==0;
        const char* extra=std::getenv("BASALT_DS41_TP_ASYM");
        asymmetric=extra && std::strcmp(extra,"1")==0;
        const auto* front=std::getenv("BASALT_DS41_TP_FRONT");
        allow_front=front && std::strcmp(front,"1")==0;
        if (allow_front && !asymmetric) return fail(err,"front cache requires asymmetric placement");
        const auto* roll=std::getenv("BASALT_DS41_TP_ROLL");
        rolling=roll && std::strcmp(roll,"1")==0;
        if (rolling && !allow_front) return fail(err,"rolling restore requires front cache");
        const auto* grow=std::getenv("BASALT_DS41_TP_DECODE_PAGES");
        decode_pages=grow && std::strcmp(grow,"1")==0;
        if (decode_pages && !asymmetric) return fail(err,"decode pages require asymmetric placement");
        if (demand_pages && (!decode_pages || !adaptive || !seed_prompt))
            return fail(err,"on-demand pages require adaptive decode and prompt seeding");
        if (asymmetric && (!budget || prefetch || transfer!=2))
            return fail(err,"asymmetric cache requires paired budget, pitched DMA and no prefetch");
        if (budget && (!dims.paired_routes || capacity!=prefillp::kMaxChunk || !dims.native_experts ||
                       dims.stq_dq_bytes || !adaptive || !early))
            return fail(err,"paired budget requires native 16K routes with early exchange and adaptive placement");
        prompt_dims=dims;
        start_floor=tier.free_floor();
        for (int il=0;il<L;++il) {
            bool seen[N]{};
            for (int i=0;i<N;++i) {
                int e=tier.ranked(il,i);
                if (e<0 || e>=N || seen[e]) return fail(err,"invalid ranking");
                seen[e]=true; profile[il][i]=id[il][i]=e; index[il][e]=i;
                profile_rank[il][e]=i;
            }
        }
        for (auto& x:a) {
            core::OnDevice here(x.dev);
            for (int il=0;il<L;++il) for (int e=0;e<N;++e) {
                const uint8_t* host=tier.pinned_blob(il,e);
                cudaPointerAttributes attr{};
                if (!host || cudaPointerGetAttributes(&attr,host)!=cudaSuccess || !attr.devicePointer ||
                    (transfer>=2 && attr.devicePointer!=host))
                    return fail(err,"all 384 expert sources must be CUDA mapped on both ranks");
                x.source[il][e]=static_cast<const uint8_t*>(attr.devicePointer);
            }
        }
        basalt::log::info("basalt deepseek41","TP cold transfer mode %d",transfer);
        return resize(tier,-1,err);
    }
    int64_t slots() const { return (int64_t)a[0].pages.size()*Page*L; }
    // The peer's longer prefix is already populated. During sustained
    // generation map the missing local halves in the idle prompt workspace
    // budget. Drop them before large reads and on KV pressure. The remaining
    // pages retain both their addresses and their current permutation.
    bool trim_decode(std::string& err) {
        active_windows=0;
        if (!decode_pages || (int)a[0].pages.size()<=base_pages) return true;
        if (incomplete || a[0].extended) return fail(err,"busy decode pages");
        for (auto& z:a) {
            core::OnDevice here(z.dev);
            if (cudaDeviceSynchronize()!=cudaSuccess) return fail(err,"drain decode pages");
        }
        core::OnDevice here(a[0].dev);
        if (!a[0].trim(base_pages)) { incomplete=true; return fail(err,"trim decode pages"); }
        a[0].filling=false;
        basalt::log::info("basalt pilot","TP decode trim %d",base_pages);
        return true;
    }
    bool grow_on_read(int64_t pos) const { return early_pages || pos>=prefillp::kShortPrompt; }
    bool prepare_decode(int il,std::string& err,bool short_resident=false,bool continuation=false) {
        if (!restore_cache(err)) return false;
        if (!decode_pages || il!=0 || active_windows>=12) return true;
        if (continuation) {
            if (!demand_pages || !short_resident || placement==4) return true;
            active_windows=12;
        } else if (++active_windows!=12) return true;
        auto& z=a[0];
        core::OnDevice here(z.dev);
        size_t free=0,total=0;
        if (cudaMemGetInfo(&free,&total)!=cudaSuccess) return fail(err,"decode space");
        // Retain room for the short workspace, context growth and rounding
        // even if the decode began without a preceding short read.
        // A retained full short workspace already occupies its bytes. A
        // larger prompt always trims these pages before unbinding it.
        const auto keep=reserve_bytes+768*MiB+(demand_pages && short_resident?0:
            prefillp::chunk_bytes(prompt_dims,prefillp::kShortChunk,prefillp::kShortPrompt));
        if (free<keep+z.stride) return true;
        const int old=(int)z.pages.size();
        const int target=std::min((int)a[1].pages.size(),old+(int)((free-keep)/z.stride));
        if (target<=old) return true;
        const auto begin=std::chrono::steady_clock::now();
        bool ok=true;
        while ((int)z.pages.size()<target) {
            if (!z.grow()) break;
            if (demand_pages) continue;
            for (int l=0;l<L && ok;++l) {
                const int n=z.shape[l].lanes, i=z.width(l)-n;
                auto g=z.shape[l].gather;
                for (int k=0;k<n;++k) {
                    g.src[k]=z.source[l][id[l][i+k]];
                    g.dst[k]=z.at(l,i+k);
                }
                ok=z.stage(g,n,transfer);
            }
            if (!ok) break;
        }
        if (cudaStreamSynchronize(z.copy)!=cudaSuccess || cudaMemGetInfo(&free,&total)!=cudaSuccess ||
            cudaGetLastError()!=cudaSuccess || free<keep) ok=false;
        if (!ok) {
            if (!z.trim(old)) { incomplete=true; return fail(err,"decode rollback"); }
            return fail(err,"decode extension");
        }
        if (demand_pages && (int)z.pages.size()>old) {
            for (int l=0;l<L;++l) z.visible[l]=old*z.shape[l].lanes;
            z.filling=true;
        }
        basalt::log::info("basalt pilot","TP decode pages %d %zu free %zu us %lld",old,z.pages.size(),free,
            (long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count());
        return true;
    }
    // Only the 1214 compressor skip guarantees these pages are idle. The
    // first use populates each extra slot on the ordinary cold-copy stream.
    bool prompt_cache(int layers,int rows,int64_t left,std::string& err) {
        if (incomplete) return fail(err,"incomplete paired cache");
        if (!allow_front) return true;
        if (finishing && !restore_cache(err)) return false;
        // This last chunk still runs the full first 20 layers. Restore the
        // overwritten suffix in order as its aliases see their final use.
        if (rolling && a[0].extended && layers>Front && rows>=2048) {
            finishing=true;
            finished=0;
            return true;
        }
        if (layers!=Front || rows!=Max) return restore_cache(err);
        if (a[0].extended || left<3*Max) return true;
        for (auto& z:a) {
            if (z.extra_offset(Front)>z.page_bytes) return fail(err,"insufficient late-layer storage");
            core::OnDevice here(z.dev);
            if (cudaDeviceSynchronize()!=cudaSuccess) return fail(err,"drain before prompt cache");
        }
        for (auto& z:a) z.extended=true;
        return true;
    }
    // Aliases begin at shape[Front].offset in every page. A late layer
    // can straddle multiple aliases of different widths.
    // Restore it only when all its bytes are free on this particular rank.
    bool refill(Rank& z,size_t limit,std::string& err) {
        while (z.restored<L) {
            const int il=z.restored;
            const size_t end=il+1<L?z.shape[il+1].offset:z.page_bytes;
            if (end>limit) break;
            const int width=z.width(il);
            for (int i=0;i<width;i+=B) {
                auto g=z.shape[il].gather;
                const int count=std::min(B,width-i);
                for (int j=0;j<count;++j) {
                    g.src[j]=z.source[il][id[il][i+j]];
                    g.dst[j]=z.at(il,i+j);
                    if (!g.src[j] || !g.dst[j]) return fail(err,"missing late-layer source");
                }
                if (!z.stage(g,count,transfer)) return fail(err,"late-layer restore");
            }
            ++z.restored;
        }
        return true;
    }
    bool restore_cache(std::string& err) {
        if (!a[0].extended) return !incomplete || fail(err,"incomplete paired cache");
        // This is a chunk boundary. Drain both ranks even on cancellation;
        // a failed restore must never expose an aliased decode pointer.
        const auto begin=std::chrono::steady_clock::now();
        incomplete=true;
        int borrowed[2]{};
        for (int r:{0,1}) {
            auto& z=a[r];
            core::OnDevice here(z.dev);
            if (cudaDeviceSynchronize()!=cudaSuccess) return fail(err,"drain before cache restore");
            for (int n:z.used_extra) borrowed[r]+=n;
        }
        const int submitted[2]={a[0].restored-Front,a[1].restored-Front};
        for (auto& z:a) {
            core::OnDevice here(z.dev);
            if (!refill(z,z.page_bytes,err)) return false;
        }
        for (auto& z:a) {
            core::OnDevice here(z.dev);
            if (cudaStreamSynchronize(z.copy)!=cudaSuccess) return fail(err,"late-layer fence");
        }
        for (auto& z:a) {
            for (auto& row:z.spare) std::fill_n(row,N,nullptr);
            std::fill_n(z.used_extra,Front,0);
            z.extended=false;
            z.restored=Front;
        }
        if (finishing) basalt::log::info("basalt pilot","TP restore streamed %d %d after %d layers",
                                         submitted[0],submitted[1],finished);
        finishing=false;
        incomplete=false;
        basalt::log::info("basalt pilot","TP front restored %d %d us %lld",borrowed[0],borrowed[1],
            (long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count());
        return true;
    }
    // ExpertCounts excludes copies from lookups. The server adds offloaded once for total work.
    model::ModelSession::ExpertCounts counts() const { return {hits,hits+misses,promotions+staged,0,0}; }
    std::vector<model::ModelSession::CardExperts> cards() const {
        return {{a[0].dev,slots(),a[0].pages.size()*a[0].stride},
                {a[1].dev,(int64_t)a[1].pages.size()*Page*L,a[1].pages.size()*a[1].stride}};
    }
    bool resize(Tier& tier,int64_t mib,std::string& err) {
        if (incomplete || pending_layer!=-1) return fail(err,"expert work pending");
        if (!restore_cache(err)) return false;
        const uint64_t previous=tier.free_floor()/MiB;
        const int old=(int)a[0].pages.size();
        const int old_peer=(int)a[1].pages.size();
        if (mib>65536 || mib< -1) return fail(err,"invalid reserve");
        // Bound the owner by the measured space left after the keep for
        // both ranks. The narrower owner stride can fit two more pages.
        int target=MaxCache/Page+2*int(spread);
        const uint64_t floor=mib<0?start_floor:(uint64_t)mib*MiB;
        const uint64_t keep[2]={budget?prefillp::paired_owner_keep(prompt_dims,floor):floor+12288*MiB,
                                floor+1536*MiB};
        uint64_t available[2]{},left[2]{};
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            size_t free=0,total=0;
            if (cudaDeviceSynchronize()!=cudaSuccess || cudaMemGetInfo(&free,&total)!=cudaSuccess)
                return fail(err,"could not drain both ranks");
            // A fresh 16K prompt, the independently growing KV owner and dual indexer
            // must still fit. Never promise loaned bytes to a subsequent prefill.
            available[r]=free+x.pages.size()*x.stride;
            if (available[r]<keep[r]) target=-1;
            else target=std::min(target,(int)((available[r]-keep[r])/x.stride));
        }
        if (budget) basalt::log::info("basalt pilot",
            "TP budget floor %llu available %llu %llu keep %llu %llu pages %d %d",
            (unsigned long long)floor,(unsigned long long)available[0],(unsigned long long)available[1],
            (unsigned long long)keep[0],(unsigned long long)keep[1],old,target);
        if (target<0) return fail(err,"reserve exceeds reclaimable memory");
        const int peer=asymmetric?std::min({MaxMapped/Page,target+Tail/Page,
                                            (int)((available[1]-keep[1])/a[1].stride)}):target;
        if (!pages(target,peer,err)) return false;
        if ((int)a[1].pages.size()!=peer || slots()!=target*Page*L)
            return fail(err,"wrong expert page count");
        tier.set_free_floor(mib);
        for (int r:{0,1}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            size_t free=0,total=0;
            if (cudaMemGetInfo(&free,&total)!=cudaSuccess || free<tier.free_floor() ||
                (budget && free<keep[r])) {
                tier.set_free_floor(previous);
                if (!pages(old,old_peer,err)) { incomplete=true; err+=" during rollback"; return false; }
                return fail(err,"reserve lost after replan; restored both ranks");
            }
            left[r]=free;
        }
        base_pages=target;
        reserve_bytes=tier.free_floor();
        active_windows=0;
        if (budget) basalt::log::info("basalt pilot","TP budget left %llu %llu",
                                     (unsigned long long)left[0],(unsigned long long)left[1]);
        basalt::log::info("basalt deepseek41","TP routed 5+4 alternating, %d paired experts per layer%s, %lld MiB reserve",
                          target*Page,a[0].shape[0].lanes==Page?"":" on average",(long long)(tier.free_floor()/MiB));
        basalt::log::info("basalt deepseek41","TP pages %zu %zu bytes %zu %zu",
                          a[0].pages.size(),a[1].pages.size(),target*a[0].page_bytes,peer*a[1].page_bytes);
        basalt::log::info("basalt deepseek41","TP local VMM strides %zu %zu mapped %zu %zu",
                          a[0].stride,a[1].stride,target*a[0].stride,peer*a[1].stride);
        return true;
    }
    // Give the two independent PCIe links a bounded share of an overloaded
    // CPU window. A permanent admission consumes one transfer. Prefer jobs
    // with repeated rows, then ones with an existing peer half. These
    // scratch slots are never visible to the following layer or the LRU.
    void stage_misses(int il,Tier::Lookup& lk,const int* start,int load) {
        if (!scratch_limit) return;
        int count=0,jobs=0;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
            count+=start[i+1]-start[i];
            ++jobs;
        }
        // A distinct blob costs much more than an additional activation.
        // Approximate two CPU experts per simultaneous paired transfer.
        const int budget=balance_fetch?(jobs+(load>=0)+(count-jobs)/2)/3:(count<9?0:count/4);
        int fetch=std::min(scratch_limit,budget)-(load>=0);
        if (placement>=5 && load>=0 && fetch>0) fetch=retain(il,lk,start,fetch);
        for (int j=0;j<fetch;++j) {
            int best=-1,score=0;
            for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
                const int rank=2*(start[i+1]-start[i])+(a[1].at(il,index[il][lk.experts[i]])!=nullptr);
                if (rank>score) { score=rank; best=i; }
            }
            if (best<0) break;
            lk.dev[best]=a[0].bank[0]+j*a[0].shape[il].shard.bytes;
            lk.host[best]=nullptr;
            ++staged;
            --misses;
        }
    }
    void trial(unsigned options) {
        if (!options) return;
        sample=false;
        scratch_limit=options&7;
        load_mode=(options&16)?3:0;
        placement=(options>>12)&7;
        balance_fetch=options&64;
        rare_cpu=(options>>28)&1;
    }
    bool decode_trial(unsigned options,Tier& tier,std::string& err) {
        trial(options);
        if (!trial_workers) return true;
        const int count=(options>>17)&127;
        const int workers=count?count:22;
        auto* pool=tier.pool();
        if (workers!=pool->active_workers() && pool->set_active_workers(workers)!=workers)
            return fail(err,"worker count unavailable");
        basalt::log::info("basalt pilot","TP workers %d",pool->active_workers());
        return true;
    }
    // Host time only. Dispatch includes the asynchronous launches; the CPU
    // counter is the residual wait once those launches have been submitted.
    void elapsed(int il,int64_t spin,int64_t submit,int64_t join) {
        if (sample && spans.size()<3*12000) spans.insert(spans.end(),{spin,submit,join});
        if (trial_workers && !sample && spread) {
            if (il && previous_bucket>=0) {
                ++bin_count[previous_bucket];
                bin_us[previous_bucket]+=previous_us+spin;
            }
            previous_bucket=bucket;
            previous_us=submit+join;
            if (il==L-1) {
                basalt::log::info("basalt pilot","TP bins %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld",
                    (long long)bin_count[0],(long long)bin_us[0],(long long)bin_count[1],(long long)bin_us[1],
                    (long long)bin_count[2],(long long)bin_us[2],(long long)bin_count[3],(long long)bin_us[3],
                    (long long)bin_count[4],(long long)bin_us[4],(long long)bin_count[5],(long long)bin_us[5]);
                std::fill_n(bin_count,6,0);
                std::fill_n(bin_us,6,0);
            }
        }
        spin_us+=spin;
        submit_us+=submit;
        join_us+=join;
        if (il==L-1) {
            basalt::log::info("basalt pilot","TP host wait_us %lld submit_us %lld join_us %lld",
                (long long)spin_us,(long long)submit_us,(long long)join_us);
            spin_us=submit_us=join_us=0;
        }
    }
    int select(int il,Tier& tier,Tier::Lookup& lk,const int* start,int segments) {
        if (sample) sample_layer(il,start[lk.k]/K,nullptr,&lk,start);
        const auto prior=promotions+staged;
        const int load=candidate(il,lk,start,segments);
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i]) {
            const int e=lk.experts[i];
            lk.dev[i]=a[0].at(il,index[il][e]);
            lk.host[i]=lk.dev[i]?nullptr:tier.pinned_blob(il,e);
            if (e==load) ++promotions;
            else if (lk.dev[i]) ++hits;
            else ++misses;
        }
        stage_misses(il,lk,start,load);
        static const bool trace=std::getenv("BASALT_DS41_TP_SURVEY")!=nullptr;
        if (trace) {
            if (il==0 && trial_workers)
                basalt::log::info("basalt pilot","TP segments %d rare %d",segments,int(rare_cpu && segments==2));
            int count=0,jobs=0;
            for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
                count+=start[i+1]-start[i];
                ++jobs;
            }
            cpu_jobs+=jobs;
            if (trial_workers && !sample && spread) {
                const auto moves=promotions+staged-prior;
                bucket=-1;
                if (count==jobs) {
                    if (jobs+moves==1) bucket=jobs;
                    if (jobs==4 && moves==1) bucket=2;
                    if (jobs==3 && moves==2) bucket=3;
                    if (jobs==6 && moves==2) bucket=4;
                    if (jobs==5 && moves==3) bucket=5;
                }
            }
            demand+=start[lk.k];
            cpu_rows+=count;
            heavy+=count>=9;
            if (il==L-1) {
                basalt::log::info("basalt pilot","TP survey %lld rows %lld CPU %lld jobs %lld heavy %lld hits %lld admit %lld staged %lld",
                    (long long)slots(),(long long)demand,(long long)cpu_rows,(long long)cpu_jobs,(long long)heavy,
                    (long long)hits,(long long)promotions,(long long)staged);
                demand=cpu_rows=cpu_jobs=heavy=0;
            }
        }
        return load;
    }
    bool decode(int il,int T,const Tier::Lookup& lk,const int* start,const int* tok,const int* row,
                const void* q8,void* left_scratch,float* left,cudaStream_t st,std::string& err,int load=-1,
                cudaEvent_t rows_ready=nullptr) {
        if (incomplete) return fail(err,"incomplete paired admission");
        if (a[0].extended) return fail(err,"prompt cache still active at decode");
        incomplete=load>=0;
        constexpr int M=64*K;
        if (T<1 || T>64 || lk.k<0 || lk.k>M || start[lk.k]>T*K)
            return fail(err,"invalid decode window");
        const kernels::PdlScope scope(false);
        int ng=0,ne=0,expert[M],bounds[M+1],dst[M],src[M],resident=0;
        const bool separate=load_mode>=2 && (load>=0 || scratch_limit);
        const auto admitted=[&](int e) {
            if (e==load) return true;
            for (int j=0;j<n_extra;++j) if (extra[j].expert==e) return true;
            return false;
        };
        for (int pass=0;pass<=(int)separate;++pass) {
            for (int i=0;i<lk.k;++i) if (lk.dev[i]) {
                const int e=lk.experts[i], slot=index[il][e];
                if (separate && (admitted(e) || !a[0].at(il,slot))!=bool(pass)) continue;
                bounds[ng]=ne;
                expert[ng++]=slot;
                for (int j=start[i];j<start[i+1];++j) {
                    src[ne]=tok[j]; dst[ne++]=row[j];
                }
            }
            if (!pass) resident=ng;
        }
        if (!ng) return !incomplete || fail(err,"empty paired admission");
        bounds[ng]=ne;
        const bool overlap=resident>0 && resident<ng;
        const bool push=push_rows && T*K<=capacity && core::trial::tensor_option(1);
        const int b=2*ng,n=b+ng+1,d=n+1,t=d+ne;
        // The batch's row event follows the preceding layer's reduction and
        // this layer's quantization. Neither the peer nor the DMA engines
        // depend on the shared expert subsequently queued on the owner.
        const bool fork=row_fork && rows_ready;
        const auto ready=fork?rows_ready:a[0].ready;
        if (!fork && cudaEventRecord(ready,st)!=cudaSuccess) return fail(err,"decode fork");
        row_forks+=fork;
        for (int r:{1,0}) {
            auto& x=a[r];
            core::OnDevice here(x.dev);
            cudaStream_t s=r?x.run:st;
            if (r) {
                if (cudaStreamWaitEvent(s,ready)!=cudaSuccess) return fail(err,"decode wait");
                kernels::copy_from_mapped((float*)x.xq,(const float*)q8,kernels::native_q8_1_bytes(D,T)/4,s);
            }
            auto g=x.shape[il].gather;
            const auto upload=overlap?x.copy:s;
            if (overlap && cudaStreamWaitEvent(upload,ready)!=cudaSuccess) return fail(err,"admission fork");
            int uploads=0;
            for (int j=0;load>=0 && j<=n_extra;++j) {
                // The preceding layer joined both streams before publishing
                // these IDs. The new shard cannot be read until its upload
                // completes, including on graph replay.
                const auto move=j?extra[j-1]:Replacement{load,displaced_slot};
                g.src[j]=x.source[il][move.expert];
                g.dst[j]=x.at(il,index[il][move.expert]);
                if (!g.src[j] || !g.dst[j]) return fail(err,"missing paired admission");
                if (r && move.tail>=0) {
                    // The incoming expert used to occupy a peer-only slot.
                    // Move its victim there before replacing the paired copy.
                    auto* tail=x.at(il,move.tail);
                    if (!tail || tail==g.dst[j]) return fail(err,"lost peer-only slot");
                    copy_rows(reinterpret_cast<const float*>(g.dst[j]),reinterpret_cast<float*>(tail),
                              (int)(x.shape[il].shard.bytes/4),upload);
                }
                ++uploads;
            }
            int plan[6*M+4];
            for (int j=0;j<ng;++j) {
                auto* w=x.at(il,expert[j]);
                if (!w) {
                    if (!scratch_limit || uploads>=scratch_limit) return fail(err,"missing paired expert");
                    w=g.dst[uploads]=x.bank[0]+uploads*x.shape[il].shard.bytes;
                    g.src[uploads]=x.source[il][id[il][expert[j]]];
                    if (!g.src[uploads++]) return fail(err,"missing scratch source");
                }
                std::memcpy(plan+2*j,&w,8);
            }
            if (uploads) {
                if (!x.stage(g,uploads,(load_mode&1)?2:1,upload)) return fail(err,"paired admission copy");
            }
            if (overlap && cudaEventRecord(x.filled[0],upload)!=cudaSuccess) return fail(err,"admission ready");
            std::memcpy(plan+b,bounds,(ng+1)*4);
            plan[n]=overlap?resident:ng;
            std::memcpy(plan+d,dst,ne*4);
            std::memcpy(plan+t,src,ne*4);
            auto* p=x.plan;
            const int tail=t+ne, first=overlap?bounds[resident]:ne;
            if (overlap) {
                plan[tail]=ng-resident;
                for (int j=resident;j<=ng;++j) plan[tail+1+j-resident]=bounds[j]-first;
            }
            put_words(plan,p,tail+(overlap?ng-resident+2:0),s);
            kernels::native_expert_grouped_clamped(x.shape[il].shard,clamp[il],(const unsigned long long*)p,
                p+b,p+n,p+d,p+t,plan[n],first,r?x.xq:q8,r?x.scratch:left_scratch,r?x.rows:left,s);
            if (overlap) {
                if (cudaStreamWaitEvent(s,x.filled[0])!=cudaSuccess) return fail(err,"admission join");
                kernels::native_expert_grouped_clamped(x.shape[il].shard,clamp[il],(const unsigned long long*)p+resident,
                    p+tail+1,p+tail,p+d+first,p+t+first,ng-resident,ne-first,
                    r?x.xq:q8,r?x.scratch:left_scratch,r?x.rows:left,s);
            }
            // Send completed FP32 outputs in one contiguous transfer. CPU
            // positions are holes in this scratch copy; only the listed
            // destinations participate in the reduction on the owner.
            if (r && push) {
                kernels::copy_from_mapped(a[0].partial,x.rows,T*K*D,s);
                returned_rows+=ne;
            }
            if (r && cudaEventRecord(x.ready,s)!=cudaSuccess) return fail(err,"decode signal");
        }
        if (cudaStreamWaitEvent(st,a[1].ready)!=cudaSuccess) return fail(err,"decode join");
        tp_reduce_rows(left,push?a[0].partial:a[1].rows,a[0].plan+d,ne,st);
        if (cudaPeekAtLastError()!=cudaSuccess) return fail(err,"decode reduction");
        incomplete=false;
        displaced_slot=-1;
        n_extra=0;
        return true;
    }
    // The shared expert queues up to 16 peer round trips on the same pair
    // of copy engines. Submit the routed inputs first, while the CPU waits
    // for the selected IDs. The previous layer has already joined both ranks
    // on st, and the peer consumes these buffers on its ordered run stream.
    bool exchange(int il,int T,const float* x,const float* w,cudaStream_t st,std::string& err) {
        namespace mq=basalt::prefill::mmq;
        if (incomplete || il<0 || il>=L || T<1 || T>capacity || !x || !w)
            return fail(err,"invalid prompt exchange");
        const kernels::PdlScope scope(false);
        const auto& el=a[0].shape[il].whole;
        mq::quantize(x,nullptr,a[0].xq,el.gu_type,D,D,T,st);
        if (cudaEventRecord(a[0].ready,st)!=cudaSuccess) return fail(err,"prompt fork");
        auto& z=a[1];
        core::OnDevice here(z.dev);
        if (cudaStreamWaitEvent(z.run,a[0].ready)!=cudaSuccess ||
            cudaMemcpyPeerAsync(z.xq,z.dev,a[0].xq,a[0].dev,mq::q8_bytes(T,D),z.run)!=cudaSuccess ||
            cudaMemcpyPeerAsync(z.weights,z.dev,w,a[0].dev,T*K*4,z.run)!=cudaSuccess)
            return fail(err,"prompt exchange");
        return true;
    }
    bool ahead(int T) const { return early && T>=2048; }
    // Queue likely cold shards on the two upload streams before attention.
    // Retain the profile order within each priority class. A fresh layer
    // has no history, so its first launch uses only the profile.
    bool prime(int il,int T,std::string& err) {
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
    bool prompt(int il,int T,const int* ids,const float* x,const float* w,float* left,float* out,
                cudaStream_t st,std::string& err,bool sent=false) {
        namespace mq=basalt::prefill::mmq;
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
        if (sample) sample_layer(il,T,count,nullptr,nullptr);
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
            basalt::log::info("basalt pilot","TP feed %d rows %d entries %d experts %d cold %d bytes %zu %zu",
                              il,T,sum,nu,fetches,fetches*a[0].shape[il].shard.bytes,remote_fetches*a[1].shape[il].shard.bytes);
            if (asymmetric) basalt::log::info("basalt pilot","TP peer cold %d rows %d loads %d",il,T,remote_fetches);
            if (primed) basalt::log::info("basalt pilot","TP prefetch %d rows %d issued %d used %d extra bytes %zu %zu",
                             il,T,Lead,taken,(Lead-taken)*a[0].shape[il].shard.bytes,(Lead-taken)*a[1].shape[il].shard.bytes);
            if (transfer==3)
                basalt::log::info("basalt pilot","TP extra down %d bytes %zu %zu",il,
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
            basalt::log::info("basalt pilot","TP links %d rows %d from %d shards %d bytes %zu",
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
                mq::gather_q8(z.xq,T,z.order->tok+offset,z.input,n,D,s);
                if (use_prefetch && wait_prefetch) {
                    if (cudaStreamWaitEvent(s,z.prefetched)!=cudaSuccess) return fail(err,"prefetch wait");
                    wait_prefetch=false;
                }
                if (fetch && cudaStreamWaitEvent(s,z.filled[buf])!=cudaSuccess) return fail(err,"bank wait");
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
};
} // namespace basalt::models::deepseek41
