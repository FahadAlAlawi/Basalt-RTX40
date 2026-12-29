// DeepSeek 1214 native routed experts. The RAM tier owns the sole complete
// copy. Decode requires a pair of shards or the original CPU expert. Prompt
// products can also use a longer prefix of local shards on the peer.
#pragma once
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/tp_busy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/tp_fp16.hpp"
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
    // Keep 160 pairs per page. Allocate by the reduction in cold jobs per
    // additional byte, using independent 8/12/16-session routing traces.
    // Rank 0 needs the narrower half more often because it also owns KV.
    static constexpr int compact_lanes(int il) {
        constexpr int count[L]={
            6,5,5,5,5,4,3,4,4,4,4,4,5,5,4,5,3,3,4,5,
            3,3,3,5,3,3,3,3,3,3,3,3,3,3,3,5,5,5,5,6};
        return count[il];
    }
    static constexpr bool compact_left(int il) {
        return il==0 || il==2 || il==4 || il==10;
    }
    static constexpr int compact_alias(int il,int rank) {
        const bool plus=rank ? (compact_left(il) || il==1 || il==3 || il==5 || il==7 ||
                                il==9 || il==11 || il==12 || il==13) :
                               (il==1 || il==5 || il==7 || il==11 || il==13 || il==17);
        return 8+int(plus)-compact_lanes(il);
    }
    static constexpr int Overlay=2;
    static constexpr size_t ShortBytes=size_t(prefillp::kShortChunk)*K*D*sizeof(float);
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
        // During short requests, the peer only uses the first 120 MiB of
        // rows. The rest holds at most two more pages, detached before a
        // full prompt can overwrite them. Only local kernels read weights.
        int overlay=0;
        int page_count() const { return int(pages.size())+overlay; }
        int mapped(int il) const { return shape[il].lanes*page_count(); }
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
        bool init(int device,int r,const Pack& pack,int cap,bool slab,bool prefetch=false,bool weighted=false,
                  bool spread=false,bool compact=false,bool half_input=false) {
            namespace mq=basalt::prefill::mmq;
            dev=device;
            core::OnDevice here(dev);
            mmq=std::make_unique<mq::Context>();
            size_t largest=0,down_max=0;
            int slots=0;
            for (int il=0;il<L;++il) {
                const auto& e=pack.experts[il];
                if (e.has_per_expert()) return false;
                const int side=compact?(r^(il&1)^int(!compact_left(il))):r^(spread && exchange_sides(il));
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
                f.lanes=compact?compact_lanes(il):spread?spread_lanes(il):weighted?lanes(il):Page;
                if (f.lanes*(MaxMapped/Page)>N || f.lanes>B) return false;
                slots+=f.lanes;
                f.offset=page_bytes;
                page_bytes+=f.lanes*b.bytes;
                if (spread && il<Front) {
                    alias[il]=compact?compact_alias(il,r):alias_lanes(il,r);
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
            const size_t row_bytes=compact?std::max(entries*D*4,ShortBytes+Overlay*stride):entries*D*4;
            if (!alloc(order,sizeof(Order)) || !alloc(xq,half_input?(size_t)cap*D*2:mq::q8_bytes(cap,D)) ||
                (!half_input && !alloc(input,mq::q8_bytes(cap,D))) ||
                !alloc(mid,half_input?(size_t)cap*1280*2:mq::q8_bytes(cap,1280)) ||
                !alloc(gu,(size_t)cap*2560*4) || !alloc(identity,entries*4) ||
                !alloc(plan,3072*4) || !alloc(scratch,kernels::native_expert_scratch_bytes(64*K,1280)) ||
                ((!r || !compact) && !alloc(partial,(size_t)cap*D*4)) || !alloc(weights,entries*4) ||
                !alloc(bank[0],B*largest) || !alloc(bank[1],B*largest) ||
                (slab && !alloc(down_stage,B*down_max)) ||
                (r && !alloc(rows,row_bytes))) return false;
            mq::iota(identity,entries,run);
            return cudaStreamSynchronize(run)==cudaSuccess;
        }
        uint8_t* destination(int il,int index) const {
            if (index<0 || index>=mapped(il)) return nullptr;
            const auto& f=shape[il];
            const int page=index/f.lanes;
            auto* p=page<int(pages.size()) ? base+page*stride :
                reinterpret_cast<uint8_t*>(rows)+ShortBytes+(page-pages.size())*stride;
            return p+f.offset+(index%f.lanes)*f.shard.bytes;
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
    Replacement extra[B]{};
    core::tp_busy::BusyPlan busy{};
    static_assert(B>=16);
    float cpu_cost[L]{};
    int run_jobs=0,run_extra=0;
    int64_t calibrated=0,local_moves=0,ties=0,early_returns=0;
    bool wide(unsigned bit) const { return busy.at && (core::tp_busy::wide_options&bit); }
    int n_extra=0;
    int64_t retained=0,seeded=0;
    unsigned last[L][N]{};
    bool seed_prompt=false;
    bool fp16=false;
    bool spread=false,credit_prompt=false,compact=false,reported_full=false;
    unsigned recent[L][N]{},history[L][N]{};
    int64_t ranked_layers=0;
    bool demand_pages=false;
    bool direct_return=false;
    int scratch_limit=0, load_mode=0;
    unsigned placement=0;
    bool balance_fetch=false;
    bool rare_cpu=false;
    int64_t demand=0, cpu_rows=0, cpu_jobs=0, heavy=0;
    int64_t spin_us=0, submit_us=0, join_us=0;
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
    // Preserve fractional frequency credit across decays. Look for bursts
    // over a few recent windows as well as repeat visits over a longer run.
    // Keep the ordinary counters up to date for prompts and narrow windows.
    bool ranking() const { return compact && wide(core::tp_busy::Ties); }
    unsigned score(int il,int e) const {
        return ranking()?recent[il][e]*8+history[il][e]:frequency[il][e];
    }
    bool older(int il,int e,int other) const {
        if (other<0) return true;
        const auto a=score(il,e),b=score(il,other);
        return a<b || (placement>=5 && a==b && last[il][e]<last[il][other]);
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
    int candidate(int il,const Tier::Lookup& lk,const int* start=nullptr,int segments=1);
    int retain(int il,Tier::Lookup& lk,const int* start,int fetch);
    // These experts would have been copied from RAM into both banks during
    // this prompt anyway. Use only absent victims and unpaired incoming
    // slots beyond BOTH prefixes. No extra transfer or product reordering.
    int seed(int il,const int* count,unsigned char* fill,int rows);
    // A live replan can keep, release or roll back arbitrary prefixes.
    // Complete any remaining holes before handing the pages to that path.
    bool finish_extension(std::string& err);
    // Both ranks keep the same expert permutation. Grow before trimming, so
    // failed allocations can't discard the previous mapping on either rank.
    bool pages(int left,int right,std::string& err,bool restoring=false,int detached=0);
public:
    bool uses_fp16() const { return fp16; }
    ~TpRoutes() {
        if (compact) basalt::log::info("basalt deepseek41","TP compact ranked %lld",(long long)ranked_layers);
        if (core::tp_busy::wide_options)
            basalt::log::info("basalt deepseek41","TP wide %u samples %lld swaps %lld ties %lld sent %lld",
                core::tp_busy::wide_options,(long long)calibrated,(long long)local_moves,(long long)ties,(long long)early_returns);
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
        if (retained || seeded) basalt::log::info("basalt deepseek41","TP retained %lld seeded %lld",
                (long long)retained,(long long)seeded);
        if (row_fork) basalt::log::info("basalt deepseek41","TP row forks %lld",(long long)row_forks);
        if (heavy_first) basalt::log::info("basalt deepseek41","TP owner first %lld",(long long)owner_first);
        if (lend_cold) basalt::log::info("basalt deepseek41","TP lent shards %lld rows %lld",(long long)lent_shards,(long long)lent_rows);
        if (push_rows) basalt::log::info("basalt deepseek41","TP returned rows %lld",(long long)returned_rows);
        if (scratch_limit) basalt::log::info("basalt deepseek41","TP decode scratch %d staged %lld",scratch_limit,(long long)staged);
        if (early) basalt::log::info("basalt deepseek41","TP early exchange layers %lld rows %lld",
                                      (long long)early_layers,(long long)early_rows);
        if (prefetch) basalt::log::info("basalt deepseek41","TP prefetch total %lld used %lld mapped %llu %llu",
                    (long long)predicted,(long long)reused,(unsigned long long)a[0].ahead_bytes,
                    (unsigned long long)a[1].ahead_bytes);
    }
    bool init(const Pack& pack,int left,int right,std::string& err,int cap=Max);
    bool attach(Tier& tier,const prefillp::Dims& dims,std::string& err);
    int64_t slots() const { return (int64_t)a[0].pages.size()*Page*L; }
    // The peer's longer prefix is already populated. During sustained
    // generation map the missing local halves in the idle prompt workspace
    // budget. Drop them before large reads and on KV pressure. The remaining
    // pages retain both their addresses and their current permutation.
    bool trim_decode(std::string& err);
    // Populate the peer first. The owner can then use the ordinary lazy
    // fill path, including swaps into any slot of the peer-only suffix.
    // The copy stream is drained before the additional slots become hits.
    bool extend_peer(int target);
    bool grow_on_read(int64_t pos) const { return early_pages || pos>=prefillp::kShortPrompt; }
    bool prepare_decode(int il,std::string& err,bool short_resident=false,bool continuation=false);
    // Only the 1214 compressor skip guarantees these pages are idle. The
    // first use populates each extra slot on the ordinary cold-copy stream.
    bool prompt_cache(int layers,int rows,int64_t left,std::string& err);
    // Aliases begin at shape[Front].offset in every page. A late layer
    // can straddle multiple aliases of different widths.
    // Restore it only when all its bytes are free on this particular rank.
    bool refill(Rank& z,size_t limit,std::string& err);
    bool restore_cache(std::string& err);
    // ExpertCounts excludes copies from lookups. The server adds offloaded once for total work.
    model::ModelSession::ExpertCounts counts() const { return {hits,hits+misses,promotions+staged,0,0}; }
    std::vector<model::ModelSession::CardExperts> cards() const {
        return {{a[0].dev,slots(),a[0].pages.size()*a[0].stride},
                {a[1].dev,(int64_t)a[1].page_count()*Page*L,a[1].page_count()*a[1].stride}};
    }
    bool resize(Tier& tier,int64_t mib,std::string& err);
    // Give the two independent PCIe links a bounded share of an overloaded
    // CPU window. A permanent admission consumes one transfer. Prefer jobs
    // with repeated rows, then ones with an existing peer half. These
    // scratch slots are never visible to the following layer or the LRU.
    void stage_misses(int il,Tier::Lookup& lk,const int* start,int load);
    bool learning() const { return busy.link && wide(core::tp_busy::Costs); }
    bool cpu_cuts() const { return wide(core::tp_busy::CpuCuts); }
    void observe_cpu(int il,int64_t us) {
        // Tiny jobs may have finished during submission. Ignore these
        // censored observations, as well as preemption and pause outliers.
        if (run_jobs<4) return;
        const float cost=float(us-42*run_extra)/run_jobs;
        if (cost<90 || cost>310) return;
        auto& avg=cpu_cost[il];
        if (!avg) avg=170;
        avg+=.02f*(cost-avg);
        ++calibrated;
    }
    // Host time only. Dispatch includes the asynchronous launches; the CPU
    // counter is the residual wait once those launches have been submitted.
    void elapsed(int il,int64_t spin,int64_t submit,int64_t join) {
        spin_us+=spin;
        submit_us+=submit;
        join_us+=join;
        if (il==L-1) {
            basalt::log::info("basalt deepseek41","TP host wait_us %lld submit_us %lld join_us %lld",
                (long long)spin_us,(long long)submit_us,(long long)join_us);
            spin_us=submit_us=join_us=0;
        }
    }
    int select(int il,Tier& tier,Tier::Lookup& lk,const int* start,int segments);
    bool decode(int il,int T,const Tier::Lookup& lk,const int* start,const int* tok,const int* row,
                const void* q8,void* left_scratch,float* left,cudaStream_t st,std::string& err,int load=-1,
                cudaEvent_t rows_ready=nullptr);
    // The shared expert queues up to 16 peer round trips on the same pair
    // of copy engines. Submit the routed inputs first, while the CPU waits
    // for the selected IDs. The previous layer has already joined both ranks
    // on st, and the peer consumes these buffers on its ordered run stream.
    bool exchange(int il,int T,const float* x,const float* w,cudaStream_t st,std::string& err);
    bool ahead(int T) const { return early && T>=2048; }
    // Queue likely cold shards on the two upload streams before attention.
    // Retain the profile order within each priority class. A fresh layer
    // has no history, so its first launch uses only the profile.
    bool prime(int il,int T,std::string& err);
    bool prompt(int il,int T,const int* ids,const float* x,const float* w,float* left,float* out,
                cudaStream_t st,std::string& err,bool sent=false);
};
} // namespace basalt::models::deepseek41
