#include "models/deepseek41/tp_routes.hpp"

namespace basalt::models::deepseek41 {

bool TpRoutes::finish_extension(std::string& err) {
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

bool TpRoutes::pages(int left,int right,std::string& err,bool restoring,int detached) {
    const int old[2]={(int)a[0].pages.size(),(int)a[1].pages.size()};
    const int target[2]={left,right};
    if (left<0 || left>(decode_pages?MaxMapped/Page:MaxCache/Page+2*int(spread)) ||
        right+(restoring?detached:0)<left ||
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
        if (restoring || !pages(old[0],old[1],err,true,detached)) {
            incomplete=true;
            return fail(err,"expert cache rollback failed");
        }
    }
    if (!released || !ok) return fail(err,"paired cache resize failed");
    return true;
}

bool TpRoutes::init(const Pack& pack,int left,int right,std::string& err,int cap) {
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
    if (!core::tp_busy::configure_busy() || (core::tp_busy::busy().at && (!balance_fetch || !scratch_limit || load_mode!=3)))
        return fail(err,"invalid busy decode policy");
    if (const auto* value=std::getenv("BASALT_DS41_TP_PAIR_RARE")) rare_cpu=!std::strcmp(value,"1");
    if (rare_cpu && (!adaptive || !balance_fetch || placement<5))
        return fail(err,"rare CPU rows require adaptive retention and balanced transfers");
    if (rare_cpu) basalt::log::info("basalt deepseek41","TP two writers rare CPU row frequency <= 2");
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
    if (const auto* value=std::getenv("BASALT_DS41_TP_COMPACT")) {
        if (std::strcmp(value,"1") || !spread || !direct_return || !adaptive || prefetch ||
            transfer!=2 || cap!=Max || placement!=5 || !demand_pages)
            return fail(err,"compact cache requires full adaptive TP2 and direct return");
        compact=true;
    }
    if (const char* value=std::getenv("BASALT_DS41_TP_FP16_DECODE")) {
        if (std::strcmp(value,"1") || !compact) return fail(err,"FP16 experts require compact TP2");
        for (int il=0;il<L;++il) {
            const auto& e=pack.experts[il];
            kernels::cpu::NativeFmt f;
            if (e.has_per_expert()) return fail(err,"FP16 needs uniform expert types per layer");
            if (!kernels::cpu::native_fmt(e.gu_type,e.d_type,D,F,f,err,clamp[il]) ||
                !kernels::cpu::native_fp16_split(f,(il&1)?1024:1280,err)) return false;
        }
        fp16=true;
        basalt::log::info("basalt deepseek41","FP16 routed decode activations, FP32 shard sums");
    }
    if (!a[0].init(left,0,pack,cap,transfer==3,prefetch,weighted,spread,compact,fp16) ||
        !a[1].init(right,1,pack,cap,transfer==3,prefetch,weighted,spread,compact,fp16) ||
        cudaHostAlloc(&order,sizeof(Order),cudaHostAllocPortable)!=cudaSuccess)
        return fail(err,"unsupported native layout, VMM or workspace allocation");
    if (const auto* value=std::getenv("BASALT_DS41_TP_HEAVY_FIRST")) heavy_first=!std::strcmp(value,"1");
    if (const auto* value=std::getenv("BASALT_DS41_TP_LEND")) lend_cold=!std::strcmp(value,"1");
    if (weighted) basalt::log::info("basalt deepseek41","TP weighted 2/4/6 slots per layer per page");
    if (compact) basalt::log::info("basalt deepseek41","TP compact short bytes %zu overlay %zu",ShortBytes,Overlay*a[1].stride);
    else if (spread) basalt::log::info("basalt deepseek41","TP spread 3/4/5 slots per layer per page");
    return true;
}

bool TpRoutes::attach(Tier& tier,const prefillp::Dims& dims,std::string& err) {
    if (tier.peer()) return fail(err,"whole-expert peer still active");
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

bool TpRoutes::trim_decode(std::string& err) {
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
    if (a[1].overlay) {
        basalt::log::info("basalt deepseek41","TP overlay released %d",a[1].overlay);
        a[1].overlay=0;
    }
    basalt::log::info("basalt deepseek41","TP decode trim %d",base_pages);
    return true;
}

bool TpRoutes::extend_peer(int target) {
    auto& peer=a[1];
    if (target<=peer.page_count()) return true;
    const int count=target-int(peer.pages.size());
    if (!compact || count>Overlay || peer.overlay || peer.extended || !peer.rows) return false;
    core::OnDevice here(peer.dev);
    const int start=peer.page_count();
    peer.overlay=count;
    bool ok=true;
    for (int il=0;il<L && ok;++il) {
        const auto& shape=peer.shape[il];
        auto g=shape.gather;
        const int n=count*shape.lanes;
        if (n>B) { ok=false; break; }
        for (int j=0;j<n;++j) {
            const int slot=start*shape.lanes+j;
            g.src[j]=peer.source[il][id[il][slot]];
            g.dst[j]=peer.at(il,slot);
            if (!g.src[j] || !g.dst[j]) ok=false;
        }
        if (ok) ok=peer.stage(g,n,transfer);
    }
    if (cudaStreamSynchronize(peer.copy)!=cudaSuccess) ok=false;
    if (!ok) peer.overlay=0;
    else basalt::log::info("basalt deepseek41","TP overlay pages %d %d",start,target);
    return ok;
}

bool TpRoutes::prepare_decode(int il,std::string& err,bool short_resident,bool continuation) {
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
    const int limit=std::min(MaxMapped/Page,int(a[1].pages.size())+(compact && short_resident?Overlay:0));
    const int target=std::min(limit,old+(int)((free-keep)/z.stride));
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
    if (ok && !extend_peer(int(z.pages.size()))) ok=false;
    if (!ok) {
        if (!z.trim(old)) { incomplete=true; return fail(err,"decode rollback"); }
        return fail(err,"decode extension");
    }
    if (demand_pages && (int)z.pages.size()>old) {
        for (int l=0;l<L;++l) z.visible[l]=old*z.shape[l].lanes;
        z.filling=true;
        reported_full=false;
    }
    basalt::log::info("basalt deepseek41","TP decode pages %d %zu free %zu us %lld",old,z.pages.size(),free,
        (long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count());
    return true;
}

bool TpRoutes::prompt_cache(int layers,int rows,int64_t left,std::string& err) {
    if (incomplete) return fail(err,"incomplete paired cache");
    if (a[1].overlay && rows>prefillp::kShortChunk && !trim_decode(err)) return false;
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

bool TpRoutes::refill(Rank& z,size_t limit,std::string& err) {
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

bool TpRoutes::restore_cache(std::string& err) {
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
    if (finishing) basalt::log::info("basalt deepseek41","TP restore streamed %d %d after %d layers",
                                     submitted[0],submitted[1],finished);
    finishing=false;
    incomplete=false;
    basalt::log::info("basalt deepseek41","TP front restored %d %d us %lld",borrowed[0],borrowed[1],
        (long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-begin).count());
    return true;
}

bool TpRoutes::resize(Tier& tier,int64_t mib,std::string& err) {
    if (incomplete || pending_layer!=-1) return fail(err,"expert work pending");
    if (!restore_cache(err)) return false;
    const uint64_t previous=tier.free_floor()/MiB;
    const int old=(int)a[0].pages.size();
    const int old_peer=(int)a[1].pages.size();
    if (mib>65536 || mib< -1) return fail(err,"invalid reserve");
    // Bound the owner by the measured space left after the keep for
    // both ranks. The narrower owner stride can fit two more pages.
    int target=MaxCache/Page+2*int(spread)+int(compact);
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
    if (budget) basalt::log::info("basalt deepseek41",
        "TP budget floor %llu available %llu %llu keep %llu %llu pages %d %d",
        (unsigned long long)floor,(unsigned long long)available[0],(unsigned long long)available[1],
        (unsigned long long)keep[0],(unsigned long long)keep[1],old,target);
    if (target<0) return fail(err,"reserve exceeds reclaimable memory");
    const int peer=asymmetric?std::min({MaxMapped/Page,target+Tail/Page,
                                        (int)((available[1]-keep[1])/a[1].stride)}):target;
    // Both cards are drained. Detach, but do not overwrite, the peer
    // rows until the new reserve is confirmed. On failure restore both
    // VMM prefixes and reattach the same bytes, including any swaps.
    const int detached=a[1].overlay;
    a[1].overlay=0;
    if (!pages(target,peer,err,false,detached)) {
        a[1].overlay=detached;
        return false;
    }
    if ((int)a[1].pages.size()!=peer || slots()!=target*Page*L)
        return fail(err,"wrong expert page count");
    tier.set_free_floor(mib);
    for (int r:{0,1}) {
        auto& x=a[r];
        core::OnDevice here(x.dev);
        size_t free=0,total=0;
        const auto status=cudaMemGetInfo(&free,&total);
        if (status!=cudaSuccess || free<tier.free_floor() ||
            (budget && free<keep[r])) {
            if (budget) basalt::log::info("basalt deepseek41","TP reserve rank %d status %d free %llu minimum %llu",
                    r,int(status),(unsigned long long)free,(unsigned long long)keep[r]);
            tier.set_free_floor(previous);
            if (!pages(old,old_peer,err,true,detached)) { incomplete=true; err+=" during rollback"; return false; }
            a[1].overlay=detached;
            return fail(err,"reserve lost after replan; restored both ranks");
        }
        left[r]=free;
    }
    base_pages=target;
    reserve_bytes=tier.free_floor();
    active_windows=0;
    if (budget) basalt::log::info("basalt deepseek41","TP budget left %llu %llu",
                                 (unsigned long long)left[0],(unsigned long long)left[1]);
    basalt::log::info("basalt deepseek41","TP routed 5+4 %s, %d paired experts per layer%s, %lld MiB reserve",
                      compact?"compact":"alternating",target*Page,a[0].shape[0].lanes==Page?"":" on average",
                      (long long)(tier.free_floor()/MiB));
    basalt::log::info("basalt deepseek41","TP pages %zu %zu bytes %zu %zu",
                      a[0].pages.size(),a[1].pages.size(),target*a[0].page_bytes,peer*a[1].page_bytes);
    basalt::log::info("basalt deepseek41","TP local VMM strides %zu %zu mapped %zu %zu",
                      a[0].stride,a[1].stride,target*a[0].stride,peer*a[1].stride);
    return true;
}

}  // namespace basalt::models::deepseek41
