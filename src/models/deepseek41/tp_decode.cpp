#include "models/deepseek41/tp_routes.hpp"

namespace basalt::models::deepseek41 {

int TpRoutes::candidate(int il,const Tier::Lookup& lk,const int* start,int segments) {
    n_extra=0;
    displaced_slot=-1;
    const int width=a[0].width(il);
    if (!adaptive || !a[0].mapped(il) || placement==4) return -1;
    auto& f=frequency[il];
    const int mask=placement>=5?(placement==5?15:31):((placement&1)?63:15);
    if ((++age[il]&mask)==0) for (auto& score:f) score>>=1;
    if (compact) {
        if (!(age[il]&3)) for (auto& v:recent[il]) v>>=1;
        if (!(age[il]&63)) for (auto& v:history[il]) v>>=1;
        ranked_layers+=ranking();
    }
    bool live[N]{};
    int incoming=-1,missing=0;
    for (int i=0;i<lk.k;++i) if (!lk.dropped[i]) {
        const int e=lk.experts[i], slot=index[il][e];
        ++f[e];
        if (compact) {
            recent[il][e]+=128;
            history[il][e]+=128;
        }
        last[il][e]=age[il];
        if (slot<width) live[slot]=true;
        else {
            // A solo writer can verify several rows. Only two independent
            // segments have the measured CPU/GPU overlap for this policy.
            if (rare_cpu && segments==2 && start) missing+=start[i+1]-start[i];
            if (incoming<0 || score(il,e)>score(il,incoming)) incoming=e;
        }
    }
    const unsigned margin=wide(core::tp_busy::Ties)?0:(placement>=5 || (placement&2)?1:2);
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
    if (victim<0 || score(il,incoming)<score(il,victim)+margin) return -1;
    ties+=score(il,incoming)==score(il,victim);
    if (a[1].at(il,index[il][incoming])) displaced_slot=index[il][incoming];
    swap_experts(il,incoming,victim);
    return incoming;
}

int TpRoutes::retain(int il,Tier::Lookup& lk,const int* start,int fetch) {
    while (fetch>0) {
        int best=-1,victim=-1;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
            const int e=lk.experts[i];
            if (best<0 || score(il,e)>score(il,lk.experts[best]) ||
                (score(il,e)==score(il,lk.experts[best]) && start[i+1]-start[i]>start[best+1]-start[best])) best=i;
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
            if (victim<0 || score(il,e)<score(il,victim) ||
                (score(il,e)==score(il,victim) && !wide(core::tp_busy::Ties))) break;
            ties+=score(il,e)==score(il,victim);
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

void TpRoutes::stage_misses(int il,Tier::Lookup& lk,const int* start,int load) {
    if (!scratch_limit) return;
    int count=0,jobs=0;
    for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
        count+=start[i+1]-start[i];
        ++jobs;
    }
    // A distinct blob costs much more than an additional activation.
    // Charge one FP16 or two integer CPU experts per paired transfer.
    int budget=busy.at ? busy.quota(jobs,count,load>=0,a[0].shape[il].shard.bytes,a[1].shape[il].shard.bytes) :
        std::min(scratch_limit,balance_fetch?(jobs+(load>=0)+(count-jobs)/2)/(fp16?2:3):(count<9?0:count/4));
    if (learning()) {
        int extra[N],n=0;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i])
            extra[n++]=start[i+1]-start[i]-1;
        std::sort(extra,extra+n,[](int a,int b){return a>b;});
        budget=busy.price(cpu_cost[il]?int(cpu_cost[il]+.5f):170,jobs,count,extra,load>=0,
                          a[0].shape[il].shard.bytes,a[1].shape[il].shard.bytes);
    }
    int fetch=budget-(load>=0);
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
    if (learning()) {
        run_jobs=run_extra=0;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
            ++run_jobs;
            run_extra+=start[i+1]-start[i]-1;
        }
    }
}

int TpRoutes::select(int il,Tier& tier,Tier::Lookup& lk,const int* start,int segments) {
    const auto policy=core::tp_busy::busy();
    busy=policy.active(segments) && balance_fetch && scratch_limit && load_mode==3 ?
         policy : core::tp_busy::BusyPlan{};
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
        int count=0,jobs=0;
        for (int i=0;i<lk.k;++i) if (!lk.dropped[i] && !lk.dev[i]) {
            count+=start[i+1]-start[i];
            ++jobs;
        }
        cpu_jobs+=jobs;
        demand+=start[lk.k];
        cpu_rows+=count;
        heavy+=count>=9;
        if (il==L-1) {
            if (compact && a[0].filling && !reported_full) {
                int filled=0;
                for (int i=0;i<L;++i) filled+=a[0].width(i);
                if (filled==slots()) {
                    reported_full=true;
                    basalt::log::info("basalt deepseek41","TP compact filled %d",filled);
                }
            }
            basalt::log::info("basalt deepseek41","TP survey %lld rows %lld CPU %lld jobs %lld heavy %lld hits %lld admit %lld staged %lld",
                (long long)slots(),(long long)demand,(long long)cpu_rows,(long long)cpu_jobs,(long long)heavy,
                (long long)hits,(long long)promotions,(long long)staged);
            demand=cpu_rows=cpu_jobs=heavy=0;
        }
    }
    return load;
}

bool TpRoutes::decode(int il,int T,const Tier::Lookup& lk,const int* start,const int* tok,const int* row,
            const void* q8,void* left_scratch,float* left,cudaStream_t st,std::string& err,int load,
            cudaEvent_t rows_ready) {
    if (incomplete) return fail(err,"incomplete paired admission");
    if (a[0].extended) return fail(err,"prompt cache still active at decode");
    if (a[1].overlay && T>prefillp::kShortChunk) return fail(err,"decode overlaps peer cache");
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
    const bool push=push_rows && T*K<=capacity;
    const int b=2*ng,n=b+ng+1,d=n+1,t=d+ne;
    // The batch's row event follows the preceding layer's reduction and
    // this layer's quantization. Neither the peer nor the DMA engines
    // depend on the shared expert subsequently queued on the owner.
    const bool fork=row_fork && rows_ready;
    const auto ready=fork?rows_ready:a[0].ready;
    if (!fork && cudaEventRecord(ready,st)!=cudaSuccess) return fail(err,"decode fork");
    row_forks+=fork;
    // The peer may already own a staged half. Start the link with
    // more bytes first; the reduction below still waits for both.
    int first_rank=1;
    const bool reuse=wide(core::tp_busy::Peer) && !prefetch;
    if ((busy.link || reuse) && overlap) {
        int peer_uploads=ng-resident;
        for (int j=resident;j<ng;++j)
            if (a[1].at(il,expert[j]) && !a[0].at(il,expert[j])) --peer_uploads;
        if (reuse && load>=0) {
            peer_uploads-=displaced_slot>=0;
            for (int j=0;j<n_extra;++j) peer_uploads-=extra[j].tail>=0;
        }
        first_rank=int(peer_uploads*a[1].shape[il].shard.bytes >= (ng-resident)*a[0].shape[il].shard.bytes);
    }
    const int limit=busy.at?busy.fetch:scratch_limit;
    for (int r:{first_rank,1-first_rank}) {
        auto& x=a[r];
        core::OnDevice here(x.dev);
        cudaStream_t s=r?x.run:st;
        if (r) {
            if (cudaStreamWaitEvent(s,ready)!=cudaSuccess) return fail(err,"decode wait");
            kernels::copy_from_mapped((float*)x.xq,(const float*)q8,fp16?(size_t)D*T/2:kernels::native_q8_1_bytes(D,T)/4,s);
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
            g.src[uploads]=x.source[il][move.expert];
            auto* dest=g.dst[uploads]=x.at(il,index[il][move.expert]);
            if (!g.src[uploads] || !dest) return fail(err,"missing paired admission");
            if (r && move.tail>=0) {
                // The incoming expert used to occupy a peer-only slot.
                // Move its victim there before replacing the paired copy.
                auto* tail=x.at(il,move.tail);
                if (!tail || tail==dest) return fail(err,"lost peer-only slot");
                const int words=(int)(x.shape[il].shard.bytes/4);
                // Bank 1 is idle during decode. Preserve the incoming
                // peer half before moving its victim. The next move
                // may itself read this tail, so finish in stream order.
                auto* tmp=reinterpret_cast<float*>(x.bank[1]);
                if (reuse) copy_rows(reinterpret_cast<const float*>(tail),tmp,words,upload);
                copy_rows(reinterpret_cast<const float*>(dest),reinterpret_cast<float*>(tail),words,upload);
                if (reuse) {
                    copy_rows(tmp,reinterpret_cast<float*>(dest),words,upload);
                    ++local_moves;
                    continue;
                }
            }
            ++uploads;
        }
        int plan[6*M+4];
        for (int j=0;j<ng;++j) {
            auto* w=x.at(il,expert[j]);
            if (!w) {
                if (!limit || uploads>=limit) return fail(err,"missing paired expert");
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
        const auto launch=[&](int group,const int* starts,const int* count,int offset,int groups,int entries) {
            const auto& layout=x.shape[il].shard;
            const auto* blobs=(const unsigned long long*)p+group;
            auto* scratch=static_cast<float*>(r?x.scratch:left_scratch);
            if (fp16) {
                // The native workspace has at least three float planes.
                // Reuse the third for the half intermediate.
                fp16_group(layout,clamp[il],blobs,starts,p+d+offset,p+t+offset,groups,entries,r?x.xq:q8,
                           scratch,scratch+2*entries*layout.n_ff,r?x.rows:left,s);
            } else {
                kernels::native_expert_grouped_clamped(layout,clamp[il],blobs,starts,count,p+d+offset,p+t+offset,
                    groups,entries,r?x.xq:q8,scratch,r?x.rows:left,s);
            }
        };
        launch(0,p+b,p+n,0,plan[n],first);
        const bool partial=r && push && overlap && wide(core::tp_busy::SendHits);
        if (partial) {
            tp_send_rows(a[0].partial,x.rows,p+d,first,s);
            early_returns+=first;
        }
        if (overlap) {
            if (cudaStreamWaitEvent(s,x.filled[0])!=cudaSuccess) return fail(err,"admission join");
            launch(resident,p+tail+1,p+tail,first,ng-resident,ne-first);
        }
        // Send completed FP32 outputs in one contiguous transfer. CPU
        // positions are holes in this scratch copy; only the listed
        // destinations participate in the reduction on the owner.
        if (r && push) {
            if (partial) tp_send_rows(a[0].partial,x.rows,p+d+first,ne-first,s);
            else kernels::copy_from_mapped(a[0].partial,x.rows,T*K*D,s);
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

}  // namespace basalt::models::deepseek41
