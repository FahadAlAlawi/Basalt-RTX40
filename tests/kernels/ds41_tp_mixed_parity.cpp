// A second parity probe for the busy-writer patch. Compare each output
// against the same device's all-resident GPU or all-cold CPU calculation.
#include "basalt/core/card_link.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/deepseek41/tp_routes.hpp"
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>

namespace basalt::models::deepseek41 {
using Plan=core::tp_busy::BusyPlan;
namespace cpu=kernels::cpu;
static void need(bool ok,const std::string& why) { if (!ok) throw std::runtime_error(why); }
static void ck(cudaError_t e) { need(e==cudaSuccess,cudaGetErrorString(e)); }
struct RouteProbe {
    static constexpr int D=5120,K=6,MaxT=32,M=K*MaxT,N=128,Hot=64,Hits=48;
    static void run(const Pack& pack) {
        TpRoutes tp;
        std::string err;
        need(tp.init(pack,0,1,err,512),err);
        need(tp.load_mode==3 && tp.placement==5 && tp.balance_fetch && tp.push_rows && tp.adaptive,"settings");
        need(core::tp_busy::wide_options==255 && tp.row_fork,"wide settings");
        int tails=0,cut_layers=0;
        auto& a=tp.a[0];
        auto st=a.run;
        size_t largest=0;
        for (const auto& e:pack.experts) largest=std::max(largest,(size_t)e.blob_bytes);
        uint8_t* host=nullptr;
        ck(cudaHostAlloc(&host,N*largest,cudaHostAllocMapped|cudaHostAllocPortable));
        for (auto& z:tp.a) {
            core::OnDevice dev(z.dev);
            const auto gran=core::vmm::granularity();
            need(core::vmm::release_range(z.base,z.stride*(TpRoutes::MaxMapped/4)),"release");
            z.stride=(4*largest+gran-1)/gran*gran;
            z.base=core::vmm::reserve(z.stride*(TpRoutes::MaxMapped/4));
            for (int j=0;j<N/4;++j) need(z.grow(),"map");
        }
        std::ifstream file(pack.experts_range.path,std::ios::binary);
        float *x=nullptr,*out=nullptr;
        need(a.alloc(x,MaxT*D*4) && a.alloc(out,M*D*4),"allocation");
        std::vector<float> input(MaxT*D),gpu(M*D),ram(M*D),all_gpu(M*D),all_cpu(M*D);
        std::mt19937 rng(411214);
        for (auto& v:input) v=std::uniform_real_distribution<float>(-1,1)(rng);
        ck(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        kernels::quantize_q8_1_rows(x,MaxT,D,a.xq,st);
        ck(cudaStreamSynchronize(st));
        alignas(64) uint8_t act[MaxT][cpu::kNativeActBytes];
        auto pool=std::make_unique<cpu::ExpertPool>(8);
        int cases=0,cpu_rows=0,gpu_rows=0,scratch=0,peer_only=0,retained=0,max_fetch=0;
        for (int il:{0,1,11,19,26,36,38,39}) {
            const auto& el=pack.experts[il];
            file.seekg(pack.experts_range.offset+el.offset);
            file.read((char*)host,N*el.blob_bytes);
            need(!!file,"read");
            cpu::NativeFmt fmt;
            need(cpu::native_fmt(el.gu_type,el.d_type,D,2304,fmt,err,tp.clamp[il]),err);
            for (int t=0;t<MaxT;++t) cpu::native_quant_act(fmt,input.data()+t*D,act[t]);
            auto reset=[&] {
                tp.age[il]=0;
                for (int e=0;e<384;++e) {
                    tp.id[il][e]=tp.index[il][e]=tp.profile[il][e]=e;
                    tp.last[il][e]=0;
                    // Victims cost two: keep at most three admissions and
                    // exercise ordinary scratch plus peer-only scratch.
                    tp.frequency[il][e]=e<Hot?2:(e<Hot+3?4:e<Hot+5?1:0);
                }
                for (auto& z:tp.a) {
                    core::OnDevice dev(z.dev);
                    z.shape[il].offset=0;
                    need(z.width(il)==N,"full prefix");
                    for (int j=0;j<N;j+=16) {
                        auto g=z.shape[il].gather;
                        for (int k=0;k<16;++k) {
                            g.src[k]=z.source[il][j+k]=host+(j+k)*el.blob_bytes;
                            g.dst[k]=z.at(il,j+k);
                        }
                        tp_gather(g,16,z.copy);
                    }
                    ck(cudaStreamSynchronize(z.copy));
                }
            };
            for (int t:{16,32}) for (int cold:{8,24,48}) {
                const int entries=t*K;
                const size_t bytes=entries*D*sizeof(float);
                int start[M+1]{},tok[M]{},dst[M]{};
                core::ExpertTier::Lookup base{};
                base.k=Hits+cold;
                reset();
                for (int j=0;j<base.k;++j) {
                    const int e=base.experts[j]=j<Hits?j:Hot+j-Hits;
                    start[j+1]=(j+1)*entries/base.k;
                    if (j<Hits) base.dev[j]=a.at(il,e);
                    else base.host[j]=a.source[il][e];
                }
                for (int j=0;j<entries;++j) { tok[j]=j%t; dst[j]=tok[j]*K+j/t; }
                cpu::ExpertJobMulti jobs[M]{};
                auto prepare=[&](auto& lk,auto& dest) {
                    std::fill(dest.begin(),dest.end(),NAN);
                    int n=0;
                    for (int i=0;i<lk.k;++i) if (!lk.dev[i]) {
                        auto& job=jobs[n++];
                        job={};
                        job.blob=lk.host[i];
                        need(job.blob && start[i+1]-start[i]<=cpu::MAXT,"CPU input");
                        for (int j=start[i];j<start[i+1];++j) {
                            job.nact[job.nt]=act[tok[j]];
                            job.out[job.nt++]=dest.data()+dst[j]*D;
                        }
                    }
                    return n;
                };
                need(prepare(base,all_cpu)==cold,"reference jobs");
                core::tp_busy::wide_cpu_cuts=false;
                tp.busy={};
                pool->run_split_multi_native(fmt,jobs,cold);
                auto resident=base;
                for (int i=0;i<resident.k;++i) resident.dev[i]=a.at(il,resident.experts[i]);
                need(tp.decode(il,t,resident,start,tok,dst,a.xq,a.scratch,out,st,err),err);
                ck(cudaStreamSynchronize(st));
                ck(cudaMemcpy(all_gpu.data(),out,bytes,cudaMemcpyDeviceToHost));
                for (Plan policy:{Plan{8,1,4,0},Plan{8,1,6,0},Plan{8,1,16,0},Plan{8,1,16,42},
                                  Plan{8,1,16,32},Plan{8,1,16,24}}) {
                    reset();
                    auto lk=base;
                    const auto left=a.pages, right=tp.a[1].pages;
                    a.pages.resize(Hot/4);
                    tp.a[1].pages.resize((Hot+8)/4);
                    tp.busy=policy;
                    const int load=tp.candidate(il,lk,start,16);
                    need(load>=Hot,"promotion");
                    for (int j=0;j<lk.k;++j) {
                        const int e=lk.experts[j];
                        lk.dev[j]=a.at(il,tp.index[il][e]);
                        lk.host[j]=lk.dev[j]?nullptr:a.source[il][e];
                    }
                    tp.misses=cold-1;
                    tp.stage_misses(il,lk,start,load);
                    const int n=prepare(lk,ram);
                    const int transfers=cold-n;
                    need(n==tp.misses && transfers<=policy.fetch && tp.n_extra<=4,"quota");
                    max_fetch=std::max(transfers,max_fetch);
                    retained+=tp.n_extra;
                    for (int j=Hits;j<lk.k;++j) if (lk.dev[j]) {
                        const int slot=tp.index[il][lk.experts[j]];
                        if (slot>=Hot) {
                            ++scratch;
                            peer_only+=tp.a[1].at(il,slot)!=nullptr;
                        }
                    }
                    ck(cudaMemsetAsync(out,255,bytes,st));
                    ck(cudaEventRecord(a.ready,st));
                    core::tp_busy::wide_cpu_cuts=tp.cpu_cuts();
                    cut_layers+=n>=4 && core::tp_busy::wide_cpu_cuts;
                    const bool started=pool->start_split_multi_native(fmt,jobs,n);
                    const bool ok=tp.decode(il,t,lk,start,tok,dst,a.xq,a.scratch,out,st,err,load,a.ready);
                    if (started) pool->finish_split_multi_native();
                    if (tp.learning()) tp.observe_cpu(il,n*183);
                    need(ok,err);
                    ck(cudaStreamSynchronize(st));
                    ck(cudaMemcpy(gpu.data(),out,bytes,cudaMemcpyDeviceToHost));
                    // Read back displaced victims as well as the live GPU outputs.
                    {
                        auto& peer=tp.a[1];
                        core::OnDevice dev(peer.dev);
                        auto g=peer.shape[il].gather;
                        std::vector<uint8_t> blob(peer.shape[il].shard.bytes);
                        for (int j=Hot;j<Hot+8;++j) if (tp.id[il][j]!=j) {
                            const auto* src=host+tp.id[il][j]*el.blob_bytes;
                            ck(cudaMemcpy(blob.data(),peer.at(il,j),blob.size(),cudaMemcpyDeviceToHost));
                            need(!std::memcmp(blob.data(),src+g.offset,g.half),"victim gate");
                            need(!std::memcmp(blob.data()+g.half,src+g.up+g.offset,g.half),"victim up");
                            for (int r=0;r<D;++r)
                                need(!std::memcmp(blob.data()+2*g.half+r*g.width,src+g.down+r*g.pitch+g.col,g.width),"victim down");
                            ++tails;
                        }
                    }
                    for (int j=0;j<N;++j) need(tp.id[il][tp.index[il][j]]==j,"permutation");
                    a.pages=left;
                    tp.a[1].pages=right;
                    for (int i=0;i<lk.k;++i) for (int j=start[i];j<start[i+1];++j) {
                        const int at=D*dst[j];
                        const bool device=lk.dev[i]!=nullptr;
                        const auto* expected=(device?all_gpu:all_cpu).data()+at;
                        const auto* result=(device?gpu:ram).data()+at;
                        const auto* hole=(device?ram:gpu).data()+at;
                        need(std::all_of(hole,hole+D,[](float x){return std::isnan(x);}),"duplicate row");
                        need(std::all_of(result,result+D,[](float x){return std::isfinite(x);}),"nonfinite");
                        need(!std::memcmp(result,expected,D*sizeof(float)),device?"GPU mismatch":"CPU mismatch");
                        ++(device?gpu_rows:cpu_rows);
                    }
                    ++cases;
                }
            }
        }
        ck(cudaFreeHost(host));
        need(cases==288 && max_fetch==16 && cpu_rows+gpu_rows==cases*144 && cpu_rows && gpu_rows &&
             scratch>peer_only && peer_only && retained,"coverage");
        need(tails && tails==tp.local_moves && tp.ties && tp.calibrated && tp.early_returns &&
             tp.row_forks==cases && cut_layers,"wide coverage");
        std::printf("COVER %d %lld %lld %lld %lld %d\n",tails,(long long)tp.ties,(long long)tp.calibrated,(long long)tp.early_returns,(long long)tp.row_forks,cut_layers);
        std::printf("PASS mixed cases %d CPU %d GPU %d scratch %d peer_only %d retained %d max_fetch %d\n",
                    cases,cpu_rows,gpu_rows,scratch,peer_only,retained,max_fetch);
    }
};
}
int main(int argc,char** argv) try {
    using namespace basalt;
    using namespace basalt::models::deepseek41;
    if (argc!=2) return 2;
    Pack pack;
    std::string err;
    need(open_pack(argv[1],pack,err),err);
    core::Loader loader(4);
    need(loader.prepare({0,1},err),err);
    ck(cudaSetDevice(0));
    need(core::can_access_peer(0,1) && core::can_access_peer(1,0),"peer access");
    RouteProbe::run(pack);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 1;
}
