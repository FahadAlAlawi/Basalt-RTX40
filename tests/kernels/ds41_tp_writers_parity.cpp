// CT 200 only. Check the actual 1214 paired decode against an all-resident
// reference. No model sessions, no customer data and no generated token IDs.
#include "basalt/core/card_link.hpp"
#include "basalt/core/loader.hpp"
#include "models/deepseek41/tp_routes.hpp"
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>

namespace basalt::models::deepseek41 {
using Plan=core::tp_busy::BusyPlan;
static void need(bool ok,const std::string& why) { if (!ok) throw std::runtime_error(why); }
static void ck(cudaError_t e) { need(e==cudaSuccess,cudaGetErrorString(e)); }
struct RouteProbe {
    static constexpr int D=5120, K=6, T=16, M=K*T, Hot=64, N=112;
    static void run(const Pack& pack) {
        TpRoutes tp;
        std::string err;
        need(tp.init(pack,0,1,err,512),err);
        need(tp.adaptive && tp.load_mode==3 && tp.balance_fetch && tp.push_rows && tp.placement==5,"environment");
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
        constexpr auto bytes=M*D*sizeof(float);
        std::vector<float> input(T*D),ref(M*D),got(M*D);
        std::mt19937 rng(1214);
        for (auto& v:input) v=std::uniform_real_distribution<float>(-1,1)(rng);
        need(a.alloc(x,T*D*4) && a.alloc(out,bytes),"activation");
        ck(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
        kernels::quantize_q8_1_rows(x,T,D,a.xq,st);
        ck(cudaStreamSynchronize(st));
        int cases=0,checked=0,untouched=0,max_upload=0;
        for (int il:{0,1,11,19,26,36,38,39}) {
            const auto& el=pack.experts[il];
            file.seekg(pack.experts_range.offset+el.offset);
            file.read((char*)host,N*el.blob_bytes);
            need(!!file,"expert read");
            auto reset=[&] {
                tp.age[il]=0;
                for (int e=0;e<384;++e) {
                    tp.id[il][e]=tp.index[il][e]=tp.profile[il][e]=e;
                    tp.last[il][e]=tp.frequency[il][e]=0;
                }
                for (auto& z:tp.a) {
                    core::OnDevice dev(z.dev);
                    z.shape[il].offset=0;
                    need(z.width(il)==N,"reference width");
                    for (int j=0;j<N;j+=16) {
                        auto g=z.shape[il].gather;
                        for (int i=0;i<16;++i) {
                            g.src[i]=z.source[il][j+i]=host+(j+i)*el.blob_bytes;
                            g.dst[i]=z.at(il,j+i);
                        }
                        tp_gather(g,16,z.copy);
                    }
                    ck(cudaStreamSynchronize(z.copy));
                }
            };
            for (int cold:{6,18,42}) {
                int start[M+1]{},tok[M]{},dst[M]{};
                core::ExpertTier::Lookup base{};
                base.k=48+cold;
                for (int j=0;j<base.k;++j) {
                    base.experts[j]=j<48?j:Hot+j-48;
                    start[j+1]=start[j]+1+(j<M-base.k);
                }
                need(start[base.k]==M,"entries");
                for (int j=0;j<M;++j) { tok[j]=j%T; dst[j]=(j%T)*K+j/T; }
                reset();
                auto all=base;
                for (int i=0;i<all.k;++i) all.dev[i]=a.at(il,all.experts[i]);
                need(tp.decode(il,T,all,start,tok,dst,a.xq,a.scratch,out,st,err),err);
                ck(cudaStreamSynchronize(st));
                ck(cudaMemcpy(ref.data(),out,bytes,cudaMemcpyDeviceToHost));
                for (Plan policy:{Plan{8,1,4,0},Plan{8,1,6,0},Plan{8,1,12,32},Plan{8,1,16,20}}) {
                    reset();
                    auto lk=base;
                    const auto left=a.pages, right=tp.a[1].pages;
                    a.pages.resize(Hot/4);
                    tp.a[1].pages.resize((Hot+8)/4);
                    tp.busy=policy;
                    const int load=tp.candidate(il,lk,start,T);
                    need(load>=Hot,"primary promotion");
                    for (int j=0;j<lk.k;++j) {
                        const int e=lk.experts[j];
                        lk.dev[j]=a.at(il,tp.index[il][e]);
                        if (!lk.dev[j]) lk.host[j]=a.source[il][e];
                    }
                    tp.misses=cold-1;
                    tp.stage_misses(il,lk,start,load);
                    const int moved=int(cold-tp.misses);
                    need(moved>=1 && moved<=policy.fetch && tp.n_extra<moved,"upload count");
                    max_upload=std::max(max_upload,moved);
                    ck(cudaMemsetAsync(out,255,bytes,st));
                    need(tp.decode(il,T,lk,start,tok,dst,a.xq,a.scratch,out,st,err,load),err);
                    ck(cudaStreamSynchronize(st));
                    ck(cudaMemcpy(got.data(),out,bytes,cudaMemcpyDeviceToHost));
                    a.pages=left;
                    tp.a[1].pages=right;
                    for (int i=0;i<lk.k;++i) for (int j=start[i];j<start[i+1];++j) {
                        const int at=D*dst[j];
                        if (lk.dev[i]) {
                            need(std::isfinite(got[at]) && !std::memcmp(got.data()+at,ref.data()+at,D*4),"changed GPU row");
                            ++checked;
                        } else {
                            need(lk.host[i] && std::all_of(got.begin()+at,got.begin()+at+D,[](float v){return std::isnan(v);}),
                                 "CPU row overwritten");
                            ++untouched;
                        }
                    }
                    for (int i=0;i<N;++i) need(tp.id[il][tp.index[il][i]]==i,"permutation");
                    ++cases;
                }
            }
        }
        ck(cudaFreeHost(host));
        need(max_upload==16 && checked+untouched==cases*M && untouched>0,"coverage");
        std::printf("PASS writer cases %d exact %d cpu_holes %d max_upload %d\n",cases,checked,untouched,max_upload);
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
