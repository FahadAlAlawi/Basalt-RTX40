// Both shard widths, empty experts, permutations and tile boundaries.
// Use the pack's actual IQ weights and deterministic, local inputs.
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/deepseek41/tp_routes.hpp"
#include <iostream>
#include <set>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
using namespace basalt;
using namespace basalt::models::deepseek41;
namespace cpu=basalt::kernels::cpu;
constexpr int D=5120,F=2304;

static void need(bool ok,const std::string& why) { if (!ok) throw std::runtime_error(why); }
static void ck(cudaError_t rc) { need(rc==cudaSuccess,cudaGetErrorString(rc)); }
struct Arena {
    std::vector<void*> blocks;
    template<class T> T* make(size_t count,const T* src=nullptr) {
        T* p=nullptr;
        ck(cudaMalloc(&p,sizeof(T)*count));
        blocks.push_back(p);
        if (src) ck(cudaMemcpy(p,src,count*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (auto p:blocks) cudaFree(p); }
};

static void check_plans(const Pack& pack) {
    std::ifstream file(pack.experts_range.path,std::ios::binary);
    constexpr int C=4,G=8,N=97;
    constexpr int starts[G+1]={0,33,64,64,81,85,96,96,97};
    constexpr int ids[G]={0,1,-1,2,3,4,-1,5};
    static_assert(N>=G*12 && starts[G]==N);
    std::mt19937 rng(1214);
    int checked=0;
    long long matches=0;
    for (int il=0;il<40;++il) {
        const auto& e=pack.experts[il];
        cpu::NativeFmt f;
        std::string err;
        need(cpu::native_fmt(e.gu_type,e.d_type,D,F,f,err,pack.geo.clamp_exp[il]),err);
        need(cpu::native_fp16_split(f,(il&1)?1024:1280,err),err);
        const int cut=f.fp16_split;
        need(f.bytes==e.blob_bytes && !e.has_per_expert(),"pack layout");
        float x[C][D];
        uint16_t act[C][D];
        for (int i=0;i<C;++i) {
            for (float& v:x[i]) v=(int(rng()%4096)-2048)/2048.f;
            cpu::native_quant_act(f,x[i],act[i]);
        }
        for (int context=0;context<C;++context) {
            std::vector<uint8_t> packed(6*f.bytes);
            uint16_t mid[6][C][F];
            float out[6][C][D],sum[N][D]{};
            int tok[N],dst[N];
            std::set<int> experts;
            for (int g=0;g<G;++g) {
                const int i=ids[g];
                if (i<0) continue;
                const int id=(il*7+context*13+i*47)%384;
                need(id>=0 && id<384 && experts.insert(id).second,"top six");
                auto* p=packed.data()+i*f.bytes;
                file.seekg(pack.experts_range.offset+e.offset+id*f.bytes);
                file.read((char*)p,f.bytes);
                need(bool(file),"packed expert");
                float ff[C][F],paired[C][D];
                float *fp[C],*op[C],*pp[C];
                const void *ax[C],*hx[C];
                for (int t=0;t<C;++t) {
                    fp[t]=ff[t]; op[t]=out[i][t]; pp[t]=paired[t];
                    ax[t]=act[t]; hx[t]=mid[i][t];
                    cpu::native_gu_rows(f,p,&ax[t],1,&fp[t],0,F);
                    cpu::native_quant_h(f,ff[t],mid[i][t]);
                    cpu::native_down_rows(f,p,&hx[t],1,&op[t],0,D);
                }
                cpu::native_gu_rows(f,p,ax,C,fp,0,F);
                for (int t=0;t<C;++t) cpu::native_quant_h(f,ff[t],mid[i][t]);
                cpu::native_down_rows(f,p,hx,C,pp,0,D);
                need(!std::memcmp(paired,out[i],sizeof paired),"CPU grouped vs single");
                for (int j=starts[g];j<starts[g+1];++j) {
                    tok[j]=(context+j-starts[g])%C;
                    dst[j]=(j*37+13)%N;
                }
            }
            for (int side:{0,1}) {
                ck(cudaSetDevice(side));
                const int off=side?cut:0,width=side?F-cut:cut;
                auto k=kernels::native_expert_layout(e.gu_type,e.d_type,D,width);
                Arena mem;
                unsigned long long ptr[G]{};
                auto* bank=mem.make<uint8_t>(6*k.bytes);
                for (int g=0;g<G;++g) {
                    const int i=ids[g];
                    ptr[g]=(unsigned long long)bank;
                    if (i<0) continue;
                    auto* p=bank+i*k.bytes;
                    ptr[g]=(unsigned long long)p;
                    const auto* b=packed.data()+i*f.bytes;
                    ck(cudaMemcpy(p,b+off*f.gu_row,k.up_off,cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(p+k.up_off,b+f.up_off+off*f.gu_row,k.up_off,cudaMemcpyHostToDevice));
                    ck(cudaMemcpy2D(p+k.down_off,k.d_row,b+f.down_off+off*f.d_row/F,
                                    f.d_row,k.d_row,D,cudaMemcpyHostToDevice));
                }
                const auto blobs=mem.make<unsigned long long>(G,ptr);
                const auto bounds=mem.make<int>(G+1,starts),dest=mem.make<int>(N,dst),src=mem.make<int>(N,tok);
                auto* q=mem.make<uint16_t>(D*C);
                fp16_stage(mem.make<float>(D*C,&x[0][0]),nullptr,q,D*C,nullptr);
                auto *h=mem.make<uint16_t>(N*width);
                auto *gu=mem.make<float>(2*N*width),*y=mem.make<float>(N*D);
                std::vector<float> yhost(N*D);
                std::vector<uint16_t> hhost(N*width);
                ck(cudaMemset(h,255,N*width*2));
                ck(cudaMemset(y,255,N*D*4));
                fp16_group(k,f.swiglu_limit,blobs,bounds,dest,src,G,N,q,gu,h,y,nullptr);
                ck(cudaGetLastError());
                ck(cudaMemcpy(hhost.data(),h,N*width*2,cudaMemcpyDeviceToHost));
                ck(cudaMemcpy(yhost.data(),y,N*D*4,cudaMemcpyDeviceToHost));
                for (int g=0;g<G;++g)
                    for (int j=starts[g];j<starts[g+1];++j) {
                        need(!std::memcmp(hhost.data()+j*width,mid[ids[g]][tok[j]]+off,width*2),"hidden");
                        for (int d=0;d<D;++d) sum[j][d]+=yhost[dst[j]*D+d];
                    }
            }
            for (int g=0;g<G;++g)
                for (int j=starts[g];j<starts[g+1];++j) {
                    need(!std::memcmp(sum[j],out[ids[g]][tok[j]],sizeof sum[j]),"CPU and joined GPU");
                    matches+=D;
                }
            checked+=6;
        }
    }
    std::cout<<"DECODE plans="<<C*40*2<<" entries="<<C*40*2*N
             <<" cpu_groups="<<checked<<" outputs="<<matches<<std::endl;
}

int main(int argc,char** argv) try {
    need(argc==2,"pass the DeepSeek 1214 IQ3 pack");
    Pack pack;
    std::string err;
    need(open_pack(argv[1],pack,err),err);
    need(pack.experts.size()==40 && pack.geo.clamp_exp.size()==40 && pack.geo.n_expert==384 &&
         pack.geo.n_ff_exp==F && pack.geo.n_embd==D,"expected the 1214 layout");
    check_plans(pack);
    return 0;
} catch (const std::exception& e) {
    std::cerr<<"FAILED "<<e.what()<<std::endl;
    return 1;
}
