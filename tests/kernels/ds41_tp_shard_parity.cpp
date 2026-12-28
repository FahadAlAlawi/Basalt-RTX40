// Compare the real 1214 head and routed-expert paths with full, unpartitioned
// CUDA operations. No prompts, logits or external client credentials are used.
#include "models/deepseek41/tp_heads.hpp"
#include "models/deepseek41/tp_routes.hpp"
#include <cstdio>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

using namespace basalt;
using namespace basalt::models::deepseek41;
namespace mq=basalt::prefill::mmq;
constexpr int D=5120,F=2304,A=8192,Q=32768,K=6;
static std::mt19937 rnd(1214);
static cudaStream_t st;
static int failures=0;
static void ck(cudaError_t result) {
    if (result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
static void need(bool ok,const std::string& e) { if (!ok) throw std::runtime_error(e); }
struct Arena {
    std::vector<void*> blocks;
    template<class T> T* make(size_t count) {
        T* x=nullptr;
        ck(cudaMalloc(&x,count*sizeof(T)));
        blocks.push_back(x);
        return x;
    }
    template<class T> T* upload(const std::vector<T>& h) {
        T* p=make<T>(h.size());
        ck(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
        return p;
    }
    ~Arena() { for (auto x:blocks) cudaFree(x); }
};
static double error(int cols,int n,float* ref,float* test,double& peak) {
    std::vector<float> x(cols*n),y(cols*n);
    ck(cudaMemcpyAsync(x.data(),ref,x.size()*4,cudaMemcpyDeviceToHost,st));
    ck(cudaMemcpyAsync(y.data(),test,y.size()*4,cudaMemcpyDeviceToHost,st));
    ck(cudaStreamSynchronize(st));
    double ss=0,dd=0;
    peak=0;
    for (size_t i=0;i<x.size();++i) {
        const double v=x[i],e=y[i]-v;
        ss+=v*v; dd+=e*e; peak=std::max(peak,std::abs(e));
    }
    need(ss>0 && std::isfinite(ss) && std::isfinite(dd),"nonfinite or empty output");
    return std::sqrt(dd/ss);
}
static void compare(const char* kind,int il,int n,int pass,float* ref,float* test,bool prompt) {
    double peak;
    double rel=error(D,n,ref,test,peak);
    std::printf("%s layer %d rows %d prompt %d pass %d rel %.9g max %.9g\n",kind,il,n,prompt,pass,rel,peak);
    if (!(rel<(prompt?5e-4:2e-5))) ++failures;
}
struct Graph {
    cudaGraphExec_t graph=nullptr;
    template<class Func> void run(int pass,Func fn) {
        if (!pass) return fn();
        if (!graph) {
            ck(cudaStreamSynchronize(st));
            ck(cudaStreamBeginCapture(st,cudaStreamCaptureModeRelaxed));
            fn();
            cudaGraph_t capture;
            ck(cudaStreamEndCapture(st,&capture));
            ck(cudaGraphInstantiateWithFlags(&graph,capture,cudaGraphInstantiateFlagUseNodePriority));
            ck(cudaGraphDestroy(capture));
        }
        ck(cudaGraphLaunch(graph,st));
    }
    ~Graph() { if (graph) cudaGraphExecDestroy(graph); }
};
static void data(float* x,int n) {
    std::vector<float> a(n);
    for (auto& v:a) v=std::uniform_real_distribution<float>(-1.5f,1.5f)(rnd);
    ck(cudaMemcpyAsync(x,a.data(),n*4,cudaMemcpyHostToDevice,st));
    ck(cudaStreamSynchronize(st));
}
static void heads(const Pack& pack,core::Loader& loader) {
    model::GpuCards cards;
    cards.mode=program::GpuMode::Tensor;
    cards.cards.resize(2);
    cards.cards[1].device=1;
    TpPair pair;
    TpHeads split(pair);
    core::LoadPlan plan;
    std::string err;
    int file=plan.file(pack.gguf_path);
    need(pair.plan(pack,cards,0,file,plan,err),err);
    need(split.plan(pack,file,plan,err),err);
    need(loader.run(plan,err) && pair.attach(err),err);
    for (int il:{0,2,39}) {
        Arena base;
        core::LoadPlan control;
        auto weight=[&](const char* name) {
            const auto& t=*pack.find(il,name);
            core::LoadItem item;
            item.file=control.file(pack.gguf_path); item.off=t.offset;
            item.dev=base.make<uint8_t>(t.bytes); item.bytes=t.bytes;
            control.add(item); return static_cast<uint8_t*>(item.dev);
        };
        auto* qb=weight("attn_q_b.weight");
        auto* oa=weight("attn_output_a.weight");
        auto* ob=weight("attn_output_b.weight");
        auto* sinks=(float*)weight("attn_sinks.weight");
        need(loader.run(control,err),err);
        const int ratio=pack.geo.compress_ratio[il];
        for (int size:{1,3,8,17,64,-73,-1024}) {
            const int n=std::abs(size),p0=1024,cap=1152,lim=ratio?(p0+n)/ratio:1;
            const bool prompt=size<0;
            Arena v;
            auto* x=v.make<float>(n*1280);
            auto* q=v.make<float>(n*Q);
            auto* a=v.make<float>(n*Q);
            auto* o=v.make<float>(n*A);
            auto* q8=v.make<uint8_t>(mq::q8_bytes(n,1280));
            auto* aq=v.make<uint8_t>(mq::q8_bytes(n*8,4096));
            auto* ref=v.make<float>(n*D);
            auto* test=v.make<float>(n*D);
            auto* ws=v.make<float>(sparse_mqa_workspace_floats(8,512));
            std::vector<uint8_t> window(cap*kWinRowBytes),compressed(lim*kCompRowBytes);
            for (int i=0;i<cap*kWinRowBytes;++i)
                window[i]=i%kWinRowBytes>=512?121:(rnd()%108)+(rnd()%2)*128;
            for (int i=0;i<lim*kCompRowBytes;++i)
                compressed[i]=i%kCompRowBytes>=256?32:rnd()%256;
            std::vector<int> pos(4*n),sel(n*512),identity(8*n),order(8*n),bounds(9);
            for (int i=0;i<n;++i) {
                pos[i]=p0+i; pos[n+i]=(cap-47+7*i)%cap;
                pos[2*n+i]=128-i%31; pos[3*n+i]=ratio?(p0+i+1)/ratio:0;
                for (int j=0;j<512;++j) sel[512*i+j]=(j%13==0)?-1:rnd()%(lim+17);
            }
            std::iota(identity.begin(),identity.end(),0);
            for (int i=0;i<8*n;++i) order[i]=(i%n)*8+i/n;
            for (int i=0;i<=8;++i) bounds[i]=i*n;
            auto* ident=v.upload(identity); auto* map=v.upload(order); auto* b=v.upload(bounds);
            auto* dp=v.upload(pos);
            auto* win=v.upload(window); auto* comp=v.upload(compressed);
            auto* ds=ratio?v.upload(sel):nullptr;
            const auto rope=ratio?rope_table_compressed():rope_table_window();
            mq::Context ctx;
            auto mm=[&](const void* w,int rows,int cols,const void* input,float* dst,int groups=1,int first=0,int stride=0) {
                mq::Product p;
                p.w=w; p.type=8; p.w_rows=p.ld_dst=rows; p.w_cols=cols;
                p.n=groups; p.expert_bytes=mq::matrix_bytes(8,rows,cols); p.xq=input;
                if (stride) { p.ld_dst=stride; p.half_output=true; }
                p.ids=groups>1?map+n*first:ident; p.bounds=b; p.max_rows=n; p.total_rows=n*groups;
                p.dst=dst; ctx.run(p,st);
            };
            Graph graph;
            for (int pass=0;pass<(prompt?1:3);++pass) {
                data(x,n*1280);
                ck(cudaMemsetAsync(test,255,n*D*4,st));
                if (prompt) {
                    mq::quantize(x,nullptr,q8,8,1280,1280,n,st);
                    mm(qb,Q,1280,q8,q);
                    rope_rows(q,n*64,512,64,dp,rope,false,st);
                    MqaArgs m;
                    m.n_tokens=n; m.q=q; m.win=win; m.win_cap=cap; m.win_type=LatentType::Fp8;
                    m.win_start=dp+n; m.win_n=dp+2*n;
                    m.comp=comp; m.comp_type=LatentType::Fp4; m.comp_limit=dp+3*n;
                    m.sel=ds; m.n_sel=ratio?512:0; m.sinks=sinks; m.pos=dp; m.rope=rope; m.out=a;
                    sparse_mqa_tc(m,nullptr,st);
                    mq::quantize(a,map,aq,8,4096,4096,n*8,st);
                    mm(oa,1024,4096,aq,o,8);
                    mq::quantize(o,nullptr,aq,8,A,A,n,st);
                    mm(ob,D,A,aq,ref);
                    need(split.prompt(il,il,ratio,p0,true,m,q8,test,st,err),err);
                    // Keep the end-to-end stock check even when the controls
                    // below isolate the two projections on identical inputs.
                    double peak;
                    double stock=error(D,n,ref,test,peak);
                    auto* pairq=v.make<float>(n*Q);
                    for (int r=0;r<2;++r)
                        mm(qb+r*mq::matrix_bytes(8,Q/2,1280),Q/2,1280,q8,pairq+r*Q/2,1,0,Q);
                    rope_rows(pairq,n*64,512,64,dp,rope,false,st);
                    double qdiff=error(Q,n,q,pairq,peak);
                    m.q=pairq;
                    sparse_mqa_tc(m,nullptr,st);
                    mq::quantize(a,map,aq,8,4096,4096,n*8,st);
                    mm(oa,1024,4096,aq,o,8);
                    mq::quantize(o,nullptr,aq,8,A,A,n,st);
                    mm(ob,D,A,aq,ref);
                    double after_q=error(D,n,ref,test,peak);
                    auto* pairo=v.make<float>(n*A);
                    for (int r=0;r<2;++r) {
                        mq::quantize(a,map+r*4*n,aq,8,4096,4096,n*4,st);
                        mm(oa+r*mq::matrix_bytes(8,A/2,4096),1024,4096,aq,pairo,4,r*4);
                    }
                    double odiff=error(A,n,o,pairo,peak);
                    mq::quantize(pairo,nullptr,aq,8,A,A,n,st);
                    mm(ob,D,A,aq,ref);
                    std::printf("ROUND layer %d rows %d q %.9g oa %.9g stock %.9g after_q %.9g\n",il,n,qdiff,odiff,stock,after_q);
                    if (!(stock<5e-4 && qdiff==0 && odiff<1e-5 && after_q==stock)) ++failures;
                } else {
                    kernels::native_quantize_q8_1(x,q8,1280,n,st);
                    kernels::native_mmvq(8,qb,q8,q,1280,Q,n,st);
                    rope_rows(q,n*64,512,64,dp,rope,false,st);
                    MqaBatchArgs m;
                    const int len=n<=kAttnMaxTokens?n:3;
                    m.n_rows=n; m.n_segs=(n+len-1)/len; m.q=q; m.win_cap=cap; m.pos_stride=n;
                    m.win_type=LatentType::Fp8; m.comp_type=LatentType::Fp4;
                    m.sel=ds; m.n_sel=ratio?512:0; m.sinks=sinks; m.qpos=dp; m.rope=rope; m.xq_out=aq;
                    for (int i=0;i<n;++i) {
                        m.row_seg[i]=i/len; m.row_local[i]=i%len;
                        m.seg[i/len]={win,ratio?comp:nullptr,dp+(i/len)*len};
                    }
                    sparse_mqa_batch(m,8,ws,st);
                    attn_out_q8(aq,{oa,8,ob,8},n,aq,o,ref,st);
                    if (m.n_segs==1) {
                        // The unsharded engine dispatches sparse_mqa for a single
                        // segment. Check it separately before using the batch control.
                        MqaArgs one;
                        one.n_tokens=n; one.q=q; one.win=win; one.win_type=m.win_type;
                        one.win_cap=cap; one.win_start=dp+n; one.win_n=dp+2*n;
                        one.sel=ds; one.n_sel=m.n_sel; one.comp=ratio?comp:nullptr;
                        one.comp_type=m.comp_type; one.comp_limit=dp+3*n;
                        one.sinks=sinks; one.pos=dp; one.rope=rope; one.xq_out=aq;
                        sparse_mqa(one,ws,st);
                        attn_out_q8(aq,{oa,8,ob,8},n,aq,o,test,st);
                        double peak;
                        need(error(D,n,ref,test,peak)==0,"single-segment control");
                        std::printf("SINGLE layer %d rows %d pass %d exact\n",il,n,pass);
                        ck(cudaMemsetAsync(test,255,n*D*4,st));
                    }
                    graph.run(pass,[&]{need(split.decode(il,m,q8,test,st,err),err);});
                }
                compare("HEAD",il,n,pass,ref,test,prompt);
            }
        }
    }
}

namespace basalt::models::deepseek41 {
struct RouteProbe {
    static void run(const Pack& pack) {
        std::string err;
        TpRoutes tp;
        need(tp.init(pack,0,1,err,1024),err);
        std::ifstream file(pack.experts_range.path,std::ios::binary);
        // Test resident/streamed experts in a single launch and every type
        // pair in the release. Only the active layer's source bytes are read.
        for (auto& r:tp.a) {
            core::OnDevice here(r.dev);
            const auto granule=core::vmm::granularity();
            need(granule && r.stride%granule==0 && r.stride>=r.page_bytes &&
                 r.stride-r.page_bytes<granule,"local page granularity");
            need(r.grow(),"map local page");
            auto* base=r.at(0,0);
            auto* end=r.at(39,4)+r.shape[39].shard.bytes;
            need(base==r.base && end==base+r.page_bytes && !r.at(0,5),"page boundary");
            ck(cudaMemset(base,0x43,1));
            need(r.grow(),"map second page");
            auto* next=r.at(0,5);
            need(next==base+r.stride && r.at(0,0)==base,"second page offset");
            ck(cudaMemset(next,0x58,1));
            ck(cudaDeviceSynchronize());
            need(r.trim(1) && !r.at(0,5) && r.at(0,0)==base,"shrink pair");
            need(r.grow() && r.at(0,5)==next,"remap at previous address");
            uint8_t before=0;
            ck(cudaMemcpy(&before,base,1,cudaMemcpyDeviceToHost));
            need(before==0x43 && r.trim(0) && !r.at(0,0),"prefix retention");
            need(r.grow() && r.at(0,0)==base,"remap local page");
            need(tp.spread && r.grow(),"second spread page");
            r.filling=true;
            for (int il=0;il<40;++il) {
                need(r.mapped(il)>=6 && r.mapped(il)<=10,"spread width");
                r.visible[il]=4;
            }
            std::printf("VMM rank %d page %zu stride %zu granularity %llu remap ok\n",
                        r.dev,r.page_bytes,r.stride,(unsigned long long)granule);
        }
        std::set<int> layers{0,1,2,5,10,15,25,35,38,39};
        std::set<std::tuple<int,int,int>> covered;
        auto mark=[&](int il) {
            return covered.emplace(pack.experts[il].gu_type,pack.experts[il].d_type,il&1).second;
        };
        for (int il:layers) mark(il);
        for (int il=0;il<40;++il) if (mark(il)) layers.insert(il);
        for (int il:layers) {
            const auto& e=pack.experts[il];
            const size_t bytes=e.blob_bytes;
            uint8_t* host=nullptr;
            ck(cudaHostAlloc(&host,K*bytes,cudaHostAllocMapped|cudaHostAllocPortable));
            file.seekg(pack.experts_range.offset+e.offset);
            file.read((char*)host,K*bytes);
            need(!!file,"expert read");
            Arena v;
            auto* full=v.make<uint8_t>(K*bytes);
            ck(cudaMemcpy(full,host,K*bytes,cudaMemcpyHostToDevice));
            const auto& whole=tp.a[0].shape[il].whole;
            for (int j=0;j<384;++j) tp.id[il][j]=tp.index[il][j]=tp.profile[il][j]=tp.profile_rank[il][j]=j;
            for (int r:{0,1}) {
                auto& z=tp.a[r];
                core::OnDevice here(z.dev);
                const auto& shape=z.shape[il];
                const auto& sl=shape.shard;
                auto g=shape.gather;
                for (int j=0;j<K;++j) {
                    cudaPointerAttributes attr{};
                    ck(cudaPointerGetAttributes(&attr,host+j*bytes));
                    g.src[j]=z.source[il][j]=(const uint8_t*)attr.devicePointer;
                    g.dst[j]=j<4?z.at(il,j):z.bank[0]+(j-4)*sl.bytes;
                }
                tp_gather(g,K,z.run);
                ck(cudaStreamSynchronize(z.run));
                std::vector<uint8_t> back(sl.bytes);
                for (int j=0;j<K;++j) {
                    ck(cudaMemcpy(back.data(),g.dst[j],sl.bytes,cudaMemcpyDeviceToHost));
                    const uint8_t* src=host+j*bytes;
                    const int side=r^(il>=24 && il%2==0);
                    const size_t off=side?(F-sl.n_ff)*whole.gu_row:0;
                    need(!std::memcmp(src+off,back.data(),sl.up_off),"gate");
                    need(!std::memcmp(src+whole.up_off+off,back.data()+sl.up_off,sl.up_off),"up");
                    for (int k=0;k<D;++k)
                        need(!std::memcmp(src+whole.down_off+k*whole.d_row+(side?whole.d_row-sl.d_row:0),
                                          back.data()+sl.down_off+k*sl.d_row,sl.d_row),"down");
                }
            }
            std::printf("BYTES layer %d types %d %d experts 6\n",il,e.gu_type,e.d_type);
            for (int n:{1,8,64,73,1024}) {
                const bool prompt=n>64;
                Arena b;
                auto* x=b.make<float>(n*D);
                auto* ref=b.make<float>(K*n*D);
                auto* test=b.make<float>(K*n*D);
                auto* q=b.make<uint8_t>(mq::q8_bytes(n,D));
                auto* scratch=b.make<uint8_t>(kernels::native_expert_scratch_bytes(n*K,F));
                std::vector<int> bounds(K+1),dst(K*n),tok(K*n),ids(K*n),ident(K*n);
                std::vector<float> w(n*K);
                std::iota(ident.begin(),ident.end(),0);
                for (int i=0;i<=K;++i) bounds[i]=n*i;
                for (int i=0;i<K*n;++i) {
                    tok[i]=i%n;
                    dst[i]=tok[i]*K+((i/n+tok[i])%K);
                    ids[dst[i]]=i/n;
                    w[i]=(1+i%6)/21.f;
                }
                auto* d=b.upload(dst); auto* t=b.upload(tok); auto* limits=b.upload(bounds);
                auto* seq=b.upload(ident); auto* wt=b.upload(w);
                if (prompt) {
                    data(x,n*D);
                    auto* left=b.make<float>(K*n*D);
                    auto* rows=b.make<float>(K*n*D);
                    auto* gu=b.make<float>(K*n*2*F);
                    auto* xx=b.make<uint8_t>(mq::q8_bytes(K*n,D));
                    auto* mid=b.make<uint8_t>(mq::q8_bytes(K*n,F));
                    mq::Context ctx;
                    mq::quantize(x,t,xx,e.gu_type,D,D,n*K,st);
                    std::vector<const void*> gate,down;
                    for (int j=0;j<K;++j) {
                        gate.push_back(full+j*bytes);
                        down.push_back(full+j*bytes+whole.down_off);
                    }
                    mq::Product p;
                    p.w_ptrs=b.upload(gate); p.type=e.gu_type; p.w_rows=p.ld_dst=2*F; p.w_cols=D; p.expert_bytes=bytes;
                    p.n=K; p.ids=seq; p.bounds=limits; p.total_rows=K*n; p.max_rows=n; p.xq=xx; p.dst=gu;
                    ctx.run(p,st);
                    mq::swiglu_clamped_quantize(gu,nullptr,mid,e.d_type,n*K,F,tp.clamp[il],st);
                    p.w_ptrs=b.upload(down); p.type=e.d_type; p.w_rows=p.ld_dst=D; p.w_cols=F;
                    p.ids=d; p.xq=mid; p.dst=rows;
                    ctx.run(p,st);
                    weighted_sum_tokens(rows,seq,wt,n,K,D,ref,st);
                    const auto prior=tp.prompt_rows;
                    need(tp.prompt(il,n,ids.data(),x,wt,left,test,st,err),err);
                    need(tp.prompt_rows-prior==K*n,"adaptive prompt order");
                    compare("ROUTE",il,n,0,ref,test,true);
                } else {
                    core::ExpertTier::Lookup lk;
                    lk.k=4;
                    std::vector<unsigned long long> ptr;
                    for (int j=0;j<4;++j) {
                        lk.experts[j]=j; lk.dev[j]=tp.a[0].at(il,j);
                        ptr.push_back((unsigned long long)(full+j*bytes));
                    }
                    auto* count=b.upload(std::vector<int>{4}); auto* table=b.upload(ptr);
                    Graph graph;
                    for (int pass=0;pass<3;++pass) {
                        data(x,n*D);
                        ck(cudaMemsetAsync(ref,0,K*n*D*4,st)); ck(cudaMemsetAsync(test,0,K*n*D*4,st));
                        kernels::quantize_q8_1_rows(x,n,D,q,st);
                        kernels::native_expert_grouped_clamped(whole,tp.clamp[il],table,limits,count,d,t,4,4*n,q,scratch,ref,st);
                        graph.run(pass,[&]{need(tp.decode(il,n,lk,bounds.data(),tok.data(),dst.data(),q,scratch,test,st,err),err);});
                        compare("ROUTE",il,n*K,pass,ref,test,false);
                    }
                }
            }
            ck(cudaFreeHost(host));
        }
        std::printf("COVER layers %zu formats-with-parity %zu\n",layers.size(),covered.size());
    }
};
}
int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    Pack pack;
    std::string err;
    need(open_pack(argv[1],pack,err),err);
    core::Loader loader(4);
    need(loader.prepare({0,1},err),err);
    ck(cudaSetDevice(0));
    ck(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
    heads(pack,loader);
    RouteProbe::run(pack);
    ck(cudaStreamDestroy(st));
    need(!failures,"shard comparisons failed: "+std::to_string(failures));
    std::puts("PASS shards");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"FAIL %s\n",e.what()); return 1;
}
