// Exercise the same plan, file ranges, stream fork/join and graph replay as the 1214 adapter.
// Only the 160 sharded matrices and four unsharded controls per checked layer are needed.
#include "models/deepseek41/tp_pair.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>

using namespace basalt;
using namespace basalt::models::deepseek41;
namespace mmq = basalt::prefill::mmq;

static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
template<class T> T* buf(size_t n) {
    T* p;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

namespace basalt::models::deepseek41 {
// Check the projections independently, before and after the Q8 rounding boundary.
struct TpProbe {
    static double compare(TpPair& pair, float* full, int rows, bool gate, cudaStream_t st) {
        std::vector<float> ref(rows*2304), assembled(ref.size());
        check(cudaMemcpy(ref.data(),full,ref.size()*4,cudaMemcpyDeviceToHost));
        for (int r : {0,1}) {
            auto& rank=pair.rank_[r];
            core::OnDevice here(rank.dev);
            const int span=TpPair::width(r);
            check(cudaMemcpy2D(assembled.data()+(r?1280:0),2304*4,gate?rank.gate:rank.up,span*4,
                               span*4,rows,cudaMemcpyDeviceToHost));
        }
        double ss=0,ds=0;
        for (size_t j=0; j<ref.size(); ++j) {
            const double a=ref[j],d=a-assembled[j];
            ss+=a*a; ds+=d*d;
        }
        check(cudaMemcpyAsync(full,assembled.data(),ref.size()*4,cudaMemcpyHostToDevice,st));
        check(cudaStreamSynchronize(st));
        return std::sqrt(ds/ss);
    }
    static std::vector<uint8_t> read(const void* mid, int rows, cudaStream_t st) {
        std::vector<uint8_t> a(rows*18*144);
        check(cudaMemcpyAsync(a.data(),mid,a.size(),cudaMemcpyDeviceToHost,st));
        check(cudaStreamSynchronize(st));
        return a;
    }
    static void packed(TpPair& pair, const void* mid, int rows, cudaStream_t st, const std::vector<uint8_t>& orig) {
        // One Q8_1 MMQ tile holds four float scales and 128 signed bytes. MMQ
        // orders these by tile, then row. Exclude padding at each shard's end.
        constexpr int bytes = 144;
        auto ref=read(mid,rows,st);
        std::vector<uint8_t> assembled(ref.size());
        for (int r : {0,1}) {
            auto& rank=pair.rank_[r];
            core::OnDevice here(rank.dev);
            check(cudaMemcpy(assembled.data()+(r?10*bytes*rows:0),rank.mid,rows*(TpPair::width(r)/128)*bytes,
                             cudaMemcpyDeviceToHost));
        }
        int diff=0;
        for (size_t j=0; j<ref.size(); ++j) if (ref[j]!=assembled[j]) {
            if (!diff) std::printf("MID mismatch at tile %zu row %zu byte %zu: %u vs %u\n",
                                  j/bytes/rows,j/bytes%rows,j%bytes,ref[j],assembled[j]);
            ++diff;
        }
        if (diff) throw std::runtime_error("reassembled Q8_1 mismatch: "+std::to_string(diff));
        // Against the original, bound the error by one Q8 unit per value,
        // including the effect of the small change in each FP32 scale.
        int changed=0;
        double worst=0;
        for (size_t j=0; j<ref.size(); j+=bytes) {
            float a[4],b[4];
            std::memcpy(a,orig.data()+j,16);
            std::memcpy(b,ref.data()+j,16);
            for (int k=0; k<128; ++k) {
                const int x=(int8_t)orig[j+16+k],y=(int8_t)ref[j+16+k];
                changed+=x!=y;
                const double u=a[k/32],v=b[k/32],scale=std::max(u,v);
                const double error=std::abs(u*x-v*y);
                if (!(std::isfinite(error) && error<=1.001*scale))
                    throw std::runtime_error("SwiGLU error exceeds one quantization interval");
                if (scale>0) worst=std::max(worst,error/scale);
            }
        }
        std::printf("ROUND changed %d of %d worst %.8g\n",changed,rows*2304,worst);
    }
};
}

int main(int argc, char** argv) try {
    if (argc != 2) return 2;
    Pack pack;
    std::string err;
    if (!open_pack(argv[1], pack, err)) throw std::runtime_error(err);
    core::Loader loader(4);
    if (!loader.prepare({0,1}, err)) throw std::runtime_error(err);
    model::GpuCards cards;
    cards.mode = program::GpuMode::Tensor;
    cards.cards.resize(2);
    cards.cards[1].device = 1;
    check(cudaSetDevice(0));
    TpPair pair;
    core::LoadPlan plan;
    const int file = plan.file(argv[1]);
    if (!pair.plan(pack, cards, 0, file, plan, err)) throw std::runtime_error(err);
    if (!loader.run(plan, err) || !pair.attach(err)) throw std::runtime_error(err);
    cudaStream_t st;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    constexpr int E = 5120, A = 8192, F = 2304, R = 1024;
    auto* x = buf<float>(R*A);
    auto* y = buf<float>(R*E);
    auto* z = buf<float>(R*E);
    auto* gate = buf<float>(R*F);
    auto* up = buf<float>(R*F);
    auto* q = buf<unsigned char>(mmq::q8_bytes(R,A));
    auto* mid = buf<unsigned char>(mmq::q8_bytes(R,F));
    auto* ids = buf<int32_t>(R);
    auto* bounds = buf<int32_t>(2);
    mmq::iota(ids,R,st);
    mmq::Context ctx;
    std::mt19937 rng(1214);
    std::vector<float> input(R*A), control(R*E), measured(R*E);
    const char* suffix[] = {"attn_output_b.weight","ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight"};
    int cases = 0;
    for (int il : {0,19,39}) {
        core::LoadPlan full;
        void* w[4];
        for (int j = 0; j < 4; ++j) {
            const auto& t = pack.tensors.at("blk." + std::to_string(il) + "." + suffix[j]);
            core::LoadItem it;
            it.file = full.file(argv[1]);
            it.off = t.offset;
            it.bytes = t.bytes;
            it.dev = w[j] = buf<uint8_t>(it.bytes);
            full.add(it);
        }
        if (!loader.run(full, err)) throw std::runtime_error(err);
        for (int size : {1,3,8,17,32,64,-73,-1024}) {
            const int rows = std::abs(size);
            const bool prompt = size < 0;
            int32_t b[2]{0,rows};
            check(cudaMemcpyAsync(bounds,b,sizeof(b),cudaMemcpyHostToDevice,st));
            const auto product = [&](int j,int n,int k,const void* src,float* dst) {
                if (!prompt) return kernels::native_mmvq(8,w[j],src,dst,k,n,rows,st);
                mmq::Product p;
                p.w=w[j]; p.type=8; p.w_rows=n; p.w_cols=k; p.expert_bytes=mmq::matrix_bytes(8,n,k);
                p.n=1; p.xq=src; p.bounds=bounds; p.ids=ids; p.total_rows=p.max_rows=rows; p.dst=dst; p.ld_dst=n;
                ctx.run(p,st);
            };
            for (bool shared : {false,true}) {
                const int k = shared ? E : A;
                const float clamp = pack.geo.clamp_shexp[il];
                cudaGraphExec_t exec = nullptr;
                for (int pass=0; pass<3; ++pass) {
                    for (int i=0; i<k*rows; ++i) input[i]=std::uniform_real_distribution<float>(-1.5f,1.5f)(rng);
                    check(cudaMemcpyAsync(x,input.data(),k*rows*4,cudaMemcpyHostToDevice,st));
                    if (prompt) mmq::quantize(x,nullptr,q,8,k,k,rows,st);
                    else kernels::native_quantize_q8_1(x,q,k,rows,st);
                    if (!shared) product(0,E,A,q,z);
                    else {
                        product(1,F,E,q,gate);
                        product(2,F,E,q,up);
                        if (prompt) mmq::swiglu_clamped_quantize(gate,up,mid,8,rows,F,clamp,st);
                        else kernels::swiglu_clamped_q8_1(gate,up,clamp,mid,(int64_t)rows*F,st);
                        product(3,E,F,mid,z);
                    }
                    check(cudaMemsetAsync(y,0xff,rows*E*4,st));
                    if (!prompt && pass==1) {
                        check(cudaStreamSynchronize(st));
                        check(cudaStreamBeginCapture(st,cudaStreamCaptureModeRelaxed));
                        if (!pair.project(il,shared,false,x,y,rows,st,err)) throw std::runtime_error(err);
                        cudaGraph_t graph;
                        check(cudaStreamEndCapture(st,&graph));
                        check(cudaGraphInstantiateWithFlags(&exec,graph,cudaGraphInstantiateFlagUseNodePriority));
                        check(cudaGraphDestroy(graph));
                    }
                    if (exec) check(cudaGraphLaunch(exec,st));
                    else if (!pair.project(il,shared,prompt,x,y,rows,st,err)) throw std::runtime_error(err);
                    check(cudaMemcpyAsync(control.data(),z,rows*E*4,cudaMemcpyDeviceToHost,st));
                    check(cudaMemcpyAsync(measured.data(),y,rows*E*4,cudaMemcpyDeviceToHost,st));
                    check(cudaStreamSynchronize(st));
                    double ss=0, ds=0, peak=0;
                    for (int i=0; i<rows*E; ++i) {
                        const double ref=control[i], d=measured[i]-ref;
                        ss+=ref*ref; ds+=d*d; peak=std::max(peak,std::abs(d));
                    }
                    const double rel=std::sqrt(ds/ss);
                    std::printf("CHECK layer %d shared %d rows %d prompt %d graph %d pass %d rel %.8g max %.8g\n",
                                il,shared,rows,prompt,exec!=nullptr,pass,rel,peak);
                    if (prompt && shared) {
                        const auto orig=TpProbe::read(mid,rows,st);
                        const double g=TpProbe::compare(pair,gate,rows,true,st),u=TpProbe::compare(pair,up,rows,false,st);
                        mmq::swiglu_clamped_quantize(gate,up,mid,8,rows,F,clamp,st);
                        TpProbe::packed(pair,mid,rows,st,orig);
                        product(3,E,F,mid,z);
                        check(cudaMemcpyAsync(control.data(),z,rows*E*4,cudaMemcpyDeviceToHost,st));
                        check(cudaStreamSynchronize(st));
                        double ds2=0;
                        for (int i=0; i<rows*E; ++i) {
                            const double d=measured[i]-control[i];
                            ds2+=d*d;
                        }
                        const double d=std::sqrt(ds2/ss);
                        std::printf("SHARED gate %.8g up %.8g down %.8g\n",g,u,d);
                        if (!(ss>0 && g<1e-5 && u<1e-5 && d<1e-5 && rel<5e-4))
                            throw std::runtime_error("TP2 shared projection mismatch");
                    } else if (!(ss>0 && rel<1e-5)) throw std::runtime_error("TP2 reduction mismatch");
                    ++cases;
                }
                if (exec) check(cudaGraphExecDestroy(exec));
            }
        }
        for (void* p : w) check(cudaFree(p));
    }
    check(cudaStreamDestroy(st));
    for (void* p : std::vector<void*>{x,y,z,gate,up,q,mid,ids,bounds}) check(cudaFree(p));
    std::printf("PASS %d\n", cases);
    return cases == 144 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n",e.what());
    return 1;
}
