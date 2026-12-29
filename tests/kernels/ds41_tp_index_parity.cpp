// Exact independent-session checks on CT 200. No serving requests or cache files.
#include "basalt/models/deepseek41/attn_index.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace basalt::models::deepseek41;
static void ck(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> struct Buffer {
    T* p=nullptr;
    size_t n;
    explicit Buffer(size_t count):n(count) { ck(cudaMalloc(&p,count*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void put(const T* src) { ck(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice)); }
    void same(Buffer& ref,const char* why) {
        std::vector<T> a(n),b(n);
        ck(cudaMemcpy(a.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(b.data(),ref.p,n*sizeof(T),cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(),b.data(),n*sizeof(T))) throw std::runtime_error(why);
    }
    void fill(unsigned char c) { ck(cudaMemset(p,c,n*sizeof(T))); }
};
static std::mt19937 rng(1214);
static void init(Buffer<float>& x) {
    std::vector<float> host(x.n);
    for (auto& v:host) v=std::uniform_real_distribution<float>(-1,1)(rng);
    x.put(host.data());
}
static void init(Buffer<uint16_t>& x) {
    std::vector<uint16_t> host(x.n);
    for (auto& v:host) {
        float f=std::uniform_real_distribution<float>(-.04f,.04f)(rng);
        uint32_t bits;
        std::memcpy(&bits,&f,sizeof(bits));
        v=uint16_t(bits>>16);
    }
    x.put(host.data());
}
constexpr int T=kMaxT,D=5120,L=kLatent,S=2*L,Rows=48,Capacity=524289;
struct Cache {
    Buffer<float> state{T*S},score{T*S};
    Buffer<uint8_t> kv{T*Rows*kCompRowBytes},keys{T*Rows*kIdxRowBytes};
    void clear() { state.fill(0); score.fill(0); kv.fill(0xab); keys.fill(0xcd); }
    void compare(Cache& ref) {
        state.same(ref.state,"state"); score.same(ref.score,"gates");
        kv.same(ref.kv,"compressed"); keys.same(ref.keys,"index keys");
    }
};
struct Selection {
    Buffer<int> ids{T*kTopK},cnt{T},blocks{T*kMaxCandBlocks},used{T};
    void clear() { ids.fill(0x11); cnt.fill(0x22); blocks.fill(0x33); used.fill(0x44); }
    void bind(IndexerArgs& a,int i) {
        a.out_ids=ids.p+i*kTopK; a.out_n=cnt.p+i;
        a.cand_ids=blocks.p+i*kMaxCandBlocks; a.cand_n=used.p+i;
    }
    void compare(Selection& ref) {
        ids.same(ref.ids,"selected ids"); cnt.same(ref.cnt,"selected counts");
        blocks.same(ref.blocks,"candidates"); used.same(ref.used,"block counts");
    }
};
int main() try {
    ck(cudaSetDevice(0));
    Buffer<uint16_t> kv(L*D),gate(L*D),ki(L*kIdxDim),proj(kIdxHeads*D),q(kIdxHeads*kIdxDim*1280);
    init(kv); init(gate); init(ki); init(proj); init(q);
    Buffer<float> norm(L),iknorm(kIdxDim),freq(kRopePairs),x(T*D),qr(T*1280);
    init(norm); init(iknorm); init(freq); init(x); init(qr);
    Buffer<int> pos(T);
    Buffer<uint8_t> cws(compress_workspace_bytes()),iws(indexer_workspace_bytes(Capacity));
    Cache ref,got;
    int compressions=0,indices=0,ranked=0,closed=0;
    for (int ratio:{1,2}) for (int n=1;n<=T;++n) {
        ref.clear(); got.clear();
        CompressArgs a;
        a.ratio=ratio; a.w_kv=kv.p; a.w_gate=ratio>1?gate.p:nullptr;
        a.w_idx_k=ki.p; a.idx_k_norm_w=iknorm.p; a.norm_w=norm.p; a.rope_freq=freq.p;
        WriterTile tile;
        for (int step=0;step<5;++step) {
            init(x);
            int p[T]{};
            for (int i=0;i<n;++i) {
                p[i]=(i*7)%31+step;
                closed+=((p[i]+1)%ratio)==0;
            }
            pos.put(p);
            for (int i=0;i<n;++i) {
                const int j=(i*5+3)%T;
                a.state_kv=ref.state.p+j*S; a.state_score=ref.score.p+j*S;
                a.comp_kv=ref.kv.p+j*Rows*kCompRowBytes; a.comp_ik=ref.keys.p+j*Rows*kIdxRowBytes;
                tile.state[i]=got.state.p+j*S; tile.score[i]=got.score.p+j*S;
                tile.kv[i]=got.kv.p+j*Rows*kCompRowBytes; tile.key[i]=got.keys.p+j*Rows*kIdxRowBytes;
                compress(a,x.p+i*D,pos.p+i,1,cws.p,nullptr);
            }
            cws.fill(0xff);
            compress_writers(a,tile,x.p,pos.p,n,cws.p,nullptr);
            got.compare(ref);
            ++compressions;
        }
    }
    // Uneven visibility, padded rows, tied scores, block and top-k boundaries,
    // compact candidates, and both sides of the parallel selection threshold.
    constexpr int Max=524288, Small=20032;
    Buffer<uint8_t> keys((Max+(T-1)*Small)*kIdxRowBytes);
    std::vector<uint8_t> host(keys.n);
    for (size_t row=0;row<host.size();row+=kIdxRowBytes) {
        for (int i=0;i<kIdxDim/2;++i) host[row+i]=uint8_t(rng());
        for (int i=0;i<kIdxDim/32;++i) host[row+kIdxDim/2+i]=uint8_t(121+rng()%6);
    }
    keys.put(host.data());
    Selection gold,packed;
    for (int ratio:{1,2}) for (int n=1;n<=T;++n) for (int scenario=0;scenario<5;++scenario) {
        const int lens[][T]={{513,511,8,512,0,1,7,23},{19001,12289,16383,12288,513,16385,0,3},
                             {9,12,1482,67,17921,193,1023,2},{786,1024,517,129,743,19521,511,6},
                             {Max,16384,19857,312,630,7,280,1}};
        int p[T]{},highest=0;
        WriterTile tile;
        for (int i=0;i<n;++i) {
            int rows=lens[scenario][i];
            if (!rows && ratio==1) rows=1;
            p[i]=std::max(0,ratio*rows-1);
            highest=std::max(highest,rows);
            tile.key[i]=keys.p+(i?Max+(i-1)*Small:0)*kIdxRowBytes;
        }
        pos.put(p);
        if (scenario==3) x.fill(0); else init(x);
        gold.clear(); packed.clear();
        IndexerArgs a;
        a.ratio=ratio; a.w_q=q.p; a.w_proj=proj.p; a.rope_freq=freq.p;
        for (auto mode:{IndexMode::Full,IndexMode::Level1,IndexMode::Level2}) {
            a.mode=mode; a.n_comp=Capacity;
            for (int i=0;i<n;++i) {
                a.comp_ik=tile.key[i];
                gold.bind(a,i);
                indexer_select(a,qr.p+i*1280,x.p+i*D,pos.p+i,1,iws.p,nullptr);
            }
            packed.bind(a,0);
            a.n_comp=std::min(Capacity,((highest+7)/8+1)*8);
            iws.fill(0x7f);
            index_writers(a,tile,qr.p,x.p,pos.p,n,iws.p,nullptr);
            packed.compare(gold);
            ++indices;
            ranked+=n;
        }
    }
    ck(cudaDeviceSynchronize());
    std::printf("PASS index compression %d closed %d selections %d rows %d\n",compressions,closed,indices,ranked);
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr,"FAIL %s\n",ex.what());
    return 1;
}
