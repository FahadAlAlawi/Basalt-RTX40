// Compact peer rows, VMM and delta copies.
#include "basalt/core/card_link.hpp"
#include "basalt/core/loader.hpp"
#include "models/deepseek41/tp_heads.hpp"
#include "models/deepseek41/tp_routes.hpp"
#include <random>
#include <stdexcept>

namespace basalt::models::deepseek41 {
static void need(bool pass,const std::string& why) { if (!pass) throw std::runtime_error(why); }
static void ck(cudaError_t status) { need(status==cudaSuccess,cudaGetErrorString(status)); }

struct RouteProbe {
    static void run(const Pack& pack) {
        TpRoutes tp;
        std::string err;
        need(tp.init(pack,0,1,err) && tp.compact,err);
        auto& a=tp.a[0]; auto& b=tp.a[1];
        tp.decode_pages=true;
        tp.base_pages=1;
        tp.allow_front=true;
        constexpr size_t MiB=1ull<<20;
        need(a.page_bytes==1050255360 && b.page_bytes==1249689600,"layout");
        need(a.stride==1002*MiB && b.stride==1192*MiB,"VMM rounding");
        need(a.page_bytes-a.extra_offset(20)==2334720 && b.page_bytes-b.extra_offset(20)==5150720,"alias");
        need(!b.partial && a.partial && b.rows && !a.rows,"direct return");
        size_t largest=0;
        for (const auto& e:pack.experts) largest=std::max(largest,(size_t)e.blob_bytes);
        uint8_t* host=nullptr;
        ck(cudaHostAlloc(&host,18*largest,cudaHostAllocMapped|cudaHostAllocPortable));
        std::mt19937 rng(1214);
        for (size_t i=0;i<18*largest;i+=4) {
            const uint32_t x=rng();
            std::memcpy(host+i,&x,4);
        }
        for (int l=0;l<40;++l) {
            const auto& x=a.shape[l]; const auto& y=b.shape[l];
            need(x.lanes==y.lanes && x.lanes>=3 && x.lanes<=6,"lanes");
            need(x.shard.bytes+y.shard.bytes==x.whole.bytes,"bytes");
            const auto& lo=x.gather.offset?y.gather:x.gather;
            const auto& hi=x.gather.offset?x.gather:y.gather;
            need(!lo.offset && !lo.col && hi.offset==lo.half && hi.col==lo.width &&
                 hi.offset+hi.half==hi.up && hi.col+hi.width==hi.pitch,"quantized halves");
            for (int j=0;j<384;++j) {
                tp.id[l][j]=tp.index[l][j]=tp.profile[l][j]=j;
                a.source[l][j]=b.source[l][j]=host+((j+7*l)%18)*largest;
            }
        }
        need(tp.pages(1,1,err),err);
        std::vector<uint8_t> blob(largest);
        auto audit=[&](int pages) {
            int pairs=0;
            for (auto& z:tp.a) {
                core::OnDevice here(z.dev);
                size_t bytes=0;
                for (int l=0;l<40;++l) {
                    const auto& shape=z.shape[l];
                    const auto& g=shape.gather;
                    need(z.width(l)==pages*shape.lanes && !z.at(l,z.width(l)) && !z.at(l,-1),"prefix");
                    for (int j=0;j<z.width(l);++j) {
                        const auto* src=z.source[l][tp.id[l][j]];
                        auto* dst=z.at(l,j);
                        const int page=j/shape.lanes;
                        const size_t n=shape.shard.bytes;
                        const auto* base=page<int(z.pages.size())?z.base+page*z.stride:
                            reinterpret_cast<uint8_t*>(z.rows)+TpRoutes::ShortBytes+(page-z.pages.size())*z.stride;
                        need(dst==base+bytes+(j%shape.lanes)*n,"page address");
                        ck(cudaMemcpy(blob.data(),dst,n,cudaMemcpyDeviceToHost));
                        need(!std::memcmp(blob.data(),src+g.offset,g.half),"gate");
                        need(!std::memcmp(blob.data()+g.half,src+g.up+g.offset,g.half),"up");
                        for (int r=0;r<5120;++r)
                            need(!std::memcmp(blob.data()+2*g.half+r*g.width,src+g.down+r*g.pitch+g.col,g.width),"down");
                        ++pairs;
                    }
                    bytes+=shape.shard.bytes*shape.lanes;
                }
                need(bytes==z.page_bytes,"contiguous");
            }
            need(pairs==2*160*pages,"pair count");
        };
        auto grow=[&](int target) {
            core::OnDevice here(a.dev);
            for (int l=0;l<40;++l) a.visible[l]=a.width(l);
            a.filling=true;
            while (int(a.pages.size())<target) need(a.grow(),"grow");
            need(tp.extend_peer(target),"peer fill");
            need(tp.finish_extension(err),err);
            core::OnDevice peer(b.dev);
            ck(cudaMemset(b.rows,0x55,TpRoutes::ShortBytes));
            ck(cudaDeviceSynchronize());
        };
        need(!tp.extend_peer(4) && !b.overlay,"overlay limit");
        grow(3);
        audit(3);
        // The VMM resize can discard both owner extensions before the
        // post-map reserve check rejects it. Restore with the overlay detached.
        b.overlay=0;
        need(tp.pages(1,1,err,false,2),err);
        need(tp.pages(3,1,err,true,2),err);
        b.overlay=2;
        audit(3);
        need(tp.prompt_cache(39,1024,0,err) && b.overlay==2,"short");
        need(tp.prompt_cache(39,1025,0,err) && !b.overlay,"trim");
        audit(1);
        // Vision can interrupt a demand-filled extension before all owner shards are visible.
        // Drop the temporary mapping and the overlay together, then grow again after the image.
        for (int l=0;l<40;++l) a.visible[l]=a.width(l);
        a.filling=true;
        tp.active_windows=12;
        need(a.grow() && tp.extend_peer(2),"partial extension");
        need(tp.trim_decode(err) && !a.filling && !b.overlay && !tp.active_windows,"image trim");
        audit(1);
        {
            core::OnDevice peer(b.dev);
            ck(cudaMemset(b.rows,0xa5,16384ull*6*5120*4));
            ck(cudaDeviceSynchronize());
        }
        grow(2);
        audit(2);
        need(tp.trim_decode(err) && !b.overlay,err);
        need(tp.prompt_cache(20,16384,65536,err),err);
        for (auto& z:tp.a) {
            core::OnDevice here(z.dev);
            for (int l=0;l<20;++l) {
                for (int i=0;i<z.extra_slots(l);++i) {
                    auto p=z.claim(l,z.width(l)+i);
                    need(p>=z.base+z.shape[20].offset && p+z.shape[l].shard.bytes<=z.base+z.page_bytes,"alias address");
                    ck(cudaMemset(p,0x22,z.shape[l].shard.bytes));
                }
                need(!z.claim(l,383),"alias limit");
            }
        }
        need(tp.restore_cache(err),err);
        audit(1);
        ck(cudaFreeHost(host));

        constexpr int S=kWindowSlots*kWinRowBytes;
        uint8_t *local=nullptr,*peer=nullptr,*shadow=nullptr;
        int *pos=nullptr,*meta=nullptr;
        need(a.alloc(local,16*S) && a.alloc(shadow,16*S) && a.alloc(meta,80*4),"local rings");
        ck(cudaMemsetAsync(shadow,0,16*S,a.run));
        {
            core::OnDevice there(b.dev);
            need(b.alloc(peer,16*S) && b.alloc(pos,(kAttnMaxRows+64)*4),"peer rings");
            ck(cudaMemset(peer,0,16*S));
            ck(cudaDeviceSynchronize());
        }
        std::vector<uint8_t> source(16*S),result(16*S);
        for (auto& x:source) x=uint8_t(rng());
        for (int t=0;t<144;++t) {
            MqaBatchArgs q{};
            q.n_rows=q.n_segs=8+((t/4)%9);
            q.win_cap=kWindowSlots; q.pos_stride=1; q.qpos=meta;
            int h[80]{};
            for (int i=0;i<q.n_rows;++i) {
                h[i]=h[16+4*i]=2048+t+i;
                h[17+4*i]=(t+i)%kWindowSlots; h[18+4*i]=128;
                q.row_seg[i]=uint8_t(q.n_rows-1-i);
                q.seg[i]={local+i*S,nullptr,meta+16+4*i};
                source[i*S+((t+i)%kWindowSlots)*kWinRowBytes+t%kWinRowBytes]^=127;
            }
            if (t%11==0) std::swap_ranges(source.begin(),source.begin()+S,source.begin()+S);
            if (t==67) std::fill(source.begin(),source.end(),0);
            // Pageable H2D may return after staging. a.run is nonblocking:
            // enqueue both inputs on the gather stream before dispatch.
            ck(cudaMemcpyAsync(meta,h,sizeof(h),cudaMemcpyHostToDevice,a.run));
            ck(cudaMemcpyAsync(local,source.data(),source.size(),cudaMemcpyHostToDevice,a.run));
            tp_delta_keys(q,peer,shadow,nullptr,pos,nullptr,a.run);
            ck(cudaStreamSynchronize(a.run));
            core::OnDevice there(b.dev);
            ck(cudaMemcpy(result.data(),peer,q.n_rows*S,cudaMemcpyDeviceToHost));
            const auto first=std::mismatch(source.begin(),source.begin()+q.n_rows*S,result.begin()).first;
            if (first!=source.begin()+q.n_rows*S)
                throw std::runtime_error("physical ring bytes step "+std::to_string(t)+
                                         " offset "+std::to_string(first-source.begin()));
            int observed[kAttnMaxRows+64]{};
            ck(cudaMemcpy(observed,pos,sizeof(observed),cudaMemcpyDeviceToHost));
            for (int i=0;i<q.n_rows;++i)
                need(observed[i]==h[i] && !std::memcmp(observed+kAttnMaxRows+4*i,h+16+4*q.row_seg[i],16),"positions");
        }
        std::puts("PASS compact layers 40 pairs 480 overlay 320 rollback 1 trim 3 rings 144");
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
