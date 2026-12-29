// FP16 activations, FP32 reconstructed weights. The block formats, grids
// and scale conventions follow iq_kernels_quant.cuh (ggml; see THIRD_PARTY_LICENSES).
#include "tp_fp16.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <type_traits>
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

namespace basalt::models::deepseek41 {
namespace {
__global__ void half_input(const float* x,float* mapped,half* dest,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const float v=x[i];
    if (mapped) mapped[i]=v;
    dest[i]=__float2half_rn(v);
}
__global__ void half_hidden(const float* gu,half* h,int n,int width,float cap) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const int j=i+(i/width)*width;
    const float g=fminf(gu[j],cap),u=fmaxf(-cap,fminf(gu[j+width],cap));
    h[i]=__float2half_rn(g/(1.f+float(exp(-double(g))))*u);
}

// One lane expands an entire IQ code. Load each grid entry once; OR the
// sign into the positive scale before multiplying. The zero scale retains
// the sign of the old product. Temporary rows have a bank skew of one.
template<int T>
__device__ __forceinline__ void unpack(const void* ptr,int b,float* w,int lane) {
    const int j=lane&7,k=lane>>3;
    if constexpr (T==11) {
        const auto& x=static_cast<const block_q3_K*>(ptr)[b];
        const float base=float(x.d);
        const int high=x.hmask[lane];
#pragma unroll
        for (int n=0;n<8;++n) {
            const int i=2*n+(lane>>4);
            const int s=((x.scales[i&7]>>(4*(i>>3)))&15)|(((x.scales[8+(i&3)]>>(2*(i>>2)))&3)<<4);
            const int q=(x.qs[32*(n>>2)+lane]>>(2*(n&3)))&3;
            w[33*n+lane]=(base*float(s-32))*float(q-((high>>n&1)?0:4));
        }
    } else if constexpr (T==39) {
        const auto& x=static_cast<const block_mxfp4*>(ptr)[8*b+j];
        const float d=mxfp4_scale(x.e);
#pragma unroll
        for (int i=0;i<4;++i) {
            const unsigned q=x.qs[4*k+i];
            // Magnitudes of the eight doubled E2M1 values, least first.
            // Code 8 must produce positive zero, as in kvalues_mxfp4.
#pragma unroll
            for (int h=0;h<2;++h) {
                const unsigned c=q>>(4*h);
                const int v=__byte_perm(0x03020100,0x0c080604,c&7)&255;
                w[33*j+4*k+i+16*h]=d*float((c&8)?-v:v);
            }
        }
    } else {
        unsigned lo,hi,sign;
        float d;
        if constexpr (T==16 || T==18) {
            using Block=std::conditional_t<T==16,block_iq2_xxs,block_iq3_xxs>;
            const auto& x=static_cast<const Block*>(ptr)[b];
            const auto* q=reinterpret_cast<const uint8_t*>(x.qs)+8*j;
            const auto* a=reinterpret_cast<const uint16_t*>(T==16?q+4:q+64-4*j);
            const unsigned m=a[0]|(unsigned(a[1])<<16);
            sign=ksigns_iq2xs[(m>>(7*k))&127];
            d=float(x.d)*(.5f+(m>>28))*(T==16?.25f:.5f);
            if constexpr (T==16) {
                const auto g=iq2xxs_grid[q[k]];
                lo=unsigned(g); hi=unsigned(g>>32);
            } else {
                lo=iq3xxs_grid[q[2*k]]; hi=iq3xxs_grid[q[2*k+1]];
            }
        } else if constexpr (T==21) {
            const auto& x=static_cast<const block_iq3_s*>(ptr)[b];
            const auto* q=x.qs+8*j+2*k;
            const int h=x.qh[j]>>(2*k);
            lo=iq3s_grid[q[0]|((h&1)<<8)];
            hi=iq3s_grid[q[1]|((h&2)<<7)];
            sign=x.signs[4*j+k];
            d=float(x.d)*(1+2*((x.scales[j/2]>>(4*(j&1)))&15));
        } else {
            static_assert(T==17 || T==22);
            using Block=std::conditional_t<T==17,block_iq2_xs,block_iq2_s>;
            const auto& x=static_cast<const Block*>(ptr)[b];
            const unsigned code=x.qs[4*j+k];
            uint64_t g;
            if constexpr (T==17) {
                g=iq2xs_grid[code&511];
                sign=ksigns_iq2xs[code>>9];
            } else {
                g=iq2s_grid[code|(((x.qh[j]>>(2*k))&3)<<8)];
                sign=x.qs[32+4*j+k];
            }
            lo=unsigned(g); hi=unsigned(g>>32);
            d=float(x.d)*(.5f+((x.scales[j]>>(4*(k/2)))&15))*.25f;
        }
#pragma unroll
        for (int i=0;i<8;++i) {
            const unsigned grid=i<4?lo:hi;
            const float v=float((grid>>(8*(i&3)))&255);
            const float scale=__uint_as_float(__float_as_uint(d)^((sign>>i&1u)<<31));
            w[33*j+8*k+i]=scale*v;
        }
    }
}

// One warp per output row. Reuse each group of 256 reconstructed weights
// across tokens of the same expert. Do not round the weights to half.
template<int Type,bool Down,int M>
__device__ __forceinline__ void tile(const void* row,const half* x,int width,const int* indices,
                                    int first,float* y,int stride,float* w) {
    const int lane=threadIdx.x&31;
    int src[M];
    float sum[M]{};
#pragma unroll
    for (int m=0;m<M;++m) src[m]=(Down?first+m:indices[first+m])*width+lane;
    for (int b=0;b<width/256;++b) {
        unpack<Type>(row,b,w,lane);
        __syncwarp();
#pragma unroll
        for (int j=0;j<8;++j) {
            const float v=w[j*33+lane];
#pragma unroll
            for (int m=0;m<M;++m)
                sum[m]=__fmaf_rn(v,__half2float(x[src[m]+b*256+j*32]),sum[m]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int d=16;d;d/=2)
#pragma unroll
        for (int m=0;m<M;++m) sum[m]=__fadd_rn(sum[m],__shfl_down_sync(0xffffffff,sum[m],d));
    if (!lane)
#pragma unroll
        for (int m=0;m<M;++m) y[(Down?indices[first+m]:first+m)*stride]=sum[m];
}
template<int Type,bool Down>
__global__ void __launch_bounds__(128) product(const unsigned long long* blobs,const int* start,
              const int* indices,const half* x,int width,size_t offset,size_t pitch,float* y,int stride) {
    const int expert=blockIdx.y, r=blockIdx.x*4+(threadIdx.x>>5);
    const auto* row=(const uint8_t*)blobs[expert]+offset+r*pitch;
    __shared__ float tmp[4][8*33];
    float* w=tmp[threadIdx.x>>5];
    int i=start[expert],end=start[expert+1];
    for (;i+4<=end;i+=4) tile<Type,Down,4>(row,x,width,indices,i,y+r,stride,w);
    if (i+2<=end) {
        tile<Type,Down,2>(row,x,width,indices,i,y+r,stride,w);
        i+=2;
    }
    if (i<end) tile<Type,Down,1>(row,x,width,indices,i,y+r,stride,w);
}
}

void fp16_stage(const float* x,float* mapped,void* dest,int n,void* stream) {
    half_input<<<(n+255)/256,256,0,(cudaStream_t)stream>>>(x,mapped,(half*)dest,n);
}
void fp16_group(const kernels::NativeExpertLayout& l,float cap,const unsigned long long* blobs,
               const int* starts,const int* dst,const int* tok,int groups,int entries,
               const void* input,float* gu,void* mid,float* out,void* stream) {
    if (l.n_embd!=5120 || (l.n_ff!=1024 && l.n_ff!=1280) || l.gu_type!=l.up_type ||
        l.up_off!=l.gu_row*l.n_ff || !(cap>0) || !groups || !entries) std::abort();
    const int f=l.n_ff,n=entries*f;
    const auto st=static_cast<cudaStream_t>(stream);
#define G(T) case T: product<T,false><<<dim3(2*f/4,groups),128,0,st>>>(blobs,starts,tok,(const half*)input,5120,0,l.gu_row,gu,2*f); break
    switch (l.gu_type) {
        G(11); G(16); G(17); G(18); G(22);
        default: std::abort();
    }
#undef G
    half_hidden<<<(n+255)/256,256,0,st>>>(gu,(half*)mid,n,f,cap);
#define D(T) case T: product<T,true><<<dim3(5120/4,groups),128,0,st>>>(blobs,starts,dst,(const half*)mid,f,l.down_off,l.d_row,out,5120); break
    switch (l.d_type) {
        D(11); D(21); D(39);
        default: std::abort();
    }
#undef D
}
}
// A CTA expands 16 output rows and reuses them across up to 32 prompt entries.
// Eight warps produce four entries each, preserving the narrow product's dot order.
namespace basalt::models::deepseek41 {
namespace {
template<int Type,bool Down>
__global__ void __launch_bounds__(256) prompt_tile(const unsigned long long* blobs,const int* start,
        const int* indices,const half* x,int width,size_t offset,size_t pitch,float* y,int stride,int groups) {
    constexpr int R=16,M=4,N=M*8;
    const int lane=threadIdx.x&31,warp=threadIdx.x/32;
    // A prompt plan holds at most 32 experts, including empty lent slots.
    // Prefix-scan the tile counts. Each CTA gets one 16 x 32 output tile.
    const int lo=lane<groups?start[lane]:0;
    const int hi=lane<groups?start[lane+1]:0;
    int end=(hi-lo+N-1)/N;
#pragma unroll
    for (int d=1;d<32;d*=2) {
        const int prev=__shfl_up_sync(0xffffffff,end,d);
        if (lane>=d) end+=prev;
    }
    const int t=blockIdx.y;
    const int expert=__popc(__ballot_sync(0xffffffff,end<=t));
    if (expert>=groups) return;
    const int last=__shfl_sync(0xffffffff,hi,expert);
    const int begin=__shfl_sync(0xffffffff,lo,expert);
    const int prior=__shfl_sync(0xffffffff,end,(expert+31)&31);
    const int first=begin+N*(t-(expert?prior:0))+warp*M;
    const int row=blockIdx.x*R;
    const auto* weights=(const uint8_t*)blobs[expert]+offset+(row+warp)*pitch;
    int src[M],dst[M];
#pragma unroll
    for (int m=0;m<M;++m) {
        const int j=min(first+m,last-1);
        src[m]=(Down?j:indices[j])*width+lane;
        dst[m]=(Down?indices[j]:j)*stride+row;
    }
    __shared__ float w[R][8*33];
    float sum[M][R]{};
    for (int b=0;b<width/256;++b) {
        unpack<Type>(weights,b,w[warp],lane);
        unpack<Type>(weights+8*pitch,b,w[warp+8],lane);
        __syncthreads();
        // Even the warps past `last` must decode their assigned weight rows
        // and reach both barriers. Only their products can be skipped.
        if (first<last) {
#pragma unroll
            for (int k=0;k<8;++k) {
                float act[M];
#pragma unroll
                for (int m=0;m<M;++m) act[m]=__half2float(x[src[m]+256*b+32*k]);
#pragma unroll
                for (int r=0;r<R;++r) {
                    const float v=w[r][k*33+lane];
#pragma unroll
                    for (int m=0;m<M;++m) sum[m][r]=__fmaf_rn(v,act[m],sum[m][r]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m=0;m<M;++m) if (first+m<last) {
#pragma unroll
        for (int d=16;d;d/=2)
#pragma unroll
            for (int r=0;r<R;++r)
                sum[m][r]=__fadd_rn(sum[m][r],__shfl_down_sync(0xffffffff,sum[m][r],d));
        if (!lane)
#pragma unroll
            for (int r=0;r<R;++r) y[dst[m]+r]=sum[m][r];
    }
}
}

void fp16_prompt(const kernels::NativeExpertLayout& l,float cap,const unsigned long long* blobs,
                const int* starts,const int* dst,const int* tok,int groups,int entries,
                const void* input,float* gu,void* mid,float* out,void* stream) {
    if (l.n_embd!=5120 || (l.n_ff!=1024 && l.n_ff!=1280) || l.gu_type!=l.up_type ||
        l.up_off!=l.gu_row*l.n_ff || !(cap>0) || groups<1 || groups>32 || entries<1 || entries>16384)
        std::abort();
    const int f=int(l.n_ff),n=entries*f;
    const auto st=static_cast<cudaStream_t>(stream);
    // Sum of rounded-up tile counts is at most ceil(entries / 32) + groups - 1.
    const int tiles=(entries+31)/32+groups-1;
#define G(T) case T: prompt_tile<T,false><<<dim3(2*f/16,tiles),256,0,st>>>(blobs,starts,tok,(const half*)input,5120,0,l.gu_row,gu,2*f,groups); break
    switch (l.gu_type) {
        G(11); G(16); G(17); G(18); G(22);
        default: std::abort();
    }
#undef G
    half_hidden<<<(n+255)/256,256,0,st>>>(gu,(half*)mid,n,f,cap);
#define D(T) case T: prompt_tile<T,true><<<dim3(5120/16,tiles),256,0,st>>>(blobs,starts,dst,(const half*)mid,f,l.down_off,l.d_row,out,5120,groups); break
    switch (l.d_type) {
        D(11); D(21); D(39);
        default: std::abort();
    }
#undef D
}
}
