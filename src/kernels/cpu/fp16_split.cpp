// Keep one accumulator per CUDA lane. The shuffle tree combines lanes
// 16, 8, 4, 2, 1 apart; the two down shards are added only after that.
#include "basalt/kernels/cpu/native_expert.hpp"
#include <cstdlib>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

namespace basalt::kernels::cpu::fp16 {
static float scale_to_float(unsigned short x) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x)));
}
void pack(const float* x,void* dest,int n) {
    for (int i=0;i<n;i+=8)
        _mm_storeu_si128((__m128i*)((uint16_t*)dest+i),_mm256_cvtps_ph(_mm256_loadu_ps(x+i),0));
}
constexpr auto signs=[] {
    std::array<uint64_t,256> table{};
    for (int i=0;i<256;++i)
        for (int j=0;j<8;++j) table[i]|=uint64_t(i>>j&1?255:1)<<(j*8);
    return table;
}();
constexpr auto packed_signs=[] {
    std::array<uint64_t,128> table{};
    for (unsigned i=0;i<128;++i) table[i]=signs[i|((std::popcount(i)&1)<<7)];
    return table;
}();
inline __m128i signed_code(uint64_t values,int code) {
    return _mm_sign_epi8(_mm_cvtsi64_si128(values),_mm_cvtsi64_si128(packed_signs[code]));
}
inline __m128i signed_bytes(uint64_t values,int sign) {
    return _mm_sign_epi8(_mm_cvtsi64_si128(values),_mm_cvtsi64_si128(signs[sign]));
}
template<int T> inline __m128i iq(const uint8_t* p,int j,int k,float& scale) {
    if constexpr (T==16 || T==18) {
        const auto* q=p+2+8*j;
        unsigned meta;
        std::memcpy(&meta,T==16?q+4:p+66+4*j,4);
        scale*=(.5f+(meta>>28))*(T==16?.25f:.5f);
        const int sign=(meta>>(7*k))&127;
        if constexpr (T==16) return signed_code(iq2xxs_grid[q[k]],sign);
        return signed_code(iq3xxs_grid[q[2*k]]|(uint64_t(iq3xxs_grid[q[2*k+1]])<<32),sign);
    } else if constexpr (T==17) {
        const auto& b=*(const block_iq2_xs*)p;
        const unsigned code=b.qs[4*j+k];
        scale*=(.5f+((b.scales[j]>>(4*(k/2)))&15))*.25f;
        return signed_code(iq2xs_grid[code&511],code>>9);
    } else if constexpr (T==22) {
        const auto& b=*(const block_iq2_s*)p;
        scale*=(.5f+((b.scales[j]>>(4*(k/2)))&15))*.25f;
        return signed_bytes(iq2s_grid[b.qs[4*j+k]|(((b.qh[j]>>(2*k))&3)<<8)],b.qs[32+4*j+k]);
    } else {
        static_assert(T==21);
        const auto& b=*(const block_iq3_s*)p;
        const auto* q=b.qs+8*j+2*k;
        const int hi=b.qh[j]>>(2*k);
        scale*=1+2*((b.scales[j/2]>>(4*(j&1)))&15);
        const uint64_t a=iq3s_grid[q[0]|((hi&1)<<8)],c=iq3s_grid[q[1]|((hi&2)<<7)];
        return signed_bytes(a|(c<<32),b.signs[4*j+k]);
    }
}
inline __m128i q3(const uint8_t* p,int j,int k,float& scale) {
    const auto& b=*(const block_q3_K*)p;
    const int i=2*j+k/2;
    const int s=((b.scales[i%8]>>(4*(i/8)))&15)|(((b.scales[8+i%4]>>(2*(i/4)))&3)<<4);
    scale=scale_to_float(b.d)*(s-32);
    const auto q=_mm_loadl_epi64((const __m128i*)(b.qs+32*(j/4)+8*k));
    const auto h=_mm_loadl_epi64((const __m128i*)(b.hmask+8*k));
    const auto lo=_mm_and_si128(_mm_srli_epi16(q,2*(j%4)),_mm_set1_epi8(3));
    const auto neg=_mm_cmpeq_epi8(_mm_and_si128(h,_mm_set1_epi8(char(1<<j))),_mm_setzero_si128());
    return _mm_sub_epi8(lo,_mm_and_si128(neg,_mm_set1_epi8(4)));
}
// One 16-byte load, two table lookups for a full low/high nibble row.
template<int M>
inline void mx(const uint8_t* p,int j,const void* const* x,int col,__m256 (&a)[M][4]) {
    const auto& b=((const block_mxfp4*)p)[j];
    const unsigned e=b.e;
    const auto d=_mm256_set1_ps(std::bit_cast<float>(e<2?0x00200000u<<e:(e-1)<<23));
    const auto q=_mm_loadu_si128((const __m128i*)b.qs);
    const auto grid=_mm_loadu_si128((const __m128i*)kvalues_mxfp4);
    const auto mask=_mm_set1_epi8(15);
    const auto lo=_mm_shuffle_epi8(grid,_mm_and_si128(q,mask));
    const auto hi=_mm_shuffle_epi8(grid,_mm_and_si128(_mm_srli_epi16(q,4),mask));
    const __m128i codes[4]={lo,_mm_srli_si128(lo,8),hi,_mm_srli_si128(hi,8)};
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
    for (int k=0;k<4;++k) {
        const auto w=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes[k])),d);
        for (int m=0;m<M;++m) {
            const auto* h=(const uint16_t*)x[m]+col+k*8;
            a[m][k]=_mm256_fmadd_ps(w,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)h)),a[m][k]);
        }
    }
}
// Q3_K: one byte slice supplies 32 adjacent columns. The two halves
// share the same shift and use independent 16-column scales.
template<int M>
inline void q3_block(const uint8_t* p,const void* const* x,int col,__m256 (&a)[M][4]) {
    const auto& b=*reinterpret_cast<const block_q3_K*>(p);
    const auto mask=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.hmask));
    const auto q0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.qs));
    const auto q1=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.qs+32));
    const float base=scale_to_float(b.d);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
    for (int j=0;j<8;++j) {
        const auto lo=_mm256_and_si256(_mm256_srli_epi16(j<4?q0:q1,2*(j&3)),_mm256_set1_epi8(3));
        const auto neg=_mm256_cmpeq_epi8(_mm256_and_si256(mask,_mm256_set1_epi8(char(1<<j))),_mm256_setzero_si256());
        const auto q=_mm256_sub_epi8(lo,_mm256_and_si256(neg,_mm256_set1_epi8(4)));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
        for (int r=0;r<2;++r) {
            const int i=2*j+r;
            const int s=((b.scales[i&7]>>(4*(i>>3)))&15)|(((b.scales[8+(i&3)]>>(2*(i>>2)))&3)<<4);
            const auto scale=_mm256_set1_ps(base*float(s-32));
            const auto half=r?_mm256_extracti128_si256(q,1):_mm256_castsi256_si128(q);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 2
#endif
            for (int h=0;h<2;++h) {
                const int k=2*r+h;
                const auto code=_mm256_cvtepi8_epi32(h?_mm_srli_si128(half,8):half);
                const auto w=_mm256_mul_ps(_mm256_cvtepi32_ps(code),scale);
                for (int m=0;m<M;++m) {
                    const auto* v=static_cast<const uint16_t*>(x[m])+col+j*32+8*k;
                    a[m][k]=_mm256_fmadd_ps(w,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)v)),a[m][k]);
                }
            }
        }
    }
}

template<int T,int M>
inline void dot(const uint8_t* p,const void* const* x,int start,int end,float* values) {
    constexpr int stride=T==11?sizeof(block_q3_K):T==16?sizeof(block_iq2_xxs):
        T==17?sizeof(block_iq2_xs):T==18?sizeof(block_iq3_xxs):T==21?sizeof(block_iq3_s):
        T==22?sizeof(block_iq2_s):8*sizeof(block_mxfp4);
    __m256 a[M][4]{};
    for (int i=start;i<end;i+=256) {
        const uint8_t* b=p+(i/256)*stride;
        if constexpr (T==11 && M==1) {
            q3_block<M>(b,x,i,a);
            continue;
        }
        uint16_t v;
        std::memcpy(&v,b,2);
        const float d=scale_to_float(v);
        for (int j=0;j<8;++j) {
            if constexpr (T==39) {
                mx<M>(b,j,x,i+j*32,a);
            } else
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 4
#endif
            for (int k=0;k<4;++k) {
                float scale=d;
                __m128i code;
                if constexpr (T==11) code=q3(b,j,k,scale);
                else code=iq<T>(b,j,k,scale);
                const auto weight=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(code)),_mm256_set1_ps(scale));
                for (int m=0;m<M;++m) {
                    const auto* h=(const uint16_t*)x[m]+i+j*32+k*8;
                    a[m][k]=_mm256_fmadd_ps(weight,_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)h)),a[m][k]);
                }
            }
        }
    }
    for (int m=0;m<M;++m) {
        const auto* c=a[m];
        float v[8];
        _mm256_storeu_ps(v,_mm256_add_ps(_mm256_add_ps(c[0],c[2]),_mm256_add_ps(c[1],c[3])));
        values[m]=((v[0]+v[4])+(v[2]+v[6]))+((v[1]+v[5])+(v[3]+v[7]));
    }
}
template<int T,bool Down,int M>
void rows(const NativeFmt& f,const uint8_t* blob,const void* const* x,float* const* out,int lo,int hi) {
    const int cut=f.fp16_split;
    for (int r=lo;r<hi;++r) {
        float a[M],b[M];
        if constexpr (Down) {
            const auto* p=blob+f.down_off+r*f.d_row;
            dot<T,M>(p,x,0,cut,a);
            dot<T,M>(p,x,cut,2304,b);
            for (int m=0;m<M;++m) out[m][r]=a[m]+b[m];
        } else {
            const auto* p=blob+r*f.gu_row;
            dot<T,M>(p,x,0,5120,a);
            dot<T,M>(p+f.up_off,x,0,5120,b);
            for (int m=0;m<M;++m) {
                const float cap=f.swiglu_limit,g=std::min(a[m],cap),u=std::clamp(b[m],-cap,cap);
                out[m][r]=g/(1.f+float(std::exp(-double(g))))*u;
            }
        }
    }
}
template<int T,bool Down>
void group(const NativeFmt& f,const uint8_t* blob,const void* const* x,int nt,float* const* out,int lo,int hi) {
    int i=0;
    for (;i+2<=nt;i+=2) rows<T,Down,2>(f,blob,x+i,out+i,lo,hi);
    if (i<nt) rows<T,Down,1>(f,blob,x+i,out+i,lo,hi);
}
void gu(const NativeFmt& f,const uint8_t* blob,const void* const* x,int nt,float* const* out,int lo,int hi) {
#define G(T) case T: return group<T,false>(f,blob,x,nt,out,lo,hi)
    switch (f.gu_type) { G(11); G(16); G(17); G(18); G(22); default: std::abort(); }
#undef G
}
void down(const NativeFmt& f,const uint8_t* blob,const void* const* x,int nt,float* const* out,int lo,int hi) {
#define D(T) case T: return group<T,true>(f,blob,x,nt,out,lo,hi)
    switch (f.d_type) { D(11); D(21); D(39); default: std::abort(); }
#undef D
}
}
#else
// native_fp16_split refuses this configuration on non-AVX2 hosts.
namespace basalt::kernels::cpu::fp16 {
void pack(const float*,void*,int) { std::abort(); }
void gu(const NativeFmt&,const uint8_t*,const void* const*,int,float* const*,int,int) { std::abort(); }
void down(const NativeFmt&,const uint8_t*,const void* const*,int,float* const*,int,int) { std::abort(); }
}
#endif
