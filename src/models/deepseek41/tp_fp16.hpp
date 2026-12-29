#pragma once
#include "basalt/kernels/iq_kernels.hpp"

namespace basalt::models::deepseek41 {
// Both products take combined gate/up then down blobs, a device array of
// group boundaries and entry -> output/input row maps. gu and mid need
// 2*entries*n_ff floats and entries*n_ff halves respectively.
void fp16_stage(const float* x,float* mapped,void* dest,int n,void* stream);
void fp16_group(const kernels::NativeExpertLayout& l,float cap,const unsigned long long* blobs,
               const int* starts,const int* dst,const int* tok,int groups,int entries,
               const void* input,float* gu,void* mid,float* out,void* stream);
void fp16_prompt(const kernels::NativeExpertLayout& l,float cap,const unsigned long long* blobs,
               const int* starts,const int* dst,const int* tok,int groups,int entries,
               const void* input,float* gu,void* mid,float* out,void* stream);
}
