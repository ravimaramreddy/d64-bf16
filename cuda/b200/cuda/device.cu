// CUDA reference backend for a packed, row-major weight matrix.
// One thread owns four consecutive columns. A warp computes one output row.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U = uint32_t;
using H = uint16_t;
using B = uint8_t;
struct Packed {
    const U *data;
    const B *base;
    const B *code;
    const U *tags;
    const U *heads;
    const U *rare;
};

__device__ inline H bits(U sf, U e) {
    return ((sf&128u)<<8) | ((e&255u)<<7) | (sf&127u);
}
__device__ inline ushort4 quad(Packed a, U q) {
    U sf = a.data[q];
    U c = a.code[q];
    U h = (a.tags[q >> 3] >> (4*(q&7))) & 15;
    U lc = (c | (c << 12)) & 0x000f000fu;
    U l = (lc * 65u) & 0x03030303u;
    U hi = (h * 0x00810204u) & 0x04040404u;
    U e = U(a.base[q >> 4]) * 0x01010101u - l - hi;
    if(h == 15) e = a.rare[a.heads[q >> 8] + c];
    return make_ushort4(bits(sf,e),bits(sf>>8,e>>8),bits(sf>>16,e>>16),bits(sf>>24,e>>24));
}
__device__ inline float bf(H x) {return __uint_as_float(U(x)<<16);}
__device__ inline H rn(float f) {
    U v=__float_as_uint(f);
    return H((v + 32767u + ((v>>16)&1u))>>16);
}
__device__ inline float mxvalue(U value, float scale) {
    H h = ((value & 128u)<<8) | ((value & 127u)<<7);
    return __half2float(__ushort_as_half(h)) * scale;
}
template<int mode> __device__ inline ushort4 loadw(Packed a, U q) {
    if constexpr (mode==0) return reinterpret_cast<const ushort4*>(a.data)[q];
    if constexpr (mode==1) return quad(a,q);
    U v=a.data[q];
    float s=__uint_as_float(U(a.base[q>>3])<<23)*256.f;
    return make_ushort4(rn(mxvalue(v,s)),rn(mxvalue(v>>8,s)),rn(mxvalue(v>>16,s)),rn(mxvalue(v>>24,s)));
}
template<int mode, int F>
__global__ void product(Packed a, const ushort4* __restrict__ x, H* __restrict__ y, int m, int n) {
    int g=blockIdx.x*blockDim.x+threadIdx.x;
    U row=g>>5, lane=g&31;
    if(row>=m) return;
    float total=0.0f;
    U stride=n/4;
    for(U k=lane;k<stride;k+=F*32) {
        ushort4 act[F],w[F];
        #pragma unroll
        for(int j=0;j<F;j++) {
            act[j]=x[k+32*j];
            w[j]=loadw<mode>(a,row*stride+k+32*j);
        }
        #pragma unroll
        for(int j=0;j<F;j++) {
            total=__fmaf_rn(bf(act[j].x),bf(w[j].x),total);
            total=__fmaf_rn(bf(act[j].y),bf(w[j].y),total);
            total=__fmaf_rn(bf(act[j].z),bf(w[j].z),total);
            total=__fmaf_rn(bf(act[j].w),bf(w[j].w),total);
        }
    }
    #pragma unroll
    for(int i=16;i>0;i>>=1) total=__fadd_rn(total,__shfl_down_sync(0xffffffffu,total,i));
    if(!lane) y[row]=rn(total);
}
template<int mode>
__global__ void recover(Packed a, const int64_t *indices, ushort4 *y, U size, U stride){
    U q=blockDim.x*blockIdx.x+threadIdx.x;
    if(q<size) {
        U src=indices ? U(indices[q/stride])*stride+(q%stride) : q;
        y[q]=loadw<mode>(a,src);
    }
}
extern "C" void apply(int mode,int m,int n,void *d,void *b,void *c,void *h,void *p,void *r,void *x,void *y,int u,int t,void *stream) {
    Packed a={(U*)d,(B*)b,(B*)c,(U*)h,(U*)p,(U*)r};
    auto s=(cudaStream_t)stream;
    if(!u){
        U q=U(m)*U(n)/4;
        if(mode==1) recover<1><<<(q+255)/256,256,0,s>>>(a,(int64_t*)x,(ushort4*)y,q,n/4);
        else recover<2><<<(q+255)/256,256,0,s>>>(a,(int64_t*)x,(ushort4*)y,q,n/4);
        return;
    }
    U blocks=(m*32+t-1)/t;
    #define LAUNCH(M,F) product<M,F><<<blocks,t,0,s>>>(a,(ushort4*)x,(H*)y,m,n)
    #define SELECT(M) switch(u){case 1:LAUNCH(M,1);break;case 2:LAUNCH(M,2);break;case 3:LAUNCH(M,3);break;case 4:LAUNCH(M,4);break;case 5:LAUNCH(M,5);break;}
    if(mode==1){SELECT(1)}else if(mode==2){SELECT(2)}else{SELECT(0)}
}
