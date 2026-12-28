// B200 short prefill. Selected gate/up and down projections.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U = uint32_t;
using H = uint16_t;
using B = uint8_t;
__device__ inline H rn(float f) {
    U v=__float_as_uint(f);
    return H((v + 32767u + ((v>>16)&1u))>>16);
}
namespace tile12 {
struct A {
    uint4 *sf;
    B *bases;
    U *codes;
    U *tags;
    U *heads;
    U *rare;
};
using S=cudaStream_t;
__device__ __forceinline__ uint2 join(U sf,U hi) {
    return make_uint2(__byte_perm(sf,hi,0x5140),__byte_perm(sf,hi,0x7362));
}
__device__ __forceinline__ void tensor(float4 &v,uint2 a,uint2 b,uint2 x){
    // Permute the K columns the same way in the two matrix operands.
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(x.x),"r"(x.y));
}
__device__ __forceinline__ uint2 keep_input(const uint2 *x){
    uint2 v;
    asm("ld.global.L1::evict_last.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x),"=r"(v.y) : "l"(x));
    return v;
}
}
#ifndef S18_INVERT
#define S18_INVERT 1
#endif
namespace k20 {
using namespace tile12;
constexpr U TOP=0x04040404u, ALL=0x07070707u, LOW=0x03030303u;
constexpr bool inverse=S18_INVERT!=0;
struct Header { U p,q,h,start,b0,b1; };
__device__ __forceinline__ U delta(const Header& g,U i){
    if(i<6)return ((i<2?g.p:i<4?g.q:g.h)>>(3*(i&1)))&ALL;
    return (((i==6?g.p:g.q)>>6)&LOW)|((g.h>>(i==6?4:5))&TOP);
}
__device__ __forceinline__ U restore(const U *rare,U bias,U bank,U d){
    U hi=inverse?bank+d:bank-d,index;
    asm("dp4a.u32.u32 %0,%1,%2,%3;":"=r"(index):"r"(d),"r"(0x40100401u),"r"(bias));
    uintptr_t ptr=uintptr_t(rare)+4u*index;
    if constexpr(inverse){
        asm volatile("{ .reg .pred normal; setp.ne.u32 normal,%2,0; "
                     "@!normal ld.global.nc.u32 %0,[%1]; }"
                     : "+r"(hi):"l"(ptr),"r"(d&TOP));
    }else{
        asm volatile("{ .reg .pred exc; setp.eq.u32 exc,%2,0x04040404; "
                     "@exc ld.global.nc.u32 %0,[%1]; }"
                     : "+r"(hi):"l"(ptr),"r"(d&TOP));
    }

    return hi;
}
struct Exponents { U e[8]; };
struct Operands { uint4 l,r; uint2 z[4]; };
template<bool Pair>
__device__ __forceinline__ Exponents prepare(A a,const Header &g){
    Exponents e;
    #pragma unroll
    for(U k=0;k<8;k++){
        U i=Pair?(k>>1)+4*(k&1):k;
        e.e[i]=restore(a.rare,g.start,i<4?g.b0:g.b1,delta(g,i));
    }
    return e;
}
__device__ __forceinline__ uint2 combine_exponent(U low,U high){
    uint2 out=join(low,high);
    out.x=__funnelshift_r(out.x,out.x,1);
    out.y=__funnelshift_r(out.y,out.y,1);
    return out;
}
}
namespace k23 {
using namespace tile12;
using Header=k20::Header;
using Operands=k20::Operands;
constexpr U RECORD=352; // 32-bit words
static_assert(k20::inverse);
template<bool Stream> __device__ __forceinline__ Header head(A a,U slot,U lane){
    const U *z=(const U*)a.sf+RECORD*slot;
    auto pq=((const uint2*)z)+lane;
    uint2 codes=Stream?__ldcs(pq):__ldg(pq);
    U tags=Stream?__ldcs(z+64+lane):__ldg(z+64+lane);
    U base=__ldg((const H*)a.bases+slot*8+(lane>>2));
    return {codes.x,codes.y,tags,__ldg(a.heads+slot),
            __byte_perm(base,0,0x0000)-k20::ALL,__byte_perm(base,0,0x1111)-k20::ALL};
}
}
namespace k65 {
using namespace tile12;
template<int Strategy>
__device__ __forceinline__ void payload(const uint4 *p,uint4 &x,uint4 &y){
    if constexpr(Strategy==5){
        asm("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];":
          "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w),"=r"(y.x),"=r"(y.y),"=r"(y.z),"=r"(y.w):"l"(p));
    }else{
        asm("ld.global.L1::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];":
          "=r"(x.x),"=r"(x.y),"=r"(x.z),"=r"(x.w),"=r"(y.x),"=r"(y.y),"=r"(y.z),"=r"(y.w):"l"(p));
    }
}
}
// Whole output-row tiles. Each warp decodes the 16x64 record once and
// reuses it for B groups of eight native BF16 activation rows. All K groups
// remain contiguous and keep the observed native order.
namespace sg146 {
using namespace tile12;
struct Tile { k23::Header h; uint4 l,r; };

template<bool Wide,bool Early>
__device__ __forceinline__ Tile load(A a,U slot,U lane){
    Tile t={};
    t.h=k23::head<true>(a,slot,lane);
    if constexpr(Early){
        auto z=a.sf+slot*88+24;
        if constexpr(Wide)k65::payload<0>(z+2*lane,t.l,t.r);
        else {t.l=__ldcs(z+lane);t.r=__ldcs(z+lane+32);}
    }
    return t;
}
template<int N,bool Wide,int B,bool Early,bool Packed>
__device__ __forceinline__ void apply(A a,U slot,U lane,Tile part,const uint2* const (&src)[B],
                                        U k,float4 (&sum)[B]){
    auto e=k20::prepare<false>(a,part.h);
    if constexpr(!Early){
        auto z=a.sf+slot*88+24;
        if constexpr(Wide)k65::payload<0>(z+2*lane,part.l,part.r);
        else {part.l=__ldcs(z+lane);part.r=__ldcs(z+lane+32);}
    }
    U lo[4]={part.l.x,part.l.y,part.l.z,part.l.w};
    U hi[4]={part.r.x,part.r.y,part.r.z,part.r.w};
    uint2 z[B][4];
    #pragma unroll
    for(U b=0;b<B;b++){
        #pragma unroll
        for(U j=0;j<4;j++)z[b][j]=keep_input(src[b]+(Packed?128*k+32*j:16*k+4*j));
    }
    #pragma unroll
    for(U j=0;j<4;j++){
        auto l=k20::combine_exponent(lo[j],e.e[j]);
        auto r=k20::combine_exponent(hi[j],e.e[j+4]);
        #pragma unroll
        for(U b=0;b<B;b++)tensor(sum[b],l,r,z[b][j]);
    }
}
template<int M,int N,bool Wide,int B,int D,int Parts,bool Early,int Warps,bool Packed>
__global__ void __launch_bounds__(32*Warps)
panel(A a,const uint2* __restrict__ x,H* __restrict__ out,float* __restrict__ tmp,U rows){
    static_assert(Parts==1 ? (N/64)%D==0 : Parts==7 && N==15360 && D==5);
    constexpr U Span=Parts==7?35:N/64;
    U Steps=Parts==7 && blockIdx.y==6?30:Span;
    constexpr bool Gate=M==30720;
    U lane=threadIdx.x&31;
    U row=blockIdx.x*Warps+(threadIdx.x>>5);
    if(row>=M/16)return;
    U batch=blockIdx.z*8*B;
    U start=blockIdx.y*Span;
    U tile=row*(N/64)+start;
    const uint2 *src[B];
    float4 sum[B]={};
    #pragma unroll
    for(U b=0;b<B;b++){
        U r=batch+8*b+(lane>>2);
        if constexpr(Packed)src[b]=x+(batch+8*b<rows?batch+8*b:0)*(N/4)+lane+128*start;
        else src[b]=x+(r<rows?r:0)*(N/4)+(lane&3)+16*start;
    }
    Tile queued[D];
    #pragma unroll
    for(U j=0;j<D;j++)queued[j]=load<Wide,Early>(a,tile+j,lane);
    #pragma unroll 1
    for(U k=0;k<Steps-D;k+=D){
        #pragma unroll
        for(U j=0;j<D;j++){
            auto now=queued[j];
            queued[j]=load<Wide,Early>(a,tile+k+D+j,lane);
            apply<N,Wide,B,Early,Packed>(a,tile+k+j,lane,now,src,k+j,sum);
        }
    }
    #pragma unroll
    for(U j=0;j<D;j++)apply<N,Wide,B,Early,Packed>(a,tile+Steps-D+j,lane,queued[j],src,Steps-D+j,sum);
    U col=row*(Gate?8:16)+(lane>>2);
    constexpr U Side=Gate?M/2:8;
    #pragma unroll
    for(U b=0;b<B;b++){
        U r=batch+8*b+2*(lane&3);
        if(r<rows){
            U loc=r*M+col;
            if constexpr(Parts==1){
                out[loc]=rn(sum[b].x);out[loc+M]=rn(sum[b].y);
                out[loc+Side]=rn(sum[b].z);out[loc+Side+M]=rn(sum[b].w);
            }else{
                loc+=blockIdx.y*rows*M;
                tmp[loc]=sum[b].x;tmp[loc+M]=sum[b].y;
                tmp[loc+Side]=sum[b].z;tmp[loc+Side+M]=sum[b].w;
            }
        }
    }
}
template<int Parts>
__global__ void reduce(const float* __restrict__ tmp,H* __restrict__ out,U count){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    float s=0.f;
    #pragma unroll
    for(U j=0;j<Parts;j++)s=__fadd_rn(s,tmp[j*count+i]);
    out[i]=rn(s);
}
// A single lightweight pass transposes activation groups of eight rows.
template<int N>
__global__ void compact(const uint2* __restrict__ input,uint2* __restrict__ scratch,U rows){
    U i=blockIdx.x*blockDim.x+threadIdx.x,lane=i&31;
    U r=(i/(2*N))*8+(lane>>2);
    U j=(i%(2*N))/32;
    scratch[i]=r<rows?input[r*(N/4)+j*4+(lane&3)]:make_uint2(0,0);
}
template<int M,int N,bool Wide,int B,int D,int Parts,bool Early,int Warps,bool Packed>
int run(A a,const uint2 *x,H *y,float *scratch,uint2 *packed,U rows,cudaStream_t s){
    if((Parts>1)!=bool(scratch))return -12;
    if(Packed!=bool(packed))return -13;
    if constexpr(Packed){
        static_assert((2*N)%128==0);
        compact<N><<<((rows+7)/8)*(2*N/128),128,0,s>>>(x,packed,rows);
        x=packed;
    }
    dim3 grid((M/16+Warps-1)/Warps,Parts,(rows+8*B-1)/(8*B));
    panel<M,N,Wide,B,D,Parts,Early,Warps,Packed><<<grid,32*Warps,0,s>>>(a,x,y,scratch,rows);
    if constexpr(Parts>1)reduce<Parts><<<(M*rows+255)/256,256,0,s>>>(scratch,y,M*rows);
    return int(cudaPeekAtLastError());
}
}
extern "C" int launch146(int m,int n,int rows,int wide,int parts,int mode,
                void*d,void*b,void*c,void*h,void*p,void*r,void*src,void*out,void*buf,void*packed,void*stream){
    using namespace sg146;
    if(!d||!b||!p||!src||!out||rows<12||rows>128||rows%2||uintptr_t(src)%8)return -10;
    A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    auto x=(const uint2*)src;auto y=(H*)out;auto ws=(float*)buf;
    auto st=(cudaStream_t)stream;
    if(m==30720 && n==3840 && rows==20 && wide==1 && parts==1 && mode==10)
        return run<30720,3840,1,3,4,1,0,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==30720 && n==3840 && rows==24 && wide==1 && parts==1 && mode==10)
        return run<30720,3840,1,3,4,1,0,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==30720 && n==3840 && rows==28 && wide==1 && parts==1 && mode==26)
        return run<30720,3840,1,4,3,1,0,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==30720 && n==3840 && rows==32 && wide==1 && parts==1 && mode==26)
        return run<30720,3840,1,4,3,1,0,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==30720 && n==3840 && rows==48 && wide==1 && parts==1 && mode==28)
        return run<30720,3840,1,3,4,1,1,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==3840 && n==15360 && rows==20 && wide==1 && parts==7 && mode==8)
        return run<3840,15360,1,3,5,7,0,2,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==3840 && n==15360 && rows==24 && wide==1 && parts==7 && mode==8)
        return run<3840,15360,1,3,5,7,0,2,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==3840 && n==15360 && rows==28 && wide==1 && parts==7 && mode==16)
        return run<3840,15360,1,4,5,7,0,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==3840 && n==15360 && rows==32 && wide==1 && parts==7 && mode==16)
        return run<3840,15360,1,4,5,7,0,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    if(m==3840 && n==15360 && rows==48 && wide==1 && parts==7 && mode==10)
        return run<3840,15360,1,3,5,7,0,4,1>(a,x,y,ws,(uint2*)packed,rows,st);
    return -11;
}
