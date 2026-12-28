// K20 carries eight restored exponent words across loop iterations. It can
// also load the raw metadata two iterations ahead. The six D64 arrays,
// tile order, MMA operand order and original split counts are unchanged.
#include "tile12.cu"
#ifndef S18_INVERT
#define S18_INVERT 1
#endif
namespace k20 {
using namespace tile12;
constexpr U TOP=0x04040404u, ALL=0x07070707u, LOW=0x03030303u;
constexpr bool inverse=S18_INVERT!=0;
struct Header { U p,q,h,start,b0,b1; };
__device__ __forceinline__ Header header(A a,U tile,U lane){
    U part=tile*64+lane;
    return {__ldg(a.codes+part),__ldg(a.codes+part+32),__ldg(a.tags+tile*32+lane),
        __ldg(a.heads+tile)-(inverse?0u:340u),
        U(__ldg(a.bases+16*tile+(lane>>2)))*0x01010101u-(inverse?ALL:0u),
        U(__ldg(a.bases+16*tile+8+(lane>>2)))*0x01010101u-(inverse?ALL:0u)};
}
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
__device__ __forceinline__ Operands inputs(A a,U tile,U lane,const uint2 *src){
    U part=tile*64+lane;
    Operands x;
    x.l=__ldcg(a.sf+part);x.r=__ldcg(a.sf+part+32);
    #pragma unroll
    for(U j=0;j<4;j++)x.z[j]=keep_input(src+4*j);
    return x;
}
__device__ __forceinline__ uint2 combine_exponent(U low,U high){
    uint2 out=join(low,high);
    out.x=__funnelshift_r(out.x,out.x,1);
    out.y=__funnelshift_r(out.y,out.y,1);
    return out;
}
__device__ __forceinline__ void compute(const Exponents &e,const Operands &x,float4 &acc){
    U lo[4]={x.l.x,x.l.y,x.l.z,x.l.w},hi[4]={x.r.x,x.r.y,x.r.z,x.r.w};
    #pragma unroll
    for(U j=0;j<4;j++){
        uint2 w=combine_exponent(lo[j],e.e[j]);
        uint2 v=combine_exponent(hi[j],e.e[j+4]);
        tensor(acc,w,v,x.z[j]);
    }
}
template<int M,int Split,int Threads,bool Parallel>
__device__ __forceinline__ void finish(H *y,U row,U lane,U group,float4 acc){
    if constexpr(Split==1){
        store(acc,y,M,row,lane);
    }else if constexpr(Parallel){
        // Scalar planes let two or four warps own disjoint output components.
        // Each load accesses consecutive shared-memory banks.
        constexpr U owners=Split>=4?4:2;
        __shared__ float partial[4][Threads];
        partial[0][threadIdx.x]=acc.x;partial[1][threadIdx.x]=acc.y;
        partial[2][threadIdx.x]=acc.z;partial[3][threadIdx.x]=acc.w;
        __syncthreads();
        if(group<owners){
            U loc=(lane&3)*2*M+16*row+(lane>>2);
            #pragma unroll
            for(U c=0;c<4;c+=owners){
                U component=c+group;
                float total=0.f;
                #pragma unroll
                for(U j=0;j<Split;j++)total+=partial[component][32*j+lane];
                y[loc+(component&1)*M+(component>>1)*8]=rn(total);
            }
        }
    }else{
        __shared__ float4 partial[Threads];
        partial[threadIdx.x]=acc;
        __syncthreads();
        if(group==0){
            float4 sum={0.f,0.f,0.f,0.f};
            sum.x+=acc.x;sum.y+=acc.y;sum.z+=acc.z;sum.w+=acc.w;
            #pragma unroll
            for(U j=1;j<Split;j++){
                float4 v=partial[32*j+lane];
                sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
            }
            store(sum,y,M,row,lane);
        }
    }
}
// V0 and V1 carry exponent words. V2 and V3 additionally pipeline the
// raw header. V4 and V5 hoist address offsets and pair the high and low
// row groups. V6 and V7 use the component-wise parallel reduction.
}
namespace gate22 {
using namespace tile12;
constexpr U WIDTH=3840, HALF=15360;
__device__ __forceinline__ H activate(const H *lut,float gate,float up){
    return rn(bf(__ldg(lut+rn(gate)))*bf(rn(up)));
}
template<int Split,int Mode>
__device__ __forceinline__ void finish(H *y,const H *lut,U row,U lane,U group,float4 acc){
    U loc=(lane&3)*2*HALF+row*8+(lane>>2);
    if constexpr(Mode==2){
        // Each warp keeps one output pair and sends the other pair only.
        static_assert(Split==2);
        __shared__ float2 other[64];
        other[threadIdx.x]=group==0?float2{acc.y,acc.w}:float2{acc.x,acc.z};
        __syncthreads();
        float2 v=other[threadIdx.x^32];
        float2 left=group==0?float2{acc.x,acc.z}:v;
        float2 right=group==0?v:float2{acc.y,acc.w};
        float gate=0.f,up=0.f;
        gate+=left.x;gate+=right.x;up+=left.y;up+=right.y;
        y[loc+group*HALF]=activate(lut,gate,up);
    }else if constexpr(Mode==1){
        __shared__ float2 parts[2][32*Split];
        parts[0][threadIdx.x]={acc.x,acc.z};
        parts[1][threadIdx.x]={acc.y,acc.w};
        __syncthreads();
        if(group<2){
            float gate=0.f,up=0.f;
            #pragma unroll
            for(U j=0;j<Split;j++){
                float2 p=parts[group][j*32+lane];
                gate+=p.x;up+=p.y;
            }
            y[loc+group*HALF]=activate(lut,gate,up);
        }
    }else{
        __shared__ float4 parts[32*Split];
        parts[threadIdx.x]=acc;
        __syncthreads();
        if(!group){
            float4 s={0,0,0,0};
            #pragma unroll
            for(U j=0;j<Split;j++){
                float4 v=parts[j*32+lane];
                s.x+=v.x;s.y+=v.y;s.z+=v.z;s.w+=v.w;
            }
            y[loc]=activate(lut,s.x,s.z);
            y[loc+HALF]=activate(lut,s.y,s.w);
        }
    }
}
}
