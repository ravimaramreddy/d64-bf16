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
__device__ __forceinline__ H final23(float x){
    H out;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(out) : "f"(x));
    return out;
}
namespace gate22 {
using namespace tile12;
constexpr U WIDTH=3840, HALF=15360;
__device__ __forceinline__ H activate(const float *lut,float gate,float up){
    return final23(__ldg(lut+rn(gate))*bf(rn(up)));
}
template<int Split,int Mode>
__device__ __forceinline__ void finish(H *y,const float *lut,U row,U lane,U group,float4 acc){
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
#if CUDART_VERSION < 12030
#error "This experiment requires CUDA graph support for programmatic dependencies."
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#error "Programmatic launch requires SM90+."
#endif
namespace pdl17 {
using namespace tile12;

__device__ __forceinline__ const uint2 *ordered(const uint2 *p){
    const uint2 *q;
    asm volatile("griddepcontrol.wait;\n\tmov.b64 %0,%1;"
                 : "=l"(q) : "l"(p) : "memory");
    // Only a downstream launch that explicitly opts in may start early.
    // Its own wait still fences every read of the result of this kernel.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return q;
}

__device__ __forceinline__ uint2 input(const uint2 *p) {
    uint2 v;
    asm volatile("ld.global.L1::evict_last.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x),"=r"(v.y) : "l"(p) : "memory");
    return v;
}

template<class Kernel,class... Args>
int launch(U blocks,U threads,S stream,Kernel kernel,Args... args){
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t config{};
    config.gridDim=dim3(blocks);
    config.blockDim=dim3(threads);
    config.stream=stream;
    config.attrs=&attr;
    config.numAttrs=1;
    return int(cudaLaunchKernelEx(&config,kernel,args...));
}

// Hazard test only. The upstream grid intentionally announces eligibility
// before writing any activations. The downstream grid must wait before reading.
__global__ void produce(const uint2 *src,uint2 *x,U size){
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    __nanosleep(8000);
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size)x[i]=src[i];
}
__global__ void consume(const uint2 *y,uint2 *dst,U size){
    asm volatile("griddepcontrol.wait;" ::: "memory");
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size)dst[i]=input(y+i);
}
}
extern "C" int pdl_probe(int after,void*src,void*dst,U words,void*stream){
    const uint2 *a=(const uint2*)src;
    uint2 *b=(uint2*)dst;
    if(!after){
        pdl17::produce<<<(words+127)/128,128,0,tile12::S(stream)>>>(a,b,words);
        return int(cudaPeekAtLastError());
    }
    return pdl17::launch((words+127)/128,128,tile12::S(stream),pdl17::consume,a,b,words);
}
namespace k23 {
using namespace tile12;
using Header=k20::Header;
using Operands=k20::Operands;
constexpr U RECORD=352; // 32-bit words
static_assert(k20::inverse);
__device__ __forceinline__ U physical(U tile,U width,U split,bool major){
    if(!major)return tile;
    U k=tile%width;
    return tile-k+(k%split)*(width/split)+k/split;
}
__global__ void repack(A in,A dst,U width,U split,bool major,U total){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    U tile=i>>5,lane=i&31,part=64*tile+lane;
    U slot=physical(tile,width,split,major);
    U *z=(U*)dst.sf+slot*RECORD;
    ((uint2*)z)[lane]=make_uint2(in.codes[part],in.codes[part+32]);
    z[64+lane]=in.tags[i];
    ((uint4*)(z+96))[lane]=in.sf[part];
    ((uint4*)(z+96))[lane+32]=in.sf[part+32];
    if(lane<8)((H*)dst.bases)[8*slot+lane]=U(in.bases[tile*16+lane])|(U(in.bases[tile*16+8+lane])<<8);
    if(!lane)dst.heads[slot]=in.heads[tile];
}
template<bool Stream> __device__ __forceinline__ Header head(A a,U slot,U lane){
    const U *z=(const U*)a.sf+RECORD*slot;
    auto pq=((const uint2*)z)+lane;
    uint2 codes=Stream?__ldcs(pq):__ldg(pq);
    U tags=Stream?__ldcs(z+64+lane):__ldg(z+64+lane);
    U base=__ldg((const H*)a.bases+slot*8+(lane>>2));
    return {codes.x,codes.y,tags,__ldg(a.heads+slot),
            __byte_perm(base,0,0x0000)-k20::ALL,__byte_perm(base,0,0x1111)-k20::ALL};
}
template<bool Stream> __device__ __forceinline__ Operands inputs(A a,U slot,U lane,const uint2 *src){
    const uint4 *z=a.sf+slot*(RECORD/4)+24+lane;
    Operands x;
    x.l=Stream?__ldcs(z):__ldcg(z);
    x.r=Stream?__ldcs(z+32):__ldcg(z+32);
    #pragma unroll
    for(U j=0;j<4;j++)x.z[j]=pdl17::input(src+j*4);
    return x;
}
__device__ __forceinline__ uint2 word(A a,const Header &h,U i,U low){
    U high=k20::restore(a.rare,h.start,i<4?h.b0:h.b1,k20::delta(h,i));
    return k20::combine_exponent(low,high);
}
}
// Blackwell issues one 256-bit load for a pair of MMA operands.
// The transposition is bijective. No new padding or pointers.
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
__global__ void zip(uint4 *records,U count,bool undo){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    U row=i>>5,lane=i&31;
    if(row>=count)return;
    uint4 *p=records+row*88+24;
    uint4 x=p[undo?2*lane:lane],y=p[undo?2*lane+1:lane+32];
    __syncwarp();
    p[undo?lane:2*lane]=x;p[undo?lane+32:2*lane+1]=y;
}
template<bool Gate> __global__ void restore(A a,uint2 *out,U n,U words){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=words)return;
    U tile=i>>5,lane=i&31;
    auto g=k23::head<true>(a,tile,lane);
    uint4 l,r;payload<0>(a.sf+tile*88+24+2*lane,l,r);
    U v[8]={l.x,l.y,l.z,l.w,r.x,r.y,r.z,r.w};
    #pragma unroll
    for(U j=0;j<8;j++){
        U pos=src4(tile,n,lane,j);
        if constexpr(Gate)pos=pos-(tile/60)*8*960+(j>>2)*(15360-8)*960;
        out[pos]=k23::word(a,g,j,v[j]);
    }
}
}
extern "C" int zip65(void *buf,int count,int undo,void *st){
    if(!buf||((uintptr_t)buf%32)||count<=0)return -1;
    k65::zip<<<(count+3)/4,128,0,(cudaStream_t)st>>>((uint4*)buf,count,undo);
    return (int)cudaPeekAtLastError();
}
extern "C" int full65(int op,int m,int n,void*d,void*b,void*c,void*h,void*p,void*r,void*out,void*st){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    U size=m*n/32;
    if(op==1)k65::restore<false><<<(size+127)/128,128,0,(cudaStream_t)st>>>(a,(uint2*)out,n,size);
    else if(op==3&&m==30720&&n==3840)k65::restore<true><<<(size+127)/128,128,0,(cudaStream_t)st>>>(a,(uint2*)out,n,size);
    else return -2;
    return (int)cudaPeekAtLastError();
}


// Contiguous records. Change only when a warp reads or decodes rare exponents.
// Values 0..31 come from a bounded warp pool. Values 32..255 retain the original address.
namespace k65 {
using namespace tile12;
struct Item {
    k23::Header h;
    uint4 lo,hi;
    U pool;
    k20::Exponents ready;
};
template<int Strategy,bool Full> __device__ __forceinline__ Item start(A a,U slot,U lane,U count){
    Item t;
    t.h=k23::head<true>(a,slot,lane);
    if constexpr(Full){
        payload<Strategy>(a.sf+slot*88+24+2*lane,t.lo,t.hi);
    }
    if constexpr(Strategy==1){
        if(lane<2 && t.h.start+lane*16<count){
            asm volatile("prefetch.global.L1 [%0];"::"l"(a.rare+t.h.start+lane*16));
        }
    }
    if constexpr(Strategy==2){
        U pos=t.h.start+lane;
        t.pool=pos<count?__ldg(a.rare+pos):0;
    }
    if constexpr(Strategy==3)t.ready=k20::prepare<false>(a,t.h);
    if constexpr(Strategy==4){
        if(lane<4 && t.h.start+lane*8<count){
            asm volatile("prefetch.global.L2 [%0];"::"l"(a.rare+t.h.start+lane*8));
        }
    }
    return t;
}
__device__ __forceinline__ U lookup(A a,U d,U bank,U head,U pool){
    U rank;
    asm("dp4a.u32.u32 %0,%1,%2,0;":"=r"(rank):"r"(d),"r"(0x40100401u));
    U alt=__shfl_sync(0xffffffffu,pool,rank&31);
    if((d&k20::TOP)==0){
        if(rank>=32)alt=__ldg(a.rare+head+rank);
        return alt;
    }
    return bank+d;
}
template<int Strategy,int Tile,bool Full> __device__ __forceinline__ void finish(
        A a,U slot,U lane,const uint2 *src,Item t,float4 *acc){
    k20::Exponents e;
    if constexpr(Strategy==2){
        #pragma unroll
        for(int i=0;i<8;i++)e.e[i]=lookup(a,k20::delta(t.h,i),i<4?t.h.b0:t.h.b1,t.h.start,t.pool);
    }else if constexpr(Strategy==3)e=t.ready;
    else e=k20::prepare<false>(a,t.h);
    if constexpr(!Full){
        payload<Strategy>(a.sf+slot*88+24+2*lane,t.lo,t.hi);
    }
    uint2 z[4];
    #pragma unroll
    for(U j=0;j<4;j++)z[j]=pdl17::input(src+j*4);
    U lo[4]={t.lo.x,t.lo.y,t.lo.z,t.lo.w};
    U hi[4]={t.hi.x,t.hi.y,t.hi.z,t.hi.w};
    #pragma unroll
    for(U j=0;j<4;j++){
        auto l=k20::combine_exponent(lo[j],e.e[j]);
        auto r=k20::combine_exponent(hi[j],e.e[j+4]);
        tensor(acc[Tile==128?j/2:0],l,r,z[j]);
    }
}
template<int M,int N,int Tile,bool Gate,int Depth,bool Full,int Strategy,int Bound>
__global__ void __launch_bounds__(Tile/2,Bound)
stream(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y,U count){
    constexpr U groups=Tile/64,steps=N/Tile;
    constexpr U per=4/groups,parts=4;
    static_assert(N%Tile==0 && (steps%Depth)==0 && steps>=Depth);
    U group=threadIdx.x>>5,row=blockIdx.x,lane=threadIdx.x&31;
    U first=row*(N/64)+group;
    Item ring[Depth];
    #pragma unroll
    for(U s=0;s<Depth;s++)ring[s]=start<Strategy,Full>(a,first+s*groups,lane,count);
    // Keep the activation load behind the producer dependency.
    x=pdl17::ordered(x);
    const uint2 *input=x+(lane>>2)*(N/4)+(lane&3)+16*group;
    float4 sum[per]={};
    #pragma unroll 1
    for(U i=0;i<steps-Depth;i+=Depth){
        #pragma unroll
        for(U s=0;s<Depth;s++){
            U k=(i+s)*groups;
            auto prev=ring[s];
            ring[s]=start<Strategy,Full>(a,first+k+Depth*groups,lane,count);
            finish<Strategy,Tile,Full>(a,first+k,lane,input+16*k,prev,sum);
        }
    }
    #pragma unroll
    for(U s=0;s<Depth;s++){
        U k=(steps-Depth+s)*groups;
        finish<Strategy,Tile,Full>(a,first+k,lane,input+16*k,ring[s],sum);
    }

    if constexpr(parts==1)store(sum[0],y,M,row,lane);
    else if constexpr(Tile==256){
        if constexpr(Gate) gate22::finish<4,1>(y,lut,row,lane,group,sum[0]);
        else k20::finish<M,4,128,false>(y,row,lane,group,sum[0]);
    } else {
        __shared__ float4 mailbox[32*parts];
        #pragma unroll
        for(U p=0;p<per;p++)mailbox[32*(per*group+p)+lane]=sum[p];
        __syncthreads();
        if(!group){
            float4 v={0,0,0,0};
            #pragma unroll
            for(U p=0;p<parts;p++){
                auto u=mailbox[32*p+lane];
                v.x=__fadd_rn(v.x,u.x); v.y=__fadd_rn(v.y,u.y);
                v.z=__fadd_rn(v.z,u.z); v.w=__fadd_rn(v.w,u.w);
            }
            if constexpr(Gate){
                U loc=(lane&3)*2*15360+row*8+(lane>>2);
                y[loc]=gate22::activate(lut,v.x,v.z);
                y[loc+15360]=gate22::activate(lut,v.y,v.w);
            } else store(v,y,M,row,lane);
        }
    }
}
}
extern "C" int k65_order(int mode,unsigned count,int m,int n,int variant,int tile,
    void*d,void*b,void*c,void*h,void*p,void*r,void*x,void*table,void*y,void*stream){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    const auto *src=(const uint2*)x;
    const auto *lut=(const float*)table;
    auto *out=(H*)y;
    auto st=(cudaStream_t)stream;
  if(mode==1 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,1,0,0,6>,a,src,lut,out,count);
  if(mode==2 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,1,0,5,6>,a,src,lut,out,count);
  if(mode==3 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,1,1,0,6>,a,src,lut,out,count);
  if(mode==4 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,1,0,2,6>,a,src,lut,out,count);
  if(mode==5 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,1,0,3,6>,a,src,lut,out,count);
  if(mode==6 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,2,0,0,6>,a,src,lut,out,count);
  if(mode==7 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,2,0,5,6>,a,src,lut,out,count);
  if(mode==8 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,2,1,0,6>,a,src,lut,out,count);
  if(mode==9 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,2,0,2,6>,a,src,lut,out,count);
  if(mode==10 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,2,0,3,6>,a,src,lut,out,count);
  if(mode==11 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,0,0,6>,a,src,lut,out,count);
  if(mode==12 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,0,5,6>,a,src,lut,out,count);
  if(mode==13 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,1,0,6>,a,src,lut,out,count);
  if(mode==14 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,0,2,6>,a,src,lut,out,count);
  if(mode==15 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,0,3,6>,a,src,lut,out,count);
  if(mode==16 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,0,0,7>,a,src,lut,out,count);
  if(mode==17 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,0,0,8>,a,src,lut,out,count);
  if(mode==18 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,3,0,0,5>,a,src,lut,out,count);
  if(mode==19 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,0,0,6>,a,src,lut,out,count);
  if(mode==20 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,0,5,6>,a,src,lut,out,count);
  if(mode==21 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,1,0,6>,a,src,lut,out,count);
  if(mode==22 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,0,2,6>,a,src,lut,out,count);
  if(mode==23 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,0,3,6>,a,src,lut,out,count);
  if(mode==24 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,0,0,7>,a,src,lut,out,count);
  if(mode==25 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,0,0,8>,a,src,lut,out,count);
  if(mode==26 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,5,0,0,5>,a,src,lut,out,count);
  if(mode==27 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,6,0,0,6>,a,src,lut,out,count);
  if(mode==28 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,6,0,5,6>,a,src,lut,out,count);
  if(mode==29 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,6,1,0,6>,a,src,lut,out,count);
  if(mode==30 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,6,0,2,6>,a,src,lut,out,count);
  if(mode==31 && m==8192 && n==3840 && variant==268 && tile==128 && bool(lut)==0)
      return pdl17::launch(512,64,st,k65::stream<8192,3840,128,0,6,0,3,6>,a,src,lut,out,count);
  if(mode==1 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,1,0,0,4>,a,src,lut,out,count);
  if(mode==2 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,1,0,5,4>,a,src,lut,out,count);
  if(mode==3 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,1,1,0,4>,a,src,lut,out,count);
  if(mode==4 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,1,0,2,4>,a,src,lut,out,count);
  if(mode==5 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,1,0,3,4>,a,src,lut,out,count);
  if(mode==6 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,2,0,0,4>,a,src,lut,out,count);
  if(mode==7 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,2,0,5,4>,a,src,lut,out,count);
  if(mode==8 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,2,1,0,4>,a,src,lut,out,count);
  if(mode==9 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,2,0,2,4>,a,src,lut,out,count);
  if(mode==10 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,2,0,3,4>,a,src,lut,out,count);
  if(mode==11 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,0,0,4>,a,src,lut,out,count);
  if(mode==12 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,0,5,4>,a,src,lut,out,count);
  if(mode==13 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,1,0,4>,a,src,lut,out,count);
  if(mode==14 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,0,2,4>,a,src,lut,out,count);
  if(mode==15 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,0,3,4>,a,src,lut,out,count);
  if(mode==16 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,0,0,5>,a,src,lut,out,count);
  if(mode==17 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,0,0,6>,a,src,lut,out,count);
  if(mode==18 && m==3840 && n==4096 && variant==268 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,4096,256,0,4,0,0,3>,a,src,lut,out,count);
  if(mode==1 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,1,0,0,6>,a,src,lut,out,count);
  if(mode==2 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,1,0,5,6>,a,src,lut,out,count);
  if(mode==3 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,1,1,0,6>,a,src,lut,out,count);
  if(mode==4 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,1,0,2,6>,a,src,lut,out,count);
  if(mode==5 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,1,0,3,6>,a,src,lut,out,count);
  if(mode==6 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,0,0,6>,a,src,lut,out,count);
  if(mode==7 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,0,5,6>,a,src,lut,out,count);
  if(mode==8 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,1,0,6>,a,src,lut,out,count);
  if(mode==9 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,0,2,6>,a,src,lut,out,count);
  if(mode==10 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,0,3,6>,a,src,lut,out,count);
  if(mode==11 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,0,0,7>,a,src,lut,out,count);
  if(mode==12 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,0,0,8>,a,src,lut,out,count);
  if(mode==13 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,3,0,0,5>,a,src,lut,out,count);
  if(mode==14 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,0,0,6>,a,src,lut,out,count);
  if(mode==15 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,0,5,6>,a,src,lut,out,count);
  if(mode==16 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,1,0,6>,a,src,lut,out,count);
  if(mode==17 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,0,2,6>,a,src,lut,out,count);
  if(mode==18 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,0,3,6>,a,src,lut,out,count);
  if(mode==19 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,0,0,7>,a,src,lut,out,count);
  if(mode==20 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,0,0,8>,a,src,lut,out,count);
  if(mode==21 && m==30720 && n==3840 && variant==268 && tile==256 && bool(lut)==1)
      return pdl17::launch(1920,128,st,k65::stream<30720,3840,256,1,5,0,0,5>,a,src,lut,out,count);
  if(mode==1 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,1,0,0,4>,a,src,lut,out,count);
  if(mode==2 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,1,0,5,4>,a,src,lut,out,count);
  if(mode==3 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,1,1,0,4>,a,src,lut,out,count);
  if(mode==4 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,1,0,2,4>,a,src,lut,out,count);
  if(mode==5 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,1,0,3,4>,a,src,lut,out,count);
  if(mode==6 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,2,0,0,4>,a,src,lut,out,count);
  if(mode==7 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,2,0,5,4>,a,src,lut,out,count);
  if(mode==8 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,2,1,0,4>,a,src,lut,out,count);
  if(mode==9 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,2,0,2,4>,a,src,lut,out,count);
  if(mode==10 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,2,0,3,4>,a,src,lut,out,count);
  if(mode==11 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,0,0,4>,a,src,lut,out,count);
  if(mode==12 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,0,5,4>,a,src,lut,out,count);
  if(mode==13 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,1,0,4>,a,src,lut,out,count);
  if(mode==14 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,0,2,4>,a,src,lut,out,count);
  if(mode==15 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,0,3,4>,a,src,lut,out,count);
  if(mode==16 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,0,0,5>,a,src,lut,out,count);
  if(mode==17 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,0,0,6>,a,src,lut,out,count);
  if(mode==18 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,3,0,0,3>,a,src,lut,out,count);
  if(mode==19 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,0,0,4>,a,src,lut,out,count);
  if(mode==20 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,0,5,4>,a,src,lut,out,count);
  if(mode==21 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,1,0,4>,a,src,lut,out,count);
  if(mode==22 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,0,2,4>,a,src,lut,out,count);
  if(mode==23 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,0,3,4>,a,src,lut,out,count);
  if(mode==24 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,0,0,5>,a,src,lut,out,count);
  if(mode==25 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,0,0,6>,a,src,lut,out,count);
  if(mode==26 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,4,0,0,3>,a,src,lut,out,count);
  if(mode==27 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,0,0,4>,a,src,lut,out,count);
  if(mode==28 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,0,5,4>,a,src,lut,out,count);
  if(mode==29 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,1,0,4>,a,src,lut,out,count);
  if(mode==30 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,0,2,4>,a,src,lut,out,count);
  if(mode==31 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,0,3,4>,a,src,lut,out,count);
  if(mode==32 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,0,0,5>,a,src,lut,out,count);
  if(mode==33 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,0,0,6>,a,src,lut,out,count);
  if(mode==34 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,5,0,0,3>,a,src,lut,out,count);
  if(mode==35 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,6,0,0,4>,a,src,lut,out,count);
  if(mode==36 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,6,0,5,4>,a,src,lut,out,count);
  if(mode==37 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,6,1,0,4>,a,src,lut,out,count);
  if(mode==38 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,6,0,2,4>,a,src,lut,out,count);
  if(mode==39 && m==3840 && n==15360 && variant==269 && tile==256 && bool(lut)==0)
      return pdl17::launch(240,128,st,k65::stream<3840,15360,256,0,6,0,3,4>,a,src,lut,out,count);
  return -1;
}
