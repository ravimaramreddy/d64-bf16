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
}
namespace sg33 {
using namespace tile12;
struct Item { k23::Header h; uint4 lo,hi; };
template<int Tile,bool Full,int Hint> __device__ __forceinline__ void use(
        A a,U slot,U lane,const uint2 *src,Item item,float4 *acc){
    auto e=k20::prepare<false>(a,item.h);
    if constexpr(!Full){
        k65::payload<Hint>(a.sf+slot*88+24+2*lane,item.lo,item.hi);
    }
    uint2 z[4];
    #pragma unroll
    for(U j=0;j<4;j++)z[j]=pdl17::input(src+j*4);
    U lo[4]={item.lo.x,item.lo.y,item.lo.z,item.lo.w};
    U hi[4]={item.hi.x,item.hi.y,item.hi.z,item.hi.w};
    #pragma unroll
    for(U j=0;j<4;j++){
        auto l=k20::combine_exponent(lo[j],e.e[j]);
        auto r=k20::combine_exponent(hi[j],e.e[j+4]);
        tensor(acc[Tile==128?j/2:0],l,r,z[j]);
    }
}
}
// Each warp owns a native FlashInfer K chain (two for the 128-column tile).
// The header and payload rings need not have the same distance. Tail indices
// are compile-time constants, including when the distance exceeds half of K.
namespace k139 {
using namespace tile12;
template<int Hint> __device__ __forceinline__ void fetch(A a,U slot,U lane,uint4 &l,uint4 &r){
    k65::payload<Hint>(a.sf+88*slot+24+2*lane,l,r);
}
template<int M,int N,int Tile,int Chunk,int D,int Load,bool Early,int Bound,int Hint,int Pre,int Style,bool Parallel>
__global__ void __launch_bounds__(32*Chunk,Bound)
project(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y,
        float4 *__restrict__ partial){
    constexpr U G=Tile/64,per=4/G,steps=N/Tile-Pre,bulk=(steps/D-1)*D,last=steps-bulk;
    constexpr U B=Load>0?Load:1;
    static_assert((G==2||G==4)&&G%Chunk==0&&N%Tile==0&&steps>=D&&D%B==0);
    static_assert(Chunk<G || G==4);
    U row=blockIdx.x/(G/Chunk),lane=threadIdx.x&31;
    U group=(threadIdx.x>>5)+(blockIdx.x%(G/Chunk))*Chunk;
    U start=row*(N/64)+group,first=start+G*Pre;
    k23::Header h[D];
    uint4 l[B],r[B];
// Only immutable records may be read before the dependent launch wait.
// Each thread accesses its own register or shared slot, so no other lane
// needs to synchronize. All MMA operands follow their original K order.
    static_assert(Chunk==4 && Tile==256 && Early && Hint==0 && Style<=1);
    constexpr U Shared=Style>=2;
    __shared__ uint4 staged[Shared?Pre*4:1][32];
    uint4 joined[Pre?Pre:1][4],left[Pre?Pre:1],right[Pre?Pre:1];
    k23::Header prefix[Pre?Pre:1];
    k20::Exponents exp[Pre?Pre:1];
    float4 sum[per]={};
    #pragma unroll
    for(U i=0;i<Pre;i++)prefix[i]=k23::head<true>(a,start+i*G,lane);
    #pragma unroll
    for(U i=0;i<Pre;i++)fetch<Hint>(a,start+i*G,lane,left[i],right[i]);
    if constexpr(Style!=3){
        #pragma unroll
        for(U i=0;i<D;i++)h[i]=k23::head<true>(a,first+i*G,lane);
    }
    #pragma unroll
    for(U i=0;i<Pre;i++){
        exp[i]=k20::prepare<false>(a,prefix[i]);
        if constexpr(Style){
            U lo[4]={left[i].x,left[i].y,left[i].z,left[i].w};
            U hi[4]={right[i].x,right[i].y,right[i].z,right[i].w};
            #pragma unroll
            for(U j=0;j<4;j++){
                uint2 v=k20::combine_exponent(lo[j],exp[i].e[j]);
                uint2 w=k20::combine_exponent(hi[j],exp[i].e[j+4]);
                uint4 q=make_uint4(v.x,v.y,w.x,w.y);
                if constexpr(Shared)staged[i*4+j][lane]=q;
                else joined[i][j]=q;
            }
        }
    }
    if constexpr(Style==3){
        #pragma unroll
        for(U i=0;i<D;i++)h[i]=k23::head<true>(a,first+i*G,lane);
    }
    if constexpr(Load){
        #pragma unroll
        for(U i=0;i<B;i++)fetch<Hint>(a,first+i*G,lane,l[i],r[i]);
    }
    x=pdl17::ordered(x);
    const auto *src=x+(lane>>2)*(N/4)+(lane&3)+16*group;
    #pragma unroll
    for(U i=0;i<Pre;i++){
        uint2 z[4];
        #pragma unroll
        for(U j=0;j<4;j++)z[j]=pdl17::input(src+16*i*G+j*4);
        if constexpr(!Style){
            U lo[4]={left[i].x,left[i].y,left[i].z,left[i].w};
            U hi[4]={right[i].x,right[i].y,right[i].z,right[i].w};
            #pragma unroll
            for(U j=0;j<4;j++){
                auto v=k20::combine_exponent(lo[j],exp[i].e[j]);
                auto w=k20::combine_exponent(hi[j],exp[i].e[j+4]);
                tensor(sum[0],v,w,z[j]);
            }
        }else{
            #pragma unroll
            for(U j=0;j<4;j++){
                auto q=Shared?staged[i*4+j][lane]:joined[i][j];
                tensor(sum[0],make_uint2(q.x,q.y),make_uint2(q.z,q.w),z[j]);
            }
        }
    }
    const auto *input=src+16*G*Pre;
    #pragma unroll 1
    for(U base=0;base<bulk;base+=D){
        #pragma unroll
        for(U i=0;i<D;i++){
            U k=base+i,slot=first+k*G;
            sg33::Item v;
            v.h=h[i];
            h[i]=k23::head<true>(a,slot+D*G,lane);
            if constexpr(Load){
                v.lo=l[i%B];v.hi=r[i%B];
                fetch<Hint>(a,slot+B*G,lane,l[i%B],r[i%B]);
            }
            sg33::use<Tile,(Load>0),Hint>(a,slot,lane,input+16*k*G,v,sum);
        }
    }
    #pragma unroll
    for(U i=0;i<last;i++){
        constexpr U start=bulk*G;
        U slot=first+start+i*G;
        sg33::Item v;
        v.h=h[i%D];
        if(i+D<last)h[i%D]=k23::head<true>(a,slot+D*G,lane);
        if constexpr(Load){
            v.lo=l[i%B];v.hi=r[i%B];
            if(i+B<last)fetch<Hint>(a,slot+B*G,lane,l[i%B],r[i%B]);
        }
        sg33::use<Tile,(Load>0),Hint>(a,slot,lane,input+16*(start+i*G),v,sum);
    }
    if constexpr(Chunk==G){
        if constexpr(M==30720)gate22::finish<4,1>(y,lut,row,lane,group,sum[0]);
        else k20::finish<M,4,128,Parallel>(y,row,lane,group,sum[0]);
    }else{
        #pragma unroll
        for(U j=0;j<per;j++)partial[(row*4+group*per+j)*32+lane]=sum[j];
    }
}
template<int M>
__global__ void reduce(const float4 *__restrict__ partial,const float *__restrict__ lut,H *__restrict__ y){
    partial=reinterpret_cast<const float4*>(pdl17::ordered(reinterpret_cast<const uint2*>(partial)));
    U row=blockIdx.x,lane=threadIdx.x;
    float4 v={};
    #pragma unroll
    for(U j=0;j<4;j++){
        auto u=partial[(row*4+j)*32+lane];
        v.x=__fadd_rn(v.x,u.x);v.y=__fadd_rn(v.y,u.y);
        v.z=__fadd_rn(v.z,u.z);v.w=__fadd_rn(v.w,u.w);
    }
    if constexpr(M==30720){
        U loc=(lane&3)*2*15360+row*8+(lane>>2);
        y[loc]=gate22::activate(lut,v.x,v.z);
        y[loc+15360]=gate22::activate(lut,v.y,v.w);
    }else store(v,y,M,row,lane);
}
}

extern "C" int k139_order(int mode,int m,int n,int variant,int tile,
    void*d,void*b,void*c,void*h,void*p,void*r,void*x,void*table,void*y,void*scratch,void*stream){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    const auto *src=(const uint2*)x;
    const auto *lut=(const float*)table;
    auto *out=(H*)y;
    auto st=(cudaStream_t)stream;
    auto *tmp=(float4*)scratch;
    if(m==3840&&n==15360&&variant==269&&tile==256&&bool(lut)==0){
        if(tmp)return -2;
        if(mode==9)return pdl17::launch(240,128,st,k139::project<3840,15360,256,4,8,1,1,2,0,0,0,0>,a,src,lut,out,tmp);
    }
    return -2;
}
