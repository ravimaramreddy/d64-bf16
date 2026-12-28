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
// A warp processes one or two sets of 16 vocabulary rows. Each set has its
// own unsplit 240-MMA chain. Two sets read the same activation four-tuple.
namespace k77 {
using namespace tile12;
constexpr U M=262208,N=3840,Steps=N/64;

__device__ __forceinline__ void fetch(A a,U slot,U lane,uint4 &lo,uint4 &hi){
    auto p=a.sf+88*slot+24+lane;
    lo=__ldcs(p);hi=__ldcs(p+32);
}
template<int Rows,int D,int Load,bool Pair>
struct Window{
    static constexpr U B=Load?Load:1;
    k23::Header h[Rows][D];
    uint4 l[Rows][B],r[Rows][B];
    float4 sum[Rows];

    template<bool Tail,int Count>
    __device__ __forceinline__ void run(A a,U row,U lane,U start,const uint2 *src){
        #pragma unroll
        for(U i=0;i<Count;i++){
            U k=start+i;
            k20::Exponents e[Rows];
            uint4 lo[Rows],hi[Rows];
            #pragma unroll
            for(U g=0;g<Rows;g++){
                U slot=(row+g)*Steps+k;
                auto current=h[g][i%D];
                if(!Tail||i+D<Count)h[g][i%D]=k23::head<true>(a,slot+D,lane);
                if constexpr(Load){
                    lo[g]=l[g][i%B];hi[g]=r[g][i%B];
                    if(!Tail||i+B<Count)fetch(a,slot+B,lane,l[g][i%B],r[g][i%B]);
                }else fetch(a,slot,lane,lo[g],hi[g]);
                e[g]=k20::prepare<Pair>(a,current);
            }
            uint2 z[4];
            #pragma unroll
            for(U j=0;j<4;j++)z[j]=pdl17::input(src+16*k+4*j);
            #pragma unroll
            for(U j=0;j<4;j++){
                #pragma unroll
                for(U g=0;g<Rows;g++){
                    U p[4]={lo[g].x,lo[g].y,lo[g].z,lo[g].w};
                    U q[4]={hi[g].x,hi[g].y,hi[g].z,hi[g].w};
                    uint2 w=k20::combine_exponent(p[j],e[g].e[j]);
                    uint2 v=k20::combine_exponent(q[j],e[g].e[j+4]);
                    tensor(sum[g],w,v,z[j]);
                }
            }
        }
    }
};
template<int Threads,int Rows,int D,int Load,bool Pair,int Bound>
__global__ void __launch_bounds__(Threads,Bound)
project(A a,const uint2 *__restrict__ x,H *__restrict__ y){
    constexpr U bulk=(Steps/D-1)*D,last=Steps-bulk;
    static_assert(D>=1&&D<=Steps&&D%(Load?Load:1)==0&&Load<=D);
    static_assert(Threads%32==0&&M%(16*Rows*(Threads/32))==0);
    U row=(blockIdx.x*(Threads/32)+(threadIdx.x>>5))*Rows,lane=threadIdx.x&31;
    Window<Rows,D,Load,Pair> w;
    #pragma unroll
    for(U g=0;g<Rows;g++){
        w.sum[g]={};
        U first=(row+g)*Steps;
        #pragma unroll
        for(U i=0;i<D;i++)w.h[g][i]=k23::head<true>(a,first+i,lane);
        #pragma unroll
        for(U i=0;i<Load;i++)fetch(a,first+i,lane,w.l[g][i],w.r[g][i]);
    }
    x=pdl17::ordered(x);
    const auto *src=x+(lane>>2)*(N/4)+(lane&3);
    #pragma unroll 1
    for(U base=0;base<bulk;base+=D)w.template run<false,D>(a,row,lane,base,src);
    w.template run<true,last>(a,row,lane,bulk,src);
    #pragma unroll
    for(U g=0;g<Rows;g++)store(w.sum[g],y,M,row+g,lane);
}
}

extern "C" int k77_order(int mode,int m,int n,int variant,int tile,
    void*d,void*b,void*c,void*h,void*p,void*r,void*x,void*table,void*y,void*stream){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    const auto *src=(const uint2*)x;
    const auto *lut=(const float*)table;
    auto *out=(H*)y;
    auto st=(cudaStream_t)stream;
    if(m!=262208||n!=3840||variant!=268||tile!=64||lut)return -1;
    if(mode==1)return pdl17::launch(16388,32,st,k77::project<32,1,3,0,0,16>,a,src,out);
    if(mode==2)return pdl17::launch(16388,32,st,k77::project<32,1,3,1,0,16>,a,src,out);
    if(mode==3)return pdl17::launch(16388,32,st,k77::project<32,1,4,0,0,16>,a,src,out);
    if(mode==4)return pdl17::launch(16388,32,st,k77::project<32,1,4,2,0,16>,a,src,out);
    if(mode==5)return pdl17::launch(16388,32,st,k77::project<32,1,5,0,0,16>,a,src,out);
    if(mode==6)return pdl17::launch(16388,32,st,k77::project<32,1,5,1,0,16>,a,src,out);
    if(mode==7)return pdl17::launch(16388,32,st,k77::project<32,1,6,0,0,16>,a,src,out);
    if(mode==8)return pdl17::launch(16388,32,st,k77::project<32,1,6,3,0,16>,a,src,out);
    if(mode==9)return pdl17::launch(16388,32,st,k77::project<32,1,8,0,0,16>,a,src,out);
    if(mode==10)return pdl17::launch(16388,32,st,k77::project<32,1,8,4,0,16>,a,src,out);
    if(mode==11)return pdl17::launch(16388,32,st,k77::project<32,1,10,0,0,16>,a,src,out);
    if(mode==12)return pdl17::launch(16388,32,st,k77::project<32,1,10,5,0,16>,a,src,out);
    if(mode==13)return pdl17::launch(8194,64,st,k77::project<64,1,3,0,0,8>,a,src,out);
    if(mode==14)return pdl17::launch(8194,64,st,k77::project<64,1,3,1,0,8>,a,src,out);
    if(mode==15)return pdl17::launch(8194,64,st,k77::project<64,1,4,0,0,8>,a,src,out);
    if(mode==16)return pdl17::launch(8194,64,st,k77::project<64,1,4,2,0,8>,a,src,out);
    if(mode==17)return pdl17::launch(8194,64,st,k77::project<64,1,5,0,0,8>,a,src,out);
    if(mode==18)return pdl17::launch(8194,64,st,k77::project<64,1,5,1,0,8>,a,src,out);
    if(mode==19)return pdl17::launch(8194,64,st,k77::project<64,1,6,0,0,8>,a,src,out);
    if(mode==20)return pdl17::launch(8194,64,st,k77::project<64,1,6,3,0,8>,a,src,out);
    if(mode==21)return pdl17::launch(8194,64,st,k77::project<64,1,8,0,0,8>,a,src,out);
    if(mode==22)return pdl17::launch(8194,64,st,k77::project<64,1,8,4,0,8>,a,src,out);
    if(mode==23)return pdl17::launch(4097,128,st,k77::project<128,1,3,0,0,4>,a,src,out);
    if(mode==24)return pdl17::launch(4097,128,st,k77::project<128,1,5,0,0,4>,a,src,out);
    if(mode==25)return pdl17::launch(4097,128,st,k77::project<128,1,6,0,0,4>,a,src,out);
    if(mode==26)return pdl17::launch(8194,64,st,k77::project<64,1,3,3,0,8>,a,src,out);
    if(mode==27)return pdl17::launch(8194,64,st,k77::project<64,1,4,4,0,8>,a,src,out);
    if(mode==28)return pdl17::launch(8194,64,st,k77::project<64,1,6,6,0,8>,a,src,out);
    if(mode==29)return pdl17::launch(8194,64,st,k77::project<64,1,3,0,1,8>,a,src,out);
    if(mode==30)return pdl17::launch(8194,64,st,k77::project<64,1,5,0,1,8>,a,src,out);
    if(mode==31)return pdl17::launch(8194,64,st,k77::project<64,1,6,0,1,8>,a,src,out);
    if(mode==32)return pdl17::launch(8194,64,st,k77::project<64,1,3,0,0,16>,a,src,out);
    if(mode==33)return pdl17::launch(8194,64,st,k77::project<64,1,4,0,0,16>,a,src,out);
    if(mode==34)return pdl17::launch(8194,64,st,k77::project<64,1,5,0,0,16>,a,src,out);
    if(mode==35)return pdl17::launch(8194,32,st,k77::project<32,2,1,0,0,16>,a,src,out);
    if(mode==36)return pdl17::launch(8194,32,st,k77::project<32,2,1,1,0,16>,a,src,out);
    if(mode==37)return pdl17::launch(8194,32,st,k77::project<32,2,2,0,0,16>,a,src,out);
    if(mode==38)return pdl17::launch(8194,32,st,k77::project<32,2,2,1,0,16>,a,src,out);
    if(mode==39)return pdl17::launch(8194,32,st,k77::project<32,2,3,0,0,16>,a,src,out);
    if(mode==40)return pdl17::launch(8194,32,st,k77::project<32,2,3,1,0,16>,a,src,out);
    if(mode==41)return pdl17::launch(8194,32,st,k77::project<32,2,4,0,0,16>,a,src,out);
    if(mode==42)return pdl17::launch(8194,32,st,k77::project<32,2,4,1,0,16>,a,src,out);
    if(mode==43)return pdl17::launch(4097,64,st,k77::project<64,2,2,0,0,8>,a,src,out);
    if(mode==44)return pdl17::launch(4097,64,st,k77::project<64,2,2,1,0,8>,a,src,out);
    if(mode==45)return pdl17::launch(4097,64,st,k77::project<64,2,3,0,0,8>,a,src,out);
    if(mode==46)return pdl17::launch(4097,64,st,k77::project<64,2,3,1,0,8>,a,src,out);
    return -1;
}
