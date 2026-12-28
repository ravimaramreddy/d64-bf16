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
// Native-order contiguous reductions on K23 records.
// One consumer per native arithmetic segment. Worker warps may reconstruct
// BF16 operands but never alter the ordered chain of MMA instructions.
namespace k32 {
using namespace tile12;
template<int M,bool Gate> __device__ __forceinline__ void put(
    const float* lut,H* y,U row,U lane,float4 a){
    if constexpr(Gate){
        U p=(lane&3)*2*(M/2)+8*row+(lane>>2);
        y[p]=gate22::activate(lut,a.x,a.z);
        y[p+M/2]=gate22::activate(lut,a.y,a.w);
    }else store(a,y,M,row,lane);
}
template<int M,int G,bool Gate>
__device__ __forceinline__ void reduce(const float *lut,H* y,U row,U lane,U group,
                                       float4 a,float4 *mail){
    if constexpr(G==1)put<M,Gate>(lut,y,row,lane,a);
    else{
        mail[32*group+lane]=a;
        __syncthreads();
        if(!group){
            float4 v={0.f,0.f,0.f,0.f};
            #pragma unroll
            for(int g=0;g<G;++g){
                auto b=mail[g*32+lane];
                v.x=__fadd_rn(v.x,b.x);v.y=__fadd_rn(v.y,b.y);
                v.z=__fadd_rn(v.z,b.z);v.w=__fadd_rn(v.w,b.w);
            }
            put<M,Gate>(lut,y,row,lane,v);
        }
    }
}
template<int N,int Split,bool Major>
__device__ __forceinline__ U physical(U row,U col){
    return row*(N/64)+(Major?(col%Split)*(N/(64*Split))+col/Split:col);
}
template<int M,int N,int Split,bool Major,int G,bool Gate,int Panel,bool Advance>
__global__ void __launch_bounds__((G==1?64:G*32))
direct(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y){
    constexpr U width=N/64/G;
    static_assert(N%(64*G)==0 && width%Panel==0);
    U lane=threadIdx.x&31,group=G==1?0:threadIdx.x>>5;
    U row=G==1?2*blockIdx.x+(threadIdx.x>>5):blockIdx.x;
    x=pdl17::ordered(x);
    const uint2 *src=x+(lane>>2)*(N/4)+(lane&3);
    float4 acc={};
    #pragma unroll 1
    for(U base=0;base<width;base+=Panel){
        k23::Header heads[Panel];
        k23::Operands data[Panel];
        k20::Exponents exps[Panel];
        #pragma unroll
        for(int i=0;i<Panel;++i){
            U col=group*width+base+i;
            heads[i]=k23::head<true>(a,physical<N,Split,Major>(row,col),lane);
        }
        if constexpr(Advance){
            #pragma unroll
            for(int i=0;i<Panel;++i)exps[i]=k20::prepare<false>(a,heads[i]);
        }
        #pragma unroll
        for(int i=0;i<Panel;++i){
            U col=group*width+base+i;
            data[i]=k23::inputs<true>(a,physical<N,Split,Major>(row,col),lane,src+16*col);
        }
        #pragma unroll
        for(int i=0;i<Panel;++i){
            if constexpr(!Advance)exps[i]=k20::prepare<false>(a,heads[i]);
            k20::compute(exps[i],data[i],acc);
        }
    }
    __shared__ float4 mailbox[32*G];
    reduce<M,G,Gate>(lut,y,row,lane,group,acc,mailbox);
}
template<int M,int N,int Split,bool Major,int G,bool Gate,int Workers,bool Prefetch>
__global__ void __launch_bounds__(32*G*Workers)
cooperate(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y){
    constexpr U width=N/(64*G);
    static_assert(N%(64*G)==0 && width%Workers==0);
    static_assert((Workers-1)*G*3072+512*G<=48*1024 && G*Workers<=32);
    __shared__ uint4 exchange[(Workers-1)*G][6][32];
    __shared__ float4 mailbox[32*G];
    U warp=threadIdx.x>>5,lane=threadIdx.x&31,row=blockIdx.x;
    U rank=warp/G,group=warp%G;
    x=pdl17::ordered(x);
    const uint2 *src=x+(lane>>2)*(N/4)+(lane&3);
    float4 acc={};
    U first=group*width+rank;
    auto future=k23::head<true>(a,physical<N,Split,Major>(row,first),lane);
    #pragma unroll 1
    for(U base=0;base<width;base+=Workers){
        U col=first+base;
        U slot=physical<N,Split,Major>(row,col);
        auto header=Prefetch?future:k23::head<true>(a,slot,lane);
        if constexpr(Prefetch){
            U next=base+Workers<width?col+Workers:col;
            future=k23::head<true>(a,physical<N,Split,Major>(row,next),lane);
        }
        auto input=k23::inputs<true>(a,slot,lane,src+16*col);
        auto hi=k20::prepare<false>(a,header);
        U lo[8]={input.l.x,input.l.y,input.l.z,input.l.w,input.r.x,input.r.y,input.r.z,input.r.w};
        uint4 values[6];
        #pragma unroll
        for(U j=0;j<4;++j){
            uint2 l=k20::combine_exponent(lo[j],hi.e[j]);
            uint2 r=k20::combine_exponent(lo[j+4],hi.e[j+4]);
            values[j]=make_uint4(l.x,l.y,r.x,r.y);
        }
        #pragma unroll
        for(U j=0;j<2;j++){
            auto u=input.z[2*j],v=input.z[2*j+1];
            values[j+4]=make_uint4(u.x,u.y,v.x,v.y);
        }
        __syncthreads();
        if(rank){
            #pragma unroll
            for(int j=0;j<6;j++)exchange[warp-G][j][lane]=values[j];
        }
        __syncthreads();
        if(!rank){
            #pragma unroll
            for(int i=0;i<Workers;i++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    auto u=i==0?values[j]:exchange[(i-1)*G+group][j][lane];
                    auto v=i==0?values[4+j/2]:exchange[(i-1)*G+group][4+j/2][lane];
                    auto z=j&1?make_uint2(v.z,v.w):make_uint2(v.x,v.y);
                    tensor(acc,make_uint2(u.x,u.y),make_uint2(u.z,u.w),z);
                }
            }
        }
    }
    if(!rank)mailbox[32*group+lane]=acc;
    __syncthreads();
    if(!warp){
        float4 sum={};
        #pragma unroll
        for(int i=0;i<G;++i){
            auto u=mailbox[32*i+lane];
            sum.x=__fadd_rn(sum.x,u.x);sum.y=__fadd_rn(sum.y,u.y);
            sum.z=__fadd_rn(sum.z,u.z);sum.w=__fadd_rn(sum.w,u.w);
        }
        put<M,Gate>(lut,y,row,lane,sum);
    }
}
}
// Native contiguous GEMM order. A consumer warp per native segment handles
// every MMA instruction in that segment. Producer warps prepare BF16 records
// ahead of it. Named barriers prevent reuse until every consumer has retired.
namespace k35 {
using namespace tile12;

template<int Threads>
__device__ __forceinline__ void wait(U id){
    asm volatile("barrier.sync %0,%1;"::"r"(id),"n"(Threads):"memory");
}
template<int Threads>
__device__ __forceinline__ void notify(U id){
    asm volatile("barrier.arrive %0,%1;"::"r"(id),"n"(Threads):"memory");
}

template<int M,int N,int Split,bool Major,int G,bool Gate,int P,int Depth,bool X,bool Ahead>
__global__ void __launch_bounds__(32*G*(P+1))
ring(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y){
    constexpr U width=N/(64*G),phases=width/P,planes=X?6:4,threads=32*G*(P+1);
    static_assert(N%(64*G*P)==0&&threads<=1024&&Depth<=2);
    static_assert(Depth*G*P*planes*512<=48*1024);
    __shared__ uint4 exchange[Depth][P][G][planes][32];
    U warp=threadIdx.x>>5,lane=threadIdx.x&31,rank=warp/G,group=warp%G,row=blockIdx.x;
    x=pdl17::ordered(x);
    const uint2 *src=x+(lane>>2)*(N/4)+(lane&3)+16*(group*width);
    float4 sum={};
    if(rank==P){
        #pragma unroll 1
        for(U phase=0;phase<phases;phase++){
            U index=phase%Depth;
            uint2 xs[4*P];
            if constexpr(!X){
                #pragma unroll
                for(U v=0;v<P*4;v++)xs[v]=pdl17::input(src+16*phase*P+4*v);
            }
            wait<threads>(1+index);
            #pragma unroll
            for(U k=0;k<P;k++){
                #pragma unroll
                for(U j=0;j<4;j++){
                    auto w=exchange[index][k][group][j][lane];
                    uint2 z;
                    if constexpr(X){
                        auto v=exchange[index][k][group][4+j/2][lane];
                        z=j&1?make_uint2(v.z,v.w):make_uint2(v.x,v.y);
                    }else z=xs[4*k+j];
                    tensor(sum,make_uint2(w.x,w.y),make_uint2(w.z,w.w),z);
                }
            }
            if(phase+Depth<phases)notify<threads>(3+index);
        }
    }else{
        U first=group*width+rank;
        k23::Header future;
        if constexpr(Ahead)future=k23::head<true>(a,k32::physical<N,Split,Major>(row,first),lane);
        #pragma unroll 1
        for(U phase=0;phase<phases;phase++){
            U index=phase%Depth,col=first+phase*P;
            U slot=k32::physical<N,Split,Major>(row,col);
            auto g=Ahead?future:k23::head<true>(a,slot,lane);
            if constexpr(Ahead)if(phase+1<phases)
                future=k23::head<true>(a,k32::physical<N,Split,Major>(row,col+P),lane);
            const uint4 *z=a.sf+slot*88+24+lane;
            auto l=__ldcs(z),r=__ldcs(z+32);
            U lo[4]={l.x,l.y,l.z,l.w},hi[4]={r.x,r.y,r.z,r.w};
            uint4 parts[planes];
            if constexpr(X){
                #pragma unroll
                for(U j=0;j<2;j++){
                    auto u=pdl17::input(src+16*(rank+phase*P)+8*j);
                    auto v=pdl17::input(src+16*(rank+phase*P)+8*j+4);
                    parts[4+j]=make_uint4(u.x,u.y,v.x,v.y);
                }
            }
            auto ex=k20::prepare<false>(a,g);
            #pragma unroll
            for(U j=0;j<4;j++){
                auto u=k20::combine_exponent(lo[j],ex.e[j]);
                auto v=k20::combine_exponent(hi[j],ex.e[j+4]);
                parts[j]=make_uint4(u.x,u.y,v.x,v.y);
            }
            if(phase>=Depth)wait<threads>(3+index);
            #pragma unroll
            for(U j=0;j<planes;j++)exchange[index][rank][group][j][lane]=parts[j];
            notify<threads>(1+index);
        }
    }
    // All producers stay live until the consumers finish the last stage.
    __syncthreads();
    if constexpr(G==1){
        if(rank==P)k32::put<M,Gate>(lut,y,row,lane,sum);
    }else{
        // Recycle the first vectors as the final reduction mailbox.
        auto *mail=(float4*)exchange;
        if(rank==P)mail[group*32+lane]=sum;
        __syncthreads();
        if(!warp){
            float4 acc={};
            #pragma unroll
            for(U j=0;j<G;j++){
                auto b=mail[32*j+lane];
                acc.x=__fadd_rn(acc.x,b.x);acc.y=__fadd_rn(acc.y,b.y);
                acc.z=__fadd_rn(acc.z,b.z);acc.w=__fadd_rn(acc.w,b.w);
            }
            k32::put<M,Gate>(lut,y,row,lane,acc);
        }
    }
}
}

// Independent one-warp control for the long, single-segment projections.
namespace k35 {
using namespace tile12;
template<int M,int N,int Split,bool Major,bool Gate,int Depth,bool Early>
__global__ void __launch_bounds__(64,16)
pipeline(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y){
    constexpr U width=N/64;
    static_assert(width%Depth==0);
    U lane=threadIdx.x&31,row=2*blockIdx.x+(threadIdx.x>>5);
    x=pdl17::ordered(x);
    auto src=x+(lane>>2)*(N/4)+(lane&3);
    k23::Header ready[Depth];
    float4 sum={};
    #pragma unroll
    for(U j=0;j<Depth;j++)ready[j]=k23::head<true>(a,k32::physical<N,Split,Major>(row,j),lane);
    #pragma unroll 1
    for(U base=0;base<width;base+=Depth){
        #pragma unroll
        for(U j=0;j<Depth;j++){
            auto g=ready[j];
            U k=base+j;
            U slot=k32::physical<N,Split,Major>(row,k);
            if(k+Depth<width)
                ready[j]=k23::head<true>(a,k32::physical<N,Split,Major>(row,k+Depth),lane);
            k20::Exponents e;
            if constexpr(Early)e=k20::prepare<false>(a,g);
            auto v=k23::inputs<true>(a,slot,lane,src+16*k);
            if constexpr(!Early)e=k20::prepare<false>(a,g);
            k20::compute(e,v,sum);
        }
    }
    k32::put<M,Gate>(lut,y,row,lane,sum);
}
}
// Divide a 16x64 D64 tile across two independent producer warps. Restore
// only four quadruples per thread, then consume all K16 terms in stock order.
namespace k39 {
using namespace tile12;
struct Piece { uint4 lo,hi,x; };

template<bool IncludeX> __device__ __forceinline__ Piece prepare(A a,k23::Header h,U slot,U q,U high,const uint2 *x){
    auto low=__ldcs(a.sf+88*slot+24+q+32*high);
    uint4 activation={};
    if constexpr(IncludeX){
        auto u=pdl17::input(x+8*high),v=pdl17::input(x+8*high+4);
        activation=make_uint4(u.x,u.y,v.x,v.y);
    }
    U bits=high?h.h:h.p,bank=high?h.b1:h.b0;
    U d[4]={bits&k20::ALL,(bits>>3)&k20::ALL,
        high?(((h.p>>6)&k20::LOW)|((h.h>>4)&k20::TOP)):h.q&k20::ALL,
        high?(((h.q>>6)&k20::LOW)|((h.h>>5)&k20::TOP)):(h.q>>3)&k20::ALL};
    U z[4]={low.x,low.y,low.z,low.w};
    U exp[4];
    uint2 w[4];
    #pragma unroll
    for(int j=0;j<4;j++)exp[j]=k20::restore(a.rare,h.start,bank,d[j]);
    #pragma unroll
    for(int j=0;j<4;j++)w[j]=k20::combine_exponent(z[j],exp[j]);
    return {make_uint4(w[0].x,w[0].y,w[1].x,w[1].y),
            make_uint4(w[2].x,w[2].y,w[3].x,w[3].y),activation};
}

template<int P,int G>
__device__ __forceinline__ void consume(const uint4 *src,U lane,U group,float4 &sum){
    #pragma unroll
    for(int j=0;j<P;j++){
        auto a=src+(2*j*G+group)*96+lane;
        auto b=a+G*96;
        #pragma unroll
        for(int k=0;k<2;k++){
            auto lo=a[32*k],hi=b[32*k],x=(k?b:a)[64];
            tensor(sum,make_uint2(lo.x,lo.y),make_uint2(hi.x,hi.y),make_uint2(x.x,x.y));
            tensor(sum,make_uint2(lo.z,lo.w),make_uint2(hi.z,hi.w),make_uint2(x.z,x.w));
        }
    }
}

template<int M,int N,int Split,bool Major,int G,bool Gate,int P,bool Fold,bool Ahead,bool Double>
__global__ void __launch_bounds__(32*G*(2*P+int(Double)))
paired(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y){
    constexpr U width=N/(64*G),phases=width/P,slots=Double?2:1;
    constexpr U stride=2*P*G*96,threads=32*G*(2*P+int(Double));
    static_assert(N%(64*G*P)==0&&threads<=1024&&slots*stride*16<=49152);
    __shared__ uint4 pool[slots*stride];
    U warp=threadIdx.x>>5,lane=threadIdx.x&31,rank=warp/G,group=warp%G,row=blockIdx.x;
    bool producer=!Double||rank<2*P;
    bool consumer=rank==(Double?2*P:0);
    // In the folded layout, two lanes request each header. Warp halves read
    // the matching payload halves. This avoids calling for a header twice.
    U q=Fold?16*(rank&1)+(lane&15):lane,high=Fold?lane>>4:rank&1;
    U first=group*width+(rank>>1);
    U offset=(((rank&~1u)+high)*G+group)*96+q;
    auto src=pdl17::ordered(x)+(q>>2)*(N/4)+(q&3);
    float4 sum={};
    k23::Header future;
    if constexpr(Ahead)if(producer)future=k23::head<true>(a,k32::physical<N,Split,Major>(row,first),q);
    #pragma unroll 1
    for(U phase=0;phase<phases;phase++){
        Piece z;
        if(producer){
            U col=first+phase*P;
            U slot=k32::physical<N,Split,Major>(row,col);
            auto h=Ahead?future:k23::head<true>(a,slot,q);
            if constexpr(Ahead)if(phase+1<phases)
                future=k23::head<true>(a,k32::physical<N,Split,Major>(row,col+P),q);
            z=prepare<true>(a,h,slot,q,high,src+16*col);
        }
        if constexpr(!Double)__syncthreads();
        if(producer){
            auto ptr=pool+(phase%slots)*stride+offset;
            ptr[0]=z.lo;ptr[32]=z.hi;ptr[64]=z.x;
        }
        if constexpr(Double)if(consumer&&phase)
            consume<P,G>(pool+((phase-1)%slots)*stride,lane,group,sum);
        __syncthreads();
        if constexpr(!Double)if(consumer)consume<P,G>(pool,lane,group,sum);
    }
    if constexpr(Double)if(consumer)
        consume<P,G>(pool+((phases-1)%slots)*stride,lane,group,sum);
    if constexpr(G==1){
        if(consumer)k32::put<M,Gate>(lut,y,row,lane,sum);
    }else{
        __syncthreads();
        auto *mail=(float4*)pool;
        if(consumer)mail[group*32+lane]=sum;
        __syncthreads();
        if(!warp){
            float4 acc={};
            #pragma unroll
            for(U j=0;j<G;j++){
                auto b=mail[32*j+lane];
                acc.x=__fadd_rn(acc.x,b.x);acc.y=__fadd_rn(acc.y,b.y);
                acc.z=__fadd_rn(acc.z,b.z);acc.w=__fadd_rn(acc.w,b.w);
            }
            k32::put<M,Gate>(lut,y,row,lane,acc);
        }
    }
}
}

// Separate producer and consumer warps. Each segment can operate its own
// ring without waiting for the other native segment until the final sum.
namespace k39 {
using namespace tile12;
template<int M,int N,int Split,bool Major,int G,bool Gate,int P,int Depth,int Map,bool Independent,bool Low>
__global__ void __launch_bounds__(32*G*((Map?2:1)*P+1))
rings(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y){
    constexpr U width=N/(64*G),phases=width/P,share=Map?2:1;
    constexpr U workers=share*P+1,threads=32*workers*(Independent?1:G);
    static_assert(N%(64*G*P)==0&&32*workers*G<=1024&&Depth*2048*G*P<=49152);
    static_assert(2*Depth*(Independent?G:1)<16);
    __shared__ uint4 buf[Depth][P][G][4][32];
    U warp=threadIdx.x>>5,lane=threadIdx.x&31,rank=warp/G,group=warp%G,row=blockIdx.x;
    U barrier=1+(Independent?group*2*Depth:0);
    x=pdl17::ordered(x);
    const uint2 *src=x+(lane>>2)*(N/4)+(lane&3)+16*(group*width);
    float4 sum={};
    if(rank==share*P){
        #pragma unroll 1
        for(U phase=0;phase<phases;phase++){
            U index=phase%Depth;
            uint2 xs[P*4];
            #pragma unroll
            for(U j=0;j<4*P;j++)xs[j]=pdl17::input(src+16*phase*P+4*j);
            k35::wait<threads>(barrier+index);
            #pragma unroll
            for(U k=0;k<P;k++){
                if constexpr(Map==0){
                    #pragma unroll
                    for(U j=0;j<4;j++){
                        auto w=buf[index][k][group][j][lane];
                        tensor(sum,make_uint2(w.x,w.y),make_uint2(w.z,w.w),xs[4*k+j]);
                    }
                }else{
                    #pragma unroll
                    for(U j=0;j<2;j++){
                        auto a0=buf[index][k][group][j][lane],a1=buf[index][k][group][j+2][lane];
                        tensor(sum,make_uint2(a0.x,a0.y),make_uint2(a1.x,a1.y),xs[4*k+2*j]);
                        tensor(sum,make_uint2(a0.z,a0.w),make_uint2(a1.z,a1.w),xs[4*k+2*j+1]);
                    }
                }
            }
            if(phase+Depth<phases)k35::notify<threads>(barrier+Depth+index);
        }
    }else{
        U first=group*width+rank/share;
        U q=Map==2?16*(rank&1)+(lane&15):lane,high=Map==2?lane>>4:rank&1;
        U start=k32::physical<N,Split,Major>(row,first);
        auto future=k23::head<true>(a,start,q);
        uint4 left,right;
        if constexpr(Low){
            auto zp=a.sf+88*start+24+lane;
            left=__ldcs(zp);right=__ldcs(zp+32);
        }
        #pragma unroll 1
        for(U phase=0;phase<phases;phase++){
            U index=phase%Depth,col=first+phase*P;
            U slot=k32::physical<N,Split,Major>(row,col);
            auto g=future;
            U next=k32::physical<N,Split,Major>(row,col+P);
            if(phase+1<phases)future=k23::head<true>(a,next,q);
            if constexpr(Map==0){
                uint4 l,r;
                if constexpr(Low){
                    l=left;r=right;
                    if(phase+1<phases){
                        auto zp=a.sf+88*next+24+lane;
                        left=__ldcs(zp);right=__ldcs(zp+32);
                    }
                }else{
                    auto zp=a.sf+88*slot+24+lane;
                    l=__ldcs(zp);r=__ldcs(zp+32);
                }
                U lo[4]={l.x,l.y,l.z,l.w},hi[4]={r.x,r.y,r.z,r.w};
                auto ex=k20::prepare<false>(a,g);
                uint4 data[4];
                #pragma unroll
                for(U j=0;j<4;j++){
                    auto u=k20::combine_exponent(lo[j],ex.e[j]);
                    auto v=k20::combine_exponent(hi[j],ex.e[j+4]);
                    data[j]=make_uint4(u.x,u.y,v.x,v.y);
                }
                if(phase>=Depth)k35::wait<threads>(barrier+Depth+index);
                #pragma unroll
                for(U j=0;j<4;j++)buf[index][rank][group][j][lane]=data[j];
            }else{
                auto z=prepare<false>(a,g,slot,q,high,nullptr);
                if(phase>=Depth)k35::wait<threads>(barrier+Depth+index);
                buf[index][rank>>1][group][2*high][q]=z.lo;
                buf[index][rank>>1][group][2*high+1][q]=z.hi;
            }
            k35::notify<threads>(barrier+index);
        }
    }
    __syncthreads();
    if constexpr(G==1){
        if(rank==share*P)k32::put<M,Gate>(lut,y,row,lane,sum);
    }else{
        auto *mail=(float4*)buf;
        if(rank==share*P)mail[group*32+lane]=sum;
        __syncthreads();
        if(!warp){
            float4 acc={};
            #pragma unroll
            for(U j=0;j<G;j++){
                auto b=mail[32*j+lane];
                acc.x=__fadd_rn(acc.x,b.x);acc.y=__fadd_rn(acc.y,b.y);
                acc.z=__fadd_rn(acc.z,b.z);acc.w=__fadd_rn(acc.w,b.w);
            }
            k32::put<M,Gate>(lut,y,row,lane,acc);
        }
    }
}
}

namespace k43 {
using namespace tile12;

template<int Threads>
__device__ __forceinline__ void wait(U id){
    asm volatile("barrier.sync %0,%1;"::"r"(id),"n"(Threads):"memory");
}
template<int Threads>
__device__ __forceinline__ void notify(U id){
    asm volatile("barrier.arrive %0,%1;"::"r"(id),"n"(Threads):"memory");
}

template<int M,int N,int Split,bool Major,int G,bool Gate,int P,int Depth,int Window,bool Ahead,int Min,bool Independent>
__global__ void __launch_bounds__(32*G*(P+1),Min)
ring(A a,const uint2 *__restrict__ x,const float *__restrict__ lut,H *__restrict__ y){
    constexpr bool X=Window==0;
    constexpr U width=N/(64*G),phases=width/P,planes=X?6:4,threads=32*G*(P+1);
    static_assert(N%(64*G*P)==0&&threads<=1024&&Depth<=3&&Window<=P);
    static_assert(Depth*G*P*planes*512<=104*1024);
    extern __shared__ uint4 storage[];
    auto exchange=(uint4 (*)[P][G][planes][32])storage;
    U warp=threadIdx.x>>5,lane=threadIdx.x&31,rank=warp/G,group=warp%G,row=blockIdx.x;
    constexpr int participants=Independent?threads/G:threads;
    U barrier=1+(Independent?group*2*Depth:0);
    x=pdl17::ordered(x);
    const uint2 *src=x+(lane>>2)*(N/4)+(lane&3)+16*(group*width);
    float4 sum={};
    if(rank==P){
        #pragma unroll 1
        for(U phase=0;phase<phases;phase++){
            U index=phase%Depth;
            uint2 xs[4*(X?1:Window)];
            if constexpr(!X){
                #pragma unroll
                for(U v=0;v<Window*4;v++)xs[v]=pdl17::input(src+16*phase*P+4*v);
            }
            wait<participants>(barrier+index);
            #pragma unroll
            for(U k=0;k<P;k++){
                #pragma unroll
                for(U j=0;j<4;j++){
                    auto w=exchange[index][k][group][j][lane];
                    uint2 z;
                    if constexpr(X){
                        auto v=exchange[index][k][group][4+j/2][lane];
                        z=j&1?make_uint2(v.z,v.w):make_uint2(v.x,v.y);
                    }else{
                        U pos=4*(k%Window)+j;
                        z=xs[pos];
                        if(k+Window<P)xs[pos]=pdl17::input(src+16*(phase*P+k+Window)+4*j);
                    }
                    tensor(sum,make_uint2(w.x,w.y),make_uint2(w.z,w.w),z);
                }
            }
            if(phase+Depth<phases)notify<participants>(barrier+Depth+index);
        }
    }else{
        U first=group*width+rank;
        k23::Header future;
        if constexpr(Ahead)future=k23::head<true>(a,k32::physical<N,Split,Major>(row,first),lane);
        #pragma unroll 1
        for(U phase=0;phase<phases;phase++){
            U index=phase%Depth,col=first+phase*P;
            U slot=k32::physical<N,Split,Major>(row,col);
            auto g=Ahead?future:k23::head<true>(a,slot,lane);
            if constexpr(Ahead)if(phase+1<phases)
                future=k23::head<true>(a,k32::physical<N,Split,Major>(row,col+P),lane);
            const uint4 *z=a.sf+slot*88+24+lane;
            auto l=__ldcs(z),r=__ldcs(z+32);
            U lo[4]={l.x,l.y,l.z,l.w},hi[4]={r.x,r.y,r.z,r.w};
            uint4 parts[planes];
            if constexpr(X){
                #pragma unroll
                for(U j=0;j<2;j++){
                    auto u=pdl17::input(src+16*(rank+phase*P)+8*j);
                    auto v=pdl17::input(src+16*(rank+phase*P)+8*j+4);
                    parts[4+j]=make_uint4(u.x,u.y,v.x,v.y);
                }
            }
            auto ex=k20::prepare<false>(a,g);
            #pragma unroll
            for(U j=0;j<4;j++){
                auto u=k20::combine_exponent(lo[j],ex.e[j]);
                auto v=k20::combine_exponent(hi[j],ex.e[j+4]);
                parts[j]=make_uint4(u.x,u.y,v.x,v.y);
            }
            if(phase>=Depth)wait<participants>(barrier+Depth+index);
            #pragma unroll
            for(U j=0;j<planes;j++)exchange[index][rank][group][j][lane]=parts[j];
            notify<participants>(barrier+index);
        }
    }
    // All producers stay live until the consumers finish the last stage.
    __syncthreads();
    if constexpr(G==1){
        if(rank==P)k32::put<M,Gate>(lut,y,row,lane,sum);
    }else{
        // Recycle the first vectors as the final reduction mailbox.
        auto *mail=(float4*)exchange;
        if(rank==P)mail[group*32+lane]=sum;
        __syncthreads();
        if(!warp){
            float4 acc={};
            #pragma unroll
            for(U j=0;j<G;j++){
                auto b=mail[32*j+lane];
                acc.x=__fadd_rn(acc.x,b.x);acc.y=__fadd_rn(acc.y,b.y);
                acc.z=__fadd_rn(acc.z,b.z);acc.w=__fadd_rn(acc.w,b.w);
            }
            k32::put<M,Gate>(lut,y,row,lane,acc);
        }
    }
}
}

// Configure opt-in shared memory once per process before captures start.
// Report the actual compiled registers and CUDA occupancy for each mode.
namespace k43 {
using namespace tile12;
template<class F>
int capacity(F kernel,int threads,int bytes,int *out){
    auto err=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(err)return int(err);
    cudaFuncAttributes info{};
    err=cudaFuncGetAttributes(&info,kernel);
    if(err)return int(err);
    int active=0;
    err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,threads,bytes);
    out[0]=active;out[1]=info.numRegs;out[2]=int(info.localSizeBytes);
    out[3]=int(info.sharedSizeBytes);out[4]=bytes;out[5]=threads;
    return int(err);
}
template<class F,class... Args>
int launch(U blocks,U threads,U bytes,S stream,F kernel,Args... args){
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim=dim3(blocks);cfg.blockDim=dim3(threads);cfg.stream=stream;
    cfg.dynamicSmemBytes=bytes;cfg.attrs=&attr;cfg.numAttrs=1;
    return int(cudaLaunchKernelEx(&cfg,kernel,args...));
}
}

extern "C" int project43(int m,int n,int variant,int mode,void*d,void*b,void*c,void*h,void*p,void*r,
           void*x,void*table,void*y,void*stream){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    const auto *src=(const uint2*)x;
    const auto *lut=(const float*)table;
    auto *out=(H*)y;
    auto st=(cudaStream_t)stream;

    if(m==8192&&n==3840&&variant==276&&bool(lut)==0){
        if(mode==0)return pdl17::launch(512,224,st,k35::ring<8192,3840,6,1,1,0,6,2,0,1>,a,src,lut,out);
        if(mode==1)return k43::launch(512,224,55296,st,k43::ring<8192,3840,6,1,1,0,6,3,0,1,2,0>,a,src,lut,out);
        if(mode==2)return k43::launch(512,352,61440,st,k43::ring<8192,3840,6,1,1,0,10,2,0,1,2,0>,a,src,lut,out);
        if(mode==3)return k43::launch(512,352,92160,st,k43::ring<8192,3840,6,1,1,0,10,3,0,1,2,0>,a,src,lut,out);
        if(mode==4)return k43::launch(512,352,61440,st,k43::ring<8192,3840,6,1,1,0,10,3,2,1,2,0>,a,src,lut,out);
        if(mode==5)return k43::launch(512,352,61440,st,k43::ring<8192,3840,6,1,1,0,10,3,4,1,2,0>,a,src,lut,out);
        if(mode==6)return k43::launch(512,416,73728,st,k43::ring<8192,3840,6,1,1,0,12,2,0,1,2,0>,a,src,lut,out);
        if(mode==7)return k43::launch(512,416,49152,st,k43::ring<8192,3840,6,1,1,0,12,2,2,1,2,0>,a,src,lut,out);
        if(mode==8)return k43::launch(512,416,49152,st,k43::ring<8192,3840,6,1,1,0,12,2,4,1,2,0>,a,src,lut,out);
        if(mode==9)return k43::launch(512,416,73728,st,k43::ring<8192,3840,6,1,1,0,12,3,2,1,2,0>,a,src,lut,out);
        if(mode==10)return k43::launch(512,416,73728,st,k43::ring<8192,3840,6,1,1,0,12,3,4,1,2,0>,a,src,lut,out);
    }
    if(m==3840&&n==4096&&variant==268&&bool(lut)==0){
        if(mode==0)return pdl17::launch(240,544,st,k35::ring<3840,4096,16,0,1,0,16,1,1,0>,a,src,lut,out);
        if(mode==1)return k43::launch(240,288,49152,st,k43::ring<3840,4096,16,0,1,0,8,2,0,0,2,0>,a,src,lut,out);
        if(mode==2)return k43::launch(240,288,73728,st,k43::ring<3840,4096,16,0,1,0,8,3,0,0,2,0>,a,src,lut,out);
        if(mode==3)return k43::launch(240,288,49152,st,k43::ring<3840,4096,16,0,1,0,8,3,2,0,2,0>,a,src,lut,out);
        if(mode==4)return k43::launch(240,288,49152,st,k43::ring<3840,4096,16,0,1,0,8,3,4,0,2,0>,a,src,lut,out);
        if(mode==5)return k43::launch(240,544,49152,st,k43::ring<3840,4096,16,0,1,0,16,1,0,0,2,0>,a,src,lut,out);
        if(mode==6)return k43::launch(240,544,98304,st,k43::ring<3840,4096,16,0,1,0,16,2,0,0,2,0>,a,src,lut,out);
        if(mode==7)return k43::launch(240,544,65536,st,k43::ring<3840,4096,16,0,1,0,16,2,2,0,2,0>,a,src,lut,out);
        if(mode==8)return k43::launch(240,544,65536,st,k43::ring<3840,4096,16,0,1,0,16,2,4,0,2,0>,a,src,lut,out);
        if(mode==9)return k43::launch(240,544,98304,st,k43::ring<3840,4096,16,0,1,0,16,3,2,0,2,0>,a,src,lut,out);
        if(mode==10)return k43::launch(240,544,98304,st,k43::ring<3840,4096,16,0,1,0,16,3,4,0,2,0>,a,src,lut,out);
    }
    if(m==30720&&n==3840&&variant==277&&bool(lut)==0){
        if(mode==0)return pdl17::launch(1920,96,st,k35::ring<30720,3840,2,1,1,0,2,1,0,1>,a,src,lut,out);
        if(mode==1)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,0,2,1,2,1,10,0>,a,src,lut,out);
        if(mode==2)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,0,2,1,2,1,13,0>,a,src,lut,out);
        if(mode==3)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,0,2,1,2,1,16,0>,a,src,lut,out);
        if(mode==4)return k43::launch(1920,96,8192,st,k43::ring<30720,3840,2,1,1,0,2,2,2,1,10,0>,a,src,lut,out);
        if(mode==5)return k43::launch(1920,96,8192,st,k43::ring<30720,3840,2,1,1,0,2,2,2,1,13,0>,a,src,lut,out);
        if(mode==6)return k43::launch(1920,96,8192,st,k43::ring<30720,3840,2,1,1,0,2,2,2,1,16,0>,a,src,lut,out);
        if(mode==7)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,0,2,1,1,1,10,0>,a,src,lut,out);
        if(mode==8)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,0,2,1,1,1,13,0>,a,src,lut,out);
        if(mode==9)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,0,2,1,1,1,16,0>,a,src,lut,out);
    }
    if(m==30720&&n==3840&&variant==277&&bool(lut)==1){
        if(mode==0)return pdl17::launch(1920,96,st,k35::ring<30720,3840,2,1,1,1,2,1,0,1>,a,src,lut,out);
        if(mode==1)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,1,2,1,2,1,10,0>,a,src,lut,out);
        if(mode==2)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,1,2,1,2,1,13,0>,a,src,lut,out);
        if(mode==3)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,1,2,1,2,1,16,0>,a,src,lut,out);
        if(mode==4)return k43::launch(1920,96,8192,st,k43::ring<30720,3840,2,1,1,1,2,2,2,1,10,0>,a,src,lut,out);
        if(mode==5)return k43::launch(1920,96,8192,st,k43::ring<30720,3840,2,1,1,1,2,2,2,1,13,0>,a,src,lut,out);
        if(mode==6)return k43::launch(1920,96,8192,st,k43::ring<30720,3840,2,1,1,1,2,2,2,1,16,0>,a,src,lut,out);
        if(mode==7)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,1,2,1,1,1,10,0>,a,src,lut,out);
        if(mode==8)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,1,2,1,1,1,13,0>,a,src,lut,out);
        if(mode==9)return k43::launch(1920,96,4096,st,k43::ring<30720,3840,2,1,1,1,2,1,1,1,16,0>,a,src,lut,out);
    }
    if(m==3840&&n==15360&&variant==268&&bool(lut)==0){
        if(mode==0)return pdl17::launch(240,448,st,k39::rings<3840,15360,16,0,2,0,6,2,0,1,1>,a,src,lut,out);
        if(mode==1)return k43::launch(240,448,73728,st,k43::ring<3840,15360,16,0,2,0,6,2,0,1,2,1>,a,src,lut,out);
        if(mode==2)return k43::launch(240,448,73728,st,k43::ring<3840,15360,16,0,2,0,6,2,0,1,2,0>,a,src,lut,out);
        if(mode==3)return k43::launch(240,448,49152,st,k43::ring<3840,15360,16,0,2,0,6,2,2,1,2,1>,a,src,lut,out);
        if(mode==4)return k43::launch(240,448,49152,st,k43::ring<3840,15360,16,0,2,0,6,2,2,1,2,0>,a,src,lut,out);
        if(mode==5)return k43::launch(240,448,49152,st,k43::ring<3840,15360,16,0,2,0,6,2,4,1,2,1>,a,src,lut,out);
        if(mode==6)return k43::launch(240,448,49152,st,k43::ring<3840,15360,16,0,2,0,6,2,4,1,2,0>,a,src,lut,out);
        if(mode==7)return k43::launch(240,448,73728,st,k43::ring<3840,15360,16,0,2,0,6,3,2,1,2,1>,a,src,lut,out);
        if(mode==8)return k43::launch(240,448,73728,st,k43::ring<3840,15360,16,0,2,0,6,3,4,1,2,1>,a,src,lut,out);
        if(mode==9)return k43::launch(240,576,49152,st,k43::ring<3840,15360,16,0,2,0,8,1,0,1,2,1>,a,src,lut,out);
        if(mode==10)return k43::launch(240,576,49152,st,k43::ring<3840,15360,16,0,2,0,8,1,0,1,2,0>,a,src,lut,out);
        if(mode==11)return k43::launch(240,576,98304,st,k43::ring<3840,15360,16,0,2,0,8,2,0,1,2,1>,a,src,lut,out);
        if(mode==12)return k43::launch(240,576,98304,st,k43::ring<3840,15360,16,0,2,0,8,2,0,1,2,0>,a,src,lut,out);
        if(mode==13)return k43::launch(240,576,65536,st,k43::ring<3840,15360,16,0,2,0,8,2,2,1,2,1>,a,src,lut,out);
        if(mode==14)return k43::launch(240,576,65536,st,k43::ring<3840,15360,16,0,2,0,8,2,2,1,2,0>,a,src,lut,out);
        if(mode==15)return k43::launch(240,576,65536,st,k43::ring<3840,15360,16,0,2,0,8,2,2,1,1,1>,a,src,lut,out);
        if(mode==16)return k43::launch(240,576,65536,st,k43::ring<3840,15360,16,0,2,0,8,2,4,1,2,1>,a,src,lut,out);
        if(mode==17)return k43::launch(240,576,65536,st,k43::ring<3840,15360,16,0,2,0,8,2,4,1,2,0>,a,src,lut,out);
        if(mode==18)return k43::launch(240,576,98304,st,k43::ring<3840,15360,16,0,2,0,8,3,2,1,2,1>,a,src,lut,out);
        if(mode==19)return k43::launch(240,576,98304,st,k43::ring<3840,15360,16,0,2,0,8,3,4,1,2,1>,a,src,lut,out);
        if(mode==20)return k43::launch(240,704,61440,st,k43::ring<3840,15360,16,0,2,0,10,1,0,1,2,1>,a,src,lut,out);
        if(mode==21)return k43::launch(240,704,81920,st,k43::ring<3840,15360,16,0,2,0,10,2,2,1,2,1>,a,src,lut,out);
        if(mode==22)return k43::launch(240,704,81920,st,k43::ring<3840,15360,16,0,2,0,10,2,2,1,1,1>,a,src,lut,out);
        if(mode==23)return k43::launch(240,704,81920,st,k43::ring<3840,15360,16,0,2,0,10,2,4,1,2,1>,a,src,lut,out);
        if(mode==24)return k43::launch(240,832,73728,st,k43::ring<3840,15360,16,0,2,0,12,1,0,1,1,1>,a,src,lut,out);
        if(mode==25)return k43::launch(240,832,49152,st,k43::ring<3840,15360,16,0,2,0,12,1,2,1,1,1>,a,src,lut,out);
        if(mode==26)return k43::launch(240,832,49152,st,k43::ring<3840,15360,16,0,2,0,12,1,4,1,1,1>,a,src,lut,out);
        if(mode==27)return k43::launch(240,832,98304,st,k43::ring<3840,15360,16,0,2,0,12,2,2,1,1,1>,a,src,lut,out);
        if(mode==28)return k43::launch(240,832,98304,st,k43::ring<3840,15360,16,0,2,0,12,2,4,1,1,1>,a,src,lut,out);
        if(mode==29)return k43::launch(240,1024,92160,st,k43::ring<3840,15360,16,0,2,0,15,1,0,1,1,1>,a,src,lut,out);
        if(mode==30)return k43::launch(240,1024,61440,st,k43::ring<3840,15360,16,0,2,0,15,1,2,1,1,1>,a,src,lut,out);
        if(mode==31)return k43::launch(240,1024,61440,st,k43::ring<3840,15360,16,0,2,0,15,1,4,1,1,1>,a,src,lut,out);
    }
    if(m==262208&&n==3840&&variant==267&&bool(lut)==0){
        if(mode==0)return pdl17::launch(8194,64,st,k35::pipeline<262208,3840,1,0,0,2,1>,a,src,lut,out);
    }
    return -1;
}
extern "C" int capacity43(int m,int n,int gate,int mode,int *out){
    if(m==8192&&n==3840&&gate==0){
        if(mode==1)return k43::capacity(k43::ring<8192,3840,6,1,1,0,6,3,0,1,2,0>,224,55296,out);
        if(mode==2)return k43::capacity(k43::ring<8192,3840,6,1,1,0,10,2,0,1,2,0>,352,61440,out);
        if(mode==3)return k43::capacity(k43::ring<8192,3840,6,1,1,0,10,3,0,1,2,0>,352,92160,out);
        if(mode==4)return k43::capacity(k43::ring<8192,3840,6,1,1,0,10,3,2,1,2,0>,352,61440,out);
        if(mode==5)return k43::capacity(k43::ring<8192,3840,6,1,1,0,10,3,4,1,2,0>,352,61440,out);
        if(mode==6)return k43::capacity(k43::ring<8192,3840,6,1,1,0,12,2,0,1,2,0>,416,73728,out);
        if(mode==7)return k43::capacity(k43::ring<8192,3840,6,1,1,0,12,2,2,1,2,0>,416,49152,out);
        if(mode==8)return k43::capacity(k43::ring<8192,3840,6,1,1,0,12,2,4,1,2,0>,416,49152,out);
        if(mode==9)return k43::capacity(k43::ring<8192,3840,6,1,1,0,12,3,2,1,2,0>,416,73728,out);
        if(mode==10)return k43::capacity(k43::ring<8192,3840,6,1,1,0,12,3,4,1,2,0>,416,73728,out);
    }
    if(m==3840&&n==4096&&gate==0){
        if(mode==1)return k43::capacity(k43::ring<3840,4096,16,0,1,0,8,2,0,0,2,0>,288,49152,out);
        if(mode==2)return k43::capacity(k43::ring<3840,4096,16,0,1,0,8,3,0,0,2,0>,288,73728,out);
        if(mode==3)return k43::capacity(k43::ring<3840,4096,16,0,1,0,8,3,2,0,2,0>,288,49152,out);
        if(mode==4)return k43::capacity(k43::ring<3840,4096,16,0,1,0,8,3,4,0,2,0>,288,49152,out);
        if(mode==5)return k43::capacity(k43::ring<3840,4096,16,0,1,0,16,1,0,0,2,0>,544,49152,out);
        if(mode==6)return k43::capacity(k43::ring<3840,4096,16,0,1,0,16,2,0,0,2,0>,544,98304,out);
        if(mode==7)return k43::capacity(k43::ring<3840,4096,16,0,1,0,16,2,2,0,2,0>,544,65536,out);
        if(mode==8)return k43::capacity(k43::ring<3840,4096,16,0,1,0,16,2,4,0,2,0>,544,65536,out);
        if(mode==9)return k43::capacity(k43::ring<3840,4096,16,0,1,0,16,3,2,0,2,0>,544,98304,out);
        if(mode==10)return k43::capacity(k43::ring<3840,4096,16,0,1,0,16,3,4,0,2,0>,544,98304,out);
    }
    if(m==30720&&n==3840&&gate==0){
        if(mode==1)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,1,2,1,10,0>,96,4096,out);
        if(mode==2)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,1,2,1,13,0>,96,4096,out);
        if(mode==3)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,1,2,1,16,0>,96,4096,out);
        if(mode==4)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,2,2,1,10,0>,96,8192,out);
        if(mode==5)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,2,2,1,13,0>,96,8192,out);
        if(mode==6)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,2,2,1,16,0>,96,8192,out);
        if(mode==7)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,1,1,1,10,0>,96,4096,out);
        if(mode==8)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,1,1,1,13,0>,96,4096,out);
        if(mode==9)return k43::capacity(k43::ring<30720,3840,2,1,1,0,2,1,1,1,16,0>,96,4096,out);
    }
    if(m==30720&&n==3840&&gate==1){
        if(mode==1)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,1,2,1,10,0>,96,4096,out);
        if(mode==2)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,1,2,1,13,0>,96,4096,out);
        if(mode==3)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,1,2,1,16,0>,96,4096,out);
        if(mode==4)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,2,2,1,10,0>,96,8192,out);
        if(mode==5)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,2,2,1,13,0>,96,8192,out);
        if(mode==6)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,2,2,1,16,0>,96,8192,out);
        if(mode==7)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,1,1,1,10,0>,96,4096,out);
        if(mode==8)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,1,1,1,13,0>,96,4096,out);
        if(mode==9)return k43::capacity(k43::ring<30720,3840,2,1,1,1,2,1,1,1,16,0>,96,4096,out);
    }
    if(m==3840&&n==15360&&gate==0){
        if(mode==1)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,2,0,1,2,1>,448,73728,out);
        if(mode==2)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,2,0,1,2,0>,448,73728,out);
        if(mode==3)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,2,2,1,2,1>,448,49152,out);
        if(mode==4)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,2,2,1,2,0>,448,49152,out);
        if(mode==5)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,2,4,1,2,1>,448,49152,out);
        if(mode==6)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,2,4,1,2,0>,448,49152,out);
        if(mode==7)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,3,2,1,2,1>,448,73728,out);
        if(mode==8)return k43::capacity(k43::ring<3840,15360,16,0,2,0,6,3,4,1,2,1>,448,73728,out);
        if(mode==9)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,1,0,1,2,1>,576,49152,out);
        if(mode==10)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,1,0,1,2,0>,576,49152,out);
        if(mode==11)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,2,0,1,2,1>,576,98304,out);
        if(mode==12)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,2,0,1,2,0>,576,98304,out);
        if(mode==13)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,2,2,1,2,1>,576,65536,out);
        if(mode==14)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,2,2,1,2,0>,576,65536,out);
        if(mode==15)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,2,2,1,1,1>,576,65536,out);
        if(mode==16)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,2,4,1,2,1>,576,65536,out);
        if(mode==17)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,2,4,1,2,0>,576,65536,out);
        if(mode==18)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,3,2,1,2,1>,576,98304,out);
        if(mode==19)return k43::capacity(k43::ring<3840,15360,16,0,2,0,8,3,4,1,2,1>,576,98304,out);
        if(mode==20)return k43::capacity(k43::ring<3840,15360,16,0,2,0,10,1,0,1,2,1>,704,61440,out);
        if(mode==21)return k43::capacity(k43::ring<3840,15360,16,0,2,0,10,2,2,1,2,1>,704,81920,out);
        if(mode==22)return k43::capacity(k43::ring<3840,15360,16,0,2,0,10,2,2,1,1,1>,704,81920,out);
        if(mode==23)return k43::capacity(k43::ring<3840,15360,16,0,2,0,10,2,4,1,2,1>,704,81920,out);
        if(mode==24)return k43::capacity(k43::ring<3840,15360,16,0,2,0,12,1,0,1,1,1>,832,73728,out);
        if(mode==25)return k43::capacity(k43::ring<3840,15360,16,0,2,0,12,1,2,1,1,1>,832,49152,out);
        if(mode==26)return k43::capacity(k43::ring<3840,15360,16,0,2,0,12,1,4,1,1,1>,832,49152,out);
        if(mode==27)return k43::capacity(k43::ring<3840,15360,16,0,2,0,12,2,2,1,1,1>,832,98304,out);
        if(mode==28)return k43::capacity(k43::ring<3840,15360,16,0,2,0,12,2,4,1,1,1>,832,98304,out);
        if(mode==29)return k43::capacity(k43::ring<3840,15360,16,0,2,0,15,1,0,1,1,1>,1024,92160,out);
        if(mode==30)return k43::capacity(k43::ring<3840,15360,16,0,2,0,15,1,2,1,1,1>,1024,61440,out);
        if(mode==31)return k43::capacity(k43::ring<3840,15360,16,0,2,0,15,1,4,1,1,1>,1024,61440,out);
    }
    if(m==262208&&n==3840&&gate==0){
    }
    return -1;
}
