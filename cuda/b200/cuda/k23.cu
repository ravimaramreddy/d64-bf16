// Each warp reads an aligned 1,408-byte record: 256 code bytes, 128 tags,
// and two 512-byte payload arrays. Bases and exception heads are paired and
// relocated, but the exception array itself is neither moved nor duplicated.
#include "k23-base.cuh"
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
    for(U j=0;j<4;j++)x.z[j]=keep_input(src+j*4);
    return x;
}
__device__ __forceinline__ uint2 word(A a,const Header &h,U i,U low){
    U high=k20::restore(a.rare,h.start,i<4?h.b0:h.b1,k20::delta(h,i));
    return k20::combine_exponent(low,high);
}
template<bool Gate>
__global__ void full(A a,uint2 *out,U n,U split,bool major,U total){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    U tile=i>>5,lane=i&31,slot=physical(tile,n/64,split,major);
    Header g=head<false>(a,slot,lane);
    auto z=a.sf+slot*(RECORD/4)+24+lane;
    uint4 l=__ldcg(z),r=__ldcg(z+32);
    U bytes[8]={l.x,l.y,l.z,l.w,r.x,r.y,r.z,r.w};
    #pragma unroll
    for(U j=0;j<8;j++){
        U pos=src4(tile,n,lane,j);
        if constexpr(Gate)pos=pos-(tile/60)*8*960+(j>>2)*(15360-8)*960;
        out[pos]=word(a,g,j,bytes[j]);
    }
}
template<class I>
__global__ void embed(A a,const I *ids,uint2 *out,U stride,U rows,U split,bool major,U total){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    I id=ids[i/stride];
    if(id<0||id>=I(rows)){out[i]=make_uint2(0,0);return;}
    U row=U(id),k=i%stride,lane=(row&7)*4+(k&3);
    U slot=physical((row>>4)*(stride>>4)+(k>>4),stride>>4,split,major);
    U g=(row>>3)&1,j=(k>>2)&3;
    U low=((const U*)a.sf)[slot*RECORD+96+4*lane+128*g+j];
    out[i]=word(a,head<false>(a,slot,lane),4*g+j,low);
}
__device__ __forceinline__ void warm(A a,U slot,U lane){
    // Each participating lane points at a distinct, valid 128-byte line.
    if(lane<11)asm volatile("prefetch.global.L2 [%0];"::"l"((const U*)a.sf+slot*RECORD+32*lane));
}
template<int N,bool Stream>
__device__ __forceinline__ void apply_tile(A a,U slot,U lane,const Header &h,const uint2* src,float4 &sum){
    auto x=inputs<Stream>(a,slot,lane,src);
    U left[4]={x.l.x,x.l.y,x.l.z,x.l.w},right[4]={x.r.x,x.r.y,x.r.z,x.r.w};
    constexpr int batch=N==4096?2:4;
    #pragma unroll
    for(U start=0;start<4;start+=batch){
        uint2 l[batch],r[batch];
        #pragma unroll
        for(U j=0;j<batch;j++)l[j]=word(a,h,j+start,left[j+start]);
        #pragma unroll
        for(U j=0;j<batch;j++)r[j]=word(a,h,j+start+4,right[j+start]);
        #pragma unroll
        for(U j=0;j<batch;j++)tensor(sum,l[j],r[j],x.z[j+start]);
    }
}
// Variants 0,1 test one and two heads ahead. 2 and 3 carry the exponents.
// 4 and 5 stream the packed record. 6 and 7 explicitly prefetch to L2.
template<int M,int N,int Split,int Threads,int V,bool Major,bool Gate>
__global__ void __launch_bounds__(Threads,((Threads<=384 && V!=3)?896:1024)/Threads)
project(A a,const uint2 *__restrict__ x,const H *__restrict__ lut,H *__restrict__ y){
    constexpr U steps=N/(64*Split),stride=Major?1:Split,xstride=16*Split;
    static_assert(steps>=4 && N%(64*Split)==0 && (M*2*Split)%Threads==0);
    constexpr bool stream=V==4||V==5;
    U lane=threadIdx.x&31;
    U group=Split==1?0:threadIdx.x>>5;
    U row=Split==1?(blockIdx.x*Threads+threadIdx.x)>>5:blockIdx.x;
    U first=row*(N/64)+group*(Major?steps:1);
    const uint2 *src=x+(lane>>2)*(N/4)+(lane&3)+group*16;
    float4 acc={0.f,0.f,0.f,0.f};
    Header now=head<stream>(a,first,lane);
    if constexpr(V==2||V==3){
        auto exp=k20::prepare<V==3>(a,now);
        Header next=head<stream>(a,first+stride,lane);
        #pragma unroll 2
        for(U j=0;j<steps-2;j++){
            Header ahead=head<stream>(a,first+(j+2)*stride,lane);
            auto operand=inputs<stream>(a,first+j*stride,lane,src+j*xstride);
            auto future=k20::prepare<V==3>(a,next);
            k20::compute(exp,operand,acc);
            exp=future;next=ahead;
        }
        auto penult=inputs<stream>(a,first+(steps-2)*stride,lane,src+(steps-2)*xstride);
        auto last=k20::prepare<V==3>(a,next);
        k20::compute(exp,penult,acc);
        k20::compute(last,inputs<stream>(a,first+(steps-1)*stride,lane,src+(steps-1)*xstride),acc);
    }else if constexpr(V==1||V==4||V==6){
        Header next=head<stream>(a,first+stride,lane);
        #pragma unroll 2
        for(U j=0;j<steps-2;j++){
            if constexpr(V==6)if(j+4<steps)warm(a,first+(j+4)*stride,lane);
            Header ahead=head<stream>(a,first+(j+2)*stride,lane);
            apply_tile<N,stream>(a,first+j*stride,lane,now,src+j*xstride,acc);
            now=next;next=ahead;
        }
        apply_tile<N,stream>(a,first+(steps-2)*stride,lane,now,src+(steps-2)*xstride,acc);
        apply_tile<N,stream>(a,first+(steps-1)*stride,lane,next,src+(steps-1)*xstride,acc);
    }else{
        #pragma unroll 2
        for(U j=0;j<steps-1;j++){
            if constexpr(V==7)if(j+3<steps)warm(a,first+(j+3)*stride,lane);
            Header next=head<stream>(a,first+(j+1)*stride,lane);
            apply_tile<N,stream>(a,first+j*stride,lane,now,src+j*xstride,acc);
            now=next;
        }
        apply_tile<N,stream>(a,first+(steps-1)*stride,lane,now,src+(steps-1)*xstride,acc);
    }
    if constexpr(Gate)gate22::finish<Split,1>(y,lut,row,lane,group,acc);
    else k20::finish<M,Split,Threads,false>(y,row,lane,group,acc);
}
template<int M,int N,int K,bool Gate=false>
void launch(A a,const uint2 *x,const H *lut,H *out,int v,S st){
    constexpr int T=K==1?64:32*K;
    #define RUN(I,P) case 264+I+8*P:project<M,N,K,T,I,P,Gate><<<M*2*K/T,T,0,st>>>(a,x,lut,out);break
    #define ROW(P) RUN(0,P);RUN(1,P);RUN(2,P);RUN(3,P);RUN(4,P);RUN(5,P);RUN(6,P);RUN(7,P)
    switch(v){ROW(0);}
    if constexpr(K>1){switch(v){ROW(1);}}
    #undef ROW
    #undef RUN
}
}
extern "C" void pack23(int m,int n,int split,int major,void*d,void*b,void*c,void*h,void*p,void*r,
                       void*record,void*bases,void*heads,void*st){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    tile12::A dst={(uint4*)record,(B*)bases,nullptr,nullptr,(U*)heads,(U*)r};
    U size=U(m)*U(n)/32;
    k23::repack<<<(size+127)/128,128,0,(cudaStream_t)st>>>(a,dst,n/64,split,major,size);
}
extern "C" void read23(int op,int m,int n,int split,int major,void*d,void*b,void*c,void*h,void*p,void*r,
                       void*ids,void*y,int length,int width,void*st){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    cudaStream_t s=(cudaStream_t)st;
    U size=U(m)*U(n)/32;
    if(op==1)k23::full<false><<<(size+127)/128,128,0,s>>>(a,(uint2*)y,n,split,major,size);
    if(op==3)k23::full<true><<<(size+127)/128,128,0,s>>>(a,(uint2*)y,n,split,major,size);
    if(op==2){
        size=U(length)*U(n/4);
        if(width==4)k23::embed<int32_t><<<(size+127)/128,128,0,s>>>(a,(int32_t*)ids,(uint2*)y,n/4,m,split,major,size);
        else k23::embed<int64_t><<<(size+127)/128,128,0,s>>>(a,(int64_t*)ids,(uint2*)y,n/4,m,split,major,size);
    }
}
extern "C" void gemm23(int m,int n,void*d,void*b,void*c,void*h,void*p,void*r,
        void*x,void*tmp,void*y,int count,int split,int threads,int variant,void*stream){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    #define SHAPE(M,N,K) if(m==M&&n==N&&split==K)k23::launch<M,N,K>(a,(const uint2*)x,nullptr,(H*)y,variant,(cudaStream_t)stream)
    SHAPE(8192,3840,6);SHAPE(3840,4096,16);
    SHAPE(30720,3840,2);SHAPE(3840,15360,16);SHAPE(262208,3840,1);
    #undef SHAPE
}
extern "C" void gate23(int v,void*d,void*b,void*c,void*h,void*p,void*r,
                       void*x,void*lut,void*y,void*stream){
    tile12::A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    k23::launch<30720,3840,2,true>(a,(const uint2*)x,(H*)lut,(H*)y,v,(cudaStream_t)stream);
}
