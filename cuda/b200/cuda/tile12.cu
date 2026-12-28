// One 16x64 tile per D64 exception bank. Each warp issues four BF16 MMA
// operations from each tile. No per-row padding or extra offset table.
#define apply original_apply
#include "device.cu"
#undef apply
#undef SELECT
#undef LAUNCH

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
__device__ __forceinline__ U src4(U tile,U n,U lane,U i){
    U row=(tile/(n>>6))*16+(lane>>2)+8*(i>>2);
    return row*(n>>2)+(tile%(n>>6))*16+(lane&3)+4*(i&3);
}
__device__ __forceinline__ U flag(Packed a,U q){
    return (a.tags[q>>3]>>(4*(q&7)))&15;
}
template<bool fill> __global__ void convert(Packed a,A b,U n,U count,U *counts){
    U id=blockIdx.x*blockDim.x+threadIdx.x,tile=id>>5,lane=id&31;
    if(tile>=count)return;
    U before=0,h=0;
    #pragma unroll
    for(U g=0;g<2;g++){
        U words[4],c=0;
        #pragma unroll
        for(U j=0;j<4;j++){
            U i=4*g+j,q=src4(tile,n,lane,i),tag=flag(a,q);
            U mask=__ballot_sync(0xffffffffu,tag==15);
            if constexpr(fill){
                U index=before+__popc(mask&((1u<<lane)-1u));
                U base=a.base[q>>4],code=a.code[q];
                ushort4 w=quad(a,q);
                U bits[4]={w.x,w.y,w.z,w.w},hi=0,lo=0,newc=0;
                #pragma unroll
                for(int z=0;z<4;z++){
                    lo|=(bits[z]&255u)<<(z*8);
                    hi|=(bits[z]>>8)<<(z*8);
                    newc|=(((code>>(z*2+1))&1u)|(((bits[z]>>15)^1u)<<1))<<(z*2);
                }
                if(j==0 && (lane&3)==0) b.bases[16*tile+8*g+(lane>>2)]=(base>>1)|((~base&1u)<<7);
                if(tag==15)b.rare[b.heads[tile]+index]=hi;
                words[j]=lo;
                c|=(tag==15?index:newc)<<(8*j);
                h|=tag<<(4*i);
            }
            before+=__popc(mask);
        }
        if constexpr(fill){
            U part=tile*64+32*g+lane;
            b.sf[part]=make_uint4(words[0],words[1],words[2],words[3]);
            b.codes[part]=c;
        }
    }
    if constexpr(fill)b.tags[id]=h;
    else if(!lane)counts[tile]=before;
}
__device__ __forceinline__ U extend(U c){
    U v=(c*4097u)&0x000f000fu;
    return (v*4161u)&0x81818181u;
}
__device__ __forceinline__ U upper(U h){
    return (h*0x00408102u)&0x02020202u;
}
__device__ __forceinline__ uint2 join(U sf,U hi) {
    return make_uint2(__byte_perm(sf,hi,0x5140),__byte_perm(sf,hi,0x7362));
}
__device__ __forceinline__ U high(U bank,U sf,U delta){
    return (bank|0x80808080u)-((bank&sf&0x80808080u)>>7)-delta;
}
// Exact row-wise lookup for verification and prompt processing.
__global__ void recover_rows(A a,const int64_t *ids,uint2 *dst,U size,U stride) {
    U q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=size)return;
    U row=ids?U(ids[q/stride]):q/stride,k=q%stride;
    U tile=(row>>4)*(stride>>4)+(k>>4),lane=(row&7)*4+(k&3);
    U g=(row>>3)&1,j=(k>>2)&3,part=64*tile+g*32+lane;
    U sf=((U*)a.sf)[4*part+j],c=(a.codes[part]>>(8*j))&255;
    U tag=(a.tags[32*tile+lane]>>(16*g+4*j))&15;
    U base=U(a.bases[16*tile+(row&15)])*0x01010101u;
    U hi=tag==15?a.rare[a.heads[tile]+c]:high(base,sf,extend(c)|upper(tag));
    dst[q]=join(sf,hi);
}
__device__ __forceinline__ void tensor(float4 &v,uint2 a,uint2 b,uint2 x){
    // Permute the K columns the same way in the two matrix operands.
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v.x),"+f"(v.y),"+f"(v.z),"+f"(v.w)
        : "r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(x.x),"r"(x.y));
}
__device__ __forceinline__ void store(float4 a,H *y,U m,U row,U lane){
    U loc=(lane&3)*2*m+16*row+(lane>>2);
    y[loc]=rn(a.x);
    y[loc+m]=rn(a.y);
    y[loc+8]=rn(a.z);
    y[loc+m+8]=rn(a.w);
}
__device__ __forceinline__ U fetch(const U *r,U head,U c,U tag){
    U alt=0;
    uintptr_t addr=uintptr_t(r)+4u*(head+c);
    asm volatile("{ .reg .pred exception; setp.eq.u32 exception,%2,15; "
                 "@exception ld.global.nc.u32 %0,[%1]; }"
                 : "+r"(alt):"l"(addr),"r"(tag));
    return alt;
}
// Restore a complete tile with coalesced reads, including both row groups.
__global__ void recover_full(A a,uint2 *dst,U n,U tiles){
    U t=blockIdx.x*blockDim.x+threadIdx.x,lane=t&31,tile=t>>5;
    if(tile>=tiles)return;
    U part=tile*64+lane;
    U head=__ldg(a.heads+tile),tags=__ldg(a.tags+t);
    U p=__ldg(a.codes+part),q=__ldg(a.codes+part+32);
    uint4 l=__ldg(a.sf+part),r=__ldg(a.sf+part+32);
    U sf[8]={l.x,l.y,l.z,l.w,r.x,r.y,r.z,r.w};
    U bank[2]={U(__ldg(a.bases+tile*16+(lane>>2)))*0x01010101u,
               U(__ldg(a.bases+tile*16+8+(lane>>2)))*0x01010101u};
    U c[8],h[8],alt[8];
    #pragma unroll
    for(U i=0;i<8;i++){
        c[i]=((i<4?p:q)>>(8*(i&3)))&255;
        h[i]=(tags>>(4*i))&15;
        alt[i]=fetch(a.rare,head,c[i],h[i]);
    }
    #pragma unroll
    for(U i=0;i<8;i++){
        U hi=high(bank[i>>2],sf[i],extend(c[i])|upper(h[i]));
        dst[src4(tile,n,lane,i)]=join(sf[i],h[i]==15?alt[i]:hi);
    }
}
__device__ __forceinline__ uint2 keep_input(const uint2 *x){
    uint2 v;
    asm("ld.global.L1::evict_last.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x),"=r"(v.y) : "l"(x));
    return v;
}
// -1 = uncompressed oracle, 0..5 = exception and delta decoders.
// 6..8 add cache hints. 9..11 also unroll the K loop in pairs.
// All paths accumulate in FP32 with identical split count and reduction.
template<int V> __global__ void matmul(A a,const uint2 *__restrict__ x,
            float4 *__restrict__ tmp,H *__restrict__ y,U m,U n,U count,U split){
    constexpr bool tables=V==2||V==3||V==5||V==7||V==10;
    constexpr int unroll=V>=9?2:1;
    constexpr bool shuffle=V==1||V==3||V==8||V==11;
    __shared__ U lut[256];
    if constexpr(tables){
        for(U i=threadIdx.x;i<256;i+=blockDim.x)lut[i]=extend(i);
        __syncthreads();
    }
    U t=blockIdx.x*blockDim.x+threadIdx.x,lane=t&31,warp=t>>5;
    U row=warp/split;
    if(row>=m/16)return;
    float4 acc={0,0,0,0};
    #pragma unroll unroll
    for(U k=warp%split;k<(n>>6);k+=split){
        U tile=row*(n>>6)+k,part=tile*64+lane;
        uint2 v[8],z[4];
        #pragma unroll
        for(U j=0;j<4;j++){
            const uint2 *src=x+(lane>>2)*(n>>2)+k*16+j*4+(lane&3);
            z[j]=V>=6?keep_input(src):__ldg(src);
        }
        if constexpr(V<0){
            #pragma unroll
            for(U i=0;i<8;i++)v[i]=__ldg(((const uint2*)a.sf)+src4(tile,n,lane,i));
        }else{
            U head=__ldg(a.heads+tile),tags=__ldg(a.tags+tile*32+lane);
            U p=__ldg(a.codes+part),q=__ldg(a.codes+part+32);
            U e=0;
            if constexpr(shuffle)e=head+lane<count?__ldg(a.rare+head+lane):0;
            uint4 l=V>=6?__ldcg(a.sf+part):__ldg(a.sf+part);
            uint4 r=V>=6?__ldcg(a.sf+part+32):__ldg(a.sf+part+32);
            U sf[8]={l.x,l.y,l.z,l.w,r.x,r.y,r.z,r.w};
            U bank[2]={U(__ldg(a.bases+tile*16+(lane>>2)))*0x01010101u,
                       U(__ldg(a.bases+tile*16+8+(lane>>2)))*0x01010101u};
            U c[8],h[8],alt[8];
            #pragma unroll
            for(U i=0;i<8;i++){
                c[i]=((i<4?p:q)>>(8*(i&3)))&255;
                h[i]=(tags>>(4*i))&15;
                if constexpr(shuffle){
                    U from=__shfl_sync(0xffffffffu,e,c[i]&31);
                    alt[i]=(c[i]>=32 && h[i]==15)?__ldg(a.rare+head+c[i]):from;
                }else if constexpr(V==4||V==5){
                    alt[i]=h[i]==15?__ldg(a.rare+head+c[i]):0;
                }else alt[i]=fetch(a.rare,head,c[i],h[i]);
            }
            #pragma unroll
            for(U i=0;i<8;i++){
                U delta=(tables?lut[c[i]]:extend(c[i]))|upper(h[i]);
                U hi=high(bank[i>>2],sf[i],delta);
                v[i]=join(sf[i],h[i]==15?alt[i]:hi);
            }
        }
        #pragma unroll
        for(U j=0;j<4;j++)tensor(acc,v[j],v[j+4],z[j]);
    }
    if(split==1)store(acc,y,m,row,lane);
    else tmp[t]=acc;
}
__global__ void combine(const float4 *tmp,H *y,U m,U split){
    U t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=m*2)return;
    U row=t>>5,lane=t&31;
    float4 a={0,0,0,0};
    for(U j=0;j<split;j++){
        float4 v=tmp[(row*split+j)*32+lane];
        a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w;
    }
    store(a,y,m,row,lane);
}
} // namespace tile12
using namespace tile12;
extern "C" void transpose12(int phase,int m,int n,
            void*d,void*b,void*c,void*h,void*p,void*r,
            void*D,void*B0,void*C,void*H0,void*P,void*R,void*counts,void*stream){
    Packed raw={(U*)d,(B*)b,(B*)c,(U*)h,(U*)p,(U*)r};
    A a={(uint4*)D,(B*)B0,(U*)C,(U*)H0,(U*)P,(U*)R};
    U tiles=U(m)*U(n)/1024;
    if(!phase) convert<false><<<(tiles+3)/4,128,0,S(stream)>>>(raw,a,n,tiles,(U*)counts);
    else convert<true><<<(tiles+3)/4,128,0,S(stream)>>>(raw,a,n,tiles,(U*)counts);
}
extern "C" void read12(int mode,int m,int n,void*d,void*b,void*c,void*h,void*p,void*r,
                        void*x,void*y,int u,int t,void*stream){
    A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    U size=U(m)*U(n)/4;
    if(!x)recover_full<<<(size/256+3)/4,128,0,S(stream)>>>(a,(uint2*)y,n,size/256);
    else recover_rows<<<(size+255)/256,256,0,S(stream)>>>(a,(int64_t*)x,(uint2*)y,size,n/4);
}
extern "C" void gemm12(int m,int n,void*d,void*b,void*c,void*h,void*p,void*r,
            void*x,void*tmp,void*y,int count,int split,int threads,int v,void*stream){
    A a={(uint4*)d,(B*)b,(U*)c,(U*)h,(U*)p,(U*)r};
    U blocks=(m*2*split+threads-1)/threads;
    #define RUN(V) case V: tile12::matmul<V><<<blocks,threads,0,S(stream)>>>(a,(uint2*)x,(float4*)tmp,(H*)y,m,n,count,split); break
    switch(v){ RUN(-1); RUN(0); RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8); RUN(9); RUN(10); RUN(11); }
    #undef RUN
    if(split>1)combine<<<(m*2+127)/128,128,0,S(stream)>>>((float4*)tmp,(H*)y,m,split);
}
