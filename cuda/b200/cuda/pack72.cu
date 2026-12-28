// Write the final adaptive D64 archive layout directly from the BF16 source.
// Each input row has a separate exponent base per 64 words. Each warp owns
// one tile and emits its variable-length data after a global prefix sum.
#include <cuda_runtime.h>
#include <stdint.h>
namespace records72 {
using U=uint32_t;
using B=uint8_t;
__device__ __forceinline__ U exponent(U w){return (w>>7)&255u;}
__device__ __forceinline__ U maximum(ushort4 v){
    return max(max(exponent(v.x),exponent(v.y)),max(exponent(v.z),exponent(v.w)));
}
#include "pack30.cuh"

template<bool Write>
__global__ void encode(const ushort4 *__restrict__ weights,U *__restrict__ prefix,
    U *__restrict__ record,B *__restrict__ bases,U *__restrict__ heads,U *__restrict__ rare,
    U m,U n,U split,bool major,U count){
    U id=blockIdx.x*blockDim.x+threadIdx.x,tile=id>>5,lane=id&31;
    if(tile>=count)return;
    U width=n/64,k=tile%width,row=tile/width;
    U slot=major?tile-k+(k%split)*(width/split)+k/split:tile;
    U before=0,head=0,d[8],payload[8];
    if constexpr(Write){
        head=prefix[tile];
        if(!lane)heads[slot]=head;
    }
    #pragma unroll
    for(U g=0;g<2;g++){
        // The two halves of a gate tile come from different source projections.
        U index=(m==30720?row*8+g*15360:row*16+g*8)+(lane>>2);
        U origin=index*(n/4)+k*16+(lane&3);
        ushort4 words[4];U top=0;
        #pragma unroll
        for(U j=0;j<4;j++){
            words[j]=__ldg(weights+origin+4*j);
            top=max(top,maximum(words[j]));
        }
        top=max(top,__shfl_xor_sync(0xffffffffu,top,1));
        top=max(top,__shfl_xor_sync(0xffffffffu,top,2));
        U b=choose30(words,top);
        if constexpr(Write)if(!(lane&3))bases[slot*16+2*(lane>>2)+g]=B(b);
        #pragma unroll
        for(U j=0;j<4;j++){
            auto v=words[j];U a[4]={v.x,v.y,v.z,v.w};
            U e=0,delta=0,sf=0,any=0;
            #pragma unroll
            for(U h=0;h<4;h++){
                U w=a[h],z=exponent(w),gap=b-z;
                any|=gap;
                delta|=((7-gap)&7u)<<(8*h);
                e|=z<<(8*h);
                // The final 32-bit rotate exchanges the signs of adjacent words.
                sf|=(((w&127u)<<1)|(a[h^1]>>15))<<(8*h);
            }
            bool exc=any>=8u||!(delta&0x04040404u);
            U mask=__ballot_sync(0xffffffffu,exc);
            if constexpr(Write){
                if(exc){
                    U rank=before+__popc(mask&((1u<<lane)-1));
                    rare[head+rank]=e;
                    delta=(rank&3u)|((rank&12u)<<6)|((rank&48u)<<12)|((rank&192u)<<18);
                }
                d[g*4+j]=delta;
                payload[g*4+j]=sf;
            }
            before+=__popc(mask);
        }
    }
    if constexpr(Write){
        U *p=record+352*slot;
        ((uint2*)p)[lane]=make_uint2(d[0]|(d[1]<<3)|((d[6]&0x03030303u)<<6),
                    d[2]|(d[3]<<3)|((d[7]&0x03030303u)<<6));
        p[64+lane]=d[4]|(d[5]<<3)|((d[6]&0x04040404u)<<4)|((d[7]&0x04040404u)<<5);
        ((uint4*)(p+96))[lane]=make_uint4(payload[0],payload[1],payload[2],payload[3]);
        ((uint4*)(p+96))[lane+32]=make_uint4(payload[4],payload[5],payload[6],payload[7]);
    }else if(!lane)prefix[tile]=before;
}
}
extern "C" int pack72(int mode,int m,int n,int split,int major,void *weights,void *prefix,void *out,void *stream){
    using namespace records72;
    if(!weights||!prefix||m<=0||n<=0||m%16||n%64||split<=0||(n/64)%split)return -1;
    U count=U(m)*U(n)/1024;
    auto st=(cudaStream_t)stream;
    if(!mode)encode<false><<<(count+3)/4,128,0,st>>>((ushort4*)weights,(U*)prefix,nullptr,nullptr,nullptr,nullptr,
              m,n,split,major,count);
    else if(mode==1&&out&&!(uintptr_t(out)%128)){
        auto rec=(U*)out;auto bases=(B*)(rec+352*count);
        auto heads=(U*)(bases+16*count);auto rare=heads+count;
        encode<true><<<(count+3)/4,128,0,st>>>((ushort4*)weights,(U*)prefix,rec,bases,heads,rare,
              m,n,split,major,count);
    }else return -2;
    return (int)cudaPeekAtLastError();
}
