// Same D64 decoder as the original. Adjust only the encoder.
// A larger base can never help because it makes all deltas larger.
// Choose the largest tied base. Every change removes a complete exception.
__device__ __forceinline__ U choose30(ushort4 (&values)[4],U top){
    U mins[4],maxs[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        ushort4 v=values[j];
        mins[j]=min(min(exponent(v.x),exponent(v.y)),min(exponent(v.z),exponent(v.w)));
        maxs[j]=maximum(v);
    }
    U best=top,score=17;
    #pragma unroll
    for(int i=0;i<=5;++i){
        U candidate=top>=i?top-i:0;
        U lost=0;
        #pragma unroll
        for(int j=0;j<4;++j){
            lost+=((maxs[j]>candidate) || (mins[j]+7<candidate) || (maxs[j]+3<candidate));
        }
        lost+=__shfl_xor_sync(0xffffffffu,lost,1);
        lost+=__shfl_xor_sync(0xffffffffu,lost,2);
        if(lost<score){best=candidate;score=lost;}
    }
    return best;
}
