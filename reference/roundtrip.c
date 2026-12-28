#include <stdint.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>

uint32_t fixed_pack(const uint16_t*, uint32_t, unsigned, uint8_t*, uint8_t*, uint8_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*);

int main(void) {
    const uint16_t sample[4] = {0x3c80, 0xbbc0, 0x3c10, 0xbae0};
    uint16_t words[1024];
    uint8_t sf[1024],base[16],codes[256];
    uint32_t high[32],heads[1],rare[256],stats[257] = {0};
    for (int i=0; i<1024; i++) words[i]=sample[i%4];
    // Next block exercises a delta above seven and a collision with the marker.
    words[64+2]=0x3881;
    for(int k=68;k<72;k++) words[k]=0x3a87;
    uint32_t exceptions=fixed_pack(words,1024,64,sf,base,codes,high,heads,rare,stats);
    assert(exceptions==2 && stats[256]==1);
    assert(base[0]==121 && codes[0]==24 && (high[0]&15)==8);
    for(int i=0; i<1024; i++) {
        unsigned q=i/4, k=i%4;
        unsigned h=(high[q/8]>>(4*(q%8)))&15;
        unsigned d=((codes[q]>>(2*k))&3) | (((h>>k)&1)<<2);
        unsigned e=h==15 ? (rare[heads[q/256]+codes[q]]>>(8*k))&255 : base[i/64]-d;
        unsigned w=((sf[i]&128)<<8)|(e<<7)|(sf[i]&127);
        assert(w==words[i]);
        if(i<4) printf("%04X  exponent=%u  delta=%u  sign+fraction=%02X  restored=%04X\n",words[i],e,d,sf[i],w);
    }
    puts("All 1024 BF16 patterns match. Four deltas use low byte 00011000 and high nibble 1000.");
}
