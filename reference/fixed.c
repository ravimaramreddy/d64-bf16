#include <stdint.h>

// Three-bit differences use two bits in the low byte and a separate
// high bit per weight. The high bits stay packed in 32-weight words,
// regardless of the number of weights that share a base.
static inline __attribute__((always_inline))
uint32_t pack(const uint16_t *restrict a, uint32_t n, unsigned block,
              uint8_t *restrict sf, uint8_t *restrict base,
              uint8_t *restrict codes, uint32_t *restrict high,
              uint32_t *restrict heads, uint32_t *restrict rare,
              uint32_t *restrict stats) {
    uint32_t count = 0, start = 0, top = 0;
    for (uint32_t k = 0; k < n; k += block) {
        uint8_t e[64], hi = 0, lo = 255;
        for (unsigned j = 0; j < block; ++j) {
            uint16_t w = a[k + j];
            sf[k + j] = (w & 127u) | ((w >> 8) & 128u);
            e[j] = (uint8_t)(w >> 7);
            if (e[j] > hi) hi = e[j];
            if (e[j] < lo) lo = e[j];
        }
        base[k / block] = hi;
        ++stats[hi - lo];
        if ((k & 1023u) == 0) {
            start = count;
            heads[k >> 10] = start;
        }
        for (unsigned j = 0; j < block; j += 4) {
            uint32_t q = (k + j) >> 2;
            unsigned x = hi - e[j], y = hi - e[j + 1];
            unsigned z = hi - e[j + 2], w = hi - e[j + 3];
            unsigned h = ((x & 4) >> 2) | ((y & 4) >> 1) | (z & 4) | ((w & 4) << 1);
            int outside = (x | y | z | w) >= 8;
            // A reserved nibble points to four original exponent bytes.
            // Each bank covers 256 quads, so the offset always fits.
            if (outside || h == 15) {
                codes[q] = (uint8_t)(count - start);
                __builtin_memcpy(&rare[count++], e + j, 4);
                h = 15;
                if (!outside) ++stats[256];
            } else {
                codes[q] = (x & 3) | ((y & 3) << 2) | ((z & 3) << 4) | ((w & 3) << 6);
            }
            top |= h << ((k + j) & 31u);
            if ((q & 7u) == 7u) {
                high[q >> 3] = top;
                top = 0;
            }
        }
    }
    return count;
}

uint32_t fixed_pack(const uint16_t *a, uint32_t n, uint32_t block,
                    uint8_t *sf, uint8_t *base, uint8_t *codes, uint32_t *high,
                    uint32_t *heads, uint32_t *rare, uint32_t *stats) {
    if (!block || n % 32 || n % block) return UINT32_MAX;
#define PACK(B) case B: return pack(a,n,B,sf,base,codes,high,heads,rare,stats)
    switch (block) {
        PACK(8);
        PACK(16);
        PACK(32);
        PACK(64);
        default: return UINT32_MAX;
    }
#undef PACK
}
