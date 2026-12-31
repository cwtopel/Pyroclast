// Pyroclast GPU kernels for Gemma 4 on RDNA 2, 3 and 4 (wave32): 31B, a dense model, or with -DMOE 26B-A4B, which has experts.
#ifdef MOE
#define ANY_WIDE                                            // experts in bf16 too, see any.h
#endif
#include "gemm.h"
#include "tiles.h"
#ifdef MOE
#define WIDE 2816
#define HEADS 16
#define KV_NEAR 8                                          // heads of keys and values in the layers near, and far
#define KV_FAR 2
#else
#define MIX_SUMS                                           // see mix.h
#define WIDE 5376
#define HEADS 32
#define KV_NEAR 16
#define KV_FAR 4
#endif
// Waves that share a head's numbers, and sets of 8 queries of a group: see gattn.h
#ifndef NEAR_WAVES
#define NEAR_WAVES 8
#define NEAR_SETS 4
#endif
#ifndef FAR_WAVES
#define FAR_WAVES 16
#define FAR_SETS 4
#endif
#define SPANS 16                                           // most of them in a pass, see the end of gattn.h
#include "gattn.h"
#include "sample.h"

#ifdef MOE
#define TURN_LANES 64
#else
#define TURN_LANES 192
#endif
#include "gturn.h"
// Copies `words` 4-byte words per position between two rings of keys and values: before a prompt's chunk and after it.
struct RingArgs { const u8* from; u8* to; i32 fring, tring, pos, words; };
KERNEL WG(256) void p_ring(RingArgs a) {
    const i64 g = a.pos / 4 + (int)gid();                  // values lie in groups of four positions
    const u32* f = (const u32*)a.from + (g % (a.fring / 4)) * a.words * 4;
    u32* to = (u32*)a.to + (g % (a.tring / 4)) * a.words * 4;
#pragma unroll 1
    for (int i = tid() * 4; i < a.words * 4; i += 1024) *(u32x4*)(to + i) = *(const u32x4*)(f + i);
}

#ifndef MOE
#define LANES (WIDE / 32)
#define MIX_ACT gelu
#define MIX_NO_WORDS
#include "mix.h"
// Tokens from the output matrix, which is the table of words too: rows of the tiles, times the root of their length.
struct WordArgs { FormatMat m; const u32* ids; f32* h; };
KERNEL WG(256) void g_words(WordArgs a) {
    const int t = gid(), l = tid();
    if (l >= LANES) return;
    const int row = a.ids[t];
    const i64 in = row & 127, tile = (i64)(row >> 7) * LANES * 128 + in + (i64)l * 128, sup = (i64)(row >> 7) * (LANES / 8) * 128 + in + (i64)(l >> 3) * 128;
    with_format(a.m.fmt, [&](auto f) {
        constexpr int F = decltype(f)::FMT;
        MixRaw o;
        mix_load<F, false>(o, a.m.w, (i64)a.m.rows * WIDE, tile, sup, 0, 0);
        const MixScale s = mix_scale<F>(o);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            f16x2 w[4];
            mix_eight<F, false>(o, s.signs, e >> 1, e & 1, w, FarBook<F>());
#pragma unroll
            for (int i = 0; i < 8; ++i) a.h[(i64)t * WIDE + l * 32 + e * 8 + i] = (s.a[e >> 1] * (f32)w[i >> 1][i & 1] - s.c[e >> 1]) * 73.32121111929344f;
        }
    });
}
#else
#include "gmoe.h"
#endif
