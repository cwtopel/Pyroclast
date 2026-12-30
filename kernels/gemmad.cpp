// Pyroclast GPU kernels for the draft model of Gemma 4 (gemma4-assistant), for 31B or with -DMOE for 26B-A4B: four small layers without keys
// and values of their own. The first three look at those of the model's last layer near, the fourth at those of its last layer far. One
// token at a time: what comes out of a guess goes into the next. Nothing here can change a text, only how often a guess is right.
#include "gemm.h"
#include "tiles.h"
#define WIDE 1024
#define VOCAB 262144
#ifdef MOE
#define HEADS 16
#define KV_NEAR 8
#define KV_FAR 2
#else
#define HEADS 32
#define KV_NEAR 16
#define KV_FAR 4
#endif
#define NEAR_WAVES 8
#define NEAR_SETS 1
#define FAR_WAVES 16
#define FAR_SETS 1
#include "gattn.h"
#define TURN_LANES 256
#include "gturn.h"
#define LANES (WIDE / 32)
#define MIX_ACT gelu
#define MIX_NO_WORDS
#define MIX_FEW
#include "mix.h"

#ifndef MOE                                                // one for both models
#include "gemmaeyes.h"
#endif

// The token to go on from, and the last key it sees.
struct PutArgs { u32* ids; i32* top; u32 token; i32 last; };
KERNEL WG(1) void g_put(PutArgs a) { a.ids[0] = a.token; a.top[0] = a.last; }

// The word and the state of the model behind the token before it, one after the other: n numbers each, a multiple of 256.
struct EnterArgs { const f32* word; const void* state; f16* x; i32 n, whole; };
KERNEL WG(256) void g_enter(EnterArgs a) {
    const int i = gid() * 256 + tid();
    a.x[i] = (f16)a.word[i];
    a.x[a.n + i] = a.whole ? (f16)((const f32*)a.state)[i] : ((const f16*)a.state)[i];
}

// The draw of a guess, just as the model draws (s_pick) and with the random number it will use there: sorted by their chances, both take what lies
// at the same place, and where the two agree that is the same token. Tokens with a chance below LEAST are left out.
// g_top: the best score of 4096 and their sum, g_list: who is worth a look, g_draw: which one it is.
#define LEAST 0.002f
#define LISTED 512
struct DrawArgs { const f32* v; f32* part; u32* list; u32* token; u32* host; f32 inv_temp, top_p, u; i32 top_k; };
KERNEL WG(256) void g_top(DrawArgs a) {
    LDS f32 r[8];
    const int l = tid();
    f32 v[16], m = -3.4e38f, z = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) { v[i] = a.v[gid() * 4096 + i * 256 + l]; m = __builtin_fmaxf(m, v[i]); }
    auto over = [&](f32 o) { m = __builtin_fmaxf(m, o); };
    over(as_f32(xmask<1>(as_u32(m)))); over(as_f32(xmask<2>(as_u32(m)))); over(as_f32(xmask<4>(as_u32(m)))); over(as_f32(xmask<8>(as_u32(m)))); over(as_f32(swap16(as_u32(m))));
    if ((l & 31) == 0) r[l >> 5] = m;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) over(r[i]);
#pragma unroll
    for (int i = 0; i < 16; ++i) z += __ocml_exp_f32((v[i] - m) * a.inv_temp);
    z = lane_sum<32>(z);
    barrier();
    if ((l & 31) == 0) r[l >> 5] = z;
    barrier();
    if (l) return;
    z = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) z += r[i];
    a.part[gid() * 2] = m; a.part[gid() * 2 + 1] = z;
    if (gid() == 0) a.list[0] = 0;
}
DEV void total(const DrawArgs& a, f32& m, f32& z) {
    m = a.part[0]; z = 0;
#pragma unroll 1
    for (int i = 1; i < VOCAB / 4096; ++i) m = __builtin_fmaxf(m, a.part[i * 2]);
#pragma unroll 1
    for (int i = 0; i < VOCAB / 4096; ++i) z += a.part[i * 2 + 1] * __ocml_exp_f32((a.part[i * 2] - m) * a.inv_temp);
}
KERNEL WG(256) void g_list(DrawArgs a) {
    f32 m, z;
    total(a, m, z);
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
        const u32 t = gid() * 4096 + i * 256 + tid();
        const f32 v = a.v[t];
        if (v == m || __ocml_exp_f32((v - m) * a.inv_temp) >= LEAST * z) {
            const u32 at = __atomic_fetch_add(a.list, 1u, __ATOMIC_RELAXED);
            if (at < LISTED) a.list[1 + at] = t;
        }
    }
}
KERNEL WG(256) void g_draw(DrawArgs a) {
    LDS f32 p[LISTED], v[LISTED], before[LISTED], some[8];
    LDS u32 id[LISTED];
    const int l = tid(), n = a.list[0] < LISTED ? a.list[0] : LISTED;
    f32 m, z;
    total(a, m, z);
#pragma unroll
    for (int i = l; i < LISTED; i += 256) if (i < n) { id[i] = a.list[1 + i]; v[i] = a.v[id[i]]; p[i] = __ocml_exp_f32((v[i] - m) * a.inv_temp); }
    barrier();
    f32 mine = 0;                                          // the chances of all that count
#pragma unroll 1
    for (int i = l; i < n; i += 256) {
        f32 b = 0;
        int rank = 0;
#pragma unroll 1
        for (int j = 0; j < n; ++j) if (v[j] > v[i] || (v[j] == v[i] && id[j] < id[i])) { b += p[j]; ++rank; }
        const bool in = rank == 0 || ((a.top_k <= 0 || rank < a.top_k) && b < a.top_p * z);
        before[i] = in ? b : -1.0f;
        if (in) mine += p[i];
    }
    mine = lane_sum<32>(mine);
    if ((l & 31) == 0) some[l >> 5] = mine;
    barrier();
    if (l) return;
    f32 all = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) all += some[i];
    const f32 r = a.u * all;
    int best = 0;
    f32 low = -1.0f;
#pragma unroll 1
    for (int i = 0; i < n; ++i) if (before[i] <= r && before[i] > low) { low = before[i]; best = i; }
    a.token[0] = id[best];
    a.host[1] = as_u32(p[best] / all);
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.host, id[best]);
}
