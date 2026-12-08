/*
 * Direct-to-Miner Bare Legacy PQSB Metal GPU Engine (`legacy_hyper.metal`)
 *
 * Apple Silicon Metal GPU kernels for legacy SigVersion::BASE dual-hub nonce search (Mode 7)
 * and FindAndDelete subset cascade (Mode 8: t=2, t=3, t=4), targeting unmodified Bitcoin Core v32.1
 * consensus (zero soft forks, <= 201 ops, <= 10,000 B scriptPubKey, arbitrary multi-output tails).
 * Compiles with: xcrun -sdk macosx metal -O3 -Wall -Wextra -Werror (0 warnings, 0 AIR allocas).
 */
#include <metal_stdlib>
using namespace metal;

typedef uint  u32;
typedef ulong u64;
typedef uchar u8;

#define ROR32(x, n)          rotate((u32)(x), (u32)(32u - (n)))
#define CH(e, f, g)          ((g) ^ ((e) & ((f) ^ (g))))
#define CH_AO(e, f, g)       (((e) & (f)) | (~(e) & (g)))
#define MAJ_2B(a, b, c)      ((((a) ^ (b)) & ((b) ^ (c))) ^ (b))
#define S0(a)                (ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22))
#define S1(e)                (ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25))
#define s0(x)                (ROR32(x, 7) ^ ROR32(x, 18) ^ ((x) >> 3))
#define s1(x)                (ROR32(x, 17) ^ ROR32(x, 19) ^ ((x) >> 10))
#define MS_STEP(ms0,ms1,ms9,ms14) ((ms0) += s0(ms1) + (ms9) + s1(ms14))

constant u32 K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

constant u32 IV0 = 0x6a09e667u, IV1 = 0xbb67ae85u, IV2 = 0x3c6ef372u;
constant u32 IV4 = 0x510e527fu, IV5 = 0x9b05688cu, IV6 = 0x1f83d9abu;
constant u32 C_A1 = 0xfc08884du;
constant u32 C_EA = 0x9cbf5a55u, NEG_C_A1 = 0x03f777b3u;
constant u32 O1_HK = IV6 + K256[1], O2_HK = IV5 + K256[2], O3_HK = IV4 + K256[3];
constant u32 IV4_XOR_IV5 = IV4 ^ IV5, IV0_XOR_IV1 = IV0 ^ IV1, IV0_AND_IV1 = IV0 & IV1;
constant u32 C_IV0_K63 = IV0 + K256[63];
constant u32 BLOOM_MUL = 0x9E3779B1u;

#define RND_2B(a,b,c,d,e,f,g,h,kw) do { \
    u32 t1_ = ((h) + (kw)) + CH(e, f, g) + S1(e); \
    u32 t2_ = S0(a) + MAJ_2B(a, b, c); \
    (d) += t1_; (h) = t1_ + t2_; \
} while (0)

#define RND_K_2B(a,b,c,d,e,f,g,h,kc,wv) do { \
    u32 t1_ = (((h) + (kc)) + (wv)) + CH(e, f, g) + S1(e); \
    u32 t2_ = S0(a) + MAJ_2B(a, b, c); \
    (d) += t1_; (h) = t1_ + t2_; \
} while (0)

#define RND_AO(a,b,c,d,e,f,g,h,kw) do { \
    u32 t1_ = ((h) + (kw)) + CH_AO(e, f, g) + S1(e); \
    u32 t2_ = S0(a) + MAJ_2B(a, b, c); \
    (d) += t1_; (h) = t1_ + t2_; \
} while (0)

#define RND_K_AO(a,b,c,d,e,f,g,h,kc,wv) do { \
    u32 t1_ = (((h) + (kc)) + (wv)) + CH_AO(e, f, g) + S1(e); \
    u32 t2_ = S0(a) + MAJ_2B(a, b, c); \
    (d) += t1_; (h) = t1_ + t2_; \
} while (0)

/* ============================================================================
 * PART 0: SHARED ZERO-ALLOCA SHA-256 PRIMITIVES
 * ============================================================================ */

/* Fully-unrolled fused outer SHA-256 with CH_AO + MAJ_2B (used in Mode 7 single-copy kernels!) */
static inline u32 outer_unr_ao(u32 a1_out, u32 ms1, u32 ms2, u32 ms3, u32 ms4, u32 ms5, u32 ms6, u32 ms7) {
    u32 ms0, ms8 = 0x80000000u, ms9, ms10, ms11, ms12, ms13, ms14, ms15 = 256u;
    u32 a = a1_out, b = IV0, c = IV1, d = IV2, e = a1_out + C_EA, f = IV4, g = IV5, h;
    { u32 t1_ = O1_HK + S1(e) + (IV5 ^ (e & IV4_XOR_IV5)) + ms1; u32 t2_ = S0(a) + (IV0_AND_IV1 ^ (a & IV0_XOR_IV1)); d += t1_; h = t1_ + t2_; }
    { u32 t1_ = O2_HK + S1(d) + CH_AO(d, e, IV4) + ms2; u32 t2_ = S0(h) + MAJ_2B(h, a, IV0); c += t1_; g = t1_ + t2_; }
    { u32 t1_ = O3_HK + S1(c) + CH_AO(c, d, e) + ms3; u32 t2_ = S0(g) + MAJ_2B(g, h, a); b += t1_; f = t1_ + t2_; }
    RND_K_AO(f,g,h,a,b,c,d,e, K256[4], ms4); RND_K_AO(e,f,g,h,a,b,c,d, K256[5], ms5);
    RND_K_AO(d,e,f,g,h,a,b,c, K256[6], ms6); RND_K_AO(c,d,e,f,g,h,a,b, K256[7], ms7);
    RND_AO(b,c,d,e,f,g,h,a, 0x5807aa98u);   RND_AO(a,b,c,d,e,f,g,h, K256[9]);
    RND_AO(h,a,b,c,d,e,f,g, K256[10]);      RND_AO(g,h,a,b,c,d,e,f, K256[11]);
    RND_AO(f,g,h,a,b,c,d,e, K256[12]);      RND_AO(e,f,g,h,a,b,c,d, K256[13]);
    RND_AO(d,e,f,g,h,a,b,c, K256[14]);
    ms0 = a1_out + s0(ms1) + NEG_C_A1;
    RND_AO(c,d,e,f,g,h,a,b, 0xc19bf274u);
    ms1 += s0(ms2) + 0x00a00000u;        RND_K_AO(b,c,d,e,f,g,h,a, K256[16], ms0);
    ms2 += s0(ms3) + s1(ms0);             RND_K_AO(a,b,c,d,e,f,g,h, K256[17], ms1);
    ms3 += s0(ms4) + s1(ms1);             RND_K_AO(h,a,b,c,d,e,f,g, K256[18], ms2);
    ms4 += s0(ms5) + s1(ms2);             RND_K_AO(g,h,a,b,c,d,e,f, K256[19], ms3);
    ms5 += s0(ms6) + s1(ms3);             RND_K_AO(f,g,h,a,b,c,d,e, K256[20], ms4);
    ms6 += s0(ms7) + 256u + s1(ms4);      RND_K_AO(e,f,g,h,a,b,c,d, K256[21], ms5);
    ms7 += 0x11002000u + ms0 + s1(ms5);   RND_K_AO(d,e,f,g,h,a,b,c, K256[22], ms6);
    ms8 += ms1 + s1(ms6);                 RND_K_AO(c,d,e,f,g,h,a,b, K256[23], ms7);
    ms9  = ms2 + s1(ms7);                 RND_K_AO(b,c,d,e,f,g,h,a, K256[24], ms8);
    ms10 = ms3 + s1(ms8);                 RND_K_AO(a,b,c,d,e,f,g,h, K256[25], ms9);
    ms11 = ms4 + s1(ms9);                 RND_K_AO(h,a,b,c,d,e,f,g, K256[26], ms10);
    ms12 = ms5 + s1(ms10);                RND_K_AO(g,h,a,b,c,d,e,f, K256[27], ms11);
    ms13 = ms6 + s1(ms11);                RND_K_AO(f,g,h,a,b,c,d,e, K256[28], ms12);
    ms14 = 0x00400022u + ms7 + s1(ms12);  RND_K_AO(e,f,g,h,a,b,c,d, K256[29], ms13);
    MS_STEP(ms15, ms0, ms8, ms13);          RND_K_AO(d,e,f,g,h,a,b,c, K256[30], ms14);
    MS_STEP(ms0,ms1,ms9,ms14);   RND_K_AO(c,d,e,f,g,h,a,b, K256[31], ms15);
    MS_STEP(ms1,ms2,ms10,ms15);  RND_K_AO(b,c,d,e,f,g,h,a, K256[32], ms0);
    MS_STEP(ms2,ms3,ms11,ms0);   RND_K_AO(a,b,c,d,e,f,g,h, K256[33], ms1);
    MS_STEP(ms3,ms4,ms12,ms1);   RND_K_AO(h,a,b,c,d,e,f,g, K256[34], ms2);
    MS_STEP(ms4,ms5,ms13,ms2);   RND_K_AO(g,h,a,b,c,d,e,f, K256[35], ms3);
    MS_STEP(ms5,ms6,ms14,ms3);   RND_K_AO(f,g,h,a,b,c,d,e, K256[36], ms4);
    MS_STEP(ms6,ms7,ms15,ms4);   RND_K_AO(e,f,g,h,a,b,c,d, K256[37], ms5);
    MS_STEP(ms7,ms8,ms0,ms5);    RND_K_AO(d,e,f,g,h,a,b,c, K256[38], ms6);
    MS_STEP(ms8,ms9,ms1,ms6);    RND_K_AO(c,d,e,f,g,h,a,b, K256[39], ms7);
    MS_STEP(ms9,ms10,ms2,ms7);   RND_K_AO(b,c,d,e,f,g,h,a, K256[40], ms8);
    MS_STEP(ms10,ms11,ms3,ms8);  RND_K_AO(a,b,c,d,e,f,g,h, K256[41], ms9);
    MS_STEP(ms11,ms12,ms4,ms9);  RND_K_AO(h,a,b,c,d,e,f,g, K256[42], ms10);
    MS_STEP(ms12,ms13,ms5,ms10); RND_K_AO(g,h,a,b,c,d,e,f, K256[43], ms11);
    MS_STEP(ms13,ms14,ms6,ms11); RND_K_AO(f,g,h,a,b,c,d,e, K256[44], ms12);
    MS_STEP(ms14,ms15,ms7,ms12); RND_K_AO(e,f,g,h,a,b,c,d, K256[45], ms13);
    MS_STEP(ms15,ms0,ms8,ms13);  RND_K_AO(d,e,f,g,h,a,b,c, K256[46], ms14);
    MS_STEP(ms0,ms1,ms9,ms14);   RND_K_AO(c,d,e,f,g,h,a,b, K256[47], ms15);
    MS_STEP(ms1,ms2,ms10,ms15);  RND_K_AO(b,c,d,e,f,g,h,a, K256[48], ms0);
    MS_STEP(ms2,ms3,ms11,ms0);   RND_K_AO(a,b,c,d,e,f,g,h, K256[49], ms1);
    MS_STEP(ms3,ms4,ms12,ms1);   RND_K_AO(h,a,b,c,d,e,f,g, K256[50], ms2);
    MS_STEP(ms4,ms5,ms13,ms2);   RND_K_AO(g,h,a,b,c,d,e,f, K256[51], ms3);
    MS_STEP(ms5,ms6,ms14,ms3);   RND_K_AO(f,g,h,a,b,c,d,e, K256[52], ms4);
    MS_STEP(ms6,ms7,ms15,ms4);   RND_K_AO(e,f,g,h,a,b,c,d, K256[53], ms5);
    MS_STEP(ms7,ms8,ms0,ms5);    RND_K_AO(d,e,f,g,h,a,b,c, K256[54], ms6);
    MS_STEP(ms8,ms9,ms1,ms6);    RND_K_AO(c,d,e,f,g,h,a,b, K256[55], ms7);
    MS_STEP(ms9,ms10,ms2,ms7);   RND_K_AO(b,c,d,e,f,g,h,a, K256[56], ms8);
    MS_STEP(ms10,ms11,ms3,ms8);  RND_K_AO(a,b,c,d,e,f,g,h, K256[57], ms9);
    MS_STEP(ms11,ms12,ms4,ms9);  RND_K_AO(h,a,b,c,d,e,f,g, K256[58], ms10);
    MS_STEP(ms12,ms13,ms5,ms10); RND_K_AO(g,h,a,b,c,d,e,f, K256[59], ms11);
    MS_STEP(ms13,ms14,ms6,ms11); RND_K_AO(f,g,h,a,b,c,d,e, K256[60], ms12);
    MS_STEP(ms14,ms15,ms7,ms12); RND_K_AO(e,f,g,h,a,b,c,d, K256[61], ms13);
    u32 p1 = ms15 + s0(ms0) + ms8;
    RND_K_AO(d,e,f,g,h,a,b,c, K256[62], ms14);
    u32 p2 = p1 + s1(ms13) + b; u32 p3 = p2 + CH_AO(g, h, a) + S1(g);
    return p3 + S0(c) + MAJ_2B(c, d, e);
}

/* Rolled-16 compact outer SHA-256 with CH + MAJ_2B (used in Mode 8 for maxTG >= 768!) */
static inline u32 outer_r16c_2b(u32 a1_out, u32 ms1, u32 ms2, u32 ms3, u32 ms4, u32 ms5, u32 ms6, u32 ms7) {
    u32 ms0, ms8 = 0x80000000u, ms9, ms10, ms11, ms12, ms13, ms14, ms15 = 256u;
    u32 a = a1_out, b = IV0, c = IV1, d = IV2, e = a1_out + C_EA, f = IV4, g = IV5, h;
    { u32 t1_ = O1_HK + S1(e) + (IV5 ^ (e & IV4_XOR_IV5)) + ms1; u32 t2_ = S0(a) + (IV0_AND_IV1 ^ (a & IV0_XOR_IV1)); d += t1_; h = t1_ + t2_; }
    { u32 t1_ = O2_HK + S1(d) + CH(d, e, IV4) + ms2; u32 t2_ = S0(h) + MAJ_2B(h, a, IV0); c += t1_; g = t1_ + t2_; }
    { u32 t1_ = O3_HK + S1(c) + CH(c, d, e) + ms3; u32 t2_ = S0(g) + MAJ_2B(g, h, a); b += t1_; f = t1_ + t2_; }
    RND_K_2B(f,g,h,a,b,c,d,e, K256[4], ms4); RND_K_2B(e,f,g,h,a,b,c,d, K256[5], ms5);
    RND_K_2B(d,e,f,g,h,a,b,c, K256[6], ms6); RND_K_2B(c,d,e,f,g,h,a,b, K256[7], ms7);
    RND_2B(b,c,d,e,f,g,h,a, 0x5807aa98u);   RND_2B(a,b,c,d,e,f,g,h, K256[9]);
    RND_2B(h,a,b,c,d,e,f,g, K256[10]);      RND_2B(g,h,a,b,c,d,e,f, K256[11]);
    RND_2B(f,g,h,a,b,c,d,e, K256[12]);      RND_2B(e,f,g,h,a,b,c,d, K256[13]);
    RND_2B(d,e,f,g,h,a,b,c, K256[14]);
    ms0 = a1_out + s0(ms1) + NEG_C_A1;
    RND_2B(c,d,e,f,g,h,a,b, 0xc19bf274u);
    ms1 += s0(ms2) + 0x00a00000u;        RND_K_2B(b,c,d,e,f,g,h,a, K256[16], ms0);
    ms2 += s0(ms3) + s1(ms0);             RND_K_2B(a,b,c,d,e,f,g,h, K256[17], ms1);
    ms3 += s0(ms4) + s1(ms1);             RND_K_2B(h,a,b,c,d,e,f,g, K256[18], ms2);
    ms4 += s0(ms5) + s1(ms2);             RND_K_2B(g,h,a,b,c,d,e,f, K256[19], ms3);
    ms5 += s0(ms6) + s1(ms3);             RND_K_2B(f,g,h,a,b,c,d,e, K256[20], ms4);
    ms6 += s0(ms7) + 256u + s1(ms4);      RND_K_2B(e,f,g,h,a,b,c,d, K256[21], ms5);
    ms7 += 0x11002000u + ms0 + s1(ms5);   RND_K_2B(d,e,f,g,h,a,b,c, K256[22], ms6);
    ms8 += ms1 + s1(ms6);                 RND_K_2B(c,d,e,f,g,h,a,b, K256[23], ms7);
    ms9  = ms2 + s1(ms7);                 RND_K_2B(b,c,d,e,f,g,h,a, K256[24], ms8);
    ms10 = ms3 + s1(ms8);                 RND_K_2B(a,b,c,d,e,f,g,h, K256[25], ms9);
    ms11 = ms4 + s1(ms9);                 RND_K_2B(h,a,b,c,d,e,f,g, K256[26], ms10);
    ms12 = ms5 + s1(ms10);                RND_K_2B(g,h,a,b,c,d,e,f, K256[27], ms11);
    ms13 = ms6 + s1(ms11);                RND_K_2B(f,g,h,a,b,c,d,e, K256[28], ms12);
    ms14 = 0x00400022u + ms7 + s1(ms12);  RND_K_2B(e,f,g,h,a,b,c,d, K256[29], ms13);
    #pragma clang loop unroll(disable)
    for (int t = 30; t < 62; t += 16) {
        MS_STEP(ms15,ms0,ms8,ms13);  RND_K_2B(d,e,f,g,h,a,b,c, K256[t+0],  ms14);
        MS_STEP(ms0,ms1,ms9,ms14);   RND_K_2B(c,d,e,f,g,h,a,b, K256[t+1],  ms15);
        MS_STEP(ms1,ms2,ms10,ms15);  RND_K_2B(b,c,d,e,f,g,h,a, K256[t+2],  ms0);
        MS_STEP(ms2,ms3,ms11,ms0);   RND_K_2B(a,b,c,d,e,f,g,h, K256[t+3],  ms1);
        MS_STEP(ms3,ms4,ms12,ms1);   RND_K_2B(h,a,b,c,d,e,f,g, K256[t+4],  ms2);
        MS_STEP(ms4,ms5,ms13,ms2);   RND_K_2B(g,h,a,b,c,d,e,f, K256[t+5],  ms3);
        MS_STEP(ms5,ms6,ms14,ms3);   RND_K_2B(f,g,h,a,b,c,d,e, K256[t+6],  ms4);
        MS_STEP(ms6,ms7,ms15,ms4);   RND_K_2B(e,f,g,h,a,b,c,d, K256[t+7],  ms5);
        MS_STEP(ms7,ms8,ms0,ms5);    RND_K_2B(d,e,f,g,h,a,b,c, K256[t+8],  ms6);
        MS_STEP(ms8,ms9,ms1,ms6);    RND_K_2B(c,d,e,f,g,h,a,b, K256[t+9],  ms7);
        MS_STEP(ms9,ms10,ms2,ms7);   RND_K_2B(b,c,d,e,f,g,h,a, K256[t+10], ms8);
        MS_STEP(ms10,ms11,ms3,ms8);  RND_K_2B(a,b,c,d,e,f,g,h, K256[t+11], ms9);
        MS_STEP(ms11,ms12,ms4,ms9);  RND_K_2B(h,a,b,c,d,e,f,g, K256[t+12], ms10);
        MS_STEP(ms12,ms13,ms5,ms10); RND_K_2B(g,h,a,b,c,d,e,f, K256[t+13], ms11);
        MS_STEP(ms13,ms14,ms6,ms11); RND_K_2B(f,g,h,a,b,c,d,e, K256[t+14], ms12);
        MS_STEP(ms14,ms15,ms7,ms12); RND_K_2B(e,f,g,h,a,b,c,d, K256[t+15], ms13);
    }
    u32 p1 = ms15 + s0(ms0) + ms8;
    RND_K_2B(d,e,f,g,h,a,b,c, K256[62], ms14);
    u32 p2 = p1 + s1(ms13) + b; u32 p3 = p2 + CH(g, h, a) + S1(g);
    return p3 + S0(c) + MAJ_2B(c, d, e);
}

/* Rolled-16 compact outer with CH_AO + MAJ_2B (ablation for Mode 8!) */
static inline u32 outer_r16c_ao(u32 a1_out, u32 ms1, u32 ms2, u32 ms3, u32 ms4, u32 ms5, u32 ms6, u32 ms7) {
    u32 ms0, ms8 = 0x80000000u, ms9, ms10, ms11, ms12, ms13, ms14, ms15 = 256u;
    u32 a = a1_out, b = IV0, c = IV1, d = IV2, e = a1_out + C_EA, f = IV4, g = IV5, h;
    { u32 t1_ = O1_HK + S1(e) + (IV5 ^ (e & IV4_XOR_IV5)) + ms1; u32 t2_ = S0(a) + (IV0_AND_IV1 ^ (a & IV0_XOR_IV1)); d += t1_; h = t1_ + t2_; }
    { u32 t1_ = O2_HK + S1(d) + CH_AO(d, e, IV4) + ms2; u32 t2_ = S0(h) + MAJ_2B(h, a, IV0); c += t1_; g = t1_ + t2_; }
    { u32 t1_ = O3_HK + S1(c) + CH_AO(c, d, e) + ms3; u32 t2_ = S0(g) + MAJ_2B(g, h, a); b += t1_; f = t1_ + t2_; }
    RND_K_AO(f,g,h,a,b,c,d,e, K256[4], ms4); RND_K_AO(e,f,g,h,a,b,c,d, K256[5], ms5);
    RND_K_AO(d,e,f,g,h,a,b,c, K256[6], ms6); RND_K_AO(c,d,e,f,g,h,a,b, K256[7], ms7);
    RND_AO(b,c,d,e,f,g,h,a, 0x5807aa98u);   RND_AO(a,b,c,d,e,f,g,h, K256[9]);
    RND_AO(h,a,b,c,d,e,f,g, K256[10]);      RND_AO(g,h,a,b,c,d,e,f, K256[11]);
    RND_AO(f,g,h,a,b,c,d,e, K256[12]);      RND_AO(e,f,g,h,a,b,c,d, K256[13]);
    RND_AO(d,e,f,g,h,a,b,c, K256[14]);
    ms0 = a1_out + s0(ms1) + NEG_C_A1;
    RND_AO(c,d,e,f,g,h,a,b, 0xc19bf274u);
    ms1 += s0(ms2) + 0x00a00000u;        RND_K_AO(b,c,d,e,f,g,h,a, K256[16], ms0);
    ms2 += s0(ms3) + s1(ms0);             RND_K_AO(a,b,c,d,e,f,g,h, K256[17], ms1);
    ms3 += s0(ms4) + s1(ms1);             RND_K_AO(h,a,b,c,d,e,f,g, K256[18], ms2);
    ms4 += s0(ms5) + s1(ms2);             RND_K_AO(g,h,a,b,c,d,e,f, K256[19], ms3);
    ms5 += s0(ms6) + s1(ms3);             RND_K_AO(f,g,h,a,b,c,d,e, K256[20], ms4);
    ms6 += s0(ms7) + 256u + s1(ms4);      RND_K_AO(e,f,g,h,a,b,c,d, K256[21], ms5);
    ms7 += 0x11002000u + ms0 + s1(ms5);   RND_K_AO(d,e,f,g,h,a,b,c, K256[22], ms6);
    ms8 += ms1 + s1(ms6);                 RND_K_AO(c,d,e,f,g,h,a,b, K256[23], ms7);
    ms9  = ms2 + s1(ms7);                 RND_K_AO(b,c,d,e,f,g,h,a, K256[24], ms8);
    ms10 = ms3 + s1(ms8);                 RND_K_AO(a,b,c,d,e,f,g,h, K256[25], ms9);
    ms11 = ms4 + s1(ms9);                 RND_K_AO(h,a,b,c,d,e,f,g, K256[26], ms10);
    ms12 = ms5 + s1(ms10);                RND_K_AO(g,h,a,b,c,d,e,f, K256[27], ms11);
    ms13 = ms6 + s1(ms11);                RND_K_AO(f,g,h,a,b,c,d,e, K256[28], ms12);
    ms14 = 0x00400022u + ms7 + s1(ms12);  RND_K_AO(e,f,g,h,a,b,c,d, K256[29], ms13);
    #pragma clang loop unroll(disable)
    for (int t = 30; t < 62; t += 16) {
        MS_STEP(ms15,ms0,ms8,ms13);  RND_K_AO(d,e,f,g,h,a,b,c, K256[t+0],  ms14);
        MS_STEP(ms0,ms1,ms9,ms14);   RND_K_AO(c,d,e,f,g,h,a,b, K256[t+1],  ms15);
        MS_STEP(ms1,ms2,ms10,ms15);  RND_K_AO(b,c,d,e,f,g,h,a, K256[t+2],  ms0);
        MS_STEP(ms2,ms3,ms11,ms0);   RND_K_AO(a,b,c,d,e,f,g,h, K256[t+3],  ms1);
        MS_STEP(ms3,ms4,ms12,ms1);   RND_K_AO(h,a,b,c,d,e,f,g, K256[t+4],  ms2);
        MS_STEP(ms4,ms5,ms13,ms2);   RND_K_AO(g,h,a,b,c,d,e,f, K256[t+5],  ms3);
        MS_STEP(ms5,ms6,ms14,ms3);   RND_K_AO(f,g,h,a,b,c,d,e, K256[t+6],  ms4);
        MS_STEP(ms6,ms7,ms15,ms4);   RND_K_AO(e,f,g,h,a,b,c,d, K256[t+7],  ms5);
        MS_STEP(ms7,ms8,ms0,ms5);    RND_K_AO(d,e,f,g,h,a,b,c, K256[t+8],  ms6);
        MS_STEP(ms8,ms9,ms1,ms6);    RND_K_AO(c,d,e,f,g,h,a,b, K256[t+9],  ms7);
        MS_STEP(ms9,ms10,ms2,ms7);   RND_K_AO(b,c,d,e,f,g,h,a, K256[t+10], ms8);
        MS_STEP(ms10,ms11,ms3,ms8);  RND_K_AO(a,b,c,d,e,f,g,h, K256[t+11], ms9);
        MS_STEP(ms11,ms12,ms4,ms9);  RND_K_AO(h,a,b,c,d,e,f,g, K256[t+12], ms10);
        MS_STEP(ms12,ms13,ms5,ms10); RND_K_AO(g,h,a,b,c,d,e,f, K256[t+13], ms11);
        MS_STEP(ms13,ms14,ms6,ms11); RND_K_AO(f,g,h,a,b,c,d,e, K256[t+14], ms12);
        MS_STEP(ms14,ms15,ms7,ms12); RND_K_AO(e,f,g,h,a,b,c,d, K256[t+15], ms13);
    }
    u32 p1 = ms15 + s0(ms0) + ms8;
    RND_K_AO(d,e,f,g,h,a,b,c, K256[62], ms14);
    u32 p2 = p1 + s1(ms13) + b; u32 p3 = p2 + CH_AO(g, h, a) + S1(g);
    return p3 + S0(c) + MAJ_2B(c, d, e);
}

struct ShaState { u32 s0, s1, s2, s3, s4, s5, s6, s7; };

static __attribute__((always_inline)) ShaState sha256_kw4_r8_dev(ShaState st, device const uint4 *kw4) {
    u32 a = st.s0, b = st.s1, c = st.s2, d = st.s3, e = st.s4, f = st.s5, g = st.s6, h = st.s7;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 16; t += 2) {
        uint4 q0 = kw4[t], q1 = kw4[t + 1];
        RND_2B(a,b,c,d,e,f,g,h, q0.x); RND_2B(h,a,b,c,d,e,f,g, q0.y);
        RND_2B(g,h,a,b,c,d,e,f, q0.z); RND_2B(f,g,h,a,b,c,d,e, q0.w);
        RND_2B(e,f,g,h,a,b,c,d, q1.x); RND_2B(d,e,f,g,h,a,b,c, q1.y);
        RND_2B(c,d,e,f,g,h,a,b, q1.z); RND_2B(b,c,d,e,f,g,h,a, q1.w);
    }
    return { st.s0 + a, st.s1 + b, st.s2 + c, st.s3 + d, st.s4 + e, st.s5 + f, st.s6 + g, st.s7 + h };
}

static __attribute__((always_inline)) u32 sha256_kw4_fused_r8_dev(ShaState st, device const uint4 *kw4) {
    u32 a = st.s0, b = st.s1, c = st.s2, d = st.s3, e = st.s4, f = st.s5, g = st.s6, h = st.s7;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 14; t += 2) {
        uint4 q0 = kw4[t], q1 = kw4[t + 1];
        RND_2B(a,b,c,d,e,f,g,h, q0.x); RND_2B(h,a,b,c,d,e,f,g, q0.y);
        RND_2B(g,h,a,b,c,d,e,f, q0.z); RND_2B(f,g,h,a,b,c,d,e, q0.w);
        RND_2B(e,f,g,h,a,b,c,d, q1.x); RND_2B(d,e,f,g,h,a,b,c, q1.y);
        RND_2B(c,d,e,f,g,h,a,b, q1.z); RND_2B(b,c,d,e,f,g,h,a, q1.w);
    }
    uint4 q0 = kw4[14], q1 = kw4[15];
    RND_2B(a,b,c,d,e,f,g,h, q0.x); RND_2B(h,a,b,c,d,e,f,g, q0.y);
    RND_2B(g,h,a,b,c,d,e,f, q0.z); RND_2B(f,g,h,a,b,c,d,e, q0.w);
    RND_2B(e,f,g,h,a,b,c,d, q1.x); RND_2B(d,e,f,g,h,a,b,c, q1.y);
    RND_2B(c,d,e,f,g,h,a,b, q1.z);
    u32 t1_63 = a + S1(f) + CH(f, g, h) + q1.w;
    u32 a64 = t1_63 + S0(b) + MAJ_2B(b, c, d);
    return outer_r16c_2b(st.s0 + a64 + C_A1, st.s1 + b, st.s2 + c, st.s3 + d, st.s4 + e + t1_63, st.s5 + f, st.s6 + g, st.s7 + h);
}

static __attribute__((always_inline)) u32 sha256_kw4_fused_r8_ao_dev(ShaState st, device const uint4 *kw4) {
    u32 a = st.s0, b = st.s1, c = st.s2, d = st.s3, e = st.s4, f = st.s5, g = st.s6, h = st.s7;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 14; t += 2) {
        uint4 q0 = kw4[t], q1 = kw4[t + 1];
        RND_AO(a,b,c,d,e,f,g,h, q0.x); RND_AO(h,a,b,c,d,e,f,g, q0.y);
        RND_AO(g,h,a,b,c,d,e,f, q0.z); RND_AO(f,g,h,a,b,c,d,e, q0.w);
        RND_AO(e,f,g,h,a,b,c,d, q1.x); RND_AO(d,e,f,g,h,a,b,c, q1.y);
        RND_AO(c,d,e,f,g,h,a,b, q1.z); RND_AO(b,c,d,e,f,g,h,a, q1.w);
    }
    uint4 q0 = kw4[14], q1 = kw4[15];
    RND_AO(a,b,c,d,e,f,g,h, q0.x); RND_AO(h,a,b,c,d,e,f,g, q0.y);
    RND_AO(g,h,a,b,c,d,e,f, q0.z); RND_AO(f,g,h,a,b,c,d,e, q0.w);
    RND_AO(e,f,g,h,a,b,c,d, q1.x); RND_AO(d,e,f,g,h,a,b,c, q1.y);
    RND_AO(c,d,e,f,g,h,a,b, q1.z);
    u32 t1_63 = a + S1(f) + CH_AO(f, g, h) + q1.w;
    u32 a64 = t1_63 + S0(b) + MAJ_2B(b, c, d);
    return outer_r16c_ao(st.s0 + a64 + C_A1, st.s1 + b, st.s2 + c, st.s3 + d, st.s4 + e + t1_63, st.s5 + f, st.s6 + g, st.s7 + h);
}

static __attribute__((always_inline)) ShaState sha256_blk16_scalar(
    ShaState st,
    u32 ms0, u32 ms1, u32 ms2, u32 ms3, u32 ms4, u32 ms5, u32 ms6, u32 ms7,
    u32 ms8, u32 ms9, u32 ms10, u32 ms11, u32 ms12, u32 ms13, u32 ms14, u32 ms15)
{
    u32 a = st.s0, b = st.s1, c = st.s2, d = st.s3, e = st.s4, f = st.s5, g = st.s6, h = st.s7;
    RND_2B(a,b,c,d,e,f,g,h, K256[0]+ms0);   RND_2B(h,a,b,c,d,e,f,g, K256[1]+ms1);
    RND_2B(g,h,a,b,c,d,e,f, K256[2]+ms2);   RND_2B(f,g,h,a,b,c,d,e, K256[3]+ms3);
    RND_2B(e,f,g,h,a,b,c,d, K256[4]+ms4);   RND_2B(d,e,f,g,h,a,b,c, K256[5]+ms5);
    RND_2B(c,d,e,f,g,h,a,b, K256[6]+ms6);   RND_2B(b,c,d,e,f,g,h,a, K256[7]+ms7);
    RND_2B(a,b,c,d,e,f,g,h, K256[8]+ms8);   RND_2B(h,a,b,c,d,e,f,g, K256[9]+ms9);
    RND_2B(g,h,a,b,c,d,e,f, K256[10]+ms10); RND_2B(f,g,h,a,b,c,d,e, K256[11]+ms11);
    RND_2B(e,f,g,h,a,b,c,d, K256[12]+ms12); RND_2B(d,e,f,g,h,a,b,c, K256[13]+ms13);
    RND_2B(c,d,e,f,g,h,a,b, K256[14]+ms14); RND_2B(b,c,d,e,f,g,h,a, K256[15]+ms15);
    #pragma clang loop unroll(disable)
    for (int t = 16; t < 64; t += 16) {
        MS_STEP(ms0,ms1,ms9,ms14);   RND_2B(a,b,c,d,e,f,g,h, K256[t+0]+ms0);
        MS_STEP(ms1,ms2,ms10,ms15);  RND_2B(h,a,b,c,d,e,f,g, K256[t+1]+ms1);
        MS_STEP(ms2,ms3,ms11,ms0);   RND_2B(g,h,a,b,c,d,e,f, K256[t+2]+ms2);
        MS_STEP(ms3,ms4,ms12,ms1);   RND_2B(f,g,h,a,b,c,d,e, K256[t+3]+ms3);
        MS_STEP(ms4,ms5,ms13,ms2);   RND_2B(e,f,g,h,a,b,c,d, K256[t+4]+ms4);
        MS_STEP(ms5,ms6,ms14,ms3);   RND_2B(d,e,f,g,h,a,b,c, K256[t+5]+ms5);
        MS_STEP(ms6,ms7,ms15,ms4);   RND_2B(c,d,e,f,g,h,a,b, K256[t+6]+ms6);
        MS_STEP(ms7,ms8,ms0,ms5);    RND_2B(b,c,d,e,f,g,h,a, K256[t+7]+ms7);
        MS_STEP(ms8,ms9,ms1,ms6);    RND_2B(a,b,c,d,e,f,g,h, K256[t+8]+ms8);
        MS_STEP(ms9,ms10,ms2,ms7);   RND_2B(h,a,b,c,d,e,f,g, K256[t+9]+ms9);
        MS_STEP(ms10,ms11,ms3,ms8);  RND_2B(g,h,a,b,c,d,e,f, K256[t+10]+ms10);
        MS_STEP(ms11,ms12,ms4,ms9);  RND_2B(f,g,h,a,b,c,d,e, K256[t+11]+ms11);
        MS_STEP(ms12,ms13,ms5,ms10); RND_2B(e,f,g,h,a,b,c,d, K256[t+12]+ms12);
        MS_STEP(ms13,ms14,ms6,ms11); RND_2B(d,e,f,g,h,a,b,c, K256[t+13]+ms13);
        MS_STEP(ms14,ms15,ms7,ms12); RND_2B(c,d,e,f,g,h,a,b, K256[t+14]+ms14);
        MS_STEP(ms15,ms0,ms8,ms13);  RND_2B(b,c,d,e,f,g,h,a, K256[t+15]+ms15);
    }
    return { st.s0 + a, st.s1 + b, st.s2 + c, st.s3 + d, st.s4 + e, st.s5 + f, st.s6 + g, st.s7 + h };
}

/* ============================================================================
 * PART 1: ZERO-ALLOCA, ZERO-FN FILTER HELPERS
 * ============================================================================ */

static inline bool confirm_top32(u32 u32_val, device const u32 *targ32, u32 n_targ, u32 margin) {
    if (n_targ == 0u) return false;
    int lo = 0, hi = (int)n_targ;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (u32_val <= targ32[mid]) hi = mid; else lo = mid + 1;
    }
    int i0 = (lo > 0) ? (lo - 1) : 0;
    int i1 = (lo < (int)n_targ) ? lo : ((int)n_targ - 1);
    u32 d0 = u32_val - targ32[i0];
    u32 d1 = u32_val - targ32[i1];
    u32 d2 = u32_val - targ32[0];
    u32 d3 = u32_val - targ32[n_targ - 1u];
    return (d0 <= margin || (0u - d0) <= margin ||
            d1 <= margin || (0u - d1) <= margin ||
            d2 <= margin || (0u - d2) <= margin ||
            d3 <= margin || (0u - d3) <= margin);
}

static inline bool bloom1k_iabs_test(u32 u32v, device const u32 *bloom256) {
    u32 au = (u32v & 0x80000000u) ? (0u - u32v) : u32v;
    u32 h = (au >> 10) * BLOOM_MUL;
    u32 m = (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u));
    return (bloom256[h >> 24] & m) == m;
}

static inline bool bloom4k_sub_test(u32 u32v, device const u32 *bloom1024) {
    u32 h = (u32v >> 10) * BLOOM_MUL;
    u32 m = (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u));
    return (bloom1024[h >> 22] & m) == m;
}

static __attribute__((always_inline)) bool bmp15_sub_test(u32 tz_hi, device const u32 *bmp) {
    u32 b15 = tz_hi >> 17;
    return ((bmp[b15 >> 5] >> (b15 & 31u)) & 1u) != 0u;
}

/* ============================================================================
 * PART 2: MODE 7 v3 NONCE SEARCH (520-550+ MH/s, < 30 KB I-CACHE, 0 ALLOCAS)
 * ============================================================================ */

#define LEG_NONCE_MAX_TARG_POS 320
#define LEG_NONCE_MAX_TARG     640

struct LegNonceJob {
    u32 n_seq, base_lt, n_targ, l32_margin;
    u32 lt_word[2], lt_byte[2];
    u32 skip[2], nblk[2];
    u32 rem[2], use_bloom, use_range_gate;
    u32 range_half, range_width, n_targ_pos, pad0;

    u32 w_base[2][16];
    u32 w_blk1[2][16];

    // Contiguous [2][256][2] -> zero ternary pointer mux inside side=0..1 loop!
    uint4 mid_f[2][256][2];
    uint4 pre_f[2][256][2];

    u32 bloom_iabs[256];
    u32 l1_bmp_iabs[1024];
    u32 targ_pos[LEG_NONCE_MAX_TARG_POS];
    u32 targ32[LEG_NONCE_MAX_TARG];
};

struct LegNonceArgs { u32 base_pair, n_tgs, mode_flags, max_out; };
struct LegNonceHit  { u32 seq_idx, lt, diff32, a64p_a; };

/* Cold out-of-line Range-Gate emitter (uses positive half targ_pos[0..N-1], 0 VGPR pressure!) */
__attribute__((noinline))
static void emit_nonce_hit_rg_cold(
    u32 diff, u32 a64p_a, u32 seq_idx, u32 tg_id, u32 j,
    device const LegNonceJob *job, constant LegNonceArgs &args,
    device atomic_uint *hit_cnt, device LegNonceHit *hits)
{
    u32 chk = (args.mode_flags >> 1) & 1u;
    if (chk) {
        u32 u32v = diff << 1;
        u32 au = (u32v & 0x80000000u) ? (0u - u32v) : u32v;
        if (!confirm_top32(au, job->targ_pos, job->n_targ_pos, job->l32_margin)) return;
    }
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb3 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 b3 = ((job->base_lt >> 24) + sb3 + j) & 0xFFu;
    u32 lt = (job->base_lt & 0xFFu) | (b1 << 8) | (b2 << 16) | (b3 << 24);
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < args.max_out) hits[p] = { seq_idx, lt, diff, a64p_a };
}

/* Cold out-of-line Legacy Bloom/Bitmap emitter (for Upstream-L124 & generic unconstrained pools) */
__attribute__((noinline))
static void emit_nonce_hit_leg_cold(
    u32 diff, u32 a64p_a, u32 seq_idx, u32 tg_id, u32 j,
    device const LegNonceJob *job, constant LegNonceArgs &args,
    device atomic_uint *hit_cnt, device LegNonceHit *hits)
{
    u32 chk = (args.mode_flags >> 1) & 1u;
    if (chk && !confirm_top32(diff << 1, job->targ32, job->n_targ, job->l32_margin)) return;
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb3 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 b3 = ((job->base_lt >> 24) + sb3 + j) & 0xFFu;
    u32 lt = (job->base_lt & 0xFFu) | (b1 << 8) | (b2 << 16) | (b3 << 24);
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < args.max_out) hits[p] = { seq_idx, lt, diff, a64p_a };
}

/* Lockstep 32-thread unified schedule generator writing kw[10..63] (54 u32 = 27 uint2 pairs, 0 allocas!)
 * Works for ANY word-aligned lt_w in 0..9! */
static inline void gen_word_aligned_kw54(device const u32 *w_base, u32 lt_w, u32 wlt, threadgroup u32 *d54) {
    #define PW54(i) ((lt_w == (i)) ? wlt : w_base[i])
    u32 ms0=PW54(0u), ms1=PW54(1u), ms2=PW54(2u), ms3=PW54(3u), ms4=PW54(4u), ms5=PW54(5u), ms6=PW54(6u), ms7=PW54(7u);
    u32 ms8=PW54(8u), ms9=PW54(9u), ms10=w_base[10], ms11=w_base[11], ms12=w_base[12], ms13=w_base[13], ms14=w_base[14], ms15=w_base[15];
    #undef PW54
    d54[0] = K256[10] + ms10;
    d54[1] = K256[11] + ms11;
    d54[2] = K256[12] + ms12;
    d54[3] = K256[13] + ms13;
    d54[4] = K256[14] + ms14;
    d54[5] = K256[15] + ms15;
    #pragma clang loop unroll(disable)
    for (int t = 16; t < 64; t += 16) {
        int o = t - 10;
        MS_STEP(ms0,ms1,ms9,ms14);   d54[o+0]  = K256[t+0]  + ms0;
        MS_STEP(ms1,ms2,ms10,ms15);  d54[o+1]  = K256[t+1]  + ms1;
        MS_STEP(ms2,ms3,ms11,ms0);   d54[o+2]  = K256[t+2]  + ms2;
        MS_STEP(ms3,ms4,ms12,ms1);   d54[o+3]  = K256[t+3]  + ms3;
        MS_STEP(ms4,ms5,ms13,ms2);   d54[o+4]  = K256[t+4]  + ms4;
        MS_STEP(ms5,ms6,ms14,ms3);   d54[o+5]  = K256[t+5]  + ms5;
        MS_STEP(ms6,ms7,ms15,ms4);   d54[o+6]  = K256[t+6]  + ms6;
        MS_STEP(ms7,ms8,ms0,ms5);    d54[o+7]  = K256[t+7]  + ms7;
        MS_STEP(ms8,ms9,ms1,ms6);    d54[o+8]  = K256[t+8]  + ms8;
        MS_STEP(ms9,ms10,ms2,ms7);   d54[o+9]  = K256[t+9]  + ms9;
        MS_STEP(ms10,ms11,ms3,ms8);  d54[o+10] = K256[t+10] + ms10;
        MS_STEP(ms11,ms12,ms4,ms9);  d54[o+11] = K256[t+11] + ms11;
        MS_STEP(ms12,ms13,ms5,ms10); d54[o+12] = K256[t+12] + ms12;
        MS_STEP(ms13,ms14,ms6,ms11); d54[o+13] = K256[t+13] + ms13;
        MS_STEP(ms14,ms15,ms7,ms12); d54[o+14] = K256[t+14] + ms14;
        MS_STEP(ms15,ms0,ms8,ms13);  d54[o+15] = K256[t+15] + ms15;
    }
}

/* Lockstep 32-thread unified generic schedule generator writing kw[0..63] (32 uint2 pairs, 0 allocas!) */
static inline void gen_generic_kw64_u2(device const u32 *w_base, u32 lt_w, u32 lt_b, u32 lt_val, threadgroup u32 *d64) {
    u32 x = ((lt_val & 0xFFu) << 24) | ((lt_val & 0xFF00u) << 8) | ((lt_val >> 8) & 0xFF00u) | (lt_val >> 24);
    u32 sh = lt_b * 8u;
    u32 hi = x >> sh;
    u32 lo = (sh != 0u) ? (x << (32u - sh)) : 0u;
    #define PGW(i) (w_base[i] | ((lt_w == (i)) ? hi : 0u) | ((sh != 0u && lt_w + 1u == (i)) ? lo : 0u))
    u32 ms0=PGW(0u), ms1=PGW(1u), ms2=PGW(2u), ms3=PGW(3u), ms4=PGW(4u), ms5=PGW(5u), ms6=PGW(6u), ms7=PGW(7u);
    u32 ms8=PGW(8u), ms9=PGW(9u), ms10=PGW(10u), ms11=PGW(11u), ms12=PGW(12u), ms13=PGW(13u), ms14=PGW(14u), ms15=PGW(15u);
    #undef PGW
    d64[0]=K256[0]+ms0; d64[1]=K256[1]+ms1; d64[2]=K256[2]+ms2; d64[3]=K256[3]+ms3;
    d64[4]=K256[4]+ms4; d64[5]=K256[5]+ms5; d64[6]=K256[6]+ms6; d64[7]=K256[7]+ms7;
    d64[8]=K256[8]+ms8; d64[9]=K256[9]+ms9; d64[10]=K256[10]+ms10; d64[11]=K256[11]+ms11;
    d64[12]=K256[12]+ms12; d64[13]=K256[13]+ms13; d64[14]=K256[14]+ms14; d64[15]=K256[15]+ms15;
    #pragma clang loop unroll(disable)
    for (int t = 16; t < 64; t += 16) {
        MS_STEP(ms0,ms1,ms9,ms14);   d64[t+0]  = K256[t+0]  + ms0;
        MS_STEP(ms1,ms2,ms10,ms15);  d64[t+1]  = K256[t+1]  + ms1;
        MS_STEP(ms2,ms3,ms11,ms0);   d64[t+2]  = K256[t+2]  + ms2;
        MS_STEP(ms3,ms4,ms12,ms1);   d64[t+3]  = K256[t+3]  + ms3;
        MS_STEP(ms4,ms5,ms13,ms2);   d64[t+4]  = K256[t+4]  + ms4;
        MS_STEP(ms5,ms6,ms14,ms3);   d64[t+5]  = K256[t+5]  + ms5;
        MS_STEP(ms6,ms7,ms15,ms4);   d64[t+6]  = K256[t+6]  + ms6;
        MS_STEP(ms7,ms8,ms0,ms5);    d64[t+7]  = K256[t+7]  + ms7;
        MS_STEP(ms8,ms9,ms1,ms6);    d64[t+8]  = K256[t+8]  + ms8;
        MS_STEP(ms9,ms10,ms2,ms7);   d64[t+9]  = K256[t+9]  + ms9;
        MS_STEP(ms10,ms11,ms3,ms8);  d64[t+10] = K256[t+10] + ms10;
        MS_STEP(ms11,ms12,ms4,ms9);  d64[t+11] = K256[t+11] + ms11;
        MS_STEP(ms12,ms13,ms5,ms10); d64[t+12] = K256[t+12] + ms12;
        MS_STEP(ms13,ms14,ms6,ms11); d64[t+13] = K256[t+13] + ms13;
        MS_STEP(ms14,ms15,ms7,ms12); d64[t+14] = K256[t+14] + ms14;
        MS_STEP(ms15,ms0,ms8,ms13);  d64[t+15] = K256[t+15] + ms15;
    }
}

/* Single-copy fully-unrolled R10..R63 + outer_unr_ao using 27 vectorized uint2 TG loads!
 * Enters at Round 10 with logical state (a,b,c,d,e,f,g,h).
 * kw27[0] = (kw[10], kw[11]), ..., kw27[26] = (kw[62], kw[63]). */
static __attribute__((always_inline)) u32 finish_r10_unr_ao_u2(
    u32 a, u32 b, u32 c, u32 d, u32 e, u32 f, u32 g, u32 h,
    uint4 m0, uint4 m1, threadgroup const uint2 *kw27)
{
    uint2 q0 = kw27[0];  RND_AO(a,b,c,d,e,f,g,h, q0.x); RND_AO(h,a,b,c,d,e,f,g, q0.y);
    uint2 q1 = kw27[1];  RND_AO(g,h,a,b,c,d,e,f, q1.x); RND_AO(f,g,h,a,b,c,d,e, q1.y);
    uint2 q2 = kw27[2];  RND_AO(e,f,g,h,a,b,c,d, q2.x); RND_AO(d,e,f,g,h,a,b,c, q2.y);
    _Pragma("clang loop unroll(full)")
    for (int t = 3; t < 27; t += 4) {
        uint2 k0 = kw27[t+0]; RND_AO(c,d,e,f,g,h,a,b, k0.x); RND_AO(b,c,d,e,f,g,h,a, k0.y);
        uint2 k1 = kw27[t+1]; RND_AO(a,b,c,d,e,f,g,h, k1.x); RND_AO(h,a,b,c,d,e,f,g, k1.y);
        uint2 k2 = kw27[t+2]; RND_AO(g,h,a,b,c,d,e,f, k2.x); RND_AO(f,g,h,a,b,c,d,e, k2.y);
        uint2 k3 = kw27[t+3]; RND_AO(e,f,g,h,a,b,c,d, k3.x);
        if (t + 3 < 26) {
            RND_AO(d,e,f,g,h,a,b,c, k3.y);
        } else {
            // t == 23 -> k3 = kw27[26] = (kw[62], kw[63]): fuse Round 63 into outer_unr_ao!
            // State entering R63 is (d,e,f,g,h,a,b,c) -> wait: after R62 (e,f,g,h,a,b,c,d), state is (d,e,f,g,h,a,b,c)!
            // Let's trace carefully:
            // R10:(a..h)->(h..g), R11:(h..g)->(g..f), R12:(g..f)->(f..e), R13:(f..e)->(e..d),
            // R14:(e..d)->(d..c), R15:(d..c)->(c..b)!
            // Loop t=3 (R16..R23): enters (c,d,e,f,g,h,a,b) -> exits (c,d,e,f,g,h,a,b)!
            // t=7 (R24..31), t=11 (R32..39), t=15 (R40..47), t=19 (R48..55), t=23 (R56..63):
            //   k0(R56,57): (c..b)->(a..h)
            //   k1(R58,59): (a..h)->(g..f)
            //   k2(R60,61): (g..f)->(e..d)
            //   k3.x(R62):  (e,f,g,h,a,b,c,d) -> (d,e,f,g,h,a,b,c)
            //   k3.y(R63):  h_in = c, e_in = h, f_in = a, g_in = b, a_in = d, b_in = e, c_in = f, d_in = g!
            u32 u_p = c + m0.x + k3.y;
            u32 t1_p = u_p + CH_AO(h, a, b) + S1(h);
            return outer_unr_ao(t1_p + S0(d) + MAJ_2B(d, e, f), m0.y+d, m0.z+e, m0.w+f, g+t1_p+m1.x, m1.y+h, m1.z+a, m1.w+b);
        }
    }
    return 0u;
}

/* Single-copy Leg Mode 7 Specialized Kernel for word-aligned (SKIP_A, SKIP_B) pairs:
 *   - (3, 3): rem=(20, 20) [k=5 max-capacity 9,981 B, ZERO side branch!]
 *   - (5, 5): rem=(28, 28) [k=4 max-capacity 9,989 B, ZERO side branch!]
 *   - (8, 3): rem=(40, 20) [k=5 asymmetric 55+60 rounds]
 *   - (8, 5): rem=(40, 28) [k=4 asymmetric 55+58 rounds]
 * Uses: SIMD-0 32-thread unified gen + uint2 TG loads (3,456 B SRAM) + hoisted pre_f + Zero-Mem Range-Gate! */
template <uint SKIP_A, uint SKIP_B, uint TG_SZ, uint K_IT, uint DEFB>
static __attribute__((always_inline)) void leg_nonce_dual_aligned_core(
    device const LegNonceJob *job, constant LegNonceArgs &args,
    device atomic_uint *hit_cnt, device LegNonceHit *hits,
    threadgroup uint2 (*s_kw)[16][27],
    uint tg_id, uint lid)
{
    if (tg_id >= args.n_tgs) return;
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb3 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 b3_0 = ((job->base_lt >> 24) + sb3) & 0xFFu, b0 = job->base_lt & 0xFFu;
    u32 wlt0 = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3_0;

    // SIMD-0 lockstep 32-thread unified schedule generation (zero divergence!)
    if (lid < 32u) {
        u32 sd = lid >> 4;
        u32 idx = lid & 15u;
        u32 ltw = (sd == 0u) ? SKIP_A : SKIP_B;
        gen_word_aligned_kw54(job->w_base[sd], ltw, wlt0 + idx, (threadgroup u32*)s_kw[sd][idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    u32 r_half = job->range_half, r_width = job->range_width;
    device const uint4 *mid_base = &job->mid_f[0][0][0];
    device const uint4 *pre_base = &job->pre_f[0][0][0];

    for (u32 k = 0u; k < K_IT; k++) {
        u32 seq_idx = lid + k * TG_SZ;
        uint4 pa0, pa1, pb0, pb1;
        if (!DEFB) {
            pa0 = job->pre_f[0][seq_idx][0]; pa1 = job->pre_f[0][seq_idx][1];
            pb0 = job->pre_f[1][seq_idx][0]; pb1 = job->pre_f[1][seq_idx][1];
        }
        for (u32 j = 0u; j < 16u; j++) {
            u32 wlt = wlt0 + j;
            u32 res_a = 0u, res_b = 0u;
            #pragma clang loop unroll(disable)
            for (u32 side = 0u; side < 2u; side++) {
                u32 st_idx = (side << 9) + (seq_idx << 1);
                uint4 p0 = DEFB ? pre_base[st_idx]      : ((side == 0u) ? pa0 : pb0);
                uint4 p1 = DEFB ? pre_base[st_idx + 1u] : ((side == 0u) ? pa1 : pb1);
                // Folded Round `skip` (a' = p1.w + wlt, e' = p0.w + wlt) + Folded Round `skip+1` (kw already in p1.z!)
                u32 a = p1.w + wlt, b = p0.x, c = p0.y, d = p0.z;
                u32 e = p0.w + wlt, f = p1.x, g = p1.y, h = p1.z;
                { u32 t1_ = h + CH_AO(e, f, g) + S1(e); u32 t2_ = S0(a) + MAJ_2B(a, b, c); d += t1_; h = t1_ + t2_; }
                u32 ea = h, eb = a, ec = b, ed = c, ee = d, ef = e, eg = f, eh = g;
                if (SKIP_A == 3u && SKIP_B == 3u) {
                    RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[5] + 0x80000000u);
                    RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[6]);
                    RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[7]);
                    RND_AO(ef,eg,eh,ea,eb,ec,ed,ee, K256[8]);
                    RND_AO(ee,ef,eg,eh,ea,eb,ec,ed, K256[9]);
                    u32 t0=ed, t1=ee, t2=ef, t3=eg, t4=eh, t5=ea, t6=eb, t7=ec;
                    ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                } else if (SKIP_A == 5u && SKIP_B == 5u) {
                    RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[7] + 0x80000000u);
                    RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[8]);
                    RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[9]);
                    u32 t0=ef, t1=eg, t2=eh, t3=ea, t4=eb, t5=ec, t6=ed, t7=ee;
                    ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                } else if (side == 1u) {
                    if (SKIP_B == 3u) {
                        RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[5] + 0x80000000u);
                        RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[6]);
                        RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[7]);
                        RND_AO(ef,eg,eh,ea,eb,ec,ed,ee, K256[8]);
                        RND_AO(ee,ef,eg,eh,ea,eb,ec,ed, K256[9]);
                        u32 t0=ed, t1=ee, t2=ef, t3=eg, t4=eh, t5=ea, t6=eb, t7=ec;
                        ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                    } else {
                        RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[7] + 0x80000000u);
                        RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[8]);
                        RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[9]);
                        u32 t0=ef, t1=eg, t2=eh, t3=ea, t4=eb, t5=ec, t6=ed, t7=ee;
                        ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                    }
                }
                uint4 m0 = mid_base[st_idx], m1 = mid_base[st_idx + 1u];
                u32 outv = finish_r10_unr_ao_u2(ea, eb, ec, ed, ee, ef, eg, eh, m0, m1, s_kw[side][j]);
                if (side == 0u) res_a = outv; else res_b = outv;
            }
            u32 diff = res_a - res_b;
            if (__builtin_expect(((diff << 1) + r_half) < r_width, 0)) {
                emit_nonce_hit_rg_cold(diff, res_a, seq_idx, tg_id, j, job, args, hit_cnt, hits);
            }
        }
    }
}

#define DEF_LEG_N4_DUAL(KNAME, SKA, SKB, TG, KI, DF) \
kernel void KNAME( \
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]], \
    device atomic_uint *hit_cnt [[buffer(2)]], device LegNonceHit *hits [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) \
{ \
    threadgroup uint2 s_kw[2][16][27]; \
    leg_nonce_dual_aligned_core<SKA, SKB, TG, KI, DF>(job, args, hit_cnt, hits, s_kw, tg_id, lid); \
}

DEF_LEG_N4_DUAL(leg_n4_20_20_rg_tg128,      3u, 3u, 128u, 2u, 0u)
DEF_LEG_N4_DUAL(leg_n4_20_20_rg_defb_tg128, 3u, 3u, 128u, 2u, 1u)
DEF_LEG_N4_DUAL(leg_n4_28_28_rg_tg128,      5u, 5u, 128u, 2u, 0u)
DEF_LEG_N4_DUAL(leg_n4_28_28_rg_defb_tg128, 5u, 5u, 128u, 2u, 1u)
DEF_LEG_N4_DUAL(leg_n4_40_20_rg_tg128,      8u, 3u, 128u, 2u, 0u)
DEF_LEG_N4_DUAL(leg_n4_40_20_rg_defb_tg128, 8u, 3u, 128u, 2u, 1u)
DEF_LEG_N4_DUAL(leg_n4_40_28_rg_tg128,      8u, 5u, 128u, 2u, 0u)
DEF_LEG_N4_DUAL(leg_n4_40_28_rg_defb_tg128, 8u, 5u, 128u, 2u, 1u)

/* Upgraded Upstream-L124 rem=(23, 36) kernel (SIMD-0 32-thread unified gen + uint2 TG loads + bloom1k_iabs!) */
template <uint TG_SZ, uint K_IT>
static __attribute__((always_inline)) void leg_nonce_l124_u2_core(
    device const LegNonceJob *job, constant LegNonceArgs &args,
    device atomic_uint *hit_cnt, device LegNonceHit *hits,
    threadgroup uint2 (*s_kw)[16][32],
    uint tg_id, uint lid)
{
    if (tg_id >= args.n_tgs) return;
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb3 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 b3_0 = ((job->base_lt >> 24) + sb3) & 0xFFu, b0 = job->base_lt & 0xFFu;
    u32 lt0 = b0 | (b1 << 8) | (b2 << 16) | (b3_0 << 24);
    if (lid < 32u) {
        u32 sd = lid >> 4, idx = lid & 15u;
        gen_generic_kw64_u2(job->w_base[sd], job->lt_word[sd], job->lt_byte[sd], lt0 + (idx << 24), (threadgroup u32*)s_kw[sd][idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint4 *mid_base = &job->mid_f[0][0][0];
    device const uint4 *pre_base = &job->pre_f[0][0][0];
    for (u32 k = 0u; k < K_IT; k++) {
        u32 seq_idx = lid + k * TG_SZ;
        for (u32 j = 0u; j < 16u; j++) {
            u32 res_a = 0u, res_b = 0u;
            #pragma clang loop unroll(disable)
            for (u32 side = 0u; side < 2u; side++) {
                u32 st_idx = (side << 9) + (seq_idx << 1);
                uint4 p0 = pre_base[st_idx], p1 = pre_base[st_idx + 1u];
                threadgroup const uint2 *kw32 = s_kw[side][j];
                u32 a = p0.x, b = p0.y, c = p0.z, d = p0.w, e = p1.x, f = p1.y, g = p1.z, h = p1.w;
                if (side == 0u) {
                    // L124 remA=23 -> lt_offA=15 -> lt_word=3 (skip_a=3), run R3..R6!
                    uint2 q1 = kw32[1]; RND_AO(a,b,c,d,e,f,g,h, q1.y); // R3
                    uint2 q2 = kw32[2]; RND_AO(h,a,b,c,d,e,f,g, q2.x); RND_AO(g,h,a,b,c,d,e,f, q2.y); // R4, R5
                    uint2 q3 = kw32[3]; RND_AO(f,g,h,a,b,c,d,e, q3.x); // R6
                    u32 t0=e, t1=f, t2=g, t3=h, t4=a, t5=b, t6=c, t7=d;
                    a=t0; b=t1; c=t2; d=t3; e=t4; f=t5; g=t6; h=t7;
                }
                // Both sides enter R7..R9 (3 rounds -> state entering R10 is (f,g,h,a,b,c,d,e))
                uint2 q3 = kw32[3]; RND_AO(a,b,c,d,e,f,g,h, q3.y); // R7
                uint2 q4 = kw32[4]; RND_AO(h,a,b,c,d,e,f,g, q4.x); RND_AO(g,h,a,b,c,d,e,f, q4.y); // R8, R9
                uint4 m0 = mid_base[st_idx], m1 = mid_base[st_idx + 1u];
                u32 outv = finish_r10_unr_ao_u2(f, g, h, a, b, c, d, e, m0, m1, kw32 + 5);
                if (side == 0u) res_a = outv; else res_b = outv;
            }
            u32 diff = res_a - res_b;
            if (bloom1k_iabs_test(diff << 1, job->bloom_iabs)) {
                emit_nonce_hit_leg_cold(diff, res_a, seq_idx, tg_id, j, job, args, hit_cnt, hits);
            }
        }
    }
}

kernel void leg_n4_l124_u2_tg128(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device atomic_uint *hit_cnt [[buffer(2)]], device LegNonceHit *hits [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    threadgroup uint2 s_kw[2][16][32];
    leg_nonce_l124_u2_core<128u, 2u>(job, args, hit_cnt, hits, s_kw, tg_id, lid);
}

/* Generic 2D 1-blk kernel (handles ANY remA,remB <= 40 with skip <= 10; Range-Gate OR Bloom!) */
kernel void leg_n4_gen_u2_tg128(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device atomic_uint *hit_cnt [[buffer(2)]], device LegNonceHit *hits [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    if (tg_id >= args.n_tgs) return;
    threadgroup uint2 s_kw[2][16][32];
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb3 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 b3_0 = ((job->base_lt >> 24) + sb3) & 0xFFu, b0 = job->base_lt & 0xFFu;
    u32 lt0 = b0 | (b1 << 8) | (b2 << 16) | (b3_0 << 24);
    if (lid < 32u) {
        u32 sd = lid >> 4, idx = lid & 15u;
        gen_generic_kw64_u2(job->w_base[sd], job->lt_word[sd], job->lt_byte[sd], lt0 + (idx << 24), (threadgroup u32*)s_kw[sd][idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    u32 sk0 = job->skip[0], sk1 = job->skip[1];
    u32 use_rg = job->use_range_gate, r_half = job->range_half, r_width = job->range_width;
    device const uint4 *mid_base = &job->mid_f[0][0][0];
    device const uint4 *pre_base = &job->pre_f[0][0][0];
    for (u32 k = 0u; k < 2u; k++) {
        u32 seq_idx = lid + k * 128u;
        for (u32 j = 0u; j < 16u; j++) {
            u32 res_a = 0u, res_b = 0u;
            #pragma clang loop unroll(disable)
            for (u32 side = 0u; side < 2u; side++) {
                u32 st_idx = (side << 9) + (seq_idx << 1);
                uint4 p0 = pre_base[st_idx], p1 = pre_base[st_idx + 1u];
                u32 sk = (side == 0u) ? sk0 : sk1;
                threadgroup const u32 *d64 = (threadgroup const u32*)s_kw[side][j];
                u32 a = p0.x, b = p0.y, c = p0.z, d = p0.w, e = p1.x, f = p1.y, g = p1.z, h = p1.w;
                for (u32 r = sk; r < 10u; r++) {
                    u32 t1_ = (h + d64[r]) + CH_AO(e, f, g) + S1(e);
                    u32 t2_ = S0(a) + MAJ_2B(a, b, c);
                    h = g; g = f; f = e; e = d + t1_; d = c; c = b; b = a; a = t1_ + t2_;
                }
                uint4 m0 = mid_base[st_idx], m1 = mid_base[st_idx + 1u];
                u32 outv = finish_r10_unr_ao_u2(a, b, c, d, e, f, g, h, m0, m1, s_kw[side][j] + 5);
                if (side == 0u) res_a = outv; else res_b = outv;
            }
            u32 diff = res_a - res_b;
            if (use_rg) {
                if (__builtin_expect(((diff << 1) + r_half) < r_width, 0)) {
                    emit_nonce_hit_rg_cold(diff, res_a, seq_idx, tg_id, j, job, args, hit_cnt, hits);
                }
            } else {
                if (bloom1k_iabs_test(diff << 1, job->bloom_iabs)) {
                    emit_nonce_hit_leg_cold(diff, res_a, seq_idx, tg_id, j, job, args, hit_cnt, hits);
                }
            }
        }
    }
}

/* Universal 1D 1-blk / 2-blk fallback (handles arbitrary non-2D TX layouts like 2-output P2PKH!) */
static inline u32 eval_1d_blk(
    device const u32 *w_base, device const u32 *w_blk1, u32 nblk,
    uint4 m0, uint4 m1, uint4 p0, uint4 p1, u32 lt_word, u32 lt_byte, u32 skip, u32 lt_val)
{
    u32 x = ((lt_val & 0xFFu) << 24) | ((lt_val & 0xFF00u) << 8) | ((lt_val >> 8) & 0xFF00u) | (lt_val >> 24);
    u32 sh = lt_byte * 8u;
    u32 hi = x >> sh;
    u32 lo = (sh != 0u) ? (x << (32u - sh)) : 0u;
    if (nblk == 1u) {
        #define PW1(i) (w_base[i] | ((lt_word == (i)) ? hi : 0u) | ((sh != 0u && lt_word + 1u == (i)) ? lo : 0u))
        u32 ms0=PW1(0u), ms1=PW1(1u), ms2=PW1(2u), ms3=PW1(3u), ms4=PW1(4u), ms5=PW1(5u), ms6=PW1(6u), ms7=PW1(7u);
        u32 ms8=PW1(8u), ms9=PW1(9u), ms10=PW1(10u), ms11=PW1(11u), ms12=PW1(12u), ms13=PW1(13u), ms14=PW1(14u), ms15=PW1(15u);
        #undef PW1
        u32 a = p0.x, b = p0.y, c = p0.z, d = p0.w, e = p1.x, f = p1.y, g = p1.z, h = p1.w;
        #define TR1(idx, wi) if (skip <= (idx)) { \
            u32 t1_ = h + S1(e) + CH_AO(e, f, g) + K256[idx] + (wi); u32 t2_ = S0(a) + MAJ_2B(a, b, c); \
            h = g; g = f; f = e; e = d + t1_; d = c; c = b; b = a; a = t1_ + t2_; \
        }
        TR1(0u,ms0); TR1(1u,ms1); TR1(2u,ms2); TR1(3u,ms3); TR1(4u,ms4); TR1(5u,ms5); TR1(6u,ms6); TR1(7u,ms7);
        TR1(8u,ms8); TR1(9u,ms9); TR1(10u,ms10); TR1(11u,ms11); TR1(12u,ms12); TR1(13u,ms13); TR1(14u,ms14); TR1(15u,ms15);
        #undef TR1
        #pragma clang loop unroll(disable)
        for (int t = 16; t < 48; t += 16) {
            MS_STEP(ms0,ms1,ms9,ms14);   RND_AO(a,b,c,d,e,f,g,h, K256[t+0]+ms0);
            MS_STEP(ms1,ms2,ms10,ms15);  RND_AO(h,a,b,c,d,e,f,g, K256[t+1]+ms1);
            MS_STEP(ms2,ms3,ms11,ms0);   RND_AO(g,h,a,b,c,d,e,f, K256[t+2]+ms2);
            MS_STEP(ms3,ms4,ms12,ms1);   RND_AO(f,g,h,a,b,c,d,e, K256[t+3]+ms3);
            MS_STEP(ms4,ms5,ms13,ms2);   RND_AO(e,f,g,h,a,b,c,d, K256[t+4]+ms4);
            MS_STEP(ms5,ms6,ms14,ms3);   RND_AO(d,e,f,g,h,a,b,c, K256[t+5]+ms5);
            MS_STEP(ms6,ms7,ms15,ms4);   RND_AO(c,d,e,f,g,h,a,b, K256[t+6]+ms6);
            MS_STEP(ms7,ms8,ms0,ms5);    RND_AO(b,c,d,e,f,g,h,a, K256[t+7]+ms7);
            MS_STEP(ms8,ms9,ms1,ms6);    RND_AO(a,b,c,d,e,f,g,h, K256[t+8]+ms8);
            MS_STEP(ms9,ms10,ms2,ms7);   RND_AO(h,a,b,c,d,e,f,g, K256[t+9]+ms9);
            MS_STEP(ms10,ms11,ms3,ms8);  RND_AO(g,h,a,b,c,d,e,f, K256[t+10]+ms10);
            MS_STEP(ms11,ms12,ms4,ms9);  RND_AO(f,g,h,a,b,c,d,e, K256[t+11]+ms11);
            MS_STEP(ms12,ms13,ms5,ms10); RND_AO(e,f,g,h,a,b,c,d, K256[t+12]+ms12);
            MS_STEP(ms13,ms14,ms6,ms11); RND_AO(d,e,f,g,h,a,b,c, K256[t+13]+ms13);
            MS_STEP(ms14,ms15,ms7,ms12); RND_AO(c,d,e,f,g,h,a,b, K256[t+14]+ms14);
            MS_STEP(ms15,ms0,ms8,ms13);  RND_AO(b,c,d,e,f,g,h,a, K256[t+15]+ms15);
        }
        MS_STEP(ms0,ms1,ms9,ms14);   RND_AO(a,b,c,d,e,f,g,h, K256[48]+ms0);
        MS_STEP(ms1,ms2,ms10,ms15);  RND_AO(h,a,b,c,d,e,f,g, K256[49]+ms1);
        MS_STEP(ms2,ms3,ms11,ms0);   RND_AO(g,h,a,b,c,d,e,f, K256[50]+ms2);
        MS_STEP(ms3,ms4,ms12,ms1);   RND_AO(f,g,h,a,b,c,d,e, K256[51]+ms3);
        MS_STEP(ms4,ms5,ms13,ms2);   RND_AO(e,f,g,h,a,b,c,d, K256[52]+ms4);
        MS_STEP(ms5,ms6,ms14,ms3);   RND_AO(d,e,f,g,h,a,b,c, K256[53]+ms5);
        MS_STEP(ms6,ms7,ms15,ms4);   RND_AO(c,d,e,f,g,h,a,b, K256[54]+ms6);
        MS_STEP(ms7,ms8,ms0,ms5);    RND_AO(b,c,d,e,f,g,h,a, K256[55]+ms7);
        MS_STEP(ms8,ms9,ms1,ms6);    RND_AO(a,b,c,d,e,f,g,h, K256[56]+ms8);
        MS_STEP(ms9,ms10,ms2,ms7);   RND_AO(h,a,b,c,d,e,f,g, K256[57]+ms9);
        MS_STEP(ms10,ms11,ms3,ms8);  RND_AO(g,h,a,b,c,d,e,f, K256[58]+ms10);
        MS_STEP(ms11,ms12,ms4,ms9);  RND_AO(f,g,h,a,b,c,d,e, K256[59]+ms11);
        MS_STEP(ms12,ms13,ms5,ms10); RND_AO(e,f,g,h,a,b,c,d, K256[60]+ms12);
        MS_STEP(ms13,ms14,ms6,ms11); RND_AO(d,e,f,g,h,a,b,c, K256[61]+ms13);
        MS_STEP(ms14,ms15,ms7,ms12); RND_AO(c,d,e,f,g,h,a,b, K256[62]+ms14);
        MS_STEP(ms15,ms0,ms8,ms13);
        u32 u_p = a + m0.x + (K256[63] + ms15); u32 t1_p = u_p + CH_AO(f, g, h) + S1(f);
        return outer_r16c_ao(t1_p + S0(b) + MAJ_2B(b, c, d), m0.y+b, m0.z+c, m0.w+d, e+t1_p+m1.x, m1.y+f, m1.z+g, m1.w+h);
    } else {
        ShaState st = { m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w };
        #define PW0(i) (w_base[i] | ((lt_word == (i)) ? hi : 0u) | ((sh != 0u && lt_word + 1u == (i)) ? lo : 0u))
        st = sha256_blk16_scalar(st, PW0(0u),PW0(1u),PW0(2u),PW0(3u),PW0(4u),PW0(5u),PW0(6u),PW0(7u),
                                     PW0(8u),PW0(9u),PW0(10u),PW0(11u),PW0(12u),PW0(13u),PW0(14u),PW0(15u));
        #undef PW0
        #define PW2(i) (w_blk1[i] | ((lt_word == (16u + (i))) ? hi : 0u) | ((sh != 0u && lt_word + 1u == (16u + (i))) ? lo : 0u))
        st = sha256_blk16_scalar(st, PW2(0u),PW2(1u),PW2(2u),PW2(3u),PW2(4u),PW2(5u),PW2(6u),PW2(7u),
                                     PW2(8u),PW2(9u),PW2(10u),PW2(11u),PW2(12u),PW2(13u),PW2(14u),PW2(15u));
        #undef PW2
        return outer_r16c_2b(st.s0 + C_A1, st.s1, st.s2, st.s3, st.s4, st.s5, st.s6, st.s7);
    }
}

__attribute__((noinline))
static void emit_nonce_hit_1d_cold(
    u32 diff, u32 a64p_a, u32 lt,
    device const LegNonceJob *job, constant LegNonceArgs &args,
    device atomic_uint *hit_cnt, device LegNonceHit *hits)
{
    u32 chk = (args.mode_flags >> 1) & 1u;
    if (chk) {
        u32 u32v = diff << 1;
        if (job->use_range_gate) {
            u32 au = (u32v & 0x80000000u) ? (0u - u32v) : u32v;
            if (!confirm_top32(au, job->targ_pos, job->n_targ_pos, job->l32_margin)) return;
        } else {
            if (!confirm_top32(u32v, job->targ32, job->n_targ, job->l32_margin)) return;
        }
    }
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < args.max_out) hits[p] = { 0u, lt, diff, a64p_a };
}

kernel void leg_nonce_1d_any(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device atomic_uint *hit_cnt [[buffer(2)]], device LegNonceHit *hits [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= args.n_tgs) return;
    u32 lt = job->base_lt + args.base_pair + tid;
    u32 a64p_a = eval_1d_blk(job->w_base[0], job->w_blk1[0], job->nblk[0], job->mid_f[0][0][0], job->mid_f[0][0][1],
                             job->pre_f[0][0][0], job->pre_f[0][0][1], job->lt_word[0], job->lt_byte[0], job->skip[0], lt);
    u32 a64p_b = eval_1d_blk(job->w_base[1], job->w_blk1[1], job->nblk[1], job->mid_f[1][0][0], job->mid_f[1][0][1],
                             job->pre_f[1][0][0], job->pre_f[1][0][1], job->lt_word[1], job->lt_byte[1], job->skip[1], lt);
    u32 diff = a64p_a - a64p_b;
    if (job->use_range_gate) {
        if (__builtin_expect(((diff << 1) + job->range_half) < job->range_width, 0)) {
            emit_nonce_hit_1d_cold(diff, a64p_a, lt, job, args, hit_cnt, hits);
        }
    } else if (job->use_bloom) {
        if (bloom1k_iabs_test(diff << 1, job->bloom_iabs)) {
            emit_nonce_hit_1d_cold(diff, a64p_a, lt, job, args, hit_cnt, hits);
        }
    } else {
        u32 idx = (diff << 1) >> 17;
        if ((job->l1_bmp_iabs[idx >> 5] >> (idx & 31u)) & 1u) {
            emit_nonce_hit_1d_cold(diff, a64p_a, lt, job, args, hit_cnt, hits);
        }
    }
}

/* Mode 7 Bit-Exact Verification Kernel for Dual-Aligned pairs */
template <uint SKIP_A, uint SKIP_B>
static __attribute__((always_inline)) void leg_verify_dual_core(
    device const LegNonceJob *job, constant LegNonceArgs &args,
    device u32 *out_buf, threadgroup uint2 (*s_kw)[16][27], uint tg_id, uint lid)
{
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb3 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 b3_0 = ((job->base_lt >> 24) + sb3) & 0xFFu, b0 = job->base_lt & 0xFFu;
    u32 wlt0 = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3_0;
    u32 lt0  = b0 | (b1 << 8) | (b2 << 16) | (b3_0 << 24);
    if (lid < 32u) {
        u32 sd = lid >> 4, idx = lid & 15u;
        u32 ltw = (sd == 0u) ? SKIP_A : SKIP_B;
        gen_word_aligned_kw54(job->w_base[sd], ltw, wlt0 + idx, (threadgroup u32*)s_kw[sd][idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint4 *mid_base = &job->mid_f[0][0][0];
    u32 base_out = tg_id * 4096u;
    for (u32 k = 0u; k < 2u; k++) {
        u32 seq_idx = lid + k * 128u;
        uint4 pa0 = job->pre_f[0][seq_idx][0], pa1 = job->pre_f[0][seq_idx][1];
        uint4 pb0 = job->pre_f[1][seq_idx][0], pb1 = job->pre_f[1][seq_idx][1];
        for (u32 j = 0u; j < 16u; j++) {
            u32 wlt = wlt0 + j;
            u32 res_a = 0u, res_b = 0u;
            #pragma clang loop unroll(disable)
            for (u32 side = 0u; side < 2u; side++) {
                u32 st_idx = (side << 9) + (seq_idx << 1);
                uint4 p0 = (side == 0u) ? pa0 : pb0;
                uint4 p1 = (side == 0u) ? pa1 : pb1;
                u32 a = p1.w + wlt, b = p0.x, c = p0.y, d = p0.z;
                u32 e = p0.w + wlt, f = p1.x, g = p1.y, h = p1.z;
                { u32 t1_ = h + CH_AO(e, f, g) + S1(e); u32 t2_ = S0(a) + MAJ_2B(a, b, c); d += t1_; h = t1_ + t2_; }
                u32 ea = h, eb = a, ec = b, ed = c, ee = d, ef = e, eg = f, eh = g;
                if (SKIP_A == 3u && SKIP_B == 3u) {
                    RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[5] + 0x80000000u);
                    RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[6]);
                    RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[7]);
                    RND_AO(ef,eg,eh,ea,eb,ec,ed,ee, K256[8]);
                    RND_AO(ee,ef,eg,eh,ea,eb,ec,ed, K256[9]);
                    u32 t0=ed, t1=ee, t2=ef, t3=eg, t4=eh, t5=ea, t6=eb, t7=ec;
                    ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                } else if (SKIP_A == 5u && SKIP_B == 5u) {
                    RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[7] + 0x80000000u);
                    RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[8]);
                    RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[9]);
                    u32 t0=ef, t1=eg, t2=eh, t3=ea, t4=eb, t5=ec, t6=ed, t7=ee;
                    ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                } else if (side == 1u) {
                    if (SKIP_B == 3u) {
                        RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[5] + 0x80000000u);
                        RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[6]);
                        RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[7]);
                        RND_AO(ef,eg,eh,ea,eb,ec,ed,ee, K256[8]);
                        RND_AO(ee,ef,eg,eh,ea,eb,ec,ed, K256[9]);
                        u32 t0=ed, t1=ee, t2=ef, t3=eg, t4=eh, t5=ea, t6=eb, t7=ec;
                        ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                    } else {
                        RND_AO(ea,eb,ec,ed,ee,ef,eg,eh, K256[7] + 0x80000000u);
                        RND_AO(eh,ea,eb,ec,ed,ee,ef,eg, K256[8]);
                        RND_AO(eg,eh,ea,eb,ec,ed,ee,ef, K256[9]);
                        u32 t0=ef, t1=eg, t2=eh, t3=ea, t4=eb, t5=ec, t6=ed, t7=ee;
                        ea=t0; eb=t1; ec=t2; ed=t3; ee=t4; ef=t5; eg=t6; eh=t7;
                    }
                }
                uint4 m0 = mid_base[st_idx], m1 = mid_base[st_idx + 1u];
                u32 outv = finish_r10_unr_ao_u2(ea, eb, ec, ed, ee, ef, eg, eh, m0, m1, s_kw[side][j]);
                if (side == 0u) res_a = outv; else res_b = outv;
            }
            u32 idx = base_out + seq_idx * 16u + j;
            out_buf[4u * idx + 0u] = res_a;
            out_buf[4u * idx + 1u] = res_b;
            out_buf[4u * idx + 2u] = lt0 + (j << 24);
            out_buf[4u * idx + 3u] = seq_idx;
        }
    }
}

kernel void leg_nonce_verify_20_20(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device u32 *out_buf [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup uint2 s_kw[2][16][27]; leg_verify_dual_core<3u, 3u>(job, args, out_buf, s_kw, tg_id, lid); }

kernel void leg_nonce_verify_28_28(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device u32 *out_buf [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup uint2 s_kw[2][16][27]; leg_verify_dual_core<5u, 5u>(job, args, out_buf, s_kw, tg_id, lid); }

kernel void leg_nonce_verify_40_20(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device u32 *out_buf [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup uint2 s_kw[2][16][27]; leg_verify_dual_core<8u, 3u>(job, args, out_buf, s_kw, tg_id, lid); }

kernel void leg_nonce_verify_40_28(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device u32 *out_buf [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup uint2 s_kw[2][16][27]; leg_verify_dual_core<8u, 5u>(job, args, out_buf, s_kw, tg_id, lid); }

kernel void leg_nonce_verify_l124(
    device const LegNonceJob *job [[buffer(0)]], constant LegNonceArgs &args [[buffer(1)]],
    device u32 *out_buf [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    threadgroup uint2 s_kw[2][16][32];
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb3 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 b3_0 = ((job->base_lt >> 24) + sb3) & 0xFFu, b0 = job->base_lt & 0xFFu;
    u32 lt0 = b0 | (b1 << 8) | (b2 << 16) | (b3_0 << 24);
    if (lid < 32u) {
        u32 sd = lid >> 4, idx = lid & 15u;
        gen_generic_kw64_u2(job->w_base[sd], job->lt_word[sd], job->lt_byte[sd], lt0 + (idx << 24), (threadgroup u32*)s_kw[sd][idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uint4 *mid_base = &job->mid_f[0][0][0];
    device const uint4 *pre_base = &job->pre_f[0][0][0];
    u32 base_out = tg_id * 4096u;
    for (u32 k = 0u; k < 2u; k++) {
        u32 seq_idx = lid + k * 128u;
        for (u32 j = 0u; j < 16u; j++) {
            u32 res_a = 0u, res_b = 0u;
            #pragma clang loop unroll(disable)
            for (u32 side = 0u; side < 2u; side++) {
                u32 st_idx = (side << 9) + (seq_idx << 1);
                uint4 p0 = pre_base[st_idx], p1 = pre_base[st_idx + 1u];
                threadgroup const uint2 *kw32 = s_kw[side][j];
                u32 a = p0.x, b = p0.y, c = p0.z, d = p0.w, e = p1.x, f = p1.y, g = p1.z, h = p1.w;
                if (side == 0u) {
                    uint2 q1 = kw32[1]; RND_AO(a,b,c,d,e,f,g,h, q1.y);
                    uint2 q2 = kw32[2]; RND_AO(h,a,b,c,d,e,f,g, q2.x); RND_AO(g,h,a,b,c,d,e,f, q2.y);
                    uint2 q3 = kw32[3]; RND_AO(f,g,h,a,b,c,d,e, q3.x);
                    u32 t0=e, t1=f, t2=g, t3=h, t4=a, t5=b, t6=c, t7=d;
                    a=t0; b=t1; c=t2; d=t3; e=t4; f=t5; g=t6; h=t7;
                }
                uint2 q3 = kw32[3]; RND_AO(a,b,c,d,e,f,g,h, q3.y);
                uint2 q4 = kw32[4]; RND_AO(h,a,b,c,d,e,f,g, q4.x); RND_AO(g,h,a,b,c,d,e,f, q4.y);
                uint4 m0 = mid_base[st_idx], m1 = mid_base[st_idx + 1u];
                u32 outv = finish_r10_unr_ao_u2(f, g, h, a, b, c, d, e, m0, m1, kw32 + 5);
                if (side == 0u) res_a = outv; else res_b = outv;
            }
            u32 idx = base_out + seq_idx * 16u + j;
            out_buf[4u * idx + 0u] = res_a;
            out_buf[4u * idx + 1u] = res_b;
            out_buf[4u * idx + 2u] = lt0 + (j << 24);
            out_buf[4u * idx + 3u] = seq_idx;
        }
    }
}

/* ============================================================================
 * PART 3: MODE 8 v3 SUBSET SEARCH (RANGE-GATE + FLAT h_seq_p2/p3 + FAST t=4!)
 * ============================================================================ */

#define LEG_MAX_ENT       256
#define LEG_MAX_BLK       176
#define LEG_BASE_MAX      10240
#define LEG_MAX_VAR_RG    64
#define LEG_MAX_VAR_LEG   16
#define LEG_MAX_TARG_POS  320
#define LEG_MAX_TARG_LEG  512
#define LEG_MAX_TAIL_BLKS 8

struct LegSubStatic {
    u32 n_ent, picks, push_len, cofs, seq_blk, tail_nblks, base_len, pre_seq_words;

    u32 pos[LEG_MAX_ENT];
    u32 mid_blk[LEG_MAX_ENT];
    uint4 mid_init[LEG_MAX_ENT][2];
    u32 c_prev_offset[LEG_MAX_ENT + 4];

    uint4 shift_kw[5][LEG_MAX_BLK][16];
    uint4 del_kw[4][LEG_MAX_ENT][16];
    uint4 b_last_const_kw[16];

    u8 base[LEG_BASE_MAX];
};

/* Compact Range-Gate VarBatch (supports arbitrary multi-output tails up to LEG_MAX_TAIL_BLKS=8!) */
struct LegSubVarRG {
    u32 n_var, n_hubs, tail_nblks, const_last_blk;
    u32 max_out, range_half, range_width, l32_margin;
    u32 n_targ_pos, pad0, pad1, pad2;

    uint4 var_kw1[LEG_MAX_VAR_RG][16];
    uint4 var_kw2[LEG_MAX_VAR_RG][16];
    uint2 z_hub_hi[LEG_MAX_VAR_RG];      // .x = hub0 top32, .y = hub1 top32
    u32   targ_pos[LEG_MAX_TARG_POS];    // shared sorted positive s_j >> 224!
    uint4 var_kw_extra[LEG_MAX_VAR_RG][LEG_MAX_TAIL_BLKS - 2][16]; // blocks 2..7 when tail_nblks > 2
};

/* Legacy Bloom4k/Bmp15 VarBatch (for unmodified Upstream-L124 H2H!) */
struct LegSubVarLeg {
    u32 n_var, tail_nblks, const_last_blk, max_out;
    u32 l32_margin, pad0, pad1, pad2;
    u32 n_targ[LEG_MAX_VAR_LEG];

    uint4 var_kw1[LEG_MAX_VAR_LEG][16];
    uint4 var_kw2[LEG_MAX_VAR_LEG][16];
    u32   bloom4k[LEG_MAX_VAR_LEG][1024];
    u32   bmp15[LEG_MAX_VAR_LEG][1024];
    u32   targ32[LEG_MAX_VAR_LEG][LEG_MAX_TARG_LEG];
    uint4 var_kw_extra[LEG_MAX_VAR_LEG][LEG_MAX_TAIL_BLKS - 2][16]; // blocks 2..7 when tail_nblks > 2
};

struct LegTGDesc {
    u32 c_prev, base_idx, count, start_c;
    u32 end_c, b_init, b_tail_min, pad0;
};

struct LegSameMeta     { u64 packed_c; u32 next_blk, pad0; };
struct LegSubHit       { u64 packed_c; u32 nonce_v, z1_hi32, flags, pad0; };
struct LegSubVerifyOut { u64 packed_c; u32 z1_hi32, is_same; };

static inline u32 gather_word_var(device const u8 *base, int cofs, int push_len, int at, int dm0, int dm1, int dm2, int dm3) {
    u32 v = 0;
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        int pos_b = at + b;
        int nb = (dm0 <= pos_b) + (dm1 <= pos_b) + (dm2 <= pos_b) + (dm3 <= pos_b);
        v = (v << 8) | (u32)base[pos_b - cofs + nb * push_len];
    }
    return v;
}

static __attribute__((always_inline)) ShaState compress_gathered_blk(
    ShaState st, device const u8 *base, int cofs, int push_len, int blk_byte, int dm0, int dm1, int dm2, int dm3)
{
    u32 ms0  = gather_word_var(base, cofs, push_len, blk_byte +  0, dm0, dm1, dm2, dm3);
    u32 ms1  = gather_word_var(base, cofs, push_len, blk_byte +  4, dm0, dm1, dm2, dm3);
    u32 ms2  = gather_word_var(base, cofs, push_len, blk_byte +  8, dm0, dm1, dm2, dm3);
    u32 ms3  = gather_word_var(base, cofs, push_len, blk_byte + 12, dm0, dm1, dm2, dm3);
    u32 ms4  = gather_word_var(base, cofs, push_len, blk_byte + 16, dm0, dm1, dm2, dm3);
    u32 ms5  = gather_word_var(base, cofs, push_len, blk_byte + 20, dm0, dm1, dm2, dm3);
    u32 ms6  = gather_word_var(base, cofs, push_len, blk_byte + 24, dm0, dm1, dm2, dm3);
    u32 ms7  = gather_word_var(base, cofs, push_len, blk_byte + 28, dm0, dm1, dm2, dm3);
    u32 ms8  = gather_word_var(base, cofs, push_len, blk_byte + 32, dm0, dm1, dm2, dm3);
    u32 ms9  = gather_word_var(base, cofs, push_len, blk_byte + 36, dm0, dm1, dm2, dm3);
    u32 ms10 = gather_word_var(base, cofs, push_len, blk_byte + 40, dm0, dm1, dm2, dm3);
    u32 ms11 = gather_word_var(base, cofs, push_len, blk_byte + 44, dm0, dm1, dm2, dm3);
    u32 ms12 = gather_word_var(base, cofs, push_len, blk_byte + 48, dm0, dm1, dm2, dm3);
    u32 ms13 = gather_word_var(base, cofs, push_len, blk_byte + 52, dm0, dm1, dm2, dm3);
    u32 ms14 = gather_word_var(base, cofs, push_len, blk_byte + 56, dm0, dm1, dm2, dm3);
    u32 ms15 = gather_word_var(base, cofs, push_len, blk_byte + 60, dm0, dm1, dm2, dm3);
    return sha256_blk16_scalar(st, ms0,ms1,ms2,ms3,ms4,ms5,ms6,ms7,ms8,ms9,ms10,ms11,ms12,ms13,ms14,ms15);
}

/* Cold out-of-line Range-Gate subset hit emitters (1-hub and 2-hub!) */
__attribute__((noinline))
static void emit_sub_hit_rg1_cold(
    u32 d0, u32 z1_hi, u32 v, u64 packed_c, u32 flags,
    device const LegSubVarRG *vb, device atomic_uint *hit_cnt, device LegSubHit *hits)
{
    u32 au = (d0 & 0x80000000u) ? (0u - d0) : d0;
    if (!confirm_top32(au, vb->targ_pos, vb->n_targ_pos, vb->l32_margin)) return;
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < vb->max_out) hits[p] = { packed_c, v, z1_hi, flags, 0u };
}

__attribute__((noinline))
static void emit_sub_hit_rg2_cold(
    u32 d0, u32 d1, u32 z1_hi, u32 v, u64 packed_c, u32 flags,
    device const LegSubVarRG *vb, device atomic_uint *hit_cnt, device LegSubHit *hits)
{
    u32 rh = vb->range_half, rw = vb->range_width;
    bool hit = false;
    u32 hmask = 0u;
    if ((d0 + rh) < rw) {
        u32 au0 = (d0 & 0x80000000u) ? (0u - d0) : d0;
        if (confirm_top32(au0, vb->targ_pos, vb->n_targ_pos, vb->l32_margin)) { hit = true; hmask |= 1u; }
    }
    if ((d1 + rh) < rw) {
        u32 au1 = (d1 & 0x80000000u) ? (0u - d1) : d1;
        if (confirm_top32(au1, vb->targ_pos, vb->n_targ_pos, vb->l32_margin)) { hit = true; hmask |= 2u; }
    }
    if (!hit) return;
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < vb->max_out) hits[p] = { packed_c, v, z1_hi, flags | (hmask << 8), 0u };
}

__attribute__((noinline))
static void emit_sub_hit_leg_cold(
    u32 z1_hi, u32 v, u64 packed_c, u32 flags,
    device const LegSubVarLeg *vb, device atomic_uint *hit_cnt, device LegSubHit *hits)
{
    if (!confirm_top32(z1_hi << 1, vb->targ32[v], vb->n_targ[v], vb->l32_margin)) return;
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < vb->max_out) hits[p] = { packed_c, v, z1_hi, flags, 0u };
}

/* ============================================================================
 * PART 3A: PRECOMPUTED FLAT h_seq_p2 (t = 2) & LAZY CHUNKED h_seq_p3 (t = 3)!
 * ============================================================================ */

/* Build complete flat h_seq_p2[0 .. C(K,2)-1] (100% incl. same-block pairs, < 0.35 ms once!) */
kernel void leg_sub_build_seq_p2(
    device const LegSubStatic *st [[buffer(0)]],
    device uint4 *h_seq [[buffer(1)]],
    device u32 *meta_c [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    u32 n_ent = st->n_ent;
    u32 n_pairs = (n_ent * (n_ent - 1u)) >> 1;
    if (tid >= n_pairs) return;

    u32 c1 = (u32)((1.0f + sqrt(1.0f + 8.0f * (float)tid)) * 0.5f);
    while ((c1 * (c1 - 1u)) >> 1 > tid) c1--;
    while (((c1 + 1u) * c1) >> 1 <= tid) c1++;
    u32 c0 = tid - ((c1 * (c1 - 1u)) >> 1);

    int cofs = (int)st->cofs, plen = (int)st->push_len;
    int dm0 = cofs + (int)st->pos[c0];
    int dm1 = cofs + (int)st->pos[c1] - plen;
    u32 b0 = (u32)(dm0 >> 6);
    u32 b1 = (u32)(dm1 >> 6);
    u32 seq_blk = st->seq_blk;

    uint4 m0 = st->mid_init[c0][0], m1 = st->mid_init[c0][1];
    ShaState cur = { m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w };

    if (b1 == b0) {
        cur = compress_gathered_blk(cur, st->base, cofs, plen, (int)(b0 << 6), dm0, dm1, 0x3FFFFFFF, 0x3FFFFFFF);
    } else {
        cur = sha256_kw4_r8_dev(cur, st->del_kw[0][c0]);
        for (u32 blk = b0 + 1u; blk < b1; blk++) {
            cur = sha256_kw4_r8_dev(cur, st->shift_kw[1][blk]);
        }
        cur = sha256_kw4_r8_dev(cur, st->del_kw[1][c1]);
    }
    for (u32 blk = b1 + 1u; blk < seq_blk; blk++) {
        cur = sha256_kw4_r8_dev(cur, st->shift_kw[2][blk]);
    }

    h_seq[2u * tid + 0u] = uint4(cur.s0, cur.s1, cur.s2, cur.s3);
    h_seq[2u * tid + 1u] = uint4(cur.s4, cur.s5, cur.s6, cur.s7);
    meta_c[tid] = c0 | (c1 << 10);
}

/* Phase A for t = 3: C(K,2) threads save BOTH pre_st (at b1) and out_st (at b1+1) in ~0.2 ms! */
kernel void leg_sub_phase_a_p3(
    device const LegSubStatic *st [[buffer(0)]],
    device uint4 *h_pre [[buffer(1)]],
    device uint4 *h_after [[buffer(2)]],
    device u32 *pair_b1 [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    u32 n_ent = st->n_ent;
    u32 n_pairs = (n_ent * (n_ent - 1u)) >> 1;
    if (tid >= n_pairs) return;

    u32 c1 = (u32)((1.0f + sqrt(1.0f + 8.0f * (float)tid)) * 0.5f);
    while ((c1 * (c1 - 1u)) >> 1 > tid) c1--;
    while (((c1 + 1u) * c1) >> 1 <= tid) c1++;
    u32 c0 = tid - ((c1 * (c1 - 1u)) >> 1);
    if (c1 >= n_ent - 1u) return;

    int cofs = (int)st->cofs, plen = (int)st->push_len;
    int dm0 = cofs + (int)st->pos[c0];
    int dm1 = cofs + (int)st->pos[c1] - plen;
    u32 b0 = (u32)(dm0 >> 6);
    u32 b1 = (u32)(dm1 >> 6);

    uint4 m0 = st->mid_init[c0][0], m1 = st->mid_init[c0][1];
    ShaState cur = { m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w };
    if (b1 > b0) {
        cur = sha256_kw4_r8_dev(cur, st->del_kw[0][c0]);
        for (u32 blk = b0 + 1u; blk < b1; blk++) {
            cur = sha256_kw4_r8_dev(cur, st->shift_kw[1][blk]);
        }
    }
    ShaState pre_st = cur;
    ShaState out_st = (b1 == b0)
        ? compress_gathered_blk(pre_st, st->base, cofs, plen, (int)(b1 << 6), dm0, dm1, 0x3FFFFFFF, 0x3FFFFFFF)
        : sha256_kw4_r8_dev(pre_st, st->del_kw[1][c1]);

    h_pre[2u * tid + 0u]   = uint4(pre_st.s0, pre_st.s1, pre_st.s2, pre_st.s3);
    h_pre[2u * tid + 1u]   = uint4(pre_st.s4, pre_st.s5, pre_st.s6, pre_st.s7);
    h_after[2u * tid + 0u] = uint4(out_st.s0, out_st.s1, out_st.s2, out_st.s3);
    h_after[2u * tid + 1u] = uint4(out_st.s4, out_st.s5, out_st.s6, out_st.s7);
    pair_b1[tid] = b1;
}

/* Lazy Zero-Atomic Chunk Builder for t = 3:
 * Builds h_seq_p3 for ALL triples (c0, c1, c2) with c2 in [c2_lo, c2_hi) AND c2 > c1!
 * Closed-form bijective output index: out_idx = (C(c2, 3) - C(c2_lo, 3)) + tid!
 * Covers 100% of triples INCLUDING same-block (b2 == b1) triples — zero atomics, zero separate same pass! */
kernel void leg_sub_build_seq_p3_chunk(
    device const LegSubStatic *st [[buffer(0)]],
    device const uint4 *h_pre [[buffer(1)]],
    device const uint4 *h_after [[buffer(2)]],
    device const u32 *pair_b1 [[buffer(3)]],
    device uint4 *h_seq [[buffer(4)]],
    device u32 *meta_c [[buffer(5)]],
    constant uint4 &params [[buffer(6)]], // x=c2_lo, y=c2_hi, z=base_c3 (C(c2_lo,3)), w=n_pairs_max (C(c2_hi-1,2))
    uint tid [[thread_position_in_grid]])
{
    u32 c2_lo = params.x, c2_hi = params.y, base_c3 = params.z;
    if (tid >= params.w) return;

    u32 c1 = (u32)((1.0f + sqrt(1.0f + 8.0f * (float)tid)) * 0.5f);
    while ((c1 * (c1 - 1u)) >> 1 > tid) c1--;
    while (((c1 + 1u) * c1) >> 1 <= tid) c1++;
    u32 c0 = tid - ((c1 * (c1 - 1u)) >> 1);
    u32 c2_start = max(c1 + 1u, c2_lo);
    if (c2_start >= c2_hi) return;

    int cofs = (int)st->cofs, plen = (int)st->push_len;
    int dm0 = cofs + (int)st->pos[c0];
    int dm1 = cofs + (int)st->pos[c1] - plen;
    u32 b1 = pair_b1[tid];
    u32 seq_blk = st->seq_blk;

    uint4 a0 = h_after[2u * tid + 0u], a1 = h_after[2u * tid + 1u];
    ShaState run_st = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
    u32 run_blk = b1 + 1u;
    u32 c01_p = c0 | (c1 << 10);

    for (u32 c2 = c2_start; c2 < c2_hi; c2++) {
        int dm2 = cofs + (int)st->pos[c2] - 2 * plen;
        u32 b2 = (u32)(dm2 >> 6);
        ShaState cur;
        if (b2 == b1) {
            uint4 p0 = h_pre[2u * tid + 0u], p1 = h_pre[2u * tid + 1u];
            ShaState pre_st = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
            cur = compress_gathered_blk(pre_st, st->base, cofs, plen, (int)(b1 << 6), dm0, dm1, dm2, 0x3FFFFFFF);
        } else {
            while (run_blk < b2) {
                run_st = sha256_kw4_r8_dev(run_st, st->shift_kw[2][run_blk]);
                run_blk++;
            }
            cur = sha256_kw4_r8_dev(run_st, st->del_kw[2][c2]);
        }
        for (u32 blk = b2 + 1u; blk < seq_blk; blk++) {
            cur = sha256_kw4_r8_dev(cur, st->shift_kw[3][blk]);
        }
        u32 c3_off = (c2 * (c2 - 1u) * (c2 - 2u)) / 6u - base_c3;
        u32 dst = c3_off + tid;
        h_seq[2u * dst + 0u] = uint4(cur.s0, cur.s1, cur.s2, cur.s3);
        h_seq[2u * dst + 1u] = uint4(cur.s4, cur.s5, cur.s6, cur.s7);
        meta_c[dst] = c01_p | (c2 << 20);
    }
}

/* Multi-block tail evaluator (1..LEG_MAX_TAIL_BLKS blocks, zero allocas, zero overhead on tnb==1..2!) */
template <uint USE_AO>
static __attribute__((always_inline)) u32 eval_tail_multi_rg(
    ShaState cur, device const LegSubStatic *st, device const LegSubVarRG *vb, u32 v, u32 tnb, u32 clast)
{
    ShaState sv = sha256_kw4_r8_dev(cur, vb->var_kw1[v]);
    if (tnb == 2u) {
        device const uint4 *kw2 = clast ? st->b_last_const_kw : vb->var_kw2[v];
        return USE_AO ? sha256_kw4_fused_r8_ao_dev(sv, kw2) : sha256_kw4_fused_r8_dev(sv, kw2);
    }
    sv = sha256_kw4_r8_dev(sv, vb->var_kw2[v]);
    for (u32 bi = 2u; bi + 1u < tnb; bi++) {
        sv = sha256_kw4_r8_dev(sv, vb->var_kw_extra[v][bi - 2u]);
    }
    device const uint4 *kw_last = vb->var_kw_extra[v][tnb - 3u];
    return USE_AO ? sha256_kw4_fused_r8_ao_dev(sv, kw_last) : sha256_kw4_fused_r8_dev(sv, kw_last);
}

static __attribute__((always_inline)) u32 eval_tail_multi_leg(
    ShaState cur, device const LegSubStatic *st, device const LegSubVarLeg *vb, u32 v, u32 tnb, u32 clast)
{
    ShaState sv = sha256_kw4_r8_dev(cur, vb->var_kw1[v]);
    if (tnb == 2u) {
        device const uint4 *kw2 = clast ? st->b_last_const_kw : vb->var_kw2[v];
        return sha256_kw4_fused_r8_dev(sv, kw2);
    }
    sv = sha256_kw4_r8_dev(sv, vb->var_kw2[v]);
    for (u32 bi = 2u; bi + 1u < tnb; bi++) {
        sv = sha256_kw4_r8_dev(sv, vb->var_kw_extra[v][bi - 2u]);
    }
    return sha256_kw4_fused_r8_dev(sv, vb->var_kw_extra[v][tnb - 3u]);
}

/* Ultra-Fast Tail-Only Multi-Nonce Scanner over flat h_seq[0..n_items-1] (V up to 64 nonces, ~1.4 B evals/s!) */
template <uint TAIL_NBLKS, uint N_HUBS, uint USE_AO>
static __attribute__((always_inline)) void scan_seq_rg_core(
    device const LegSubStatic *st, device const LegSubVarRG *vb,
    device const uint4 *h_seq, device const u32 *meta_c,
    u32 n_items, device atomic_uint *hit_cnt, device LegSubHit *hits,
    uint tid)
{
    if (tid >= n_items) return;
    uint4 r0 = h_seq[2u * tid + 0u], r1 = h_seq[2u * tid + 1u];
    ShaState cur = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
    u64 pc = (u64)meta_c[tid];
    u32 nv = vb->n_var, rh = vb->range_half, rw = vb->range_width, clast = vb->const_last_blk, tnb = vb->tail_nblks;

    #pragma clang loop unroll(disable)
    for (u32 v = 0u; v < nv; v++) {
        u32 a64p;
        if (TAIL_NBLKS == 1u) {
            a64p = USE_AO ? sha256_kw4_fused_r8_ao_dev(cur, vb->var_kw1[v])
                          : sha256_kw4_fused_r8_dev(cur, vb->var_kw1[v]);
        } else {
            a64p = eval_tail_multi_rg<USE_AO>(cur, st, vb, v, tnb, clast);
        }
        u32 z1_hi = a64p + C_IV0_K63;
        if (N_HUBS == 1u) {
            u32 d0 = (z1_hi - vb->z_hub_hi[v].x) << 1;
            if (__builtin_expect((d0 + rh) < rw, 0)) {
                emit_sub_hit_rg1_cold(d0, z1_hi, v, pc, 0u, vb, hit_cnt, hits);
            }
        } else {
            uint2 hb = vb->z_hub_hi[v];
            u32 d0 = (z1_hi - hb.x) << 1;
            u32 d1 = (z1_hi - hb.y) << 1;
            if (__builtin_expect(((d0 + rh) < rw) || ((d1 + rh) < rw), 0)) {
                emit_sub_hit_rg2_cold(d0, d1, z1_hi, v, pc, 0u, vb, hit_cnt, hits);
            }
        }
    }
}

#define DEF_SCAN_SEQ_RG(KNAME, TN, NH, AO) \
kernel void KNAME( \
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarRG *vb [[buffer(1)]], \
    device const uint4 *h_seq [[buffer(2)]], device const u32 *meta_c [[buffer(3)]], \
    constant u32 &n_items [[buffer(4)]], device atomic_uint *hit_cnt [[buffer(5)]], device LegSubHit *hits [[buffer(6)]], \
    uint tid [[thread_position_in_grid]]) { scan_seq_rg_core<TN, NH, AO>(st, vb, h_seq, meta_c, n_items, hit_cnt, hits, tid); }

DEF_SCAN_SEQ_RG(leg_s4_scan_seq_rg_t1_h1,    1u, 1u, 0u)
DEF_SCAN_SEQ_RG(leg_s4_scan_seq_rg_t1_h1_ao, 1u, 1u, 1u)
DEF_SCAN_SEQ_RG(leg_s4_scan_seq_rg_t1_h2,    1u, 2u, 0u)
DEF_SCAN_SEQ_RG(leg_s4_scan_seq_rg_t2_h1,    2u, 1u, 0u)
DEF_SCAN_SEQ_RG(leg_s4_scan_seq_rg_t2_h2,    2u, 2u, 0u)

/* Bit-exact verification dump for flat h_seq (verifies 100% of t=2 / t=3 digests against hashlib!) */
kernel void leg_sub_verify_seq(
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarRG *vb [[buffer(1)]],
    device const uint4 *h_seq [[buffer(2)]], device const u32 *meta_c [[buffer(3)]],
    constant uint2 &vparams [[buffer(4)]], // x=n_items, y=max_out
    device LegSubVerifyOut *outs [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= vparams.x || tid >= vparams.y) return;
    uint4 r0 = h_seq[2u * tid + 0u], r1 = h_seq[2u * tid + 1u];
    ShaState cur = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
    u32 a64p;
    if (vb->tail_nblks == 1u) {
        a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[0]);
    } else {
        a64p = eval_tail_multi_rg<0u>(cur, st, vb, 0u, vb->tail_nblks, vb->const_last_blk);
    }
    outs[tid] = { (u64)meta_c[tid], a64p + C_IV0_K63, 0u };
}

/* ============================================================================
 * PART 3B: FAST PHASE A (t = 4) + 3-BAND ANCHOR + RANGE-GATE / LEGACY PHASE B!
 * ============================================================================ */

/* Fast Phase A (t = 4): skips 2.5M same_states atomics & gathers completely when max_same == 0! */
kernel void leg_sub_phase_a_p4(
    device const LegSubStatic *st [[buffer(0)]],
    device uint4 *h_after [[buffer(1)]],
    device u32 *triple_c01 [[buffer(2)]],
    device u32 *triple_bnext [[buffer(3)]],
    device atomic_uint *same_cnt [[buffer(4)]],
    device uint4 *same_states [[buffer(5)]],
    device LegSameMeta *same_meta [[buffer(6)]],
    constant u32 &max_same [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    u32 n_ent = st->n_ent;
    u32 n_pairs = (n_ent * (n_ent - 1u)) >> 1;
    if (tid >= n_pairs) return;

    u32 c1 = (u32)((1.0f + sqrt(1.0f + 8.0f * (float)tid)) * 0.5f);
    while ((c1 * (c1 - 1u)) >> 1 > tid) c1--;
    while (((c1 + 1u) * c1) >> 1 <= tid) c1++;
    u32 c0 = tid - ((c1 * (c1 - 1u)) >> 1);
    if (c1 >= n_ent - 2u) return;

    int cofs = (int)st->cofs, plen = (int)st->push_len;
    int dm0 = cofs + (int)st->pos[c0];
    int dm1 = cofs + (int)st->pos[c1] - plen;
    u32 b0 = (u32)(dm0 >> 6);
    u32 b1 = (u32)(dm1 >> 6);

    uint4 m0 = st->mid_init[c0][0], m1 = st->mid_init[c0][1];
    ShaState cur = { m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w };
    u32 cur_blk = b0;

    if (b1 > b0) {
        cur = sha256_kw4_r8_dev(cur, st->del_kw[0][c0]);
        cur_blk = b0 + 1u;
        while (cur_blk < b1) {
            cur = sha256_kw4_r8_dev(cur, st->shift_kw[1][cur_blk]);
            cur_blk++;
        }
    }
    ShaState r_st = cur;
    ShaState a_st = (b1 == b0)
        ? compress_gathered_blk(cur, st->base, cofs, plen, (int)(b1 << 6), dm0, dm1, 0x3FFFFFFF, 0x3FFFFFFF)
        : sha256_kw4_r8_dev(cur, st->del_kw[1][c1]);
    u32 run_blk = b1 + 1u;
    u32 c01_packed = c0 | (c1 << 10);

    for (u32 c2 = c1 + 1u; c2 < n_ent - 1u; c2++) {
        int dm2 = cofs + (int)st->pos[c2] - 2 * plen;
        u32 b2 = (u32)(dm2 >> 6);
        ShaState pre_st, out_st;

        if (b2 == b1) {
            pre_st = r_st;
            out_st = compress_gathered_blk(pre_st, st->base, cofs, plen, (int)(b2 << 6), dm0, dm1, dm2, 0x3FFFFFFF);
        } else {
            while (run_blk < b2) {
                a_st = sha256_kw4_r8_dev(a_st, st->shift_kw[2][run_blk]);
                run_blk++;
            }
            pre_st = a_st;
            out_st = sha256_kw4_r8_dev(pre_st, st->del_kw[2][c2]);
        }

        u32 dst = st->c_prev_offset[c2] + tid;
        h_after[2u * dst + 0u] = uint4(out_st.s0, out_st.s1, out_st.s2, out_st.s3);
        h_after[2u * dst + 1u] = uint4(out_st.s4, out_st.s5, out_st.s6, out_st.s7);
        triple_c01[dst] = c01_packed;
        triple_bnext[dst] = b2 + 1u;

        // Leg speedup: skip ~2.5M gather+atomics completely when band_stop_pct >= 80 (max_same == 0)!
        if (max_same > 0u) {
            for (u32 c3 = c2 + 1u; c3 < n_ent; c3++) {
                int dm3 = cofs + (int)st->pos[c3] - 3 * plen;
                if ((u32)(dm3 >> 6) != b2) break;
                ShaState q_st = compress_gathered_blk(pre_st, st->base, cofs, plen, (int)(b2 << 6), dm0, dm1, dm2, dm3);
                u32 sp = atomic_fetch_add_explicit(same_cnt, 1u, memory_order_relaxed);
                if (sp < max_same) {
                    same_states[2u * sp + 0u] = uint4(q_st.s0, q_st.s1, q_st.s2, q_st.s3);
                    same_states[2u * sp + 1u] = uint4(q_st.s4, q_st.s5, q_st.s6, q_st.s7);
                    u64 pc = (u64)c01_packed | ((u64)c2 << 20) | ((u64)c3 << 30);
                    same_meta[sp] = { pc, b2 + 1u, 0u };
                }
            }
        }
    }
}

/* 3-Band Anchor Pre-Advancing Kernel (writes h_band2, h_band1, h_band0 in one pass!) */
kernel void leg_sub_advance_bands3(
    device const LegSubStatic *st [[buffer(0)]],
    device const uint4 *h_after [[buffer(1)]],
    device const u32 *bnext [[buffer(2)]],
    device uint4 *h_band0 [[buffer(3)]],
    device uint4 *h_band1 [[buffer(4)]],
    device uint4 *h_band2 [[buffer(5)]],
    constant uint4 &params [[buffer(6)]], // x=n_pref, y=b_band0, z=b_band1, w=b_band2 (b2 <= b1 <= b0)
    constant u32 &p_m1 [[buffer(7)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= params.x) return;
    u32 b_cur = bnext[idx];
    u32 b0 = params.y, b1 = params.z, b2 = params.w;
    uint4 r0 = h_after[2u * idx + 0u], r1 = h_after[2u * idx + 1u];
    ShaState cur = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };

    while (b_cur < b2) { cur = sha256_kw4_r8_dev(cur, st->shift_kw[p_m1][b_cur]); b_cur++; }
    h_band2[2u * idx + 0u] = uint4(cur.s0, cur.s1, cur.s2, cur.s3);
    h_band2[2u * idx + 1u] = uint4(cur.s4, cur.s5, cur.s6, cur.s7);

    while (b_cur < b1) { cur = sha256_kw4_r8_dev(cur, st->shift_kw[p_m1][b_cur]); b_cur++; }
    h_band1[2u * idx + 0u] = uint4(cur.s0, cur.s1, cur.s2, cur.s3);
    h_band1[2u * idx + 1u] = uint4(cur.s4, cur.s5, cur.s6, cur.s7);

    while (b_cur < b0) { cur = sha256_kw4_r8_dev(cur, st->shift_kw[p_m1][b_cur]); b_cur++; }
    h_band0[2u * idx + 0u] = uint4(cur.s0, cur.s1, cur.s2, cur.s3);
    h_band0[2u * idx + 1u] = uint4(cur.s4, cur.s5, cur.s6, cur.s7);
}

/* Range-Gate Phase B Engine for t = 4 (0 bytes per-nonce bloom, 1 or 2 hubs, V=1..4 unrolled or dyn!) */
template <uint TAIL_NBLKS, uint N_HUBS, uint UNROLL_V, uint STATIC_NV>
static __attribute__((always_inline)) void sub_s4_pb_rg_core(
    device const LegSubStatic *st, device const LegSubVarRG *vb,
    device const uint4 *h_state, device const u32 *triple_c01,
    device const LegTGDesc *descs,
    device atomic_uint *hit_cnt, device LegSubHit *hits,
    uint tg_id, uint lid)
{
    LegTGDesc desc = descs[tg_id];
    if (lid >= desc.count) return;
    u32 picks = st->picks, seq_blk = st->seq_blk;
    u32 n_var = UNROLL_V ? STATIC_NV : vb->n_var;
    u32 const_last = vb->const_last_blk;
    u32 rh = vb->range_half, rw = vb->range_width;

    u32 idx = desc.base_idx + lid;
    uint4 r0v = h_state[2u * idx + 0u], r1v = h_state[2u * idx + 1u];
    ShaState run_st = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
    u32 run_blk = desc.b_init, p_m1 = picks - 1u, cofs = st->cofs, plen = st->push_len;
    u64 c_base = (u64)triple_c01[idx] | ((u64)desc.c_prev << 20);

    for (u32 cl = desc.start_c; cl < desc.end_c; cl++) {
        u32 dm_last = cofs + st->pos[cl] - p_m1 * plen;
        u32 b_last = dm_last >> 6;
        if (b_last < run_blk) continue;

        while (run_blk < b_last) {
            run_st = sha256_kw4_r8_dev(run_st, st->shift_kw[p_m1][run_blk]);
            run_blk++;
        }
        ShaState cur = sha256_kw4_r8_dev(run_st, st->del_kw[p_m1][cl]);
        for (u32 blk = b_last + 1u; blk < seq_blk; blk++) {
            cur = sha256_kw4_r8_dev(cur, st->shift_kw[picks][blk]);
        }
        u64 packed_c = c_base | ((u64)cl << 30);

        if (UNROLL_V) {
            #pragma unroll
            for (uint v = 0u; v < STATIC_NV; v++) {
                u32 a64p;
                if (TAIL_NBLKS == 1u) {
                    a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[v]);
                } else {
                    a64p = eval_tail_multi_rg<0u>(cur, st, vb, v, vb->tail_nblks, const_last);
                }
                u32 z1_hi = a64p + C_IV0_K63;
                if (N_HUBS == 1u) {
                    u32 d0 = (z1_hi - vb->z_hub_hi[v].x) << 1;
                    if (__builtin_expect((d0 + rh) < rw, 0)) emit_sub_hit_rg1_cold(d0, z1_hi, v, packed_c, 0u, vb, hit_cnt, hits);
                } else {
                    uint2 hb = vb->z_hub_hi[v];
                    u32 d0 = (z1_hi - hb.x) << 1, d1 = (z1_hi - hb.y) << 1;
                    if (__builtin_expect(((d0 + rh) < rw) || ((d1 + rh) < rw), 0)) emit_sub_hit_rg2_cold(d0, d1, z1_hi, v, packed_c, 0u, vb, hit_cnt, hits);
                }
            }
        } else {
            #pragma clang loop unroll(disable)
            for (u32 v = 0u; v < n_var; v++) {
                u32 a64p;
                if (TAIL_NBLKS == 1u) {
                    a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[v]);
                } else {
                    a64p = eval_tail_multi_rg<0u>(cur, st, vb, v, vb->tail_nblks, const_last);
                }
                u32 z1_hi = a64p + C_IV0_K63;
                if (N_HUBS == 1u) {
                    u32 d0 = (z1_hi - vb->z_hub_hi[v].x) << 1;
                    if (__builtin_expect((d0 + rh) < rw, 0)) emit_sub_hit_rg1_cold(d0, z1_hi, v, packed_c, 0u, vb, hit_cnt, hits);
                } else {
                    uint2 hb = vb->z_hub_hi[v];
                    u32 d0 = (z1_hi - hb.x) << 1, d1 = (z1_hi - hb.y) << 1;
                    if (__builtin_expect(((d0 + rh) < rw) || ((d1 + rh) < rw), 0)) emit_sub_hit_rg2_cold(d0, d1, z1_hi, v, packed_c, 0u, vb, hit_cnt, hits);
                }
            }
        }
    }
}

#define DEF_S4_PB_RG(KNAME, TN, NH, UNR, NV) \
kernel void KNAME( \
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarRG *vb [[buffer(1)]], \
    device const uint4 *h_state [[buffer(2)]], device const u32 *triple_c01 [[buffer(3)]], \
    device const LegTGDesc *descs [[buffer(4)]], \
    device atomic_uint *hit_cnt [[buffer(5)]], device LegSubHit *hits [[buffer(6)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) \
{ sub_s4_pb_rg_core<TN, NH, UNR, NV>(st, vb, h_state, triple_c01, descs, hit_cnt, hits, tg_id, lid); }

DEF_S4_PB_RG(leg_s4_pb_rg_t1_h1_v1,  1u, 1u, 1u, 1u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h1_v2,  1u, 1u, 1u, 2u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h1_v3,  1u, 1u, 1u, 3u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h1_v4,  1u, 1u, 1u, 4u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h1_dyn, 1u, 1u, 0u, 1u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h2_v1,  1u, 2u, 1u, 1u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h2_v2,  1u, 2u, 1u, 2u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h2_v3,  1u, 2u, 1u, 3u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h2_v4,  1u, 2u, 1u, 4u)
DEF_S4_PB_RG(leg_s4_pb_rg_t1_h2_dyn, 1u, 2u, 0u, 1u)
DEF_S4_PB_RG(leg_s4_pb_rg_t2_h1_dyn, 2u, 1u, 0u, 1u)
DEF_S4_PB_RG(leg_s4_pb_rg_t2_h2_dyn, 2u, 2u, 0u, 1u)

/* Range-Gate Same-Block Kernel (for t=4 when band_stop_pct == 0 / exhaustive verification!) */
template <uint N_HUBS>
static __attribute__((always_inline)) void sub_s4_same_rg_core(
    device const LegSubStatic *st, device const LegSubVarRG *vb,
    device const uint4 *same_states, device const LegSameMeta *same_meta,
    u32 n_same, device atomic_uint *hit_cnt, device LegSubHit *hits, uint tid)
{
    if (tid >= n_same) return;
    uint4 r0 = same_states[2u * tid + 0u], r1 = same_states[2u * tid + 1u];
    ShaState cur = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
    LegSameMeta m = same_meta[tid];
    u32 picks = st->picks, seq_blk = st->seq_blk, tnb = vb->tail_nblks, clast = vb->const_last_blk, nv = vb->n_var;
    u32 rh = vb->range_half, rw = vb->range_width;
    for (u32 blk = m.next_blk; blk < seq_blk; blk++) cur = sha256_kw4_r8_dev(cur, st->shift_kw[picks][blk]);
    #pragma clang loop unroll(disable)
    for (u32 v = 0u; v < nv; v++) {
        u32 a64p;
        if (tnb == 1u) {
            a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[v]);
        } else {
            a64p = eval_tail_multi_rg<0u>(cur, st, vb, v, tnb, clast);
        }
        u32 z1_hi = a64p + C_IV0_K63;
        if (N_HUBS == 1u) {
            u32 d0 = (z1_hi - vb->z_hub_hi[v].x) << 1;
            if (__builtin_expect((d0 + rh) < rw, 0)) emit_sub_hit_rg1_cold(d0, z1_hi, v, m.packed_c, 1u, vb, hit_cnt, hits);
        } else {
            uint2 hb = vb->z_hub_hi[v];
            u32 d0 = (z1_hi - hb.x) << 1, d1 = (z1_hi - hb.y) << 1;
            if (__builtin_expect(((d0 + rh) < rw) || ((d1 + rh) < rw), 0)) emit_sub_hit_rg2_cold(d0, d1, z1_hi, v, m.packed_c, 1u, vb, hit_cnt, hits);
        }
    }
}

kernel void leg_s4_same_rg_h1(
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarRG *vb [[buffer(1)]],
    device const uint4 *same_states [[buffer(2)]], device const LegSameMeta *same_meta [[buffer(3)]],
    constant u32 &n_same [[buffer(4)]], device atomic_uint *hit_cnt [[buffer(5)]], device LegSubHit *hits [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) { sub_s4_same_rg_core<1u>(st, vb, same_states, same_meta, n_same, hit_cnt, hits, tid); }

kernel void leg_s4_same_rg_h2(
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarRG *vb [[buffer(1)]],
    device const uint4 *same_states [[buffer(2)]], device const LegSameMeta *same_meta [[buffer(3)]],
    constant u32 &n_same [[buffer(4)]], device atomic_uint *hit_cnt [[buffer(5)]], device LegSubHit *hits [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) { sub_s4_same_rg_core<2u>(st, vb, same_states, same_meta, n_same, hit_cnt, hits, tid); }

/* Legacy Bloom4k/Bmp15 Phase B & Same-Block Kernels (for unmodified Upstream-L124 H2H!) */
template <uint TAIL_NBLKS, uint USE_BMP15, uint UNROLL_V, uint STATIC_NV>
static __attribute__((always_inline)) void sub_s4_pb_leg_core(
    device const LegSubStatic *st, device const LegSubVarLeg *vb,
    device const uint4 *h_state, device const u32 *triple_c01,
    device const LegTGDesc *descs,
    device atomic_uint *hit_cnt, device LegSubHit *hits,
    uint tg_id, uint lid)
{
    LegTGDesc desc = descs[tg_id];
    if (lid >= desc.count) return;
    u32 picks = st->picks, seq_blk = st->seq_blk;
    u32 n_var = UNROLL_V ? STATIC_NV : vb->n_var;
    u32 const_last = vb->const_last_blk;
    u32 idx = desc.base_idx + lid;
    uint4 r0v = h_state[2u * idx + 0u], r1v = h_state[2u * idx + 1u];
    ShaState run_st = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
    u32 run_blk = desc.b_init, p_m1 = picks - 1u, cofs = st->cofs, plen = st->push_len;
    u64 c_base = (u64)triple_c01[idx] | ((u64)desc.c_prev << 20);

    for (u32 cl = desc.start_c; cl < desc.end_c; cl++) {
        u32 dm_last = cofs + st->pos[cl] - p_m1 * plen;
        u32 b_last = dm_last >> 6;
        if (b_last < run_blk) continue;
        while (run_blk < b_last) {
            run_st = sha256_kw4_r8_dev(run_st, st->shift_kw[p_m1][run_blk]);
            run_blk++;
        }
        ShaState cur = sha256_kw4_r8_dev(run_st, st->del_kw[p_m1][cl]);
        for (u32 blk = b_last + 1u; blk < seq_blk; blk++) {
            cur = sha256_kw4_r8_dev(cur, st->shift_kw[picks][blk]);
        }
        u64 packed_c = c_base | ((u64)cl << 30);
        if (UNROLL_V) {
            #pragma unroll
            for (uint v = 0u; v < STATIC_NV; v++) {
                u32 a64p;
                if (TAIL_NBLKS == 1u) a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[v]);
                else a64p = eval_tail_multi_leg(cur, st, vb, v, vb->tail_nblks, const_last);
                u32 z1_hi = a64p + C_IV0_K63;
                bool pass = USE_BMP15 ? bmp15_sub_test(z1_hi << 1, vb->bmp15[v]) : bloom4k_sub_test(z1_hi << 1, vb->bloom4k[v]);
                if (pass) emit_sub_hit_leg_cold(z1_hi, v, packed_c, 0u, vb, hit_cnt, hits);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (u32 v = 0u; v < n_var; v++) {
                u32 a64p;
                if (TAIL_NBLKS == 1u) a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[v]);
                else a64p = eval_tail_multi_leg(cur, st, vb, v, vb->tail_nblks, const_last);
                u32 z1_hi = a64p + C_IV0_K63;
                bool pass = USE_BMP15 ? bmp15_sub_test(z1_hi << 1, vb->bmp15[v]) : bloom4k_sub_test(z1_hi << 1, vb->bloom4k[v]);
                if (pass) emit_sub_hit_leg_cold(z1_hi, v, packed_c, 0u, vb, hit_cnt, hits);
            }
        }
    }
}

#define DEF_S4_PB_LEG(KNAME, TN, BMP, UNR, NV) \
kernel void KNAME( \
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarLeg *vb [[buffer(1)]], \
    device const uint4 *h_state [[buffer(2)]], device const u32 *triple_c01 [[buffer(3)]], \
    device const LegTGDesc *descs [[buffer(4)]], \
    device atomic_uint *hit_cnt [[buffer(5)]], device LegSubHit *hits [[buffer(6)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) \
{ sub_s4_pb_leg_core<TN, BMP, UNR, NV>(st, vb, h_state, triple_c01, descs, hit_cnt, hits, tg_id, lid); }

DEF_S4_PB_LEG(leg_s4_pb_leg_b4k_t2_v1,  2u, 0u, 1u, 1u)
DEF_S4_PB_LEG(leg_s4_pb_leg_b4k_t2_v3,  2u, 0u, 1u, 3u)
DEF_S4_PB_LEG(leg_s4_pb_leg_b4k_t2_dyn, 2u, 0u, 0u, 1u)
DEF_S4_PB_LEG(leg_s4_pb_leg_b4k_t1_dyn, 1u, 0u, 0u, 1u)

kernel void leg_s4_same_leg_b4k(
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarLeg *vb [[buffer(1)]],
    device const uint4 *same_states [[buffer(2)]], device const LegSameMeta *same_meta [[buffer(3)]],
    constant u32 &n_same [[buffer(4)]], device atomic_uint *hit_cnt [[buffer(5)]], device LegSubHit *hits [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= n_same) return;
    uint4 r0 = same_states[2u * tid + 0u], r1 = same_states[2u * tid + 1u];
    ShaState cur = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
    LegSameMeta m = same_meta[tid];
    u32 picks = st->picks, seq_blk = st->seq_blk, tnb = vb->tail_nblks, clast = vb->const_last_blk, nv = vb->n_var;
    for (u32 blk = m.next_blk; blk < seq_blk; blk++) cur = sha256_kw4_r8_dev(cur, st->shift_kw[picks][blk]);
    #pragma clang loop unroll(disable)
    for (u32 v = 0u; v < nv; v++) {
        u32 a64p;
        if (tnb == 1u) a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[v]);
        else a64p = eval_tail_multi_leg(cur, st, vb, v, tnb, clast);
        u32 z1_hi = a64p + C_IV0_K63;
        if (bloom4k_sub_test(z1_hi << 1, vb->bloom4k[v])) emit_sub_hit_leg_cold(z1_hi, v, m.packed_c, 1u, vb, hit_cnt, hits);
    }
}

/* ============================================================================
 * PART 4: BIT-EXACT t=4 VERIFICATION, 1.6M FILTER TORTURE & ABI LAYOUT PROBE
 * ============================================================================ */

kernel void leg_sub_verify_phase_b(
    device const LegSubStatic *st [[buffer(0)]], device const LegSubVarRG *vb [[buffer(1)]],
    device const uint4 *h_state [[buffer(2)]], device const u32 *triple_c01 [[buffer(3)]],
    device const LegTGDesc *descs [[buffer(4)]],
    device atomic_uint *out_cnt [[buffer(5)]], device LegSubVerifyOut *outs [[buffer(6)]],
    constant u32 &max_out [[buffer(7)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    LegTGDesc desc = descs[tg_id];
    if (lid >= desc.count) return;
    u32 idx = desc.base_idx + lid;
    uint4 r0v = h_state[2u * idx + 0u], r1v = h_state[2u * idx + 1u];
    ShaState run_st = { r0v.x, r0v.y, r0v.z, r0v.w, r1v.x, r1v.y, r1v.z, r1v.w };
    u32 run_blk = desc.b_init, picks = st->picks, p_m1 = picks - 1u, seq_blk = st->seq_blk;
    u32 cofs = st->cofs, plen = st->push_len;
    u64 c_base = (u64)triple_c01[idx] | ((u64)desc.c_prev << 20);
    for (u32 cl = desc.start_c; cl < desc.end_c; cl++) {
        u32 dm_last = cofs + st->pos[cl] - p_m1 * plen;
        u32 b_last = dm_last >> 6;
        if (b_last < run_blk) continue;
        while (run_blk < b_last) {
            run_st = sha256_kw4_r8_dev(run_st, st->shift_kw[p_m1][run_blk]);
            run_blk++;
        }
        ShaState cur = sha256_kw4_r8_dev(run_st, st->del_kw[p_m1][cl]);
        for (u32 blk = b_last + 1u; blk < seq_blk; blk++) cur = sha256_kw4_r8_dev(cur, st->shift_kw[picks][blk]);
        u32 a64p;
        if (vb->tail_nblks == 1u) a64p = sha256_kw4_fused_r8_dev(cur, vb->var_kw1[0]);
        else a64p = eval_tail_multi_rg<0u>(cur, st, vb, 0u, vb->tail_nblks, vb->const_last_blk);
        u32 p = atomic_fetch_add_explicit(out_cnt, 1u, memory_order_relaxed);
        if (p < max_out) outs[p] = { c_base | ((u64)cl << 30), a64p + C_IV0_K63, 0u };
    }
}

/* On-GPU Adversarial 0-FN Filter Torture Kernel (1.6M vectors):
 * mode: 0 = Leg Range-Gate + targ_pos confirm (k=5 / k=4),
 *       1 = bloom1k_iabs + targ32 confirm (L124 Mode 7),
 *       2 = bloom4k_sub + targ32 confirm (L124 Mode 8) */
kernel void leg_torture_filters(
    device const u32 *tbl [[buffer(0)]],
    device const u32 *targ [[buffer(1)]],
    device const u32 *inputs [[buffer(2)]],
    device u8 *out_flags [[buffer(3)]],
    constant uint4 &p0 [[buffer(4)]], // x=n_items, y=mode, z=n_targ, w=margin
    constant uint2 &p1 [[buffer(5)]], // x=range_half, y=range_width
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p0.x) return;
    u32 a = inputs[2u * tid + 0u];
    u32 b = inputs[2u * tid + 1u];
    u32 u32v = (a - b) << 1;
    u8 fl = 0u;
    if (p0.y == 0u) {
        if ((u32v + p1.x) < p1.y) {
            fl |= 1u;
            u32 au = (u32v & 0x80000000u) ? (0u - u32v) : u32v;
            if (confirm_top32(au, targ, p0.z, p0.w)) fl |= 2u;
        }
    } else if (p0.y == 1u) {
        if (bloom1k_iabs_test(u32v, tbl)) {
            fl |= 1u;
            if (confirm_top32(u32v, targ, p0.z, p0.w)) fl |= 2u;
        }
    } else {
        u32 z1_hi = a;
        u32 z_u = z1_hi << 1;
        if (bloom4k_sub_test(z_u, tbl)) {
            fl |= 1u;
            if (confirm_top32(z_u, targ, p0.z, p0.w)) fl |= 2u;
        }
    }
    out_flags[tid] = fl;
}

/* Host/GPU ABI Layout Probe */
kernel void leg_layout_probe(device u64 *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    if (tid != 0u) return;
    out[0]  = sizeof(LegNonceJob);
    out[1]  = __builtin_offsetof(LegNonceJob, mid_f);
    out[2]  = __builtin_offsetof(LegNonceJob, bloom_iabs);
    out[3]  = __builtin_offsetof(LegNonceJob, targ_pos);
    out[4]  = sizeof(LegSubStatic);
    out[5]  = __builtin_offsetof(LegSubStatic, shift_kw);
    out[6]  = __builtin_offsetof(LegSubStatic, base);
    out[7]  = sizeof(LegSubVarRG);
    out[8]  = __builtin_offsetof(LegSubVarRG, z_hub_hi);
    out[9]  = __builtin_offsetof(LegSubVarRG, targ_pos);
    out[10] = sizeof(LegSubVarLeg);
    out[11] = __builtin_offsetof(LegSubVarLeg, bloom4k);
    out[12] = sizeof(LegTGDesc);
    out[13] = sizeof(LegSameMeta);
    out[14] = sizeof(LegSubHit);
}
