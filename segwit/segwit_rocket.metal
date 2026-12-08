/*
 * Optimized Standard SegWit P2WSH Metal GPU Solver (`segwit_rocket.metal`)
 *
 * Apple Silicon Metal GPU kernels for BIP-143 Twin-4 SHA-256d search (zero soft forks,
 * unmodified Bitcoin Core v32.1 standard P2WSH).
 * Compiles with: xcrun -sdk macosx metal -O3 -Wall -Wextra -Werror (0 warnings, 0 AIR allocas).
 *
 * Key properties:
 *   - 64-bit `uint2` threadgroup schedule loads keeping code < 32 KB L1 I-cache and zero register spills.
 *   - Direct struct-member addressing (`job->pre_a_f` / `job->pre_b_prev`) for coalesced loads.
 *   - O(1) bitmask emitters (`hc_mask256` for Flat S <= 126, `hc_mask512` / `hc_mask1024` for general/Wing-2).
 */
#include <metal_stdlib>
using namespace metal;

typedef uint  u32;
typedef ulong u64;

#define ROR32(x, n)          rotate((u32)(x), (u32)(32u - (n)))
#define CH_ANDOR(e, f, g)    (((e) & (f)) | (~(e) & (g)))
#define MAJ_2B(a, b, c)      ((((a) ^ (b)) & ((b) ^ (c))) ^ (b))
#define S0(a)                (ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22))
#define S1(e)                (ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25))
#define s0(x)                (ROR32(x, 7) ^ ROR32(x, 18) ^ ((x) >> 3))
#define s1(x)                (ROR32(x, 17) ^ ROR32(x, 19) ^ ((x) >> 10))
#define M_STEP(m0,m1,m9,m14) ((m0) += s0(m1) + (m9) + s1(m14))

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
constant u32 C_EA = 0x9cbf5a55u, NEG_C_A1 = 0x03f777b3u;
constant u32 O1_HK = IV6 + K256[1], O2_HK = IV5 + K256[2], O3_HK = IV4 + K256[3];
constant u32 IV4_XOR_IV5 = IV4 ^ IV5, IV0_XOR_IV1 = IV0 ^ IV1, IV0_AND_IV1 = IV0 & IV1;

// Exact 90,784-byte aligned job struct (100% binary-compatible with host ABI)
//   sym_slot_mask[0..15]  = 512-bit half-cell mask (`hc_mask512`, Flat & Wing-2)
//   sym_slot_mask[32..63] = 1024-bit quarter-cell mask (`hc_mask1024`, Flat & Wing-2)
//   sym_slot_mask[64..71] = 256-bit odd-half-cell mask (`hc_mask256`, Flat 0x800000 S<=126)
struct SegWitGpuJob {
    u32 n_seq, m_steps, base_lt, lo16, width16, lo_half, width_half, n_targ;
    u32 l32_margin, mode_align, lo_sym_half, width_sym_half;
    u64 l_floor[4], l_bound[4];
    u32 w_a_base[16], w_b_base[16], kwa_c[8], kwb_c[12], wa_c[8], wb_c[8];
    uint4 mid_a_f[512][2], pre_a_f[512][2], mid_b_f[512][2], pre_b_prev[512][2];
    u32 l1_bmp[2048], l1_bmp_iabs[1024], sym_slot_mask[256], pad_extra[8], targ32[320];
    u64 targ256[320][4];
};
struct SegWitGpuArgs { u32 base_pair, n_tgs, mode_flags, max_out; };
struct SegWitGpuHit  { u32 seq_idx, lt, diff32, a64p_a; };

#define RND(a,b,c,d,e,f,g,h,kw) do { \
    u32 t1_ = ((h) + (kw)) + CH_ANDOR(e, f, g) + S1(e); \
    u32 t2_ = S0(a) + MAJ_2B(a, b, c); \
    (d) += t1_; (h) = t1_ + t2_; \
} while (0)
#define RND_K(a,b,c,d,e,f,g,h,kc,wv) do { \
    u32 t1_ = (((h) + (kc)) + (wv)) + CH_ANDOR(e, f, g) + S1(e); \
    u32 t2_ = S0(a) + MAJ_2B(a, b, c); \
    (d) += t1_; (h) = t1_ + t2_; \
} while (0)

static inline u32 outer_ao(u32 a1_out, u32 m1, u32 m2, u32 m3, u32 m4, u32 m5, u32 m6, u32 m7) {
    u32 m0, m8 = 0x80000000u, m9, m10, m11, m12, m13, m14, m15 = 256u;
    u32 a = a1_out, b = IV0, c = IV1, d = IV2, e = a1_out + C_EA, f = IV4, g = IV5, h;
    { u32 t1_ = O1_HK + S1(e) + (IV5 ^ (e & IV4_XOR_IV5)) + m1; u32 t2_ = S0(a) + (IV0_AND_IV1 ^ (a & IV0_XOR_IV1)); d += t1_; h = t1_ + t2_; }
    { u32 t1_ = O2_HK + S1(d) + CH_ANDOR(d, e, IV4) + m2; u32 t2_ = S0(h) + MAJ_2B(h, a, IV0); c += t1_; g = t1_ + t2_; }
    { u32 t1_ = O3_HK + S1(c) + CH_ANDOR(c, d, e) + m3; u32 t2_ = S0(g) + MAJ_2B(g, h, a); b += t1_; f = t1_ + t2_; }
    RND_K(f,g,h,a,b,c,d,e, K256[4], m4); RND_K(e,f,g,h,a,b,c,d, K256[5], m5);
    RND_K(d,e,f,g,h,a,b,c, K256[6], m6); RND_K(c,d,e,f,g,h,a,b, K256[7], m7);
    RND(b,c,d,e,f,g,h,a, 0x5807aa98u);   RND(a,b,c,d,e,f,g,h, K256[9]);
    RND(h,a,b,c,d,e,f,g, K256[10]);      RND(g,h,a,b,c,d,e,f, K256[11]);
    RND(f,g,h,a,b,c,d,e, K256[12]);      RND(e,f,g,h,a,b,c,d, K256[13]);
    RND(d,e,f,g,h,a,b,c, K256[14]);
    m0 = a1_out + s0(m1) + NEG_C_A1;
    RND(c,d,e,f,g,h,a,b, 0xc19bf274u);
    m1 += s0(m2) + 0x00a00000u;        RND_K(b,c,d,e,f,g,h,a, K256[16], m0);
    m2 += s0(m3) + s1(m0);             RND_K(a,b,c,d,e,f,g,h, K256[17], m1);
    m3 += s0(m4) + s1(m1);             RND_K(h,a,b,c,d,e,f,g, K256[18], m2);
    m4 += s0(m5) + s1(m2);             RND_K(g,h,a,b,c,d,e,f, K256[19], m3);
    m5 += s0(m6) + s1(m3);             RND_K(f,g,h,a,b,c,d,e, K256[20], m4);
    m6 += s0(m7) + 256u + s1(m4);      RND_K(e,f,g,h,a,b,c,d, K256[21], m5);
    m7 += 0x11002000u + m0 + s1(m5);   RND_K(d,e,f,g,h,a,b,c, K256[22], m6);
    m8 += m1 + s1(m6);                 RND_K(c,d,e,f,g,h,a,b, K256[23], m7);
    m9  = m2 + s1(m7);                 RND_K(b,c,d,e,f,g,h,a, K256[24], m8);
    m10 = m3 + s1(m8);                 RND_K(a,b,c,d,e,f,g,h, K256[25], m9);
    m11 = m4 + s1(m9);                 RND_K(h,a,b,c,d,e,f,g, K256[26], m10);
    m12 = m5 + s1(m10);                RND_K(g,h,a,b,c,d,e,f, K256[27], m11);
    m13 = m6 + s1(m11);                RND_K(f,g,h,a,b,c,d,e, K256[28], m12);
    m14 = 0x00400022u + m7 + s1(m12);  RND_K(e,f,g,h,a,b,c,d, K256[29], m13);
    M_STEP(m15, m0, m8, m13);          RND_K(d,e,f,g,h,a,b,c, K256[30], m14);
    M_STEP(m0,m1,m9,m14);   RND_K(c,d,e,f,g,h,a,b, K256[31], m15);
    M_STEP(m1,m2,m10,m15);  RND_K(b,c,d,e,f,g,h,a, K256[32], m0);
    M_STEP(m2,m3,m11,m0);   RND_K(a,b,c,d,e,f,g,h, K256[33], m1);
    M_STEP(m3,m4,m12,m1);   RND_K(h,a,b,c,d,e,f,g, K256[34], m2);
    M_STEP(m4,m5,m13,m2);   RND_K(g,h,a,b,c,d,e,f, K256[35], m3);
    M_STEP(m5,m6,m14,m3);   RND_K(f,g,h,a,b,c,d,e, K256[36], m4);
    M_STEP(m6,m7,m15,m4);   RND_K(e,f,g,h,a,b,c,d, K256[37], m5);
    M_STEP(m7,m8,m0,m5);    RND_K(d,e,f,g,h,a,b,c, K256[38], m6);
    M_STEP(m8,m9,m1,m6);    RND_K(c,d,e,f,g,h,a,b, K256[39], m7);
    M_STEP(m9,m10,m2,m7);   RND_K(b,c,d,e,f,g,h,a, K256[40], m8);
    M_STEP(m10,m11,m3,m8);  RND_K(a,b,c,d,e,f,g,h, K256[41], m9);
    M_STEP(m11,m12,m4,m9);  RND_K(h,a,b,c,d,e,f,g, K256[42], m10);
    M_STEP(m12,m13,m5,m10); RND_K(g,h,a,b,c,d,e,f, K256[43], m11);
    M_STEP(m13,m14,m6,m11); RND_K(f,g,h,a,b,c,d,e, K256[44], m12);
    M_STEP(m14,m15,m7,m12); RND_K(e,f,g,h,a,b,c,d, K256[45], m13);
    M_STEP(m15,m0,m8,m13);  RND_K(d,e,f,g,h,a,b,c, K256[46], m14);
    M_STEP(m0,m1,m9,m14);   RND_K(c,d,e,f,g,h,a,b, K256[47], m15);
    M_STEP(m1,m2,m10,m15);  RND_K(b,c,d,e,f,g,h,a, K256[48], m0);
    M_STEP(m2,m3,m11,m0);   RND_K(a,b,c,d,e,f,g,h, K256[49], m1);
    M_STEP(m3,m4,m12,m1);   RND_K(h,a,b,c,d,e,f,g, K256[50], m2);
    M_STEP(m4,m5,m13,m2);   RND_K(g,h,a,b,c,d,e,f, K256[51], m3);
    M_STEP(m5,m6,m14,m3);   RND_K(f,g,h,a,b,c,d,e, K256[52], m4);
    M_STEP(m6,m7,m15,m4);   RND_K(e,f,g,h,a,b,c,d, K256[53], m5);
    M_STEP(m7,m8,m0,m5);    RND_K(d,e,f,g,h,a,b,c, K256[54], m6);
    M_STEP(m8,m9,m1,m6);    RND_K(c,d,e,f,g,h,a,b, K256[55], m7);
    M_STEP(m9,m10,m2,m7);   RND_K(b,c,d,e,f,g,h,a, K256[56], m8);
    M_STEP(m10,m11,m3,m8);  RND_K(a,b,c,d,e,f,g,h, K256[57], m9);
    M_STEP(m11,m12,m4,m9);  RND_K(h,a,b,c,d,e,f,g, K256[58], m10);
    M_STEP(m12,m13,m5,m10); RND_K(g,h,a,b,c,d,e,f, K256[59], m11);
    M_STEP(m13,m14,m6,m11); RND_K(f,g,h,a,b,c,d,e, K256[60], m12);
    M_STEP(m14,m15,m7,m12); RND_K(e,f,g,h,a,b,c,d, K256[61], m13);
    u32 p1 = m15 + s0(m0) + m8;
    RND_K(d,e,f,g,h,a,b,c, K256[62], m14);
    u32 p2 = p1 + s1(m13) + b; u32 p3 = p2 + CH_ANDOR(g, h, a) + S1(g);
    return p3 + S0(c) + MAJ_2B(c, d, e);
}

static inline void gen_1in35_s48_c(device const u32 *wb, device const u32 *wc, u32 wa9, threadgroup u32 *d) {
    u32 m10 = wb[10], m15 = wb[15];
    u32 t16 = wc[0] + wa9;                               d[0] = t16;
    u32 t17 = wc[1];                                     d[1] = t17;
    u32 t18 = wb[2] + s0(wb[3]) + s1(t16);               d[2] = t18;
    u32 t19 = wc[2];                                     d[3] = t19;
    u32 t20 = wb[4] + s0(wb[5]) + s1(t18);               d[4] = t20;
    u32 t21 = wc[3];                                     d[5] = t21;
    u32 t22 = wb[6] + s0(wb[7]) + m15 + s1(t20);         d[6] = t22;
    u32 t23 = wc[6] + wa9;                               d[7] = t23;
    u32 t24 = wb[8] + s0(wa9) + t17 + s1(t22);           d[8] = t24;
    u32 t25 = wa9 + s0(m10) + t18 + s1(t23);             d[9] = t25;
    u32 t26 = m10 + t19 + s1(t24);                       d[10] = t26;
    u32 t27 = t20 + s1(t25);                             d[11] = t27;
    u32 t28 = t21 + s1(t26);                             d[12] = t28;
    u32 t29 = t22 + s1(t27);                             d[13] = t29;
    u32 t30 = s0(m15) + t23 + s1(t28);                   d[14] = t30;
    d[15]   = m15 + s0(t16) + t24 + s1(t29);
    for (int i = 16; i < 48; i++) {
        u32 wm16 = d[i - 16];
        d[i] = wm16 + s0(d[i - 15]) + d[i - 7] + s1(d[i - 2]);
        d[i - 16] = wm16 + K256[i];
    }
    for (int i = 32; i < 47; i++) d[i] += K256[16 + i];
}

// Optimal `uint2` 64-bit TG-load evaluator (`eval_c_u2`, optimal AGX throughput @ tg=128)
static inline u32 eval_c_u2(
    device const uint4 *mid_base, u32 mid_idx, uint4 p0, uint4 p1, u32 km15, u32 wa9, threadgroup const uint2 *kw24)
{
    u32 a = p1.w + wa9, b = p0.x, c = p0.y, d = p0.z;
    u32 e = p0.w + wa9, f = p1.x, g = p1.y, h = p1.z;
    { u32 t1_ = h + CH_ANDOR(e, f, g) + S1(e); u32 t2_ = S0(a) + MAJ_2B(a, b, c); d += t1_; h = t1_ + t2_; }
    RND(h,a,b,c,d,e,f,g, K256[11]); RND(g,h,a,b,c,d,e,f, K256[12]);
    RND(f,g,h,a,b,c,d,e, K256[13]); RND(e,f,g,h,a,b,c,d, K256[14]);
    RND(d,e,f,g,h,a,b,c, km15);
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < 20; t += 4) {
        uint2 k0 = kw24[t+0]; RND(c,d,e,f,g,h,a,b, k0.x); RND(b,c,d,e,f,g,h,a, k0.y);
        uint2 k1 = kw24[t+1]; RND(a,b,c,d,e,f,g,h, k1.x); RND(h,a,b,c,d,e,f,g, k1.y);
        uint2 k2 = kw24[t+2]; RND(g,h,a,b,c,d,e,f, k2.x); RND(f,g,h,a,b,c,d,e, k2.y);
        uint2 k3 = kw24[t+3]; RND(e,f,g,h,a,b,c,d, k3.x); RND(d,e,f,g,h,a,b,c, k3.y);
    }
    uint2 k20 = kw24[20]; RND(c,d,e,f,g,h,a,b, k20.x); RND(b,c,d,e,f,g,h,a, k20.y);
    uint2 k21 = kw24[21]; RND(a,b,c,d,e,f,g,h, k21.x); RND(h,a,b,c,d,e,f,g, k21.y);
    uint2 k22 = kw24[22]; RND(g,h,a,b,c,d,e,f, k22.x); RND(f,g,h,a,b,c,d,e, k22.y);
    uint2 k23 = kw24[23]; RND(e,f,g,h,a,b,c,d, k23.x);
    uint4 m0 = mid_base[mid_idx], m1 = mid_base[mid_idx + 1u];
    u32 u_p = c + m0.x + k23.y; u32 t1_p = u_p + CH_ANDOR(h, a, b) + S1(h);
    return outer_ao(t1_p + S0(d) + MAJ_2B(d, e, f), m0.y+d, m0.z+e, m0.w+f, g+t1_p+m1.x, m1.y+h, m1.z+a, m1.w+b);
}

static inline u32 eval_c_u1_const(
    constant uint4 *mid_base, u32 mid_idx, uint4 p0, uint4 p1, u32 km15, u32 wa9, threadgroup const u32 *kw48)
{
    u32 a = p1.w + wa9, b = p0.x, c = p0.y, d = p0.z;
    u32 e = p0.w + wa9, f = p1.x, g = p1.y, h = p1.z;
    { u32 t1_ = h + CH_ANDOR(e, f, g) + S1(e); u32 t2_ = S0(a) + MAJ_2B(a, b, c); d += t1_; h = t1_ + t2_; }
    RND(h,a,b,c,d,e,f,g, K256[11]); RND(g,h,a,b,c,d,e,f, K256[12]);
    RND(f,g,h,a,b,c,d,e, K256[13]); RND(e,f,g,h,a,b,c,d, K256[14]);
    RND(d,e,f,g,h,a,b,c, km15);
    _Pragma("clang loop unroll(full)")
    for (int t = 0; t < 40; t += 8) {
        RND(c,d,e,f,g,h,a,b, kw48[t+0]); RND(b,c,d,e,f,g,h,a, kw48[t+1]);
        RND(a,b,c,d,e,f,g,h, kw48[t+2]); RND(h,a,b,c,d,e,f,g, kw48[t+3]);
        RND(g,h,a,b,c,d,e,f, kw48[t+4]); RND(f,g,h,a,b,c,d,e, kw48[t+5]);
        RND(e,f,g,h,a,b,c,d, kw48[t+6]); RND(d,e,f,g,h,a,b,c, kw48[t+7]);
    }
    RND(c,d,e,f,g,h,a,b, kw48[40]); RND(b,c,d,e,f,g,h,a, kw48[41]);
    RND(a,b,c,d,e,f,g,h, kw48[42]); RND(h,a,b,c,d,e,f,g, kw48[43]);
    RND(g,h,a,b,c,d,e,f, kw48[44]); RND(f,g,h,a,b,c,d,e, kw48[45]);
    RND(e,f,g,h,a,b,c,d, kw48[46]);
    uint4 m0 = mid_base[mid_idx], m1 = mid_base[mid_idx + 1u];
    u32 u_p = c + m0.x + kw48[47]; u32 t1_p = u_p + CH_ANDOR(h, a, b) + S1(h);
    return outer_ao(t1_p + S0(d) + MAJ_2B(d, e, f), m0.y+d, m0.z+e, m0.w+f, g+t1_p+m1.x, m1.y+h, m1.z+a, m1.w+b);
}

/* ============================================================================
 * SPECIALIZED NOINLINE O(1) BITMASK COLD EMITTERS (ZERO BINARY SEARCH!)
 * ============================================================================ */
__attribute__((noinline))
static void emit_hc256_b16(
    u32 diff, u32 a64p_a, u32 seq_idx, u32 tg_id, u32 j,
    device const SegWitGpuJob *job, constant SegWitGpuArgs &args,
    device atomic_uint *hit_cnt, device SegWitGpuHit *hits)
{
    if ((args.mode_flags >> 1) & 1u) {
        u32 cell = (diff << 1) >> 24;
        if (!((job->sym_slot_mask[64u + (cell >> 5)] >> (cell & 31u)) & 1u)) return;
    }
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb0 = tile << 4;
    u32 lt = (job->base_lt | ((pair_idx & 0xFFFFu) << 8)) + ((sb0 + j) << 24);
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < args.max_out) hits[p] = {seq_idx, lt, diff, a64p_a};
}

__attribute__((noinline))
static void emit_hc1024_b16(
    u32 diff, u32 a64p_a, u32 seq_idx, u32 tg_id, u32 j, u32 shift_add,
    device const SegWitGpuJob *job, constant SegWitGpuArgs &args,
    device atomic_uint *hit_cnt, device SegWitGpuHit *hits)
{
    if ((args.mode_flags >> 1) & 1u) {
        u32 qc = ((diff << 1) + shift_add) >> 22;
        if (!((job->sym_slot_mask[32u + (qc >> 5)] >> (qc & 31u)) & 1u)) return;
    }
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb0 = tile << 4;
    u32 lt = (job->base_lt | ((pair_idx & 0xFFFFu) << 8)) + ((sb0 + j) << 24);
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < args.max_out) hits[p] = {seq_idx, lt, diff, a64p_a};
}

__attribute__((noinline))
static void emit_hc512_b16(
    u32 diff, u32 a64p_a, u32 seq_idx, u32 tg_id, u32 j, u32 shift_add,
    device const SegWitGpuJob *job, constant SegWitGpuArgs &args,
    device atomic_uint *hit_cnt, device SegWitGpuHit *hits)
{
    if ((args.mode_flags >> 1) & 1u) {
        u32 hc = ((diff << 1) + shift_add) >> 23;
        if (!((job->sym_slot_mask[hc >> 5] >> (hc & 31u)) & 1u)) return;
    }
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb0 = tile << 4;
    u32 lt = (job->base_lt | ((pair_idx & 0xFFFFu) << 8)) + ((sb0 + j) << 24);
    u32 p = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
    if (p < args.max_out) hits[p] = {seq_idx, lt, diff, a64p_a};
}

/* ============================================================================
 * BIT-EXACT VERIFICATION KERNEL (262,144 BIP-143 SHA-256d digests vs hashlib!)
 * ============================================================================ */
kernel void sw_verify_1in_35_35(
    device const SegWitGpuJob *job [[buffer(0)]], constant SegWitGpuArgs &args [[buffer(1)]],
    device u32 *out_buf [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    threadgroup uint2 s_kw[2][16][24];
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb0 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 wa9_0 = (job->w_a_base[9] | (b1 << 24) | (b2 << 16)) + (sb0 << 8);
    if (lid < 32u) {
        u32 sd = lid >> 4, idx = lid & 15u;
        gen_1in35_s48_c(sd ? job->w_b_base : job->w_a_base, sd ? job->wb_c : job->wa_c, wa9_0 + (idx << 8), (threadgroup u32*)s_kw[sd][idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    u32 lt0 = (job->base_lt | ((pair_idx & 0xFFFFu) << 8)) + (sb0 << 24);
    u32 km15a = job->wa_c[4], km15b = job->wb_c[4];
    device const uint4 *mid_base = &job->mid_a_f[0][0];
    u32 base_out = tg_id * 4096u;
    for (u32 k = 0; k < 2u; k++) {
        u32 seq_idx = lid + (k << 7);
        uint4 pa0 = job->pre_a_f[seq_idx][0], pa1 = job->pre_a_f[seq_idx][1];
        uint4 pb0 = job->pre_b_prev[seq_idx][0], pb1 = job->pre_b_prev[seq_idx][1];
        for (u32 j = 0; j < 16u; j++) {
            u32 wa9 = wa9_0 + (j << 8);
            u32 res_a = 0u, res_b = 0u;
            _Pragma("clang loop unroll(disable)")
            for (u32 side = 0u; side < 2u; side++) {
                u32 st_idx = (side << 11) + (seq_idx << 1);
                uint4 p0 = (side == 0u) ? pa0 : pb0;
                uint4 p1 = (side == 0u) ? pa1 : pb1;
                u32 km15 = (side == 0u) ? km15a : km15b;
                u32 outv = eval_c_u2(mid_base, st_idx, p0, p1, km15, wa9, s_kw[side][j]);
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
 * PRODUCTION SEGWIT KERNELS (`eval_c_u1`, 0 AIR ALLOCAS, < 32 KB __TEXT)
 * ============================================================================ */
#define FILT_ODD_D57  (((diff + 0x00400046u) & 0x007FFFFFu) < 141u)
#define FILT_ODD_D56  (((diff + 0x00400006u) & 0x007FFFFFu) < 13u)
#define FILT_HC_D57   (((diff + 70u) & 0x003FFFFFu) < 141u)
#define FILT_HC_D56   (((diff + 6u)  & 0x003FFFFFu) < 13u)

#define DEFINE_SW_KERNEL(KNAME, FILT_EXPR, EMIT_CALL) \
kernel void KNAME( \
    device const SegWitGpuJob *job [[buffer(0)]], constant SegWitGpuArgs &args [[buffer(1)]], \
    device atomic_uint *hit_cnt [[buffer(2)]], device SegWitGpuHit *hits [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) \
{ \
    if (tg_id >= args.n_tgs) return; \
    threadgroup uint2 s_kw[2][16][24]; \
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb0 = tile << 4; \
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu; \
    u32 wa9_0 = (job->w_a_base[9] | (b1 << 24) | (b2 << 16)) + (sb0 << 8); \
    if (lid < 32u) { \
        u32 sd = lid >> 4, idx = lid & 15u; \
        gen_1in35_s48_c(sd ? job->w_b_base : job->w_a_base, sd ? job->wb_c : job->wa_c, wa9_0 + (idx << 8), (threadgroup u32*)s_kw[sd][idx]); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    u32 km15a = job->wa_c[4], km15b = job->wb_c[4]; \
    device const uint4 *mid_base = &job->mid_a_f[0][0]; \
    for (u32 k = 0; k < 2u; k++) { \
        u32 seq_idx = lid + (k << 7); \
        uint4 pa0 = job->pre_a_f[seq_idx][0], pa1 = job->pre_a_f[seq_idx][1]; \
        uint4 pb0 = job->pre_b_prev[seq_idx][0], pb1 = job->pre_b_prev[seq_idx][1]; \
        for (u32 j = 0; j < 16u; j++) { \
            u32 wa9 = wa9_0 + (j << 8); \
            u32 res_a = 0u, res_b = 0u; \
            _Pragma("clang loop unroll(disable)") \
            for (u32 side = 0u; side < 2u; side++) { \
                u32 st_idx = (side << 11) + (seq_idx << 1); \
                uint4 p0 = (side == 0u) ? pa0 : pb0; \
                uint4 p1 = (side == 0u) ? pa1 : pb1; \
                u32 km15 = (side == 0u) ? km15a : km15b; \
                u32 outv = eval_c_u2(mid_base, st_idx, p0, p1, km15, wa9, s_kw[side][j]); \
                if (side == 0u) res_a = outv; else res_b = outv; \
            } \
            u32 diff = res_b - res_a; \
            if (__builtin_expect((FILT_EXPR), 0)) { \
                EMIT_CALL; \
            } \
        } \
    } \
}

// 0. Primary Flat S<=126 D=57 (23-bit odd-halfcell + O(1) hc_mask256, covers flat half-cell pools S<=126!)
DEFINE_SW_KERNEL(sw_compact_s126_d57, FILT_ODD_D57,
    emit_hc256_b16(diff, res_a, seq_idx, tg_id, j, job, args, hit_cnt, hits))

// 1. Primary Flat S<=126 D=56 (23-bit odd-halfcell + O(1) hc_mask256, covers h=9 Flat99/CS-Flat97!)
DEFINE_SW_KERNEL(sw_compact_s126_d56, FILT_ODD_D56,
    emit_hc256_b16(diff, res_a, seq_idx, tg_id, j, job, args, hit_cnt, hits))

// 2. Primary Wing-2 N<=157 D=57 (O(1) hc_mask1024 quarter-cell, ZERO binary search! Covers Wing-2 N=157 / CoSig-Wing-2 N=155!)
DEFINE_SW_KERNEL(sw_wing2_hc1024_d57, FILT_HC_D57,
    emit_hc1024_b16(diff, res_a, seq_idx, tg_id, j, 142u, job, args, hit_cnt, hits))

// 3. Primary Wing-2 N<=157 D=56 (O(1) hc_mask1024 quarter-cell, covers h=9 Wing-2!)
DEFINE_SW_KERNEL(sw_wing2_hc1024_d56, FILT_HC_D56,
    emit_hc1024_b16(diff, res_a, seq_idx, tg_id, j, 14u, job, args, hit_cnt, hits))

// 4. General Half-Cell D=57 (1-cycle immediate 70u + O(1) hc_mask512, covers BOTH Flat S<=126 & Wing-2 N<=157!)
DEFINE_SW_KERNEL(sw_hc512_d57, FILT_HC_D57,
    emit_hc512_b16(diff, res_a, seq_idx, tg_id, j, 142u, job, args, hit_cnt, hits))

// 5. General Half-Cell D=56 (1-cycle immediate 6u + O(1) hc_mask512!)
DEFINE_SW_KERNEL(sw_hc512_d56, FILT_HC_D56,
    emit_hc512_b16(diff, res_a, seq_idx, tg_id, j, 14u, job, args, hit_cnt, hits))

// 6. High-occupancy DEFB=1 + tg=256 (maxTG=832, 768 threads/core) + dedicated 32 KB constant cache!
kernel void sw_compact_s126_d57_c32k(
    device const SegWitGpuJob *job [[buffer(0)]], constant SegWitGpuArgs &args [[buffer(1)]],
    device atomic_uint *hit_cnt [[buffer(2)]], device SegWitGpuHit *hits [[buffer(3)]],
    constant uint4 *mp32k [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{
    if (tg_id >= args.n_tgs) return;
    threadgroup u32 s_kw[2][16][48];
    u32 tile = tg_id & 3u, pair_idx = args.base_pair + (tg_id >> 2), sb0 = tile << 4;
    u32 b1 = pair_idx & 0xFFu, b2 = (pair_idx >> 8) & 0xFFu;
    u32 wa9_0 = (job->w_a_base[9] | (b1 << 24) | (b2 << 16)) + (sb0 << 8);
    if (lid < 32u) {
        u32 sd = lid >> 4, idx = lid & 15u;
        gen_1in35_s48_c(sd ? job->w_b_base : job->w_a_base, sd ? job->wb_c : job->wa_c, wa9_0 + (idx << 8), s_kw[sd][idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    u32 km15a = job->wa_c[4], km15b = job->wb_c[4];
    for (u32 j = 0; j < 16u; j++) {
        u32 wa9 = wa9_0 + (j << 8);
        u32 res_a = 0u, res_b = 0u;
        _Pragma("clang loop unroll(disable)")
        for (u32 side = 0u; side < 2u; side++) {
            u32 st_idx = (side << 9) + (lid << 1);
            uint4 p0 = mp32k[1024u + st_idx];
            uint4 p1 = mp32k[1025u + st_idx];
            u32 km15 = (side == 0u) ? km15a : km15b;
            u32 outv = eval_c_u1_const(mp32k, st_idx, p0, p1, km15, wa9, s_kw[side][j]);
            if (side == 0u) res_a = outv; else res_b = outv;
        }
        u32 diff = res_b - res_a;
        if (__builtin_expect(FILT_ODD_D57, 0)) emit_hc256_b16(diff, res_a, lid, tg_id, j, job, args, hit_cnt, hits);
    }
}

/* ============================================================================
 * ON-GPU ADVERSARIAL BORROW-BOUNDARY & Q-WRAP FILTER TORTURE (1,200,000 pairs)
 * ============================================================================ */
kernel void sw_torture_filters(
    device const SegWitGpuJob *job [[buffer(0)]],
    device const u32 *pairs [[buffer(1)]],
    constant SegWitGpuArgs &args [[buffer(2)]],
    device atomic_uint *pass_cnt [[buffer(3)]],
    device u32 *out_flags [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= args.n_tgs) return;
    u32 a = pairs[2u * gid + 0u];
    u32 b = pairs[2u * gid + 1u];
    u32 diff = b - a;
    u32 u32v = diff << 1;
    bool pass = false;
    if (args.mode_flags == 0u || args.mode_flags == 4u) {
        if (FILT_ODD_D57) {
            u32 cell = u32v >> 24;
            pass = ((job->sym_slot_mask[64u + (cell >> 5)] >> (cell & 31u)) & 1u) != 0u;
        }
    } else if (args.mode_flags == 1u) {
        if (FILT_ODD_D56) {
            u32 cell = u32v >> 24;
            pass = ((job->sym_slot_mask[64u + (cell >> 5)] >> (cell & 31u)) & 1u) != 0u;
        }
    } else if (args.mode_flags == 2u) {
        if (FILT_HC_D57) {
            u32 qc = (u32v + 142u) >> 22;
            pass = ((job->sym_slot_mask[32u + (qc >> 5)] >> (qc & 31u)) & 1u) != 0u;
        }
    } else if (args.mode_flags == 3u) {
        if (FILT_HC_D56) {
            u32 qc = (u32v + 14u) >> 22;
            pass = ((job->sym_slot_mask[32u + (qc >> 5)] >> (qc & 31u)) & 1u) != 0u;
        }
    } else {
        if (FILT_HC_D57) {
            u32 hc = (u32v + 142u) >> 23;
            pass = ((job->sym_slot_mask[hc >> 5] >> (hc & 31u)) & 1u) != 0u;
        }
    }
    out_flags[gid] = pass ? 1u : 0u;
    if (pass) atomic_fetch_add_explicit(pass_cnt, 1u, memory_order_relaxed);
}
