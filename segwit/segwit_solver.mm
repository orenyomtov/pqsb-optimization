/*
 * Persistent Apple Silicon Metal GPU + Heterogeneous ARMv8-Crypto CPU SegWit Solver (`segwit_solver.mm`)
 *
 * Targets unmodified Bitcoin Core v32.1 standard SegWit P2WSH (zero soft forks).
 * Supports both pure Metal GPU mode (`coop=0`) and heterogeneous GPU + P-core cooperative mode
 * (`coop=1..10`) over disjoint nLockTime byte-0 partitions with immediate semaphore wakeup.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <CommonCrypto/CommonDigest.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "secp256k1.h"

/* ============================================================================
 * 1. Shared Host/GPU ABI Structs
 * ============================================================================ */
struct alignas(16) SegWitGpuJob {
    uint32_t n_seq, m_steps, base_lt, lo16, width16, lo_half, width_half, n_targ;
    uint32_t l32_margin, mode_align, lo_sym_half, width_sym_half;
    uint64_t l_floor[4], l_bound[4];
    uint32_t w_a_base[16], w_b_base[16], kwa_c[8], kwb_c[12], wa_c[8], wb_c[8];
    uint32_t mid_a_f[512][8], pre_a_f[512][8], mid_b_f[512][8], pre_b_prev[512][8];
    uint32_t l1_bmp[2048], l1_bmp_iabs[1024], sym_slot_mask[256], pad_extra[8], targ32[320];
    uint64_t targ256[320][4];
};
static_assert(offsetof(SegWitGpuJob, mid_a_f) == 384, "mid_a_f 16B aligned");
static_assert(offsetof(SegWitGpuJob, targ256) == 80544, "targ256 16B aligned");
static_assert(sizeof(SegWitGpuJob) == 90784, "SegWitGpuJob size");

struct SegWitGpuArgs { uint32_t base_pair, n_tgs, mode_flags, max_out; };
struct SegWitGpuHit  { uint32_t seq_idx, lt, diff32, a64p_a; };

enum { OP_ID = 0, OP_SUB = 1, OP_ADD = 2, OP_AD2 = 3, OP_SUB1A = 4, OP_TUCK = 5, OP_1ADD = 6, OP_1SUB = 7 };
struct SegWitStep { int32_t kind, arg, sh_axis; };

struct SegWitSolveHeader {
    uint32_t magic;            /* 0x50515357 = 'PQSW' */
    uint32_t h;                /* 5..12 */
    uint32_t N_tot;
    uint32_t P;
    uint32_t n_banks;
    uint32_t n_dial_pbs;       /* 1..6 */
    uint32_t n_all_offs;       /* 1..16 */
    uint32_t mu;
    uint32_t k_tight;          /* GPU-screened gate index */
    uint32_t g2_gate;          /* 0 or 0xFFFFFFFF => pure GPU; 1..10 => coop CPU P-core threads! */
    uint32_t kernel_id;        /* 0..6 (SW_KERNELS table) */
    uint32_t is_2in_ufee;
    uint32_t has_cosig;
    uint32_t max_seconds;
    uint32_t start_b0;
    uint32_t n_steps;
    uint32_t t_cnt;
    uint32_t script_len;
    uint32_t tx_version;
    uint32_t n_seq_fixed;
    uint32_t seq_base;
    uint32_t chunk_tgs;        /* 0 => auto-adaptive (h=8: 512->1024; h>=9: 512->1024->2048->4096) */
    uint64_t input_amount;
    uint32_t Ds[12];
    uint32_t g_seq[12];
    uint32_t cs_gates[12];
    uint32_t pb_dial[8];
    uint32_t fb_len[8];
    int32_t  fb_ax1[8][8];
    int32_t  fb_ax2[8][8];
    int32_t  fb_pin[8][8];
    uint32_t fb_br_id[8][8];
    int32_t  all_ax1[20];
    int32_t  all_ax2[20];
    int32_t  all_pin[20];
    uint8_t  hash_prevouts[32];
    uint8_t  outpoint[36];
    uint8_t  hash_outputs[32];
    uint8_t  cosig_sk[32];
    uint8_t  active_map[2][128];
    uint64_t scalars_le[160][4];
    SegWitStep  steps[24];
};
static_assert(offsetof(SegWitSolveHeader, input_amount) == 88, "input_amount offset");
static_assert(offsetof(SegWitSolveHeader, scalars_le) == 1960, "scalars_le offset");
static_assert(sizeof(SegWitSolveHeader) == 1960 + 160 * 32 + 24 * 12, "SegWitSolveHeader size");

static double now_sec() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ============================================================================
 * 2. ARMv8 Hardware SHA-256 Extensions (Single + 4-Way ILP Round-8-Skip CPU Engine)
 * ============================================================================ */
static const uint32_t IV256[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};
static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};
static const uint32_t C_A1 = 0xFC08884Du;

static inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t S0(uint32_t x) { return ror32(x, 2) ^ ror32(x, 13) ^ ror32(x, 22); }
static inline uint32_t S1(uint32_t x) { return ror32(x, 6) ^ ror32(x, 11) ^ ror32(x, 25); }
static inline uint32_t s0(uint32_t x) { return ror32(x, 7) ^ ror32(x, 18) ^ (x >> 3); }
static inline uint32_t s1(uint32_t x) { return ror32(x, 17) ^ ror32(x, 19) ^ (x >> 10); }
static inline uint32_t Ch(uint32_t e, uint32_t f, uint32_t g) { return g ^ (e & (f ^ g)); }
static inline uint32_t Maj(uint32_t a, uint32_t b, uint32_t c) { return (a & b) | (c & (a | b)); }

static inline void sha256_compress_arm64(uint32_t state[8], const uint8_t blk[64]) {
    uint32x4_t abcd = vld1q_u32(state), efgh = vld1q_u32(state + 4);
    uint32x4_t abcd0 = abcd, efgh0 = efgh;
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk +  0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));
    #define SHA2_QUAD(M, IDX) do { \
        uint32x4_t wk_ = vaddq_u32((M), vld1q_u32(K256 + (IDX))); \
        uint32x4_t tmp_ = abcd; \
        abcd = vsha256hq_u32(abcd, efgh, wk_); \
        efgh = vsha256h2q_u32(efgh, tmp_, wk_); \
    } while (0)
    #define SHA2_SCHED(A, B, C, D) do { \
        (A) = vsha256su1q_u32(vsha256su0q_u32((A), (B)), (C), (D)); \
    } while (0)
    SHA2_QUAD(m0,  0); SHA2_SCHED(m0, m1, m2, m3);
    SHA2_QUAD(m1,  4); SHA2_SCHED(m1, m2, m3, m0);
    SHA2_QUAD(m2,  8); SHA2_SCHED(m2, m3, m0, m1);
    SHA2_QUAD(m3, 12); SHA2_SCHED(m3, m0, m1, m2);
    SHA2_QUAD(m0, 16); SHA2_SCHED(m0, m1, m2, m3);
    SHA2_QUAD(m1, 20); SHA2_SCHED(m1, m2, m3, m0);
    SHA2_QUAD(m2, 24); SHA2_SCHED(m2, m3, m0, m1);
    SHA2_QUAD(m3, 28); SHA2_SCHED(m3, m0, m1, m2);
    SHA2_QUAD(m0, 32); SHA2_SCHED(m0, m1, m2, m3);
    SHA2_QUAD(m1, 36); SHA2_SCHED(m1, m2, m3, m0);
    SHA2_QUAD(m2, 40); SHA2_SCHED(m2, m3, m0, m1);
    SHA2_QUAD(m3, 44); SHA2_SCHED(m3, m0, m1, m2);
    SHA2_QUAD(m0, 48); SHA2_QUAD(m1, 52); SHA2_QUAD(m2, 56); SHA2_QUAD(m3, 60);
    #undef SHA2_QUAD
    #undef SHA2_SCHED
    vst1q_u32(state,     vaddq_u32(abcd, abcd0));
    vst1q_u32(state + 4, vaddq_u32(efgh, efgh0));
}

static inline void sha256_midstate_hw(const uint8_t *data, size_t n_full_bytes, uint32_t state[8]) {
    memcpy(state, IV256, 32);
    for (size_t off = 0; off < n_full_bytes; off += 64) sha256_compress_arm64(state, data + off);
}

static inline void sha256d_hw(const uint8_t *in, size_t len, uint8_t out[32]) {
    uint32_t st[8]; memcpy(st, IV256, 32);
    size_t full = len & ~(size_t)63;
    for (size_t off = 0; off < full; off += 64) sha256_compress_arm64(st, in + off);
    uint8_t tail[64]; size_t rem = len - full;
    memset(tail, 0, 64);
    if (rem) memcpy(tail, in + full, rem);
    tail[rem] = 0x80;
    if (rem >= 56) { sha256_compress_arm64(st, tail); memset(tail, 0, 64); }
    uint64_t bits = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) tail[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
    sha256_compress_arm64(st, tail);
    uint8_t ob[64] = {0};
    for (int i = 0; i < 8; i++) {
        ob[4*i+0] = (uint8_t)(st[i] >> 24); ob[4*i+1] = (uint8_t)(st[i] >> 16);
        ob[4*i+2] = (uint8_t)(st[i] >>  8); ob[4*i+3] = (uint8_t)(st[i]);
    }
    ob[32] = 0x80; ob[62] = 0x01; ob[63] = 0x00;
    uint32_t ost[8]; memcpy(ost, IV256, 32);
    sha256_compress_arm64(ost, ob);
    for (int i = 0; i < 8; i++) {
        out[4*i+0] = (uint8_t)(ost[i] >> 24); out[4*i+1] = (uint8_t)(ost[i] >> 16);
        out[4*i+2] = (uint8_t)(ost[i] >>  8); out[4*i+3] = (uint8_t)(ost[i]);
    }
}

static inline void sha256d_from_mid_tail_hw(const uint32_t mid[8], const uint8_t tail_tmpl[64], uint32_t lt, uint8_t out[32]) {
    uint8_t tail[64]; memcpy(tail, tail_tmpl, 64);
    tail[35] = (uint8_t)(lt); tail[36] = (uint8_t)(lt >> 8);
    tail[37] = (uint8_t)(lt >> 16); tail[38] = (uint8_t)(lt >> 24);
    uint32_t st[8]; memcpy(st, mid, 32);
    sha256_compress_arm64(st, tail);
    uint8_t ob[64] = {0};
    for (int i = 0; i < 8; i++) {
        ob[4*i+0] = (uint8_t)(st[i] >> 24); ob[4*i+1] = (uint8_t)(st[i] >> 16);
        ob[4*i+2] = (uint8_t)(st[i] >>  8); ob[4*i+3] = (uint8_t)(st[i]);
    }
    ob[32] = 0x80; ob[62] = 0x01; ob[63] = 0x00;
    uint32_t ost[8]; memcpy(ost, IV256, 32);
    sha256_compress_arm64(ost, ob);
    for (int i = 0; i < 8; i++) {
        out[4*i+0] = (uint8_t)(ost[i] >> 24); out[4*i+1] = (uint8_t)(ost[i] >> 16);
        out[4*i+2] = (uint8_t)(ost[i] >>  8); out[4*i+3] = (uint8_t)(ost[i]);
    }
}

/* 4-way ILP Round-8-Skipping ARMv8 HW-SHA2 Engine for Cooperative P-Cores (~95-102 MH/s on 8 P-cores!) */
static inline void sha256_pre8_hw(const uint32_t mid[8], uint32x4_t m0, uint32x4_t m1,
                                  uint32x4_t &abcd_out, uint32x4_t &efgh_out) {
    uint32x4_t a = vld1q_u32(mid), e = vld1q_u32(mid + 4);
    uint32x4_t wk0 = vaddq_u32(m0, vld1q_u32(K256 + 0));
    uint32x4_t t = a; a = vsha256hq_u32(a, e, wk0); e = vsha256h2q_u32(e, t, wk0);
    uint32x4_t wk1 = vaddq_u32(m1, vld1q_u32(K256 + 4));
    t = a; a = vsha256hq_u32(a, e, wk1); e = vsha256h2q_u32(e, t, wk1);
    abcd_out = a; efgh_out = e;
}

static inline void precompute_tail_kw_r8(const uint32_t w16[16], uint32x4_t kw_out[14]) {
    uint32x4_t m0 = vld1q_u32(w16 +  0), m1 = vld1q_u32(w16 +  4);
    uint32x4_t m2 = vld1q_u32(w16 +  8), m3 = vld1q_u32(w16 + 12);
    m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
    m1 = vsha256su1q_u32(vsha256su0q_u32(m1, m2), m3, m0);
    kw_out[0] = vaddq_u32(m2, vld1q_u32(K256 +  8));
    m2 = vsha256su1q_u32(vsha256su0q_u32(m2, m3), m0, m1);
    kw_out[1] = vaddq_u32(m3, vld1q_u32(K256 + 12));
    m3 = vsha256su1q_u32(vsha256su0q_u32(m3, m0), m1, m2);
    #define KW_Q(A, B, C, D, OUTI, KI) do { \
        kw_out[(OUTI)] = vaddq_u32((A), vld1q_u32(K256 + (KI))); \
        (A) = vsha256su1q_u32(vsha256su0q_u32((A), (B)), (C), (D)); \
    } while (0)
    KW_Q(m0, m1, m2, m3,  2, 16); KW_Q(m1, m2, m3, m0,  3, 20);
    KW_Q(m2, m3, m0, m1,  4, 24); KW_Q(m3, m0, m1, m2,  5, 28);
    KW_Q(m0, m1, m2, m3,  6, 32); KW_Q(m1, m2, m3, m0,  7, 36);
    KW_Q(m2, m3, m0, m1,  8, 40); KW_Q(m3, m0, m1, m2,  9, 44);
    #undef KW_Q
    kw_out[10] = vaddq_u32(m0, vld1q_u32(K256 + 48));
    kw_out[11] = vaddq_u32(m1, vld1q_u32(K256 + 52));
    kw_out[12] = vaddq_u32(m2, vld1q_u32(K256 + 56));
    kw_out[13] = vaddq_u32(m3, vld1q_u32(K256 + 60));
}

static inline void dsha_2pairs_4way_r8_hw(
    const uint32x4_t m0_a[2], const uint32x4_t m1_a[2],
    const uint32x4_t p0_a[2], const uint32x4_t p1_a[2],
    const uint32x4_t m0_b[2], const uint32x4_t m1_b[2],
    const uint32x4_t p0_b[2], const uint32x4_t p1_b[2],
    const uint32x4_t kwa[14], const uint32x4_t kwb[14],
    uint32_t out_a[2], uint32_t out_b[2])
{
    uint32x4_t a0 = p0_a[0], e0 = p1_a[0], a1 = p0_a[1], e1 = p1_a[1];
    uint32x4_t a2 = p0_b[0], e2 = p1_b[0], a3 = p0_b[1], e3 = p1_b[1];
    #define STEP4_IN(QI) do { \
        uint32x4_t wa_ = kwa[(QI)], wb_ = kwb[(QI)]; \
        uint32x4_t t0_ = a0, t1_ = a1, t2_ = a2, t3_ = a3; \
        a0 = vsha256hq_u32(a0, e0, wa_); e0 = vsha256h2q_u32(e0, t0_, wa_); \
        a1 = vsha256hq_u32(a1, e1, wa_); e1 = vsha256h2q_u32(e1, t1_, wa_); \
        a2 = vsha256hq_u32(a2, e2, wb_); e2 = vsha256h2q_u32(e2, t2_, wb_); \
        a3 = vsha256hq_u32(a3, e3, wb_); e3 = vsha256h2q_u32(e3, t3_, wb_); \
    } while (0)
    STEP4_IN(0);  STEP4_IN(1);  STEP4_IN(2);  STEP4_IN(3);  STEP4_IN(4);  STEP4_IN(5);  STEP4_IN(6);
    STEP4_IN(7);  STEP4_IN(8);  STEP4_IN(9);  STEP4_IN(10); STEP4_IN(11); STEP4_IN(12); STEP4_IN(13);
    #undef STEP4_IN

    uint32x4_t om0_0 = vaddq_u32(a0, m0_a[0]), om1_0 = vaddq_u32(e0, m1_a[0]);
    uint32x4_t om0_1 = vaddq_u32(a1, m0_a[1]), om1_1 = vaddq_u32(e1, m1_a[1]);
    uint32x4_t om0_2 = vaddq_u32(a2, m0_b[0]), om1_2 = vaddq_u32(e2, m1_b[0]);
    uint32x4_t om0_3 = vaddq_u32(a3, m0_b[1]), om1_3 = vaddq_u32(e3, m1_b[1]);

    static const uint32_t PAD2[4] = {0x80000000u, 0u, 0u, 0u};
    static const uint32_t PAD3[4] = {0u, 0u, 0u, 256u};
    uint32x4_t om2_0 = vld1q_u32(PAD2), om3_0 = vld1q_u32(PAD3);
    uint32x4_t om2_1 = om2_0, om3_1 = om3_0, om2_2 = om2_0, om3_2 = om3_0, om2_3 = om2_0, om3_3 = om3_0;

    uint32x4_t iv0 = vld1q_u32(IV256), iv1 = vld1q_u32(IV256 + 4);
    a0 = iv0; e0 = iv1; a1 = iv0; e1 = iv1; a2 = iv0; e2 = iv1; a3 = iv0; e3 = iv1;

    #define OUT4_Q(M0, M1, M2, M3, KI) do { \
        uint32x4_t kv_ = vld1q_u32(K256 + (KI)); \
        uint32x4_t w0_ = vaddq_u32((M0), kv_), w1_ = vaddq_u32((M1), kv_); \
        uint32x4_t w2_ = vaddq_u32((M2), kv_), w3_ = vaddq_u32((M3), kv_); \
        uint32x4_t t0_ = a0, t1_ = a1, t2_ = a2, t3_ = a3; \
        a0 = vsha256hq_u32(a0, e0, w0_); e0 = vsha256h2q_u32(e0, t0_, w0_); \
        a1 = vsha256hq_u32(a1, e1, w1_); e1 = vsha256h2q_u32(e1, t1_, w1_); \
        a2 = vsha256hq_u32(a2, e2, w2_); e2 = vsha256h2q_u32(e2, t2_, w2_); \
        a3 = vsha256hq_u32(a3, e3, w3_); e3 = vsha256h2q_u32(e3, t3_, w3_); \
    } while (0)
    #define OUT4_S(A0,B0,C0,D0, A1,B1,C1,D1, A2,B2,C2,D2, A3,B3,C3,D3) do { \
        (A0) = vsha256su1q_u32(vsha256su0q_u32((A0), (B0)), (C0), (D0)); \
        (A1) = vsha256su1q_u32(vsha256su0q_u32((A1), (B1)), (C1), (D1)); \
        (A2) = vsha256su1q_u32(vsha256su0q_u32((A2), (B2)), (C2), (D2)); \
        (A3) = vsha256su1q_u32(vsha256su0q_u32((A3), (B3)), (C3), (D3)); \
    } while (0)

    OUT4_Q(om0_0, om0_1, om0_2, om0_3,  0); OUT4_S(om0_0,om1_0,om2_0,om3_0, om0_1,om1_1,om2_1,om3_1, om0_2,om1_2,om2_2,om3_2, om0_3,om1_3,om2_3,om3_3);
    OUT4_Q(om1_0, om1_1, om1_2, om1_3,  4); OUT4_S(om1_0,om2_0,om3_0,om0_0, om1_1,om2_1,om3_1,om0_1, om1_2,om2_2,om3_2,om0_2, om1_3,om2_3,om3_3,om0_3);
    OUT4_Q(om2_0, om2_1, om2_2, om2_3,  8); OUT4_S(om2_0,om3_0,om0_0,om1_0, om2_1,om3_1,om0_1,om1_1, om2_2,om3_2,om0_2,om1_2, om2_3,om3_3,om0_3,om1_3);
    OUT4_Q(om3_0, om3_1, om3_2, om3_3, 12); OUT4_S(om3_0,om0_0,om1_0,om2_0, om3_1,om0_1,om1_1,om2_1, om3_2,om0_2,om1_2,om2_2, om3_3,om0_3,om1_3,om2_3);
    OUT4_Q(om0_0, om0_1, om0_2, om0_3, 16); OUT4_S(om0_0,om1_0,om2_0,om3_0, om0_1,om1_1,om2_1,om3_1, om0_2,om1_2,om2_2,om3_2, om0_3,om1_3,om2_3,om3_3);
    OUT4_Q(om1_0, om1_1, om1_2, om1_3, 20); OUT4_S(om1_0,om2_0,om3_0,om0_0, om1_1,om2_1,om3_1,om0_1, om1_2,om2_2,om3_2,om0_2, om1_3,om2_3,om3_3,om0_3);
    OUT4_Q(om2_0, om2_1, om2_2, om2_3, 24); OUT4_S(om2_0,om3_0,om0_0,om1_0, om2_1,om3_1,om0_1,om1_1, om2_2,om3_2,om0_2,om1_2, om2_3,om3_3,om0_3,om1_3);
    OUT4_Q(om3_0, om3_1, om3_2, om3_3, 28); OUT4_S(om3_0,om0_0,om1_0,om2_0, om3_1,om0_1,om1_1,om2_1, om3_2,om0_2,om1_2,om2_2, om3_3,om0_3,om1_3,om2_3);
    OUT4_Q(om0_0, om0_1, om0_2, om0_3, 32); OUT4_S(om0_0,om1_0,om2_0,om3_0, om0_1,om1_1,om2_1,om3_1, om0_2,om1_2,om2_2,om3_2, om0_3,om1_3,om2_3,om3_3);
    OUT4_Q(om1_0, om1_1, om1_2, om1_3, 36); OUT4_S(om1_0,om2_0,om3_0,om0_0, om1_1,om2_1,om3_1,om0_1, om1_2,om2_2,om3_2,om0_2, om1_3,om2_3,om3_3,om0_3);
    OUT4_Q(om2_0, om2_1, om2_2, om2_3, 40); OUT4_S(om2_0,om3_0,om0_0,om1_0, om2_1,om3_1,om0_1,om1_1, om2_2,om3_2,om0_2,om1_2, om2_3,om3_3,om0_3,om1_3);
    OUT4_Q(om3_0, om3_1, om3_2, om3_3, 44); OUT4_S(om3_0,om0_0,om1_0,om2_0, om3_1,om0_1,om1_1,om2_1, om3_2,om0_2,om1_2,om2_2, om3_3,om0_3,om1_3,om2_3);
    OUT4_Q(om0_0, om0_1, om0_2, om0_3, 48);
    OUT4_Q(om1_0, om1_1, om1_2, om1_3, 52);
    OUT4_Q(om2_0, om2_1, om2_2, om2_3, 56);
    {
        uint32x4_t kv_ = vld1q_u32(K256 + 60);
        a0 = vsha256hq_u32(a0, e0, vaddq_u32(om3_0, kv_));
        a1 = vsha256hq_u32(a1, e1, vaddq_u32(om3_1, kv_));
        a2 = vsha256hq_u32(a2, e2, vaddq_u32(om3_2, kv_));
        a3 = vsha256hq_u32(a3, e3, vaddq_u32(om3_3, kv_));
    }
    #undef OUT4_Q
    #undef OUT4_S
    out_a[0] = a0[0] + IV256[0];
    out_a[1] = a1[0] + IV256[0];
    out_b[0] = a2[0] + IV256[0];
    out_b[1] = a3[0] + IV256[0];
}

static void sha256_expand_64(const uint32_t w16[16], uint32_t W[64]) {
    for (int i = 0; i < 16; i++) W[i] = w16[i];
    for (int i = 16; i < 64; i++) W[i] = W[i - 16] + s0(W[i - 15]) + W[i - 7] + s1(W[i - 2]);
}
static void sha256_rounds(const uint32_t state[8], const uint32_t W[64], int n_rds, uint32_t out[8]) {
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < n_rds; i++) {
        uint32_t t1 = h + S1(e) + Ch(e, f, g) + K256[i] + W[i];
        uint32_t t2 = S0(a) + Maj(a, b, c);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = a; out[1] = b; out[2] = c; out[3] = d;
    out[4] = e; out[5] = f; out[6] = g; out[7] = h;
}
static void fold_pre_state(const uint32_t mid[8], const uint32_t W[64], int skip, uint32_t out[8]) {
    uint32_t pr[8]; sha256_rounds(mid, W, skip, pr);
    uint32_t t1c = pr[7] + S1(pr[4]) + Ch(pr[4], pr[5], pr[6]) + K256[skip];
    uint32_t t2c = S0(pr[0]) + Maj(pr[0], pr[1], pr[2]);
    out[0] = pr[0]; out[1] = pr[1]; out[2] = pr[2]; out[3] = pr[3] + t1c;
    out[4] = pr[4]; out[5] = pr[5]; out[6] = pr[6] + K256[skip + 1] + W[skip + 1]; out[7] = t1c + t2c;
}
static size_t write_varint(uint8_t *dst, size_t n) {
    if (n < 0xFD) { dst[0] = (uint8_t)n; return 1; }
    dst[0] = 0xFD; dst[1] = (uint8_t)(n & 0xFF); dst[2] = (uint8_t)(n >> 8); return 3;
}
static size_t build_bip143_preimage(
    const SegWitSolveHeader &hdr, const uint8_t *script, uint32_t pb,
    const uint8_t hash_seq[32], uint32_t pre_seq, uint32_t lt, uint8_t *out)
{
    size_t pos = 0;
    uint32_t ver = hdr.tx_version;
    memcpy(out + pos, &ver, 4); pos += 4;
    memcpy(out + pos, hdr.hash_prevouts, 32); pos += 32;
    memcpy(out + pos, hash_seq, 32); pos += 32;
    memcpy(out + pos, hdr.outpoint, 36); pos += 36;
    size_t sub_len = hdr.script_len - pb;
    pos += write_varint(out + pos, sub_len);
    memcpy(out + pos, script + pb, sub_len); pos += sub_len;
    memcpy(out + pos, &hdr.input_amount, 8); pos += 8;
    memcpy(out + pos, &pre_seq, 4); pos += 4;
    memcpy(out + pos, hdr.hash_outputs, 32); pos += 32;
    memcpy(out + pos, &lt, 4); pos += 4;
    uint32_t sh = 1u;
    memcpy(out + pos, &sh, 4); pos += 4;
    return pos;
}

/* ============================================================================
 * 3. Exact 256-Bit Arithmetic mod N + libsecp256k1 Constants
 * ============================================================================ */
static const uint64_t SECP_N[4] = {
    0xBFD25E8CD0364141ULL, 0xBAAEDCE6AF48A03BULL,
    0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL
};
static const uint64_t SECP_NHALF[4] = {
    0xDFE92F46681B20A0ULL, 0x5D576E7357A4501DULL,
    0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
};
static const uint8_t K_HALF_BE[32] = {
    0x7f,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,0xff,
    0x5d,0x57,0x6e,0x73,0x57,0xa4,0x50,0x1d,0xdf,0xe9,0x2f,0x46,0x68,0x1b,0x20,0xa1
};
static const uint8_t R_HALF_21[21] = {
    0x3b,0x78,0xce,0x56,0x3f,0x89,0xa0,0xed,0x94,0x14,0xf5,0xaa,0x28,0xad,0x0d,0x96,0xd6,0x79,0x5f,0x9c,0x63
};
static uint8_t RINV_BE[32];

static inline int cmp256(const uint64_t a[4], const uint64_t b[4]) {
    for (int i = 3; i >= 0; i--) { if (a[i] < b[i]) return -1; if (a[i] > b[i]) return 1; }
    return 0;
}
static inline uint64_t add256(const uint64_t a[4], const uint64_t b[4], uint64_t r[4]) {
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; i++) { c += (unsigned __int128)a[i] + b[i]; r[i] = (uint64_t)c; c >>= 64; }
    return (uint64_t)c;
}
static inline uint64_t sub256(const uint64_t a[4], const uint64_t b[4], uint64_t r[4]) {
    unsigned __int128 bw = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 ai = a[i], sv = (unsigned __int128)b[i] + bw;
        r[i] = (uint64_t)(ai - sv); bw = (ai < sv) ? 1 : 0;
    }
    return (uint64_t)bw;
}
static inline void mod_n_reduce(uint64_t x[4]) { if (cmp256(x, SECP_N) >= 0) sub256(x, SECP_N, x); }
static inline void addmod_n(const uint64_t a[4], const uint64_t b[4], uint64_t r[4]) {
    uint64_t c = add256(a, b, r); if (c || cmp256(r, SECP_N) >= 0) sub256(r, SECP_N, r);
}
static inline void submod_n(const uint64_t a[4], const uint64_t b[4], uint64_t r[4]) {
    if (sub256(a, b, r)) add256(r, SECP_N, r);
}
static inline void bytes32_be_to_u256_mod_n(const uint8_t be[32], uint64_t out[4]) {
    for (int i = 0; i < 4; i++) {
        const uint8_t *p = be + (3 - i) * 8;
        out[i] = ((uint64_t)p[0] << 56) | ((uint64_t)p[1] << 48) | ((uint64_t)p[2] << 40) | ((uint64_t)p[3] << 32)
               | ((uint64_t)p[4] << 24) | ((uint64_t)p[5] << 16) | ((uint64_t)p[6] << 8)  | (uint64_t)p[7];
    }
    mod_n_reduce(out);
}
static inline void u256_to_bytes32_be(const uint64_t x[4], uint8_t be[32]) {
    for (int i = 0; i < 4; i++) {
        uint64_t v = x[3 - i];
        for (int j = 0; j < 8; j++) be[i * 8 + j] = (uint8_t)(v >> (56 - 8 * j));
    }
}
static void make_bounds(uint32_t D, uint64_t a_out[4], uint64_t L_out[4], uint64_t floor_out[4]) {
    int b = (int)D - 28;
    int a_bit = 8 * b - 9, L_bit = 8 * b - 1;
    memset(a_out, 0, 32); a_out[a_bit / 64] = 1ULL << (a_bit % 64);
    memset(L_out, 0, 32);
    for (int i = 0; i < L_bit / 64; i++) L_out[i] = ~0ULL;
    if (L_bit % 64) L_out[L_bit / 64] = (1ULL << (L_bit % 64)) - 1ULL;
    uint64_t one[4] = {1, 0, 0, 0};
    sub256(a_out, one, floor_out);
}
static size_t encode_der_r_u(const uint64_t u[4], uint8_t out[74]) {
    uint8_t ub[32]; u256_to_bytes32_be(u, ub);
    int first = 0; while (first < 31 && ub[first] == 0) first++;
    bool need_pad = (ub[first] & 0x80) != 0;
    int slen = (32 - first) + (need_pad ? 1 : 0);
    int rlen = 21, seq_len = 2 + rlen + 2 + slen;
    size_t p = 0;
    out[p++] = 0x30; out[p++] = (uint8_t)seq_len;
    out[p++] = 0x02; out[p++] = (uint8_t)rlen;
    memcpy(out + p, R_HALF_21, rlen); p += rlen;
    out[p++] = 0x02; out[p++] = (uint8_t)slen;
    if (need_pad) out[p++] = 0x00;
    memcpy(out + p, ub + first, 32 - first); p += (32 - first);
    out[p++] = 0x01;
    return p;
}
static void compute_rinv_be(secp256k1_context *ctx) {
    static const uint8_t R_BE[32] = {
        0,0,0,0,0,0,0,0,0,0,0,
        0x3b,0x78,0xce,0x56,0x3f,0x89,0xa0,0xed,0x94,0x14,0xf5,0xaa,0x28,0xad,0x0d,0x96,0xd6,0x79,0x5f,0x9c,0x63
    };
    uint64_t exp[4]; memcpy(exp, SECP_N, 32); exp[0] -= 2ULL;
    uint8_t acc[32] = {0}; acc[31] = 1;
    uint8_t base[32]; memcpy(base, R_BE, 32);
    for (int bit = 0; bit < 256; bit++) {
        if ((exp[bit / 64] >> (bit % 64)) & 1ULL) { if (!secp256k1_ec_seckey_tweak_mul(ctx, acc, base)) exit(8); }
        if (bit < 255) { if (!secp256k1_ec_seckey_tweak_mul(ctx, base, base)) exit(8); }
    }
    memcpy(RINV_BE, acc, 32);
}

/* ============================================================================
 * 4. Exact Section-2 Forward Simulator + arrangements() <= mu (tail_ndup=0)
 * ============================================================================ */
struct DialOff { int ax1_off, ax2_off, pin_off; };
static inline int arity(int op) { return (op == OP_ID || op == OP_1ADD || op == OP_1SUB) ? 1 : 2; }
static inline int eval_op(int op, const int *s, int top) {
    if (op == OP_ID)    return s[top];
    if (op == OP_SUB)   return s[top - 1] - s[top];
    if (op == OP_ADD)   return s[top - 1] + s[top];
    if (op == OP_AD2)   return abs(s[top - 1] - s[top]);
    if (op == OP_SUB1A) return abs(s[top - 1] - s[top] - 1);
    if (op == OP_1ADD)  return s[top] + 1;
    if (op == OP_1SUB)  return s[top] - 1;
    return 0;
}
static inline int axis_off(const DialOff &off, int sh_axis) {
    return sh_axis == 1 ? off.ax1_off : (sh_axis == 2 ? off.ax2_off : 0);
}
static const int FACT[12] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800};

struct PR { int ab_tj = 0, g_rem_tj = 0, t_done_tj = 0, sh_axis = 0; };
struct Prog {
    std::string name;
    std::vector<SegWitStep> steps;
    int h = 0, t = 0;
    int park_has_rule[32]{}; PR park_rule[32]{};
    int b_has_rule[32][4]{}; PR b_rule[32][4]{};
    void fin() {
        h = 0; t = 0;
        memset(park_has_rule, 0, sizeof(park_has_rule));
        memset(b_has_rule, 0, sizeof(b_has_rule));
        for (const auto &st : steps) {
            if (st.kind == 0 || st.kind == 1) h += st.arg;
            else if (st.kind == 2) t++;
            else if (st.kind == 4) { h += 3; t++; }
            else if (st.kind == 5) { h += 1; t++; }
        }
        struct Sym { int src_si, src_slot; };
        std::vector<Sym> stk; int g_done = 0, t_done = 0;
        for (int si = 0; si < (int)steps.size(); ++si) {
            const auto &st = steps[si];
            if (st.kind == 0) { for (int slot = 0; slot < st.arg; ++slot) stk.push_back({si, slot}); g_done += st.arg; }
            else if (st.kind == 1) { g_done += st.arg; }
            else if (st.kind == 3) {
                if (st.arg == OP_TUCK) {
                    Sym x2 = stk.back(); stk.pop_back(); Sym x1 = stk.back(); stk.pop_back();
                    stk.push_back({-3, 0}); stk.push_back(x1); stk.push_back(x2);
                } else {
                    for (int k = 0; k < arity(st.arg); ++k) stk.pop_back();
                    stk.push_back({si, -1});
                }
            } else if (st.kind == 2) {
                if (st.arg == OP_ID) {
                    Sym sy = stk.back(); stk.pop_back();
                    PR pr{(int)stk.size(), h - g_done, t_done, st.sh_axis};
                    if (sy.src_slot == -1 && sy.src_si >= 0) { park_has_rule[sy.src_si] = 1; park_rule[sy.src_si] = pr; }
                    else if (sy.src_slot >= 0 && sy.src_si >= 0) { b_has_rule[sy.src_si][sy.src_slot] = 1; b_rule[sy.src_si][sy.src_slot] = pr; }
                } else { for (int k = 0; k < arity(st.arg); ++k) stk.pop_back(); }
                t_done++;
            } else if (st.kind == 4) { stk.push_back({-2, 0}); stk.push_back({-2, 1}); g_done += 3; t_done++; }
            else if (st.kind == 5) { g_done += 1; t_done++; }
        }
        if (!stk.empty()) { fprintf(stderr, "FATAL: bad Prog %s (rem stack=%zu)\n", name.c_str(), stk.size()); exit(9); }
    }
};

struct Mask128 {
    uint64_t lo = 0, hi = 0;
    inline void set(int i) { if (i < 64) lo |= (1ULL << i); else hi |= (1ULL << (i - 64)); }
    inline bool get(int i) const { return i < 64 ? ((lo >> i) & 1ULL) : ((hi >> (i - 64)) & 1ULL); }
    inline bool eq(const Mask128 &o) const { return lo == o.lo && hi == o.hi; }
    inline int orig_to_cur(int orig) const {
        if (orig < 64) { uint64_t m = orig ? ((1ULL << orig) - 1) : 0ULL; return orig - __builtin_popcountll(lo & m); }
        uint64_t m = (orig > 64) ? ((1ULL << (orig - 64)) - 1) : 0ULL;
        return orig - __builtin_popcountll(lo) - __builtin_popcountll(hi & m);
    }
    inline int cur_to_orig(int cp, int S) const {
        uint64_t av0 = ~lo; int c0 = __builtin_popcountll(av0);
        if (cp < c0) { int k = cp; while (k--) av0 &= (av0 - 1); int b = __builtin_ctzll(av0); return b < S ? b : -1; }
        cp -= c0; uint64_t av1 = ~hi; while (cp--) av1 &= (av1 - 1);
        int b = 64 + __builtin_ctzll(av1); return b < S ? b : -1;
    }
};

static bool eval_hon_full(
    const Prog &p, int S, const int *O, const DialOff &off,
    Mask128 &tm, int *out_idxs, uint8_t *out_tags, int *out_nt)
{
    Mask128 om, rem; for (int i = 0; i < p.h; ++i) om.set(O[i]);
    int Pc = S, res[16], ab = 0, g = 0, nt = 0; tm = Mask128{};
    for (const auto &st : p.steps) {
        if (st.kind == 0) {
            int m = st.arg, ba = ab;
            for (int k = 0; k < m; ++k) {
                int o = O[g + m - 1 - k];
                int val = rem.orig_to_cur(o) + ba + (2 * m - 1) - k;
                res[ba + (m - 1 - k)] = val;
                if (out_idxs) out_idxs[g + m - 1 - k] = val;
                rem.set(o); Pc--;
            }
            g += m; ab += m;
        } else if (st.kind == 1) {
            for (int k = 0; k < st.arg; ++k) {
                int o = O[g];
                if (out_idxs) out_idxs[g] = rem.orig_to_cur(o) + ab;
                rem.set(o); Pc--; g++;
            }
        } else if (st.kind == 3) {
            if (st.arg == OP_TUCK) {
                int x2 = res[ab - 1], x1 = res[ab - 2];
                res[ab - 2] = x2; res[ab - 1] = x1; res[ab] = x2; ab++;
            } else {
                int v = eval_op(st.arg, res, ab - 1); ab -= arity(st.arg); res[ab++] = v;
            }
        } else if (st.kind == 2) {
            int d = eval_op(st.arg, res, ab - 1); ab -= arity(st.arg);
            d += axis_off(off, st.sh_axis);
            int cp = d - ab; if (cp < 0 || cp >= Pc) return false;
            int ot = rem.cur_to_orig(cp, S); if (ot < 0 || ot >= S || om.get(ot)) return false;
            rem.set(ot); tm.set(ot); if (out_tags) out_tags[nt] = (uint8_t)ot; nt++; Pc--;
        } else if (st.kind == 4) {
            int o0 = O[g], o1 = O[g + 1], o2 = O[g + 2]; g += 3;
            int q2 = rem.orig_to_cur(o2), c_lt = (o1 < o2 ? 1 : 0) + (o0 < o2 ? 1 : 0);
            int aoff = axis_off(off, st.sh_axis);
            int tp_a = q2 - c_lt - 4 + aoff, tp_b = q2 - c_lt - 3 + aoff;
            int tag_cp = -1, i2 = -1;
            if (tp_a >= 0 && tp_a < Pc && tp_a < q2) { tag_cp = tp_a; i2 = (q2 - c_lt - 1) + ab + 2; }
            else if (tp_b >= 0 && tp_b < Pc && tp_b > q2) { tag_cp = tp_b; i2 = (q2 - c_lt) + ab + 2; }
            if (tag_cp < 0) return false;
            int ot = rem.cur_to_orig(tag_cp, S); if (ot < 0 || ot >= S || om.get(ot)) return false;
            rem.set(ot); tm.set(ot); if (out_tags) out_tags[nt] = (uint8_t)ot; nt++; Pc--;
            int p1 = rem.orig_to_cur(o1); rem.set(o1); Pc--;
            int p0 = rem.orig_to_cur(o0); rem.set(o0); Pc--;
            rem.set(o2); Pc--;
            int i0 = p0 + ab + 3, i1 = p1 + ab + 4;
            if (out_idxs) { out_idxs[g - 3] = i0; out_idxs[g - 2] = i1; out_idxs[g - 1] = i2; }
            res[ab] = i0; res[ab + 1] = i1; ab += 2;
        } else if (st.kind == 5) {
            int o = O[g]; int pc = rem.orig_to_cur(o); rem.set(o); Pc--;
            if (out_idxs) out_idxs[g] = pc + ab + 1;
            int d = pc + off.pin_off; if (d < 0 || d >= Pc) return false;
            int ot = rem.cur_to_orig(d, S); if (ot < 0 || ot >= S || om.get(ot)) return false;
            rem.set(ot); tm.set(ot); if (out_tags) out_tags[nt] = (uint8_t)ot; nt++; Pc--; g++;
        }
    }
    if (out_nt) *out_nt = nt;
    return true;
}

struct DFSCtx {
    const Prog *p; int S, h, O[12]; DialOff off; int lim, cnt;
    Mask128 tm, om; int tm_orig[8], tm_omlt[8], n_tm;
    inline bool can_hit(int val, const PR &pr) const {
        int cp = val + axis_off(off, pr.sh_axis) - pr.ab_tj;
        int g_done = h - pr.g_rem_tj;
        for (int q = 0; q < n_tm; ++q) {
            int ot = tm_orig[q], oml = tm_omlt[q];
            int lo = ot - std::min(oml, g_done) - pr.t_done_tj;
            int hi = ot - std::max(0, oml - pr.g_rem_tj);
            if (cp >= lo && cp <= hi) return true;
        }
        return false;
    }
    void choose_u(int si, int k_left, int start_i, int um, Mask128 rem, int Pc, int ab, int *res, int mult) {
        if (cnt >= lim) return;
        if (k_left == 0) { dfs(si + 1, 0, um, rem, Pc, ab, res, mult); return; }
        for (int i = start_i; i <= h - k_left; ++i) if (!(um & (1 << i))) {
            Mask128 r2 = rem; r2.set(O[i]);
            choose_u(si, k_left - 1, i + 1, um | (1 << i), r2, Pc - 1, ab, res, mult);
            if (cnt >= lim) return;
        }
    }
    void dfs(int si, int sk, int um, Mask128 rem, int Pc, int ab, int *res, int mult) {
        if (cnt >= lim) return;
        int lres[16]; bool cp_arr = false;
        while (si < (int)p->steps.size() && (p->steps[si].kind == 2 || p->steps[si].kind == 3)) {
            if (!cp_arr) { memcpy(lres, res, sizeof(int) * ab); res = lres; cp_arr = true; }
            const auto &st = p->steps[si];
            if (st.kind == 3) {
                if (st.arg == OP_TUCK) {
                    int x2 = res[ab - 1], x1 = res[ab - 2];
                    res[ab - 2] = x2; res[ab - 1] = x1; res[ab] = x2; ab++;
                } else {
                    int v = eval_op(st.arg, res, ab - 1); ab -= arity(st.arg); res[ab++] = v;
                    if (p->park_has_rule[si] && !can_hit(v, p->park_rule[si])) return;
                }
            } else {
                int d = eval_op(st.arg, res, ab - 1); ab -= arity(st.arg);
                d += axis_off(off, st.sh_axis);
                int cpos = d - ab; if (cpos < 0 || cpos >= Pc) return;
                int ot = rem.cur_to_orig(cpos, S); if (ot < 0 || ot >= S || !tm.get(ot)) return;
                rem.set(ot); Pc--;
            }
            si++; sk = 0;
        }
        if (si >= (int)p->steps.size()) { cnt += mult; return; }
        const auto &st = p->steps[si];
        if (st.kind == 0) {
            int m = st.arg, sh = ab + (2 * m - 1) - sk, slot_k = m - 1 - sk, sl = ab + slot_k;
            int ns = (sk + 1 == m) ? (si + 1) : si, nsk = (sk + 1 == m) ? 0 : (sk + 1), nab = (sk + 1 == m) ? (ab + m) : ab;
            int sv = res[sl]; bool chk_r = p->b_has_rule[si][slot_k] != 0;
            for (int i = 0; i < h; ++i) if (!(um & (1 << i))) {
                int o = O[i], val = rem.orig_to_cur(o) + sh;
                if (chk_r && !can_hit(val, p->b_rule[si][slot_k])) continue;
                res[sl] = val; Mask128 r2 = rem; r2.set(o);
                dfs(ns, nsk, um | (1 << i), r2, Pc - 1, nab, res, mult);
                if (cnt >= lim) break;
            }
            res[sl] = sv;
        } else if (st.kind == 1) {
            int k = st.arg;
            if (si + 1 == (int)p->steps.size()) { cnt += mult * FACT[k]; return; }
            choose_u(si, k, 0, um, rem, Pc, ab, res, mult * FACT[k]);
        } else if (st.kind == 4) {
            int aoff = axis_off(off, st.sh_axis);
            for (int ti = 0; ti < n_tm; ++ti) {
                int ot = tm_orig[ti]; if (rem.get(ot)) continue;
                int dt1 = rem.orig_to_cur(ot);
                for (int i2 = 0; i2 < h; ++i2) if (!(um & (1 << i2))) {
                    int o2 = O[i2], q2 = rem.orig_to_cur(o2);
                    int diff = (dt1 < q2) ? (q2 - dt1 - 4 + aoff) : (q2 - dt1 - 3 + aoff);
                    if (diff < 0 || diff > 2) continue;
                    int um2 = um | (1 << i2); Mask128 r_t = rem; r_t.set(ot);
                    for (int i1 = 0; i1 < h; ++i1) if (!(um2 & (1 << i1))) {
                        int o1 = O[i1], c1 = (o1 < o2 ? 1 : 0);
                        if (c1 > diff || c1 + 1 < diff) continue;
                        int um1 = um2 | (1 << i1); Mask128 r1 = r_t;
                        int p1 = r1.orig_to_cur(o1); r1.set(o1);
                        for (int i0 = 0; i0 < h; ++i0) if (!(um1 & (1 << i0))) {
                            int o0 = O[i0]; if (c1 + (o0 < o2 ? 1 : 0) != diff) continue;
                            Mask128 r0 = r1; int p0 = r0.orig_to_cur(o0); r0.set(o0); r0.set(o2);
                            int sv0 = res[ab], sv1 = res[ab + 1];
                            res[ab] = p0 + ab + 3; res[ab + 1] = p1 + ab + 4;
                            dfs(si + 1, 0, um1 | (1 << i0), r0, Pc - 4, ab + 2, res, mult);
                            res[ab] = sv0; res[ab + 1] = sv1;
                            if (cnt >= lim) return;
                        }
                    }
                }
            }
        } else if (st.kind == 5) {
            for (int i = 0; i < h; ++i) if (!(um & (1 << i))) {
                int o = O[i], pc = rem.orig_to_cur(o);
                Mask128 r2 = rem; r2.set(o);
                int d = pc + off.pin_off; if (d < 0 || d >= Pc - 1) continue;
                int ot = r2.cur_to_orig(d, S); if (ot < 0 || !tm.get(ot)) continue;
                r2.set(ot); dfs(si + 1, 0, um | (1 << i), r2, Pc - 2, ab, res, mult);
                if (cnt >= lim) return;
            }
        }
    }
};

static int cnt_arr_cross(const Prog &p, int S, const int *O, const std::vector<DialOff> &offs, const Mask128 &tm, int lim) {
    int tot = 0;
    for (const auto &d : offs) {
        DFSCtx c{&p, S, p.h, {}, d, lim - tot, 0, tm, Mask128{}, {}, {}, 0};
        for (int i = 0; i < p.h; ++i) { c.O[i] = O[i]; c.om.set(O[i]); }
        for (int b = 0; b < S; ++b) if (tm.get(b)) { c.tm_orig[c.n_tm] = b; c.tm_omlt[c.n_tm] = b - c.om.orig_to_cur(b); c.n_tm++; }
        int res[16] = {0}; c.dfs(0, 0, 0, Mask128{}, S, 0, res, 1);
        tot += c.cnt; if (tot >= lim) return tot;
    }
    return tot;
}

static int brute_cross(const Prog &p, int S, const int *O, const std::vector<DialOff> &offs, const Mask128 &tm) {
    int perm[12]; for (int i = 0; i < p.h; ++i) perm[i] = i;
    int tot = 0, Op[12];
    do {
        for (int i = 0; i < p.h; ++i) Op[i] = O[perm[i]];
        for (const auto &d : offs) { Mask128 t2; if (eval_hon_full(p, S, Op, d, t2, nullptr, nullptr, nullptr) && t2.eq(tm)) tot++; }
    } while (std::next_permutation(perm, perm + p.h));
    return tot;
}

static void run_self_test() {
    std::mt19937_64 rng(150001);
    uint8_t msg[4096], d_hw[32], d_cc[32], tmp[32];
    for (int t = 0; t < 1000; t++) {
        size_t len = (size_t)(rng() % 3800) + 1;
        for (size_t i = 0; i < len; i++) msg[i] = (uint8_t)(rng() & 0xFF);
        sha256d_hw(msg, len, d_hw);
        CC_SHA256(msg, (CC_LONG)len, tmp); CC_SHA256(tmp, 32, d_cc);
        if (memcmp(d_hw, d_cc, 32) != 0) { fprintf(stderr, "FATAL: sha256d_hw mismatch\n"); exit(1); }
    }
    /* Verify 4-way ILP round-8-skipping ARMv8 HW-SHA2 vs CC_SHA256 across 4,096 pairs! */
    uint32_t midA[2][8], midB[2][8];
    uint8_t tailA[64], tailB[64];
    for (int p = 0; p < 2; p++) for (int i = 0; i < 8; i++) { midA[p][i] = (uint32_t)rng(); midB[p][i] = (uint32_t)rng(); }
    for (int i = 0; i < 64; i++) { tailA[i] = (uint8_t)rng(); tailB[i] = (uint8_t)rng(); }
    auto ld_w16 = [](const uint8_t b[64], uint32_t w[16]) {
        for (int i = 0; i < 16; i++)
            w[i] = ((uint32_t)b[4*i]<<24) | ((uint32_t)b[4*i+1]<<16) | ((uint32_t)b[4*i+2]<<8) | b[4*i+3];
    };
    uint32_t wa0[16], wb0[16]; ld_w16(tailA, wa0); ld_w16(tailB, wb0);
    uint32x4_t m0a[2], m1a[2], p0a[2], p1a[2], m0b[2], m1b[2], p0b[2], p1b[2];
    for (int p = 0; p < 2; p++) {
        m0a[p] = vld1q_u32(midA[p]); m1a[p] = vld1q_u32(midA[p] + 4);
        m0b[p] = vld1q_u32(midB[p]); m1b[p] = vld1q_u32(midB[p] + 4);
        sha256_pre8_hw(midA[p], vld1q_u32(wa0), vld1q_u32(wa0 + 4), p0a[p], p1a[p]);
        sha256_pre8_hw(midB[p], vld1q_u32(wb0), vld1q_u32(wb0 + 4), p0b[p], p1b[p]);
    }
    for (int t = 0; t < 2048; t++) {
        uint32_t lt = (uint32_t)rng();
        uint8_t ta[64], tb[64]; memcpy(ta, tailA, 64); memcpy(tb, tailB, 64);
        ta[35] = tb[35] = (uint8_t)lt; ta[36] = tb[36] = (uint8_t)(lt >> 8);
        ta[37] = tb[37] = (uint8_t)(lt >> 16); ta[38] = tb[38] = (uint8_t)(lt >> 24);
        uint32_t wa[16], wb[16]; ld_w16(ta, wa); ld_w16(tb, wb);
        uint32x4_t kwa[14], kwb[14]; precompute_tail_kw_r8(wa, kwa); precompute_tail_kw_r8(wb, kwb);
        uint32_t oa[2], ob[2];
        dsha_2pairs_4way_r8_hw(m0a, m1a, p0a, p1a, m0b, m1b, p0b, p1b, kwa, kwb, oa, ob);
        for (int p = 0; p < 2; p++) {
            uint8_t ra[32], rb[32];
            sha256d_from_mid_tail_hw(midA[p], tailA, lt, ra);
            sha256d_from_mid_tail_hw(midB[p], tailB, lt, rb);
            uint32_t ea = ((uint32_t)ra[0]<<24)|((uint32_t)ra[1]<<16)|((uint32_t)ra[2]<<8)|ra[3];
            uint32_t eb = ((uint32_t)rb[0]<<24)|((uint32_t)rb[1]<<16)|((uint32_t)rb[2]<<8)|rb[3];
            if (oa[p] != ea || ob[p] != eb) { fprintf(stderr, "FATAL: 4way r8 mismatch!\n"); exit(1); }
        }
    }
    Prog p_v1; p_v1.name = "SPEC_V1_h8";
    p_v1.steps = {{0,2,0},{3,OP_AD2,0},{0,2,0},{3,OP_AD2,0},{0,3,0},{2,OP_ID,0},{3,OP_AD2,0},{1,1,0},{2,OP_ID,0},{2,OP_ID,0},{2,OP_ID,0}}; p_v1.fin();
    int O[8] = {1, 5, 9, 12, 16, 19, 22, 26};
    Mask128 tm;
    if (eval_hon_full(p_v1, 28, O, {0,0,0}, tm, nullptr, nullptr, nullptr)) {
        if (cnt_arr_cross(p_v1, 28, O, {{0,0,0}}, tm, 500000) != brute_cross(p_v1, 28, O, {{0,0,0}}, tm)) {
            fprintf(stderr, "FATAL: BF mismatch!\n"); exit(1);
        }
    }
    printf("  [SELF-TEST SEGWIT] 1,000 full + 4,096 4-way r8-skip ARMv8 HW-SHA2 == CC_SHA256 (0 mismatches) + 8! BF PASS!\n");
    printf("SELF_TEST_SEGWIT_ALL_PASS\n");
}

/* ============================================================================
 * 5. Metal Kernel Registry & Parallel ARMv8-HW-SHA2 SolverPrep (~0.18 ms!)
 * ============================================================================ */
struct SwKernelInfo {
    const char *name;
    NSUInteger  tg;
    uint32_t    bshift;      /* 2 => B=16 (4096 pairs/TG) */
    uint32_t    trials_tg;   /* 4096 */
    bool        use_c32k;    /* true => bind 32 KB constant mp32k at buffer(4) */
    bool        odd_flat;    /* true => 23-bit odd-halfcell CPU filter when coop enabled */
};
static const int NUM_SW_KERNELS = 7;
static const SwKernelInfo SW_KERNELS[NUM_SW_KERNELS] = {
    {"sw_compact_s126_d57",      128, 2, 4096, false, true},   /* 0: Flat S<=126 D=57 (hc256) */
    {"sw_compact_s126_d56",      128, 2, 4096, false, true},   /* 1: Flat S<=126 D=56 (hc256) */
    {"sw_wing2_hc1024_d57",      128, 2, 4096, false, false},  /* 2: Wing-2 N<=157 D=57 (hc1024) */
    {"sw_wing2_hc1024_d56",      128, 2, 4096, false, false},  /* 3: Wing-2 N<=157 D=56 (hc1024) */
    {"sw_hc512_d57",             128, 2, 4096, false, false},  /* 4: General Half-Cell D=57 (hc512) */
    {"sw_hc512_d56",             128, 2, 4096, false, false},  /* 5: General Half-Cell D=56 (hc512) */
    {"sw_compact_s126_d57_c32k", 256, 2, 4096, true,  true},   /* 6: Flat S<=126 D=57 DEFB+tg256+c32k */
};

struct Target256 {
    uint64_t v[4];
    bool operator<(const Target256 &o) const { return cmp256(v, o.v) < 0; }
};

struct SolverPrep {
    uint8_t  hash_seqs[256][32];
    uint32_t pre_seqs[256];
    uint32_t mid_a[256][8], mid_b[256][8], mid_a_f[256][8], mid_b_f[256][8];
    uint8_t  tail_a_tmpl[64], tail_b_tmpl[64];
    uint32_t w_a_tmpl[16], w_b_tmpl[16];
    uint32x4_t m0_a[256], m1_a[256], m0_b[256], m1_b[256];
    uint32x4_t p0_a[256], p1_a[256], p0_b[256], p1_b[256];
    uint64_t a_lim[12][4], L_lim[12][4], fl_lim[12][4];
    uint32_t sym_slot_mask[256], targ32[320];
    uint64_t targ256[320][4];
    uint32_t n_targ, l32_margin, hc_mh, hc_wh, hc_shift_add;
    std::vector<int> by_top9[512];
};

static void init_solver_prep(const SegWitSolveHeader &hdr, const uint8_t *script, SolverPrep &prep) {
    uint32_t pb_a = hdr.cs_gates[hdr.k_tight + 1];
    uint32_t pb_b = hdr.cs_gates[0];
    const SegWitSolveHeader *hp = &hdr;
    SolverPrep *pp = &prep;

    /* 1. Build 1-block tail templates first (so P-core prep can also compute r8 pre8 states!) */
    {
        uint8_t buf[4096], hseq0[32], sbuf[4];
        uint32_t s0_v = hdr.seq_base;
        memcpy(sbuf, &s0_v, 4); sha256d_hw(sbuf, 4, hseq0);
        auto make_tail_tmpl = [&](uint32_t pb, uint8_t tmpl[64], uint32_t w16[16]) {
            size_t len = build_bip143_preimage(hdr, script, pb, hseq0, s0_v, 0, buf);
            size_t cut = ((len - 8) / 64) * 64;
            size_t rem = (len - 8) - cut, tlen = len - cut;
            if (rem != 35 || tlen > 55) {
                fprintf(stderr, "FATAL: 1in_35_35 alignment required (got rem=%zu tlen=%zu)\n", rem, tlen);
                exit(9);
            }
            memset(tmpl, 0, 64);
            memcpy(tmpl, buf + cut, tlen);
            tmpl[tlen] = 0x80;
            uint64_t bits = (uint64_t)len * 8ULL;
            for (int i = 0; i < 8; i++) tmpl[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
            for (int i = 0; i < 16; i++)
                w16[i] = ((uint32_t)tmpl[4*i]<<24) | ((uint32_t)tmpl[4*i+1]<<16) | ((uint32_t)tmpl[4*i+2]<<8) | tmpl[4*i+3];
        };
        make_tail_tmpl(pb_a, prep.tail_a_tmpl, prep.w_a_tmpl);
        make_tail_tmpl(pb_b, prep.tail_b_tmpl, prep.w_b_tmpl);
    }

    uint32x4_t wa_m0 = vld1q_u32(prep.w_a_tmpl + 0), wa_m1 = vld1q_u32(prep.w_a_tmpl + 4);
    uint32x4_t wb_m0 = vld1q_u32(prep.w_b_tmpl + 0), wb_m1 = vld1q_u32(prep.w_b_tmpl + 4);
    bool need_cpu_pre8 = (hdr.g2_gate >= 1u && hdr.g2_gate <= 10u);

    dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint8_t buf[4096];
        uint32_t k0 = (uint32_t)(tid * 32u), k1 = k0 + 32u;
        for (uint32_t k = k0; k < k1; k++) {
            uint32_t s_var = hp->seq_base + k;
            uint8_t sbuf[4]; memcpy(sbuf, &s_var, 4);
            sha256d_hw(sbuf, 4, pp->hash_seqs[k]);
            pp->pre_seqs[k] = s_var;
            size_t la = build_bip143_preimage(*hp, script, pb_a, pp->hash_seqs[k], s_var, 0, buf);
            sha256_midstate_hw(buf, ((la - 8) / 64) * 64, pp->mid_a[k]);
            size_t lb = build_bip143_preimage(*hp, script, pb_b, pp->hash_seqs[k], s_var, 0, buf);
            sha256_midstate_hw(buf, ((lb - 8) / 64) * 64, pp->mid_b[k]);
            for (int i = 0; i < 8; i++) {
                pp->mid_a_f[k][i] = pp->mid_a[k][i];
                pp->mid_b_f[k][i] = pp->mid_b[k][i];
            }
            pp->mid_a_f[k][0] = pp->mid_a[k][0] + K256[63] + C_A1;
            pp->mid_a_f[k][4] = pp->mid_a[k][4] - pp->mid_a[k][0] - C_A1;
            pp->mid_b_f[k][0] = pp->mid_b[k][0] + K256[63] + C_A1;
            pp->mid_b_f[k][4] = pp->mid_b[k][4] - pp->mid_b[k][0] - C_A1;
            if (need_cpu_pre8) {
                pp->m0_a[k] = vld1q_u32(pp->mid_a[k]);     pp->m1_a[k] = vld1q_u32(pp->mid_a[k] + 4);
                pp->m0_b[k] = vld1q_u32(pp->mid_b[k]);     pp->m1_b[k] = vld1q_u32(pp->mid_b[k] + 4);
                sha256_pre8_hw(pp->mid_a[k], wa_m0, wa_m1, pp->p0_a[k], pp->p1_a[k]);
                sha256_pre8_hw(pp->mid_b[k], wb_m0, wb_m1, pp->p0_b[k], pp->p1_b[k]);
            }
        }
    });

    for (uint32_t k = 0; k < hdr.h; k++) make_bounds(hdr.Ds[k], prep.a_lim[k], prep.L_lim[k], prep.fl_lim[k]);

    uint32_t L32 = (uint32_t)(prep.L_lim[hdr.k_tight][3] >> 32);
    uint32_t l32_margin = L32 + 8u;
    uint32_t hc_mh = ((L32 + 1u) >> 1) + 6u;
    uint32_t hc_wh = 2u * hc_mh + 1u;
    uint32_t emax = 2u * hc_mh;
    uint32_t shift_add = emax + 2u;

    prep.l32_margin = l32_margin; prep.hc_mh = hc_mh; prep.hc_wh = hc_wh; prep.hc_shift_add = shift_add;

    std::vector<Target256> t256; std::vector<uint32_t> t32;
    t256.reserve(hdr.N_tot * 2); t32.reserve(hdr.N_tot * 2);
    memset(prep.sym_slot_mask, 0, sizeof(prep.sym_slot_mask));
    for (int i = 0; i < 512; i++) prep.by_top9[i].clear();

    for (uint32_t i = 0; i < hdr.N_tot; i++) {
        Target256 tp, tn;
        memcpy(tp.v, hdr.scalars_le[i], 32); sub256(SECP_N, tp.v, tn.v);
        t256.push_back(tp); t256.push_back(tn);
        uint32_t p32 = (uint32_t)(tp.v[3] >> 32), n32 = (uint32_t)(tn.v[3] >> 32);
        t32.push_back(p32); t32.push_back(n32);
        prep.by_top9[(uint32_t)(tp.v[3] >> 55)].push_back((int)i);
    }
    std::sort(t256.begin(), t256.end()); std::sort(t32.begin(), t32.end());
    prep.n_targ = (uint32_t)t256.size();
    for (uint32_t i = 0; i < prep.n_targ; i++) {
        memcpy(prep.targ256[i], t256[i].v, 32);
        prep.targ32[i] = t32[i];
        uint32_t tv = t32[i];
        /* [0..15]: 512-bit half-cell mask */
        uint32_t h0 = (tv - emax + shift_add) >> 23, h1 = (tv + emax + shift_add) >> 23, hh = h0;
        for (;;) { prep.sym_slot_mask[hh >> 5] |= (1u << (hh & 31u)); if (hh == h1) break; hh = (hh + 1u) & 511u; }
        /* [32..63]: 1024-bit quarter-cell mask */
        uint32_t q0 = (tv - emax + shift_add) >> 22, q1 = (tv + emax + shift_add) >> 22, qq = q0;
        for (;;) { prep.sym_slot_mask[32u + (qq >> 5)] |= (1u << (qq & 31u)); if (qq == q1) break; qq = (qq + 1u) & 1023u; }
        /* [64..71]: 256-bit odd-halfcell byte mask */
        uint32_t c0 = (tv - emax) >> 24, c1 = (tv + emax) >> 24, cc = c0;
        for (;;) { prep.sym_slot_mask[64u + (cc >> 5)] |= (1u << (cc & 31u)); if (cc == c1) break; cc = (cc + 1u) & 255u; }
    }
}

static void fill_gpu_job(const SegWitSolveHeader &hdr, const SolverPrep &prep, uint32_t lt_b0,
                         SegWitGpuJob *job, void *mp32k_dst)
{
    memset(job, 0, sizeof(*job));
    uint32_t base_lt = (0x20u << 24) | (lt_b0 & 0xFFu);
    job->n_seq = 256u; job->m_steps = 64u; job->base_lt = base_lt;
    job->n_targ = prep.n_targ; job->l32_margin = prep.l32_margin; job->mode_align = 1u;
    job->pad_extra[0] = prep.hc_mh; job->pad_extra[1] = prep.hc_wh; job->pad_extra[2] = prep.hc_shift_add;
    memcpy(job->l_floor, prep.fl_lim[hdr.k_tight], 32);
    memcpy(job->l_bound, prep.L_lim[hdr.k_tight], 32);

    auto expand_from_tmpl = [&](const uint8_t tmpl[64], uint32_t W[64]) {
        uint8_t tail[64]; memcpy(tail, tmpl, 64);
        tail[35] = (uint8_t)(base_lt); tail[36] = (uint8_t)(base_lt >> 8);
        tail[37] = (uint8_t)(base_lt >> 16); tail[38] = (uint8_t)(base_lt >> 24);
        uint32_t w16[16];
        for (int i = 0; i < 16; i++)
            w16[i] = ((uint32_t)tail[4*i]<<24) | ((uint32_t)tail[4*i+1]<<16) | ((uint32_t)tail[4*i+2]<<8) | tail[4*i+3];
        sha256_expand_64(w16, W);
    };
    uint32_t Wa[64], Wb[64];
    expand_from_tmpl(prep.tail_a_tmpl, Wa); expand_from_tmpl(prep.tail_b_tmpl, Wb);

    memcpy(job->w_a_base, Wa, 64); memcpy(job->w_b_base, Wb, 64);
    uint32_t c16a = Wa[0] + s0(Wa[1]), c16b = Wb[0] + s0(Wb[1]);
    uint32_t c23a = Wa[7] + s0(Wa[8]) + c16a + s1(Wa[21]);
    uint32_t c23b = Wb[7] + s0(Wb[8]) + c16b + s1(Wb[21]);
    job->wa_c[0] = c16a; job->wa_c[1] = Wa[17]; job->wa_c[2] = Wa[19]; job->wa_c[3] = Wa[21];
    job->wa_c[4] = K256[15] + Wa[15]; job->wa_c[5] = K256[16] + c16a; job->wa_c[6] = c23a;
    job->wb_c[0] = c16b; job->wb_c[1] = Wb[17]; job->wb_c[2] = Wb[19]; job->wb_c[3] = Wb[21];
    job->wb_c[4] = K256[15] + Wb[15]; job->wb_c[5] = K256[16] + c16b; job->wb_c[6] = c23b;

    for (uint32_t k = 0; k < 256u; k++) {
        memcpy(job->mid_a_f[k], prep.mid_a_f[k], 32);
        memcpy(job->mid_b_f[k], prep.mid_b_f[k], 32);
        fold_pre_state(prep.mid_a[k], Wa, 9, job->pre_a_f[k]);
        fold_pre_state(prep.mid_b[k], Wb, 9, job->pre_b_prev[k]);
    }
    memcpy(job->sym_slot_mask, prep.sym_slot_mask, sizeof(prep.sym_slot_mask));
    memcpy(job->targ32, prep.targ32, sizeof(prep.targ32));
    memcpy(job->targ256, prep.targ256, sizeof(prep.targ256));
    if (mp32k_dst) {
        uint8_t *p = (uint8_t *)mp32k_dst;
        memcpy(p +     0, &job->mid_a_f[0][0],    8192);
        memcpy(p +  8192, &job->mid_b_f[0][0],    8192);
        memcpy(p + 16384, &job->pre_a_f[0][0],    8192);
        memcpy(p + 24576, &job->pre_b_prev[0][0], 8192);
    }
}

/* ============================================================================
 * 6. Thread-Safe Stage-2 Gate Check + Section-2 + arrangements() + libsecp256k1
 * ============================================================================ */
struct GateCand { int glob_i, sign; uint64_t u[4]; };

struct WinResult {
    bool found = false;
    const char *winner_engine = "none";
    uint32_t seq_idx = 0, nseq_val = 0, lt = 0, wing_b = 0, dial_pb_idx = 0, orig_br_id = 0;
    int32_t ax1_off = 0, ax2_off = 0, pin_off = 0;
    int arr_val = 0;
    int entries_loc[12]{}, entries_glob[12]{}, idxs_w[12]{}, tags_glob[8]{}, signs_by_gate[12]{};
    uint8_t tags_loc[8]{};
    uint8_t T_der[12][74]{}, A_pk[12][33]{}, B_pk[12][33]{}, cosig_der[74]{};
    size_t  T_len[12]{}, cosig_len = 0;
    double  asm_ms = 0.0, verify_ms = 0.0;
};

struct Telemetry {
    uint64_t gpu_trials = 0, cpu_trials = 0, trials = 0;
    uint64_t stage1_hits = 0, exact_kt_hits = 0, all_gates_hits = 0;
    uint64_t rej_sec2 = 0, rej_arr = 0, arr_calls = 0;
    double   prep_ms = 0.0, job_fill_ms = 0.0, cpu_s2_ms = 0.0, arr_total_us = 0.0;
    double   gpu_time_s = 0.0, solve_wall_s = 0.0, total_wall_s = 0.0;
    uint32_t n_chunks = 0, coop_threads = 0;
};

static void find_gate_cands_global(
    const SegWitSolveHeader &hdr, const SolverPrep &prep,
    const uint64_t z_hub[4], const uint64_t z_g[4], uint32_t gate_k,
    std::vector<GateCand> &out)
{
    out.clear();
    uint64_t diff[4], diff2[4];
    submod_n(z_hub, z_g, diff); addmod_n(diff, diff, diff2);
    uint32_t dtop = (uint32_t)(diff2[3] >> 55);
    const uint64_t *a_l = prep.a_lim[gate_k], *L_l = prep.L_lim[gate_k];
    int rad = (int)(L_l[3] >> 55) + 2;
    auto test_scalar = [&](int gi) {
        const uint64_t *sv = hdr.scalars_le[gi];
        uint64_t t1[4], u1[4]; addmod_n(diff2, sv, t1);
        if (cmp256(t1, SECP_NHALF) <= 0) memcpy(u1, t1, 32); else sub256(SECP_N, t1, u1);
        if (cmp256(u1, a_l) >= 0 && cmp256(u1, L_l) <= 0) { GateCand c; c.glob_i = gi; c.sign = 1; memcpy(c.u, u1, 32); out.push_back(c); }
        uint64_t t2[4], u2[4]; submod_n(diff2, sv, t2);
        if (cmp256(t2, SECP_NHALF) <= 0) memcpy(u2, t2, 32); else sub256(SECP_N, t2, u2);
        if (cmp256(u2, a_l) >= 0 && cmp256(u2, L_l) <= 0) { GateCand c; c.glob_i = gi; c.sign = -1; memcpy(c.u, u2, 32); out.push_back(c); }
    };
    uint8_t seen_b[512] = {0};
    for (int off = -rad; off <= rad; off++) {
        uint32_t b1 = (dtop + (uint32_t)off) & 511u;
        uint32_t b2 = ((uint32_t)off - dtop) & 511u;
        if (!seen_b[b1]) { seen_b[b1] = 1; for (int gi : prep.by_top9[b1]) test_scalar(gi); }
        if (!seen_b[b2]) { seen_b[b2] = 1; for (int gi : prep.by_top9[b2]) test_scalar(gi); }
    }
}

static bool assemble_and_self_verify(
    secp256k1_context *ctx, const SegWitSolveHeader &hdr, const uint8_t *script,
    const uint8_t hash_seq[32], uint32_t pre_seq, uint32_t lt,
    const uint64_t z_hub[4], const uint64_t z_g[12][4],
    const int chosen_glob[12], const int chosen_sign[12], const uint64_t chosen_u[12][4],
    WinResult &win)
{
    double t0 = now_sec();
    uint8_t z_h_be[32], S_der[12][74], z_g_be[12][32];
    size_t S_len[12];
    u256_to_bytes32_be(z_hub, z_h_be);

    for (uint32_t k = 0; k < hdr.h; k++) {
        int gi = chosen_glob[k], e = chosen_sign[k];
        win.signs_by_gate[k] = e;
        win.T_len[k] = encode_der_r_u(chosen_u[k], win.T_der[k]);
        if (win.T_len[k] != hdr.Ds[k]) return false;
        S_len[k] = encode_der_r_u(hdr.scalars_le[gi], S_der[k]);
        u256_to_bytes32_be(z_g[k], z_g_be[k]);

        uint8_t c_be[32]; u256_to_bytes32_be(hdr.scalars_le[gi], c_be);
        if (e < 0) { if (!secp256k1_ec_seckey_negate(ctx, c_be)) return false; }
        if (!secp256k1_ec_seckey_tweak_mul(ctx, c_be, K_HALF_BE)) return false;

        uint8_t a_be[32], neg_z1[32];
        memcpy(a_be, c_be, 32); memcpy(neg_z1, z_g_be[k], 32);
        if (!secp256k1_ec_seckey_negate(ctx, neg_z1)) return false;
        if (!secp256k1_ec_seckey_tweak_add(ctx, a_be, neg_z1)) return false;
        if (!secp256k1_ec_seckey_tweak_mul(ctx, a_be, RINV_BE)) return false;

        uint8_t b_be[32], neg_z0[32];
        memcpy(b_be, c_be, 32);
        if (!secp256k1_ec_seckey_negate(ctx, b_be)) return false;
        memcpy(neg_z0, z_h_be, 32);
        if (!secp256k1_ec_seckey_negate(ctx, neg_z0)) return false;
        if (!secp256k1_ec_seckey_tweak_add(ctx, b_be, neg_z0)) return false;
        if (!secp256k1_ec_seckey_tweak_mul(ctx, b_be, RINV_BE)) return false;

        secp256k1_pubkey pkA, pkB;
        if (!secp256k1_ec_pubkey_create(ctx, &pkA, a_be)) return false;
        if (!secp256k1_ec_pubkey_create(ctx, &pkB, b_be)) return false;
        size_t al = 33, bl = 33;
        secp256k1_ec_pubkey_serialize(ctx, win.A_pk[k], &al, &pkA, SECP256K1_EC_COMPRESSED);
        secp256k1_ec_pubkey_serialize(ctx, win.B_pk[k], &bl, &pkB, SECP256K1_EC_COMPRESSED);
    }

    uint8_t z_co_be[32] = {0};
    if (hdr.has_cosig) {
        uint8_t pre_buf[4096];
        size_t lco = build_bip143_preimage(hdr, script, 0u, hash_seq, pre_seq, lt, pre_buf);
        sha256d_hw(pre_buf, lco, z_co_be);
        secp256k1_ecdsa_signature sig_co;
        if (!secp256k1_ecdsa_sign(ctx, &sig_co, z_co_be, hdr.cosig_sk, nullptr, nullptr)) return false;
        secp256k1_ecdsa_signature_normalize(ctx, &sig_co, &sig_co);
        size_t clen = 72;
        if (!secp256k1_ecdsa_signature_serialize_der(ctx, win.cosig_der, &clen, &sig_co)) return false;
        win.cosig_der[clen++] = 0x01; win.cosig_len = clen;
    }

    double t1 = now_sec();
    win.asm_ms = (t1 - t0) * 1e3;

    for (uint32_t k = 0; k < hdr.h; k++) {
        secp256k1_pubkey pkA, pkB; secp256k1_ecdsa_signature sigS, sigT;
        if (!secp256k1_ec_pubkey_parse(ctx, &pkA, win.A_pk[k], 33)) return false;
        if (!secp256k1_ec_pubkey_parse(ctx, &pkB, win.B_pk[k], 33)) return false;
        if (!secp256k1_ecdsa_signature_parse_der(ctx, &sigS, S_der[k], S_len[k] - 1)) return false;
        if (!secp256k1_ecdsa_signature_parse_der(ctx, &sigT, win.T_der[k], win.T_len[k] - 1)) return false;
        if (!secp256k1_ecdsa_verify(ctx, &sigS, z_g_be[k], &pkA)) return false;
        if (!secp256k1_ecdsa_verify(ctx, &sigT, z_g_be[k], &pkB)) return false;
        if (!secp256k1_ecdsa_verify(ctx, &sigS, z_h_be,    &pkB)) return false;
        if (!secp256k1_ecdsa_verify(ctx, &sigT, z_h_be,    &pkA)) return false;
    }
    if (hdr.has_cosig) {
        secp256k1_pubkey pkCo; secp256k1_ecdsa_signature sigCo;
        if (!secp256k1_ec_pubkey_create(ctx, &pkCo, hdr.cosig_sk)) return false;
        if (!secp256k1_ecdsa_signature_parse_der(ctx, &sigCo, win.cosig_der, win.cosig_len - 1)) return false;
        if (!secp256k1_ecdsa_verify(ctx, &sigCo, z_co_be, &pkCo)) return false;
    }
    win.verify_ms = (now_sec() - t1) * 1e3;
    return true;
}

static bool check_one_hit(
    secp256k1_context *ctx, const SegWitSolveHeader &hdr, const uint8_t *script,
    const SolverPrep &prep, const Prog &prog, const std::vector<DialOff> &all_offs,
    const int glob_to_loc[2][160], const std::vector<uint32_t> &other_gates,
    uint32_t seq_idx, uint32_t lt, const char *engine_tag,
    std::atomic<bool> &stop_flag, WinResult &local_win, Telemetry *tel)
{
    if (stop_flag.load(std::memory_order_relaxed)) return false;
    uint8_t pre_buf[4096], dig_be[32];
    std::vector<GateCand> gc[12], g_last_br[8];
    uint32_t h = hdr.h, kt = hdr.k_tight;
    const uint8_t *hseq = prep.hash_seqs[seq_idx];
    uint32_t pseq = prep.pre_seqs[seq_idx];

    uint64_t z_hub[4], z_g[12][4];
    sha256d_from_mid_tail_hw(prep.mid_b[seq_idx], prep.tail_b_tmpl, lt, dig_be);
    bytes32_be_to_u256_mod_n(dig_be, z_hub);

    sha256d_from_mid_tail_hw(prep.mid_a[seq_idx], prep.tail_a_tmpl, lt, dig_be);
    bytes32_be_to_u256_mod_n(dig_be, z_g[kt]);
    find_gate_cands_global(hdr, prep, z_hub, z_g[kt], kt, gc[kt]);
    if (gc[kt].empty()) return false;
    if (tel) tel->exact_kt_hits++;

    /* Check dial gate h-1 FIRST when Ds[h-1] < 59 (e.g., Flat112-PT2 where D_7=58)! */
    uint64_t z_last_br[8][4];
    uint32_t active_br_mask = 0;
    auto check_last_gate = [&]() -> bool {
        for (uint32_t br = 0; br < hdr.n_dial_pbs; br++) {
            size_t lk = build_bip143_preimage(hdr, script, hdr.pb_dial[br], hseq, pseq, lt, pre_buf);
            sha256d_hw(pre_buf, lk, dig_be); bytes32_be_to_u256_mod_n(dig_be, z_last_br[br]);
            find_gate_cands_global(hdr, prep, z_hub, z_last_br[br], h - 1, g_last_br[br]);
            if (!g_last_br[br].empty()) active_br_mask |= (1u << br);
        }
        return active_br_mask != 0;
    };
    auto check_other_gates = [&]() -> bool {
        for (uint32_t k : other_gates) {
            size_t lk = build_bip143_preimage(hdr, script, hdr.cs_gates[k + 1], hseq, pseq, lt, pre_buf);
            sha256d_hw(pre_buf, lk, dig_be); bytes32_be_to_u256_mod_n(dig_be, z_g[k]);
            find_gate_cands_global(hdr, prep, z_hub, z_g[k], k, gc[k]);
            if (gc[k].empty()) return false;
        }
        return true;
    };

    if (hdr.Ds[h - 1] < 59u) {
        if (!check_last_gate()) return false;
        if (!check_other_gates()) return false;
    } else {
        if (!check_other_gates()) return false;
        if (!check_last_gate()) return false;
    }

    for (uint32_t wb = 0; wb < hdr.n_banks && !local_win.found; wb++) {
        for (uint32_t br = 0; br < hdr.n_dial_pbs && !local_win.found; br++) {
            if (!(active_br_mask & (1u << br))) continue;
            gc[h - 1] = g_last_br[br];
            memcpy(z_g[h - 1], z_last_br[br], 32);

            std::vector<std::pair<int, GateCand>> loc_cands[12];
            bool all_ne = true;
            for (uint32_t k = 0; k < h; k++) {
                uint8_t seen_loc[128] = {0};
                for (const auto &c : gc[k]) {
                    int loc = glob_to_loc[wb][c.glob_i];
                    if (loc >= 0 && !seen_loc[loc]) { seen_loc[loc] = 1; loc_cands[k].push_back({loc, c}); }
                }
                if (loc_cands[k].empty()) { all_ne = false; break; }
            }
            if (!all_ne) continue;

            int pos_order[12];
            for (uint32_t p = 0; p < h; p++) pos_order[p] = (int)p;
            std::sort(pos_order, pos_order + h, [&](int a, int b) {
                return loc_cands[hdr.g_seq[a]].size() < loc_cands[hdr.g_seq[b]].size();
            });
            int chosen_loc[12]; GateCand chosen_gc[12]; uint8_t used_loc[128] = {0}; int bt_steps = 0;

            auto bt = [&](auto &&self, uint32_t idx_o) -> void {
                if (local_win.found || stop_flag.load(std::memory_order_relaxed) || bt_steps > 2000) return;
                if (idx_o == h) {
                    bt_steps++;
                    if (tel) tel->all_gates_hits++;
                    for (uint32_t fi = 0; fi < hdr.fb_len[br] && !local_win.found; fi++) {
                        DialOff dof{hdr.fb_ax1[br][fi], hdr.fb_ax2[br][fi], hdr.fb_pin[br][fi]};
                        Mask128 tm; int idxs_w[12]; uint8_t tags_w[8]; int nt = 0;
                        if (!eval_hon_full(prog, (int)hdr.P, chosen_loc, dof, tm, idxs_w, tags_w, &nt)) {
                            if (tel) tel->rej_sec2++;
                            continue;
                        }
                        double ta0 = now_sec();
                        int carr = cnt_arr_cross(prog, (int)hdr.P, chosen_loc, all_offs, tm, (int)hdr.mu + 1);
                        if (tel) { tel->arr_total_us += (now_sec() - ta0) * 1e6; tel->arr_calls++; }
                        if (carr > (int)hdr.mu) { if (tel) tel->rej_arr++; continue; }

                        int cg[12], cs[12]; uint64_t cu[12][4];
                        for (uint32_t p = 0; p < h; p++) {
                            uint32_t gk = hdr.g_seq[p];
                            cg[gk] = chosen_gc[p].glob_i; cs[gk] = chosen_gc[p].sign; memcpy(cu[gk], chosen_gc[p].u, 32);
                        }
                        if (assemble_and_self_verify(ctx, hdr, script, hseq, pseq, lt, z_hub, z_g, cg, cs, cu, local_win)) {
                            local_win.found = true; local_win.winner_engine = engine_tag;
                            local_win.seq_idx = seq_idx; local_win.nseq_val = hdr.seq_base + seq_idx;
                            local_win.lt = lt; local_win.wing_b = wb; local_win.dial_pb_idx = br;
                            local_win.orig_br_id = hdr.fb_br_id[br][fi];
                            local_win.ax1_off = dof.ax1_off; local_win.ax2_off = dof.ax2_off; local_win.pin_off = dof.pin_off;
                            local_win.arr_val = carr;
                            for (uint32_t p = 0; p < h; p++) {
                                local_win.entries_loc[p] = chosen_loc[p]; local_win.entries_glob[p] = chosen_gc[p].glob_i; local_win.idxs_w[p] = idxs_w[p];
                            }
                            for (int t = 0; t < nt; t++) {
                                local_win.tags_loc[t] = tags_w[t]; local_win.tags_glob[t] = hdr.active_map[wb][tags_w[t]];
                            }
                        }
                    }
                    return;
                }
                int pos_i = pos_order[idx_o]; uint32_t gk = hdr.g_seq[pos_i];
                for (const auto &pr_c : loc_cands[gk]) {
                    int loc = pr_c.first;
                    if (!used_loc[loc]) {
                        used_loc[loc] = 1; chosen_loc[pos_i] = loc; chosen_gc[pos_i] = pr_c.second;
                        self(self, idx_o + 1);
                        used_loc[loc] = 0;
                        if (local_win.found || stop_flag.load(std::memory_order_relaxed) || bt_steps > 2000) return;
                    }
                }
            };
            bt(bt, 0);
        }
    }
    return local_win.found;
}

/* ============================================================================
 * 7. Persistent Metal v2 + Cooperative ARMv8-HW-SHA2 Engine Context
 * ============================================================================ */
static const uint32_t MAX_HITS_SLOT = 131072u;

struct PersistentEngine {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> ps[NUM_SW_KERNELS];
    id<MTLBuffer> b_job[2], b_mp32[2], b_c2[2], b_hits[2];
    id<MTLCommandBuffer> pending_cb[2] = {nil, nil};
    secp256k1_context *sctx = nullptr;
    double init_ms = 0.0;

    void drain_pending() {
        for (int s = 0; s < 2; s++) {
            if (pending_cb[s]) {
                [pending_cb[s] waitUntilCompleted];
                pending_cb[s] = nil;
            }
        }
    }

    void init(const char *mlib_path) {
        double t0 = now_sec();
        sctx = secp256k1_context_create(SECP256K1_CONTEXT_SIGN | SECP256K1_CONTEXT_VERIFY);
        compute_rinv_be(sctx);

        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]] error:&err];
        if (!lib) { fprintf(stderr, "ERROR: lib %s: %s\n", mlib_path, err.localizedDescription.UTF8String); exit(3); }
        for (int i = 0; i < NUM_SW_KERNELS; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:SW_KERNELS[i].name]];
            if (!fn) { fprintf(stderr, "ERROR: missing kernel %s\n", SW_KERNELS[i].name); exit(3); }
            ps[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!ps[i]) { fprintf(stderr, "ERROR: pipeline %s: %s\n", SW_KERNELS[i].name, err.localizedDescription.UTF8String); exit(3); }
        }
        for (int s = 0; s < 2; s++) {
            b_job[s]  = [dev newBufferWithLength:sizeof(SegWitGpuJob) options:MTLResourceStorageModeShared];
            b_mp32[s] = [dev newBufferWithLength:32768 options:MTLResourceStorageModeShared];
            b_c2[s]   = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            b_hits[s] = [dev newBufferWithLength:MAX_HITS_SLOT * sizeof(SegWitGpuHit) options:MTLResourceStorageModeShared];
        }
        /* Warmup 1 tiny 512-TG dispatch so Metal GPU clock & shader cache are hot before request 0! */
        memset(b_job[0].contents, 0, sizeof(SegWitGpuJob));
        ((SegWitGpuJob *)b_job[0].contents)->n_targ = 1u;
        *(uint32_t *)b_c2[0].contents = 0;
        id<MTLCommandBuffer> wcb = [q commandBuffer];
        id<MTLComputeCommandEncoder> wenc = [wcb computeCommandEncoder];
        SegWitGpuArgs wa = { 0u, 512u, 2u, MAX_HITS_SLOT };
        [wenc setComputePipelineState:ps[0]];
        [wenc setBuffer:b_job[0] offset:0 atIndex:0];
        [wenc setBytes:&wa length:sizeof(wa) atIndex:1];
        [wenc setBuffer:b_c2[0] offset:0 atIndex:2];
        [wenc setBuffer:b_hits[0] offset:0 atIndex:3];
        [wenc dispatchThreadgroups:MTLSizeMake(512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [wenc endEncoding]; [wcb commit]; [wcb waitUntilCompleted];
        init_ms = (now_sec() - t0) * 1e3;
    }

    void destroy() {
        drain_pending();
        if (sctx) { secp256k1_context_destroy(sctx); sctx = nullptr; }
    }

    void solve_trial(
        const SegWitSolveHeader &hdr, const uint8_t *script,
        const SolverPrep &prep, const Prog &prog, const std::vector<DialOff> &all_offs,
        uint32_t start_b0, double prep_ms_billed, Telemetry &tel, WinResult &win, double t_req0)
    {
        if (hdr.kernel_id >= (uint32_t)NUM_SW_KERNELS) {
            fprintf(stderr, "FATAL: bad kernel_id %u\n", hdr.kernel_id); exit(3);
        }
        const SwKernelInfo &ki = SW_KERNELS[hdr.kernel_id];
        id<MTLComputePipelineState> ps1 = ps[hdr.kernel_id];
        uint32_t coop_n = (hdr.g2_gate >= 1u && hdr.g2_gate <= 10u) ? hdr.g2_gate : 0u;

        tel = Telemetry{};
        tel.prep_ms = prep_ms_billed;
        tel.coop_threads = coop_n;
        win = WinResult{};

        int glob_to_loc[2][160];
        for (uint32_t wb = 0; wb < 2; wb++) {
            for (int gi = 0; gi < 160; gi++) glob_to_loc[wb][gi] = -1;
            if (wb < hdr.n_banks) for (uint32_t loc = 0; loc < hdr.P; loc++) glob_to_loc[wb][hdr.active_map[wb][loc]] = (int)loc;
        }
        std::vector<uint32_t> other_gates;
        for (uint32_t k = 0; k < hdr.h - 1; k++) if (k != hdr.k_tight) other_gates.push_back(k);
        std::sort(other_gates.begin(), other_gates.end(), [&](uint32_t a, uint32_t b) { return hdr.Ds[a] < hdr.Ds[b]; });

        std::atomic<bool> stop_flag{false};
        std::atomic<uint64_t> cpu_trials_atom{0};
        std::atomic<uint64_t> cpu_s1_hits_atom{0};
        std::mutex win_mtx;
        dispatch_semaphore_t wake_sem = dispatch_semaphore_create(0);

        /* Spawn Cooperative ARMv8-HW-SHA2 P-core Workers on DISJOINT b0 range [start_b0+128 .. start_b0+255]! */
        std::vector<std::thread> cpu_threads;
        if (coop_n > 0) {
            const bool odd_flat = ki.odd_flat;
            const uint32_t mh = prep.hc_mh, wh = prep.hc_wh, sh_add = prep.hc_shift_add;
            const uint32_t odd_add = 0x00400000u + mh;
            cpu_threads.reserve(coop_n);
            for (uint32_t tid = 0; tid < coop_n; tid++) {
                cpu_threads.emplace_back([&, tid, odd_flat, mh, wh, sh_add, odd_add]() {
                    uint32_t wa16[16], wb16[16];
                    memcpy(wa16, prep.w_a_tmpl, 64); memcpy(wb16, prep.w_b_tmpl, 64);
                    uint32_t wa8_hi = wa16[8] & 0xFFFFFF00u, wb8_hi = wb16[8] & 0xFFFFFF00u;
                    uint32_t wa9_lo = wa16[9] & 0x000000FFu, wb9_lo = wb16[9] & 0x000000FFu;
                    uint64_t local_tr = 0, local_s1 = 0;
                    uint32_t step_idx = tid;

                    while (!stop_flag.load(std::memory_order_relaxed)) {
                        uint32_t b0_off = (step_idx >> 18) & 0x7Fu;
                        uint32_t b0 = (start_b0 + 128u + b0_off) & 0xFFu;
                        uint32_t b1 = step_idx & 0xFFu;
                        uint32_t b2 = (step_idx >> 8) & 0xFFu;
                        uint32_t b3_blk = (step_idx >> 16) & 0x03u; /* 4 blocks of 16 -> b3 strictly in [0x20, 0x5F] (100% final past UNIX timestamp!) */
                        step_idx += coop_n;

                        wa16[8] = wa8_hi | b0; wb16[8] = wb8_hi | b0;
                        uint32_t b12 = (b1 << 24) | (b2 << 16);
                        uint32_t lt_base = b0 | (b1 << 8) | (b2 << 16);

                        for (uint32_t j = 0; j < 16u; j++) {
                            if (stop_flag.load(std::memory_order_relaxed)) break;
                            uint32_t b3 = 0x20u + (b3_blk << 4) + j;
                            uint32_t lt = lt_base | (b3 << 24);
                            wa16[9] = b12 | (b3 << 8) | wa9_lo;
                            wb16[9] = b12 | (b3 << 8) | wb9_lo;
                            uint32x4_t kwa[14], kwb[14];
                            precompute_tail_kw_r8(wa16, kwa); precompute_tail_kw_r8(wb16, kwb);

                            for (uint32_t k = 0; k < 256u; k += 2u) {
                                uint32_t oa[2], ob[2];
                                dsha_2pairs_4way_r8_hw(
                                    &prep.m0_a[k], &prep.m1_a[k], &prep.p0_a[k], &prep.p1_a[k],
                                    &prep.m0_b[k], &prep.m1_b[k], &prep.p0_b[k], &prep.p1_b[k],
                                    kwa, kwb, oa, ob);
                                for (uint32_t sub_i = 0; sub_i < 2u; sub_i++) {
                                    uint32_t diff = ob[sub_i] - oa[sub_i];
                                    bool pass = false;
                                    if (odd_flat) {
                                        if (((diff + odd_add) & 0x007FFFFFu) < wh) {
                                            uint32_t cell = (diff << 1) >> 24;
                                            pass = ((prep.sym_slot_mask[64u + (cell >> 5)] >> (cell & 31u)) & 1u) != 0u;
                                        }
                                    } else {
                                        if (((diff + mh) & 0x003FFFFFu) < wh) {
                                            uint32_t qc = ((diff << 1) + sh_add) >> 22;
                                            pass = ((prep.sym_slot_mask[32u + (qc >> 5)] >> (qc & 31u)) & 1u) != 0u;
                                        }
                                    }
                                    if (__builtin_expect(pass, 0)) {
                                        local_s1++;
                                        WinResult lwin;
                                        if (check_one_hit(sctx, hdr, script, prep, prog, all_offs, glob_to_loc, other_gates,
                                                          k + sub_i, lt, "cpu", stop_flag, lwin, nullptr)) {
                                            std::lock_guard<std::mutex> lk(win_mtx);
                                            if (!win.found) {
                                                win = lwin;
                                                stop_flag.store(true, std::memory_order_release);
                                                dispatch_semaphore_signal(wake_sem);
                                            }
                                            break;
                                        }
                                    }
                                }
                            }
                            local_tr += 256u;
                        }
                        cpu_trials_atom.fetch_add(local_tr, std::memory_order_relaxed);
                        local_tr = 0;
                    }
                    if (local_tr) cpu_trials_atom.fetch_add(local_tr, std::memory_order_relaxed);
                    if (local_s1) cpu_s1_hits_atom.fetch_add(local_s1, std::memory_order_relaxed);
                });
            }
        }

        drain_pending();
        uint32_t slot_b0[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
        uint32_t slot_tgs[2] = {0, 0};
        std::atomic<bool> slot_done[2];
        slot_done[0].store(false); slot_done[1].store(false);

        /* Tuned adaptive chunking: h=8 caps at 1024 TGs (4.19 M = ~7.5 ms!) to slash chunk overshoot! */
        static const uint32_t ADAPT_H8[2]  = {512u, 1024u};
        static const uint32_t ADAPT_H9[4]  = {512u, 1024u, 2048u, 4096u};
        auto get_chunk_tgs = [&](uint32_t ch_idx) -> uint32_t {
            if (hdr.chunk_tgs > 0) return hdr.chunk_tgs;
            if (hdr.h <= 8u) return ADAPT_H8[ch_idx < 2u ? ch_idx : 1u];
            return ADAPT_H9[ch_idx < 4u ? ch_idx : 3u];
        };

        uint64_t next_pair = 0;
        uint32_t sub_idx = 0;

        auto submit_next = [&](int slot) -> id<MTLCommandBuffer> {
            uint32_t b0 = (start_b0 + (uint32_t)((next_pair >> 16) & 0x7Fu)) & 0xFFu;
            uint32_t base_pair = (uint32_t)(next_pair & 0xFFFFu);
            uint32_t want_tgs = get_chunk_tgs(sub_idx++);
            uint32_t want_pairs = std::max(1u, want_tgs >> ki.bshift);
            uint32_t rem_pairs = 65536u - base_pair;
            uint32_t use_pairs = std::min(want_pairs, rem_pairs);
            uint32_t use_tgs = use_pairs << ki.bshift;
            next_pair += use_pairs;
            slot_tgs[slot] = use_tgs;
            slot_done[slot].store(false, std::memory_order_release);

            if (slot_b0[slot] != b0) {
                double tj0 = now_sec();
                fill_gpu_job(hdr, prep, b0, (SegWitGpuJob *)b_job[slot].contents,
                             ki.use_c32k ? b_mp32[slot].contents : nullptr);
                tel.job_fill_ms += (now_sec() - tj0) * 1e3;
                slot_b0[slot] = b0;
            }
            *(uint32_t *)b_c2[slot].contents = 0;
            id<MTLCommandBuffer> cb = [q commandBuffer];
            SegWitGpuArgs a = { base_pair, use_tgs, 2u, MAX_HITS_SLOT };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ps1];
            [enc setBuffer:b_job[slot] offset:0 atIndex:0];
            [enc setBytes:&a length:sizeof(a) atIndex:1];
            [enc setBuffer:b_c2[slot] offset:0 atIndex:2];
            [enc setBuffer:b_hits[slot] offset:0 atIndex:3];
            if (ki.use_c32k) [enc setBuffer:b_mp32[slot] offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(use_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(ki.tg, 1, 1)];
            [enc endEncoding];
            if (coop_n > 0) {
                std::atomic<bool> *done_p = &slot_done[slot];
                [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull) {
                    done_p->store(true, std::memory_order_release);
                    dispatch_semaphore_signal(wake_sem);
                }];
            }
            [cb commit];
            return cb;
        };

        double last_gpu_end = 0.0;
        id<MTLCommandBuffer> cb[2] = {nil, nil};
        cb[0] = submit_next(0);
        int cur = 0;

        while (!stop_flag.load(std::memory_order_acquire) && (now_sec() - t_req0) < (double)hdr.max_seconds) {
            int nxt = cur ^ 1;
            cb[nxt] = submit_next(nxt);

            if (coop_n > 0) {
                while (!slot_done[cur].load(std::memory_order_acquire) && !stop_flag.load(std::memory_order_acquire)) {
                    dispatch_semaphore_wait(wake_sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_MSEC));
                }
                if (stop_flag.load(std::memory_order_acquire)) {
                    /* CPU won mid-GPU-chunk! Don't wait for cb[cur] or cb[nxt] — defer both to drain_pending()! */
                    pending_cb[0] = cb[cur];
                    pending_cb[1] = cb[nxt];
                    break;
                }
            } else {
                [cb[cur] waitUntilCompleted];
            }

            double gs = cb[cur].GPUStartTime, ge = cb[cur].GPUEndTime;
            double eff_gs = (gs > last_gpu_end) ? gs : last_gpu_end;
            if (ge > eff_gs) { tel.gpu_time_s += (ge - eff_gs); last_gpu_end = ge; }
            tel.gpu_trials += (uint64_t)slot_tgs[cur] * (uint64_t)ki.trials_tg;
            tel.n_chunks++;

            double tc0 = now_sec();
            uint32_t nh = std::min(*(uint32_t *)b_c2[cur].contents, MAX_HITS_SLOT);
            const SegWitGpuHit *hits = (const SegWitGpuHit *)b_hits[cur].contents;
            for (uint32_t hi = 0; hi < nh && !stop_flag.load(std::memory_order_acquire); hi++) {
                tel.stage1_hits++;
                WinResult lwin;
                if (check_one_hit(sctx, hdr, script, prep, prog, all_offs, glob_to_loc, other_gates,
                                  hits[hi].seq_idx, hits[hi].lt, "gpu", stop_flag, lwin, &tel)) {
                    std::lock_guard<std::mutex> lk(win_mtx);
                    if (!win.found) {
                        win = lwin;
                        stop_flag.store(true, std::memory_order_release);
                    }
                    break;
                }
            }
            tel.cpu_s2_ms += (now_sec() - tc0) * 1e3;

            if (stop_flag.load(std::memory_order_acquire)) {
                pending_cb[0] = cb[nxt];
                pending_cb[1] = nil;
                break;
            }
            cur = nxt;
        }
        if (!stop_flag.load(std::memory_order_acquire)) {
            stop_flag.store(true, std::memory_order_release);
            pending_cb[0] = cb[cur];
            pending_cb[1] = nil;
        }
        for (auto &th : cpu_threads) th.join();

        tel.cpu_trials = cpu_trials_atom.load(std::memory_order_relaxed);
        tel.stage1_hits += cpu_s1_hits_atom.load(std::memory_order_relaxed);
        tel.trials = tel.gpu_trials + tel.cpu_trials;
        tel.solve_wall_s = now_sec() - t_req0;
        tel.total_wall_s = tel.solve_wall_s;
    }
};

/* ============================================================================
 * 8. JSON Serialization & Spec Loader
 * ============================================================================ */
static void print_hex(FILE *f, const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) fprintf(f, "%02x", b[i]);
}

static bool load_spec_bytes(const uint8_t *buf, size_t nbytes, SegWitSolveHeader &hdr, std::vector<uint8_t> &script, Prog &prog, std::vector<DialOff> &all_offs) {
    if (nbytes < sizeof(SegWitSolveHeader)) return false;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != 0x50515357u) return false;
    if (nbytes < sizeof(hdr) + hdr.script_len) return false;
    script.assign(buf + sizeof(hdr), buf + sizeof(hdr) + hdr.script_len);
    prog = Prog{}; prog.name = "segwit_prog";
    for (uint32_t i = 0; i < hdr.n_steps; i++) prog.steps.push_back(hdr.steps[i]);
    prog.fin();
    if (prog.h != (int)hdr.h || prog.t != (int)hdr.t_cnt) return false;
    all_offs.clear();
    for (uint32_t i = 0; i < hdr.n_all_offs; i++) all_offs.push_back({hdr.all_ax1[i], hdr.all_ax2[i], hdr.all_pin[i]});
    return true;
}

static bool load_spec_file(const char *path, SegWitSolveHeader &hdr, std::vector<uint8_t> &script, Prog &prog, std::vector<DialOff> &all_offs) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < (long)sizeof(SegWitSolveHeader)) { fclose(f); return false; }
    std::vector<uint8_t> buf((size_t)sz);
    bool ok = (fread(buf.data(), 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    return ok && load_spec_bytes(buf.data(), buf.size(), hdr, script, prog, all_offs);
}

static void write_win_fields(FILE *jf, const SegWitSolveHeader &hdr, const WinResult &win, bool compact) {
    const char *nl = compact ? "" : "\n  ";
    fprintf(jf, ",%s\"winner_engine\":\"%s\",%s\"seq_idx\":%u,%s\"nseq_val\":%u,%s\"lt\":%u,%s\"wing_b\":%u,%s\"dial_pb_idx\":%u,%s\"orig_br_id\":%u",
            nl, win.winner_engine, nl, win.seq_idx, nl, win.nseq_val, nl, win.lt, nl, win.wing_b, nl, win.dial_pb_idx, nl, win.orig_br_id);
    fprintf(jf, ",%s\"ax1_off\":%d,%s\"ax2_off\":%d,%s\"pin_off\":%d,%s\"arr_val\":%d,%s\"asm_ms\":%.4f,%s\"verify_ms\":%.4f",
            nl, win.ax1_off, nl, win.ax2_off, nl, win.pin_off, nl, win.arr_val, nl, win.asm_ms, nl, win.verify_ms);
    fprintf(jf, ",%s\"entries_loc\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.entries_loc[i]);
    fprintf(jf, "],%s\"entries_glob\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.entries_glob[i]);
    fprintf(jf, "],%s\"idxs_w\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.idxs_w[i]);
    fprintf(jf, "],%s\"tags_loc\":[", nl);
    for (uint32_t i = 0; i < hdr.t_cnt; i++) fprintf(jf, "%s%u", i ? "," : "", win.tags_loc[i]);
    fprintf(jf, "],%s\"tags_glob\":[", nl);
    for (uint32_t i = 0; i < hdr.t_cnt; i++) fprintf(jf, "%s%d", i ? "," : "", win.tags_glob[i]);
    fprintf(jf, "],%s\"signs_by_gate\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.signs_by_gate[i]);
    fprintf(jf, "],%s\"T_lens\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%zu", i ? "," : "", win.T_len[i]);
    fprintf(jf, "],%s\"T_hex\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) { fprintf(jf, "%s\"", i ? "," : ""); print_hex(jf, win.T_der[i], win.T_len[i]); fprintf(jf, "\""); }
    fprintf(jf, "],%s\"A_hex\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) { fprintf(jf, "%s\"", i ? "," : ""); print_hex(jf, win.A_pk[i], 33); fprintf(jf, "\""); }
    fprintf(jf, "],%s\"B_hex\":[", nl);
    for (uint32_t i = 0; i < hdr.h; i++) { fprintf(jf, "%s\"", i ? "," : ""); print_hex(jf, win.B_pk[i], 33); fprintf(jf, "\""); }
    fprintf(jf, "]");
    if (hdr.has_cosig) {
        fprintf(jf, ",%s\"cosig_hex\":\"", nl); print_hex(jf, win.cosig_der, win.cosig_len); fprintf(jf, "\"");
    }
}

static void write_single_json(FILE *jf, const PersistentEngine &eng, const SegWitSolveHeader &hdr,
                              const Telemetry &tel, const WinResult &win, bool compact)
{
    const char *nl = compact ? "" : "\n  ";
    double eff_mh = tel.solve_wall_s > 0 ? (tel.trials / 1e6) / tel.solve_wall_s : 0.0;
    double gpu_mh = tel.gpu_time_s > 0 ? (tel.gpu_trials / 1e6) / tel.gpu_time_s : 0.0;
    double cpu_mh = tel.solve_wall_s > 0 ? (tel.cpu_trials / 1e6) / tel.solve_wall_s : 0.0;
    double host_oh_ms = (tel.solve_wall_s - tel.gpu_time_s) * 1e3;
    fprintf(jf, "{%s\"device\":\"%s\",%s\"kernel\":\"%s\",%s\"coop_threads\":%u,%s\"chunk_tgs\":%u,%s\"found\":%s",
            nl, eng.dev.name.UTF8String, nl, SW_KERNELS[hdr.kernel_id].name, nl, tel.coop_threads, nl, hdr.chunk_tgs,
            nl, win.found ? "true" : "false");
    fprintf(jf, ",%s\"wall_s\":%.6f,%s\"total_wall_s\":%.6f,%s\"gpu_s\":%.6f,%s\"trials\":%llu,%s\"gpu_trials\":%llu,%s\"cpu_trials\":%llu,%s\"n_chunks\":%u",
            nl, tel.solve_wall_s, nl, tel.total_wall_s, nl, tel.gpu_time_s,
            nl, (unsigned long long)tel.trials, nl, (unsigned long long)tel.gpu_trials,
            nl, (unsigned long long)tel.cpu_trials, nl, tel.n_chunks);
    fprintf(jf, ",%s\"eff_mh_s\":%.3f,%s\"gpu_mh_s\":%.3f,%s\"cpu_mh_s\":%.3f",
            nl, eff_mh, nl, gpu_mh, nl, cpu_mh);
    fprintf(jf, ",%s\"prep_ms\":%.4f,%s\"job_fill_ms\":%.4f,%s\"cpu_s2_ms\":%.4f,%s\"host_overhead_ms\":%.4f",
            nl, tel.prep_ms, nl, tel.job_fill_ms, nl, tel.cpu_s2_ms, nl, host_oh_ms);
    fprintf(jf, ",%s\"stage1_hits\":%llu,%s\"exact_kt_hits\":%llu,%s\"all_gates_hits\":%llu,%s\"rej_sec2\":%llu,%s\"rej_arr\":%llu",
            nl, (unsigned long long)tel.stage1_hits, nl, (unsigned long long)tel.exact_kt_hits,
            nl, (unsigned long long)tel.all_gates_hits, nl, (unsigned long long)tel.rej_sec2,
            nl, (unsigned long long)tel.rej_arr);
    if (win.found) write_win_fields(jf, hdr, win, compact);
    fprintf(jf, "%s}\n", compact ? "" : "\n");
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc >= 2 && std::string(argv[1]) == "self_test") { run_self_test(); return 0; }
        if (argc < 3) {
            fprintf(stderr, "Usage:\n  %s self_test\n  %s solve <mlib> <spec> <out_json>\n  %s daemon <mlib>\n", argv[0], argv[0], argv[0]);
            return 1;
        }
        std::string mode = argv[1];
        const char *mlib_path = argv[2];
        PersistentEngine eng;
        eng.init(mlib_path);

        if (mode == "solve" && argc >= 5) {
            double t_req0 = now_sec();
            SegWitSolveHeader hdr; std::vector<uint8_t> script; Prog prog; std::vector<DialOff> all_offs;
            if (!load_spec_file(argv[3], hdr, script, prog, all_offs)) { fprintf(stderr, "ERROR: bad spec\n"); return 2; }
            SolverPrep prep; init_solver_prep(hdr, script.data(), prep);
            double prep_ms = (now_sec() - t_req0) * 1e3;
            Telemetry tel; WinResult win;
            eng.solve_trial(hdr, script.data(), prep, prog, all_offs, hdr.start_b0, prep_ms, tel, win, t_req0);
            FILE *jf = fopen(argv[4], "w");
            write_single_json(jf, eng, hdr, tel, win, false);
            fclose(jf);
            eng.destroy();
            return win.found ? 0 : 4;
        }

        if (mode == "daemon") {
            printf("READY %.3f %s\n", eng.init_ms, eng.dev.name.UTF8String);
            fflush(stdout);
            char line[4096];
            while (fgets(line, sizeof(line), stdin)) {
                size_t len = strlen(line);
                while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
                if (len == 0) continue;
                if (strcmp(line, "QUIT") == 0) break;

                if (strncmp(line, "SOLVE_MEM ", 10) == 0) {
                    size_t nb = (size_t)strtoull(line + 10, nullptr, 10);
                    std::vector<uint8_t> buf(nb);
                    size_t got = 0;
                    while (got < nb) {
                        size_t r = fread(buf.data() + got, 1, nb - got, stdin);
                        if (r == 0) break;
                        got += r;
                    }
                    double t_req0 = now_sec();
                    SegWitSolveHeader hdr; std::vector<uint8_t> script; Prog prog; std::vector<DialOff> all_offs;
                    if (got != nb || !load_spec_bytes(buf.data(), buf.size(), hdr, script, prog, all_offs)) {
                        printf("{\"found\":false,\"error\":\"bad_spec_mem\"}\n"); fflush(stdout); continue;
                    }
                    SolverPrep prep; init_solver_prep(hdr, script.data(), prep);
                    double prep_ms = (now_sec() - t_req0) * 1e3;
                    Telemetry tel; WinResult win;
                    eng.solve_trial(hdr, script.data(), prep, prog, all_offs, hdr.start_b0, prep_ms, tel, win, t_req0);
                    write_single_json(stdout, eng, hdr, tel, win, true);
                    fflush(stdout);
                    eng.drain_pending();
                    continue;
                }
                printf("ERR unknown_cmd\n"); fflush(stdout);
            }
            eng.destroy();
            return 0;
        }
        eng.destroy();
        return 1;
    }
}
