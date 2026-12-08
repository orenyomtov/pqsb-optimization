/*
 * Zero-GPU Plain-CPU ARMv8-Crypto Standard SegWit P2WSH Solver (`segwit_cpu_solver.cpp`)
 *
 * Uses zero GPU / zero Metal: 100% ARMv8 SHA-2 Crypto Extensions (4-way ILP round-8-skipping
 * BIP-143 Twin-4 search) + libsecp256k1 key assembly and 4h(+1) ECDSA self-verification.
 *
 * Usage:
 *   ./segwit_cpu_solver self_test
 *   ./segwit_cpu_solver solve <spec_bin> <out_json> [n_threads]
 *   ./segwit_cpu_solver solve_multi <spec_bin> <out_json> <n_trials> [n_threads]
 */
#include <CommonCrypto/CommonDigest.h>
#include <arm_neon.h>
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
 * 1. Shared Spec Header Struct (binary-compatible with segwit_solver)
 * ============================================================================ */
enum { OP_ID = 0, OP_SUB = 1, OP_ADD = 2, OP_AD2 = 3, OP_SUB1A = 4, OP_TUCK = 5, OP_1ADD = 6, OP_1SUB = 7 };
struct SegWitStep { int32_t kind, arg, sh_axis; };

struct SegWitSolveHeader {
    uint32_t magic;
    uint32_t h;
    uint32_t N_tot;
    uint32_t P;
    uint32_t n_banks;
    uint32_t n_dial_pbs;
    uint32_t n_all_offs;
    uint32_t mu;
    uint32_t k_tight;
    uint32_t g2_gate;
    uint32_t kernel_id;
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
    uint32_t chunk_tgs;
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
 * 2. ARMv8 Hardware SHA-256 (Single-Block + Round-8-Skip 4-Way ILP Twin-4!)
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

static inline void sha256_compress_arm64(uint32_t state[8], const uint8_t blk[64]) {
    uint32x4_t abcd = vld1q_u32(state), efgh = vld1q_u32(state + 4);
    uint32x4_t abcd0 = abcd, efgh0 = efgh;
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk +  0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));
    #define SQ(M, IDX) do { uint32x4_t wk_ = vaddq_u32((M), vld1q_u32(K256 + (IDX))); uint32x4_t t_ = abcd; abcd = vsha256hq_u32(abcd, efgh, wk_); efgh = vsha256h2q_u32(efgh, t_, wk_); } while(0)
    #define SS(A, B, C, D) (A) = vsha256su1q_u32(vsha256su0q_u32((A), (B)), (C), (D))
    SQ(m0,  0); SS(m0, m1, m2, m3); SQ(m1,  4); SS(m1, m2, m3, m0); SQ(m2,  8); SS(m2, m3, m0, m1); SQ(m3, 12); SS(m3, m0, m1, m2);
    SQ(m0, 16); SS(m0, m1, m2, m3); SQ(m1, 20); SS(m1, m2, m3, m0); SQ(m2, 24); SS(m2, m3, m0, m1); SQ(m3, 28); SS(m3, m0, m1, m2);
    SQ(m0, 32); SS(m0, m1, m2, m3); SQ(m1, 36); SS(m1, m2, m3, m0); SQ(m2, 40); SS(m2, m3, m0, m1); SQ(m3, 44); SS(m3, m0, m1, m2);
    SQ(m0, 48); SQ(m1, 52); SQ(m2, 56); SQ(m3, 60);
    #undef SQ
    #undef SS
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

/* Expand schedule quads [2..15] for rem=35 (shared across ALL 256 nSequence midstates!) */
static inline void expand_schedule_r8_hw(uint32x4_t m0, uint32x4_t m1, uint32x4_t m2, uint32x4_t m3, uint32x4_t wk_out[16]) {
    #define S_QUAD(M, IDX, OUT) (OUT) = vaddq_u32((M), vld1q_u32(K256 + (IDX)))
    #define S_STEP(A, B, C, D)  (A) = vsha256su1q_u32(vsha256su0q_u32((A), (B)), (C), (D))
    S_STEP(m0, m1, m2, m3);
    S_STEP(m1, m2, m3, m0);
    S_QUAD(m2,  8, wk_out[ 2]); S_STEP(m2, m3, m0, m1);
    S_QUAD(m3, 12, wk_out[ 3]); S_STEP(m3, m0, m1, m2);
    S_QUAD(m0, 16, wk_out[ 4]); S_STEP(m0, m1, m2, m3);
    S_QUAD(m1, 20, wk_out[ 5]); S_STEP(m1, m2, m3, m0);
    S_QUAD(m2, 24, wk_out[ 6]); S_STEP(m2, m3, m0, m1);
    S_QUAD(m3, 28, wk_out[ 7]); S_STEP(m3, m0, m1, m2);
    S_QUAD(m0, 32, wk_out[ 8]); S_STEP(m0, m1, m2, m3);
    S_QUAD(m1, 36, wk_out[ 9]); S_STEP(m1, m2, m3, m0);
    S_QUAD(m2, 40, wk_out[10]); S_STEP(m2, m3, m0, m1);
    S_QUAD(m3, 44, wk_out[11]); S_STEP(m3, m0, m1, m2);
    S_QUAD(m0, 48, wk_out[12]);
    S_QUAD(m1, 52, wk_out[13]);
    S_QUAD(m2, 56, wk_out[14]);
    S_QUAD(m3, 60, wk_out[15]);
    #undef S_QUAD
    #undef S_STEP
}

/* Round-8-skipping 4-way ILP ARMv8 HW SHA-256d (2 Twin-4 pairs = 4 chains, skipping inner r0..r7 & outer final h2!) */
static inline void dsha_2pairs_4way_r8_hw(
    uint32x4_t r8a0_0, uint32x4_t r8a1_0, uint32x4_t r8b0_0, uint32x4_t r8b1_0,
    uint32x4_t r8a0_1, uint32x4_t r8a1_1, uint32x4_t r8b0_1, uint32x4_t r8b1_1,
    uint32x4_t ma0_0,  uint32x4_t ma1_0,  uint32x4_t mb0_0,  uint32x4_t mb1_0,
    uint32x4_t ma0_1,  uint32x4_t ma1_1,  uint32x4_t mb0_1,  uint32x4_t mb1_1,
    const uint32x4_t wka[16], const uint32x4_t wkb[16],
    uint32x4_t &oa0, uint32x4_t &ob0, uint32x4_t &oa1, uint32x4_t &ob1)
{
    uint32x4_t a0 = r8a0_0, e0 = r8a1_0, a1 = r8b0_0, e1 = r8b1_0;
    uint32x4_t a2 = r8a0_1, e2 = r8a1_1, a3 = r8b0_1, e3 = r8b1_1;
    for (int i = 2; i < 16; ++i) {
        uint32x4_t wa = wka[i], wb = wkb[i];
        uint32x4_t t0 = a0, t1 = a1, t2 = a2, t3 = a3;
        a0 = vsha256hq_u32(a0, e0, wa); e0 = vsha256h2q_u32(e0, t0, wa);
        a1 = vsha256hq_u32(a1, e1, wb); e1 = vsha256h2q_u32(e1, t1, wb);
        a2 = vsha256hq_u32(a2, e2, wa); e2 = vsha256h2q_u32(e2, t2, wa);
        a3 = vsha256hq_u32(a3, e3, wb); e3 = vsha256h2q_u32(e3, t3, wb);
    }
    uint32x4_t m0_0 = vaddq_u32(a0, ma0_0), m1_0 = vaddq_u32(e0, ma1_0);
    uint32x4_t m0_1 = vaddq_u32(a1, mb0_0), m1_1 = vaddq_u32(e1, mb1_0);
    uint32x4_t m0_2 = vaddq_u32(a2, ma0_1), m1_2 = vaddq_u32(e2, ma1_1);
    uint32x4_t m0_3 = vaddq_u32(a3, mb0_1), m1_3 = vaddq_u32(e3, mb1_1);

    uint32x4_t iv0 = vld1q_u32(IV256), iv1 = vld1q_u32(IV256 + 4);
    a0 = iv0; e0 = iv1; a1 = iv0; e1 = iv1; a2 = iv0; e2 = iv1; a3 = iv0; e3 = iv1;
    uint32x4_t pad2 = {0x80000000u, 0u, 0u, 0u}, pad3 = {0u, 0u, 0u, 256u};
    uint32x4_t m2_0 = pad2, m3_0 = pad3, m2_1 = pad2, m3_1 = pad3;
    uint32x4_t m2_2 = pad2, m3_2 = pad3, m2_3 = pad2, m3_3 = pad3;

    #define OQ4(X0, X1, X2, X3, IDX) do { \
        uint32x4_t kv_ = vld1q_u32(K256 + (IDX)); \
        uint32x4_t w0_ = vaddq_u32((X0), kv_), w1_ = vaddq_u32((X1), kv_); \
        uint32x4_t w2_ = vaddq_u32((X2), kv_), w3_ = vaddq_u32((X3), kv_); \
        uint32x4_t t0_ = a0, t1_ = a1, t2_ = a2, t3_ = a3; \
        a0 = vsha256hq_u32(a0, e0, w0_); e0 = vsha256h2q_u32(e0, t0_, w0_); \
        a1 = vsha256hq_u32(a1, e1, w1_); e1 = vsha256h2q_u32(e1, t1_, w1_); \
        a2 = vsha256hq_u32(a2, e2, w2_); e2 = vsha256h2q_u32(e2, t2_, w2_); \
        a3 = vsha256hq_u32(a3, e3, w3_); e3 = vsha256h2q_u32(e3, t3_, w3_); \
    } while (0)
    #define OS4(A0,B0,C0,D0, A1,B1,C1,D1, A2,B2,C2,D2, A3,B3,C3,D3) do { \
        (A0) = vsha256su1q_u32(vsha256su0q_u32((A0), (B0)), (C0), (D0)); \
        (A1) = vsha256su1q_u32(vsha256su0q_u32((A1), (B1)), (C1), (D1)); \
        (A2) = vsha256su1q_u32(vsha256su0q_u32((A2), (B2)), (C2), (D2)); \
        (A3) = vsha256su1q_u32(vsha256su0q_u32((A3), (B3)), (C3), (D3)); \
    } while (0)

    OQ4(m0_0, m0_1, m0_2, m0_3,  0); OS4(m0_0,m1_0,m2_0,m3_0, m0_1,m1_1,m2_1,m3_1, m0_2,m1_2,m2_2,m3_2, m0_3,m1_3,m2_3,m3_3);
    OQ4(m1_0, m1_1, m1_2, m1_3,  4); OS4(m1_0,m2_0,m3_0,m0_0, m1_1,m2_1,m3_1,m0_1, m1_2,m2_2,m3_2,m0_2, m1_3,m2_3,m3_3,m0_3);
    OQ4(m2_0, m2_1, m2_2, m2_3,  8); OS4(m2_0,m3_0,m0_0,m1_0, m2_1,m3_1,m0_1,m1_1, m2_2,m3_2,m0_2,m1_2, m2_3,m3_3,m0_3,m1_3);
    OQ4(m3_0, m3_1, m3_2, m3_3, 12); OS4(m3_0,m0_0,m1_0,m2_0, m3_1,m0_1,m1_1,m2_1, m3_2,m0_2,m1_2,m2_2, m3_3,m0_3,m1_3,m2_3);
    OQ4(m0_0, m0_1, m0_2, m0_3, 16); OS4(m0_0,m1_0,m2_0,m3_0, m0_1,m1_1,m2_1,m3_1, m0_2,m1_2,m2_2,m3_2, m0_3,m1_3,m2_3,m3_3);
    OQ4(m1_0, m1_1, m1_2, m1_3, 20); OS4(m1_0,m2_0,m3_0,m0_0, m1_1,m2_1,m3_1,m0_1, m1_2,m2_2,m3_2,m0_2, m1_3,m2_3,m3_3,m0_3);
    OQ4(m2_0, m2_1, m2_2, m2_3, 24); OS4(m2_0,m3_0,m0_0,m1_0, m2_1,m3_1,m0_1,m1_1, m2_2,m3_2,m0_2,m1_2, m2_3,m3_3,m0_3,m1_3);
    OQ4(m3_0, m3_1, m3_2, m3_3, 28); OS4(m3_0,m0_0,m1_0,m2_0, m3_1,m0_1,m1_1,m2_1, m3_2,m0_2,m1_2,m2_2, m3_3,m0_3,m1_3,m2_3);
    OQ4(m0_0, m0_1, m0_2, m0_3, 32); OS4(m0_0,m1_0,m2_0,m3_0, m0_1,m1_1,m2_1,m3_1, m0_2,m1_2,m2_2,m3_2, m0_3,m1_3,m2_3,m3_3);
    OQ4(m1_0, m1_1, m1_2, m1_3, 36); OS4(m1_0,m2_0,m3_0,m0_0, m1_1,m2_1,m3_1,m0_1, m1_2,m2_2,m3_2,m0_2, m1_3,m2_3,m3_3,m0_3);
    OQ4(m2_0, m2_1, m2_2, m2_3, 40); OS4(m2_0,m3_0,m0_0,m1_0, m2_1,m3_1,m0_1,m1_1, m2_2,m3_2,m0_2,m1_2, m2_3,m3_3,m0_3,m1_3);
    OQ4(m3_0, m3_1, m3_2, m3_3, 44); OS4(m3_0,m0_0,m1_0,m2_0, m3_1,m0_1,m1_1,m2_1, m3_2,m0_2,m1_2,m2_2, m3_3,m0_3,m1_3,m2_3);
    OQ4(m0_0, m0_1, m0_2, m0_3, 48);
    OQ4(m1_0, m1_1, m1_2, m1_3, 52);
    OQ4(m2_0, m2_1, m2_2, m2_3, 56);
    /* Final quad 60: only need a0..a3 (skip vsha256h2q_u32!) */
    {
        uint32x4_t kv = vld1q_u32(K256 + 60);
        a0 = vsha256hq_u32(a0, e0, vaddq_u32(m3_0, kv));
        a1 = vsha256hq_u32(a1, e1, vaddq_u32(m3_1, kv));
        a2 = vsha256hq_u32(a2, e2, vaddq_u32(m3_2, kv));
        a3 = vsha256hq_u32(a3, e3, vaddq_u32(m3_3, kv));
    }
    #undef OQ4
    #undef OS4
    oa0 = vaddq_u32(a0, iv0);
    ob0 = vaddq_u32(a1, iv0);
    oa1 = vaddq_u32(a2, iv0);
    ob1 = vaddq_u32(a3, iv0);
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
    uint32_t sh = 1u; memcpy(out + pos, &sh, 4); pos += 4;
    return pos;
}

/* ============================================================================
 * 3. Exact 256-Bit Arithmetic mod N + libsecp256k1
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
    int b = (int)D - 28; int a_bit = 8 * b - 9, L_bit = 8 * b - 1;
    memset(a_out, 0, 32); a_out[a_bit / 64] = 1ULL << (a_bit % 64);
    memset(L_out, 0, 32);
    for (int i = 0; i < L_bit / 64; i++) L_out[i] = ~0ULL;
    if (L_bit % 64) L_out[L_bit / 64] = (1ULL << (L_bit % 64)) - 1ULL;
    uint64_t one[4] = {1, 0, 0, 0}; sub256(a_out, one, floor_out);
}
static size_t encode_der_r_u(const uint64_t u[4], uint8_t out[74]) {
    uint8_t ub[32]; u256_to_bytes32_be(u, ub);
    int first = 0; while (first < 31 && ub[first] == 0) first++;
    bool need_pad = (ub[first] & 0x80) != 0;
    int slen = (32 - first) + (need_pad ? 1 : 0);
    int rlen = 21, seq_len = 2 + rlen + 2 + slen;
    size_t p = 0;
    out[p++] = 0x30; out[p++] = (uint8_t)seq_len; out[p++] = 0x02; out[p++] = (uint8_t)rlen;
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
        if ((exp[bit / 64] >> (bit % 64)) & 1ULL) if (!secp256k1_ec_seckey_tweak_mul(ctx, acc, base)) exit(8);
        if (bit < 255) if (!secp256k1_ec_seckey_tweak_mul(ctx, base, base)) exit(8);
    }
    memcpy(RINV_BE, acc, 32);
}

/* ============================================================================
 * 4. Exact Section-2 Simulator + arrangements() <= mu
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
    std::string name; std::vector<SegWitStep> steps; int h = 0, t = 0;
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
        if (!stk.empty()) { fprintf(stderr, "FATAL: bad Prog %s\n", name.c_str()); exit(9); }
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

/* ============================================================================
 * 5. CPU SolverPrep (Cold TX Midstates + r8 Pre-Fold + O(1) Bitmasks!)
 * ============================================================================ */
struct CpuPrep {
    uint8_t   hash_seqs[256][32];
    uint32_t  pre_seqs[256];
    uint32_t  mid_a[256][8], mid_b[256][8];
    uint32x4_t midA0[256], midA1[256], midB0[256], midB1[256];
    uint32x4_t r8A0[256],  r8A1[256],  r8B0[256],  r8B1[256];
    uint8_t   tail_a_tmpl[64], tail_b_tmpl[64];
    uint32_t  wA_base[16], wB_base[16];
    uint64_t  a_lim[12][4], L_lim[12][4], fl_lim[12][4];
    uint32_t  hc_mh, hc_wh, hc_shift_add;
    uint32_t  hc_mask1024[32], hc_mask256[8];
    bool      is_odd_flat;
    std::vector<int> by_top9[512];
};

static void init_cpu_prep(const SegWitSolveHeader &hdr, const uint8_t *script, int n_threads, CpuPrep &prep) {
    uint32_t pb_a = hdr.cs_gates[hdr.k_tight + 1];
    uint32_t pb_b = hdr.cs_gates[0];

    /* Build 1-block tail templates for rem=(35,35) FIRST so we have m0, m1 for r8 pre-fold! */
    {
        uint8_t buf[4096], hseq0[32];
        uint32_t s0 = hdr.seq_base;
        sha256d_hw((const uint8_t *)&s0, 4, hseq0);
        auto mk_tail = [&](uint32_t pb, uint8_t tmpl[64], uint32_t wbase[16]) {
            size_t len = build_bip143_preimage(hdr, script, pb, hseq0, s0, 0, buf);
            size_t cut = ((len - 8) / 64) * 64;
            size_t rem = (len - 8) - cut, tlen = len - cut;
            if (rem != 35 || tlen > 55) {
                fprintf(stderr, "FATAL: CPU solver requires rem=(35,35), got rem=%zu tlen=%zu\n", rem, tlen);
                exit(9);
            }
            memset(tmpl, 0, 64);
            memcpy(tmpl, buf + cut, tlen);
            tmpl[tlen] = 0x80;
            uint64_t bits = (uint64_t)len * 8ULL;
            for (int i = 0; i < 8; i++) tmpl[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
            for (int i = 0; i < 16; i++) {
                wbase[i] = ((uint32_t)tmpl[4*i]<<24) | ((uint32_t)tmpl[4*i+1]<<16) | ((uint32_t)tmpl[4*i+2]<<8) | tmpl[4*i+3];
            }
        };
        mk_tail(pb_a, prep.tail_a_tmpl, prep.wA_base);
        mk_tail(pb_b, prep.tail_b_tmpl, prep.wB_base);
    }

    uint32x4_t wk0 = vaddq_u32(vld1q_u32(prep.wA_base + 0), vld1q_u32(K256 + 0));
    uint32x4_t wk1 = vaddq_u32(vld1q_u32(prep.wA_base + 4), vld1q_u32(K256 + 4));

    /* Parallel ARMv8 HW SHA-256 midstate + Round-8 pre-fold across CPU threads (~0.15 ms!) */
    int nt = std::min(8, std::max(1, n_threads));
    std::vector<std::thread> ths;
    for (int tid = 0; tid < nt; ++tid) {
        ths.emplace_back([&, tid]() {
            uint8_t buf[4096];
            uint32_t k0 = (uint32_t)(tid * 256 / nt), k1 = (uint32_t)((tid + 1) * 256 / nt);
            for (uint32_t k = k0; k < k1; ++k) {
                uint32_t sv = hdr.seq_base + k;
                sha256d_hw((const uint8_t *)&sv, 4, prep.hash_seqs[k]);
                prep.pre_seqs[k] = sv;
                size_t la = build_bip143_preimage(hdr, script, pb_a, prep.hash_seqs[k], sv, 0, buf);
                sha256_midstate_hw(buf, ((la - 8) / 64) * 64, prep.mid_a[k]);
                size_t lb = build_bip143_preimage(hdr, script, pb_b, prep.hash_seqs[k], sv, 0, buf);
                sha256_midstate_hw(buf, ((lb - 8) / 64) * 64, prep.mid_b[k]);

                uint32x4_t ma0 = vld1q_u32(prep.mid_a[k]), ma1 = vld1q_u32(prep.mid_a[k] + 4);
                uint32x4_t mb0 = vld1q_u32(prep.mid_b[k]), mb1 = vld1q_u32(prep.mid_b[k] + 4);
                prep.midA0[k] = ma0; prep.midA1[k] = ma1;
                prep.midB0[k] = mb0; prep.midB1[k] = mb1;

                uint32x4_t t;
                t = ma0; ma0 = vsha256hq_u32(ma0, ma1, wk0); ma1 = vsha256h2q_u32(ma1, t, wk0);
                t = ma0; ma0 = vsha256hq_u32(ma0, ma1, wk1); ma1 = vsha256h2q_u32(ma1, t, wk1);
                t = mb0; mb0 = vsha256hq_u32(mb0, mb1, wk0); mb1 = vsha256h2q_u32(mb1, t, wk0);
                t = mb0; mb0 = vsha256hq_u32(mb0, mb1, wk1); mb1 = vsha256h2q_u32(mb1, t, wk1);
                prep.r8A0[k] = ma0; prep.r8A1[k] = ma1;
                prep.r8B0[k] = mb0; prep.r8B1[k] = mb1;
            }
        });
    }
    for (auto &th : ths) th.join();

    for (uint32_t k = 0; k < hdr.h; k++) make_bounds(hdr.Ds[k], prep.a_lim[k], prep.L_lim[k], prep.fl_lim[k]);
    uint32_t L32 = (uint32_t)(prep.L_lim[hdr.k_tight][3] >> 32);
    prep.hc_mh = ((L32 + 1u) >> 1) + 6u;
    prep.hc_wh = 2u * prep.hc_mh + 1u;
    uint32_t emax = 2u * prep.hc_mh;
    prep.hc_shift_add = emax + 2u;

    memset(prep.hc_mask1024, 0, sizeof(prep.hc_mask1024));
    memset(prep.hc_mask256, 0, sizeof(prep.hc_mask256));
    for (int i = 0; i < 512; i++) prep.by_top9[i].clear();
    prep.is_odd_flat = true;

    for (uint32_t i = 0; i < hdr.N_tot; i++) {
        uint64_t tp[4], tn[4];
        memcpy(tp, hdr.scalars_le[i], 32);
        sub256(SECP_N, tp, tn);
        prep.by_top9[(uint32_t)(tp[3] >> 55)].push_back((int)i);
        uint32_t vs[2] = {(uint32_t)(tp[3] >> 32), (uint32_t)(tn[3] >> 32)};
        for (int sgn = 0; sgn < 2; sgn++) {
            uint32_t tv = vs[sgn];
            if ((((tv + 1u) & 0xFFFFFFu) != 0x800000u) && (((tv + 1u) & 0xFFFFFFu) != 0x800001u)) prep.is_odd_flat = false;
            uint32_t q_lo = (tv - emax + prep.hc_shift_add) >> 22;
            uint32_t q_hi = (tv + emax + prep.hc_shift_add) >> 22;
            uint32_t q = q_lo;
            for (;;) { prep.hc_mask1024[q >> 5] |= (1u << (q & 31u)); if (q == q_hi) break; q = (q + 1u) & 1023u; }
            uint32_t c_lo = (tv - emax) >> 24, c_hi = (tv + emax) >> 24, c = c_lo;
            for (;;) { prep.hc_mask256[c >> 5] |= (1u << (c & 31u)); if (c == c_hi) break; c = (c + 1u) & 255u; }
        }
    }
}

/* ============================================================================
 * 6. Exact Stage-2 Gate + Section-2 + arrangements()<=mu + libsecp256k1
 * ============================================================================ */
struct GateCand { int glob_i, sign; uint64_t u[4]; };
struct WinResult {
    bool found = false;
    uint32_t seq_idx = 0, nseq_val = 0, lt = 0, wing_b = 0, dial_pb_idx = 0, orig_br_id = 0;
    int32_t ax1_off = 0, ax2_off = 0, pin_off = 0;
    int arr_val = 0;
    int entries_loc[12]{}, entries_glob[12]{}, idxs_w[12]{}, tags_glob[8]{}, signs_by_gate[12]{};
    uint8_t tags_loc[8]{};
    uint8_t T_der[12][74]{}, A_pk[12][33]{}, B_pk[12][33]{}, cosig_der[74]{};
    size_t  T_len[12]{}, cosig_len = 0;
    double  asm_ms = 0.0, verify_ms = 0.0;
};

static void find_gate_cands_global(
    const SegWitSolveHeader &hdr, const CpuPrep &prep,
    const uint64_t z_hub[4], const uint64_t z_g[4], uint32_t gate_k,
    std::vector<GateCand> &out)
{
    out.clear();
    uint64_t diff[4], diff2[4];
    submod_n(z_hub, z_g, diff);
    addmod_n(diff, diff, diff2);
    uint32_t dtop = (uint32_t)(diff2[3] >> 55);
    const uint64_t *a_l = prep.a_lim[gate_k], *L_l = prep.L_lim[gate_k];
    int rad = (int)(L_l[3] >> 55) + 2;
    auto test_scalar = [&](int gi) {
        const uint64_t *sv = hdr.scalars_le[gi];
        uint64_t t1[4], u1[4];
        addmod_n(diff2, sv, t1);
        if (cmp256(t1, SECP_NHALF) <= 0) memcpy(u1, t1, 32); else sub256(SECP_N, t1, u1);
        if (cmp256(u1, a_l) >= 0 && cmp256(u1, L_l) <= 0) { GateCand c; c.glob_i = gi; c.sign = 1; memcpy(c.u, u1, 32); out.push_back(c); }
        uint64_t t2[4], u2[4];
        submod_n(diff2, sv, t2);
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
        if (e < 0) if (!secp256k1_ec_seckey_negate(ctx, c_be)) return false;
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
        win.cosig_der[clen++] = 0x01;
        win.cosig_len = clen;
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

static bool check_candidate(
    secp256k1_context *ctx, const SegWitSolveHeader &hdr, const uint8_t *script,
    const CpuPrep &prep, const Prog &prog, const std::vector<DialOff> &all_offs,
    const int glob_to_loc[2][160], const std::vector<uint32_t> &other_gates,
    uint32_t seq_idx, uint32_t lt, WinResult &win,
    std::atomic<uint64_t> &exact_kt_hits)
{
    uint8_t pre_buf[4096], dig_be[32];
    const uint8_t *hseq = prep.hash_seqs[seq_idx];
    uint32_t pseq = prep.pre_seqs[seq_idx];
    uint32_t h = hdr.h, kt = hdr.k_tight;
    std::vector<GateCand> gc[12], g_last_br[8];

    uint64_t z_hub[4], z_g[12][4];
    sha256d_from_mid_tail_hw(prep.mid_b[seq_idx], prep.tail_b_tmpl, lt, dig_be);
    bytes32_be_to_u256_mod_n(dig_be, z_hub);

    sha256d_from_mid_tail_hw(prep.mid_a[seq_idx], prep.tail_a_tmpl, lt, dig_be);
    bytes32_be_to_u256_mod_n(dig_be, z_g[kt]);
    find_gate_cands_global(hdr, prep, z_hub, z_g[kt], kt, gc[kt]);
    if (gc[kt].empty()) return false;
    exact_kt_hits.fetch_add(1, std::memory_order_relaxed);

    /* Fast-reject Gate h-1 FIRST if Ds[h-1] < 59 (e.g. Flat112-PT2 D_7=58)! */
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
    bool checked_last = false;
    if (hdr.Ds[h - 1] < 59) {
        if (!check_last_gate()) return false;
        checked_last = true;
    }

    for (uint32_t k : other_gates) {
        size_t lk = build_bip143_preimage(hdr, script, hdr.cs_gates[k + 1], hseq, pseq, lt, pre_buf);
        sha256d_hw(pre_buf, lk, dig_be); bytes32_be_to_u256_mod_n(dig_be, z_g[k]);
        find_gate_cands_global(hdr, prep, z_hub, z_g[k], k, gc[k]);
        if (gc[k].empty()) return false;
    }
    if (!checked_last && !check_last_gate()) return false;

    for (uint32_t wb = 0; wb < hdr.n_banks; wb++) {
        for (uint32_t br = 0; br < hdr.n_dial_pbs; br++) {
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

            int pos_order[12]; for (uint32_t p = 0; p < h; p++) pos_order[p] = (int)p;
            std::sort(pos_order, pos_order + h, [&](int a, int b) {
                return loc_cands[hdr.g_seq[a]].size() < loc_cands[hdr.g_seq[b]].size();
            });
            int chosen_loc[12]; GateCand chosen_gc[12]; uint8_t used_loc[128] = {0}; int bt_steps = 0;
            bool solved = false;
            auto bt = [&](auto &&self, uint32_t idx_o) -> void {
                if (solved || bt_steps > 2000) return;
                if (idx_o == h) {
                    bt_steps++;
                    for (uint32_t fi = 0; fi < hdr.fb_len[br] && !solved; fi++) {
                        DialOff dof{hdr.fb_ax1[br][fi], hdr.fb_ax2[br][fi], hdr.fb_pin[br][fi]};
                        Mask128 tm; int idxs_w[12]; uint8_t tags_w[8]; int nt = 0;
                        if (!eval_hon_full(prog, (int)hdr.P, chosen_loc, dof, tm, idxs_w, tags_w, &nt)) continue;
                        int carr = cnt_arr_cross(prog, (int)hdr.P, chosen_loc, all_offs, tm, (int)hdr.mu + 1);
                        if (carr > (int)hdr.mu) continue;

                        int cg[12], cs[12]; uint64_t cu[12][4];
                        for (uint32_t p = 0; p < h; p++) {
                            uint32_t gk = hdr.g_seq[p];
                            cg[gk] = chosen_gc[p].glob_i; cs[gk] = chosen_gc[p].sign; memcpy(cu[gk], chosen_gc[p].u, 32);
                        }
                        if (assemble_and_self_verify(ctx, hdr, script, hseq, pseq, lt, z_hub, z_g, cg, cs, cu, win)) {
                            solved = true; win.found = true;
                            win.seq_idx = seq_idx; win.nseq_val = hdr.seq_base + seq_idx;
                            win.lt = lt; win.wing_b = wb; win.dial_pb_idx = br;
                            win.orig_br_id = hdr.fb_br_id[br][fi];
                            win.ax1_off = dof.ax1_off; win.ax2_off = dof.ax2_off; win.pin_off = dof.pin_off;
                            win.arr_val = carr;
                            for (uint32_t p = 0; p < h; p++) {
                                win.entries_loc[p] = chosen_loc[p]; win.entries_glob[p] = chosen_gc[p].glob_i; win.idxs_w[p] = idxs_w[p];
                            }
                            for (int t = 0; t < nt; t++) {
                                win.tags_loc[t] = tags_w[t]; win.tags_glob[t] = hdr.active_map[wb][tags_w[t]];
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
                        if (solved || bt_steps > 2000) return;
                    }
                }
            };
            bt(bt, 0);
            if (solved) return true;
        }
    }
    return false;
}

/* ============================================================================
 * 7. Multi-Threaded Plain-CPU Real End-to-End Solver (ZERO GPU!)
 * ============================================================================ */
struct CpuTelemetry {
    uint64_t trials = 0, s1_hits = 0, exact_kt = 0;
    double   prep_ms = 0.0, wall_s = 0.0, eff_mh_s = 0.0;
};

static bool solve_cpu_once(
    secp256k1_context *sctx, const SegWitSolveHeader &hdr, const std::vector<uint8_t> &script,
    const Prog &prog, const std::vector<DialOff> &all_offs, uint32_t start_b0, int n_threads,
    CpuTelemetry &tel, WinResult &win)
{
    double t0 = now_sec();
    CpuPrep prep;
    init_cpu_prep(hdr, script.data(), n_threads, prep);
    double prep_ms = (now_sec() - t0) * 1e3;

    int glob_to_loc[2][160];
    for (uint32_t wb = 0; wb < 2; wb++) {
        for (int gi = 0; gi < 160; gi++) glob_to_loc[wb][gi] = -1;
        if (wb < hdr.n_banks) for (uint32_t loc = 0; loc < hdr.P; loc++) glob_to_loc[wb][hdr.active_map[wb][loc]] = (int)loc;
    }
    std::vector<uint32_t> other_gates;
    for (uint32_t k = 0; k < hdr.h - 1; k++) if (k != hdr.k_tight) other_gates.push_back(k);
    std::sort(other_gates.begin(), other_gates.end(), [&](uint32_t a, uint32_t b) { return hdr.Ds[a] < hdr.Ds[b]; });

    std::atomic<bool> found{false};
    std::atomic<uint64_t> next_lt_blk{0};
    std::atomic<uint64_t> tot_trials{0}, tot_s1{0}, tot_ekt{0};
    std::mutex win_mtx;
    win = WinResult{};

    const uint32x4_t m0 = vld1q_u32(prep.wA_base + 0);
    const uint32x4_t m1 = vld1q_u32(prep.wA_base + 4);
    const uint32x4_t m3A = vld1q_u32(prep.wA_base + 12);
    const uint32x4_t m3B = vld1q_u32(prep.wB_base + 12);
    const uint32_t w8_hi24 = prep.wA_base[8] & 0xFFFFFF00u;
    const uint32_t w9_lo8  = prep.wA_base[9] & 0x000000FFu;
    const uint32_t m10 = prep.wA_base[10], m11 = prep.wA_base[11];
    const uint32_t mh = prep.hc_mh, wh = prep.hc_wh, sh_add = prep.hc_shift_add;
    const bool use_odd = prep.is_odd_flat;
    const uint32_t odd_add = 0x00400000u + mh;
    const uint32_t start_off = ((start_b0 & 0xFFu) * 0x00400000u) & 0x3FFFFFFFu; /* 1.07B-pair stride per start_b0, strictly in [0x20000000, 0x5FFFFFFF] (final UNIX timestamp!) */
    const uint64_t LT_BATCH = 64ULL; /* 64 nLockTimes * 256 nSeq = 16,384 pairs (~0.16 ms/batch -> ultra-low overshoot!) */

    std::vector<std::thread> ths;
    for (int tid = 0; tid < n_threads; ++tid) {
        ths.emplace_back([&, tid]() {
            (void)tid;
            uint64_t local_tr = 0, local_s1 = 0;
            uint32x4_t wka[16], wkb[16];
            while (!found.load(std::memory_order_relaxed)) {
                if ((now_sec() - t0) >= (double)hdr.max_seconds) break;
                uint64_t b_start = next_lt_blk.fetch_add(LT_BATCH, std::memory_order_relaxed);
                for (uint64_t li = 0; li < LT_BATCH && !found.load(std::memory_order_relaxed); ++li) {
                    uint32_t ltv = 0x20000000u | ((start_off + (uint32_t)(b_start + li)) & 0x3FFFFFFFu);
                    uint32_t b0 = ltv & 0xFFu, b1 = (ltv >> 8) & 0xFFu, b2 = (ltv >> 16) & 0xFFu, b3 = (ltv >> 24) & 0xFFu;
                    uint32_t w8 = w8_hi24 | b0;
                    uint32_t w9 = (b1 << 24) | (b2 << 16) | (b3 << 8) | w9_lo8;
                    uint32x4_t m2 = {w8, w9, m10, m11};
                    expand_schedule_r8_hw(m0, m1, m2, m3A, wka);
                    expand_schedule_r8_hw(m0, m1, m2, m3B, wkb);

                    for (uint32_t k = 0; k < 256u; k += 2u) {
                        uint32x4_t oa0, ob0, oa1, ob1;
                        dsha_2pairs_4way_r8_hw(
                            prep.r8A0[k],     prep.r8A1[k],     prep.r8B0[k],     prep.r8B1[k],
                            prep.r8A0[k + 1], prep.r8A1[k + 1], prep.r8B0[k + 1], prep.r8B1[k + 1],
                            prep.midA0[k],    prep.midA1[k],    prep.midB0[k],    prep.midB1[k],
                            prep.midA0[k + 1],prep.midA1[k + 1],prep.midB0[k + 1],prep.midB1[k + 1],
                            wka, wkb, oa0, ob0, oa1, ob1);
                        uint32_t d0 = ob0[0] - oa0[0];
                        uint32_t d1 = ob1[0] - oa1[0];
                        local_tr += 2;

                        auto maybe_hit = [&](uint32_t diff, uint32_t seq_i) {
                            bool pass = use_odd ? (((diff + odd_add) & 0x007FFFFFu) < wh)
                                                : (((diff + mh)      & 0x003FFFFFu) < wh);
                            if (__builtin_expect(!pass, 1)) return;
                            if (use_odd) {
                                uint32_t c = (diff << 1) >> 24;
                                if (!((prep.hc_mask256[c >> 5] >> (c & 31u)) & 1u)) return;
                            } else {
                                uint32_t qc = ((diff << 1) + sh_add) >> 22;
                                if (!((prep.hc_mask1024[qc >> 5] >> (qc & 31u)) & 1u)) return;
                            }
                            local_s1++;
                            WinResult cand;
                            if (check_candidate(sctx, hdr, script.data(), prep, prog, all_offs, glob_to_loc, other_gates, seq_i, ltv, cand, tot_ekt)) {
                                std::lock_guard<std::mutex> lk(win_mtx);
                                if (!found.load(std::memory_order_relaxed)) {
                                    win = cand;
                                    found.store(true, std::memory_order_release);
                                }
                            }
                        };
                        maybe_hit(d0, k);
                        maybe_hit(d1, k + 1u);
                        if (found.load(std::memory_order_relaxed)) break;
                    }
                }
            }
            tot_trials.fetch_add(local_tr, std::memory_order_relaxed);
            tot_s1.fetch_add(local_s1, std::memory_order_relaxed);
        });
    }
    for (auto &th : ths) th.join();

    double wall_s = now_sec() - t0;
    tel.prep_ms = prep_ms;
    tel.wall_s = wall_s;
    tel.trials = tot_trials.load();
    tel.s1_hits = tot_s1.load();
    tel.exact_kt = tot_ekt.load();
    tel.eff_mh_s = wall_s > 0 ? (tel.trials / 1e6) / wall_s : 0.0;
    return win.found;
}

/* ============================================================================
 * 8. Bit-Exact Self-Test vs CC_SHA256 & Spec I/O & JSON Writer
 * ============================================================================ */
static void run_self_test() {
    uint8_t msgA[256]{}, msgB[256]{};
    const size_t LEN_A = 171, LEN_B = 107;
    for (size_t i = 0; i < LEN_A; ++i) msgA[i] = (uint8_t)(i * 37 + 11);
    for (size_t i = 0; i < LEN_B; ++i) msgB[i] = (uint8_t)(i * 53 + 29);
    for (size_t i = 0; i < 43; ++i) msgB[64 + i] = msgA[128 + i];
    msgA[LEN_A - 4] = 1; msgA[LEN_A - 3] = 0; msgA[LEN_A - 2] = 0; msgA[LEN_A - 1] = 0;
    msgB[LEN_B - 4] = 1; msgB[LEN_B - 3] = 0; msgB[LEN_B - 2] = 0; msgB[LEN_B - 1] = 0;

    uint8_t blkA[64]{}, blkB[64]{};
    memcpy(blkA, msgA + 128, 43); blkA[43] = 0x80;
    memcpy(blkB, msgB +  64, 43); blkB[43] = 0x80;
    uint64_t bitA = LEN_A * 8ULL, bitB = LEN_B * 8ULL;
    for (int i = 0; i < 8; ++i) {
        blkA[56 + i] = (uint8_t)((bitA >> (56 - 8 * i)) & 0xFFu);
        blkB[56 + i] = (uint8_t)((bitB >> (56 - 8 * i)) & 0xFFu);
    }
    uint32_t wA[16], wB[16];
    for (int i = 0; i < 16; ++i) {
        wA[i] = ((uint32_t)blkA[4*i]<<24)|((uint32_t)blkA[4*i+1]<<16)|((uint32_t)blkA[4*i+2]<<8)|blkA[4*i+3];
        wB[i] = ((uint32_t)blkB[4*i]<<24)|((uint32_t)blkB[4*i+1]<<16)|((uint32_t)blkB[4*i+2]<<8)|blkB[4*i+3];
    }
    uint32x4_t wk0 = vaddq_u32(vld1q_u32(wA + 0), vld1q_u32(K256 + 0));
    uint32x4_t wk1 = vaddq_u32(vld1q_u32(wA + 4), vld1q_u32(K256 + 4));
    uint32x4_t midA0[256], midA1[256], midB0[256], midB1[256];
    uint32x4_t r8A0[256],  r8A1[256],  r8B0[256],  r8B1[256];
    for (int k = 0; k < 256; ++k) {
        msgA[10] = (uint8_t)k; msgB[10] = (uint8_t)k;
        uint32_t stA[8], stB[8];
        sha256_midstate_hw(msgA, 128, stA); sha256_midstate_hw(msgB, 64, stB);
        midA0[k] = vld1q_u32(stA); midA1[k] = vld1q_u32(stA + 4);
        midB0[k] = vld1q_u32(stB); midB1[k] = vld1q_u32(stB + 4);
        uint32x4_t a = midA0[k], e = midA1[k], t;
        t = a; a = vsha256hq_u32(a, e, wk0); e = vsha256h2q_u32(e, t, wk0);
        t = a; a = vsha256hq_u32(a, e, wk1); e = vsha256h2q_u32(e, t, wk1);
        r8A0[k] = a; r8A1[k] = e;
        a = midB0[k]; e = midB1[k];
        t = a; a = vsha256hq_u32(a, e, wk0); e = vsha256h2q_u32(e, t, wk0);
        t = a; a = vsha256hq_u32(a, e, wk1); e = vsha256h2q_u32(e, t, wk1);
        r8B0[k] = a; r8B1[k] = e;
    }

    uint32x4_t m0 = vld1q_u32(wA), m1 = vld1q_u32(wA + 4), m3A = vld1q_u32(wA + 12), m3B = vld1q_u32(wB + 12);
    for (uint32_t lt = 0; lt < 16; ++lt) {
        uint32_t ltv = lt * 2654435761u;
        uint32_t b0 = ltv & 0xFFu, b1 = (ltv >> 8) & 0xFFu, b2 = (ltv >> 16) & 0xFFu, b3 = (ltv >> 24) & 0xFFu;
        uint32_t w8 = (wA[8] & 0xFFFFFF00u) | b0, w9 = (b1 << 24) | (b2 << 16) | (b3 << 8) | (wA[9] & 0xFFu);
        uint32x4_t m2 = {w8, w9, wA[10], wA[11]}, wka[16], wkb[16];
        expand_schedule_r8_hw(m0, m1, m2, m3A, wka);
        expand_schedule_r8_hw(m0, m1, m2, m3B, wkb);
        msgA[LEN_A - 8] = b0; msgA[LEN_A - 7] = b1; msgA[LEN_A - 6] = b2; msgA[LEN_A - 5] = b3;
        msgB[LEN_B - 8] = b0; msgB[LEN_B - 7] = b1; msgB[LEN_B - 6] = b2; msgB[LEN_B - 5] = b3;
        for (int k = 0; k < 256; k += 2) {
            uint32x4_t oa0, ob0, oa1, ob1;
            dsha_2pairs_4way_r8_hw(r8A0[k], r8A1[k], r8B0[k], r8B1[k], r8A0[k+1], r8A1[k+1], r8B0[k+1], r8B1[k+1],
                                   midA0[k], midA1[k], midB0[k], midB1[k], midA0[k+1], midA1[k+1], midB0[k+1], midB1[k+1],
                                   wka, wkb, oa0, ob0, oa1, ob1);
            uint32_t hwa[2][4], hwb[2][4];
            vst1q_u32(hwa[0], oa0); vst1q_u32(hwb[0], ob0); vst1q_u32(hwa[1], oa1); vst1q_u32(hwb[1], ob1);
            for (int p = 0; p < 2; ++p) {
                msgA[10] = (uint8_t)(k + p); msgB[10] = (uint8_t)(k + p);
                uint8_t r1[32], rA[32], rB[32];
                CC_SHA256(msgA, LEN_A, r1); CC_SHA256(r1, 32, rA);
                CC_SHA256(msgB, LEN_B, r1); CC_SHA256(r1, 32, rB);
                for (int w = 0; w < 4; ++w) {
                    uint32_t eA = ((uint32_t)rA[4*w]<<24)|((uint32_t)rA[4*w+1]<<16)|((uint32_t)rA[4*w+2]<<8)|rA[4*w+3];
                    uint32_t eB = ((uint32_t)rB[4*w]<<24)|((uint32_t)rB[4*w+1]<<16)|((uint32_t)rB[4*w+2]<<8)|rB[4*w+3];
                    if (hwa[p][w] != eA || hwb[p][w] != eB) { fprintf(stderr, "CPU R8 SELF-TEST MISMATCH!\n"); exit(1); }
                }
            }
        }
    }
    printf("[CPU SELF-TEST PASS] 4,096 Twin-4 pairs (8,192 digests, r8-skip 4-way ARMv8 HW-SHA2) == CC_SHA256 (0 mismatches)!\n");
}

static bool load_spec_file(const char *path, SegWitSolveHeader &hdr, std::vector<uint8_t> &script, Prog &prog, std::vector<DialOff> &all_offs) {
    FILE *f = fopen(path, "rb"); if (!f) return false;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz < (long)sizeof(SegWitSolveHeader)) { fclose(f); return false; }
    std::vector<uint8_t> buf((size_t)sz);
    bool ok = (fread(buf.data(), 1, (size_t)sz, f) == (size_t)sz); fclose(f);
    if (!ok) return false;
    memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != 0x50515357u || buf.size() < sizeof(hdr) + hdr.script_len) return false;
    script.assign(buf.data() + sizeof(hdr), buf.data() + sizeof(hdr) + hdr.script_len);
    prog = Prog{}; prog.name = "segwit_cpu_prog";
    for (uint32_t i = 0; i < hdr.n_steps; i++) prog.steps.push_back(hdr.steps[i]);
    prog.fin();
    all_offs.clear();
    for (uint32_t i = 0; i < hdr.n_all_offs; i++) all_offs.push_back({hdr.all_ax1[i], hdr.all_ax2[i], hdr.all_pin[i]});
    return prog.h == (int)hdr.h && prog.t == (int)hdr.t_cnt;
}

static void print_hex(FILE *f, const uint8_t *b, size_t n) {
    for (size_t i = 0; i < n; i++) fprintf(f, "%02x", b[i]);
}

static void write_win_fields(FILE *jf, const SegWitSolveHeader &hdr, const WinResult &win) {
    fprintf(jf, ",\n  \"seq_idx\": %u,\n  \"nseq_val\": %u,\n  \"lt\": %u,\n  \"wing_b\": %u,\n  \"dial_pb_idx\": %u,\n  \"orig_br_id\": %u",
            win.seq_idx, win.nseq_val, win.lt, win.wing_b, win.dial_pb_idx, win.orig_br_id);
    fprintf(jf, ",\n  \"ax1_off\": %d,\n  \"ax2_off\": %d,\n  \"pin_off\": %d,\n  \"arr_val\": %d,\n  \"asm_ms\": %.4f,\n  \"verify_ms\": %.4f",
            win.ax1_off, win.ax2_off, win.pin_off, win.arr_val, win.asm_ms, win.verify_ms);
    fprintf(jf, ",\n  \"entries_loc\": [");
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.entries_loc[i]);
    fprintf(jf, "],\n  \"entries_glob\": [");
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.entries_glob[i]);
    fprintf(jf, "],\n  \"idxs_w\": [");
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.idxs_w[i]);
    fprintf(jf, "],\n  \"tags_loc\": [");
    for (uint32_t i = 0; i < hdr.t_cnt; i++) fprintf(jf, "%s%u", i ? "," : "", win.tags_loc[i]);
    fprintf(jf, "],\n  \"tags_glob\": [");
    for (uint32_t i = 0; i < hdr.t_cnt; i++) fprintf(jf, "%s%d", i ? "," : "", win.tags_glob[i]);
    fprintf(jf, "],\n  \"signs_by_gate\": [");
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%d", i ? "," : "", win.signs_by_gate[i]);
    fprintf(jf, "],\n  \"T_lens\": [");
    for (uint32_t i = 0; i < hdr.h; i++) fprintf(jf, "%s%zu", i ? "," : "", win.T_len[i]);
    fprintf(jf, "],\n  \"T_hex\": [");
    for (uint32_t i = 0; i < hdr.h; i++) { fprintf(jf, "%s\"", i ? "," : ""); print_hex(jf, win.T_der[i], win.T_len[i]); fprintf(jf, "\""); }
    fprintf(jf, "],\n  \"A_hex\": [");
    for (uint32_t i = 0; i < hdr.h; i++) { fprintf(jf, "%s\"", i ? "," : ""); print_hex(jf, win.A_pk[i], 33); fprintf(jf, "\""); }
    fprintf(jf, "],\n  \"B_hex\": [");
    for (uint32_t i = 0; i < hdr.h; i++) { fprintf(jf, "%s\"", i ? "," : ""); print_hex(jf, win.B_pk[i], 33); fprintf(jf, "\""); }
    fprintf(jf, "]");
    if (hdr.has_cosig) {
        fprintf(jf, ",\n  \"cosig_hex\": \""); print_hex(jf, win.cosig_der, win.cosig_len); fprintf(jf, "\"");
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Usage: %s <self_test|solve|solve_multi> ...\n", argv[0]); return 1; }
    std::string mode = argv[1];
    if (mode == "self_test") { run_self_test(); return 0; }

    secp256k1_context *sctx = secp256k1_context_create(SECP256K1_CONTEXT_SIGN | SECP256K1_CONTEXT_VERIFY);
    compute_rinv_be(sctx);
    int n_hw = (int)std::thread::hardware_concurrency();

    if (mode == "solve" && argc >= 4) {
        SegWitSolveHeader hdr; std::vector<uint8_t> script; Prog prog; std::vector<DialOff> all_offs;
        if (!load_spec_file(argv[2], hdr, script, prog, all_offs)) { fprintf(stderr, "bad spec\n"); return 2; }
        int nt = (argc >= 5) ? atoi(argv[4]) : n_hw;
        CpuTelemetry tel; WinResult win;
        solve_cpu_once(sctx, hdr, script, prog, all_offs, hdr.start_b0, nt, tel, win);
        FILE *jf = fopen(argv[3], "w");
        fprintf(jf, "{\n  \"device\": \"ARMv8-Crypto Plain CPU (%d threads, 0 GPU)\",\n  \"found\": %s,\n  \"wall_s\": %.6f,\n  \"prep_ms\": %.4f,\n  \"trials\": %llu,\n  \"eff_mh_s\": %.3f,\n  \"s1_hits\": %llu,\n  \"exact_kt_hits\": %llu",
                nt, win.found ? "true" : "false", tel.wall_s, tel.prep_ms, (unsigned long long)tel.trials, tel.eff_mh_s,
                (unsigned long long)tel.s1_hits, (unsigned long long)tel.exact_kt);
        if (win.found) write_win_fields(jf, hdr, win);
        fprintf(jf, "\n}\n"); fclose(jf);
        secp256k1_context_destroy(sctx);
        return win.found ? 0 : 4;
    }

    if (mode == "solve_multi" && argc >= 5) {
        SegWitSolveHeader hdr; std::vector<uint8_t> script; Prog prog; std::vector<DialOff> all_offs;
        if (!load_spec_file(argv[2], hdr, script, prog, all_offs)) { fprintf(stderr, "bad spec\n"); return 2; }
        int n_trials = std::max(1, atoi(argv[4]));
        int nt = (argc >= 6) ? atoi(argv[5]) : n_hw;
        std::vector<double> ws, preps, asms, vers;
        std::vector<uint64_t> trs;
        WinResult first_win; CpuTelemetry first_tel; int n_ok = 0;
        for (int t = 0; t < n_trials; ++t) {
            uint32_t sb0 = (hdr.start_b0 + (uint32_t)(t * 17)) & 0xFFu;
            CpuTelemetry tel; WinResult win;
            solve_cpu_once(sctx, hdr, script, prog, all_offs, sb0, nt, tel, win);
            if (win.found) { n_ok++; if (!first_win.found) { first_win = win; first_tel = tel; } }
            ws.push_back(tel.wall_s); preps.push_back(tel.prep_ms);
            asms.push_back(win.asm_ms); vers.push_back(win.verify_ms); trs.push_back(tel.trials);
        }
        std::vector<double> ws_s = ws; std::sort(ws_s.begin(), ws_s.end());
        double mean_w = std::accumulate(ws.begin(), ws.end(), 0.0) / ws.size();
        double med_w = (ws_s.size() & 1) ? ws_s[ws_s.size() / 2] : 0.5 * (ws_s[ws_s.size() / 2 - 1] + ws_s[ws_s.size() / 2]);
        double p95_w = ws_s[std::min((int)ws_s.size() - 1, (int)floor(0.95 * (ws_s.size() - 1) + 0.5))];
        double mean_prep = std::accumulate(preps.begin(), preps.end(), 0.0) / preps.size();
        double mean_asm = std::accumulate(asms.begin(), asms.end(), 0.0) / asms.size();
        double mean_ver = std::accumulate(vers.begin(), vers.end(), 0.0) / vers.size();
        double tot_tr = 0.0, tot_w = 0.0;
        for (size_t i = 0; i < trs.size(); i++) { tot_tr += (double)trs[i]; tot_w += ws[i]; }
        double agg_mh = tot_w > 0 ? (tot_tr / 1e6) / tot_w : 0.0;

        FILE *jf = fopen(argv[3], "w");
        fprintf(jf, "{\n  \"device\": \"ARMv8-Crypto Plain CPU (%d threads, 0 GPU)\",\n  \"found\": %s,\n  \"n_trials\": %d,\n  \"n_ok\": %d,\n",
                nt, (n_ok == n_trials) ? "true" : "false", n_trials, n_ok);
        fprintf(jf, "  \"mean_wall_s\": %.6f,\n  \"p50_wall_s\": %.6f,\n  \"p95_wall_s\": %.6f,\n  \"min_wall_s\": %.6f,\n  \"max_wall_s\": %.6f,\n",
                mean_w, med_w, p95_w, ws_s.front(), ws_s.back());
        fprintf(jf, "  \"mean_prep_ms\": %.4f,\n  \"mean_asm_ms\": %.4f,\n  \"mean_verify_ms\": %.4f,\n", mean_prep, mean_asm, mean_ver);
        fprintf(jf, "  \"mean_trials_M\": %.3f,\n  \"agg_eff_mh_s\": %.3f,\n  \"trial_wall_s\": [",
                (tot_tr / n_trials) / 1e6, agg_mh);
        for (size_t i = 0; i < ws.size(); i++) fprintf(jf, "%s%.5f", i ? "," : "", ws[i]);
        fprintf(jf, "],\n  \"trial_trials_M\": [");
        for (size_t i = 0; i < trs.size(); i++) fprintf(jf, "%s%.3f", i ? "," : "", trs[i] / 1e6);
        fprintf(jf, "],\n  \"wall_s\": %.6f,\n  \"trials\": %llu,\n  \"eff_mh_s\": %.3f",
                first_tel.wall_s, (unsigned long long)first_tel.trials, first_tel.eff_mh_s);
        if (first_win.found) write_win_fields(jf, hdr, first_win);
        fprintf(jf, "\n}\n"); fclose(jf);
        secp256k1_context_destroy(sctx);
        return (n_ok == n_trials) ? 0 : 4;
    }

    secp256k1_context_destroy(sctx);
    return 1;
}
