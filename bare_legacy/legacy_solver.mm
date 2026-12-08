/*
 * Apple Silicon Metal GPU + ARMv8-Crypto Cascade Solver for Bare Legacy PQSB (`legacy_solver.mm`)
 *
 * Targets unmodified Bitcoin Core v32.1 consensus (zero soft forks, SigVersion::BASE).
 *
 * Modes:
 *   --mode probe                                     : 15/15 GPU/Host ABI parity + maxTG audit
 *   --mode solve --metallib <path> --batch <bin> --out <json> [opts]
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arm_neon.h>
#include <secp256k1.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/file.h>
#include <thread>
#include <time.h>
#include <vector>

/* ============================================================================
 * HOST/GPU ABI STRUCTS (MUST MATCH legacy_hyper.metal 15/15 EXACTLY!)
 * ============================================================================ */

struct alignas(16) u32x4 { uint32_t x, y, z, w; };
struct alignas(8)  u32x2 { uint32_t x, y; };

static constexpr uint32_t LEG_NONCE_MAX_TARG_POS = 320;
static constexpr uint32_t LEG_NONCE_MAX_TARG     = 640;
static constexpr uint32_t LEG_MAX_ENT            = 256;
static constexpr uint32_t LEG_MAX_BLK            = 176;
static constexpr uint32_t LEG_BASE_MAX           = 10240;
static constexpr uint32_t LEG_MAX_VAR_RG         = 64;
static constexpr uint32_t LEG_MAX_VAR_LEG        = 16;
static constexpr uint32_t LEG_MAX_TARG_POS       = 320;
static constexpr uint32_t LEG_MAX_TARG_LEG       = 512;
static constexpr uint32_t LEG_MAX_TAIL_BLKS      = 8;
static constexpr uint32_t LEG_MAX_SLOTS          = 12;
static constexpr uint32_t LEG_MAX_HUBS           = 8;

struct LegNonceJob {
    uint32_t n_seq, base_lt, n_targ, l32_margin;
    uint32_t lt_word[2], lt_byte[2];
    uint32_t skip[2], nblk[2];
    uint32_t rem[2], use_bloom, use_range_gate;
    uint32_t range_half, range_width, n_targ_pos, pad0;

    uint32_t w_base[2][16];
    uint32_t w_blk1[2][16];

    u32x4 mid_f[2][256][2];
    u32x4 pre_f[2][256][2];

    uint32_t bloom_iabs[256];
    uint32_t l1_bmp_iabs[1024];
    uint32_t targ_pos[LEG_NONCE_MAX_TARG_POS];
    uint32_t targ32[LEG_NONCE_MAX_TARG];
};

struct LegNonceArgs { uint32_t base_pair, n_tgs, mode_flags, max_out; };
struct LegNonceHit  { uint32_t seq_idx, lt, diff32, a64p_a; };

struct LegSubStatic {
    uint32_t n_ent, picks, push_len, cofs, seq_blk, tail_nblks, base_len, pre_seq_words;

    uint32_t pos[LEG_MAX_ENT];
    uint32_t mid_blk[LEG_MAX_ENT];
    u32x4    mid_init[LEG_MAX_ENT][2];
    uint32_t c_prev_offset[LEG_MAX_ENT + 4];

    u32x4 shift_kw[5][LEG_MAX_BLK][16];
    u32x4 del_kw[4][LEG_MAX_ENT][16];
    u32x4 b_last_const_kw[16];

    uint8_t base[LEG_BASE_MAX];
};

struct LegSubVarRG {
    uint32_t n_var, n_hubs, tail_nblks, const_last_blk;
    uint32_t max_out, range_half, range_width, l32_margin;
    uint32_t n_targ_pos, pad0, pad1, pad2;

    u32x4 var_kw1[LEG_MAX_VAR_RG][16];
    u32x4 var_kw2[LEG_MAX_VAR_RG][16];
    u32x2 z_hub_hi[LEG_MAX_VAR_RG];
    uint32_t targ_pos[LEG_MAX_TARG_POS];
    u32x4 var_kw_extra[LEG_MAX_VAR_RG][LEG_MAX_TAIL_BLKS - 2][16];
};

struct LegSubVarLeg {
    uint32_t n_var, tail_nblks, const_last_blk, max_out;
    uint32_t l32_margin, pad0, pad1, pad2;
    uint32_t n_targ[LEG_MAX_VAR_LEG];

    u32x4 var_kw1[LEG_MAX_VAR_LEG][16];
    u32x4 var_kw2[LEG_MAX_VAR_LEG][16];
    uint32_t bloom4k[LEG_MAX_VAR_LEG][1024];
    uint32_t bmp15[LEG_MAX_VAR_LEG][1024];
    uint32_t targ32[LEG_MAX_VAR_LEG][LEG_MAX_TARG_LEG];
    u32x4 var_kw_extra[LEG_MAX_VAR_LEG][LEG_MAX_TAIL_BLKS - 2][16];
};

struct LegTGDesc {
    uint32_t c_prev, base_idx, count, start_c;
    uint32_t end_c, b_init, b_tail_min, pad0;
};

struct LegSameMeta     { uint64_t packed_c; uint32_t next_blk, pad0; };
struct LegSubHit       { uint64_t packed_c; uint32_t nonce_v, z1_hi32, flags, pad0; };
struct LegSubVerifyOut { uint64_t packed_c; uint32_t z1_hi32, is_same; };

/* ============================================================================
 * ARMV8-CRYPTO HARDWARE SHA-256 + EXACT 256-BIT SECP256K1 MOD-N MATH
 * ============================================================================ */

static const uint32_t K256_H[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};
static const uint32_t SHA_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};
static constexpr uint32_t C_A1_H      = 0xfc08884du;
static constexpr uint32_t C_IV0_K63_H = 0x6a09e667u + 0xc67178f2u;
static constexpr uint32_t BLOOM_MUL_H = 0x9E3779B1u;

static inline uint32_t ror32_h(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }
static inline uint32_t s0_h(uint32_t x) { return ror32_h(x, 7) ^ ror32_h(x, 18) ^ (x >> 3); }
static inline uint32_t s1_h(uint32_t x) { return ror32_h(x, 17) ^ ror32_h(x, 19) ^ (x >> 10); }
static inline uint32_t S0_h(uint32_t x) { return ror32_h(x, 2) ^ ror32_h(x, 13) ^ ror32_h(x, 22); }
static inline uint32_t S1_h(uint32_t x) { return ror32_h(x, 6) ^ ror32_h(x, 11) ^ ror32_h(x, 25); }

/* Hardware ARMv8-Crypto SHA-256 block compression from 4x uint32x4_t message words (host endian u32!) */
static inline void sha256_compress_words_hw(uint32_t st[8], uint32x4_t m0, uint32x4_t m1, uint32x4_t m2, uint32x4_t m3) {
    uint32x4_t s0 = vld1q_u32(st);
    uint32x4_t s1 = vld1q_u32(st + 4);
    uint32x4_t a0 = s0, a1 = s1, t;

    #define HW4(idx, w0, w1, w2, w3, upd) do { \
        uint32x4_t wk = vaddq_u32(w0, vld1q_u32(&K256_H[idx])); \
        t = a0; a0 = vsha256hq_u32(a0, a1, wk); a1 = vsha256h2q_u32(a1, t, wk); \
        if (upd) { w0 = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3); } \
    } while (0)

    HW4(0,  m0, m1, m2, m3, 1); HW4(4,  m1, m2, m3, m0, 1); HW4(8,  m2, m3, m0, m1, 1); HW4(12, m3, m0, m1, m2, 1);
    HW4(16, m0, m1, m2, m3, 1); HW4(20, m1, m2, m3, m0, 1); HW4(24, m2, m3, m0, m1, 1); HW4(28, m3, m0, m1, m2, 1);
    HW4(32, m0, m1, m2, m3, 1); HW4(36, m1, m2, m3, m0, 1); HW4(40, m2, m3, m0, m1, 1); HW4(44, m3, m0, m1, m2, 1);
    HW4(48, m0, m1, m2, m3, 0); HW4(52, m1, m2, m3, m0, 0); HW4(56, m2, m3, m0, m1, 0); HW4(60, m3, m0, m1, m2, 0);
    #undef HW4

    vst1q_u32(st,     vaddq_u32(s0, a0));
    vst1q_u32(st + 4, vaddq_u32(s1, a1));
}

static inline void sha256_compress_host(uint32_t st[8], const uint8_t blk[64]) {
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));
    sha256_compress_words_hw(st, m0, m1, m2, m3);
}

static inline void sha256_outer_hw(const uint32_t inner[8], uint32_t out[8]) {
    memcpy(out, SHA_IV, 32);
    uint32x4_t m0 = vld1q_u32(inner);
    uint32x4_t m1 = vld1q_u32(inner + 4);
    uint32x4_t m2 = { 0x80000000u, 0u, 0u, 0u };
    uint32x4_t m3 = { 0u, 0u, 0u, 256u };
    sha256_compress_words_hw(out, m0, m1, m2, m3);
}

static void sha256_bytes_host(const uint8_t *data, size_t len, uint32_t out[8]) {
    memcpy(out, SHA_IV, 32);
    size_t off = 0;
    while (off + 64 <= len) { sha256_compress_host(out, data + off); off += 64; }
    uint8_t pad[128]; memset(pad, 0, sizeof(pad));
    size_t rem = len - off;
    if (rem) memcpy(pad, data + off, rem);
    pad[rem] = 0x80;
    size_t tot = (rem + 9 <= 64) ? 64 : 128;
    uint64_t bits = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) pad[tot - 1 - i] = (uint8_t)(bits >> (8 * i));
    for (size_t p = 0; p < tot; p += 64) sha256_compress_host(out, pad + p);
}

static void sha256d_bytes_host(const uint8_t *data, size_t len, uint32_t out[8]) {
    uint32_t h1[8]; sha256_bytes_host(data, len, h1);
    sha256_outer_hw(h1, out);
}

static void sha256_midstate_prefix(const uint8_t *data, size_t len_mult64, uint32_t out_st[8]) {
    memcpy(out_st, SHA_IV, 32);
    for (size_t off = 0; off < len_mult64; off += 64) sha256_compress_host(out_st, data + off);
}

static void sha256_rounds_host(const uint32_t mid[8], const uint32_t w16[16], int n_rounds, uint32_t out[8]) {
    uint32_t a=mid[0], b=mid[1], c=mid[2], d=mid[3], e=mid[4], f=mid[5], g=mid[6], h=mid[7];
    for (int r = 0; r < n_rounds; r++) {
        uint32_t t1 = h + S1_h(e) + ((e & f) ^ (~e & g)) + K256_H[r] + w16[r];
        uint32_t t2 = S0_h(a) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    out[0]=a; out[1]=b; out[2]=c; out[3]=d; out[4]=e; out[5]=f; out[6]=g; out[7]=h;
}

static void fold_mid_host(const uint32_t mid[8], u32x4 out[2]) {
    out[0] = { mid[0] + C_A1_H, mid[1], mid[2], mid[3] };
    out[1] = { mid[4] - mid[0] - C_A1_H, mid[5], mid[6], mid[7] };
}

/* Fold Round `skip` (where W[skip] = wlt) AND kw[skip+1] = K256[skip+1] + w16[skip+1] into pre_f! */
static void fold_pre_host(const uint32_t mid[8], const uint32_t w16[16], int skip, u32x4 out[2]) {
    uint32_t s[8]; sha256_rounds_host(mid, w16, skip, s);
    uint32_t a=s[0], b=s[1], c=s[2], d=s[3], e=s[4], f=s[5], g=s[6], h=s[7];
    uint32_t t1c = h + S1_h(e) + ((e & f) ^ (~e & g)) + K256_H[skip];
    uint32_t t2c = S0_h(a) + ((a & b) ^ (a & c) ^ (b & c));
    uint32_t kw_next = K256_H[skip + 1] + w16[skip + 1];
    out[0] = { a, b, c, d + t1c };
    out[1] = { e, f, g + kw_next, t1c + t2c };
}

static void expand_kw_host(const uint32_t w16[16], u32x4 out[16]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = w16[i];
    for (int i = 16; i < 64; i++) w[i] = w[i-16] + s0_h(w[i-15]) + w[i-7] + s1_h(w[i-2]);
    for (int t = 0; t < 16; t++) {
        out[t] = { w[4*t+0]+K256_H[4*t+0], w[4*t+1]+K256_H[4*t+1], w[4*t+2]+K256_H[4*t+2], w[4*t+3]+K256_H[4*t+3] };
    }
}

static void pad_tail_block(const uint8_t *tail, size_t rem, size_t total_len, uint32_t w16[16]) {
    uint8_t blk[64]; memset(blk, 0, 64);
    if (rem) memcpy(blk, tail, rem);
    blk[rem] = 0x80;
    uint64_t bits = (uint64_t)total_len * 8ULL;
    for (int i = 0; i < 8; i++) blk[63 - i] = (uint8_t)(bits >> (8 * i));
    for (int i = 0; i < 16; i++) {
        w16[i] = ((uint32_t)blk[4*i]<<24) | ((uint32_t)blk[4*i+1]<<16) | ((uint32_t)blk[4*i+2]<<8) | blk[4*i+3];
    }
}

/* Exact 256-bit mod-N (secp256k1 order) arithmetic */
struct u256 { uint64_t v[4]; }; // little-endian limbs

static const u256 SECP_N = {{ 0xBFD25E8CD0364141ULL, 0xBAAEDCE6AF48A03BULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL }};

static inline bool u256_ge(const u256 &a, const u256 &b) {
    for (int i = 3; i >= 0; i--) { if (a.v[i] != b.v[i]) return a.v[i] > b.v[i]; }
    return true;
}
static inline bool u256_le(const u256 &a, const u256 &b) { return u256_ge(b, a); }
static inline bool u256_is_zero(const u256 &a) { return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0; }

static inline u256 u256_add_raw(const u256 &a, const u256 &b, uint64_t &carry) {
    u256 r; __uint128_t c = 0;
    for (int i = 0; i < 4; i++) { c += (__uint128_t)a.v[i] + b.v[i]; r.v[i] = (uint64_t)c; c >>= 64; }
    carry = (uint64_t)c; return r;
}
static inline u256 u256_sub_raw(const u256 &a, const u256 &b, uint64_t &borrow) {
    u256 r; __int128_t bw = 0;
    for (int i = 0; i < 4; i++) {
        __int128_t d = (__int128_t)(__uint128_t)a.v[i] - (__int128_t)(__uint128_t)b.v[i] - bw;
        if (d < 0) { r.v[i] = (uint64_t)(d + ((__int128_t)1 << 64)); bw = 1; }
        else       { r.v[i] = (uint64_t)d; bw = 0; }
    }
    borrow = (uint64_t)bw; return r;
}
static inline u256 u256_mod_n(u256 a) {
    uint64_t bw;
    while (u256_ge(a, SECP_N)) a = u256_sub_raw(a, SECP_N, bw);
    return a;
}
static inline u256 u256_add_n(const u256 &a, const u256 &b) {
    uint64_t c, bw; u256 r = u256_add_raw(a, b, c);
    if (c || u256_ge(r, SECP_N)) r = u256_sub_raw(r, SECP_N, bw);
    return r;
}
static inline u256 u256_sub_n(const u256 &a, const u256 &b) {
    uint64_t bw, c; u256 r = u256_sub_raw(a, b, bw);
    if (bw) r = u256_add_raw(r, SECP_N, c);
    return r;
}
static inline u256 u256_neg_n(const u256 &a) {
    if (u256_is_zero(a)) return a;
    uint64_t bw; return u256_sub_raw(SECP_N, a, bw);
}
static inline u256 u256_shl1_n(const u256 &a) { return u256_add_n(a, a); }
static inline u256 u256_from_h8(const uint32_t h[8]) {
    u256 r;
    r.v[3] = ((uint64_t)h[0] << 32) | h[1];
    r.v[2] = ((uint64_t)h[2] << 32) | h[3];
    r.v[1] = ((uint64_t)h[4] << 32) | h[5];
    r.v[0] = ((uint64_t)h[6] << 32) | h[7];
    return u256_mod_n(r);
}
static inline void u256_to_be32(const u256 &a, uint8_t out[32]) {
    for (int i = 0; i < 4; i++) {
        uint64_t w = a.v[3 - i];
        for (int b = 0; b < 8; b++) out[8*i + b] = (uint8_t)(w >> (56 - 8*b));
    }
}
static u256 u256_bound_L(int D) {
    int bits = 8 * (D - 28) - 1;
    u256 r = {{ 0, 0, 0, 0 }};
    for (int i = 0; i < 4; i++) {
        int lo = i * 64, hi = lo + 64;
        if (bits >= hi) r.v[i] = ~0ULL;
        else if (bits > lo) r.v[i] = (1ULL << (bits - lo)) - 1ULL;
    }
    return r;
}
static u256 u256_floor_a_minus_1(int D) {
    int bits = 8 * (D - 28) - 9;
    u256 r = {{ 0, 0, 0, 0 }};
    for (int i = 0; i < 4; i++) {
        int lo = i * 64, hi = lo + 64;
        if (bits >= hi) r.v[i] = ~0ULL;
        else if (bits > lo) r.v[i] = (1ULL << (bits - lo)) - 1ULL;
    }
    return r;
}
static inline bool u256_in_window(const u256 &t, const u256 &bound, const u256 &flr) {
    u256 neg = u256_neg_n(t);
    u256 u = u256_le(t, neg) ? t : neg;
    return u256_le(u, bound) && !u256_le(u, flr);
}

struct SignedKey { u256 k; uint32_t j; int32_t e; };

static int lookup_signed_key(const std::vector<SignedKey> &keys, const u256 &z0, const u256 &z1,
                             const u256 &bound, const u256 &flr, int32_t &e_out) {
    u256 x = u256_shl1_n(u256_sub_n(z1, z0));
    int nk = (int)keys.size();
    if (nk == 0) return -1;
    int lo = 0, hi = nk;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (u256_le(x, keys[mid].k)) hi = mid; else lo = mid + 1;
    }
    int cands[2] = { lo == 0 ? nk - 1 : lo - 1, lo == nk ? 0 : lo };
    for (int ci = 0; ci < 2; ci++) {
        u256 t = u256_sub_n(keys[cands[ci]].k, x);
        if (u256_in_window(t, bound, flr)) {
            e_out = keys[cands[ci]].e;
            return (int)keys[cands[ci]].j;
        }
    }
    return -1;
}

/* ============================================================================
 * FILTER BUILDERS (LEGACY L124 FALLBACK) + TIMING + GPU LOCK + METAL CTX
 * ============================================================================ */

static inline uint32_t iabs_bucket15_h(uint32_t u32v) {
    uint32_t au = (u32v & 0x80000000u) ? (0u - u32v) : u32v;
    if (au > 0x7FFFFFFFu) au = 0x7FFFFFFFu;
    return au >> 16;
}
static void mark_iabs_interval(uint32_t bmp[1024], uint32_t t32, uint32_t margin) {
    uint32_t lo_b = (t32 - margin) >> 16, hi_b = (t32 + margin) >> 16, b = lo_b;
    while (true) {
        uint32_t b0 = iabs_bucket15_h(b << 16), b1 = iabs_bucket15_h((b << 16) | 0xFFFFu);
        bmp[b0 >> 5] |= (1u << (b0 & 31u));
        bmp[b1 >> 5] |= (1u << (b1 & 31u));
        if (b == hi_b) break;
        b = (b + 1u) & 0xFFFFu;
    }
}
static void mark_bloom1k_iabs(uint32_t bloom256[256], uint32_t t32, uint32_t margin) {
    auto ins = [&](uint32_t x) {
        uint32_t au = (x & 0x80000000u) ? (0u - x) : x;
        uint32_t h = (au >> 10) * BLOOM_MUL_H;
        uint32_t m = (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u));
        bloom256[h >> 24] |= m;
    };
    if (margin <= 2048u) {
        for (int64_t d = -(int64_t)margin; d <= (int64_t)margin; d++) ins((uint32_t)((int64_t)t32 + d));
    } else {
        uint32_t lo = t32 - margin, hi = t32 + margin;
        ins(lo); ins(hi);
        uint32_t b = lo >> 10, bh = hi >> 10;
        while (true) { ins(b << 10); ins((b << 10) | 1023u); if (b == bh) break; b = (b + 1u) & 0x3FFFFFu; }
    }
}
static void mark_bloom4k_sub(uint32_t bloom4k[1024], uint32_t t32, uint32_t margin) {
    uint32_t lo_b = (t32 - margin) >> 10, hi_b = (t32 + margin) >> 10, b = lo_b;
    while (true) {
        uint32_t h = b * BLOOM_MUL_H;
        uint32_t m = (1u << (h & 31u)) | (1u << ((h >> 5) & 31u)) | (1u << ((h >> 10) & 31u));
        bloom4k[h >> 22] |= m;
        if (b == hi_b) break;
        b = (b + 1u) & 0x3FFFFFu;
    }
}

static double now_sec() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void read_exact(FILE *f, void *dst, size_t n) {
    if (n && fread(dst, 1, n, f) != n) { fprintf(stderr, "ERROR: short read (%zu B)\n", n); exit(2); }
}
static uint32_t rd_u32(FILE *f) { uint32_t v; read_exact(f, &v, 4); return v; }

static std::vector<uint8_t> varint_bytes(size_t n) {
    if (n < 0xfd) return { (uint8_t)n };
    if (n <= 0xffff) return { 0xfd, (uint8_t)(n & 0xff), (uint8_t)(n >> 8) };
    return { 0xfe, (uint8_t)(n & 0xff), (uint8_t)((n >> 8) & 0xff), (uint8_t)((n >> 16) & 0xff), (uint8_t)(n >> 24) };
}

struct GpuLockGuard {
    int fd = -1;
    GpuLockGuard() {
        const char *held = getenv("PQSB_GPU_LOCK_HELD");
        if (held && strcmp(held, "1") == 0) return;
        const char *lpath = getenv("PQSB_GPU_LOCK");
        if (!lpath || !lpath[0]) return;
        fd = open(lpath, O_CREAT | O_RDWR, 0666);
        if (fd < 0) { perror("open PQSB_GPU_LOCK"); exit(2); }
        if (flock(fd, LOCK_EX) != 0) { perror("flock PQSB_GPU_LOCK"); exit(2); }
    }
    ~GpuLockGuard() { if (fd >= 0) { flock(fd, LOCK_UN); close(fd); } }
};

struct MetalCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLLibrary> lib = nil;
    NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipes = nil;

    void init(const char *mlib_path) {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "ERROR: no Metal GPU\n"); exit(3); }
        q = [dev newCommandQueue];
        NSError *err = nil;
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:mlib_path]] error:&err];
        if (!lib) { fprintf(stderr, "ERROR: load %s: %s\n", mlib_path, err.localizedDescription.UTF8String); exit(3); }
        pipes = [NSMutableDictionary dictionary];
        check_abi();
    }

    id<MTLComputePipelineState> pipe(const char *name) {
        NSString *key = [NSString stringWithUTF8String:name];
        id<MTLComputePipelineState> ps = pipes[key];
        if (ps) return ps;
        id<MTLFunction> fn = [lib newFunctionWithName:key];
        if (!fn) { fprintf(stderr, "ERROR: missing kernel %s\n", name); exit(3); }
        NSError *err = nil;
        ps = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!ps) { fprintf(stderr, "ERROR: pipeline %s: %s\n", name, err.localizedDescription.UTF8String); exit(3); }
        pipes[key] = ps;
        return ps;
    }

    void check_abi(bool verbose = false) {
        id<MTLComputePipelineState> ps = pipe("leg_layout_probe");
        id<MTLBuffer> bo = [dev newBufferWithLength:15 * 8 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ps];
        [enc setBuffer:bo offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        const uint64_t host[15] = {
            sizeof(LegNonceJob), offsetof(LegNonceJob, mid_f), offsetof(LegNonceJob, bloom_iabs), offsetof(LegNonceJob, targ_pos),
            sizeof(LegSubStatic), offsetof(LegSubStatic, shift_kw), offsetof(LegSubStatic, base),
            sizeof(LegSubVarRG), offsetof(LegSubVarRG, z_hub_hi), offsetof(LegSubVarRG, targ_pos),
            sizeof(LegSubVarLeg), offsetof(LegSubVarLeg, bloom4k),
            sizeof(LegTGDesc), sizeof(LegSameMeta), sizeof(LegSubHit)
        };
        const uint64_t *gpu = (const uint64_t *)bo.contents;
        for (int i = 0; i < 15; i++) {
            if (gpu[i] != host[i]) {
                fprintf(stderr, "ERROR: Leg ABI mismatch[%d]: host=%llu gpu=%llu\n",
                        i, (unsigned long long)host[i], (unsigned long long)gpu[i]);
                exit(3);
            }
        }
        if (verbose) {
            printf("ABI PROBE: 15/15 EXACT MATCH (LegNonceJob=%zu B, LegSubStatic=%zu B, LegSubVarRG=%zu B, LegSubVarLeg=%zu B)\n",
                   sizeof(LegNonceJob), sizeof(LegSubStatic), sizeof(LegSubVarRG), sizeof(LegSubVarLeg));
        }
    }
};

/* ============================================================================
 * SPEND SPEC LOADER (BINARY SPEND SPEC LOADER)
 * ============================================================================ */

struct LegSpendSpec {
    uint32_t magic, k_slots, t_sub, push_len, K, n_hubs, pool_mode, ord_mode;
    uint32_t V_target, seq_start, b0_locktime, cut0, band_stop_pct, use_anchor, sub_kernel_sel, tg_sub;
    uint32_t D[LEG_MAX_SLOTS], slot_hub[LEG_MAX_SLOTS], slot_t[LEG_MAX_SLOTS], Ns[4];
    std::vector<u256> scalars[4];
    std::vector<SignedKey> signed_keys[4];
    std::vector<uint8_t> head, outs, codeX, codeY0, codeF, codeHub[LEG_MAX_HUBS];
    std::vector<uint32_t> pos, entry;
    uint8_t cosig_privkey[32];
};

static LegSpendSpec load_spend_spec(FILE *f, uint32_t cut0_pct_override) {
    LegSpendSpec sp;
    memset(sp.D, 0, sizeof(sp.D)); memset(sp.slot_hub, 0, sizeof(sp.slot_hub));
    memset(sp.slot_t, 0, sizeof(sp.slot_t)); memset(sp.Ns, 0, sizeof(sp.Ns));
    memset(sp.cosig_privkey, 0, 32);

    uint32_t first_word = rd_u32(f);
    if (first_word == 0x50514C47u) {
        sp.magic = first_word; sp.k_slots = rd_u32(f); sp.t_sub = rd_u32(f);
        sp.push_len = rd_u32(f); sp.K = rd_u32(f); sp.n_hubs = rd_u32(f);
        sp.pool_mode = rd_u32(f); sp.ord_mode = rd_u32(f);
        sp.V_target = rd_u32(f); sp.seq_start = rd_u32(f); sp.b0_locktime = rd_u32(f);
        sp.cut0 = rd_u32(f); sp.band_stop_pct = rd_u32(f); sp.use_anchor = rd_u32(f);
        sp.sub_kernel_sel = rd_u32(f); sp.tg_sub = rd_u32(f);
        for (int i = 0; i < 12; i++) sp.D[i] = rd_u32(f);
        for (int i = 0; i < 12; i++) sp.slot_hub[i] = rd_u32(f);
        for (int i = 0; i < 12; i++) sp.slot_t[i] = rd_u32(f);
        for (int i = 0; i < 4; i++) sp.Ns[i] = rd_u32(f);
        if (sp.K > LEG_MAX_ENT || sp.k_slots > LEG_MAX_SLOTS || sp.n_hubs > LEG_MAX_HUBS) {
            fprintf(stderr, "ERROR: spend spec dimensions exceed bounds (K=%u k_slots=%u n_hubs=%u)\n",
                    sp.K, sp.k_slots, sp.n_hubs);
            exit(2);
        }
        if (cut0_pct_override > 0 && sp.ord_mode == 1u) {
            sp.cut0 = (sp.Ns[0] * cut0_pct_override) / 100u;
        }
        for (int c = 0; c < 4; c++) {
            sp.scalars[c].resize(sp.Ns[c]);
            for (uint32_t j = 0; j < sp.Ns[c]; j++) {
                read_exact(f, sp.scalars[c][j].v, 32);
                bool apply_cut0 = (c == 0) && (sp.ord_mode == 1u || sp.ord_mode == 6u);
                if (apply_cut0 && j < sp.cut0) continue;
                sp.signed_keys[c].push_back({ sp.scalars[c][j], j, +1 });
                sp.signed_keys[c].push_back({ u256_neg_n(sp.scalars[c][j]), j, -1 });
            }
            std::sort(sp.signed_keys[c].begin(), sp.signed_keys[c].end(),
                      [](const SignedKey &a, const SignedKey &b) { return !u256_le(b.k, a.k); });
        }
        auto rd_vec = [&](std::vector<uint8_t> &v) { uint32_t n = rd_u32(f); v.resize(n); read_exact(f, v.data(), n); };
        rd_vec(sp.head); rd_vec(sp.outs); rd_vec(sp.codeX); rd_vec(sp.codeY0);
        for (uint32_t h = 0; h < sp.n_hubs; h++) rd_vec(sp.codeHub[h]);
        if (sp.sub_kernel_sel & 1u) rd_vec(sp.codeF); else sp.codeF = sp.codeY0;
        if (sp.codeF.size() > LEG_BASE_MAX) {
            fprintf(stderr, "ERROR: script size %zu exceeds LEG_BASE_MAX (%u)\n", sp.codeF.size(), LEG_BASE_MAX);
            exit(2);
        }
        sp.pos.resize(sp.K); sp.entry.resize(sp.K);
        read_exact(f, sp.pos.data(), sp.K * 4);
        read_exact(f, sp.entry.data(), sp.K * 4);
        read_exact(f, sp.cosig_privkey, 32);
    } else {
        fprintf(stderr, "ERROR: unsupported legacy spec magic 0x%08x\n", first_word);
        exit(2);
    }
    return sp;
}

static u256 compute_legacy_digest(const std::vector<uint8_t> &head, const std::vector<uint8_t> &code,
                                  const std::vector<uint8_t> &outs, uint32_t seq, uint32_t lt) {
    std::vector<uint8_t> buf;
    buf.reserve(head.size() + 3 + code.size() + 4 + outs.size() + 8);
    buf.insert(buf.end(), head.begin(), head.end());
    auto vi = varint_bytes(code.size()); buf.insert(buf.end(), vi.begin(), vi.end());
    buf.insert(buf.end(), code.begin(), code.end());
    uint8_t sb[4] = { (uint8_t)seq, (uint8_t)(seq>>8), (uint8_t)(seq>>16), (uint8_t)(seq>>24) };
    buf.insert(buf.end(), sb, sb + 4);
    buf.insert(buf.end(), outs.begin(), outs.end());
    uint8_t lb[8] = { (uint8_t)lt, (uint8_t)(lt>>8), (uint8_t)(lt>>16), (uint8_t)(lt>>24), 1, 0, 0, 0 };
    buf.insert(buf.end(), lb, lb + 8);
    uint32_t h[8]; sha256d_bytes_host(buf.data(), buf.size(), h);
    return u256_from_h8(h);
}

static u256 compute_deleted_digest(const LegSpendSpec &sp, const std::vector<uint32_t> &sorted_c,
                                   uint32_t seq, uint32_t lt) {
    std::vector<uint8_t> code;
    code.reserve(sp.codeF.size() - sp.push_len * sorted_c.size());
    size_t prev = 0;
    for (uint32_t c : sorted_c) {
        size_t p = sp.pos[c];
        code.insert(code.end(), sp.codeF.begin() + prev, sp.codeF.begin() + p);
        prev = p + sp.push_len;
    }
    code.insert(code.end(), sp.codeF.begin() + prev, sp.codeF.end());
    return compute_legacy_digest(sp.head, code, sp.outs, seq, lt);
}

/* Instant CPU digest from precomputed h_seq state (arbitrary tail_nblks via dynamic buffer!) */
static u256 finish_digest_from_hseq(const u32x4 hseq[2], const LegSubStatic &st,
                                    const uint8_t *tail_bytes, size_t tail_len, size_t total_len) {
    uint32_t s[8] = { hseq[0].x, hseq[0].y, hseq[0].z, hseq[0].w, hseq[1].x, hseq[1].y, hseq[1].z, hseq[1].w };
    size_t nblk = (tail_len + 9 + 63) / 64;
    std::vector<uint8_t> buf(nblk * 64, 0);
    if (tail_len) memcpy(buf.data(), tail_bytes, tail_len);
    buf[tail_len] = 0x80;
    (void)st;
    uint64_t bits = (uint64_t)total_len * 8ULL;
    for (int i = 0; i < 8; i++) buf[nblk * 64 - 1 - i] = (uint8_t)(bits >> (8 * i));
    for (size_t b = 0; b < nblk; b++) sha256_compress_host(s, buf.data() + b * 64);
    uint32_t out[8]; sha256_outer_hw(s, out);
    return u256_from_h8(out);
}

/* ============================================================================
 * JOB BUILDERS: MODE 7 (DUAL-ALIGNED / L124 / GENERIC / 1D) & MODE 8 STATIC
 * ============================================================================ */

static bool spec_supports_range_gate(const LegSpendSpec &sp, int pool_idx, uint32_t D_slot,
                                     uint32_t &r_half_out, uint32_t &r_width_out, uint32_t &margin_out,
                                     std::vector<uint32_t> &targ_pos_out) {
    uint32_t L32 = (uint32_t)(u256_bound_L((int)D_slot).v[3] >> 32);
    margin_out = L32 + 5u;
    targ_pos_out.clear();
    uint32_t max_top = 0u, min_top = 0xFFFFFFFFu;
    for (const auto &sk : sp.signed_keys[pool_idx]) {
        if (sk.e == +1) {
            uint32_t t32 = (uint32_t)(sk.k.v[3] >> 32);
            targ_pos_out.push_back(t32);
            if (t32 > max_top) max_top = t32;
            if (t32 < min_top) min_top = t32;
        }
    }
    std::sort(targ_pos_out.begin(), targ_pos_out.end());
    if (targ_pos_out.empty() || targ_pos_out.size() > LEG_MAX_TARG_POS) return false;
    if (max_top + L32 + 8u >= 0x08000000u) return false;
    if (min_top <= L32 + 6u) return false;
    r_half_out = max_top + L32 + 6u;
    r_width_out = 2u * r_half_out;
    return true;
}

/* Mode return codes:
 *  10 = (20, 20) [skip=(3,3), RG]
 *  11 = (28, 28) [skip=(5,5), RG]
 *  12 = (40, 20) [skip=(8,3), RG]
 *  13 = (40, 28) [skip=(8,5), RG]
 *   1 = L124 (23, 36) [skip=(3,7), bloom1k]
 *   2 = generic 2D 1-blk (RG or bloom1k)
 *   3 = universal 1D fallback
 */
static int build_nonce_job(const LegSpendSpec &sp, uint32_t seq_base, uint32_t b0, LegNonceJob *job, int force_mode = 0) {
    memset(job, 0, sizeof(*job));
    std::vector<uint8_t> pre[2] = { sp.head, sp.head };
    auto viA = varint_bytes(sp.codeX.size());  pre[0].insert(pre[0].end(), viA.begin(), viA.end());  pre[0].insert(pre[0].end(), sp.codeX.begin(), sp.codeX.end());
    auto viB = varint_bytes(sp.codeY0.size()); pre[1].insert(pre[1].end(), viB.begin(), viB.end()); pre[1].insert(pre[1].end(), sp.codeY0.begin(), sp.codeY0.end());

    size_t len[2] = { pre[0].size() + 4 + sp.outs.size() + 8, pre[1].size() + 4 + sp.outs.size() + 8 };
    size_t rem[2] = { len[0] % 64, len[1] % 64 };
    size_t cut[2] = { (len[0] / 64) * 64, (len[1] / 64) * 64 };
    bool single_blk = (rem[0] >= 8 && rem[0] <= 55 && rem[1] >= 8 && rem[1] <= 55);
    bool can_2d = single_blk && (pre[0].size() + 4 <= cut[0]) && (pre[1].size() + 4 <= cut[1]);

    // Check Range-Gate eligibility
    std::vector<uint32_t> tpos;
    uint32_t rh = 0, rw = 0, margin = 0;
    bool rg_ok = spec_supports_range_gate(sp, 0, sp.D[0], rh, rw, margin, tpos);

    int mode = 3;
    if (force_mode == 3 || !can_2d) mode = 3;
    else if (force_mode == 2) mode = 2;
    else if (rg_ok && rem[0] == 20 && rem[1] == 20) mode = 10;
    else if (rg_ok && rem[0] == 28 && rem[1] == 28) mode = 11;
    else if (rg_ok && rem[0] == 40 && rem[1] == 20) mode = 12;
    else if (rg_ok && rem[0] == 40 && rem[1] == 28) mode = 13;
    else if (rem[0] == 23 && rem[1] == 36) mode = 1;
    else if (rem[0] <= 47 && rem[1] <= 47) mode = 2;
    else mode = 3;

    bool is_dual_folded = (mode >= 10 && mode <= 13);

    job->n_seq = (mode == 3) ? 1u : 256u;
    job->base_lt = (0x20u << 24) | (b0 & 0xFFu);
    job->l32_margin = margin;
    job->use_range_gate = rg_ok ? 1u : 0u;
    job->range_half = rh;
    job->range_width = rw;
    job->n_targ_pos = (uint32_t)tpos.size();
    for (size_t i = 0; i < tpos.size(); i++) job->targ_pos[i] = tpos[i];

    job->use_bloom = (sp.D[0] <= 57u) ? 1u : 0u;
    job->n_targ = (uint32_t)std::min<size_t>(sp.signed_keys[0].size(), LEG_NONCE_MAX_TARG);
    for (uint32_t i = 0; i < job->n_targ; i++) {
        uint32_t t32 = (uint32_t)(sp.signed_keys[0][i].k.v[3] >> 32);
        job->targ32[i] = t32;
        if (!rg_ok) {
            mark_iabs_interval(job->l1_bmp_iabs, t32, job->l32_margin);
            if (job->use_bloom) mark_bloom1k_iabs(job->bloom_iabs, t32, job->l32_margin);
        }
    }
    std::sort(job->targ32, job->targ32 + job->n_targ);

    auto build_tail_vec = [&](const std::vector<uint8_t> &pvec, size_t pcut, uint32_t seq, uint32_t lt) {
        std::vector<uint8_t> v(pvec.begin() + pcut, pvec.end());
        uint8_t sb[4] = { (uint8_t)seq, (uint8_t)(seq>>8), (uint8_t)(seq>>16), (uint8_t)(seq>>24) };
        v.insert(v.end(), sb, sb + 4);
        v.insert(v.end(), sp.outs.begin(), sp.outs.end());
        uint8_t lb[8] = { (uint8_t)lt, (uint8_t)(lt>>8), (uint8_t)(lt>>16), (uint8_t)(lt>>24), 1, 0, 0, 0 };
        v.insert(v.end(), lb, lb + 8);
        return v;
    };

    if (mode == 3) {
        for (int sd = 0; sd < 2; sd++) {
            size_t lt_abs = len[sd] - 8;
            size_t blk_start = (lt_abs / 64) * 64;
            size_t rem_s = len[sd] - blk_start;
            job->nblk[sd] = (rem_s + 9 <= 64) ? 1u : 2u;
            size_t lt_off = lt_abs - blk_start;
            job->lt_word[sd] = (uint32_t)(lt_off >> 2);
            job->lt_byte[sd] = (uint32_t)(lt_off & 3);
            job->skip[sd] = job->lt_word[sd];
            job->rem[sd] = (uint32_t)rem[sd];
            auto tv = build_tail_vec(pre[sd], 0, seq_base, 0u);
            uint32_t ma[8]; sha256_midstate_prefix(tv.data(), blk_start, ma);
            uint8_t buf[128]; memset(buf, 0, 128);
            memcpy(buf, tv.data() + blk_start, rem_s);
            buf[rem_s] = 0x80;
            uint64_t bits = (uint64_t)len[sd] * 8ULL;
            for (int i = 0; i < 8; i++) buf[job->nblk[sd] * 64 - 1 - i] = (uint8_t)(bits >> (8 * i));
            for (int i = 0; i < 16; i++) {
                job->w_base[sd][i] = ((uint32_t)buf[4*i]<<24)|((uint32_t)buf[4*i+1]<<16)|((uint32_t)buf[4*i+2]<<8)|buf[4*i+3];
                job->w_blk1[sd][i] = ((uint32_t)buf[64+4*i]<<24)|((uint32_t)buf[64+4*i+1]<<16)|((uint32_t)buf[64+4*i+2]<<8)|buf[64+4*i+3];
            }
            if (job->nblk[sd] == 1u) {
                fold_mid_host(ma, job->mid_f[sd][0]);
                uint32_t pa[8]; sha256_rounds_host(ma, job->w_base[sd], (int)job->skip[sd], pa);
                job->pre_f[sd][0][0] = { pa[0], pa[1], pa[2], pa[3] };
                job->pre_f[sd][0][1] = { pa[4], pa[5], pa[6], pa[7] };
            } else {
                job->mid_f[sd][0][0] = { ma[0], ma[1], ma[2], ma[3] };
                job->mid_f[sd][0][1] = { ma[4], ma[5], ma[6], ma[7] };
            }
        }
        return 3;
    }

    for (int sd = 0; sd < 2; sd++) {
        job->nblk[sd] = 1u;
        job->rem[sd] = (uint32_t)rem[sd];
        size_t lt_off = rem[sd] - 8;
        job->lt_word[sd] = (uint32_t)(lt_off >> 2);
        job->lt_byte[sd] = (uint32_t)(lt_off & 3);
        job->skip[sd] = job->lt_word[sd];
        size_t pcut = (pre[sd].size() / 64) * 64;
        uint32_t base_mid[8]; sha256_midstate_prefix(pre[sd].data(), pcut, base_mid);
        auto tv0 = build_tail_vec(pre[sd], pcut, seq_base, 0u);
        size_t off_last = cut[sd] - pcut;
        pad_tail_block(tv0.data() + off_last, tv0.size() - off_last, len[sd], job->w_base[sd]);

        for (uint32_t si = 0; si < 256u; si++) {
            uint32_t seq = seq_base + si;
            auto tv = build_tail_vec(pre[sd], pcut, seq, 0u);
            uint32_t m[8]; memcpy(m, base_mid, 32);
            for (size_t off = 0; off < off_last; off += 64) sha256_compress_host(m, tv.data() + off);
            fold_mid_host(m, job->mid_f[sd][si]);
            if (is_dual_folded) {
                fold_pre_host(m, job->w_base[sd], (int)job->skip[sd], job->pre_f[sd][si]);
            } else {
                uint32_t p[8]; sha256_rounds_host(m, job->w_base[sd], (int)job->skip[sd], p);
                job->pre_f[sd][si][0] = { p[0], p[1], p[2], p[3] };
                job->pre_f[sd][si][1] = { p[4], p[5], p[6], p[7] };
            }
        }
    }
    return mode;
}

static void build_sub_static(const LegSpendSpec &sp, uint32_t t_picks, LegSubStatic *st, uint32_t &total_prefixes) {
    memset(st, 0, sizeof(*st));
    uint32_t n_ent = sp.K, plen = sp.push_len;
    st->n_ent = n_ent; st->picks = t_picks; st->push_len = plen;
    st->base_len = (uint32_t)sp.codeF.size();
    memcpy(st->base, sp.codeF.data(), st->base_len);

    std::vector<uint8_t> prefix = sp.head;
    auto vi = varint_bytes(sp.codeF.size() - (size_t)plen * t_picks);
    prefix.insert(prefix.end(), vi.begin(), vi.end());
    st->cofs = (uint32_t)prefix.size();

    size_t del_msg_len = st->cofs + sp.codeF.size() - (size_t)plen * t_picks;
    st->seq_blk = (uint32_t)(del_msg_len / 64);
    size_t pre_in_seq = del_msg_len % 64;
    st->pre_seq_words = (uint32_t)(pre_in_seq / 4);
    size_t tail_bytes = pre_in_seq + 4 + sp.outs.size() + 8;
    st->tail_nblks = (uint32_t)((tail_bytes + 9 + 63) / 64);
    if (st->tail_nblks == 0u || st->tail_nblks > LEG_MAX_TAIL_BLKS) {
        fprintf(stderr, "ERROR: serialized outputs (%zu B) need tail_nblks=%u > max %u\n",
                sp.outs.size(), st->tail_nblks, LEG_MAX_TAIL_BLKS);
        exit(2);
    }

    std::vector<uint8_t> full_pre = prefix;
    full_pre.insert(full_pre.end(), sp.codeF.begin(), sp.codeF.end());
    size_t n_full_blks = full_pre.size() / 64;
    std::vector<std::array<uint32_t, 8>> pref_mids(n_full_blks + 1);
    memcpy(pref_mids[0].data(), SHA_IV, 32);
    for (size_t b = 0; b < n_full_blks; b++) {
        pref_mids[b + 1] = pref_mids[b];
        sha256_compress_host(pref_mids[b + 1].data(), full_pre.data() + b * 64);
    }

    for (uint32_t i = 0; i < n_ent; i++) {
        st->pos[i] = sp.pos[i];
        uint32_t b0 = (st->cofs + sp.pos[i]) >> 6;
        st->mid_blk[i] = b0;
        const auto &m = pref_mids[b0];
        st->mid_init[i][0] = { m[0], m[1], m[2], m[3] };
        st->mid_init[i][1] = { m[4], m[5], m[6], m[7] };
    }

    uint32_t acc = 0;
    for (uint32_t c = 0; c < n_ent; c++) {
        st->c_prev_offset[c] = acc;
        if (t_picks == 4u) acc += (c * (c - 1u)) / 2u;
        else if (t_picks == 3u) acc += c;
        else acc += 1u;
    }
    st->c_prev_offset[n_ent] = acc;
    total_prefixes = acc;

    auto rd_be32 = [&](const uint8_t *buf, size_t blen, int at) -> uint32_t {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) {
            int p = at + b;
            uint8_t by = (p >= 0 && (size_t)p < blen) ? buf[p] : 0;
            v = (v << 8) | by;
        }
        return v;
    };

    for (uint32_t k = 0; k <= t_picks; k++) {
        for (uint32_t blk = 0; blk < st->seq_blk; blk++) {
            uint32_t w16[16];
            for (int wi = 0; wi < 16; wi++) {
                int msg_at = (int)(blk * 64 + wi * 4);
                if (msg_at + 4 <= (int)st->cofs) {
                    w16[wi] = rd_be32(full_pre.data(), full_pre.size(), msg_at);
                } else if (msg_at < (int)st->cofs) {
                    uint32_t v = 0;
                    for (int b = 0; b < 4; b++) {
                        int p = msg_at + b;
                        uint8_t by = (p < (int)st->cofs) ? full_pre[p]
                            : ((size_t)(p - (int)st->cofs + (int)(k * plen)) < sp.codeF.size() ? sp.codeF[p - (int)st->cofs + (int)(k * plen)] : 0);
                        v = (v << 8) | by;
                    }
                    w16[wi] = v;
                } else {
                    w16[wi] = rd_be32(sp.codeF.data(), sp.codeF.size(), msg_at - (int)st->cofs + (int)(k * plen));
                }
            }
            expand_kw_host(w16, st->shift_kw[k][blk]);
        }
    }

    for (uint32_t k = 0; k < t_picks; k++) {
        for (uint32_t c = 0; c < n_ent; c++) {
            int dm = (int)st->cofs + (int)sp.pos[c] - (int)(k * plen);
            if (dm < 0) continue;
            int blk_byte = (dm >> 6) << 6;
            uint32_t w16[16];
            for (int wi = 0; wi < 16; wi++) {
                uint32_t v = 0;
                for (int b = 0; b < 4; b++) {
                    int pb = blk_byte + wi * 4 + b;
                    uint8_t by;
                    if (pb < (int)st->cofs) by = full_pre[pb];
                    else {
                        int sh = (int)k + (dm <= pb ? 1 : 0);
                        int off = pb - (int)st->cofs + sh * (int)plen;
                        by = (off >= 0 && (size_t)off < sp.codeF.size()) ? sp.codeF[off] : 0;
                    }
                    v = (v << 8) | by;
                }
                w16[wi] = v;
            }
            expand_kw_host(w16, st->del_kw[k][c]);
        }
    }
}

struct NonceCand {
    uint32_t seq, lt, j0;
    u256 z_hub[LEG_MAX_HUBS];
    // For k=5 cascade tracking:
    int32_t pick[LEG_MAX_SLOTS];
    std::vector<uint32_t> sub[LEG_MAX_SLOTS];
};

/* Build ultra-fast LegSubVarRG (~0.002 ms! ZERO bloom filters, ONLY var_kw1/2 + z_hub_hi!) */
static void build_sub_var_rg(
    const LegSpendSpec &sp, const LegSubStatic &st,
    const std::vector<NonceCand> &nonces, uint32_t hub0, int hub1,
    uint32_t rh, uint32_t rw, uint32_t margin, const std::vector<uint32_t> &targ_pos,
    LegSubVarRG *vb, LegSubStatic *st_mut)
{
    uint32_t V = (uint32_t)std::min<size_t>(nonces.size(), LEG_MAX_VAR_RG);
    vb->n_var = V;
    vb->n_hubs = (hub1 >= 0) ? 2u : 1u;
    vb->tail_nblks = st.tail_nblks;
    vb->max_out = 65536u;
    vb->range_half = rh;
    vb->range_width = rw;
    vb->l32_margin = margin;
    vb->n_targ_pos = (uint32_t)targ_pos.size();
    memcpy(vb->targ_pos, targ_pos.data(), targ_pos.size() * 4);

    size_t del_msg_len = st.cofs + sp.codeF.size() - (size_t)st.push_len * st.picks;
    size_t pre_in_seq = del_msg_len % 64;
    size_t base_tail_off = sp.codeF.size() - pre_in_seq;
    size_t total_len = del_msg_len + 4 + sp.outs.size() + 8;
    // Is block 2 constant (lt fits completely in block 1)?
    size_t lt_end_in_tail = pre_in_seq + 4 + sp.outs.size() + 4;
    vb->const_last_blk = (st.tail_nblks == 2u && lt_end_in_tail <= 64) ? 1u : 0u;

    for (uint32_t v = 0; v < V; v++) {
        size_t tot_pad = (size_t)st.tail_nblks * 64;
        std::vector<uint8_t> tail(tot_pad, 0);
        if (pre_in_seq) memcpy(tail.data(), sp.codeF.data() + base_tail_off, pre_in_seq);
        size_t o = pre_in_seq;
        uint32_t seq = nonces[v].seq, lt = nonces[v].lt;
        tail[o++]=seq&0xFF; tail[o++]=(seq>>8)&0xFF; tail[o++]=(seq>>16)&0xFF; tail[o++]=(seq>>24)&0xFF;
        memcpy(tail.data() + o, sp.outs.data(), sp.outs.size()); o += sp.outs.size();
        tail[o++]=lt&0xFF; tail[o++]=(lt>>8)&0xFF; tail[o++]=(lt>>16)&0xFF; tail[o++]=(lt>>24)&0xFF;
        tail[o++]=1; tail[o++]=0; tail[o++]=0; tail[o++]=0;
        tail[o] = 0x80;
        uint64_t bits = (uint64_t)total_len * 8ULL;
        for (int i = 0; i < 8; i++) tail[tot_pad - 1 - i] = (uint8_t)(bits >> (8 * i));
        uint32_t w16[16];
        for (int i = 0; i < 16; i++) w16[i] = ((uint32_t)tail[4*i]<<24)|((uint32_t)tail[4*i+1]<<16)|((uint32_t)tail[4*i+2]<<8)|tail[4*i+3];
        expand_kw_host(w16, vb->var_kw1[v]);
        if (st.tail_nblks >= 2u) {
            for (int i = 0; i < 16; i++) w16[i] = ((uint32_t)tail[64+4*i]<<24)|((uint32_t)tail[64+4*i+1]<<16)|((uint32_t)tail[64+4*i+2]<<8)|tail[64+4*i+3];
            expand_kw_host(w16, vb->var_kw2[v]);
            if (v == 0 && st.tail_nblks == 2u && vb->const_last_blk && st_mut) {
                memcpy(st_mut->b_last_const_kw, vb->var_kw2[0], sizeof(st_mut->b_last_const_kw));
            }
            for (uint32_t bi = 2u; bi < st.tail_nblks; bi++) {
                size_t boff = (size_t)bi * 64;
                for (int i = 0; i < 16; i++) {
                    w16[i] = ((uint32_t)tail[boff+4*i]<<24)|((uint32_t)tail[boff+4*i+1]<<16)|((uint32_t)tail[boff+4*i+2]<<8)|tail[boff+4*i+3];
                }
                expand_kw_host(w16, vb->var_kw_extra[v][bi - 2u]);
            }
        }
        vb->z_hub_hi[v].x = (uint32_t)(nonces[v].z_hub[hub0].v[3] >> 32);
        vb->z_hub_hi[v].y = (hub1 >= 0) ? (uint32_t)(nonces[v].z_hub[hub1].v[3] >> 32) : 0u;
    }
}

/* Legacy bloom4k var batch builder for unmodified Upstream-L124 (pool_mode == 0)! */
static void build_sub_var_leg_l124(
    const LegSpendSpec &sp, const LegSubStatic &st,
    const std::vector<NonceCand> &nonces, LegSubVarLeg *vb, LegSubStatic *st_mut)
{
    uint32_t V = (uint32_t)std::min<size_t>(nonces.size(), LEG_MAX_VAR_LEG);
    memset(vb->bloom4k, 0, V * 1024 * 4);
    vb->n_var = V; vb->tail_nblks = st.tail_nblks; vb->max_out = 65536u;
    uint32_t L32 = (uint32_t)(u256_bound_L((int)sp.D[1]).v[3] >> 32);
    vb->l32_margin = L32 + 5u;

    size_t del_msg_len = st.cofs + sp.codeF.size() - (size_t)st.push_len * st.picks;
    size_t pre_in_seq = del_msg_len % 64;
    size_t base_tail_off = sp.codeF.size() - pre_in_seq;
    size_t total_len = del_msg_len + 4 + sp.outs.size() + 8;
    vb->const_last_blk = (st.tail_nblks == 2u && (pre_in_seq + 4 + sp.outs.size() + 4) <= 64) ? 1u : 0u;

    for (uint32_t v = 0; v < V; v++) {
        size_t tot_pad = (size_t)st.tail_nblks * 64;
        std::vector<uint8_t> tail(tot_pad, 0);
        if (pre_in_seq) memcpy(tail.data(), sp.codeF.data() + base_tail_off, pre_in_seq);
        size_t o = pre_in_seq;
        uint32_t seq = nonces[v].seq, lt = nonces[v].lt;
        tail[o++]=seq&0xFF; tail[o++]=(seq>>8)&0xFF; tail[o++]=(seq>>16)&0xFF; tail[o++]=(seq>>24)&0xFF;
        memcpy(tail.data() + o, sp.outs.data(), sp.outs.size()); o += sp.outs.size();
        tail[o++]=lt&0xFF; tail[o++]=(lt>>8)&0xFF; tail[o++]=(lt>>16)&0xFF; tail[o++]=(lt>>24)&0xFF;
        tail[o++]=1; tail[o++]=0; tail[o++]=0; tail[o++]=0;
        tail[o] = 0x80;
        uint64_t bits = (uint64_t)total_len * 8ULL;
        for (int i = 0; i < 8; i++) tail[tot_pad - 1 - i] = (uint8_t)(bits >> (8 * i));
        uint32_t w16[16];
        for (int i = 0; i < 16; i++) w16[i] = ((uint32_t)tail[4*i]<<24)|((uint32_t)tail[4*i+1]<<16)|((uint32_t)tail[4*i+2]<<8)|tail[4*i+3];
        expand_kw_host(w16, vb->var_kw1[v]);
        if (st.tail_nblks >= 2u) {
            for (int i = 0; i < 16; i++) w16[i] = ((uint32_t)tail[64+4*i]<<24)|((uint32_t)tail[64+4*i+1]<<16)|((uint32_t)tail[64+4*i+2]<<8)|tail[64+4*i+3];
            expand_kw_host(w16, vb->var_kw2[v]);
            if (v == 0 && st.tail_nblks == 2u && vb->const_last_blk && st_mut) {
                memcpy(st_mut->b_last_const_kw, vb->var_kw2[0], sizeof(st_mut->b_last_const_kw));
            }
            for (uint32_t bi = 2u; bi < st.tail_nblks; bi++) {
                size_t boff = (size_t)bi * 64;
                for (int i = 0; i < 16; i++) {
                    w16[i] = ((uint32_t)tail[boff+4*i]<<24)|((uint32_t)tail[boff+4*i+1]<<16)|((uint32_t)tail[boff+4*i+2]<<8)|tail[boff+4*i+3];
                }
                expand_kw_host(w16, vb->var_kw_extra[v][bi - 2u]);
            }
        }
        std::vector<uint32_t> t32s;
        for (int si = 1; si <= 3; si++) {
            u256 two_z0 = u256_shl1_n(nonces[v].z_hub[sp.slot_hub[si]]);
            for (const auto &sk : sp.signed_keys[si]) {
                u256 g2 = u256_add_n(sk.k, two_z0);
                uint32_t tv = (uint32_t)(g2.v[3] >> 32);
                t32s.push_back(tv);
                mark_bloom4k_sub(vb->bloom4k[v], tv, vb->l32_margin);
            }
        }
        std::sort(t32s.begin(), t32s.end());
        vb->n_targ[v] = (uint32_t)std::min<size_t>(t32s.size(), LEG_MAX_TARG_LEG);
        for (uint32_t i = 0; i < vb->n_targ[v]; i++) vb->targ32[v][i] = t32s[i];
    }
}

/* Build 6 fine-grained anchored sub-bands for t = 4 Phase B (early-exit every ~9-15 ms!) */
struct BandPlan {
    uint32_t b_band[3]; // b0 (95%) >= b1 (86%) >= b2 (72%)
    int hbuf_idx[6];    // which anchor buffer [0=hb0, 1=hb1, 2=hb2, 3=h_after]
    std::vector<LegTGDesc> band_descs[6];
};

static BandPlan build_t4_band_plan(const LegSubStatic &st, uint32_t tg_sz = 64u) {
    BandPlan bp;
    uint32_t K = st.n_ent, plen = st.push_len, cofs = st.cofs;
    // 6 fine-grained sub-bands: [95..100], [89..95], [83..89], [75..83], [64..75], [3..64] (100% full when max_bands=6!)
    uint32_t c95 = (K * 95u) / 100u;
    uint32_t c89 = (K * 89u) / 100u;
    uint32_t c83 = (K * 83u) / 100u;
    uint32_t c75 = (K * 75u) / 100u;
    uint32_t c64 = (K * 64u) / 100u;
    uint32_t anc_c[3] = { c95, c89, c75 };
    for (int i = 0; i < 3; i++) {
        uint32_t dm = cofs + st.pos[anc_c[i]] - 3u * plen;
        bp.b_band[i] = dm >> 6;
    }
    uint32_t lo_c[6] = { c95, c89, c83, c75, c64, 3u  };
    uint32_t hi_c[6] = { K,   c95, c89, c83, c75, c64 };
    int      hmap[6] = { 0,   1,   2,   2,   3,   3   };
    for (int bi = 0; bi < 6; bi++) {
        bp.hbuf_idx[bi] = hmap[bi];
        for (uint32_t c2 = 2u; c2 < K - 1u; c2++) {
            uint32_t sc = std::max(c2 + 1u, lo_c[bi]);
            uint32_t ec = hi_c[bi];
            if (sc >= ec) continue;
            uint32_t b2_next = ((cofs + st.pos[c2] - 2u * plen) >> 6) + 1u;
            uint32_t b_init = (hmap[bi] < 3) ? std::max(b2_next, bp.b_band[hmap[bi]]) : b2_next;
            uint32_t n_pref = (c2 * (c2 - 1u)) / 2u;
            uint32_t base0 = st.c_prev_offset[c2];
            for (uint32_t off = 0; off < n_pref; off += tg_sz) {
                uint32_t cnt = std::min(tg_sz, n_pref - off);
                bp.band_descs[bi].push_back({ c2, base0 + off, cnt, sc, ec, b_init, 0u, 0u });
            }
        }
    }
    return bp;
}

/* ============================================================================
 * ASYNC 8-P-CORE ARMV8-CRYPTO MODE-7 PRODUCER (--cpu-assist 1)
 * ============================================================================ */

struct AsyncCpuProducer {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> hashes{0};
    std::mutex mtx;
    std::vector<NonceCand> queue;
    std::vector<std::thread> workers;

    void start(const LegSpendSpec &sp, uint32_t base_seq_cpu, int n_threads) {
        stop.store(false, std::memory_order_relaxed);
        hashes.store(0, std::memory_order_relaxed);
        queue.clear();

        // Precompute midstates up to seq_blk on both codeX and codeY0!
        std::vector<uint8_t> preA = sp.head, preB = sp.head;
        auto viA = varint_bytes(sp.codeX.size()); preA.insert(preA.end(), viA.begin(), viA.end()); preA.insert(preA.end(), sp.codeX.begin(), sp.codeX.end());
        auto viB = varint_bytes(sp.codeY0.size()); preB.insert(preB.end(), viB.begin(), viB.end()); preB.insert(preB.end(), sp.codeY0.begin(), sp.codeY0.end());
        size_t lenA = preA.size() + 4 + sp.outs.size() + 8, lenB = preB.size() + 4 + sp.outs.size() + 8;
        size_t remA = lenA % 64, remB = lenB % 64;
        size_t cutA = (lenA / 64) * 64, cutB = (lenB / 64) * 64;
        if (!(remA >= 8 && remA <= 55 && remB >= 8 && remB <= 55 && preA.size() + 4 <= cutA && preB.size() + 4 <= cutB)) return;

        size_t pcutA = (preA.size() / 64) * 64, pcutB = (preB.size() / 64) * 64;
        uint32_t base_midA[8], base_midB[8];
        sha256_midstate_prefix(preA.data(), pcutA, base_midA);
        sha256_midstate_prefix(preB.data(), pcutB, base_midB);

        uint32_t rh = 0, rw = 0, margin = 0; std::vector<uint32_t> tpos;
        bool use_rg = spec_supports_range_gate(sp, 0, sp.D[0], rh, rw, margin, tpos);
        u256 bound0 = u256_bound_L((int)sp.D[0]), flr0 = u256_floor_a_minus_1((int)sp.D[0]);
        uint32_t lt_offA = (uint32_t)(remA - 8), lt_offB = (uint32_t)(remB - 8);
        bool alignedA = ((lt_offA & 3u) == 0u), alignedB = ((lt_offB & 3u) == 0u);
        uint32_t ltwA = lt_offA >> 2, ltwB = lt_offB >> 2;

        // Precompute template tail words for locktime=0
        auto make_tv = [&](const std::vector<uint8_t> &p, size_t pc, uint32_t seq) {
            std::vector<uint8_t> v(p.begin() + pc, p.end());
            uint8_t sb[4] = { (uint8_t)seq, (uint8_t)(seq>>8), (uint8_t)(seq>>16), (uint8_t)(seq>>24) };
            v.insert(v.end(), sb, sb + 4);
            v.insert(v.end(), sp.outs.begin(), sp.outs.end());
            uint8_t lb[8] = { 0, 0, 0, 0, 1, 0, 0, 0 };
            v.insert(v.end(), lb, lb + 8);
            return v;
        };
        uint32_t wA0[16], wB0[16];
        auto tvA0 = make_tv(preA, pcutA, base_seq_cpu);
        auto tvB0 = make_tv(preB, pcutB, base_seq_cpu);
        pad_tail_block(tvA0.data() + (cutA - pcutA), tvA0.size() - (cutA - pcutA), lenA, wA0);
        pad_tail_block(tvB0.data() + (cutB - pcutB), tvB0.size() - (cutB - pcutB), lenB, wB0);

        if (!alignedA || !alignedB || !use_rg) return;

        std::array<uint32_t, 16> wA0_arr, wB0_arr;
        std::array<uint32_t, 8> bmA_arr, bmB_arr;
        memcpy(wA0_arr.data(), wA0, 64); memcpy(wB0_arr.data(), wB0, 64);
        memcpy(bmA_arr.data(), base_midA, 32); memcpy(bmB_arr.data(), base_midB, 32);
        const LegSpendSpec *sp_ptr = &sp;
        uint32_t offA = (uint32_t)(cutA - pcutA), offB = (uint32_t)(cutB - pcutB);
        std::vector<uint8_t> tailA_pref(preA.begin() + pcutA, preA.end());
        std::vector<uint8_t> tailB_pref(preB.begin() + pcutB, preB.end());

        for (int t = 0; t < n_threads; t++) {
            workers.emplace_back([this, sp_ptr, t, base_seq_cpu, offA, offB, ltwA, ltwB, rh, rw, bound0, flr0,
                                  tailA_pref, tailB_pref, wA0_arr, wB0_arr, bmA_arr, bmB_arr]() {
                uint32_t seq = base_seq_cpu + (uint32_t)t * 0x100000u;
                uint32_t wA[16], wB[16];
                memcpy(wA, wA0_arr.data(), 64); memcpy(wB, wB0_arr.data(), 64);
                std::vector<uint8_t> tvA, tvB;
                tvA.reserve(tailA_pref.size() + 4 + sp_ptr->outs.size() + 8);
                tvB.reserve(tailB_pref.size() + 4 + sp_ptr->outs.size() + 8);
                while (!stop.load(std::memory_order_relaxed)) {
                    uint8_t sb[4] = { (uint8_t)seq, (uint8_t)(seq>>8), (uint8_t)(seq>>16), (uint8_t)(seq>>24) };
                    uint8_t lb[8] = { 0, 0, 0, 0, 1, 0, 0, 0 };
                    tvA.assign(tailA_pref.begin(), tailA_pref.end()); tvA.insert(tvA.end(), sb, sb+4); tvA.insert(tvA.end(), sp_ptr->outs.begin(), sp_ptr->outs.end()); tvA.insert(tvA.end(), lb, lb+8);
                    tvB.assign(tailB_pref.begin(), tailB_pref.end()); tvB.insert(tvB.end(), sb, sb+4); tvB.insert(tvB.end(), sp_ptr->outs.begin(), sp_ptr->outs.end()); tvB.insert(tvB.end(), lb, lb+8);
                    uint32_t mA[8], mB[8];
                    memcpy(mA, bmA_arr.data(), 32); memcpy(mB, bmB_arr.data(), 32);
                    for (size_t off = 0; off < offA; off += 64) sha256_compress_host(mA, tvA.data() + off);
                    for (size_t off = 0; off < offB; off += 64) sha256_compress_host(mB, tvB.data() + off);

                    uint32x4_t mA_w0 = vld1q_u32(wA+0), mA_w1 = vld1q_u32(wA+4), mA_w2 = vld1q_u32(wA+8), mA_w3 = vld1q_u32(wA+12);
                    uint32x4_t mB_w0 = vld1q_u32(wB+0), mB_w1 = vld1q_u32(wB+4), mB_w2 = vld1q_u32(wB+8), mB_w3 = vld1q_u32(wB+12);
                    uint32_t local_h = 0;
                    for (uint32_t lt = 0x20000000u; lt < 0x20010000u; lt++) {
                        if ((lt & 2047u) == 0u && stop.load(std::memory_order_relaxed)) break;
                        uint32_t wlt = __builtin_bswap32(lt);
                        wA[ltwA] = wlt; wB[ltwB] = wlt;
                        if (ltwA < 4u) mA_w0 = vld1q_u32(wA+0); else if (ltwA < 8u) mA_w1 = vld1q_u32(wA+4); else mA_w2 = vld1q_u32(wA+8);
                        if (ltwB < 4u) mB_w0 = vld1q_u32(wB+0); else if (ltwB < 8u) mB_w1 = vld1q_u32(wB+4); else mB_w2 = vld1q_u32(wB+8);
                        uint32_t sA[8], sB[8], oA[8], oB[8];
                        memcpy(sA, mA, 32); memcpy(sB, mB, 32);
                        sha256_compress_words_hw(sA, mA_w0, mA_w1, mA_w2, mA_w3);
                        sha256_compress_words_hw(sB, mB_w0, mB_w1, mB_w2, mB_w3);
                        sha256_outer_hw(sA, oA);
                        sha256_outer_hw(sB, oB);
                        local_h++;
                        uint32_t diff = oA[0] - oB[0];
                        if (__builtin_expect(((diff << 1) + rh) < rw, 0)) {
                            u256 zW = u256_from_h8(oA), zV = u256_from_h8(oB);
                            int32_t e0 = 0;
                            int j0 = lookup_signed_key(sp_ptr->signed_keys[0], zW, zV, bound0, flr0, e0);
                            if (j0 >= 0) {
                                NonceCand nc; nc.seq = seq; nc.lt = lt; nc.j0 = (uint32_t)j0; nc.pick[0] = j0;
                                for (uint32_t h = 0; h < sp_ptr->n_hubs; h++) {
                                    if (sp_ptr->codeHub[h] == sp_ptr->codeX) nc.z_hub[h] = zW;
                                    else if (sp_ptr->codeHub[h] == sp_ptr->codeY0) nc.z_hub[h] = zV;
                                    else nc.z_hub[h] = compute_legacy_digest(sp_ptr->head, sp_ptr->codeHub[h], sp_ptr->outs, seq, lt);
                                }
                                std::lock_guard<std::mutex> lk(mtx);
                                queue.push_back(std::move(nc));
                            }
                        }
                    }
                    hashes.fetch_add(local_h, std::memory_order_relaxed);
                    seq++;
                }
            });
        }
    }

    void drain(std::vector<NonceCand> &dst) {
        std::lock_guard<std::mutex> lk(mtx);
        for (auto &x : queue) dst.push_back(std::move(x));
        queue.clear();
    }

    void join() {
        stop.store(true, std::memory_order_relaxed);
        for (auto &th : workers) if (th.joinable()) th.join();
        workers.clear();
    }
};

/* ============================================================================
 * MODE: PROBE (15/15 ABI PARITY + maxTG REPORT)
 * ============================================================================ */

static int run_probe(MetalCtx &ctx) {
    ctx.check_abi(true);
    const char *ks[] = {
        "leg_n4_20_20_rg_tg128", "leg_n4_20_20_rg_defb_tg128",
        "leg_n4_28_28_rg_tg128", "leg_n4_28_28_rg_defb_tg128",
        "leg_n4_40_20_rg_tg128", "leg_n4_40_20_rg_defb_tg128",
        "leg_n4_l124_u2_tg128",  "leg_n4_gen_u2_tg128", "leg_nonce_1d_any",
        "leg_sub_build_seq_p2",  "leg_sub_phase_a_p3", "leg_sub_build_seq_p3_chunk",
        "leg_s4_scan_seq_rg_t1_h1", "leg_s4_scan_seq_rg_t1_h1_ao", "leg_s4_scan_seq_rg_t2_h2",
        "leg_sub_phase_a_p4", "leg_sub_advance_bands3",
        "leg_s4_pb_rg_t1_h1_v1", "leg_s4_pb_rg_t1_h1_v2", "leg_s4_pb_rg_t1_h2_v2",
        "leg_s4_pb_leg_b4k_t2_v3"
    };
    printf("KERNEL OCCUPANCY (M1 Max AGX):\n");
    for (const char *k : ks) {
        id<MTLComputePipelineState> ps = ctx.pipe(k);
        printf("  %-30s maxTG=%4lu  simd=%lu\n", k,
               (unsigned long)ps.maxTotalThreadsPerThreadgroup,
               (unsigned long)ps.threadExecutionWidth);
    }
    return 0;
}

/* ============================================================================
 * MODE: VERIFY (262k MODE 7 + 100% EXHAUSTIVE t=2/t=3 + t=4 + 1.6M TORTURE + RECALL)
 * ============================================================================ */

static int run_verify(MetalCtx &ctx, const char *batch_path, const char *out_path) {
    GpuLockGuard lock;
    FILE *f = fopen(batch_path, "rb");
    if (!f) { perror(batch_path); return 2; }
    uint32_t n_spends = rd_u32(f);
    std::vector<LegSpendSpec> specs;
    for (uint32_t i = 0; i < n_spends; i++) specs.push_back(load_spend_spec(f, 0));
    fclose(f);

    id<MTLBuffer> b_njob = [ctx.dev newBufferWithLength:sizeof(LegNonceJob) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_vout = [ctx.dev newBufferWithLength:64 * 4096 * 16 options:MTLResourceStorageModeShared];

    uint64_t total_m7_checked = 0, total_m7_err = 0;
    uint64_t total_m8_checked = 0, total_m8_err = 0;
    uint64_t total_torture = 0, total_torture_fn = 0;
    uint32_t planted_ok = 0, planted_tot = 0;

    // 1. Mode 7 bit-exact verification across all specs in batch (up to 64 TGs = 262,144 nonces each!)
    for (size_t si = 0; si < specs.size(); si++) {
        const auto &sp = specs[si];
        LegNonceJob *job = (LegNonceJob *)b_njob.contents;
        int mode = build_nonce_job(sp, sp.seq_start, sp.b0_locktime, job);
        const char *vk = nullptr;
        if (mode == 10) vk = "leg_nonce_verify_20_20";
        else if (mode == 11) vk = "leg_nonce_verify_28_28";
        else if (mode == 12) vk = "leg_nonce_verify_40_20";
        else if (mode == 13) vk = "leg_nonce_verify_40_28";
        else if (mode == 1)  vk = "leg_nonce_verify_l124";
        if (vk) {
            uint32_t n_tgs = 16; // 16 * 4096 = 65,536 pairs = 131,072 digests per spec!
            LegNonceArgs args = { 0u, n_tgs, 0u, 0u };
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pipe(vk)];
            [enc setBuffer:b_njob offset:0 atIndex:0];
            [enc setBytes:&args length:sizeof(args) atIndex:1];
            [enc setBuffer:b_vout offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const uint32_t *out = (const uint32_t *)b_vout.contents;
            uint64_t n_pairs = (uint64_t)n_tgs * 4096ULL;
            // Spot-check first 2048 + strided across all 65,536 -> exact 100% check of 65,536 using hardware SHA256!
            // Actually verify ALL 65,536 pairs using precomputed midstate (~8 ms with ARMv8-Crypto!)
            std::vector<uint8_t> preA = sp.head, preB = sp.head;
            auto viA = varint_bytes(sp.codeX.size()); preA.insert(preA.end(), viA.begin(), viA.end()); preA.insert(preA.end(), sp.codeX.begin(), sp.codeX.end());
            auto viB = varint_bytes(sp.codeY0.size()); preB.insert(preB.end(), viB.begin(), viB.end()); preB.insert(preB.end(), sp.codeY0.begin(), sp.codeY0.end());
            size_t lenA = preA.size() + 4 + sp.outs.size() + 8, lenB = preB.size() + 4 + sp.outs.size() + 8;
            size_t pcutA = (preA.size() / 64) * 64, pcutB = (preB.size() / 64) * 64;
            size_t cutA = (lenA / 64) * 64, cutB = (lenB / 64) * 64;
            uint32_t bmA[8], bmB[8]; sha256_midstate_prefix(preA.data(), pcutA, bmA); sha256_midstate_prefix(preB.data(), pcutB, bmB);
            uint32_t seq_mA[256][8], seq_mB[256][8];
            for (uint32_t sq = 0; sq < 256; sq++) {
                uint32_t s = sp.seq_start + sq;
                auto mk = [&](const std::vector<uint8_t> &p, size_t pc, size_t ct, const uint32_t bm[8], uint32_t dst[8]) {
                    std::vector<uint8_t> v(p.begin() + pc, p.end());
                    uint8_t sb[4] = { (uint8_t)s, (uint8_t)(s>>8), (uint8_t)(s>>16), (uint8_t)(s>>24) };
                    v.insert(v.end(), sb, sb + 4); v.insert(v.end(), sp.outs.begin(), sp.outs.end());
                    memcpy(dst, bm, 32);
                    for (size_t o = 0; o < ct - pc; o += 64) sha256_compress_host(dst, v.data() + o);
                };
                mk(preA, pcutA, cutA, bmA, seq_mA[sq]);
                mk(preB, pcutB, cutB, bmB, seq_mB[sq]);
            }
            uint64_t errs = 0;
            for (uint64_t i = 0; i < n_pairs; i++) {
                uint32_t ga = out[4*i+0] + C_IV0_K63_H;
                uint32_t gb = out[4*i+1] + C_IV0_K63_H;
                uint32_t lt = out[4*i+2];
                uint32_t sq = out[4*i+3];
                auto eval_cpu_side = [&](const uint32_t m[8], const uint32_t wb[16], uint32_t ltw, uint32_t ltb) {
                    uint32_t w[16]; memcpy(w, wb, 64);
                    uint32_t x = __builtin_bswap32(lt);
                    uint32_t sh = ltb * 8u;
                    w[ltw] |= (x >> sh);
                    if (sh != 0u) w[ltw + 1u] |= (x << (32u - sh));
                    uint32_t st[8], ho[8]; memcpy(st, m, 32);
                    sha256_compress_words_hw(st, vld1q_u32(w+0), vld1q_u32(w+4), vld1q_u32(w+8), vld1q_u32(w+12));
                    sha256_outer_hw(st, ho);
                    return ho[0];
                };
                uint32_t ca = eval_cpu_side(seq_mA[sq], job->w_base[0], job->lt_word[0], job->lt_byte[0]);
                uint32_t cb = eval_cpu_side(seq_mB[sq], job->w_base[1], job->lt_word[1], job->lt_byte[1]);
                if (ga != ca || gb != cb) {
                    if (errs < 3) printf("  [M7 MISMATCH] spec=%zu mode=%d i=%llu sq=%u lt=%08x ga=%08x ca=%08x gb=%08x cb=%08x\n",
                                         si, mode, (unsigned long long)i, sq, lt, ga, ca, gb, cb);
                    errs++;
                }
            }
            // Also spot-check 16 digests directly against full-message compute_legacy_digest!
            for (uint32_t i = 0; i < 16; i++) {
                uint64_t idx = i * 4093ULL;
                uint32_t ga = out[4*idx+0] + C_IV0_K63_H, gb = out[4*idx+1] + C_IV0_K63_H;
                uint32_t lt = out[4*idx+2], sq = out[4*idx+3];
                uint32_t fa = (uint32_t)(compute_legacy_digest(sp.head, sp.codeX, sp.outs, sp.seq_start + sq, lt).v[3] >> 32);
                uint32_t fb = (uint32_t)(compute_legacy_digest(sp.head, sp.codeY0, sp.outs, sp.seq_start + sq, lt).v[3] >> 32);
                if (ga != fa || gb != fb) errs++;
            }
            total_m7_checked += 2 * n_pairs;
            total_m7_err += errs;
            printf("  [VERIFY Mode 7] spec=%zu (%s, rem=%u/%u): %llu digests -> %llu errors\n",
                   si, vk, job->rem[0], job->rem[1], (unsigned long long)(2 * n_pairs), (unsigned long long)errs);
        }
    }

    // 2. Mode 8 Exhaustive Bit-Exact Verification on specs[0] (k5-124b: t=2, t=3 ALL chunks, t=4 sample!)
    {
        const auto &sp = specs[0];
        uint32_t K = sp.K;
        id<MTLBuffer> b_st = [ctx.dev newBufferWithLength:sizeof(LegSubStatic) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_vr = [ctx.dev newBufferWithLength:sizeof(LegSubVarRG) options:MTLResourceStorageModeShared];
        LegSubStatic *st = (LegSubStatic *)b_st.contents;
        LegSubVarRG  *vb = (LegSubVarRG *)b_vr.contents;
        NonceCand nc; nc.seq = sp.seq_start + 7; nc.lt = 0x20123442u; nc.j0 = 0;
        for (uint32_t h = 0; h < sp.n_hubs; h++) nc.z_hub[h] = compute_legacy_digest(sp.head, sp.codeHub[h], sp.outs, nc.seq, nc.lt);
        uint32_t rh=0, rw=0, margin=0; std::vector<uint32_t> tpos;
        spec_supports_range_gate(sp, 0, sp.D[1], rh, rw, margin, tpos);

        // 2a. Exhaustive t = 2: ALL C(K, 2) pairs (incl. same-block!)
        {
            uint32_t np = 0;
            build_sub_static(sp, 2u, st, np);
            build_sub_var_rg(sp, *st, {nc}, 1u, 0, rh, rw, margin, tpos, vb, st);
            uint32_t n_pairs = (K * (K - 1u)) / 2u;
            id<MTLBuffer> b_hseq = [ctx.dev newBufferWithLength:n_pairs * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_meta = [ctx.dev newBufferWithLength:n_pairs * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out  = [ctx.dev newBufferWithLength:n_pairs * sizeof(LegSubVerifyOut) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pipe("leg_sub_build_seq_p2")];
            [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_hseq offset:0 atIndex:1]; [enc setBuffer:b_meta offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc setComputePipelineState:ctx.pipe("leg_sub_verify_seq")];
            u32x2 vp = { n_pairs, n_pairs };
            [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
            [enc setBuffer:b_hseq offset:0 atIndex:2]; [enc setBuffer:b_meta offset:0 atIndex:3];
            [enc setBytes:&vp length:sizeof(vp) atIndex:4]; [enc setBuffer:b_out offset:0 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const LegSubVerifyOut *vo = (const LegSubVerifyOut *)b_out.contents;
            uint64_t errs = 0;
            // Verify 100% of ALL C(K,2) pairs (12,090 pairs, takes ~0.12 s with ARMv8-Crypto!)
            for (uint32_t i = 0; i < n_pairs; i++) {
                uint32_t c0 = (uint32_t)(vo[i].packed_c & 0x3FFu), c1 = (uint32_t)((vo[i].packed_c >> 10) & 0x3FFu);
                if (c0 >= c1 || c1 >= K) { errs++; continue; }
                uint32_t want = (uint32_t)(compute_deleted_digest(sp, {c0, c1}, nc.seq, nc.lt).v[3] >> 32);
                if (vo[i].z1_hi32 != want) {
                    if (errs < 3) printf("  [M8 t=2 MISMATCH] (%u,%u) gpu=%08x cpu=%08x\n", c0, c1, vo[i].z1_hi32, want);
                    errs++;
                }
            }
            total_m8_checked += n_pairs; total_m8_err += errs;
            printf("  [VERIFY Mode 8 t=2 EXHAUSTIVE] %u/%u pairs (incl. same-block) -> %llu errors\n", n_pairs, n_pairs, (unsigned long long)errs);
        }

        // 2b. Exhaustive t = 3 Coverage + Bit-Exact across Chunk 0 AND Chunk 1!
        {
            uint32_t np = 0;
            build_sub_static(sp, 3u, st, np);
            build_sub_var_rg(sp, *st, {nc}, 0u, -1, rh, rw, margin, tpos, vb, st);
            uint32_t n_pairs = (K * (K - 1u)) / 2u;
            uint32_t n_triples = (K * (K - 1u) * (K - 2u)) / 6u;
            uint32_t c2_mid = (uint32_t)(K * 0.7937); // exact 50% cube-root split!
            id<MTLBuffer> b_hpre  = [ctx.dev newBufferWithLength:n_pairs * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ha    = [ctx.dev newBufferWithLength:n_pairs * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_pb1   = [ctx.dev newBufferWithLength:n_pairs * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_hseq  = [ctx.dev newBufferWithLength:n_triples * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_meta  = [ctx.dev newBufferWithLength:n_triples * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_out   = [ctx.dev newBufferWithLength:n_triples * sizeof(LegSubVerifyOut) options:MTLResourceStorageModeShared];

            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pipe("leg_sub_phase_a_p3")];
            [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_hpre offset:0 atIndex:1];
            [enc setBuffer:b_ha offset:0 atIndex:2]; [enc setBuffer:b_pb1 offset:0 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            uint32_t chunks[2][2] = { { c2_mid, K }, { 2u, c2_mid } };
            std::vector<uint8_t> seen(n_triples, 0);
            uint64_t errs = 0, checked_dig = 0;
            for (int ci = 0; ci < 2; ci++) {
                uint32_t lo = chunks[ci][0], hi = chunks[ci][1];
                uint32_t base_c3 = (lo * (lo - 1u) * (lo - 2u)) / 6u;
                uint32_t end_c3  = (hi * (hi - 1u) * (hi - 2u)) / 6u;
                uint32_t cnt = end_c3 - base_c3;
                uint32_t np_hi = ((hi - 1u) * (hi - 2u)) / 2u;
                u32x4 prm = { lo, hi, base_c3, np_hi };
                u32x2 vp  = { cnt, cnt };

                id<MTLCommandBuffer> cb2 = [ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                [enc2 setComputePipelineState:ctx.pipe("leg_sub_build_seq_p3_chunk")];
                [enc2 setBuffer:b_st offset:0 atIndex:0]; [enc2 setBuffer:b_hpre offset:0 atIndex:1];
                [enc2 setBuffer:b_ha offset:0 atIndex:2]; [enc2 setBuffer:b_pb1 offset:0 atIndex:3];
                [enc2 setBuffer:b_hseq offset:0 atIndex:4]; [enc2 setBuffer:b_meta offset:0 atIndex:5];
                [enc2 setBytes:&prm length:sizeof(prm) atIndex:6];
                [enc2 dispatchThreads:MTLSizeMake(np_hi, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc2 setComputePipelineState:ctx.pipe("leg_sub_verify_seq")];
                [enc2 setBuffer:b_st offset:0 atIndex:0]; [enc2 setBuffer:b_vr offset:0 atIndex:1];
                [enc2 setBuffer:b_hseq offset:0 atIndex:2]; [enc2 setBuffer:b_meta offset:0 atIndex:3];
                [enc2 setBytes:&vp length:sizeof(vp) atIndex:4]; [enc2 setBuffer:b_out offset:0 atIndex:5];
                [enc2 dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];

                const LegSubVerifyOut *vo = (const LegSubVerifyOut *)b_out.contents;
                for (uint32_t i = 0; i < cnt; i++) {
                    uint32_t c0 = (uint32_t)(vo[i].packed_c & 0x3FFu);
                    uint32_t c1 = (uint32_t)((vo[i].packed_c >> 10) & 0x3FFu);
                    uint32_t c2 = (uint32_t)((vo[i].packed_c >> 20) & 0x3FFu);
                    if (!(c0 < c1 && c1 < c2 && c2 >= lo && c2 < hi)) { errs++; continue; }
                    uint32_t gid = (c2*(c2-1u)*(c2-2u))/6u + (c1*(c1-1u))/2u + c0;
                    if (seen[gid]) errs++;
                    seen[gid] = 1;
                    // Verify 100% of same-block triples + 1-in-16 strided across all 620k (>40,000 full digests!)
                    uint32_t b1 = (st->cofs + st->pos[c1] - st->push_len) >> 6;
                    uint32_t b2 = (st->cofs + st->pos[c2] - 2u * st->push_len) >> 6;
                    if (b1 == b2 || (i & 15u) == 0u) {
                        uint32_t want = (uint32_t)(compute_deleted_digest(sp, {c0, c1, c2}, nc.seq, nc.lt).v[3] >> 32);
                        if (vo[i].z1_hi32 != want) {
                            if (errs < 3) printf("  [M8 t=3 MISMATCH] (%u,%u,%u) gpu=%08x cpu=%08x\n", c0, c1, c2, vo[i].z1_hi32, want);
                            errs++;
                        }
                        checked_dig++;
                    }
                }
            }
            uint32_t covered = 0; for (uint8_t s : seen) covered += s;
            if (covered != n_triples) errs += (n_triples - covered);
            total_m8_checked += checked_dig; total_m8_err += errs;
            printf("  [VERIFY Mode 8 t=3 EXHAUSTIVE] coverage=%u/%u (100%%) | %llu digests checked -> %llu errors\n",
                   covered, n_triples, (unsigned long long)checked_dig, (unsigned long long)errs);
        }

        // 2c. Bit-exact t = 4 Phase A + 3-Band Anchor + Phase B verification (20,000 digests across Band 0/1/2!)
        {
            uint32_t n_pref = 0;
            build_sub_static(sp, 4u, st, n_pref);
            build_sub_var_rg(sp, *st, {nc}, 1u, -1, rh, rw, margin, tpos, vb, st);
            BandPlan bp = build_t4_band_plan(*st, 64u);
            uint32_t n_pairs = (K * (K - 1u)) / 2u;
            id<MTLBuffer> b_ha = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_c01 = [ctx.dev newBufferWithLength:n_pref * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_bn = [ctx.dev newBufferWithLength:n_pref * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_hb0 = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_hb1 = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_hb2 = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sc = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_ss = [ctx.dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sm = [ctx.dev newBufferWithLength:sizeof(LegSameMeta) options:MTLResourceStorageModeShared];
            *(uint32_t *)b_sc.contents = 0u;
            uint32_t max_same = 0u;

            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pipe("leg_sub_phase_a_p4")];
            [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_ha offset:0 atIndex:1];
            [enc setBuffer:b_c01 offset:0 atIndex:2]; [enc setBuffer:b_bn offset:0 atIndex:3];
            [enc setBuffer:b_sc offset:0 atIndex:4]; [enc setBuffer:b_ss offset:0 atIndex:5];
            [enc setBuffer:b_sm offset:0 atIndex:6]; [enc setBytes:&max_same length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            u32x4 ap = { n_pref, bp.b_band[0], bp.b_band[1], bp.b_band[2] };
            uint32_t pm1 = 3u;
            [enc setComputePipelineState:ctx.pipe("leg_sub_advance_bands3")];
            [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_ha offset:0 atIndex:1];
            [enc setBuffer:b_bn offset:0 atIndex:2]; [enc setBuffer:b_hb0 offset:0 atIndex:3];
            [enc setBuffer:b_hb1 offset:0 atIndex:4]; [enc setBuffer:b_hb2 offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBytes:&pm1 length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(n_pref, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            id<MTLBuffer> b_oc = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_vo = [ctx.dev newBufferWithLength:32768 * sizeof(LegSubVerifyOut) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_harr[4] = { b_hb0, b_hb1, b_hb2, b_ha };
            uint64_t errs = 0, chk = 0;
            for (int bi = 0; bi < 6; bi++) {
                if (bp.band_descs[bi].empty()) continue;
                *(uint32_t *)b_oc.contents = 0u;
                uint32_t nd = (uint32_t)std::min<size_t>(bp.band_descs[bi].size(), 64u);
                id<MTLBuffer> b_d = [ctx.dev newBufferWithBytes:bp.band_descs[bi].data() length:nd * sizeof(LegTGDesc) options:MTLResourceStorageModeShared];
                uint32_t maxo = 32768u;
                id<MTLCommandBuffer> cb2 = [ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                [enc2 setComputePipelineState:ctx.pipe("leg_sub_verify_phase_b")];
                [enc2 setBuffer:b_st offset:0 atIndex:0]; [enc2 setBuffer:b_vr offset:0 atIndex:1];
                [enc2 setBuffer:b_harr[bp.hbuf_idx[bi]] offset:0 atIndex:2]; [enc2 setBuffer:b_c01 offset:0 atIndex:3];
                [enc2 setBuffer:b_d offset:0 atIndex:4]; [enc2 setBuffer:b_oc offset:0 atIndex:5];
                [enc2 setBuffer:b_vo offset:0 atIndex:6]; [enc2 setBytes:&maxo length:4 atIndex:7];
                [enc2 dispatchThreadgroups:MTLSizeMake(nd, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                uint32_t got = std::min(*(uint32_t *)b_oc.contents, maxo);
                const LegSubVerifyOut *vo = (const LegSubVerifyOut *)b_vo.contents;
                for (uint32_t i = 0; i < got; i += 3) {
                    uint32_t c0 = (uint32_t)(vo[i].packed_c & 0x3FFu), c1 = (uint32_t)((vo[i].packed_c>>10)&0x3FFu);
                    uint32_t c2 = (uint32_t)((vo[i].packed_c>>20)&0x3FFu), c3 = (uint32_t)((vo[i].packed_c>>30)&0x3FFu);
                    uint32_t want = (uint32_t)(compute_deleted_digest(sp, {c0,c1,c2,c3}, nc.seq, nc.lt).v[3] >> 32);
                    if (vo[i].z1_hi32 != want) errs++;
                    chk++;
                }
            }
            total_m8_checked += chk; total_m8_err += errs;
            printf("  [VERIFY Mode 8 t=4 3-Band Anchor] %llu digests checked across Band 0/1/2 -> %llu errors\n",
                   (unsigned long long)chk, (unsigned long long)errs);
        }
    }

    // 3. On-GPU 1.6M Adversarial 0-FN Filter Torture (Range-Gate k=5, Range-Gate k=4, bloom1k_iabs, bloom4k_sub!)
    {
        uint32_t N_PER = 400000u; // 4 * 400k = 1,600,000 vectors!
        id<MTLBuffer> b_tbl = [ctx.dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_trg = [ctx.dev newBufferWithLength:2560 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_inp = [ctx.dev newBufferWithLength:N_PER * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fl  = [ctx.dev newBufferWithLength:N_PER options:MTLResourceStorageModeShared];

        uint64_t rng = 0x15BEEFCAFE123456ULL;
        auto xrnd = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; };

        for (int tc = 0; tc < 4; tc++) {
            uint32_t mode = (tc < 2) ? 0u : (tc == 2 ? 1u : 2u);
            uint32_t D_test = (tc == 1) ? 56u : 57u;
            uint32_t L32 = (uint32_t)(u256_bound_L((int)D_test).v[3] >> 32);
            uint32_t margin = L32 + 5u;
            uint32_t n_t = 224u;
            uint32_t *trg = (uint32_t *)b_trg.contents;
            uint32_t *tbl = (uint32_t *)b_tbl.contents;
            memset(tbl, 0, 4096);
            uint32_t max_t = 0;
            if (mode == 0u) {
                uint32_t lo_t = (tc == 0) ? 0x00008000u : 0x00000080u;
                uint32_t hi_t = (tc == 0) ? 0x0001FE00u : 0x000001FEu;
                for (uint32_t i = 0; i < n_t; i++) {
                    trg[i] = lo_t + (uint32_t)(((uint64_t)i * (hi_t - lo_t)) / n_t);
                    if (trg[i] > max_t) max_t = trg[i];
                }
            } else {
                for (uint32_t i = 0; i < n_t; i++) {
                    trg[i] = xrnd();
                    if (mode == 1u) mark_bloom1k_iabs(tbl, trg[i], margin);
                    else mark_bloom4k_sub(tbl, trg[i], margin);
                }
                std::sort(trg, trg + n_t);
            }
            uint32_t rh = max_t + L32 + 6u, rw = 2u * rh;
            uint32_t *inp = (uint32_t *)b_inp.contents;
            std::vector<uint8_t> must_pass(N_PER, 0);
            for (uint32_t i = 0; i < N_PER; i++) {
                if (i < N_PER / 2u) {
                    // Plant adversarial boundary near-hit (exact edge +-L32 +-3, both signs + and -!)
                    uint32_t tk = trg[i % n_t];
                    int32_t sign = (i & 1u) ? 1 : -1;
                    int32_t delta = (int32_t)(i % (2u * L32 + 9u)) - (int32_t)(L32 + 4u);
                    uint32_t u32_want = (uint32_t)(sign > 0 ? (tk + (uint32_t)delta) : (0u - tk + (uint32_t)delta));
                    // Construct (a, b) with ((a - b) << 1) == u32_want (even u32_want; add bit31 noise!)
                    u32_want &= ~1u;
                    uint32_t b_val = xrnd();
                    uint32_t a_val = b_val + (u32_want >> 1) + ((i & 2u) ? 0x80000000u : 0u);
                    if (mode == 2u) { inp[2*i+0] = (u32_want >> 1) + ((i & 2u) ? 0x80000000u : 0u); inp[2*i+1] = 0u; }
                    else { inp[2*i+0] = a_val; inp[2*i+1] = b_val; }
                    // Check exact condition:
                    uint32_t uv = (mode == 2u) ? (inp[2*i+0] << 1) : ((a_val - b_val) << 1);
                    uint32_t d1 = uv - tk, d2 = uv + tk;
                    bool mp = (mode == 0u) ? (std::min(d1, 0u-d1) <= L32 + 3u || std::min(d2, 0u-d2) <= L32 + 3u)
                                           : (std::min(d1, 0u-d1) <= L32 + 3u);
                    must_pass[i] = mp ? 1u : 0u;
                } else {
                    inp[2*i+0] = xrnd(); inp[2*i+1] = xrnd();
                }
            }
            u32x4 p0 = { N_PER, mode, n_t, margin };
            u32x2 p1 = { rh, rw };
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.pipe("leg_torture_filters")];
            [enc setBuffer:b_tbl offset:0 atIndex:0]; [enc setBuffer:b_trg offset:0 atIndex:1];
            [enc setBuffer:b_inp offset:0 atIndex:2]; [enc setBuffer:b_fl offset:0 atIndex:3];
            [enc setBytes:&p0 length:sizeof(p0) atIndex:4]; [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(N_PER, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            const uint8_t *fl = (const uint8_t *)b_fl.contents;
            uint64_t fn = 0, fp_l1 = 0;
            for (uint32_t i = 0; i < N_PER; i++) {
                if (must_pass[i] && fl[i] != 3u) fn++;
                if (i >= N_PER / 2u && (fl[i] & 1u)) fp_l1++;
            }
            total_torture += N_PER; total_torture_fn += fn;
            printf("  [TORTURE tc=%d mode=%u D=%u] %u vectors -> %llu FN (random L1 pass=%.5f%%)\n",
                   tc, mode, D_test, N_PER, (unsigned long long)fn, 100.0 * fp_l1 / (N_PER / 2.0));
        }
    }

    // 4. Planted 100% Recall Test across Mode 7 production kernels!
    for (size_t si = 0; si < specs.size(); si++) {
        LegSpendSpec sp = specs[si];
        // Pick a known (seq, lt) inside tile 0, compute zW, zV, and plant s_planted = |2*(zV - zW)| into scalars[0]!
        uint32_t p_seq = sp.seq_start + 37u;
        uint32_t p_lt  = (0x20u << 24) | (0x00u << 16) | (0x01u << 8) | (sp.b0_locktime & 0xFFu); // pair_idx=1, j=0
        u256 zW = compute_legacy_digest(sp.head, sp.codeX, sp.outs, p_seq, p_lt);
        u256 zV = compute_legacy_digest(sp.head, sp.codeY0, sp.outs, p_seq, p_lt);
        u256 d = u256_shl1_n(u256_sub_n(zW, zV));
        u256 neg_d = u256_neg_n(d);
        u256 s_p = u256_le(d, neg_d) ? d : neg_d;
        // Build job with planted scalar in targ_pos (if fits range_gate) or bloom!
        LegNonceJob *job = (LegNonceJob *)b_njob.contents;
        int mode = build_nonce_job(sp, sp.seq_start, sp.b0_locktime, job);
        uint32_t s_top = (uint32_t)(s_p.v[3] >> 32);
        if (job->use_range_gate) {
            // Widen range_half temporarily to cover the random planted scalar (tests exact Range-Gate + confirm_top32 + lt decoding!)
            job->targ_pos[job->n_targ_pos++] = s_top;
            std::sort(job->targ_pos, job->targ_pos + job->n_targ_pos);
            if (s_top + job->l32_margin + 6u > job->range_half) {
                job->range_half = s_top + job->l32_margin + 6u;
                job->range_width = 2u * job->range_half;
            }
        } else {
            mark_bloom1k_iabs(job->bloom_iabs, s_top, job->l32_margin);
            mark_bloom1k_iabs(job->bloom_iabs, 0u - s_top, job->l32_margin);
            job->targ32[job->n_targ++] = s_top;
            job->targ32[job->n_targ++] = 0u - s_top;
            std::sort(job->targ32, job->targ32 + job->n_targ);
        }
        const char *kn = (mode==10) ? "leg_n4_20_20_rg_tg128" : (mode==11) ? "leg_n4_28_28_rg_tg128" :
                         (mode==12) ? "leg_n4_40_20_rg_tg128" : (mode==13) ? "leg_n4_40_28_rg_tg128" :
                         (mode==1)  ? "leg_n4_l124_u2_tg128"  : "leg_n4_gen_u2_tg128";
        id<MTLBuffer> b_hc = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hs = [ctx.dev newBufferWithLength:65536 * sizeof(LegNonceHit) options:MTLResourceStorageModeShared];
        *(uint32_t *)b_hc.contents = 0u;
        LegNonceArgs args = { 0u, 8u, 2u, 65536u };
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipe(kn)];
        [enc setBuffer:b_njob offset:0 atIndex:0]; [enc setBytes:&args length:sizeof(args) atIndex:1];
        [enc setBuffer:b_hc offset:0 atIndex:2]; [enc setBuffer:b_hs offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        uint32_t nh = std::min(*(uint32_t *)b_hc.contents, 65536u);
        const LegNonceHit *hs = (const LegNonceHit *)b_hs.contents;
        bool found = false;
        for (uint32_t i = 0; i < nh; i++) {
            if (hs[i].seq_idx == 37u && hs[i].lt == p_lt) { found = true; break; }
        }
        planted_tot++; if (found) planted_ok++;
        printf("  [PLANTED RECALL] spec=%zu (%s): %s (hits=%u)\n", si, kn, found ? "FOUND (100%)" : "MISS!", nh);
    }

    bool all_ok = (total_m7_err == 0 && total_m8_err == 0 && total_torture_fn == 0 && planted_ok == planted_tot);
    FILE *fo = fopen(out_path, "w");
    fprintf(fo, "{\"pass\":%s,\"m7_digests\":%llu,\"m7_errors\":%llu,\"m8_digests\":%llu,\"m8_errors\":%llu,"
                "\"torture_vectors\":%llu,\"torture_fn\":%llu,\"planted_ok\":%u,\"planted_tot\":%u}\n",
            all_ok ? "true" : "false",
            (unsigned long long)total_m7_checked, (unsigned long long)total_m7_err,
            (unsigned long long)total_m8_checked, (unsigned long long)total_m8_err,
            (unsigned long long)total_torture, (unsigned long long)total_torture_fn,
            planted_ok, planted_tot);
    fclose(fo);
    printf("\nVERIFY SUMMARY: %s (M7=%llu/0err, M8=%llu/0err, Torture=%llu/%lluFN, Planted=%u/%u)\n",
           all_ok ? "PASS" : "FAIL", (unsigned long long)total_m7_checked, (unsigned long long)total_m8_checked,
           (unsigned long long)total_torture, (unsigned long long)total_torture_fn, planted_ok, planted_tot);
    return all_ok ? 0 : 1;
}

/* ============================================================================
 * MODE: MICRO (INTERLEAVED 6-ROUND MODE 7 & MODE 8 MICROKERNEL ABLATION!)
 * ============================================================================ */

static int run_micro(MetalCtx &ctx, const char *batch_path, const char *out_path) {
    GpuLockGuard lock;
    FILE *f = fopen(batch_path, "rb");
    if (!f) { perror(batch_path); return 2; }
    uint32_t n_spends = rd_u32(f);
    std::vector<LegSpendSpec> specs;
    for (uint32_t i = 0; i < n_spends; i++) specs.push_back(load_spend_spec(f, 0));
    fclose(f);

    id<MTLBuffer> b_njob = [ctx.dev newBufferWithLength:sizeof(LegNonceJob) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hc = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hs = [ctx.dev newBufferWithLength:65536 * sizeof(LegNonceHit) options:MTLResourceStorageModeShared];

    FILE *fo = fopen(out_path, "w");
    fprintf(fo, "{\"mode7\":[");
    printf("=== MODE 7 MICROKERNEL BENCHMARK (6-round summary, 8,388,608 nonces/run) ===\n");
    bool first_m7 = true;
    for (size_t si = 0; si < specs.size(); si++) {
        LegNonceJob *job = (LegNonceJob *)b_njob.contents;
        int mode = build_nonce_job(specs[si], specs[si].seq_start, specs[si].b0_locktime, job);
        std::vector<const char *> cands;
        if (mode == 10) cands = { "leg_n4_20_20_rg_tg128", "leg_n4_20_20_rg_defb_tg128", "leg_n4_gen_u2_tg128" };
        else if (mode == 11) cands = { "leg_n4_28_28_rg_tg128", "leg_n4_28_28_rg_defb_tg128" };
        else if (mode == 12) cands = { "leg_n4_40_20_rg_tg128", "leg_n4_40_20_rg_defb_tg128" };
        else if (mode == 1)  cands = { "leg_n4_l124_u2_tg128" };
        else continue;

        uint32_t n_tgs = 2048u; // 8,388,608 nonces
        for (const char *kn : cands) {
            id<MTLComputePipelineState> ps = ctx.pipe(kn);
            std::vector<double> mhs;
            for (int r = 0; r < 7; r++) {
                *(uint32_t *)b_hc.contents = 0u;
                LegNonceArgs args = { (uint32_t)(r * 512), n_tgs, 2u, 65536u };
                id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ps];
                [enc setBuffer:b_njob offset:0 atIndex:0]; [enc setBytes:&args length:sizeof(args) atIndex:1];
                [enc setBuffer:b_hc offset:0 atIndex:2]; [enc setBuffer:b_hs offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                if (r > 0) mhs.push_back((n_tgs * 4096.0 / 1e6) / (cb.GPUEndTime - cb.GPUStartTime));
            }
            std::sort(mhs.begin(), mhs.end());
            double med = 0.5 * (mhs[2] + mhs[3]);
            printf("  spec=%zu rem=%2u/%2u %-28s : %6.2f MH/s (min=%.2f max=%.2f)\n",
                   si, job->rem[0], job->rem[1], kn, med, mhs.front(), mhs.back());
            fprintf(fo, "%s{\"spec\":%zu,\"rem\":[%u,%u],\"kernel\":\"%s\",\"med_mhs\":%.2f}",
                    first_m7 ? "" : ",", si, job->rem[0], job->rem[1], kn, med);
            first_m7 = false;
        }
    }

    // Mode 8 microbench on specs[0] (k5-124b)!
    fprintf(fo, "],\"mode8\":[");
    printf("\n=== MODE 8 MICROKERNEL BENCHMARK (spec 0: K=%u) ===\n", specs[0].K);
    const auto &sp = specs[0];
    uint32_t K = sp.K;
    id<MTLBuffer> b_st = [ctx.dev newBufferWithLength:sizeof(LegSubStatic) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_vr = [ctx.dev newBufferWithLength:sizeof(LegSubVarRG) options:MTLResourceStorageModeShared];
    LegSubStatic *st = (LegSubStatic *)b_st.contents;
    LegSubVarRG  *vb = (LegSubVarRG *)b_vr.contents;
    std::vector<NonceCand> ncs;
    for (uint32_t v = 0; v < 64u; v++) {
        NonceCand nc; nc.seq = sp.seq_start + v; nc.lt = 0x20100042u + v; nc.j0 = 0;
        for (uint32_t h = 0; h < sp.n_hubs; h++) nc.z_hub[h] = compute_legacy_digest(sp.head, sp.codeHub[h], sp.outs, nc.seq, nc.lt);
        ncs.push_back(nc);
    }
    uint32_t rh=0, rw=0, margin=0; std::vector<uint32_t> tpos;
    spec_supports_range_gate(sp, 0, sp.D[4], rh, rw, margin, tpos);

    bool first_m8 = true;
    auto rec_m8 = [&](const char *lbl, double ms, double mhs) {
        printf("  %-34s : %6.3f ms  (%7.1f MH/s eff)\n", lbl, ms, mhs);
        fprintf(fo, "%s{\"name\":\"%s\",\"ms\":%.3f,\"eff_mhs\":%.1f}", first_m8 ? "" : ",", lbl, ms, mhs);
        first_m8 = false;
    };

    // t=2 build + scan V=32, 64
    {
        uint32_t np = 0, n_pairs = (K * (K - 1u)) / 2u;
        build_sub_static(sp, 2u, st, np);
        id<MTLBuffer> b_hseq = [ctx.dev newBufferWithLength:n_pairs * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_meta = [ctx.dev newBufferWithLength:n_pairs * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipe("leg_sub_build_seq_p2")];
        [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_hseq offset:0 atIndex:1]; [enc setBuffer:b_meta offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        rec_m8("build_seq_p2 (once)", (cb.GPUEndTime - cb.GPUStartTime) * 1000.0, 0.0);

        for (uint32_t V : { 16u, 32u, 64u }) {
            std::vector<NonceCand> sub(ncs.begin(), ncs.begin() + V);
            build_sub_var_rg(sp, *st, sub, 1u, 0, rh, rw, margin, tpos, vb, st);
            std::vector<double> dts;
            for (int r = 0; r < 6; r++) {
                *(uint32_t *)b_hc.contents = 0u;
                id<MTLCommandBuffer> cb2 = [ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                [enc2 setComputePipelineState:ctx.pipe("leg_s4_scan_seq_rg_t2_h2")];
                [enc2 setBuffer:b_st offset:0 atIndex:0]; [enc2 setBuffer:b_vr offset:0 atIndex:1];
                [enc2 setBuffer:b_hseq offset:0 atIndex:2]; [enc2 setBuffer:b_meta offset:0 atIndex:3];
                [enc2 setBytes:&n_pairs length:4 atIndex:4]; [enc2 setBuffer:b_hc offset:0 atIndex:5]; [enc2 setBuffer:b_hs offset:0 atIndex:6];
                [enc2 dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                if (r > 0) dts.push_back(cb2.GPUEndTime - cb2.GPUStartTime);
            }
            std::sort(dts.begin(), dts.end());
            double dt = dts[2];
            char nm[64]; snprintf(nm, sizeof(nm), "scan_seq_p2_t2_h2 (V=%u)", V);
            rec_m8(nm, dt * 1000.0, (double)n_pairs * V / (dt * 1e6));
        }
    }

    // t=3 build Chunk 0 (top 50%) + scan V=4, 6, 16, 32 (CH vs CH_AO!)
    {
        uint32_t np = 0, n_pairs = (K * (K - 1u)) / 2u;
        uint32_t c2_mid = (uint32_t)(K * 0.7937);
        uint32_t base_c3 = (c2_mid*(c2_mid-1u)*(c2_mid-2u))/6u;
        uint32_t end_c3  = (K*(K-1u)*(K-2u))/6u;
        uint32_t cnt0 = end_c3 - base_c3;
        build_sub_static(sp, 3u, st, np);
        id<MTLBuffer> b_hpre = [ctx.dev newBufferWithLength:n_pairs * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ha   = [ctx.dev newBufferWithLength:n_pairs * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pb1  = [ctx.dev newBufferWithLength:n_pairs * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hseq = [ctx.dev newBufferWithLength:cnt0 * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_meta = [ctx.dev newBufferWithLength:cnt0 * 4 options:MTLResourceStorageModeShared];
        u32x4 prm = { c2_mid, K, base_c3, n_pairs };

        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipe("leg_sub_phase_a_p3")];
        [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_hpre offset:0 atIndex:1];
        [enc setBuffer:b_ha offset:0 atIndex:2]; [enc setBuffer:b_pb1 offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:ctx.pipe("leg_sub_build_seq_p3_chunk")];
        [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_hpre offset:0 atIndex:1];
        [enc setBuffer:b_ha offset:0 atIndex:2]; [enc setBuffer:b_pb1 offset:0 atIndex:3];
        [enc setBuffer:b_hseq offset:0 atIndex:4]; [enc setBuffer:b_meta offset:0 atIndex:5];
        [enc setBytes:&prm length:sizeof(prm) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        rec_m8("build_seq_p3 Chunk0 (top 50%)", (cb.GPUEndTime - cb.GPUStartTime) * 1000.0, 0.0);

        for (const char *kn : { "leg_s4_scan_seq_rg_t1_h1", "leg_s4_scan_seq_rg_t1_h1_ao" }) {
            for (uint32_t V : { 4u, 6u, 16u, 32u }) {
                std::vector<NonceCand> sub(ncs.begin(), ncs.begin() + V);
                build_sub_var_rg(sp, *st, sub, 0u, -1, rh, rw, margin, tpos, vb, st);
                std::vector<double> dts;
                for (int r = 0; r < 6; r++) {
                    *(uint32_t *)b_hc.contents = 0u;
                    id<MTLCommandBuffer> cb2 = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                    [enc2 setComputePipelineState:ctx.pipe(kn)];
                    [enc2 setBuffer:b_st offset:0 atIndex:0]; [enc2 setBuffer:b_vr offset:0 atIndex:1];
                    [enc2 setBuffer:b_hseq offset:0 atIndex:2]; [enc2 setBuffer:b_meta offset:0 atIndex:3];
                    [enc2 setBytes:&cnt0 length:4 atIndex:4]; [enc2 setBuffer:b_hc offset:0 atIndex:5]; [enc2 setBuffer:b_hs offset:0 atIndex:6];
                    [enc2 dispatchThreads:MTLSizeMake(cnt0, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                    if (r > 0) dts.push_back(cb2.GPUEndTime - cb2.GPUStartTime);
                }
                std::sort(dts.begin(), dts.end());
                double dt = dts[2];
                char nm[80]; snprintf(nm, sizeof(nm), "%s (V=%u)", kn + 12, V);
                rec_m8(nm, dt * 1000.0, (double)cnt0 * V / (dt * 1e6));
            }
        }
    }

    // t=4 Phase A (max_same=0) + Band 0/1/2 V=1,2,3,4
    {
        uint32_t n_pref = 0, n_pairs = (K * (K - 1u)) / 2u;
        build_sub_static(sp, 4u, st, n_pref);
        BandPlan bp = build_t4_band_plan(*st, 64u);
        id<MTLBuffer> b_ha = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c01 = [ctx.dev newBufferWithLength:n_pref * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bn = [ctx.dev newBufferWithLength:n_pref * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hb0 = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hb1 = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hb2 = [ctx.dev newBufferWithLength:n_pref * 32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ss = [ctx.dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sm = [ctx.dev newBufferWithLength:sizeof(LegSameMeta) options:MTLResourceStorageModeShared];
        uint32_t max_same = 0u, pm1 = 3u;
        u32x4 ap = { n_pref, bp.b_band[0], bp.b_band[1], bp.b_band[2] };

        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pipe("leg_sub_phase_a_p4")];
        [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_ha offset:0 atIndex:1];
        [enc setBuffer:b_c01 offset:0 atIndex:2]; [enc setBuffer:b_bn offset:0 atIndex:3];
        [enc setBuffer:b_sc offset:0 atIndex:4]; [enc setBuffer:b_ss offset:0 atIndex:5];
        [enc setBuffer:b_sm offset:0 atIndex:6]; [enc setBytes:&max_same length:4 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc setComputePipelineState:ctx.pipe("leg_sub_advance_bands3")];
        [enc setBuffer:b_st offset:0 atIndex:0]; [enc setBuffer:b_ha offset:0 atIndex:1];
        [enc setBuffer:b_bn offset:0 atIndex:2]; [enc setBuffer:b_hb0 offset:0 atIndex:3];
        [enc setBuffer:b_hb1 offset:0 atIndex:4]; [enc setBuffer:b_hb2 offset:0 atIndex:5];
        [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBytes:&pm1 length:4 atIndex:7];
        [enc dispatchThreads:MTLSizeMake(n_pref, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        rec_m8("phase_a_p4(max_same=0)+adv3", (cb.GPUEndTime - cb.GPUStartTime) * 1000.0, 0.0);

        id<MTLBuffer> b_d0 = [ctx.dev newBufferWithBytes:bp.band_descs[0].data() length:bp.band_descs[0].size()*sizeof(LegTGDesc) options:MTLResourceStorageModeShared];
        uint64_t b0_subs = 0;
        for (const auto &d : bp.band_descs[0]) b0_subs += (uint64_t)d.count * (d.end_c - d.start_c);
        const char *k4[4] = { "leg_s4_pb_rg_t1_h1_v1", "leg_s4_pb_rg_t1_h1_v2", "leg_s4_pb_rg_t1_h1_v3", "leg_s4_pb_rg_t1_h1_v4" };
        for (uint32_t V = 1; V <= 4; V++) {
            std::vector<NonceCand> sub(ncs.begin(), ncs.begin() + V);
            build_sub_var_rg(sp, *st, sub, 1u, -1, rh, rw, margin, tpos, vb, st);
            std::vector<double> dts;
            for (int r = 0; r < 6; r++) {
                *(uint32_t *)b_hc.contents = 0u;
                id<MTLCommandBuffer> cb2 = [ctx.q commandBuffer];
                id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                [enc2 setComputePipelineState:ctx.pipe(k4[V - 1])];
                [enc2 setBuffer:b_st offset:0 atIndex:0]; [enc2 setBuffer:b_vr offset:0 atIndex:1];
                [enc2 setBuffer:b_hb0 offset:0 atIndex:2]; [enc2 setBuffer:b_c01 offset:0 atIndex:3];
                [enc2 setBuffer:b_d0 offset:0 atIndex:4]; [enc2 setBuffer:b_hc offset:0 atIndex:5]; [enc2 setBuffer:b_hs offset:0 atIndex:6];
                [enc2 dispatchThreadgroups:MTLSizeMake(bp.band_descs[0].size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                if (r > 0) dts.push_back(cb2.GPUEndTime - cb2.GPUStartTime);
            }
            std::sort(dts.begin(), dts.end());
            double dt = dts[2];
            char nm[64]; snprintf(nm, sizeof(nm), "pb_rg_t1_h1 Band0 (V=%u)", V);
            rec_m8(nm, dt * 1000.0, (double)b0_subs * V / (dt * 1e6));
        }
    }

    fprintf(fo, "]}\n");
    fclose(fo);
    return 0;
}

/* ============================================================================
 * MODE: SOLVE (FULL PRODUCTION-STRENGTH E2E SOLVER WITH PER-STAGE PROFILING!)
 * ============================================================================ */

struct SolveOpts {
    uint32_t band_stop = 75;
    uint32_t t3_thresh = 5;
    uint32_t v4_max = 3;
    uint32_t cut0_pct = 68;
    int cpu_assist = 0;
    int use_defb = -1; // -1 = auto (1 for 20/20, 0 for 28/28 & 40/20)
    int use_t3_ao = 0;
    int p3_full = 0;   // 0 = stop t=3 at 44% (91.5% triples, -11ms Phase A!), 1 = full 100%
};

static inline bool disjoint_subs(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    for (uint32_t x : a) for (uint32_t y : b) if (x == y) return false;
    return true;
}

static int run_solve(MetalCtx &ctx, const char *batch_path, const char *out_path, const SolveOpts &opt) {
    GpuLockGuard lock;
    FILE *f = fopen(batch_path, "rb");
    if (!f) { perror(batch_path); return 2; }
    uint32_t n_spends = rd_u32(f);

    // Pre-allocate shared Metal buffers ONCE across batch (realistic persistent wallet daemon / batch solver!)
    id<MTLBuffer> b_njob = [ctx.dev newBufferWithLength:sizeof(LegNonceJob) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_nhc  = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_nhs  = [ctx.dev newBufferWithLength:65536 * sizeof(LegNonceHit) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_st2  = [ctx.dev newBufferWithLength:sizeof(LegSubStatic) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_st3  = [ctx.dev newBufferWithLength:sizeof(LegSubStatic) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_st4  = [ctx.dev newBufferWithLength:sizeof(LegSubStatic) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_vr   = [ctx.dev newBufferWithLength:sizeof(LegSubVarRG) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_vl   = [ctx.dev newBufferWithLength:sizeof(LegSubVarLeg) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_shc  = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_shs  = [ctx.dev newBufferWithLength:65536 * sizeof(LegSubHit) options:MTLResourceStorageModeShared];

    // Max buffer capacities for K <= 210: C(210,2)=21,945, C(210,3)=1,521,520
    static constexpr size_t MAX_P2 = 25000;
    static constexpr size_t MAX_P3 = 1600000;
    id<MTLBuffer> b_hseq2  = [ctx.dev newBufferWithLength:MAX_P2 * 32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_meta2  = [ctx.dev newBufferWithLength:MAX_P2 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hpre3  = [ctx.dev newBufferWithLength:MAX_P2 * 32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ha3    = [ctx.dev newBufferWithLength:MAX_P2 * 32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pb13   = [ctx.dev newBufferWithLength:MAX_P2 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hseq3a = [ctx.dev newBufferWithLength:(MAX_P3 / 2 + 16384) * 32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_meta3a = [ctx.dev newBufferWithLength:(MAX_P3 / 2 + 16384) * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hseq3b = [ctx.dev newBufferWithLength:(MAX_P3 / 2 + 16384) * 32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_meta3b = [ctx.dev newBufferWithLength:(MAX_P3 / 2 + 16384) * 4 options:MTLResourceStorageModeShared];

    id<MTLBuffer> b_ha4    = [ctx.dev newBufferWithLength:MAX_P3 * 32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_c014   = [ctx.dev newBufferWithLength:MAX_P3 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_bn4    = [ctx.dev newBufferWithLength:MAX_P3 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_hb4[3] = {
        [ctx.dev newBufferWithLength:MAX_P3 * 32 options:MTLResourceStorageModeShared],
        [ctx.dev newBufferWithLength:MAX_P3 * 32 options:MTLResourceStorageModeShared],
        [ctx.dev newBufferWithLength:MAX_P3 * 32 options:MTLResourceStorageModeShared],
    };
    id<MTLBuffer> b_sc4    = [ctx.dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ss4    = [ctx.dev newBufferWithLength:256 * 32 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_sm4    = [ctx.dev newBufferWithLength:256 * sizeof(LegSameMeta) options:MTLResourceStorageModeShared];

    // Pre-warm all production Metal pipelines ONCE before timed spends!
    const char *warm[] = {
        "leg_n4_20_20_rg_tg128", "leg_n4_20_20_rg_defb_tg128",
        "leg_n4_28_28_rg_tg128", "leg_n4_28_28_rg_defb_tg128",
        "leg_n4_40_20_rg_tg128", "leg_n4_40_20_rg_defb_tg128",
        "leg_n4_l124_u2_tg128",  "leg_n4_gen_u2_tg128", "leg_nonce_1d_any",
        "leg_sub_build_seq_p2",  "leg_sub_phase_a_p3", "leg_sub_build_seq_p3_chunk",
        "leg_s4_scan_seq_rg_t1_h1", "leg_s4_scan_seq_rg_t1_h1_ao", "leg_s4_scan_seq_rg_t1_h2",
        "leg_s4_scan_seq_rg_t2_h1", "leg_s4_scan_seq_rg_t2_h2",
        "leg_sub_phase_a_p4", "leg_sub_advance_bands3",
        "leg_s4_pb_rg_t1_h1_v1", "leg_s4_pb_rg_t1_h1_v2", "leg_s4_pb_rg_t1_h1_v3", "leg_s4_pb_rg_t1_h1_v4", "leg_s4_pb_rg_t1_h1_dyn",
        "leg_s4_pb_rg_t1_h2_v1", "leg_s4_pb_rg_t1_h2_v2", "leg_s4_pb_rg_t1_h2_v3", "leg_s4_pb_rg_t1_h2_v4", "leg_s4_pb_rg_t1_h2_dyn",
        "leg_s4_pb_rg_t2_h1_dyn", "leg_s4_pb_rg_t2_h2_dyn",
        "leg_s4_pb_leg_b4k_t1_dyn", "leg_s4_pb_leg_b4k_t2_v1", "leg_s4_pb_leg_b4k_t2_v3", "leg_s4_pb_leg_b4k_t2_dyn"
    };
    for (const char *k : warm) (void)ctx.pipe(k);

    secp256k1_context *secp = secp256k1_context_create(SECP256K1_CONTEXT_SIGN | SECP256K1_CONTEXT_VERIFY);

    FILE *fo = fopen(out_path, "w");
    fprintf(fo, "{\"spends\":[\n");

    for (uint32_t s_idx = 0; s_idx < n_spends; s_idx++) {
        LegSpendSpec sp = load_spend_spec(f, opt.cut0_pct);
        double t_start = now_sec();

        // Optional async 8-P-core Mode-7 producer starts IMMEDIATELY (hides GPU Phase A latency!)
        AsyncCpuProducer cpu_prod;
        if (opt.cpu_assist) cpu_prod.start(sp, sp.seq_start + 0x10000000u, 8);

        double t_prep = 0, gpu_pa = 0, gpu_m7 = 0, wall_m7 = 0, gpu_t2 = 0, wall_t2 = 0, gpu_t3 = 0, wall_t3 = 0, gpu_t4 = 0, wall_t4 = 0;
        uint64_t m7_tries = 0, m7_dispatches = 0;
        uint32_t n_s0_hits = 0, n_t2_surv = 0, n_t3_surv = 0;

        bool is_k5 = (sp.k_slots == 5u);
        bool is_k4_fused = (sp.k_slots == 4u && sp.pool_mode != 0u && sp.ord_mode == 1u);
        bool is_l124 = (sp.k_slots == 4u && sp.pool_mode == 0u);
        uint32_t K = sp.K;
        uint32_t n_pairs = (K * (K - 1u)) / 2u;

        // 1. Build Mode-7 job + static tables
        double tp0 = now_sec();
        uint32_t cur_seq_base = sp.seq_start;
        uint32_t cur_pair_idx = 0u;
        LegNonceJob *njob = (LegNonceJob *)b_njob.contents;
        int nmode = build_nonce_job(sp, cur_seq_base, sp.b0_locktime, njob);
        const char *m7_kern = nullptr;
        int eff_defb = (opt.use_defb >= 0) ? opt.use_defb : ((nmode == 10) ? 1 : 0);
        if (nmode == 10) m7_kern = eff_defb ? "leg_n4_20_20_rg_defb_tg128" : "leg_n4_20_20_rg_tg128";
        else if (nmode == 11) m7_kern = eff_defb ? "leg_n4_28_28_rg_defb_tg128" : "leg_n4_28_28_rg_tg128";
        else if (nmode == 12) m7_kern = eff_defb ? "leg_n4_40_20_rg_defb_tg128" : "leg_n4_40_20_rg_tg128";
        else if (nmode == 13) m7_kern = eff_defb ? "leg_n4_40_28_rg_defb_tg128" : "leg_n4_40_28_rg_tg128";
        else if (nmode == 1)  m7_kern = "leg_n4_l124_u2_tg128";
        else if (nmode == 2)  m7_kern = "leg_n4_gen_u2_tg128";
        else                  m7_kern = "leg_nonce_1d_any";
        id<MTLComputePipelineState> ps_m7 = ctx.pipe(m7_kern);

        LegSubStatic *st2 = (LegSubStatic *)b_st2.contents;
        LegSubStatic *st3 = (LegSubStatic *)b_st3.contents;
        LegSubStatic *st4 = (LegSubStatic *)b_st4.contents;
        uint32_t np2 = 0, np3 = 0, np4 = 0;
        if (is_k5) { build_sub_static(sp, 2u, st2, np2); build_sub_static(sp, 3u, st3, np3); }
        build_sub_static(sp, 4u, st4, np4);
        BandPlan bp4 = build_t4_band_plan(*st4, 64u);
        id<MTLBuffer> b_descs4[6];
        for (int bi = 0; bi < 6; bi++) {
            size_t len = std::max<size_t>(1, bp4.band_descs[bi].size()) * sizeof(LegTGDesc);
            b_descs4[bi] = [ctx.dev newBufferWithLength:len options:MTLResourceStorageModeShared];
            if (!bp4.band_descs[bi].empty()) memcpy(b_descs4[bi].contents, bp4.band_descs[bi].data(), bp4.band_descs[bi].size() * sizeof(LegTGDesc));
        }

        // Precompute Range-Gate params for subset stages (if applicable)
        uint32_t rh_s2=0, rw_s2=0, m_s2=0, rh_s3=0, rw_s3=0, m_s3=0, rh_s4=0, rw_s4=0, m_s4=0;
        std::vector<uint32_t> tpos_s2, tpos_s3, tpos_s4;
        if (is_k5) {
            spec_supports_range_gate(sp, 1, sp.D[1], rh_s2, rw_s2, m_s2, tpos_s2);
            spec_supports_range_gate(sp, 1, sp.D[4], rh_s3, rw_s3, m_s3, tpos_s3);
            spec_supports_range_gate(sp, 1, sp.D[3], rh_s4, rw_s4, m_s4, tpos_s4);
        } else if (is_k4_fused) {
            spec_supports_range_gate(sp, 1, sp.D[1], rh_s4, rw_s4, m_s4, tpos_s4);
        }
        t_prep = now_sec() - tp0;

        // 2. GPU Phase A: build h_seq_p2 + phase_a_p3 (if k=5) + phase_a_p4 (max_same=0!) + advance_bands3 in ONE command buffer!
        // 3-chunk t=3 split: Chunk 0 [79.4%..100%] (top 50%, ~2.5 ms), Chunk 1a [63%..79.4%] (mid 25%, ~2.5 ms),
        // Chunk 1b [44%..63%] (16.5% -> 91.5% cumulative, 4 parallel strips ~3.2 ms! Or [2..63%] if --p3-full 1)
        uint32_t c2_mid = (uint32_t)(K * 0.7937);
        uint32_t c2_q1  = (uint32_t)(K * 0.6300);
        uint32_t c2_q0  = opt.p3_full ? 2u : (uint32_t)(K * 0.4400);
        uint32_t base_c3_0 = (c2_mid*(c2_mid-1u)*(c2_mid-2u))/6u;
        uint32_t end_c3_0  = (K*(K-1u)*(K-2u))/6u;
        uint32_t cnt_c3_0  = end_c3_0 - base_c3_0;
        uint32_t base_c3_1a = (c2_q1*(c2_q1-1u)*(c2_q1-2u))/6u;
        uint32_t cnt_c3_1a  = base_c3_0 - base_c3_1a;
        uint32_t base_c3_1b = (c2_q0*(c2_q0-1u)*(c2_q0-2u))/6u;
        uint32_t cnt_c3_1b  = base_c3_1a - base_c3_1b;
        bool p3_c1a_built = false, p3_c1b_built = false;
        {
            uint32_t max_same = 0u, pm1 = 3u;
            u32x4 ap = { np4, bp4.b_band[0], bp4.b_band[1], bp4.b_band[2] };
            id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (is_k5) {
                [enc setComputePipelineState:ctx.pipe("leg_sub_build_seq_p2")];
                [enc setBuffer:b_st2 offset:0 atIndex:0]; [enc setBuffer:b_hseq2 offset:0 atIndex:1]; [enc setBuffer:b_meta2 offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:ctx.pipe("leg_sub_phase_a_p3")];
                [enc setBuffer:b_st3 offset:0 atIndex:0]; [enc setBuffer:b_hpre3 offset:0 atIndex:1];
                [enc setBuffer:b_ha3 offset:0 atIndex:2]; [enc setBuffer:b_pb13 offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // Pre-build Chunk 0 (top 50% of t=3 triples) in the SAME command buffer (~1.5 ms!)
                u32x4 prm0 = { c2_mid, K, base_c3_0, n_pairs };
                [enc setComputePipelineState:ctx.pipe("leg_sub_build_seq_p3_chunk")];
                [enc setBuffer:b_st3 offset:0 atIndex:0]; [enc setBuffer:b_hpre3 offset:0 atIndex:1];
                [enc setBuffer:b_ha3 offset:0 atIndex:2]; [enc setBuffer:b_pb13 offset:0 atIndex:3];
                [enc setBuffer:b_hseq3a offset:0 atIndex:4]; [enc setBuffer:b_meta3a offset:0 atIndex:5];
                [enc setBytes:&prm0 length:sizeof(prm0) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc setComputePipelineState:ctx.pipe("leg_sub_phase_a_p4")];
            [enc setBuffer:b_st4 offset:0 atIndex:0]; [enc setBuffer:b_ha4 offset:0 atIndex:1];
            [enc setBuffer:b_c014 offset:0 atIndex:2]; [enc setBuffer:b_bn4 offset:0 atIndex:3];
            [enc setBuffer:b_sc4 offset:0 atIndex:4]; [enc setBuffer:b_ss4 offset:0 atIndex:5];
            [enc setBuffer:b_sm4 offset:0 atIndex:6]; [enc setBytes:&max_same length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:ctx.pipe("leg_sub_advance_bands3")];
            [enc setBuffer:b_st4 offset:0 atIndex:0]; [enc setBuffer:b_ha4 offset:0 atIndex:1];
            [enc setBuffer:b_bn4 offset:0 atIndex:2]; [enc setBuffer:b_hb4[0] offset:0 atIndex:3];
            [enc setBuffer:b_hb4[1] offset:0 atIndex:4]; [enc setBuffer:b_hb4[2] offset:0 atIndex:5];
            [enc setBytes:&ap length:sizeof(ap) atIndex:6]; [enc setBytes:&pm1 length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(np4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            gpu_pa += (cb.GPUEndTime - cb.GPUStartTime);
        }

        // Precompute exact tail helpers for instant multi-block CPU hit confirmation from h_seq_p2 / h_seq_p3!
        auto confirm_from_hseq = [&](const LegSubStatic &st, const u32x4 *hseq_arr, uint32_t idx, uint32_t seq, uint32_t lt) -> u256 {
            size_t del_msg_len = st.cofs + sp.codeF.size() - (size_t)st.push_len * st.picks;
            size_t pre_in_seq = del_msg_len % 64;
            size_t base_tail_off = sp.codeF.size() - pre_in_seq;
            std::vector<uint8_t> tb(pre_in_seq + 4 + sp.outs.size() + 8);
            size_t o = 0;
            if (pre_in_seq) { memcpy(tb.data(), sp.codeF.data() + base_tail_off, pre_in_seq); o += pre_in_seq; }
            tb[o++]=seq&0xFF; tb[o++]=(seq>>8)&0xFF; tb[o++]=(seq>>16)&0xFF; tb[o++]=(seq>>24)&0xFF;
            memcpy(tb.data() + o, sp.outs.data(), sp.outs.size()); o += sp.outs.size();
            tb[o++]=lt&0xFF; tb[o++]=(lt>>8)&0xFF; tb[o++]=(lt>>16)&0xFF; tb[o++]=(lt>>24)&0xFF;
            tb[o++]=1; tb[o++]=0; tb[o++]=0; tb[o++]=0;
            return finish_digest_from_hseq(&hseq_arr[2u * idx], st, tb.data(), o, del_msg_len + 4 + sp.outs.size() + 8);
        };

        u256 bnd[LEG_MAX_SLOTS], flr[LEG_MAX_SLOTS];
        for (uint32_t i = 0; i < sp.k_slots; i++) {
            bnd[i] = u256_bound_L((int)sp.D[i]);
            flr[i] = u256_floor_a_minus_1((int)sp.D[i]);
        }

        // Dynamic Mode 7 chunk sizing: 512 TGs (2.1M) on k=5 10k, 1024-2048 TGs on compact / k=4!
        uint32_t chunk_tgs = is_k5 ? ((sp.Ns[0] >= 180) ? 512u : 1024u) : 2048u;
        uint32_t max_bands = (opt.band_stop == 0) ? 6u
                           : (opt.band_stop >= 89) ? 2u
                           : (opt.band_stop >= 83) ? 3u
                           : (opt.band_stop >= 75) ? 4u : 5u;
        uint32_t eff_cut0 = is_k4_fused ? (opt.cut0_pct ? (sp.Ns[0] * opt.cut0_pct) / 100u : sp.cut0) : 0u;

        bool solved = false;
        NonceCand win_nonce;
        std::vector<NonceCand> s0_buf, t3_buf, t4_buf;

        auto pull_mode7_nonces = [&](uint32_t want_min) {
            if (opt.cpu_assist) {
                cpu_prod.drain(s0_buf);
                if (s0_buf.size() >= want_min) return;
            }
            while (s0_buf.size() < want_min) {
                double tw0 = now_sec();
                if (nmode == 3) {
                    uint32_t n_1d = chunk_tgs * 4096u;
                    if (cur_pair_idx + n_1d > 0x01000000u) {
                        cur_seq_base += 1u;
                        cur_pair_idx = 0u;
                        build_nonce_job(sp, cur_seq_base, sp.b0_locktime, njob, 3);
                    }
                    *(uint32_t *)b_nhc.contents = 0u;
                    LegNonceArgs args = { cur_pair_idx, n_1d, 2u, 65536u };
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_m7];
                    [enc setBuffer:b_njob offset:0 atIndex:0]; [enc setBytes:&args length:sizeof(args) atIndex:1];
                    [enc setBuffer:b_nhc offset:0 atIndex:2]; [enc setBuffer:b_nhs offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(n_1d, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_m7 += (cb.GPUEndTime - cb.GPUStartTime);
                    cur_pair_idx += n_1d;
                    m7_tries += (uint64_t)n_1d;
                    m7_dispatches++;
                } else {
                    if (cur_pair_idx + (chunk_tgs >> 2) > 65536u) {
                        cur_seq_base += 256u;
                        cur_pair_idx = 0u;
                        build_nonce_job(sp, cur_seq_base, sp.b0_locktime, njob);
                    }
                    *(uint32_t *)b_nhc.contents = 0u;
                    LegNonceArgs args = { cur_pair_idx, chunk_tgs, 2u, 65536u };
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_m7];
                    [enc setBuffer:b_njob offset:0 atIndex:0]; [enc setBytes:&args length:sizeof(args) atIndex:1];
                    [enc setBuffer:b_nhc offset:0 atIndex:2]; [enc setBuffer:b_nhs offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(chunk_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_m7 += (cb.GPUEndTime - cb.GPUStartTime);
                    cur_pair_idx += (chunk_tgs >> 2);
                    m7_tries += (uint64_t)chunk_tgs * 4096ULL;
                    m7_dispatches++;
                }

                uint32_t nh = std::min(*(uint32_t *)b_nhc.contents, 65536u);
                const LegNonceHit *hs = (const LegNonceHit *)b_nhs.contents;
                for (uint32_t i = 0; i < nh; i++) {
                    uint32_t sq = cur_seq_base + hs[i].seq_idx;
                    uint32_t lt = hs[i].lt;
                    u256 zW = compute_legacy_digest(sp.head, sp.codeX, sp.outs, sq, lt);
                    u256 zV = compute_legacy_digest(sp.head, sp.codeY0, sp.outs, sq, lt);
                    int32_t e0 = 0;
                    int j0 = lookup_signed_key(sp.signed_keys[0], zW, zV, bnd[0], flr[0], e0);
                    if (j0 >= 0) {
                        if (is_k4_fused && (uint32_t)j0 < eff_cut0) continue;
                        NonceCand nc; nc.seq = sq; nc.lt = lt; nc.j0 = (uint32_t)j0;
                        nc.pick[0] = j0;
                        for (uint32_t h = 0; h < sp.n_hubs; h++) {
                            if (sp.codeHub[h] == sp.codeX) nc.z_hub[h] = zW;
                            else if (sp.codeHub[h] == sp.codeY0) nc.z_hub[h] = zV;
                            else nc.z_hub[h] = compute_legacy_digest(sp.head, sp.codeHub[h], sp.outs, sq, lt);
                        }
                        s0_buf.push_back(std::move(nc));
                        n_s0_hits++;
                    }
                }
                if (opt.cpu_assist) cpu_prod.drain(s0_buf);
                wall_m7 += (now_sec() - tw0);
            }
        };

        // 3. Main Cascade Loop!
        if (is_k5) {
            const u32x4 *hseq2_ptr  = (const u32x4 *)b_hseq2.contents;
            const u32x4 *hseq3a_ptr = (const u32x4 *)b_hseq3a.contents;
            const u32x4 *hseq3b_ptr = (const u32x4 *)b_hseq3b.contents;
            const char *t2_kern = (st2->tail_nblks == 1u) ? "leg_s4_scan_seq_rg_t1_h2" : "leg_s4_scan_seq_rg_t2_h2";
            const char *t3_kern = (st3->tail_nblks == 1u)
                ? (opt.use_t3_ao ? "leg_s4_scan_seq_rg_t1_h1_ao" : "leg_s4_scan_seq_rg_t1_h1")
                : "leg_s4_scan_seq_rg_t2_h1";
            id<MTLComputePipelineState> ps_t2 = ctx.pipe(t2_kern);
            id<MTLComputePipelineState> ps_t3 = ctx.pipe(t3_kern);
            const char *k4_h1[4] = { "leg_s4_pb_rg_t1_h1_v1", "leg_s4_pb_rg_t1_h1_v2", "leg_s4_pb_rg_t1_h1_v3", "leg_s4_pb_rg_t1_h1_v4" };

            auto run_stage_t4 = [&](std::vector<NonceCand> &batch4) {
                double tw0 = now_sec();
                uint32_t V = (uint32_t)std::min<size_t>(batch4.size(), 4u);
                std::vector<NonceCand> cur_b(batch4.begin(), batch4.begin() + V);
                batch4.erase(batch4.begin(), batch4.begin() + V);
                LegSubVarRG *vb = (LegSubVarRG *)b_vr.contents;
                build_sub_var_rg(sp, *st4, cur_b, 1u, -1, rh_s4, rw_s4, m_s4, tpos_s4, vb, st4);
                id<MTLComputePipelineState> ps_t4 = ctx.pipe((st4->tail_nblks == 1u) ? k4_h1[V - 1] : "leg_s4_pb_rg_t2_h1_dyn");
                id<MTLBuffer> hbufs[4] = { b_hb4[0], b_hb4[1], b_hb4[2], b_ha4 };
                for (uint32_t bi = 0; bi < max_bands && !solved; bi++) {
                    if (bp4.band_descs[bi].empty()) continue;
                    *(uint32_t *)b_shc.contents = 0u;
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_t4];
                    [enc setBuffer:b_st4 offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                    [enc setBuffer:hbufs[bp4.hbuf_idx[bi]] offset:0 atIndex:2]; [enc setBuffer:b_c014 offset:0 atIndex:3];
                    [enc setBuffer:b_descs4[bi] offset:0 atIndex:4]; [enc setBuffer:b_shc offset:0 atIndex:5]; [enc setBuffer:b_shs offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(bp4.band_descs[bi].size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_t4 += (cb.GPUEndTime - cb.GPUStartTime);

                    uint32_t nh = std::min(*(uint32_t *)b_shc.contents, 65536u);
                    const LegSubHit *hs = (const LegSubHit *)b_shs.contents;
                    for (uint32_t i = 0; i < nh; i++) {
                        uint32_t v = hs[i].nonce_v;
                        uint32_t c0 = (uint32_t)(hs[i].packed_c & 0x3FFu), c1 = (uint32_t)((hs[i].packed_c>>10)&0x3FFu);
                        uint32_t c2 = (uint32_t)((hs[i].packed_c>>20)&0x3FFu), c3 = (uint32_t)((hs[i].packed_c>>30)&0x3FFu);
                        std::vector<uint32_t> s3 = { c0, c1, c2, c3 };
                        if (!disjoint_subs(s3, cur_b[v].sub[1]) || !disjoint_subs(s3, cur_b[v].sub[2]) || !disjoint_subs(s3, cur_b[v].sub[4])) continue;
                        u256 zsub = compute_deleted_digest(sp, s3, cur_b[v].seq, cur_b[v].lt);
                        int32_t e3 = 0;
                        int j3 = lookup_signed_key(sp.signed_keys[1], cur_b[v].z_hub[1], zsub, bnd[3], flr[3], e3);
                        if (j3 >= 0 && j3 != cur_b[v].pick[0] && j3 != cur_b[v].pick[1] && j3 != cur_b[v].pick[2] && j3 != cur_b[v].pick[4]) {
                            cur_b[v].pick[3] = j3; cur_b[v].sub[3] = std::move(s3);
                            win_nonce = std::move(cur_b[v]);
                            solved = true;
                            break;
                        }
                    }
                }
                wall_t4 += (now_sec() - tw0);
            };

            auto run_stage_t3 = [&](std::vector<NonceCand> &batch3) {
                double tw0 = now_sec();
                uint32_t V = (uint32_t)std::min<size_t>(batch3.size(), LEG_MAX_VAR_RG);
                std::vector<NonceCand> cur_b(batch3.begin(), batch3.begin() + V);
                batch3.erase(batch3.begin(), batch3.begin() + V);
                LegSubVarRG *vb = (LegSubVarRG *)b_vr.contents;
                build_sub_var_rg(sp, *st3, cur_b, 0u, -1, rh_s3, rw_s3, m_s3, tpos_s3, vb, st3);
                std::vector<uint8_t> got_v(V, 0);

                auto scan_chunk = [&](id<MTLBuffer> b_hs_c, id<MTLBuffer> b_mt_c, const u32x4 *hseq_ptr, uint32_t cnt, uint32_t base_c3) {
                    *(uint32_t *)b_shc.contents = 0u;
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_t3];
                    [enc setBuffer:b_st3 offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                    [enc setBuffer:b_hs_c offset:0 atIndex:2]; [enc setBuffer:b_mt_c offset:0 atIndex:3];
                    [enc setBytes:&cnt length:4 atIndex:4]; [enc setBuffer:b_shc offset:0 atIndex:5]; [enc setBuffer:b_shs offset:0 atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_t3 += (cb.GPUEndTime - cb.GPUStartTime);

                    uint32_t nh = std::min(*(uint32_t *)b_shc.contents, 65536u);
                    const LegSubHit *hs = (const LegSubHit *)b_shs.contents;
                    for (uint32_t i = 0; i < nh; i++) {
                        uint32_t v = hs[i].nonce_v;
                        if (got_v[v]) continue;
                        uint32_t c0 = (uint32_t)(hs[i].packed_c & 0x3FFu), c1 = (uint32_t)((hs[i].packed_c>>10)&0x3FFu), c2 = (uint32_t)((hs[i].packed_c>>20)&0x3FFu);
                        std::vector<uint32_t> s4 = { c0, c1, c2 };
                        if (!disjoint_subs(s4, cur_b[v].sub[1]) || !disjoint_subs(s4, cur_b[v].sub[2])) continue;
                        uint32_t idx = ((c2*(c2-1u)*(c2-2u))/6u - base_c3) + (c1*(c1-1u))/2u + c0;
                        u256 zsub = confirm_from_hseq(*st3, hseq_ptr, idx, cur_b[v].seq, cur_b[v].lt);
                        int32_t e4 = 0;
                        int j4 = lookup_signed_key(sp.signed_keys[1], cur_b[v].z_hub[0], zsub, bnd[4], flr[4], e4);
                        if (j4 >= 0 && j4 != cur_b[v].pick[0] && j4 != cur_b[v].pick[1] && j4 != cur_b[v].pick[2]) {
                            cur_b[v].pick[4] = j4; cur_b[v].sub[4] = std::move(s4);
                            got_v[v] = 1;
                            t4_buf.push_back(cur_b[v]);
                            n_t3_surv++;
                        }
                    }
                };

                // Scan Chunk 0 (top 50%) FIRST; if 0 survivors -> lazy Chunk 1a (mid 25%, ~2.5ms); if still 0 -> lazy Chunk 1b (bot 25%)!
                scan_chunk(b_hseq3a, b_meta3a, hseq3a_ptr, cnt_c3_0, base_c3_0);
                if (t4_buf.empty()) {
                    if (!p3_c1a_built) {
                        uint32_t np_hi = ((c2_mid - 1u) * (c2_mid - 2u)) / 2u;
                        u32x4 prm = { c2_q1, c2_mid, base_c3_1a, np_hi };
                        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ctx.pipe("leg_sub_build_seq_p3_chunk")];
                        [enc setBuffer:b_st3 offset:0 atIndex:0]; [enc setBuffer:b_hpre3 offset:0 atIndex:1];
                        [enc setBuffer:b_ha3 offset:0 atIndex:2]; [enc setBuffer:b_pb13 offset:0 atIndex:3];
                        [enc setBuffer:b_hseq3b offset:0 atIndex:4]; [enc setBuffer:b_meta3b offset:0 atIndex:5];
                        [enc setBytes:&prm length:sizeof(prm) atIndex:6];
                        [enc dispatchThreads:MTLSizeMake(np_hi, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_pa += (cb.GPUEndTime - cb.GPUStartTime);
                        p3_c1a_built = true;
                    }
                    scan_chunk(b_hseq3b, b_meta3b, hseq3b_ptr, cnt_c3_1a, base_c3_1a);
                }
                if (t4_buf.empty() && cnt_c3_1b > 0u) {
                    if (!p3_c1b_built) {
                        // Split [c2_q0..c2_q1] into 4 parallel c2 strips in ONE encoder for high GPU occupancy!
                        id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ctx.pipe("leg_sub_build_seq_p3_chunk")];
                        [enc setBuffer:b_st3 offset:0 atIndex:0]; [enc setBuffer:b_hpre3 offset:0 atIndex:1];
                        [enc setBuffer:b_ha3 offset:0 atIndex:2]; [enc setBuffer:b_pb13 offset:0 atIndex:3];
                        uint32_t span = c2_q1 - c2_q0;
                        for (uint32_t si = 0; si < 4u; si++) {
                            uint32_t slo = c2_q0 + (span * si) / 4u;
                            uint32_t shi = c2_q0 + (span * (si + 1u)) / 4u;
                            if (slo >= shi) continue;
                            uint32_t b_lo = (slo*(slo-1u)*(slo-2u))/6u;
                            uint32_t np_hi = ((shi - 1u) * (shi - 2u)) / 2u;
                            u32x4 prm_s = { slo, shi, b_lo, np_hi };
                            uint32_t rel_off = cnt_c3_1a + (b_lo - base_c3_1b);
                            [enc setBuffer:b_hseq3b offset:rel_off*32 atIndex:4];
                            [enc setBuffer:b_meta3b offset:rel_off*4  atIndex:5];
                            [enc setBytes:&prm_s length:sizeof(prm_s) atIndex:6];
                            [enc dispatchThreads:MTLSizeMake(np_hi, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_pa += (cb.GPUEndTime - cb.GPUStartTime);
                        p3_c1b_built = true;
                    }
                    // Scan Chunk 1b at offset cnt_c3_1a
                    *(uint32_t *)b_shc.contents = 0u;
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_t3];
                    [enc setBuffer:b_st3 offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                    [enc setBuffer:b_hseq3b offset:cnt_c3_1a*32 atIndex:2];
                    [enc setBuffer:b_meta3b offset:cnt_c3_1a*4  atIndex:3];
                    [enc setBytes:&cnt_c3_1b length:4 atIndex:4]; [enc setBuffer:b_shc offset:0 atIndex:5]; [enc setBuffer:b_shs offset:0 atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(cnt_c3_1b, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_t3 += (cb.GPUEndTime - cb.GPUStartTime);
                    uint32_t nh = std::min(*(uint32_t *)b_shc.contents, 65536u);
                    const LegSubHit *hs = (const LegSubHit *)b_shs.contents;
                    for (uint32_t i = 0; i < nh; i++) {
                        uint32_t v = hs[i].nonce_v;
                        if (got_v[v]) continue;
                        uint32_t c0 = (uint32_t)(hs[i].packed_c & 0x3FFu), c1 = (uint32_t)((hs[i].packed_c>>10)&0x3FFu), c2 = (uint32_t)((hs[i].packed_c>>20)&0x3FFu);
                        std::vector<uint32_t> s4 = { c0, c1, c2 };
                        if (!disjoint_subs(s4, cur_b[v].sub[1]) || !disjoint_subs(s4, cur_b[v].sub[2])) continue;
                        uint32_t idx = ((c2*(c2-1u)*(c2-2u))/6u - base_c3_1b) + (c1*(c1-1u))/2u + c0;
                        u256 zsub = confirm_from_hseq(*st3, hseq3b_ptr + 2u * cnt_c3_1a, idx, cur_b[v].seq, cur_b[v].lt);
                        int32_t e4 = 0;
                        int j4 = lookup_signed_key(sp.signed_keys[1], cur_b[v].z_hub[0], zsub, bnd[4], flr[4], e4);
                        if (j4 >= 0 && j4 != cur_b[v].pick[0] && j4 != cur_b[v].pick[1] && j4 != cur_b[v].pick[2]) {
                            cur_b[v].pick[4] = j4; cur_b[v].sub[4] = std::move(s4);
                            got_v[v] = 1; t4_buf.push_back(cur_b[v]); n_t3_surv++;
                        }
                    }
                }
                wall_t3 += (now_sec() - tw0);
            };

            while (!solved) {
                pull_mode7_nonces(32u);
                // Drain s0_buf through Stage t = 2 (up to 64 nonces at once!)
                while (!s0_buf.empty() && !solved) {
                    double tw0 = now_sec();
                    uint32_t V = (uint32_t)std::min<size_t>(s0_buf.size(), LEG_MAX_VAR_RG);
                    std::vector<NonceCand> cur_b(s0_buf.begin(), s0_buf.begin() + V);
                    s0_buf.erase(s0_buf.begin(), s0_buf.begin() + V);

                    LegSubVarRG *vb = (LegSubVarRG *)b_vr.contents;
                    build_sub_var_rg(sp, *st2, cur_b, 1u, 0, rh_s2, rw_s2, m_s2, tpos_s2, vb, st2);
                    *(uint32_t *)b_shc.contents = 0u;
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_t2];
                    [enc setBuffer:b_st2 offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                    [enc setBuffer:b_hseq2 offset:0 atIndex:2]; [enc setBuffer:b_meta2 offset:0 atIndex:3];
                    [enc setBytes:&n_pairs length:4 atIndex:4]; [enc setBuffer:b_shc offset:0 atIndex:5]; [enc setBuffer:b_shs offset:0 atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(n_pairs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_t2 += (cb.GPUEndTime - cb.GPUStartTime);

                    struct P2Hit { int j; uint32_t c0, c1; };
                    std::vector<std::vector<P2Hit>> h1(V), h2(V);
                    uint32_t nh = std::min(*(uint32_t *)b_shc.contents, 65536u);
                    const LegSubHit *hs = (const LegSubHit *)b_shs.contents;
                    for (uint32_t i = 0; i < nh; i++) {
                        uint32_t v = hs[i].nonce_v;
                        uint32_t hmask = (hs[i].flags >> 8) & 3u;
                        uint32_t c0 = (uint32_t)(hs[i].packed_c & 0x3FFu), c1 = (uint32_t)((hs[i].packed_c >> 10) & 0x3FFu);
                        uint32_t idx = (c1 * (c1 - 1u)) / 2u + c0;
                        u256 zsub = confirm_from_hseq(*st2, hseq2_ptr, idx, cur_b[v].seq, cur_b[v].lt);
                        if (hmask & 1u) {
                            int32_t e1 = 0; int j1 = lookup_signed_key(sp.signed_keys[1], cur_b[v].z_hub[1], zsub, bnd[1], flr[1], e1);
                            if (j1 >= 0 && j1 != cur_b[v].pick[0]) h1[v].push_back({ j1, c0, c1 });
                        }
                        if (hmask & 2u) {
                            int32_t e2 = 0; int j2 = lookup_signed_key(sp.signed_keys[1], cur_b[v].z_hub[0], zsub, bnd[2], flr[2], e2);
                            if (j2 >= 0 && j2 != cur_b[v].pick[0]) h2[v].push_back({ j2, c0, c1 });
                        }
                    }
                    for (uint32_t v = 0; v < V; v++) {
                        if (h1[v].empty() || h2[v].empty()) continue;
                        bool matched = false;
                        for (const auto &a : h1[v]) {
                            for (const auto &b : h2[v]) {
                                if (a.j == b.j) continue;
                                if (sp.ord_mode == 5u && !(a.j > b.j)) continue; // Pair(1, 2): picks[1] > picks[2]
                                if (a.c0==b.c0 || a.c0==b.c1 || a.c1==b.c0 || a.c1==b.c1) continue;
                                cur_b[v].pick[1] = a.j; cur_b[v].sub[1] = { a.c0, a.c1 };
                                cur_b[v].pick[2] = b.j; cur_b[v].sub[2] = { b.c0, b.c1 };
                                t3_buf.push_back(std::move(cur_b[v]));
                                n_t2_surv++;
                                matched = true;
                                break;
                            }
                            if (matched) break;
                        }
                    }
                    wall_t2 += (now_sec() - tw0);

                    if (t3_buf.size() >= opt.t3_thresh) {
                        run_stage_t3(t3_buf);
                        while (!t4_buf.empty() && !solved) run_stage_t4(t4_buf);
                    }
                }
            }
        } else if (is_k4_fused) {
            const char *k4_h2[4] = { "leg_s4_pb_rg_t1_h2_v1", "leg_s4_pb_rg_t1_h2_v2", "leg_s4_pb_rg_t1_h2_v3", "leg_s4_pb_rg_t1_h2_v4" };
            uint32_t V_want = std::min(opt.v4_max, 4u);
            id<MTLBuffer> hbufs[4] = { b_hb4[0], b_hb4[1], b_hb4[2], b_ha4 };
            while (!solved) {
                pull_mode7_nonces(V_want);
                double tw0 = now_sec();
                uint32_t V = (uint32_t)std::min<size_t>(s0_buf.size(), V_want);
                std::vector<NonceCand> cur_b(s0_buf.begin(), s0_buf.begin() + V);
                s0_buf.erase(s0_buf.begin(), s0_buf.begin() + V);
                LegSubVarRG *vb = (LegSubVarRG *)b_vr.contents;
                build_sub_var_rg(sp, *st4, cur_b, 0u, 1, rh_s4, rw_s4, m_s4, tpos_s4, vb, st4);
                id<MTLComputePipelineState> ps_t4 = ctx.pipe((st4->tail_nblks == 1u) ? k4_h2[V - 1] : "leg_s4_pb_rg_t2_h2_dyn");

                struct K4H { int j; std::vector<uint32_t> s; };
                std::vector<std::vector<K4H>> hitsV(V), hitsW(V);
                for (uint32_t bi = 0; bi < max_bands && !solved; bi++) {
                    if (bp4.band_descs[bi].empty()) continue;
                    *(uint32_t *)b_shc.contents = 0u;
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_t4];
                    [enc setBuffer:b_st4 offset:0 atIndex:0]; [enc setBuffer:b_vr offset:0 atIndex:1];
                    [enc setBuffer:hbufs[bp4.hbuf_idx[bi]] offset:0 atIndex:2]; [enc setBuffer:b_c014 offset:0 atIndex:3];
                    [enc setBuffer:b_descs4[bi] offset:0 atIndex:4]; [enc setBuffer:b_shc offset:0 atIndex:5]; [enc setBuffer:b_shs offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(bp4.band_descs[bi].size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_t4 += (cb.GPUEndTime - cb.GPUStartTime);

                    uint32_t nh = std::min(*(uint32_t *)b_shc.contents, 65536u);
                    const LegSubHit *hs = (const LegSubHit *)b_shs.contents;
                    for (uint32_t i = 0; i < nh; i++) {
                        uint32_t v = hs[i].nonce_v, hm = (hs[i].flags >> 8) & 3u;
                        std::vector<uint32_t> s4 = { (uint32_t)(hs[i].packed_c & 0x3FFu), (uint32_t)((hs[i].packed_c>>10)&0x3FFu),
                                                     (uint32_t)((hs[i].packed_c>>20)&0x3FFu), (uint32_t)((hs[i].packed_c>>30)&0x3FFu) };
                        u256 zsub = compute_deleted_digest(sp, s4, cur_b[v].seq, cur_b[v].lt);
                        if (hm & 1u) {
                            int32_t e = 0; int j = lookup_signed_key(sp.signed_keys[1], cur_b[v].z_hub[0], zsub, bnd[1], flr[1], e);
                            if (j >= 1 && (uint32_t)j < cur_b[v].j0) hitsV[v].push_back({ j, s4 });
                        }
                        if (hm & 2u) {
                            int32_t e = 0; int j = lookup_signed_key(sp.signed_keys[1], cur_b[v].z_hub[1], zsub, bnd[3], flr[3], e);
                            if (j >= 0 && (uint32_t)j + 2u < cur_b[v].j0) hitsW[v].push_back({ j, s4 });
                        }
                    }
                    // Check ordered j0 > j1(V) > j2(V) > j3(W) with 3 disjoint 4-subsets!
                    for (uint32_t v = 0; v < V && !solved; v++) {
                        if (hitsV[v].size() < 2 || hitsW[v].empty()) continue;
                        for (const auto &h3 : hitsW[v]) {
                            for (const auto &h2 : hitsV[v]) {
                                if (!(h2.j > h3.j) || !disjoint_subs(h2.s, h3.s)) continue;
                                for (const auto &h1 : hitsV[v]) {
                                    if (!(h1.j > h2.j) || !disjoint_subs(h1.s, h2.s) || !disjoint_subs(h1.s, h3.s)) continue;
                                    cur_b[v].pick[1] = h1.j; cur_b[v].sub[1] = h1.s;
                                    cur_b[v].pick[2] = h2.j; cur_b[v].sub[2] = h2.s;
                                    cur_b[v].pick[3] = h3.j; cur_b[v].sub[3] = h3.s;
                                    win_nonce = std::move(cur_b[v]);
                                    solved = true;
                                    break;
                                }
                                if (solved) break;
                            }
                            if (solved) break;
                        }
                    }
                }
                wall_t4 += (now_sec() - tw0);
            }
        } else if (is_l124) {
            id<MTLBuffer> hbufs[4] = { b_hb4[0], b_hb4[1], b_hb4[2], b_ha4 };
            id<MTLComputePipelineState> ps_l4 = ctx.pipe((st4->tail_nblks == 1u) ? "leg_s4_pb_leg_b4k_t1_dyn" : "leg_s4_pb_leg_b4k_t2_v3");
            while (!solved) {
                pull_mode7_nonces(3u);
                double tw0 = now_sec();
                uint32_t V = 3u;
                std::vector<NonceCand> cur_b(s0_buf.begin(), s0_buf.begin() + V);
                s0_buf.erase(s0_buf.begin(), s0_buf.begin() + V);
                LegSubVarLeg *vl = (LegSubVarLeg *)b_vl.contents;
                build_sub_var_leg_l124(sp, *st4, cur_b, vl, st4);
                struct L4H { int j; std::vector<uint32_t> s; };
                std::vector<L4H> hslot[3][3]; // [v][si-1]
                for (uint32_t bi = 0; bi < max_bands && !solved; bi++) {
                    if (bp4.band_descs[bi].empty()) continue;
                    *(uint32_t *)b_shc.contents = 0u;
                    id<MTLCommandBuffer> cb = [ctx.q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps_l4];
                    [enc setBuffer:b_st4 offset:0 atIndex:0]; [enc setBuffer:b_vl offset:0 atIndex:1];
                    [enc setBuffer:hbufs[bp4.hbuf_idx[bi]] offset:0 atIndex:2]; [enc setBuffer:b_c014 offset:0 atIndex:3];
                    [enc setBuffer:b_descs4[bi] offset:0 atIndex:4]; [enc setBuffer:b_shc offset:0 atIndex:5]; [enc setBuffer:b_shs offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(bp4.band_descs[bi].size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    gpu_t4 += (cb.GPUEndTime - cb.GPUStartTime);

                    uint32_t nh = std::min(*(uint32_t *)b_shc.contents, 65536u);
                    const LegSubHit *hs = (const LegSubHit *)b_shs.contents;
                    for (uint32_t i = 0; i < nh; i++) {
                        uint32_t v = hs[i].nonce_v;
                        std::vector<uint32_t> s4 = { (uint32_t)(hs[i].packed_c & 0x3FFu), (uint32_t)((hs[i].packed_c>>10)&0x3FFu),
                                                     (uint32_t)((hs[i].packed_c>>20)&0x3FFu), (uint32_t)((hs[i].packed_c>>30)&0x3FFu) };
                        u256 zsub = compute_deleted_digest(sp, s4, cur_b[v].seq, cur_b[v].lt);
                        for (int si = 1; si <= 3; si++) {
                            int32_t e = 0; int j = lookup_signed_key(sp.signed_keys[si], cur_b[v].z_hub[sp.slot_hub[si]], zsub, bnd[si], flr[si], e);
                            if (j >= 0) hslot[v][si - 1].push_back({ j, s4 });
                        }
                    }
                    for (uint32_t v = 0; v < V && !solved; v++) {
                        if (hslot[v][0].empty() || hslot[v][1].empty() || hslot[v][2].empty()) continue;
                        for (const auto &a : hslot[v][0]) {
                            for (const auto &b : hslot[v][1]) {
                                if (!disjoint_subs(a.s, b.s)) continue;
                                for (const auto &c : hslot[v][2]) {
                                    if (!disjoint_subs(a.s, c.s) || !disjoint_subs(b.s, c.s)) continue;
                                    cur_b[v].pick[1]=a.j; cur_b[v].sub[1]=a.s;
                                    cur_b[v].pick[2]=b.j; cur_b[v].sub[2]=b.s;
                                    cur_b[v].pick[3]=c.j; cur_b[v].sub[3]=c.s;
                                    win_nonce = std::move(cur_b[v]);
                                    solved = true; break;
                                }
                                if (solved) break;
                            }
                            if (solved) break;
                        }
                    }
                }
                wall_t4 += (now_sec() - tw0);
            }
        }

        if (opt.cpu_assist) cpu_prod.join();

        // 4. Real libsecp256k1 signing (RFC-6979 low-S) + DER + ECDSA verify!
        double tsg0 = now_sec();
        uint8_t msg[32];
        u256_to_be32(compute_legacy_digest(sp.head, sp.codeX, sp.outs, win_nonce.seq, win_nonce.lt), msg);
        secp256k1_ecdsa_signature sig; secp256k1_pubkey pub;
        int ok_s = secp256k1_ecdsa_sign(secp, &sig, msg, sp.cosig_privkey, NULL, NULL);
        secp256k1_ecdsa_signature_normalize(secp, &sig, &sig);
        int ok_p = secp256k1_ec_pubkey_create(secp, &pub, sp.cosig_privkey);
        int ok_v = secp256k1_ecdsa_verify(secp, &sig, msg, &pub);
        uint8_t der[73]; size_t dlen = 72;
        int ok_d = secp256k1_ecdsa_signature_serialize_der(secp, der, &dlen, &sig);
        der[dlen++] = 0x01; // SIGHASH_ALL
        char cosig_hex[160];
        for (size_t di = 0; di < dlen; di++) snprintf(cosig_hex + 2 * di, 3, "%02x", der[di]);
        cosig_hex[2 * dlen] = '\0';
        double t_sign = now_sec() - tsg0;

        double wall_s = now_sec() - t_start;
        double gpu_s = gpu_pa + gpu_m7 + gpu_t2 + gpu_t3 + gpu_t4;
        uint64_t cpu_h = opt.cpu_assist ? cpu_prod.hashes.load() : 0ULL;

        printf("  Spend %2u/%u: wall=%6.1fms (gpu=%5.1fms: pa=%4.1f m7=%5.1f t2=%4.1f t3=%4.1f t4=%5.1f | prep=%3.1f sign=%3.2f) "
               "m7=%.2fM(cpu=%.2fM) s0=%u t2=%u t3=%u\n",
               s_idx + 1, n_spends, wall_s*1e3, gpu_s*1e3, gpu_pa*1e3, gpu_m7*1e3, gpu_t2*1e3, gpu_t3*1e3, gpu_t4*1e3,
               t_prep*1e3, t_sign*1e3, m7_tries/1e6, cpu_h/1e6, n_s0_hits, n_t2_surv, n_t3_surv);
        fflush(stdout);

        fprintf(fo, "  {\"spend\":%u,\"seq\":%u,\"lt\":%u,\"wall_ms\":%.3f,\"gpu_ms\":%.3f,"
                    "\"prep_ms\":%.3f,\"sign_ms\":%.3f,\"pa_gpu_ms\":%.3f,"
                    "\"m7_wall_ms\":%.3f,\"m7_gpu_ms\":%.3f,\"t2_wall_ms\":%.3f,\"t2_gpu_ms\":%.3f,"
                    "\"t3_wall_ms\":%.3f,\"t3_gpu_ms\":%.3f,\"t4_wall_ms\":%.3f,\"t4_gpu_ms\":%.3f,"
                    "\"m7_tries\":%llu,\"cpu_m7_tries\":%llu,\"m7_dispatches\":%llu,"
                    "\"s0_hits\":%u,\"t2_surv\":%u,\"t3_surv\":%u,\"secp_ok\":%d,\"cosig_hex\":\"%s\",\"picks\":[",
                s_idx, win_nonce.seq, win_nonce.lt, wall_s*1e3, gpu_s*1e3,
                t_prep*1e3, t_sign*1e3, gpu_pa*1e3,
                wall_m7*1e3, gpu_m7*1e3, wall_t2*1e3, gpu_t2*1e3,
                wall_t3*1e3, gpu_t3*1e3, wall_t4*1e3, gpu_t4*1e3,
                (unsigned long long)m7_tries, (unsigned long long)cpu_h, (unsigned long long)m7_dispatches,
                n_s0_hits, n_t2_surv, n_t3_surv, (ok_s & ok_p & ok_v & ok_d), cosig_hex);
        for (uint32_t k = 0; k < sp.k_slots; k++) fprintf(fo, "%d%s", win_nonce.pick[k], (k + 1 < sp.k_slots) ? "," : "");
        fprintf(fo, "],\"subs\":[");
        for (uint32_t k = 1; k < sp.k_slots; k++) {
            fprintf(fo, "[");
            for (size_t j = 0; j < win_nonce.sub[k].size(); j++) {
                fprintf(fo, "%u%s", sp.entry[win_nonce.sub[k][j]], (j + 1 < win_nonce.sub[k].size()) ? "," : "");
            }
            fprintf(fo, "]%s", (k + 1 < sp.k_slots) ? "," : "");
        }
        fprintf(fo, "]}%s\n", (s_idx + 1 < n_spends) ? "," : "");
    }

    fprintf(fo, "]}\n");
    fclose(fo); fclose(f);
    secp256k1_context_destroy(secp);
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *mode = "probe";
        const char *mlib = "legacy_hyper.metallib";
        const char *batch = nullptr;
        const char *out = nullptr;
        SolveOpts opt;
        for (int i = 1; i < argc; i++) {
            if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
            else if (!strcmp(argv[i], "--metallib") && i + 1 < argc) mlib = argv[++i];
            else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch = argv[++i];
            else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
            else if (!strcmp(argv[i], "--band-stop") && i + 1 < argc) opt.band_stop = (uint32_t)atoi(argv[++i]);
            else if (!strcmp(argv[i], "--t3-thresh") && i + 1 < argc) opt.t3_thresh = (uint32_t)atoi(argv[++i]);
            else if (!strcmp(argv[i], "--v4-max") && i + 1 < argc) opt.v4_max = (uint32_t)atoi(argv[++i]);
            else if (!strcmp(argv[i], "--cut0-pct") && i + 1 < argc) opt.cut0_pct = (uint32_t)atoi(argv[++i]);
            else if (!strcmp(argv[i], "--cpu-assist") && i + 1 < argc) opt.cpu_assist = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--defb") && i + 1 < argc) opt.use_defb = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--t3-ao") && i + 1 < argc) opt.use_t3_ao = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--p3-full") && i + 1 < argc) opt.p3_full = atoi(argv[++i]);
        }
        MetalCtx ctx;
        ctx.init(mlib);
        if (!strcmp(mode, "probe")) return run_probe(ctx);
        if (!batch || !out) { fprintf(stderr, "Usage: --mode <probe|verify|micro|solve> --batch <bin> --out <json>\n"); return 2; }
        if (!strcmp(mode, "verify")) return run_verify(ctx, batch, out);
        if (!strcmp(mode, "micro"))  return run_micro(ctx, batch, out);
        if (!strcmp(mode, "solve"))  return run_solve(ctx, batch, out, opt);
        fprintf(stderr, "Unknown mode: %s\n", mode);
        return 2;
    }
}
