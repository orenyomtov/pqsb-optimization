/*
 * Zero-GPU Plain-CPU ARMv8-Crypto Bare Legacy PQSB Solver (`legacy_cpu_solver.cpp`)
 *
 * Uses zero GPU / zero Metal: full end-to-end ARMv8 SHA-2 Crypto Extensions cascade
 * (Phase A midstates, Mode 7 dual-hub Range-Gate search, Mode 8 t=2/t=3/t=4 cascade)
 * plus libsecp256k1 signing and verification.
 *
 * Usage:
 *   ./legacy_cpu_solver --batch <bin> --out <json> [--threads 8]
 */
#include <arm_neon.h>
#include <secp256k1.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <time.h>
#include <vector>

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

struct Sha8 { uint32_t s[8]; };
struct W16  { uint32_t w[16]; };

static inline void sha256_hw_words(uint32_t st[8], uint32x4_t m0, uint32x4_t m1, uint32x4_t m2, uint32x4_t m3) {
    uint32x4_t s0 = vld1q_u32(st), s1 = vld1q_u32(st + 4);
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
    vst1q_u32(st, vaddq_u32(s0, a0));
    vst1q_u32(st + 4, vaddq_u32(s1, a1));
}

static inline void sha256_hw_w16(uint32_t st[8], const W16 &b) {
    sha256_hw_words(st, vld1q_u32(b.w), vld1q_u32(b.w+4), vld1q_u32(b.w+8), vld1q_u32(b.w+12));
}

static inline void sha256_hw_blk(uint32_t st[8], const uint8_t blk[64]) {
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 0)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));
    sha256_hw_words(st, m0, m1, m2, m3);
}

static inline void sha256_outer_hw(const uint32_t inner[8], uint32_t out[8]) {
    memcpy(out, SHA_IV, 32);
    sha256_hw_words(out, vld1q_u32(inner), vld1q_u32(inner + 4),
                    (uint32x4_t){ 0x80000000u, 0u, 0u, 0u }, (uint32x4_t){ 0u, 0u, 0u, 256u });
}

/* 256-bit mod-N math */
struct u256 { uint64_t v[4]; };
static const u256 SECP_N = {{ 0xBFD25E8CD0364141ULL, 0xBAAEDCE6AF48A03BULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL }};
static inline bool u256_ge(const u256 &a, const u256 &b) {
    for (int i = 3; i >= 0; i--) if (a.v[i] != b.v[i]) return a.v[i] > b.v[i];
    return true;
}
static inline bool u256_le(const u256 &a, const u256 &b) { return u256_ge(b, a); }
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
static inline u256 u256_mod_n(u256 a) { uint64_t bw; while (u256_ge(a, SECP_N)) a = u256_sub_raw(a, SECP_N, bw); return a; }
static inline u256 u256_add_n(const u256 &a, const u256 &b) { uint64_t c, bw; u256 r = u256_add_raw(a, b, c); if (c || u256_ge(r, SECP_N)) r = u256_sub_raw(r, SECP_N, bw); return r; }
static inline u256 u256_sub_n(const u256 &a, const u256 &b) { uint64_t bw, c; u256 r = u256_sub_raw(a, b, bw); if (bw) r = u256_add_raw(r, SECP_N, c); return r; }
static inline u256 u256_neg_n(const u256 &a) { if (!(a.v[0]|a.v[1]|a.v[2]|a.v[3])) return a; uint64_t bw; return u256_sub_raw(SECP_N, a, bw); }
static inline u256 u256_from_h8(const uint32_t h[8]) {
    u256 r = {{ ((uint64_t)h[6]<<32)|h[7], ((uint64_t)h[4]<<32)|h[5], ((uint64_t)h[2]<<32)|h[3], ((uint64_t)h[0]<<32)|h[1] }};
    return u256_mod_n(r);
}
static inline void u256_to_be32(const u256 &a, uint8_t out[32]) {
    for (int i = 0; i < 4; i++) { uint64_t w = a.v[3-i]; for (int b = 0; b < 8; b++) out[8*i+b] = (uint8_t)(w >> (56-8*b)); }
}
static u256 u256_bound_L(int D) {
    int bits = 8 * (D - 28) - 1; u256 r = {{0,0,0,0}};
    for (int i = 0; i < 4; i++) { int lo=i*64, hi=lo+64; if (bits>=hi) r.v[i]=~0ULL; else if (bits>lo) r.v[i]=(1ULL<<(bits-lo))-1ULL; }
    return r;
}
static u256 u256_floor_a_minus_1(int D) {
    int bits = 8 * (D - 28) - 9; u256 r = {{0,0,0,0}};
    for (int i = 0; i < 4; i++) { int lo=i*64, hi=lo+64; if (bits>=hi) r.v[i]=~0ULL; else if (bits>lo) r.v[i]=(1ULL<<(bits-lo))-1ULL; }
    return r;
}
static inline bool u256_in_window(const u256 &t, const u256 &bnd, const u256 &flr) {
    u256 neg = u256_neg_n(t); u256 u = u256_le(t, neg) ? t : neg;
    return u256_le(u, bnd) && !u256_le(u, flr);
}

struct SignedKey { u256 k; uint32_t j; int32_t e; };
static int lookup_signed_key(const std::vector<SignedKey> &keys, const u256 &z0, const u256 &z1,
                             const u256 &bnd, const u256 &flr) {
    u256 x = u256_add_n(u256_sub_n(z1, z0), u256_sub_n(z1, z0));
    int nk = (int)keys.size(), lo = 0, hi = nk;
    while (lo < hi) { int mid = (lo + hi) >> 1; if (u256_le(x, keys[mid].k)) hi = mid; else lo = mid + 1; }
    int cands[2] = { lo == 0 ? nk - 1 : lo - 1, lo == nk ? 0 : lo };
    for (int ci = 0; ci < 2; ci++) {
        if (u256_in_window(u256_sub_n(keys[cands[ci]].k, x), bnd, flr)) return (int)keys[cands[ci]].j;
    }
    return -1;
}

static double now_sec() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void read_exact(FILE *f, void *dst, size_t n) { if (n && fread(dst, 1, n, f) != n) { fprintf(stderr, "short read\n"); exit(2); } }
static uint32_t rd_u32(FILE *f) { uint32_t v; read_exact(f, &v, 4); return v; }
static std::vector<uint8_t> varint_bytes(size_t n) {
    if (n < 0xfd) return { (uint8_t)n };
    if (n <= 0xffff) return { 0xfd, (uint8_t)(n&0xff), (uint8_t)(n>>8) };
    return { 0xfe, (uint8_t)(n&0xff), (uint8_t)((n>>8)&0xff), (uint8_t)((n>>16)&0xff), (uint8_t)(n>>24) };
}

struct CpuSpendSpec {
    uint32_t k_slots, t_sub, push_len, K, n_hubs, pool_mode, ord_mode, seq_start, b0, cut0;
    uint32_t D[12], slot_hub[12], slot_t[12], Ns[4];
    std::vector<u256> scalars[4];
    std::vector<SignedKey> skeys[4];
    std::vector<uint8_t> head, outs, codeX, codeY0, codeF, codeHub[8];
    std::vector<uint32_t> pos, entry;
    uint8_t cosig_priv[32];
};

static CpuSpendSpec load_spec(FILE *f) {
    CpuSpendSpec sp; memset(&sp.D, 0, sizeof(sp.D));
    uint32_t magic = rd_u32(f);
    if (magic != 0x50514C47u) { fprintf(stderr, "CPU solver requires PQLG spec\n"); exit(2); }
    sp.k_slots = rd_u32(f); sp.t_sub = rd_u32(f); sp.push_len = rd_u32(f); sp.K = rd_u32(f);
    sp.n_hubs = rd_u32(f); sp.pool_mode = rd_u32(f); sp.ord_mode = rd_u32(f);
    (void)rd_u32(f); sp.seq_start = rd_u32(f); sp.b0 = rd_u32(f);
    sp.cut0 = rd_u32(f); (void)rd_u32(f); (void)rd_u32(f); uint32_t sel = rd_u32(f); (void)rd_u32(f);
    for (int i = 0; i < 12; i++) sp.D[i] = rd_u32(f);
    for (int i = 0; i < 12; i++) sp.slot_hub[i] = rd_u32(f);
    for (int i = 0; i < 12; i++) sp.slot_t[i] = rd_u32(f);
    for (int i = 0; i < 4; i++) sp.Ns[i] = rd_u32(f);
    for (int c = 0; c < 4; c++) {
        sp.scalars[c].resize(sp.Ns[c]);
        for (uint32_t j = 0; j < sp.Ns[c]; j++) {
            read_exact(f, sp.scalars[c][j].v, 32);
            sp.skeys[c].push_back({ sp.scalars[c][j], j, +1 });
            sp.skeys[c].push_back({ u256_neg_n(sp.scalars[c][j]), j, -1 });
        }
        std::sort(sp.skeys[c].begin(), sp.skeys[c].end(),
                  [](const SignedKey &a, const SignedKey &b) { return !u256_le(b.k, a.k); });
    }
    auto rdv = [&](std::vector<uint8_t> &v) { uint32_t n = rd_u32(f); v.resize(n); read_exact(f, v.data(), n); };
    rdv(sp.head); rdv(sp.outs); rdv(sp.codeX); rdv(sp.codeY0);
    for (uint32_t h = 0; h < sp.n_hubs; h++) rdv(sp.codeHub[h]);
    if (sel & 1u) rdv(sp.codeF); else sp.codeF = sp.codeY0;
    sp.pos.resize(sp.K); sp.entry.resize(sp.K);
    read_exact(f, sp.pos.data(), sp.K * 4);
    read_exact(f, sp.entry.data(), sp.K * 4);
    read_exact(f, sp.cosig_priv, 32);
    return sp;
}

/* Precomputed SHA-256 shift & deletion W16 blocks for a given deletion count t */
struct SubTables {
    uint32_t K, t, plen, cofs, seq_blk, tail_nblks;
    size_t del_msg_len, pre_in_seq, total_len;
    std::vector<uint32_t> mid_blk;
    std::vector<Sha8> mid_init;
    std::vector<std::vector<W16>> shift_w; // [t+1][seq_blk]
    std::vector<std::vector<W16>> del_w;   // [t][K]
};

static SubTables build_sub_tables(const CpuSpendSpec &sp, uint32_t t_picks) {
    SubTables tb;
    tb.K = sp.K; tb.t = t_picks; tb.plen = sp.push_len;
    std::vector<uint8_t> prefix = sp.head;
    auto vi = varint_bytes(sp.codeF.size() - (size_t)tb.plen * t_picks);
    prefix.insert(prefix.end(), vi.begin(), vi.end());
    tb.cofs = (uint32_t)prefix.size();
    tb.del_msg_len = tb.cofs + sp.codeF.size() - (size_t)tb.plen * t_picks;
    tb.seq_blk = (uint32_t)(tb.del_msg_len / 64);
    tb.pre_in_seq = tb.del_msg_len % 64;
    tb.total_len = tb.del_msg_len + 4 + sp.outs.size() + 8;
    tb.tail_nblks = (uint32_t)((tb.pre_in_seq + 4 + sp.outs.size() + 8 + 9 + 63) / 64);

    std::vector<uint8_t> full_pre = prefix;
    full_pre.insert(full_pre.end(), sp.codeF.begin(), sp.codeF.end());
    size_t n_blks = full_pre.size() / 64;
    std::vector<Sha8> pm(n_blks + 1);
    memcpy(pm[0].s, SHA_IV, 32);
    for (size_t b = 0; b < n_blks; b++) { pm[b + 1] = pm[b]; sha256_hw_blk(pm[b + 1].s, full_pre.data() + b * 64); }

    tb.mid_blk.resize(tb.K); tb.mid_init.resize(tb.K);
    for (uint32_t i = 0; i < tb.K; i++) {
        tb.mid_blk[i] = (tb.cofs + sp.pos[i]) >> 6;
        tb.mid_init[i] = pm[tb.mid_blk[i]];
    }

    auto rd_be32 = [&](const uint8_t *buf, size_t blen, int at) -> uint32_t {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) { int p = at + b; v = (v << 8) | ((p >= 0 && (size_t)p < blen) ? buf[p] : 0u); }
        return v;
    };

    tb.shift_w.assign(t_picks + 1, std::vector<W16>(tb.seq_blk));
    for (uint32_t k = 0; k <= t_picks; k++) {
        for (uint32_t blk = 0; blk < tb.seq_blk; blk++) {
            for (int wi = 0; wi < 16; wi++) {
                int ma = (int)(blk * 64 + wi * 4);
                if (ma + 4 <= (int)tb.cofs) tb.shift_w[k][blk].w[wi] = rd_be32(full_pre.data(), full_pre.size(), ma);
                else if (ma < (int)tb.cofs) {
                    uint32_t v = 0;
                    for (int b = 0; b < 4; b++) {
                        int p = ma + b;
                        uint8_t by = (p < (int)tb.cofs) ? full_pre[p]
                            : ((size_t)(p - (int)tb.cofs + (int)(k * tb.plen)) < sp.codeF.size() ? sp.codeF[p - (int)tb.cofs + (int)(k * tb.plen)] : 0);
                        v = (v << 8) | by;
                    }
                    tb.shift_w[k][blk].w[wi] = v;
                } else {
                    tb.shift_w[k][blk].w[wi] = rd_be32(sp.codeF.data(), sp.codeF.size(), ma - (int)tb.cofs + (int)(k * tb.plen));
                }
            }
        }
    }

    tb.del_w.assign(t_picks, std::vector<W16>(tb.K));
    for (uint32_t k = 0; k < t_picks; k++) {
        for (uint32_t c = 0; c < tb.K; c++) {
            int dm = (int)tb.cofs + (int)sp.pos[c] - (int)(k * tb.plen);
            if (dm < 0) continue;
            int bb = (dm >> 6) << 6;
            for (int wi = 0; wi < 16; wi++) {
                uint32_t v = 0;
                for (int b = 0; b < 4; b++) {
                    int pb = bb + wi * 4 + b;
                    uint8_t by;
                    if (pb < (int)tb.cofs) by = full_pre[pb];
                    else {
                        int sh = (int)k + (dm <= pb ? 1 : 0);
                        int off = pb - (int)tb.cofs + sh * (int)tb.plen;
                        by = (off >= 0 && (size_t)off < sp.codeF.size()) ? sp.codeF[off] : 0;
                    }
                    v = (v << 8) | by;
                }
                tb.del_w[k][c].w[wi] = v;
            }
        }
    }
    return tb;
}

static inline void compress_gathered_cpu(uint32_t st[8], const uint8_t *base, int cofs, int plen, int blk_byte,
                                       int dm0, int dm1, int dm2, int dm3) {
    W16 blk;
    for (int wi = 0; wi < 16; wi++) {
        uint32_t v = 0;
        for (int b = 0; b < 4; b++) {
            int pb = blk_byte + wi * 4 + b;
            int nb = (dm0 <= pb) + (dm1 <= pb) + (dm2 <= pb) + (dm3 <= pb);
            v = (v << 8) | base[pb - cofs + nb * plen];
        }
        blk.w[wi] = v;
    }
    sha256_hw_w16(st, blk);
}

static inline void build_tail_blocks(const CpuSpendSpec &sp, const SubTables &tb, uint32_t seq, uint32_t lt,
                                     std::vector<W16> &tw) {
    size_t tot = (size_t)tb.tail_nblks * 64;
    std::vector<uint8_t> buf(tot, 0);
    size_t o = 0;
    if (tb.pre_in_seq) { memcpy(buf.data(), sp.codeF.data() + (sp.codeF.size() - tb.pre_in_seq), tb.pre_in_seq); o = tb.pre_in_seq; }
    buf[o++]=seq&0xFF; buf[o++]=(seq>>8)&0xFF; buf[o++]=(seq>>16)&0xFF; buf[o++]=(seq>>24)&0xFF;
    if (!sp.outs.empty()) { memcpy(buf.data() + o, sp.outs.data(), sp.outs.size()); o += sp.outs.size(); }
    buf[o++]=lt&0xFF; buf[o++]=(lt>>8)&0xFF; buf[o++]=(lt>>16)&0xFF; buf[o++]=(lt>>24)&0xFF;
    buf[o++]=1; buf[o++]=0; buf[o++]=0; buf[o++]=0;
    buf[o] = 0x80;
    uint64_t bits = (uint64_t)tb.total_len * 8ULL;
    for (int i = 0; i < 8; i++) buf[tot - 1 - i] = (uint8_t)(bits >> (8 * i));
    tw.resize(tb.tail_nblks);
    for (uint32_t bi = 0; bi < tb.tail_nblks; bi++) {
        size_t bo = (size_t)bi * 64;
        for (int i = 0; i < 16; i++) {
            tw[bi].w[i] = ((uint32_t)buf[bo + 4*i]<<24) | ((uint32_t)buf[bo + 4*i + 1]<<16)
                        | ((uint32_t)buf[bo + 4*i + 2]<<8) | buf[bo + 4*i + 3];
        }
    }
}

static inline void sha256_hw_tail(uint32_t st[8], const std::vector<W16> &tw) {
    for (const auto &w : tw) sha256_hw_w16(st, w);
}

static inline bool disjoint(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    for (uint32_t x : a) for (uint32_t y : b) if (x == y) return false;
    return true;
}

struct CpuCand {
    uint32_t seq, lt;
    u256 zW, zV;
    int32_t pick[5];
    std::vector<uint32_t> sub[5];
};

int main(int argc, char **argv) {
    const char *batch_path = nullptr, *out_path = nullptr;
    int n_threads = 8;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch_path = argv[++i];
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
    }
    if (!batch_path || !out_path) {
        fprintf(stderr, "Usage: legacy_cpu_solver --batch <bin> --out <json> [--threads 8]\n");
        return 2;
    }

    FILE *f = fopen(batch_path, "rb");
    if (!f) { perror(batch_path); return 2; }
    uint32_t n_spends = rd_u32(f);
    secp256k1_context *secp = secp256k1_context_create(SECP256K1_CONTEXT_SIGN | SECP256K1_CONTEXT_VERIFY);

    FILE *fo = fopen(out_path, "w");
    fprintf(fo, "{\"threads\":%d,\"spends\":[\n", n_threads);

    for (uint32_t s_idx = 0; s_idx < n_spends; s_idx++) {
        CpuSpendSpec sp = load_spec(f);
        double t0 = now_sec();
        bool is_k5 = (sp.k_slots == 5u);
        bool is_k4 = (sp.k_slots == 4u);
        if (!is_k5 && !is_k4) {
            fprintf(stderr, "ERROR: unsupported k_slots=%u in CPU solver\n", sp.k_slots);
            return 2;
        }
        uint32_t K = sp.K;
        uint32_t n_pairs = (K * (K - 1u)) / 2u;

        // 1. Real Phase A tables (t=2, t=3 only for k=5; t=4 for both k=5 and k=4)
        SubTables tb2, tb3;
        if (is_k5) {
            tb2 = build_sub_tables(sp, 2u);
            tb3 = build_sub_tables(sp, 3u);
        }
        SubTables tb4 = build_sub_tables(sp, 4u);

        // Precompute flat h_seq_p2[C(K,2)] in parallel (< 2 ms on 8 cores, k=5 only)
        std::vector<Sha8> h_seq_p2;
        if (is_k5) {
            h_seq_p2.resize(n_pairs);
            std::vector<std::thread> ths;
            for (int t = 0; t < n_threads; t++) {
                ths.emplace_back([&, t]() {
                    for (uint32_t c1 = 1 + (uint32_t)t; c1 < K; c1 += (uint32_t)n_threads) {
                        int dm1 = (int)tb2.cofs + (int)sp.pos[c1] - (int)tb2.plen;
                        uint32_t b1 = (uint32_t)(dm1 >> 6);
                        for (uint32_t c0 = 0; c0 < c1; c0++) {
                            int dm0 = (int)tb2.cofs + (int)sp.pos[c0];
                            uint32_t b0 = (uint32_t)(dm0 >> 6);
                            Sha8 cur = tb2.mid_init[c0];
                            if (b1 == b0) {
                                compress_gathered_cpu(cur.s, sp.codeF.data(), (int)tb2.cofs, (int)tb2.plen, (int)(b0<<6), dm0, dm1, 0x3FFFFFFF, 0x3FFFFFFF);
                            } else {
                                sha256_hw_w16(cur.s, tb2.del_w[0][c0]);
                                for (uint32_t blk = b0 + 1; blk < b1; blk++) sha256_hw_w16(cur.s, tb2.shift_w[1][blk]);
                                sha256_hw_w16(cur.s, tb2.del_w[1][c1]);
                            }
                            for (uint32_t blk = b1 + 1; blk < tb2.seq_blk; blk++) sha256_hw_w16(cur.s, tb2.shift_w[2][blk]);
                            h_seq_p2[(c1*(c1-1u))/2u + c0] = cur;
                        }
                    }
                });
            }
            for (auto &th : ths) th.join();
        }

        // Precompute Phase A p3 pair states (pre_st at b1, after_st at b1+1) in parallel (k=5 only)
        std::vector<Sha8> p3_pre, p3_after;
        std::vector<uint32_t> p3_b1;
        if (is_k5) {
            p3_pre.resize(n_pairs); p3_after.resize(n_pairs); p3_b1.resize(n_pairs);
            std::vector<std::thread> ths;
            for (int t = 0; t < n_threads; t++) {
                ths.emplace_back([&, t]() {
                    for (uint32_t c1 = 1 + (uint32_t)t; c1 < K - 1u; c1 += (uint32_t)n_threads) {
                        int dm1 = (int)tb3.cofs + (int)sp.pos[c1] - (int)tb3.plen;
                        uint32_t b1 = (uint32_t)(dm1 >> 6);
                        for (uint32_t c0 = 0; c0 < c1; c0++) {
                            int dm0 = (int)tb3.cofs + (int)sp.pos[c0];
                            uint32_t b0 = (uint32_t)(dm0 >> 6);
                            Sha8 cur = tb3.mid_init[c0];
                            if (b1 > b0) {
                                sha256_hw_w16(cur.s, tb3.del_w[0][c0]);
                                for (uint32_t blk = b0 + 1; blk < b1; blk++) sha256_hw_w16(cur.s, tb3.shift_w[1][blk]);
                            }
                            Sha8 pre = cur;
                            if (b1 == b0) compress_gathered_cpu(cur.s, sp.codeF.data(), (int)tb3.cofs, (int)tb3.plen, (int)(b1<<6), dm0, dm1, 0x3FFFFFFF, 0x3FFFFFFF);
                            else sha256_hw_w16(cur.s, tb3.del_w[1][c1]);
                            uint32_t id = (c1*(c1-1u))/2u + c0;
                            p3_pre[id] = pre; p3_after[id] = cur; p3_b1[id] = b1;
                        }
                    }
                });
            }
            for (auto &th : ths) th.join();
        }

        // Build Chunk 0 (top 50% of t=3 triples) lazily on first t=3 call; build Chunk 1 only if needed!
        uint32_t c2_mid = (uint32_t)(K * 0.7937);
        uint32_t base_c3_0 = (c2_mid*(c2_mid-1u)*(c2_mid-2u))/6u;
        uint32_t end_c3_0  = (K*(K-1u)*(K-2u))/6u;
        uint32_t cnt_c3_0  = end_c3_0 - base_c3_0;
        uint32_t cnt_c3_1  = base_c3_0;
        std::vector<Sha8> h_seq_p3a, h_seq_p3b;
        std::vector<uint32_t> meta_p3a, meta_p3b;

        auto ensure_p3_chunk = [&](int ci) {
            auto &hs = (ci == 0) ? h_seq_p3a : h_seq_p3b;
            auto &mt = (ci == 0) ? meta_p3a : meta_p3b;
            if (!hs.empty()) return;
            uint32_t lo = (ci == 0) ? c2_mid : 2u;
            uint32_t hi = (ci == 0) ? K : c2_mid;
            uint32_t b_c3 = (ci == 0) ? base_c3_0 : 0u;
            uint32_t cnt = (ci == 0) ? cnt_c3_0 : cnt_c3_1;
            hs.resize(cnt); mt.resize(cnt);
            uint32_t np_hi = ((hi - 1u) * (hi - 2u)) / 2u;
            std::vector<std::thread> ths;
            for (int t = 0; t < n_threads; t++) {
                ths.emplace_back([&, t, lo, hi, b_c3, np_hi]() {
                    for (uint32_t tid = (uint32_t)t; tid < np_hi; tid += (uint32_t)n_threads) {
                        uint32_t c1 = (uint32_t)((1.0 + std::sqrt(1.0 + 8.0 * (double)tid)) * 0.5);
                        while ((c1*(c1-1u))/2u > tid) c1--;
                        while (((c1+1u)*c1)/2u <= tid) c1++;
                        uint32_t c0 = tid - (c1*(c1-1u))/2u;
                        uint32_t cs = std::max(c1 + 1u, lo);
                        if (cs >= hi) continue;
                        int dm0 = (int)tb3.cofs + (int)sp.pos[c0];
                        int dm1 = (int)tb3.cofs + (int)sp.pos[c1] - (int)tb3.plen;
                        uint32_t b1 = p3_b1[tid];
                        Sha8 run_st = p3_after[tid];
                        uint32_t run_blk = b1 + 1u;
                        for (uint32_t c2 = cs; c2 < hi; c2++) {
                            int dm2 = (int)tb3.cofs + (int)sp.pos[c2] - 2 * (int)tb3.plen;
                            uint32_t b2 = (uint32_t)(dm2 >> 6);
                            Sha8 cur;
                            if (b2 == b1) {
                                cur = p3_pre[tid];
                                compress_gathered_cpu(cur.s, sp.codeF.data(), (int)tb3.cofs, (int)tb3.plen, (int)(b1<<6), dm0, dm1, dm2, 0x3FFFFFFF);
                            } else {
                                while (run_blk < b2) { sha256_hw_w16(run_st.s, tb3.shift_w[2][run_blk]); run_blk++; }
                                cur = run_st;
                                sha256_hw_w16(cur.s, tb3.del_w[2][c2]);
                            }
                            for (uint32_t blk = b2 + 1; blk < tb3.seq_blk; blk++) sha256_hw_w16(cur.s, tb3.shift_w[3][blk]);
                            uint32_t dst = ((c2*(c2-1u)*(c2-2u))/6u - b_c3) + tid;
                            hs[dst] = cur;
                            mt[dst] = c0 | (c1 << 10) | (c2 << 20);
                        }
                    }
                });
            }
            for (auto &th : ths) th.join();
        };

        // Lazy t=4 Phase A (ONLY built once a Stage-3 survivor arrives -> saves time if we don't need Band 1/2!)
        bool p4_built = false;
        uint32_t c3_cut[3] = { (K * 85u) / 100u, (K * 72u) / 100u, (K * 50u) / 100u };
        uint32_t b_band[3];
        for (int i = 0; i < 3; i++) b_band[i] = ((tb4.cofs + sp.pos[c3_cut[i]] - 3u * tb4.plen) >> 6);
        uint32_t n_triples_p4 = ((K - 1u) * (K - 2u) * (K - 3u)) / 6u;
        std::vector<Sha8> p4_hb0, p4_hb1, p4_hb2;

        auto ensure_p4_bands = [&]() {
            if (p4_built) return;
            p4_hb0.resize(n_triples_p4); p4_hb1.resize(n_triples_p4); p4_hb2.resize(n_triples_p4);
            std::vector<std::thread> ths;
            for (int t = 0; t < n_threads; t++) {
                ths.emplace_back([&, t]() {
                    for (uint32_t tid = (uint32_t)t; tid < n_pairs; tid += (uint32_t)n_threads) {
                        uint32_t c1 = (uint32_t)((1.0 + std::sqrt(1.0 + 8.0 * (double)tid)) * 0.5);
                        while ((c1*(c1-1u))/2u > tid) c1--;
                        while (((c1+1u)*c1)/2u <= tid) c1++;
                        if (c1 >= K - 2u) continue;
                        uint32_t c0 = tid - (c1*(c1-1u))/2u;
                        int dm0 = (int)tb4.cofs + (int)sp.pos[c0];
                        int dm1 = (int)tb4.cofs + (int)sp.pos[c1] - (int)tb4.plen;
                        uint32_t b0 = (uint32_t)(dm0 >> 6), b1 = (uint32_t)(dm1 >> 6);
                        Sha8 cur = tb4.mid_init[c0];
                        if (b1 > b0) {
                            sha256_hw_w16(cur.s, tb4.del_w[0][c0]);
                            for (uint32_t blk = b0 + 1; blk < b1; blk++) sha256_hw_w16(cur.s, tb4.shift_w[1][blk]);
                        }
                        Sha8 r_st = cur, a_st = cur;
                        if (b1 == b0) compress_gathered_cpu(a_st.s, sp.codeF.data(), (int)tb4.cofs, (int)tb4.plen, (int)(b1<<6), dm0, dm1, 0x3FFFFFFF, 0x3FFFFFFF);
                        else sha256_hw_w16(a_st.s, tb4.del_w[1][c1]);
                        uint32_t run_blk = b1 + 1u;
                        for (uint32_t c2 = c1 + 1u; c2 < K - 1u; c2++) {
                            int dm2 = (int)tb4.cofs + (int)sp.pos[c2] - 2 * (int)tb4.plen;
                            uint32_t b2 = (uint32_t)(dm2 >> 6);
                            Sha8 out_st;
                            if (b2 == b1) {
                                out_st = r_st;
                                compress_gathered_cpu(out_st.s, sp.codeF.data(), (int)tb4.cofs, (int)tb4.plen, (int)(b2<<6), dm0, dm1, dm2, 0x3FFFFFFF);
                            } else {
                                while (run_blk < b2) { sha256_hw_w16(a_st.s, tb4.shift_w[2][run_blk]); run_blk++; }
                                out_st = a_st;
                                sha256_hw_w16(out_st.s, tb4.del_w[2][c2]);
                            }
                            uint32_t dst = (c2*(c2-1u)*(c2-2u))/6u + tid;
                            uint32_t bc = b2 + 1u;
                            while (bc < b_band[2]) { sha256_hw_w16(out_st.s, tb4.shift_w[3][bc]); bc++; }
                            p4_hb2[dst] = out_st;
                            while (bc < b_band[1]) { sha256_hw_w16(out_st.s, tb4.shift_w[3][bc]); bc++; }
                            p4_hb1[dst] = out_st;
                            while (bc < b_band[0]) { sha256_hw_w16(out_st.s, tb4.shift_w[3][bc]); bc++; }
                            p4_hb0[dst] = out_st;
                        }
                    }
                });
            }
            for (auto &th : ths) th.join();
            p4_built = true;
        };

        // Precompute Mode-7 prefix midstates & arbitrary-layout parameters
        std::vector<uint8_t> preA = sp.head, preB = sp.head;
        auto viA = varint_bytes(sp.codeX.size()); preA.insert(preA.end(), viA.begin(), viA.end()); preA.insert(preA.end(), sp.codeX.begin(), sp.codeX.end());
        auto viB = varint_bytes(sp.codeY0.size()); preB.insert(preB.end(), viB.begin(), viB.end()); preB.insert(preB.end(), sp.codeY0.begin(), sp.codeY0.end());
        size_t lenA = preA.size() + 4 + sp.outs.size() + 8, lenB = preB.size() + 4 + sp.outs.size() + 8;
        size_t pcutA = (preA.size() / 64) * 64, pcutB = (preB.size() / 64) * 64;
        size_t lt_absA = lenA - 8, lt_absB = lenB - 8;
        size_t blk_startA = (lt_absA / 64) * 64, blk_startB = (lt_absB / 64) * 64;
        size_t rem_sA = lenA - blk_startA, rem_sB = lenB - blk_startB; // always in [8, 71]
        uint32_t nblkA = (rem_sA + 9 <= 64) ? 1u : 2u;
        uint32_t nblkB = (rem_sB + 9 <= 64) ? 1u : 2u;
        size_t lt_offA = lt_absA - blk_startA, lt_offB = lt_absB - blk_startB;
        bool fast_m7 = (nblkA == 1u && nblkB == 1u
                        && (lt_offA & 3u) == 0u && (lt_offB & 3u) == 0u
                        && (preA.size() + 4 <= blk_startA) && (preB.size() + 4 <= blk_startB));
        uint32_t ltwA = (uint32_t)(lt_offA >> 2), ltwB = (uint32_t)(lt_offB >> 2);
        uint32_t lt_base = 0x20000000u | ((sp.b0 & 0xFFu) << 16);

        uint32_t bmA[8], bmB[8];
        memcpy(bmA, SHA_IV, 32); for (size_t o = 0; o < pcutA; o += 64) sha256_hw_blk(bmA, preA.data() + o);
        memcpy(bmB, SHA_IV, 32); for (size_t o = 0; o < pcutB; o += 64) sha256_hw_blk(bmB, preB.data() + o);

        auto make_m7_tail = [&](const std::vector<uint8_t> &p, size_t pc, uint32_t seq) {
            std::vector<uint8_t> v(p.begin() + pc, p.end());
            uint8_t sb[4] = { (uint8_t)seq, (uint8_t)(seq>>8), (uint8_t)(seq>>16), (uint8_t)(seq>>24) };
            v.insert(v.end(), sb, sb + 4); v.insert(v.end(), sp.outs.begin(), sp.outs.end());
            uint8_t lb[8] = { 0,0,0,0, 1,0,0,0 }; v.insert(v.end(), lb, lb + 8);
            return v;
        };
        auto pad_w16 = [&](const uint8_t *t, size_t r, size_t tot, W16 &out) {
            uint8_t b[64]; memset(b, 0, 64); if (r) memcpy(b, t, r); b[r] = 0x80;
            uint64_t bits = (uint64_t)tot * 8ULL;
            for (int i = 0; i < 8; i++) b[63 - i] = (uint8_t)(bits >> (8 * i));
            for (int i = 0; i < 16; i++) out.w[i] = ((uint32_t)b[4*i]<<24)|((uint32_t)b[4*i+1]<<16)|((uint32_t)b[4*i+2]<<8)|b[4*i+3];
        };
        W16 wA0, wB0;
        memset(&wA0, 0, sizeof(wA0)); memset(&wB0, 0, sizeof(wB0));
        if (fast_m7) {
            auto tvA = make_m7_tail(preA, pcutA, sp.seq_start);
            auto tvB = make_m7_tail(preB, pcutB, sp.seq_start);
            pad_w16(tvA.data() + (blk_startA - pcutA), tvA.size() - (blk_startA - pcutA), lenA, wA0);
            pad_w16(tvB.data() + (blk_startB - pcutB), tvB.size() - (blk_startB - pcutB), lenB, wB0);
        }

        u256 bnd[5], flr[5];
        for (uint32_t i = 0; i < sp.k_slots; i++) { bnd[i] = u256_bound_L((int)sp.D[i]); flr[i] = u256_floor_a_minus_1((int)sp.D[i]); }
        uint32_t max_s_top = 0;
        for (const auto &s : sp.scalars[0]) { uint32_t t = (uint32_t)(s.v[3] >> 32); if (t > max_s_top) max_s_top = t; }
        uint32_t rh0 = max_s_top + (uint32_t)(bnd[0].v[3] >> 32) + 6u, rw0 = 2u * rh0;
        uint32_t rh57 = rh0, rw57 = rw0;
        uint32_t rh56 = max_s_top + (uint32_t)(bnd[is_k5 ? 3 : 1].v[3] >> 32) + 6u, rw56 = 2u * rh56;
        uint32_t eff_cut0 = (is_k4 && sp.ord_mode == 1u) ? sp.cut0 : 0u;

        double t_pa_init = now_sec() - t0;
        double t_m7 = 0, t_t2 = 0, t_t3 = 0, t_t4 = 0, t_pa_lazy = 0;
        uint64_t m7_hashes = 0;
        uint32_t cur_seq = sp.seq_start;
        bool solved = false;
        CpuCand winner;
        std::vector<CpuCand> t3_q;

        auto run_m7_burst = [&](std::vector<CpuCand> &out_batch, uint32_t n_seqs_burst) {
            double tm0 = now_sec();
            std::mutex smtx;
            std::atomic<uint32_t> next_seq{cur_seq};
            std::atomic<uint64_t> local_h{0};
            uint32_t seq_limit = cur_seq + n_seqs_burst;
            std::vector<std::thread> ths;
            for (int t = 0; t < n_threads; t++) {
                ths.emplace_back([&]() {
                    W16 wA = wA0, wB = wB0;
                    uint64_t lh = 0;
                    while (true) {
                        uint32_t sq = next_seq.fetch_add(1u, std::memory_order_relaxed);
                        if (sq >= seq_limit) break;
                        auto tvA = make_m7_tail(preA, pcutA, sq);
                        auto tvB = make_m7_tail(preB, pcutB, sq);
                        uint32_t mA[8], mB[8]; memcpy(mA, bmA, 32); memcpy(mB, bmB, 32);
                        for (size_t o = 0; o < blk_startA - pcutA; o += 64) sha256_hw_blk(mA, tvA.data() + o);
                        for (size_t o = 0; o < blk_startB - pcutB; o += 64) sha256_hw_blk(mB, tvB.data() + o);

                        if (fast_m7) {
                            uint32x4_t a0 = vld1q_u32(wA.w+0), a1 = vld1q_u32(wA.w+4), a2 = vld1q_u32(wA.w+8), a3 = vld1q_u32(wA.w+12);
                            uint32x4_t b0 = vld1q_u32(wB.w+0), b1 = vld1q_u32(wB.w+4), b2 = vld1q_u32(wB.w+8), b3 = vld1q_u32(wB.w+12);
                            for (uint32_t lt = lt_base; lt < lt_base + 0x10000u; lt++) {
                                uint32_t wlt = __builtin_bswap32(lt);
                                wA.w[ltwA] = wlt; wB.w[ltwB] = wlt;
                                if (ltwA < 4u) a0 = vld1q_u32(wA.w+0); else if (ltwA < 8u) a1 = vld1q_u32(wA.w+4);
                                else if (ltwA < 12u) a2 = vld1q_u32(wA.w+8); else a3 = vld1q_u32(wA.w+12);
                                if (ltwB < 4u) b0 = vld1q_u32(wB.w+0); else if (ltwB < 8u) b1 = vld1q_u32(wB.w+4);
                                else if (ltwB < 12u) b2 = vld1q_u32(wB.w+8); else b3 = vld1q_u32(wB.w+12);
                                uint32_t sA[8], sB[8], oA[8], oB[8];
                                memcpy(sA, mA, 32); memcpy(sB, mB, 32);
                                sha256_hw_words(sA, a0, a1, a2, a3);
                                sha256_hw_words(sB, b0, b1, b2, b3);
                                sha256_outer_hw(sA, oA); sha256_outer_hw(sB, oB);
                                lh++;
                                uint32_t diff = oA[0] - oB[0];
                                if (__builtin_expect(((diff << 1) + rh0) < rw0, 0)) {
                                    u256 zW = u256_from_h8(oA), zV = u256_from_h8(oB);
                                    int j0 = lookup_signed_key(sp.skeys[0], zW, zV, bnd[0], flr[0]);
                                    if (j0 >= (int)eff_cut0) {
                                        CpuCand c; c.seq = sq; c.lt = lt; c.zW = zW; c.zV = zV; c.pick[0] = j0;
                                        std::lock_guard<std::mutex> lk(smtx);
                                        out_batch.push_back(std::move(c));
                                    }
                                }
                            }
                        } else {
                            // General arbitrary-output / arbitrary-alignment ARMv8-Crypto path (rem_s <= 71 -> <= 128 B!)
                            uint8_t tailA[128], tailB[128];
                            memset(tailA, 0, sizeof(tailA)); memset(tailB, 0, sizeof(tailB));
                            memcpy(tailA, tvA.data() + (blk_startA - pcutA), rem_sA);
                            memcpy(tailB, tvB.data() + (blk_startB - pcutB), rem_sB);
                            tailA[rem_sA] = 0x80; tailB[rem_sB] = 0x80;
                            uint64_t bitsA = (uint64_t)lenA * 8ULL, bitsB = (uint64_t)lenB * 8ULL;
                            for (int i = 0; i < 8; i++) {
                                tailA[nblkA * 64 - 1 - i] = (uint8_t)(bitsA >> (8 * i));
                                tailB[nblkB * 64 - 1 - i] = (uint8_t)(bitsB >> (8 * i));
                            }
                            for (uint32_t lt = lt_base; lt < lt_base + 0x10000u; lt++) {
                                tailA[lt_offA+0] = (uint8_t)(lt);       tailA[lt_offA+1] = (uint8_t)(lt>>8);
                                tailA[lt_offA+2] = (uint8_t)(lt>>16);   tailA[lt_offA+3] = (uint8_t)(lt>>24);
                                tailB[lt_offB+0] = (uint8_t)(lt);       tailB[lt_offB+1] = (uint8_t)(lt>>8);
                                tailB[lt_offB+2] = (uint8_t)(lt>>16);   tailB[lt_offB+3] = (uint8_t)(lt>>24);
                                uint32_t sA[8], sB[8], oA[8], oB[8];
                                memcpy(sA, mA, 32); memcpy(sB, mB, 32);
                                sha256_hw_blk(sA, tailA);
                                if (nblkA == 2u) sha256_hw_blk(sA, tailA + 64);
                                sha256_hw_blk(sB, tailB);
                                if (nblkB == 2u) sha256_hw_blk(sB, tailB + 64);
                                sha256_outer_hw(sA, oA); sha256_outer_hw(sB, oB);
                                lh++;
                                uint32_t diff = oA[0] - oB[0];
                                if (__builtin_expect(((diff << 1) + rh0) < rw0, 0)) {
                                    u256 zW = u256_from_h8(oA), zV = u256_from_h8(oB);
                                    int j0 = lookup_signed_key(sp.skeys[0], zW, zV, bnd[0], flr[0]);
                                    if (j0 >= (int)eff_cut0) {
                                        CpuCand c; c.seq = sq; c.lt = lt; c.zW = zW; c.zV = zV; c.pick[0] = j0;
                                        std::lock_guard<std::mutex> lk(smtx);
                                        out_batch.push_back(std::move(c));
                                    }
                                }
                            }
                        }
                    }
                    local_h.fetch_add(lh, std::memory_order_relaxed);
                });
            }
            for (auto &th : ths) th.join();
            cur_seq = seq_limit;
            m7_hashes += local_h.load();
            t_m7 += now_sec() - tm0;
        };

        if (is_k5) {
        while (!solved) {
            // Stage 0 + Stage t=2 loop until t3_q has >= 4 candidates!
            while (t3_q.size() < 4u && !solved) {
                std::vector<CpuCand> s0_batch;
                run_m7_burst(s0_batch, 32u); // 32 * 65,536 = 2.1M nonces per parallel burst!
                if (s0_batch.empty()) continue;

                // Stage t = 2: parallel across nonces in s0_batch!
                double t20 = now_sec();
                std::mutex t2mtx;
                std::atomic<size_t> nxt_v{0};
                {
                    std::vector<std::thread> ths;
                    for (int t = 0; t < n_threads; t++) {
                        ths.emplace_back([&]() {
                            std::vector<W16> tw;
                            while (true) {
                                size_t vi = nxt_v.fetch_add(1, std::memory_order_relaxed);
                                if (vi >= s0_batch.size()) break;
                                CpuCand &nc = s0_batch[vi];
                                build_tail_blocks(sp, tb2, nc.seq, nc.lt, tw);
                                uint32_t zW_hi = (uint32_t)(nc.zW.v[3] >> 32), zV_hi = (uint32_t)(nc.zV.v[3] >> 32);
                                struct H2 { int j; uint32_t c0, c1; };
                                std::vector<H2> h1, h2;
                                for (uint32_t c1 = 1; c1 < K; c1++) {
                                    uint32_t base = (c1*(c1-1u))/2u;
                                    for (uint32_t c0 = 0; c0 < c1; c0++) {
                                        uint32_t st[8], out[8]; memcpy(st, h_seq_p2[base + c0].s, 32);
                                        sha256_hw_tail(st, tw);
                                        sha256_outer_hw(st, out);
                                        uint32_t d1 = (out[0] - zW_hi) << 1, d2 = (out[0] - zV_hi) << 1;
                                        if (__builtin_expect(((d1 + rh57) < rw57) || ((d2 + rh57) < rw57), 0)) {
                                            u256 zs = u256_from_h8(out);
                                            if ((d1 + rh57) < rw57) {
                                                int j1 = lookup_signed_key(sp.skeys[1], nc.zW, zs, bnd[1], flr[1]);
                                                if (j1 >= 0 && j1 != nc.pick[0]) h1.push_back({ j1, c0, c1 });
                                            }
                                            if ((d2 + rh57) < rw57) {
                                                int j2 = lookup_signed_key(sp.skeys[1], nc.zV, zs, bnd[2], flr[2]);
                                                if (j2 >= 0 && j2 != nc.pick[0]) h2.push_back({ j2, c0, c1 });
                                            }
                                        }
                                    }
                                }
                                bool matched = false;
                                for (const auto &a : h1) {
                                    for (const auto &b : h2) {
                                        if (a.j == b.j) continue;
                                        if (sp.ord_mode == 5u && !(a.j > b.j)) continue;
                                        if (a.c0==b.c0 || a.c0==b.c1 || a.c1==b.c0 || a.c1==b.c1) continue;
                                        nc.pick[1] = a.j; nc.sub[1] = { a.c0, a.c1 };
                                        nc.pick[2] = b.j; nc.sub[2] = { b.c0, b.c1 };
                                        std::lock_guard<std::mutex> lk(t2mtx);
                                        t3_q.push_back(nc);
                                        matched = true; break;
                                    }
                                    if (matched) break;
                                }
                            }
                        });
                    }
                    for (auto &th : ths) th.join();
                }
                t_t2 += now_sec() - t20;
            }

            // Stage t = 3: scan Chunk 0 first (parallel across triples!), then Chunk 1 only if needed!
            std::vector<CpuCand> t4_q;
            {
                double tpl0 = now_sec(); ensure_p3_chunk(0); t_pa_lazy += now_sec() - tpl0;
                double t30 = now_sec();
                size_t V = t3_q.size();
                std::vector<std::vector<W16>> tw_v(V);
                std::vector<uint32_t> zV_hi(V);
                for (size_t v = 0; v < V; v++) {
                    build_tail_blocks(sp, tb3, t3_q[v].seq, t3_q[v].lt, tw_v[v]);
                    zV_hi[v] = (uint32_t)(t3_q[v].zV.v[3] >> 32);
                }
                auto scan_p3 = [&](const std::vector<Sha8> &hs, const std::vector<uint32_t> &mt) {
                    std::atomic<bool> found_any{false};
                    std::mutex m3;
                    std::vector<std::thread> ths;
                    size_t N = hs.size();
                    for (int t = 0; t < n_threads; t++) {
                        ths.emplace_back([&, t]() {
                            size_t lo = (N * (size_t)t) / (size_t)n_threads;
                            size_t hi = (N * (size_t)(t + 1)) / (size_t)n_threads;
                            for (size_t i = lo; i < hi; i++) {
                                if ((i & 1023u) == 0u && found_any.load(std::memory_order_relaxed)) break;
                                const Sha8 &base = hs[i];
                                for (size_t v = 0; v < V; v++) {
                                    uint32_t st[8], out[8]; memcpy(st, base.s, 32);
                                    sha256_hw_tail(st, tw_v[v]);
                                    sha256_outer_hw(st, out);
                                    uint32_t d = (out[0] - zV_hi[v]) << 1;
                                    if (__builtin_expect((d + rh56) < rw56, 0)) {
                                        u256 zs = u256_from_h8(out);
                                        int j4 = lookup_signed_key(sp.skeys[1], t3_q[v].zV, zs, bnd[4], flr[4]);
                                        if (j4 >= 0 && j4 != t3_q[v].pick[0] && j4 != t3_q[v].pick[1] && j4 != t3_q[v].pick[2]) {
                                            uint32_t pc = mt[i];
                                            std::vector<uint32_t> s4 = { pc&0x3FFu, (pc>>10)&0x3FFu, (pc>>20)&0x3FFu };
                                            if (disjoint(s4, t3_q[v].sub[1]) && disjoint(s4, t3_q[v].sub[2])) {
                                                std::lock_guard<std::mutex> lk(m3);
                                                if (!found_any.load()) {
                                                    CpuCand c = t3_q[v]; c.pick[4] = j4; c.sub[4] = std::move(s4);
                                                    t4_q.push_back(std::move(c));
                                                    found_any.store(true, std::memory_order_relaxed);
                                                }
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    }
                    for (auto &th : ths) th.join();
                };
                scan_p3(h_seq_p3a, meta_p3a);
                t_t3 += now_sec() - t30;
                if (t4_q.empty()) {
                    double tpl1 = now_sec(); ensure_p3_chunk(1); t_pa_lazy += now_sec() - tpl1;
                    double t31 = now_sec(); scan_p3(h_seq_p3b, meta_p3b); t_t3 += now_sec() - t31;
                }
                t3_q.clear();
            }

            if (t4_q.empty()) continue;

            // Stage t = 4: lazy build p4 bands, then parallel Band 0 -> Band 1 -> Band 2 with atomic early-exit!
            {
                double tpl4 = now_sec(); ensure_p4_bands(); t_pa_lazy += now_sec() - tpl4;
                double t40 = now_sec();
                CpuCand cand = t4_q[0];
                std::vector<W16> tw; build_tail_blocks(sp, tb4, cand.seq, cand.lt, tw);
                uint32_t zW_hi = (uint32_t)(cand.zW.v[3] >> 32);
                std::atomic<bool> found4{false};
                std::mutex m4;
                uint32_t lo_c[3] = { c3_cut[0], c3_cut[1], c3_cut[2] };
                uint32_t hi_c[3] = { K,         c3_cut[0], c3_cut[1] };
                const std::vector<Sha8> *hbs[3] = { &p4_hb0, &p4_hb1, &p4_hb2 };

                for (int bi = 0; bi < 3 && !found4.load(); bi++) {
                    std::atomic<uint32_t> nxt_c2{2u};
                    std::vector<std::thread> ths;
                    for (int t = 0; t < n_threads; t++) {
                        ths.emplace_back([&, bi]() {
                            while (!found4.load(std::memory_order_relaxed)) {
                                uint32_t c2 = nxt_c2.fetch_add(1u, std::memory_order_relaxed);
                                if (c2 >= K - 1u) break;
                                uint32_t sc = std::max(c2 + 1u, lo_c[bi]), ec = hi_c[bi];
                                if (sc >= ec) continue;
                                uint32_t b2_next = ((tb4.cofs + sp.pos[c2] - 2u * tb4.plen) >> 6) + 1u;
                                uint32_t b_init = std::max(b2_next, b_band[bi]);
                                uint32_t n_pref = (c2*(c2-1u))/2u;
                                uint32_t base0 = (c2*(c2-1u)*(c2-2u))/6u;
                                for (uint32_t pid = 0; pid < n_pref; pid++) {
                                    if ((pid & 63u) == 0u && found4.load(std::memory_order_relaxed)) break;
                                    Sha8 run_st = (*hbs[bi])[base0 + pid];
                                    uint32_t run_blk = b_init;
                                    for (uint32_t c3 = sc; c3 < ec; c3++) {
                                        uint32_t b3 = (tb4.cofs + sp.pos[c3] - 3u * tb4.plen) >> 6;
                                        if (b3 < run_blk) continue;
                                        while (run_blk < b3) { sha256_hw_w16(run_st.s, tb4.shift_w[3][run_blk]); run_blk++; }
                                        Sha8 cur = run_st;
                                        sha256_hw_w16(cur.s, tb4.del_w[3][c3]);
                                        for (uint32_t blk = b3 + 1u; blk < tb4.seq_blk; blk++) sha256_hw_w16(cur.s, tb4.shift_w[4][blk]);
                                        sha256_hw_tail(cur.s, tw);
                                        uint32_t out[8]; sha256_outer_hw(cur.s, out);
                                        uint32_t d = (out[0] - zW_hi) << 1;
                                        if (__builtin_expect((d + rh56) < rw56, 0)) {
                                            u256 zs = u256_from_h8(out);
                                            int j3 = lookup_signed_key(sp.skeys[1], cand.zW, zs, bnd[3], flr[3]);
                                            if (j3 >= 0 && j3 != cand.pick[0] && j3 != cand.pick[1] && j3 != cand.pick[2] && j3 != cand.pick[4]) {
                                                uint32_t c1 = (uint32_t)((1.0 + std::sqrt(1.0 + 8.0 * (double)pid)) * 0.5);
                                                while ((c1*(c1-1u))/2u > pid) c1--;
                                                while (((c1+1u)*c1)/2u <= pid) c1++;
                                                uint32_t c0 = pid - (c1*(c1-1u))/2u;
                                                std::vector<uint32_t> s3 = { c0, c1, c2, c3 };
                                                if (disjoint(s3, cand.sub[1]) && disjoint(s3, cand.sub[2]) && disjoint(s3, cand.sub[4])) {
                                                    std::lock_guard<std::mutex> lk(m4);
                                                    if (!found4.load()) {
                                                        winner = cand; winner.pick[3] = j3; winner.sub[3] = std::move(s3);
                                                        found4.store(true, std::memory_order_relaxed);
                                                        solved = true;
                                                    }
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    }
                    for (auto &th : ths) th.join();
                }
                t_t4 += now_sec() - t40;
            }
        }
        } else {
            // k = 4 (3-rule co-signed k4-124b-cs): Stage 0 (j0 >= cut0) -> dual-hub t=4 3-band scan!
            double tpl4 = now_sec(); ensure_p4_bands(); t_pa_lazy += now_sec() - tpl4;
            std::vector<CpuCand> s0_q;
            uint32_t lo_c[3] = { c3_cut[0], c3_cut[1], c3_cut[2] };
            uint32_t hi_c[3] = { K,         c3_cut[0], c3_cut[1] };
            const std::vector<Sha8> *hbs[3] = { &p4_hb0, &p4_hb1, &p4_hb2 };
            while (!solved) {
                while (s0_q.size() < 3u) run_m7_burst(s0_q, 64u);
                double t40 = now_sec();
                size_t V = std::min<size_t>(s0_q.size(), 3u);
                std::vector<CpuCand> cur_b(s0_q.begin(), s0_q.begin() + V);
                s0_q.erase(s0_q.begin(), s0_q.begin() + V);
                std::vector<std::vector<W16>> tw_v(V);
                std::vector<uint32_t> zV_hi(V), zW_hi(V);
                for (size_t v = 0; v < V; v++) {
                    build_tail_blocks(sp, tb4, cur_b[v].seq, cur_b[v].lt, tw_v[v]);
                    zV_hi[v] = (uint32_t)(cur_b[v].zV.v[3] >> 32);
                    zW_hi[v] = (uint32_t)(cur_b[v].zW.v[3] >> 32);
                }
                struct K4H { int j; std::vector<uint32_t> s; };
                std::vector<std::vector<K4H>> hitsV(V), hitsW(V);
                std::mutex m4;
                for (int bi = 0; bi < 3 && !solved; bi++) {
                    std::atomic<uint32_t> nxt_c2{2u};
                    std::vector<std::thread> ths;
                    for (int t = 0; t < n_threads; t++) {
                        ths.emplace_back([&, bi]() {
                            while (true) {
                                uint32_t c2 = nxt_c2.fetch_add(1u, std::memory_order_relaxed);
                                if (c2 >= K - 1u) break;
                                uint32_t sc = std::max(c2 + 1u, lo_c[bi]), ec = hi_c[bi];
                                if (sc >= ec) continue;
                                uint32_t b2_next = ((tb4.cofs + sp.pos[c2] - 2u * tb4.plen) >> 6) + 1u;
                                uint32_t b_init = std::max(b2_next, b_band[bi]);
                                uint32_t n_pref = (c2*(c2-1u))/2u;
                                uint32_t base0 = (c2*(c2-1u)*(c2-2u))/6u;
                                for (uint32_t pid = 0; pid < n_pref; pid++) {
                                    Sha8 run_st = (*hbs[bi])[base0 + pid];
                                    uint32_t run_blk = b_init;
                                    for (uint32_t c3 = sc; c3 < ec; c3++) {
                                        uint32_t b3 = (tb4.cofs + sp.pos[c3] - 3u * tb4.plen) >> 6;
                                        if (b3 < run_blk) continue;
                                        while (run_blk < b3) { sha256_hw_w16(run_st.s, tb4.shift_w[3][run_blk]); run_blk++; }
                                        Sha8 cur = run_st;
                                        sha256_hw_w16(cur.s, tb4.del_w[3][c3]);
                                        for (uint32_t blk = b3 + 1u; blk < tb4.seq_blk; blk++) sha256_hw_w16(cur.s, tb4.shift_w[4][blk]);
                                        for (size_t v = 0; v < V; v++) {
                                            uint32_t st[8], out[8]; memcpy(st, cur.s, 32);
                                            sha256_hw_tail(st, tw_v[v]);
                                            sha256_outer_hw(st, out);
                                            uint32_t dV = (out[0] - zV_hi[v]) << 1;
                                            uint32_t dW = (out[0] - zW_hi[v]) << 1;
                                            if (__builtin_expect(((dV + rh56) < rw56) || ((dW + rh56) < rw56), 0)) {
                                                u256 zs = u256_from_h8(out);
                                                uint32_t c1 = (uint32_t)((1.0 + std::sqrt(1.0 + 8.0 * (double)pid)) * 0.5);
                                                while ((c1*(c1-1u))/2u > pid) c1--;
                                                while (((c1+1u)*c1)/2u <= pid) c1++;
                                                uint32_t c0 = pid - (c1*(c1-1u))/2u;
                                                std::vector<uint32_t> s4 = { c0, c1, c2, c3 };
                                                if ((dV + rh56) < rw56) {
                                                    int jv = lookup_signed_key(sp.skeys[1], cur_b[v].zV, zs, bnd[1], flr[1]);
                                                    if (jv >= 1 && jv < cur_b[v].pick[0]) {
                                                        std::lock_guard<std::mutex> lk(m4);
                                                        hitsV[v].push_back({ jv, s4 });
                                                    }
                                                }
                                                if ((dW + rh56) < rw56) {
                                                    int jw = lookup_signed_key(sp.skeys[1], cur_b[v].zW, zs, bnd[3], flr[3]);
                                                    if (jw >= 0 && jw + 2 < cur_b[v].pick[0]) {
                                                        std::lock_guard<std::mutex> lk(m4);
                                                        hitsW[v].push_back({ jw, s4 });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        });
                    }
                    for (auto &th : ths) th.join();
                    for (size_t v = 0; v < V && !solved; v++) {
                        if (hitsV[v].size() < 2 || hitsW[v].empty()) continue;
                        for (const auto &h3 : hitsW[v]) {
                            for (const auto &h2 : hitsV[v]) {
                                if (!(h2.j > h3.j) || !disjoint(h2.s, h3.s)) continue;
                                for (const auto &h1 : hitsV[v]) {
                                    if (!(h1.j > h2.j) || !disjoint(h1.s, h2.s) || !disjoint(h1.s, h3.s)) continue;
                                    winner = cur_b[v];
                                    winner.pick[1] = h1.j; winner.sub[1] = h1.s;
                                    winner.pick[2] = h2.j; winner.sub[2] = h2.s;
                                    winner.pick[3] = h3.j; winner.sub[3] = h3.s;
                                    solved = true;
                                    break;
                                }
                                if (solved) break;
                            }
                            if (solved) break;
                        }
                    }
                }
                t_t4 += now_sec() - t40;
            }
        }

        // Real libsecp256k1 signing (RFC-6979 low-S) + DER + verify
        double tsg0 = now_sec();
        uint8_t msg[32]; u256_to_be32(winner.zW, msg);
        secp256k1_ecdsa_signature sig; secp256k1_pubkey pub;
        int ok_s = secp256k1_ecdsa_sign(secp, &sig, msg, sp.cosig_priv, NULL, NULL);
        secp256k1_ecdsa_signature_normalize(secp, &sig, &sig);
        int ok_p = secp256k1_ec_pubkey_create(secp, &pub, sp.cosig_priv);
        int ok_v = secp256k1_ecdsa_verify(secp, &sig, msg, &pub);
        uint8_t der[73]; size_t dlen = 72;
        int ok_d = secp256k1_ecdsa_signature_serialize_der(secp, der, &dlen, &sig);
        der[dlen++] = 0x01; // SIGHASH_ALL
        char cosig_hex[160];
        for (size_t di = 0; di < dlen; di++) snprintf(cosig_hex + 2 * di, 3, "%02x", der[di]);
        cosig_hex[2 * dlen] = '\0';
        double t_sign = now_sec() - tsg0;

        double wall_s = now_sec() - t0;
        printf("  [CPU ZERO-GPU] Spend %u/%u: wall=%.3fs (pa=%.3fs m7=%.3fs[%.2fM] t2=%.3fs t3=%.3fs t4=%.3fs sign=%.4fs)\n",
               s_idx + 1, n_spends, wall_s, t_pa_init + t_pa_lazy, t_m7, m7_hashes / 1e6, t_t2, t_t3, t_t4, t_sign);
        fflush(stdout);

        fprintf(fo, "  {\"spend\":%u,\"seq\":%u,\"lt\":%u,\"wall_ms\":%.2f,\"pa_ms\":%.2f,\"m7_ms\":%.2f,"
                    "\"t2_ms\":%.2f,\"t3_ms\":%.2f,\"t4_ms\":%.2f,\"sign_ms\":%.3f,\"m7_tries\":%llu,\"secp_ok\":%d,\"cosig_hex\":\"%s\",\"picks\":[",
                s_idx, winner.seq, winner.lt, wall_s*1e3, (t_pa_init+t_pa_lazy)*1e3, t_m7*1e3,
                t_t2*1e3, t_t3*1e3, t_t4*1e3, t_sign*1e3, (unsigned long long)m7_hashes, (ok_s & ok_p & ok_v & ok_d), cosig_hex);
        for (uint32_t k = 0; k < sp.k_slots; k++) fprintf(fo, "%d%s", winner.pick[k], (k + 1 < sp.k_slots) ? "," : "");
        fprintf(fo, "],\"subs\":[");
        for (uint32_t k = 1; k < sp.k_slots; k++) {
            fprintf(fo, "[");
            for (size_t j = 0; j < winner.sub[k].size(); j++) fprintf(fo, "%u%s", sp.entry[winner.sub[k][j]], (j + 1 < winner.sub[k].size()) ? "," : "");
            fprintf(fo, "]%s", (k + 1 < sp.k_slots) ? "," : "");
        }
        fprintf(fo, "]}%s\n", (s_idx + 1 < n_spends) ? "," : "");
    }
    fprintf(fo, "]}\n");
    fclose(fo); fclose(f);
    secp256k1_context_destroy(secp);
    return 0;
}
