#!/usr/bin/env python3
"""
Self-contained Direct-to-Miner Bare Legacy PQSB Compiler, Pure-Python secp256k1 Verifier,
and Bitcoin Core v32.1 Legacy SigVersion::BASE Script VM.

Builds on Espresso Systems' PQSB construction (zero soft forks, 100% unmodified Bitcoin Core v32.1
consensus: <= 201 non-push ops including dynamic OP_CHECKMULTISIG(VERIFY), <= 10,000 B scriptPubKey,
peak_stack <= 1,000, BIP-66 DERSIG, NULLDUMMY, mandatory OP_DEPTH).

Every profile embeds a mandatory fresh-key classical ECDSA Co-Signature (`<33B pk_co> OP_CHECKSIGVERIFY`),
uses OS CSPRNG (`secrets` / `os.urandom`) by default, and uses a 256-bit SHA-256 auxiliary hash chain
ending in a single 160-bit RIPEMD-160 commitment (zero intermediate 160-bit contraction, full parity
with original Espresso L124 across classical pre-quantum, post-quantum in-flight, and at-rest bounds).

IMPORTANT OPERATIONAL NOTE (One-Time Spend / CPFP Only):
  Each vault should be spent at most once. Although the classical ECDSA co-signature protects
  against classical attackers if a conflicting replacement (RBF) is ever signed, re-signing reveals
  extra PQSB openings to a future quantum attacker. Prefer CPFP on a change output for fee bumping.

Signer's nonce: pack_legacy_spec appends a fresh uniform 256-bit nonce in a zero-value OP_RETURN output at
signing time (as in the PQSB paper). The script and the scalar band are public, so without it whoever chose the
other outputs could compute the signer's digests, and from them the nonce, subsets and scalars it will disclose,
before the spend exists.

Supported co-signed profiles:
  - k5-124b-cs (Headline Co-Signed Default, 4 rules = parity with L124):
      K=164, N=210, 9,937 B script, 198/201 ops, 32 B x_e, ~128 b classical + 124.093 b PQSB.
  - k4-124b-cs (3-Rule Co-Signed Default, sSig <= 1,645 B <= 1,650 B):
      K=172, N=201, 9,989 B script, 197/201 ops, 28 B (224 b) x_e, ~128 b classical + 124.000 b PQSB.
  - k5-125b-cs (125-bit Pair-Ordered Co-Signed):
      K=162, N=212, 9,937 B script, 201/201 ops, 32 B x_e, ~128 b classical + 125.093 b PQSB.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import struct
import sys

# ---------------------------------------------------------------------------
# Bitcoin Script Opcodes & Consensus Limits
# ---------------------------------------------------------------------------
OP_0 = 0x00
OP_PUSHDATA1, OP_PUSHDATA2 = 0x4C, 0x4D
OP_1NEGATE = 0x4F
OP_1, OP_2, OP_16 = 0x51, 0x52, 0x60
OP_NOP = 0x61
OP_2OVER = 0x70
OP_DEPTH = 0x74
OP_DROP, OP_DUP, OP_OVER, OP_PICK, OP_ROLL = 0x75, 0x76, 0x78, 0x79, 0x7A
OP_SIZE, OP_EQUALVERIFY = 0x82, 0x88
OP_1SUB, OP_SUB, OP_MIN = 0x8C, 0x94, 0xA3
OP_RIPEMD160, OP_SHA1, OP_SHA256, OP_HASH160, OP_HASH256 = 0xA6, 0xA7, 0xA8, 0xA9, 0xAA
OP_CODESEPARATOR = 0xAB
OP_CHECKSIG, OP_CHECKSIGVERIFY = 0xAC, 0xAD
OP_CHECKMULTISIG, OP_CHECKMULTISIGVERIFY = 0xAE, 0xAF

MAX_OPS = 201
MAX_SCRIPT = 10_000
MAX_PUSH = 520
MAX_STACK = 1_000
MAX_STANDARD_SCRIPTSIG = 1_650

LEGACY_SPEC_MAGIC = 0x50514C47  # 'PQLG'

# 4-rung 256-bit SHA-256 chain ending in a single 160-bit RIPEMD-160 commitment for k=5:
# x_e (32 B) -SHA256-> u_2 (32 B) -SHA256-> u_3 (32 B) -SHA256-> u_4 (32 B) -R160-> C_e (20 B)
OPEN_OPS_K5 = {
    1: (OP_HASH256, OP_HASH160),
    2: (OP_SHA256, OP_HASH160),
    3: (OP_HASH160,),
    4: (OP_RIPEMD160,),
}

# 3-rung 256-bit SHA-256 chain ending in a single 160-bit RIPEMD-160 commitment for k=4
# (exact match to original Espresso L124):
# x_e (28 B) -SHA256-> u_2 (32 B) -SHA256-> u_3 (32 B) -R160-> C_e (20 B)
OPEN_OPS_K4 = {
    1: (OP_SHA256, OP_HASH160),
    2: (OP_HASH160,),
    3: (OP_RIPEMD160,),
}

# 58 curve x-coordinates below 128 used for 9-byte FindAndDelete dummy signatures
DUMMY_X = (
    1, 2, 3, 4, 6, 8, 12, 13, 14, 16, 20, 22, 25, 27, 32, 33, 38, 39, 43, 44,
    45, 47, 48, 52, 56, 57, 59, 61, 63, 64, 66, 69, 73, 74, 76, 77, 81, 82,
    83, 85, 88, 89, 90, 91, 95, 97, 102, 104, 106, 107, 110, 111, 112, 115,
    118, 119, 123, 126,
)


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def hash256(b: bytes) -> bytes:
    return sha256(sha256(b))


def rmd160(b: bytes) -> bytes:
    h = hashlib.new("ripemd160")
    h.update(b)
    return h.digest()


def hash160(b: bytes) -> bytes:
    return rmd160(sha256(b))


def sha1(b: bytes) -> bytes:
    return hashlib.sha1(b).digest()


def varint(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def push(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return bytes([OP_0])
    if n <= 75:
        return bytes([n]) + data
    if n <= 255:
        return bytes([OP_PUSHDATA1, n]) + data
    if n <= MAX_PUSH:
        return bytes([OP_PUSHDATA2]) + n.to_bytes(2, "little") + data
    raise ValueError("push > 520 bytes")


def encode_scriptnum(v: int) -> bytes:
    if v == 0:
        return b""
    out, a = bytearray(), abs(v)
    while a:
        out.append(a & 0xFF)
        a >>= 8
    if out[-1] & 0x80:
        out.append(0x80 if v < 0 else 0)
    elif v < 0:
        out[-1] |= 0x80
    return bytes(out)


def decode_scriptnum(b: bytes, max_len: int = 4) -> int:
    if len(b) > max_len:
        raise ValueError("CScriptNum overflow")
    if not b:
        return 0
    neg = (b[-1] & 0x80) != 0
    val = b[-1] & 0x7F
    for x in reversed(b[:-1]):
        val = (val << 8) | x
    return -val if neg else val


def num(v: int) -> bytes:
    if v == 0:
        return bytes([OP_0])
    if v == -1:
        return bytes([OP_1NEGATE])
    if 1 <= v <= 16:
        return bytes([OP_1 + v - 1])
    return push(encode_scriptnum(v))


def parse_script(script: bytes):
    i = 0
    n = len(script)
    while i < n:
        o = script[i]
        j = i + 1
        if 1 <= o <= 0x4B:
            j += o
        elif o == OP_PUSHDATA1:
            if i + 2 > n:
                raise ValueError("truncated OP_PUSHDATA1 length")
            j += 1 + script[i + 1]
        elif o == OP_PUSHDATA2:
            if i + 3 > n:
                raise ValueError("truncated OP_PUSHDATA2 length")
            j += 2 + int.from_bytes(script[i + 1 : i + 3], "little")
        elif o == 0x4E:
            if i + 5 > n:
                raise ValueError("truncated OP_PUSHDATA4 length")
            j += 4 + int.from_bytes(script[i + 1 : i + 5], "little")
        if j > n:
            raise ValueError("push runs past end of script")
        yield o, script[i:j]
        i = j


def strip_separators(script: bytes) -> bytes:
    return b"".join(item for o, item in parse_script(script) if o != OP_CODESEPARATOR)


def find_and_delete(script: bytes, sig: bytes) -> bytes:
    pat = push(sig)
    if pat not in script:
        return bytes(script)
    out, i = bytearray(), 0
    n = len(script)
    lp = len(pat)
    while i < n:
        while script[i : i + lp] == pat:
            i += lp
        if i >= n:
            break
        start = i
        o = script[i]
        i += 1
        if 1 <= o <= 0x4B:
            i += o
        elif o == OP_PUSHDATA1:
            if i + 1 > n:
                raise ValueError("truncated OP_PUSHDATA1 in find_and_delete")
            i += 1 + script[i]
        elif o == OP_PUSHDATA2:
            if i + 2 > n:
                raise ValueError("truncated OP_PUSHDATA2 in find_and_delete")
            i += 2 + int.from_bytes(script[i : i + 2], "little")
        elif o == 0x4E:
            if i + 4 > n:
                raise ValueError("truncated OP_PUSHDATA4 in find_and_delete")
            i += 4 + int.from_bytes(script[i : i + 4], "little")
        if i > n:
            raise ValueError("truncated push in find_and_delete")
        out += script[start:i]
    return bytes(out)


def count_ops(script: bytes) -> int:
    n, last = 0, None
    for o, _ in parse_script(script):
        if o > 0x60:
            n += 1
        if o in (OP_CHECKMULTISIG, OP_CHECKMULTISIGVERIFY):
            n += last if last is not None else 20
        last = (o - 0x50) if (0x51 <= o <= 0x60) else None
    return n


def is_strict_der(sig: bytes) -> bool:
    n = len(sig)
    if n < 9 or n > 73 or sig[0] != 0x30 or sig[1] != n - 3:
        return False
    lr = sig[3]
    if 5 + lr >= n:
        return False
    ls = sig[5 + lr]
    if lr + ls + 7 != n or sig[2] != 0x02 or lr == 0 or (sig[4] & 0x80):
        return False
    if lr > 1 and sig[4] == 0 and not (sig[5] & 0x80):
        return False
    if sig[lr + 4] != 0x02 or ls == 0 or (sig[lr + 6] & 0x80):
        return False
    if ls > 1 and sig[lr + 6] == 0 and not (sig[lr + 7] & 0x80):
        return False
    return True


def dummy_signatures(count: int) -> list[bytes]:
    xs = DUMMY_X
    out = [
        bytes([0x30, 0x06, 0x02, 0x01, xs[i % len(xs)], 0x02, 0x01, i // len(xs) + 1, 1])
        for i in range(count)
    ]
    assert len(set(out)) == count and all(x[7] < 0x80 for x in out)
    return out


# ---------------------------------------------------------------------------
# Pure-Python secp256k1 ECDSA & PQSB G/2 Predicate
# ---------------------------------------------------------------------------
SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP_HALF = SECP_N // 2
SECP_G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)
_JINF = (1, 1, 0)
_G_TABLE: list[list[tuple[int, int]]] = []


def _inv(a: int, m: int = SECP_N) -> int:
    return pow(a % m, -1, m)


def _jdbl(p: tuple[int, int, int]) -> tuple[int, int, int]:
    x, y, z = p
    yy = y * y % SECP_P
    s = 4 * x * yy % SECP_P
    m = 3 * x * x % SECP_P
    x3 = (m * m - 2 * s) % SECP_P
    return x3, (m * (s - x3) - 8 * yy * yy) % SECP_P, 2 * y * z % SECP_P


def _jadd(p: tuple[int, int, int], q: tuple[int, int, int]) -> tuple[int, int, int]:
    x1, y1, z1 = p
    x2, y2, z2 = q
    if not z1:
        return q
    if not z2:
        return p
    z1z1, z2z2 = z1 * z1 % SECP_P, z2 * z2 % SECP_P
    u1, s1 = x1 * z2z2 % SECP_P, y1 * z2 * z2z2 % SECP_P
    h, r = (x2 * z1z1 - u1) % SECP_P, (y2 * z1 * z1z1 - s1) % SECP_P
    if not h:
        return _jdbl(p) if not r else _JINF
    hh = h * h % SECP_P
    hhh, v = h * hh % SECP_P, u1 * hh % SECP_P
    x3 = (r * r - hhh - 2 * v) % SECP_P
    return x3, (r * (v - x3) - s1 * hhh) % SECP_P, h * z1 * z2 % SECP_P


def _jadd_affine(p: tuple[int, int, int], q: tuple[int, int]) -> tuple[int, int, int]:
    x1, y1, z1 = p
    x2, y2 = q
    if not z1:
        return x2, y2, 1
    z1z1 = z1 * z1 % SECP_P
    h, r = (x2 * z1z1 - x1) % SECP_P, (y2 * z1 * z1z1 - y1) % SECP_P
    if not h:
        return _jdbl(p) if not r else _JINF
    hh = h * h % SECP_P
    hhh, v = h * hh % SECP_P, x1 * hh % SECP_P
    x3 = (r * r - hhh - 2 * v) % SECP_P
    return x3, (r * (v - x3) - y1 * hhh) % SECP_P, h * z1 % SECP_P


def _affine(p: tuple[int, int, int]) -> tuple[int, int] | None:
    x, y, z = p
    if not z:
        return None
    zi = _inv(z, SECP_P)
    zz = zi * zi % SECP_P
    return x * zz % SECP_P, y * zz * zi % SECP_P


def _build_g_table() -> None:
    rows, base = [], (SECP_G[0], SECP_G[1], 1)
    for _ in range(64):
        row = [base]
        for _ in range(14):
            row.append(_jadd(row[-1], base))
        rows.append(row)
        base = _jadd(row[-1], base)
    flat = [pt for row in rows for pt in row]
    acc, partial = 1, []
    for _, _, z in flat:
        partial.append(acc)
        acc = acc * z % SECP_P
    acc = _inv(acc, SECP_P)
    out = [(0, 0)] * len(flat)
    for k in range(len(flat) - 1, -1, -1):
        x, y, z = flat[k]
        zi = acc * partial[k] % SECP_P
        acc = acc * z % SECP_P
        zz = zi * zi % SECP_P
        out[k] = (x * zz % SECP_P, y * zz * zi % SECP_P)
    _G_TABLE.extend(out[15 * i : 15 * i + 15] for i in range(64))


def ec_mul_g(k: int) -> tuple[int, int] | None:
    k %= SECP_N
    if not k:
        return None
    if not _G_TABLE:
        _build_g_table()
    out = _JINF
    for row in _G_TABLE:
        d = k & 15
        if d:
            out = _jadd_affine(out, row[d - 1])
        k >>= 4
        if not k:
            break
    return _affine(out)


def ec_mul_point(k: int, pt: tuple[int, int]) -> tuple[int, int] | None:
    k %= SECP_N
    if not k:
        return None
    one = (pt[0], pt[1], 1)
    table = [_JINF, one]
    for d in range(2, 16):
        table.append(_jdbl(table[d // 2]) if d % 2 == 0 else _jadd_affine(table[d - 1], pt))
    out = _JINF
    for shift in range((k.bit_length() + 3) // 4 * 4 - 4, -1, -4):
        out = _jdbl(_jdbl(_jdbl(_jdbl(out))))
        d = (k >> shift) & 15
        if d:
            out = _jadd(out, table[d])
    return _affine(out)


def ec_add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % SECP_P == 0:
            return None
        lam = 3 * x1 * x1 * _inv(2 * y1, SECP_P) % SECP_P
    else:
        lam = (y2 - y1) * _inv(x2 - x1, SECP_P) % SECP_P
    x3 = (lam * lam - x1 - x2) % SECP_P
    return x3, (lam * (x1 - x3) - y1) % SECP_P


def ec_neg(pt: tuple[int, int] | None) -> tuple[int, int] | None:
    return None if pt is None else (pt[0], (-pt[1]) % SECP_P)


def ec_lift_x(x: int) -> tuple[int, int]:
    ysq = (pow(x, 3, SECP_P) + 7) % SECP_P
    y = pow(ysq, (SECP_P + 1) // 4, SECP_P)
    assert y * y % SECP_P == ysq
    return x, (y if (y & 1) == 0 else SECP_P - y)


def ec_compress(pt: tuple[int, int]) -> bytes:
    return bytes([2 + (pt[1] & 1)]) + pt[0].to_bytes(32, "big")


def ec_decompress(b: bytes) -> tuple[int, int] | None:
    if len(b) != 33 or b[0] not in (2, 3):
        return None
    x = int.from_bytes(b[1:], "big")
    if x >= SECP_P:
        return None
    ysq = (pow(x, 3, SECP_P) + 7) % SECP_P
    y = pow(ysq, (SECP_P + 1) // 4, SECP_P)
    if y * y % SECP_P != ysq:
        return None
    if (y & 1) != (b[0] & 1):
        y = SECP_P - y
    return x, y


def der_int(v: int) -> bytes:
    raw = v.to_bytes((v.bit_length() + 7) // 8 or 1, "big")
    if raw[0] & 0x80:
        raw = b"\x00" + raw
    return bytes([0x02, len(raw)]) + raw


def der_sig(r: int, s: int, sighash: int = 0x01) -> bytes:
    body = der_int(r) + der_int(s)
    return bytes([0x30, len(body)]) + body + bytes([sighash])


def parse_der_sig(sig: bytes) -> tuple[int, int, int]:
    assert is_strict_der(sig)
    rl = sig[3]
    r = int.from_bytes(sig[4 : 4 + rl], "big")
    pos = 4 + rl
    sl = sig[pos + 1]
    s = int.from_bytes(sig[pos + 2 : pos + 2 + sl], "big")
    return r, s, sig[-1]


def ecdsa_verify(pk_bytes: bytes, z: int, sig_der: bytes, *, enforce_low_s: bool = True) -> bool:
    if not is_strict_der(sig_der):
        return False
    pt = ec_decompress(pk_bytes)
    if pt is None:
        return False
    r, s, _ = parse_der_sig(sig_der)
    s_max = SECP_HALF if enforce_low_s else (SECP_N - 1)
    if not (1 <= r < SECP_N and 1 <= s <= s_max):
        return False
    w = _inv(s, SECP_N)
    u1 = (z % SECP_N) * w % SECP_N
    u2 = r * w % SECP_N
    p = ec_add(ec_mul_g(u1), ec_mul_point(u2, pt))
    return p is not None and (p[0] % SECP_N) == r


def ecdsa_sign(sk: int, z: int) -> tuple[int, int]:
    """Deterministic RFC-6979 HMAC-SHA256 ECDSA signature over secp256k1, normalized to low-S."""
    assert 1 <= sk < SECP_N
    bx = sk.to_bytes(32, "big")
    bh = (z % SECP_N).to_bytes(32, "big")
    v = b"\x01" * 32
    k = b"\x00" * 32
    k = hmac.new(k, v + b"\x00" + bx + bh, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    k = hmac.new(k, v + b"\x01" + bx + bh, hashlib.sha256).digest()
    v = hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = hmac.new(k, v, hashlib.sha256).digest()
        nonce = int.from_bytes(v, "big")
        if 1 <= nonce < SECP_N:
            pt = ec_mul_g(nonce)
            if pt is not None:
                r = pt[0] % SECP_N
                if r != 0:
                    s = (_inv(nonce, SECP_N) * ((z % SECP_N) + r * sk)) % SECP_N
                    if s != 0:
                        if s > SECP_HALF:
                            s = SECP_N - s
                        return r, s
        k = hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = hmac.new(k, v, hashlib.sha256).digest()


K_HALF = (SECP_N + 1) // 2
R_POINT = ec_mul_g(K_HALF)
assert R_POINT is not None
R_X = R_POINT[0] % SECP_N
assert R_X == 0x3B78CE563F89A0ED9414F5AA28AD0D96D6795F9C63
R_X_INV = _inv(R_X, SECP_N)


def short_sig_bounds(D: int) -> tuple[int, int]:
    b = D - 28
    assert b >= 2
    return 1 << (8 * b - 9), (1 << (8 * b - 1)) - 1


def predicate_sign(z0: int, z1: int, s: int, D: int) -> int:
    a, L = short_sig_bounds(D)
    d = (z0 - z1) * 2 % SECP_N
    for e in (1, -1):
        t = (d + e * s) % SECP_N
        if a <= min(t, SECP_N - t) <= L:
            return e
    return 0


def predicate_items(z0: int, z1: int, s: int, e: int) -> tuple[bytes, bytes, bytes] | None:
    t = ((z0 - z1) * 2 + e * s) % SECP_N
    c = e * s * K_HALF % SECP_N
    a = (c - z1) * R_X_INV % SECP_N
    b = (-c - z0) * R_X_INV % SECP_N
    if a == 0 or b == 0:
        return None
    pk_a = ec_mul_g(a)
    pk_b = ec_mul_g(b)
    if pk_a is None or pk_b is None:
        return None
    return der_sig(R_X, min(t, SECP_N - t)), ec_compress(pk_a), ec_compress(pk_b)


def dummy_key(sig: bytes, z: int) -> bytes:
    """Compute the compressed pubkey under which a 9-byte dummy signature verifies at digest z."""
    x, y = sig[4], sig[7]
    pt = ec_mul_point(_inv(x, SECP_N), ec_add(ec_mul_point(y, ec_lift_x(x)), ec_neg(ec_mul_g(z))))
    assert pt is not None
    pk = ec_compress(pt)
    assert ecdsa_verify(pk, z, sig)
    return pk


# ---------------------------------------------------------------------------
# Legacy SigVersion::BASE Transaction & Strict Bitcoin Script VM
# ---------------------------------------------------------------------------
class LegacyTx:
    def __init__(
        self,
        txid_hex: str,
        vout: int,
        sequence: int,
        locktime: int,
        outputs: list[tuple[int, bytes]],
        *,
        extra_inputs: list[tuple[str, int, int, bytes]] | None = None,
    ):
        self.version = 1
        self.txid_hex = txid_hex
        self.vout = vout
        self.sequence = sequence
        self.locktime = locktime
        self.outputs = list(outputs)
        self.script_sig: bytes = b""
        # Optional additional inputs (txid_hex, vout, sequence, script_sig) for multi-input sighash tests
        self.extra_inputs: list[tuple[str, int, int, bytes]] = list(extra_inputs) if extra_inputs else []

    def _all_inputs(self) -> list[tuple[str, int, int, bytes]]:
        return [(self.txid_hex, self.vout, self.sequence, self.script_sig)] + self.extra_inputs

    def outpoint_bytes(self) -> bytes:
        return bytes.fromhex(self.txid_hex)[::-1] + struct.pack("<I", self.vout)

    def head_bytes(self) -> bytes:
        assert not self.extra_inputs, "head_bytes() is for single-input bare legacy spends"
        return struct.pack("<i", self.version) + b"\x01" + self.outpoint_bytes()

    def outs_bytes(self) -> bytes:
        return varint(len(self.outputs)) + b"".join(
            struct.pack("<Q", amt) + varint(len(spk)) + spk for amt, spk in self.outputs
        )

    def legacy_digest(self, script_code: bytes, sighash: int = 1, vin: int = 0) -> int:
        """Exact Bitcoin Core SignatureHash (SigVersion::BASE) supporting ALL/NONE/SINGLE/ANYONECANPAY & multi-input."""
        inputs = self._all_inputs()
        assert 0 <= vin < len(inputs)
        base_type = sighash & 0x1F
        anyone = (sighash & 0x80) != 0

        # Bitcoin consensus quirk: SIGHASH_SINGLE with vin >= len(outputs) returns uint256::ONE
        if base_type == 0x03 and vin >= len(self.outputs):
            return 1

        if anyone:
            tx_in_list = [(vin, inputs[vin])]
        else:
            tx_in_list = list(enumerate(inputs))

        in_ser = bytearray(varint(len(tx_in_list)))
        for idx, (tid, vo, seq, _) in tx_in_list:
            in_ser += bytes.fromhex(tid)[::-1] + struct.pack("<I", vo)
            if idx == vin:
                in_ser += varint(len(script_code)) + script_code
                in_ser += struct.pack("<I", seq)
            else:
                in_ser += b"\x00"
                in_ser += struct.pack("<I", 0 if base_type in (0x02, 0x03) else seq)

        if base_type == 0x02:  # SIGHASH_NONE
            out_ser = b"\x00"
        elif base_type == 0x03:  # SIGHASH_SINGLE
            out_ser = bytearray(varint(vin + 1))
            for oi in range(vin):
                out_ser += struct.pack("<Q", 0xFFFFFFFFFFFFFFFF) + b"\x00"
            amt, spk = self.outputs[vin]
            out_ser += struct.pack("<Q", amt) + varint(len(spk)) + spk
            out_ser = bytes(out_ser)
        else:  # SIGHASH_ALL (and any non-NONE/SINGLE value per Bitcoin consensus)
            out_ser = self.outs_bytes()

        msg = (
            struct.pack("<i", self.version)
            + bytes(in_ser)
            + out_ser
            + struct.pack("<II", self.locktime, sighash)
        )
        return int.from_bytes(hash256(msg), "big") % SECP_N

    def serialize(self) -> bytes:
        inputs = self._all_inputs()
        in_ser = bytearray(varint(len(inputs)))
        for tid, vo, seq, ssig in inputs:
            in_ser += bytes.fromhex(tid)[::-1] + struct.pack("<I", vo)
            in_ser += varint(len(ssig)) + ssig + struct.pack("<I", seq)
        return (
            struct.pack("<i", self.version)
            + bytes(in_ser)
            + self.outs_bytes()
            + struct.pack("<I", self.locktime)
        )

    def txid(self) -> str:
        return hash256(self.serialize())[::-1].hex()


def eval_legacy_vm(
    tx: LegacyTx,
    script_pubkey: bytes,
    *,
    strict_policy: bool = True,
    vin: int = 0,
) -> tuple[bool, str, int, int, int]:
    """
    Execute a legacy SigVersion::BASE spend (scriptSig followed by scriptPubKey) under Bitcoin Core v32.1 rules:
      - Consensus checks (always enforced):
          <= 10,000 B scriptPubKey, <= 201 ops (incl. dynamic CHECKMULTISIG(VERIFY)), peak_stack <= 1,000,
          real OP_CODESEPARATOR + FindAndDelete before every CHECKSIG(VERIFY) / CHECKMULTISIG(VERIFY),
          BIP-66 DERSIG, NULLDUMMY, and pure-Python secp256k1 ECDSA verification.
      - Standardness / honest-spend checks (enforced when strict_policy=True; policy-only, NOT consensus):
          push-only scriptSig, LOW_S signature normalization, and compressed 33-byte pubkeys.
    Returns (ok, reason, ops, peak_stack, ecdsa_checked).
    """
    if len(script_pubkey) > MAX_SCRIPT:
        return False, "SCRIPT_SIZE", 0, 0, 0

    def cast_bool(b: bytes) -> bool:
        for i, x in enumerate(b):
            if x != 0:
                return not (i == len(b) - 1 and x == 0x80)
        return False

    # 1. Execute push-only scriptSig
    stk: list[bytes] = []
    inputs = tx._all_inputs()
    if not (0 <= vin < len(inputs)):
        return False, "BAD_VIN", 0, 0, 0
    in_script_sig = inputs[vin][3]
    try:
        for o, item in parse_script(in_script_sig):
            if o == OP_0:
                stk.append(b"")
            elif 1 <= o <= 0x4B:
                stk.append(item[1:])
            elif o == OP_PUSHDATA1:
                stk.append(item[2:])
            elif o == OP_PUSHDATA2:
                stk.append(item[3:])
            elif o == 0x4E:
                stk.append(item[5:])
            elif o == OP_1NEGATE:
                stk.append(b"\x81")
            elif OP_1 <= o <= OP_16:
                stk.append(bytes([o - 0x50]))
            else:
                return False, "SCRIPTSIG_NOT_PUSHONLY", 0, len(stk), 0
            if len(stk[-1]) > MAX_PUSH:
                return False, "PUSH_SIZE", 0, len(stk), 0
    except Exception as exc:
        return False, f"BAD_SCRIPTSIG: {exc}", 0, len(stk), 0

    # 2. Execute scriptPubKey
    ops = 0
    peak = len(stk)
    ecdsa_cnt = 0
    last_cs = 0
    pc = 0
    n = len(script_pubkey)
    try:
        while pc < n:
            o = script_pubkey[pc]
            pc += 1
            if o <= 0x4E:
                if o == 0:
                    data = b""
                elif o <= 0x4B:
                    if pc + o > n:
                        return False, "BAD_PUSH_TRUNCATED", ops, peak, ecdsa_cnt
                    data = script_pubkey[pc : pc + o]
                    pc += o
                elif o == OP_PUSHDATA1:
                    if pc + 1 > n:
                        return False, "BAD_PUSHDATA1_TRUNCATED", ops, peak, ecdsa_cnt
                    ln = script_pubkey[pc]
                    pc += 1
                    if pc + ln > n:
                        return False, "BAD_PUSHDATA1_TRUNCATED", ops, peak, ecdsa_cnt
                    data = script_pubkey[pc : pc + ln]
                    pc += ln
                elif o == OP_PUSHDATA2:
                    if pc + 2 > n:
                        return False, "BAD_PUSHDATA2_TRUNCATED", ops, peak, ecdsa_cnt
                    ln = int.from_bytes(script_pubkey[pc : pc + 2], "little")
                    pc += 2
                    if pc + ln > n:
                        return False, "BAD_PUSHDATA2_TRUNCATED", ops, peak, ecdsa_cnt
                    data = script_pubkey[pc : pc + ln]
                    pc += ln
                else:
                    if pc + 4 > n:
                        return False, "BAD_PUSHDATA4_TRUNCATED", ops, peak, ecdsa_cnt
                    ln = int.from_bytes(script_pubkey[pc : pc + 4], "little")
                    pc += 4
                    if pc + ln > n:
                        return False, "BAD_PUSHDATA4_TRUNCATED", ops, peak, ecdsa_cnt
                    data = script_pubkey[pc : pc + ln]
                    pc += ln
                if len(data) > MAX_PUSH:
                    return False, "PUSH_SIZE", ops, peak, ecdsa_cnt
                stk.append(data)
            else:
                if o > 0x60:
                    ops += 1
                    if ops > MAX_OPS:
                        return False, f"OP_COUNT ({ops})", ops, peak, ecdsa_cnt
                if o == OP_1NEGATE:
                    stk.append(b"\x81")
                elif OP_1 <= o <= OP_16:
                    stk.append(bytes([o - 0x50]))
                elif o == OP_NOP:
                    pass
                elif o == OP_DEPTH:
                    stk.append(encode_scriptnum(len(stk)))
                elif o == OP_DROP:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.pop()
                elif o == OP_DUP:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(stk[-1])
                elif o == OP_OVER:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(stk[-2])
                elif o == OP_2OVER:
                    if len(stk) < 4:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.extend([stk[-4], stk[-3]])
                elif o == OP_PICK:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    d = decode_scriptnum(stk.pop())
                    if d < 0 or d >= len(stk):
                        return False, f"PICK_OOB {d}", ops, peak, ecdsa_cnt
                    stk.append(stk[-1 - d])
                elif o == OP_ROLL:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    d = decode_scriptnum(stk.pop())
                    if d < 0 or d >= len(stk):
                        return False, f"ROLL_OOB {d}", ops, peak, ecdsa_cnt
                    stk.append(stk.pop(-1 - d))
                elif o == OP_SIZE:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(encode_scriptnum(len(stk[-1])))
                elif o == OP_EQUALVERIFY:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    if stk.pop() != stk.pop():
                        return False, "EQUALVERIFY", ops, peak, ecdsa_cnt
                elif o == OP_1SUB:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(encode_scriptnum(decode_scriptnum(stk.pop()) - 1))
                elif o == OP_SUB:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    b = decode_scriptnum(stk.pop())
                    a = decode_scriptnum(stk.pop())
                    stk.append(encode_scriptnum(a - b))
                elif o == OP_MIN:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    b = decode_scriptnum(stk.pop())
                    a = decode_scriptnum(stk.pop())
                    stk.append(encode_scriptnum(min(a, b)))
                elif o == OP_RIPEMD160:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(rmd160(stk.pop()))
                elif o == OP_SHA1:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(sha1(stk.pop()))
                elif o == OP_SHA256:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(sha256(stk.pop()))
                elif o == OP_HASH160:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(hash160(stk.pop()))
                elif o == OP_HASH256:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    stk.append(hash256(stk.pop()))
                elif o == OP_CODESEPARATOR:
                    last_cs = pc
                elif o in (OP_CHECKSIG, OP_CHECKSIGVERIFY):
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    pk = stk.pop()
                    sig = stk.pop()
                    if sig and not is_strict_der(sig):
                        return False, "DERSIG", ops, peak, ecdsa_cnt
                    code = find_and_delete(strip_separators(script_pubkey[last_cs:]), sig) if sig else b""
                    z = tx.legacy_digest(code, sig[-1], vin=vin) if sig else 0
                    ok = bool(sig) and ecdsa_verify(pk, z, sig, enforce_low_s=strict_policy)
                    ecdsa_cnt += 1
                    if o == OP_CHECKSIGVERIFY:
                        if not ok:
                            return False, "CHECKSIGVERIFY", ops, peak, ecdsa_cnt
                    else:
                        stk.append(b"\x01" if ok else b"")
                elif o in (OP_CHECKMULTISIG, OP_CHECKMULTISIGVERIFY):
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    nk = decode_scriptnum(stk.pop())
                    if nk < 0 or nk > 20:
                        return False, "PUBKEY_COUNT", ops, peak, ecdsa_cnt
                    ops += nk
                    if ops > MAX_OPS:
                        return False, f"OP_COUNT ({ops})", ops, peak, ecdsa_cnt
                    if len(stk) < nk + 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    pks = [stk.pop() for _ in range(nk)]
                    ns = decode_scriptnum(stk.pop())
                    if ns < 0 or ns > nk:
                        return False, "SIG_COUNT", ops, peak, ecdsa_cnt
                    if len(stk) < ns + 1:
                        return False, "STACK_UNDERFLOW", ops, peak, ecdsa_cnt
                    sigs = [stk.pop() for _ in range(ns)]
                    dummy = stk.pop()
                    if dummy != b"":
                        return False, "NULLDUMMY", ops, peak, ecdsa_cnt
                    code = strip_separators(script_pubkey[last_cs:])
                    for sg in sigs:
                        if sg:
                            code = find_and_delete(code, sg)
                    ok = True
                    ki = 0
                    for sg in sigs:
                        if sg and not is_strict_der(sg):
                            return False, "CMS_DERSIG", ops, peak, ecdsa_cnt
                        matched = False
                        z = tx.legacy_digest(code, sg[-1], vin=vin) if sg else 0
                        while ki < nk:
                            pk = pks[ki]
                            ki += 1
                            ecdsa_cnt += 1
                            if sg and ecdsa_verify(pk, z, sg, enforce_low_s=strict_policy):
                                matched = True
                                break
                        if not matched:
                            ok = False
                            break
                    if o == OP_CHECKMULTISIGVERIFY:
                        if not ok:
                            return False, "CHECKMULTISIGVERIFY", ops, peak, ecdsa_cnt
                    else:
                        stk.append(b"\x01" if ok else b"")
                else:
                    return False, f"UNSUPPORTED_OP_0x{o:02x}", ops, peak, ecdsa_cnt
            if len(stk) > peak:
                peak = len(stk)
            if peak > MAX_STACK:
                return False, "STACK_SIZE", ops, peak, ecdsa_cnt
        if not stk or not cast_bool(stk[-1]):
            return False, "EVAL_FALSE", ops, peak, ecdsa_cnt
        return True, "OK", ops, peak, ecdsa_cnt
    except Exception as exc:
        return False, str(exc), ops, peak, ecdsa_cnt


# ---------------------------------------------------------------------------
# Stack Model & Finalized Bare Legacy K5 Vault Compiler
# ---------------------------------------------------------------------------
class _Stack:
    def __init__(self, labels: list[tuple]):
        self.s = list(labels)

    def depth(self, x) -> int:
        return len(self.s) - 1 - self.s.index(x)

    def push(self, x) -> None:
        self.s.append(x)

    def roll(self, x) -> int:
        d = self.depth(x)
        self.s.append(self.s.pop(len(self.s) - 1 - d))
        return d

    def pick(self, x, copy) -> int:
        d = self.depth(x)
        self.s.append(copy)
        return d

    def pop(self, n: int):
        out = self.s[len(self.s) - n :]
        del self.s[len(self.s) - n :]
        return out


def _make_pad_any(pad_len: int) -> bytes:
    assert 1 <= pad_len <= 140 and pad_len not in (33, 65)
    b = bytes([0x42]) * pad_len
    assert not is_strict_der(b)
    return b


def _solve_pad_for_rem(cur_len_with_pad1: int, target_rem: int, max_extra: int) -> int:
    for pl in range(1, 141):
        if pl in (33, 65):
            continue
        delta = len(push(b"\x42" * pl)) - 2
        if delta > max_extra:
            continue
        if (24 + cur_len_with_pad1 + delta) % 64 == target_rem:
            return pl
    raise RuntimeError(f"Cannot align codeV={cur_len_with_pad1} to rem={target_rem}")


def _solve_pre_drop_for_remW(cur_codeW_len: int, target_remW: int, max_extra: int) -> int:
    if (24 + cur_codeW_len) % 64 == target_remW:
        return 0
    for pl in range(1, 141):
        if pl in (33, 65):
            continue
        extra = len(push(b"\x42" * pl)) + 1
        if extra > max_extra:
            continue
        if (24 + cur_codeW_len + extra) % 64 == target_remW:
            return pl
    raise RuntimeError(f"Cannot align codeW={cur_codeW_len} to remW={target_remW}")


def _assert_pub_sealed(stack_labels: list, target_lbl: tuple, D_i: int, gate_name: str) -> None:
    n = len(stack_labels)
    assert D_i < n and stack_labels[n - 1 - D_i] == target_lbl, f"{gate_name}: depth {D_i} mismatch"
    for idx, lbl in enumerate(stack_labels):
        d = n - 1 - idx
        if isinstance(lbl, tuple) and lbl[0] == "pub":
            assert d <= 23, f"{gate_name}: dummy key {lbl} at depth {d} > 23"
    for L in range(D_i + 1, min(74, n)):
        lbl = stack_labels[n - 1 - L]
        if isinstance(lbl, tuple) and lbl[0] in ("A", "B", "pub"):
            assert lbl in (("B", 0), ("A", 1), ("A", 2), ("A", 3)), f"{gate_name}: unexpected pubkey at {L}"


class _Sha256TestDrbg:
    """Test-vector-only SHA-256 counter DRBG (explicit opt-in; production uses OS CSPRNG)."""

    def __init__(self, seed: int | str):
        self._key = hashlib.sha256(f"pqsb-legacy-insecure-test-drbg:{seed}".encode()).digest()
        self._ctr = 0

    def randbytes(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            out += hashlib.sha256(self._key + struct.pack("<Q", self._ctr)).digest()
            self._ctr += 1
        return bytes(out[:n])

    def randbelow(self, upper: int) -> int:
        assert upper > 0
        nbytes = (upper.bit_length() + 7) // 8
        mask = (1 << (nbytes * 8)) - 1
        limit = mask - ((mask + 1) % upper)
        while True:
            val = int.from_bytes(self.randbytes(nbytes), "big")
            if val <= limit:
                return val % upper

    def shuffle(self, seq: list) -> None:
        for i in range(len(seq) - 1, 0, -1):
            j = self.randbelow(i + 1)
            seq[i], seq[j] = seq[j], seq[i]


LEGACY_PROFILES = {
    "k5-124b-cs": {
        "name": "k5-124b-cs",
        "family": "k5",
        "description": "Headline co-signed 124.1-bit vault (~128 b ECDSA + 124.093 b PQSB, 9,937 B, 198/201 ops, 4 rules)",
        "K": 164,
        "N": 210,
        "order_mode": "none",
        "cosig": True,
        "x_bytes": 32,
        "limit": 10_000,
        "target_remW": 40,
        "target_remV": 20,
        "band_stop": 75,
        "t3_thresh": 5,
    },
    "k4-124b-cs": {
        "name": "k4-124b-cs",
        "family": "k4",
        "description": "3-rule co-signed 124.0-bit vault (~128 b ECDSA + 124.000 b PQSB, 9,989 B, 197/201 ops, sSig <= 1,645 B)",
        "K": 172,
        "N": 201,
        "order_mode": "P0123",
        "cosig": True,
        "x_bytes": 28,
        "limit": 10_000,
        "target_remW": 28,
        "target_remV": 28,
        "band_stop": 64,
        "v4_max": 3,
        "cut0_pct": 40,
    },
    "k5-125b-cs": {
        "name": "k5-125b-cs",
        "family": "k5",
        "description": "125.1-bit pair-ordered co-signed vault (~128 b ECDSA + 125.093 b PQSB, 9,937 B, 201/201 ops, 4 rules)",
        "K": 162,
        "N": 212,
        "order_mode": "pair",
        "cosig": True,
        "x_bytes": 32,
        "limit": 10_000,
        "target_remW": 40,
        "target_remV": 20,
        "band_stop": 75,
        "t3_thresh": 5,
    },
}


def _make_rng(insecure_test_seed: int | str | None):
    if insecure_test_seed is not None:
        print(
            f"WARNING: Using INSECURE deterministic test seed ({insecure_test_seed!r}). "
            "NEVER use deterministic seeds for real funds!",
            file=sys.stderr,
        )
        drbg = _Sha256TestDrbg(insecure_test_seed)
        return drbg.randbelow, drbg.randbytes, drbg.shuffle
    sys_rng = secrets.SystemRandom()
    return secrets.randbelow, os.urandom, sys_rng.shuffle


class LegacyK5Vault:
    """
    Co-signed Zero-OP_MIN Global Top-Pubkey Anti-Steal + OP_SIZE OP_PICK k=5 Dual-Hub Bare Legacy Vault
    with ~128 b classical ECDSA Head Co-Signature, 256-bit SHA-256 aux hash chain (32 B x_e),
    independent dual-hub alignment (remW=40, remV=20), and tight Range-Gate scalar placement.
    """

    def __init__(
        self,
        name: str,
        scalars_main: list[int],
        secrets_: list[bytes],
        order_mode: str = "none",
        *,
        key: int | None = None,
        cosig: bool = True,
        max_script_limit: int = MAX_SCRIPT,
        target_remW: int = 40,
        target_remV: int = 20,
    ):
        self.name = name
        self.k_slots = 5
        self.spent_by: str | None = None
        self.D = (57, 57, 57, 56, 56)
        self.t = (2, 2, 4, 3)
        self.order_mode = order_mode
        self.cosig = cosig
        self.key = key
        if cosig:
            assert key is not None and 1 <= key < SECP_N, "cosig=True requires a valid secp256k1 private key"
            pt_co = ec_mul_g(key)
            assert pt_co is not None
            self.pub: bytes | None = ec_compress(pt_co)
        else:
            self.pub = None
        self.max_script_limit = max_script_limit
        self.s_main = list(scalars_main)
        self.N_main = len(self.s_main)
        self.sigmas_main = [der_sig(R_X, x) for x in self.s_main]
        self.scoms_main = [sha1(g) for g in self.sigmas_main]

        self.x = list(secrets_)
        self.K = len(self.x)
        self.x_bytes = len(self.x[0])
        u2_list = [sha256(x) for x in self.x]
        u3_list = [sha256(u2) for u2 in u2_list]
        u4_list = [sha256(u3) for u3 in u3_list]
        self.opens = {
            1: list(self.x),
            2: u2_list,
            3: u3_list,
            4: u4_list,
        }
        self.coms = [rmd160(u4) for u4 in u4_list]
        self.J = dummy_signatures(self.K)

        self.pad_len = 1
        self.pre_drop_len = 0
        self.build()

        # Align remV via 0-op FLOOR_PAD, then remW via 1-op <pre_pad> OP_DROP
        codeV0 = strip_separators(self.script[self.v0 :])
        self.pad_len = _solve_pad_for_rem(len(codeV0), target_remV, self.max_script_limit - len(self.script))
        self.build()

        codeW1 = strip_separators(self.script)
        pl_pre = _solve_pre_drop_for_remW(len(codeW1), target_remW, self.max_script_limit - len(self.script))
        if pl_pre > 0:
            assert self.ops() + 1 <= MAX_OPS, f"{name}: pre_drop exceeds 201 ops ({self.ops() + 1})"
            self.pre_drop_len = pl_pre
            self.build()

        self.check_setup()
        codeW = strip_separators(self.script)
        codeV = strip_separators(self.script[self.v0 :])
        self.remW = (24 + len(codeW)) % 64
        self.remV = (24 + len(codeV)) % 64
        self.ps_t4 = (44 + len(codeV) - 10 * self.t[2]) % 64
        self.ps_t3 = (44 + len(codeV) - 10 * self.t[3]) % 64
        assert self.remW == target_remW and self.remV == target_remV
        assert self.ps_t4 <= 11 and self.ps_t3 <= 11

    @classmethod
    def from_profile(
        cls,
        profile_name: str = "k5-124b-cs",
        *,
        insecure_test_seed: int | str | None = None,
    ) -> "LegacyK5Vault":
        if profile_name not in LEGACY_PROFILES or LEGACY_PROFILES[profile_name]["family"] != "k5":
            raise ValueError(f"Unknown k5 profile {profile_name!r}")
        cfg = LEGACY_PROFILES[profile_name]
        randbelow, randbytes, shuffle = _make_rng(insecure_test_seed)
        K, N_main = cfg["K"], cfg["N"]
        x_bytes = cfg["x_bytes"]
        L = short_sig_bounds(57)[1]  # 2^231 - 1
        lo = max(L + 1, 1 << 239)
        hi = (1 << 241) - 1 - L
        width = (hi - lo + 1) // N_main
        assert width - 2 * L - 1 >= (1 << 228)

        seen: set[bytes] = set()
        cells = list(range(N_main))
        shuffle(cells)
        s_main: list[int] = []
        for c in cells:
            while True:
                s = lo + c * width + randbelow(width - 2 * L - 1)
                g = der_sig(R_X, s)
                if len(g) != 59:
                    continue
                h = sha1(g)
                if not is_strict_der(h) and h not in seen:
                    break
            seen.add(h)
            s_main.append(s)

        xs: list[bytes] = []
        while len(xs) < K:
            x = randbytes(x_bytes)
            c = hash160(hash256(x))
            if not is_strict_der(c) and c not in seen:
                xs.append(x)
                seen.add(c)

        key = (1 + randbelow(SECP_N - 1)) if cfg["cosig"] else None
        return cls(
            name=profile_name,
            scalars_main=s_main,
            secrets_=xs,
            order_mode=cfg["order_mode"],
            key=key,
            cosig=cfg["cosig"],
            max_script_limit=cfg["limit"],
            target_remW=cfg["target_remW"],
            target_remV=cfg["target_remV"],
        )

    def witness_labels(self) -> list[tuple]:
        out: list[tuple] = [("mi", 0), ("B", 0), ("A", 1), ("A", 3), ("A", 2), ("A", 4)]
        for i in (1, 2, 3, 4):
            for k in range(self.t[i - 1]):
                out.append(("open", i, k))
        for i in (1, 2, 3, 4):
            for k in range(self.t[i - 1]):
                out.append(("idx", i, k))
        out += [("mi", 1), ("mi", 2), ("mi", 3), ("mi", 4)]
        out += [("T", 1), ("T", 2), ("T", 3), ("T", 4)]
        out += [("S", 0), ("S", 1), ("S", 4)]
        out += [("B", 1), ("B", 4)]
        for i in (1, 2, 3, 4):
            for k in range(self.t[i - 1]):
                out.append(("pub", i, k))
        out += [("S", 2), ("B", 2), ("S", 3), ("B", 3), ("T", 0), ("A", 0)]
        assert len(out) == 58
        if self.cosig:
            out.append(("cosig",))
        return out

    def build(self) -> None:
        t1, t2, t3, t4 = self.t
        if self.order_mode == "none":
            picks_a = [0, 1, 2, 3, 4]
            picks_b = [self.N_main - 1, self.N_main - 2, self.N_main - 3, self.N_main - 4, self.N_main - 5]
        else:  # pair: picks[1] > picks[2]
            picks_a = [0, self.N_main - 1, self.N_main - 2, 3, 4]
            picks_b = [self.N_main - 1, 2, 1, 3, 4]

        subs_a = [
            list(range(1, t1 + 1)),
            list(range(t1 + 1, t1 + t2 + 1)),
            list(range(t1 + t2 + 1, t1 + t2 + t3 + 1)),
            list(range(t1 + t2 + t3 + 1, t1 + t2 + t3 + t4 + 1)),
        ]
        K = self.K
        subs_b = [
            list(range(K, K - t1, -1)),
            list(range(K - t1, K - t1 - t2, -1)),
            list(range(K - t1 - t2, K - t1 - t2 - t3, -1)),
            list(range(K - t1 - t2 - t3, K - t1 - t2 - t3 - t4, -1)),
        ]
        self.script, self.v0, self.consts, _, self.peak_stack = self._layout((picks_a, subs_a))
        s2, v0_2, _, _, _ = self._layout((picks_b, subs_b))
        assert s2 == self.script and v0_2 == self.v0

    def _layout(self, chosen):
        picks, subs = chosen
        st = _Stack(self.witness_labels())
        peak = len(st.s)
        s = bytearray()
        op = lambda *o: s.extend(bytes(o))
        consts, honest = {}, {}

        def track():
            nonlocal peak
            if len(st.s) > peak:
                peak = len(st.s)

        # 1. Mandatory OP_DEPTH anti-stuffing guard + classical ECDSA Co-Signature
        op(OP_DEPTH)
        s += num(len(self.witness_labels()))
        op(OP_EQUALVERIFY)
        if self.cosig:
            assert self.pub is not None
            s += push(self.pub)
            op(OP_CHECKSIGVERIFY)
            st.pop(1)
        assert len(st.s) == 58

        # 2. Hub @W checks (T0, T1, T3 via OP_SIZE OP_PICK)
        s += num(st.pick(("S", 0), "S0c")); op(OP_PICK); track()
        op(OP_OVER); st.push("A0c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        op(OP_2OVER); st.push("S3c"); st.push("B3c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        op(OP_OVER); st.push("T0c"); track()
        _assert_pub_sealed(st.s, ("B", 0), self.D[0], f"{self.name}/T0@W")
        op(OP_SIZE, OP_PICK); st.push("B0c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        s += num(st.pick(("S", 1), "S1c")); op(OP_PICK); track()
        s += num(st.pick(("T", 1), "T1c")); op(OP_PICK); track()
        _assert_pub_sealed(st.s, ("A", 1), self.D[1], f"{self.name}/T1@W")
        op(OP_SIZE, OP_PICK); st.push("A1c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        s += num(st.pick(("T", 3), "T3c")); op(OP_PICK); track()
        _assert_pub_sealed(st.s, ("A", 3), self.D[3], f"{self.name}/T3@W")
        op(OP_SIZE, OP_PICK); st.push("A3c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        s += num(st.pick(("B", 1), "B1c")); op(OP_PICK); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        # 3. Optional <pre_pad> OP_DROP dual-hub alignment + OP_CODESEPARATOR -> Hub @V
        if self.pre_drop_len > 0:
            s += push(_make_pad_any(self.pre_drop_len))
            op(OP_DROP)
        op(OP_CODESEPARATOR)
        v0 = len(s)

        # 4. Hub @V checks + push scalar SHA-1 commitments
        op(OP_CHECKSIGVERIFY); st.pop(2)
        op(OP_2OVER); st.push("S2c"); st.push("B2c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)
        s += num(st.pick(("S", 4), "S4c")); op(OP_PICK); track()
        s += num(st.pick(("B", 4), "B4c")); op(OP_PICK); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)
        s += num(st.pick(("S", 0), "S0c")); op(OP_PICK); track()
        s += num(st.roll(("B", 0))); op(OP_ROLL)
        op(OP_CHECKSIGVERIFY); st.pop(2)

        idx_A2 = st.s.index(("A", 2))
        idx_A4 = st.s.index(("A", 4))
        cur_h = len(st.s)
        k_P_2 = self.D[2] - (cur_h - idx_A2)
        k_P_4 = self.D[4] - (cur_h - idx_A4)
        pushed_P = 0
        for kp_target, slot_g in sorted([(k_P_2, 2), (k_P_4, 4)]):
            while pushed_P < kp_target:
                j = self.N_main - 1 - pushed_P
                s += push(self.scoms_main[j]); st.push(("P", j))
                pushed_P += 1
            track()
            s += num(st.pick(("T", slot_g), f"T{slot_g}c")); op(OP_PICK); track()
            _assert_pub_sealed(st.s, ("A", slot_g), self.D[slot_g], f"{self.name}/T{slot_g}@V")
            op(OP_SIZE, OP_PICK); st.push(f"A{slot_g}c"); track()
            op(OP_CHECKSIGVERIFY); st.pop(2)

        while pushed_P < self.N_main:
            j = self.N_main - 1 - pushed_P
            s += push(self.scoms_main[j]); st.push(("P", j))
            pushed_P += 1
        track()

        # 5. Zero-OP_MIN scalar opening verification
        def check_unordered(slot_i: int):
            d = st.roll(("mi", slot_i)); s.extend(num(d)); op(OP_ROLL)
            op(OP_ROLL); st.pop(1)
            mv = st.depth(("P", picks[slot_i]))
            honest[("mi", slot_i)] = mv
            st.roll(("P", picks[slot_i]))
            d = st.pick(("S", slot_i), f"Sx{slot_i}"); s.extend(num(d)); op(OP_PICK); track()
            op(OP_SHA1, OP_EQUALVERIFY); st.pop(2)

        def check_pair(s0: int, s1: int):
            d = st.roll(("mi", s0)); s.extend(num(d)); op(OP_ROLL)
            st.s[-1] = f"m{s0}"
            m_prev = st.depth(("P", picks[s0]))
            honest[("mi", s0)] = m_prev
            op(OP_DUP); st.push(f"m{s0}_dup"); track()
            op(OP_ROLL); st.pop(1)
            st.roll(("P", picks[s0]))
            d = st.pick(("S", s0), f"Sx{s0}"); s.extend(num(d)); op(OP_PICK); track()
            op(OP_SHA1, OP_EQUALVERIFY); st.pop(2)

            op(OP_2, OP_SUB)
            d = st.roll(("mi", s1)); s.extend(num(d)); op(OP_ROLL)
            op(OP_MIN); st.pop(1)
            op(OP_ROLL); st.pop(1)
            ml_val = st.depth(("P", picks[s1]))
            assert 0 <= ml_val <= m_prev - 2
            honest[("mi", s1)] = ml_val
            st.roll(("P", picks[s1]))
            d = st.pick(("S", s1), f"Sx{s1}"); s.extend(num(d)); op(OP_PICK); track()
            op(OP_SHA1, OP_EQUALVERIFY); st.pop(2)

        if self.order_mode == "none":
            for si in (0, 1, 2, 3, 4):
                check_unordered(si)
        else:
            check_unordered(0)
            check_pair(1, 2)
            check_unordered(3)
            check_unordered(4)

        idx_first_P = next(idx for idx, item in enumerate(st.s) if item[0] == "P")
        assert st.s[idx_first_P - 1] == ("B", 3)

        # 6. Push FLOOR_PAD + 2K aux pairs (dummy sig J_e + commitment C_e)
        s += push(_make_pad_any(self.pad_len)); st.push(("floor",))
        for e in range(self.K, 0, -1):
            s += push(self.J[e - 1]); st.push(("J", e))
            s += push(self.coms[e - 1]); st.push(("C", e))
        track()
        consts["v_fad"] = v0

        # 7. Four FindAndDelete CMSVs (order 1, 2, 4, 3 so B_3 anti-steal sits last)
        cmsv_order = (1, 2, 4, 3)
        for pos_idx, i in enumerate(cmsv_order):
            ti = self.t[i - 1]
            op(OP_0); st.push(("dummy", i)); track()
            s += num(st.pick(("S", i), ("Sc", i))); op(OP_PICK); track()
            for k_del in range(ti):
                e = subs[i - 1][k_del]
                d = st.roll(("idx", i, k_del)); s += num(d); op(OP_ROLL)
                honest[("idx", i, k_del)] = st.depth(("C", e))
                op(OP_DUP, OP_PICK); st.push(("Cc", i, k_del)); track()
                d = st.roll(("open", i, k_del)); s += num(d); op(OP_ROLL)
                op(*OPEN_OPS_K5[i]); op(OP_EQUALVERIFY); st.pop(2)
                op(OP_ROLL); st.pop(1)
                assert st.depth(("J", e)) == honest[("idx", i, k_del)]
                st.roll(("J", e)); st.s[-1] = ("Jsel", i, e)
            s += num(st.pick(("T", i), ("Tc", i))); op(OP_PICK); track()
            s += num(ti + 2); st.push(("m", i)); track()
            s += num(st.pick(("A", i), ("Ac", i))); op(OP_PICK); track()
            for k_del in range(ti):
                s += num(st.roll(("pub", i, k_del))); op(OP_ROLL)
            s += num(st.pick(("B", i), ("Bc", i))); op(OP_PICK); track()
            s += num(ti + 2); st.push(("n", i)); track()
            is_last = pos_idx == len(cmsv_order) - 1
            op(OP_CHECKMULTISIG if is_last else OP_CHECKMULTISIGVERIFY)
            n_pop = 2 * ti + 7
            st.pop(n_pop)
            if is_last:
                st.push(("TRUE",))

        return bytes(s), v0, consts, honest, peak

    def ops(self) -> int:
        return count_ops(self.script)

    def check_setup(self) -> None:
        assert len(self.script) <= self.max_script_limit
        assert self.ops() <= MAX_OPS
        assert self.peak_stack <= MAX_STACK
        codeF = strip_separators(self.script[self.consts["v_fad"] :])
        for j in self.J:
            assert codeF.count(push(j)) == 1
        for h in self.scoms_main + self.coms:
            assert not is_strict_der(h)

    def max_scriptsig_bytes(self) -> int:
        s_max = max(len(g) for g in self.sigmas_main)
        o_len = {1: self.x_bytes, 2: 32, 3: 32, 4: 32}
        total = 0
        for lbl in self.witness_labels():
            tag = lbl[0]
            if tag == "S":
                total += len(push(b"\x00" * s_max))
            elif tag == "T":
                total += len(push(b"\x00" * self.D[lbl[1]]))
            elif tag in ("A", "B", "pub"):
                total += 34
            elif tag == "open":
                total += len(push(b"\x00" * o_len[lbl[1]]))
            elif tag in ("idx", "mi"):
                total += 3
            elif tag == "cosig":
                total += 73
        return total

    def rt_vbytes(self) -> int:
        return len(self.script) + self.max_scriptsig_bytes() + 284  # 241 + the 43 B nonce output

    def script_sig(self, tx: LegacyTx, picks: list[int], subs: list[list[int]]) -> bytes:
        assert len(set(picks)) == 5
        if self.order_mode == "pair":
            assert picks[1] > picks[2]
        assert len([e for sub in subs for e in sub]) == sum(self.t)
        assert len({e for sub in subs for e in sub}) == sum(self.t)
        _, _, _, honest, _ = self._layout((picks, subs))
        codeW = strip_separators(self.script)
        codeV = strip_separators(self.script[self.v0 :])
        zW = tx.legacy_digest(codeW)
        zV = tx.legacy_digest(codeV)

        items: dict[tuple, bytes] = {}
        if self.cosig:
            assert self.key is not None and self.pub is not None
            cs_sig = der_sig(*ecdsa_sign(self.key, zW))
            assert ecdsa_verify(self.pub, zW, cs_sig)
            items[("cosig",)] = cs_sig

        e0 = predicate_sign(zV, zW, self.s_main[picks[0]], self.D[0])
        assert e0 != 0, "Slot 0 predicate failed"
        p0 = predicate_items(zV, zW, self.s_main[picks[0]], e0)
        assert p0 is not None
        T0, A0, B0 = p0
        items[("S", 0)] = self.sigmas_main[picks[0]]
        items[("T", 0)] = T0
        items[("A", 0)] = A0
        items[("B", 0)] = B0

        hub_z = {1: zW, 2: zV, 3: zW, 4: zV}
        for i in (1, 2, 3, 4):
            sub_i = subs[i - 1]
            c_del = codeV
            for e in sub_i:
                c_del = find_and_delete(c_del, self.J[e - 1])
            z_sub = tx.legacy_digest(c_del)
            ei = predicate_sign(hub_z[i], z_sub, self.s_main[picks[i]], self.D[i])
            assert ei != 0, f"Slot {i} predicate failed"
            pi = predicate_items(hub_z[i], z_sub, self.s_main[picks[i]], ei)
            assert pi is not None
            Ti, Ai, Bi = pi
            items[("S", i)] = self.sigmas_main[picks[i]]
            items[("T", i)] = Ti
            items[("A", i)] = Ai
            items[("B", i)] = Bi
            for k_del, e in enumerate(sub_i):
                items[("pub", i, k_del)] = dummy_key(self.J[e - 1], z_sub)
                items[("open", i, k_del)] = self.opens[i][e - 1]
                items[("idx", i, k_del)] = num(honest[("idx", i, k_del)])

        for i in range(5):
            items[("mi", i)] = num(honest[("mi", i)])

        out = bytearray()
        for lbl in self.witness_labels():
            v = items[lbl]
            out += v if lbl[0] in ("idx", "mi") else push(v)
        return bytes(out)


class LegacyK4Vault:
    """
    Co-signed 3-Rule Full-Gate OP_SIZE OP_PICK Fused k=4 Bare Legacy Vault (`k4-124b-cs`):
      - ~128 b classical ECDSA Head Co-Signature + 124.000 b PQSB (D = (56, 56, 56, 56), t = (4, 4, 4))
      - Exact original L124 256-bit SHA-256 aux hash chain (`OP_SHA256 OP_HASH160` -> `RIPEMD160(SHA256^2(x_e))`)
        with 28 B (224 b) x_e -> sSig_max = 1,645 B <= 1,650 B = strictly 3 broken relay rules WITH Co-Sig!
      - Symmetric rem=(28, 28) alignment and tight Range-Gate scalar placement ([2^231, 2^233 - 1 - L(56)]).
    """

    def __init__(
        self,
        name: str,
        scalars_main: list[int],
        secrets_: list[bytes],
        *,
        key: int | None = None,
        cosig: bool = True,
        max_script_limit: int = MAX_SCRIPT,
        target_remW: int = 28,
        target_remV: int = 28,
    ):
        self.name = name
        self.k_slots = 4
        self.spent_by: str | None = None
        self.D = (56, 56, 56, 56)
        self.t = (4, 4, 4)
        self.order_mode = "P0123"
        self.cosig = cosig
        self.key = key
        if cosig:
            assert key is not None and 1 <= key < SECP_N, "cosig=True requires a valid secp256k1 private key"
            pt_co = ec_mul_g(key)
            assert pt_co is not None
            self.pub: bytes | None = ec_compress(pt_co)
        else:
            self.pub = None
        self.max_script_limit = max_script_limit
        self.s_main = list(scalars_main)
        self.N_main = len(self.s_main)
        self.sigmas_main = [der_sig(R_X, x) for x in self.s_main]
        self.scoms_main = [sha1(g) for g in self.sigmas_main]

        self.x = list(secrets_)
        self.K = len(self.x)
        self.x_bytes = len(self.x[0])
        u2_list = [sha256(x) for x in self.x]
        u3_list = [sha256(u2) for u2 in u2_list]
        self.opens = {
            1: list(self.x),
            2: u2_list,
            3: u3_list,
        }
        self.coms = [rmd160(u3) for u3 in u3_list]
        self.J = dummy_signatures(self.K)

        self.pad_len = 1
        self.pre_drop_len = 0
        self.build()

        codeV0 = strip_separators(self.script[self.v0 :])
        self.pad_len = _solve_pad_for_rem(len(codeV0), target_remV, self.max_script_limit - len(self.script))
        self.build()

        codeW1 = strip_separators(self.script)
        pl_pre = _solve_pre_drop_for_remW(len(codeW1), target_remW, self.max_script_limit - len(self.script))
        if pl_pre > 0:
            assert self.ops() + 1 <= MAX_OPS, f"{name}: pre_drop exceeds 201 ops ({self.ops() + 1})"
            self.pre_drop_len = pl_pre
            self.build()

        self.check_setup()
        codeW = strip_separators(self.script)
        codeV = strip_separators(self.script[self.v0 :])
        self.remW = (24 + len(codeW)) % 64
        self.remV = (24 + len(codeV)) % 64
        self.ps_t4 = (44 + len(codeV) - 10 * self.t[2]) % 64
        self.ps_t3 = self.ps_t4
        assert self.remW == target_remW and self.remV == target_remV
        assert self.ps_t4 <= 11

    @classmethod
    def from_profile(
        cls,
        profile_name: str = "k4-124b-cs",
        *,
        insecure_test_seed: int | str | None = None,
    ) -> "LegacyK4Vault":
        if profile_name not in LEGACY_PROFILES or LEGACY_PROFILES[profile_name]["family"] != "k4":
            raise ValueError(f"Unknown k4 profile {profile_name!r}")
        cfg = LEGACY_PROFILES[profile_name]
        randbelow, randbytes, shuffle = _make_rng(insecure_test_seed)
        K, N_main = cfg["K"], cfg["N"]
        x_bytes = cfg["x_bytes"]
        L = short_sig_bounds(56)[1]  # 2^223 - 1
        lo = max(L + 1, 1 << 231)
        hi = (1 << 233) - 1 - L
        width = (hi - lo + 1) // N_main
        assert width - 2 * L - 1 >= (1 << 220)

        seen: set[bytes] = set()
        cells = list(range(N_main))
        shuffle(cells)
        s_main: list[int] = []
        for c in cells:
            while True:
                s = lo + c * width + randbelow(width - 2 * L - 1)
                g = der_sig(R_X, s)
                if len(g) != 58:
                    continue
                h = sha1(g)
                if not is_strict_der(h) and h not in seen:
                    break
            seen.add(h)
            s_main.append(s)

        xs: list[bytes] = []
        while len(xs) < K:
            x = randbytes(x_bytes)
            c = hash160(sha256(x))
            if not is_strict_der(c) and c not in seen:
                xs.append(x)
                seen.add(c)

        key = (1 + randbelow(SECP_N - 1)) if cfg["cosig"] else None
        return cls(
            name=profile_name,
            scalars_main=s_main,
            secrets_=xs,
            key=key,
            cosig=cfg["cosig"],
            max_script_limit=cfg["limit"],
            target_remW=cfg["target_remW"],
            target_remV=cfg["target_remV"],
        )

    def witness_labels(self) -> list[tuple]:
        out: list[tuple] = [("B", 0), ("A", 3), ("A", 1), ("A", 2)]
        for i in (1, 2, 3):
            for k in range(self.t[i - 1]):
                out.append(("open", i, k))
        for i in (1, 2, 3):
            for k in range(self.t[i - 1]):
                out.append(("idx", i, k))
        out += [("mi", 0), ("mi", 1), ("mi", 2), ("mi", 3)]
        out += [("T", 1), ("T", 2), ("T", 3)]
        out += [("S", 0), ("S", 1), ("B", 1)]
        for i in (1, 2, 3):
            for k in range(self.t[i - 1]):
                out.append(("pub", i, k))
        out += [("S", 2), ("B", 2), ("S", 3), ("B", 3), ("T", 0), ("A", 0)]
        assert len(out) == 56
        if self.cosig:
            out.append(("cosig",))
        return out

    def build(self) -> None:
        t1, t2, t3 = self.t
        picks_a = [self.N_main - 1, self.N_main - 2, self.N_main - 3, self.N_main - 4]
        picks_b = [3, 2, 1, 0]
        subs_a = [
            list(range(1, t1 + 1)),
            list(range(t1 + 1, t1 + t2 + 1)),
            list(range(t1 + t2 + 1, t1 + t2 + t3 + 1)),
        ]
        K = self.K
        subs_b = [
            list(range(K, K - t1, -1)),
            list(range(K - t1, K - t1 - t2, -1)),
            list(range(K - t1 - t2, K - t1 - t2 - t3, -1)),
        ]
        self.script, self.v0, self.consts, _, self.peak_stack = self._layout((picks_a, subs_a))
        s2, v0_2, _, _, _ = self._layout((picks_b, subs_b))
        assert s2 == self.script and v0_2 == self.v0

    def _layout(self, chosen):
        picks, subs = chosen
        st = _Stack(self.witness_labels())
        peak = len(st.s)
        s = bytearray()
        op = lambda *o: s.extend(bytes(o))
        consts, honest = {}, {}

        def track():
            nonlocal peak
            if len(st.s) > peak:
                peak = len(st.s)

        # 1. Mandatory OP_DEPTH anti-stuffing guard + classical ECDSA Co-Signature
        op(OP_DEPTH)
        s += num(len(self.witness_labels()))
        op(OP_EQUALVERIFY)
        if self.cosig:
            assert self.pub is not None
            s += push(self.pub)
            op(OP_CHECKSIGVERIFY)
            st.pop(1)
        assert len(st.s) == 56

        # 2. Hub @W checks (T0, T3 via OP_SIZE OP_PICK)
        op(OP_2OVER); st.push("S3c"); st.push("B3c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        op(OP_OVER); st.push("T0c"); track()
        _assert_pub_sealed(st.s, ("B", 0), self.D[0], f"{self.name}/T0@W")
        op(OP_SIZE, OP_PICK); st.push("B0c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        s += num(st.pick(("S", 0), "S0c")); op(OP_PICK); track()
        s += num(st.pick(("T", 3), "T3c")); op(OP_PICK); track()
        _assert_pub_sealed(st.s, ("A", 3), self.D[3], f"{self.name}/T3@W")
        op(OP_SIZE, OP_PICK); st.push("A3c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)
        op(OP_OVER); st.push("A0c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)

        # 3. Optional <pre_pad> OP_DROP dual-hub alignment + OP_CODESEPARATOR -> Hub @V
        if self.pre_drop_len > 0:
            s += push(_make_pad_any(self.pre_drop_len))
            op(OP_DROP)
        op(OP_CODESEPARATOR)
        v0 = len(s)

        # 4. Hub @V checks + push scalar SHA-1 commitments
        op(OP_CHECKSIGVERIFY); st.pop(2)
        op(OP_2OVER); st.push("S2c"); st.push("B2c"); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)
        s += num(st.pick(("S", 1), "S1c")); op(OP_PICK); track()
        s += num(st.pick(("B", 1), "B1c")); op(OP_PICK); track()
        op(OP_CHECKSIGVERIFY); st.pop(2)
        s += num(st.pick(("S", 0), "S0c")); op(OP_PICK); track()
        s += num(st.roll(("B", 0))); op(OP_ROLL)
        op(OP_CHECKSIGVERIFY); st.pop(2)

        idx_A1 = st.s.index(("A", 1))
        idx_A2 = st.s.index(("A", 2))
        cur_h = len(st.s)
        k_P_1 = self.D[1] - (cur_h - idx_A1)
        k_P_2 = self.D[2] - (cur_h - idx_A2)
        pushed_P = 0
        for kp_target, slot_g in sorted([(k_P_1, 1), (k_P_2, 2)]):
            while pushed_P < kp_target:
                j = self.N_main - 1 - pushed_P
                s += push(self.scoms_main[j]); st.push(("P", j))
                pushed_P += 1
            track()
            s += num(st.pick(("T", slot_g), f"T{slot_g}c")); op(OP_PICK); track()
            _assert_pub_sealed(st.s, ("A", slot_g), self.D[slot_g], f"{self.name}/T{slot_g}@V")
            op(OP_SIZE, OP_PICK); st.push(f"A{slot_g}c"); track()
            op(OP_CHECKSIGVERIFY); st.pop(2)

        while pushed_P < self.N_main:
            j = self.N_main - 1 - pushed_P
            s += push(self.scoms_main[j]); st.push(("P", j))
            pushed_P += 1
        track()

        # 5. Strictly decreasing P_{0123} scalar chain (j0 > j1 > j2 > j3 -> mu = 1)
        d = st.roll(("mi", 0)); s += num(d); op(OP_ROLL)
        st.s[-1] = "m0"
        m0_val = st.depth(("P", picks[0]))
        assert 1 <= m0_val <= self.N_main
        honest[("mi", 0)] = m0_val
        op(OP_DUP); st.push("m0_dup"); track()
        op(OP_ROLL); st.pop(1)
        st.roll(("P", picks[0]))
        d = st.pick(("S", 0), "Sx0"); s += num(d); op(OP_PICK); track()
        op(OP_SHA1, OP_EQUALVERIFY); st.pop(2)

        prev_m = m0_val
        for i in (1, 2):
            op(OP_1SUB)
            bound = prev_m - 1
            d = st.roll(("mi", i)); s += num(d); op(OP_ROLL)
            op(OP_MIN); st.pop(1); st.s[-1] = f"m{i}"
            mi_val = st.depth(("P", picks[i]))
            assert 1 <= mi_val <= bound
            honest[("mi", i)] = mi_val
            op(OP_DUP); st.push(f"m{i}_dup"); track()
            op(OP_ROLL); st.pop(1)
            st.roll(("P", picks[i]))
            d = st.pick(("S", i), f"Sx{i}"); s += num(d); op(OP_PICK); track()
            op(OP_SHA1, OP_EQUALVERIFY); st.pop(2)
            prev_m = mi_val

        op(OP_2, OP_SUB)
        bound3 = prev_m - 2
        d = st.roll(("mi", 3)); s += num(d); op(OP_ROLL)
        op(OP_MIN); st.pop(1)
        op(OP_ROLL); st.pop(1)
        m3_val = st.depth(("P", picks[3]))
        assert 0 <= m3_val <= bound3
        honest[("mi", 3)] = m3_val
        st.roll(("P", picks[3]))
        d = st.pick(("S", 3), "Sx3"); s += num(d); op(OP_PICK); track()
        op(OP_SHA1, OP_EQUALVERIFY); st.pop(2)

        idx_first_P = next(idx for idx, item in enumerate(st.s) if item[0] == "P")
        assert st.s[idx_first_P - 1] == ("B", 3)

        # 6. Push FLOOR_PAD + 2K aux pairs (dummy sig J_e + commitment C_e)
        s += push(_make_pad_any(self.pad_len)); st.push(("floor",))
        for e in range(self.K, 0, -1):
            s += push(self.J[e - 1]); st.push(("J", e))
            s += push(self.coms[e - 1]); st.push(("C", e))
        track()
        consts["v_fad"] = v0

        # 7. Three FindAndDelete CMSVs (order 1, 2, 3 so B_3 anti-steal sits last)
        for i in (1, 2, 3):
            ti = self.t[i - 1]
            op(OP_0); st.push(("dummy", i)); track()
            s += num(st.pick(("S", i), ("Sc", i))); op(OP_PICK); track()
            for k_del in range(ti):
                e = subs[i - 1][k_del]
                d = st.roll(("idx", i, k_del)); s += num(d); op(OP_ROLL)
                honest[("idx", i, k_del)] = st.depth(("C", e))
                op(OP_DUP, OP_PICK); st.push(("Cc", i, k_del)); track()
                d = st.roll(("open", i, k_del)); s += num(d); op(OP_ROLL)
                op(*OPEN_OPS_K4[i]); op(OP_EQUALVERIFY); st.pop(2)
                op(OP_ROLL); st.pop(1)
                assert st.depth(("J", e)) == honest[("idx", i, k_del)]
                st.roll(("J", e)); st.s[-1] = ("Jsel", i, e)
            s += num(st.pick(("T", i), ("Tc", i))); op(OP_PICK); track()
            s += num(ti + 2); st.push(("m", i)); track()
            s += num(st.pick(("A", i), ("Ac", i))); op(OP_PICK); track()
            for k_del in range(ti):
                s += num(st.roll(("pub", i, k_del))); op(OP_ROLL)
            s += num(st.pick(("B", i), ("Bc", i))); op(OP_PICK); track()
            s += num(ti + 2); st.push(("n", i)); track()
            op(OP_CHECKMULTISIG if i == 3 else OP_CHECKMULTISIGVERIFY)
            n_pop = 2 * ti + 7
            st.pop(n_pop)
            if i == 3:
                st.push(("TRUE",))

        return bytes(s), v0, consts, honest, peak

    def ops(self) -> int:
        return count_ops(self.script)

    def check_setup(self) -> None:
        assert len(self.script) <= self.max_script_limit
        assert self.ops() <= MAX_OPS
        assert self.peak_stack <= MAX_STACK
        codeV = strip_separators(self.script[self.v0 :])
        for j in self.J:
            assert codeV.count(push(j)) == 1
        for h in self.scoms_main + self.coms:
            assert not is_strict_der(h)

    def max_scriptsig_bytes(self) -> int:
        s_max = max(len(g) for g in self.sigmas_main)
        o_len = {1: self.x_bytes, 2: 32, 3: 32}
        total = 0
        for lbl in self.witness_labels():
            tag = lbl[0]
            if tag == "S":
                total += len(push(b"\x00" * s_max))
            elif tag == "T":
                total += len(push(b"\x00" * self.D[lbl[1]]))
            elif tag in ("A", "B", "pub"):
                total += 34
            elif tag == "open":
                total += len(push(b"\x00" * o_len[lbl[1]]))
            elif tag in ("idx", "mi"):
                total += 3
            elif tag == "cosig":
                total += 73
        return total

    def rt_vbytes(self) -> int:
        return len(self.script) + self.max_scriptsig_bytes() + 284  # 241 + the 43 B nonce output

    def script_sig(self, tx: LegacyTx, picks: list[int], subs: list[list[int]]) -> bytes:
        assert len(picks) == 4 and picks[0] > picks[1] > picks[2] > picks[3]
        assert len([e for sub in subs for e in sub]) == sum(self.t)
        assert len({e for sub in subs for e in sub}) == sum(self.t)
        _, _, _, honest, _ = self._layout((picks, subs))
        codeW = strip_separators(self.script)
        codeV = strip_separators(self.script[self.v0 :])
        zW = tx.legacy_digest(codeW)
        zV = tx.legacy_digest(codeV)

        items: dict[tuple, bytes] = {}
        if self.cosig:
            assert self.key is not None and self.pub is not None
            cs_sig = der_sig(*ecdsa_sign(self.key, zW))
            assert ecdsa_verify(self.pub, zW, cs_sig)
            items[("cosig",)] = cs_sig

        e0 = predicate_sign(zV, zW, self.s_main[picks[0]], self.D[0])
        assert e0 != 0, "Slot 0 predicate failed"
        p0 = predicate_items(zV, zW, self.s_main[picks[0]], e0)
        assert p0 is not None
        T0, A0, B0 = p0
        items[("S", 0)] = self.sigmas_main[picks[0]]
        items[("T", 0)] = T0
        items[("A", 0)] = A0
        items[("B", 0)] = B0

        hub_z = {1: zV, 2: zV, 3: zW}
        for i in (1, 2, 3):
            sub_i = subs[i - 1]
            c_del = codeV
            for e in sub_i:
                c_del = find_and_delete(c_del, self.J[e - 1])
            z_sub = tx.legacy_digest(c_del)
            ei = predicate_sign(hub_z[i], z_sub, self.s_main[picks[i]], self.D[i])
            assert ei != 0, f"Slot {i} predicate failed"
            pi = predicate_items(hub_z[i], z_sub, self.s_main[picks[i]], ei)
            assert pi is not None
            Ti, Ai, Bi = pi
            items[("S", i)] = self.sigmas_main[picks[i]]
            items[("T", i)] = Ti
            items[("A", i)] = Ai
            items[("B", i)] = Bi
            for k_del, e in enumerate(sub_i):
                items[("pub", i, k_del)] = dummy_key(self.J[e - 1], z_sub)
                items[("open", i, k_del)] = self.opens[i][e - 1]
                items[("idx", i, k_del)] = num(honest[("idx", i, k_del)])

        for i in range(4):
            items[("mi", i)] = num(honest[("mi", i)])

        out = bytearray()
        for lbl in self.witness_labels():
            v = items[lbl]
            out += v if lbl[0] in ("idx", "mi") else push(v)
        return bytes(out)


def generate_legacy_vault(
    profile_name: str = "k5-124b-cs",
    *,
    insecure_test_seed: int | str | None = None,
) -> LegacyK5Vault | LegacyK4Vault:
    """Unified OS-CSPRNG factory for all co-signed Bare Legacy PQSB profiles."""
    if profile_name not in LEGACY_PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {list(LEGACY_PROFILES)}")
    if LEGACY_PROFILES[profile_name]["family"] == "k5":
        return LegacyK5Vault.from_profile(profile_name, insecure_test_seed=insecure_test_seed)
    return LegacyK4Vault.from_profile(profile_name, insecure_test_seed=insecure_test_seed)


def pack_legacy_spec(
    vault: LegacyK5Vault | LegacyK4Vault,
    tx: LegacyTx,
    *,
    seq_start: int = 0x00100000,
    b0: int = 0x42,
    allow_unsafe_reuse: bool = False,
) -> bytes:
    """The signer's entry point: adds the signer's nonce output to tx.outputs (build the transaction without one),
    then packs the binary PQLG spend spec for legacy_solver and legacy_cpu_solver."""
    if vault.spent_by is not None and not allow_unsafe_reuse:
        raise RuntimeError(
            f"Refusing to re-spend single-use PQSB vault {vault.name!r} "
            f"(already spent by {vault.spent_by}). Each PQSB vault is single-use; "
            "use CPFP on a change output instead of RBF re-signing."
        )
    # Fresh uniform 256-bit nonce in a zero-value OP_RETURN output, drawn here at signing time (as in the PQSB
    # paper): whoever chose the other outputs cannot predict any digest. A nonce already on tx is never trusted.
    nonce_out = (0, b"\x6a\x20" + secrets.token_bytes(32))
    # Replace only the nonce this function put there last time; any other last output is the caller's and stays.
    if tx.outputs and tx.outputs[-1] == getattr(tx, "signer_nonce", None):
        tx.outputs[-1] = nonce_out
    else:
        tx.outputs.append(nonce_out)
    tx.signer_nonce = nonce_out
    outs = tx.outs_bytes()
    codeW = strip_separators(vault.script)
    codeV = strip_separators(vault.script[vault.v0 :])
    # Bound outputs so all SHA-256 tails fit within the native solver's 8-block (512 B) tail buffer
    if len(outs) > 428:
        raise ValueError(
            f"Serialized outputs length {len(outs)} B exceeds max supported 428 B (<= 8 SHA-256 tail blocks)"
        )
    found = sorted((codeV.find(push(vault.J[e - 1])), e) for e in range(1, vault.K + 1))
    assert all(p > 0 and codeV.count(push(vault.J[e - 1])) == 1 for p, e in found)

    cosig_k = vault.key if (vault.cosig and vault.key is not None) else 1
    if vault.k_slots == 5:
        om = 5 if vault.order_mode == "pair" else 0
        pool_mode = 5
        v_target = 1
        cut0 = 0
        D12 = (list(vault.D) + [0] * 12)[:12]
        SH12 = ([0, 1, 0, 1, 0] + [0] * 12)[:12]
        ST12 = ([0, vault.t[0], vault.t[1], vault.t[2], vault.t[3]] + [0] * 12)[:12]
    else:
        om = 1
        pool_mode = 2
        v_target = 3
        cut0 = int(0.40 * vault.N_main)
        D12 = (list(vault.D) + [0] * 12)[:12]
        SH12 = ([0, 0, 0, 1] + [0] * 12)[:12]
        ST12 = ([0, vault.t[0], vault.t[1], vault.t[2]] + [0] * 12)[:12]

    SC4 = [list(vault.s_main), list(vault.s_main), [], []]
    Ns4 = [len(x) for x in SC4]

    buf = bytearray()
    buf += struct.pack(
        "<16I",
        LEGACY_SPEC_MAGIC,
        vault.k_slots, max(vault.t), len(push(vault.J[0])), vault.K, 2, pool_mode, om,
        v_target, seq_start, b0, cut0, 0, 1, 0, 64,
    )
    buf += struct.pack("<12I", *D12)
    buf += struct.pack("<12I", *SH12)
    buf += struct.pack("<12I", *ST12)
    buf += struct.pack("<4I", *Ns4)
    for sc_list in SC4:
        for s in sc_list:
            buf += int(s).to_bytes(32, "little")
    for vec in (tx.head_bytes(), outs, codeW, codeV, codeV, codeW):
        buf += struct.pack("<I", len(vec)) + vec
    buf += struct.pack(f"<{vault.K}I", *[p for p, _ in found])
    buf += struct.pack(f"<{vault.K}I", *[e for _, e in found])
    buf += int(cosig_k).to_bytes(32, "big")
    return bytes(buf)


def verify_solved_legacy_tx(
    vault: LegacyK5Vault | LegacyK4Vault,
    tx_template: LegacyTx,
    rec: dict,
    *,
    mark_spent: bool = True,
    allow_unsafe_reuse: bool = False,
) -> dict:
    """
    Independently verify a solved co-signed Bare Legacy PQSB spend in pure Python:
      1. Pure-Python hashlib verification of all legacy SigVersion::BASE digests & G/2 predicates.
      2. Real scriptSig assembly (including RFC-6979 low-S classical ECDSA co-signature).
      3. Full Bitcoin Core v32.1 legacy Script VM execution (ECDSA checks, FindAndDelete, OP_DEPTH, ops <= 201).
      4. Negative controls: -1 sat output mutation, co-signature tamper, AND OP_DEPTH bottom-inject MUST fail VM!
    """
    seq = rec["seq"]
    lt = rec["lt"] if "lt" in rec else rec["locktime"]
    picks = rec["picks"]
    subs = rec["subs"]

    nonce_amt, nonce_spk = tx_template.outputs[-1]
    assert nonce_amt == 0 and len(nonce_spk) == 34 and nonce_spk[:2] == b"\x6a\x20", (
        "the last output must be the signer's 256-bit nonce output (pack_legacy_spec adds it)"
    )
    tx = LegacyTx(tx_template.txid_hex, tx_template.vout, seq, lt, tx_template.outputs)
    if vault.cosig and rec.get("cosig_hex"):
        assert vault.pub is not None
        native_cs = bytes.fromhex(rec["cosig_hex"])
        zW_chk = tx.legacy_digest(strip_separators(vault.script))
        assert ecdsa_verify(vault.pub, zW_chk, native_cs, enforce_low_s=True), (
            "Native solver cosig_hex failed pure-Python low-S ECDSA verification against vault.pub!"
        )
    ssig = vault.script_sig(tx, picks, subs)
    worst_ssig = vault.max_scriptsig_bytes()
    assert len(ssig) <= worst_ssig, f"scriptSig {len(ssig)} > worst {worst_ssig}"
    if vault.k_slots == 4:
        assert worst_ssig <= MAX_STANDARD_SCRIPTSIG, (
            f"3-rule k4 scriptSig {worst_ssig} > {MAX_STANDARD_SCRIPTSIG}"
        )
    tx.script_sig = ssig

    txid = tx.txid()
    if vault.spent_by is not None and vault.spent_by != txid and not allow_unsafe_reuse:
        raise RuntimeError(
            f"Refusing to verify second distinct spend {txid} for single-use PQSB vault {vault.name!r} "
            f"(already spent by {vault.spent_by})."
        )

    ok, err, vm_ops, peak, ecdsa_cnt = eval_legacy_vm(tx, vault.script, strict_policy=True)
    assert ok and vm_ops <= MAX_OPS, f"Legacy VM failed: {err} (ops={vm_ops})"

    # Negative control 1: -1 sat output mutation
    bad_outs = [(tx.outputs[0][0] - 1, tx.outputs[0][1])] + tx.outputs[1:]
    tx_bad_amt = LegacyTx(tx.txid_hex, tx.vout, seq, lt, bad_outs)
    tx_bad_amt.script_sig = ssig
    ok_amt, err_amt, _, _, _ = eval_legacy_vm(tx_bad_amt, vault.script, strict_policy=True)
    assert not ok_amt, "Mutated -1 sat transaction unexpectedly passed legacy VM!"

    # Negative control 2: Classical Co-Signature tamper (flip LSB of s in final co-sig push)
    cosig_tamper_rejected = True
    cosig_tamper_err = "n/a"
    if vault.cosig:
        tampered = bytearray(ssig)
        tampered[-2] ^= 0x01
        tx_bad_cs = LegacyTx(tx.txid_hex, tx.vout, seq, lt, tx.outputs)
        tx_bad_cs.script_sig = bytes(tampered)
        ok_cs, cosig_tamper_err, _, _, _ = eval_legacy_vm(tx_bad_cs, vault.script, strict_policy=True)
        assert not ok_cs, "Tampered classical co-signature unexpectedly passed legacy VM!"
        cosig_tamper_rejected = not ok_cs

    # Negative control 3: OP_DEPTH bottom-inject
    tx_bad_depth = LegacyTx(tx.txid_hex, tx.vout, seq, lt, tx.outputs)
    tx_bad_depth.script_sig = bytes([OP_1]) + ssig
    ok_dep, err_dep, _, _, _ = eval_legacy_vm(tx_bad_depth, vault.script, strict_policy=True)
    assert not ok_dep, "OP_DEPTH bottom-inject unexpectedly passed legacy VM!"

    if mark_spent:
        vault.spent_by = txid

    return {
        "txid": txid,
        "spend_bytes": len(tx.serialize()),
        "script_bytes": len(vault.script),
        "actual_sSig": len(ssig),
        "worst_sSig": worst_ssig,
        "rules_broken": 3 if worst_ssig <= MAX_STANDARD_SCRIPTSIG else 4,
        "rt_vB": vault.rt_vbytes(),
        "vm_ops": vm_ops,
        "peak_stack": peak,
        "ecdsa_verified": ecdsa_cnt,
        "cosig_verified": bool(vault.cosig),
        "minus1sat_rejected": (not ok_amt),
        "minus1sat_err": err_amt,
        "cosig_tamper_rejected": cosig_tamper_rejected,
        "cosig_tamper_err": cosig_tamper_err,
        "op_depth_rejected": (not ok_dep),
        "op_depth_err": err_dep,
    }
