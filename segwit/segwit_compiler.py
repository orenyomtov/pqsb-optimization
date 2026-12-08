#!/usr/bin/env python3
"""
Self-contained Standard SegWit P2WSH PQSB Compiler, Pure-Python secp256k1 Verifier,
and Strict Bitcoin Core v32.1 P2WSH Script VM.

Builds on Espresso Systems' PQSB construction (zero soft forks, 100% standard Bitcoin Core v32.1
P2WSH mempool relay: <= 3,600 B witnessScript, <= 201 ops, <= 100 witness items each <= 80 B,
MINIMALDATA, MINIMALIF, NULLDUMMY, DERSIG, LOW_S, CLEANSTACK).

The profile embeds a mandatory fresh-key classical ECDSA Head Co-Signature
(`<33B pk_co> OP_CHECKSIGVERIFY`), providing full ~128-bit classical security while ECDSA holds,
alongside an 80-bit forgery bound once ECDSA is broken: 2^80 classical hash trials, counted from
the moment the spend is public (the PQSB paper's formula at these lengths).

That bound needs two things the paper also relies on, and both are enforced here:
  - Every script ends in a secret random pad (>= 8 bytes), so every scriptCode holds bytes that are
    unknown until the spend reveals the script and no sighash can be computed before then.
  - pack_solve_spec appends a fresh uniform 256-bit nonce in a zero-value OP_RETURN output at signing
    time, so whoever chose the other outputs cannot predict any digest (+43 vB).

IMPORTANT OPERATIONAL NOTE (One-Time Spend / CPFP Only):
  As in all Lamport/PQSB vaults, each vault MUST be spent at most once. Never re-sign a
  conflicting replacement transaction (RBF) from the same vault, as revealing more than h
  openings weakens post-quantum security. Use CPFP on a change output for fee bumping.

Supported co-signed profile:
  - cs-flat120-h8:
      h = 8, P = 120 flat sorted half-cell commitments + ~128 b ECDSA Head Co-Sig, mu = 1,
      Ds = [58,59,57,59,59,59,59,59], 2,848 B script, 201/201 ops, 48 witness items,
      1,272 vB (1-in-1 P2WPKH plus the nonce output), ~128 b classical + 80.00 b with ECDSA broken.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import struct
import sys

# ---------------------------------------------------------------------------
# Bitcoin Script Opcodes & Standardness Constants
# ---------------------------------------------------------------------------
OP_0 = 0x00
OP_1NEGATE = 0x4F
OP_1, OP_16 = 0x51, 0x60
OP_NOP = 0x61
OP_IF, OP_NOTIF, OP_ELSE, OP_ENDIF = 0x63, 0x64, 0x67, 0x68
OP_TOALTSTACK, OP_FROMALTSTACK = 0x6B, 0x6C
OP_2DROP, OP_2DUP, OP_3DUP, OP_2OVER = 0x6D, 0x6E, 0x6F, 0x70
OP_DROP, OP_DUP, OP_NIP, OP_OVER = 0x75, 0x76, 0x77, 0x78
OP_PICK, OP_ROLL, OP_ROT, OP_SWAP, OP_TUCK = 0x79, 0x7A, 0x7B, 0x7C, 0x7D
OP_SIZE, OP_EQUALVERIFY = 0x82, 0x88
OP_1ADD, OP_1SUB, OP_ABS, OP_ADD, OP_SUB = 0x8B, 0x8C, 0x90, 0x93, 0x94
OP_RIPEMD160, OP_SHA256, OP_HASH160, OP_HASH256 = 0xA6, 0xA8, 0xA9, 0xAA
OP_CODESEPARATOR = 0xAB
OP_CHECKSIG, OP_CHECKSIGVERIFY = 0xAC, 0xAD
OP_CHECKMULTISIG, OP_CHECKMULTISIGVERIFY = 0xAE, 0xAF

MAX_STANDARD_P2WSH_SCRIPT_SIZE = 3600
MAX_STANDARD_P2WSH_STACK_ITEMS = 100
MAX_STANDARD_P2WSH_STACK_ITEM_SIZE = 80
MAX_OPS_PER_SCRIPT = 201

SEGWIT_SPEC_MAGIC = 0x50515357  # 'PQSW'

OP_STEP_ID, OP_STEP_SUB, OP_STEP_ADD, OP_STEP_AD2 = 0, 1, 2, 3
OP_STEP_TUCK = 5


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


def varint(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def encode_scriptnum(n: int) -> bytes:
    if n == 0:
        return b""
    neg = n < 0
    v = -n if neg else n
    out = bytearray()
    while v > 0:
        out.append(v & 0xFF)
        v >>= 8
    if out[-1] & 0x80:
        out.append(0x80 if neg else 0x00)
    elif neg:
        out[-1] |= 0x80
    return bytes(out)


def push_num(n: int) -> bytes:
    if n == 0:
        return bytes([OP_0])
    if n == -1:
        return bytes([OP_1NEGATE])
    if 1 <= n <= 16:
        return bytes([0x50 + n])
    raw = encode_scriptnum(n)
    assert 1 <= len(raw) <= 4
    return bytes([len(raw)]) + raw


def push_bytes(b: bytes) -> bytes:
    n = len(b)
    if n == 0:
        return bytes([OP_0])
    if n == 1 and 1 <= b[0] <= 16:
        return bytes([0x50 + b[0]])
    if n == 1 and b[0] == 0x81:
        return bytes([OP_1NEGATE])
    if n <= 75:
        return bytes([n]) + b
    if n <= 255:
        return bytes([0x4C, n]) + b
    return bytes([0x4D]) + struct.pack("<H", n) + b


def is_valid_der_sig_with_hashtype(sig: bytes) -> bool:
    if len(sig) < 9 or len(sig) > 73:
        return False
    if sig[0] != 0x30 or sig[1] != len(sig) - 3:
        return False
    len_r = sig[3]
    if 5 + len_r >= len(sig):
        return False
    len_s = sig[5 + len_r]
    if len_r + len_s + 7 != len(sig):
        return False
    if sig[2] != 0x02 or len_r == 0 or (sig[4] & 0x80):
        return False
    if len_r > 1 and sig[4] == 0x00 and not (sig[5] & 0x80):
        return False
    if sig[len_r + 4] != 0x02 or len_s == 0 or (sig[len_r + 6] & 0x80):
        return False
    if len_s > 1 and sig[len_r + 6] == 0x00 and not (sig[len_r + 7] & 0x80):
        return False
    return True


def count_script_ops(script: bytes) -> int:
    i = 0
    ops = 0
    while i < len(script):
        op = script[i]
        i += 1
        if 1 <= op <= 75:
            i += op
        elif op == 0x4C:
            i += 1 + script[i]
        elif op == 0x4D:
            i += 2 + int.from_bytes(script[i : i + 2], "little")
        elif op == 0x4E:
            i += 4 + int.from_bytes(script[i : i + 4], "little")
        elif op > 0x60:
            ops += 1
    return ops


# ---------------------------------------------------------------------------
# Pure-Python secp256k1 ECDSA & PQSB G/2 Short-Signature Predicate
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
    assert is_valid_der_sig_with_hashtype(sig), "invalid DER signature"
    rl = sig[3]
    r = int.from_bytes(sig[4 : 4 + rl], "big")
    pos = 4 + rl
    sl = sig[pos + 1]
    s = int.from_bytes(sig[pos + 2 : pos + 2 + sl], "big")
    return r, s, sig[-1]


def ecdsa_verify(pk_bytes: bytes, z: int, sig_der: bytes) -> bool:
    if not is_valid_der_sig_with_hashtype(sig_der):
        return False
    pt = ec_decompress(pk_bytes)
    if pt is None:
        return False
    r, s, _ = parse_der_sig(sig_der)
    if not (1 <= r < SECP_N and 1 <= s <= SECP_HALF):
        return False
    w = _inv(s, SECP_N)
    u1 = z * w % SECP_N
    u2 = r * w % SECP_N
    p = ec_add(ec_mul_g(u1), ec_mul_point(u2, pt))
    return p is not None and (p[0] % SECP_N) == r


# PQSB G/2 public nonce R = ((N+1)/2) * G (21-byte DER x-coordinate)
K_HALF = (SECP_N + 1) // 2
R_POINT = ec_mul_g(K_HALF)
assert R_POINT is not None
R_X = R_POINT[0] % SECP_N
assert R_X == 0x3B78CE563F89A0ED9414F5AA28AD0D96D6795F9C63


def short_sig_bounds(D: int) -> tuple[int, int]:
    b = D - 28
    assert b >= 2
    return 1 << (8 * b - 9), (1 << (8 * b - 1)) - 1


# ---------------------------------------------------------------------------
# SegWit v0 Transaction Serialization & BIP-143 Sighash
# ---------------------------------------------------------------------------
class SegWitTx:
    def __init__(
        self,
        version: int,
        locktime: int,
        txid_hex: str,
        vout: int,
        sequence: int,
        outputs: list[tuple[int, bytes]],
    ):
        self.version = version
        self.locktime = locktime
        self.txid_hex = txid_hex
        self.vout = vout
        self.sequence = sequence
        self.outputs = list(outputs)
        self.witness: list[bytes] = []

    def outpoint_bytes(self) -> bytes:
        return bytes.fromhex(self.txid_hex)[::-1] + struct.pack("<I", self.vout)

    def outputs_bytes(self) -> bytes:
        return b"".join(struct.pack("<Q", amt) + varint(len(spk)) + spk for amt, spk in self.outputs)

    def serialize_base(self) -> bytes:
        return (
            struct.pack("<i", self.version)
            + b"\x01"
            + self.outpoint_bytes()
            + b"\x00"
            + struct.pack("<I", self.sequence)
            + varint(len(self.outputs))
            + self.outputs_bytes()
            + struct.pack("<I", self.locktime)
        )

    def serialize(self) -> bytes:
        wit = varint(len(self.witness)) + b"".join(varint(len(it)) + it for it in self.witness)
        return (
            struct.pack("<i", self.version)
            + b"\x00\x01"
            + b"\x01"
            + self.outpoint_bytes()
            + b"\x00"
            + struct.pack("<I", self.sequence)
            + varint(len(self.outputs))
            + self.outputs_bytes()
            + wit
            + struct.pack("<I", self.locktime)
        )

    def txid(self) -> str:
        return hash256(self.serialize_base())[::-1].hex()

    def weight(self) -> int:
        base = len(self.serialize_base())
        full = len(self.serialize())
        return 3 * base + full

    def vsize(self) -> int:
        return (self.weight() + 3) // 4

    def bip143_preimage(self, script_code: bytes, amount: int, sighash: int = 0x01) -> bytes:
        hp = hash256(self.outpoint_bytes())
        hs = hash256(struct.pack("<I", self.sequence))
        ho = hash256(self.outputs_bytes())
        return (
            struct.pack("<i", self.version)
            + hp
            + hs
            + self.outpoint_bytes()
            + varint(len(script_code))
            + script_code
            + struct.pack("<qI", amount, self.sequence)
            + ho
            + struct.pack("<II", self.locktime, sighash)
        )

    def bip143_digest(self, script_code: bytes, amount: int, sighash: int = 0x01) -> int:
        return int.from_bytes(hash256(self.bip143_preimage(script_code, amount, sighash)), "big")


# ---------------------------------------------------------------------------
# Strict Bitcoin Core v32.1 P2WSH VM
# ---------------------------------------------------------------------------
def eval_p2wsh_vm(
    script: bytes,
    witness_stack: list[bytes],
    sig_oracle,
    minimal_data: bool = True,
) -> tuple[bool, str, int]:
    def is_true(b: bytes) -> bool:
        for idx, x in enumerate(b):
            if x != 0:
                if idx == len(b) - 1 and x == 0x80:
                    return False
                return True
        return False

    def decode_num(b: bytes, max_len: int = 4) -> int:
        if len(b) > max_len:
            raise ValueError("CScriptNum overflow")
        if minimal_data and len(b) > 0:
            if (b[-1] & 0x7F) == 0 and (len(b) <= 1 or (b[-2] & 0x80) == 0):
                raise ValueError("MINIMALDATA CScriptNum")
        if not b:
            return 0
        neg = (b[-1] & 0x80) != 0
        val = b[-1] & 0x7F
        for x in reversed(b[:-1]):
            val = (val << 8) | x
        return -val if neg else val

    if len(script) > 10000:
        return False, "script > 10000 B", 0
    stk = [bytes(x) for x in witness_stack]
    if any(len(x) > 520 for x in stk):
        return False, "witness item > 520 B", 0
    vf_exec: list[bool] = []
    ops = 0
    pc = 0
    last_cs = 0
    n = len(script)
    try:
        while pc < n:
            fexec = all(vf_exec)
            op = script[pc]
            pc += 1
            if op <= 0x4E:
                if op == 0:
                    data = b""
                elif 1 <= op <= 75:
                    if pc + op > n:
                        return False, "BAD_OPCODE (truncated push)", ops
                    data = script[pc : pc + op]
                    pc += op
                    if minimal_data and op == 1 and (1 <= data[0] <= 16 or data[0] == 0x81):
                        return False, "MINIMALDATA push", ops
                elif op == 0x4C:
                    if pc + 1 > n:
                        return False, "BAD_OPCODE (truncated PUSHDATA1 len)", ops
                    ln = script[pc]
                    pc += 1
                    if pc + ln > n:
                        return False, "BAD_OPCODE (truncated PUSHDATA1 data)", ops
                    data = script[pc : pc + ln]
                    pc += ln
                    if minimal_data and ln <= 75:
                        return False, "MINIMALDATA pushdata1", ops
                elif op == 0x4D:
                    if pc + 2 > n:
                        return False, "BAD_OPCODE (truncated PUSHDATA2 len)", ops
                    ln = int.from_bytes(script[pc : pc + 2], "little")
                    pc += 2
                    if pc + ln > n:
                        return False, "BAD_OPCODE (truncated PUSHDATA2 data)", ops
                    data = script[pc : pc + ln]
                    pc += ln
                    if minimal_data and ln <= 255:
                        return False, "MINIMALDATA pushdata2", ops
                else:
                    if pc + 4 > n:
                        return False, "BAD_OPCODE (truncated PUSHDATA4 len)", ops
                    ln = int.from_bytes(script[pc : pc + 4], "little")
                    pc += 4
                    if pc + ln > n:
                        return False, "BAD_OPCODE (truncated PUSHDATA4 data)", ops
                    data = script[pc : pc + ln]
                    pc += ln
                    if minimal_data and ln <= 65535:
                        return False, "MINIMALDATA pushdata4", ops
                if len(data) > 520:
                    return False, "push > 520 B", ops
                if fexec:
                    stk.append(data)
            else:
                if op > 0x60:
                    ops += 1
                    if ops > MAX_OPS_PER_SCRIPT:
                        return False, f"op limit exceeded ({ops})", ops
                if op == OP_1NEGATE:
                    if fexec:
                        stk.append(encode_scriptnum(-1))
                elif OP_1 <= op <= OP_16:
                    if fexec:
                        stk.append(encode_scriptnum(op - 0x50))
                elif op in (OP_IF, OP_NOTIF):
                    if fexec:
                        if not stk:
                            return False, "STACK_UNDERFLOW", ops
                        v = stk.pop()
                        if minimal_data and v not in (b"", b"\x01"):
                            return False, "MINIMALIF", ops
                        cond = is_true(v)
                        vf_exec.append(not cond if op == OP_NOTIF else cond)
                    else:
                        vf_exec.append(False)
                elif op == OP_ELSE:
                    if not vf_exec:
                        return False, "UNBALANCED_ELSE", ops
                    vf_exec[-1] = not vf_exec[-1]
                elif op == OP_ENDIF:
                    if not vf_exec:
                        return False, "UNBALANCED_ENDIF", ops
                    vf_exec.pop()
                elif not fexec:
                    continue
                elif op == OP_NOP:
                    pass
                elif op == OP_2DROP:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    stk.pop()
                    stk.pop()
                elif op == OP_2DUP:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    stk.extend(stk[-2:])
                elif op == OP_3DUP:
                    if len(stk) < 3:
                        return False, "STACK_UNDERFLOW", ops
                    stk.extend(stk[-3:])
                elif op == OP_2OVER:
                    if len(stk) < 4:
                        return False, "STACK_UNDERFLOW", ops
                    stk.extend([stk[-4], stk[-3]])
                elif op == OP_DROP:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.pop()
                elif op == OP_DUP:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(stk[-1])
                elif op == OP_OVER:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(stk[-2])
                elif op == OP_SWAP:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    stk[-2], stk[-1] = stk[-1], stk[-2]
                elif op == OP_TUCK:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    stk.insert(-2, stk[-1])
                elif op == OP_PICK:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    d = decode_num(stk.pop())
                    if d < 0 or d >= len(stk):
                        return False, f"PICK OOB {d}", ops
                    stk.append(stk[-1 - d])
                elif op == OP_ROLL:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    d = decode_num(stk.pop())
                    if d < 0 or d >= len(stk):
                        return False, f"ROLL OOB {d}", ops
                    stk.append(stk.pop(-1 - d))
                elif op == OP_SIZE:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(encode_scriptnum(len(stk[-1])))
                elif op == OP_EQUALVERIFY:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    if stk.pop() != stk.pop():
                        return False, "EQUALVERIFY failed", ops
                elif op == OP_ABS:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(encode_scriptnum(abs(decode_num(stk.pop()))))
                elif op == OP_ADD:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    b = decode_num(stk.pop())
                    a = decode_num(stk.pop())
                    stk.append(encode_scriptnum(a + b))
                elif op == OP_SUB:
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    b = decode_num(stk.pop())
                    a = decode_num(stk.pop())
                    stk.append(encode_scriptnum(a - b))
                elif op == OP_RIPEMD160:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(rmd160(stk.pop()))
                elif op == OP_SHA256:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(sha256(stk.pop()))
                elif op == OP_HASH160:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(hash160(stk.pop()))
                elif op == OP_HASH256:
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    stk.append(hash256(stk.pop()))
                elif op == OP_CODESEPARATOR:
                    last_cs = pc
                elif op in (OP_CHECKSIG, OP_CHECKSIGVERIFY):
                    if len(stk) < 2:
                        return False, "STACK_UNDERFLOW", ops
                    pk = stk.pop()
                    sig = stk.pop()
                    if sig and not is_valid_der_sig_with_hashtype(sig):
                        return False, "DERSIG violation", ops
                    if sig and (len(pk) != 33 or pk[0] not in (2, 3)):
                        return False, "WITNESS_PUBKEYTYPE violation", ops
                    ok = bool(sig) and bool(sig_oracle(sig, pk, last_cs))
                    if op == OP_CHECKSIGVERIFY:
                        if not ok:
                            return False, "CHECKSIGVERIFY failed", ops
                    else:
                        stk.append(b"\x01" if ok else b"")
                elif op in (OP_CHECKMULTISIG, OP_CHECKMULTISIGVERIFY):
                    if len(stk) < 1:
                        return False, "STACK_UNDERFLOW", ops
                    nk = decode_num(stk.pop())
                    if nk < 0 or nk > 20:
                        return False, f"CMS bad nk={nk}", ops
                    ops += nk
                    if ops > MAX_OPS_PER_SCRIPT:
                        return False, f"CMS op limit exceeded ({ops})", ops
                    if len(stk) < nk + 1:
                        return False, "STACK_UNDERFLOW", ops
                    pks = [stk.pop() for _ in range(nk)]
                    ns = decode_num(stk.pop())
                    if ns < 0 or ns > nk:
                        return False, f"CMS bad ns={ns}", ops
                    if len(stk) < ns + 1:
                        return False, "STACK_UNDERFLOW", ops
                    sigs = [stk.pop() for _ in range(ns)]
                    dummy = stk.pop()
                    if dummy != b"":
                        return False, "NULLDUMMY violation", ops
                    ok = True
                    ki = 0
                    for s in sigs:
                        if s and not is_valid_der_sig_with_hashtype(s):
                            return False, "CMS DERSIG violation", ops
                        matched = False
                        while ki < nk:
                            pk = pks[ki]
                            ki += 1
                            if s and sig_oracle(s, pk, last_cs):
                                matched = True
                                break
                        if not matched:
                            ok = False
                            break
                    if op == OP_CHECKMULTISIGVERIFY:
                        if not ok:
                            return False, "CHECKMULTISIGVERIFY failed", ops
                    else:
                        stk.append(b"\x01" if ok else b"")
                else:
                    return False, f"unsupported op 0x{op:02x}", ops
            if len(stk) > 1000:
                return False, "stack > 1000", ops
        if vf_exec:
            return False, "unbalanced IF", ops
        if len(stk) != 1 or not is_true(stk[-1]):
            return False, f"CLEANSTACK/truthy failed (len={len(stk)})", ops
        return True, "OK", ops
    except Exception as exc:
        return False, str(exc), ops


# ---------------------------------------------------------------------------
# Deterministic Test-Only SHA-256 Counter DRBG (NEVER used by default!)
# ---------------------------------------------------------------------------
class _Sha256TestDrbg:
    """Test-vector-only SHA-256 counter DRBG (explicit opt-in; production uses OS CSPRNG)."""

    def __init__(self, seed_str: str):
        self._key = hashlib.sha256(b"pqsb-insecure-test-drbg:" + seed_str.encode()).digest()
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


# ---------------------------------------------------------------------------
# Finalized Co-Signed Standard SegWit P2WSH Profiles & Unified Compiler
# ---------------------------------------------------------------------------
SEGWIT_PROFILES = {
    "cs-flat120-h8": {
        "name": "cs-flat120-h8",
        "description": "Flat 120 half-cell pool + ~128 b ECDSA Co-Sig, 80.0 b with ECDSA broken, 1,272 vB with the nonce output",
        "h": 8,
        "P": 120,
        "mu": 1,
        "Ds": [58, 59, 57, 59, 59, 59, 59, 59],
        "topo": (2, 0, 0),
        "k_tight": 2,
        "interior_core": True,
        "bottom_tag_survive": False,
        "use_ak3": False,
        "cosig_head": True,
        "kernel_id": 4,  # sw_hc512_d57 (general O(1) half-cell D=57)
        "spec": [
            ("load_dup", 2), ("op", "SUB"), ("op", "ABS"),
            ("load_dup", 2), ("op", "SUB"), ("op", "ABS"),
            ("load_dup", 3), ("tag",), ("op", "SUB"), ("op", "ABS"),
            ("load_unpinned", 1), ("tag",), ("tag",), ("tag",),
        ],
    },
}


def generate_halfcell_pool(
    P: int,
    *,
    insecure_test_seed: str | None = None,
) -> tuple[list[int], list[bytes], list[bytes], list[bytes]]:
    """
    Generate P sorted-r_200 half-cell 0x800000 scalars using OS CSPRNG (`secrets.randbelow`):
      s_i = (1 + i) * 2^248 + 2^247 + r_i,   2^129 <= r_0 < ... < r_{P-1} < 2^200.
    Guarantees:
      - Exact 60 B strict-DER openings S_i = der(R_X, s_i)
      - Zero D=59 scalar overlaps across all +-s_i mod N
      - Exact top23 half-cell alignment for O(1) GPU/CPU bitmask screening
      - Every tag_i = SHA-256(S_i) is Bitcoin Script truthy (required for Bottom-Tag-Survive)
    """
    assert 1 <= P <= 126
    r_lo = 1 << 129
    r_hi = 1 << 200
    span = r_hi - r_lo
    if insecure_test_seed is not None:
        print(
            f"WARNING: Using INSECURE deterministic test seed ({insecure_test_seed!r}). "
            "NEVER use deterministic seeds for real funds!",
            file=sys.stderr,
        )
        drbg = _Sha256TestDrbg(insecure_test_seed)
        draw = drbg.randbelow
    else:
        draw = secrets.randbelow

    seen_r: set[int] = set()
    while len(seen_r) < P:
        seen_r.add(r_lo + draw(span))
    rs = sorted(seen_r)

    cell = 1 << 248
    half = 1 << 247
    scalars: list[int] = []
    openings: list[bytes] = []
    tags_raw: list[bytes] = []
    coms: list[bytes] = []
    for i in range(P):
        s = (1 + i) * cell + half + rs[i]
        sig = der_sig(R_X, s, 0x01)
        assert len(sig) == 60
        tag = sha256(sig)
        com = rmd160(tag)
        assert any(b != 0 for b in tag[:-1]) or (tag[-1] not in (0, 0x80))
        for v in (s % SECP_N, (-s) % SECP_N):
            assert ((v >> 224) + 1) & 0x7FFFFF in (0, 1)
        scalars.append(s)
        openings.append(sig)
        tags_raw.append(tag)
        coms.append(com)
    signed = sorted(v % SECP_N for x in scalars for v in (x, -x))
    min_gap = min((signed[(i + 1) % len(signed)] - signed[i]) % SECP_N for i in range(len(signed)))
    assert min_gap > 2 * short_sig_bounds(59)[1], "D=59 overlap detected"
    return scalars, openings, tags_raw, coms


def _build_core(h: int, b_sb: int, b_ta: int, t_ta: int):
    cmsv_k = (h - b_sb) + (h - b_ta - t_ta)
    assert cmsv_k <= 20
    core: list[tuple[str, int]] = []
    for k in range(b_sb):
        core += [("S", k), ("B", k)]
    for k in range(b_ta):
        core += [("T", k), ("A", k)]
    core += [("null", 0)]
    for k in range(b_sb, h):
        core.append(("S", k))
    for k in range(b_ta + t_ta, h):
        core.append(("T", k))
    core.append(("km", cmsv_k))
    for k in range(b_sb, h):
        core.append(("B", k))
    for k in range(b_ta + t_ta, h):
        core.append(("A", k))
    for k in range(b_ta, b_ta + t_ta):
        core += [("T", k), ("A", k)]
    pos_B = {k: core.index(("B", k)) for k in range(h)}
    pos_A = {k: core.index(("A", k)) for k in range(h)}
    return core, cmsv_k, pos_B, pos_A


def _bip143_rem(script_code_len: int) -> int:
    vi_len = 1 if script_code_len < 0xFD else 3
    preimage_len = 104 + vi_len + script_code_len + 52
    return (preimage_len - 8) % 64


def _emit_drain(buf: bytearray, n_dr: int, r_l: int, s_l: int) -> tuple[int, int]:
    if n_dr <= 0:
        return r_l, s_l
    rem = n_dr
    while rem >= 2 and r_l >= 2:
        buf.append(OP_2DROP)
        rem -= 2
        r_l -= 2
    if rem >= 2 and r_l == 1 and s_l >= 1:
        buf.append(OP_2DROP)
        rem -= 2
        r_l -= 1
        s_l -= 1
    elif rem == 1 and r_l >= 1:
        buf.append(OP_DROP)
        rem -= 1
        r_l -= 1
    while rem >= 3 and s_l >= 3:
        buf.append(OP_CHECKMULTISIGVERIFY)
        rem -= 3
        s_l -= 3
    while rem >= 2 and s_l >= 2:
        buf.append(OP_2DROP)
        rem -= 2
        s_l -= 2
    if rem == 1 and s_l >= 1:
        buf.append(OP_DROP)
        rem -= 1
        s_l -= 1
    assert rem == 0
    return r_l, s_l


def _spec_to_steps(spec: list) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    i = 0
    n = len(spec)
    while i < n:
        st = spec[i]
        k = st[0]
        if k == "load_dup":
            out.append((0, st[1], 0))
            i += 1
        elif k == "load_unpinned":
            out.append((1, st[1], 0))
            i += 1
        elif k == "tag":
            out.append((2, OP_STEP_ID, 0))
            i += 1
        elif k == "op":
            if st[1] == "SUB" and i + 1 < n and spec[i + 1] == ("op", "ABS"):
                out.append((3, OP_STEP_AD2, 0))
                i += 2
            elif st[1] == "SUB":
                out.append((3, OP_STEP_SUB, 0))
                i += 1
            elif st[1] == "ADD":
                out.append((3, OP_STEP_ADD, 0))
                i += 1
            elif st[1] == "TUCK":
                out.append((3, OP_STEP_TUCK, 0))
                i += 1
            else:
                raise ValueError(st)
        else:
            raise ValueError(st)
    return out


def compile_segwit_vault(
    profile_name: str = "cs-flat120-h8",
    *,
    insecure_test_seed: str | None = None,
    mu_override: int | None = None,
) -> dict:
    """
    Compile a co-signed Standard SegWit P2WSH PQSB vault with exact gap=64 B, rem=(35, 35) alignment.
    Uses OS CSPRNG (`secrets.randbelow`) by default for both the half-cell pool and the ECDSA co-signing key.
    """
    if profile_name not in SEGWIT_PROFILES:
        raise ValueError(f"Unknown profile {profile_name!r}; expected one of {list(SEGWIT_PROFILES)}")
    cfg = SEGWIT_PROFILES[profile_name]
    h: int = cfg["h"]
    P: int = cfg["P"]
    mu: int = mu_override if mu_override is not None else cfg["mu"]
    Ds: list[int] = list(cfg["Ds"])
    b_sb, b_ta, t_ta = cfg["topo"]
    kt: int = cfg["k_tight"]
    interior_core: bool = cfg["interior_core"]
    bts: bool = cfg["bottom_tag_survive"]
    use_ak3: bool = cfg["use_ak3"]
    cosig_head: bool = bool(cfg.get("cosig_head", True))
    spec: list = list(cfg["spec"])
    t_cnt = sum(1 for st in spec if st[0] == "tag")
    P_rem = P - h - t_cnt

    pool_seed = f"{insecure_test_seed}:{profile_name}" if insecure_test_seed is not None else None
    scalars, openings, tags_raw, coms = generate_halfcell_pool(P, insecure_test_seed=pool_seed)
    if cosig_head:
        if insecure_test_seed is not None:
            cosig_priv = 1 + _Sha256TestDrbg(f"{insecure_test_seed}:{profile_name}:cosig").randbelow(SECP_N - 1)
        else:
            cosig_priv = 1 + secrets.randbelow(SECP_N - 1)
        cosig_sk = cosig_priv.to_bytes(32, "big")
        pt_co = ec_mul_g(cosig_priv)
        assert pt_co is not None
        cosig_pk = ec_compress(pt_co)
    else:
        cosig_priv = 0
        cosig_sk = b"\x00" * 32
        cosig_pk = b""
    # Secret per-vault trailing pad (last push of the script, so it is in every scriptCode): until the spend
    # reveals the script, nobody else can compute any sighash of it. It is also the final truthy stack item.
    if insecure_test_seed is not None:
        pad_secret = _Sha256TestDrbg(f"{insecure_test_seed}:{profile_name}:pad").randbytes(75)
    else:
        pad_secret = secrets.token_bytes(75)
    assert any(pad_secret[:7]), "pad must be truthy; compile again"
    core, cmsv_k, pos_B, _ = _build_core(h, b_sb, b_ta, t_ta)
    off_B = {k: len(core) - 1 - pos_B[k] for k in range(h)}
    off_S = {k: len(core) - 1 - core.index(("S", k)) for k in range(h)}

    # Gate preload and pool height schedule
    pts: dict[int, int] = {}
    aks: dict[int, int] = {}
    if use_ak3:
        req_pt = 0
        for k in range(h - 1, -1, -1):
            pt = Ds[k] - off_B[k] - 3
            pts[k], aks[k] = pt, 3
            req_pt = max(req_pt, pt)
        cur_cap = max(req_pt, P_rem)
        for k in range(h - 1, -1, -1):
            best_c = None
            for ak in (3, 2, 1):
                pt = Ds[k] - off_B[k] - ak
                if pt <= cur_cap:
                    score = ((cur_cap - pt) % 2, -pt)
                    if best_c is None or score < best_c[0]:
                        best_c = (score, ak, pt)
            assert best_c is not None
            aks[k], pts[k] = best_c[1], best_c[2]
            cur_cap = pts[k]
        spacers = max(0, max(pts.values()) - P_rem)
    else:
        req_pt = 0
        for k in range(h - 1, -1, -1):
            ak = 2 if (Ds[k] - off_B[k]) % 2 == 0 else 1
            pt = Ds[k] - off_B[k] - ak
            aks[k], pts[k] = ak, pt
            req_pt = max(req_pt, pt)
        spacers = max(0, req_pt - P_rem)

    early_tags = [("tag", j) for j in range(t_cnt - 2, -1, -1)]
    last_tag = [("tag", t_cnt - 1)]
    idx_list = [("idx", j) for j in range(h - 1, -1, -1)]

    if interior_core:
        # Interior-Core layout: tag_{last} at below[0], core[:-1], early_tags, A_top, idx_above
        assert core[-1][0] == "A"
        below: list[tuple] = last_tag + core[:-1] + early_tags + [core[-1]] + idx_list
    else:
        # Bottom-Tag-Survive layout: tag_{last} at below[0], early_tags, idx_below, core
        below = last_tag + early_tags + idx_list + list(core)
    init_below = list(below) + ([("cosig", 0)] if cosig_head else [])

    # Gate assignment g_seq (keeps PICK depths <= 127 for 1-byte pushes on interior_core)
    if interior_core:
        bl_sim = list(below)
        psz_s = P + spacers
        ab_s = 0
        pos_s = 0
        ti_s = 0
        base_d = [0] * h
        for st in spec:
            kf = st[0]
            if kf == "load_dup":
                k = st[1]
                for m in range(k):
                    bl_sim.remove(("idx", pos_s + m))
                    ab_s += 1
                ab_s += k
                for m in range(k - 1, -1, -1):
                    psz_s -= 1
                    base_d[pos_s + m] = ab_s + psz_s + (len(bl_sim) - 1 - bl_sim.index(core[-1]))
                    ab_s -= 1
                pos_s += k
            elif kf == "load_unpinned":
                for _ in range(st[1]):
                    bl_sim.remove(("idx", pos_s))
                    psz_s -= 1
                    ab_s += 1
                    base_d[pos_s] = ab_s + psz_s + (len(bl_sim) - 1 - bl_sim.index(core[-1]))
                    ab_s -= 1
                    pos_s += 1
            elif kf == "op":
                if st[1] in ("SUB", "ADD"):
                    ab_s -= 1
                elif st[1] == "TUCK":
                    ab_s += 1
            elif kf == "tag":
                psz_s -= 1
                bl_sim.remove(("tag", ti_s))
                ab_s -= 1
                ti_s += 1
        g_seq = [-1] * h
        sa = sorted(range(h), key=lambda p: (base_d[p], p))
        ga = sorted(range(h), key=lambda k: (off_S[k], k))
        bk = 0
        for kk in range(1, h + 1):
            if all(base_d[sa[i]] + off_S[ga[kk - 1 - i]] <= 127 for i in range(kk)):
                bk = kk
            else:
                break
        for i in range(bk):
            g_seq[sa[i]] = ga[bk - 1 - i]
        for i in range(bk, h):
            g_seq[sa[i]] = ga[i]
    else:
        g_seq = list(range(h - 1, -1, -1))

    # Section 1: Optional Head Co-Signature + spacers + P sorted HASH160 commitments
    scr = bytearray()
    if cosig_head:
        scr += push_bytes(cosig_pk) + bytes([OP_CHECKSIGVERIFY])
    scr += bytes([OP_0]) * spacers
    for j in range(P - 1, -1, -1):
        scr += push_bytes(coms[j])

    psz = P + spacers
    real_left = P
    sp_left = spacers
    above = 0

    def depth(lbl: tuple) -> int:
        return above + psz + (len(below) - 1 - below.index(lbl))

    # Section 2: Pool pops + arithmetic tag checks
    pos = 0
    ti = 0
    for st in spec:
        kf = st[0]
        if kf == "load_dup":
            k = st[1]
            for m in range(k):
                lbl = ("idx", pos + m)
                scr += push_num(depth(lbl)) + bytes([OP_ROLL])
                below.remove(lbl)
                above += 1
            scr.append({1: OP_DUP, 2: OP_2DUP, 3: OP_3DUP}[k])
            above += k
            for m in range(k - 1, -1, -1):
                scr.append(OP_ROLL)
                psz -= 1
                real_left -= 1
                scr += push_num(depth(("S", g_seq[pos + m]))) + bytes([OP_PICK, OP_HASH160, OP_EQUALVERIFY])
                above -= 1
            pos += k
        elif kf == "load_unpinned":
            for _ in range(st[1]):
                lbl = ("idx", pos)
                scr += push_num(depth(lbl)) + bytes([OP_ROLL, OP_ROLL])
                below.remove(lbl)
                psz -= 1
                real_left -= 1
                above += 1
                scr += push_num(depth(("S", g_seq[pos]))) + bytes([OP_PICK, OP_HASH160, OP_EQUALVERIFY])
                above -= 1
                pos += 1
        elif kf == "op":
            opn = st[1]
            if opn == "SUB":
                scr.append(OP_SUB)
                above -= 1
            elif opn == "ADD":
                scr.append(OP_ADD)
                above -= 1
            elif opn == "ABS":
                scr.append(OP_ABS)
            elif opn == "TUCK":
                scr.append(OP_TUCK)
                above += 1
            else:
                raise ValueError(st)
        elif kf == "tag":
            scr.append(OP_ROLL)
            psz -= 1
            real_left -= 1
            lt = ("tag", ti)
            if bts and ti == t_cnt - 1:
                assert below[0] == lt
                scr += push_num(depth(lt)) + bytes([OP_PICK, OP_RIPEMD160, OP_EQUALVERIFY])
            else:
                scr += push_num(depth(lt)) + bytes([OP_ROLL, OP_RIPEMD160, OP_EQUALVERIFY])
                below.remove(lt)
            above -= 1
            ti += 1

    exp_below = (last_tag + list(core)) if bts else list(core)
    assert below == exp_below and above == 0 and pos == h and ti == t_cnt

    def dp_c(lbl: tuple, cp: int, extra_ab: int = 0) -> int:
        return extra_ab + cp + (len(core) - 1 - core.index(lbl))

    def emit_gate(buf: bytearray, k: int, cp: int, ak: int) -> None:
        if ak == 3:
            buf += push_num(dp_c(("S", k), cp)) + bytes([OP_PICK])
            buf += push_num(dp_c(("A", k), cp, 1)) + bytes([OP_PICK])
            buf += push_num(dp_c(("T", k), cp, 2)) + bytes([OP_PICK, OP_SIZE, OP_PICK, OP_CHECKSIGVERIFY, OP_CHECKSIGVERIFY])
        elif ak == 2:
            buf += push_num(dp_c(("S", k), cp)) + bytes([OP_PICK])
            buf += push_num(dp_c(("T", k), cp, 1)) + bytes([OP_PICK, OP_SIZE, OP_PICK, OP_CHECKSIGVERIFY])
            buf += push_num(dp_c(("A", k), cp, 1)) + bytes([OP_PICK, OP_CHECKSIGVERIFY])
        elif ak == 1:
            buf += push_num(dp_c(("T", k), cp)) + bytes([OP_PICK, OP_SIZE, OP_PICK, OP_CHECKSIGVERIFY])
            buf += push_num(dp_c(("S", k), cp)) + bytes([OP_PICK])
            buf += push_num(dp_c(("A", k), cp, 1)) + bytes([OP_PICK, OP_CHECKSIGVERIFY])
        else:
            raise ValueError(f"Invalid ak={ak}")

    # Section 3 (upper gates h-1 down to kt+1)
    cs_hi: dict[int, int] = {}
    for k in range(h - 1, kt, -1):
        pt, ak = pts[k], aks[k]
        assert 0 <= pt <= psz
        real_left, sp_left = _emit_drain(scr, psz - pt, real_left, sp_left)
        psz = pt
        emit_gate(scr, k, psz, ak)
        if k > kt + 1:
            scr.append(OP_CODESEPARATOR)
            cs_hi[k] = len(scr)

    # Section 4 base + Mid-Gate gap=64 B, rem=(35, 35) optimization
    sec4_base = (
        bytes([OP_CHECKSIGVERIFY]) * t_ta
        + push_num(cmsv_k)
        + bytes([OP_CHECKMULTISIGVERIFY])
        + bytes([OP_CHECKSIGVERIFY]) * (b_sb + b_ta)
    )
    sec4_a7 = bytearray(sec4_base)
    sec4_a7[-1] = OP_CHECKSIG if (b_sb + b_ta) > 0 else OP_CHECKMULTISIG

    if use_ak3:
        kt_aks = (3, 2, 1)
    else:
        kt_aks = (2,) if (Ds[kt] - off_B[kt]) % 2 == 0 else (1, 3)

    best = None
    for ak_kt in kt_aks:
        req_b: dict[int, tuple[int, int]] = {}
        ok_r = True
        for k in range(kt, -1, -1):
            ak = ak_kt if k == kt else aks[k]
            pt = Ds[k] - off_B[k] - ak
            if not (0 <= pt <= psz):
                ok_r = False
                break
            req_b[k] = (pt, ak)
        if not ok_r:
            continue
        cap = psz
        for k in range(kt, -1, -1):
            if req_b[k][0] > cap:
                ok_r = False
                break
            cap = req_b[k][0]
        if not ok_r:
            continue

        p_kt = req_b[kt][0]
        if ak_kt == 1:
            pre_chunks = [
                push_num(dp_c(("T", kt), p_kt)) + bytes([OP_PICK]),
                bytes([OP_SIZE]),
                bytes([OP_PICK]),
            ]
            post_kt = (
                bytes([OP_CHECKSIGVERIFY])
                + push_num(dp_c(("S", kt), p_kt)) + bytes([OP_PICK])
                + push_num(dp_c(("A", kt), p_kt, 1)) + bytes([OP_PICK, OP_CHECKSIGVERIFY])
            )
        elif ak_kt == 2:
            pre_chunks = [
                push_num(dp_c(("S", kt), p_kt)) + bytes([OP_PICK]),
                push_num(dp_c(("T", kt), p_kt, 1)) + bytes([OP_PICK]),
                bytes([OP_SIZE]),
                bytes([OP_PICK]),
            ]
            post_kt = bytes([OP_CHECKSIGVERIFY]) + push_num(dp_c(("A", kt), p_kt, 1)) + bytes([OP_PICK, OP_CHECKSIGVERIFY])
        else:
            pre_chunks = [
                push_num(dp_c(("S", kt), p_kt, 0)) + bytes([OP_PICK]),
                push_num(dp_c(("A", kt), p_kt, 1)) + bytes([OP_PICK]),
                push_num(dp_c(("T", kt), p_kt, 2)) + bytes([OP_PICK]),
                bytes([OP_SIZE]),
                bytes([OP_PICK]),
            ]
            post_kt = bytes([OP_CHECKSIGVERIFY, OP_CHECKSIGVERIFY])

        n_tot_kt = psz - p_kt
        r_akt = max(0, real_left - n_tot_kt)
        s_akt = sp_left - max(0, n_tot_kt - real_left)
        rest_buf = bytearray([OP_CODESEPARATOR]) if kt > 0 else bytearray()
        rest_cs_rel = {kt: len(rest_buf)} if kt > 0 else {}
        c_psz = p_kt
        rr, ss = r_akt, s_akt
        for k in range(kt - 1, -1, -1):
            pt, ak = req_b[k]
            rr, ss = _emit_drain(rest_buf, c_psz - pt, rr, ss)
            c_psz = pt
            emit_gate(rest_buf, k, c_psz, ak)
            if k > 0:
                rest_buf.append(OP_CODESEPARATOR)
                rest_cs_rel[k] = len(rest_buf)

        for si_pre in range(len(pre_chunks) + 1):
            bef_cs = b"".join(pre_chunks[:si_pre])
            aft_cs = b"".join(pre_chunks[si_pre:]) + post_kt
            n_pre_opts = [n_tot_kt] if si_pre > 0 else list(range(0, n_tot_kt + 1))
            for n_pre in n_pre_opts:
                b_dr1 = bytearray()
                r1, s1 = _emit_drain(b_dr1, n_pre, real_left, sp_left)
                b_dr2 = bytearray()
                _emit_drain(b_dr2, n_tot_kt - n_pre, r1, s1)
                for n_mid0 in range(0, c_psz + 1):
                    b_mid0 = bytearray()
                    rm, sm = _emit_drain(b_mid0, n_mid0, rr, ss)
                    gap = len(b_dr2) + len(aft_cs) + len(rest_buf) + len(b_mid0) + 1
                    if gap != 64:
                        continue
                    b_post0 = bytearray()
                    _emit_drain(b_post0, c_psz - n_mid0, rm, sm)
                    if bts:
                        pad_opts = [(0, sec4_base)]
                    else:
                        pad_opts = [(pl, sec4_base + bytes([pl - 1]) + pad_secret[: pl - 1]) for pl in range(9, 77)]
                    for pad_b, s4_tail in pad_opts:
                        L0 = len(b_post0) + len(s4_tail)
                        Lt = L0 + 64
                        if Lt >= 253:
                            continue
                        if _bip143_rem(L0) != 35 or _bip143_rem(Lt) != 35:
                            continue
                        full = bytearray(scr)
                        full += b_dr1 + bef_cs + bytes([OP_CODESEPARATOR])
                        cs_kt1 = len(full)
                        full += b_dr2 + aft_cs
                        rest_start = len(full)
                        full += rest_buf + b_mid0 + bytes([OP_CODESEPARATOR])
                        cs_0 = len(full)
                        full += b_post0 + s4_tail
                        full_scr = bytes(full)
                        rops = count_script_ops(full_scr) + cmsv_k
                        if rops > MAX_OPS_PER_SCRIPT:
                            continue
                        key = (len(full_scr), rops, pad_b)
                        if best is None or key < best[0]:
                            cs_all = dict(cs_hi)
                            cs_all[kt + 1] = cs_kt1
                            for rk, rv in rest_cs_rel.items():
                                cs_all[rk] = rest_start + rv
                            cs_all[0] = cs_0
                            best = (key, full_scr, cs_all, rops, L0, Lt)
                        break

    assert best is not None, f"{profile_name}: failed to align gap=64 rem=(35,35)"
    assert best[0][2] >= 9, f"{profile_name}: script must end in a secret pad of at least 8 bytes"
    _, script, cs_gates, rops, L0, Lt = best
    assert len(script) <= MAX_STANDARD_P2WSH_SCRIPT_SIZE
    assert rops <= MAX_OPS_PER_SCRIPT
    assert cs_gates[0] - cs_gates[kt + 1] == 64

    return {
        "profile": profile_name,
        "h": h,
        "P": P,
        "N": P,
        "mu": mu,
        "Ds": Ds,
        "k_tight": kt,
        "cosig_head": cosig_head,
        "cosig_priv": cosig_priv,
        "cosig_sk": cosig_sk,
        "cosig_pk": cosig_pk,
        "kernel_id": cfg["kernel_id"],
        "spec": spec,
        "steps": _spec_to_steps(spec),
        "t_cnt": t_cnt,
        "script": script,
        "script_len": len(script),
        "ops": rops,
        "L0": L0,
        "Lt": Lt,
        "g_seq": g_seq,
        "cs_gates": cs_gates,
        "cs_list": [cs_gates[k] for k in range(h)],
        "init_below": init_below,
        "scalars": scalars,
        "openings": openings,
        "tags_raw": tags_raw,
        "coms": coms,
        "spent_by": None,
    }


def sim_sec2_forward(P: int, spec: list, entries: list[int]) -> tuple[bool, list[int], list[int]]:
    """Pure-Python forward simulator of Section 2 pool pops, arithmetic, and tag selections."""
    pool = list(range(P))
    parked: list[int] = []
    idxs_w: list[int] = []
    tags_w: list[int] = []
    entries_set = set(entries)
    pos = 0
    for st in spec:
        kf = st[0]
        if kf == "load_dup":
            k = st[1]
            a = len(parked)
            tmp = [0] * k
            for m in range(k - 1, -1, -1):
                e = entries[pos + m]
                if e not in pool:
                    return False, [], []
                p = pool.index(e)
                pool.pop(p)
                tmp[m] = p + a + k + m
            idxs_w.extend(tmp)
            parked.extend(tmp)
            pos += k
        elif kf == "load_unpinned":
            for _ in range(st[1]):
                e = entries[pos]
                if e not in pool:
                    return False, [], []
                p = pool.index(e)
                pool.pop(p)
                idxs_w.append(p + len(parked))
                pos += 1
        elif kf == "op":
            opn = st[1]
            if opn == "SUB":
                b = parked.pop()
                a = parked.pop()
                parked.append(a - b)
            elif opn == "ADD":
                b = parked.pop()
                a = parked.pop()
                parked.append(a + b)
            elif opn == "ABS":
                parked[-1] = abs(parked[-1])
            elif opn == "TUCK":
                x2 = parked[-1]
                parked.insert(-2, x2)
            else:
                raise ValueError(st)
        elif kf == "tag":
            d = parked.pop()
            cpos = d - len(parked)
            if not (0 <= cpos < len(pool)):
                return False, [], []
            ot = pool.pop(cpos)
            if ot in entries_set:
                return False, [], []
            tags_w.append(ot)
        else:
            raise ValueError(st)
    return True, idxs_w, tags_w


def count_arrangements(P: int, spec: list, entries: list[int], target_tags: list[int]) -> int:
    """
    Independently compute the EXACT number of permutations of `entries` whose Section-2 execution
    yields the exact tag set `set(target_tags)` (100% pure Python, never trusts solver `arr_val`).
    """
    h = len(entries)
    if len(set(entries)) != h:
        return 0
    tm = set(target_tags)
    if len(tm) != len(target_tags) or (tm & set(entries)):
        return 0

    # Precompute exact lower/upper current-position range bounds for any parked value that feeds
    # directly (without further arithmetic) into a later `tag` step.
    steps = _spec_to_steps(spec)
    n_steps = len(steps)
    tm_sorted = sorted(tm)
    om_lt = {t: sum(1 for e in entries if e < t) for t in tm_sorted}

    # Track stack of provenance tags to find steps whose output directly feeds a `tag` step
    prov: list[tuple[str, int, int]] = []  # ("b", si, slot_k) or ("p", si, 0)
    b_rule: dict[tuple[int, int], tuple[int, int, int]] = {}
    p_rule: dict[int, tuple[int, int, int]] = {}
    g_done_s = 0
    t_done_s = 0
    for si, (kind, arg, _) in enumerate(steps):
        if kind == 0:
            for slot_k in range(arg):
                prov.append(("b", si, slot_k))
            g_done_s += arg
        elif kind == 1:
            g_done_s += arg
        elif kind == 3:
            if arg == OP_STEP_TUCK:
                x2 = prov[-1]
                prov.insert(-2, x2)
            else:
                prov.pop()
                if arg in (OP_STEP_SUB, OP_STEP_ADD, OP_STEP_AD2):
                    prov.pop()
                prov.append(("p", si, 0))
        elif kind == 2:
            src = prov.pop()
            rule = (len(prov), h - g_done_s, t_done_s)  # (ab_at_tag, g_rem_at_tag, t_done_at_tag)
            if src[0] == "b":
                b_rule[(src[1], src[2])] = rule
            else:
                p_rule[src[1]] = rule
            t_done_s += 1

    def can_hit(val: int, rule: tuple[int, int, int]) -> bool:
        ab_t, g_rem_t, t_done_t = rule
        cp = val - ab_t
        g_done_t = h - g_rem_t
        for ot in tm_sorted:
            oml = om_lt[ot]
            lo = ot - min(oml, g_done_t) - t_done_t
            hi = ot - max(0, oml - g_rem_t)
            if lo <= cp <= hi:
                return True
        return False

    # Bitmask helpers over [0..P-1]
    def orig_to_cur(rem_mask: int, o: int) -> int:
        return o - (rem_mask & ((1 << o) - 1)).bit_count()

    def cur_to_orig(rem_mask: int, cpos: int) -> int:
        # Find the cpos-th unset bit in rem_mask in [0..P-1]
        lo, hi = 0, P - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            unset = (mid + 1) - (rem_mask & ((1 << (mid + 1)) - 1)).bit_count()
            if unset > cpos:
                hi = mid
            else:
                lo = mid + 1
        return lo

    fact = [1]
    for i in range(1, h + 1):
        fact.append(fact[-1] * i)

    cnt = 0

    def choose_u(si: int, k_left: int, start_i: int, um: int, rem: int, pc: int, ab: int, parked: list[int], mult: int) -> None:
        if k_left == 0:
            dfs(si + 1, 0, um, rem, pc, ab, parked, mult)
            return
        for i in range(start_i, h - k_left + 1):
            if not (um & (1 << i)):
                choose_u(si, k_left - 1, i + 1, um | (1 << i), rem | (1 << entries[i]), pc - 1, ab, parked, mult)

    def dfs(si: int, sk: int, um: int, rem: int, pc: int, ab: int, parked: list[int], mult: int) -> None:
        nonlocal cnt
        copied = False
        while si < n_steps and steps[si][0] in (2, 3):
            if not copied:
                parked = list(parked)
                copied = True
            kind, arg, _ = steps[si]
            if kind == 3:
                if arg == OP_STEP_TUCK:
                    parked.insert(-2, parked[-1])
                    ab += 1
                else:
                    b = parked.pop()
                    a = parked.pop()
                    if arg == OP_STEP_SUB:
                        v = a - b
                    elif arg == OP_STEP_ADD:
                        v = a + b
                    elif arg == OP_STEP_AD2:
                        v = abs(a - b)
                    else:
                        raise ValueError(arg)
                    parked.append(v)
                    ab -= 1
                    rl = p_rule.get(si)
                    if rl is not None and not can_hit(v, rl):
                        return
            else:
                d = parked.pop()
                ab -= 1
                cpos = d - ab
                if cpos < 0 or cpos >= pc:
                    return
                ot = cur_to_orig(rem, cpos)
                if ot not in tm or (rem & (1 << ot)):
                    return
                rem |= 1 << ot
                pc -= 1
            si += 1
            sk = 0

        if si >= n_steps:
            cnt += mult
            return

        kind, arg, _ = steps[si]
        if kind == 0:
            m = arg
            sh = ab + (2 * m - 1) - sk
            slot_k = m - 1 - sk
            rl = b_rule.get((si, slot_k))
            if sk == 0:
                parked = list(parked) + [0] * m
                copied = True
            elif not copied:
                parked = list(parked)
                copied = True
            ns = si + 1 if (sk + 1 == m) else si
            nsk = 0 if (sk + 1 == m) else (sk + 1)
            nab = (ab + m) if (sk + 1 == m) else ab
            sl = ab + slot_k
            for i in range(h):
                if not (um & (1 << i)):
                    o = entries[i]
                    val = orig_to_cur(rem, o) + sh
                    if rl is not None and not can_hit(val, rl):
                        continue
                    parked[sl] = val
                    dfs(ns, nsk, um | (1 << i), rem | (1 << o), pc - 1, nab, parked, mult)
        elif kind == 1:
            k = arg
            if si + 1 == n_steps:
                cnt += mult * fact[k]
                return
            choose_u(si, k, 0, um, rem, pc, ab, parked, mult * fact[k])
        else:
            raise ValueError(kind)

    dfs(0, 0, 0, 0, P, 0, [], 1)
    return cnt


def pack_solve_spec(
    vault: dict,
    tx: SegWitTx,
    input_amount: int,
    *,
    coop_threads: int = 8,
    start_b0: int = 37,
    max_seconds: int = 60,
    chunk_tgs: int = 0,
    allow_unsafe_reuse: bool = False,
) -> bytes:
    """The signer's entry point: adds the signer's nonce output to tx.outputs (build the transaction without one),
    then packs the solver job (pack_grind_spec)."""
    if vault.get("spent_by") is not None and not allow_unsafe_reuse:
        raise RuntimeError(
            f"Refusing to re-sign single-use PQSB vault already spent by txid {vault['spent_by']}! "
            "Re-signing (RBF) leaks extra openings; use CPFP on a change output instead."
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
    return pack_grind_spec(
        vault, tx, input_amount, coop_threads=coop_threads, start_b0=start_b0, max_seconds=max_seconds, chunk_tgs=chunk_tgs
    )


def pack_grind_spec(
    vault: dict,
    tx: SegWitTx,
    input_amount: int,
    *,
    coop_threads: int = 8,
    start_b0: int = 37,
    max_seconds: int = 60,
    chunk_tgs: int = 0,
) -> bytes:
    """Pack binary SegWitSolveHeader + witnessScript for segwit_solver / segwit_cpu_solver. Draws nothing:
    `tx.outputs` is final and must already end in the nonce output drawn by whoever holds the vault's secrets
    (`pack_solve_spec` does both). The job holds every scalar and the co-signature key found in `vault`. Never give it
    to a machine that must not have them; such a machine builds its own job from a vault view with stand-in scalars
    and no key."""
    assert tx.outputs[-1][0] == 0 and len(tx.outputs[-1][1]) == 34 and tx.outputs[-1][1][:2] == b"\x6a\x20", (
        "the last output must be the signer's 256-bit nonce output"
    )
    # Enforce BIP-68 disable flag (bit 31) and ensure nSequence cannot hit 0xFFFFFFFF (which disables nLockTime).
    assert (tx.sequence & 0x80000000) != 0, (
        f"tx.sequence=0x{tx.sequence:08x} lacks BIP-68 disable bit 0x80000000 (risk of relative timelock trap)"
    )
    assert (tx.sequence & 0xFFFFFF00) != 0xFFFFFF00, (
        f"tx.sequence=0x{tx.sequence:08x} upper 24 bits must not be 0xFFFFFF00 (would allow 0xFFFFFFFF)"
    )

    h = vault["h"]
    P = vault["P"]
    script: bytes = vault["script"]
    steps: list[tuple[int, int, int]] = vault["steps"]
    Ds: list[int] = vault["Ds"]
    g_seq: list[int] = vault["g_seq"]
    cs_list: list[int] = vault["cs_list"]
    scalars: list[int] = vault["scalars"]
    has_cosig = 1 if vault.get("cosig_head") else 0
    cosig_sk: bytes = vault["cosig_sk"] if has_cosig else (b"\x00" * 32)
    assert len(cosig_sk) == 32

    outpoint = tx.outpoint_bytes()
    hash_prevouts = hash256(outpoint)
    hash_outputs = hash256(tx.outputs_bytes())
    g2_field = coop_threads if (1 <= coop_threads <= 10) else 0xFFFFFFFF

    buf = bytearray()
    buf += struct.pack(
        "<22IQ",
        SEGWIT_SPEC_MAGIC,
        h, P, P, 1, 1, 1, vault["mu"],
        vault["k_tight"], g2_field, vault["kernel_id"], 0, has_cosig,
        max_seconds, start_b0, len(steps), vault["t_cnt"], len(script),
        tx.version, 0, tx.sequence & 0xFFFFFF00, chunk_tgs, input_amount,
    )
    assert len(buf) == 96
    buf += struct.pack("<12I", *(Ds + [0] * (12 - len(Ds))))
    buf += struct.pack("<12I", *(g_seq + [0] * (12 - len(g_seq))))
    buf += struct.pack("<12I", *(cs_list + [0] * (12 - len(cs_list))))

    # Single dial epoch (pb=0, offset=(0,0,0), br_id=0)
    buf += struct.pack("<8I", *([0] * 8))
    buf += struct.pack("<8I", 1, *([0] * 7))
    for _ in range(4):
        for _ in range(8):
            buf += struct.pack("<8I", *([0] * 8))
    for _ in range(3):
        buf += struct.pack("<20i", *([0] * 20))

    buf += hash_prevouts + outpoint + hash_outputs + cosig_sk
    # active_map[2][128]
    buf += bytes(range(P)) + b"\x00" * (128 - P)
    buf += b"\x00" * 128
    buf += b"\x00" * 4
    assert len(buf) == 1960

    for i in range(160):
        v = scalars[i] if i < len(scalars) else 0
        buf += struct.pack("<4Q", *[(v >> (64 * j)) & 0xFFFFFFFFFFFFFFFF for j in range(4)])
    for i in range(24):
        k, a, s = steps[i] if i < len(steps) else (0, 0, 0)
        buf += struct.pack("<3i", k, a, s)
    assert len(buf) == 7368
    buf += script
    return bytes(buf)


def build_witness(sol: dict, vault: dict) -> tuple[list[bytes], dict, dict, dict, dict, bytes | None]:
    h = vault["h"]
    g_seq = vault["g_seq"]
    openings = vault["openings"]
    tags_raw = vault["tags_raw"]
    S_map = {g_seq[p]: openings[sol["entries_glob"][p]] for p in range(h)}
    T_map = {k: bytes.fromhex(sol["T_hex"][k]) for k in range(h)}
    A_map = {k: bytes.fromhex(sol["A_hex"][k]) for k in range(h)}
    B_map = {k: bytes.fromhex(sol["B_hex"][k]) for k in range(h)}
    t_map = {j: tags_raw[sol["tags_glob"][j]] for j in range(len(sol["tags_glob"]))}
    i_map = {j: encode_scriptnum(sol["idxs_w"][j]) for j in range(h)}
    cosig_sig: bytes | None = bytes.fromhex(sol["cosig_hex"]) if vault.get("cosig_head") else None
    wit: list[bytes] = []
    for typ, val in vault["init_below"]:
        if typ == "S":
            wit.append(S_map[val])
        elif typ == "T":
            wit.append(T_map[val])
        elif typ == "A":
            wit.append(A_map[val])
        elif typ == "B":
            wit.append(B_map[val])
        elif typ == "null":
            wit.append(b"")
        elif typ == "km":
            wit.append(encode_scriptnum(val))
        elif typ == "tag":
            wit.append(t_map[val])
        elif typ == "idx":
            wit.append(i_map[val])
        elif typ == "cosig":
            assert cosig_sig is not None, "Missing cosig_hex from solver output"
            wit.append(cosig_sig)
        else:
            raise ValueError((typ, val))
    return wit, S_map, T_map, A_map, B_map, cosig_sig


def verify_solved_tx(tx: SegWitTx, input_amount: int, vault: dict, sol: dict) -> dict:
    """
    Independently verify a solved co-signed SegWit PQSB spend in pure Python:
      1. Exact T lengths == Ds (zero D relaxation), S lengths == [60]*h.
      2. Independent pure-Python Section-2 simulation & exact arrangement count (1 <= arr <= mu).
      3. BIP-68 disable flag & finality check on solved nSequence / nLockTime.
      4. All 4*h PQSB signatures + classical ECDSA Head Co-Signature verified via pure-Python secp256k1.
      5. Strict Bitcoin Core v32.1 P2WSH VM execution (MINIMALDATA, MINIMALIF, NULLDUMMY, CLEANSTACK, <= 201 ops).
      6. Standard Bitcoin Core P2WSH mempool policy limits (script <= 3,600 B, witness items <= 100, item <= 80 B).
      7. Negative tamper controls: -1 sat output mutation AND co-signature tamper MUST fail VM execution.
    """
    wit, S_map, T_map, A_map, B_map, cosig_sig = build_witness(sol, vault)
    tx.sequence = sol["nseq_val"]
    tx.locktime = sol["lt"]
    assert (tx.sequence & 0x80000000) != 0 and tx.sequence != 0xFFFFFFFF, (
        f"Invalid solved sequence 0x{tx.sequence:08x}"
    )
    tx.witness = wit + [vault["script"]]

    h = vault["h"]
    Ds = vault["Ds"]
    t_lens = [len(T_map[k]) for k in range(h)]
    s_lens = [len(S_map[k]) for k in range(h)]
    assert t_lens == Ds, f"T length mismatch: {t_lens} != {Ds}"
    assert s_lens == [60] * h, f"S length mismatch: {s_lens}"

    # Independently verify Section-2 indices/tags and exact permutation arrangement count in Python!
    ok_s2, idxs_py, tags_py = sim_sec2_forward(vault["P"], vault["spec"], sol["entries_glob"])
    assert ok_s2, "Pure-Python Section-2 forward simulation failed"
    assert idxs_py == sol["idxs_w"], f"idxs_w mismatch: py={idxs_py} solver={sol['idxs_w']}"
    assert tags_py == sol["tags_glob"], f"tags_glob mismatch: py={tags_py} solver={sol['tags_glob']}"
    arr_py = count_arrangements(vault["P"], vault["spec"], sol["entries_glob"], sol["tags_glob"])
    assert arr_py == sol["arr_val"], f"Independent arrangement count mismatch: py={arr_py} != solver={sol['arr_val']}"
    assert 1 <= arr_py <= vault["mu"], f"Arrangement count {arr_py} outside [1..{vault['mu']}]"

    # Bitcoin Core P2WSH standardness policy limits
    assert len(vault["script"]) <= MAX_STANDARD_P2WSH_SCRIPT_SIZE
    assert len(tx.witness) <= MAX_STANDARD_P2WSH_STACK_ITEMS
    max_wit_item = max(len(x) for x in wit)
    assert max_wit_item <= MAX_STANDARD_P2WSH_STACK_ITEM_SIZE

    script = vault["script"]
    cs_gates = vault["cs_gates"]

    def make_oracle(tx_obj: SegWitTx):
        z_cache: dict[int, int] = {}

        def get_z(pb: int) -> int:
            if pb not in z_cache:
                z_cache[pb] = tx_obj.bip143_digest(script[pb:], input_amount)
            return z_cache[pb]

        def oracle(sig_der: bytes, pk_b: bytes, pb: int) -> bool:
            if not sig_der or sig_der[-1] != 0x01:
                return False
            return ecdsa_verify(pk_b, get_z(pb), sig_der)

        return oracle

    oracle = make_oracle(tx)
    n_ecdsa = 0
    if vault.get("cosig_head"):
        assert cosig_sig is not None and oracle(cosig_sig, vault["cosig_pk"], 0), (
            "Pure-Python classical ECDSA Head Co-Signature verification failed!"
        )
        n_ecdsa += 1
    for k in range(h):
        pb_k = cs_gates[k + 1] if (k + 1) < h else 0
        for sig, pk, pb in (
            (T_map[k], B_map[k], pb_k),
            (S_map[k], A_map[k], pb_k),
            (S_map[k], B_map[k], cs_gates[0]),
            (T_map[k], A_map[k], cs_gates[0]),
        ):
            assert oracle(sig, pk, pb), f"Pure-Python ECDSA verification failed at gate={k}, pb={pb}"
            n_ecdsa += 1

    ok_vm, err_vm, vm_ops = eval_p2wsh_vm(script, wit, oracle, minimal_data=True)
    assert ok_vm and vm_ops <= MAX_OPS_PER_SCRIPT, f"P2WSH VM failed: {err_vm} (ops={vm_ops})"

    # Record one-use spend guard (prevents accidental RBF / double-signing of the same vault)
    if vault.get("spent_by") is None:
        vault["spent_by"] = tx.txid()

    # Negative check 1: -1 sat output mutation MUST be rejected
    bad_outputs = [(tx.outputs[0][0] - 1, tx.outputs[0][1])] + tx.outputs[1:]
    tx_bad = SegWitTx(tx.version, tx.locktime, tx.txid_hex, tx.vout, tx.sequence, bad_outputs)
    ok_bad, err_bad, _ = eval_p2wsh_vm(script, wit, make_oracle(tx_bad), minimal_data=True)
    assert not ok_bad, "Mutated -1 sat transaction unexpectedly passed VM!"

    # Negative check 2: Co-signature tamper MUST be rejected
    cosig_tamper_rejected = True
    cosig_tamper_err = "n/a"
    if vault.get("cosig_head"):
        assert cosig_sig is not None
        tampered = bytearray(cosig_sig)
        tampered[-2] ^= 0x01  # flip LSB of s (stays strict DER & low-S, fails ECDSA!)
        wit_bad_cs = list(wit)
        wit_bad_cs[-1] = bytes(tampered)
        ok_cs_bad, cosig_tamper_err, _ = eval_p2wsh_vm(script, wit_bad_cs, oracle, minimal_data=True)
        assert not ok_cs_bad, "Tampered classical co-signature unexpectedly passed VM!"
        cosig_tamper_rejected = not ok_cs_bad

    return {
        "txid": tx.txid(),
        "vsize": tx.vsize(),
        "weight": tx.weight(),
        "script_len": len(script),
        "witness_items": len(tx.witness),
        "max_wit_item": max_wit_item,
        "vm_ops": vm_ops,
        "ecdsa_verified": n_ecdsa,
        "cosig_verified": bool(vault.get("cosig_head")),
        "t_lens": t_lens,
        "arr_val": arr_py,
        "minus1sat_rejected": (not ok_bad),
        "minus1sat_err": err_bad,
        "cosig_tamper_rejected": cosig_tamper_rejected,
        "cosig_tamper_err": cosig_tamper_err,
    }
