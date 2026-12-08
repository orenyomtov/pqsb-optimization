#!/usr/bin/env python3
"""
End-to-end Direct-to-Miner Bare Legacy PQSB Demo (`demo_legacy.py`).

Compiles a co-signed Bare Legacy vault (`k5-124b-cs`, `k4-124b-cs`, or `k5-125b-cs`)
using OS CSPRNG by default, solves a real cold spend transaction on Apple Silicon Metal GPU
or Zero-GPU Plain CPU, assembles the real scriptSig (including RFC-6979 low-S ECDSA
co-signature), and independently verifies every signature and Bitcoin Core v32.1 consensus
constraint in pure Python.

Examples:
  python3 demo_legacy.py --profile k5-124b-cs --backend gpu
  python3 demo_legacy.py --profile k5-124b-cs --backend cpu
  python3 demo_legacy.py --profile k4-124b-cs --backend all
  python3 demo_legacy.py --profile k5-125b-cs --backend gpu
"""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

from legacy_compiler import (
    LEGACY_PROFILES,
    LegacyK4Vault,
    LegacyK5Vault,
    LegacyTx,
    MAX_STANDARD_SCRIPTSIG,
    generate_legacy_vault,
    pack_legacy_spec,
    sha256,
    verify_solved_legacy_tx,
)

HERE = Path(__file__).resolve().parent
GPU_BIN = HERE / "legacy_solver"
CPU_BIN = HERE / "legacy_cpu_solver"
MLIB = HERE / "legacy_hyper.metallib"


def run_solve(
    vault: LegacyK5Vault | LegacyK4Vault,
    profile_name: str,
    backend: str,
    threads: int,
) -> dict:
    cfg = LEGACY_PROFILES[profile_name]
    in_txid = sha256(f"pqsb-legacy-demo-in-{profile_name}-{backend}".encode()).hex()
    p2wpkh_out = b"\x00\x14" + sha256(f"pqsb-legacy-demo-out-{profile_name}".encode())[:20]
    tx_tpl = LegacyTx(
        txid_hex=in_txid,
        vout=0,
        sequence=0x00100000,
        locktime=0x20000000,
        outputs=[(45_000, p2wpkh_out)],
    )
    b0 = 0x42 if backend == "gpu" else 0x57
    spec_bytes = pack_legacy_spec(vault, tx_tpl, seq_start=0x00100000, b0=b0)

    with tempfile.TemporaryDirectory(prefix="pqsb_leg_") as td:
        batch_path = Path(td) / "batch.bin"
        out_path = Path(td) / "result.json"
        batch_path.write_bytes(struct.pack("<I", 1) + spec_bytes)

        if backend == "cpu":
            if not CPU_BIN.exists():
                raise SystemExit(f"Missing {CPU_BIN}; run `make cpu` first.")
            subprocess.run(
                [str(CPU_BIN), "--batch", str(batch_path), "--out", str(out_path), "--threads", str(threads)],
                check=True,
            )
        else:
            if not GPU_BIN.exists() or not MLIB.exists():
                raise SystemExit(f"Missing {GPU_BIN} or {MLIB}; run `make gpu` first.")
            cmd = [
                str(GPU_BIN),
                "--metallib", str(MLIB),
                "--mode", "solve",
                "--batch", str(batch_path),
                "--out", str(out_path),
                "--band-stop", str(cfg["band_stop"]),
                "--cpu-assist", "0",
                "--defb", "-1",
            ]
            if cfg["family"] == "k5":
                cmd += ["--t3-thresh", str(cfg["t3_thresh"])]
            else:
                cmd += ["--v4-max", str(cfg["v4_max"]), "--cut0-pct", str(cfg["cut0_pct"])]
            subprocess.run(cmd, check=True)

        doc = json.loads(out_path.read_text())

    rec = doc["spends"][0]
    ver = verify_solved_legacy_tx(vault, tx_tpl, rec)
    # the signed transaction is the payment plus the signer's nonce output
    assert len(tx_tpl.outputs) == 2 and tx_tpl.outputs[0] == (45_000, p2wpkh_out) and tx_tpl.outputs[1][1][:2] == b"\x6a\x20"
    return {"backend": backend, "rec": rec, "verify": ver}


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct-to-Miner Bare Legacy PQSB compile + solve + verify demo.")
    ap.add_argument("--profile", choices=list(LEGACY_PROFILES), default="k5-124b-cs")
    ap.add_argument("--backend", choices=["gpu", "cpu", "all"], default="gpu")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for plain-CPU solver.")
    ap.add_argument(
        "--insecure-test-seed",
        type=str,
        default=None,
        help="TEST-ONLY deterministic seed (NEVER use for real funds; defaults to OS CSPRNG).",
    )
    args = ap.parse_args()

    backends = ["gpu", "cpu"] if args.backend == "all" else [args.backend]
    for idx, be in enumerate(backends):
        # Generate a fresh single-use vault per backend (never re-spend a PQSB vault across backends!)
        seed_i = f"{args.insecure_test_seed}:{be}:{idx}" if args.insecure_test_seed is not None else None
        vault = generate_legacy_vault(args.profile, insecure_test_seed=seed_i)
        worst_ssig = vault.max_scriptsig_bytes()
        rules = 3 if worst_ssig <= MAX_STANDARD_SCRIPTSIG else 4
        print(
            f"[Compiled {vault.name} ({be})] script={len(vault.script)} B (<= 10,000 B) | "
            f"ops={vault.ops()}/201 | K={vault.K} N={vault.N_main} x={vault.x_bytes} B | "
            f"Co-Sig=ON | sSig_max={worst_ssig} B ({rules} rules) | "
            f"RT={vault.rt_vbytes()} vB | rem=({vault.remW},{vault.remV}) ps=({vault.ps_t4},{vault.ps_t3})"
        )
        res = run_solve(vault, args.profile, be, args.threads)
        rec = res["rec"]
        ver = res["verify"]
        wall_ms = rec["wall_ms"]
        extra = f"gpu={rec['gpu_ms']:.1f} ms" if "gpu_ms" in rec else f"threads={args.threads}, 0 GPU"
        print(
            f"  [PASS {be:3s}] wall={wall_ms:7.1f} ms ({extra}) | "
            f"sSig={ver['actual_sSig']}/{ver['worst_sSig']} B ({ver['rules_broken']} rules) | "
            f"vm_ops={ver['vm_ops']}/201 peak={ver['peak_stack']}/1000 | "
            f"{ver['ecdsa_verified']} ECDSA OK | -1 sat={ver['minus1sat_rejected']} "
            f"cosig_tamper={ver['cosig_tamper_rejected']} OP_DEPTH={ver['op_depth_rejected']} | "
            f"txid={ver['txid'][:16]}..."
        )


if __name__ == "__main__":
    main()
