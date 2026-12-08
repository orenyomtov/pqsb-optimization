#!/usr/bin/env python3
"""
End-to-end Standard SegWit P2WSH PQSB Demo (`demo_segwit.py`).

Compiles a co-signed standard P2WSH vault (`cs-flat120-h8`, with
OS-CSPRNG keys and a ~128-bit classical ECDSA Head Co-Signature), solves a real cold spend
transaction on Apple Silicon Metal GPU, GPU+CPU Cooperative, or Zero-GPU Plain CPU,
and independently verifies every signature (4*h + 1 ECDSA), exact arrangement count,
and Bitcoin Core v32.1 policy constraint in pure Python.

Examples:
  python3 demo_segwit.py --profile cs-flat120-h8 --backend coop
  python3 demo_segwit.py --profile cs-flat120-h8 --backend cpu
  python3 demo_segwit.py --profile cs-flat120-h8 --backend all
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

from segwit_compiler import (
    SEGWIT_PROFILES,
    SegWitTx,
    compile_segwit_vault,
    pack_solve_spec,
    sha256,
    verify_solved_tx,
)

HERE = Path(__file__).resolve().parent
GPU_BIN = HERE / "segwit_solver"
CPU_BIN = HERE / "segwit_cpu_solver"
MLIB = HERE / "segwit_rocket.metallib"


def _maybe_gpu_lock():
    lock_path = os.environ.get("PQSB_GPU_LOCK", "").strip()
    if not lock_path:
        return None
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def _maybe_gpu_unlock(fd) -> None:
    if fd is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def run_solve(vault: dict, backend: str, threads: int, tx_tag: str) -> dict:
    # Realistic 1-in-1 P2WPKH spend transaction (50,000 sat input -> 47,000 sat output)
    in_txid = sha256(f"pqsb-demo-in-{vault['profile']}-{backend}-{tx_tag}".encode()).hex()
    p2wpkh_out = b"\x00\x14" + sha256(f"pqsb-demo-out-{tx_tag}".encode())[:20]
    in_amount = 50_000
    tx = SegWitTx(
        version=2,
        locktime=0x20000000,
        txid_hex=in_txid,
        vout=0,
        sequence=0xFFFF0000,
        outputs=[(in_amount - 3_000, p2wpkh_out)],
    )

    coop_threads = threads if backend == "coop" else 0
    start_b0 = {"coop": 37, "gpu": 73, "cpu": 113}[backend]
    spec_bytes = pack_solve_spec(vault, tx, in_amount, coop_threads=coop_threads, start_b0=start_b0)
    assert len(tx.outputs) == 2 and tx.outputs[-1][1][:2] == b"\x6a\x20", "the signer must add its nonce output"

    with tempfile.TemporaryDirectory(prefix="pqsb_sw_") as td:
        sp_path = Path(td) / "spend.spec"
        out_path = Path(td) / "spend.json"
        sp_path.write_bytes(spec_bytes)

        if backend == "cpu":
            if not CPU_BIN.exists():
                raise SystemExit(f"Missing {CPU_BIN}; run `make cpu` first.")
            subprocess.run(
                [str(CPU_BIN), "solve", str(sp_path), str(out_path), str(threads)],
                check=True,
            )
        else:
            if not GPU_BIN.exists() or not MLIB.exists():
                raise SystemExit(f"Missing {GPU_BIN} or {MLIB}; run `make gpu` first.")
            fd = _maybe_gpu_lock()
            try:
                subprocess.run(
                    [str(GPU_BIN), "solve", str(MLIB), str(sp_path), str(out_path)],
                    check=True,
                )
            finally:
                _maybe_gpu_unlock(fd)

        sol = json.loads(out_path.read_text())

    if not sol.get("found"):
        raise RuntimeError(f"Solver did not find a solution ({backend}): {sol}")

    ver = verify_solved_tx(tx, in_amount, vault, sol)
    return {"backend": backend, "sol": sol, "verify": ver}


def main() -> None:
    ap = argparse.ArgumentParser(description="Co-signed Standard SegWit P2WSH PQSB compile + solve + verify demo.")
    ap.add_argument("--profile", choices=list(SEGWIT_PROFILES), default="cs-flat120-h8")
    ap.add_argument("--backend", choices=["coop", "gpu", "cpu", "all"], default="coop")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for coop (1..10) or plain-CPU mode.")
    ap.add_argument(
        "--insecure-test-seed",
        default=None,
        help="Optional deterministic test-only seed (NEVER use for real funds; defaults to OS CSPRNG).",
    )
    ap.add_argument("--mu", type=int, default=None, help="Optional mu override.")
    args = ap.parse_args()

    backends = ["coop", "gpu", "cpu"] if args.backend == "all" else [args.backend]
    for idx, be in enumerate(backends):
        # Always generate a fresh single-use vault per spend (never reuse a PQSB vault across spends!)
        seed_i = f"{args.insecure_test_seed}:{be}:{idx}" if args.insecure_test_seed is not None else None
        vault = compile_segwit_vault(
            args.profile,
            insecure_test_seed=seed_i,
            mu_override=args.mu,
        )
        tx_tag = seed_i if seed_i is not None else os.urandom(16).hex()
        if idx == 0:
            print(
                f"[Compiled {vault['profile']}] script={vault['script_len']} B (<= 3,600 B) | "
                f"ops={vault['ops']}/201 | h={vault['h']} P={vault['P']} mu={vault['mu']} | "
                f"cosig=~128b ECDSA | gap=64 B rem=(35,35)"
            )
        nt = min(args.threads, 8) if be == "coop" else args.threads
        res = run_solve(vault, be, nt, tx_tag)
        sol = res["sol"]
        ver = res["verify"]
        wall_ms = sol["wall_s"] * 1e3
        rate = sol.get("eff_mh_s", 0.0)
        winner = sol.get("winner_engine", "cpu" if be == "cpu" else "gpu")
        print(
            f"  [PASS {be:4s}] wall={wall_ms:7.1f} ms ({rate:5.1f} MH/s, winner={winner:3s}) | "
            f"vsize={ver['vsize']} vB | wit_items={ver['witness_items']}/100 (max {ver['max_wit_item']} B <= 80 B) | "
            f"vm_ops={ver['vm_ops']}/201 | arr={ver['arr_val']}/{vault['mu']} | {ver['ecdsa_verified']} ECDSA OK | "
            f"-1 sat={ver['minus1sat_rejected']} cosig_tamper={ver['cosig_tamper_rejected']} | txid={ver['txid'][:16]}..."
        )


if __name__ == "__main__":
    main()
