"""Strict FP64 parity, analytical recovery, and adversarial exact-exit-code safety tests."""

from __future__ import annotations

import hashlib
import math
import os
import pathlib
import resource
import signal
import struct
import subprocess

import numpy as np
import pytest

from baselines.python.oracle_smartmeter import HEADER_FMT, read_smto, run_oracle
from silicon.arm64 import Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import emit_exit, emit_mmap_anon

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = REPO_ROOT / "dist" / "smartmeter_arm64"
SIMD_BIN = REPO_ROOT / "build" / "smartmeter_c_simd"
SCALAR_BIN = REPO_ROOT / "build" / "smartmeter_c"
SAMPLE_BIN = REPO_ROOT / "data" / "lcl_sample.bin"

ALL_BINS = [ARM_BIN, SIMD_BIN, SCALAR_BIN]
SKIP_KEYS = {"elapsed_ticks", "cntfrq_hz", "elapsed_ns", "G", "T", "R", "B", "N", "map_iters"}


def _build_synthetic_smtr(
    path: pathlib.Path,
    *,
    G: int = 12,
    T: int = 96,
    B: int = 200,
    seed: int = 0x123456789ABCDEF0,
    log_c: float = 0.01,
    max_map: int = 40,
    true_betas: tuple[float, float, float, float, float] = (-0.25, -0.04, 0.18, 0.01, -0.02),
    gap_household: int | None = 3,
    make_singular: bool = False,
    noise_sd: float = 0.0,
) -> dict:
    """Build a small unbalanced synthetic SMTR v1 panel with exact planted TWFE truth."""
    rng = np.random.default_rng(2026)
    is_tou = np.array([1 if i < G // 2 else 0 for i in range(G)], dtype=np.uint8)
    t_code = np.zeros(T, dtype=np.uint8)
    t_hod = np.arange(T, dtype=np.uint8) % 48
    t_dlnp = np.zeros(T, dtype=np.float64)
    # First half: 2012 pre-period (0=normal, 4=plc_hi, 5=plc_lo); second half: 2013 (1=norm, 2=hi, 3=lo)
    for t in range(T):
        if t < T // 2:
            if t % 12 == 2:
                t_code[t] = 4
            elif t % 12 == 6:
                t_code[t] = 5
            else:
                t_code[t] = 0
        else:
            if t % 12 == 2 and not make_singular:
                t_code[t] = 2
                t_dlnp[t] = math.log(67.20 / 14.228)
            elif t % 12 == 6:
                t_code[t] = 3
                t_dlnp[t] = math.log(3.99 / 14.228)
            else:
                t_code[t] = 1
                t_dlnp[t] = math.log(11.76 / 14.228)

    alpha = rng.uniform(0.3, 0.9, size=G)
    lam = rng.uniform(0.1, 0.4, size=T)

    runs = []
    kwh_chunks = []
    cursor = 0
    for i in range(G):
        if gap_household is not None and i == gap_household:
            segs = [(0, 30), (38, T - 38)]
        elif i == 1:
            segs = [(5, T - 5)]
        else:
            segs = [(0, T)]
        for ts, tl in segs:
            t_slice = np.arange(ts, ts + tl)
            g = float(is_tou[i])
            x0 = g * (t_code[t_slice] == 2)
            x1 = g * (t_code[t_slice] == 1)
            x2 = g * (t_code[t_slice] == 3)
            x3 = g * (t_code[t_slice] == 4)
            x4 = g * (t_code[t_slice] == 5)
            y_true = (
                alpha[i]
                + lam[t_slice]
                + true_betas[0] * x0
                + true_betas[1] * x1
                + true_betas[2] * x2
                + true_betas[3] * x3
                + true_betas[4] * x4
                + 1.0  # ensure strictly positive kWh
            )
            if noise_sd > 0.0:
                y_true = y_true + rng.normal(0.0, noise_sd, size=tl)
            runs.append((i, ts, tl, cursor))
            kwh_chunks.append(y_true)
            cursor += tl

    kwh = np.concatenate(kwh_chunks)
    N = len(kwh)
    R = len(runs)
    g_pad = (G + 7) & ~7
    t_pad = (T + 7) & ~7

    hdr = struct.pack(HEADER_FMT, b"SMTR", 1, G, T, R, B, N, seed, log_c, max_map, 0, 0, 0)
    blob = (
        hdr
        + bytes(is_tou) + b"\x00" * (g_pad - G)
        + bytes(t_code) + b"\x00" * (t_pad - T)
        + bytes(t_hod) + b"\x00" * (t_pad - T)
        + np.ascontiguousarray(t_dlnp, dtype="<f8").tobytes()
        + b"".join(struct.pack("<IHHQ", hh, ts, tl, off) for hh, ts, tl, off in runs)
        + np.ascontiguousarray(kwh, dtype="<f8").tobytes()
    )
    path.write_bytes(blob)
    return {
        "G": G,
        "T": T,
        "R": R,
        "N": N,
        "g_pad": g_pad,
        "t_pad": t_pad,
        "t_dlnp_off": 64 + g_pad + 2 * t_pad,
        "runs_off": 64 + g_pad + 2 * t_pad + 8 * T,
        "kwh_off": 64 + g_pad + 2 * t_pad + 8 * T + 16 * R,
        "true_betas": np.array(true_betas, dtype=np.float64),
    }


def _max_abs_diff(a: dict, b: dict) -> tuple[float, str]:
    worst = 0.0
    worst_k = ""
    for k in a:
        if k in SKIP_KEYS:
            continue
        va = np.asarray(a[k], dtype=np.float64)
        vb = np.asarray(b[k], dtype=np.float64)
        assert va.shape == vb.shape, f"Shape mismatch for {k}"
        assert np.all(np.isfinite(vb)), f"Non-finite output in {k}"
        d = float(np.max(np.abs(va - vb)))
        if d > worst:
            worst = d
            worst_k = k
    return worst, worst_k


def test_real_lcl_sample_parity_all_engines(tmp_path: pathlib.Path) -> None:
    """Verify exact < 1e-11 FP64 parity across ARM64+NEON, NEON-C, Scalar-C, and NumPy Oracle on real LCL data."""
    oracle = run_oracle(SAMPLE_BIN)
    outputs = {}
    for bpath in ALL_BINS:
        out_p = tmp_path / f"out_{bpath.name}.bin"
        proc = subprocess.run([str(bpath), str(SAMPLE_BIN), str(out_p)], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"{bpath.name} failed rc={proc.returncode}: {proc.stderr}"
        res = read_smto(out_p)
        assert res["cntfrq_hz"] > 0
        assert res["elapsed_ns"] > 0
        outputs[bpath.name] = res

        diff_oracle, k_oracle = _max_abs_diff(oracle, res)
        assert diff_oracle < 1e-11, f"{bpath.name} vs Oracle max diff {diff_oracle:.3e} on {k_oracle}"

    diff_arm_simd, k_as = _max_abs_diff(outputs["smartmeter_arm64"], outputs["smartmeter_c_simd"])
    assert diff_arm_simd < 1e-13, f"ARM64 vs NEON-C max diff {diff_arm_simd:.3e} on {k_as}"

    diff_arm_sc, k_asc = _max_abs_diff(outputs["smartmeter_arm64"], outputs["smartmeter_c"])
    assert diff_arm_sc < 1e-13, f"ARM64 vs Scalar-C max diff {diff_arm_sc:.3e} on {k_asc}"


def test_planted_unbalanced_twfe_exact_recovery(tmp_path: pathlib.Path) -> None:
    """Verify exact recovery of planted K=5 TWFE coefficients on noiseless unbalanced synthetic panel."""
    in_p = tmp_path / "planted.bin"
    info = _build_synthetic_smtr(in_p, noise_sd=0.0)
    oracle = run_oracle(in_p)
    assert np.max(np.abs(oracle["beta_kwh"] - info["true_betas"])) < 1e-11

    for bpath in ALL_BINS:
        out_p = tmp_path / f"planted_{bpath.name}.bin"
        proc = subprocess.run([str(bpath), str(in_p), str(out_p)], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, f"{bpath.name} failed rc={proc.returncode}"
        res = read_smto(out_p)
        # Noiseless model has exact zero residuals (SE ~ 1e-16 -> t-stats ill-conditioned); verify exact betas & SE ~ 0
        assert np.max(np.abs(res["beta_kwh"] - info["true_betas"])) < 1e-11
        assert np.max(np.abs(res["beta_log"] - oracle["beta_log"])) < 1e-11
        assert np.max(res["se_kwh"]) < 1e-12


@pytest.mark.parametrize("bin_path", ALL_BINS, ids=lambda p: p.name)
def test_adversarial_deterministic_exit_codes(bin_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Verify exact deterministic exit codes (1, 2, 3, 4, 7) and zero-TOCTOU input preservation."""
    base_in = tmp_path / "valid.bin"
    info = _build_synthetic_smtr(base_in, B=20, max_map=15)
    base_bytes = base_in.read_bytes()
    base_sha = hashlib.sha256(base_bytes).hexdigest()

    # Exit 1: wrong argc
    r1 = subprocess.run([str(bin_path)], capture_output=True, timeout=10)
    assert r1.returncode == 1
    r1b = subprocess.run([str(bin_path), str(base_in)], capture_output=True, timeout=10)
    assert r1b.returncode == 1

    # Exit 2: missing input, directory input, truncated < 64 B
    out_p = tmp_path / "out.bin"
    assert subprocess.run([str(bin_path), str(tmp_path / "nope.bin"), str(out_p)], timeout=10).returncode == 2
    assert subprocess.run([str(bin_path), str(tmp_path), str(out_p)], timeout=10).returncode == 2
    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"SMTR" + b"\x00" * 16)
    assert subprocess.run([str(bin_path), str(tiny), str(out_p)], timeout=10).returncode == 2

    # Exit 3: bad magic, bad version, size mismatch, bad enum, overlapping runs, singular XtX
    bad_magic = tmp_path / "bad_magic.bin"
    bad_magic.write_bytes(b"NOPE" + base_bytes[4:])
    assert subprocess.run([str(bin_path), str(bad_magic), str(out_p)], timeout=10).returncode == 3

    bad_ver = tmp_path / "bad_ver.bin"
    bad_ver.write_bytes(base_bytes[:4] + struct.pack("<I", 99) + base_bytes[8:])
    assert subprocess.run([str(bin_path), str(bad_ver), str(out_p)], timeout=10).returncode == 3

    bad_sz = tmp_path / "bad_sz.bin"
    bad_sz.write_bytes(base_bytes + b"\x00" * 8)
    assert subprocess.run([str(bin_path), str(bad_sz), str(out_p)], timeout=10).returncode == 3

    bad_enum = bytearray(base_bytes)
    bad_enum[64] = 2  # is_tou[0] = 2 invalid
    p_enum = tmp_path / "bad_enum.bin"
    p_enum.write_bytes(bytes(bad_enum))
    assert subprocess.run([str(bin_path), str(p_enum), str(out_p)], timeout=10).returncode == 3

    bad_hod = bytearray(base_bytes)
    bad_hod[64 + info["g_pad"] + info["t_pad"]] = 48  # t_hod[0] = 48 invalid
    p_hod = tmp_path / "bad_hod.bin"
    p_hod.write_bytes(bytes(bad_hod))
    assert subprocess.run([str(bin_path), str(p_hod), str(out_p)], timeout=10).returncode == 3

    bad_run = bytearray(base_bytes)
    # Corrupt first run t_len to exceed T
    struct.pack_into("<H", bad_run, info["runs_off"] + 6, info["T"] + 5)
    p_run = tmp_path / "bad_run.bin"
    p_run.write_bytes(bytes(bad_run))
    assert subprocess.run([str(bin_path), str(p_run), str(out_p)], timeout=10).returncode == 3

    sing_in = tmp_path / "singular.bin"
    _build_synthetic_smtr(sing_in, B=10, max_map=10, make_singular=True)
    assert subprocess.run([str(bin_path), str(sing_in), str(out_p)], timeout=10).returncode == 3

    # Exit 4: zero-TOCTOU input==output aliasing (direct path, symlink, hardlink) — input MUST stay intact!
    assert subprocess.run([str(bin_path), str(base_in), str(base_in)], timeout=10).returncode == 4
    assert hashlib.sha256(base_in.read_bytes()).hexdigest() == base_sha

    sym_out = tmp_path / "alias_symlink.bin"
    sym_out.symlink_to(base_in)
    assert subprocess.run([str(bin_path), str(base_in), str(sym_out)], timeout=10).returncode == 4
    assert hashlib.sha256(base_in.read_bytes()).hexdigest() == base_sha

    hard_out = tmp_path / "alias_hardlink.bin"
    os.link(base_in, hard_out)
    assert subprocess.run([str(bin_path), str(base_in), str(hard_out)], timeout=10).returncode == 4
    assert hashlib.sha256(base_in.read_bytes()).hexdigest() == base_sha

    # Exit 4: unwritable / non-existent output parent directory
    bad_dir_out = tmp_path / "no_such_dir" / "out.bin"
    assert subprocess.run([str(bin_path), str(base_in), str(bad_dir_out)], timeout=10).returncode == 4

    # Exit 5: write failure via RLIMIT_FSIZE=0 with SIGXFSZ ignored
    def _limit_fsize_zero() -> None:
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

    fsize_out = tmp_path / "fsize_out.bin"
    rc5 = subprocess.run(
        [str(bin_path), str(base_in), str(fsize_out)],
        preexec_fn=_limit_fsize_zero,
        capture_output=True,
        timeout=10,
    ).returncode
    assert rc5 == 5, f"{bin_path.name} expected rc=5 on RLIMIT_FSIZE=0 write error, got {rc5}"

    # Exit 7: strict finiteness (NaN, +Inf, -Inf) and domain (< 0, c <= 0)
    for name, off, val in (
        ("kwh_nan", info["kwh_off"] + 16, float("nan")),
        ("kwh_pinf", info["kwh_off"] + 16, float("inf")),
        ("kwh_ninf", info["kwh_off"] + 16, float("-inf")),
        ("kwh_neg", info["kwh_off"] + 16, -0.001),
        ("dlnp_nan", info["t_dlnp_off"] + 8, float("nan")),
        ("dlnp_inf", info["t_dlnp_off"] + 8, float("inf")),
        ("c_zero", 40, 0.0),
        ("c_neg", 40, -0.01),
        ("c_nan", 40, float("nan")),
        ("c_inf", 40, float("inf")),
    ):
        buf = bytearray(base_bytes)
        struct.pack_into("<d", buf, off, val)
        p_bad = tmp_path / f"bad_{name}.bin"
        p_bad.write_bytes(bytes(buf))
        rc = subprocess.run([str(bin_path), str(p_bad), str(out_p)], timeout=10).returncode
        assert rc == 7, f"{bin_path.name} expected rc=7 for {name}, got {rc}"


def test_odd_G_and_odd_run_lengths(tmp_path: pathlib.Path) -> None:
    """Verify exact parity when G is odd (G=11) and runs have odd lengths (tests scalar tails & G_s padding)."""
    in_p = tmp_path / "odd.bin"
    _build_synthetic_smtr(in_p, G=11, T=97, B=150, max_map=35, noise_sd=0.05)
    oracle = run_oracle(in_p)
    for bpath in ALL_BINS:
        out_p = tmp_path / f"odd_{bpath.name}.bin"
        rc = subprocess.run([str(bpath), str(in_p), str(out_p)], timeout=30).returncode
        assert rc == 0
        res = read_smto(out_p)
        diff, key = _max_abs_diff(oracle, res)
        assert diff < 1e-11, f"{bpath.name} odd-size mismatch {diff:.3e} on {key}"


def test_subnormal_log_offset_c_regression(tmp_path: pathlib.Path) -> None:
    """Regression test: positive subnormal c = 2^-1074 on real LCL sample matches Oracle (~-29.331065)."""
    c_sub = math.ldexp(1.0, -1074)
    raw = bytearray(SAMPLE_BIN.read_bytes())
    struct.pack_into("<d", raw, 40, c_sub)
    sub_in = tmp_path / "lcl_sample_subnormal.bin"
    sub_in.write_bytes(raw)

    oracle = run_oracle(sub_in)
    assert abs(oracle["mean_y_log"] - (-29.331065)) < 1e-5

    for bpath in ALL_BINS:
        out_p = tmp_path / f"sub_{bpath.name}.bin"
        proc = subprocess.run([str(bpath), str(sub_in), str(out_p)], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"{bpath.name} failed on subnormal c: rc={proc.returncode}"
        res = read_smto(out_p)
        assert abs(res["mean_y_log"] - oracle["mean_y_log"]) < 1e-11, (
            f"{bpath.name} subnormal mean_y_log={res['mean_y_log']:.6f} != oracle {oracle['mean_y_log']:.6f}"
        )
        # V_log entries scale with (ln(2^-1074))^2 ~ 5.5e5; normalize by field scale
        for k in oracle:
            if k in SKIP_KEYS:
                continue
            va = np.asarray(oracle[k], dtype=np.float64)
            vb = np.asarray(res[k], dtype=np.float64)
            scale = max(float(np.max(np.abs(va))), 1.0)
            rel = float(np.max(np.abs(va - vb))) / scale
            assert rel < 1e-11, f"{bpath.name} subnormal rel diff {rel:.3e} on {k}"


def test_exit_code_6_mmap_failure_and_handler(tmp_path: pathlib.Path) -> None:
    """Verify real XNU SYS_mmap ENOMEM returns exit code 6 and all SYS_mmap calls in dist/smartmeter_arm64 guard rc=6."""
    # 1. Execute standalone Mach-O harness calling emit_mmap_anon with impossible 1 EiB size -> XNU ENOMEM -> rc=6
    asm = Arm64Asm()
    asm.label("_main")
    asm.mov_imm64(1, 1 << 60)
    emit_mmap_anon(asm, 1, 2, err_code=6)
    emit_exit(asm, 0)
    code_bytes, code_len = asm.assemble()
    probe_bin = tmp_path / "probe_mmap_oom"
    emit_macho_arm64(code_bytes, code_len, probe_bin, identifier="probe_mmap_oom")
    rc = subprocess.run([str(probe_bin)], capture_output=True, timeout=10).returncode
    assert rc == 6, f"Expected XNU SYS_mmap failure rc=6, got {rc}"

    # 2. Verify every SYS_mmap (0xc5 = 197) trap in dist/smartmeter_arm64 is guarded by b.cc -> exit(6)
    otool = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True, timeout=10)
    lines = [ln for ln in otool.splitlines() if ln.startswith("0000")]
    mmap_indices = [i for i, ln in enumerate(lines) if "mov\tx16, #0xc5" in ln]
    assert len(mmap_indices) == 2, f"Expected 2 SYS_mmap sites (private read + arena), got {len(mmap_indices)}"
    for idx in mmap_indices:
        window = "\n".join(lines[idx : idx + 7])
        assert "svc\t#0x80" in window and ("b.lo" in window or "b.cc" in window)
        assert "mov\tx0, #0x6" in window and "mov\tx16, #0x1" in window
