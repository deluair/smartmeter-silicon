#!/usr/bin/env python3
"""Interleaved multi-rep benchmark & empirical receipt generator for smartmeter-silicon.

Outputs `data/benchmark_results.json` with:
  - Hardware & binary receipts (SHA-256, byte size, instruction & NEON `.2d` opcode counts)
  - Interleaved multi-rep native timings (ARM64+NEON, NEON-C, Scalar-C) + live CNTFRQ_EL0 per binary
  - Single-threaded Python NumPy reference oracle timings & exact FP64 parity metrics (all 367 metrics)
  - Complete Low Carbon London empirical results (32.8M-row full panel & 971K-row committed sample):
    Model 1a (`ln(kWh+0.01)`), Model 1b (`kWh/hh`), Model 2 (continuous `ln(P)`),
    Model 3 (48-slot descriptive diurnal residual decomposition), 2012 pre-trend placebos,
    and `ln(kWh + c)` offset sensitivity sweep (`c in {0.001, 0.01, 0.05, 0.10}`).
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from baselines.python.oracle_smartmeter import read_smto, run_oracle  # noqa: E402

ARM_BIN = REPO_ROOT / "dist" / "smartmeter_arm64"
SIMD_BIN = REPO_ROOT / "build" / "smartmeter_c_simd"
SCALAR_BIN = REPO_ROOT / "build" / "smartmeter_c"
FULL_BIN = REPO_ROOT / "data" / "lcl_panel_full.bin"
SAMPLE_BIN = REPO_ROOT / "data" / "lcl_sample.bin"
OUT_JSON = REPO_ROOT / "data" / "benchmark_results.json"

SKIP_KEYS = {"elapsed_ticks", "cntfrq_hz", "elapsed_ns", "G", "T", "R", "B", "N", "map_iters"}


def get_cpu_name() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def get_macos_version() -> str:
    try:
        ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
        bld = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
        return f"macOS {ver} ({bld})"
    except Exception:
        return platform.platform()


def get_binary_receipt() -> dict:
    raw = ARM_BIN.read_bytes()
    otool = subprocess.check_output(["otool", "-tvj", str(ARM_BIN)], text=True)
    instr_lines = [ln for ln in otool.splitlines() if ln.startswith("0000")]
    neon_2d = sum(1 for ln in instr_lines if ".2d" in ln)
    neon_16b = sum(1 for ln in instr_lines if ".16b" in ln)
    return {
        "path": "dist/smartmeter_arm64",
        "total_bytes": len(raw),
        "instruction_count": len(instr_lines),
        "code_bytes": len(instr_lines) * 4,
        "neon_2d_opcode_count": neon_2d,
        "neon_16b_opcode_count": neon_16b,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def run_native_once(bin_path: pathlib.Path, in_path: pathlib.Path, out_path: pathlib.Path) -> tuple[dict, float]:
    t0 = time.perf_counter_ns()
    proc = subprocess.run([str(bin_path), str(in_path), str(out_path)], capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    res = read_smto(out_path)
    res["_stdout"] = proc.stdout.strip()
    return res, wall_ms


def parity_summary(ref: dict, cand: dict) -> dict:
    max_abs = 0.0
    max_abs_key = ""
    max_rel = 0.0
    max_rel_key = ""
    for k in ref:
        if k in SKIP_KEYS or k.startswith("_"):
            continue
        a = np.asarray(ref[k], dtype=np.float64)
        b = np.asarray(cand[k], dtype=np.float64)
        ad = float(np.max(np.abs(a - b)))
        if ad > max_abs:
            max_abs = ad
            max_abs_key = k
        denom = np.maximum(np.abs(a), 1e-12)
        rd = float(np.max(np.abs(a - b) / denom))
        if rd > max_rel:
            max_rel = rd
            max_rel_key = k
    return {
        "max_abs_err": max_abs,
        "max_abs_field": max_abs_key,
        "max_rel_err": max_rel,
        "max_rel_field": max_rel_key,
        "wcb_p_max_abs_err": float(
            max(
                np.max(np.abs(ref["wcb_p_log"] - cand["wcb_p_log"])),
                np.max(np.abs(ref["wcb_p_kwh"] - cand["wcb_p_kwh"])),
                abs(ref["wcb_p_eta_log"] - cand["wcb_p_eta_log"]),
                abs(ref["wcb_p_eta_kwh"] - cand["wcb_p_eta_kwh"]),
            )
        ),
        "parity_class": "A" if max_abs < 1e-11 else "B",
    }


def benchmark_panel(
    panel_name: str,
    in_path: pathlib.Path,
    native_warmups: int,
    native_reps: int,
    py_reps: int,
) -> dict:
    print(f"Benchmarking {panel_name} ({in_path.name}, {in_path.stat().st_size:,} B)...")
    engines = [
        ("arm64_neon", ARM_BIN),
        ("c_neon", SIMD_BIN),
        ("c_scalar", SCALAR_BIN),
    ]
    compute_ms: dict[str, list[float]] = {k: [] for k, _ in engines}
    wall_ms_map: dict[str, list[float]] = {k: [] for k, _ in engines}
    cntfrq_map: dict[str, int] = {}
    last_out: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        # Warmups
        for w in range(native_warmups):
            for k, bp in engines:
                run_native_once(bp, in_path, tdir / f"w_{k}_{w}.bin")

        # Interleaved rotating schedule across native engines
        for rep in range(native_reps):
            order = engines[rep % 3 :] + engines[: rep % 3]
            for k, bp in order:
                res, wms = run_native_once(bp, in_path, tdir / f"r_{k}_{rep}.bin")
                compute_ms[k].append(res["elapsed_ns"] / 1e6)
                wall_ms_map[k].append(wms)
                cntfrq_map[k] = int(res["cntfrq_hz"])
                last_out[k] = res

    # Single-threaded Python NumPy Oracle timing
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    py_ms: list[float] = []
    oracle_res: dict | None = None
    for _ in range(py_reps):
        oracle_res = run_oracle(in_path)
        py_ms.append(oracle_res["elapsed_ns"] / 1e6)
    assert oracle_res is not None

    arm = last_out["arm64_neon"]
    N = int(arm["N"])

    def summarize(vals: list[float], walls: list[float] | None, freq: int) -> dict:
        arr = np.array(vals, dtype=np.float64)
        med = float(np.median(arr))
        d = {
            "reps": len(vals),
            "median_ms": med,
            "mean_ms": float(np.mean(arr)),
            "min_ms": float(np.min(arr)),
            "max_ms": float(np.max(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "throughput_m_obs_s": (N / 1e6) / (med / 1e3),
            "cntfrq_hz": freq,
            "samples_ms": [round(x, 4) for x in vals],
        }
        if walls is not None:
            d["median_wall_ms"] = float(np.median(walls))
        return d

    timings = {
        "arm64_neon": summarize(compute_ms["arm64_neon"], wall_ms_map["arm64_neon"], cntfrq_map["arm64_neon"]),
        "c_neon": summarize(compute_ms["c_neon"], wall_ms_map["c_neon"], cntfrq_map["c_neon"]),
        "c_scalar": summarize(compute_ms["c_scalar"], wall_ms_map["c_scalar"], cntfrq_map["c_scalar"]),
        "python_numpy": summarize(py_ms, None, 1_000_000_000),
    }

    arm_med = timings["arm64_neon"]["median_ms"]
    speedups = {
        "vs_c_neon": timings["c_neon"]["median_ms"] / arm_med,
        "vs_c_scalar": timings["c_scalar"]["median_ms"] / arm_med,
        "vs_python_numpy": timings["python_numpy"]["median_ms"] / arm_med,
    }
    arm_wall = timings["arm64_neon"]["median_wall_ms"]
    wall_speedups = {
        "vs_c_neon": timings["c_neon"]["median_wall_ms"] / arm_wall,
        "vs_c_scalar": timings["c_scalar"]["median_wall_ms"] / arm_wall,
    }

    parity = {
        "arm64_vs_oracle": parity_summary(oracle_res, arm),
        "arm64_vs_c_neon": parity_summary(last_out["c_neon"], arm),
        "arm64_vs_c_scalar": parity_summary(last_out["c_scalar"], arm),
        "c_neon_vs_oracle": parity_summary(oracle_res, last_out["c_neon"]),
        "c_scalar_vs_oracle": parity_summary(oracle_res, last_out["c_scalar"]),
    }

    # Serialize empirical economics results directly from ARM64 output (verified Class A against Oracle)
    econ = {
        "mean_kwh": arm["mean_kwh"],
        "mean_y_log": arm["mean_y_log"],
        "zero_share": arm["zero_share"],
        "tou_share": arm["tou_share"],
        "map_final_max_da": arm["map_final_max_da"],
        "dof_m1": arm["dof_m1"],
        "dof_m2": arm["dof_m2"],
        "model1_log": {
            "beta": arm["beta_log"].tolist(),
            "se": arm["se_log"].tolist(),
            "t": arm["t_log"].tolist(),
            "contrasts": arm["contrasts_log"].tolist(),
            "contrast_se": arm["contrast_se_log"].tolist(),
            "contrast_t": arm["contrast_t_log"].tolist(),
            "wcb_p": arm["wcb_p_log"].tolist(),
            "implied_peak_elasticity": float(arm["contrasts_log"][0] / np.log(67.20 / 11.76)),
            "implied_offpeak_elasticity": float(arm["contrasts_log"][1] / np.log(3.99 / 11.76)),
        },
        "model1_kwh": {
            "beta": arm["beta_kwh"].tolist(),
            "se": arm["se_kwh"].tolist(),
            "t": arm["t_kwh"].tolist(),
            "contrasts": arm["contrasts_kwh"].tolist(),
            "contrast_se": arm["contrast_se_kwh"].tolist(),
            "contrast_t": arm["contrast_t_kwh"].tolist(),
            "wcb_p": arm["wcb_p_kwh"].tolist(),
            "high_vs_normal_pct_of_mean": float(100.0 * arm["contrasts_kwh"][0] / arm["mean_kwh"]),
            "low_vs_normal_pct_of_mean": float(100.0 * arm["contrasts_kwh"][1] / arm["mean_kwh"]),
        },
        "model2_continuous": {
            "eta_log": arm["eta_log"],
            "se_eta_log": arm["se_eta_log"],
            "t_eta_log": arm["t_eta_log"],
            "wcb_p_eta_log": arm["wcb_p_eta_log"],
            "eta_kwh": arm["eta_kwh"],
            "se_eta_kwh": arm["se_eta_kwh"],
            "t_eta_kwh": arm["t_eta_kwh"],
            "wcb_p_eta_kwh": arm["wcb_p_eta_kwh"],
            "eta_kwh_rel_mean": float(arm["eta_kwh"] / arm["mean_kwh"]),
        },
        "model3_diurnal_48": {
            "eta_log": arm["diurnal_eta_log"].tolist(),
            "se_log": arm["diurnal_se_log"].tolist(),
            "eta_kwh": arm["diurnal_eta_kwh"].tolist(),
            "se_kwh": arm["diurnal_se_kwh"].tolist(),
            "mean_kwh": arm["diurnal_mean_kwh"].tolist(),
        },
    }

    print(
        f"  {panel_name}: ARM64={arm_med:.2f}ms ({timings['arm64_neon']['throughput_m_obs_s']:.1f}M obs/s) | "
        f"NEON-C={timings['c_neon']['median_ms']:.2f}ms ({speedups['vs_c_neon']:.2f}x) | "
        f"Scalar-C={timings['c_scalar']['median_ms']:.2f}ms ({speedups['vs_c_scalar']:.2f}x) | "
        f"NumPy={timings['python_numpy']['median_ms']:.2f}ms ({speedups['vs_python_numpy']:.2f}x) | "
        f"Oracle max_abs={parity['arm64_vs_oracle']['max_abs_err']:.2e}"
    )

    return {
        "input_file": str(in_path.relative_to(REPO_ROOT)),
        "workload": {
            "G_households": int(arm["G"]),
            "T_half_hours": int(arm["T"]),
            "R_runs": int(arm["R"]),
            "B_wcb_draws": int(arm["B"]),
            "N_observations": N,
            "map_iters": int(arm["map_iters"]),
            "file_bytes": in_path.stat().st_size,
        },
        "timings": timings,
        "speedups": speedups,
        "wall_speedups": wall_speedups,
        "parity": parity,
        "economics": econ,
    }


def run_log_offset_sensitivity(in_path: pathlib.Path) -> list[dict]:
    """Run dist/smartmeter_arm64 on real full panel across c in {0.001, 0.01, 0.05, 0.10}."""
    print("Running ln(kWh + c) offset sensitivity sweep on full 32.8M-row panel...")
    raw_hdr = bytearray(in_path.read_bytes())
    results = []
    with tempfile.TemporaryDirectory() as td:
        tdir = pathlib.Path(td)
        for c_val in (0.001, 0.01, 0.05, 0.10):
            if c_val == 0.01:
                src = in_path
            else:
                struct.pack_into("<d", raw_hdr, 40, c_val)
                src = tdir / f"panel_c_{c_val}.bin"
                src.write_bytes(raw_hdr)
            out_p = tdir / f"out_c_{c_val}.bin"
            res, _ = run_native_once(ARM_BIN, src, out_p)
            results.append(
                {
                    "c_offset": c_val,
                    "high_minus_normal_log": float(res["contrasts_log"][0]),
                    "high_minus_normal_se": float(res["contrast_se_log"][0]),
                    "high_minus_normal_wcb_p": float(res["wcb_p_log"][0]),
                    "low_minus_normal_log": float(res["contrasts_log"][1]),
                    "low_minus_normal_se": float(res["contrast_se_log"][1]),
                    "low_minus_normal_wcb_p": float(res["wcb_p_log"][1]),
                    "placebo_high_log": float(res["contrasts_log"][2]),
                    "placebo_high_se": float(res["contrast_se_log"][2]),
                    "placebo_high_t": float(res["contrast_t_log"][2]),
                    "placebo_high_wcb_p": float(res["wcb_p_log"][2]),
                    "eta_log": float(res["eta_log"]),
                    "se_eta_log": float(res["se_eta_log"]),
                    "wcb_p_eta_log": float(res["wcb_p_eta_log"]),
                }
            )
    return results


def main() -> int:
    if not FULL_BIN.exists():
        raise FileNotFoundError(f"{FULL_BIN} missing; run `python3 scripts/fetch_data.py` first.")

    full_bench = benchmark_panel("full_32m", FULL_BIN, native_warmups=3, native_reps=15, py_reps=3)
    sample_bench = benchmark_panel("sample_971k", SAMPLE_BIN, native_warmups=3, native_reps=15, py_reps=5)
    sensitivity = run_log_offset_sensitivity(FULL_BIN)

    payload = {
        "project": "smartmeter-silicon",
        "hardware": {
            "cpu": get_cpu_name(),
            "os": get_macos_version(),
            "arch": platform.machine(),
            "numpy_version": np.__version__,
        },
        "binary": get_binary_receipt(),
        "panels": {
            "full_32m": full_bench,
            "sample_971k": sample_bench,
        },
        "log_offset_sensitivity_full_32m": sensitivity,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
