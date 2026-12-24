#!/usr/bin/env python3
"""Independent NumPy/SciPy reference oracle for smartmeter-silicon.

Implements the exact mathematical specification of the Low Carbon London Two-Way
Fixed-Effects (Household FE + Half-Hour Time FE) DiD & Price-Elasticity Panel Engine:
  - Strict SMTR v1 binary parsing + input validation
  - Streaming Pass 1 + Run-MAP exact two-way demeaning (C = 8 columns simultaneously)
  - Model 1a & 1b: K=5 TWFE-DiD (2013 High/Normal/Low + 2012 Placebo High/Low)
    on ln(kWh + c) and level kWh/hh with exact Liang-Zeger CR1 household-clustered SEs
  - Model 2: Continuous log-price elasticity ln(P_it) on ln(kWh + c) and level kWh/hh
  - Model 3: 48-slot diurnal (half-hour-of-day) peak/off-peak response profile + CR1 SEs
  - Exact FWL-projected Restricted Rademacher Wild Cluster Bootstrap (B draws, SplitMix64)
"""

from __future__ import annotations

import pathlib
import struct
import time

import numpy as np

SMTR_MAGIC = b"SMTR"
SMTO_MAGIC = b"SMTO"
HEADER_FMT = "<4sIIIIIQQdIIII"
HEADER_SIZE = 64
OUT_HEADER_FMT = "<4sIIIIIQQQQII"
OUT_TOTAL_BYTES = 3008

CONTRASTS = np.array(
    [
        [1.0, -1.0, 0.0, 0.0, 0.0],  # High - Normal
        [0.0, -1.0, 1.0, 0.0, 0.0],  # Low  - Normal
        [0.0, 0.0, 0.0, 1.0, 0.0],   # 2012 Placebo High
        [0.0, 0.0, 0.0, 0.0, 1.0],   # 2012 Placebo Low
    ],
    dtype=np.float64,
)


def parse_smtr(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE:
        raise ValueError("Input file shorter than 64-byte SMTR header")
    magic, ver, G, T, R, B, N, seed, c, max_map, r0, r1, r2 = struct.unpack_from(HEADER_FMT, raw, 0)
    if magic != SMTR_MAGIC or ver != 1:
        raise ValueError(f"Invalid SMTR header: magic={magic!r}, version={ver}")
    g_pad = (G + 7) & ~7
    t_pad = (T + 7) & ~7
    off = HEADER_SIZE
    is_tou = np.frombuffer(raw, dtype=np.uint8, count=G, offset=off).copy()
    off += g_pad
    t_code = np.frombuffer(raw, dtype=np.uint8, count=T, offset=off).copy()
    off += t_pad
    t_hod = np.frombuffer(raw, dtype=np.uint8, count=T, offset=off).copy()
    off += t_pad
    t_dlnp = np.frombuffer(raw, dtype="<f8", count=T, offset=off).copy()
    off += 8 * T
    run_dt = np.dtype([("hh_id", "<u4"), ("t_start", "<u2"), ("t_len", "<u2"), ("obs_offset", "<u8")])
    runs = np.frombuffer(raw, dtype=run_dt, count=R, offset=off).copy()
    off += 16 * R
    kwh = np.frombuffer(raw, dtype="<f8", count=N, offset=off).copy()
    off += 8 * N
    if off != len(raw):
        raise ValueError(f"Exact file size mismatch: expected {off}, got {len(raw)}")
    if not (np.isfinite(c) and c > 0.0):
        raise ValueError("Invalid log_offset_c")
    if not np.all(np.isfinite(t_dlnp)):
        raise ValueError("Non-finite t_dlnp")
    if not (np.all(np.isfinite(kwh)) and np.all(kwh >= 0.0)):
        raise ValueError("Non-finite or negative kWh")
    return {
        "G": G,
        "T": T,
        "R": R,
        "B": B,
        "N": N,
        "seed": seed,
        "c": c,
        "max_map": max_map,
        "is_tou": is_tou,
        "t_code": t_code,
        "t_hod": t_hod,
        "t_dlnp": t_dlnp,
        "runs": runs,
        "kwh": kwh,
    }


def _splitmix64_rademacher_table(seed: int, B: int, G: int) -> np.ndarray:
    """Generate exact (B, G) Rademacher {-1.0, +1.0} matrix matching SplitMix64 scalar order."""
    # Vectorized SplitMix64 over 64-bit unsigned integer sequence 1..(B*G)
    total = B * G
    idx = np.arange(1, total + 1, dtype=np.uint64)
    z = (np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    w = np.where((z & np.uint64(1)) != 0, 1.0, -1.0).astype(np.float64)
    return w.reshape(B, G)


def run_oracle(in_path: pathlib.Path, out_path: pathlib.Path | None = None) -> dict:
    """Execute independent NumPy reference estimation on SMTR v1 binary."""
    d = parse_smtr(in_path)
    t0 = time.perf_counter_ns()

    G = d["G"]
    T = d["T"]
    R = d["R"]
    B = d["B"]
    N = d["N"]
    c = d["c"]
    max_map = d["max_map"]
    is_tou = d["is_tou"]
    t_code = d["t_code"]
    t_hod = d["t_hod"]
    t_dlnp = d["t_dlnp"]
    runs = d["runs"]
    kwh = d["kwh"]

    run_hh = runs["hh_id"].astype(np.int64)
    run_ts = runs["t_start"].astype(np.int64)
    run_tl = runs["t_len"].astype(np.int64)
    run_te = run_ts + run_tl
    run_off = runs["obs_offset"].astype(np.int64)

    # Expand per-observation indices for clean vectorized NumPy reference
    hh_obs = np.repeat(run_hh, run_tl)
    # Build t_obs cleanly
    starts_exp = np.repeat(run_ts, run_tl)
    # Intra-run offsets 0..tl-1
    intra = np.arange(N, dtype=np.int64) - np.repeat(run_off, run_tl)
    t_obs = starts_exp + intra

    y_log = np.log(kwh + c)
    y_kwh = kwh
    mean_kwh = float(np.mean(y_kwh))
    mean_y_log = float(np.mean(y_log))
    zero_share = float(np.mean(kwh == 0.0))
    tou_share = float(np.mean(is_tou))

    # Build Z_t (T x 6)
    Z_t = np.zeros((T, 6), dtype=np.float64)
    Z_t[:, 0] = (t_code == 2).astype(np.float64)
    Z_t[:, 1] = (t_code == 1).astype(np.float64)
    Z_t[:, 2] = (t_code == 3).astype(np.float64)
    Z_t[:, 3] = (t_code == 4).astype(np.float64)
    Z_t[:, 4] = (t_code == 5).astype(np.float64)
    Z_t[:, 5] = t_dlnp

    # Stage 1: Counts & marginal sums S_i (G x 8), R_t (T x 8)
    n_i = np.bincount(run_hh, weights=run_tl, minlength=G).astype(np.float64)
    diff_cnt = np.zeros(T + 1, dtype=np.int64)
    np.add.at(diff_cnt, run_ts, 1)
    np.add.at(diff_cnt, run_te, -1)
    m_t = np.cumsum(diff_cnt[:-1]).astype(np.float64)

    diff_tou = np.zeros(T + 1, dtype=np.int64)
    tou_mask_r = is_tou[run_hh] == 1
    np.add.at(diff_tou, run_ts[tou_mask_r], 1)
    np.add.at(diff_tou, run_te[tou_mask_r], -1)
    m_t_tou = np.cumsum(diff_tou[:-1]).astype(np.float64)

    T_active = int(np.sum(m_t > 0))
    inv_n = np.where(n_i > 0, 1.0 / n_i, 0.0)
    inv_m = np.where(m_t > 0, 1.0 / m_t, 0.0)

    S_i = np.zeros((G, 8), dtype=np.float64)
    R_t = np.zeros((T, 8), dtype=np.float64)

    # Outcomes via bincount
    S_i[:, 0] = np.bincount(hh_obs, weights=y_log, minlength=G)
    S_i[:, 1] = np.bincount(hh_obs, weights=y_kwh, minlength=G)
    R_t[:, 0] = np.bincount(t_obs, weights=y_log, minlength=T)
    R_t[:, 1] = np.bincount(t_obs, weights=y_kwh, minlength=T)

    # Regressors via Z_t prefix sums & m_t_tou
    R_t[:, 2:8] = m_t_tou[:, None] * Z_t
    Pz = np.zeros((T + 1, 6), dtype=np.float64)
    np.cumsum(Z_t, axis=0, out=Pz[1:])
    if np.any(tou_mask_r):
        np.add.at(S_i[:, 2:8], run_hh[tou_mask_r], Pz[run_te[tou_mask_r]] - Pz[run_ts[tou_mask_r]])

    # Stage 2: Exact Run-MAP Two-Way Fixed Effects (C = 8 columns)
    a = np.zeros((G, 8), dtype=np.float64)
    b = np.zeros((T, 8), dtype=np.float64)
    active_t = m_t > 0
    map_final_max_da = 0.0
    for _ in range(max_map):
        diff_t = np.zeros((T + 1, 8), dtype=np.float64)
        np.add.at(diff_t, run_ts, a[run_hh])
        np.add.at(diff_t, run_te, -a[run_hh])
        At_a = np.cumsum(diff_t[:-1], axis=0)
        b_new = inv_m[:, None] * (R_t - At_a)

        Pb = np.zeros((T + 1, 8), dtype=np.float64)
        np.cumsum(b_new, axis=0, out=Pb[1:])
        A_b = np.zeros((G, 8), dtype=np.float64)
        np.add.at(A_b, run_hh, Pb[run_te] - Pb[run_ts])
        a_new = inv_n[:, None] * (S_i - A_b)

        shift = a_new[0:1, :].copy()
        a_new -= shift
        b_new[active_t] += shift
        map_final_max_da = float(np.max(np.abs(a_new - a)))
        a, b = a_new, b_new

    # Stage 3: Demeaned variables & household sufficient statistics
    yt_log = y_log - a[hh_obs, 0] - b[t_obs, 0]
    yt_kwh = y_kwh - a[hh_obs, 1] - b[t_obs, 1]
    g_obs = is_tou[hh_obs].astype(np.float64)

    X5 = np.empty((N, 5), dtype=np.float64)
    for k in range(5):
        X5[:, k] = g_obs * Z_t[t_obs, k] - a[hh_obs, 2 + k] - b[t_obs, 2 + k]
    x_p = g_obs * Z_t[t_obs, 5] - a[hh_obs, 7] - b[t_obs, 7]

    # Per-household G_i (G x 5 x 5), h_log_i (G x 5), h_kwh_i (G x 5)
    hh_obs_cnt = n_i.astype(np.int64)
    hh_offsets = np.zeros(G + 1, dtype=np.int64)
    np.cumsum(hh_obs_cnt, out=hh_offsets[1:])

    G_all = np.zeros((G, 5, 5), dtype=np.float64)
    h_log_all = np.zeros((G, 5), dtype=np.float64)
    h_kwh_all = np.zeros((G, 5), dtype=np.float64)

    for j in range(5):
        h_log_all[:, j] = np.add.reduceat(X5[:, j] * yt_log, hh_offsets[:-1])
        h_kwh_all[:, j] = np.add.reduceat(X5[:, j] * yt_kwh, hh_offsets[:-1])
        for k in range(j, 5):
            gjk = np.add.reduceat(X5[:, j] * X5[:, k], hh_offsets[:-1])
            G_all[:, j, k] = gjk
            G_all[:, k, j] = gjk

    xx_p_all = np.add.reduceat(x_p * x_p, hh_offsets[:-1])
    xy_log_p_all = np.add.reduceat(x_p * yt_log, hh_offsets[:-1])
    xy_kwh_p_all = np.add.reduceat(x_p * yt_kwh, hh_offsets[:-1])

    # Stage 4: OLS + Liang-Zeger CR1 Sandwich SEs
    XtX = G_all.sum(axis=0)
    XtX_inv = np.linalg.inv(XtX)
    dof_m1 = (G / (G - 1.0)) * ((N - 1.0) / (N - G - T_active - 4.0))
    dof_m2 = (G / (G - 1.0)) * ((N - 1.0) / (N - G - T_active))

    def solve_m1(h_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Xty = h_all.sum(axis=0)
        beta = XtX_inv @ Xty
        scores = h_all - np.einsum("gjk,k->gj", G_all, beta)
        meat = scores.T @ scores
        V = dof_m1 * (XtX_inv @ meat @ XtX_inv)
        se = np.sqrt(np.diag(V))
        tstat = beta / se
        c_est = CONTRASTS @ beta
        c_se = np.sqrt(np.einsum("mj,jk,mk->m", CONTRASTS, V, CONTRASTS))
        c_t = c_est / c_se
        return beta, se, tstat, V, c_est, c_se, c_t

    beta_log, se_log, t_log, V_log, c_log, cse_log, ct_log = solve_m1(h_log_all)
    beta_kwh, se_kwh, t_kwh, V_kwh, c_kwh, cse_kwh, ct_kwh = solve_m1(h_kwh_all)

    # Model 2: Continuous ln(P)
    XX_p = float(xx_p_all.sum())
    eta_log = float(xy_log_p_all.sum()) / XX_p
    sc_p_log = xy_log_p_all - xx_p_all * eta_log
    se_eta_log = float(np.sqrt(dof_m2 * float(np.sum(sc_p_log**2)) / (XX_p**2)))
    t_eta_log = eta_log / se_eta_log

    eta_kwh = float(xy_kwh_p_all.sum()) / XX_p
    sc_p_kwh = xy_kwh_p_all - xx_p_all * eta_kwh
    se_eta_kwh = float(np.sqrt(dof_m2 * float(np.sum(sc_p_kwh**2)) / (XX_p**2)))
    t_eta_kwh = eta_kwh / se_eta_kwh

    # Model 3: 48-Slot Diurnal Profile + CR1 SEs
    hod_obs = t_hod[t_obs].astype(np.int64)
    gh_idx = hh_obs * 48 + hod_obs
    diurnal_xx = np.bincount(gh_idx, weights=x_p * x_p, minlength=G * 48).reshape(G, 48)
    diurnal_xy_log = np.bincount(gh_idx, weights=x_p * yt_log, minlength=G * 48).reshape(G, 48)
    diurnal_xy_kwh = np.bincount(gh_idx, weights=x_p * yt_kwh, minlength=G * 48).reshape(G, 48)

    sum_kwh_hod = np.bincount(hod_obs, weights=y_kwh, minlength=48)
    cnt_hod = np.bincount(hod_obs, minlength=48)
    diurnal_mean_kwh = np.where(cnt_hod > 0, sum_kwh_hod / cnt_hod, 0.0)

    XX_h = diurnal_xx.sum(axis=0)
    diurnal_eta_log = np.where(XX_h > 0, diurnal_xy_log.sum(axis=0) / XX_h, 0.0)
    diurnal_eta_kwh = np.where(XX_h > 0, diurnal_xy_kwh.sum(axis=0) / XX_h, 0.0)

    dof_h = G / (G - 1.0)
    sc_h_log = diurnal_xy_log - diurnal_xx * diurnal_eta_log[None, :]
    sc_h_kwh = diurnal_xy_kwh - diurnal_xx * diurnal_eta_kwh[None, :]
    diurnal_se_log = np.where(XX_h > 0, np.sqrt(dof_h * np.sum(sc_h_log**2, axis=0) / (XX_h**2)), 0.0)
    diurnal_se_kwh = np.where(XX_h > 0, np.sqrt(dof_h * np.sum(sc_h_kwh**2, axis=0) / (XX_h**2)), 0.0)

    # Stage 5: Exact Rademacher Restricted Wild Cluster Bootstrap (B draws, SplitMix64)
    W = _splitmix64_rademacher_table(d["seed"], B, G)  # (B, G)

    def wcb_m1_contrast(h_all: np.ndarray, beta: np.ndarray, c_vec: np.ndarray, t_obs_val: float) -> float:
        q = XtX_inv @ c_vec  # (5,)
        denom = float(c_vec @ q)
        beta0 = beta - q * (float(c_vec @ beta) / denom)
        s0 = h_all - np.einsum("gjk,k->gj", G_all, beta0)  # (G, 5)
        a_vec = s0 @ q  # (G,)
        u_mat = np.einsum("gjk,k->gj", G_all, q)  # (G, 5)

        ds_star = W @ s0  # (B, 5)
        db_star = ds_star @ XtX_inv.T  # (B, 5)
        num_star = db_star @ c_vec  # (B,)
        qs_star = W * a_vec[None, :] - db_star @ u_mat.T  # (B, G)
        v_star = dof_m1 * np.sum(qs_star**2, axis=1)  # (B,)
        t_star = np.where(v_star > 0.0, np.abs(num_star) / np.sqrt(v_star), 0.0)
        return float(np.mean(t_star >= abs(t_obs_val)))

    def wcb_m2(xy_all: np.ndarray, t_obs_val: float) -> float:
        # Restricted H0: eta = 0 -> s0_i = xy_all[i], q = 1 / XX_p
        a_vec = xy_all / XX_p
        u_vec = xx_p_all / XX_p
        d_eta = W @ a_vec  # (B,)
        qs_star = W * a_vec[None, :] - d_eta[:, None] * u_vec[None, :]
        v_star = dof_m2 * np.sum(qs_star**2, axis=1)
        t_star = np.where(v_star > 0.0, np.abs(d_eta) / np.sqrt(v_star), 0.0)
        return float(np.mean(t_star >= abs(t_obs_val)))

    wcb_p_log = np.array(
        [wcb_m1_contrast(h_log_all, beta_log, CONTRASTS[m], float(ct_log[m])) for m in range(4)],
        dtype=np.float64,
    )
    wcb_p_kwh = np.array(
        [wcb_m1_contrast(h_kwh_all, beta_kwh, CONTRASTS[m], float(ct_kwh[m])) for m in range(4)],
        dtype=np.float64,
    )
    wcb_p_eta_log = wcb_m2(xy_log_p_all, t_eta_log)
    wcb_p_eta_kwh = wcb_m2(xy_kwh_p_all, t_eta_kwh)

    elapsed_ns = time.perf_counter_ns() - t0

    res = {
        "G": G,
        "T": T,
        "R": R,
        "B": B,
        "N": N,
        "elapsed_ticks": elapsed_ns,
        "cntfrq_hz": 1_000_000_000,
        "elapsed_ns": elapsed_ns,
        "map_iters": max_map,
        "mean_kwh": mean_kwh,
        "mean_y_log": mean_y_log,
        "zero_share": zero_share,
        "tou_share": tou_share,
        "map_final_max_da": map_final_max_da,
        "dof_m1": dof_m1,
        "dof_m2": dof_m2,
        "beta_log": beta_log,
        "se_log": se_log,
        "t_log": t_log,
        "V_log": V_log,
        "contrasts_log": c_log,
        "contrast_se_log": cse_log,
        "contrast_t_log": ct_log,
        "wcb_p_log": wcb_p_log,
        "beta_kwh": beta_kwh,
        "se_kwh": se_kwh,
        "t_kwh": t_kwh,
        "V_kwh": V_kwh,
        "contrasts_kwh": c_kwh,
        "contrast_se_kwh": cse_kwh,
        "contrast_t_kwh": ct_kwh,
        "wcb_p_kwh": wcb_p_kwh,
        "eta_log": eta_log,
        "se_eta_log": se_eta_log,
        "t_eta_log": t_eta_log,
        "wcb_p_eta_log": wcb_p_eta_log,
        "eta_kwh": eta_kwh,
        "se_eta_kwh": se_eta_kwh,
        "t_eta_kwh": t_eta_kwh,
        "wcb_p_eta_kwh": wcb_p_eta_kwh,
        "diurnal_eta_log": diurnal_eta_log,
        "diurnal_se_log": diurnal_se_log,
        "diurnal_eta_kwh": diurnal_eta_kwh,
        "diurnal_se_kwh": diurnal_se_kwh,
        "diurnal_mean_kwh": diurnal_mean_kwh,
    }

    if out_path is not None:
        write_smto(out_path, res)
    return res


def write_smto(out_path: pathlib.Path, r: dict) -> None:
    hdr = struct.pack(
        OUT_HEADER_FMT,
        SMTO_MAGIC,
        1,
        r["G"],
        r["T"],
        r["R"],
        r["B"],
        r["N"],
        r["elapsed_ticks"],
        r["cntfrq_hz"],
        r["elapsed_ns"],
        r["map_iters"],
        0,
    )
    vals = np.concatenate(
        [
            np.array(
                [
                    r["mean_kwh"],
                    r["mean_y_log"],
                    r["zero_share"],
                    r["tou_share"],
                    r["map_final_max_da"],
                    r["dof_m1"],
                    r["dof_m2"],
                    0.0,
                ],
                dtype="<f8",
            ),
            r["beta_log"].astype("<f8"),
            r["se_log"].astype("<f8"),
            r["t_log"].astype("<f8"),
            r["V_log"].reshape(-1).astype("<f8"),
            r["contrasts_log"].astype("<f8"),
            r["contrast_se_log"].astype("<f8"),
            r["contrast_t_log"].astype("<f8"),
            r["wcb_p_log"].astype("<f8"),
            r["beta_kwh"].astype("<f8"),
            r["se_kwh"].astype("<f8"),
            r["t_kwh"].astype("<f8"),
            r["V_kwh"].reshape(-1).astype("<f8"),
            r["contrasts_kwh"].astype("<f8"),
            r["contrast_se_kwh"].astype("<f8"),
            r["contrast_t_kwh"].astype("<f8"),
            r["wcb_p_kwh"].astype("<f8"),
            np.array(
                [
                    r["eta_log"],
                    r["se_eta_log"],
                    r["t_eta_log"],
                    r["wcb_p_eta_log"],
                    r["eta_kwh"],
                    r["se_eta_kwh"],
                    r["t_eta_kwh"],
                    r["wcb_p_eta_kwh"],
                ],
                dtype="<f8",
            ),
            r["diurnal_eta_log"].astype("<f8"),
            r["diurnal_se_log"].astype("<f8"),
            r["diurnal_eta_kwh"].astype("<f8"),
            r["diurnal_se_kwh"].astype("<f8"),
            r["diurnal_mean_kwh"].astype("<f8"),
        ]
    )
    blob = hdr + vals.tobytes()
    assert len(blob) == OUT_TOTAL_BYTES, f"Expected {OUT_TOTAL_BYTES} B, got {len(blob)}"
    out_path.write_bytes(blob)


def read_smto(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) != OUT_TOTAL_BYTES:
        raise ValueError(f"Expected {OUT_TOTAL_BYTES} B SMTO output, got {len(raw)}")
    magic, ver, G, T, R, B, N, ticks, freq, ns, map_iters, _ = struct.unpack_from(OUT_HEADER_FMT, raw, 0)
    if magic != SMTO_MAGIC or ver != 1:
        raise ValueError(f"Invalid SMTO header: magic={magic!r} ver={ver}")
    arr = np.frombuffer(raw, dtype="<f8", offset=64)
    assert len(arr) == 368
    idx = 0

    def take(n: int) -> np.ndarray:
        nonlocal idx
        sl = arr[idx : idx + n].copy()
        idx += n
        return sl

    summ = take(8)
    beta_log = take(5)
    se_log = take(5)
    t_log = take(5)
    V_log = take(25).reshape(5, 5)
    c_log = take(4)
    cse_log = take(4)
    ct_log = take(4)
    wcb_log = take(4)

    beta_kwh = take(5)
    se_kwh = take(5)
    t_kwh = take(5)
    V_kwh = take(25).reshape(5, 5)
    c_kwh = take(4)
    cse_kwh = take(4)
    ct_kwh = take(4)
    wcb_kwh = take(4)

    m2 = take(8)
    d_eta_log = take(48)
    d_se_log = take(48)
    d_eta_kwh = take(48)
    d_se_kwh = take(48)
    d_mean_kwh = take(48)
    assert idx == 368

    return {
        "G": G,
        "T": T,
        "R": R,
        "B": B,
        "N": N,
        "elapsed_ticks": ticks,
        "cntfrq_hz": freq,
        "elapsed_ns": ns,
        "map_iters": map_iters,
        "mean_kwh": float(summ[0]),
        "mean_y_log": float(summ[1]),
        "zero_share": float(summ[2]),
        "tou_share": float(summ[3]),
        "map_final_max_da": float(summ[4]),
        "dof_m1": float(summ[5]),
        "dof_m2": float(summ[6]),
        "beta_log": beta_log,
        "se_log": se_log,
        "t_log": t_log,
        "V_log": V_log,
        "contrasts_log": c_log,
        "contrast_se_log": cse_log,
        "contrast_t_log": ct_log,
        "wcb_p_log": wcb_log,
        "beta_kwh": beta_kwh,
        "se_kwh": se_kwh,
        "t_kwh": t_kwh,
        "V_kwh": V_kwh,
        "contrasts_kwh": c_kwh,
        "contrast_se_kwh": cse_kwh,
        "contrast_t_kwh": ct_kwh,
        "wcb_p_kwh": wcb_kwh,
        "eta_log": float(m2[0]),
        "se_eta_log": float(m2[1]),
        "t_eta_log": float(m2[2]),
        "wcb_p_eta_log": float(m2[3]),
        "eta_kwh": float(m2[4]),
        "se_eta_kwh": float(m2[5]),
        "t_eta_kwh": float(m2[6]),
        "wcb_p_eta_kwh": float(m2[7]),
        "diurnal_eta_log": d_eta_log,
        "diurnal_se_log": d_se_log,
        "diurnal_eta_kwh": d_eta_kwh,
        "diurnal_se_kwh": d_se_kwh,
        "diurnal_mean_kwh": d_mean_kwh,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: oracle_smartmeter.py <input.bin> [output.bin]")
        raise SystemExit(1)
    inp = pathlib.Path(sys.argv[1])
    outp = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 else None
    r = run_oracle(inp, outp)
    print(
        f"Oracle OK: G={r['G']}, T={r['T']}, N={r['N']:,}, time={r['elapsed_ns']/1e6:.2f} ms | "
        f"eta_kwh={r['eta_kwh']:+.5f} (SE={r['se_eta_kwh']:.5f}, WCB p={r['wcb_p_eta_kwh']:.4f}) | "
        f"Hi-Norm kWh={r['contrasts_kwh'][0]:+.5f} (WCB p={r['wcb_p_kwh'][0]:.4f}) | "
        f"Lo-Norm kWh={r['contrasts_kwh'][1]:+.5f} (WCB p={r['wcb_p_kwh'][1]:.4f})"
    )
