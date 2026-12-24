#!/usr/bin/env python3
"""Fetch, build, and verify real UK Power Networks Low Carbon London smart-meter panel binaries.

Primary-Source Open Data (ZERO mock or synthetic data):
  1. UK Power Networks / London Datastore: SmartMeter Energy Consumption Data in London Households
     - Partitioned LCL Data.zip (168 CSV partitions, ~167M half-hourly readings, Nov 2011 - Feb 2014)
     - Tariffs.xlsx (official 2013 half-hourly dToU price schedule: High 67.20p, Normal 11.76p, Low 3.99p;
       flat Standard tariff: 14.228 p/kWh)

Deterministic Outputs:
  - data/tariffs_2013.csv    (committed, 17,520 half-hours)
  - data/lcl_sample.bin      (committed, ~7.6 MB, 32 real London households = 16 ToU + 16 Std, ~950K rows)
  - data/lcl_panel_full.bin  (gitignored, ~260 MB, >1,000 real London households, >32M real 2012-2013 rows)
  - data/manifest.json       (SHA-256 + byte-size pins for all outputs & source ZIP entries)

Usage:
  python3 scripts/fetch_data.py --verify        # Read-only exact-set SHA-256 verification (default in verify.sh)
  python3 scripts/fetch_data.py --verify --full # Require full 32.8M-row panel present & verified
  python3 scripts/fetch_data.py                 # Download & build sample + full binaries (checks committed pins)
  python3 scripts/fetch_data.py --full          # Same as default: build & verify sample + full binaries
  python3 scripts/fetch_data.py --repin         # Explicitly update data/manifest.json pins after rebuilding
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zlib

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
REQUIRED_COMMITTED_FILES = ("data/tariffs_2013.csv", "data/lcl_sample.bin")
OPTIONAL_BENCHMARK_FILES = ("data/lcl_panel_full.bin",)
EXPECTED_MANIFEST_FILES = set(REQUIRED_COMMITTED_FILES) | set(OPTIONAL_BENCHMARK_FILES)

TARIFFS_URL = (
    "https://data.london.gov.uk/download/vqm0d/"
    "14855047-44c2-4856-8a48-e5649200e6ce/Tariffs.xlsx"
)
PARTITIONED_ZIP_URL = (
    "https://data.london.gov.uk/download/vqm0d/"
    "04feba67-f1a3-4563-98d0-f3071e3d56d1/Partitioned%20LCL%20Data.zip"
)
DATASET_PAGE_URL = "https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households"

# Official UKPN Low Carbon London tariff rates (pence/kWh, Schofield et al. 2014 / UKPN Report A3)
PRICE_STD_PENCE = 14.228
PRICE_NORMAL_PENCE = 11.76
PRICE_HIGH_PENCE = 67.20
PRICE_LOW_PENCE = 3.99

LOG_OFFSET_C = 0.01
DEFAULT_WCB_DRAWS = 1000
DEFAULT_WCB_SEED = 0x534D54524C434C31  # "SMTRLCL1"
DEFAULT_MAP_ITERS = 25

# Deterministic partition selection: 18 Std (0..17) + 18 ToU (135..152) = 36 official CSV partitions
FULL_STD_PARTS = list(range(0, 18))
FULL_TOU_PARTS = list(range(135, 153))
SAMPLE_PARTS = [0, 135]
SAMPLE_PER_GROUP = 16  # 16 ToU + 16 Std = 32 real London households (~950K real obs, ~7.6 MB)

T_TOTAL = (366 + 365) * 48  # 35,088 half-hours: 2012-01-01 00:00 .. 2013-12-31 23:30
BASE_DATE = datetime.date(2012, 1, 1)
DAY_LUT = {f"{(BASE_DATE + datetime.timedelta(days=d)):%Y-%m-%d}": d * 48 for d in range(366 + 365)}
UA = "Mozilla/5.0 (compatible; smartmeter-silicon/1.0)"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, byte_range: tuple[int, int] | None = None) -> bytes:
    """Fetch bytes via curl with automatic retry (uses native OS TLS trust store)."""
    cmd = ["curl", "-fsSL", "--retry", "4", "--retry-delay", "1", "-A", UA]
    if byte_range is not None:
        cmd.extend(["-r", f"{byte_range[0]}-{byte_range[1]}"])
    cmd.append(url)
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode == 0 and res.stdout:
        return res.stdout
    headers = {"User-Agent": UA}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def http_head_length(url: str) -> int:
    res = subprocess.run(["curl", "-fsSIL", "-A", UA, url], capture_output=True, text=True, check=True)
    length = 0
    for line in res.stdout.splitlines():
        if line.lower().startswith("content-length:"):
            length = int(line.split(":", 1)[1].strip())
    if length <= 0:
        raise RuntimeError(f"Could not determine Content-Length for {url}")
    return length


def fetch_zip_central_directory(url: str) -> tuple[int, dict[str, tuple[int, int, int, int, int]]]:
    """Read ZIP central directory via HTTP Range without downloading the full 796 MB archive."""
    total = http_head_length(url)
    tail_size = min(65536, total)
    tail = http_get_bytes(url, (total - tail_size, total - 1))
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("ZIP EOCD signature not found")
    _, _, _, _, cd_size, cd_offset, _ = struct.unpack_from("<HHHHIIH", tail, eocd + 4)
    cd = http_get_bytes(url, (cd_offset, cd_offset + cd_size - 1))
    entries: dict[str, tuple[int, int, int, int, int]] = {}
    pos = 0
    while pos < len(cd):
        if cd[pos : pos + 4] != b"PK\x01\x02":
            raise RuntimeError("Invalid ZIP central directory entry")
        (
            _vm,
            _vn,
            _fl,
            comp,
            _mt,
            _md,
            crc,
            csize,
            usize,
            fn_len,
            ex_len,
            cm_len,
            _ds,
            _ia,
            _ea,
            lho,
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd, pos + 4)
        name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8")
        entries[name] = (csize, usize, lho, comp, crc)
        pos += 46 + fn_len + ex_len + cm_len
    return total, entries


def parse_tariffs_xlsx(xlsx_bytes: bytes) -> list[tuple[str, str, float]]:
    """Extract official 2013 half-hourly tariff schedule from Tariffs.xlsx."""
    import openpyxl

    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=True) as tmp:
        tmp.write(xlsx_bytes)
        tmp.flush()
        wb = openpyxl.load_workbook(tmp.name, read_only=True)
        ws = wb.active
        rows: list[tuple[str, str, float]] = []
        price_lut = {"Normal": PRICE_NORMAL_PENCE, "High": PRICE_HIGH_PENCE, "Low": PRICE_LOW_PENCE}
        for i, r in enumerate(ws.iter_rows(values_only=True)):
            if i == 0:
                continue
            dt, label = r[0], str(r[1]).strip()
            if label not in price_lut:
                raise ValueError(f"Unexpected tariff label: {label!r}")
            rows.append((dt.strftime("%Y-%m-%d %H:%M"), label, price_lut[label]))
        wb.close()
    if len(rows) != 17520:
        raise RuntimeError(f"Expected 17,520 half-hours in Tariffs.xlsx, got {len(rows)}")
    return rows


def build_time_metadata(tariff_rows: list[tuple[str, str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 35,088-slot (2012+2013) tariff codes, half-hour-of-day, and delta log-price arrays."""
    code_lut = {"Normal": 1, "High": 2, "Low": 3}
    tariff_map: dict[tuple[int, int, int, int], int] = {}
    for dt_str, label, _ in tariff_rows:
        mo = int(dt_str[5:7])
        dy = int(dt_str[8:10])
        hr = int(dt_str[11:13])
        mn = int(dt_str[14:16])
        tariff_map[(mo, dy, hr, mn)] = code_lut[label]

    t_code = np.zeros(T_TOTAL, dtype=np.uint8)
    t_hod = np.zeros(T_TOTAL, dtype=np.uint8)
    t_dlnp = np.zeros(T_TOTAL, dtype=np.float64)

    ln_std = math.log(PRICE_STD_PENCE)
    ln_p = {
        1: math.log(PRICE_NORMAL_PENCE),
        2: math.log(PRICE_HIGH_PENCE),
        3: math.log(PRICE_LOW_PENCE),
    }

    base_dt = datetime.datetime(2012, 1, 1, 0, 0)
    for t in range(T_TOTAL):
        dt = base_dt + datetime.timedelta(minutes=30 * t)
        t_hod[t] = dt.hour * 2 + (1 if dt.minute == 30 else 0)
        key = (dt.month, dt.day, dt.hour, dt.minute)
        if dt.year == 2013:
            c = tariff_map[key]
            t_code[t] = c
            t_dlnp[t] = ln_p[c] - ln_std
        else:
            # 2012 pre-period: both ToU and Std faced flat 14.228 p/kWh (dlnp = 0.0).
            # Map 2013 High/Low dates & half-hours onto 2012 for pre-trend placebo testing.
            c13 = tariff_map.get(key, 1)
            t_code[t] = 4 if c13 == 2 else (5 if c13 == 3 else 0)
            t_dlnp[t] = 0.0
    return t_code, t_hod, t_dlnp


def parse_lcl_csv_bytes(raw: bytes) -> tuple[dict[str, dict[int, float]], dict[str, int], dict[str, int]]:
    """Parse one UKPN LCL CSV partition into per-household {t_idx: kwh} for 2012-2013."""
    hhs: dict[str, dict[int, float]] = {}
    grps: dict[str, int] = {}
    stats = {"raw_rows": 0, "null_rows": 0, "dup_rows": 0, "outside_window": 0}

    lines = raw.decode("utf-8", errors="strict").splitlines()
    for line in lines[1:]:
        stats["raw_rows"] += 1
        parts = line.split(",")
        if len(parts) < 4:
            continue
        dt_s = parts[2]
        day_off = DAY_LUT.get(dt_s[:10])
        if day_off is None:
            stats["outside_window"] += 1
            continue
        val_s = parts[3].strip()
        if not val_s or val_s == "Null":
            stats["null_rows"] += 1
            continue
        hr = int(dt_s[11:13])
        mn = int(dt_s[14:16])
        if mn not in (0, 30) or not (0 <= hr <= 23):
            continue
        t_idx = day_off + hr * 2 + (1 if mn == 30 else 0)
        hh = parts[0].strip()
        d = hhs.get(hh)
        if d is None:
            d = {}
            hhs[hh] = d
            grps[hh] = 1 if parts[1].strip() == "ToU" else 0
        if t_idx in d:
            stats["dup_rows"] += 1
            continue
        v = float(val_s)
        if not math.isfinite(v) or v < 0.0:
            raise ValueError(f"Invalid kWh value {v!r} for {hh} at {dt_s}")
        d[t_idx] = v
    return hhs, grps, stats


def _parse_file_worker(path_str: str) -> tuple[dict[str, dict[int, float]], dict[str, int], dict[str, int]]:
    return parse_lcl_csv_bytes(pathlib.Path(path_str).read_bytes())


def pack_smtr_binary(
    out_path: pathlib.Path,
    hh_ids: list[str],
    all_hhs: dict[str, dict[int, float]],
    all_grps: dict[str, int],
    t_code: np.ndarray,
    t_hod: np.ndarray,
    t_dlnp: np.ndarray,
    *,
    B: int = DEFAULT_WCB_DRAWS,
    seed: int = DEFAULT_WCB_SEED,
    log_offset_c: float = LOG_OFFSET_C,
    max_map_iters: int = DEFAULT_MAP_ITERS,
) -> dict:
    """Serialize real panel into compact run-indexed SMTR v1 little-endian FP64 binary."""
    G = len(hh_ids)
    T = len(t_code)
    is_tou = np.array([all_grps[h] for h in hh_ids], dtype=np.uint8)

    runs_list: list[tuple[int, int, int, int]] = []
    kwh_chunks: list[np.ndarray] = []
    obs_cursor = 0
    zero_obs = 0
    obs_2012 = 0
    obs_2013 = 0

    for i, h in enumerate(hh_ids):
        items = sorted(all_hhs[h].items())
        ts = np.fromiter((k for k, _ in items), dtype=np.int32, count=len(items))
        ks = np.fromiter((v for _, v in items), dtype=np.float64, count=len(items))
        zero_obs += int(np.sum(ks == 0.0))
        obs_2012 += int(np.sum(ts < 17568))
        obs_2013 += int(np.sum(ts >= 17568))
        kwh_chunks.append(ks)

        breaks = np.where(np.diff(ts) != 1)[0]
        starts = np.concatenate(([0], breaks + 1))
        ends = np.concatenate((breaks, [len(ts) - 1]))
        for s_idx, e_idx in zip(starts, ends):
            t_start = int(ts[s_idx])
            t_len = int(e_idx - s_idx + 1)
            runs_list.append((i, t_start, t_len, obs_cursor))
            obs_cursor += t_len

    R = len(runs_list)
    N = obs_cursor
    kwh_all = np.concatenate(kwh_chunks)
    assert len(kwh_all) == N

    g_pad = (G + 7) & ~7
    t_pad = (T + 7) & ~7

    header = struct.pack(
        "<4sIIIIIQQdIIII",
        b"SMTR",
        1,
        G,
        T,
        R,
        B,
        N,
        seed,
        log_offset_c,
        max_map_iters,
        0,
        0,
        0,
    )
    assert len(header) == 64

    is_tou_buf = bytes(is_tou) + b"\x00" * (g_pad - G)
    t_code_buf = bytes(t_code) + b"\x00" * (t_pad - T)
    t_hod_buf = bytes(t_hod) + b"\x00" * (t_pad - T)
    t_dlnp_buf = np.ascontiguousarray(t_dlnp, dtype="<f8").tobytes()
    runs_buf = b"".join(struct.pack("<IHHQ", hh_i, ts, tl, off) for hh_i, ts, tl, off in runs_list)
    kwh_buf = np.ascontiguousarray(kwh_all, dtype="<f8").tobytes()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(header)
        f.write(is_tou_buf)
        f.write(t_code_buf)
        f.write(t_hod_buf)
        f.write(t_dlnp_buf)
        f.write(runs_buf)
        f.write(kwh_buf)
    tmp_path.replace(out_path)

    return {
        "G_households": G,
        "G_tou": int(is_tou.sum()),
        "G_std": int(G - is_tou.sum()),
        "T_half_hours": T,
        "R_runs": R,
        "N_observations": N,
        "obs_2012": obs_2012,
        "obs_2013": obs_2013,
        "zero_kwh_observations": zero_obs,
        "zero_kwh_share": zero_obs / N,
        "mean_kwh": float(np.mean(kwh_all)),
        "panel_density": N / (G * T),
        "B_wcb_draws": B,
        "seed": seed,
        "log_offset_c": log_offset_c,
        "max_map_iters": max_map_iters,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }


def fetch_and_build(build_full: bool = True, repin: bool = False) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    existing_manifest: dict | None = None
    if MANIFEST_PATH.exists():
        existing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cache_dir = pathlib.Path(tempfile.gettempdir()) / "smartmeter_silicon_lcl_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("1. Fetching official Tariffs.xlsx from London Datastore...")
    xlsx_path = cache_dir / "Tariffs.xlsx"
    if not xlsx_path.exists():
        xlsx_path.write_bytes(http_get_bytes(TARIFFS_URL))
    xlsx_bytes = xlsx_path.read_bytes()
    xlsx_sha = hashlib.sha256(xlsx_bytes).hexdigest()
    tariff_rows = parse_tariffs_xlsx(xlsx_bytes)

    tariffs_csv = DATA_DIR / "tariffs_2013.csv"
    with tariffs_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["datetime_utc", "tariff_label", "price_pence_per_kwh"])
        for dt_s, lbl, p in tariff_rows:
            w.writerow([dt_s, lbl, f"{p:.2f}"])

    t_code, t_hod, t_dlnp = build_time_metadata(tariff_rows)

    print("2. Inspecting Partitioned LCL Data.zip central directory via HTTP Range...")
    zip_total_bytes, entries = fetch_zip_central_directory(PARTITIONED_ZIP_URL)
    part_indices = sorted(set(FULL_STD_PARTS + FULL_TOU_PARTS)) if build_full else sorted(SAMPLE_PARTS)

    def fetch_partition(idx: int) -> tuple[int, pathlib.Path, str, int]:
        name = f"Small LCL Data/LCL-June2015v2_{idx}.csv"
        csize, usize, lho, comp, crc = entries[name]
        if comp != 8:
            raise RuntimeError(f"Unexpected ZIP compression {comp} for {name}")
        p = cache_dir / f"LCL_{idx}.csv"
        if p.exists() and p.stat().st_size == usize and (zlib.crc32(p.read_bytes()) & 0xFFFFFFFF) == crc:
            return idx, p, sha256_file(p), usize
        blob = http_get_bytes(PARTITIONED_ZIP_URL, (lho, lho + csize + 256))
        fn_l, ex_l = struct.unpack_from("<HH", blob, 26)
        raw = zlib.decompress(blob[30 + fn_l + ex_l : 30 + fn_l + ex_l + csize], -zlib.MAX_WBITS)
        if len(raw) != usize or (zlib.crc32(raw) & 0xFFFFFFFF) != crc:
            raise RuntimeError(f"CRC/size mismatch for {name}")
        p.write_bytes(raw)
        return idx, p, hashlib.sha256(raw).hexdigest(), len(raw)

    print(f"3. Fetching {len(part_indices)} official UKPN CSV partitions in parallel...")
    part_meta: dict[str, dict] = {}
    fetched_paths: dict[int, pathlib.Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for idx, p, sha, sz in ex.map(fetch_partition, part_indices):
            fetched_paths[idx] = p
            part_meta[f"LCL-June2015v2_{idx}.csv"] = {
                "partition_index": idx,
                "group": "ToU" if idx >= 135 else "Std",
                "uncompressed_bytes": sz,
                "sha256": sha,
            }

    print("4. Parsing official CSV partitions into 2012-2013 half-hourly household panel...")
    all_hhs: dict[str, dict[int, float]] = {}
    all_grps: dict[str, int] = {}
    tot_stats = {"raw_rows": 0, "null_rows": 0, "dup_rows": 0, "outside_window": 0}
    ordered_paths = [str(fetched_paths[idx]) for idx in part_indices]

    sample_hhs: dict[str, dict[int, float]] = {}
    sample_grps: dict[str, int] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for idx, (hhs, grps, st) in zip(part_indices, ex.map(_parse_file_worker, ordered_paths)):
            for k in tot_stats:
                tot_stats[k] += st[k]
            for hh, d in hhs.items():
                if hh in all_hhs:
                    for tk, tv in d.items():
                        if tk not in all_hhs[hh]:
                            all_hhs[hh][tk] = tv
                else:
                    all_hhs[hh] = d
                    all_grps[hh] = grps[hh]
                if idx in SAMPLE_PARTS:
                    if hh in sample_hhs:
                        for tk, tv in d.items():
                            if tk not in sample_hhs[hh]:
                                sample_hhs[hh][tk] = tv
                    else:
                        sample_hhs[hh] = dict(d)
                        sample_grps[hh] = grps[hh]

    # Filter households with observations in BOTH 2012 pre-period and 2013 trial (>= 48 half-hours each)
    def has_both_years(d: dict[int, float]) -> bool:
        n12 = sum(1 for k in d if k < 17568)
        n13 = len(d) - n12
        return n12 >= 48 and n13 >= 48

    sample_tou = sorted(h for h, d in sample_hhs.items() if sample_grps[h] == 1 and has_both_years(d))[
        :SAMPLE_PER_GROUP
    ]
    sample_std = sorted(h for h, d in sample_hhs.items() if sample_grps[h] == 0 and has_both_years(d))[
        :SAMPLE_PER_GROUP
    ]
    sample_ids = sorted(sample_tou + sample_std)

    print("5. Packing committed real subset data/lcl_sample.bin...")
    sample_info = pack_smtr_binary(
        DATA_DIR / "lcl_sample.bin",
        sample_ids,
        sample_hhs,
        sample_grps,
        t_code,
        t_hod,
        t_dlnp,
    )
    print(
        f"   lcl_sample.bin: G={sample_info['G_households']} ({sample_info['G_tou']} ToU, {sample_info['G_std']} Std), "
        f"N={sample_info['N_observations']:,}, R={sample_info['R_runs']:,}, {sample_info['bytes']:,} B"
    )

    full_info = None
    if build_full:
        full_ids = sorted(h for h, d in all_hhs.items() if has_both_years(d))
        print("6. Packing full multi-million-row real benchmark panel data/lcl_panel_full.bin...")
        full_info = pack_smtr_binary(
            DATA_DIR / "lcl_panel_full.bin",
            full_ids,
            all_hhs,
            all_grps,
            t_code,
            t_hod,
            t_dlnp,
        )
        print(
            f"   lcl_panel_full.bin: G={full_info['G_households']} ({full_info['G_tou']} ToU, {full_info['G_std']} Std), "
            f"N={full_info['N_observations']:,}, R={full_info['R_runs']:,}, {full_info['bytes']:,} B"
        )

    manifest = {
        "dataset": "UK Power Networks — Low Carbon London Smart Meter Energy Consumption Data in London Households",
        "license": "Creative Commons Attribution (CC-BY) — London Datastore / UK Power Networks",
        "identification_note": (
            "Low Carbon London dToU enrollment was opt-in / recruited (not a blind RCT, UKPN Report A3). "
            "Using 2012 (flat 14.228 p/kWh for both groups) as pre-period and 2013 (dToU 67.20/11.76/3.99 p/kWh "
            "vs Std 14.228 p/kWh) gives a Two-Way Fixed-Effects Difference-in-Differences (TWFE-DiD) design "
            "with explicit 2012 calendar-matched pre-trend placebo tests."
        ),
        "sources": {
            "dataset_page": DATASET_PAGE_URL,
            "tariffs_xlsx_url": TARIFFS_URL,
            "tariffs_xlsx_sha256": xlsx_sha,
            "tariffs_xlsx_bytes": len(xlsx_bytes),
            "partitioned_zip_url": PARTITIONED_ZIP_URL,
            "partitioned_zip_bytes": zip_total_bytes,
            "partitions_used_full": part_indices,
            "partitions_used_sample": SAMPLE_PARTS,
            "partition_checksums": part_meta,
            "parse_audit": tot_stats,
        },
        "tariff_schedule_2013": {
            "std_flat_pence_kwh": PRICE_STD_PENCE,
            "dtou_normal_pence_kwh": PRICE_NORMAL_PENCE,
            "dtou_high_pence_kwh": PRICE_HIGH_PENCE,
            "dtou_low_pence_kwh": PRICE_LOW_PENCE,
            "half_hours_normal": int(np.sum(t_code == 1)),
            "half_hours_high": int(np.sum(t_code == 2)),
            "half_hours_low": int(np.sum(t_code == 3)),
            "half_hours_2012_placebo_high": int(np.sum(t_code == 4)),
            "half_hours_2012_placebo_low": int(np.sum(t_code == 5)),
        },
        "files": {
            "data/tariffs_2013.csv": {
                "committed": True,
                "rows": len(tariff_rows),
                "bytes": tariffs_csv.stat().st_size,
                "sha256": sha256_file(tariffs_csv),
            },
            "data/lcl_sample.bin": {
                "committed": True,
                **sample_info,
            },
        },
    }
    if full_info is not None:
        manifest["files"]["data/lcl_panel_full.bin"] = {
            "committed": False,
            "rebuild_command": "python3 scripts/fetch_data.py",
            **full_info,
        }
    elif existing_manifest is not None and "data/lcl_panel_full.bin" in existing_manifest.get("files", {}):
        # Preserve existing full-panel pin when running --sample-only
        manifest["files"]["data/lcl_panel_full.bin"] = existing_manifest["files"]["data/lcl_panel_full.bin"]

    if existing_manifest is not None and not repin:
        # Compare rebuilt outputs against committed pins; never silently re-pin!
        old_files = existing_manifest.get("files", {})
        checked = ["data/tariffs_2013.csv", "data/lcl_sample.bin"]
        if full_info is not None:
            checked.append("data/lcl_panel_full.bin")
        for rel in checked:
            old_m = old_files.get(rel)
            new_m = manifest["files"][rel]
            if old_m is None or old_m.get("bytes") != new_m["bytes"] or old_m.get("sha256") != new_m["sha256"]:
                print(
                    f"ERROR: Rebuilt {rel} diverged from committed manifest pin "
                    f"(expected {old_m.get('sha256') if old_m else 'MISSING'} / {old_m.get('bytes') if old_m else 0} B, "
                    f"got {new_m['sha256']} / {new_m['bytes']} B). "
                    "Pass --repin to intentionally update data/manifest.json.",
                    file=sys.stderr,
                )
                raise SystemExit(1)
        print(f"Rebuilt outputs match committed pins in {MANIFEST_PATH} (unchanged; pass --repin to rewrite).")
        return

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH}")


def verify_manifest(require_full: bool = False) -> int:
    """Read-only exact-set fail-closed SHA-256 and size verification against data/manifest.json."""
    if not MANIFEST_PATH.exists():
        print(f"ERROR: Missing {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        print("ERROR: Manifest missing valid 'files' mapping", file=sys.stderr)
        return 1

    actual_keys = set(files.keys())
    if actual_keys != EXPECTED_MANIFEST_FILES:
        missing = sorted(EXPECTED_MANIFEST_FILES - actual_keys)
        extra = sorted(actual_keys - EXPECTED_MANIFEST_FILES)
        print(
            f"ERROR: Manifest file set must exactly match {sorted(EXPECTED_MANIFEST_FILES)} "
            f"(missing={missing}, unexpected={extra})",
            file=sys.stderr,
        )
        return 1

    for rel in sorted(EXPECTED_MANIFEST_FILES):
        meta = files[rel]
        if not isinstance(meta, dict):
            print(f"ERROR: Invalid manifest entry for {rel}", file=sys.stderr)
            return 1
        expected_bytes = meta.get("bytes")
        expected_sha = meta.get("sha256")
        if not isinstance(expected_bytes, int) or expected_bytes <= 0 or not isinstance(expected_sha, str) or len(expected_sha) != 64:
            print(f"ERROR: Malformed bytes/sha256 pin for {rel}", file=sys.stderr)
            return 1

        is_required = rel in REQUIRED_COMMITTED_FILES
        if is_required and meta.get("committed") is not True:
            print(f"ERROR: Required file {rel} must have committed=true in manifest", file=sys.stderr)
            return 1
        if not is_required and meta.get("committed") is not False:
            print(f"ERROR: Optional large binary {rel} must have committed=false in manifest", file=sys.stderr)
            return 1

        p = REPO_ROOT / rel
        if not p.exists():
            if is_required or require_full:
                print(f"ERROR: Missing required file {rel}", file=sys.stderr)
                return 1
            print(f"  NOTE {rel}: optional large benchmark binary not present locally (run: python3 scripts/fetch_data.py)")
            continue
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        if actual_bytes != expected_bytes or actual_sha != expected_sha:
            print(
                f"ERROR: Integrity mismatch for {rel}: expected {expected_sha} ({expected_bytes} B), "
                f"got {actual_sha} ({actual_bytes} B)",
                file=sys.stderr,
            )
            return 1
        print(f"  OK {rel}: {actual_bytes:,} B sha256={actual_sha[:12]}...")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch, build, and verify Low Carbon London smart-meter panel binaries.")
    ap.add_argument("--verify", action="store_true", help="Read-only exact-set SHA-256 verification against data/manifest.json")
    ap.add_argument("--full", action="store_true", help="Ensure full 32.8M-row panel binary is built and verified (fails --verify if absent)")
    ap.add_argument("--sample-only", action="store_true", help="Build only the committed sample binary (preserves full-panel pin)")
    ap.add_argument("--repin", action="store_true", help="Explicitly allow updating data/manifest.json pins after rebuild")
    args = ap.parse_args()
    if args.full and args.sample_only:
        ap.error("--full and --sample-only are mutually exclusive")
    if args.verify:
        return verify_manifest(require_full=args.full)
    fetch_and_build(build_full=not args.sample_only, repin=args.repin)
    return verify_manifest(require_full=not args.sample_only)


if __name__ == "__main__":
    raise SystemExit(main())
