# smartmeter-silicon

![smartmeter-silicon header](assets/header.jpg)

**Household Dynamic Electricity Pricing Elasticity & Demand-Response Panel Engine — Streaming Two-Way Fixed-Effects (Household FE + Half-Hour Time FE) DiD, Exact Household-Clustered Liang-Zeger CR1 Sandwich Standard Errors, 48-Slot Diurnal Profiles, and Rademacher Wild Cluster Bootstrap in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/smartmeter_arm64` is a **33,149-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64+NEON instruction words in Python ([`silicon/build_smartmeter.py`](silicon/build_smartmeter.py)): **zero `clang`, zero `as`, zero `ld`, zero `codesign`, and zero `libc`/`libm` imports** (direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`).

On a single core of **Apple M5**, `dist/smartmeter_arm64` estimates the full econometric pipeline — exact Two-Way Fixed-Effects demeaning (`G = 1,100` household FEs + `T = 35,088` half-hour time FEs across 2012–2013), $K=5$ TWFE-DiD models on both $\ln(\text{kWh} + c)$ and level $\text{kWh/hh}$, continuous $\ln(P_{it})$ elasticity, exact Liang-Zeger household-clustered CR1 sandwich covariances, a 48-slot diurnal response profile with clustered SEs, and **`B = 1,000` FWL-projected Rademacher Restricted Wild Cluster Bootstrap draws** across 10 hypotheses — over **`32,803,374` real UK Power Networks smart-meter readings** in:
- **`121.47 ms`** (**`270.1M` half-hour readings/sec**) — **`1.18×`** faster than matched NEON-C (`clang -O3 -mcpu=native`, `142.85 ms`), **`1.67×`** faster than matched Scalar-C (`clang -O3 -fno-tree-vectorize`, `202.91 ms`), and **`20.21×`** faster than the single-threaded NumPy reference oracle (`2,454.97 ms`).
- **Class A FP64 Parity** across all `368` output metrics (betas, CR1 SEs, $t$-statistics, $5 \times 5$ covariances, 48-slot diurnal profiles, and all 10 WCB $p$-values): max absolute error **`1.63e-12`** against the completely independent NumPy oracle (**`0.0`** max difference on all 10 WCB $p$-values) and **`5.33e-15`** against matched NEON-C.

![smartmeter-silicon benchmark and demand-response dashboard](assets/smartmeter_benchmark.png)

---

## 1. Real Primary-Source Data & Identification Disclosure

All inputs are built deterministically from official **UK Power Networks — Low Carbon London** open data hosted on the [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households) (Open Government Licence / CC-BY 4.0) and SHA-256 pinned in [`data/manifest.json`](data/manifest.json) (verified read-only via `python3 scripts/fetch_data.py --verify`):

1. **Official 2013 Half-Hourly Dynamic Tariff Schedule (`Tariffs.xlsx` -> [`data/tariffs_2013.csv`](data/tariffs_2013.csv)):**
   - Exact `17,520` half-hours (`365 × 48`) of the 2013 Low Carbon London dynamic Time-of-Use (`dToU`) tariff:
     - **High (`67.20 p/kWh`):** `788` half-hours (peaking at `34` events per slot during `17:00–22:30` evening peak).
     - **Normal (`11.76 p/kWh`):** `15,072` half-hours.
     - **Low (`3.99 p/kWh`):** `1,660` half-hours (concentrated overnight/midday).
   - Control cohort (**Standard `Std` flat tariff**): **`14.228 p/kWh`** throughout 2012 and 2013. Both groups faced the flat `14.228 p/kWh` tariff during the **2012 pre-period** (`17,568` half-hours, leap year).
2. **Real Half-Hourly Smart-Meter Readings (`Partitioned LCL Data.zip`, 36 official UKPN partitions):**
   - **Full Benchmark Panel (`data/lcl_panel_full.bin`, gitignored `250.7 MiB`, rebuilt via `python3 scripts/fetch_data.py`):** Built deterministically from `18` `Std` partitions (`LCL-June2015v2_0..17.csv`) + `18` `ToU` partitions (`LCL-June2015v2_135..152.csv`). Retains all households observed in both 2012 and 2013 (`>= 48` readings per year): **`G = 1,100` real London households** (`581` dToU, `519` Std), **`T = 35,088` half-hours**, **`N = 32,803,374` valid readings** (`1.45%` exact zeros, mean `0.19957 kWh/hh`, `R = 6,038` contiguous household-time runs, `85.0%` panel density).
   - **Committed Reproducible Subset ([`data/lcl_sample.bin`](data/lcl_sample.bin), `7.75 MiB`):** Deterministic `32`-household (`16` ToU + `16` Std) real UKPN subset from partitions `0` and `135` (`N = 971,298` readings, `R = 168` runs), enabling offline verification via `bash scripts/verify.sh`.

> **CRITICAL IDENTIFICATION NOTE (Opt-In Recruitment -> TWFE-DiD, NOT a Blind RCT):**
> Low Carbon London `dToU` tariff enrollment was **opt-in / recruited**—participating households volunteered for the dynamic tariff trial and received an In-Home Display (IHD) plus day-ahead price alerts (Schofield et al., 2014, *Residential Consumer Responsiveness to Time-Varying Pricing*, Imperial College London / UKPN Report A3). It was **not** a blind randomized controlled trial. Simple cross-sectional comparisons between `ToU` and `Std` households are confounded by selection on baseline load, household composition, and environmental preferences. We therefore use **2012** (when both cohorts faced the same flat `14.228 p/kWh` tariff) as the pre-treatment baseline in a **Two-Way Fixed-Effects Difference-in-Differences (TWFE-DiD)** design with household fixed effects $\alpha_i$ and `35,088` half-hour time fixed effects $\lambda_t$, and explicitly report **2012 calendar-matched pre-trend placebo tests** alongside both level ($\text{kWh/hh}$) and log ($\ln(\text{kWh}+c)$) specifications.

---

## 2. Econometric & Mathematical Specification

### 2.1 Exact Two-Way Fixed-Effects Demeaning (Run-MAP)
For an unbalanced panel of observations $(i, t) \in \Omega$ with $G$ households and $T$ half-hours, we absorb household fixed effects $\alpha_i$ and half-hour time fixed effects $\lambda_t$ simultaneously across $C = 8$ variables ($y_{\log} = \ln(\text{kWh}_{it} + c)$, $y_{\text{kwh}} = \text{kWh}_{it}$, and 6 treatment regressors $x_{it}^{(k)} = \text{ToU}_i \cdot z_t^{(k)}$) by solving the exact Frisch-Waugh-Lovell normal equations:

$$n_i \hat{a}_i + \sum_{t \in \Omega_i} \hat{b}_t = S_i(v), \qquad m_t \hat{b}_t + \sum_{i \in \Omega_t} \hat{a}_i = R_t(v)$$

Exploiting the contiguous time-run structure of smart-meter panels ($R = 6,038$ runs vs $N = 32.8\text{M}$ rows — `5.49` runs/household), **Run-MAP** computes $\sum_{i \in \Omega_t} a_i$ via an $O(R + T)$ difference array and $\sum_{t \in \Omega_i} b_t$ via an $O(R + T)$ prefix sum of $b$, converging across all 8 columns simultaneously in 25 iterations to exact IEEE-754 machine precision (`max |Δa| = 1.39e-17` on the 32.8M-row panel).

### 2.2 Estimated Models
1. **Model 1a & 1b — TWFE-DiD Tariff-Signal Model ($K = 5$, estimated on both $y_{\log} = \ln(\text{kWh}_{it} + 0.01)$ and $y_{\text{kwh}} = \text{kWh}_{it}$):**
   $$y_{it} = \alpha_i + \lambda_t + \beta_0 (\text{ToU}_i \cdot \mathbb{1}_{2013\text{ High}}) + \beta_1 (\text{ToU}_i \cdot \mathbb{1}_{2013\text{ Norm}}) + \beta_2 (\text{ToU}_i \cdot \mathbb{1}_{2013\text{ Low}}) + \beta_3 (\text{ToU}_i \cdot \mathbb{1}_{2012\text{ PlcHi}}) + \beta_4 (\text{ToU}_i \cdot \mathbb{1}_{2012\text{ PlcLo}}) + \varepsilon_{it}$$
   The omitted reference category is non-placebo 2012 half-hours. Primary causal contrasts are **High vs Normal** ($\Delta_{\text{Hi}} = \beta_0 - \beta_1$) and **Low vs Normal** ($\Delta_{\text{Lo}} = \beta_2 - \beta_1$); **2012 Placebo High** ($\beta_3$) and **2012 Placebo Low** ($\beta_4$) map the exact 2013 event dates and half-hours onto 2012 as pre-trend falsification tests.
2. **Model 2 — Continuous Log-Price Elasticity TWFE ($K = 1$):**
   $$y_{it} = \alpha_i + \lambda_t + \eta \cdot \ln(P_{it}) + \varepsilon_{it}$$
   estimated on both $\ln(\text{kWh}_{it} + 0.01)$ ($\hat{\eta}_{\log}$) and level $\text{kWh}_{it}$ ($\hat{\eta}_{\text{kwh}}$).
3. **Model 3 — 48-Slot Diurnal Peak/Off-Peak Heterogeneous Response:**
   For each half-hour-of-day $h \in \{0, \dots, 47\}$ (`00:00`–`23:30`), we estimate the TWFE-demeaned price response $\hat{\eta}_{\log}(h)$ and $\hat{\eta}_{\text{kwh}}(h)$ with household-clustered CR1 standard errors $\text{SE}_{\text{CR1}}(\hat{\eta}(h))$ (`G/(G-1)` finite-cluster correction).

### 2.3 Exact Liang-Zeger CR1 Sandwich SEs & Restricted Wild Cluster Bootstrap (`B = 1,000`)
Using per-household sufficient statistics $G_i = \tilde{X}_i^\top \tilde{X}_i \in \mathbb{R}^{K \times K}$ (computed in exact $O(T + R)$ via $Q_g$ prefix sums) and $h_i = \tilde{X}_i^\top \tilde{y}_i \in \mathbb{R}^K$, household cluster scores satisfy $s_i = h_i - G_i \hat{\beta}$, giving exact Liang-Zeger CR1 covariance:

$$\hat{V}_{\text{CR1}} = \frac{G}{G - 1} \frac{N - 1}{N - G - T_{\text{active}} - K + 1} (\tilde{X}^\top \tilde{X})^{-1} \left(\sum_{i=0}^{G-1} s_i s_i^\top\right) (\tilde{X}^\top \tilde{X})^{-1}$$

For every hypothesis $H_0: c^\top \beta = 0$, we implement the exact FWL-projected **Restricted Rademacher Wild Cluster Bootstrap** (Cameron, Gelbach & Miller 2008; Roodman et al. 2019 `boottest`) using deterministic SplitMix64 cluster weights $w_i^{(b)} \in \{-1, +1\}$ for $b = 1, \dots, 1000$:

$$\hat{\beta}_0 = \hat{\beta} - q \frac{c^\top \hat{\beta}}{c^\top q}, \quad s_{0,i} = h_i - G_i \hat{\beta}_0, \quad \Delta\hat{\beta}^{*(b)} = (\tilde{X}^\top \tilde{X})^{-1} \sum_{i=0}^{G-1} w_i^{(b)} s_{0,i}, \quad q^\top s_i^{*(b)} = w_i^{(b)} (q^\top s_{0,i}) - (G_i q)^\top \Delta\hat{\beta}^{*(b)}$$

yielding exact studentized two-sided bootstrap $p$-values $p_{\text{WCR}} = \frac{1}{B} \sum_{b=1}^{B} \mathbb{1}\{|t^{*(b)}| \ge |t_{\text{obs}}|\}$ without re-streaming the 32.8M rows.

---

## 3. Empirical Findings (32,803,374 Real London Smart-Meter Readings, 2012–2013)

### 3.1 Main TWFE-DiD Estimates & 2012 Pre-Trend Placebos (`G = 1,100` Households, `T = 35,088` Half-Hours)

| Contrast / Estimator | Level `kWh/hh` Est. | CR1 SE | $t$-stat | WCB $p$ | `%` of Mean (`0.1996 kWh`) | `ln(kWh + 0.01)` Est. | CR1 SE | $t$-stat | WCB $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2013 High − Normal (`67.20p` vs `11.76p`)** | **`-0.01179`** | `0.00267` | **`-4.42`** | **`0.000`** | **`-5.91%`** | **`-0.02954`** | `0.00686` | **`-4.31`** | **`0.000`** |
| **2013 Low − Normal (`3.99p` vs `11.76p`)** | **`+0.00852`** | `0.00193` | **`+4.43`** | **`0.000`** | **`+4.27%`** | **`+0.02464`** | `0.00554` | **`+4.45`** | **`0.000`** |
| **2012 Placebo High (Pre-Period Flat)** | `-0.00023` | `0.00274` | `-0.08` | `0.920` | `-0.11%` | `+0.01648` | `0.00701` | `+2.35` | `0.017` |
| **2012 Placebo Low (Pre-Period Flat)** | `-0.00268` | `0.00201` | `-1.33` | `0.186` | `-1.34%` | `-0.00033` | `0.00593` | `-0.06` | `0.959` |
| **Continuous `ln(P)` Elasticity ($\hat{\eta}$)** | **`-0.00513`** | `0.00135` | **`-3.81`** | **`0.000`** | **`-2.57%` / log-pt** | **`-0.01270`** | `0.00475` | **`-2.67`** | **`0.005`** |

- **Peak-Price Demand Reduction:** Under the `67.20 p/kWh` High tariff (+471% above Normal `11.76 p/kWh`), dToU households cut half-hourly consumption by **`-11.79 Wh/hh`** (**`-5.91%`** of mean load, $t = -4.42$, WCB $p = 0.000$), corresponding to an implied log-response of `-0.02954` (peak arc elasticity **`-0.0169`** in $\ln(\text{kWh}+0.01)$).
- **Off-Peak Low-Tariff Load Shifting:** Under the `3.99 p/kWh` Low tariff (-66% below Normal), dToU households increased consumption by **`+8.52 Wh/hh`** (**`+4.27%`** of mean load, $t = +4.43$, WCB $p = 0.000$; implied off-peak arc elasticity **`-0.0228`**).
- **Diurnal Peak/Off-Peak Heterogeneity (Model 3):** Demand responsiveness is near zero overnight (`02:00–06:30`, `η_kwh ∈ [-1.2, +4.4] Wh/hh`, statistically indistinguishable from zero) and peaks during morning/midday active hours (`09:00`: **`-11.69 Wh/hh`**, `SE = 3.02 Wh`) and the **evening peak window (`17:30–21:30`)** (`19:00`: **`-11.30 Wh/hh`**, `SE = 2.89 Wh`, when baseline household load peaks at `297.8 Wh/hh`).
- **Pre-Trend Placebo & Zero-Consumption Sensitivity Diagnostic (Chen & Roth 2024):**
  In level `kWh/hh`, both 2012 pre-trend placebos are cleanly null (`Placebo High = -0.00023 kWh/hh`, $t = -0.08$, WCB $p = 0.920$; `Placebo Low = -0.00268`, $t = -1.33$, WCB $p = 0.186$). In $\ln(\text{kWh} + c)$, however, `2012 Placebo High` is `+0.0165` ($t = +2.35$, $p = 0.017$) at $c = 0.01$ because `1.45%` of readings are exact zeros and small-load tails differ slightly between opt-in `ToU` and `Std` households. Sweeping $c \in \{0.001, 0.01, 0.05, 0.10\}$ confirms the mechanism:

| Offset $c$ (`kWh/hh`) | `2013 High - Normal` | CR1 SE | WCB $p$ | `2013 Low - Normal` | CR1 SE | WCB $p$ | `2012 Placebo High` | $t$-stat | WCB $p$ | Continuous $\hat{\eta}_{\log}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.001`** | `-0.03221` | `0.00796` | `0.000` | `+0.02613` | `0.00667` | `0.000` | `+0.02077` | `+2.55` | `0.013` | `-0.01337` |
| **`0.010`** | `-0.02954` | `0.00686` | `0.000` | `+0.02464` | `0.00554` | `0.000` | `+0.01648` | `+2.35` | `0.017` | `-0.01270` |
| **`0.050`** | `-0.02496` | `0.00535` | `0.000` | `+0.02103` | `0.00424` | `0.000` | `+0.01041` | `+1.89` | `0.062` | `-0.01135` |
| **`0.100`** | `-0.02165` | `0.00449` | `0.000` | `+0.01814` | `0.00351` | `0.000` | `+0.00721` | `+1.55` | `0.124` | `-0.01005` |

---

## 4. Matched Benchmarks & FP64 Parity Audit (Apple M5)

Interleaved `15`-repetition native benchmark (`3` warmups, rotating `[ARM64+NEON, NEON-C, Scalar-C]` every rep) + single-threaded NumPy Oracle (`OPENBLAS_NUM_THREADS=1`). Full receipts in [`data/benchmark_results.json`](data/benchmark_results.json).

### Full Real Panel (`G = 1,100`, `T = 35,088`, `N = 32,803,374` Readings, `B = 1,000` WCB Draws)

| Engine | Compiler / Flags | Live `CNTFRQ_EL0` | Median Compute | Throughput | Speedup vs ARM64 | Max Abs Err vs Oracle | WCB $p$ Max Err | Parity Class |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/smartmeter_arm64`** | Raw Python AArch64+NEON (`33,149 B`) | `24 MHz` | **`121.47 ms`** | **`270.1M obs/s`** | **`1.00×`** | **`1.63e-12`** | **`0.0`** | **A** |
| `build/smartmeter_c_simd` | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `1,000 MHz` | `142.85 ms` | `229.6M obs/s` | `1.18×` slower | `1.63e-12` | `0.0` | **A** |
| `build/smartmeter_c` | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize` | `1,000 MHz` | `202.91 ms` | `161.7M obs/s` | `1.67×` slower | `1.63e-12` | `0.0` | **A** |
| Python NumPy Oracle | `numpy 2.5.5` (direct `X5.T @ X5`) | wall `ns` | `2,454.97 ms` | `13.4M obs/s` | `20.21×` slower | reference | reference | — |

### Committed Sample Panel (`G = 32`, `T = 35,088`, `N = 971,298` Readings, `B = 1,000` WCB Draws)

| Engine | Live `CNTFRQ_EL0` | Median Compute | Throughput | Speedup vs ARM64 | Max Abs Err vs Oracle | WCB $p$ Max Err | Parity Class |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/smartmeter_arm64`** | `24 MHz` | `11.55 ms` | `84.1M obs/s` | `1.00×` | `7.37e-12` | `0.0` | **A** |
| `build/smartmeter_c_simd` | `1,000 MHz` | **`8.88 ms`** | **`109.3M obs/s`** | **`0.77×` (NEON-C wins)** | `7.37e-12` | `0.0` | **A** |
| `build/smartmeter_c` | `1,000 MHz` | `12.14 ms` | `80.0M obs/s` | `1.05×` slower | `7.37e-12` | `0.0` | **A** |
| Python NumPy Oracle | wall `ns` | `131.22 ms` | `7.4M obs/s` | `11.36×` slower | reference | reference | — |

> **Hardware Counter Verification:** On Apple M5 / macOS 27, binaries built with `LC_BUILD_VERSION` macOS 14.0 (`dist/smartmeter_arm64`) observe `CNTFRQ_EL0 = 24,000,000 Hz`, while binaries linked against the native macOS SDK (`build/smartmeter_c*`) observe `CNTFRQ_EL0 = 1,000,000,000 Hz`. Every binary reads its own live `CNTFRQ_EL0` and converts ticks with overflow-safe `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`, matching external wall-clock measurements (`150.0 ms` wall = `121.5 ms` compute + `~28.5 ms` reading `262.9 MB` into private anonymous RAM).

---

## 5. ARM64+NEON Microarchitecture & Security Hardening

- **Binary Footprint:** `33,149 B` total (`12,144 B` `__text` = `3,036` instructions, `624 B` `__const`, SHA-256 `1e577e6eea7e12bffe23b181a3195e2199b42379215388b3e69e069d126b5bfd`), **`237` genuine NEON `.2d` opcodes** + **`104` NEON `.16b` opcodes**, zero undefined symbols (`nm -u` empty), valid ad-hoc `codesign -vvv`.
- **Estrin Parallel NEON `.2d` Natural Log + Zero-Spill Pass 2:**
  - Pass 1 keeps all 20 IEEE-754 log & validation constants permanently resident in `v8..v27` and evaluates the degree-17 $\ln((1+u)/(1-u))$ minimax-grade polynomial via **Estrin's 3-level parallel tree** (cutting FMA critical-path latency from 32 cycles to 12 cycles with `< 5e-16` max error vs `math.log`).
  - Pass 2 pins all 13 household cross-product accumulators permanently in `v16..v28` and streams `Q_g` through independent `v2..v7` lanes with **zero register spills**.
- **Hardened Security & Deterministic Exit Codes (Verified by Adversarial Suite):**
  - **Private Input Copy (Zero Mutable `mmap` TOCTOU):** Reads the entire regular input file (`fstat64` `S_ISREG` verified) into private anonymous RAM (`MAP_PRIVATE | MAP_ANON`) before validation and computation.
  - **Zero-TOCTOU Output Aliasing Guard:** Opens `argv[2]` with `O_WRONLY | O_CREAT` (**without** `O_TRUNC`), checks `(st_dev, st_ino)` via `fstat64` against the open input file's `(st_dev, st_ino)` (closing untouched and exiting `4` on direct path, symlink, or hardlink aliases), and only then calls `ftruncate(fd, 0)` + partial-write-safe `write()`.
  - **Strict `0x7FF` Finiteness Guard:** Rejects `NaN`, `+Inf`, `-Inf`, negative `kWh`, and non-positive `c` on inputs AND validates all `368` FP64 output words before writing.
  - **Exact Exit Codes:** `0` success, `1` usage (`argc != 3`), `2` input open/stat/read error, `3` header/bounds/enum/run/singularity error, `4` output open or input==output alias error, `5` `ftruncate`/write error, `6` anon `mmap` error, `7` FP64 finiteness or domain violation.

---

## 6. Scope, Limitations & Where We Lose

1. **Opt-In Recruitment & External Validity (Not a Blind RCT):** Because Low Carbon London `dToU` participants volunteered and received In-Home Displays plus day-ahead alerts, estimated elasticities represent a **Treatment-on-the-Treated (ToT) response among opt-in alerted households** rather than the population-average response to mandatory dynamic pricing without alerts. As shown in Section 3.1, level `kWh/hh` passes both 2012 pre-trend placebos cleanly ($p = 0.920$ and $p = 0.186$), whereas $\ln(\text{kWh} + 0.01)$ flags a small pre-trend imbalance (`+0.0165`, $p = 0.017$) driven by low-consumption tails.
2. **Zero-Consumption Half-Hours & Functional-Form Sensitivity:** `1.45%` of readings are exact `0.000 kWh/hh`. Any additive log transform $\ln(\text{kWh} + c)$ depends on $c$ (Chen & Roth 2024); we therefore report level `kWh/hh` as our primary clean specification alongside a 4-point sensitivity sweep across $c \in \{0.001, 0.01, 0.05, 0.10\}$.
3. **FWL-Projected Wild Cluster Bootstrap & Serial Correlation:** Our `B = 1,000` Restricted Wild Cluster Bootstrap operates on the FWL-projected two-way demeaned panel (matching Roodman et al. 2019 `boottest` FWL mode), preserving exact household-cluster autocorrelation across all 35,088 half-hours within each household while assuming independence across households (no cross-household spatial clustering beyond common half-hour time FEs $\lambda_t$).
4. **No Inter-Temporal Load-Shifting / Substitution Cross-Elasticities:** Model 1 and Model 3 measure contemporaneous same-half-hour price responses rather than an explicit cross-hour elasticity matrix linking pre-cooling or post-event rebound hours to adjacent High/Low tariff announcements.
5. **Memory-Bandwidth Ceiling & Where We Lose:**
   - **Small-Panel Fixed Overhead (`sample_971k`):** On the 971K-row sample (`G = 32`, `T = 35,088`), `dist/smartmeter_arm64` runs in `11.55 ms` vs **`8.88 ms`** for `clang -O3` NEON-C (`0.77×`). Because `T = 35,088` is fixed while `N` drops 34×, the scalar `O(T)` `P_QQ` prefix-sum builder (`2 × 15 × 35,088` elements) takes ~`3 ms` unvectorized in raw ARM64 whereas `clang -O3` auto-vectorizes it. Once `N` scales to multi-million-row panels (`32.8M` rows), streaming Pass 1 + Pass 2 dominate and raw ARM64+NEON pulls ahead by **`1.18×`** (`121.47 ms` vs `142.85 ms`).
   - **Memory-Bandwidth Bound & Single-Core Execution:** Pass 1 + Pass 2 stream `~1.05 GB` of DRAM (`kwh` read + `y_log` write + `y_log` read + `kwh` read), plus `~28 ms` private input copy outside the timed region. Multi-threaded C/Rust/DuckDB across Apple M5's P-cores would saturate unified memory bandwidth even faster, and general-purpose econometric packages (`pyfixest`, `fixest`, `reghdfe`) support arbitrary multi-way FEs, IV/2SLS, and Poisson PPML that a fixed-schema raw Mach-O binary does not.
   - **Portability:** `dist/smartmeter_arm64` targets macOS Apple Silicon (`arm64` XNU) only. On Linux/x86-64/Windows, compile the portable `#if defined(__aarch64__)`-guarded C baselines in `baselines/c/` or run `baselines/python/oracle_smartmeter.py`.

---

## 7. Quick Start & Verification

```bash
# 1. Run all 6 local verification gates (pinned data, build, binary hygiene, parity, lint, receipts)
bash scripts/verify.sh

# 2. (Optional) Download & rebuild the full 32.8M-row panel from London Datastore (~16s)
python3 scripts/fetch_data.py

# 3. Re-run interleaved benchmarks & regenerate dashboard + header
python3 scripts/benchmark.py
python3 scripts/plot_benchmark.py
```

## License

MIT License — see [`LICENSE`](LICENSE). Data provenance: UK Power Networks / London Datastore (Open Government Licence / CC-BY 4.0).
