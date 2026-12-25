# smartmeter-silicon

![smartmeter-silicon header](assets/header.jpg)

**Household Dynamic Electricity Pricing Elasticity & Demand-Response Panel Engine — Streaming Two-Way Fixed-Effects (Household FE + Half-Hour Time FE) DiD, Exact Household-Clustered Liang-Zeger CR1 Sandwich Standard Errors, 48-Slot Descriptive Diurnal Residual Decomposition, and FWL-Projected Rademacher Wild Cluster Bootstrap in Raw Apple Silicon ARM64+NEON Machine Code.**

`dist/smartmeter_arm64` is a **33,149-byte** standalone macOS ARM64 Mach-O executable emitted directly from raw 32-bit AArch64+NEON instruction words in Python ([`silicon/build_smartmeter.py`](silicon/build_smartmeter.py)): **zero `clang`, zero `as`, zero `ld`, zero `codesign`, and zero imported `libc`/`libm` symbols** (`nm -u` empty; direct XNU `svc #0x80` syscalls and inline SHA-256 `LC_CODE_SIGNATURE`, carrying only the standard macOS arm64 `LC_LOAD_DYLINKER` `/usr/lib/dyld` and `LC_LOAD_DYLIB` `/usr/lib/libSystem.B.dylib` load commands required by macOS dyld).

On a single core of **Apple M5 Max**, `dist/smartmeter_arm64` runs the full econometric pipeline — exact Two-Way Fixed-Effects demeaning (`G = 1,100` household FEs + `T = 35,088` half-hour time FEs across 2012–2013), $K=5$ TWFE-DiD models on both $\ln(\text{kWh} + c)$ and level $\text{kWh/hh}$, continuous $\ln(P_{it})$ elasticity, exact Liang-Zeger household-clustered CR1 sandwich covariances, a 48-slot descriptive diurnal residual decomposition with clustered SEs, and **`B = 1,000` FWL-projected Rademacher Restricted Wild Cluster Bootstrap draws** across 10 hypotheses — over **`32,803,374` real UK Power Networks smart-meter readings** in:
- **`94.65 ms`** compute (**`346.6M` half-hour readings/sec**; **`129.74 ms`** wall-clock including private input read and symmetric page pre-touch) — **`1.17×`** compute (**`1.12×`** wall) faster than the original published 2-wide NEON-C baseline (`clang -O3 -mcpu=native`, `110.86 ms` compute / `145.69 ms` wall; **reclassified to parity — `1.044×` compute / `0.990×` wall on committed `971k` sample — after matching ASM's 4-wide Stage 1 + Stage 3 unroll with `restrict`**, now shipped in [`baselines/c/smartmeter_c_simd.c`](baselines/c/smartmeter_c_simd.c); see Fair-C Re-Audit below), **`1.52×`** compute (**`1.38×`** wall) faster than 100% matched Scalar-C (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native`, `144.20 ms` compute / `179.20 ms` wall), and **`21.35×`** faster than the single-threaded NumPy reference oracle (`2,020.97 ms`).
- **Class A FP64 Parity** across all `367` compared FP64 output metrics (`+ 1` reserved zero slot = `368` FP64 words): max absolute error **`1.63e-12`** against the NumPy reference oracle (**`0.0`** max difference on all 10 WCB $p$-values), **`6.22e-15`** against matched NEON-C, and **`1.33e-14`** against matched Scalar-C.

![smartmeter-silicon benchmark and demand-response dashboard](assets/smartmeter_benchmark.png)

---

## 1. Real Primary-Source Data & Identification Disclosure

All inputs are built deterministically from official **UK Power Networks — Low Carbon London** open data hosted on the [London Datastore](https://data.london.gov.uk/dataset/smartmeter-energy-use-data-in-london-households) (**Creative Commons Attribution (CC-BY)**) and SHA-256 pinned in [`data/manifest.json`](data/manifest.json) (exact-set fail-closed verification via `python3 scripts/fetch_data.py --verify`; rebuilds compare against committed pins and only update pins behind an explicit `--repin` flag):

1. **Official 2013 Half-Hourly Dynamic Tariff Schedule (`Tariffs.xlsx` -> [`data/tariffs_2013.csv`](data/tariffs_2013.csv)):**
   - Exact `17,520` half-hours (`365 × 48`) of the 2013 Low Carbon London dynamic Time-of-Use (`dToU`) tariff:
     - **High (`67.20 p/kWh`):** `788` half-hours (peaking at `34` events per slot during `17:00–22:30` evening peak).
     - **Normal (`11.76 p/kWh`):** `15,072` half-hours.
     - **Low (`3.99 p/kWh`):** `1,660` half-hours (concentrated overnight/midday).
   - Control cohort (**Standard `Std` flat tariff**): **`14.228 p/kWh`** throughout 2012 and 2013. Both groups faced the flat `14.228 p/kWh` tariff during the **2012 pre-period** (`17,568` half-hours, leap year).
2. **Real Half-Hourly Smart-Meter Readings (`Partitioned LCL Data.zip`, 36 official UKPN partitions):**
   - **Full Benchmark Panel (`data/lcl_panel_full.bin`, gitignored `250.7 MiB`, rebuilt via `python3 scripts/fetch_data.py --full`):** Built deterministically from `18` `Std` partitions (`LCL-June2015v2_0..17.csv`) + `18` `ToU` partitions (`LCL-June2015v2_135..152.csv`). Retains all households observed in both 2012 and 2013 (`>= 48` readings per year): **`G = 1,100` real London households** (`581` dToU, `519` Std), **`T = 35,088` half-hours**, **`N = 32,803,374` valid readings** (`1.45%` exact zeros, mean `0.19957 kWh/hh`, `R = 6,038` contiguous household-time runs, `85.0%` panel density).
   - **Committed Reproducible Subset ([`data/lcl_sample.bin`](data/lcl_sample.bin), `7.75 MiB`):** Deterministic `32`-household (`16` ToU + `16` Std) real UKPN subset from partitions `0` and `135` (`N = 971,298` readings, `R = 168` runs), enabling offline verification via `bash scripts/verify.sh`.

> **CRITICAL IDENTIFICATION NOTE (Opt-In Recruitment -> TWFE-DiD Associations, NOT a Blind RCT):**
> Low Carbon London `dToU` tariff enrollment was **opt-in / recruited**—participating households volunteered for the dynamic tariff trial and received an In-Home Display (IHD) plus day-ahead price alerts (Schofield et al., 2014, *Residential Consumer Responsiveness to Time-Varying Pricing*, Imperial College London / UKPN Report A3). It was **not** a blind randomized controlled trial. Simple cross-sectional comparisons between `ToU` and `Std` households are confounded by selection on baseline load, household composition, and environmental preferences. We therefore use **2012** as the pre-treatment baseline in a **Two-Way Fixed-Effects Difference-in-Differences (TWFE-DiD)** design with household fixed effects $\alpha_i$ and `35,088` half-hour time fixed effects $\lambda_t$, report the **2013 Normal** coefficient alongside **High − Normal** and **Low − Normal** (noting that High − Normal cancels the common 2012 pre-period reference), and report **2012 calendar-matched pre-trend placebos**. Because 2012 was a leap year, calendar-date (`month, day, half-hour`) placebo matching shifts weekday/weekend status on **`302 / 788`** High slots and **`416 / 1,660`** Low slots; insignificant level placebos are a useful diagnostic but cannot establish causal Treatment-on-the-Treated (ToT) effects or causal load shifting on their own.

---

## 2. Econometric & Mathematical Specification

### 2.1 Exact Two-Way Fixed-Effects Demeaning (Run-MAP)
For an unbalanced panel of observations $(i, t) \in \Omega$ with $G$ households and $T$ half-hours, we absorb household fixed effects $\alpha_i$ and half-hour time fixed effects $\lambda_t$ simultaneously across $C = 8$ variables ($y_{\log} = \ln(\text{kWh}_{it} + c)$, $y_{\text{kwh}} = \text{kWh}_{it}$, and 6 treatment regressors $x_{it}^{(k)} = \text{ToU}_i \cdot z_t^{(k)}$) by solving the exact Frisch-Waugh-Lovell normal equations:

$$n_i \hat{a}_i + \sum_{t \in \Omega_i} \hat{b}_t = S_i(v), \qquad m_t \hat{b}_t + \sum_{i \in \Omega_t} \hat{a}_i = R_t(v)$$

Exploiting the contiguous time-run structure of smart-meter panels ($R = 6,038$ runs vs $N = 32.8\text{M}$ rows — `5.49` runs/household), **Run-MAP** computes $\sum_{i \in \Omega_t} a_i$ via an $O(R + T)$ difference array and $\sum_{t \in \Omega_i} b_t$ via an $O(R + T)$ prefix sum of $b$, converging across all 8 columns simultaneously in 25 iterations to exact IEEE-754 machine precision (`max |Δa| = 1.39e-17` on the 32.8M-row panel).

### 2.2 Estimated Models
1. **Model 1a & 1b — TWFE-DiD Tariff-Signal Model ($K = 5$, estimated on both $y_{\log} = \ln(\text{kWh}_{it} + 0.01)$ and $y_{\text{kwh}} = \text{kWh}_{it}$):**
   $$y_{it} = \alpha_i + \lambda_t + \beta_0 (\text{ToU}_i \cdot \mathbb{1}_{2013\text{ High}}) + \beta_1 (\text{ToU}_i \cdot \mathbb{1}_{2013\text{ Norm}}) + \beta_2 (\text{ToU}_i \cdot \mathbb{1}_{2013\text{ Low}}) + \beta_3 (\text{ToU}_i \cdot \mathbb{1}_{2012\text{ PlcHi}}) + \beta_4 (\text{ToU}_i \cdot \mathbb{1}_{2012\text{ PlcLo}}) + \varepsilon_{it}$$
   The omitted reference category is non-placebo 2012 half-hours. Primary within-2013 contrasts are **High − Normal** ($\Delta_{\text{Hi}} = \beta_0 - \beta_1$) and **Low − Normal** ($\Delta_{\text{Lo}} = \beta_2 - \beta_1$), both of which cancel the common 2012 pre-period reference; we also report **2013 Normal** ($\beta_1$) explicitly. **2012 Placebo High** ($\beta_3$) and **2012 Placebo Low** ($\beta_4$) map 2013 event calendar dates (`month, day, half-hour`) onto 2012 as pre-trend diagnostics.
2. **Model 2 — Continuous Log-Price Elasticity TWFE ($K = 1$):**
   $$y_{it} = \alpha_i + \lambda_t + \eta \cdot \ln(P_{it}) + \varepsilon_{it}$$
   estimated on both $\ln(\text{kWh}_{it} + 0.01)$ ($\hat{\eta}_{\log}$) and level $\text{kWh}_{it}$ ($\hat{\eta}_{\text{kwh}}$).
3. **Model 3 — Descriptive 48-Slot Diurnal Residual Decomposition (NOT a Slot-Interacted TWFE Model):**
   For each half-hour-of-day $h \in \{0, \dots, 47\}$ (`00:00`–`23:30`), we take the slot-wise ratio of globally two-way demeaned cross-products $\hat{\eta}(h) = (\sum_{i, t \in \mathcal{T}_h} \tilde{x}_{it} \tilde{y}_{it}) / (\sum_{i, t \in \mathcal{T}_h} \tilde{x}_{it}^2)$ with household-clustered CR1 standard errors (`G/(G-1)` finite-cluster correction), alongside the pooled sample-wide half-hourly mean load (pooling both cohorts and both years). Because $\tilde{x}_{it}$ and $\tilde{y}_{it}$ are demeaned globally rather than within each slot, Model 3 is a **descriptive slot-wise decomposition of globally demeaned residuals**, not a joint slot-interacted TWFE estimator (estimating independent slot-specific TWFE models on the 971K-row sample flips three slot signs and shifts `00:30` from `-0.00975` to `-0.02752`).

### 2.3 Exact Liang-Zeger CR1 Sandwich SEs & Projected Restricted Wild Cluster Bootstrap (`B = 1,000`)
Using per-household sufficient statistics $G_i = \tilde{X}_i^\top \tilde{X}_i \in \mathbb{R}^{K \times K}$ (computed in exact $O(T + R)$ via $Q_g$ prefix sums) and $h_i = \tilde{X}_i^\top \tilde{y}_i \in \mathbb{R}^K$, household cluster scores satisfy $s_i = h_i - G_i \hat{\beta}$, giving exact Liang-Zeger CR1 covariance:

$$\hat{V}_{\text{CR1}} = \frac{G}{G - 1} \frac{N - 1}{N - G - T_{\text{active}} - K + 1} (\tilde{X}^\top \tilde{X})^{-1} \left(\sum_{i=0}^{G-1} s_i s_i^\top\right) (\tilde{X}^\top \tilde{X})^{-1}$$

For every hypothesis $H_0: c^\top \beta = 0$, we compute a **projected Rademacher Restricted Wild Cluster Bootstrap** (Cameron, Gelbach & Miller 2008; Roodman et al. 2019) directly on the pre-projected FWL household sufficient statistics using deterministic SplitMix64 cluster weights $w_i^{(b)} \in \{-1, +1\}$ for $b = 1, \dots, 1000$:

$$\hat{\beta}_0 = \hat{\beta} - q \frac{c^\top \hat{\beta}}{c^\top q}, \quad s_{0,i} = h_i - G_i \hat{\beta}_0, \quad \Delta\hat{\beta}^{*(b)} = (\tilde{X}^\top \tilde{X})^{-1} \sum_{i=0}^{G-1} w_i^{(b)} s_{0,i}, \quad q^\top s_i^{*(b)} = w_i^{(b)} (q^\top s_{0,i}) - (G_i q)^\top \Delta\hat{\beta}^{*(b)}$$

yielding two-sided bootstrap $p$-values $p_{\text{WCR}} = \frac{1}{B} \sum_{b=1}^{B} \mathbb{1}\{|t^{*(b)}| \ge |t_{\text{obs}}|\}$ (reported as `<0.001` when `0 / 1,000` draws exceed $|t_{\text{obs}}|$) without re-streaming the 32.8M rows. **Qualification:** because the 35,088 half-hour time fixed effects $\lambda_t$ are not nested within household clusters, this projected score bootstrap does not re-demean $\lambda_t$ inside each household cluster draw; reabsorbing time FEs inside each draw produces a minor shift (for example, on the 971K-row sample the level High placebo $p$-value moves from `0.165` to `0.182`).

---

## 3. Empirical Findings (32,803,374 Real London Smart-Meter Readings, 2012–2013)

### 3.1 Main TWFE-DiD Estimates & 2012 Pre-Trend Placebos (`G = 1,100` Households, `T = 35,088` Half-Hours)

| Contrast / Estimator | Level `kWh/hh` Est. | CR1 SE | $t$-stat | WCB $p$ | `%` of Mean (`0.1996 kWh`) | `ln(kWh + 0.01)` Est. | CR1 SE | $t$-stat | WCB $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2013 High − Normal (`67.20p` vs `11.76p`)** | **`-0.01179`** | `0.00267` | **`-4.42`** | **`<0.001`** | **`-5.91%`** | **`-0.02954`** | `0.00686` | **`-4.31`** | **`<0.001`** |
| **2013 Low − Normal (`3.99p` vs `11.76p`)** | **`+0.00852`** | `0.00193` | **`+4.43`** | **`<0.001`** | **`+4.27%`** | **`+0.02464`** | `0.00554` | **`+4.45`** | **`<0.001`** |
| **2013 Normal vs 2012 Flat ($\beta_1$, `11.76p`)** | `-0.00538` | `0.00241` | `-2.23` | — | `-2.70%` | `-0.01672` | `0.01167` | `-1.43` | — |
| **2012 Placebo High (Pre-Period Flat)** | `-0.00023` | `0.00274` | `-0.08` | `0.920` | `-0.11%` | `+0.01648` | `0.00701` | `+2.35` | `0.017` |
| **2012 Placebo Low (Pre-Period Flat)** | `-0.00268` | `0.00201` | `-1.33` | `0.186` | `-1.34%` | `-0.00033` | `0.00593` | `-0.06` | `0.959` |
| **Continuous `ln(P)` Elasticity ($\hat{\eta}$)** | **`-0.00513`** | `0.00135` | **`-3.81`** | **`<0.001`** | **`-2.57%` / log-pt** | **`-0.01270`** | `0.00475` | **`-2.67`** | **`0.005`** |

- **Peak-Price Demand Association:** Under the `67.20 p/kWh` High tariff (+471% above Normal `11.76 p/kWh`), dToU households used **`-11.79 Wh/hh`** less relative to Normal (**`-5.91%`** of mean load, $t = -4.42$, WCB $p < 0.001$), corresponding to an implied log-response of `-0.02954` (implied peak arc elasticity **`-0.0169`** in $\ln(\text{kWh}+0.01)$). Note that the 2013 Normal-price coefficient itself is `-0.00538 kWh/hh` ($t = -2.23$; `-0.01672` in log, $t = -1.43$), reflecting baseline 2013 vs 2012 differences for opt-in ToU households that cancel out in the within-2013 High − Normal and Low − Normal contrasts.
- **Off-Peak Low-Tariff Association:** Under the `3.99 p/kWh` Low tariff (-66% below Normal), dToU consumption was **`+8.52 Wh/hh`** higher relative to Normal (**`+4.27%`** of mean load, $t = +4.43$, WCB $p < 0.001$; implied off-peak arc elasticity **`-0.0228`**).
- **Descriptive 48-Slot Diurnal Residual Decomposition (Model 3):** Residual slopes are near zero overnight (`02:00–06:30`, `η_kwh ∈ [-1.2, +4.4] Wh/hh`) and most negative during morning active hours (`09:00`: **`-11.69 Wh/hh`**, `SE = 3.02 Wh`) and the **evening peak window (`17:30–21:30`)** (`19:00`: **`-11.30 Wh/hh`**, `SE = 2.89 Wh`, when pooled mean household load peaks at `297.8 Wh/hh`). One anomalous boundary slot at **`00:00`** exhibits a positive (wrong-signed) residual slope of **`+16.37 Wh/hh`** (`SE = 8.08 Wh`, $t = +2.02$), underscoring why this slot-wise residual split is descriptive rather than a joint slot-interacted structural elasticity estimate.
- **Pre-Trend Placebo & Zero-Consumption Sensitivity Diagnostic (Chen & Roth 2024):**
  In level `kWh/hh`, both 2012 calendar-matched placebos are statistically indistinguishable from zero (`Placebo High = -0.00023 kWh/hh`, $t = -0.08$, WCB $p = 0.920$; `Placebo Low = -0.00268`, $t = -1.33$, WCB $p = 0.186$). In $\ln(\text{kWh} + c)$, however, `2012 Placebo High` is `+0.01648` ($t = +2.35$, WCB $p = 0.017$) at $c = 0.01$ and `+0.02077` ($p = 0.013$) at $c = 0.001$. Sweeping $c \in \{0.001, 0.01, 0.05, 0.10\}$ shows the log placebo attenuating monotonically toward zero as $c$ increases, a pattern **consistent with** (though not proving) sensitivity to the `1.45%` exact-zero and low-consumption tail:

| Offset $c$ (`kWh/hh`) | `2013 High - Normal` | CR1 SE | WCB $p$ | `2013 Low - Normal` | CR1 SE | WCB $p$ | `2012 Placebo High` | $t$-stat | WCB $p$ | Continuous $\hat{\eta}_{\log}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.001`** | `-0.03221` | `0.00796` | `<0.001` | `+0.02613` | `0.00667` | `<0.001` | `+0.02077` | `+2.55` | `0.013` | `-0.01337` |
| **`0.010`** | `-0.02954` | `0.00686` | `<0.001` | `+0.02464` | `0.00554` | `<0.001` | `+0.01648` | `+2.35` | `0.017` | `-0.01270` |
| **`0.050`** | `-0.02496` | `0.00535` | `<0.001` | `+0.02103` | `0.00424` | `<0.001` | `+0.01041` | `+1.89` | `0.062` | `-0.01135` |
| **`0.100`** | `-0.02165` | `0.00449` | `<0.001` | `+0.01814` | `0.00351` | `<0.001` | `+0.00721` | `+1.55` | `0.124` | `-0.01005` |

---

## 4. Matched Benchmarks & FP64 Parity Audit (Apple M5 Max)

Interleaved `15`-repetition native benchmark (`3` warmups, rotating `[ARM64+NEON, NEON-C, Scalar-C]` every rep) + single-threaded NumPy reference oracle (`OPENBLAS_NUM_THREADS=1`, `3` reps on `full_32m`, `5` reps on `sample_971k`). All three native engines implement the **exact same shared econometric algorithm** — identical inlined branchless `2^54` subnormal-safe Estrin log, identical `O(T)` hod folding, identical Run-MAP, identical `P_Q`/`P_QQ` Gram builder, and identical **symmetric 4 KiB-stride page pre-touching of scratch/output memory outside the timed compute window** (no `malloc`/`free` or first-touch page faults inside any engine's compute timer). The tables below preserve verbatim the original published Apple M5 Max receipt recorded in [`data/benchmark_results.json`](data/benchmark_results.json) (where `smartmeter_c_simd.c` ran 2-wide loops without `restrict`); see the **Fair-C Re-Audit** under [`Pure ARM64+NEON vs. Rust / C (LLVM)`](#pure-arm64neon-vs-rust--c-llvm-does-it-make-sense-here) for the updated 4-wide fair-C measurement (`RECLASSIFIED_PARITY`, `1.044×` compute / `0.990×` wall on M5 Max) and the upgraded in-tree `baselines/c/smartmeter_c_simd.c`.

### Full Real Panel (`G = 1,100`, `T = 35,088`, `N = 32,803,374` Readings, `B = 1,000` WCB Draws)

| Engine | Compiler / Flags | Live `CNTFRQ_EL0` | Median Compute | Throughput | Compute vs ARM64 | Median Wall | Wall vs ARM64 | Max Abs Err vs Oracle | WCB $p$ Max Err | Parity Class |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/smartmeter_arm64`** | Raw Python AArch64+NEON (`33,149 B`) | `24 MHz` | **`94.65 ms`** | **`346.6M obs/s`** | **`1.00×`** | **`129.74 ms`** | **`1.00×`** | **`1.63e-12`** | **`0.0`** | **A** |
| `build/smartmeter_c_simd` (orig 2-wide) | `clang -O3 -mcpu=native` (`<arm_neon.h>`) | `1,000 MHz` | `110.86 ms` | `295.9M obs/s` | `1.17×` slower | `145.69 ms` | `1.12×` slower | `1.63e-12` | `0.0` | **A** |
| `build/smartmeter_c` | `clang -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native` | `1,000 MHz` | `144.20 ms` | `227.5M obs/s` | `1.52×` slower | `179.20 ms` | `1.38×` slower | `1.63e-12` | `0.0` | **A** |
| Python NumPy Oracle | `numpy 2.5.5` (`3` reps, single-threaded) | wall `ns` | `2,020.97 ms` | `16.2M obs/s` | `21.35×` slower | — | — | reference | reference | — |

### Committed Sample Panel (`G = 32`, `T = 35,088`, `N = 971,298` Readings, `B = 1,000` WCB Draws)

| Engine | Live `CNTFRQ_EL0` | Median Compute | Throughput | Compute vs ARM64 | Median Wall | Wall vs ARM64 | Max Abs Err vs Oracle | WCB $p$ Max Err | Parity Class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`dist/smartmeter_arm64`** | `24 MHz` | **`6.16 ms`** | **`157.7M obs/s`** | **`1.00×`** | **`11.71 ms`** | **`1.00×`** | `7.37e-12` | `0.0` | **A** |
| `build/smartmeter_c_simd` | `1,000 MHz` | `6.64 ms` | `146.3M obs/s` | `1.08×` slower | `11.80 ms` | `1.01×` slower | `7.37e-12` | `0.0` | **A** |
| `build/smartmeter_c` | `1,000 MHz` | `9.05 ms` | `107.3M obs/s` | `1.47×` slower | `14.16 ms` | `1.21×` slower | `7.36e-12` | `0.0` | **A** |
| Python NumPy Oracle | wall `ns` (`5` reps) | `130.13 ms` | `7.5M obs/s` | `21.12×` slower | — | — | reference | reference | — |

> **Hardware Counter & Wall-Clock Verification:** On Apple M5 Max / macOS 27, binaries built with `LC_BUILD_VERSION` macOS 14.0 (`dist/smartmeter_arm64`) observe `CNTFRQ_EL0 = 24,000,000 Hz`, while binaries linked against the native macOS SDK (`build/smartmeter_c*`) observe `CNTFRQ_EL0 = 1,000,000,000 Hz`. Every binary reads its own live `CNTFRQ_EL0` and converts ticks with overflow-safe `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq`. End-to-end wall-clock time adds `~35 ms` across all three native engines (`129.74 ms` vs `94.65 ms` for ARM64; `145.69 ms` vs `110.86 ms` for NEON-C) for reading `262.9 MB` into private anonymous RAM and pre-touching output/scratch pages before the compute timer starts.

---

## 5. ARM64+NEON Microarchitecture & Security Hardening

- **Binary Footprint & Mach-O Layout:** `33,149 B` total (`13,952 B` `__text` = `3,488` instructions, `624 B` `__const`, SHA-256 `ac355be5a9908a1f7b1b0b28c353d5bbc675b9f4dc7be75eafd18e5b7dc21f5c`), **`394` genuine NEON `.2d` opcodes** + **`166` NEON `.16b` opcodes**, zero undefined symbols (`nm -u` empty), valid ad-hoc `codesign -vvv`. As required by macOS arm64 `dyld`, the Mach-O header carries `LC_LOAD_DYLINKER` (`/usr/lib/dyld`) and `LC_LOAD_DYLIB` (`/usr/lib/libSystem.B.dylib`) load commands, but executes zero libc/libm imports—all OS I/O and allocation use direct `svc #0x80` traps.
- **4-Wide Paired `LDP`/`STP` Hot Loops & Subnormal-Safe Estrin Natural Log:**
  - **Pass 1:** Keeps all 20 IEEE-754 log and validation constants permanently resident in `v8..v27`, streams 4 observations per iteration via 256-bit paired `LDP`/`STP`, issues two back-to-back `FDIV.2D` instructions to overlap divide latency, applies **branchless `2^54` subnormal scaling** (accurate down to $2^{-1074}$), and evaluates the standard odd-power Taylor/Mercator series $2u \sum_{k=0}^{8} u^{2k}/(2k+1)$ via **4 dependent FMA stages** (`~8.88e-16` measured max error vs `math.log` on real LCL inputs).
  - **Stage 2 & Stage 3:** Run-MAP uses 256-bit paired `LDP`/`STP` across 8-column rows; `P_Q`/`P_QQ` streams 5 independent accumulators in parallel to eliminate serial `FMADD` latency stalls; Pass 2 pins all 13 household cross-product accumulators in `v16..v28` while streaming 4 observations/iter with paired `LDP` and 4-byte `LDR W` half-hour-of-day loads.
  - **Stage 5 (WCB):** Streams 4 clusters per iteration via paired `LDP` with dual independent `.2d` accumulators.
- **Hardened Security & Deterministic Exit Codes (All Verified by Pytest):**
  - **Private Input Copy (Zero Mutable `mmap` TOCTOU):** Reads the entire regular input file (`fstat64` `S_ISREG` verified) into private anonymous RAM (`MAP_PRIVATE | MAP_ANON`) before validation and computation.
  - **Live-FD Zero-TOCTOU Output Aliasing Guard & Checked `close()`:** Keeps `in_fd` open until **after** `argv[2]` is opened with `O_WRONLY | O_CREAT` (**without** `O_TRUNC`), verified via `fstat64` `(st_dev, st_ino)` against the live input `(st_dev, st_ino)` (preventing inode recycling; closing untouched and exiting `4` on direct path, symlink, or hardlink aliases), truncated via `ftruncate(fd, 0)`, written in a partial-write-safe loop, and closed with **checked `close()` return codes** on both `out_fd` (exit `5`) and `in_fd` (exit `2`) across all three native engines.
  - **Strict `0x7FF` Finiteness Guard:** Rejects `NaN`, `+Inf`, `-Inf`, negative `kWh`, and non-positive `c` on inputs AND validates all `368` FP64 output words (`367` metrics + `1` reserved zero) before writing.
  - **Exact Exit Codes (all tested in [`tests/test_parity.py`](tests/test_parity.py)):** `0` success, `1` usage (`argc != 3`), `2` input open/stat/read/close error, `3` header/bounds/enum/run/singularity error, `4` output open or input==output alias error, `5` `ftruncate`/write/output-close error, `6` anon `mmap`/`malloc` error, `7` FP64 finiteness or domain violation.

---

## 6. Scope, Limitations & Where We Lose

1. **Opt-In Recruitment & Causal Identification (Not a Blind RCT):** Per UKPN Report A3 (Schofield et al., 2014), Low Carbon London `dToU` participants opted in and received In-Home Displays plus day-ahead alerts. Estimated coefficients are TWFE-DiD associations for opt-in alerted households, not population-average causal elasticities for mandatory unalerted dynamic pricing. Furthermore, calendar-date (`month, day, half-hour`) placebo matching across leap year 2012 vs 2013 shifts weekday/weekend status on `302 / 788` High slots and `416 / 1,660` Low slots, and High − Normal cancels the common 2012 baseline while 2013 Normal itself sits at `-0.00538 kWh/hh` ($t = -2.23$).
2. **Zero-Consumption Half-Hours & Functional-Form Sensitivity:** `1.45%` of readings are exact `0.000 kWh/hh`. Any additive log transform $\ln(\text{kWh} + c)$ depends on $c$ (Chen & Roth 2024); we report level `kWh/hh` as our primary specification alongside a 4-point sensitivity sweep across $c \in \{0.001, 0.01, 0.05, 0.10\}$ whose attenuation is consistent with (without proving) a low-consumption-tail explanation.
3. **Descriptive Diurnal Decomposition (Model 3):** Model 3 splits globally demeaned TWFE residuals by half-hour-of-day rather than estimating a joint 48-slot interacted TWFE model, pools both cohorts and years in the plotted baseline load, and exhibits a wrong-signed `+16.37 Wh/hh` ($t = +2.02$) slot at `00:00`.
4. **Projected Wild Cluster Bootstrap & Non-Nested Time FEs:** Our `B = 1,000` Rademacher Restricted Wild Cluster Bootstrap operates on the FWL-projected household sufficient statistics without re-demeaning the non-nested 35,088 half-hour time FEs inside each cluster draw (shifting the sample level High placebo $p$-value from `0.165` to `0.182` relative to reabsorbing time FEs), and assumes independence across households beyond common half-hour time FEs $\lambda_t$.
5. **No Inter-Temporal Cross-Elasticities:** Models 1–3 measure contemporaneous same-half-hour associations rather than an explicit cross-hour substitution matrix linking pre-cooling or post-event rebound hours to adjacent High/Low events.
6. **Memory-Bandwidth Ceiling, Single-Core Scope & Portability:**
   - **Small-Panel Parity (`sample_971k`):** On the 971K-row sample (`G = 32`, `T = 35,088`), end-to-end wall-clock latency was already nearly tied with the original 2-wide NEON-C baseline (`11.71 ms` ARM64 vs `11.80 ms` NEON-C, `1.01×`) because file read + arena setup (`~5.5 ms`) dominates small workloads; matching ASM's 4-wide Stage 1 + Stage 3 unroll with `restrict` also brings compute to statistical parity (`5.55 ms` ARM64 vs `5.80 ms` fair NEON-C = `1.044×` compute / `0.990×` wall on M5 Max; `7.38 ms` vs `7.26 ms` = `0.984×` compute / `0.944×` wall live on Apple M4).
   - **Memory-Bandwidth Bound & Single-Core Execution:** Pass 1 + Pass 2 stream `~1.05 GB` of DRAM (`kwh` read + `y_log` write + `y_log` read + `kwh` read), plus `~35 ms` private input read + page pre-touch outside the compute timer. Multi-threaded C/Rust/DuckDB across multiple Apple Silicon P-cores would saturate unified memory bandwidth faster, and general-purpose econometric packages (`pyfixest`, `fixest`, `reghdfe`) support arbitrary multi-way FEs, IV/2SLS, and Poisson PPML that a fixed-schema raw Mach-O binary does not.
   - **Portability:** `dist/smartmeter_arm64` targets macOS Apple Silicon (`arm64` XNU) only. On Linux/x86-64/Windows, compile the portable `#if defined(__aarch64__)`-guarded C baselines in `baselines/c/` or run `baselines/python/oracle_smartmeter.py`.

---

## 7. Quick Start & Verification

```bash
# 1. Run all 6 local verification gates (pinned data, build, binary hygiene, parity, lint, receipts)
bash scripts/verify.sh

# 2. (Optional) Download & rebuild the full 32.8M-row panel from London Datastore (~16s)
python3 scripts/fetch_data.py --full

# 3. Re-run interleaved benchmarks & regenerate dashboard + header
python3 scripts/benchmark.py
python3 scripts/plot_benchmark.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (smartmeter-silicon):** **`RECLASSIFIED_PARITY` (`STATISTICAL_TIE`: `1.044×` compute / `0.990×` wall vs fair 4-wide `-O3 -mcpu=native` NEON-C on Apple M5 Max; originally published `1.17×` against 2-wide NEON-C) — Rust / C with explicit 4-wide NEON intrinsics matches raw ARM64+NEON at parity and is strictly more pragmatic.**
>
> **Fair-C Algorithmic Re-Audit (Apple M5 Max, Apple Clang 21.0.0 `-O3 -mcpu=native -Wall -Wextra`, strict IEEE-754, zero `-ffast-math`, zero inline compute asm):**
> - **Root Cause (`ALGORITHMIC_UNROLL_WIDTH_ASYMMETRY`):** `scripts/verify.sh` already compiled `smartmeter_c_simd.c` with `-O3 -mcpu=native -Wall -Wextra -Werror` (no compiler-flag defect), but the original `baselines/c/smartmeter_c_simd.c` ran 2-wide (`k += 2`) loops without `restrict` in Stage 1 Pass 1 and Stage 3 Pass 2, whereas [`silicon/build_smartmeter.py`](silicon/build_smartmeter.py) (`_p1_vec4`, `_p2_vec4`) ran 4-wide dual-interleaved Estrin `ln` with back-to-back parallel `fdiv.2d` + one combined 4-lane validity branch per 4 observations, and 4-wide paired-load Pass 2 with a single 32-bit load for 4 consecutive `t_hod` bytes.
> - **Verified M5 Max Re-Audit Measurement (`data/lcl_sample.bin`, `N = 971,298` readings, 11 interleaved reps):** Live `dist/smartmeter_arm64` **`5.55 ms`** vs original 2-wide `orig_c_simd` **`6.03 ms`** (`1.086×`) vs fair 4-wide `fair_c_check` **`5.80 ms`** (**`1.044×` compute** / **`0.990×` wall**; Stage 1 Pass 1 improved `1.92 ms -> 1.64 ms`, `-15%`; Stage 2 MAP unchanged/shared). **Parity (`fair_c` vs `dist/smartmeter_arm64`):** Class A across all `368` output doubles (`max_abs = 8.88e-16`, `max_rel = 6.90e-13`, `0` NaN mismatches, exact integer headers — identical to `orig_c_simd`). Because `1.044× <= 1.05×`, `smartmeter-silicon` is reclassified from `ARM64_MODEST_WIN` to **`RECLASSIFIED_PARITY` (`STATISTICAL_TIE`)**.
> - **In-Tree Baseline Upgrade & Scope Note:** [`baselines/c/smartmeter_c_simd.c`](baselines/c/smartmeter_c_simd.c) now ships this exact fair 4-wide implementation (`stage1_pass1_4w()` and `stage3_pass2_4w()` with `restrict`, verified live on Apple M4 at `7.38 ms` ARM64 vs `7.26 ms` fair NEON-C = `0.984×` compute / `0.944×` wall, identical `max_abs = 8.88e-16`, `max_rel = 6.90e-13`). Note that the full `32.8M`-row panel (`data/lcl_panel_full.bin`, `250.7 MiB`) is gitignored/external (rebuilt via `python3 scripts/fetch_data.py --full`); its original published 2-wide M5 Max row (`94.65 ms` vs `110.86 ms`, `1.17×`, where Stage 1 + Stage 3 dominate `~95%` of compute) is preserved verbatim below alongside the M5 Max fair-C re-audit row so zero history is hidden.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3 -mcpu=native` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Original Published (`32.8M`-Row Full Panel, M5 Max, 2-wide NEON-C)** | **`94.65 ms`** (`1.00×`) | `110.86 ms` (`1.17×`; 2-wide, no `restrict`) | `144.20 ms` (`1.52×`) | `2,020.97 ms` (`21.35×` vs Python NumPy) |
| **Fair-C Re-Audit (`971k` Sample, M5 Max, 4-wide NEON-C + `restrict`, 11 reps)** | **`5.55 ms`** (`1.00×`) | **`5.80 ms`** (**`1.044×`** compute / `0.990×` wall; vs `6.03 ms` / `1.086×` orig 2-wide; `max_abs = 8.88e-16`, `max_rel = 6.90e-13`, **`RECLASSIFIED_PARITY`**) | `9.05 ms` (published `sample_971k`) | `130.13 ms` (`21.12×` vs Python NumPy) |
| **Binary Footprint & Imports** | **`33,149 B`**, `731` NEON/Q ops, **`0` libc/libm imports** | `~50.8 KiB` (`clang`/LLVM; same backend as `rustc`) | `~50.8 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` matched NEON-C baselines):* raw published numbers initially reported median `1.005×` (geomean `1.025×`, IQR `[0.925×, 1.113×]`, `9` clear wins `>= 1.20×`). After live M5 Max fair-C re-auditing of all `9` `ARM64_CLEAR_WIN` repos plus `smartmeter-silicon` (`0 / 10` surviving `> 1.05×`), the suite median shifts to **`0.990×`** (geomean **`0.956×`**, IQR **`[0.910×, 1.030×]`**; **`0`** clear wins `>= 1.20×`, `9` unaudited modest wins `1.10×–1.15×`, `29` ties `0.95×–1.09×`, `24` LLVM wins `< 0.95×`). Across the program, **nearly all speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures at statistical parity with full portability and multi-core scaling; pure raw ARM64 machine code is primarily valuable here as a self-contained `33,149 B` zero-import Mach-O artifact.

## License

MIT License — see [`LICENSE`](LICENSE). Data provenance: UK Power Networks / London Datastore (Creative Commons Attribution, CC-BY).
