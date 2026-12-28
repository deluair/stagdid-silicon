<div align="center">

# stagdid-silicon

**Callaway–Sant'Anna (2021) & Borusyak–Jaravel–Spiess (2024) Staggered DiD + NEON Multiplier Bootstrap in Pure Raw ARM64 Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `32.37 KiB`**

[![ISA](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F766E?style=flat-square)](#5-inside-the-33148-byte-binary-44-neon-gemm--raw-exp)
[![Binary Size](https://img.shields.io/badge/Executable-32.37%20KiB%20(3%2C176%20instrs)-B45309?style=flat-square)](#5-inside-the-33148-byte-binary-44-neon-gemm--raw-exp)
[![Parity](https://img.shields.io/badge/StataNow%20csdid%201.81-Class%20A%20%3C1.5e--12-1E293B?style=flat-square)](#3-exact-17-digit-verification-against-live-statanow-se)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20csdid-579%C3%97%20M4%20%7C%204.21%C3%97%20vs.%20C%201%C3%974%20M5-9A3412?style=flat-square)](#1-headline-benchmarks-exact-same-apple-m4--apple-m5)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

![stagdid-silicon](assets/header.jpg)

</div>

**`stagdid-silicon`** compiles modern staggered Difference-in-Differences directly from mathematical specification to **one `33,148-byte` (`32.37 KiB`) standalone Apple Silicon Mach-O executable** (`3,176` raw 32-bit ARM64 + 128-bit NEON FP64 instruction words, inline SHA-256 `LC_CODE_SIGNATURE`, zero compiler, zero `libc`, zero `libm`, empty `nm -u`, direct XNU `svc #0x80` traps).

It implements two distinct staggered-adoption estimators side-by-side:

1. **Callaway & Sant'Anna (2021)** group-time $\text{ATT}(g, t)$ across all three outcome/treatment specifications — **unconditional** (`mode 0`), **regression adjustment** (`reg`, `mode 1`), and **Sant'Anna & Zhao (2020) improved doubly-robust** (`drimp`: inverse probability tilting via pure raw ARM64 Newton-Raphson + `exp()` at `2.2e-16` accuracy, followed by WLS, `mode 2`) — with both **never-treated** and **not-yet-treated** controls (`+4`), exact unit-level influence functions $\Psi_{i,(g,t)}$, overall `simple` aggregation, dynamic event-study aggregation $\hat{\theta}_{\text{ES}}(e)$ with cohort-weight estimation uncertainty, and a **4×4 register-blocked 128-bit NEON FP64 multiplier bootstrap (`B = 9,999`, Rademacher or exact Mammen $p = (1 + 1/\sqrt{5})/2$)** for simultaneous 95% uniform confidence bands ($\hat{c}_{0.95}$).
2. **Borusyak, Jaravel & Spiess (2024)** imputation DiD (`mode 3`): fits TWFE on untreated observations $\Omega_0$ via alternating projections (`tol = 1e-14`), imputes $\hat{Y}_{it}(0)$, averages treated residuals $\hat{\tau}_{it}$ overall and by horizon $e \ge 0$, and computes exact BJS Theorem 3 conservative unit-clustered standard errors.

> **Econometric Distinction (Not Interchangeable):** Callaway–Sant'Anna (2021) and Borusyak–Jaravel–Spiess (2024) rely on **different identifying assumptions**. CS21 (default varying-base / short-differences) identifies $\text{ATT}(g,t)$ under conditional parallel trends relative to $g - 1$ using never-treated or not-yet-treated controls. BJS24 imposes parallel trends across **all** pre-treatment periods jointly to gain efficiency under homoskedastic errors, making it more sensitive to pre-treatment trend violations. Both are provided so researchers can compare them transparently on the same data—not treat them as drop-in substitutes.

```bash
# Emit the 32.37 KiB raw ARM64 executable (Python stdlib only — zero clang/as/ld/codesign):
PYTHONPATH=. python3 silicon/kernel_stagdid.py

# Run CS21 DRIMP (mode 2) + B=9,999 Rademacher NEON multiplier bootstrap on 60,000 BACI x WTO rows:
./build/silicon_stagdid data/baci_wto_60k.bin 2 9999
```

---

## 1. Headline Benchmarks: Exact Same Apple M4 & Apple M5

![Event Study and Latency Benchmark](assets/benchmark_stagdid.png)

All native benchmarks use **rotating-order interleaved trials** (1 warmup + median of 7 timed rounds) with **strictly aligned compute timer boundaries** (starting after input `mmap` and workspace allocation, stopping before output formatting and `free`/`munmap`). We report **both** a `1×4` scalar-tiled C baseline (`baselines/c/stagdid.c`) and a **matched `4×4` NEON-blocked C baseline** (`baselines/c/stagdid_simd.c`, using identical `<arm_neon.h>` `vfmaq_f64` 16-accumulator register tiling) so algorithmic blocking is cleanly separated from hand-emitted ARM64 machine code.

### Panel A: Head-to-Head on the Exact Same Apple M4 Mac Mini (`benchmarks/results_stata_apple_m4.json`, pre-`0cc86c7` Stata receipt)

Measured against live **StataNow SE** running **`csdid v1.81`** (`drimp`, `wboot reps(9999) rseed(42)`, `estat simple`, `estat event`) and **`did_imputation` (Nov 22, 2023)** over native double-precision `.dta` files (reproducible via `benchmarks/verify_stata.do` and `benchmarks/run_stata_bench.py`; recorded prior to the `0cc86c7` ARM64 microarchitecture pass, pending M4 re-run with StataNow SE).

| Workload (Exact Same Apple M4 Mac mini, 10 cores) | Raw ARM64 `4×4`<br>(`32.37 KiB`, 1c) | Matched C NEON `4×4`<br>(`49.7 KiB`, 1c) | C `-O3` `1×4` Scalar<br>(`49.7 KiB`, 1c) | C NEON `4×4` Multi-Core<br>(`pthread`, 10c) | Live StataNow SE<br>Compute / Full Batch | ARM64 1c vs. Stata<br>(Compute / Batch) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Genuine BACI × WTO 60k**<br>`3,000` distinct pairs × `20` yrs · `8` cohorts · `152` cells · `30` horizons · `B = 9,999` | **75.09 ms** comp<br>**79.82 ms** e2e<br>*(6.31 MiB RAM)* | **63.92 ms** comp<br>**68.25 ms** e2e<br>*(1.17× faster · 6.39 MiB)* | 238.65 ms comp<br>243.10 ms e2e<br>*(3.18× slower · 6.39 MiB)* | **30.13 ms** comp<br>**35.33 ms** e2e<br>*(2.49× faster · 7.42 MiB)* | 43,465.0 ms comp<br>43,535.7 ms batch<br>*(179.74 MiB RAM)* | **578.8×** comp<br>**545.4×** e2e<br>*(28.5× less RAM)* |
| **2. Canonical `mpdta` DRIMP**<br>`500` counties × `5` yrs · `3` cohorts · `12` cells · `7` horizons · `B = 9,999` | **6.32 ms** comp<br>**11.00 ms** e2e<br>*(1.58 MiB RAM)* | **5.20 ms** comp<br>**10.09 ms** e2e<br>*(1.22× faster · 1.62 MiB)* | 10.47 ms comp<br>15.41 ms e2e<br>*(1.66× slower · 1.61 MiB)* | **1.79 ms** comp<br>**6.64 ms** e2e<br>*(3.54× faster · 1.89 MiB)* | 710.0 ms comp<br>865.9 ms batch<br>*(41.20 MiB RAM)* | **112.3×** comp<br>**78.8×** e2e<br>*(26.1× less RAM)* |
| **3. Canonical `mpdta` BJS24**<br>Overall + horizons `0..3` (`did_imputation`) | **0.243 ms** comp<br>**3.36 ms** e2e<br>*(1.45 MiB RAM)* | **0.199 ms** comp<br>**3.07 ms** e2e<br>*(1.22× faster · 1.50 MiB)* | **0.211 ms** comp<br>**3.10 ms** e2e<br>*(1.15× faster · 1.48 MiB)* | **0.236 ms** comp<br>**3.39 ms** e2e<br>*(1.03× faster · 1.50 MiB)* | 250.0 ms comp<br>327.5 ms batch<br>*(38.78 MiB RAM)* | **1,029×** comp<br>**97.5×** e2e<br>*(26.7× less RAM)* |

### Panel B: 5-Way Interleaved Comparison on Apple M5 (`benchmarks/results_apple_m5.json`, current post-`0cc86c7` binaries)

| Workload (Apple M5, 10 cores) | Raw ARM64 `4×4`<br>(`32.37 KiB`, 1c) | Matched C NEON `4×4`<br>(`49.7 KiB`, 1c) | C `-O3` `1×4` Scalar<br>(`49.7 KiB`, 1c) | C NEON `4×4` Multi-Core<br>(`pthread`, 10c) | Python NumPy / Accelerate BLAS |
|---|---:|---:|---:|---:|---:|
| **Genuine BACI × WTO 60k (`DRIMP`, `B = 9,999`)** | **52.22 ms** comp / **56.89 ms** e2e<br>*(6.38 MiB RAM)* | **53.74 ms** comp / **57.70 ms** e2e<br>*(1.03× tie · 6.44 MiB)* | 219.74 ms comp / 223.49 ms e2e<br>*(4.21× slower · 6.44 MiB)* | **22.64 ms** comp / **26.54 ms** e2e<br>*(2.31× faster · 7.47 MiB)* | 83.85 ms comp / 130.94 ms e2e<br>*(1.61× comp / 2.30× e2e · 54.1× RAM: 345.3 MiB)* |
| **Canonical `mpdta` (`DRIMP`, `B = 9,999`)** | **3.33 ms** comp / **6.78 ms** e2e<br>*(1.64 MiB RAM)* | **3.38 ms** comp / **6.59 ms** e2e<br>*(1.01× tie · 1.67 MiB)* | 7.98 ms comp / 11.06 ms e2e<br>*(2.39× slower · 1.67 MiB)* | **1.24 ms** comp / **4.22 ms** e2e<br>*(2.68× faster · 1.97 MiB)* | 9.49 ms comp / 49.71 ms e2e<br>*(50.2× more RAM: 82.3 MiB)* |
| **Canonical `mpdta` (`BJS24`)** | **0.214 ms** comp / **3.62 ms** e2e<br>*(1.52 MiB RAM)* | **0.182 ms** comp / **3.38 ms** e2e<br>*(1.18× faster · 1.55 MiB)* | **0.184 ms** comp / **3.23 ms** e2e<br>*(1.16× faster · 1.55 MiB)* | **0.182 ms** comp / **3.26 ms** e2e<br>*(1.18× faster · 1.55 MiB)* | 1.03 ms comp / 39.96 ms e2e<br>*(19.8× more RAM: 30.2 MiB)* |

**What this benchmark honestly shows:** the `B = 9,999` multiplier bootstrap reduces to a dense matrix product $T_{\text{boot}} = W \cdot \widetilde{\Psi}^\top$. Tiling 4 event-study horizons × 4 bootstrap replications into **16 dedicated 128-bit NEON FP64 accumulators (`v16..v31`)** executes 16 `fmla.2d` instructions (**32 FP64 FMAs = 64 FLOPs**) per 8 indexed vector loads (`v0..v7`), giving a **4.21×** speedup over `1×4` scalar-tiled C on Apple M5 (`52.22 ms` vs. `219.74 ms`) and a **579×** compute speedup over StataNow SE `csdid` on Apple M4. When `clang -O3 -mcpu=native` is given the **exact same 4×4 NEON register blocking** (`stagdid_simd.c`), single-core raw ARM64 reaches **effective parity (`1.03×` on Apple M5: `52.22 ms` vs. `53.74 ms`; `1.025×` on Apple M5 Max: `45.650 ms` vs. `46.779 ms`)** after the `0cc86c7` microarchitecture fixes (fixing the earlier `0.86×` pre-`0cc86c7` gap visible in Panel A's M4 Stata receipt), while multi-core `pthread` C still dominates throughput (`2.31×` faster on M5, `2.79×` on M5 Max). The raw ARM64 binary's value proposition is **zero-compiler, zero-libc, `32.37 KiB` self-contained execution** at single-core LLVM NEON parity while using **54× less RAM than Python/NumPy** and **28.5× less RAM than Stata**.

---

## 2. Parity Standard & Verification Classes

| Estimator Component | Parity Class | Verification Target | Observed Max Abs Error |
|---|---|---|---|
| CS21 `uncond` & `reg` ($\text{ATT}(g,t)$, `simple`, `event`, analytic SEs) | **Class A** (closed form) | Live StataNow SE `csdid v1.81` (`mpdta`) | **`1.31e-16` (ATT)** · **`6.25e-17` (SE)** |
| CS21 `drimp` (`mpdta`: all 12 cells + 7 ES + `simple`) | **Class A / B** (convex IPT + WLS) | Live StataNow SE `csdid v1.81` (`mpdta`) | **`1.23e-16` (cell ATT)** · **`1.46e-12` (SE)** |
| CS21 `drimp` (`baci_wto_60k`: `ATT_SIMPLE` & `SE_SIMPLE`) | **Class A / B** (convex IPT + WLS) | Live StataNow SE `csdid v1.81` (`baci_wto_60k`, 17-digit) | **`2.9e-16` (ATT)** · **`8.5e-10` (SE)** |
| CS21 `drimp` (`baci_wto_60k`: all 152 cells + 30 ES + `CBAND_CRIT_ES`) | **Class C** (shared SplitMix64 draws) | Matched C (`1×4`, `4×4 NEON`, `MT`) | **`< 1e-12` (cells/ES)** · **`< 1e-11` (cband)** |
| Multiplier Bootstrap (`CBAND_CRIT_ES`, `B = 9,999`, Rademacher & Mammen) | **Class C** (shared SplitMix64 draws) | Matched C (`1×4`, `4×4 NEON`, `MT`) + Python NumPy | **`< 1e-11` (`mpdta` & `60k`)** |
| BJS24 Imputation DiD (`overall` & `tau0..tau3` + Theorem 3 SE) | **Class A** (exact FP64) | Exact FP64 C (`1×4`, `4×4`, `MT`) & Python alternating projections | **`6.9e-18`** |

---

## 3. Exact 17-Digit Verification Against Live StataNow SE

All outputs from `build/silicon_stagdid` are formatted to **17 fractional digits** using an exact single-rounding FMA split (`_print_f64_17`, max **absolute** error `6.9e-18` for $|x| < 10^9$, with explicit `nan`/`inf`/`-inf` guards) so parity can be audited well past `1e-10`.

### Panel A: Canonical `mpdta` (`data/mpdta_stata_oracle.json`) & Genuine `baci_wto_60k` (`benchmarks/results_stata_apple_m4.json`)

| Mode (`csdid v1.81`) | Parameter | Live StataNow SE `csdid v1.81` | Raw ARM64 `silicon_stagdid` | Abs Error |
|---|---|---:|---:|---:|
| `uncond` (never-treated) | `ATT_SIMPLE` / `SE` | `-0.039951275155177012` / `0.012034012770185417` | `-0.03995127515517696` / `0.01203401277018542` | `4.9e-17` / `3.5e-18` |
| `uncond` (`notyet`) | `ATT_SIMPLE` / `SE` | `-0.039763625623044391` / `0.012052424787341885` | `-0.03976362562304433` / `0.01205242478734188` | `6.2e-17` / `5.2e-18` |
| `reg` (`lpop`, never-treated) | `ATT_SIMPLE` / `SE` | `-0.041968612421543879` / `0.011444829768215077` | `-0.04196861242154380` / `0.01144482976821507` | `7.6e-17` / `3.5e-18` |
| `reg` (`lpop`, `notyet`) | `ATT_SIMPLE` / `SE` | `-0.041374769792340498` / `0.011377161355887873` | `-0.04137476979234044` / `0.01137716135588786` | `5.6e-17` / `1.7e-17` |
| `drimp` (`lpop`, never-treated) | `ATT_SIMPLE` / `SE` | `-0.041757728736328201` / `0.011500833109845961` | `-0.04175772873632815` / `0.01150083310972639` | `4.9e-17` / `1.2e-13` |
| `drimp` (`lpop`, never-treated) | `ATT_ES(e = 0)` / `SE` | `-0.021063953704520938` / `0.011493312326144858` | `-0.02106395370452090` / `0.01149331232606794` | `3.8e-17` / `7.7e-14` |
| `drimp` (`lpop`, never-treated) | `ATT_ES(e = +2)` / `SE` | `-0.14045363519843396` / `0.035372972005724007` | `-0.14045363519843390` / `0.03537297200426191` | `5.6e-17` / `1.5e-12` |
| `baci_wto_60k` (`drimp`, 60k rows) | `ATT_SIMPLE` / `SE` | `0.3622994082745921` / `0.04406027793292983` | `0.36229940827459239` / `0.04406027708350283` | `2.9e-16` / `8.5e-10` |

### Panel B: BJS24 Precision Finding (`did_imputation.ado` Default `float` vs. Exact FP64)

On `mpdta`, `build/silicon_stagdid data/mpdta_csdid.bin 3` matches exact FP64 C (`c_stagdid`, `c_stagdid_simd`, `c_stagdid_mt`) and Python alternating projections (`baselines/python/stagdid_py.py`) to **`6.9e-18`** (`ATT_OVERALL = -0.04770991827845376`, `SE = 0.01322248865001633`). Against Stata's official `did_imputation.ado` (Nov 22, 2023), running under Stata's default `set type float` introduces a `~1.3e-7` gap (`-0.047710051`) because lines 354 and 393 of `did_imputation.ado` execute `gen \`Y0' = 0` and `gen \`effect' = \`Y' - \`Y0'` without `double`. Enabling `set type double` in Stata immediately drops the gap to `6.6e-9` (the residual `reghdfe` tolerance `1e-8`) and brings the BJS SE within `1.3e-13`.

---

## 4. Real Primary-Source Datasets (`data/manifest.json`)

Zero synthetic or mock data. Every binary is generated deterministically by `scripts/build_data.py` and verified by SHA-256 in `scripts/verify.sh`:

1. **`data/mpdta_csdid.bin`** (`28,128 B`) — Canonical Callaway & Sant'Anna (2021) county teen employment & minimum wage panel (`500` US counties × `5` years, 2003–2007, `2,500` rows, `3` cohorts `{2004, 2006, 2007}`, baseline covariate `lpop`), sourced from the official `drdid`/`csdid` `mpdta.dta` distribution.
2. **`data/baci_wto_60k.bin`** (`528,288 B`) — Genuine **CEPII BACI HS96 V202601** bilateral pair-year trade panel (`total_value` in thousands of USD summed over HS6 products per directed `(exporter, importer, year)` pair; Etalab 2.0 open license, source zip SHA-256 prefix `0e9ba49e`, `https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37`). Contains `3,000` balanced directed country pairs × `20` years (`2004–2023` = `60,000` rows; **`3,000 / 3,000` verified distinct 20-year bilateral trade trajectories**) paired with official WTO mutual-membership entry years:
   - **Treated (`1,500` pairs across `8` cohorts `{2005, 2007, 2008, 2012, 2013, 2014, 2015, 2016}`):** pairs that switch from non-mutual-WTO to mutual-WTO in year $g = \max(\text{wto}_i, \text{wto}_j) \in [2005, 2016]$, stratified proportionally by cohort in deterministic SHA-256 hash order.
   - **Strictly never-treated controls (`1,500` pairs, `g = 0`):** pairs where at least one partner is a sovereign non-WTO state through Dec 31, 2023 (spanning `158` unique exporters and `157` unique importers, selected in deterministic SHA-256 hash order). Already-mutually-WTO pre-2004 pairs, 2004 accessions (`NPL`/`KHM`), and non-sovereign territories are excluded.
   - **Variables & empirical profile:** outcome $y_{ijt} = \log(\text{total\_value}_{ijt})$, strictly pre-sample baseline covariate $x_{ij,0} = \log(\text{total\_value}_{ij,2003})$, `152` `ATT(g,t)` cells, `30` event-study horizons **`e = -11..+18`**. CS21 DRIMP yields flat pre-trends (`e = -5..-1` between `-0.019` and `+0.086`, all inside the uniform 95% band), gradual post-accession phase-in (`e = 0: -0.003`, `e = +5: +0.158`, `e = +10: +0.548`), and overall $\widehat{\text{ATT}}_{\text{simple}} = +0.3623$ (pair-clustered $\widehat{\text{SE}} = 0.0441$, $z = 8.22$, uniform 95% band critical value $\hat{c}_{0.95} = 3.033$).
   - **Honest scope disclosure:** directed trade pairs share exporter and importer partners (dyadic network dependence), and far horizons (`e = +15..+18`) reflect compositional cohort shifts (only 2005–2008 cohorts observed). Unit-clustered SEs treat pairs as independent; accordingly, this panel serves as a real-data empirical specification check and a large-scale 152-cell / `B = 9,999` compute benchmark, not a dyadic-clustered causal proof of WTO gains.

---

## 5. Inside the `33,148-Byte` Binary: 4×4 NEON GEMM & Raw `exp()`

- **Binary footprint:** `33,148 bytes` (`32.37 KiB`), `3,176` raw AArch64 + NEON instruction words, `532 B` rodata, inline SHA-256 `LC_CODE_SIGNATURE` (`codesign -vvv` valid), `nm -u` completely empty, zero `mov x*, sp` or `mov x*, xzr` reg-31 aliasing bugs, zero third-party libraries.
- **Safety & input validation:** validates magic (exit `4`), payload byte length (`file_size >= 64 + 8*(T + n_cohorts + N + T*N + K*N)`), dimension bounds (`1 <= N <= 1e6`, `2 <= T <= 1e4`, `K <= 15` matching the 16×16 solver scratchpad), and `max_es = 2*T + 4` event-study horizon capacity in both BJS24 and CS21 (exit `5`), checked anonymous `mmap` carry flag, finite IEEE-754 `Y`/`X` inputs (no `NaN`/`±Inf`), missing `g - 1` base period, empty cohorts/controls, singular linear/matrix solves (exit `6`), IEEE-754 `fmax`/`b.mi` NaN-safe IPT/MAP non-convergence checks (exit `7`), and `nan`/`inf`/`-inf` formatting guards.
- **Pure raw ARM64 FP64 `exp(x)` (`_exp_f64`):** IEEE-754 `fmax`/`fmin` clamping to `[-30, 30]` (preserving `NaN`), Cody-Waite $\ln(2)$ split range reduction + degree-13 Estrin FMA polynomial (`1 + r + r^2 * P_11(r)`) + IEEE-754 $2^k$ exponent bit shift (`2.20e-16` / `0.99 ULP` max relative error on `[-30, 30]`, zero `libm`, preserves `x0–x16`).
- **Actual live `otool -tv build/silicon_stagdid` disassembly of the 4×4 NEON bootstrap core (`0x10000290c..0x1000029b4`):**

```asm
000000010000290c  movi.2d   v16, #0               ; Apple Silicon zero-idiom (v16..v31)
...
000000010000294c  mov       x11, x16              ; x11 = -row_bytes (counts up to 0)
0000000100002950  ldr       q0, [x0, x11]         ; Psi_tilde[j+0, i:i+2] (no writeback uop)
0000000100002954  ldr       q1, [x1, x11]         ; Psi_tilde[j+1, i:i+2]
0000000100002958  ldr       q2, [x2, x11]         ; Psi_tilde[j+2, i:i+2]
000000010000295c  ldr       q3, [x3, x11]         ; Psi_tilde[j+3, i:i+2]
0000000100002960  ldr       q4, [x4, x11]         ; W_boot[b+0, i:i+2]
0000000100002964  ldr       q5, [x5, x11]         ; W_boot[b+1, i:i+2]
0000000100002968  ldr       q6, [x6, x11]         ; W_boot[b+2, i:i+2]
000000010000296c  ldr       q7, [x7, x11]         ; W_boot[b+3, i:i+2]
0000000100002970  fmla.2d   v16, v0, v4           ; 4x4 outer product -> v16..v31
...                                               ; (16 fmla.2d = 32 FMAs = 64 FP64 FLOPs / iter)
00000001000029ac  fmla.2d   v31, v3, v7
00000001000029b0  adds      x11, x11, #0x10       ; advance all 8 streams + test end
00000001000029b4  b.ne      0x100002950
```

---

## 6. Honest Scope: Not Supported & Where This Repo Loses

- **Where `silicon_stagdid` loses:**
  - **Multi-core C (`c_stagdid_mt`)** uses all Apple Silicon cores via `pthreads` + 4×4 NEON and beats single-core raw ARM64 by **`2.31×` on M5 (`22.64 ms` vs. `52.22 ms`)**, **`2.79×` on M5 Max (`16.82 ms` vs. `46.99 ms`)**, and **`2.49×` on pre-`0cc86c7` M4 (`30.13 ms` vs. `75.09 ms`)** on 60k compute. Raw ARM64 stays single-threaded to avoid linking `libpthread`.
  - **Matched `4×4` NEON C (`c_stagdid_simd`)** implements the exact same 4×4 NEON register tiling via `<arm_neon.h>` and matches single-core raw ARM64 on 60k compute post-`0cc86c7` (`53.74 ms` vs. `52.22 ms` on M5, `1.03×` tie; `46.78 ms` vs. `45.65 ms` on M5 Max, `1.025×` tie; prior to `0cc86c7`, LLVM led by `1.16×–1.17×`) while delivering compiler safety and cross-platform portability.
  - On scalar **BJS24 `mpdta`** (`0.214 ms` compute on M5), `clang -O3` (`0.182 ms`) beats raw ARM64 by **`1.18×`** because non-bootstrap estimation loops (BJS MAP) are scalar FP64 rather than SIMD-vectorized.
  - **Python NumPy / Accelerate BLAS** is `1.61×` slower on 60k compute (`83.85 ms` vs. `52.22 ms` on M5) and `2.30×` slower end-to-end (`130.94 ms` vs. `56.89 ms`) with **`54.1×` more RAM (`345.3 MiB` vs. `6.38 MiB`)**, yet requires zero assembly maintenance.
- **Technical & econometric limitations:**
  - **Fixed covariate capacity:** `K <= 15` (`P_dim <= 16` fixed 16×16 Gauss-Jordan scratchpad); larger `K` exits cleanly with status `5`. Singular covariate matrices, empty cohorts/controls, missing `g - 1` base periods, or units with zero untreated periods in BJS exit with status `6`; unconverged IPT (>50 iters) or MAP (>500 iters) exits with status `7`.
  - **OS portability risk:** direct macOS ARM64 XNU `svc #0x80` syscall numbers (`open`, `lseek`, `mmap`, `munmap`, `write`, `close`, `exit`) are not part of Apple's stable public ABI (unlike `libSystem` wrappers) and could break on future macOS releases.
  - **Not supported:** repeated cross-sections, unbalanced panels / missing unit-period cells, sampling weights, higher-level or two-way dyadic clustering (note dyadic dependence on bilateral trade pairs above), anticipation periods ($\delta > 0$), universal pre-treatment base (`long2`), pure IPW/STDIPW without outcome regression, time-varying covariates in BJS24 (`mode 3` is unconditional TWFE imputation), or Sun & Abraham (2021) `eventstudyinteract`.
  - **BJS24 Theorem 3 qualifications:** BJS Theorem 3 conservative unit-clustered SEs rely on large-sample asymptotics with independent cluster-level errors and cohort-time demeaned residual variance estimation; see Borusyak, Jaravel & Spiess (2024) for exact regularity conditions.

---

## 7. Reproduce Everything

```bash
# Run all 6 verification gates (zero .github/workflows, emit silicon binary, compile all 3 C baselines,
# ruff lint, 30 pytest parity/Mammen/distinct-history/guard/hygiene tests, SHA-256 manifest verification):
bash scripts/verify.sh

# Run local Apple Silicon interleaved 5-way benchmark suite:
uv run --with numpy python3 benchmarks/run_benchmarks.py

# Regenerate dual-panel publication chart (assets/benchmark_stagdid.png):
uv run --with numpy,matplotlib python3 benchmarks/make_charts.py

# Rebuild genuine 60k BACI x WTO dataset from CEPII BACI HS96 V202601 CSVs or parquet:
uv run --with pyarrow,pandas,numpy python3 scripts/build_data.py --baci-dir /path/to/baci_hs96_v202601

# CLI usage: ./build/silicon_stagdid <data.bin> [flags] [B_boot]
# flags bits: 0..1 = {0:uncond, 1:reg, 2:drimp, 3:bjs}; bit 2 (+4) = not-yet-treated; bit 3 (+8) = Mammen
./build/silicon_stagdid data/mpdta_csdid.bin 2 9999   # CS21 DRIMP, never-treated, Rademacher B=9999
./build/silicon_stagdid data/mpdta_csdid.bin 10 9999  # CS21 DRIMP, never-treated, Mammen B=9999
./build/silicon_stagdid data/mpdta_csdid.bin 5 9999   # CS21 REG, not-yet-treated, Rademacher B=9999
./build/silicon_stagdid data/mpdta_csdid.bin 3        # BJS24 Imputation DiD (overall + horizons e>=0)
```

---

## References

- Callaway, B., & Sant'Anna, P. H. C. (2021). *Difference-in-Differences with multiple time periods*. Journal of Econometrics, 225(2), 200–230.
- Sant'Anna, P. H. C., & Zhao, J. (2020). *Doubly robust difference-in-differences estimators*. Journal of Econometrics, 219(1), 101–122.
- Borusyak, K., Jaravel, X., & Spiess, J. (2024). *Revisiting Event-Study Designs: Robust and Efficient Estimation*. Review of Economic Studies, 91(6), 3253–3285.
- Gaulier, G., & Zignago, S. (2010). *BACI: International Trade Database at the Product-Level*. CEPII Working Paper N°2010-23 (HS96 V202601 release, Etalab 2.0).
- Rios-Avila, F., Callaway, B., & Sant'Anna, P. H. C. (2021). `csdid` (Stata v1.81).

---

## Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

Forensic disassembly (`otool -tv`) of both `build/silicon_stagdid` and `build/c_stagdid_simd` (`Apple clang 21.0.0 -O3 -mcpu=native -lm`, strict IEEE-754) on **Apple M5 Max** (21 alternating interleaved rounds, median compute ms, strict IEEE-754 FP64 parity `< 1e-12` on cells/ES and `< 1e-11` on `CBAND_CRIT_ES`) identified and fixed four genuine assembly-side handicaps in `silicon/kernel_stagdid.py` and `silicon/runtime_helpers.py` — plus aligned the 64-bit Rademacher outer loop symmetrically in all three C baselines so neither engine carries a per-element `(i & 63) == 0` branch penalty:

| Audit Field | Value |
| :--- | :--- |
| **Workload** | `baci_wto_60k` CS21 DRIMP (`mode 2`, `B = 9,999` Rademacher) |
| **`arm64_ms`** | **`45.650 ms`** (IQR `[45.604, 45.742]`, e2e `48.672 ms`; pre-fix live M5 Max: `66.199 ms`) |
| **`fair_c_ms`** | **`46.779 ms`** (IQR `[46.667, 46.945]`, e2e `49.108 ms`; pre-fix live M5 Max: `57.497 ms`) |
| **`live_ratio` (`fair_c / arm64`)** | **`1.025×`** (`1.0247×`; pre-fix live M5 Max: `0.869×`; Mammen: `52.405` vs `54.535 ms` = `1.041×`; `B=0`: `11.227` vs `12.250 ms` = `1.091×`; `mpdta B=9,999`: `3.264` vs `3.354 ms` = `1.028×`; scalar `mpdta BJS24`: `0.229` vs `0.180 ms` = `0.785×`) |
| **`prior_ratio`** | **`0.862×`** (prior Apple M5 receipt: `62.789 / 72.842 ms`) |
| **`asm_handicap_found`** | **`YES`** — (1) `20× eor.16b v, v, v` false-dep zeroing in `4×4`/`1×4` GEMM -> `movi.2d v, #0`; (2) `8×` post-increment `ldr q, [x], #16` (8 writeback uops + 8 pointer dep chains/iter) -> negative-offset indexed `ldr q, [x, x11]` + single `adds x11, x11, #16`; (3) 13-step serial Horner `_exp_f64` + 2.11M stack spills + per-unit `[x28]` reloads in DRIMP -> 0.99-ULP (`2.20e-16`) Estrin `_exp_f64` preserving `x0–x16` + hoisted pointers + bottom-tested loops; (4) SplitMix64 `12× mov/movk` constants + `(i & 63)` branch inside RNG loops -> hoisted constants + 64-bit Rademacher / 4-wide parallel Mammen (with matched 64-bit Rademacher loop in C baselines for two-sided fairness) |
| **`c_ffast_math_check`** | **PASS (zero `-ffast-math` / `-Ofast`)** — verified across `scripts/`, `baselines/`, `benchmarks/`, `tests/`; both binaries enforce strict IEEE-754 FP64 |
| **`verdict`** | **`PARITY_RESTORED (TIE, 1.025×)`** — single-core raw ARM64 moves from `0.862×` (`LLVM_WINS`) to `1.025×` parity against strictly matched, equally unblocked NEON-C (`33,148 B`, `0` libc/libm imports, `scripts/verify.sh` 6/6 + 29/29 pytest PASS) |

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (stagdid-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics is still strictly better overall here (`1.025×` single-core parity on Apple M5 Max after fixing raw-ASM handicaps; multi-core `pthread` C still wins `2.79×`).** Once `eor.16b` zero-idiom stalls, post-increment load writeback uops, serial Horner `_exp_f64`, and unhoisted RNG constants are removed, single-core raw ARM64 matches strict IEEE-754 4×4 NEON-C cleanly (`45.650 ms` vs `46.779 ms`, `1.025×`), while multi-core `pthread` C still dominates on throughput (`16.822 ms` vs `46.986 ms`, `2.79×`). Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers equivalent single-core speed, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload (M5 Max Audit / Apple M5)** (`BACI×WTO 60k CS21 DRIMP, B=9,999`) | **`45.650 ms`** M5 Max / **`52.222 ms`** M5 (`1.00×`) | `46.779 ms` M5 Max (**`1.025×`**) / `53.741 ms` M5 (**`1.029×`**) | `197.453 ms` M5 Max (`4.20×`) / `219.744 ms` M5 (`4.21×`) | `83.854 ms` on M5 (`1.61×`, `54×` RAM: NumPy/BLAS) |
| **Binary Footprint & Imports** | **`33,148 B`**, `3,176` instrs, **`0` libc/libm imports** | `50,928 B` (`clang`/LLVM; same backend as `rustc`) | ~`34–51 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.
