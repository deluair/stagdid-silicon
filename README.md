<div align="center">

# stagdid-silicon

**Callaway–Sant'Anna (2021) & Borusyak–Jaravel–Spiess (2024) Staggered DiD + NEON Multiplier Bootstrap in Pure Raw ARM64 Machine Code — Zero Compiler, Zero `libc`, Zero `libm`, `32.37 KiB`**

[![ISA](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F766E?style=flat-square)](#5-inside-the-33148-byte-binary-44-neon-gemm--raw-exp)
[![Binary Size](https://img.shields.io/badge/Executable-32.37%20KiB%20(2%2C964%20instrs)-B45309?style=flat-square)](#5-inside-the-33148-byte-binary-44-neon-gemm--raw-exp)
[![Parity](https://img.shields.io/badge/StataNow%20csdid%201.81-Class%20A%20%3C1e--12-1E293B?style=flat-square)](#3-exact-17-digit-verification-against-live-statanow-se)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20csdid-383%C3%97%20Compute%20%7C%202.60%C3%97%20vs.%20C%20--O3%20(1c)-9A3412?style=flat-square)](#1-headline-benchmarks-exact-same-apple-m4--apple-m5)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=flat-square)](LICENSE)

![stagdid-silicon](assets/header.jpg)

</div>

**`stagdid-silicon`** compiles modern staggered Difference-in-Differences directly from mathematical specification to **one `33,148-byte` (`32.37 KiB`) standalone Apple Silicon Mach-O executable** (`2,964` raw 32-bit ARM64 + 128-bit NEON FP64 instruction words, inline SHA-256 `LC_CODE_SIGNATURE`, zero compiler, zero `libc`, zero `libm`, empty `nm -u`, direct XNU `svc #0x80` traps).

It implements two distinct staggered-adoption estimators side-by-side:

1. **Callaway & Sant'Anna (2021)** group-time $\text{ATT}(g, t)$ across all three outcome/treatment specifications — **unconditional** (`mode 0`), **regression adjustment** (`reg`, `mode 1`), and **Sant'Anna & Zhao (2020) improved doubly-robust** (`drimp`: inverse probability tilting via pure raw ARM64 Newton-Raphson + `exp()` at `2.2e-16` accuracy, followed by WLS, `mode 2`) — with both **never-treated** and **not-yet-treated** controls (`+4`), exact unit-level influence functions $\Psi_{i,(g,t)}$, overall `simple` aggregation, dynamic event-study aggregation $\hat{\theta}_{\text{ES}}(e)$ with cohort-weight estimation uncertainty, and a **4×4 register-blocked 128-bit NEON FP64 multiplier bootstrap (`B = 9,999`, Rademacher or Mammen)** for simultaneous 95% uniform confidence bands ($\hat{c}_{0.95}$).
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

### Panel A: Head-to-Head on the Exact Same Apple M4 Mac Mini (`benchmarks/results_stata_mm4.json`)

Measured against live **StataNow SE** running **`csdid v1.81`** (`drimp`, `wboot reps(9999) rseed(42)`, `estat simple`, `estat event`) and **`did_imputation` (Nov 22, 2023)** over native double-precision `.dta` files. **Compute-only** and **full end-to-end (batch)** latencies are reported separately.

| Workload (Exact Same Apple M4) | Raw ARM64 `silicon_stagdid` (`32.37 KiB`, 1 core) | Matched `clang -O3` (`49.6 KiB`, 1 core) | Multi-Core `clang -O3` (`pthread`, 10 cores) | Live StataNow SE Compute-Only (`.dta` in RAM) | Live StataNow SE Full Batch (Load + Run) | Speedup vs. Stata (Compute / Batch) |
|---|---:|---:|---:|---:|---:|---:|
| **1. Real BACI × WTO 60k**<br>`3,000` pairs × `20` yrs · `8` cohorts · `152` cells · `30` horizons · `B = 9,999` | **97.13 ms** comp<br>**102.38 ms** e2e<br>*(6.31 MiB RAM)* | 252.15 ms comp<br>256.14 ms e2e<br>*(6.39 MiB RAM)* | **72.23 ms** comp<br>**76.72 ms** e2e<br>*(7.41 MiB RAM)* | 37,242.5 ms | 37,339.4 ms<br>*(199.68 MiB RAM)* | **383.4×** comp<br>**364.7×** e2e<br>*(31.6× less RAM)* |
| **2. Canonical `mpdta` DRIMP**<br>`500` counties × `5` yrs · `3` cohorts · `12` cells · `7` horizons · `B = 9,999` | **6.74 ms** comp<br>**10.73 ms** e2e<br>*(1.58 MiB RAM)* | 11.64 ms comp<br>23.36 ms e2e<br>*(1.61 MiB RAM)* | **2.92 ms** comp<br>**7.11 ms** e2e<br>*(1.89 MiB RAM)* | 741.0 ms | 812.5 ms<br>*(41.28 MiB RAM)* | **110.0×** comp<br>**75.8×** e2e<br>*(26.1× less RAM)* |
| **3. Canonical `mpdta` BJS24**<br>Overall + horizons `0..3` (`did_imputation`) | **0.253 ms** comp<br>**3.22 ms** e2e<br>*(1.45 MiB RAM)* | **0.207 ms** comp<br>**3.03 ms** e2e<br>*(1.50 MiB RAM)* | — | 310.0 ms | 385.9 ms<br>*(39.00 MiB RAM)* | **1,225×** comp<br>**119.8×** e2e<br>*(26.9× less RAM)* |

### Panel B: 4-Way Comparison on Apple M5 (`benchmarks/results_apple_m5.json`)

| Workload (Apple M5, 10 cores) | Raw ARM64 (`32.37 KiB`, 1 core) | `clang -O3` (`49.6 KiB`, 1 core) | `clang -O3` Multi-Core (10 threads) | Python NumPy / Accelerate BLAS |
|---|---:|---:|---:|---:|
| **BACI × WTO 60k (`DRIMP`, `B = 9,999`)** | **116.93 ms** comp / **122.78 ms** e2e<br>*(6.36 MiB RAM)* | 284.24 ms comp / 289.04 ms e2e<br>*(2.43× slower · 6.44 MiB)* | **62.40 ms** comp / **66.49 ms** e2e<br>*(1.87× faster · 7.45 MiB)* | 120.67 ms comp / 175.46 ms e2e<br>*(54.3× more RAM: 345.3 MiB)* |
| **Canonical `mpdta` (`DRIMP`, `B = 9,999`)** | **6.95 ms** comp / **10.77 ms** e2e<br>*(1.62 MiB RAM)* | 12.31 ms comp / 16.34 ms e2e<br>*(1.77× slower · 1.67 MiB)* | **3.28 ms** comp / **7.17 ms** e2e<br>*(2.12× faster · 1.97 MiB)* | 13.02 ms comp / 68.15 ms e2e<br>*(50.7× more RAM: 82.1 MiB)* |
| **Canonical `mpdta` (`BJS24`)** | **0.318 ms** comp / **4.34 ms** e2e<br>*(1.50 MiB RAM)* | **0.259 ms** comp / **4.25 ms** e2e<br>*(1.23× faster · 1.53 MiB)* | — | 1.54 ms comp / 54.16 ms e2e<br>*(19.9× more RAM: 29.9 MiB)* |

**Why single-core Raw ARM64 beats `clang -O3 -mcpu=native` by `2.43×–2.60×`:** the `B = 9,999` multiplier bootstrap reduces to a dense matrix-vector/matrix product $T_{\text{boot}} = W \cdot \widetilde{\Psi}^\top$. Our raw ARM64 kernel tiles 4 event-study horizons × 4 bootstrap replications directly into **16 dedicated 128-bit NEON FP64 accumulators (`v16..v31`)**, executing 16 `fmla.2d` instructions (32 FP64 FLOPs) per 8 vector loads (`v0..v7`), whereas `clang -O3`'s scalar/auto-vectorized `1×4` loop streams `W` four times more frequently.

---

## 2. Parity Standard & Verification Classes

| Estimator Component | Parity Class | Verification Target | Observed Max Error |
|---|---|---|---|
| CS21 `uncond` & `reg` ($\text{ATT}(g,t)$, `simple`, `event`, analytic SEs) | **Class A** (closed form) | Live StataNow SE `csdid v1.81` (`mpdta`) | **`< 1.5e-16`** |
| CS21 `drimp` ($\text{ATT}(g,t)$, `simple`, `event`, analytic SEs) | **Class A / B** (convex IPT + WLS) | Live StataNow SE `csdid v1.81` (`mpdta` & `baci_wto_60k`) | **`5.1e-17` (ATT)** · **`1.5e-12` (SE)** |
| Multiplier Bootstrap (`CBAND_CRIT_ES`, `B = 9,999`, Rademacher & Mammen) | **Class C** (shared SplitMix64 draws) | Matched `clang -O3` (1c & MT) + Python NumPy | **`3.6e-15` (`mpdta`)** · **`2.0e-14` (`60k`)** |
| BJS24 Imputation DiD (`overall` & `tau0..tau3` + Theorem 3 SE) | **Class A** (exact FP64) | Exact FP64 `clang -O3` & Python `lstsq` | **`6.9e-18`** |

---

## 3. Exact 17-Digit Verification Against Live StataNow SE

All outputs from `build/silicon_stagdid` are formatted to **17 fractional digits** using an exact single-rounding FMA split (`_print_f64_17`, max relative error `6.9e-18`) so parity can be audited well past `1e-10`.

### Panel A: Canonical `mpdta` (500 US Counties × 5 Years, `data/mpdta_stata_oracle.json`)

| Mode (`csdid v1.81`) | Parameter | Live StataNow SE `csdid v1.81` | Raw ARM64 `silicon_stagdid` | Abs Error |
|---|---|---:|---:|---:|
| `uncond` (never-treated) | `ATT_SIMPLE` / `SE` | `-0.039951275155177012` / `0.012034012770185417` | `-0.03995127515517696` / `0.01203401277018542` | `4.9e-17` / `3.5e-18` |
| `uncond` (`notyet`) | `ATT_SIMPLE` / `SE` | `-0.039763625623044391` / `0.012052424787341885` | `-0.03976362562304433` / `0.01205242478734188` | `6.2e-17` / `5.2e-18` |
| `reg` (`lpop`, never-treated) | `ATT_SIMPLE` / `SE` | `-0.041968612421543879` / `0.011444829768215077` | `-0.04196861242154380` / `0.01144482976821507` | `7.6e-17` / `3.5e-18` |
| `reg` (`lpop`, `notyet`) | `ATT_SIMPLE` / `SE` | `-0.041374769792340498` / `0.011377161355887873` | `-0.04137476979234044` / `0.01137716135588786` | `5.6e-17` / `1.7e-17` |
| `drimp` (`lpop`, never-treated) | `ATT_SIMPLE` / `SE` | `-0.041757728736328201` / `0.011500833109845961` | `-0.04175772873632815` / `0.01150083310972639` | `4.9e-17` / `1.2e-13` |
| `drimp` (`lpop`, never-treated) | `ATT_ES(e = 0)` / `SE` | `-0.021063953704520938` / `0.011493312326144858` | `-0.02106395370452090` / `0.01149331232606794` | `3.8e-17` / `7.7e-14` |
| `drimp` (`lpop`, never-treated) | `ATT_ES(e = +2)` / `SE` | `-0.14045363519843396` / `0.035372972005724007` | `-0.14045363519843390` / `0.03537297200426191` | `5.6e-17` / `1.5e-12` |
| `baci_wto_60k` (`drimp`, 60k rows) | `ATT_SIMPLE` / `SE` | `0.135637` / `0.0227754` *(6-digit table)* | `0.13563699769181944` / `0.02277543517181288` | exact to printed digits |

### Panel B: BJS24 Precision Finding (`did_imputation.ado` Default `float` vs. Exact FP64)

On `mpdta`, `build/silicon_stagdid data/mpdta_csdid.bin 3` matches exact FP64 `clang -O3` and Python `np.linalg.lstsq` to **`6.9e-18`** (`ATT_OVERALL = -0.04770991827845375`, `SE = 0.01322248865001634`). Against Stata's official `did_imputation.ado` (Nov 22, 2023), running under Stata's default `set type float` introduces a `~1.3e-7` gap (`-0.047710051`) because lines 354 and 393 of `did_imputation.ado` execute `gen \`Y0' = 0` and `gen \`effect' = \`Y' - \`Y0'` without `double`. Enabling `set type double` in Stata immediately drops the gap to `6.6e-9` (the residual `reghdfe` tolerance `1e-8`) and brings the BJS SE within `1.3e-13`.

---

## 4. Real Primary-Source Datasets (`data/manifest.json`)

Zero synthetic or mock data. Every binary is generated deterministically by `scripts/build_data.py` and verified by SHA-256 in `scripts/verify.sh`:

1. **`data/mpdta_csdid.bin`** (`28,128 B`) — Canonical Callaway & Sant'Anna (2021) county teen employment & minimum wage panel (`500` US counties × `5` years, 2003–2007, `2,500` rows, `3` cohorts `{2004, 2006, 2007}`, baseline covariate `lpop`), sourced from the official `drdid`/`csdid` `mpdta.dta` distribution.
2. **`data/baci_wto_60k.bin`** (`528,288 B`) — Real CEPII BACI HS92 bilateral trade panel (`3,000` balanced country pairs × `20` years, 2004–2023 = `60,000` rows) paired with official WTO member accession years (`8` cohorts: 2005 SAU, 2007 VNM/TON, 2008 UKR/CPV, 2012 RUS/MNE/WSM/VUT, 2013 LAO/TJK, 2014 YEM, 2015 KAZ/SYC, 2016 AFG/LBR; `152` `ATT(g,t)` cells; `30` event-study horizons `e = -12..+17`). Outcome: $\log(\text{bilateral exports})$; baseline covariate: $\log(1 + \text{2004 continuing HS6 products})$. Estimated overall post-accession effect: $\widehat{\text{ATT}}_{\text{simple}} = +0.1356$ ($\widehat{\text{SE}} = 0.0228$, $z = 5.95$, uniform 95% band critical value $\hat{c}_{0.95} = 2.999$).

---

## 5. Inside the `33,148-Byte` Binary: 4×4 NEON GEMM & Raw `exp()`

- **Binary footprint:** `33,148 bytes` (`32.37 KiB`), `2,964` raw AArch64 + NEON instruction words, `520 B` rodata, inline SHA-256 `LC_CODE_SIGNATURE` (`codesign -vvv` valid), `nm -u` completely empty, zero `mov x*, sp` instructions, zero third-party libraries.
- **Pure raw ARM64 FP64 `exp(x)` (`_exp_f64`):** Cody-Waite $\ln(2)$ split range reduction + degree-13 Horner FMA polynomial + IEEE-754 $2^k$ exponent bit shift (`2.20e-16` max relative error on `[-30, 30]`, zero `libm`).
- **Actual live `otool -tv build/silicon_stagdid` disassembly of the 4×4 NEON bootstrap core (`0x1000026e8..0x100002750`):**

```asm
00000001000026e8  lsr       x11, x20, #1          ; N_pad / 2 NEON 128-bit FP64 pairs
00000001000026ec  ldr       q0, [x0], #0x10       ; Psi_tilde[j+0, i:i+2]
00000001000026f0  ldr       q1, [x1], #0x10       ; Psi_tilde[j+1, i:i+2]
00000001000026f4  ldr       q2, [x2], #0x10       ; Psi_tilde[j+2, i:i+2]
00000001000026f8  ldr       q3, [x3], #0x10       ; Psi_tilde[j+3, i:i+2]
00000001000026fc  ldr       q4, [x4], #0x10       ; W_boot[b+0, i:i+2]
0000000100002700  ldr       q5, [x5], #0x10       ; W_boot[b+1, i:i+2]
0000000100002704  ldr       q6, [x6], #0x10       ; W_boot[b+2, i:i+2]
0000000100002708  ldr       q7, [x7], #0x10       ; W_boot[b+3, i:i+2]
000000010000270c  fmla.2d   v16, v0, v4           ; 4x4 outer product -> v16..v31
...                                               ; (16 fmla.2d = 32 FP64 FLOPs / iter)
0000000100002748  fmla.2d   v31, v3, v7
000000010000274c  subs      x11, x11, #0x1
0000000100002750  b.ne      0x1000026ec
```

---

## 6. Honest Scope: Not Supported & Where This Repo Loses

- **Where `silicon_stagdid` loses:**
  - **Multi-core C (`c_stagdid_mt`)** uses all 10 Apple Silicon cores via `pthreads` and beats our single-core raw ARM64 binary by **`1.34×` on M4 (`72.2 ms` vs. `97.1 ms`)** and **`1.87×` on M5 (`62.4 ms` vs. `116.9 ms`)** on the 60k `B = 9,999` bootstrap. Raw ARM64 stays single-threaded to avoid linking `libpthread`.
  - On the tiny **BJS24 `mpdta`** run (`0.25 ms` compute), scalar `clang -O3` (`0.21 ms`) edges out raw ARM64 by `1.22×` because the 2,500-row MAP loop is not SIMD-vectorized.
- **Not supported in v0.1.0:**
  - Repeated cross-sections (`panel` only; balanced panels with equally spaced periods).
  - Unbalanced panels with missing unit-period cells, sampling weights, or cluster-level aggregation above the unit `i`.
  - Anticipation periods ($\delta > 0$), universal pre-treatment base (`long2`), inverse-probability-weighted (`ipw`/`stdipw`) without outcome regression, or time-varying covariates in BJS24 (`mode 3` is unconditional TWFE imputation).
  - Sun & Abraham (2021) `eventstudyinteract` (distinct IW estimator; not implemented in this binary).

---

## 7. Reproduce Everything

```bash
# Run all 6 verification gates (zero .github/workflows, emit silicon binary, compile C baselines,
# ruff lint, 23 pytest parity/encoder/hygiene tests, SHA-256 dataset manifest verification):
bash scripts/verify.sh

# Run local Apple Silicon benchmark suite:
uv run --with numpy python3 benchmarks/run_benchmarks.py

# Regenerate dual-panel publication chart (assets/benchmark_stagdid.png):
uv run --with numpy,matplotlib python3 benchmarks/make_charts.py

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
- Rios-Avila, F., Callaway, B., & Sant'Anna, P. H. C. (2021). `csdid` (Stata v1.81).
