"""Build real primary-source C2SDID01 binary datasets and SHA-256 manifest.

Datasets:
  1. data/mpdta_csdid.bin — Canonical Callaway & Sant'Anna (2021) county teen
     employment & minimum wage panel (500 US counties x 5 years = 2,500 rows,
     2003-2007, 3 cohorts: 2004, 2006, 2007, baseline covariate: lpop).
  2. data/baci_wto_60k.bin — Real CEPII BACI bilateral trade panel paired with
     official WTO member accession years (3,000 balanced country pairs x 20 years
     = 60,000 rows, 2004-2023, 8 real WTO accession cohorts: 2005, 2007, 2008,
     2012, 2013, 2014, 2015, 2016; outcome: log bilateral exports; baseline
     covariate: log 2004 continuing HS6 product count).

Binary layout (C2SDID01, all little-endian):
  - Header (64 bytes):
      magic      char[8]  "C2SDID01"
      N_units    uint64
      T_periods  uint64
      K_covs     uint64
      n_cohorts  uint64
      B_boot     uint64
      seed       uint64
      flags      uint64   (bits 0..1: 0=uncond, 1=reg, 2=drimp, 3=bjs;
                           bit 2: 0=never-treated, 1=not-yet-treated;
                           bit 3: 0=Rademacher, 1=Mammen)
  - t_vals[T_periods]          int64
  - cohort_vals[n_cohorts]     int64
  - g_unit[N_units]            int64  (0 = never-treated)
  - Y[T_periods * N_units]     float64 (period-major: Y[t * N_units + i])
  - X[K_covs * N_units]        float64 (covariate-major: X[k * N_units + i])
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MAGIC = b"C2SDID01"

# Official WTO accession years (WTO.org) for accessions during 2005-2016
WTO_ACCESSIONS = {
    "SAU": 2005,
    "VNM": 2007,
    "TON": 2007,
    "UKR": 2008,
    "CPV": 2008,
    "RUS": 2012,
    "MNE": 2012,
    "WSM": 2012,
    "VUT": 2012,
    "LAO": 2013,
    "TJK": 2013,
    "YEM": 2014,
    "SYC": 2015,
    "KAZ": 2015,
    "LBR": 2016,
    "AFG": 2016,
}


def write_c2sdid01(
    out_path: pathlib.Path,
    t_vals: np.ndarray,
    cohort_vals: np.ndarray,
    g_unit: np.ndarray,
    Y_tn: np.ndarray,
    X_kn: np.ndarray,
    B_boot: int = 9999,
    seed: int = 42,
    flags: int = 2,
) -> dict:
    T_periods, N_units = Y_tn.shape
    K_covs = X_kn.shape[0]
    n_cohorts = len(cohort_vals)
    assert len(t_vals) == T_periods
    assert len(g_unit) == N_units
    assert X_kn.shape == (K_covs, N_units)

    hdr = struct.pack(
        "<8sQQQQQQQ",
        MAGIC,
        N_units,
        T_periods,
        K_covs,
        n_cohorts,
        B_boot,
        seed,
        flags,
    )
    payload = (
        hdr
        + np.ascontiguousarray(t_vals, dtype="<i8").tobytes()
        + np.ascontiguousarray(cohort_vals, dtype="<i8").tobytes()
        + np.ascontiguousarray(g_unit, dtype="<i8").tobytes()
        + np.ascontiguousarray(Y_tn, dtype="<f8").tobytes()
        + np.ascontiguousarray(X_kn, dtype="<f8").tobytes()
    )
    out_path.write_bytes(payload)
    return {
        "file": str(out_path.relative_to(REPO_ROOT)),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "N_units": int(N_units),
        "T_periods": int(T_periods),
        "N_rows": int(N_units * T_periods),
        "K_covs": int(K_covs),
        "n_cohorts": int(n_cohorts),
        "n_att_gt_cells": int(n_cohorts * (T_periods - 1)),
        "B_boot": int(B_boot),
        "seed": int(seed),
        "default_flags": int(flags),
    }


def build_mpdta() -> dict:
    raw_csv = DATA_DIR / "mpdta_raw.csv"
    if not raw_csv.is_file():
        raise FileNotFoundError(f"Missing {raw_csv}")
    df = pd.read_csv(raw_csv).sort_values(["countyreal", "year"]).reset_index(drop=True)
    years = np.array(sorted(df["year"].unique()), dtype=np.int64)
    units = df["countyreal"].unique()
    N = len(units)
    T = len(years)
    assert N == 500 and T == 5

    Y_nt = df["lemp"].to_numpy(dtype=np.float64).reshape(N, T)
    Y_tn = np.ascontiguousarray(Y_nt.T)
    X_lpop = df.groupby("countyreal", sort=True)["lpop"].first().to_numpy(dtype=np.float64)
    g_unit = df.groupby("countyreal", sort=True)["first_treat"].first().to_numpy(dtype=np.int64)
    cohorts = np.array(sorted(int(g) for g in np.unique(g_unit) if g > 0), dtype=np.int64)

    meta = write_c2sdid01(
        DATA_DIR / "mpdta_csdid.bin",
        t_vals=years,
        cohort_vals=cohorts,
        g_unit=g_unit,
        Y_tn=Y_tn,
        X_kn=X_lpop.reshape(1, N),
        B_boot=9999,
        seed=42,
        flags=2,  # default CS21 DRIMP never-treated Rademacher
    )
    meta["source"] = (
        "Callaway & Sant'Anna (2021) mpdta: 500 US counties x 5 years (2003-2007), "
        "QWI county teen employment (lemp) & US Census log population (lpop), "
        "from https://friosavila.github.io/playingwithstata/drdid/mpdta.dta"
    )
    meta["role"] = (
        "Canonical parity oracle benchmark (verified against StataNow SE csdid 1.81 & did_imputation)"
    )
    return meta


def build_baci_wto_60k() -> dict:
    baci_parquet = pathlib.Path.home() / "tradeweave" / "data" / "parquet" / "bilateral_metrics.parquet"
    if not baci_parquet.is_file():
        raise FileNotFoundError(f"Missing primary BACI parquet: {baci_parquet}")

    df = pd.read_parquet(baci_parquet)
    df = df[df["year"].between(2004, 2023) & df["v_prev"].notna() & (df["v_prev"] > 0)].copy()
    df["pair"] = df["ex_iso"].astype(str) + "_" + df["im_iso"].astype(str)
    counts = df.groupby("pair")["year"].nunique()
    bal_pairs = sorted(counts[counts == 20].index.tolist())
    df = df[df["pair"].isin(bal_pairs)].copy()

    # Determine real WTO accession cohort per pair (earliest accession in 2005-2016)
    pair_df = df[["pair", "ex_iso", "im_iso"]].drop_duplicates().sort_values("pair").reset_index(drop=True)
    g_list = []
    for ex, im in zip(pair_df["ex_iso"], pair_df["im_iso"]):
        ys = [y for y in (WTO_ACCESSIONS.get(ex, 0), WTO_ACCESSIONS.get(im, 0)) if y > 0]
        g_list.append(min(ys) if ys else 0)
    pair_df["g"] = np.array(g_list, dtype=np.int64)

    # Deterministic selection: 1,500 real treated pairs (all cohorts represented proportionally)
    # + 1,500 real never-treated pairs = 3,000 units x 20 years = 60,000 real observations
    treated_df = pair_df[pair_df["g"] > 0].sort_values(["g", "pair"]).reset_index(drop=True)
    control_df = pair_df[pair_df["g"] == 0].sort_values("pair").reset_index(drop=True)

    # Proportional deterministic stride within each cohort summing to exactly 1,500
    cohorts = sorted(treated_df["g"].unique().tolist())
    chosen_treated = []
    total_treated_avail = len(treated_df)
    quota_rem = 1500
    for idx_c, g in enumerate(cohorts):
        sub_c = treated_df[treated_df["g"] == g]
        if idx_c == len(cohorts) - 1:
            take = quota_rem
        else:
            take = max(1, round(1500 * len(sub_c) / total_treated_avail))
            take = min(take, len(sub_c), quota_rem - (len(cohorts) - 1 - idx_c))
        quota_rem -= take
        chosen_treated.append(sub_c.iloc[:take])
    sel_treated = pd.concat(chosen_treated, ignore_index=True)
    sel_control = control_df.iloc[:1500]
    sel_pairs = (
        pd.concat([sel_treated, sel_control], ignore_index=True)
        .sort_values("pair")
        .reset_index(drop=True)
    )
    assert len(sel_pairs) == 3000

    sub = df[df["pair"].isin(sel_pairs["pair"])].sort_values(["pair", "year"]).reset_index(drop=True)
    years = np.array(sorted(sub["year"].unique()), dtype=np.int64)
    N = 3000
    T = 20
    assert len(sub) == N * T and len(years) == T

    v_tot = sub["v_prev"].to_numpy(dtype=np.float64) + np.nan_to_num(
        sub["v_new"].to_numpy(dtype=np.float64), nan=0.0
    )
    y_nt = np.log(np.maximum(v_tot, 1e-6)).reshape(N, T)
    Y_tn = np.ascontiguousarray(y_nt.T)

    # Baseline 2004 covariate: log(1 + n_continuing_2004)
    base_2004 = sub[sub["year"] == 2004].sort_values("pair")
    x_base = np.log1p(np.maximum(base_2004["n_continuing"].to_numpy(dtype=np.float64), 0.0))
    g_unit = sel_pairs["g"].to_numpy(dtype=np.int64)
    cohort_vals = np.array(cohorts, dtype=np.int64)

    # Also write a compact CSV for StataNow SE head-to-head benchmarking (gitignored .dta generated on mm4)
    # Keep only the verified binary committed in data/
    meta = write_c2sdid01(
        DATA_DIR / "baci_wto_60k.bin",
        t_vals=years,
        cohort_vals=cohort_vals,
        g_unit=g_unit,
        Y_tn=Y_tn,
        X_kn=x_base.reshape(1, N),
        B_boot=9999,
        seed=42,
        flags=2,
    )
    meta["source"] = (
        "Real CEPII BACI HS92 bilateral trade panel (2004-2023, 3,000 balanced country pairs x 20 years = "
        "60,000 rows) paired with official WTO member accession years (2005, 2007, 2008, 2012, 2013, 2014, "
        "2015, 2016); y = log(v_prev + v_new), x0 = log(1 + n_continuing_2004)."
    )
    meta["role"] = "Large-scale multi-cohort panel throughput & B=9,999 multiplier bootstrap benchmark"
    return meta


def parse_stata_oracle_json() -> dict:
    txt = DATA_DIR / "mpdta_stata_oracle.txt"
    parsed: dict[str, list[float]] = {}
    for line in txt.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            parsed[parts[0]] = [float(x) for x in parts[1:]]
    out_json = DATA_DIR / "mpdta_stata_oracle.json"
    out_json.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    raw = out_json.read_bytes()
    return {
        "file": str(out_json.relative_to(REPO_ROOT)),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": (
            "StataNow SE csdid v1.81 & did_imputation (Nov 22, 2023) live 17-digit outputs on mpdta.dta"
        ),
        "role": "Exact 17-digit parity verification oracle",
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mpdta_meta = build_mpdta()
    baci_meta = build_baci_wto_60k()
    oracle_meta = parse_stata_oracle_json()

    raw_csv = DATA_DIR / "mpdta_raw.csv"
    raw_csv_bytes = raw_csv.read_bytes()
    raw_csv_meta = {
        "file": str(raw_csv.relative_to(REPO_ROOT)),
        "size_bytes": len(raw_csv_bytes),
        "sha256": hashlib.sha256(raw_csv_bytes).hexdigest(),
        "source": "Exported directly from https://friosavila.github.io/playingwithstata/drdid/mpdta.dta",
        "role": "Primary-source canonical CSV for mpdta parity",
    }

    manifest = {
        "schema": "stagdid-silicon-manifest-v1",
        "binary_format": "C2SDID01",
        "files": [mpdta_meta, baci_meta, raw_csv_meta, oracle_meta],
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
