"""Build real primary-source C2SDID01 binary datasets and SHA-256 manifest.

Datasets:
  1. data/mpdta_csdid.bin — Canonical Callaway & Sant'Anna (2021) county teen
     employment & minimum wage panel (500 US counties x 5 years = 2,500 rows,
     2003-2007, 3 cohorts: 2004, 2006, 2007, baseline covariate: lpop).
  2. data/baci_wto_60k.bin — Genuine CEPII BACI HS96 V202601 bilateral pair-year
     trade panel paired with official WTO member accession years (3,000 balanced
     directed country pairs x 20 years = 60,000 rows, 2004-2023, 8 real mutual-WTO
     entry cohorts: 2005, 2007, 2008, 2012, 2013, 2014, 2015, 2016; 1,500 treated
     pairs + 1,500 strictly never-mutually-WTO control pairs; outcome: log bilateral
     exports total_value; pre-sample baseline covariate: log 2003 bilateral exports).
     Every single one of the 3,000 pairs has a distinct 20-year bilateral trade history.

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

import argparse
import hashlib
import json
import pathlib
import struct

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MAGIC = b"C2SDID01"

CEPII_BACI_URL = "https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37"

# Complete audited WTO membership classification through Dec 31, 2023 (wto.org):
# 144 pre-2004 WTO members appearing in BACI (Liechtenstein merged with CHE; EU is supranational)
PRE_2004_WTO = frozenset(
    {
        "AGO", "ALB", "ARE", "ARG", "ARM", "ATG", "AUS", "AUT", "BDI", "BEL", "BEN", "BFA",
        "BGD", "BGR", "BHR", "BLZ", "BOL", "BRA", "BRB", "BRN", "BWA", "CAF", "CAN", "CHE",
        "CHL", "CHN", "CIV", "CMR", "COD", "COG", "COL", "CRI", "CUB", "CYP", "CZE", "DEU",
        "DJI", "DMA", "DNK", "DOM", "ECU", "EGY", "ESP", "EST", "FIN", "FJI", "FRA", "GAB",
        "GBR", "GEO", "GHA", "GIN", "GMB", "GNB", "GRC", "GRD", "GTM", "GUY", "HKG", "HND",
        "HRV", "HTI", "HUN", "IDN", "IND", "IRL", "ISL", "ISR", "ITA", "JAM", "JOR", "JPN",
        "KEN", "KGZ", "KNA", "KOR", "KWT", "LCA", "LKA", "LSO", "LTU", "LUX", "LVA", "MAC",
        "MAR", "MDA", "MDG", "MDV", "MEX", "MKD", "MLI", "MLT", "MMR", "MNG", "MOZ", "MRT",
        "MUS", "MWI", "MYS", "NAM", "NER", "NGA", "NIC", "NLD", "NOR", "NZL", "OMN", "PAK",
        "PAN", "PER", "PHL", "PNG", "POL", "PRT", "PRY", "QAT", "ROU", "RWA", "S19", "SEN",
        "SGP", "SLB", "SLE", "SLV", "SUR", "SVK", "SVN", "SWE", "SWZ", "TCD", "TGO", "THA",
        "TTO", "TUN", "TUR", "TZA", "UGA", "URY", "USA", "VCT", "VEN", "ZAF", "ZMB", "ZWE",
    }
)

# 2004 accessions (Nepal Apr 2004, Cambodia Oct 2004) — excluded (treated in base year 2004)
WTO_ACCESSIONS_2004 = frozenset({"NPL", "KHM"})

# Official WTO accession years during 2005-2016 (16 countries)
WTO_ACCESSIONS_2005_2016 = {
    "SAU": 2005,
    "VNM": 2007,
    "TON": 2007,
    "UKR": 2008,
    "CPV": 2008,
    "MNE": 2012,
    "WSM": 2012,
    "RUS": 2012,
    "VUT": 2012,
    "LAO": 2013,
    "TJK": 2013,
    "YEM": 2014,
    "SYC": 2015,
    "KAZ": 2015,
    "LBR": 2016,
    "AFG": 2016,
}

# Sovereign states strictly outside the WTO through Dec 31, 2023
# (Comoros & Timor-Leste joined Aug 2024, outside our 2004-2023 estimation window)
NON_WTO_THROUGH_2023 = frozenset(
    {
        "AND", "AZE", "BHS", "BIH", "BLR", "BTN", "COM", "DZA", "ERI", "ETH", "FSM", "GNQ",
        "IRN", "IRQ", "KIR", "LBN", "LBY", "MCO", "MHL", "NRU", "PLW", "PRK", "PSE", "SDN",
        "SMR", "SOM", "SRB", "SSD", "STP", "SYR", "TKM", "TLS", "TUV", "UZB", "VAT",
    }
)

CODED_SOVEREIGN_ISOS = (
    PRE_2004_WTO | WTO_ACCESSIONS_2004 | frozenset(WTO_ACCESSIONS_2005_2016) | NON_WTO_THROUGH_2023
)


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
        flags=2,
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


def _load_baci_bilateral_year(baci_dir: pathlib.Path) -> tuple[pd.DataFrame, dict]:
    """Load genuine (year, exporter_code, importer_code, total_value) flows from BACI HS96 V202601.

    Supports either:
      - Pre-aggregated Hive parquet layout: <baci_dir>/bilateral_year/year=YYYY/*.parquet
        plus <baci_dir>/countries.parquet (and optional MANIFEST.json), OR
      - Raw CEPII BACI HS96 V202601 CSVs: BACI_HS96_Y{2003..2023}_V202601.csv plus
        country_codes_V202601.csv.
    """
    parquet_dir = baci_dir / "bilateral_year"
    countries_pq = baci_dir / "countries.parquet"
    if parquet_dir.is_dir() and countries_pq.is_file():
        countries = pd.read_parquet(countries_pq)
        c_map = countries.set_index("code")["iso3"].to_dict()
        year_frames = []
        hasher = hashlib.sha256()
        for yr in range(2003, 2024):
            yfiles = sorted((parquet_dir / f"year={yr}").glob("*.parquet"))
            if not yfiles:
                raise FileNotFoundError(f"Missing BACI bilateral_year partition for year={yr}")
            for yf in yfiles:
                hasher.update(yf.read_bytes())
                df_y = pd.read_parquet(yf)
                df_y["year"] = yr
                year_frames.append(df_y)
        by = pd.concat(year_frames, ignore_index=True)
        by["ex_iso"] = by["exporter_code"].map(c_map)
        by["im_iso"] = by["importer_code"].map(c_map)
        prov = {
            "release": "CEPII BACI HS96 V202601",
            "url": CEPII_BACI_URL,
            "license": "Etalab 2.0 (Open Licence 2.0)",
            "source_zip_sha256_prefix": "0e9ba49e",
            "countries_parquet_sha256": hashlib.sha256(countries_pq.read_bytes()).hexdigest(),
            "bilateral_year_2003_2023_sha256": hasher.hexdigest(),
        }
        manifest_path = baci_dir / "MANIFEST.json"
        if manifest_path.is_file():
            m = json.loads(manifest_path.read_text(encoding="utf-8"))
            prov["source_zip_sha256_prefix"] = m.get("source_zip_sha256_prefix", "0e9ba49e")
            prov["release"] = f"CEPII {m.get('vintage', 'BACI_HS96_V202601')}"
        return by, prov

    # Fallback: raw CEPII BACI HS96 V202601 CSV directory
    cc_csv = baci_dir / "country_codes_V202601.csv"
    if cc_csv.is_file():
        cc = pd.read_csv(cc_csv)
        c_map = cc.set_index("country_code")["country_iso3"].to_dict()
        year_frames = []
        hasher = hashlib.sha256()
        for yr in range(2003, 2024):
            csv_path = baci_dir / f"BACI_HS96_Y{yr}_V202601.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing raw BACI CSV: {csv_path}")
            hasher.update(csv_path.read_bytes())
            raw = pd.read_csv(csv_path, usecols=["t", "i", "j", "v"])
            agg = raw.groupby(["t", "i", "j"], as_index=False)["v"].sum()
            agg.columns = ["year", "exporter_code", "importer_code", "total_value"]
            year_frames.append(agg)
        by = pd.concat(year_frames, ignore_index=True)
        by["ex_iso"] = by["exporter_code"].map(c_map)
        by["im_iso"] = by["importer_code"].map(c_map)
        prov = {
            "release": "CEPII BACI HS96 V202601",
            "url": CEPII_BACI_URL,
            "license": "Etalab 2.0 (Open Licence 2.0)",
            "country_codes_csv_sha256": hashlib.sha256(cc_csv.read_bytes()).hexdigest(),
            "raw_baci_csv_2003_2023_sha256": hasher.hexdigest(),
        }
        return by, prov

    raise FileNotFoundError(
        f"Could not find BACI HS96 V202601 files in {baci_dir}. "
        f"Download BACI_HS96_V202601 from {CEPII_BACI_URL} and pass --baci-dir <path>."
    )


def _classify_mutual_wto(ex: str, im: str) -> int:
    """Mutual WTO membership cohort G_{ij}:
      - Returns g in {2005..2016} iff both partners are WTO members by 2023 and the
        pair becomes mutually WTO members in year g = max(wto_ex, wto_im) >= 2005.
      - Returns 0 iff at least one partner is a sovereign non-WTO state through Dec 31, 2023
        (strictly never mutually WTO during 2004-2023).
      - Returns -1 for 2004 accessions (NPL/KHM) or non-sovereign territories / historical codes.
      - Returns -2 for pairs already mutually WTO before 2004 (excluded from staggered DiD).
    """
    if (
        ex not in CODED_SOVEREIGN_ISOS
        or im not in CODED_SOVEREIGN_ISOS
        or ex in WTO_ACCESSIONS_2004
        or im in WTO_ACCESSIONS_2004
    ):
        return -1
    if ex in NON_WTO_THROUGH_2023 or im in NON_WTO_THROUGH_2023:
        return 0
    g_ex = WTO_ACCESSIONS_2005_2016.get(ex, 1995)
    g_im = WTO_ACCESSIONS_2005_2016.get(im, 1995)
    g_mut = max(g_ex, g_im)
    return g_mut if g_mut >= 2005 else -2


def build_baci_wto_60k(
    baci_dir: pathlib.Path,
    export_csv: pathlib.Path | None = None,
) -> dict:
    by, upstream_prov = _load_baci_bilateral_year(baci_dir)
    by = by[
        by["year"].between(2003, 2023)
        & by["ex_iso"].notna()
        & by["im_iso"].notna()
        & (by["ex_iso"] != by["im_iso"])
        & (by["total_value"] > 0)
    ].copy()
    by["pair"] = by["ex_iso"].astype(str) + "_" + by["im_iso"].astype(str)

    # Require strictly balanced positive bilateral flows for all 21 years (2003 baseline + 2004-2023 panel)
    counts = by.groupby("pair")["year"].nunique()
    bal_pairs = set(counts[counts == 21].index)
    by = by[by["pair"].isin(bal_pairs)].copy()

    pair_df = by[["pair", "ex_iso", "im_iso"]].drop_duplicates().copy()
    pair_df["g"] = [
        _classify_mutual_wto(ex, im) for ex, im in zip(pair_df["ex_iso"], pair_df["im_iso"])
    ]
    # Deterministic SHA-256 hash order (unbiased across country codes, never alphabetical slicing)
    pair_df["hash_order"] = [hashlib.sha256(s.encode("ascii")).hexdigest() for s in pair_df["pair"]]

    treated_df = pair_df[pair_df["g"] >= 2005].sort_values(["g", "hash_order"]).reset_index(drop=True)
    control_df = pair_df[pair_df["g"] == 0].sort_values("hash_order").reset_index(drop=True)

    cohorts = sorted(int(g) for g in treated_df["g"].unique())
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

    sub = by[by["pair"].isin(sel_pairs["pair"])].copy()
    panel = sub[sub["year"].between(2004, 2023)].sort_values(["pair", "year"]).reset_index(drop=True)
    base_2003 = sub[sub["year"] == 2003].sort_values("pair").reset_index(drop=True)

    N = 3000
    T = 20
    years = np.array(sorted(panel["year"].unique()), dtype=np.int64)
    assert len(panel) == N * T and len(years) == T and len(base_2003) == N

    y_nt = np.log(panel["total_value"].to_numpy(dtype=np.float64)).reshape(N, T)
    Y_tn = np.ascontiguousarray(y_nt.T)
    x_base = np.log(base_2003["total_value"].to_numpy(dtype=np.float64))
    g_unit = sel_pairs["g"].to_numpy(dtype=np.int64)
    cohort_vals = np.array(cohorts, dtype=np.int64)

    # Hard data-integrity assertions: 100% distinct bilateral pair histories
    n_distinct_all = len(set(map(tuple, y_nt)))
    n_distinct_ctrl = len(set(map(tuple, y_nt[g_unit == 0])))
    n_distinct_tr = len(set(map(tuple, y_nt[g_unit > 0])))
    assert n_distinct_all == N, f"Duplicate pair histories detected: {n_distinct_all} != {N}"
    assert n_distinct_ctrl == 1500, f"Duplicate control histories: {n_distinct_ctrl} != 1500"
    assert n_distinct_tr == 1500, f"Duplicate treated histories: {n_distinct_tr} != 1500"

    if export_csv is not None:
        pair_to_id = {p: idx + 1 for idx, p in enumerate(sel_pairs["pair"])}
        pair_to_g = dict(zip(sel_pairs["pair"], sel_pairs["g"]))
        pair_to_x0 = dict(zip(sel_pairs["pair"], x_base))
        out_df = pd.DataFrame(
            {
                "unit_id": panel["pair"].map(pair_to_id).astype(int),
                "year": panel["year"].astype(int),
                "first_treat": panel["pair"].map(pair_to_g).astype(int),
                "log_exports": np.log(panel["total_value"].to_numpy(dtype=np.float64)),
                "log_exports_2003": panel["pair"].map(pair_to_x0).astype(float),
            }
        )
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(export_csv, index=False)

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
    meta["upstream_provenance"] = upstream_prov
    meta["distinct_histories"] = {
        "all_units": n_distinct_all,
        "treated_units": n_distinct_tr,
        "control_units": n_distinct_ctrl,
        "control_unique_exporters": int(sel_control["ex_iso"].nunique()),
        "control_unique_importers": int(sel_control["im_iso"].nunique()),
    }
    meta["source"] = (
        "Genuine CEPII BACI HS96 V202601 bilateral pair-year trade flows (total_value summed over HS6 "
        "products per directed exporter-importer pair, 2004-2023, 3,000 balanced pairs x 20 years = "
        "60,000 rows, 3,000/3,000 distinct trajectories) paired with official WTO mutual-membership "
        "entry years (1,500 treated across 8 cohorts 2005-2016 + 1,500 strictly never-mutually-WTO "
        "sovereign controls selected in deterministic SHA-256 hash order; already-mutually-WTO "
        "pre-2004 pairs excluded); y = log(total_value), x0 = log(total_value_2003)."
    )
    meta["role"] = (
        "Large-scale multi-cohort empirical check & B=9,999 multiplier bootstrap compute benchmark "
        "(pair-clustered SEs do not adjust for dyadic exporter/importer network dependence)"
    )
    return meta


def verify_or_parse_stata_oracle_json(oracle_txt: pathlib.Path | None = None) -> dict:
    out_json = DATA_DIR / "mpdta_stata_oracle.json"
    if oracle_txt is not None:
        parsed: dict[str, list[float]] = {}
        for line in oracle_txt.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if parts:
                parsed[parts[0]] = [float(x) for x in parts[1:]]
        out_json.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")
    if not out_json.is_file():
        raise FileNotFoundError(f"Missing Stata oracle JSON: {out_json}")
    raw = out_json.read_bytes()
    return {
        "file": str(out_json.relative_to(REPO_ROOT)),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": (
            "StataNow SE csdid v1.81 & did_imputation (Nov 22, 2023) live 17-digit outputs "
            "on mpdta.dta (reproducible via benchmarks/verify_stata.do)"
        ),
        "role": "Exact 17-digit parity verification oracle",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build C2SDID01 datasets and SHA-256 manifest.")
    parser.add_argument(
        "--baci-dir",
        type=pathlib.Path,
        default=None,
        help="Path to CEPII BACI HS96 V202601 parquet or raw CSV directory.",
    )
    parser.add_argument(
        "--export-baci-csv",
        type=pathlib.Path,
        default=None,
        help="Optional path to export the 60k BACI x WTO panel as CSV for Stata verification.",
    )
    parser.add_argument(
        "--oracle-txt",
        type=pathlib.Path,
        default=None,
        help="Optional raw Stata oracle text file to regenerate data/mpdta_stata_oracle.json.",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    mpdta_meta = build_mpdta()

    if args.baci_dir is not None:
        baci_meta = build_baci_wto_60k(args.baci_dir, export_csv=args.export_baci_csv)
    else:
        # Preserve existing verified manifest metadata if baci_wto_60k.bin is already built
        manifest_path = DATA_DIR / "manifest.json"
        if not (DATA_DIR / "baci_wto_60k.bin").is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"Pass --baci-dir <path> to build data/baci_wto_60k.bin from CEPII BACI HS96 V202601 "
                f"({CEPII_BACI_URL})."
            )
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        baci_meta = next(e for e in prev["files"] if e["file"] == "data/baci_wto_60k.bin")

    oracle_meta = verify_or_parse_stata_oracle_json(args.oracle_txt)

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
        "schema": "stagdid-silicon-manifest-v2",
        "binary_format": "C2SDID01",
        "files": [mpdta_meta, baci_meta, raw_csv_meta, oracle_meta],
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
