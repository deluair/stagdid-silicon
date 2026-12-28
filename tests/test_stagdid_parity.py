"""Class A & Class C numerical parity, Mammen moment, data-integrity, and guard tests.

Verifies build/silicon_stagdid against:
  1. Live StataNow SE csdid v1.81 & did_imputation (data/mpdta_stata_oracle.json)
  2. Matched clang -O3 -mcpu=native baselines:
     - 1x4 scalar-tiled C (build/c_stagdid)
     - 4x4 NEON-blocked C (build/c_stagdid_simd)
     - 4x4 NEON multi-core pthread C (build/c_stagdid_mt)
  3. Python NumPy reference (baselines/python/stagdid_py.py)
  4. Independent Mammen two-point multiplier moments (E[W]=0, E[W^2]=1, E[W^3]=1)
  5. Distinct-history integrity of data/baci_wto_60k.bin (3,000/3,000 distinct pairs)
  6. Malformed/truncated/oversized-K/singular/empty-control input guards across ARM64 & C
"""

from __future__ import annotations

import json
import math
import pathlib
import struct
import subprocess

import numpy as np
import pytest

from baselines.python.stagdid_py import (
    MAMMEN_THRESH,
    generate_multiplier_weights,
    load_c2sdid01,
    solve_stagdid,
)
from silicon.kernel_stagdid import MAMMEN_THRESH as SILICON_MAMMEN_THRESH

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_stagdid"
C_BIN = REPO_ROOT / "build" / "c_stagdid"
CSIMD_BIN = REPO_ROOT / "build" / "c_stagdid_simd"
CMT_BIN = REPO_ROOT / "build" / "c_stagdid_mt"
MPDTA_BIN = REPO_ROOT / "data" / "mpdta_csdid.bin"
BACI_BIN = REPO_ROOT / "data" / "baci_wto_60k.bin"
ORACLE = json.loads((REPO_ROOT / "data" / "mpdta_stata_oracle.json").read_text(encoding="utf-8"))


def _run_kv(binary: pathlib.Path, data_path: pathlib.Path, *extra: str) -> dict[str, float]:
    out = subprocess.check_output([str(binary), str(data_path), *extra], text=True)
    res: dict[str, float] = {}
    for line in out.strip().splitlines():
        k, v = line.split("=", 1)
        res[k] = float(v)
    return res


def _write_synthetic_c2sdid(
    path: pathlib.Path,
    t_vals: np.ndarray,
    cohort_vals: np.ndarray,
    g_unit: np.ndarray,
    Y_tn: np.ndarray,
    X_kn: np.ndarray,
    magic: bytes = b"C2SDID01",
    B_boot: int = 0,
    seed: int = 42,
    flags: int = 2,
) -> None:
    T, N = Y_tn.shape
    K = X_kn.shape[0]
    hdr = struct.pack("<8sQQQQQQQ", magic, N, T, K, len(cohort_vals), B_boot, seed, flags)
    payload = (
        hdr
        + np.ascontiguousarray(t_vals, dtype="<i8").tobytes()
        + np.ascontiguousarray(cohort_vals, dtype="<i8").tobytes()
        + np.ascontiguousarray(g_unit, dtype="<i8").tobytes()
        + np.ascontiguousarray(Y_tn, dtype="<f8").tobytes()
        + np.ascontiguousarray(X_kn, dtype="<f8").tobytes()
    )
    path.write_bytes(payload)


def test_mammen_multiplier_threshold_and_empirical_moments() -> None:
    """Verify exact Mammen threshold p=(1+1/sqrt(5))/2 and empirical moments across 100k draws."""
    p_exact = (1.0 + 1.0 / math.sqrt(5.0)) / 2.0
    assert MAMMEN_THRESH == SILICON_MAMMEN_THRESH
    assert abs(MAMMEN_THRESH / float(1 << 64) - p_exact) < 1e-16

    W = generate_multiplier_weights(B=100, N=1000, seed=42, boot_type=1).ravel()
    assert W.size == 100_000
    assert abs(float(np.mean(W))) < 0.01
    assert abs(float(np.mean(W**2)) - 1.0) < 0.01
    assert abs(float(np.mean(W**3)) - 1.0) < 0.02


def test_baci_60k_genuine_distinct_bilateral_histories() -> None:
    """Verify every single unit in data/baci_wto_60k.bin has a unique 20-year bilateral trajectory."""
    d = load_c2sdid01(BACI_BIN)
    assert d["N"] == 3000 and d["T"] == 20 and d["K"] == 1 and d["n_cohorts"] == 8
    Y_nt = d["Y"].T
    g = d["g_unit"]
    assert int(np.sum(g == 0)) == 1500
    assert int(np.sum(g > 0)) == 1500
    assert len(set(map(tuple, Y_nt))) == 3000
    assert len(set(map(tuple, Y_nt[g == 0]))) == 1500
    assert len(set(map(tuple, Y_nt[g > 0]))) == 1500


@pytest.mark.parametrize(
    ("mode", "oracle_prefix"),
    [
        (0, "UNCOND_NT"),
        (1, "REG_NT"),
        (2, "DRIMP_NT"),
        (4, "UNCOND_NY"),
        (5, "REG_NY"),
    ],
)
def test_mpdta_class_a_parity_against_stata_csdid_181(mode: int, oracle_prefix: str) -> None:
    """Class A: exact < 1e-10 parity vs live StataNow SE csdid v1.81 on all ATT(g,t), simple & event."""
    got = _run_kv(SILICON_BIN, MPDTA_BIN, str(mode), "0")

    assert abs(got["ATT_SIMPLE"] - ORACLE[f"{oracle_prefix}_SIMPLE_B"][0]) < 1e-12
    assert abs(got["SE_SIMPLE"] - ORACLE[f"{oracle_prefix}_SIMPLE_SE"][0]) < 1e-10

    for m in range(12):
        assert abs(got[f"ATT_GT_{m}"] - ORACLE[f"{oracle_prefix}_ATT_GT"][m]) < 1e-12
        assert abs(got[f"SE_GT_{m}"] - ORACLE[f"{oracle_prefix}_SE_GT"][m]) < 1e-10

    for j in range(7):
        assert abs(got[f"ATT_ES_{j}"] - ORACLE[f"{oracle_prefix}_EVENT_B"][j + 2]) < 1e-12
        assert abs(got[f"SE_ES_{j}"] - ORACLE[f"{oracle_prefix}_EVENT_SE"][j + 2]) < 1e-10


@pytest.mark.parametrize("mode", [0, 1, 2, 4, 5, 6, 10])
def test_mpdta_class_c_bootstrap_parity_vs_all_baselines(mode: int) -> None:
    """Class C with shared SplitMix64 draws: full cell, ES & bootstrap parity across all engines."""
    sil = _run_kv(SILICON_BIN, MPDTA_BIN, str(mode), "9999")
    c_ref = _run_kv(C_BIN, MPDTA_BIN, str(mode), "9999")
    csimd_ref = _run_kv(CSIMD_BIN, MPDTA_BIN, str(mode), "9999")
    cmt_ref = _run_kv(CMT_BIN, MPDTA_BIN, str(mode), "9999")
    py_ref = solve_stagdid(load_c2sdid01(MPDTA_BIN), flags_override=mode, B_override=9999)

    assert sil["B_BOOT"] == 9999
    assert sil["COMPUTE_MS"] > 0.0
    for ref in (c_ref, csimd_ref, cmt_ref):
        assert abs(sil["ATT_SIMPLE"] - ref["ATT_SIMPLE"]) < 1e-13
        assert abs(sil["SE_SIMPLE"] - ref["SE_SIMPLE"]) < 1e-13
        assert abs(sil["CBAND_CRIT_ES"] - ref["CBAND_CRIT_ES"]) < 1e-11
        for m in range(12):
            assert abs(sil[f"ATT_GT_{m}"] - ref[f"ATT_GT_{m}"]) < 1e-13
            assert abs(sil[f"SE_GT_{m}"] - ref[f"SE_GT_{m}"]) < 1e-13
        for j in range(7):
            assert abs(sil[f"ATT_ES_{j}"] - ref[f"ATT_ES_{j}"]) < 1e-13
            assert abs(sil[f"SE_ES_{j}"] - ref[f"SE_ES_{j}"]) < 1e-13
    assert abs(sil["CBAND_CRIT_ES"] - py_ref["CBAND_CRIT_ES"]) < 1e-11


def test_mpdta_bjs24_parity_against_all_c_python_and_stata() -> None:
    """BJS (2024) mode 3: verify ARM64, C 1x4, C NEON 4x4, C MT (mode 3 fix!) & Python match."""
    sil = _run_kv(SILICON_BIN, MPDTA_BIN, "3")
    c_ref = _run_kv(C_BIN, MPDTA_BIN, "3")
    csimd_ref = _run_kv(CSIMD_BIN, MPDTA_BIN, "3")
    cmt_ref = _run_kv(CMT_BIN, MPDTA_BIN, "3")
    py_ref = solve_stagdid(load_c2sdid01(MPDTA_BIN), flags_override=3)

    for ref in (c_ref, csimd_ref, cmt_ref):
        assert ref["ESTIMATOR"] == 3.0
        assert abs(sil["ATT_SIMPLE"] - ref["ATT_SIMPLE"]) < 1e-14
        assert abs(sil["SE_SIMPLE"] - ref["SE_SIMPLE"]) < 1e-14
        for j in range(4):
            assert abs(sil[f"ATT_ES_{j}"] - ref[f"ATT_ES_{j}"]) < 1e-14
            assert abs(sil[f"SE_ES_{j}"] - ref[f"SE_ES_{j}"]) < 1e-14

    assert abs(sil["ATT_SIMPLE"] - py_ref["ATT_SIMPLE"]) < 1e-13
    assert abs(sil["SE_SIMPLE"] - py_ref["SE_SIMPLE"]) < 1e-13
    for j in range(4):
        assert abs(sil[f"ATT_ES_{j}"] - ORACLE["BJS_EVENT_B"][j]) < 2.5e-7
        assert abs(sil[f"SE_ES_{j}"] - ORACLE["BJS_EVENT_SE"][j]) < 2.0e-8


def test_baci_60k_drimp_full_cell_and_es_parity_across_all_native_engines() -> None:
    """Genuine 60k BACI x WTO panel: check all 152 ATT(g,t) cells, 30 horizons, B=9,999 & Stata."""
    sil = _run_kv(SILICON_BIN, BACI_BIN, "2", "9999")
    c_ref = _run_kv(C_BIN, BACI_BIN, "2", "9999")
    csimd_ref = _run_kv(CSIMD_BIN, BACI_BIN, "2", "9999")
    cmt_ref = _run_kv(CMT_BIN, BACI_BIN, "2", "9999")

    assert sil["N_UNITS"] == 3000
    assert sil["N_CELLS"] == 152
    assert sil["N_ES"] == 30
    assert int(sil["ES_E_0"]) == -11
    assert int(sil["ES_E_29"]) == 18

    # Verify against live 17-digit StataNow SE csdid v1.81 receipt on the exact same 60k panel
    m4_receipt = json.loads(
        (REPO_ROOT / "benchmarks" / "results_stata_apple_m4.json").read_text(encoding="utf-8")
    )
    assert abs(sil["ATT_SIMPLE"] - m4_receipt["baci_wto_60k_stata_att_simple"]) < 1e-12
    assert abs(sil["SE_SIMPLE"] - m4_receipt["baci_wto_60k_stata_se_simple"]) < 1e-8

    for ref in (c_ref, csimd_ref, cmt_ref):
        assert abs(sil["ATT_SIMPLE"] - ref["ATT_SIMPLE"]) < 1e-12
        assert abs(sil["SE_SIMPLE"] - ref["SE_SIMPLE"]) < 1e-12
        assert abs(sil["CBAND_CRIT_ES"] - ref["CBAND_CRIT_ES"]) < 1e-11
        for m in range(152):
            assert abs(sil[f"ATT_GT_{m}"] - ref[f"ATT_GT_{m}"]) < 1e-12
            assert abs(sil[f"SE_GT_{m}"] - ref[f"SE_GT_{m}"]) < 1e-12
        for j in range(30):
            assert abs(sil[f"ATT_ES_{j}"] - ref[f"ATT_ES_{j}"]) < 1e-12
            assert abs(sil[f"SE_ES_{j}"] - ref[f"SE_ES_{j}"]) < 1e-12


@pytest.mark.parametrize("binary", [SILICON_BIN, C_BIN, CSIMD_BIN, CMT_BIN])
def test_input_bounds_and_numerical_failure_guards(
    binary: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Verify ARM64 & C reject bad magic, truncated payload, K>15, empty control, and singular X."""
    # 1. Bad magic -> exit 4
    bad_magic = tmp_path / "bad_magic.bin"
    _write_synthetic_c2sdid(
        bad_magic,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([0, 0, 2, 2]),
        Y_tn=np.zeros((2, 4)),
        X_kn=np.ones((1, 4)),
        magic=b"BADMAGIC",
    )
    assert subprocess.run([str(binary), str(bad_magic), "0", "0"]).returncode == 4

    # 2. Truncated payload -> exit 5
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(MPDTA_BIN.read_bytes()[:200])
    assert subprocess.run([str(binary), str(trunc), "0", "0"]).returncode == 5

    # 3. Oversized K = 16 (> 15 solver scratchpad capacity) -> exit 5
    big_k = tmp_path / "big_k.bin"
    _write_synthetic_c2sdid(
        big_k,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([0, 0, 2, 2]),
        Y_tn=np.zeros((2, 4)),
        X_kn=np.zeros((16, 4)),
    )
    assert subprocess.run([str(binary), str(big_k), "1", "0"]).returncode == 5

    # 4. Empty never-treated control group -> exit 6
    no_ctrl = tmp_path / "no_ctrl.bin"
    _write_synthetic_c2sdid(
        no_ctrl,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([2, 2, 2, 2]),
        Y_tn=np.ones((2, 4)),
        X_kn=np.arange(4, dtype=np.float64).reshape(1, 4),
    )
    assert subprocess.run([str(binary), str(no_ctrl), "0", "0"]).returncode == 6

    # 5. Singular covariate matrix (constant covariate collinear with intercept) in reg/drimp -> exit 6
    sing = tmp_path / "singular.bin"
    _write_synthetic_c2sdid(
        sing,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([0, 0, 0, 2, 2, 2]),
        Y_tn=np.array([[1.0, 2.0, 3.0, 1.5, 2.5, 3.5], [1.2, 2.1, 3.3, 2.0, 3.1, 4.2]]),
        X_kn=np.ones((1, 6)),  # collinear with intercept column!
    )
    assert subprocess.run([str(binary), str(sing), "1", "0"]).returncode == 6
    assert subprocess.run([str(binary), str(sing), "2", "0"]).returncode == 6

    # 6. P0-1: Non-unit-step gapped panel exceeding max_es = 2*T + 4 in BJS24 -> exit 5 (no OOB write)
    bjs_gap = tmp_path / "bjs_gapped_max_es.bin"
    _write_synthetic_c2sdid(
        bjs_gap,
        t_vals=np.array([2000, 2005, 2010, 2015, 2020]),  # T=5 -> max_es = 14
        cohort_vals=np.array([2005]),
        g_unit=np.array([0, 0, 2005, 2005]),  # max_e = 2020 - 2005 = 15 >= 14
        Y_tn=np.arange(20, dtype=np.float64).reshape(5, 4),
        X_kn=np.arange(4, dtype=np.float64).reshape(1, 4),
    )
    assert subprocess.run([str(binary), str(bjs_gap), "3", "0"]).returncode == 5

    # 7. P0-1: CS21 panel with > max_es = 2*T + 4 unique horizons (t - g) -> exit 5 (no OOB write)
    cs_gap = tmp_path / "cs_gapped_max_es.bin"
    _write_synthetic_c2sdid(
        cs_gap,
        t_vals=np.array([0, 10, 100, 1000, 10000, 100000]),  # T=6 -> max_es = 16
        cohort_vals=np.array([1, 11, 101, 1001, 10001]),  # 22 unique (t - g) values > 16
        g_unit=np.array([0, 0, 1, 11, 101, 1001, 10001]),
        Y_tn=np.arange(42, dtype=np.float64).reshape(6, 7),
        X_kn=np.arange(7, dtype=np.float64).reshape(1, 7),
    )
    assert subprocess.run([str(binary), str(cs_gap), "0", "0"]).returncode == 5

    # 8. P1-3: Non-finite (NaN / Inf) inputs in Y or X -> exit 6 (no silent NaN convergence)
    nan_y = tmp_path / "nan_y.bin"
    Y_nan = np.array([[1.0, 2.0, 3.0, 1.5, 2.5, 3.5], [1.2, float("nan"), 3.3, 2.0, 3.1, 4.2]])
    X_ok = np.array([[0.1, 0.5, 1.2, 0.3, 0.8, 1.5]])
    _write_synthetic_c2sdid(
        nan_y,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([0, 0, 0, 2, 2, 2]),
        Y_tn=Y_nan,
        X_kn=X_ok,
    )
    for mode in ("0", "1", "2", "3"):
        assert subprocess.run([str(binary), str(nan_y), mode, "0"]).returncode == 6

    nan_x = tmp_path / "nan_x.bin"
    Y_ok = np.array([[1.0, 2.0, 3.0, 1.5, 2.5, 3.5], [1.2, 2.1, 3.3, 2.0, 3.1, 4.2]])
    X_nan = np.array([[0.1, float("nan"), 1.2, 0.3, 0.8, 1.5]])
    _write_synthetic_c2sdid(
        nan_x,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([0, 0, 0, 2, 2, 2]),
        Y_tn=Y_ok,
        X_kn=X_nan,
    )
    for mode in ("0", "1", "2", "3"):
        assert subprocess.run([str(binary), str(nan_x), mode, "0"]).returncode == 6

    inf_y = tmp_path / "inf_y.bin"
    Y_inf = np.array([[1.0, 2.0, 3.0, 1.5, 2.5, 3.5], [1.2, float("inf"), 3.3, 2.0, 3.1, 4.2]])
    _write_synthetic_c2sdid(
        inf_y,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([0, 0, 0, 2, 2, 2]),
        Y_tn=Y_inf,
        X_kn=X_ok,
    )
    for mode in ("0", "2", "3"):
        assert subprocess.run([str(binary), str(inf_y), mode, "0"]).returncode == 6


def test_python_reference_rejects_non_finite_inputs(tmp_path: pathlib.Path) -> None:
    """Verify Python NumPy reference rejects NaN/Inf inputs consistently with native engines."""
    nan_y = tmp_path / "py_nan_y.bin"
    _write_synthetic_c2sdid(
        nan_y,
        t_vals=np.array([1, 2]),
        cohort_vals=np.array([2]),
        g_unit=np.array([0, 0, 0, 2, 2, 2]),
        Y_tn=np.array([[1.0, 2.0, 3.0, 1.5, 2.5, 3.5], [1.2, float("nan"), 3.3, 2.0, 3.1, 4.2]]),
        X_kn=np.array([[0.1, 0.5, 1.2, 0.3, 0.8, 1.5]]),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        solve_stagdid(load_c2sdid01(nan_y), flags_override=2, B_override=0)
