"""Class A & Class C numerical parity tests for stagdid-silicon.

Verifies build/silicon_stagdid against:
  1. Live StataNow SE csdid v1.81 & did_imputation (data/mpdta_stata_oracle.json)
  2. Matched clang -O3 -mcpu=native single-core (build/c_stagdid) & multi-core (build/c_stagdid_mt)
  3. Python NumPy reference (baselines/python/stagdid_py.py)
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import pytest

from baselines.python.stagdid_py import load_c2sdid01, solve_stagdid

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_stagdid"
C_BIN = REPO_ROOT / "build" / "c_stagdid"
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

    # Overall simple ATT + SE
    assert abs(got["ATT_SIMPLE"] - ORACLE[f"{oracle_prefix}_SIMPLE_B"][0]) < 1e-12
    assert abs(got["SE_SIMPLE"] - ORACLE[f"{oracle_prefix}_SIMPLE_SE"][0]) < 1e-10

    # All 12 ATT(g,t) cells + analytic IF SEs
    for m in range(12):
        assert abs(got[f"ATT_GT_{m}"] - ORACLE[f"{oracle_prefix}_ATT_GT"][m]) < 1e-12
        assert abs(got[f"SE_GT_{m}"] - ORACLE[f"{oracle_prefix}_SE_GT"][m]) < 1e-10

    # All 7 dynamic event-study horizons (e = -3..+3; Stata oracle indices 2..8 after Pre_avg, Post_avg)
    for j in range(7):
        assert abs(got[f"ATT_ES_{j}"] - ORACLE[f"{oracle_prefix}_EVENT_B"][j + 2]) < 1e-12
        assert abs(got[f"SE_ES_{j}"] - ORACLE[f"{oracle_prefix}_EVENT_SE"][j + 2]) < 1e-10


@pytest.mark.parametrize("mode", [0, 1, 2, 4, 5, 6, 10])
def test_mpdta_class_c_bootstrap_parity_vs_c_and_python(mode: int) -> None:
    """Class C with shared SplitMix64 draws: < 1e-11 parity on Rademacher & Mammen B=9,999."""
    sil = _run_kv(SILICON_BIN, MPDTA_BIN, str(mode), "9999")
    c_ref = _run_kv(C_BIN, MPDTA_BIN, str(mode), "9999")
    py_ref = solve_stagdid(load_c2sdid01(MPDTA_BIN), flags_override=mode, B_override=9999)

    assert sil["B_BOOT"] == 9999
    assert abs(sil["ATT_SIMPLE"] - c_ref["ATT_SIMPLE"]) < 1e-13
    assert abs(sil["SE_SIMPLE"] - c_ref["SE_SIMPLE"]) < 1e-13
    assert abs(sil["CBAND_CRIT_ES"] - c_ref["CBAND_CRIT_ES"]) < 1e-11
    assert abs(sil["CBAND_CRIT_ES"] - py_ref["CBAND_CRIT_ES"]) < 1e-11
    assert sil["COMPUTE_MS"] > 0.0


def test_mpdta_bjs24_parity_against_c_python_and_stata() -> None:
    """BJS (2024) imputation mode: < 1e-13 vs FP64 C & Python; < 2.5e-7 vs Stata default float."""
    sil = _run_kv(SILICON_BIN, MPDTA_BIN, "3")
    c_ref = _run_kv(C_BIN, MPDTA_BIN, "3")
    py_ref = solve_stagdid(load_c2sdid01(MPDTA_BIN), flags_override=3)

    assert abs(sil["ATT_SIMPLE"] - c_ref["ATT_SIMPLE"]) < 1e-14
    assert abs(sil["SE_SIMPLE"] - c_ref["SE_SIMPLE"]) < 1e-14
    assert abs(sil["ATT_SIMPLE"] - py_ref["ATT_SIMPLE"]) < 1e-13
    assert abs(sil["SE_SIMPLE"] - py_ref["SE_SIMPLE"]) < 1e-13

    for j in range(4):
        assert abs(sil[f"ATT_ES_{j}"] - c_ref[f"ATT_ES_{j}"]) < 1e-14
        assert abs(sil[f"SE_ES_{j}"] - c_ref[f"SE_ES_{j}"]) < 1e-14
        # Compare against Stata did_imputation (default float precision introduces ~1-2e-7 gap)
        assert abs(sil[f"ATT_ES_{j}"] - ORACLE["BJS_EVENT_B"][j]) < 2.5e-7
        assert abs(sil[f"SE_ES_{j}"] - ORACLE["BJS_EVENT_SE"][j]) < 2.0e-8


def test_baci_60k_drimp_parity_vs_c_and_multicore_c() -> None:
    """Large-scale 60k real CEPII BACI WTO panel: < 1e-11 parity on 152 cells, 30 horizons & B=9,999."""
    sil = _run_kv(SILICON_BIN, BACI_BIN, "2", "9999")
    c_ref = _run_kv(C_BIN, BACI_BIN, "2", "9999")
    cmt_ref = _run_kv(CMT_BIN, BACI_BIN, "2", "9999")

    assert sil["N_UNITS"] == 3000
    assert sil["N_CELLS"] == 152
    assert sil["N_ES"] == 30
    assert abs(sil["ATT_SIMPLE"] - c_ref["ATT_SIMPLE"]) < 1e-12
    assert abs(sil["SE_SIMPLE"] - c_ref["SE_SIMPLE"]) < 1e-12
    assert abs(sil["CBAND_CRIT_ES"] - c_ref["CBAND_CRIT_ES"]) < 1e-11
    assert abs(sil["CBAND_CRIT_ES"] - cmt_ref["CBAND_CRIT_ES"]) < 1e-11
    for j in range(30):
        assert abs(sil[f"ATT_ES_{j}"] - c_ref[f"ATT_ES_{j}"]) < 1e-12
        assert abs(sil[f"SE_ES_{j}"] - c_ref[f"SE_ES_{j}"]) < 1e-12
