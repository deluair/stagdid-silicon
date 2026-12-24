"""Head-to-head Apple M4 + live StataNow SE benchmark runner for stagdid-silicon.

Runs rotating-order interleaved trials across native engines (Raw ARM64 4x4,
C NEON 4x4, C 1x4, C NEON multi-core) plus live StataNow SE (`csdid v1.81` and
`did_imputation`) on the exact same Apple M4 Mac mini, writing
`benchmarks/results_stata_apple_m4.json`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import subprocess
import tempfile
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
STATA_BIN = pathlib.Path("/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se")


def _run_native_once(cmd: list[str]) -> tuple[float, float, float | None]:
    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, check=True)
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    comp_ms = 0.0
    for line in proc.stdout.splitlines():
        if line.startswith("COMPUTE_MS="):
            comp_ms = float(line.split("=", 1)[1])
            break
    m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    rss_mib = (int(m.group(1)) / (1024.0 * 1024.0)) if m else None
    return e2e_ms, comp_ms, rss_mib


def _bench_interleaved(engines: dict[str, list[str]], rounds: int = 7) -> dict[str, dict]:
    names = list(engines.keys())
    for n in names:
        _run_native_once(engines[n])
    e2e_m: dict[str, list[float]] = {n: [] for n in names}
    cmp_m: dict[str, list[float]] = {n: [] for n in names}
    rss_m: dict[str, list[float]] = {n: [] for n in names}
    for r in range(rounds):
        order = names[r % len(names) :] + names[: r % len(names)]
        for n in order:
            e2e, comp, rss = _run_native_once(engines[n])
            e2e_m[n].append(e2e)
            cmp_m[n].append(comp)
            if rss is not None:
                rss_m[n].append(rss)
    return {
        n: {
            "e2e_ms": round(statistics.median(e2e_m[n]), 3),
            "compute_ms": round(statistics.median(cmp_m[n]), 3),
            "rss_mib": round(statistics.median(rss_m[n]), 2) if rss_m[n] else None,
        }
        for n in names
    }


def _run_stata_do(do_body: str, runs: int = 3) -> tuple[dict, str]:
    e2e_list: list[float] = []
    comp_list: list[float] = []
    rss_list: list[float] = []
    last_log = ""
    with tempfile.TemporaryDirectory(prefix="stagdid_stata_") as td:
        td_path = pathlib.Path(td)
        do_file = td_path / "bench.do"
        log_file = td_path / "bench.log"
        do_file.write_text(do_body, encoding="utf-8")
        for _ in range(runs):
            if log_file.exists():
                log_file.unlink()
            t0 = time.perf_counter()
            proc = subprocess.run(
                ["/usr/bin/time", "-l", str(STATA_BIN), "-b", "do", str(do_file)],
                cwd=td_path,
                capture_output=True,
                text=True,
                check=True,
            )
            e2e_list.append((time.perf_counter() - t0) * 1000.0)
            m_rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
            if m_rss:
                rss_list.append(int(m_rss.group(1)) / (1024.0 * 1024.0))
            last_log = log_file.read_text(encoding="utf-8", errors="ignore")
            m_t = re.search(r"^\s*1:\s+([0-9.]+)\s*/\s*1\s*=", last_log, re.MULTILINE)
            if m_t:
                comp_list.append(float(m_t.group(1)) * 1000.0)
    return (
        {
            "e2e_ms": round(statistics.median(e2e_list), 3),
            "compute_ms": round(statistics.median(comp_list), 3) if comp_list else None,
            "rss_mib": round(statistics.median(rss_list), 2) if rss_list else None,
        },
        last_log,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpdta-dta", type=pathlib.Path, required=True)
    parser.add_argument("--baci-dta", type=pathlib.Path, required=True)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=REPO_ROOT / "benchmarks" / "results_stata_apple_m4.json",
    )
    args = parser.parse_args()

    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())

    sil = str(REPO_ROOT / "build" / "silicon_stagdid")
    c_simd = str(REPO_ROOT / "build" / "c_stagdid_simd")
    c_1x4 = str(REPO_ROOT / "build" / "c_stagdid")
    c_mt = str(REPO_ROOT / "build" / "c_stagdid_mt")
    mpdta_bin = str(REPO_ROOT / "data" / "mpdta_csdid.bin")
    baci_bin = str(REPO_ROOT / "data" / "baci_wto_60k.bin")

    mpdta_drimp = _bench_interleaved(
        {
            "silicon_arm64": [sil, mpdta_bin, "2", "9999"],
            "c_neon_4x4": [c_simd, mpdta_bin, "2", "9999"],
            "c_o3_1x4": [c_1x4, mpdta_bin, "2", "9999"],
            "c_neon_mt": [c_mt, mpdta_bin, "2", "9999"],
        },
        rounds=7,
    )
    mpdta_stata_drimp, _ = _run_stata_do(
        f'set more off\nset type double\nuse "{args.mpdta_dta}", clear\n'
        "timer clear 1\ntimer on 1\n"
        "csdid lemp lpop, ivar(countyreal) time(year) gvar(first_treat) "
        "method(drimp) wboot reps(9999) rseed(42)\n"
        "estat simple\nestat event\ntimer off 1\ntimer list 1\n",
        runs=3,
    )
    mpdta_drimp["stata_csdid"] = mpdta_stata_drimp

    mpdta_bjs = _bench_interleaved(
        {
            "silicon_arm64": [sil, mpdta_bin, "3"],
            "c_neon_4x4": [c_simd, mpdta_bin, "3"],
            "c_o3_1x4": [c_1x4, mpdta_bin, "3"],
            "c_neon_mt": [c_mt, mpdta_bin, "3"],
        },
        rounds=7,
    )
    mpdta_stata_bjs, _ = _run_stata_do(
        f'set more off\nset type double\nuse "{args.mpdta_dta}", clear\n'
        "replace first_treat = . if first_treat == 0\n"
        "timer clear 1\ntimer on 1\n"
        "did_imputation lemp countyreal year first_treat, horizons(0/3)\n"
        "timer off 1\ntimer list 1\n",
        runs=3,
    )
    mpdta_bjs["stata_did_imputation"] = mpdta_stata_bjs

    baci_drimp = _bench_interleaved(
        {
            "silicon_arm64": [sil, baci_bin, "2", "9999"],
            "c_neon_4x4": [c_simd, baci_bin, "2", "9999"],
            "c_o3_1x4": [c_1x4, baci_bin, "2", "9999"],
            "c_neon_mt": [c_mt, baci_bin, "2", "9999"],
        },
        rounds=7,
    )
    baci_stata, baci_log = _run_stata_do(
        f'set more off\nset type double\nuse "{args.baci_dta}", clear\n'
        "timer clear 1\ntimer on 1\n"
        "csdid log_exports log_exports_2003, ivar(unit_id) time(year) gvar(first_treat) "
        "method(drimp) wboot reps(9999) rseed(42)\n"
        "estat simple\nmatrix S = r(table)\nestat event\ntimer off 1\ntimer list 1\n"
        'display "STATA_BACI_ATT=" %21.17f S[1,1]\n'
        'display "STATA_BACI_SE=" %21.17f S[2,1]\n',
        runs=2,
    )
    baci_drimp["stata_csdid"] = baci_stata

    m_att = re.search(r"STATA_BACI_ATT=\s*([-0-9.eE+]+)", baci_log)
    m_se = re.search(r"STATA_BACI_SE=\s*([-0-9.eE+]+)", baci_log)

    results = {
        "machine": f"{cpu} Mac mini (arm64, {ncpu} cores)",
        "stata_version": "StataNow SE (csdid v1.81 + did_imputation Nov 22 2023)",
        "protocol": "rotating-order interleaved native trials + live StataNow SE batch/compute timers",
        "mpdta_drimp_b9999": mpdta_drimp,
        "mpdta_bjs24": mpdta_bjs,
        "baci_wto_60k_drimp_b9999": baci_drimp,
        "baci_wto_60k_stata_att_simple": float(m_att.group(1)) if m_att else None,
        "baci_wto_60k_stata_se_simple": float(m_se.group(1)) if m_se else None,
    }
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
