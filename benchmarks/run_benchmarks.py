"""Local Apple M5 interleaved benchmark suite for stagdid-silicon.

Runs rotating-order interleaved trials across all 5 engines so background load
and thermal drift affect every engine symmetrically:
  - silicon_arm64: Pure raw ARM64 + 4x4 NEON machine code (1 core)
  - c_neon_4x4:    Matched clang -O3 -mcpu=native 4x4 NEON intrinsics (1 core)
  - c_o3_1x4:      clang -O3 -mcpu=native 1x4 scalar-tiled C (1 core)
  - c_neon_mt:     clang -O3 -mcpu=native 4x4 NEON + pthreads (all cores)
  - python_numpy:  Python NumPy / Accelerate BLAS reference
"""

from __future__ import annotations

import json
import pathlib
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = REPO_ROOT / "benchmarks" / "results_apple_m5.json"


def _run_once(cmd: list[str]) -> tuple[float, float, float | None]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["/usr/bin/time", "-l", *cmd],
        capture_output=True,
        text=True,
        check=True,
    )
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
    """Run rotating-order interleaved rounds across all engines (1 warmup + `rounds` timed)."""
    names = list(engines.keys())
    # Warmup pass
    for name in names:
        _run_once(engines[name])

    e2e_map: dict[str, list[float]] = {n: [] for n in names}
    comp_map: dict[str, list[float]] = {n: [] for n in names}
    rss_map: dict[str, list[float]] = {n: [] for n in names}

    for r in range(rounds):
        order = names[r % len(names) :] + names[: r % len(names)]
        for name in order:
            e2e, comp, rss = _run_once(engines[name])
            e2e_map[name].append(e2e)
            comp_map[name].append(comp)
            if rss is not None:
                rss_map[name].append(rss)

    out: dict[str, dict] = {}
    for name in names:
        out[name] = {
            "e2e_ms": round(statistics.median(e2e_map[name]), 3),
            "compute_ms": round(statistics.median(comp_map[name]), 3),
            "rss_mib": round(statistics.median(rss_map[name]), 2) if rss_map[name] else None,
        }
    return out


def main() -> None:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    py_exe = sys.executable

    sil = str(REPO_ROOT / "build" / "silicon_stagdid")
    c_simd = str(REPO_ROOT / "build" / "c_stagdid_simd")
    c_1x4 = str(REPO_ROOT / "build" / "c_stagdid")
    c_mt = str(REPO_ROOT / "build" / "c_stagdid_mt")
    py_script = str(REPO_ROOT / "baselines" / "python" / "stagdid_py.py")
    mpdta = str(REPO_ROOT / "data" / "mpdta_csdid.bin")
    baci = str(REPO_ROOT / "data" / "baci_wto_60k.bin")

    results = {
        "cpu": cpu,
        "ncpu": ncpu,
        "protocol": "rotating-order interleaved trials (1 warmup + median of timed rounds)",
        "binary_bytes": {
            "silicon_stagdid": (REPO_ROOT / "build" / "silicon_stagdid").stat().st_size,
            "c_stagdid": (REPO_ROOT / "build" / "c_stagdid").stat().st_size,
            "c_stagdid_simd": (REPO_ROOT / "build" / "c_stagdid_simd").stat().st_size,
            "c_stagdid_mt": (REPO_ROOT / "build" / "c_stagdid_mt").stat().st_size,
        },
        "mpdta_drimp_b9999": _bench_interleaved(
            {
                "silicon_arm64": [sil, mpdta, "2", "9999"],
                "c_neon_4x4": [c_simd, mpdta, "2", "9999"],
                "c_o3_1x4": [c_1x4, mpdta, "2", "9999"],
                "c_neon_mt": [c_mt, mpdta, "2", "9999"],
                "python_numpy": [py_exe, py_script, mpdta, "2", "9999"],
            },
            rounds=7,
        ),
        "mpdta_bjs24": _bench_interleaved(
            {
                "silicon_arm64": [sil, mpdta, "3"],
                "c_neon_4x4": [c_simd, mpdta, "3"],
                "c_o3_1x4": [c_1x4, mpdta, "3"],
                "c_neon_mt": [c_mt, mpdta, "3"],
                "python_numpy": [py_exe, py_script, mpdta, "3"],
            },
            rounds=7,
        ),
        "baci_wto_60k_drimp_b9999": _bench_interleaved(
            {
                "silicon_arm64": [sil, baci, "2", "9999"],
                "c_neon_4x4": [c_simd, baci, "2", "9999"],
                "c_o3_1x4": [c_1x4, baci, "2", "9999"],
                "c_neon_mt": [c_mt, baci, "2", "9999"],
                "python_numpy": [py_exe, py_script, baci, "2", "9999"],
            },
            rounds=7,
        ),
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
