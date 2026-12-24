"""Local Apple M5 benchmark suite for stagdid-silicon (end-to-end, compute-only, peak RSS)."""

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


def _bench(cmd: list[str], runs: int = 5) -> dict:
    e2e: list[float] = []
    comp: list[float] = []
    rss_kb: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/time", "-l", *cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        e2e.append((time.perf_counter() - t0) * 1000.0)
        for line in proc.stdout.splitlines():
            if line.startswith("COMPUTE_MS="):
                comp.append(float(line.split("=", 1)[1]))
        m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        if m:
            rss_kb.append(int(m.group(1)) / 1024.0)
    return {
        "e2e_ms": round(statistics.median(e2e), 3),
        "compute_ms": round(statistics.median(comp), 3),
        "rss_mib": round(statistics.median(rss_kb) / 1024.0, 2) if rss_kb else None,
    }


def main() -> None:
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    py_exe = sys.executable

    sil = str(REPO_ROOT / "build" / "silicon_stagdid")
    c1 = str(REPO_ROOT / "build" / "c_stagdid")
    cmt = str(REPO_ROOT / "build" / "c_stagdid_mt")
    py_script = str(REPO_ROOT / "baselines" / "python" / "stagdid_py.py")
    mpdta = str(REPO_ROOT / "data" / "mpdta_csdid.bin")
    baci = str(REPO_ROOT / "data" / "baci_wto_60k.bin")

    results = {
        "cpu": cpu,
        "ncpu": ncpu,
        "binary_bytes": {
            "silicon_stagdid": (REPO_ROOT / "build" / "silicon_stagdid").stat().st_size,
            "c_stagdid": (REPO_ROOT / "build" / "c_stagdid").stat().st_size,
            "c_stagdid_mt": (REPO_ROOT / "build" / "c_stagdid_mt").stat().st_size,
        },
        "mpdta_drimp_b9999": {
            "silicon_arm64": _bench([sil, mpdta, "2", "9999"], runs=7),
            "c_o3_1core": _bench([c1, mpdta, "2", "9999"], runs=7),
            "c_o3_mt": _bench([cmt, mpdta, "2", "9999"], runs=7),
            "python_numpy": _bench([py_exe, py_script, mpdta, "2", "9999"], runs=5),
        },
        "mpdta_bjs24": {
            "silicon_arm64": _bench([sil, mpdta, "3"], runs=7),
            "c_o3_1core": _bench([c1, mpdta, "3"], runs=7),
            "python_numpy": _bench([py_exe, py_script, mpdta, "3"], runs=5),
        },
        "baci_wto_60k_drimp_b9999": {
            "silicon_arm64": _bench([sil, baci, "2", "9999"], runs=5),
            "c_o3_1core": _bench([c1, baci, "2", "9999"], runs=5),
            "c_o3_mt": _bench([cmt, baci, "2", "9999"], runs=5),
            "python_numpy": _bench([py_exe, py_script, baci, "2", "9999"], runs=5),
        },
    }
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
