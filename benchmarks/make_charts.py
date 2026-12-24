"""Generate publication-quality dual-panel figure: assets/benchmark_stagdid.png.

Panel A: Callaway-Sant'Anna (2021) DRIMP dynamic event study on canonical `mpdta`
         (500 US counties x 5 years) with pointwise 95% CI, B=9,999 NEON simultaneous
         95% uniform confidence band, and side-by-side BJS (2024) imputation estimates.
Panel B: Strictly same-machine, same-boundary (compute-only) latency on the rebuilt
         60,000-row genuine CEPII BACI HS96 V202601 x WTO panel (3,000 distinct pairs,
         152 ATT(g,t) cells, 30 horizons e=-11..+18, B=9,999 multiplier bootstrap) on
         Apple M4 Mac mini: C NEON 4x4 MT, C NEON 4x4 1c, Raw ARM64+NEON 4x4 (32.4 KiB),
         C 1x4 Scalar-Tiled, and live StataNow SE csdid v1.81.
"""

from __future__ import annotations

import json
import pathlib
import subprocess

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _run_kv(binary: pathlib.Path, data_path: pathlib.Path, *args: str) -> dict[str, float]:
    out = subprocess.check_output([str(binary), str(data_path), *args], text=True)
    return {k: float(v) for line in out.strip().splitlines() for k, v in [line.split("=", 1)]}


def main() -> None:
    sil = REPO_ROOT / "build" / "silicon_stagdid"
    mpdta = REPO_ROOT / "data" / "mpdta_csdid.bin"

    cs = _run_kv(sil, mpdta, "2", "9999")
    bjs = _run_kv(sil, mpdta, "3")

    m5 = json.loads((REPO_ROOT / "benchmarks" / "results_apple_m5.json").read_text(encoding="utf-8"))
    m4_path = REPO_ROOT / "benchmarks" / "results_stata_apple_m4.json"
    m4 = json.loads(m4_path.read_text(encoding="utf-8")) if m4_path.is_file() else None

    es_e = np.array([int(cs[f"ES_E_{j}"]) for j in range(int(cs["N_ES"]))])
    es_att = np.array([cs[f"ATT_ES_{j}"] for j in range(int(cs["N_ES"]))])
    es_se = np.array([cs[f"SE_ES_{j}"] for j in range(int(cs["N_ES"]))])
    cband = cs["CBAND_CRIT_ES"]

    bjs_e = np.array([int(bjs[f"ES_E_{j}"]) for j in range(int(bjs["N_ES"]))])
    bjs_att = np.array([bjs[f"ATT_ES_{j}"] for j in range(int(bjs["N_ES"]))])
    bjs_se = np.array([bjs[f"SE_ES_{j}"] for j in range(int(bjs["N_ES"]))])

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 5.6), dpi=220, gridspec_kw={"width_ratios": [1.08, 1.05]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: mpdta Dynamic Event Study (CS21 DRIMP + Uniform Band + BJS24) ----
    ax1.axhline(0.0, color="#64748B", linewidth=1.0, linestyle="--", zorder=1)
    ax1.axvline(-0.5, color="#94A3B8", linewidth=1.0, linestyle=":", zorder=1)

    ax1.fill_between(
        es_e,
        es_att - cband * es_se,
        es_att + cband * es_se,
        color="#0F766E",
        alpha=0.16,
        label=f"CS21 95% Uniform Band (c = {cband:.2f}, B=9,999)",
        zorder=2,
    )
    ax1.errorbar(
        es_e,
        es_att,
        yerr=1.96 * es_se,
        fmt="o-",
        color="#0F766E",
        ecolor="#0F766E",
        elinewidth=1.8,
        capsize=4,
        markersize=6.5,
        linewidth=1.6,
        label="CS21 DRIMP ATT(e) ± 1.96 SE (never-treated)",
        zorder=4,
    )
    ax1.errorbar(
        bjs_e + 0.14,
        bjs_att,
        yerr=1.96 * bjs_se,
        fmt="D",
        color="#B45309",
        ecolor="#B45309",
        elinewidth=1.4,
        capsize=3.5,
        markersize=5.8,
        label="BJS24 Imputation τ(e) ± 1.96 SE (distinct PT assumption)",
        zorder=5,
    )

    ax1.set_title(
        "A. Canonical mpdta Dynamic Event Study (500 US Counties × 5 Years)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_xlabel("Event Time e = Year − First Min-Wage Increase", fontsize=9.8, color="#1E293B")
    ax1.set_ylabel("Log Teen Employment Effect (ATT)", fontsize=9.8, color="#1E293B")
    ax1.set_xticks(es_e)
    ax1.set_ylim(-0.26, 0.10)
    ax1.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel B: Same-Machine, Same-Boundary (Compute-Only) 60k Latency ----
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    notes: list[str] = []

    if m4 is not None and "baci_wto_60k_drimp_b9999" in m4:
        b4 = m4["baci_wto_60k_drimp_b9999"]
        cmt = b4["c_neon_mt"]["compute_ms"]
        csimd = b4["c_neon_4x4"]["compute_ms"]
        sil_m4 = b4["silicon_arm64"]["compute_ms"]
        c1x4 = b4["c_o3_1x4"]["compute_ms"]
        st_comp = b4["stata_csdid"]["compute_ms"]

        b5 = m5["baci_wto_60k_drimp_b9999"]
        py_comp = b5["python_numpy"]["compute_ms"]
        py_rss = b5["python_numpy"]["rss_mib"]

        labels = [
            "C -O3 NEON 4×4\nMulti-Core (pthread)",
            "C -O3 NEON 4×4\nSingle-Core (matched)",
            "Raw ARM64+NEON 4×4\n(32.4 KiB, 1 core)",
            "C -O3 1×4 Scalar-Tiled\n(1 core)",
            "StataNow SE csdid v1.81\n(compute-only)",
        ]
        values = [cmt, csimd, sil_m4, c1x4, st_comp]
        colors = ["#334155", "#1D4ED8", "#0F766E", "#94A3B8", "#C2410C"]
        notes = [
            f"{cmt:.1f} ms ({sil_m4 / cmt:.2f}× faster than ARM64 1-core)",
            f"{csimd:.1f} ms ({sil_m4 / csimd:.2f}× vs ARM64 1-core)",
            f"{sil_m4:.1f} ms ({c1x4 / sil_m4:.2f}× vs C 1×4 · {st_comp / sil_m4:.0f}× vs Stata)",
            f"{c1x4:.1f} ms ({c1x4 / sil_m4:.2f}× slower than ARM64 1-core)",
            f"{st_comp / 1000.0:.2f} s ({st_comp / sil_m4:.0f}× slower than ARM64 1-core)",
        ]
        title_b = "B. 60,000-Row Genuine BACI×WTO (Apple M4, Compute-Only, B=9,999)"
        footnote = (
            "All Panel B bars measured compute-only on the exact same Apple M4 Mac mini "
            "(rotating-order interleaved). Separately on Apple M5, Python NumPy/Accelerate "
            f"compute is {py_comp:.1f} ms ({py_rss:.0f} MiB RAM) vs "
            f"{b5['silicon_arm64']['compute_ms']:.1f} ms "
            f"({b5['silicon_arm64']['rss_mib']:.1f} MiB RAM) for Raw ARM64."
        )
    else:
        b5 = m5["baci_wto_60k_drimp_b9999"]
        cmt = b5["c_neon_mt"]["compute_ms"]
        csimd = b5["c_neon_4x4"]["compute_ms"]
        sil_m5 = b5["silicon_arm64"]["compute_ms"]
        py_comp = b5["python_numpy"]["compute_ms"]
        py_rss = b5["python_numpy"]["rss_mib"]
        c1x4 = b5["c_o3_1x4"]["compute_ms"]

        labels = [
            "C -O3 NEON 4×4\nMulti-Core (pthread)",
            "C -O3 NEON 4×4\nSingle-Core (matched)",
            "Raw ARM64+NEON 4×4\n(32.4 KiB, 1 core)",
            "Python NumPy/Accelerate\n(compute-only)",
            "C -O3 1×4 Scalar-Tiled\n(1 core)",
        ]
        values = [cmt, csimd, sil_m5, py_comp, c1x4]
        colors = ["#334155", "#1D4ED8", "#0F766E", "#64748B", "#94A3B8"]
        notes = [
            f"{cmt:.1f} ms ({sil_m5 / cmt:.2f}× faster than ARM64 1-core)",
            f"{csimd:.1f} ms ({sil_m5 / csimd:.2f}× vs ARM64 1-core)",
            f"{sil_m5:.1f} ms ({c1x4 / sil_m5:.2f}× vs C 1×4)",
            f"{py_comp:.1f} ms ({py_rss:.0f} MiB RAM)",
            f"{c1x4:.1f} ms ({c1x4 / sil_m5:.2f}× slower than ARM64 1-core)",
        ]
        title_b = "B. 60,000-Row Genuine BACI×WTO (Apple M5, Compute-Only, B=9,999)"
        footnote = "All Panel B bars measured compute-only on Apple M5 (rotating-order interleaved trials)."

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, values, color=colors, height=0.60, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.6, color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_xlabel(
        "Compute-Only Latency (milliseconds, log scale — lower is better)",
        fontsize=9.8,
        color="#1E293B",
    )
    ax2.set_title(title_b, fontsize=11.0, fontweight="bold", color="#0F172A", pad=10)
    max_v = max(values)
    ax2.set_xlim(min(values) * 0.55, max_v * 35.0)
    for bar, note, lbl in zip(bars, notes, labels):
        w = bar.get_width()
        ax2.text(
            w * 1.18,
            bar.get_y() + bar.get_height() / 2.0,
            note,
            va="center",
            ha="left",
            fontsize=8.1,
            fontweight="bold" if "Raw ARM64" in lbl else "normal",
            color="#0F172A",
        )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(0.5, -0.02, footnote, ha="center", va="top", fontsize=7.8, color="#475569")
    fig.tight_layout(pad=1.6)
    out = REPO_ROOT / "assets" / "benchmark_stagdid.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print(f"Saved {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
