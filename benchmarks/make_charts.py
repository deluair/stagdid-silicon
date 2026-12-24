"""Generate publication-quality dual-panel figure: assets/benchmark_stagdid.png.

Panel A: Callaway-Sant'Anna (2021) DRIMP dynamic event study on canonical `mpdta`
         (500 US counties x 5 years) with pointwise 95% CI, B=9,999 NEON simultaneous
         95% uniform confidence band, and side-by-side BJS (2024) imputation estimates.
Panel B: Wall-clock latency on the 60,000-row real CEPII BACI x WTO Accession panel
         (152 ATT(g,t) cells, 30 horizons, B=9,999 multiplier bootstrap), comparing
         Raw ARM64+NEON (32.4 KiB, 1 core) vs clang -O3 (1 core & multi-core),
         Python NumPy, and actual StataNow SE csdid v1.81.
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
    m4_path = REPO_ROOT / "benchmarks" / "results_stata_mm4.json"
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
        1, 2, figsize=(13.6, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: mpdta Dynamic Event Study (CS21 DRIMP + Uniform Band + BJS24) ----
    ax1.axhline(0.0, color="#64748B", linewidth=1.0, linestyle="--", zorder=1)
    ax1.axvline(-0.5, color="#94A3B8", linewidth=1.0, linestyle=":", zorder=1)

    # Simultaneous 95% uniform confidence band (NEON B=9,999)
    ax1.fill_between(
        es_e,
        es_att - cband * es_se,
        es_att + cband * es_se,
        color="#0F766E",
        alpha=0.16,
        label=f"CS21 95% Uniform Band (c = {cband:.2f}, B=9,999)",
        zorder=2,
    )
    # Pointwise 95% analytic CI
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
    # BJS 2024 Imputation DiD post-treatment overlay (slight x-offset for clarity)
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
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_xlabel("Event Time e = Year − First Min-Wage Increase", fontsize=10, color="#1E293B")
    ax1.set_ylabel("Log Teen Employment Effect (ATT)", fontsize=10, color="#1E293B")
    ax1.set_xticks(es_e)
    ax1.set_ylim(-0.26, 0.10)
    ax1.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---- Panel B: 60k Real BACI x WTO Panel Latency (152 cells, 30 horizons, B=9,999) ----
    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []
    notes: list[str] = []

    if m4 is not None and "baci_wto_60k_drimp_b9999" in m4:
        b4 = m4["baci_wto_60k_drimp_b9999"]
        b5 = m5["baci_wto_60k_drimp_b9999"]
        sil_m4 = b4["silicon_arm64"]["compute_ms"]
        sil_m4_e2e = b4["silicon_arm64"]["e2e_ms"]
        c1_m4 = b4["c_o3_1core"]["compute_ms"]
        cmt_m4 = b4["c_o3_mt"]["compute_ms"]
        st_comp = b4["stata_csdid"]["compute_ms"]
        st_e2e = b4["stata_csdid"]["e2e_ms"]
        py_e2e = b5["python_numpy"]["e2e_ms"]

        labels = [
            "C -O3 Multi-Core\n(pthread, M4)",
            "Raw ARM64+NEON 4×4\n(32.4 KiB, 1 core, M4)",
            "Python NumPy/BLAS\n(e2e, M5)",
            "C -O3 Single-Core\n(clang native, M4)",
            "StataNow SE csdid\n(compute-only, M4)",
            "StataNow SE csdid\n(full batch, M4)",
        ]
        values = [cmt_m4, sil_m4, py_e2e, c1_m4, st_comp, st_e2e]
        colors = ["#475569", "#0F766E", "#64748B", "#94A3B8", "#C2410C", "#9A3412"]
        notes = [
            f"{cmt_m4:.1f} ms ({sil_m4 / cmt_m4:.2f}× faster than 1c)",
            f"{sil_m4:.1f} ms  ({c1_m4 / sil_m4:.2f}× vs C1 · {st_comp / sil_m4:.0f}× vs Stata)",
            f"{py_e2e:.1f} ms (345 MiB RAM)",
            f"{c1_m4:.1f} ms ({c1_m4 / sil_m4:.2f}× slower)",
            f"{st_comp / 1000.0:.2f} s ({st_comp / sil_m4:.0f}× vs compute)",
            f"{st_e2e / 1000.0:.2f} s ({st_e2e / sil_m4_e2e:.0f}× vs e2e)",
        ]
    else:
        b5 = m5["baci_wto_60k_drimp_b9999"]
        sil_m5 = b5["silicon_arm64"]["compute_ms"]
        c1_m5 = b5["c_o3_1core"]["compute_ms"]
        cmt_m5 = b5["c_o3_mt"]["compute_ms"]
        py_e2e = b5["python_numpy"]["e2e_ms"]
        labels = [
            "C -O3 Multi-Core (M5)",
            "Raw ARM64+NEON 4×4 (32.4 KiB)",
            "Python NumPy/BLAS (e2e)",
            "C -O3 Single-Core (M5)",
        ]
        values = [cmt_m5, sil_m5, py_e2e, c1_m5]
        colors = ["#475569", "#0F766E", "#64748B", "#94A3B8"]
        notes = [f"{v:.1f} ms" for v in values]

    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, values, color=colors, height=0.62, edgecolor="#1E293B", linewidth=0.5, zorder=3)
    ax2.set_xscale("log")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.8, color="#1E293B")
    ax2.invert_yaxis()
    ax2.set_xlabel("Latency (milliseconds, log scale — lower is better)", fontsize=10, color="#1E293B")
    ax2.set_title(
        "B. 60,000-Row BACI×WTO Panel (152 Cells, B=9,999 Bootstrap)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    max_v = max(values)
    ax2.set_xlim(min(values) * 0.55, max_v * 18.0)
    for bar, note in zip(bars, notes):
        w = bar.get_width()
        ax2.text(
            w * 1.18,
            bar.get_y() + bar.get_height() / 2.0,
            note,
            va="center",
            ha="left",
            fontsize=8.2,
            fontweight="bold" if "32.4 KiB" in note or "× vs Stata" in note else "normal",
            color="#0F172A",
        )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.6)
    out = REPO_ROOT / "assets" / "benchmark_stagdid.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print(f"Saved {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
