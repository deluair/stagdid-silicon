"""NumPy reference implementation of Callaway-Sant'Anna (2021) & BJS (2024) on C2SDID01 binaries.

Uses the exact same SplitMix64 multiplier bootstrap draws and type-7 empirical quantile
as baselines/c/stagdid.c and silicon/kernel_stagdid.py for Class A & Class C verification.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time

import numpy as np

MAGIC = b"C2SDID01"
# Exact 64-bit threshold for Mammen probability p = (1 + 1/sqrt(5)) / 2:
# round(p * 2^64) = 13348189408090370667 = 0xB93E4B8B7FDBB26B (err = 1.14e-20)
MAMMEN_THRESH = 0xB93E4B8B7FDBB26B
MAMMEN_LO = -0.61803398874989484820
MAMMEN_HI = 1.61803398874989484820
MAX_K_COVS = 15
MASK64 = (1 << 64) - 1


def load_c2sdid01(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated C2SDID01 header: {len(raw)} bytes < 64")
    magic, N, T, K, n_cohorts, B_boot, seed, flags = struct.unpack_from("<8sQQQQQQQ", raw, 0)
    if magic != MAGIC:
        raise ValueError(f"Invalid magic {magic!r}")
    if N < 1 or T < 2 or n_cohorts < 1 or K > MAX_K_COVS:
        raise ValueError(f"Invalid dimensions: N={N}, T={T}, K={K}, n_cohorts={n_cohorts}")
    expected = 64 + 8 * (T + n_cohorts + N + T * N + K * N)
    if len(raw) < expected:
        raise ValueError(f"Truncated C2SDID01 payload: {len(raw)} < {expected}")
    off = 64
    t_vals = np.frombuffer(raw, dtype="<i8", count=T, offset=off).copy()
    off += T * 8
    cohort_vals = np.frombuffer(raw, dtype="<i8", count=n_cohorts, offset=off).copy()
    off += n_cohorts * 8
    g_unit = np.frombuffer(raw, dtype="<i8", count=N, offset=off).copy()
    off += N * 8
    Y = np.frombuffer(raw, dtype="<f8", count=T * N, offset=off).reshape(T, N).copy()
    off += T * N * 8
    X = (
        np.frombuffer(raw, dtype="<f8", count=K * N, offset=off).reshape(K, N).copy()
        if K > 0
        else np.zeros((0, N))
    )
    return {
        "N": int(N),
        "T": int(T),
        "K": int(K),
        "n_cohorts": int(n_cohorts),
        "B_boot": int(B_boot),
        "seed": int(seed),
        "flags": int(flags),
        "t_vals": t_vals,
        "cohort_vals": cohort_vals,
        "g_unit": g_unit,
        "Y": Y,
        "X": X,
    }


def generate_multiplier_weights(B: int, N: int, seed: int, boot_type: int) -> np.ndarray:
    """Vectorized SplitMix64 multiplier weights matching C & ARM64 bit-for-bit."""
    if boot_type == 0:
        words_per_rep = (N + 63) // 64
        total_words = B * words_per_rep
        idx = np.arange(1, total_words + 1, dtype=np.uint64)
        z = (np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15))
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        z = z.reshape(B, words_per_rep)
        bits = np.unpackbits(z.view(np.uint8), axis=1, bitorder="little")[:, :N]
        return np.where(bits == 1, 1.0, -1.0)
    total_words = B * N
    idx = np.arange(1, total_words + 1, dtype=np.uint64)
    z = (np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    z = z.reshape(B, N)
    return np.where(z < np.uint64(MAMMEN_THRESH), MAMMEN_LO, MAMMEN_HI)


def solve_bjs(d: dict, flags: int, t0: float) -> dict:
    N, T = d["N"], d["T"]
    t_vals, g_unit, Y = d["t_vals"], d["g_unit"], d["Y"]  # Y is (T, N)
    unt = (g_unit[None, :] == 0) | (t_vals[:, None] < g_unit[None, :])
    cnt_i = unt.sum(axis=0)
    cnt_t = unt.sum(axis=1)
    if np.any(cnt_i == 0) or np.all(unt):
        raise ValueError("Unidentified BJS24 system: unit with zero untreated periods or zero treated cells")
    alpha = np.zeros(N)
    lam = np.zeros(T)
    last_diff = 0.0
    for _ in range(500):
        old_a = alpha.copy()
        old_l = lam.copy()
        alpha = np.sum(unt * (Y - lam[:, None]), axis=0) / cnt_i
        lam = np.where(cnt_t > 0, np.sum(unt * (Y - alpha[None, :]), axis=1) / np.maximum(cnt_t, 1), 0.0)
        sh = lam[0]
        lam -= sh
        alpha += sh
        last_diff = float(max(np.max(np.abs(alpha - old_a)), np.max(np.abs(lam - old_l))))
        if last_diff < 1e-14:
            break
    if not (last_diff < 1e-10):
        raise ValueError(f"BJS24 MAP failed to converge (max_diff={last_diff:.3e})")

    tau = Y - (alpha[None, :] + lam[:, None])
    treated = ~unt
    att_all = float(tau[treated].mean())

    eps = np.where(unt, tau, 0.0)
    for g in d["cohort_vals"]:
        mask_g = g_unit == g
        for ti, tv in enumerate(t_vals):
            if tv >= g:
                eps[ti, mask_g] = tau[ti, mask_g] - tau[ti, mask_g].mean()

    def bjs_target_se(mask_tr: np.ndarray) -> float:
        w = np.where(mask_tr, 1.0 / mask_tr.sum(), 0.0)
        rhs_i = -w.sum(axis=0)
        rhs_t = -w.sum(axis=1)
        a = np.zeros(N)
        b = np.zeros(T)
        w_last_diff = 0.0
        for _ in range(500):
            oa, ob = a.copy(), b.copy()
            a = (rhs_i - np.sum(unt * b[:, None], axis=0)) / cnt_i
            b = np.where(cnt_t > 0, (rhs_t - np.sum(unt * a[None, :], axis=1)) / np.maximum(cnt_t, 1), 0.0)
            sh = b[0]
            b -= sh
            a += sh
            w_last_diff = float(max(np.max(np.abs(a - oa)), np.max(np.abs(b - ob))))
            if w_last_diff < 1e-14:
                break
        if not (w_last_diff < 1e-10):
            raise ValueError(f"BJS24 weight MAP failed to converge (max_diff={w_last_diff:.3e})")
        v = np.where(unt, a[None, :] + b[:, None], w)
        sc = np.sum(v * eps, axis=0)
        return float(np.sqrt(np.sum(sc**2)))

    se_all = bjs_target_se(treated)
    e_grid = t_vals[:, None] - g_unit[None, :]
    max_e = int(e_grid[treated].max())
    es_vals = list(range(max_e + 1))
    es_att = []
    es_se = []
    for e in es_vals:
        m = treated & (e_grid == e)
        es_att.append(float(tau[m].mean()))
        es_se.append(bjs_target_se(m))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ESTIMATOR": flags & 3,
        "CONTROL": (flags >> 2) & 1,
        "BOOT_TYPE": (flags >> 3) & 1,
        "N_UNITS": N,
        "T_PERIODS": T,
        "N_COHORTS": d["n_cohorts"],
        "N_CELLS": 0,
        "N_ES": len(es_vals),
        "B_BOOT": 0,
        "ATT_SIMPLE": att_all,
        "SE_SIMPLE": se_all,
        "CBAND_CRIT_ES": 0.0,
        "COMPUTE_MS": elapsed_ms,
        "ATT_GT": [],
        "SE_GT": [],
        "ES_E": es_vals,
        "ATT_ES": es_att,
        "SE_ES": es_se,
    }


def solve_stagdid(d: dict, flags_override: int | None = None, B_override: int | None = None) -> dict:
    flags = d["flags"] if flags_override is None else flags_override
    B_boot = d["B_boot"] if B_override is None else B_override
    if not (np.all(np.isfinite(d["Y"])) and np.all(np.isfinite(d["X"]))):
        raise ValueError("Non-finite (NaN or Inf) entry in Y or X")
    t0 = time.perf_counter()

    est = flags & 3
    notyet = (flags >> 2) & 1
    boot_type = (flags >> 3) & 1
    if est == 3:
        return solve_bjs(d, flags, t0)

    N, T, K = d["N"], d["T"], d["K"]
    t_vals, cohort_vals, g_unit, Y, X_raw = d["t_vals"], d["cohort_vals"], d["g_unit"], d["Y"], d["X"]
    t_to_idx = {int(v): idx for idx, v in enumerate(t_vals)}
    M = len(cohort_vals) * (T - 1)
    att_gt = np.zeros(M)
    se_gt = np.zeros(M)
    inf_gt = np.zeros((M, N))
    cell_g = np.zeros(M, dtype=np.int64)
    cell_t = np.zeros(M, dtype=np.int64)

    X_design = np.vstack([np.ones((1, N)), X_raw]).T if K > 0 else np.ones((N, 1))
    cohort_p = np.array([np.mean(g_unit == g) for g in cohort_vals])

    m = 0
    for c_idx, g in enumerate(cohort_vals):
        g_int = int(g)
        G_ind = (g_unit == g_int).astype(np.float64)
        pG = cohort_p[c_idx]
        wG = G_ind / pG
        for ti in range(1, T):
            tv = int(t_vals[ti])
            bi = t_to_idx[g_int - 1] if tv >= g_int else (ti - 1)
            cell_g[m] = g_int
            cell_t[m] = tv
            dY = Y[ti] - Y[bi]
            cutoff = max(tv, g_int)
            C_ind = (
                ((g_unit == 0) | (g_unit > cutoff)).astype(np.float64)
                if notyet
                else (g_unit == 0).astype(np.float64)
            )
            pC = C_ind.mean()
            if pG <= 0.0 or pC <= 0.0:
                raise ValueError(f"Empty cohort or control group at (g={g_int}, t={tv})")
            if est == 0 or K == 0:
                muG = np.sum(G_ind * dY) / np.sum(G_ind)
                muC = np.sum(C_ind * dY) / np.sum(C_ind)
                att_gt[m] = muG - muC
                inf_gt[m] = wG * (dY - muG) - (C_ind / pC) * (dY - muC)
            elif est == 1:
                Xc = X_design[C_ind == 1.0]
                yc = dY[C_ind == 1.0]
                beta = np.linalg.solve(Xc.T @ Xc, Xc.T @ yc)
                m0 = X_design @ beta
                att = float(np.mean(wG * (dY - m0)))
                att_gt[m] = att
                M1 = (wG[:, None] * X_design).mean(axis=0)
                EXX = (Xc.T @ Xc) / N
                proj = np.linalg.solve(EXX, M1)
                inf_gt[m] = wG * (dY - m0 - att) - C_ind * (dY - m0) * (X_design @ proj)
            else:
                S = (G_ind + C_ind) > 0
                Xs = X_design[S]
                Ds = G_ind[S]
                gamma = np.zeros(X_design.shape[1])
                last_maxs = 0.0
                for _ in range(50):
                    eta = np.clip(Xs @ gamma, -30.0, 30.0)
                    ee = np.exp(eta)
                    grad = Xs.T @ (Ds - (1.0 - Ds) * ee)
                    H = (Xs.T * ((1.0 - Ds) * ee)) @ Xs
                    step = np.linalg.solve(H, grad)
                    gamma += step
                    last_maxs = float(np.max(np.abs(step)))
                    if last_maxs < 1e-13:
                        break
                if not (last_maxs < 1e-10):
                    raise ValueError(f"DRIMP IPT failed to converge (max_step={last_maxs:.3e})")
                w_ipt = np.exp(np.clip(X_design @ gamma, -30.0, 30.0))
                wC_raw = C_ind * w_ipt
                wC = wC_raw / np.mean(wC_raw)
                beta = np.linalg.solve((X_design.T * wC_raw) @ X_design, X_design.T @ (wC_raw * dY))
                m0 = X_design @ beta
                res = dY - m0
                mt = float(np.mean(wG * res))
                mc = float(np.mean(wC * res))
                att_gt[m] = mt - mc
                inf_gt[m] = wG * (res - mt) - wC * (res - mc)
            se_gt[m] = float(np.sqrt(np.mean(inf_gt[m] ** 2) / N))
            m += 1

    post_mask = cell_t >= cell_g
    post_idx = np.where(post_mask)[0]
    pg_post = np.array([cohort_p[idx // (T - 1)] for idx in post_idx])
    S_post = pg_post.sum()
    w_post = pg_post / S_post
    att_simple = float(np.dot(w_post, att_gt[post_idx]))
    G_post = np.vstack([(g_unit == cell_g[idx]).astype(np.float64) for idx in post_idx])
    if_simple = w_post @ inf_gt[post_idx] + ((att_gt[post_idx] - att_simple) / S_post) @ (
        G_post - pg_post[:, None]
    )
    se_simple = float(np.sqrt(np.mean(if_simple**2) / N))

    es_vals = sorted(set(int(t - g) for t, g in zip(cell_t, cell_g)))
    n_es = len(es_vals)
    att_es = np.zeros(n_es)
    se_es = np.zeros(n_es)
    psi_es = np.zeros((n_es, N))
    for j, e in enumerate(es_vals):
        idx = np.where((cell_t - cell_g) == e)[0]
        pg_e = np.array([cohort_p[k // (T - 1)] for k in idx])
        S_e = pg_e.sum()
        w_e = pg_e / S_e
        val = float(np.dot(w_e, att_gt[idx]))
        att_es[j] = val
        G_e = np.vstack([(g_unit == cell_g[k]).astype(np.float64) for k in idx])
        if_e = w_e @ inf_gt[idx] + ((att_gt[idx] - val) / S_e) @ (G_e - pg_e[:, None])
        se_e = float(np.sqrt(np.mean(if_e**2) / N))
        se_es[j] = se_e
        psi_es[j] = if_e / (N * se_e) if se_e > 0.0 else 0.0

    cband_crit = 0.0
    if B_boot > 0 and n_es > 0:
        W = generate_multiplier_weights(B_boot, N, d["seed"], boot_type)
        T_mat = W @ psi_es.T  # (B, n_es)
        sup_t = np.max(np.abs(T_mat), axis=1)
        cband_crit = float(np.quantile(sup_t, 0.95, method="linear"))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ESTIMATOR": est,
        "CONTROL": notyet,
        "BOOT_TYPE": boot_type,
        "N_UNITS": N,
        "T_PERIODS": T,
        "N_COHORTS": d["n_cohorts"],
        "N_CELLS": M,
        "N_ES": n_es,
        "B_BOOT": B_boot,
        "ATT_SIMPLE": att_simple,
        "SE_SIMPLE": se_simple,
        "CBAND_CRIT_ES": cband_crit,
        "COMPUTE_MS": elapsed_ms,
        "ATT_GT": att_gt.tolist(),
        "SE_GT": se_gt.tolist(),
        "ES_E": es_vals,
        "ATT_ES": att_es.tolist(),
        "SE_ES": se_es.tolist(),
    }


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(1)
    d = load_c2sdid01(pathlib.Path(sys.argv[1]))
    f_ov = int(sys.argv[2]) if len(sys.argv) >= 3 else None
    b_ov = int(sys.argv[3]) if len(sys.argv) >= 4 else None
    res = solve_stagdid(d, flags_override=f_ov, B_override=b_ov)
    for k in (
        "ESTIMATOR", "CONTROL", "BOOT_TYPE", "N_UNITS", "T_PERIODS",
        "N_COHORTS", "N_CELLS", "N_ES", "B_BOOT",
    ):
        print(f"{k}={res[k]}")
    for k in ("ATT_SIMPLE", "SE_SIMPLE", "CBAND_CRIT_ES", "COMPUTE_MS"):
        print(f"{k}={res[k]:.17g}")
    for m, (a, s) in enumerate(zip(res["ATT_GT"], res["SE_GT"])):
        print(f"ATT_GT_{m}={a:.17g}")
        print(f"SE_GT_{m}={s:.17g}")
    for j, (e, a, s) in enumerate(zip(res["ES_E"], res["ATT_ES"], res["SE_ES"])):
        print(f"ES_E_{j}={e}")
        print(f"ATT_ES_{j}={a:.17g}")
        print(f"SE_ES_{j}={s:.17g}")


if __name__ == "__main__":
    main()
