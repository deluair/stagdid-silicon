/*
 * Matched C -O3 -mcpu=native single-thread baseline for stagdid-silicon.
 * Implements exact Callaway-Sant'Anna (2021) (uncond, reg, drimp; never-treated
 * and not-yet-treated; dynamic event study + simple aggregation + analytic IF SEs
 * + Rademacher/Mammen multiplier bootstrap) and Borusyak-Jaravel-Spiess (2024)
 * imputation DiD on C2SDID01 binary datasets.
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_U64 0x3130444944533243ULL /* "C2SDID01" little-endian */
#define MAMMEN_THRESH 0xB955889E2A5C4834ULL
#define MAMMEN_LO (-0.61803398874989484820)
#define MAMMEN_HI (1.61803398874989484820)

typedef struct {
    uint64_t magic;
    uint64_t N;
    uint64_t T;
    uint64_t K;
    uint64_t n_cohorts;
    uint64_t B_boot;
    uint64_t seed;
    uint64_t flags;
} Header;

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int solve_linear(int p, double *A, double *b, double *x) {
    double aug[16][17];
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) aug[i][j] = A[i * p + j];
        aug[i][p] = b[i];
    }
    for (int col = 0; col < p; col++) {
        int piv = col;
        double maxv = fabs(aug[col][col]);
        for (int r = col + 1; r < p; r++) {
            double v = fabs(aug[r][col]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (maxv < 1e-18) return -1;
        if (piv != col) {
            for (int j = col; j <= p; j++) {
                double tmp = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        double inv = 1.0 / aug[col][col];
        for (int j = col; j <= p; j++) aug[col][j] *= inv;
        for (int r = 0; r < p; r++) {
            if (r == col) continue;
            double f = aug[r][col];
            for (int j = col; j <= p; j++) aug[r][j] -= f * aug[col][j];
        }
    }
    for (int i = 0; i < p; i++) x[i] = aug[i][p];
    return 0;
}

static int invert_matrix(int p, const double *A, double *Ainv) {
    double aug[16][32];
    for (int i = 0; i < p; i++) {
        for (int j = 0; j < p; j++) {
            aug[i][j] = A[i * p + j];
            aug[i][p + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < p; col++) {
        int piv = col;
        double maxv = fabs(aug[col][col]);
        for (int r = col + 1; r < p; r++) {
            double v = fabs(aug[r][col]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (maxv < 1e-18) return -1;
        if (piv != col) {
            for (int j = 0; j < 2 * p; j++) {
                double tmp = aug[col][j];
                aug[col][j] = aug[piv][j];
                aug[piv][j] = tmp;
            }
        }
        double inv = 1.0 / aug[col][col];
        for (int j = 0; j < 2 * p; j++) aug[col][j] *= inv;
        for (int r = 0; r < p; r++) {
            if (r == col) continue;
            double f = aug[r][col];
            for (int j = 0; j < 2 * p; j++) aug[r][j] -= f * aug[col][j];
        }
    }
    for (int i = 0; i < p; i++)
        for (int j = 0; j < p; j++) Ainv[i * p + j] = aug[i][p + j];
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void run_bjs(
    size_t N, size_t T, const int64_t *t_vals, const int64_t *g_unit, const double *Y,
    uint64_t flags, double t0_ms
) {
    uint8_t *unt = (uint8_t *)calloc(N * T, 1);
    size_t *cnt_i = (size_t *)calloc(N, sizeof(size_t));
    size_t *cnt_t = (size_t *)calloc(T, sizeof(size_t));
    double *alpha = (double *)calloc(N, sizeof(double));
    double *lam = (double *)calloc(T, sizeof(double));

    size_t n_treated = 0;
    int64_t max_e = -1;
    for (size_t t = 0; t < T; t++) {
        int64_t tv = t_vals[t];
        for (size_t i = 0; i < N; i++) {
            int64_t gi = g_unit[i];
            if (gi == 0 || tv < gi) {
                unt[t * N + i] = 1;
                cnt_i[i]++;
                cnt_t[t]++;
            } else {
                n_treated++;
                int64_t e = tv - gi;
                if (e > max_e) max_e = e;
            }
        }
    }

    for (int iter = 0; iter < 500; iter++) {
        double max_diff = 0.0;
        for (size_t i = 0; i < N; i++) {
            if (cnt_i[i] == 0) continue;
            double s = 0.0;
            for (size_t t = 0; t < T; t++) {
                if (unt[t * N + i]) s += Y[t * N + i] - lam[t];
            }
            double na = s / (double)cnt_i[i];
            double d = fabs(na - alpha[i]);
            if (d > max_diff) max_diff = d;
            alpha[i] = na;
        }
        for (size_t t = 0; t < T; t++) {
            if (cnt_t[t] == 0) continue;
            double s = 0.0;
            for (size_t i = 0; i < N; i++) {
                if (unt[t * N + i]) s += Y[t * N + i] - alpha[i];
            }
            double nl = s / (double)cnt_t[t];
            double d = fabs(nl - lam[t]);
            if (d > max_diff) max_diff = d;
            lam[t] = nl;
        }
        double sh = lam[0];
        for (size_t t = 0; t < T; t++) lam[t] -= sh;
        for (size_t i = 0; i < N; i++) alpha[i] += sh;
        if (max_diff < 1e-14) break;
    }

    double *tau = (double *)malloc(N * T * sizeof(double));
    double *eps = (double *)calloc(N * T, sizeof(double));
    double sum_all = 0.0;
    for (size_t t = 0; t < T; t++) {
        for (size_t i = 0; i < N; i++) {
            double r = Y[t * N + i] - (alpha[i] + lam[t]);
            tau[t * N + i] = r;
            if (unt[t * N + i]) eps[t * N + i] = r;
            else sum_all += r;
        }
    }
    double att_all = sum_all / (double)n_treated;

    /* Cohort-time demeaned treated residuals for BJS Theorem 3 conservative SE */
    int64_t uniq_g[64];
    size_t n_ug = 0;
    for (size_t i = 0; i < N; i++) {
        int64_t gi = g_unit[i];
        if (gi <= 0) continue;
        int found = 0;
        for (size_t k = 0; k < n_ug; k++) if (uniq_g[k] == gi) { found = 1; break; }
        if (!found && n_ug < 64) uniq_g[n_ug++] = gi;
    }
    for (size_t k = 0; k < n_ug; k++) {
        int64_t g = uniq_g[k];
        for (size_t t = 0; t < T; t++) {
            if (t_vals[t] < g) continue;
            double s = 0.0;
            size_t c = 0;
            for (size_t i = 0; i < N; i++) {
                if (g_unit[i] == g) { s += tau[t * N + i]; c++; }
            }
            double mu = (c > 0) ? (s / (double)c) : 0.0;
            for (size_t i = 0; i < N; i++) {
                if (g_unit[i] == g) eps[t * N + i] = tau[t * N + i] - mu;
            }
        }
    }

    /* Helper lambda-style weight solve for SE */
    double *rhs_i = (double *)malloc(N * sizeof(double));
    double *rhs_t = (double *)malloc(T * sizeof(double));
    double *a_w = (double *)malloc(N * sizeof(double));
    double *b_w = (double *)malloc(T * sizeof(double));
    double *w_mat = (double *)malloc(N * T * sizeof(double));

    size_t n_es = (max_e >= 0) ? (size_t)(max_e + 1) : 0;
    double *es_att = (double *)calloc(n_es + 1, sizeof(double));
    double *es_se = (double *)calloc(n_es + 1, sizeof(double));

    for (size_t target = 0; target <= n_es; target++) {
        memset(w_mat, 0, N * T * sizeof(double));
        memset(rhs_i, 0, N * sizeof(double));
        memset(rhs_t, 0, T * sizeof(double));
        size_t cnt_tr = 0;
        double s_tau = 0.0;
        for (size_t t = 0; t < T; t++) {
            int64_t tv = t_vals[t];
            for (size_t i = 0; i < N; i++) {
                if (unt[t * N + i]) continue;
                int match = (target == 0) ? 1 : ((tv - g_unit[i]) == (int64_t)(target - 1));
                if (match) {
                    cnt_tr++;
                    s_tau += tau[t * N + i];
                }
            }
        }
        if (cnt_tr == 0) continue;
        double wv = 1.0 / (double)cnt_tr;
        if (target > 0) es_att[target - 1] = s_tau * wv;
        for (size_t t = 0; t < T; t++) {
            int64_t tv = t_vals[t];
            for (size_t i = 0; i < N; i++) {
                if (unt[t * N + i]) continue;
                int match = (target == 0) ? 1 : ((tv - g_unit[i]) == (int64_t)(target - 1));
                if (match) {
                    w_mat[t * N + i] = wv;
                    rhs_i[i] -= wv;
                    rhs_t[t] -= wv;
                }
            }
        }
        memset(a_w, 0, N * sizeof(double));
        memset(b_w, 0, T * sizeof(double));
        for (int iter = 0; iter < 500; iter++) {
            double md = 0.0;
            for (size_t i = 0; i < N; i++) {
                if (cnt_i[i] == 0) continue;
                double s = 0.0;
                for (size_t t = 0; t < T; t++) if (unt[t * N + i]) s += b_w[t];
                double na = (rhs_i[i] - s) / (double)cnt_i[i];
                double d = fabs(na - a_w[i]);
                if (d > md) md = d;
                a_w[i] = na;
            }
            for (size_t t = 0; t < T; t++) {
                if (cnt_t[t] == 0) continue;
                double s = 0.0;
                for (size_t i = 0; i < N; i++) if (unt[t * N + i]) s += a_w[i];
                double nb = (rhs_t[t] - s) / (double)cnt_t[t];
                double d = fabs(nb - b_w[t]);
                if (d > md) md = d;
                b_w[t] = nb;
            }
            double sh = b_w[0];
            for (size_t t = 0; t < T; t++) b_w[t] -= sh;
            for (size_t i = 0; i < N; i++) a_w[i] += sh;
            if (md < 1e-14) break;
        }
        double var_sum = 0.0;
        for (size_t i = 0; i < N; i++) {
            double sc = 0.0;
            for (size_t t = 0; t < T; t++) {
                double v = unt[t * N + i] ? (a_w[i] + b_w[t]) : w_mat[t * N + i];
                sc += v * eps[t * N + i];
            }
            var_sum += sc * sc;
        }
        double se_val = sqrt(var_sum);
        if (target == 0) es_se[n_es] = se_val;
        else es_se[target - 1] = se_val;
    }

    double elapsed_ms = now_ms() - t0_ms;
    printf("ESTIMATOR=%llu\n", (unsigned long long)(flags & 3ULL));
    printf("CONTROL=%llu\n", (unsigned long long)((flags >> 2) & 1ULL));
    printf("BOOT_TYPE=%llu\n", (unsigned long long)((flags >> 3) & 1ULL));
    printf("N_UNITS=%zu\n", N);
    printf("T_PERIODS=%zu\n", T);
    printf("N_COHORTS=%zu\n", n_ug);
    printf("N_CELLS=0\n");
    printf("N_ES=%zu\n", n_es);
    printf("B_BOOT=0\n");
    printf("ATT_SIMPLE=%.17g\n", att_all);
    printf("SE_SIMPLE=%.17g\n", es_se[n_es]);
    printf("CBAND_CRIT_ES=0\n");
    printf("COMPUTE_MS=%.17g\n", elapsed_ms);
    for (size_t e = 0; e < n_es; e++) {
        printf("ES_E_%zu=%zu\n", e, e);
        printf("ATT_ES_%zu=%.17g\n", e, es_att[e]);
        printf("SE_ES_%zu=%.17g\n", e, es_se[e]);
    }

    free(unt); free(cnt_i); free(cnt_t); free(alpha); free(lam);
    free(tau); free(eps); free(rhs_i); free(rhs_t); free(a_w); free(b_w);
    free(w_mat); free(es_att); free(es_se);
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(Header)) return 2;
    void *mem = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mem == MAP_FAILED) return 3;

    const Header *h = (const Header *)mem;
    if (h->magic != MAGIC_U64) return 4;
    size_t N = (size_t)h->N;
    size_t T = (size_t)h->T;
    size_t K = (size_t)h->K;
    size_t n_cohorts = (size_t)h->n_cohorts;
    uint64_t B_boot = h->B_boot;
    uint64_t seed = h->seed;
    uint64_t flags = h->flags;
    if (argc >= 3) flags = strtoull(argv[2], NULL, 10);
    if (argc >= 4) B_boot = strtoull(argv[3], NULL, 10);

    const uint8_t *p = (const uint8_t *)mem + sizeof(Header);
    const int64_t *t_vals = (const int64_t *)p;
    p += T * sizeof(int64_t);
    const int64_t *cohort_vals = (const int64_t *)p;
    p += n_cohorts * sizeof(int64_t);
    const int64_t *g_unit = (const int64_t *)p;
    p += N * sizeof(int64_t);
    const double *Y = (const double *)p;
    p += T * N * sizeof(double);
    const double *X = (const double *)p;

    double t0_ms = now_ms();

    uint64_t est = flags & 3ULL;
    uint64_t notyet = (flags >> 2) & 1ULL;
    uint64_t boot_type = (flags >> 3) & 1ULL;

    if (est == 3) {
        run_bjs(N, T, t_vals, g_unit, Y, flags, t0_ms);
        munmap(mem, (size_t)st.st_size);
        return 0;
    }

    size_t M = n_cohorts * (T - 1);
    int P_dim = (est == 0) ? 1 : (int)(K + 1);
    size_t N_pad = (N + 1) & ~1ULL;

    double *att_gt = (double *)calloc(M, sizeof(double));
    double *se_gt = (double *)calloc(M, sizeof(double));
    double *inf_gt = (double *)calloc(M * N_pad, sizeof(double)); /* [m * N_pad + i] */
    int64_t *cell_g = (int64_t *)malloc(M * sizeof(int64_t));
    int64_t *cell_t = (int64_t *)malloc(M * sizeof(int64_t));
    double *dY = (double *)malloc(N * sizeof(double));
    double *m0 = (double *)malloc(N * sizeof(double));
    double *w_ipt = (double *)malloc(N * sizeof(double));
    uint8_t *G_ind = (uint8_t *)malloc(N);
    uint8_t *C_ind = (uint8_t *)malloc(N);

    double invN = 1.0 / (double)N;

    /* Precompute cohort probabilities P(G = g) */
    double *cohort_p = (double *)calloc(n_cohorts, sizeof(double));
    for (size_t c = 0; c < n_cohorts; c++) {
        size_t cnt = 0;
        for (size_t i = 0; i < N; i++) if (g_unit[i] == cohort_vals[c]) cnt++;
        cohort_p[c] = (double)cnt * invN;
    }

    size_t cell_idx = 0;
    for (size_t c = 0; c < n_cohorts; c++) {
        int64_t g = cohort_vals[c];
        double pG = cohort_p[c];
        double inv_pG = 1.0 / pG;
        for (size_t i = 0; i < N; i++) G_ind[i] = (g_unit[i] == g) ? 1 : 0;

        /* Find base index for g - 1 */
        size_t g_base_ti = 0;
        for (size_t ti = 0; ti < T; ti++) {
            if (t_vals[ti] == g - 1) { g_base_ti = ti; break; }
        }

        for (size_t ti = 1; ti < T; ti++) {
            int64_t tv = t_vals[ti];
            size_t bi = (tv >= g) ? g_base_ti : (ti - 1);
            cell_g[cell_idx] = g;
            cell_t[cell_idx] = tv;

            const double *Yt = Y + ti * N;
            const double *Yb = Y + bi * N;
            for (size_t i = 0; i < N; i++) dY[i] = Yt[i] - Yb[i];

            int64_t cutoff = (tv > g) ? tv : g;
            size_t nC = 0;
            for (size_t i = 0; i < N; i++) {
                uint8_t is_c = notyet ? ((g_unit[i] == 0) || (g_unit[i] > cutoff)) : (g_unit[i] == 0);
                C_ind[i] = is_c;
                nC += is_c;
            }
            double pC = (double)nC * invN;
            double inv_pC = 1.0 / pC;
            double *inf_m = inf_gt + cell_idx * N_pad;

            if (est == 0 || K == 0) {
                /* Unconditional CS21 */
                double sG = 0.0, sC = 0.0;
                for (size_t i = 0; i < N; i++) {
                    if (G_ind[i]) sG += dY[i];
                    if (C_ind[i]) sC += dY[i];
                }
                double muG = sG / (pG * (double)N);
                double muC = sC / (double)nC;
                double att = muG - muC;
                att_gt[cell_idx] = att;
                double ss = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double v = 0.0;
                    if (G_ind[i]) v += inv_pG * (dY[i] - muG);
                    if (C_ind[i]) v -= inv_pC * (dY[i] - muC);
                    inf_m[i] = v;
                    ss += v * v;
                }
                se_gt[cell_idx] = sqrt((ss * invN) * invN);
            } else if (est == 1) {
                /* Regression adjustment (method(reg)) */
                double XtX[256] = {0}, Xty[16] = {0}, beta[16] = {0}, M1[16] = {0};
                double EXX[256] = {0}, EXX_inv[256] = {0}, proj[16] = {0};
                for (size_t i = 0; i < N; i++) {
                    if (!C_ind[i] && !G_ind[i]) continue;
                    double xi[16];
                    xi[0] = 1.0;
                    for (size_t k = 0; k < K; k++) xi[k + 1] = X[k * N + i];
                    if (C_ind[i]) {
                        double dyi = dY[i];
                        for (int a = 0; a < P_dim; a++) {
                            Xty[a] += xi[a] * dyi;
                            for (int b = 0; b < P_dim; b++) XtX[a * P_dim + b] += xi[a] * xi[b];
                        }
                    }
                    if (G_ind[i]) {
                        for (int a = 0; a < P_dim; a++) M1[a] += inv_pG * xi[a];
                    }
                }
                for (int a = 0; a < P_dim; a++) {
                    M1[a] *= invN;
                    for (int b = 0; b < P_dim; b++) EXX[a * P_dim + b] = XtX[a * P_dim + b] * invN;
                }
                solve_linear(P_dim, XtX, Xty, beta);
                invert_matrix(P_dim, EXX, EXX_inv);
                /* proj = EXX_inv * M1 */
                for (int a = 0; a < P_dim; a++) {
                    double s = 0.0;
                    for (int b = 0; b < P_dim; b++) s += EXX_inv[a * P_dim + b] * M1[b];
                    proj[a] = s;
                }
                double att_sum = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double pred = beta[0];
                    for (size_t k = 0; k < K; k++) pred += beta[k + 1] * X[k * N + i];
                    m0[i] = pred;
                    if (G_ind[i]) att_sum += inv_pG * (dY[i] - pred);
                }
                double att = att_sum * invN;
                att_gt[cell_idx] = att;
                double ss = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double v = 0.0;
                    double res = dY[i] - m0[i];
                    if (G_ind[i]) v += inv_pG * (res - att);
                    if (C_ind[i]) {
                        double xdot = proj[0];
                        for (size_t k = 0; k < K; k++) xdot += proj[k + 1] * X[k * N + i];
                        v -= res * xdot;
                    }
                    inf_m[i] = v;
                    ss += v * v;
                }
                se_gt[cell_idx] = sqrt((ss * invN) * invN);
            } else {
                /* Improved Doubly-Robust (Sant'Anna & Zhao 2020 DRIMP: IPT + WLS) */
                double gamma[16] = {0};
                for (int iter = 0; iter < 50; iter++) {
                    double grad[16] = {0}, H[256] = {0}, step[16] = {0};
                    for (size_t i = 0; i < N; i++) {
                        if (!G_ind[i] && !C_ind[i]) continue;
                        double xi[16];
                        xi[0] = 1.0;
                        double eta = gamma[0];
                        for (size_t k = 0; k < K; k++) {
                            xi[k + 1] = X[k * N + i];
                            eta += gamma[k + 1] * xi[k + 1];
                        }
                        if (eta > 30.0) eta = 30.0;
                        if (eta < -30.0) eta = -30.0;
                        if (G_ind[i]) {
                            for (int a = 0; a < P_dim; a++) grad[a] += xi[a];
                        } else {
                            double ee = exp(eta);
                            for (int a = 0; a < P_dim; a++) {
                                grad[a] -= ee * xi[a];
                                for (int b = 0; b < P_dim; b++) H[a * P_dim + b] += ee * xi[a] * xi[b];
                            }
                        }
                    }
                    /* H is positive definite (-Hessian), so gamma += H^{-1} grad */
                    if (solve_linear(P_dim, H, grad, step) != 0) break;
                    double maxs = 0.0;
                    for (int a = 0; a < P_dim; a++) {
                        gamma[a] += step[a];
                        if (fabs(step[a]) > maxs) maxs = fabs(step[a]);
                    }
                    if (maxs < 1e-13) break;
                }
                double sum_wC = 0.0;
                double XtWX[256] = {0}, XtWy[16] = {0}, beta[16] = {0};
                for (size_t i = 0; i < N; i++) {
                    if (!C_ind[i]) { w_ipt[i] = 0.0; continue; }
                    double xi[16];
                    xi[0] = 1.0;
                    double eta = gamma[0];
                    for (size_t k = 0; k < K; k++) {
                        xi[k + 1] = X[k * N + i];
                        eta += gamma[k + 1] * xi[k + 1];
                    }
                    if (eta > 30.0) eta = 30.0;
                    if (eta < -30.0) eta = -30.0;
                    double wi = exp(eta);
                    w_ipt[i] = wi;
                    sum_wC += wi;
                    double dyi = dY[i];
                    for (int a = 0; a < P_dim; a++) {
                        XtWy[a] += wi * xi[a] * dyi;
                        for (int b = 0; b < P_dim; b++) XtWX[a * P_dim + b] += wi * xi[a] * xi[b];
                    }
                }
                solve_linear(P_dim, XtWX, XtWy, beta);
                double inv_mean_wC = (double)N / sum_wC;
                double mean_eta_t = 0.0, mean_eta_c = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double pred = beta[0];
                    for (size_t k = 0; k < K; k++) pred += beta[k + 1] * X[k * N + i];
                    m0[i] = pred;
                    double res = dY[i] - pred;
                    if (G_ind[i]) mean_eta_t += inv_pG * res;
                    if (C_ind[i]) mean_eta_c += (w_ipt[i] * inv_mean_wC) * res;
                }
                mean_eta_t *= invN;
                mean_eta_c *= invN;
                att_gt[cell_idx] = mean_eta_t - mean_eta_c;
                double ss = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double res = dY[i] - m0[i];
                    double v = 0.0;
                    if (G_ind[i]) v += inv_pG * (res - mean_eta_t);
                    if (C_ind[i]) v -= (w_ipt[i] * inv_mean_wC) * (res - mean_eta_c);
                    inf_m[i] = v;
                    ss += v * v;
                }
                se_gt[cell_idx] = sqrt((ss * invN) * invN);
            }
            cell_idx++;
        }
    }

    /* Simple Overall Aggregation (post-treatment cells t >= g) */
    double S_pg_simple = 0.0;
    for (size_t m = 0; m < M; m++) {
        if (cell_t[m] >= cell_g[m]) {
            size_t c = m / (T - 1);
            S_pg_simple += cohort_p[c];
        }
    }
    double att_simple = 0.0;
    for (size_t m = 0; m < M; m++) {
        if (cell_t[m] >= cell_g[m]) {
            size_t c = m / (T - 1);
            att_simple += (cohort_p[c] / S_pg_simple) * att_gt[m];
        }
    }
    double *if_simple = (double *)calloc(N, sizeof(double));
    for (size_t m = 0; m < M; m++) {
        if (cell_t[m] < cell_g[m]) continue;
        size_t c = m / (T - 1);
        double wm = cohort_p[c] / S_pg_simple;
        double dm = (att_gt[m] - att_simple) / S_pg_simple;
        double pg = cohort_p[c];
        int64_t g = cell_g[m];
        const double *inf_m = inf_gt + m * N_pad;
        for (size_t i = 0; i < N; i++) {
            double gi_ind = (g_unit[i] == g) ? 1.0 : 0.0;
            if_simple[i] += wm * inf_m[i] + dm * (gi_ind - pg);
        }
    }
    double ss_simple = 0.0;
    for (size_t i = 0; i < N; i++) ss_simple += if_simple[i] * if_simple[i];
    double se_simple = sqrt((ss_simple * invN) * invN);

    /* Event-study unique horizons e = t - g sorted ascending */
    int64_t es_vals[256];
    size_t n_es = 0;
    for (size_t m = 0; m < M; m++) {
        int64_t e = cell_t[m] - cell_g[m];
        int found = 0;
        for (size_t j = 0; j < n_es; j++) if (es_vals[j] == e) { found = 1; break; }
        if (!found) es_vals[n_es++] = e;
    }
    for (size_t i = 0; i < n_es; i++) {
        for (size_t j = i + 1; j < n_es; j++) {
            if (es_vals[j] < es_vals[i]) {
                int64_t tmp = es_vals[i]; es_vals[i] = es_vals[j]; es_vals[j] = tmp;
            }
        }
    }

    double *att_es = (double *)calloc(n_es, sizeof(double));
    double *se_es = (double *)calloc(n_es, sizeof(double));
    double *psi_es = (double *)calloc(n_es * N_pad, sizeof(double)); /* scaled Psi_tilde[j * N_pad + i] */

    for (size_t j = 0; j < n_es; j++) {
        int64_t e = es_vals[j];
        double S_e = 0.0;
        for (size_t m = 0; m < M; m++) {
            if (cell_t[m] - cell_g[m] == e) S_e += cohort_p[m / (T - 1)];
        }
        double val = 0.0;
        for (size_t m = 0; m < M; m++) {
            if (cell_t[m] - cell_g[m] == e) {
                val += (cohort_p[m / (T - 1)] / S_e) * att_gt[m];
            }
        }
        att_es[j] = val;
        double *row_j = psi_es + j * N_pad;
        for (size_t m = 0; m < M; m++) {
            if (cell_t[m] - cell_g[m] != e) continue;
            size_t c = m / (T - 1);
            double wm = cohort_p[c] / S_e;
            double dm = (att_gt[m] - val) / S_e;
            double pg = cohort_p[c];
            int64_t g = cell_g[m];
            const double *inf_m = inf_gt + m * N_pad;
            for (size_t i = 0; i < N; i++) {
                double gi_ind = (g_unit[i] == g) ? 1.0 : 0.0;
                row_j[i] += wm * inf_m[i] + dm * (gi_ind - pg);
            }
        }
        double ss = 0.0;
        for (size_t i = 0; i < N; i++) ss += row_j[i] * row_j[i];
        double se_j = sqrt((ss * invN) * invN);
        se_es[j] = se_j;
        double scale = (se_j > 0.0) ? (invN / se_j) : 0.0;
        for (size_t i = 0; i < N; i++) row_j[i] *= scale;
    }

    /* Multiplier Bootstrap for Simultaneous 95% Event-Study Uniform Confidence Band */
    double cband_crit = 0.0;
    if (B_boot > 0 && n_es > 0) {
        double *sup_t = (double *)malloc(B_boot * sizeof(double));
        double *W = (double *)calloc(4 * N_pad, sizeof(double));
        uint64_t rng = seed;
        uint64_t b = 0;
        while (b < B_boot) {
            uint64_t chunk = (B_boot - b >= 4) ? 4 : (B_boot - b);
            for (uint64_t k = 0; k < chunk; k++) {
                double *wk = W + k * N_pad;
                if (boot_type == 0) {
                    uint64_t bits = 0;
                    for (size_t i = 0; i < N; i++) {
                        if ((i & 63) == 0) bits = splitmix64(&rng);
                        wk[i] = ((bits >> (i & 63)) & 1ULL) ? 1.0 : -1.0;
                    }
                } else {
                    for (size_t i = 0; i < N; i++) {
                        uint64_t r = splitmix64(&rng);
                        wk[i] = (r < MAMMEN_THRESH) ? MAMMEN_LO : MAMMEN_HI;
                    }
                }
            }
            double mx[4] = {0.0, 0.0, 0.0, 0.0};
            for (size_t j = 0; j < n_es; j++) {
                const double *pj = psi_es + j * N_pad;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                const double *w0 = W + 0 * N_pad;
                const double *w1 = W + 1 * N_pad;
                const double *w2 = W + 2 * N_pad;
                const double *w3 = W + 3 * N_pad;
                for (size_t i = 0; i < N_pad; i++) {
                    double v = pj[i];
                    s0 += v * w0[i];
                    s1 += v * w1[i];
                    s2 += v * w2[i];
                    s3 += v * w3[i];
                }
                double a0 = fabs(s0), a1 = fabs(s1), a2 = fabs(s2), a3 = fabs(s3);
                if (a0 > mx[0]) mx[0] = a0;
                if (a1 > mx[1]) mx[1] = a1;
                if (a2 > mx[2]) mx[2] = a2;
                if (a3 > mx[3]) mx[3] = a3;
            }
            for (uint64_t k = 0; k < chunk; k++) sup_t[b + k] = mx[k];
            b += chunk;
        }
        qsort(sup_t, (size_t)B_boot, sizeof(double), cmp_double);
        /* Type-7 empirical 0.95 quantile */
        double pos = 0.95 * (double)(B_boot - 1);
        size_t lo = (size_t)floor(pos);
        size_t hi = (lo + 1 < B_boot) ? (lo + 1) : lo;
        double frac = pos - (double)lo;
        cband_crit = sup_t[lo] + frac * (sup_t[hi] - sup_t[lo]);
        free(sup_t);
        free(W);
    }

    double elapsed_ms = now_ms() - t0_ms;

    printf("ESTIMATOR=%llu\n", (unsigned long long)est);
    printf("CONTROL=%llu\n", (unsigned long long)notyet);
    printf("BOOT_TYPE=%llu\n", (unsigned long long)boot_type);
    printf("N_UNITS=%zu\n", N);
    printf("T_PERIODS=%zu\n", T);
    printf("N_COHORTS=%zu\n", n_cohorts);
    printf("N_CELLS=%zu\n", M);
    printf("N_ES=%zu\n", n_es);
    printf("B_BOOT=%llu\n", (unsigned long long)B_boot);
    printf("ATT_SIMPLE=%.17g\n", att_simple);
    printf("SE_SIMPLE=%.17g\n", se_simple);
    printf("CBAND_CRIT_ES=%.17g\n", cband_crit);
    printf("COMPUTE_MS=%.17g\n", elapsed_ms);
    for (size_t m = 0; m < M; m++) {
        printf("ATT_GT_%zu=%.17g\n", m, att_gt[m]);
        printf("SE_GT_%zu=%.17g\n", m, se_gt[m]);
    }
    for (size_t j = 0; j < n_es; j++) {
        printf("ES_E_%zu=%lld\n", j, (long long)es_vals[j]);
        printf("ATT_ES_%zu=%.17g\n", j, att_es[j]);
        printf("SE_ES_%zu=%.17g\n", j, se_es[j]);
    }

    free(att_gt); free(se_gt); free(inf_gt); free(cell_g); free(cell_t);
    free(dY); free(m0); free(w_ipt); free(G_ind); free(C_ind); free(cohort_p);
    free(if_simple); free(att_es); free(se_es); free(psi_es);
    munmap(mem, (size_t)st.st_size);
    return 0;
}
