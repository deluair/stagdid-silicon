/*
 * Multi-core pthread C -O3 -mcpu=native baseline for stagdid-silicon.
 * Parallelizes the B=9,999 multiplier bootstrap across all CPU cores with
 * exact per-chunk SplitMix64 jump-ahead so outputs match single-core C, Python,
 * and raw ARM64 bit-for-bit (Class C parity with shared draws).
 */

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_U64 0x3130444944533243ULL
#define MAMMEN_THRESH 0xB955889E2A5C4834ULL
#define MAMMEN_LO (-0.61803398874989484820)
#define MAMMEN_HI (1.61803398874989484820)

typedef struct {
    uint64_t magic, N, T, K, n_cohorts, B_boot, seed, flags;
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
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (maxv < 1e-18) return -1;
        if (piv != col) {
            for (int j = col; j <= p; j++) {
                double tmp = aug[col][j]; aug[col][j] = aug[piv][j]; aug[piv][j] = tmp;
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
            if (v > maxv) { maxv = v; piv = r; }
        }
        if (maxv < 1e-18) return -1;
        if (piv != col) {
            for (int j = 0; j < 2 * p; j++) {
                double tmp = aug[col][j]; aug[col][j] = aug[piv][j]; aug[piv][j] = tmp;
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
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    uint64_t b_start, b_end;
    uint64_t seed, boot_type;
    size_t N, N_pad, n_es;
    const double *psi_es;
    double *sup_t;
} BootTask;

static void *boot_worker(void *arg) {
    BootTask *t = (BootTask *)arg;
    size_t N = t->N, N_pad = t->N_pad, n_es = t->n_es;
    uint64_t words_per_rep = (t->boot_type == 0) ? ((N + 63ULL) / 64ULL) : (uint64_t)N;
    uint64_t rng = t->seed + t->b_start * words_per_rep * 0x9E3779B97F4A7C15ULL;
    double *W = (double *)calloc(4 * N_pad, sizeof(double));
    uint64_t b = t->b_start;
    while (b < t->b_end) {
        uint64_t chunk = (t->b_end - b >= 4) ? 4 : (t->b_end - b);
        for (uint64_t k = 0; k < chunk; k++) {
            double *wk = W + k * N_pad;
            if (t->boot_type == 0) {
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
        const double *w0 = W, *w1 = W + N_pad, *w2 = W + 2 * N_pad, *w3 = W + 3 * N_pad;
        for (size_t j = 0; j < n_es; j++) {
            const double *pj = t->psi_es + j * N_pad;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (size_t i = 0; i < N_pad; i++) {
                double v = pj[i];
                s0 += v * w0[i]; s1 += v * w1[i]; s2 += v * w2[i]; s3 += v * w3[i];
            }
            double a0 = fabs(s0), a1 = fabs(s1), a2 = fabs(s2), a3 = fabs(s3);
            if (a0 > mx[0]) mx[0] = a0;
            if (a1 > mx[1]) mx[1] = a1;
            if (a2 > mx[2]) mx[2] = a2;
            if (a3 > mx[3]) mx[3] = a3;
        }
        for (uint64_t k = 0; k < chunk; k++) t->sup_t[b + k] = mx[k];
        b += chunk;
    }
    free(W);
    return NULL;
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
    size_t N = (size_t)h->N, T = (size_t)h->T, K = (size_t)h->K, n_cohorts = (size_t)h->n_cohorts;
    uint64_t B_boot = h->B_boot, seed = h->seed, flags = h->flags;
    if (argc >= 3) flags = strtoull(argv[2], NULL, 10);
    if (argc >= 4) B_boot = strtoull(argv[3], NULL, 10);

    const uint8_t *p = (const uint8_t *)mem + sizeof(Header);
    const int64_t *t_vals = (const int64_t *)p; p += T * sizeof(int64_t);
    const int64_t *cohort_vals = (const int64_t *)p; p += n_cohorts * sizeof(int64_t);
    const int64_t *g_unit = (const int64_t *)p; p += N * sizeof(int64_t);
    const double *Y = (const double *)p; p += T * N * sizeof(double);
    const double *X = (const double *)p;

    double t0_ms = now_ms();
    uint64_t est = flags & 3ULL, notyet = (flags >> 2) & 1ULL, boot_type = (flags >> 3) & 1ULL;
    size_t M = n_cohorts * (T - 1);
    int P_dim = (est == 0) ? 1 : (int)(K + 1);
    size_t N_pad = (N + 1) & ~1ULL;

    double *att_gt = (double *)calloc(M, sizeof(double));
    double *se_gt = (double *)calloc(M, sizeof(double));
    double *inf_gt = (double *)calloc(M * N_pad, sizeof(double));
    int64_t *cell_g = (int64_t *)malloc(M * sizeof(int64_t));
    int64_t *cell_t = (int64_t *)malloc(M * sizeof(int64_t));
    double *dY = (double *)malloc(N * sizeof(double));
    double *m0 = (double *)malloc(N * sizeof(double));
    double *w_ipt = (double *)malloc(N * sizeof(double));
    uint8_t *G_ind = (uint8_t *)malloc(N);
    uint8_t *C_ind = (uint8_t *)malloc(N);
    double invN = 1.0 / (double)N;

    double *cohort_p = (double *)calloc(n_cohorts, sizeof(double));
    for (size_t c = 0; c < n_cohorts; c++) {
        size_t cnt = 0;
        for (size_t i = 0; i < N; i++) if (g_unit[i] == cohort_vals[c]) cnt++;
        cohort_p[c] = (double)cnt * invN;
    }

    size_t cell_idx = 0;
    for (size_t c = 0; c < n_cohorts; c++) {
        int64_t g = cohort_vals[c];
        double pG = cohort_p[c], inv_pG = 1.0 / pG;
        for (size_t i = 0; i < N; i++) G_ind[i] = (g_unit[i] == g) ? 1 : 0;
        size_t g_base_ti = 0;
        for (size_t ti = 0; ti < T; ti++) if (t_vals[ti] == g - 1) { g_base_ti = ti; break; }
        for (size_t ti = 1; ti < T; ti++) {
            int64_t tv = t_vals[ti];
            size_t bi = (tv >= g) ? g_base_ti : (ti - 1);
            cell_g[cell_idx] = g; cell_t[cell_idx] = tv;
            const double *Yt = Y + ti * N, *Yb = Y + bi * N;
            for (size_t i = 0; i < N; i++) dY[i] = Yt[i] - Yb[i];
            int64_t cutoff = (tv > g) ? tv : g;
            size_t nC = 0;
            for (size_t i = 0; i < N; i++) {
                uint8_t is_c = notyet ? ((g_unit[i] == 0) || (g_unit[i] > cutoff)) : (g_unit[i] == 0);
                C_ind[i] = is_c; nC += is_c;
            }
            double pC = (double)nC * invN, inv_pC = 1.0 / pC;
            double *inf_m = inf_gt + cell_idx * N_pad;
            if (est == 0 || K == 0) {
                double sG = 0.0, sC = 0.0;
                for (size_t i = 0; i < N; i++) {
                    if (G_ind[i]) sG += dY[i];
                    if (C_ind[i]) sC += dY[i];
                }
                double muG = sG / (pG * (double)N), muC = sC / (double)nC;
                att_gt[cell_idx] = muG - muC;
                double ss = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double v = 0.0;
                    if (G_ind[i]) v += inv_pG * (dY[i] - muG);
                    if (C_ind[i]) v -= inv_pC * (dY[i] - muC);
                    inf_m[i] = v; ss += v * v;
                }
                se_gt[cell_idx] = sqrt((ss * invN) * invN);
            } else if (est == 1) {
                double XtX[256] = {0}, Xty[16] = {0}, beta[16] = {0}, M1[16] = {0};
                double EXX[256] = {0}, EXX_inv[256] = {0}, proj[16] = {0};
                for (size_t i = 0; i < N; i++) {
                    if (!C_ind[i] && !G_ind[i]) continue;
                    double xi[16]; xi[0] = 1.0;
                    for (size_t k = 0; k < K; k++) xi[k + 1] = X[k * N + i];
                    if (C_ind[i]) {
                        double dyi = dY[i];
                        for (int a = 0; a < P_dim; a++) {
                            Xty[a] += xi[a] * dyi;
                            for (int b = 0; b < P_dim; b++) XtX[a * P_dim + b] += xi[a] * xi[b];
                        }
                    }
                    if (G_ind[i]) for (int a = 0; a < P_dim; a++) M1[a] += inv_pG * xi[a];
                }
                for (int a = 0; a < P_dim; a++) {
                    M1[a] *= invN;
                    for (int b = 0; b < P_dim; b++) EXX[a * P_dim + b] = XtX[a * P_dim + b] * invN;
                }
                solve_linear(P_dim, XtX, Xty, beta);
                invert_matrix(P_dim, EXX, EXX_inv);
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
                    double v = 0.0, res = dY[i] - m0[i];
                    if (G_ind[i]) v += inv_pG * (res - att);
                    if (C_ind[i]) {
                        double xdot = proj[0];
                        for (size_t k = 0; k < K; k++) xdot += proj[k + 1] * X[k * N + i];
                        v -= res * xdot;
                    }
                    inf_m[i] = v; ss += v * v;
                }
                se_gt[cell_idx] = sqrt((ss * invN) * invN);
            } else {
                double gamma[16] = {0};
                for (int iter = 0; iter < 50; iter++) {
                    double grad[16] = {0}, H[256] = {0}, step[16] = {0};
                    for (size_t i = 0; i < N; i++) {
                        if (!G_ind[i] && !C_ind[i]) continue;
                        double xi[16]; xi[0] = 1.0; double eta = gamma[0];
                        for (size_t k = 0; k < K; k++) {
                            xi[k + 1] = X[k * N + i]; eta += gamma[k + 1] * xi[k + 1];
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
                    if (solve_linear(P_dim, H, grad, step) != 0) break;
                    double maxs = 0.0;
                    for (int a = 0; a < P_dim; a++) {
                        gamma[a] += step[a];
                        if (fabs(step[a]) > maxs) maxs = fabs(step[a]);
                    }
                    if (maxs < 1e-13) break;
                }
                double sum_wC = 0.0, XtWX[256] = {0}, XtWy[16] = {0}, beta[16] = {0};
                for (size_t i = 0; i < N; i++) {
                    if (!C_ind[i]) { w_ipt[i] = 0.0; continue; }
                    double xi[16]; xi[0] = 1.0; double eta = gamma[0];
                    for (size_t k = 0; k < K; k++) {
                        xi[k + 1] = X[k * N + i]; eta += gamma[k + 1] * xi[k + 1];
                    }
                    if (eta > 30.0) eta = 30.0;
                    if (eta < -30.0) eta = -30.0;
                    double wi = exp(eta); w_ipt[i] = wi; sum_wC += wi;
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
                mean_eta_t *= invN; mean_eta_c *= invN;
                att_gt[cell_idx] = mean_eta_t - mean_eta_c;
                double ss = 0.0;
                for (size_t i = 0; i < N; i++) {
                    double res = dY[i] - m0[i], v = 0.0;
                    if (G_ind[i]) v += inv_pG * (res - mean_eta_t);
                    if (C_ind[i]) v -= (w_ipt[i] * inv_mean_wC) * (res - mean_eta_c);
                    inf_m[i] = v; ss += v * v;
                }
                se_gt[cell_idx] = sqrt((ss * invN) * invN);
            }
            cell_idx++;
        }
    }

    double S_pg_simple = 0.0;
    for (size_t m = 0; m < M; m++) if (cell_t[m] >= cell_g[m]) S_pg_simple += cohort_p[m / (T - 1)];
    double att_simple = 0.0;
    for (size_t m = 0; m < M; m++) if (cell_t[m] >= cell_g[m]) att_simple += (cohort_p[m / (T - 1)] / S_pg_simple) * att_gt[m];
    double *if_simple = (double *)calloc(N, sizeof(double));
    for (size_t m = 0; m < M; m++) {
        if (cell_t[m] < cell_g[m]) continue;
        size_t c = m / (T - 1);
        double wm = cohort_p[c] / S_pg_simple, dm = (att_gt[m] - att_simple) / S_pg_simple, pg = cohort_p[c];
        int64_t g = cell_g[m];
        const double *inf_m = inf_gt + m * N_pad;
        for (size_t i = 0; i < N; i++) if_simple[i] += wm * inf_m[i] + dm * ((g_unit[i] == g ? 1.0 : 0.0) - pg);
    }
    double ss_s = 0.0;
    for (size_t i = 0; i < N; i++) ss_s += if_simple[i] * if_simple[i];
    double se_simple = sqrt((ss_s * invN) * invN);

    int64_t es_vals[256]; size_t n_es = 0;
    for (size_t m = 0; m < M; m++) {
        int64_t e = cell_t[m] - cell_g[m];
        int found = 0;
        for (size_t j = 0; j < n_es; j++) if (es_vals[j] == e) { found = 1; break; }
        if (!found) es_vals[n_es++] = e;
    }
    for (size_t i = 0; i < n_es; i++)
        for (size_t j = i + 1; j < n_es; j++)
            if (es_vals[j] < es_vals[i]) { int64_t tmp = es_vals[i]; es_vals[i] = es_vals[j]; es_vals[j] = tmp; }

    double *att_es = (double *)calloc(n_es, sizeof(double));
    double *se_es = (double *)calloc(n_es, sizeof(double));
    double *psi_es = (double *)calloc(n_es * N_pad, sizeof(double));
    for (size_t j = 0; j < n_es; j++) {
        int64_t e = es_vals[j];
        double S_e = 0.0;
        for (size_t m = 0; m < M; m++) if (cell_t[m] - cell_g[m] == e) S_e += cohort_p[m / (T - 1)];
        double val = 0.0;
        for (size_t m = 0; m < M; m++) if (cell_t[m] - cell_g[m] == e) val += (cohort_p[m / (T - 1)] / S_e) * att_gt[m];
        att_es[j] = val;
        double *row_j = psi_es + j * N_pad;
        for (size_t m = 0; m < M; m++) {
            if (cell_t[m] - cell_g[m] != e) continue;
            size_t c = m / (T - 1);
            double wm = cohort_p[c] / S_e, dm = (att_gt[m] - val) / S_e, pg = cohort_p[c];
            int64_t g = cell_g[m];
            const double *inf_m = inf_gt + m * N_pad;
            for (size_t i = 0; i < N; i++) row_j[i] += wm * inf_m[i] + dm * ((g_unit[i] == g ? 1.0 : 0.0) - pg);
        }
        double ss = 0.0;
        for (size_t i = 0; i < N; i++) ss += row_j[i] * row_j[i];
        double se_j = sqrt((ss * invN) * invN);
        se_es[j] = se_j;
        double scale = (se_j > 0.0) ? (invN / se_j) : 0.0;
        for (size_t i = 0; i < N; i++) row_j[i] *= scale;
    }

    double cband_crit = 0.0;
    if (B_boot > 0 && n_es > 0) {
        double *sup_t = (double *)malloc(B_boot * sizeof(double));
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpu < 1) ncpu = 1;
        if (ncpu > 16) ncpu = 16;
        pthread_t threads[16];
        BootTask tasks[16];
        uint64_t per = (B_boot + (uint64_t)ncpu - 1ULL) / (uint64_t)ncpu;
        int n_active = 0;
        for (long t = 0; t < ncpu; t++) {
            uint64_t bs = (uint64_t)t * per;
            if (bs >= B_boot) break;
            uint64_t be = bs + per;
            if (be > B_boot) be = B_boot;
            tasks[n_active] = (BootTask){bs, be, seed, boot_type, N, N_pad, n_es, psi_es, sup_t};
            pthread_create(&threads[n_active], NULL, boot_worker, &tasks[n_active]);
            n_active++;
        }
        for (int t = 0; t < n_active; t++) pthread_join(threads[t], NULL);
        qsort(sup_t, (size_t)B_boot, sizeof(double), cmp_double);
        double pos = 0.95 * (double)(B_boot - 1);
        size_t lo = (size_t)floor(pos), hi = (lo + 1 < B_boot) ? (lo + 1) : lo;
        cband_crit = sup_t[lo] + (pos - (double)lo) * (sup_t[hi] - sup_t[lo]);
        free(sup_t);
    }

    double elapsed_ms = now_ms() - t0_ms;
    printf("ESTIMATOR=%llu\nCONTROL=%llu\nBOOT_TYPE=%llu\nN_UNITS=%zu\nT_PERIODS=%zu\nN_COHORTS=%zu\nN_CELLS=%zu\nN_ES=%zu\nB_BOOT=%llu\n",
           (unsigned long long)est, (unsigned long long)notyet, (unsigned long long)boot_type,
           N, T, n_cohorts, M, n_es, (unsigned long long)B_boot);
    printf("ATT_SIMPLE=%.17g\nSE_SIMPLE=%.17g\nCBAND_CRIT_ES=%.17g\nCOMPUTE_MS=%.17g\n",
           att_simple, se_simple, cband_crit, elapsed_ms);
    for (size_t m = 0; m < M; m++) printf("ATT_GT_%zu=%.17g\nSE_GT_%zu=%.17g\n", m, att_gt[m], m, se_gt[m]);
    for (size_t j = 0; j < n_es; j++) printf("ES_E_%zu=%lld\nATT_ES_%zu=%.17g\nSE_ES_%zu=%.17g\n", j, (long long)es_vals[j], j, att_es[j], j, se_es[j]);

    free(att_gt); free(se_gt); free(inf_gt); free(cell_g); free(cell_t);
    free(dY); free(m0); free(w_ipt); free(G_ind); free(C_ind); free(cohort_p);
    free(if_simple); free(att_es); free(se_es); free(psi_es);
    munmap(mem, (size_t)st.st_size);
    return 0;
}
