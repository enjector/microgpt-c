/*
 * test_microgpt_ncm.c — ADR-0025 gate G0 (engineering half).
 *
 * Every hand-written backward in microgpt_ncm.c is compared against central
 * finite differences in DOUBLE precision (built with NCM_FORCE_DOUBLE).
 * A wrong gradient still lets loss go down — that is how the core engine's
 * RMSNorm rms^2 defect survived — so these tests are the guard.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "microgpt_ncm.h"

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                                     \
  do {                                                       \
    if (cond) g_pass++;                                      \
    else { g_fail++; printf("  FAIL: " __VA_ARGS__); printf("\n"); } \
  } while (0)

static double relerr(double a, double b) {
  double den = fabs(a) + fabs(b);
  if (den < 1e-9) return 0.0;
  return fabs(a - b) / den;
}

/* ---------------------------------------------------------------- RMSNorm */
static void test_rmsnorm(void) {
  NcmRng r; ncm_rng_seed(&r, 11);
  enum { D = 13 };
  double x[D], c[D], y[D], dx[D] = {0}, dy[D];
  for (int i = 0; i < D; i++) { x[i] = 2.0 * ncm_rng_normal(&r); c[i] = ncm_rng_normal(&r); dy[i] = c[i]; }
  ncm_rmsnorm_bwd(x, dy, D, dx);
  double worst = 0;
  for (int i = 0; i < D; i++) {
    double h = 1e-6, s0 = 0, s1 = 0, xi = x[i];
    x[i] = xi + h; ncm_rmsnorm_fwd(x, D, y); for (int j = 0; j < D; j++) s1 += c[j] * y[j];
    x[i] = xi - h; ncm_rmsnorm_fwd(x, D, y); for (int j = 0; j < D; j++) s0 += c[j] * y[j];
    x[i] = xi;
    double e = relerr((s1 - s0) / (2 * h), dx[i]);
    if (e > worst) worst = e;
  }
  printf("rmsnorm_bwd vs FD (rms~2): max rel err %.2e\n", worst);
  CHECK(worst < 1e-6, "rmsnorm backward mismatch %.3e", worst);
}

/* ------------------------------------------------------------ NcmNet FD -- */
enum { MASK_FULL, MASK_BLOCK, MASK_CAUSAL };

static void build_mask(int kind, int T, int P, unsigned char *m) {
  /* P = prefix length; positions >= P form two blocks [P, P+B1) [P+B1, T) */
  int B1 = (T - P) / 2;
  for (int q = 0; q < T; q++)
    for (int k = 0; k < T; k++) {
      int a = 1;
      if (kind == MASK_BLOCK) {
        if (q < P) a = k < P;
        else {
          int bq = q < P + B1 ? 0 : 1, bk = k < P ? -1 : (k < P + B1 ? 0 : 1);
          a = (k < P) || (bq == bk);
        }
      } else if (kind == MASK_CAUSAL) {
        a = (k < P) || (q >= P && k <= q);
        if (q < P) a = k < P;
      }
      m[q * T + k] = (unsigned char)a;
    }
}

static void test_net_fd(int kind, const char *name) {
  NcmRng r; ncm_rng_seed(&r, 100 + kind);
  NcmNetCfg cfg = {8, 2, 2, 12, 9, 5, 3, 4};
  NcmNet net; ncm_net_init(&net, &cfg, &r);
  /* larger init so the test exercises non-trivial activations */
  for (size_t i = 0; i < net.n_params; i++) net.p[i] = 0.3 * ncm_rng_normal(&r);
  const int T = 8, P = 3;
  int tok[8] = {1, 4, 0, -1, -1, 2, -1, 3}, pos[8] = {0, 1, 2, 3, 5, 6, 7, 8};
  int tgt[8] = {-1, 2, -1, 0, 3, 1, 2, -1};
  double vec[8 * 3], w8[8], dvec[8 * 3] = {0};
  for (int i = 0; i < 24; i++) vec[i] = ncm_rng_normal(&r);
  for (int i = 0; i < 8; i++) w8[i] = 0.5 + ncm_rng_unif(&r);
  unsigned char mask[64];
  build_mask(kind, T, P, mask);
  NcmSeq s = {T, tok, vec, pos, mask, tgt, w8};
  NcmWork *w = ncm_work_new(&cfg);
  double *G = calloc(net.n_params, sizeof(double));
  const double scale = 0.7;
  ncm_net_fwd_bwd(&net, &s, w, G, scale, dvec);
  double worst = 0; size_t worst_i = 0; int nchk = 0;
  for (size_t i = 0; i < net.n_params; i++) {
    double h = 1e-5, pi = net.p[i];
    net.p[i] = pi + h; double l1 = ncm_net_forward(&net, &s, w, NULL);
    net.p[i] = pi - h; double l0 = ncm_net_forward(&net, &s, w, NULL);
    net.p[i] = pi;
    double fd = scale * (l1 - l0) / (2 * h);
    double e = relerr(fd, G[i]);
    if (fabs(fd) + fabs(G[i]) > 1e-7 && e > worst) { worst = e; worst_i = i; }
    nchk++;
  }
  double worst_v = 0;
  for (int i = 0; i < 24; i++) {
    double h = 1e-5, vi = vec[i];
    vec[i] = vi + h; double l1 = ncm_net_forward(&net, &s, w, NULL);
    vec[i] = vi - h; double l0 = ncm_net_forward(&net, &s, w, NULL);
    vec[i] = vi;
    double e = relerr(scale * (l1 - l0) / (2 * h), dvec[i]);
    if (e > worst_v) worst_v = e;
  }
  printf("net FD [%s]: %d params, max rel err %.2e (param %zu); vec-input max rel err %.2e\n",
         name, nchk, worst, worst_i, worst_v);
  CHECK(worst < 1e-4, "net param grad mismatch [%s] %.3e", name, worst);
  CHECK(worst_v < 1e-4, "net vec-input grad mismatch [%s] %.3e", name, worst_v);
  /* mask is respected: perturbing a masked-out key must not change an output */
  if (kind != MASK_FULL) {
    double lg0[8 * 4], lg1[8 * 4];
    ncm_net_forward(&net, &s, w, lg0);
    double keep = vec[7 * 3]; vec[7 * 3] += 1.0; /* position 7: last block */
    ncm_net_forward(&net, &s, w, lg1);
    vec[7 * 3] = keep;
    double dmax = 0; /* prefix (q<P) can never see position 7 */
    for (int q = 0; q < P; q++) for (int j = 0; j < 4; j++) dmax = fmax(dmax, fabs(lg0[q * 4 + j] - lg1[q * 4 + j]));
    CHECK(dmax == 0.0, "mask leak into prefix [%s] %.3e", name, dmax);
  }
  free(G); ncm_work_free(w); ncm_net_free(&net);
}

/* ------------------------------------------------------------ tokeniser -- */
static void test_tok(void) {
  NcmRng r; ncm_rng_seed(&r, 7);
  int ell[12] = {1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 81};
  NcmNetCfg dc = {8, 1, 2, 16, 81, 0, 6, 9};
  NcmTok t;
  CHECK(ncm_tok_init(&t, 81, 9, 6, 12, 16, ell, &dc, &r) == 0, "tok init");
  double worst_d = 0, worst_u = 0;
  for (int k = 0; k < 12; k++) {
    const double *D = t.down + t.off[k], *U = t.up + t.off[k];
    for (int j = 0; j < ell[k]; j++) { double s = 0; for (int i = 0; i < 81; i++) s += D[j * 81 + i]; worst_d = fmax(worst_d, fabs(s - 1)); }
    for (int i = 0; i < 81; i++) { double s = 0; for (int j = 0; j < ell[k]; j++) s += U[i * ell[k] + j]; worst_u = fmax(worst_u, fabs(s - 1)); }
  }
  CHECK(worst_d < 1e-12 && worst_u < 1e-12, "resize rows must sum to 1 (%.2e %.2e)", worst_d, worst_u);
  /* level 81 is the identity in both directions */
  int ident = 1;
  for (int i = 0; i < 81; i++) for (int j = 0; j < 81; j++) {
    double e = (i == j) ? 1.0 : 0.0;
    if (fabs(t.down[t.off[11] + i * 81 + j] - e) > 1e-12 || fabs(t.up[t.off[11] + i * 81 + j] - e) > 1e-12) ident = 0;
  }
  CHECK(ident, "finest level should be identity");

  /* Pre-registered analytic observation (E22 §1.4): with 1-D area pooling,
   * levels ell=1 (whole board) and ell=9 (one row each) pool every VALID
   * solution to the same vector, so they carry no information about it. */
  int p1[81], s1[81], p2[81], s2[81];
  while (!ncm_sudoku_generate(&r, 30, p1, s1)) {}
  while (!ncm_sudoku_generate(&r, 30, p2, s2)) {}
  double z1[81 * 6], z2[81 * 6], a[81 * 6], b[81 * 6];
  for (int i = 0; i < 81; i++) for (int c = 0; c < 6; c++) {
    z1[i * 6 + c] = t.emb[(s1[i] - 1) * 6 + c]; z2[i * 6 + c] = t.emb[(s2[i] - 1) * 6 + c];
  }
  int lv[3] = {0, 4, 7}; /* ell = 1, 9, 26 */
  for (int q = 0; q < 3; q++) {
    ncm_tok_pool(&t, lv[q], z1, a); ncm_tok_pool(&t, lv[q], z2, b);
    double dm = 0; for (int i = 0; i < ell[lv[q]] * 6; i++) dm = fmax(dm, fabs(a[i] - b[i]));
    printf("pool ell=%2d: max |pool(sol1)-pool(sol2)| = %.2e\n", ell[lv[q]], dm);
    if (q < 2) CHECK(dm < 1e-12, "ell=%d should be constant over valid solutions", ell[lv[q]]);
    else CHECK(dm > 1e-6, "ell=26 should distinguish solutions");
  }

  /* decoder gradient through ncm_tok_item vs FD (codes fixed under small
   * decoder perturbations, so the loss is smooth in decoder params) */
  for (size_t i = 0; i < t.dec.n_params; i++) t.dec.p[i] = 0.3 * ncm_rng_normal(&r);
  int x[81]; for (int i = 0; i < 81; i++) x[i] = s1[i] - 1;
  NcmTokScratch *sc = ncm_tok_scratch_new(&t);
  NcmWork *w = ncm_work_new(&t.dec.c);
  double *Gd = calloc(t.dec.n_params, sizeof(double)), *Ge = calloc(9 * 6, sizeof(double));
  ncm_tok_item(&t, x, 7, 7, 0.25, w, sc, Gd, Ge, 1.0);
  double worst = 0;
  for (size_t i = 0; i < t.dec.n_params; i += 7) {
    double h = 1e-5, pi = t.dec.p[i];
    double *g0 = calloc(t.dec.n_params, sizeof(double)), *e0 = calloc(54, sizeof(double));
    t.dec.p[i] = pi + h; double l1 = ncm_tok_item(&t, x, 7, 7, 0.25, w, sc, g0, e0, 1.0);
    t.dec.p[i] = pi - h; double l0 = ncm_tok_item(&t, x, 7, 7, 0.25, w, sc, g0, e0, 1.0);
    t.dec.p[i] = pi; free(g0); free(e0);
    double fd = (l1 - l0) / (2 * h), e = relerr(fd, Gd[i]);
    if (fabs(fd) + fabs(Gd[i]) > 1e-7 && e > worst) worst = e;
  }
  printf("tokeniser decoder FD via ncm_tok_item: max rel err %.2e\n", worst);
  CHECK(worst < 1e-4, "tok decoder grad mismatch %.3e", worst);
  free(Gd); free(Ge); ncm_tok_scratch_free(sc); ncm_work_free(w); ncm_tok_free(&t);
}

/* ---------------------------------------------------------------- Sudoku -- */
static void test_sudoku(void) {
  NcmRng r; ncm_rng_seed(&r, 3);
  int ok = 0, uniq = 0, valid = 0, prop40 = 0, n = 20;
  for (int i = 0; i < n; i++) {
    int p[81], s[81], sol[81], cl = 0;
    if (!ncm_sudoku_generate(&r, 40, p, s)) continue;
    ok++;
    for (int c = 0; c < 81; c++) cl += p[c] != 0;
    if (cl == 40 && ncm_sudoku_count_solutions(p, 2, sol) == 1 && !memcmp(sol, s, sizeof(sol))) uniq++;
    valid += ncm_sudoku_is_valid_solution(s);
    int out[81];
    if (ncm_sudoku_propagate(p, out) && !memcmp(out, s, sizeof(out))) prop40++;
  }
  printf("sudoku: %d/%d generated, %d unique+40 clues, %d valid, %d solved by singles\n", ok, n, uniq, valid, prop40);
  CHECK(ok == n && uniq == n && valid == n, "sudoku generator");
  int bad[81]; for (int c = 0; c < 81; c++) bad[c] = (c % 9) + 1; /* rows ok, columns repeat */
  CHECK(!ncm_sudoku_is_valid_solution(bad), "invalid grid accepted");
}

int main(void) {
  test_rmsnorm();
  test_net_fd(MASK_FULL, "full");
  test_net_fd(MASK_BLOCK, "block-diag+prefix");
  test_net_fd(MASK_CAUSAL, "causal+prefix");
  test_tok();
  test_sudoku();
  printf("\n%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
