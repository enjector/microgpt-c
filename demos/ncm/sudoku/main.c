/*
 * ncm_sudoku — E22 / ADR-0025: coarse-to-fine (NCM-style) Sudoku generation
 * versus one-shot parallel (K1), mask-predict (MP) and causal AR, all built
 * from the SAME microgpt_ncm transformer.
 *
 *   ncm_sudoku gen       --n N --seed S --clues-min A --clues-max B --out F
 *   ncm_sudoku tok-train --data F --steps N --out tok.bin
 *   ncm_sudoku tok-eval  --tok tok.bin --data F
 *   ncm_sudoku train     --variant ncm|k1|mp|ar --data F --steps N --out m.bin
 *                        [--tok tok.bin] [--corrupt R] [--lr X] [--batch B]
 *   ncm_sudoku eval      --variant V --model m.bin [--tok tok.bin] --data F
 *                        [--best-of N] [--per-board out.tsv]
 *   ncm_sudoku baseline  --data F       (SOLVER and PROP, model-free)
 *
 * Data lines:  <clues>\t<puzzle 81, '.' blank>\t<solution 81>
 * Common: --threads T (default 8), --seed S.
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "microgpt_ncm.h"

/* ------------------------------------------------------------------ args */
static int g_argc;
static char **g_argv;
static const char *arg_s(const char *k, const char *def) {
  for (int i = 2; i + 1 < g_argc; i++) if (!strcmp(g_argv[i], k)) return g_argv[i + 1];
  return def;
}
static long arg_l(const char *k, long def) { const char *s = arg_s(k, NULL); return s ? atol(s) : def; }
static double arg_d(const char *k, double def) { const char *s = arg_s(k, NULL); return s ? atof(s) : def; }
static double now_s(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ data */
typedef struct { int clues, p[81], s[81]; } Board;
typedef struct { Board *b; int n; } Data;

static int load_data(const char *path, Data *D) {
  FILE *f = fopen(path, "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
  int cap = 1024; D->b = malloc(sizeof(Board) * cap); D->n = 0;
  char line[512], pz[128], sl[128]; int cl;
  while (fgets(line, sizeof line, f)) {
    if (sscanf(line, "%d\t%100s\t%100s", &cl, pz, sl) != 3 || strlen(pz) != 81 || strlen(sl) != 81) continue;
    if (D->n == cap) { cap *= 2; D->b = realloc(D->b, sizeof(Board) * cap); }
    Board *b = &D->b[D->n++];
    b->clues = cl;
    for (int i = 0; i < 81; i++) { b->p[i] = pz[i] == '.' ? 0 : pz[i] - '0'; b->s[i] = sl[i] - '0'; }
  }
  fclose(f);
  return 0;
}

/* --------------------------------------------------------- thread pool-ish */
typedef struct { void (*fn)(void *, int, int, int); void *ctx; int lo, hi, tid; } Job;
static void *job_run(void *a) { Job *j = a; j->fn(j->ctx, j->lo, j->hi, j->tid); return NULL; }
static void parallel_for(int n, int nth, void (*fn)(void *, int, int, int), void *ctx) {
  if (nth > n) nth = n > 0 ? n : 1;
  pthread_t th[64]; Job jb[64];
  for (int t = 0; t < nth; t++) {
    jb[t] = (Job){fn, ctx, (int)((long)n * t / nth), (int)((long)n * (t + 1) / nth), t};
    pthread_create(&th[t], NULL, job_run, &jb[t]);
  }
  for (int t = 0; t < nth; t++) pthread_join(th[t], NULL);
}

/* =================================================================== gen */
typedef struct { Board *out; uint64_t seed; int cmin, cmax; } GenCtx;
static void gen_job(void *c_, int lo, int hi, int tid) {
  (void)tid; GenCtx *c = c_;
  for (int i = lo; i < hi; i++) {
    NcmRng r; ncm_rng_seed(&r, c->seed * 1000003ULL + (uint64_t)i);
    Board *b = &c->out[i];
    b->clues = c->cmin + ncm_rng_int(&r, c->cmax - c->cmin + 1);
    while (!ncm_sudoku_generate(&r, b->clues, b->p, b->s)) {}
  }
}
static int cmd_gen(void) {
  int n = (int)arg_l("--n", 1000), nth = (int)arg_l("--threads", 8);
  GenCtx c = {calloc((size_t)n, sizeof(Board)), (uint64_t)arg_l("--seed", 1),
              (int)arg_l("--clues-min", 30), (int)arg_l("--clues-max", 40)};
  double t0 = now_s();
  parallel_for(n, nth, gen_job, &c);
  FILE *f = fopen(arg_s("--out", "train.tsv"), "w");
  for (int i = 0; i < n; i++) {
    char pz[82], sl[82];
    for (int k = 0; k < 81; k++) { pz[k] = c.out[i].p[k] ? '0' + c.out[i].p[k] : '.'; sl[k] = '0' + c.out[i].s[k]; }
    pz[81] = sl[81] = 0;
    fprintf(f, "%d\t%s\t%s\n", c.out[i].clues, pz, sl);
  }
  fclose(f);
  printf("generated %d boards (clues %d..%d, seed %ld) in %.1fs\n", n, c.cmin, c.cmax, arg_l("--seed", 1), now_s() - t0);
  free(c.out);
  return 0;
}

/* ============================================================= baselines */
static int cmd_baseline(void) {
  Data D; if (load_data(arg_s("--data", "dev.tsv"), &D)) return 1;
  int bins[3] = {40, 35, 30}, nb[3] = {0}, sv[3] = {0}, pr[3] = {0};
  for (int i = 0; i < D.n; i++) {
    int bi = D.b[i].clues >= 40 ? 0 : D.b[i].clues >= 35 ? 1 : 2, sol[81], out[81];
    nb[bi]++;
    if (ncm_sudoku_count_solutions(D.b[i].p, 2, sol) == 1 && !memcmp(sol, D.b[i].s, sizeof sol)) sv[bi]++;
    if (ncm_sudoku_propagate(D.b[i].p, out) && !memcmp(out, D.b[i].s, sizeof out)) pr[bi]++;
  }
  for (int k = 0; k < 3; k++)
    if (nb[k]) printf("bin %d: n=%d  SOLVER %d (%.1f%%)  PROP %d (%.1f%%)\n", bins[k], nb[k], sv[k], 100.0 * sv[k] / nb[k], pr[k], 100.0 * pr[k] / nb[k]);
  return 0;
}

/* ============================================================ tokeniser */
static const int ELL[12] = {1, 2, 4, 6, 9, 13, 18, 26, 37, 50, 67, 81};
#define TOK_D 64

typedef struct {
  NcmTok *t; Data *D; int *idx; int B; double beta; int commit_full; double *ce, *mse;
  NcmWork **w; NcmTokScratch **sc; ncm_real **gd, **ge; int *kcut;
  double *loss; int *codes; ncm_real *u;
} TokCtx;
static void tok_job(void *c_, int lo, int hi, int tid) {
  TokCtx *c = c_;
  int C = ncm_code_total(c->t);
  double l = 0;
  for (int b = lo; b < hi; b++) {
    int x[81]; const Board *bd = &c->D->b[c->idx[b]];
    for (int i = 0; i < 81; i++) x[i] = bd->s[i] - 1;
    l += ncm_tok_item(c->t, x, c->kcut[b], c->commit_full ? 12 : c->kcut[b], c->beta, c->w[tid], c->sc[tid], c->gd[tid], c->ge[tid], (ncm_real)(1.0 / c->B));
    c->ce[tid] += c->sc[tid]->last_ce; c->mse[tid] += c->sc[tid]->last_mse;
    memcpy(c->codes + (size_t)b * C, c->sc[tid]->codes, sizeof(int) * C);
    memcpy(c->u + (size_t)b * C * TOK_D, c->sc[tid]->u, sizeof(ncm_real) * C * TOK_D);
  }
  c->loss[tid] += l;
}

static int cmd_tok_train(void) {
  Data D; if (load_data(arg_s("--data", "train.tsv"), &D)) return 1;
  long steps = arg_l("--steps", 3000); int B = (int)arg_l("--batch", 128), nth = (int)arg_l("--threads", 8);
  double lr = arg_d("--lr", 1e-3), nested = arg_d("--nested", 0.5);
  NcmRng r; ncm_rng_seed(&r, (uint64_t)arg_l("--seed", 42));
  NcmNetCfg dc = {TOK_D, 1, 4, 256, 81, 0, TOK_D, 9};
  NcmTok t; ncm_tok_init(&t, 81, 9, TOK_D, 12, 16, ELL, &dc, &r);
  int C = ncm_code_total(&t);
  NcmAdam ad, ae;
  ncm_adam_init(&ad, t.dec.n_params, lr, 0.01, 1.0);
  ncm_adam_init(&ae, (size_t)9 * TOK_D, lr, 0.0, 1.0);
  TokCtx c = {&t, &D, malloc(sizeof(int) * B), B, arg_d("--beta", 0.25), (int)arg_l("--commit-full", 0), calloc(nth, sizeof(double)), calloc(nth, sizeof(double)), calloc(nth, sizeof(void *)), calloc(nth, sizeof(void *)),
              calloc(nth, sizeof(void *)), calloc(nth, sizeof(void *)), malloc(sizeof(int) * B),
              calloc(nth, sizeof(double)), malloc(sizeof(int) * (size_t)B * C), malloc(sizeof(ncm_real) * (size_t)B * C * TOK_D)};
  for (int i = 0; i < nth; i++) {
    c.w[i] = ncm_work_new(&t.dec.c); c.sc[i] = ncm_tok_scratch_new(&t);
    c.gd[i] = calloc(t.dec.n_params, sizeof(ncm_real)); c.ge[i] = calloc(9 * TOK_D, sizeof(ncm_real));
  }
  double t0 = now_s(), lacc = 0, cea = 0, msea = 0;
  for (long st = 0; st < steps; st++) {
    for (int b = 0; b < B; b++) {
      c.idx[b] = ncm_rng_int(&r, D.n);
      /* nested dropout: with prob `nested` keep a random prefix of levels */
      c.kcut[b] = ncm_rng_unif(&r) < nested ? 1 + ncm_rng_int(&r, 11) : 12;
    }
    for (int i = 0; i < nth; i++) { memset(c.gd[i], 0, sizeof(ncm_real) * t.dec.n_params); memset(c.ge[i], 0, sizeof(ncm_real) * 9 * TOK_D); c.loss[i] = 0; c.ce[i] = 0; c.mse[i] = 0; }
    parallel_for(B, nth, tok_job, &c);
    for (int i = 1; i < nth; i++) {
      for (size_t j = 0; j < t.dec.n_params; j++) c.gd[0][j] += c.gd[i][j];
      for (int j = 0; j < 9 * TOK_D; j++) c.ge[0][j] += c.ge[i][j];
      c.loss[0] += c.loss[i]; c.ce[0] += c.ce[i]; c.mse[0] += c.mse[i];
    }
    double lrn = ncm_lr_schedule(lr, st, 200, steps);
    cea += c.ce[0] / B; msea += c.mse[0] / B;
    ncm_adam_step(&ad, t.dec.p, c.gd[0], lrn);
    ncm_adam_step(&ae, t.emb, c.ge[0], lrn);
    ncm_tok_ema_update(&t, c.codes, c.u, B, 0.99, &r);
    lacc += c.loss[0] / B;
    if ((st + 1) % 100 == 0) { double en = 0; for (int j = 0; j < 9 * TOK_D; j++) en += (double)t.emb[j] * t.emb[j];
      printf("tok step %ld/%ld loss %.4f ce %.4f mse %.4f |emb|rms %.3f lr %.2e (%.0fs)\n", st + 1, steps, lacc / 100, cea / 100, msea / 100, sqrt(en / (9 * TOK_D)), lrn, now_s() - t0); fflush(stdout); lacc = cea = msea = 0; }
  }
  FILE *f = fopen(arg_s("--out", "tok.bin"), "wb"); ncm_tok_save(&t, f); fclose(f);
  printf("saved tokeniser (%zu decoder params) to %s\n", t.dec.n_params, arg_s("--out", "tok.bin"));
  return 0;
}

static int load_tok(const char *path, NcmTok *t) {
  FILE *f = fopen(path, "rb");
  if (!f || ncm_tok_load(t, f)) { fprintf(stderr, "cannot load tokeniser %s\n", path); return -1; }
  fclose(f); return 0;
}

typedef struct { NcmTok *t; Data *D; int *exact; int (*lvl)[12]; int *used; NcmWork **w; } TokEvalCtx; /* used: nth x 12 x 16 */
static void tokeval_job(void *c_, int lo, int hi, int tid) {
  TokEvalCtx *c = c_;
  int C = ncm_code_total(c->t);
  int *codes = malloc(sizeof(int) * C);
  ncm_real *zh = malloc(sizeof(ncm_real) * 81 * TOK_D);
  for (int i = lo; i < hi; i++) {
    int x[81], y[81];
    for (int k = 0; k < 81; k++) x[k] = c->D->b[i].s[k] - 1;
    ncm_tok_encode(c->t, x, codes, NULL);
    for (int k = 1; k <= 12; k++) {
      ncm_tok_recon(c->t, codes, k, zh);
      ncm_tok_decode(c->t, zh, c->w[tid], y);
      int ok = 0; for (int q = 0; q < 81; q++) ok += x[q] == y[q];
      c->lvl[i][k - 1] = ok;
    }
    c->exact[i] = c->lvl[i][11] == 81;
    int co = 0;
    for (int k = 0; k < 12; k++) { for (int j = 0; j < ELL[k]; j++) c->used[(tid * 12 + k) * 16 + codes[co + j]] = 1; co += ELL[k]; }
  }
  free(codes); free(zh);
}
static int cmd_tok_eval(void) {
  NcmTok t; if (load_tok(arg_s("--tok", "tok.bin"), &t)) return 1;
  Data D; if (load_data(arg_s("--data", "dev.tsv"), &D)) return 1;
  int nth = (int)arg_l("--threads", 8);
  TokEvalCtx c = {&t, &D, calloc(D.n, sizeof(int)), calloc(D.n, sizeof(int[12])), calloc((size_t)nth * 12 * 16, sizeof(int)), calloc(nth, sizeof(void *))};
  for (int i = 0; i < nth; i++) c.w[i] = ncm_work_new(&t.dec.c);
  parallel_for(D.n, nth, tokeval_job, &c);
  int ex = 0; for (int i = 0; i < D.n; i++) ex += c.exact[i];
  printf("tokeniser exact full-depth reconstruction: %d/%d (%.2f%%)\n", ex, D.n, 100.0 * ex / D.n);
  printf("level  ell  mean cells correct after decoding levels 1..k   codes used (of 16)\n");
  for (int k = 0; k < 12; k++) {
    double m = 0; for (int i = 0; i < D.n; i++) m += c.lvl[i][k];
    int u = 0;
    for (int v = 0; v < 16; v++) { int any = 0; for (int q = 0; q < nth; q++) any |= c.used[(q * 12 + k) * 16 + v]; u += any; }
    printf("%5d %4d  %6.2f   %2d\n", k + 1, ELL[k], m / D.n, u);
  }
  return 0;
}

/* ============================================================ generators */
enum { V_NCM, V_K1, V_MP, V_AR };
static int variant_id(const char *s) {
  if (!strcmp(s, "ncm")) return V_NCM;
  if (!strcmp(s, "k1")) return V_K1;
  if (!strcmp(s, "mp")) return V_MP;
  if (!strcmp(s, "ar")) return V_AR;
  return -1;
}
#define TOK_MASK 10
#define TOK_TDIG(d_) (10 + (d_)) /* target-side digit tokens 11..19 */
#define C_TOTAL 314 /* sum ELL */
/* Clue side-channel (E22 §3 pre-freeze decision, --clue-in 1): every target
 * position also receives the one-hot clue (blank or 1..9) of the cells it
 * covers, area-pooled for coarse NCM levels.  Without it, copying clue i into
 * target i needs attention to find prefix i from a uniform start, and training
 * sat at the ln 9 stationary point.  All four variants get it identically. */
#define CLUE_D 10
#define TGT_D 10 /* one-hot of the target-side token: MASK or digit 1..9 */
static int g_clue = 0;
static int vec_w(int v) { return v == V_NCM ? TOK_D + (g_clue ? CLUE_D : 0) : TGT_D + CLUE_D; }
/* Pool the clue one-hots of board p over level k's cells: out is ell_k x CLUE_D.
 * tok may be NULL for the finest level (identity pooling). */
static void clue_pool(const NcmTok *t, int k, const int *p, ncm_real *out, int stride) {
  int e = t ? t->ell[k] : 81;
  for (int j = 0; j < e; j++) {
    ncm_real *o = out + (size_t)j * stride;
    for (int c = 0; c < CLUE_D; c++) o[c] = 0;
    if (!t || e == 81) { o[p[j]] = 1; continue; }
    const ncm_real *dr = t->down + t->off[k] + (size_t)j * 81;
    for (int i = 0; i < 81; i++) o[p[i]] += dr[i];
  }
}
/* Target-side vector row for the K1/MP/AR variants. */
static void tgt_row(ncm_real *o, int tokid, int clue) {
  for (int c = 0; c < TGT_D + CLUE_D; c++) o[c] = 0;
  o[tokid - TOK_MASK] = 1; o[TGT_D + clue] = 1;
}
/* NCM level-k vector inputs at rows [0,ell_k) of out (stride vec_w). */
static void ncm_level_vec(const NcmTok *t, int k, const ncm_real *zc, const int *p, ncm_real *out) {
  int W = vec_w(V_NCM);
  ncm_real tmp[81 * TOK_D];
  ncm_tok_pool(t, k, zc, tmp);
  for (int j = 0; j < t->ell[k]; j++) memcpy(out + (size_t)j * W, tmp + (size_t)j * TOK_D, sizeof(ncm_real) * TOK_D);
  if (g_clue) clue_pool(t, k, p, out + TOK_D, W);
}

static NcmNetCfg gen_cfg(int v) {
  NcmNetCfg c = {(int)arg_l("--d", 128), (int)arg_l("--layers", 4), (int)arg_l("--heads", 4), (int)arg_l("--mlp", 512), 0, 20, 0, 0};
  if (v == V_NCM) { c.T = 81 + C_TOTAL; c.d_vec = vec_w(v); c.n_out = 16; }
  else { c.T = 162; c.n_out = 9; c.d_vec = g_clue ? vec_w(v) : 0; }
  return c;
}

/* masks, built once */
static unsigned char *g_mask_ncm, *g_mask_k1, *g_mask_ar;
static int g_lvl_off[13];
static void build_masks(void) {
  g_lvl_off[0] = 0; for (int k = 0; k < 12; k++) g_lvl_off[k + 1] = g_lvl_off[k] + ELL[k];
  int T = 81 + C_TOTAL;
  g_mask_ncm = calloc((size_t)T * T, 1);
  for (int q = 0; q < T; q++) {
    int bq = q < 81 ? -1 : 0;
    if (q >= 81) { while (81 + g_lvl_off[bq + 1] <= q) bq++; }
    for (int k = 0; k < T; k++) {
      if (k < 81) { g_mask_ncm[q * T + k] = 1; continue; }
      if (q < 81) continue;
      int bk = 0; while (81 + g_lvl_off[bk + 1] <= k) bk++;
      g_mask_ncm[q * T + k] = bq == bk;
    }
  }
  g_mask_k1 = calloc(162 * 162, 1); g_mask_ar = calloc(162 * 162, 1);
  for (int q = 0; q < 162; q++)
    for (int k = 0; k < 162; k++) {
      int pre = k < 81;
      g_mask_k1[q * 162 + k] = q < 81 ? pre : 1;
      g_mask_ar[q * 162 + k] = q < 81 ? pre : (pre || k <= q);
    }
}
/* Position ids (E22 §3, pre-freeze design decision): a position that stands
 * for exactly one cell shares that cell's position embedding, so target i can
 * find clue i.  Coarse NCM levels (ell < 81) cover several cells and keep
 * their own entries. */
static int ncm_pos_id(int k, int j) { return k == 11 ? j : 81 + g_lvl_off[k] + j; }

/* mask for an NCM inference sub-sequence: prefix + level k block */
static void ncm_sub_mask(int k, unsigned char *m) {
  int T = 81 + ELL[k];
  for (int q = 0; q < T; q++) for (int j = 0; j < T; j++) m[q * T + j] = (j < 81) || (q >= 81);
}

typedef struct {
  int v; NcmNet *net; NcmTok *tok; Data *D; int *idx; int B; double corrupt;
  NcmWork **w; ncm_real **g; double *loss; uint64_t step_seed;
} TrainCtx;

/* Build one training sequence for variant v. Buffers sized for NCM. */
static void build_train_seq(const TrainCtx *c, const Board *bd, NcmRng *r, int *tok, int *tgt,
                            ncm_real *vec, ncm_real *wgt, int *pos, NcmSeq *s) {
  for (int i = 0; i < 81; i++) { tok[i] = bd->p[i]; tgt[i] = -1; wgt[i] = 1; pos[i] = i; }
  if (c->v == V_NCM) {
    int x[81], codes[C_TOTAL], cor[C_TOTAL];
    for (int i = 0; i < 81; i++) x[i] = bd->s[i] - 1;
    ncm_tok_encode(c->tok, x, codes, NULL);
    for (int k = 0; k < 12; k++) {
      double rate = c->corrupt * 2.0 * (11 - k) / 11.0; /* linear, mean = corrupt */
      if (rate > 1) rate = 1;
      for (int j = 0; j < ELL[k]; j++) {
        int id = g_lvl_off[k] + j;
        cor[id] = ncm_rng_unif(r) < rate ? ncm_rng_int(r, 16) : codes[id];
      }
    }
    ncm_real zc[81 * TOK_D];
    for (int k = 0; k < 12; k++) {
      ncm_tok_recon(c->tok, cor, k, zc);
      ncm_level_vec(c->tok, k, zc, bd->p, vec + (size_t)(81 + g_lvl_off[k]) * vec_w(V_NCM));
      for (int j = 0; j < ELL[k]; j++) {
        int t = 81 + g_lvl_off[k] + j;
        tok[t] = -1; tgt[t] = codes[g_lvl_off[k] + j]; wgt[t] = 1; pos[t] = ncm_pos_id(k, j);
      }
    }
    *s = (NcmSeq){81 + C_TOTAL, tok, vec, pos, g_mask_ncm, tgt, wgt};
    return;
  }
  double tmask = c->v == V_MP ? 1.0 - ncm_rng_unif(r) : 1.0; /* (0,1] */
  int any = 0;
  for (int i = 0; i < 81; i++) {
    int t = 81 + i; wgt[t] = 1; pos[t] = i;
    if (c->v == V_AR) { tok[t] = i == 0 ? TOK_MASK : TOK_TDIG(bd->s[i - 1]); tgt[t] = bd->s[i] - 1; continue; }
    int masked = c->v == V_K1 || ncm_rng_unif(r) < tmask;
    tok[t] = masked ? TOK_MASK : TOK_TDIG(bd->s[i]);
    tgt[t] = masked ? bd->s[i] - 1 : -1;
    any |= masked;
  }
  if (!any) { int i = ncm_rng_int(r, 81); tok[81 + i] = TOK_MASK; tgt[81 + i] = bd->s[i] - 1; }
  if (g_clue) for (int i = 0; i < 81; i++) { tgt_row(vec + (size_t)(81 + i) * vec_w(c->v), tok[81 + i], bd->p[i]); tok[81 + i] = -1; }
  *s = (NcmSeq){162, tok, g_clue ? vec : NULL, pos, c->v == V_AR ? g_mask_ar : g_mask_k1, tgt, wgt};
}

static void train_job(void *c_, int lo, int hi, int tid) {
  TrainCtx *c = c_;
  int T = 81 + C_TOTAL, tok[81 + C_TOTAL], tgt[81 + C_TOTAL], pos[81 + C_TOTAL];
  ncm_real *vec = calloc((size_t)T * (TOK_D + CLUE_D), sizeof(ncm_real)), wgt[81 + C_TOTAL];
  double l = 0;
  for (int b = lo; b < hi; b++) {
    NcmRng r; ncm_rng_seed(&r, c->step_seed * 7919ULL + (uint64_t)b);
    NcmSeq s;
    build_train_seq(c, &c->D->b[c->idx[b]], &r, tok, tgt, vec, wgt, pos, &s);
    int n = 0; for (int t = 0; t < s.T; t++) n += tgt[t] >= 0;
    /* per-item mean over its loss positions, averaged over the batch */
    l += ncm_net_fwd_bwd(c->net, &s, c->w[tid], c->g[tid], (ncm_real)(1.0 / ((double)c->B * n)), NULL) / n;

  }
  c->loss[tid] += l;
  free(vec);
}

static int cmd_train(void) {
  int v = variant_id(arg_s("--variant", "ncm"));
  if (v < 0) { fprintf(stderr, "bad --variant\n"); return 1; }
  Data D; if (load_data(arg_s("--data", "train.tsv"), &D)) return 1;
  NcmTok tok; if (v == V_NCM && load_tok(arg_s("--tok", "tok.bin"), &tok)) return 1;
  build_masks();
  long steps = arg_l("--steps", 2000); int B = (int)arg_l("--batch", 64), nth = (int)arg_l("--threads", 8);
  double lr = arg_d("--lr", 1e-3);
  uint64_t seed = (uint64_t)arg_l("--seed", 42);
  NcmRng r; ncm_rng_seed(&r, seed);
  NcmNetCfg cfg = gen_cfg(v);
  NcmNet net; ncm_net_init(&net, &cfg, &r);
  NcmAdam ad; ncm_adam_init(&ad, net.n_params, lr, 0.01, 1.0);
  printf("variant %s: %zu params, T=%d, %ld steps x batch %d = %ld examples, corrupt %.2f\n",
         arg_s("--variant", "ncm"), net.n_params, cfg.T, steps, B, steps * B, arg_d("--corrupt", 0.25));
  TrainCtx c = {v, &net, v == V_NCM ? &tok : NULL, &D, malloc(sizeof(int) * B), B, arg_d("--corrupt", 0.25),
                calloc(nth, sizeof(void *)), calloc(nth, sizeof(void *)), calloc(nth, sizeof(double)), 0};
  for (int i = 0; i < nth; i++) { c.w[i] = ncm_work_new(&cfg); c.g[i] = calloc(net.n_params, sizeof(ncm_real)); }
  /* Data order: a fixed seeded permutation stream shared by all variants
   * (same --seed => same boards in the same order). */
  NcmRng dr; ncm_rng_seed(&dr, seed ^ 0xD47AULL);
  int *perm = malloc(sizeof(int) * D.n); long cursor = D.n;
  double t0 = now_s(), lacc = 0;
  long log_every = arg_l("--log", 50);
  for (long st = 0; st < steps; st++) {
    for (int b = 0; b < B; b++) {
      if (cursor >= D.n) {
        for (int i = 0; i < D.n; i++) perm[i] = i;
        for (int i = D.n - 1; i > 0; i--) { int j = ncm_rng_int(&dr, i + 1); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        cursor = 0;
      }
      c.idx[b] = perm[cursor++];
    }
    c.step_seed = seed * 1000003ULL + (uint64_t)st;
    for (int i = 0; i < nth; i++) { memset(c.g[i], 0, sizeof(ncm_real) * net.n_params); c.loss[i] = 0; }
    parallel_for(B, nth, train_job, &c);
    for (int i = 1; i < nth; i++) { for (size_t j = 0; j < net.n_params; j++) c.g[0][j] += c.g[i][j]; c.loss[0] += c.loss[i]; }
    double lrn = ncm_lr_schedule(lr, st, arg_l("--warmup", 300), steps);
    ncm_adam_step(&ad, net.p, c.g[0], lrn);
    lacc += c.loss[0] / B;
    if ((st + 1) % log_every == 0) {
      printf("step %ld/%ld loss %.4f lr %.2e (%.0fs, %.1f ex/s)\n", st + 1, steps, lacc / log_every, lrn,
             now_s() - t0, (double)(st + 1) * B / (now_s() - t0));
      fflush(stdout); lacc = 0;
    }
    if (arg_s("--ckpt-every", NULL) && (st + 1) % arg_l("--ckpt-every", 1000) == 0) {
      FILE *f = fopen(arg_s("--out", "model.bin"), "wb"); ncm_net_save(&net, f); fclose(f);
    }
  }
  FILE *f = fopen(arg_s("--out", "model.bin"), "wb"); ncm_net_save(&net, f); fclose(f);
  printf("saved %s (%.0fs total)\n", arg_s("--out", "model.bin"), now_s() - t0);
  return 0;
}

/* ================================================================= eval */
typedef struct {
  int v; NcmNet *net; NcmTok *tok; Data *D; int best_of; double temp;
  NcmWork **w, **wd; int *solved, *cells, *any_valid; int (*traj)[12]; long *nfe; double *secs;
  int *clamped; /* E22 §4.4 secondary: greedy decode with given clues overwritten */
} EvalCtx;

static int sample_row(const ncm_real *lg, int V, double temp, NcmRng *r, double *pmax) {
  int b = 0; for (int j = 1; j < V; j++) if (lg[j] > lg[b]) b = j;
  double mx = lg[b], se = 0, p[32];
  for (int j = 0; j < V; j++) { p[j] = exp((lg[j] - mx) / (temp > 0 ? temp : 1)); se += p[j]; }
  if (pmax) *pmax = 1.0 / se * exp(0); /* prob of argmax at temp */
  if (temp <= 0) return b;
  double u = ncm_rng_unif(r) * se;
  for (int j = 0; j < V; j++) { u -= p[j]; if (u <= 0) return j; }
  return V - 1;
}

/* One decode of board bd. Returns digits in out[81] (1..9); traj may be NULL. */
static long decode_one(const EvalCtx *c, int tid, const Board *bd, double temp, NcmRng *r, int *out, int *traj) {
  long nfe = 0;
  NcmWork *w = c->w[tid];
  if (c->v == V_NCM) {
    int codes[C_TOTAL] = {0}, tok[81 + 81], pos[81 + 81];
    ncm_real zc[81 * TOK_D], vec[(81 + 81) * (TOK_D + CLUE_D)], lg[(81 + 81) * 16];
    unsigned char m[(81 + 81) * (81 + 81)];
    for (int k = 0; k < 12; k++) {
      int T = 81 + ELL[k];
      ncm_tok_recon(c->tok, codes, k, zc);
      for (int i = 0; i < 81; i++) { tok[i] = bd->p[i]; pos[i] = i; }
      ncm_level_vec(c->tok, k, zc, bd->p, vec + (size_t)81 * vec_w(V_NCM));
      for (int j = 0; j < ELL[k]; j++) { tok[81 + j] = -1; pos[81 + j] = ncm_pos_id(k, j); }
      ncm_sub_mask(k, m);
      NcmSeq s = {T, tok, vec, pos, m, NULL, NULL};
      ncm_net_forward(c->net, &s, w, lg); nfe++;
      for (int j = 0; j < ELL[k]; j++) codes[g_lvl_off[k] + j] = sample_row(lg + (size_t)(81 + j) * 16, 16, temp, r, NULL);
      if (traj || k == 11) {
        int y[81];
        ncm_tok_recon(c->tok, codes, k + 1, zc);
        ncm_tok_decode(c->tok, zc, c->wd[tid], y);
        if (traj) { int ok = 0; for (int i = 0; i < 81; i++) ok += (y[i] + 1) == bd->s[i]; traj[k] = ok; }
        if (k == 11) for (int i = 0; i < 81; i++) out[i] = y[i] + 1;
      }
    }
    return nfe;
  }
  int tok[162], cpos[162]; ncm_real lg[162 * 9];
  ncm_real dvec[162 * (TGT_D + CLUE_D)];
#define FWD(mask_) do { int tk_[162]; memcpy(tk_, tok, sizeof tk_); \
    if (g_clue) for (int i_ = 0; i_ < 81; i_++) { tgt_row(dvec + (size_t)(81 + i_) * vec_w(c->v), tok[81 + i_], bd->p[i_]); tk_[81 + i_] = -1; } \
    NcmSeq s_ = {162, tk_, g_clue ? dvec : NULL, cpos, (mask_), NULL, NULL}; \
    ncm_net_forward(c->net, &s_, w, lg); nfe++; } while (0)
  for (int i = 0; i < 81; i++) { tok[i] = bd->p[i]; cpos[i] = i; cpos[81 + i] = i; }
  if (c->v == V_K1) {
    for (int i = 0; i < 81; i++) tok[81 + i] = TOK_MASK;
    FWD(g_mask_k1);
    for (int i = 0; i < 81; i++) out[i] = 1 + sample_row(lg + (size_t)(81 + i) * 9, 9, temp, r, NULL);
    return nfe;
  }
  if (c->v == V_MP) {
    int done[81] = {0}, ndone = 0, steps = 12;
    for (int i = 0; i < 81; i++) tok[81 + i] = TOK_MASK;
    for (int st = 1; st <= steps; st++) {
      FWD(g_mask_k1);
      int target = (int)lround(81.0 * st / steps), cand[81], cv[81]; double conf[81];
      int nc = 0;
      for (int i = 0; i < 81; i++) {
        if (done[i]) continue;
        const ncm_real *l = lg + (size_t)(81 + i) * 9;
        int y = sample_row(l, 9, temp, r, NULL);
        double mx = l[0]; for (int j = 1; j < 9; j++) if (l[j] > mx) mx = l[j];
        double se = 0; for (int j = 0; j < 9; j++) se += exp(l[j] - mx);
        conf[nc] = exp(l[y] - mx) / se; cand[nc] = i; cv[nc] = y; nc++;
      }
      while (ndone < target && nc > 0) {
        int bi = 0; for (int q = 1; q < nc; q++) if (conf[q] > conf[bi]) bi = q;
        int i = cand[bi]; done[i] = 1; out[i] = cv[bi] + 1; tok[81 + i] = TOK_TDIG(cv[bi] + 1); ndone++;
        conf[bi] = -1; /* remove */
        int left = 0; for (int q = 0; q < nc; q++) if (conf[q] >= 0) left++;
        if (!left) break;
      }
    }
    return nfe;
  }
  /* AR: 81 sequential predictions */
  for (int i = 0; i < 81; i++) tok[81 + i] = TOK_MASK;
  for (int i = 0; i < 81; i++) {
    FWD(g_mask_ar);
    int y = sample_row(lg + (size_t)(81 + i) * 9, 9, temp, r, NULL);
    out[i] = y + 1;
    if (i + 1 < 81) tok[81 + i + 1] = TOK_TDIG(y + 1);
  }
  return nfe;
}

static int consistent_valid(const Board *bd, const int *g) {
  for (int i = 0; i < 81; i++) if (bd->p[i] && bd->p[i] != g[i]) return 0;
  return ncm_sudoku_is_valid_solution(g);
}

static void eval_job(void *c_, int lo, int hi, int tid) {
  EvalCtx *c = c_;
  for (int i = lo; i < hi; i++) {
    const Board *bd = &c->D->b[i];
    int out[81];
    NcmRng r; ncm_rng_seed(&r, 4242ULL + (uint64_t)i);
    double t0 = now_s();
    c->nfe[i] = decode_one(c, tid, bd, 0.0, &r, out, c->v == V_NCM ? c->traj[i] : NULL);
    c->secs[i] = now_s() - t0;
    int ok = 0; for (int k = 0; k < 81; k++) ok += out[k] == bd->s[k];
    c->cells[i] = ok; c->solved[i] = ok == 81;
    { int cl = 1; for (int k = 0; k < 81; k++) cl &= (bd->p[k] ? bd->p[k] : out[k]) == bd->s[k]; c->clamped[i] = cl; }
    int any = consistent_valid(bd, out);
    for (int q = 1; q < c->best_of && !any; q++) {
      decode_one(c, tid, bd, c->temp, &r, out, NULL);
      any = consistent_valid(bd, out);
    }
    c->any_valid[i] = any;
  }
}

static int cmd_eval(void) {
  int v = variant_id(arg_s("--variant", "ncm"));
  if (v < 0) return 1;
  Data D; if (load_data(arg_s("--data", "dev.tsv"), &D)) return 1;
  NcmTok tok; if (v == V_NCM && load_tok(arg_s("--tok", "tok.bin"), &tok)) return 1;
  build_masks();
  NcmNet net; FILE *f = fopen(arg_s("--model", "model.bin"), "rb");
  if (!f || ncm_net_load(&net, f)) { fprintf(stderr, "cannot load model\n"); return 1; }
  fclose(f);
  int nth = (int)arg_l("--threads", 8);
  long lim = arg_l("--limit", D.n); if (lim < D.n) D.n = (int)lim;
  EvalCtx c = {v, &net, v == V_NCM ? &tok : NULL, &D, (int)arg_l("--best-of", 1), arg_d("--temp", 1.0),
               calloc(nth, sizeof(void *)), calloc(nth, sizeof(void *)), calloc(D.n, sizeof(int)), calloc(D.n, sizeof(int)),
               calloc(D.n, sizeof(int)), calloc(D.n, sizeof(int[12])), calloc(D.n, sizeof(long)), calloc(D.n, sizeof(double)),
               calloc(D.n, sizeof(int))};
  for (int i = 0; i < nth; i++) { c.w[i] = ncm_work_new(&net.c); if (v == V_NCM) c.wd[i] = ncm_work_new(&tok.dec.c); }
  double t0 = now_s();
  parallel_for(D.n, nth, eval_job, &c);
  int bins[3] = {40, 35, 30};
  printf("variant %s on %s (%d boards, best-of %d), %.1fs wall\n", arg_s("--variant", "ncm"), arg_s("--data", "dev.tsv"), D.n, c.best_of, now_s() - t0);
  for (int bi = 0; bi < 3; bi++) {
    int n = 0, sv = 0, av = 0, cv = 0; double cells = 0, secs = 0, tr[12] = {0}; long nfe = 0;
    for (int i = 0; i < D.n; i++) {
      int b = D.b[i].clues >= 40 ? 0 : D.b[i].clues >= 35 ? 1 : 2;
      if (b != bi) continue;
      n++; sv += c.solved[i]; cv += c.clamped[i]; av += c.any_valid[i]; cells += c.cells[i]; secs += c.secs[i]; nfe += c.nfe[i];
      for (int k = 0; k < 12; k++) tr[k] += c.traj[i][k];
    }
    if (!n) continue;
    printf("  bin %d: n=%d solved %d (%.1f%%)  cells %.2f/81  best-of-%d valid %d (%.1f%%)  NFE %.0f  %.1f ms/board\n",
           bins[bi], n, sv, 100.0 * sv / n, cells / n, c.best_of, av, 100.0 * av / n, (double)nfe / n, 1000 * secs / n);
    printf("    clamped solved %d (%.1f%%)\n", cv, 100.0 * cv / n);
    if (v == V_NCM) {
      printf("    trajectory (mean cells correct after level k):");
      for (int k = 0; k < 12; k++) printf(" %.1f", tr[k] / n);
      printf("\n");
    }
  }
  const char *pb = arg_s("--per-board", NULL);
  if (pb) {
    FILE *o = fopen(pb, "w");
    for (int i = 0; i < D.n; i++) {
      fprintf(o, "%d\t%d\t%d\t%d\t%d\t%d", i, D.b[i].clues, c.solved[i], c.cells[i], c.any_valid[i], c.clamped[i]);
      if (v == V_NCM) for (int k = 0; k < 12; k++) fprintf(o, "\t%d", c.traj[i][k]);
      fprintf(o, "\n");
    }
    fclose(o);
  }
  return 0;
}

int main(int argc, char **argv) {
  g_argc = argc; g_argv = argv;
  g_clue = (int)arg_l("--clue-in", 0);
  if (argc < 2) { fprintf(stderr, "usage: ncm_sudoku gen|tok-train|tok-eval|train|eval|baseline ...\n"); return 1; }
  const char *c = argv[1];
  if (!strcmp(c, "gen")) return cmd_gen();
  if (!strcmp(c, "baseline")) return cmd_baseline();
  if (!strcmp(c, "tok-train")) return cmd_tok_train();
  if (!strcmp(c, "tok-eval")) return cmd_tok_eval();
  if (!strcmp(c, "train")) return cmd_train();
  if (!strcmp(c, "eval")) return cmd_eval();
  fprintf(stderr, "unknown command %s\n", c);
  return 1;
}
