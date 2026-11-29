/*
 * microgpt_ncm.h — Coarse-to-fine (Next-Concept-Modeling-style) generation.
 *
 * An OPT-IN module (ADR-0025). It does not touch the core engine
 * (microgpt.{h,c}); it owns:
 *
 *   1. NcmNet  — a small pre-norm transformer with an ARBITRARY per-item
 *                attention mask (bidirectional / block-diagonal / causal),
 *                token OR vector inputs per position, and a full backward
 *                pass that is pinned by central finite-difference tests
 *                (tests/test_microgpt_ncm.c).  RMSNorm backward uses the
 *                correct 1/rms^3 term (the core engine's rms^2 is a known
 *                defect; see ADR-0025 Context item 2).
 *   2. NcmTok  — a multiscale residual VQ tokeniser: embedding encoder,
 *                K levels of 1-D area-pooled residual quantisation with EMA
 *                codebooks, linear-interpolation reconstruction, nested
 *                dropout, straight-through estimator, NcmNet decoder.
 *   3. Sudoku utilities — seeded generator, exact solver, propagation-only
 *                solver (the model-free baselines of ADR-0007).
 *
 * Shapes are runtime configuration (this module never uses the core
 * engine's compile-time macros).  C99, libc + libm + pthreads only.
 */
#ifndef MICROGPT_NCM_H
#define MICROGPT_NCM_H

#include <stddef.h>
#include <stdio.h>
#include <stdint.h>

#if defined(NCM_FORCE_DOUBLE)
typedef double ncm_real; /* gradient-check builds */
#else
#include "microgpt.h"
typedef scalar_t ncm_real;
#endif

#define NCM_MAX_LEVELS 32

/* ----------------------------------------------------------------- RNG -- */
/* Own generator (xorshift64*), so results never depend on libc rand(). */
typedef struct { uint64_t s; } NcmRng;
void     ncm_rng_seed(NcmRng *r, uint64_t seed);
uint64_t ncm_rng_u64(NcmRng *r);
double   ncm_rng_unif(NcmRng *r);              /* [0,1) */
int      ncm_rng_int(NcmRng *r, int n);         /* [0,n) */
double   ncm_rng_normal(NcmRng *r);

/* -------------------------------------------------------------- NcmNet -- */
typedef struct {
  int d;       /* hidden width */
  int n_layer;
  int n_head;
  int d_mlp;
  int T;       /* max sequence length (size of the position table) */
  int n_tok;   /* token-input vocabulary (0 = no token inputs) */
  int d_vec;   /* vector-input width (0 = no vector inputs) */
  int n_out;   /* output classes */
} NcmNetCfg;

typedef struct {
  NcmNetCfg c;
  size_t n_params;
  ncm_real *p; /* flat parameter buffer */
  /* offsets into any buffer with the parameter layout */
  size_t o_tok, o_vproj, o_vbias, o_pos, o_out, o_bout;
  size_t o_layer[16];
  size_t layer_stride;
} NcmNet;

/* One sequence. Positions with tok[t] >= 0 use the token embedding;
 * positions with tok[t] < 0 use row t of vec (width d_vec).
 * pos[t] indexes the position table (NULL = identity).
 * mask[q*T + k] != 0  means query q may attend key k (each q must allow q).
 * target[t] >= 0 marks a loss position; weight may be NULL (= 1). */
typedef struct {
  int T;
  const int *tok;
  const ncm_real *vec;
  const int *pos;
  const unsigned char *mask;
  const int *target;
  const ncm_real *weight;
} NcmSeq;

typedef struct NcmWork NcmWork; /* per-thread activations */

int   ncm_net_init(NcmNet *net, const NcmNetCfg *cfg, NcmRng *rng);
void  ncm_net_free(NcmNet *net);
NcmWork *ncm_work_new(const NcmNetCfg *cfg);
void  ncm_work_free(NcmWork *w);

/* Forward only; writes logits (T x n_out) if logits != NULL. Returns the
 * weighted CE summed over target positions (0 if no targets). */
double ncm_net_forward(const NcmNet *net, const NcmSeq *s, NcmWork *w,
                       ncm_real *logits);

/* Forward + backward. Accumulates  scale * d(sum weighted CE)/dparams  into
 * grads (layout = net->p).  If d_vec != NULL, also accumulates the gradient
 * w.r.t. the vector inputs (T x d_vec).  Returns the summed weighted CE. */
double ncm_net_fwd_bwd(const NcmNet *net, const NcmSeq *s, NcmWork *w,
                       ncm_real *grads, ncm_real scale, ncm_real *d_vec);

int  ncm_net_save(const NcmNet *net, FILE *f);
int  ncm_net_load(NcmNet *net, FILE *f);

/* RMSNorm without gain, exposed for its own finite-difference test.
 * y = x / sqrt(mean(x^2) + eps);  bwd accumulates into dx. */
void ncm_rmsnorm_fwd(const ncm_real *x, int d, ncm_real *y);
void ncm_rmsnorm_bwd(const ncm_real *x, const ncm_real *dy, int d,
                     ncm_real *dx);

/* ---------------------------------------------------------------- Adam -- */
typedef struct {
  size_t n;
  double *m, *v; /* optimiser state stays double (code-style rule) */
  long   t;
  double lr, b1, b2, eps, wd, clip;
} NcmAdam;
int  ncm_adam_init(NcmAdam *a, size_t n, double lr, double wd, double clip);
void ncm_adam_free(NcmAdam *a);
/* Applies one step with learning rate lr_now; returns the pre-clip grad norm. */
double ncm_adam_step(NcmAdam *a, ncm_real *p, ncm_real *g, double lr_now);
double ncm_lr_schedule(double peak, long step, long warmup, long total);

/* -------------------------------------------------------------- NcmTok -- */
typedef struct {
  int L;       /* sequence length (81 for 9x9 Sudoku) */
  int n_sym;   /* input symbols (9 digits) */
  int d;       /* latent width */
  int K;       /* levels */
  int V;       /* codebook size per level */
  int ell[NCM_MAX_LEVELS];
  NcmNet dec;  /* decoder: vector input (d) -> n_sym, bidirectional */
  ncm_real *emb;      /* n_sym x d (trainable, lives in dec-independent buf) */
  ncm_real *cb;       /* K x V x d  (EMA) */
  double   *ema_n;    /* K x V */
  double   *ema_s;    /* K x V x d */
  ncm_real *down;     /* sum_k ell_k x L  (area pooling) */
  ncm_real *up;       /* sum_k L x ell_k  (linear interpolation) */
  size_t    off[NCM_MAX_LEVELS]; /* offset of level k in down/up (ell_k*L) */
  unsigned char *full_mask; /* L x L all ones */
} NcmTok;

int  ncm_tok_init(NcmTok *t, int L, int n_sym, int d, int K, int V,
                  const int *ell, const NcmNetCfg *dec_cfg, NcmRng *rng);
void ncm_tok_free(NcmTok *t);

/* Encode a symbol sequence x (L values in [0,n_sym)) into codes
 * (codes[k] has ell_k entries, laid out level after level: sum ell).
 * If u_out != NULL it receives the pooled residual vectors (sum ell x d). */
void ncm_tok_encode(const NcmTok *t, const int *x, int *codes, ncm_real *u_out);
/* Cumulative reconstruction from the first kmax levels of codes -> zhat (L x d). */
void ncm_tok_recon(const NcmTok *t, const int *codes, int kmax, ncm_real *zhat);
/* Pool an L x d field to level k's ell_k positions (ell_k x d). */
void ncm_tok_pool(const NcmTok *t, int k, const ncm_real *field, ncm_real *out);
/* Decode zhat (L x d) to argmax symbols. */
void ncm_tok_decode(const NcmTok *t, const ncm_real *zhat, NcmWork *w, int *x_out);
int  ncm_code_total(const NcmTok *t);

/* Tokeniser training (one item; caller sums over a batch and threads). */
typedef struct {
  ncm_real *z, *zh, *dz, *dvec, *u; /* L x d, L x d, L x d, L x d, C x d */
  int *codes;                        /* C = ncm_code_total */
  ncm_real *zc;                      /* L x d commitment target */
  double last_ce, last_mse;
} NcmTokScratch;
NcmTokScratch *ncm_tok_scratch_new(const NcmTok *t);
void ncm_tok_scratch_free(NcmTokScratch *s);
/* Loss = CE(dec(zhat^(kcut)), x)/L + beta * MSE(z, sg zhat^(kcut)).
 * Straight-through: d(dec input) is routed to z.  s->last_ce/last_mse
 * receive the two terms.  Accumulates scale*grad
 * into g_dec (decoder layout) and g_emb (n_sym x d).  Leaves the item's
 * codes and pooled residuals in s->codes / s->u for the EMA update. */
/* kcommit: depth of the reconstruction the commitment term pulls z toward
 * (the paper evaluates it at kcut; kcommit = K gives standard full-depth RVQ). */
double ncm_tok_item(const NcmTok *t, const int *x, int kcut, int kcommit, double beta,
                    NcmWork *w, NcmTokScratch *s, ncm_real *g_dec,
                    ncm_real *g_emb, ncm_real scale);
/* EMA codebook update from B items' codes (B x C) and residuals (B x C x d),
 * with dead-code restart from the batch. */
void ncm_tok_ema_update(NcmTok *t, const int *codes, const ncm_real *u, int B,
                        double gamma, NcmRng *rng);
int  ncm_tok_save(const NcmTok *t, FILE *f);
int  ncm_tok_load(NcmTok *t, FILE *f);

/* --------------------------------------------------------------- Sudoku -- */
/* Boards are 81 ints, 0 = blank, 1..9 = digit, row-major. */
int  ncm_sudoku_count_solutions(const int *board, int limit, int *solution);
int  ncm_sudoku_is_valid_solution(const int *grid);
int  ncm_sudoku_propagate(const int *puzzle, int *out); /* 1 if fully solved */
/* Random complete grid + removal to exactly `clues` with a unique solution.
 * Returns 1 on success. */
int  ncm_sudoku_generate(NcmRng *rng, int clues, int *puzzle, int *solution);
uint64_t ncm_hash81(const int *grid); /* FNV-1a over 81 digits */

#endif /* MICROGPT_NCM_H */
