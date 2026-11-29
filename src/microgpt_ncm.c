/*
 * microgpt_ncm.c — see microgpt_ncm.h.  ADR-0025.
 *
 * Every hand-written backward in this file is pinned by a central
 * finite-difference test in tests/test_microgpt_ncm.c.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "microgpt_ncm.h"

#define NCM_EPS 1e-5

/* =================================================================== RNG */
void ncm_rng_seed(NcmRng *r, uint64_t seed) {
  r->s = seed ? seed * 0x9E3779B97F4A7C15ULL : 0x853C49E6748FEA9BULL;
  for (int i = 0; i < 4; i++) (void)ncm_rng_u64(r);
}
uint64_t ncm_rng_u64(NcmRng *r) {
  uint64_t x = r->s;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  r->s = x;
  return x * 0x2545F4914F6CDD1DULL;
}
double ncm_rng_unif(NcmRng *r) {
  return (double)(ncm_rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}
int ncm_rng_int(NcmRng *r, int n) { return (int)(ncm_rng_unif(r) * n); }
double ncm_rng_normal(NcmRng *r) {
  double u1 = ncm_rng_unif(r), u2 = ncm_rng_unif(r);
  if (u1 < 1e-300) u1 = 1e-300;
  return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}

/* ========================================================= small kernels */
/* out[o] = sum_i W[o*n_in+i] * x[i]  (+ b[o]) */
static void mv(const ncm_real *W, const ncm_real *b, const ncm_real *x,
               ncm_real *out, int n_out, int n_in) {
  for (int o = 0; o < n_out; o++) {
    const ncm_real *w = W + (size_t)o * n_in;
    ncm_real s = b ? b[o] : 0;
    for (int i = 0; i < n_in; i++) s += w[i] * x[i];
    out[o] = s;
  }
}
/* dx[i] += sum_o W[o,i] dy[o];  dW[o,i] += dy[o] x[i] */
static void mv_bwd(const ncm_real *W, const ncm_real *x, const ncm_real *dy,
                   ncm_real *dx, ncm_real *dW, int n_out, int n_in) {
  for (int o = 0; o < n_out; o++) {
    ncm_real g = dy[o];
    if (g == 0) continue;
    const ncm_real *w = W + (size_t)o * n_in;
    ncm_real *dw = dW + (size_t)o * n_in;
    if (dx)
      for (int i = 0; i < n_in; i++) dx[i] += w[i] * g;
    for (int i = 0; i < n_in; i++) dw[i] += g * x[i];
  }
}

void ncm_rmsnorm_fwd(const ncm_real *x, int d, ncm_real *y) {
  double ss = 0;
  for (int i = 0; i < d; i++) ss += (double)x[i] * x[i];
  ncm_real inv = (ncm_real)(1.0 / sqrt(ss / d + NCM_EPS));
  for (int i = 0; i < d; i++) y[i] = x[i] * inv;
}
/* dL/dx_j = dy_j/rms - x_j * dot(dy,x) / (d * rms^3)   (correct form) */
void ncm_rmsnorm_bwd(const ncm_real *x, const ncm_real *dy, int d,
                     ncm_real *dx) {
  double ss = 0, dot = 0;
  for (int i = 0; i < d; i++) {
    ss += (double)x[i] * x[i];
    dot += (double)dy[i] * x[i];
  }
  double rms = sqrt(ss / d + NCM_EPS);
  ncm_real inv = (ncm_real)(1.0 / rms);
  ncm_real coeff = (ncm_real)(dot / ((double)d * rms * rms * rms));
  for (int i = 0; i < d; i++) dx[i] += inv * dy[i] - coeff * x[i];
}

static inline ncm_real gelu(ncm_real x) {
  const double c = 0.7978845608028654;
  double t = tanh(c * (x + 0.044715 * x * x * x));
  return (ncm_real)(0.5 * x * (1.0 + t));
}
static inline ncm_real gelu_d(ncm_real x) {
  const double c = 0.7978845608028654;
  double u = c * (x + 0.044715 * x * x * x);
  double t = tanh(u);
  return (ncm_real)(0.5 * (1.0 + t) +
                    0.5 * x * (1.0 - t * t) * c * (1.0 + 3 * 0.044715 * x * x));
}

/* ================================================================ NcmNet */
enum { L_WQ, L_WK, L_WV, L_WO, L_W1, L_B1, L_W2, L_B2, L_N };

static void layer_offsets(const NcmNetCfg *c, size_t off[L_N], size_t *stride) {
  size_t d = (size_t)c->d, m = (size_t)c->d_mlp, o = 0;
  off[L_WQ] = o; o += d * d;
  off[L_WK] = o; o += d * d;
  off[L_WV] = o; o += d * d;
  off[L_WO] = o; o += d * d;
  off[L_W1] = o; o += m * d;
  off[L_B1] = o; o += m;
  off[L_W2] = o; o += d * m;
  off[L_B2] = o; o += d;
  *stride = o;
}

int ncm_net_init(NcmNet *net, const NcmNetCfg *cfg, NcmRng *rng) {
  memset(net, 0, sizeof(*net));
  if (cfg->n_layer > 16 || cfg->d % cfg->n_head) return -1;
  net->c = *cfg;
  size_t d = (size_t)cfg->d, o = 0, lo[L_N];
  net->o_tok = o; o += (size_t)cfg->n_tok * d;
  net->o_vproj = o; o += d * (size_t)cfg->d_vec;
  net->o_vbias = o; o += cfg->d_vec ? d : 0;
  net->o_pos = o; o += (size_t)cfg->T * d;
  layer_offsets(cfg, lo, &net->layer_stride);
  for (int l = 0; l < cfg->n_layer; l++) {
    net->o_layer[l] = o;
    o += net->layer_stride;
  }
  net->o_out = o; o += (size_t)cfg->n_out * d;
  net->o_bout = o; o += (size_t)cfg->n_out;
  net->n_params = o;
  net->p = calloc(o, sizeof(ncm_real));
  if (!net->p) return -1;
  /* init: N(0, 0.02) for matrices/embeddings; residual-out projections
   * scaled by 1/sqrt(2*n_layer); biases zero. */
  double sd = 0.02, sd_res = 0.02 / sqrt(2.0 * (cfg->n_layer ? cfg->n_layer : 1));
  for (size_t i = net->o_tok; i < net->o_vbias; i++)
    net->p[i] = (ncm_real)(sd * ncm_rng_normal(rng));
  for (size_t i = net->o_pos; i < net->o_pos + (size_t)cfg->T * d; i++)
    net->p[i] = (ncm_real)(sd * ncm_rng_normal(rng));
  for (int l = 0; l < cfg->n_layer; l++) {
    ncm_real *L = net->p + net->o_layer[l];
    for (int k = 0; k < L_N; k++) {
      if (k == L_B1 || k == L_B2) continue;
      size_t n = (k == L_W1 || k == L_W2) ? (size_t)cfg->d_mlp * d : d * d;
      double s = (k == L_WO || k == L_W2) ? sd_res : sd;
      for (size_t i = 0; i < n; i++) L[lo[k] + i] = (ncm_real)(s * ncm_rng_normal(rng));
    }
  }
  for (size_t i = net->o_out; i < net->o_bout; i++)
    net->p[i] = (ncm_real)(sd * ncm_rng_normal(rng));
  return 0;
}
void ncm_net_free(NcmNet *net) {
  free(net->p);
  net->p = NULL;
}

struct NcmWork {
  NcmNetCfg c;
  /* per layer */
  ncm_real **x, **xn1, **q, **k, **v, **att, **ao, **xm, **xn2, **hpre, **h;
  ncm_real *xf, *xnf, *logit;
  /* backward scratch */
  ncm_real *dx, *dxm, *dxn, *dq, *dk, *dv, *dao, *dh, *dA, *dlog;
};

static ncm_real *zalloc(size_t n) { return calloc(n ? n : 1, sizeof(ncm_real)); }

NcmWork *ncm_work_new(const NcmNetCfg *cfg) {
  NcmWork *w = calloc(1, sizeof(*w));
  if (!w) return NULL;
  w->c = *cfg;
  size_t T = (size_t)cfg->T, d = (size_t)cfg->d, m = (size_t)cfg->d_mlp,
         H = (size_t)cfg->n_head;
  int NL = cfg->n_layer;
  ncm_real ***arrs[] = {&w->x, &w->xn1, &w->q, &w->k, &w->v, &w->att,
                        &w->ao, &w->xm, &w->xn2, &w->hpre, &w->h};
  size_t sizes[] = {T * d, T * d, T * d, T * d, T * d, H * T * T,
                    T * d, T * d, T * d, T * m, T * m};
  for (int a = 0; a < 11; a++) {
    *arrs[a] = calloc((size_t)NL, sizeof(ncm_real *));
    for (int l = 0; l < NL; l++) (*arrs[a])[l] = zalloc(sizes[a]);
  }
  w->xf = zalloc(T * d);
  w->xnf = zalloc(T * d);
  w->logit = zalloc(T * (size_t)cfg->n_out);
  w->dlog = zalloc((size_t)cfg->n_out);
  w->dx = zalloc(T * d);
  w->dxm = zalloc(T * d);
  w->dxn = zalloc(T * d);
  w->dq = zalloc(T * d);
  w->dk = zalloc(T * d);
  w->dv = zalloc(T * d);
  w->dao = zalloc(T * d);
  w->dh = zalloc(T * m);
  w->dA = zalloc(T);
  return w;
}
void ncm_work_free(NcmWork *w) {
  if (!w) return;
  ncm_real **arrs[] = {w->x, w->xn1, w->q, w->k, w->v, w->att,
                       w->ao, w->xm, w->xn2, w->hpre, w->h};
  for (int a = 0; a < 11; a++) {
    for (int l = 0; l < w->c.n_layer; l++) free(arrs[a][l]);
    free(arrs[a]);
  }
  free(w->xf); free(w->xnf); free(w->logit); free(w->dlog);
  free(w->dx); free(w->dxm); free(w->dxn); free(w->dq); free(w->dk);
  free(w->dv); free(w->dao); free(w->dh); free(w->dA);
  free(w);
}

/* Forward pass. If want_all_logits, logits are computed at every position;
 * otherwise only at target positions. Returns summed weighted CE. */
static double net_forward(const NcmNet *net, const NcmSeq *s, NcmWork *w,
                          int want_all_logits) {
  const NcmNetCfg *c = &net->c;
  const int T = s->T, d = c->d, m = c->d_mlp, H = c->n_head, hd = d / H;
  const ncm_real scale = (ncm_real)(1.0 / sqrt((double)hd));
  size_t lo[L_N], stride;
  layer_offsets(c, lo, &stride);
  const ncm_real *P = net->p;

  /* embeddings */
  ncm_real *x0 = c->n_layer ? w->x[0] : w->xf;
  for (int t = 0; t < T; t++) {
    ncm_real *e = x0 + (size_t)t * d;
    int pid = s->pos ? s->pos[t] : t;
    memcpy(e, P + net->o_pos + (size_t)pid * d, sizeof(ncm_real) * d);
    if (s->tok && s->tok[t] >= 0) {
      const ncm_real *te = P + net->o_tok + (size_t)s->tok[t] * d;
      for (int i = 0; i < d; i++) e[i] += te[i];
    } else if (c->d_vec) {
      const ncm_real *vx = s->vec + (size_t)t * c->d_vec;
      const ncm_real *W = P + net->o_vproj, *b = P + net->o_vbias;
      for (int o = 0; o < d; o++) {
        ncm_real acc = b[o];
        const ncm_real *wr = W + (size_t)o * c->d_vec;
        for (int i = 0; i < c->d_vec; i++) acc += wr[i] * vx[i];
        e[o] += acc;
      }
    }
  }

  for (int l = 0; l < c->n_layer; l++) {
    const ncm_real *L = P + net->o_layer[l];
    ncm_real *x = w->x[l], *xn1 = w->xn1[l], *q = w->q[l], *k = w->k[l],
             *v = w->v[l], *att = w->att[l], *ao = w->ao[l], *xm = w->xm[l],
             *xn2 = w->xn2[l], *hp = w->hpre[l], *h = w->h[l];
    ncm_real *xo = (l + 1 < c->n_layer) ? w->x[l + 1] : w->xf;
    for (int t = 0; t < T; t++) {
      size_t r = (size_t)t * d;
      ncm_rmsnorm_fwd(x + r, d, xn1 + r);
      mv(L + lo[L_WQ], NULL, xn1 + r, q + r, d, d);
      mv(L + lo[L_WK], NULL, xn1 + r, k + r, d, d);
      mv(L + lo[L_WV], NULL, xn1 + r, v + r, d, d);
    }
    for (int hh = 0; hh < H; hh++) {
      for (int qi = 0; qi < T; qi++) {
        ncm_real *a = att + ((size_t)hh * c->T + qi) * c->T;
        const ncm_real *qv = q + (size_t)qi * d + hh * hd;
        const unsigned char *mrow = s->mask + (size_t)qi * T;
        ncm_real mx = -1e30f;
        for (int kj = 0; kj < T; kj++) {
          if (!mrow[kj]) { a[kj] = 0; continue; }
          const ncm_real *kv = k + (size_t)kj * d + hh * hd;
          ncm_real sc = 0;
          for (int i = 0; i < hd; i++) sc += qv[i] * kv[i];
          sc *= scale;
          a[kj] = sc;
          if (sc > mx) mx = sc;
        }
        double sum = 0;
        for (int kj = 0; kj < T; kj++) {
          if (!mrow[kj]) continue;
          ncm_real e = (ncm_real)exp((double)(a[kj] - mx));
          a[kj] = e;
          sum += e;
        }
        ncm_real inv = (ncm_real)(1.0 / sum);
        ncm_real *o = ao + (size_t)qi * d + hh * hd;
        for (int i = 0; i < hd; i++) o[i] = 0;
        for (int kj = 0; kj < T; kj++) {
          if (!mrow[kj]) continue;
          a[kj] *= inv;
          const ncm_real *vv = v + (size_t)kj * d + hh * hd;
          for (int i = 0; i < hd; i++) o[i] += a[kj] * vv[i];
        }
      }
    }
    for (int t = 0; t < T; t++) {
      size_t r = (size_t)t * d;
      mv(L + lo[L_WO], NULL, ao + r, xm + r, d, d);
      for (int i = 0; i < d; i++) xm[r + i] += x[r + i];
      ncm_rmsnorm_fwd(xm + r, d, xn2 + r);
      mv(L + lo[L_W1], L + lo[L_B1], xn2 + r, hp + (size_t)t * m, m, d);
      for (int i = 0; i < m; i++) h[(size_t)t * m + i] = gelu(hp[(size_t)t * m + i]);
      mv(L + lo[L_W2], L + lo[L_B2], h + (size_t)t * m, xo + r, d, m);
      for (int i = 0; i < d; i++) xo[r + i] += xm[r + i];
    }
  }

  double loss = 0;
  const int V = c->n_out;
  for (int t = 0; t < T; t++) {
    int tgt = s->target ? s->target[t] : -1;
    if (!want_all_logits && tgt < 0) continue;
    size_t r = (size_t)t * d;
    ncm_rmsnorm_fwd(w->xf + r, d, w->xnf + r);
    ncm_real *lg = w->logit + (size_t)t * V;
    mv(P + net->o_out, P + net->o_bout, w->xnf + r, lg, V, d);
    if (tgt >= 0) {
      ncm_real mx = lg[0];
      for (int j = 1; j < V; j++) if (lg[j] > mx) mx = lg[j];
      double se = 0;
      for (int j = 0; j < V; j++) se += exp((double)(lg[j] - mx));
      double ce = -((double)(lg[tgt] - mx) - log(se));
      loss += (s->weight ? (double)s->weight[t] : 1.0) * ce;
    }
  }
  return loss;
}

double ncm_net_forward(const NcmNet *net, const NcmSeq *s, NcmWork *w,
                       ncm_real *logits) {
  double loss = net_forward(net, s, w, logits != NULL);
  if (logits)
    memcpy(logits, w->logit, sizeof(ncm_real) * (size_t)s->T * net->c.n_out);
  return loss;
}

double ncm_net_fwd_bwd(const NcmNet *net, const NcmSeq *s, NcmWork *w,
                       ncm_real *G, ncm_real gscale, ncm_real *d_vec) {
  double loss = net_forward(net, s, w, 0);
  const NcmNetCfg *c = &net->c;
  const int T = s->T, d = c->d, m = c->d_mlp, H = c->n_head, hd = d / H,
            V = c->n_out;
  const ncm_real scale = (ncm_real)(1.0 / sqrt((double)hd));
  size_t lo[L_N], stride;
  layer_offsets(c, lo, &stride);
  const ncm_real *P = net->p;

  /* output head */
  memset(w->dx, 0, sizeof(ncm_real) * (size_t)T * d);
  for (int t = 0; t < T; t++) {
    int tgt = s->target ? s->target[t] : -1;
    if (tgt < 0) continue;
    size_t r = (size_t)t * d;
    const ncm_real *lg = w->logit + (size_t)t * V;
    ncm_real mx = lg[0];
    for (int j = 1; j < V; j++) if (lg[j] > mx) mx = lg[j];
    double se = 0;
    for (int j = 0; j < V; j++) se += exp((double)(lg[j] - mx));
    ncm_real wt = (s->weight ? s->weight[t] : (ncm_real)1) * gscale;
    for (int j = 0; j < V; j++) {
      double p = exp((double)(lg[j] - mx)) / se;
      w->dlog[j] = (ncm_real)((p - (j == tgt ? 1.0 : 0.0)) * wt);
      G[net->o_bout + j] += w->dlog[j];
    }
    memset(w->dxn, 0, sizeof(ncm_real) * d);
    mv_bwd(P + net->o_out, w->xnf + r, w->dlog, w->dxn, G + net->o_out, V, d);
    ncm_rmsnorm_bwd(w->xf + r, w->dxn, d, w->dx + r);
  }

  for (int l = c->n_layer - 1; l >= 0; l--) {
    const ncm_real *L = P + net->o_layer[l];
    ncm_real *GL = G + net->o_layer[l];
    ncm_real *x = w->x[l], *xn1 = w->xn1[l], *q = w->q[l], *k = w->k[l],
             *v = w->v[l], *att = w->att[l], *ao = w->ao[l], *xm = w->xm[l],
             *xn2 = w->xn2[l], *hp = w->hpre[l], *h = w->h[l];
    /* MLP: xo = xm + W2 gelu(W1 rms(xm) + b1) + b2 ;  w->dx holds d xo */
    memcpy(w->dxm, w->dx, sizeof(ncm_real) * (size_t)T * d);
    for (int t = 0; t < T; t++) {
      size_t r = (size_t)t * d, rm = (size_t)t * m;
      const ncm_real *dxo = w->dx + r;
      for (int i = 0; i < d; i++) GL[lo[L_B2] + i] += dxo[i];
      memset(w->dh, 0, sizeof(ncm_real) * m);
      mv_bwd(L + lo[L_W2], h + rm, dxo, w->dh, GL + lo[L_W2], d, m);
      for (int i = 0; i < m; i++) {
        w->dh[i] *= gelu_d(hp[rm + i]);
        GL[lo[L_B1] + i] += w->dh[i];
      }
      memset(w->dxn, 0, sizeof(ncm_real) * d);
      mv_bwd(L + lo[L_W1], xn2 + r, w->dh, w->dxn, GL + lo[L_W1], m, d);
      ncm_rmsnorm_bwd(xm + r, w->dxn, d, w->dxm + r);
    }
    /* attention: xm = x + Wo ao */
    memcpy(w->dx, w->dxm, sizeof(ncm_real) * (size_t)T * d);
    memset(w->dao, 0, sizeof(ncm_real) * (size_t)T * d);
    for (int t = 0; t < T; t++) {
      size_t r = (size_t)t * d;
      mv_bwd(L + lo[L_WO], ao + r, w->dxm + r, w->dao + r, GL + lo[L_WO], d, d);
    }
    memset(w->dq, 0, sizeof(ncm_real) * (size_t)T * d);
    memset(w->dk, 0, sizeof(ncm_real) * (size_t)T * d);
    memset(w->dv, 0, sizeof(ncm_real) * (size_t)T * d);
    for (int hh = 0; hh < H; hh++) {
      for (int qi = 0; qi < T; qi++) {
        const ncm_real *a = att + ((size_t)hh * c->T + qi) * c->T;
        const unsigned char *mrow = s->mask + (size_t)qi * T;
        const ncm_real *dov = w->dao + (size_t)qi * d + hh * hd;
        const ncm_real *qv = q + (size_t)qi * d + hh * hd;
        double dot = 0;
        for (int kj = 0; kj < T; kj++) {
          if (!mrow[kj]) continue;
          const ncm_real *vv = v + (size_t)kj * d + hh * hd;
          ncm_real *dvv = w->dv + (size_t)kj * d + hh * hd;
          ncm_real s_ = 0;
          for (int i = 0; i < hd; i++) {
            s_ += dov[i] * vv[i];
            dvv[i] += a[kj] * dov[i];
          }
          w->dA[kj] = s_;
          dot += (double)a[kj] * s_;
        }
        ncm_real *dqv = w->dq + (size_t)qi * d + hh * hd;
        for (int kj = 0; kj < T; kj++) {
          if (!mrow[kj]) continue;
          ncm_real ds = a[kj] * (w->dA[kj] - (ncm_real)dot) * scale;
          if (ds == 0) continue;
          const ncm_real *kv = k + (size_t)kj * d + hh * hd;
          ncm_real *dkv = w->dk + (size_t)kj * d + hh * hd;
          for (int i = 0; i < hd; i++) {
            dqv[i] += ds * kv[i];
            dkv[i] += ds * qv[i];
          }
        }
      }
    }
    for (int t = 0; t < T; t++) {
      size_t r = (size_t)t * d;
      memset(w->dxn, 0, sizeof(ncm_real) * d);
      mv_bwd(L + lo[L_WQ], xn1 + r, w->dq + r, w->dxn, GL + lo[L_WQ], d, d);
      mv_bwd(L + lo[L_WK], xn1 + r, w->dk + r, w->dxn, GL + lo[L_WK], d, d);
      mv_bwd(L + lo[L_WV], xn1 + r, w->dv + r, w->dxn, GL + lo[L_WV], d, d);
      ncm_rmsnorm_bwd(x + r, w->dxn, d, w->dx + r);
    }
  }

  /* embeddings: w->dx holds d x0 */
  for (int t = 0; t < T; t++) {
    const ncm_real *g = w->dx + (size_t)t * d;
    int pid = s->pos ? s->pos[t] : t;
    ncm_real *gp = G + net->o_pos + (size_t)pid * d;
    for (int i = 0; i < d; i++) gp[i] += g[i];
    if (s->tok && s->tok[t] >= 0) {
      ncm_real *gt = G + net->o_tok + (size_t)s->tok[t] * d;
      for (int i = 0; i < d; i++) gt[i] += g[i];
    } else if (c->d_vec) {
      const ncm_real *vx = s->vec + (size_t)t * c->d_vec;
      for (int i = 0; i < d; i++) G[net->o_vbias + i] += g[i];
      mv_bwd(P + net->o_vproj, vx, g, d_vec ? d_vec + (size_t)t * c->d_vec : NULL,
             G + net->o_vproj, d, c->d_vec);
    }
  }
  return loss;
}

int ncm_net_save(const NcmNet *net, FILE *f) {
  if (fwrite(&net->c, sizeof(net->c), 1, f) != 1) return -1;
  if (fwrite(net->p, sizeof(ncm_real), net->n_params, f) != net->n_params) return -1;
  return 0;
}
int ncm_net_load(NcmNet *net, FILE *f) {
  NcmNetCfg c;
  if (fread(&c, sizeof(c), 1, f) != 1) return -1;
  NcmRng r;
  ncm_rng_seed(&r, 1);
  if (ncm_net_init(net, &c, &r)) return -1;
  if (fread(net->p, sizeof(ncm_real), net->n_params, f) != net->n_params) return -1;
  return 0;
}

/* ================================================================== Adam */
int ncm_adam_init(NcmAdam *a, size_t n, double lr, double wd, double clip) {
  memset(a, 0, sizeof(*a));
  a->n = n;
  a->m = calloc(n, sizeof(double));
  a->v = calloc(n, sizeof(double));
  a->lr = lr; a->b1 = 0.9; a->b2 = 0.99; a->eps = 1e-8; a->wd = wd; a->clip = clip;
  return (a->m && a->v) ? 0 : -1;
}
void ncm_adam_free(NcmAdam *a) { free(a->m); free(a->v); }
double ncm_adam_step(NcmAdam *a, ncm_real *p, ncm_real *g, double lr) {
  double nrm = 0;
  for (size_t i = 0; i < a->n; i++) nrm += (double)g[i] * g[i];
  nrm = sqrt(nrm);
  double cs = (a->clip > 0 && nrm > a->clip) ? a->clip / nrm : 1.0;
  a->t++;
  double bc1 = 1.0 - pow(a->b1, (double)a->t), bc2 = 1.0 - pow(a->b2, (double)a->t);
  for (size_t i = 0; i < a->n; i++) {
    double gi = g[i] * cs;
    a->m[i] = a->b1 * a->m[i] + (1 - a->b1) * gi;
    a->v[i] = a->b2 * a->v[i] + (1 - a->b2) * gi * gi;
    double upd = (a->m[i] / bc1) / (sqrt(a->v[i] / bc2) + a->eps);
    p[i] = (ncm_real)(p[i] - lr * (upd + a->wd * p[i]));
  }
  return nrm;
}
double ncm_lr_schedule(double peak, long step, long warmup, long total) {
  if (step < warmup) return peak * (double)(step + 1) / (double)warmup;
  double prog = (double)(step - warmup) / (double)(total > warmup ? total - warmup : 1);
  if (prog > 1) prog = 1; /* clamp (PR #5 lesson) */
  return peak * (0.1 + 0.9 * 0.5 * (1.0 + cos(3.141592653589793 * prog)));
}

/* ================================================================ NcmTok */
int ncm_code_total(const NcmTok *t) {
  int n = 0;
  for (int k = 0; k < t->K; k++) n += t->ell[k];
  return n;
}

static void build_resize(NcmTok *t) {
  size_t tot = 0;
  for (int k = 0; k < t->K; k++) { t->off[k] = tot; tot += (size_t)t->ell[k] * t->L; }
  t->down = zalloc(tot);
  t->up = zalloc(tot);
  const int L = t->L;
  for (int k = 0; k < t->K; k++) {
    int e = t->ell[k];
    ncm_real *D = t->down + t->off[k]; /* e x L */
    ncm_real *U = t->up + t->off[k];   /* L x e */
    double seg = (double)L / e;
    for (int j = 0; j < e; j++) {
      double a = j * seg, b = (j + 1) * seg;
      for (int i = 0; i < L; i++) {
        double lo = i > a ? i : a, hi = (i + 1) < b ? (i + 1) : b;
        if (hi > lo) D[(size_t)j * L + i] = (ncm_real)((hi - lo) / seg);
      }
    }
    for (int i = 0; i < L; i++) {
      double sp = (i + 0.5) * e / (double)L - 0.5;
      if (sp < 0) sp = 0;
      if (sp > e - 1) sp = e - 1;
      int j0 = (int)floor(sp);
      double f = sp - j0;
      if (j0 >= e - 1) { j0 = e - 1; f = 0; }
      U[(size_t)i * e + j0] += (ncm_real)(1 - f);
      if (f > 0) U[(size_t)i * e + j0 + 1] += (ncm_real)f;
    }
  }
}

int ncm_tok_init(NcmTok *t, int L, int n_sym, int d, int K, int V,
                 const int *ell, const NcmNetCfg *dec_cfg, NcmRng *rng) {
  memset(t, 0, sizeof(*t));
  if (K > NCM_MAX_LEVELS) return -1;
  t->L = L; t->n_sym = n_sym; t->d = d; t->K = K; t->V = V;
  for (int k = 0; k < K; k++) t->ell[k] = ell[k];
  NcmNetCfg dc = *dec_cfg;
  dc.T = L; dc.n_tok = 0; dc.d_vec = d; dc.n_out = n_sym;
  if (ncm_net_init(&t->dec, &dc, rng)) return -1;
  t->emb = zalloc((size_t)n_sym * d);
  for (int i = 0; i < n_sym * d; i++) t->emb[i] = (ncm_real)ncm_rng_normal(rng);
  t->cb = zalloc((size_t)K * V * d);
  t->ema_n = calloc((size_t)K * V, sizeof(double));
  t->ema_s = calloc((size_t)K * V * d, sizeof(double));
  for (size_t i = 0; i < (size_t)K * V * d; i++) t->cb[i] = (ncm_real)(0.1 * ncm_rng_normal(rng));
  for (size_t i = 0; i < (size_t)K * V; i++) {
    t->ema_n[i] = 1.0;
    for (int j = 0; j < d; j++) t->ema_s[i * d + j] = t->cb[i * d + j];
  }
  t->full_mask = malloc((size_t)L * L);
  memset(t->full_mask, 1, (size_t)L * L);
  build_resize(t);
  return 0;
}
void ncm_tok_free(NcmTok *t) {
  ncm_net_free(&t->dec);
  free(t->emb); free(t->cb); free(t->ema_n); free(t->ema_s);
  free(t->down); free(t->up); free(t->full_mask);
}

void ncm_tok_pool(const NcmTok *t, int k, const ncm_real *field, ncm_real *out) {
  const int L = t->L, d = t->d, e = t->ell[k];
  const ncm_real *D = t->down + t->off[k];
  for (int j = 0; j < e; j++) {
    ncm_real *o = out + (size_t)j * d;
    for (int c = 0; c < d; c++) o[c] = 0;
    for (int i = 0; i < L; i++) {
      ncm_real wgt = D[(size_t)j * L + i];
      if (wgt == 0) continue;
      const ncm_real *fi = field + (size_t)i * d;
      for (int c = 0; c < d; c++) o[c] += wgt * fi[c];
    }
  }
}
static void up_add(const NcmTok *t, int k, const ncm_real *q, ncm_real *field) {
  const int L = t->L, d = t->d, e = t->ell[k];
  const ncm_real *U = t->up + t->off[k];
  for (int i = 0; i < L; i++) {
    ncm_real *fi = field + (size_t)i * d;
    for (int j = 0; j < e; j++) {
      ncm_real wgt = U[(size_t)i * e + j];
      if (wgt == 0) continue;
      const ncm_real *qj = q + (size_t)j * d;
      for (int c = 0; c < d; c++) fi[c] += wgt * qj[c];
    }
  }
}

void ncm_tok_encode(const NcmTok *t, const int *x, int *codes, ncm_real *u_out) {
  const int L = t->L, d = t->d, V = t->V;
  ncm_real *z = zalloc((size_t)L * d), *zh = zalloc((size_t)L * d),
           *res = zalloc((size_t)L * d), *u = zalloc((size_t)L * d),
           *qv = zalloc((size_t)L * d);
  for (int i = 0; i < L; i++)
    memcpy(z + (size_t)i * d, t->emb + (size_t)x[i] * d, sizeof(ncm_real) * d);
  memcpy(res, z, sizeof(ncm_real) * (size_t)L * d);
  int co = 0;
  for (int k = 0; k < t->K; k++) {
    int e = t->ell[k];
    ncm_tok_pool(t, k, res, u);
    const ncm_real *cbk = t->cb + (size_t)k * V * d;
    for (int j = 0; j < e; j++) {
      const ncm_real *uj = u + (size_t)j * d;
      int best = 0;
      double bd = 1e300;
      for (int c = 0; c < V; c++) {
        double s = 0;
        const ncm_real *cc = cbk + (size_t)c * d;
        for (int i = 0; i < d; i++) { double df = uj[i] - cc[i]; s += df * df; }
        if (s < bd) { bd = s; best = c; } /* ties: lowest index */
      }
      codes[co + j] = best;
      memcpy(qv + (size_t)j * d, cbk + (size_t)best * d, sizeof(ncm_real) * d);
      if (u_out) memcpy(u_out + (size_t)(co + j) * d, uj, sizeof(ncm_real) * d);
    }
    up_add(t, k, qv, zh);
    for (size_t i = 0; i < (size_t)L * d; i++) res[i] = z[i] - zh[i];
    co += e;
  }
  free(z); free(zh); free(res); free(u); free(qv);
}

void ncm_tok_recon(const NcmTok *t, const int *codes, int kmax, ncm_real *zhat) {
  const int d = t->d, V = t->V;
  memset(zhat, 0, sizeof(ncm_real) * (size_t)t->L * d);
  ncm_real *qv = zalloc((size_t)t->L * d);
  int co = 0;
  for (int k = 0; k < kmax; k++) {
    int e = t->ell[k];
    for (int j = 0; j < e; j++)
      memcpy(qv + (size_t)j * d, t->cb + ((size_t)k * V + codes[co + j]) * d,
             sizeof(ncm_real) * d);
    up_add(t, k, qv, zhat);
    co += e;
  }
  free(qv);
}

void ncm_tok_decode(const NcmTok *t, const ncm_real *zhat, NcmWork *w, int *x_out) {
  const int L = t->L, S = t->n_sym;
  ncm_real *lg = zalloc((size_t)L * S);
  NcmSeq s = {L, NULL, zhat, NULL, t->full_mask, NULL, NULL};
  ncm_net_forward(&t->dec, &s, w, lg);
  for (int i = 0; i < L; i++) {
    int b = 0;
    for (int j = 1; j < S; j++) if (lg[(size_t)i * S + j] > lg[(size_t)i * S + b]) b = j;
    x_out[i] = b;
  }
  free(lg);
}

int ncm_tok_save(const NcmTok *t, FILE *f) {
  int hdr[5] = {t->L, t->n_sym, t->d, t->K, t->V};
  if (fwrite(hdr, sizeof(int), 5, f) != 5) return -1;
  if (fwrite(t->ell, sizeof(int), (size_t)t->K, f) != (size_t)t->K) return -1;
  if (fwrite(t->emb, sizeof(ncm_real), (size_t)t->n_sym * t->d, f) != (size_t)t->n_sym * t->d) return -1;
  size_t nc = (size_t)t->K * t->V * t->d;
  if (fwrite(t->cb, sizeof(ncm_real), nc, f) != nc) return -1;
  return ncm_net_save(&t->dec, f);
}
int ncm_tok_load(NcmTok *t, FILE *f) {
  int hdr[5], ell[NCM_MAX_LEVELS];
  if (fread(hdr, sizeof(int), 5, f) != 5 || hdr[3] > NCM_MAX_LEVELS) return -1;
  if (fread(ell, sizeof(int), (size_t)hdr[3], f) != (size_t)hdr[3]) return -1;
  NcmNetCfg dc = {8, 1, 1, 8, hdr[0], 0, hdr[2], hdr[1]};
  NcmRng r;
  ncm_rng_seed(&r, 1);
  if (ncm_tok_init(t, hdr[0], hdr[1], hdr[2], hdr[3], hdr[4], ell, &dc, &r)) return -1;
  if (fread(t->emb, sizeof(ncm_real), (size_t)t->n_sym * t->d, f) != (size_t)t->n_sym * t->d) return -1;
  size_t nc = (size_t)t->K * t->V * t->d;
  if (fread(t->cb, sizeof(ncm_real), nc, f) != nc) return -1;
  ncm_net_free(&t->dec);
  return ncm_net_load(&t->dec, f);
}

NcmTokScratch *ncm_tok_scratch_new(const NcmTok *t) {
  NcmTokScratch *s = calloc(1, sizeof(*s));
  size_t Ld = (size_t)t->L * t->d, C = (size_t)ncm_code_total(t);
  s->z = zalloc(Ld); s->zh = zalloc(Ld); s->zc = zalloc(Ld); s->dz = zalloc(Ld); s->dvec = zalloc(Ld);
  s->u = zalloc(C * t->d);
  s->codes = calloc(C, sizeof(int));
  return s;
}
void ncm_tok_scratch_free(NcmTokScratch *s) {
  if (!s) return;
  free(s->z); free(s->zh); free(s->zc); free(s->dz); free(s->dvec); free(s->u); free(s->codes);
  free(s);
}

double ncm_tok_item(const NcmTok *t, const int *x, int kcut, int kcommit, double beta,
                    NcmWork *w, NcmTokScratch *s, ncm_real *g_dec,
                    ncm_real *g_emb, ncm_real scale) {
  const int L = t->L, d = t->d;
  const size_t Ld = (size_t)L * d;
  ncm_tok_encode(t, x, s->codes, s->u);
  for (int i = 0; i < L; i++)
    memcpy(s->z + (size_t)i * d, t->emb + (size_t)x[i] * d, sizeof(ncm_real) * d);
  ncm_tok_recon(t, s->codes, kcut, s->zh);
  memset(s->dvec, 0, sizeof(ncm_real) * Ld);
  NcmSeq q = {L, NULL, s->zh, NULL, t->full_mask, x, NULL};
  double ce = ncm_net_fwd_bwd(&t->dec, &q, w, g_dec, scale / (ncm_real)L, s->dvec);
  const ncm_real *zt = s->zh;
  if (kcommit != kcut) { ncm_tok_recon(t, s->codes, kcommit, s->zc); zt = s->zc; }
  double mse = 0;
  for (size_t i = 0; i < Ld; i++) {
    double df = (double)s->z[i] - zt[i];
    mse += df * df;
    s->dz[i] = s->dvec[i] + (ncm_real)(scale * beta * 2.0 * df / (double)Ld);
  }
  for (int i = 0; i < L; i++) {
    ncm_real *ge = g_emb + (size_t)x[i] * d;
    const ncm_real *gz = s->dz + (size_t)i * d;
    for (int c = 0; c < d; c++) ge[c] += gz[c];
  }
  s->last_ce = ce / L;
  s->last_mse = mse / (double)Ld;
  return ce / L + beta * mse / (double)Ld;
}

void ncm_tok_ema_update(NcmTok *t, const int *codes, const ncm_real *u, int B,
                        double gamma, NcmRng *rng) {
  const int K = t->K, V = t->V, d = t->d, C = ncm_code_total(t);
  double *n = calloc((size_t)K * V, sizeof(double));
  double *sm = calloc((size_t)K * V * d, sizeof(double));
  for (int b = 0; b < B; b++) {
    int co = 0;
    for (int k = 0; k < K; k++) {
      for (int j = 0; j < t->ell[k]; j++) {
        int c = codes[(size_t)b * C + co + j];
        size_t kc = (size_t)k * V + c;
        n[kc] += 1;
        const ncm_real *uu = u + ((size_t)b * C + co + j) * d;
        for (int i = 0; i < d; i++) sm[kc * d + i] += uu[i];
      }
      co += t->ell[k];
    }
  }
  int co = 0;
  for (int k = 0; k < K; k++) {
    for (int c = 0; c < V; c++) {
      size_t kc = (size_t)k * V + c;
      t->ema_n[kc] = gamma * t->ema_n[kc] + (1 - gamma) * n[kc];
      for (int i = 0; i < d; i++)
        t->ema_s[kc * d + i] = gamma * t->ema_s[kc * d + i] + (1 - gamma) * sm[kc * d + i];
      if (t->ema_n[kc] < 1e-3) { /* dead code: restart from a batch residual */
        int b = ncm_rng_int(rng, B), j = ncm_rng_int(rng, t->ell[k]);
        const ncm_real *uu = u + ((size_t)b * C + co + j) * d;
        t->ema_n[kc] = 1.0;
        for (int i = 0; i < d; i++)
          t->ema_s[kc * d + i] = uu[i] + 1e-3 * ncm_rng_normal(rng);
      }
      for (int i = 0; i < d; i++)
        t->cb[kc * d + i] = (ncm_real)(t->ema_s[kc * d + i] / t->ema_n[kc]);
    }
    co += t->ell[k];
  }
  free(n); free(sm);
}

/* ================================================================ Sudoku */
static int box_of(int c) { return (c / 27) * 3 + (c % 9) / 3; }

typedef struct { int g[81]; int row[9], col[9], box[9]; } SBoard;

static int sb_init(SBoard *b, const int *board) {
  memset(b, 0, sizeof(*b));
  for (int c = 0; c < 81; c++) {
    int v = board[c];
    b->g[c] = v;
    if (!v) continue;
    int bit = 1 << v, r = c / 9, cc = c % 9, bx = box_of(c);
    if ((b->row[r] | b->col[cc] | b->box[bx]) & bit) return 0;
    b->row[r] |= bit; b->col[cc] |= bit; b->box[bx] |= bit;
  }
  return 1;
}
static int popc(int x) { int n = 0; while (x) { x &= x - 1; n++; } return n; }

static int sb_search(SBoard *b, int limit, int *count, int *sol, NcmRng *rng) {
  int best = -1, bestn = 10, bestm = 0;
  for (int c = 0; c < 81; c++) {
    if (b->g[c]) continue;
    int m = 0x3FE & ~(b->row[c / 9] | b->col[c % 9] | b->box[box_of(c)]);
    int n = popc(m);
    if (n < bestn) { bestn = n; best = c; bestm = m; if (n <= 1) break; }
  }
  if (best < 0) {
    if (*count == 0 && sol) memcpy(sol, b->g, sizeof(b->g));
    (*count)++;
    return *count >= limit;
  }
  int digs[9], nd = 0;
  for (int v = 1; v <= 9; v++) if (bestm & (1 << v)) digs[nd++] = v;
  if (rng)
    for (int i = nd - 1; i > 0; i--) { int j = ncm_rng_int(rng, i + 1); int t = digs[i]; digs[i] = digs[j]; digs[j] = t; }
  int r = best / 9, cc = best % 9, bx = box_of(best);
  for (int i = 0; i < nd; i++) {
    int bit = 1 << digs[i];
    b->g[best] = digs[i];
    b->row[r] |= bit; b->col[cc] |= bit; b->box[bx] |= bit;
    int stop = sb_search(b, limit, count, sol, rng);
    b->row[r] &= ~bit; b->col[cc] &= ~bit; b->box[bx] &= ~bit;
    b->g[best] = 0;
    if (stop) return 1;
  }
  return 0;
}

int ncm_sudoku_count_solutions(const int *board, int limit, int *solution) {
  SBoard b;
  if (!sb_init(&b, board)) return 0;
  int count = 0;
  sb_search(&b, limit, &count, solution, NULL);
  return count;
}

int ncm_sudoku_is_valid_solution(const int *grid) {
  for (int c = 0; c < 81; c++) if (grid[c] < 1 || grid[c] > 9) return 0;
  SBoard b;
  return sb_init(&b, grid);
}

int ncm_sudoku_propagate(const int *puzzle, int *out) {
  SBoard b;
  if (!sb_init(&b, puzzle)) return 0;
  for (int changed = 1; changed;) {
    changed = 0;
    for (int c = 0; c < 81; c++) { /* naked singles */
      if (b.g[c]) continue;
      int m = 0x3FE & ~(b.row[c / 9] | b.col[c % 9] | b.box[box_of(c)]);
      if (!m) { if (out) memcpy(out, b.g, sizeof(b.g)); return 0; }
      if (popc(m) == 1) {
        int v = 0; while (!(m & (1 << v))) v++;
        b.g[c] = v; b.row[c / 9] |= m; b.col[c % 9] |= m; b.box[box_of(c)] |= m;
        changed = 1;
      }
    }
    for (int u = 0; u < 27; u++) { /* hidden singles over 27 units */
      int cells[9];
      for (int i = 0; i < 9; i++) {
        if (u < 9) cells[i] = u * 9 + i;
        else if (u < 18) cells[i] = i * 9 + (u - 9);
        else { int bx = u - 18; cells[i] = (bx / 3) * 27 + (bx % 3) * 3 + (i / 3) * 9 + i % 3; }
      }
      for (int v = 1; v <= 9; v++) {
        int bit = 1 << v, where = -1, n = 0, placed = 0;
        for (int i = 0; i < 9; i++) {
          int c = cells[i];
          if (b.g[c] == v) { placed = 1; break; }
          if (b.g[c]) continue;
          int m = 0x3FE & ~(b.row[c / 9] | b.col[c % 9] | b.box[box_of(c)]);
          if (m & bit) { n++; where = c; }
        }
        if (!placed && n == 1) {
          b.g[where] = v; b.row[where / 9] |= bit; b.col[where % 9] |= bit; b.box[box_of(where)] |= bit;
          changed = 1;
        }
      }
    }
  }
  if (out) memcpy(out, b.g, sizeof(b.g));
  for (int c = 0; c < 81; c++) if (!b.g[c]) return 0;
  return 1;
}

int ncm_sudoku_generate(NcmRng *rng, int clues, int *puzzle, int *solution) {
  SBoard b;
  int empty[81] = {0}, count = 0;
  sb_init(&b, empty);
  sb_search(&b, 1, &count, solution, rng);
  if (count != 1) return 0;
  memcpy(puzzle, solution, sizeof(int) * 81);
  int order[81];
  for (int i = 0; i < 81; i++) order[i] = i;
  for (int i = 80; i > 0; i--) { int j = ncm_rng_int(rng, i + 1); int t = order[i]; order[i] = order[j]; order[j] = t; }
  int filled = 81;
  for (int i = 0; i < 81 && filled > clues; i++) {
    int c = order[i], keep = puzzle[c];
    puzzle[c] = 0;
    if (ncm_sudoku_count_solutions(puzzle, 2, NULL) != 1) puzzle[c] = keep;
    else filled--;
  }
  return filled == clues;
}

uint64_t ncm_hash81(const int *grid) {
  uint64_t h = 1469598103934665603ULL;
  for (int i = 0; i < 81; i++) { h ^= (uint64_t)(unsigned)grid[i]; h *= 1099511628211ULL; }
  return h;
}
