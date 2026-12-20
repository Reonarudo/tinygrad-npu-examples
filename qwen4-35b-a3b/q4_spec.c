// q4_spec.c -- the fast speculative decode's pool functions (qwen4_spec.py, QWEN4_SPEC_FAST=1), #included at the end of q4_pool.c: every
// function above is unchanged; this file only adds functions (and its own #pragmas, which apply from here on). Ported from the decode
// cycles 1-16d (prior development): the sections below are those files verbatim, in the order they were compiled
// and measured (exact per row against the 1-row calls; ids equal plain greedy on every gate prompt).
//   rows2  the verify pass's 2-row pool calls on Q8_0 records (spec2.c) + the HC calls' single-pass forms (hc_pre_q2s / hc_post_pre_q2s)
//   qsc    Model.qsa_row for the pass's two rows in one call
//   lpk    trunk2: the pass's layer loop in C; pool_gemv16_2
//   lpx    the pass's prologue / PLE layer / epilogue in C
//   d4     the 4-bit draft head's pool side: fused exact top-2, the Q8_0 rows' gather from the head's q8f stream, the rescore
//   q8f2   the 2-row kernels on the NPU's q8f streams in place (QWEN4_Q8F): the same signatures as their record twins

// ======== rows2 (spec2.c)
// Two-row (verify-pass) versions of the decode's pool calls, for the speculative-decode experiment (prior development). This file is
// #included after the runtime's q4_pool.c (unchanged), so every existing function is the runtime's own; the additions below are EXACT per
// row by construction: each loads a cache-resident weight tile once from DRAM and runs the ORIGINAL 1-row inline kernel on it once per row
// (dot8q8 / dot4bf / q4m_group / gdn_job / gp_job / gn_job / gm32_job / rt_job / prep_act / prep_act4m), so row r's arithmetic is the
// 1-row call's, bit for bit, while the weights stream once for both rows.
//   q8_gemv2        y_r = W x_r (Q8_0 records)
//   hc_pre_q2       hc_pre_q for 2 rows (x [2][D] -> m [2][H], inj [2][4]); hc_post_pre_q2 the folded form
//   gdn_dec2        gdn_dec for rows m_0 (token at pos), m_1 (pos + 1): the in projection once, conv / rule for token 0, the state after
//                   token 0 saved (S1 [NV][128][128], ring1 [3][C]) for a rollback, then token 1
//   ffn_q4m2        ffn_q4m for 2 rows: each row's routing (the 1-row code), the UNION of their experts read once (an expert routed by
//                   both rows: one DRAM read, both rows' products), the shared expert once
#define R2 2
typedef struct { const uint8_t* w; int kind, n, k, upu; const ablk_t* A[R2]; const float* x[R2]; float* y[R2]; } qg2_ctx;
static void qg2_job(int u, void* p) {
  qg2_ctx* c = p;
  if (c->kind == 0) {
    const size_t gs = (size_t)(c->k / 32) * Q8REC; float o[8];
    for (int q = u * c->upu; q < (u + 1) * c->upu && 8 * q < c->n; q++)
      for (int r = 0; r < R2; r++) {
        dot8q8(c->w + (size_t)(2 * q) * gs, c->w + (size_t)(2 * q + 1) * gs, c->k / 32, c->A[r], o);
        for (int j = 0; j < 8 && 8 * q + j < c->n; j++) c->y[r][8 * q + j] = o[j];
      }
  } else {
    const uint16_t* w = (const uint16_t*)c->w; float o[4];
    for (int q = u * c->upu; q < (u + 1) * c->upu && 4 * q < c->n; q++)
      for (int r = 0; r < R2; r++) { dot4bf(w + (size_t)(4 * q) * c->k, c->k, c->x[r], c->k, o); memcpy(c->y[r] + 4 * q, o, 16); }
  }
}
static int qg2_units(int kind, int n, int k, int* upu_out) {   // qgemv_any's units, unchanged
  const int per = kind == 0 ? 8 : 4, nq = (n + per - 1) / per, bytes = kind == 0 ? k * 34 / 32 : 2 * k;
  int upu = 32768 / (per * bytes); if (upu < 1) upu = 1; *upu_out = upu; return (nq + upu - 1) / upu;
}
static void qgemv_any2(const uint8_t* w, int kind, const float* x0, const float* x1, const ablk_t* A0, const ablk_t* A1, float* y0, float* y1, int n, int k) {
  int upu; const int nu = qg2_units(kind, n, k, &upu);
  qg2_ctx c = {w, kind, n, k, upu, {A0, A1}, {x0, x1}, {y0, y1}}; par_for(nu, qg2_job, &c);
}

static ablk_t g2v_A[R2][16384 / 32];
int q8_gemv2(const uint8_t* rec, const float* x0, const float* x1, float* y0, float* y1, int n, int k) {
  if (k > 16384 || k % 32) return -1;
  prep_act(x0, k, g2v_A[0]); prep_act(x1, k, g2v_A[1]); qgemv_any2(rec, 0, x0, x1, g2v_A[0], g2v_A[1], y0, y1, n, k); return 0;
}

// ---- the hyper-connections, 2 rows: the elementwise jobs are the runtime's (hc1_norm / hc1_mix on its hc_hn / hc_g, a row at a time,
// copied to / from per-row buffers); the GEMVs read each weight tile once for both rows
static float h2_hn[R2][D] __attribute__((aligned(64))), h2_g[R2][D] __attribute__((aligned(64)));
void hc_pre_q2(const float* x, const float* nw, const uint8_t* wdi, int kdi, const uint8_t* wup, int kup, int ndi, float* m, float* inj) {
  static float di[R2][LR + 8] __attribute__((aligned(64))), lo[R2][LR] __attribute__((aligned(64))); static ablk_t A1[R2][D / 32], A2[R2][LR / 32];
  for (int r = 0; r < R2; r++) { hc1_ctx c = {x + (size_t)r * D, nw, m + (size_t)r * H}; par_for(HC, hc1_norm, &c); memcpy(h2_hn[r], hc_hn, sizeof(float) * D); }
  if (kdi == 0) { prep_act(h2_hn[0], D, A1[0]); prep_act(h2_hn[1], D, A1[1]); }
  qgemv_any2(wdi, kdi, h2_hn[0], h2_hn[1], A1[0], A1[1], di[0], di[1], ndi, D);
  for (int r = 0; r < R2; r++) for (int i = 0; i < LR; i++) { float v = di[r][i] / HC; lo[r][i] = v / (1.0f + expf(-v)); }
  if (kup == 0) { prep_act(lo[0], LR, A2[0]); prep_act(lo[1], LR, A2[1]); }
  qgemv_any2(wup, kup, lo[0], lo[1], A2[0], A2[1], h2_g[0], h2_g[1], D, LR);
  for (int r = 0; r < R2; r++) {
    hc1_ctx c = {x + (size_t)r * D, nw, m + (size_t)r * H}; memcpy(hc_hn, h2_hn[r], sizeof(float) * D); memcpy(hc_g, h2_g[r], sizeof(float) * D);
    par_for(H / 128, hc1_mix, &c);
    if (inj) for (int s = 0; s < ndi - LR; s++) inj[r * HC + s] = 2.0f * sigm(di[r][LR + s] / HC);
  }
}
void hc_post_pre_q2(float* x, const float* y, const float* w, const float* nw, const uint8_t* wdi, int kdi, const uint8_t* wup, int kup, int ndi, float* m, float* inj) {
  for (int r = 0; r < R2; r++) hc_post_(x + (size_t)r * D, y + (size_t)r * H, w + (size_t)r * HC);
  hc_pre_q2(x, nw, wdi, kdi, wup, kup, ndi, m, inj);
}

// ---- a DeltaNet mixer, 2 rows (gdn_dec's jobs, in its order, per token)
static float g2_y[R2][16384], g2_ab[R2 * 256], g2_ext[5 * 16384], g2_q[R2 * 64 * 128], g2_k[R2 * 64 * 128], g2_v[R2 * 128 * 128], g2_beta[R2 * 128], g2_dec[R2 * 128],
             g2_o[R2 * 128 * 128], g2_z[R2 * 128 * 128];
static ablk_t g2_A[R2][H / 32], g2_B[R2][16384 / 32];
typedef struct { gdn_ctx t0, t1; float* S1; } gdn2_ctx;
static void gdn2_job(int h, void* p) {                // the head's token 0 (the runtime's gdn_job), its state saved, then token 1
  gdn2_ctx* c = p; gdn_job(h, &c->t0);
  memcpy(c->S1 + (size_t)h * 128 * 128, c->t0.S + (size_t)h * 128 * 128, sizeof(float) * 128 * 128);
  gdn_job(h, &c->t1);
}
// m [2][H]; ring [3][C] (updated: the state after both tokens), ring1 [3][C] (out: after token 0); S (updated: after both), S1 (out:
// after token 0); out [2][H]
int gdn_dec2(const uint8_t* win, int nin, const float* wab, const float* cw, const float* A, const float* dt, const float* nw, const int* kh,
             float* ring, float* ring1, float* S, float* S1, const uint8_t* wout, int NK, int NV, const float* m, float* out) {
  const int VD = NV * 128, C = nin - VD;
  if (nin > 16384 || C < 2 * NK * 128 || NK > 64 || NV > 128 || 2 * NV > 256) return -1;
  prep_act(m, H, g2_A[0]); prep_act(m + H, H, g2_A[1]);
  int upu; const int nu = qg2_units(0, nin, H, &upu);
  qg2_ctx in = {win, 0, nin, H, upu, {g2_A[0], g2_A[1]}, {m, m + H}, {g2_y[0], g2_y[1]}}; gm32_ctx abc = {wab, m, g2_ab, 2, 2 * NV, H};
  par_for2(nu, qg2_job, &in, (2 * NV + 7) / 8, gm32_job, &abc);
  memcpy(g2_ext, ring, sizeof(float) * 3 * C); memcpy(g2_ext + 3 * C, g2_y[0], sizeof(float) * C); memcpy(g2_ext + 4 * C, g2_y[1], sizeof(float) * C);
  memcpy(ring1, g2_ext + C, sizeof(float) * 3 * C); memcpy(ring, g2_ext + 2 * C, sizeof(float) * 3 * C);
  gp_ctx gp = {g2_ext, cw, g2_ab, A, dt, g2_q, g2_k, g2_v, g2_beta, g2_dec, C, NK, NV}; par_for(2, gp_job, &gp);
  gdn2_ctx gc = {{g2_q, g2_k, g2_v, g2_beta, g2_dec, kh, S, g2_o, 1, NV, NK},
                 {g2_q + NK * 128, g2_k + NK * 128, g2_v + NV * 128, g2_beta + NV, g2_dec + NV, kh, S, g2_o + VD, 1, NV, NK}, S1};
  par_for(NV, gdn2_job, &gc);
  memcpy(g2_z, g2_y[0] + C, sizeof(float) * VD); memcpy(g2_z + VD, g2_y[1] + C, sizeof(float) * VD);
  gn_ctx gn = {g2_o, g2_z, nw, NV}; par_for(2 * NV, gn_job, &gn);
  prep_act(g2_o, VD, g2_B[0]); prep_act(g2_o + VD, VD, g2_B[1]);
  int upo; const int no = qg2_units(0, H, VD, &upo);
  qg2_ctx oc = {wout, 0, H, VD, upo, {g2_B[0], g2_B[1]}, {g2_o, g2_o + VD}, {out, out + H}}; par_for(no, qg2_job, &oc);
  return 0;
}

// ---- the decode FFN, 2 rows: each row's router / routing (the 1-row code), the union of the routed experts (each read once), the shared
// expert once; each (row, expert) product the runtime's q4m_group on that row's activation
#define UMX 16
static float f2_logit[R2][512 + 1], f2_shd[R2][H], f2_w[R2][MXE], f2_sg[R2], f2_sxgu[R2][2 * MFF], f2_sxh[R2][MFF];
static int f2_top[R2][MXE];
static float f2_gu[R2][MXE][2 * MFF], f2_h[R2][MXE][MFF], f2_dn[R2][MXE][H];
static a4m_t f2_A[R2][H / 32], f2_B[R2][MXE][MFF / 32]; static ablk_t f2_sxA[R2][H / 32], f2_sxB[R2][MFF / 32];
static int u_n, u_slot[UMX][R2]; static const uint8_t *u_g[UMX], *u_u[UMX], *u_d[UMX];   // u_slot[e][r]: row r's top index of union expert e, or -1
typedef struct { int ff, ngu, ngd, topk; } f2_ctx;
static void f2_gu_job(int u, void* p) {   // (union expert, gate | up, group): its tile once, each routing row's product
  f2_ctx* c = p; const int e = u / (2 * c->ngu), w = (u / c->ngu) & 1, gi = u % c->ngu, nsl = H / 128; const int nc = c->ff - 48 * gi < 48 ? c->ff - 48 * gi : 48;
  const uint8_t* g = (w ? u_u[e] : u_g[e]) + (size_t)gi * nsl * Q4MSL;
  for (int r = 0; r < R2; r++) { const int t = u_slot[e][r]; if (t >= 0) q4m_group(g, nsl, f2_A[r], f2_gu[r][t] + w * c->ff + 48 * gi, nc); }
}
static void f2_dn_job(int u, void* p) {   // (union expert, two groups of down)
  f2_ctx* c = p; const int per = (c->ngd + 1) / 2, e = u / per, nsl = c->ff / 128;
  for (int gi = 2 * (u % per); gi < 2 * (u % per) + 2 && gi < c->ngd; gi++) {
    const int nc = H - 48 * gi < 48 ? H - 48 * gi : 48; const uint8_t* g = u_d[e] + (size_t)gi * nsl * Q4MSL;
    for (int r = 0; r < R2; r++) { const int t = u_slot[e][r]; if (t >= 0) q4m_group(g, nsl, f2_B[r][t], f2_dn[r][t] + 48 * gi, nc); }
  }
}
static void f2_act(int j, void* p) {      // (row, top slot): m4_act's arithmetic
  f2_ctx* c = p; const int r = j / c->topk, t = j % c->topk, ff = c->ff;
  for (int i = 0; i < ff; i++) { const float g = f2_gu[r][t][i]; f2_h[r][t][i] = g / (1.0f + expf(-g)) * f2_gu[r][t][ff + i]; }
  prep_act4m(f2_h[r][t], ff, f2_B[r][t]);
}
static float* f2_out; static int f2_k;
static void f2_comb(int u, void* p) {     // (row, 128 columns): fq_comb's arithmetic
  (void)p; const int r = u / (H / 128), i0 = (u % (H / 128)) * 128;
  for (int i = i0; i < i0 + 128; i++) { float a = f2_sg[r] * f2_shd[r][i]; for (int e = 0; e < f2_k; e++) a += f2_w[r][e] * f2_dn[r][e][i]; f2_out[(size_t)r * H + i] = a; }
}
typedef struct { rt_ctx rc[R2]; int nu; } rt2_ctx;
static void rt2_job(int u, void* p) { rt2_ctx* c = p; rt_job(u % c->nu, &c->rc[u / c->nu]); }
// x [2][H] -> out [2][H]; top / w [2][topk] (may be 0); *nunion (may be 0): the distinct experts read
int ffn_q4m2(const float* rw, int ne_all, int topk, const uint8_t* base, const int64_t* off, const int64_t* st, const uint8_t* sgu, const uint8_t* sdn,
             int ff, const float* x, float* out, int* top, float* w, int* nunion) {
  if (ne_all > 512 || topk < 1 || topk > MXE - 1 || ff > MFF || ff % 128) return -1;
  for (int r = 0; r < R2; r++) { prep_act4m(x + (size_t)r * H, H, f2_A[r]); prep_act(x + (size_t)r * H, H, f2_sxA[r]); }
  rt2_ctx rc = {{{rw, x, f2_logit[0], ne_all + 1}, {rw, x + H, f2_logit[1], ne_all + 1}}, (ne_all + 1 + 7) / 8};
  int upu; const int nus = qg2_units(0, 2 * ff, H, &upu);
  qg2_ctx sg = {sgu, 0, 2 * ff, H, upu, {f2_sxA[0], f2_sxA[1]}, {x, x + H}, {f2_sxgu[0], f2_sxgu[1]}};
  par_for2(R2 * rc.nu, rt2_job, &rc, nus, qg2_job, &sg);
  u_n = 0;
  for (int r = 0; r < R2; r++) {           // ffn_q4m's routing, verbatim, a row at a time
    const float* lg = f2_logit[r]; float mx = lg[0]; for (int i = 1; i < ne_all; i++) if (lg[i] > mx) mx = lg[i];
    static float pr[512]; float s = 0; for (int i = 0; i < ne_all; i++) { pr[i] = expf(lg[i] - mx); s += pr[i]; }
    for (int i = 0; i < ne_all; i++) pr[i] /= s;
    float sw = 0; int* tp = f2_top[r];
    for (int t = 0; t < topk; t++) { int b = -1; for (int i = 0; i < ne_all; i++) { int used = 0; for (int q = 0; q < t; q++) used |= tp[q] == i; if (!used && (b < 0 || pr[i] > pr[b])) b = i; } tp[t] = b; sw += pr[b]; }
    for (int t = 0; t < topk; t++) {
      f2_w[r][t] = pr[tp[t]] / sw; int e = 0; while (e < u_n && u_g[e] != base + off[0] + (int64_t)tp[t] * st[0]) e++;
      if (e == u_n) { u_g[e] = base + off[0] + (int64_t)tp[t] * st[0]; u_u[e] = base + off[1] + (int64_t)tp[t] * st[1]; u_d[e] = base + off[2] + (int64_t)tp[t] * st[2]; u_slot[e][0] = u_slot[e][1] = -1; u_n++; }
      u_slot[e][r] = t;
    }
    f2_sg[r] = 1.0f / (1.0f + expf(-lg[ne_all]));
  }
  f2_ctx c = {ff, (ff + 47) / 48, (H + 47) / 48, topk};
  par_for(u_n * 2 * c.ngu, f2_gu_job, &c);
  for (int r = 0; r < R2; r++) {
    for (int i = 0; i < ff; i++) { const float g = f2_sxgu[r][i]; f2_sxh[r][i] = g / (1.0f + expf(-g)) * f2_sxgu[r][ff + i]; }
    prep_act(f2_sxh[r], ff, f2_sxB[r]);
  }
  par_for(R2 * topk, f2_act, &c);
  int upd; const int nud = qg2_units(0, H, ff, &upd);
  qg2_ctx sd = {sdn, 0, H, ff, upd, {f2_sxB[0], f2_sxB[1]}, {f2_sxh[0], f2_sxh[1]}, {f2_shd[0], f2_shd[1]}};
  par_for2(u_n * ((c.ngd + 1) / 2), f2_dn_job, &c, nud, qg2_job, &sd);
  f2_out = out; f2_k = topk; par_for(R2 * (H / 128), f2_comb, 0);
  if (top) for (int r = 0; r < R2; r++) memcpy(top + r * topk, f2_top[r], sizeof(int) * topk);
  if (w) for (int r = 0; r < R2; r++) memcpy(w + r * topk, f2_w[r], sizeof(float) * topk);
  if (nunion) *nunion = u_n;
  return 0;
}

// ---- the verify head's pool rows, 2 rows (2026-12-07 night, opt1.py's head2 candidate): head_q8's chunks, groups, tie order and
// reduction, each 8-row tile (two 4-row groups, ~17 KB: L1-resident) loaded once and dot8q8 run on it once per row -> each row's (index,
// value) = head_q8's on that row, bit for bit; the records stream once for both rows.
static ablk_t hx2_[R2][H / 32] __attribute__((aligned(64))); static float hq2_v[R2][HQMAX]; static int hq2_i[R2][HQMAX];
static void hq2_job(int c, void* p) {
  hq_ctx* x = p; const size_t gs = (size_t)x->nb * Q8REC; const int a = c * HQCH, e = a + HQCH < x->ng ? a + HQCH : x->ng; float o[8];
  float bv[R2]; int bi[R2]; for (int r = 0; r < R2; r++) { bv[r] = -INFINITY; bi[r] = -1; }
  for (int g = a; g < e; g += 2)
    for (int r = 0; r < R2; r++) { dot8q8(x->rec + (size_t)g * gs, x->rec + (size_t)(g + 1) * gs, x->nb, hx2_[r], o);
      for (int j = 0; j < 8; j++) if (o[j] > bv[r] && 4 * g + j < x->nreal) { bv[r] = o[j]; bi[r] = 4 * g + j; } }
  for (int r = 0; r < R2; r++) { hq2_v[r][c] = bv[r]; hq2_i[r][c] = bi[r]; }
}
// x [2][K] -> idx [2] (the best row a row), val [2] (its logit)
int head_q8_2(const uint8_t* rec, int nrows, int nreal, int K, const float* x, int* idx, float* val) {
  const int ng = nrows / 4, nch = (ng + HQCH - 1) / HQCH; if (nrows % 8 || nch > HQMAX || K > H) return -1;
  prep_act(x, K, hx2_[0]); prep_act(x + K, K, hx2_[1]); hq_ctx c = {rec, ng, K / 32, nreal}; par_for(nch, hq2_job, &c);
  for (int r = 0; r < R2; r++) { float bv = -INFINITY; int bi = -1; for (int i = 0; i < nch; i++) if (hq2_v[r][i] > bv) { bv = hq2_v[r][i]; bi = hq2_i[r][i]; } val[r] = bv; idx[r] = bi; }
  return 0;
}

// ---- hcs (2026-12-07 night, opt1.py's hcs candidate): hc_post_pre_q2 / hc_pre_q2 rescheduled, the arithmetic unchanged. The serial
// host segments of the 2-row call (hc_post_ over 2 x D, prep_act over 2 x D, the two 4-unit norm and 16-unit mix par_fors, the copies)
// become: one par_for of (row, stream) units = that stream's hc_post_ slice (fp-contract off, the same expression) then hc1_norm's code
// on it into h2_hn[row]; prep_act in parallel 32-block chunks (prep_act is block-independent); the GEMVs as before (qgemv_any2); one
// par_for of (row, 128 columns) units with hc1_mix's code. Every element sees the same operations in the same order -> bit-equal.
typedef struct { float* x; const float* y; const float* w; const float* nw; int post; } hcs_ctx;
static hcs_ctx hcs_c[R2]; static float* hcs_m[R2];
#if defined(__clang__)
static void hcs_post(float* xs, const float* y, float ws) {
#pragma clang fp contract(off)
  for (int i = 0; i < H; i++) { const float t = ws * y[i]; xs[i] = xs[i] + t; }
}
#else
__attribute__((optimize("fp-contract=off"))) static void hcs_post(float* xs, const float* y, float ws) {
  for (int i = 0; i < H; i++) { const float t = ws * y[i]; xs[i] = xs[i] + t; }
}
#endif
static void hcs_postnorm(int u, void* p) {
  (void)p; const int r = u / HC, s = u % HC; hcs_ctx* c = &hcs_c[r]; float* xs = c->x + s * H;
  if (c->post) hcs_post(xs, c->y, c->w[s]);
  float32x4_t a = vdupq_n_f32(0);
  for (int i = 0; i < H; i += 4) { float32x4_t v = vld1q_f32(xs + i); a = vfmaq_f32(a, v, v); }
  float iv = 1.0f / sqrtf(vaddvq_f32(a) / H + 1e-6f); for (int i = 0; i < H; i++) h2_hn[r][s * H + i] = xs[i] * iv * c->nw[s * H + i];
}
#define HCS_CH 32
typedef struct { const float* x[R2]; ablk_t* A[R2]; int nb; } hcp_ctx;
static void hcs_prep(int u, void* p) {
  hcp_ctx* c = p; const int per = (c->nb + HCS_CH - 1) / HCS_CH, r = u / per, b0 = (u % per) * HCS_CH, nb = b0 + HCS_CH < c->nb ? HCS_CH : c->nb - b0;
  prep_act(c->x[r] + 32 * b0, 32 * nb, c->A[r] + b0);
}
static void hcs_mix(int u, void* p) {
  (void)p; const int r = u / (H / 128), v = u % (H / 128); const float* g = h2_g[r]; const float* hn = h2_hn[r]; float* m = hcs_m[r];
  for (int i = v * 128; i < v * 128 + 128; i++) { float a = 0; for (int s = 0; s < HC; s++) a += sigm(g[s * H + i]) * hn[s * H + i]; m[i] = a / HC; }
}
// ---- cycle 3 (2026-12-08): the HC trace and the stream knobs, hcs_run only. Off (the default: hcs_trp 0, knobs 0) hcs_run runs the
// cycle-1 code path exactly (one pointer / int test a phase). hcs_trace(p): CLOCK_MONOTONIC ns at the call's phase boundaries into
// p[0..7] (entry, post+norm, prep, down GEMV, lo+prep2, up GEMV, mix, end). hcs_knobs(unit, pfd): the two GEMVs through qgh_job --
// qg2_job's per-(quad, row) body verbatim (dot8q8 / dot4bf on the same tile, the same output rows) with units of `unit` bytes and
// PRFM `pfd` bytes ahead inside the unit -> the outputs are qgemv_any2's bit for bit; only which thread reads which quad, and when, change.
static double* hcs_trp; static int hcs_unit, hcs_pfd;
void hcs_trace(double* p) { hcs_trp = p; }
void hcs_knobs(int unit, int pfd) { hcs_unit = unit; hcs_pfd = pfd; }
#define HTS(i) do { if (hcs_trp) { struct timespec t_; clock_gettime(CLOCK_MONOTONIC, &t_); hcs_trp[i] = (double)t_.tv_sec * 1e9 + (double)t_.tv_nsec; } } while (0)
typedef struct { qg2_ctx c; size_t qb; int nq, pfd; } qgh_ctx;
static void qgh_job(int u, void* p) {
  qgh_ctx* h = p; qg2_ctx* c = &h->c; const int q0 = u * c->upu, q1 = (u + 1) * c->upu < h->nq ? (u + 1) * c->upu : h->nq;
  const uint8_t* end = c->w + (size_t)q1 * h->qb;
  for (int q = q0; q < q1; q++) {
    if (h->pfd) { const uint8_t* a = c->w + (size_t)q * h->qb + h->pfd; for (size_t o = 0; o < h->qb && a + o < end; o += 64) __builtin_prefetch(a + o, 0, 0); }
    if (c->kind == 0) {
      const size_t gs = (size_t)(c->k / 32) * Q8REC; float o[8];
      for (int r = 0; r < R2; r++) {
        dot8q8(c->w + (size_t)(2 * q) * gs, c->w + (size_t)(2 * q + 1) * gs, c->k / 32, c->A[r], o);
        for (int j = 0; j < 8 && 8 * q + j < c->n; j++) c->y[r][8 * q + j] = o[j];
      }
    } else {
      const uint16_t* w = (const uint16_t*)c->w; float o[4];
      for (int r = 0; r < R2; r++) { dot4bf(w + (size_t)(4 * q) * c->k, c->k, c->x[r], c->k, o); memcpy(c->y[r] + 4 * q, o, 16); }
    }
  }
}
static void hcs_gemv(const uint8_t* w, int kind, const float* x0, const float* x1, const ablk_t* A0, const ablk_t* A1, float* y0, float* y1, int n, int k) {
  if (!hcs_unit && !hcs_pfd) { qgemv_any2(w, kind, x0, x1, A0, A1, y0, y1, n, k); return; }
  const int per = kind == 0 ? 8 : 4, nq = (n + per - 1) / per; const size_t qb = kind == 0 ? (size_t)2 * (k / 32) * Q8REC : (size_t)8 * k;
  int upu = (int)((hcs_unit ? (size_t)hcs_unit : 32768) / qb); if (upu < 1) upu = 1;
  qgh_ctx h = {{w, kind, n, k, upu, {A0, A1}, {x0, x1}, {y0, y1}}, qb, nq, hcs_pfd}; par_for((nq + upu - 1) / upu, qgh_job, &h);
}
static void hcs_run(float* x, const float* y, const float* w, int post, const float* nw, const uint8_t* wdi, int kdi, const uint8_t* wup, int kup, int ndi, float* m, float* inj) {
  static float di[R2][LR + 8] __attribute__((aligned(64))), lo[R2][LR] __attribute__((aligned(64))); static ablk_t A1[R2][D / 32], A2[R2][LR / 32];
  HTS(0);
  for (int r = 0; r < R2; r++) { hcs_c[r].x = x + (size_t)r * D; hcs_c[r].y = post ? y + (size_t)r * H : 0; hcs_c[r].w = post ? w + (size_t)r * HC : 0; hcs_c[r].nw = nw; hcs_c[r].post = post; }
  par_for(R2 * HC, hcs_postnorm, 0); HTS(1);
  if (kdi == 0) { hcp_ctx c = {{h2_hn[0], h2_hn[1]}, {A1[0], A1[1]}, D / 32}; par_for(R2 * ((D / 32 + HCS_CH - 1) / HCS_CH), hcs_prep, &c); }
  HTS(2);
  hcs_gemv(wdi, kdi, h2_hn[0], h2_hn[1], A1[0], A1[1], di[0], di[1], ndi, D); HTS(3);
  for (int r = 0; r < R2; r++) for (int i = 0; i < LR; i++) { float v = di[r][i] / HC; lo[r][i] = v / (1.0f + expf(-v)); }
  if (kup == 0) { prep_act(lo[0], LR, A2[0]); prep_act(lo[1], LR, A2[1]); }
  HTS(4);
  hcs_gemv(wup, kup, lo[0], lo[1], A2[0], A2[1], h2_g[0], h2_g[1], D, LR); HTS(5);
  hcs_m[0] = m; hcs_m[1] = m + H; par_for(R2 * (H / 128), hcs_mix, 0); HTS(6);
  if (inj) for (int r = 0; r < R2; r++) for (int s = 0; s < ndi - LR; s++) inj[r * HC + s] = 2.0f * sigm(di[r][LR + s] / HC);
  HTS(7);
}
void hc_pre_q2s(float* x, const float* nw, const uint8_t* wdi, int kdi, const uint8_t* wup, int kup, int ndi, float* m, float* inj) {
  hcs_run(x, 0, 0, 0, nw, wdi, kdi, wup, kup, ndi, m, inj);
}
void hc_post_pre_q2s(float* x, const float* y, const float* w, const float* nw, const uint8_t* wdi, int kdi, const uint8_t* wup, int kup, int ndi, float* m, float* inj) {
  hcs_run(x, y, w, 1, nw, wdi, kdi, wup, kup, ndi, m, inj);
}

// ======== qsc (qsc.c)
// Decode cycle 5 (2026-12-09): Model.qsa_row for the verify pass's two rows (pos, pos + 1) in one C call -- the host numpy work
// qsr still did (q / k / indexer-q RMSNorm + RoPE, the K / V / raw / pooled-key cache writes, argpartition + the selection, the output
// gate) replayed in numpy's float32 operation order; the pool kernels (pool_gemv16, qsa_scores, qsa_attend[1]) are the runtime's own.
// Included after the runtime's q4_pool.c (it calls pool_gemv16 / qsa_scores / qsa_attend*). Exactness rests on:
//  - no contraction (a * b + c stays two roundings, as numpy's separate ufuncs): the pragmas below, checked in the disassembly;
//  - numpy's float32 add.reduce = 0 (the add identity) + FLOAT_pairwise_sum (loops_utils.h.src: < 8 sequential from -0.0, <= 128 eight
//    accumulators, else split at n / 2 rounded down to a multiple of 8); mean = that / n (exact: n = 128 / 256 / 4);
//  - rms(x, w) = (x * (1 / sqrt(mean(x * x) + float32(1e-6)))) * w, rope = x * cos + rot * sin with cos / sin the caller's float32
//    tables (computed by qwen4_ref.rope's own expression for a 1-position array);
//  - np.argpartition(-sc, kb - 1) on aarch64 = npysort's scalar introselect_<float, arg> (the x86-simd-sort dispatch has no ARM target):
//    ported below verbatim (median-of-3, unguarded partition, median-of-medians-of-5 fallback, dumb select, NaN-last `less`);
//  - sigmoid(x) = 1 / (1 + exp(-clip(x, -88, 88))) with expf the platform's (= numpy's float32 exp on aarch64: checked exhaustively).
// tests/qsc_test.py checks every piece and the whole call against the runtime's qsa_row, bit for bit.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define QS_NH 16
#define QS_HD 256
#define QS_NKV 2
#define QS_ROT 64
#define QS_GR 4
#define QS_IDXH 4
#define QS_IDXD 128

static float qs_pw(const float* a, long n) {                      // numpy FLOAT_pairwise_sum, contiguous
  if (n < 8) { float res = -0.0f; for (long i = 0; i < n; i++) res += a[i]; return res; }
  if (n <= 128) {
    float r[8]; long i; for (int j = 0; j < 8; j++) r[j] = a[j];
    for (i = 8; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) r[j] += a[i + j];
    float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
  }
  long n2 = n / 2; n2 -= n2 % 8; return qs_pw(a, n2) + qs_pw(a + n2, n - n2);
}
static void qs_rms(const float* x, const float* w, float* y, int n) {   // y may alias x
  float sq[QS_HD]; for (int i = 0; i < n; i++) sq[i] = x[i] * x[i];
  float s = 0.0f; s += qs_pw(sq, n);
  float mean = (float)((double)s / (double)n);
  float d = mean + (float)1e-6; float r = 1.0f / sqrtf(d);
  for (int i = 0; i < n; i++) { float t = x[i] * r; y[i] = t * w[i]; }
}
static void qs_rope(float* x, const float* c, const float* s) {          // in place, the first 64 dims (rotate-half)
  float xr[QS_ROT]; memcpy(xr, x, sizeof xr);
  for (int i = 0; i < QS_ROT / 2; i++) { float a = xr[i] * c[i], b = (-xr[i + QS_ROT / 2]) * s[i]; x[i] = a + b; }
  for (int i = QS_ROT / 2; i < QS_ROT; i++) { float a = xr[i] * c[i], b = xr[i - QS_ROT / 2] * s[i]; x[i] = a + b; }
}

// ---- npysort introselect_<npy::float_tag, arg = true> (numpy 2.3.5 / 2.4.3 selection.cpp, identical), pivots unused (one kth)
static inline int qs_less(float a, float b) { return a < b || (b != b && a == a); }
#define QV(i) v[ts[i]]
#define QSW(i, j) do { long _t = ts[i]; ts[i] = ts[j]; ts[j] = _t; } while (0)
static void qs_med3(const float* v, long* ts, long low, long mid, long high) {
  if (qs_less(QV(high), QV(mid))) QSW(high, mid);
  if (qs_less(QV(high), QV(low))) QSW(high, low);
  if (qs_less(QV(low), QV(mid))) QSW(low, mid);
  QSW(mid, low + 1);
}
static long qs_med5(const float* v, long* ts) {
  if (qs_less(QV(1), QV(0))) QSW(1, 0);
  if (qs_less(QV(4), QV(3))) QSW(4, 3);
  if (qs_less(QV(3), QV(0))) QSW(3, 0);
  if (qs_less(QV(4), QV(1))) QSW(4, 1);
  if (qs_less(QV(2), QV(1))) QSW(2, 1);
  if (qs_less(QV(3), QV(2))) return qs_less(QV(3), QV(1)) ? 1 : 3;
  return 2;
}
static void qs_ugpart(const float* v, long* ts, const float pivot, long* ll, long* hh) {
  for (;;) {
    do { (*ll)++; } while (qs_less(QV(*ll), pivot));
    do { (*hh)--; } while (qs_less(pivot, QV(*hh)));
    if (*hh < *ll) break;
    QSW(*ll, *hh);
  }
}
static int qs_isel(const float* v, long* ts, long num, long kth);
static long qs_mom5(const float* v, long* ts, const long num) {
  long i, subleft, right = num - 1, nmed = (right + 1) / 5;
  for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) { long m = qs_med5(v, ts + subleft); QSW(subleft + m, i); }
  if (nmed > 2) qs_isel(v, ts, nmed, nmed / 2);
  return nmed / 2;
}
static void qs_dumb(const float* v, long* ts, long num, long kth) {
  for (long i = 0; i <= kth; i++) {
    long minidx = i; float minval = QV(i);
    for (long k = i + 1; k < num; k++) if (qs_less(QV(k), minval)) { minidx = k; minval = QV(k); }
    QSW(i, minidx);
  }
}
static int qs_msb(unsigned long u) { int d = 0; while (u >>= 1) d++; return d; }
static int qs_isel(const float* v, long* ts, long num, long kth) {
  long low = 0, high = num - 1; int depth_limit;
  if (kth - low < 3) { qs_dumb(v, ts + low, high - low + 1, kth - low); return 0; }
  else if (kth == num - 1) {
    long k, maxidx = low; float maxval = QV(low);
    for (k = low + 1; k < num; k++) if (!qs_less(QV(k), maxval)) { maxidx = k; maxval = QV(k); }
    QSW(kth, maxidx); return 0;
  }
  depth_limit = qs_msb((unsigned long)num) * 2;
  for (; low + 1 < high;) {
    long ll = low + 1, hh = high;
    if (depth_limit > 0 || hh - ll < 5) { const long mid = low + (high - low) / 2; qs_med3(v, ts, low, mid, high); }
    else { long mid = ll + qs_mom5(v, ts + ll, hh - ll); QSW(mid, low); ll--; hh++; }
    depth_limit--;
    qs_ugpart(v, ts, QV(low), &ll, &hh);
    QSW(low, hh);
    if (hh >= kth) high = hh - 1;
    if (hh <= kth) low = ll;
  }
  if (high == low + 1) { if (qs_less(QV(high), QV(low))) QSW(high, low); }
  return 0;
}
// np.argpartition(v, kth) -> ts (num): the test's handle on the port alone
void qsc_argpart(const float* v, long* ts, long num, long kth) { for (long i = 0; i < num; i++) ts[i] = i; qs_isel(v, ts, num, kth); }
void qsc_rms(const float* x, const float* w, float* y, int rows, int n) { for (int r = 0; r < rows; r++) qs_rms(x + (size_t)r * n, w, y + (size_t)r * n, n); }
void qsc_sigmoid(const float* x, float* y, long n) {
  for (long i = 0; i < n; i++) { float c = x[i] < -88.0f ? -88.0f : (x[i] > 88.0f ? 88.0f : x[i]); float e = expf(-c); float d = 1.0f + e; y[i] = 1.0f / d; }
}

static float *qs_sc, *qs_nv; static long* qs_ts; static int* qs_sel; static long qs_cap, qs_selcap;

// one row at p (= qsa_row(l, qg, kv, m, p)): y = [NH][2 HD] q | gate, then k [NKV HD], v [NKV HD]; m [H]; cs = cos / sin [2][64] at p;
// ckg = cos / sin at p + 1 - GR (used when a group completes); o [NH HD] out. Returns 0, or < 0 on a buffer failure.
static int qs_row(const float* qn, const float* kn, const float* ikn, const float* iqn, const __fp16* ik, const __fp16* iq,
                  __fp16* K, __fp16* V, float* raw, float* kg, const float* y, const float* m, int hk, int p, int budget,
                  const float* cs, const float* ckg, int split, float* o, float* ob, float* scr) {
  float q[QS_NH * QS_HD], k[QS_NKV * QS_HD];
  for (int h = 0; h < QS_NH; h++) { qs_rms(y + h * 2 * QS_HD, qn, q + h * QS_HD, QS_HD); qs_rope(q + h * QS_HD, cs, cs + QS_ROT); }
  const float* kv = y + QS_NH * 2 * QS_HD;
  for (int h = 0; h < QS_NKV; h++) { qs_rms(kv + h * QS_HD, kn, k + h * QS_HD, QS_HD); qs_rope(k + h * QS_HD, cs, cs + QS_ROT); }
  for (int i = 0; i < QS_NKV * QS_HD; i++) { K[(size_t)p * QS_NKV * QS_HD + i] = (__fp16)k[i]; V[(size_t)p * QS_NKV * QS_HD + i] = (__fp16)kv[QS_NKV * QS_HD + i]; }
  pool_gemv16(ik, m, raw + (size_t)p * QS_IDXD, QS_IDXD, hk);
  int g = (p + 1) / QS_GR;
  if ((p + 1) % QS_GR == 0) {                                      // raw[p + 1 - GR : p + 1].mean(0) -> rms -> rope -> kg[g - 1]
    const float* r0 = raw + (size_t)(p + 1 - QS_GR) * QS_IDXD; float mk[QS_IDXD];
    for (int i = 0; i < QS_IDXD; i++) { float s = 0.0f; for (int j = 0; j < QS_GR; j++) s += r0[j * QS_IDXD + i]; mk[i] = (float)((double)s / (double)QS_GR); }
    qs_rms(mk, ikn, kg + (size_t)(g - 1) * QS_IDXD, QS_IDXD); qs_rope(kg + (size_t)(g - 1) * QS_IDXD, ckg, ckg + QS_ROT);
  }
  int nsel;
  if (g * QS_GR <= budget) {
    nsel = p + 1;
    if (nsel > qs_selcap) { free(qs_sel); qs_sel = malloc(sizeof(int) * (size_t)(nsel + 64)); if (!qs_sel) return -1; qs_selcap = nsel + 64; }
    for (int i = 0; i < nsel; i++) qs_sel[i] = i;
  } else {
    float iqv[QS_IDXH * QS_IDXD]; pool_gemv16(iq, m, iqv, QS_IDXH * QS_IDXD, hk);
    for (int h = 0; h < QS_IDXH; h++) { qs_rms(iqv + h * QS_IDXD, iqn, iqv + h * QS_IDXD, QS_IDXD); qs_rope(iqv + h * QS_IDXD, cs, cs + QS_ROT); }
    if (g > qs_cap) {
      free(qs_sc); free(qs_nv); free(qs_ts); qs_sc = malloc(sizeof(float) * (size_t)(g + 256)); qs_nv = malloc(sizeof(float) * (size_t)(g + 256));
      qs_ts = malloc(sizeof(long) * (size_t)(g + 256)); if (!qs_sc || !qs_nv || !qs_ts) return -2; qs_cap = g + 256;
    }
    qsa_scores(iqv, kg, qs_sc, g);
    int kb = budget / QS_GR; for (int j = 0; j < g; j++) qs_nv[j] = -qs_sc[j];
    qsc_argpart(qs_nv, qs_ts, g, kb - 1);
    nsel = kb * QS_GR + (p + 1 - g * QS_GR);
    if (nsel > qs_selcap) { free(qs_sel); qs_sel = malloc(sizeof(int) * (size_t)(nsel + 64)); if (!qs_sel) return -3; qs_selcap = nsel + 64; }
    for (int j = 0; j < kb; j++) for (int t = 0; t < QS_GR; t++) qs_sel[j * QS_GR + t] = (int)(qs_ts[j] * QS_GR + t);
    for (int i = g * QS_GR, j = kb * QS_GR; i <= p; i++, j++) qs_sel[j] = i;
  }
  (split ? qsa_attend : qsa_attend1)(q, K, V, qs_sel, nsel, ob, scr);
  for (int h = 0; h < QS_NH; h++) {
    const float* gt = y + h * 2 * QS_HD + QS_HD;
    for (int i = 0; i < QS_HD; i++) {
      float x = gt[i]; float c = x < -88.0f ? -88.0f : (x > 88.0f ? 88.0f : x); float e = expf(-c); float d = 1.0f + e; float sg = 1.0f / d;
      o[h * QS_HD + i] = ob[h * QS_HD + i] * sg;
    }
  }
  return 0;
}

// the two rows: row 0 at pos (cache writes first), then row 1 at pos + 1 -- Model.qsa_row twice. tab = cos / sin [4][2][64] at
// pos, pos + 1, pos - 3, pos - 2 (row r's pooled key, when its group completes, sits at p + 1 - GR). o [2][NH HD], ob [NH HD] scratch,
// scr the attention scratch (16 x (tmax + 8)).
int qsc2(const float* qn, const float* kn, const float* ikn, const float* iqn, const __fp16* ik, const __fp16* iq,
         __fp16* K, __fp16* V, float* raw, float* kg, const float* y0, const float* y1, const float* m2, int hk, int pos, int budget,
         const float* tab, int split, float* o, float* ob, float* scr) {
  int r = qs_row(qn, kn, ikn, iqn, ik, iq, K, V, raw, kg, y0, m2, hk, pos, budget, tab, tab + 2 * 2 * QS_ROT, split, o, ob, scr);
  if (r) return r;
  return qs_row(qn, kn, ikn, iqn, ik, iq, K, V, raw, kg, y1, m2 + hk, hk, pos + 1, budget, tab + 2 * QS_ROT, tab + 3 * 2 * QS_ROT, split,
                o + QS_NH * QS_HD, ob, scr);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

// ======== lpk (lpk.c)
// Decode cycle 6 (2026-12-09): the verify pass's layer loop in C and a 2-row fp16 GEMV (opt-in flag `lpk`, opt1.py / lpk.py).
//  trunk2       Spec2.pass2's per-layer loop with hcg + bkg + qsc (the HC call, then the block, for the mixer and the FFN of each layer
//               in [l0, l1)) issued from C: the SAME functions with the SAME arguments in the SAME order -- only the Python between the
//               calls goes. The functions come in a table (the library's own in production; the tests pass stubs). Buffers alternate as
//               hcg's (m, inj) pair and bkg's block outputs do; which buffer holds a value never changes the value.
//  pool_gemv16_2  y0 = W x0, y1 = W x1 in one pass over W: each output row is the runtime's dot16 of that weight row -- gemv's own
//               per-row arithmetic (rows() splits the work in 16-row units; a row's dot never depends on the split) -> bit-equal to two
//               pool_gemv16 calls, reading W once (the PLE key / value products of both verify rows).
// Included after spec2.c and qsc.c in q4_pool.c.
#include <stdint.h>
#include <string.h>

typedef void (*t2_hpre)(float*, const float*, const uint8_t*, int, const uint8_t*, int, int, float*, float*);
typedef void (*t2_hpost)(float*, const float*, const float*, const float*, const uint8_t*, int, const uint8_t*, int, int, float*, float*);
typedef int (*t2_gdn)(const uint8_t*, int, const float*, const float*, const float*, const float*, const float*, const int*, float*, float*,
                      float*, float*, const uint8_t*, int, int, const float*, float*);
typedef int (*t2_q8)(const uint8_t*, const float*, const float*, float*, float*, int, int);
typedef int (*t2_qsc)(const float*, const float*, const float*, const float*, const __fp16*, const __fp16*, __fp16*, __fp16*, float*, float*,
                      const float*, const float*, const float*, int, int, int, const float*, int, float*, float*, float*);
typedef int (*t2_ffn)(const float*, int, int, const uint8_t*, const int64_t*, const int64_t*, const uint8_t*, const uint8_t*, int,
                      const float*, float*, int*, float*, int*);

// the per-layer table (int64 slots, T2_LS a layer) and the pass globals (G)
#define T2_LS 32
#define T2_P(i) ((void*)(intptr_t)r[i])
enum { G_H, G_NK, G_NV, G_TOPK, G_FF, G_POS, G_BUDGET, G_SPLIT, G_NQKV, G_Y, G_OQ, G_OB, G_SCR, G_TAB, G_TOP2, G_W2, G_NU,
       G_OUT0, G_OUT1, G_HM0, G_HM1, G_HI0, G_HI1, G_NDI, G_NHHD, G_REC, G_N };   // G_REC: 0, or a buffer for every block input (the live check)

// st [3] in / out: k (the next block output buffer), fl (the next HC buffer), pend (a block output awaiting its HC post).
// unions: one int a FFN call (its expert-union count, as bkg appends sp.nu.value). Returns 0, or -(1000 l + 10 kind + code).
int trunk2(const int64_t* fns, const int64_t* G, const int64_t* T, int l0, int l1, float* x, int* st, int* unions) {
  t2_hpre hpre = (t2_hpre)(intptr_t)fns[0]; t2_hpost hpost = (t2_hpost)(intptr_t)fns[1]; t2_gdn gdn = (t2_gdn)(intptr_t)fns[2];
  t2_q8 q8 = (t2_q8)(intptr_t)fns[3]; t2_qsc qsc = (t2_qsc)(intptr_t)fns[4]; t2_ffn ffn = (t2_ffn)(intptr_t)fns[5];
  const int hk = (int)G[G_H], ndi = (int)G[G_NDI], nqkv = (int)G[G_NQKV], nhhd = (int)G[G_NHHD];
  float* out[2] = {(float*)(intptr_t)G[G_OUT0], (float*)(intptr_t)G[G_OUT1]};
  float* hm[2] = {(float*)(intptr_t)G[G_HM0], (float*)(intptr_t)G[G_HM1]}; float* hi[2] = {(float*)(intptr_t)G[G_HI0], (float*)(intptr_t)G[G_HI1]};
  float* y = (float*)(intptr_t)G[G_Y]; float* oq = (float*)(intptr_t)G[G_OQ]; int* nu = (int*)(intptr_t)G[G_NU];
  float* rec = (float*)(intptr_t)G[G_REC]; int nrec = 0;
  int k = st[0], fl = st[1], pend = st[2], nun = 0;
  for (int l = l0; l < l1; l++) {
    const int64_t* r = T + (size_t)l * T2_LS;
    for (int kind = 0; kind < 2; kind++) {
      const int64_t* h = r + 1 + 5 * kind; float* m = hm[fl]; float* inj = hi[fl];
      if (pend) hpost(x, out[k ^ 1], hi[fl ^ 1], T2_P(1 + 5 * kind), (const uint8_t*)(intptr_t)h[1], (int)h[2], (const uint8_t*)(intptr_t)h[3], (int)h[4], ndi, m, inj);
      else hpre(x, T2_P(1 + 5 * kind), (const uint8_t*)(intptr_t)h[1], (int)h[2], (const uint8_t*)(intptr_t)h[3], (int)h[4], ndi, m, inj);
      fl ^= 1;
      if (rec) { memcpy(rec + (size_t)nrec * 2 * hk, m, sizeof(float) * 2 * hk); nrec++; }
      float* o = out[k]; int rc;
      if (kind == 1) {
        rc = ffn(T2_P(24), (int)r[25], (int)G[G_TOPK], T2_P(26), T2_P(27), T2_P(28), T2_P(29), T2_P(30), (int)G[G_FF], m, o,
                 (int*)(intptr_t)G[G_TOP2], (float*)(intptr_t)G[G_W2], nu);
        if (rc) return -(1000 * l + 10 + (rc < 0 ? -rc : rc) % 10);
        unions[nun++] = *nu;
      } else if (r[0] == 0) {
        rc = gdn(T2_P(11), (int)r[12], T2_P(13), T2_P(14), T2_P(15), T2_P(16), T2_P(17), T2_P(18), T2_P(20), T2_P(21), T2_P(22), T2_P(23),
                 T2_P(19), (int)G[G_NK], (int)G[G_NV], m, o);
        if (rc) return -(1000 * l + 1);
      } else {
        rc = q8(T2_P(11), m, m + hk, y, y + nqkv, (int)r[12], hk); if (rc) return -(1000 * l + 2);
        rc = qsc(T2_P(14), T2_P(15), T2_P(16), T2_P(17), T2_P(18), T2_P(19), T2_P(20), T2_P(21), T2_P(22), T2_P(23), y, y + nqkv, m, hk,
                 (int)G[G_POS], (int)G[G_BUDGET], (const float*)(intptr_t)G[G_TAB], (int)G[G_SPLIT], oq, (float*)(intptr_t)G[G_OB],
                 (float*)(intptr_t)G[G_SCR]);
        if (rc) return -(1000 * l + 3);
        rc = q8(T2_P(13), oq, oq + nhhd, o, o + hk, hk, nhhd); if (rc) return -(1000 * l + 4);
      }
      k ^= 1; pend = 1;
    }
  }
  st[0] = k; st[1] = fl; st[2] = pend; return 0;
}

typedef struct { const __fp16* w; const float* x0; const float* x1; float* y0; float* y1; int n, k; } g16_2;
static void g16_2_job(int u, void* p) {
  g16_2* c = p; int e = u * 16 + 16 < c->n ? u * 16 + 16 : c->n;
  for (int i = u * 16; i < e; i++) { const __fp16* w = c->w + (size_t)i * c->k; c->y0[i] = dot16(w, c->x0, c->k); c->y1[i] = dot16(w, c->x1, c->k); }
}
void pool_gemv16_2(const __fp16* w, const float* x0, const float* x1, float* y0, float* y1, int n, int k) {
  g16_2 c = {w, x0, x1, y0, y1, n, k}; par_for((n + 15) / 16, g16_2_job, &c);
}

// ======== lpx (lpx.c)
// Decode cycle 7 (2026-12-09): lpx -- the host Python left around lpk's trunk2 in C (opt-in flag `lpx`, opt1.py / lpx.py; needs lpk).
//  lpx_pro   the pass's prologue: both verify rows' PLE table ids (qwen4_ref.ple_ids' last row for the histories Lpk.ple2 forms: h0 =
//            hist + [t], h1 = h0[-ctx:] + [d]; int64 multiply-xor wrapping, Python's floor mod), their posix_fadvise (advisory: never a
//            value), and the token embeddings (Q8_0 rows: int8 times the fp16 scale, as gguf_read.q8_rows) tiled to the HC streams.
//  lpx_ple   the PLE layer: the pending block's hc_post (hyper + w * out), Model.ple for both rows (Lpk.ple2's arithmetic: IQ4_NL rows,
//            the key / value products by pool_gemv16_2, grms, the gate, sigmoid, gvn, the conv over [past ; gvn0 ; gvn1], silu), and
//            hyper + po -- every value in numpy's float32 order (pairwise sums as qsc's qs_pw; products and sums two roundings).
//  lpx_epi   the epilogue: the final hc_post, then the output HC's hc_pre for both rows with ONE read of its weights: the runtime's own
//            hc1_norm / hc1_mix (static, this translation unit) on its static buffers a row at a time, the two GEMVs as pool_gemv16_2
//            (each row gemv's dot16), lo as hc_pre writes it -> each row bit-equal to pool.hc_pre (its m; inj is not needed).
// Included after lpk.c in q4_pool.c. Exported test handles: lpx_ids_t, lpx_grms_t.
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF
#pragma GCC push_options
#pragma GCC optimize("fp-contract=off")

#define LX_MAXN 8

// qwen4_ref.ple_ids(M, hist, 1)[0] for a history of T tokens (hist int64 [T]); out [(N - 1) * hpn]
static void lx_ids(const int64_t* hist, int T, int N, int hpn, int64_t eos, const int64_t* mult, const int64_t* voc, const int64_t* off, int64_t* out) {
  int p = T - 1; int64_t pr = -1;
  for (int i = 0; i < p; i++) if (hist[i] == eos) pr = i;                    // prev[p] = max of the EOS positions before p (or -1)
  int64_t start = pr + 1, sh[LX_MAXN];
  for (int s = 0; s < N; s++) { int64_t src = p - s; int v = (p - start >= s) && (src >= 0); sh[s] = v ? hist[src] : eos; }
  int c = 0;
  for (int ng = 2; ng <= N; ng++) {
    uint64_t mx = (uint64_t)sh[0] * (uint64_t)mult[0];
    for (int k = 1; k < ng; k++) mx ^= (uint64_t)sh[k] * (uint64_t)mult[k];
    for (int h = (ng - 2) * hpn; h < (ng - 1) * hpn; h++) {
      int64_t a = (int64_t)mx, q = voc[h], r = a % q; if (r != 0 && ((r < 0) != (q < 0))) r += q; out[c++] = r + off[h];
    }
  }
}
void lpx_ids_t(const int64_t* hist, int T, int N, int hpn, int64_t eos, const int64_t* mult, const int64_t* voc, const int64_t* off, int64_t* out) {
  lx_ids(hist, T, N, hpn, eos, mult, voc, off, out);
}

static inline float lx_sig(float x) { float c = x < -88.0f ? -88.0f : (x > 88.0f ? 88.0f : x); float e = expf(-c); float d = 1.0f + e; return 1.0f / d; }

// qwen4_ref.grms on one stream: y = (x * (1 / sqrt(mean(x * x) + EPS))) * w; sq: n floats of scratch; y may alias x
static void lx_rms1(const float* x, const float* w, float* y, float* sq, int n) {
  for (int i = 0; i < n; i++) sq[i] = x[i] * x[i];
  float s = 0.0f; s += qs_pw(sq, n); float mean = s / (float)n; float dd = mean + (float)1e-6; float r = 1.0f / sqrtf(dd);
  for (int i = 0; i < n; i++) { float a = x[i] * r; y[i] = a * w[i]; }
}
void lpx_grms_t(const float* x, const float* w, float* y, int rows, int hc, int hk) {   // [rows][hc * hk]
  float* sq = malloc(sizeof(float) * hk);
  for (int r = 0; r < rows; r++) for (int s = 0; s < hc; s++) lx_rms1(x + ((size_t)r * hc + s) * hk, w + (size_t)s * hk, y + ((size_t)r * hc + s) * hk, sq, hk);
  free(sq);
}

// ---- prologue
// C [0..]: ids -- ctx, N, hpn, eos; tab -- (pdim, rb); emb -- (K, erb); fd (-1: no prefetch), fbase
int lpx_pro(const int64_t* hist, int ctx, int64_t t, int64_t d, const int64_t* mult, const int64_t* voc, const int64_t* off, int N, int hpn,
            int64_t eos, int64_t* rows, int fd, int64_t fbase, int64_t frb, const uint8_t* emb, int K, int64_t erb, float* hyper, int hc) {
  if (N > LX_MAXN || ctx != N - 1) return -1;
  int64_t h0[LX_MAXN + 1], h1[LX_MAXN + 1]; int nr = (N - 1) * hpn;
  for (int i = 0; i < ctx; i++) h0[i] = hist[i];
  h0[ctx] = t; lx_ids(h0, ctx + 1, N, hpn, eos, mult, voc, off, rows);
  for (int i = 0; i < ctx; i++) h1[i] = h0[i + 1];
  h1[ctx] = d; lx_ids(h1, ctx + 1, N, hpn, eos, mult, voc, off, rows + nr);
#ifdef POSIX_FADV_WILLNEED
  if (fd >= 0) for (int i = 0; i < 2 * nr; i++) posix_fadvise(fd, fbase + rows[i] * frb, frb, POSIX_FADV_WILLNEED);
#endif
  const int64_t tk[2] = {t, d};
  for (int r = 0; r < 2; r++) {
    const uint8_t* b = emb + tk[r] * erb; float* y = hyper + (size_t)r * hc * K;
    for (int j = 0; j < K / 32; j++) {
      __fp16 h; memcpy(&h, b + j * 34, 2); float sc = (float)h; const int8_t* q = (const int8_t*)(b + j * 34 + 2);
      for (int i = 0; i < 32; i++) y[j * 32 + i] = (float)q[i] * sc;
    }
    for (int s = 1; s < hc; s++) memcpy(y + (size_t)s * K, y, sizeof(float) * K);
  }
  return 0;
}

// ---- the PLE layer
static const float LX_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
typedef struct { float* x; const float* w; float* y; float* sq; int hk, hc; } lx_rms_ctx;   // unit u = (row, stream), x / y [rows][hc][hk]
static void lx_rms_job(int u, void* p) { lx_rms_ctx* c = p; size_t o = (size_t)u * c->hk; lx_rms1(c->x + o, c->w + (size_t)(u % c->hc) * c->hk, c->y + o, c->sq + o, c->hk); }
typedef struct { const float* gv; const float* ext; const float* cw; float* hyper; int P, Kk, dil, nd, n; } lx_conv_ctx;
static void lx_conv_job(int u, void* p) {
  lx_conv_ctx* c = p; int r = u / c->n, e0 = (u % c->n) * (c->nd / c->n), e1 = e0 + c->nd / c->n;
  for (int e = e0; e < e1; e++) {
    float cv = 0.0f;
    for (int j = 0; j < c->Kk; j++) { float pr = c->ext[(size_t)(c->P - (c->Kk - 1 - j) * c->dil + r) * c->nd + e] * c->cw[(size_t)e * c->Kk + j]; cv = cv + pr; }
    float sl = cv * lx_sig(cv); float o = c->gv[(size_t)r * c->nd + e] + sl; float* hy = c->hyper + (size_t)r * c->nd + e; *hy = *hy + o;
  }
}
// hyper [2][hc * hk] in place; pout [2][hk] / pinj [2][hc] (NULL: no pending block); rows [2 * nrow] (lpx_pro's); tab IQ4_NL rows of
// pdim values (rb bytes); wk fp16 [hc * hk][ne], wv fp16 [hk][ne] (ne = nrow * pdim); nk / nq / nc [hc * hk]; cw [hc * hk][Kk]; past
// [P][hc * hk]; ext [P + 2][hc * hk] out (past, gvn0, gvn1); scr >= 2 ne + 8 hc hk + 2 hk floats; hs = float32(hk ** -0.5)
int lpx_ple(float* hyper, const float* pout, const float* pinj, const int64_t* rows, int nrow, const uint8_t* tab, int pdim, int64_t rb,
            const __fp16* wk, const __fp16* wv, const float* nk, const float* nq, const float* nc, const float* cw, int Kk, int dil,
            const float* past, int P, float* ext, float* scr, int hc, int hk, float hs) {
  const int nd = hc * hk, ne = nrow * pdim;
  if (hc > LX_MAXN) return -2;
  if (P != (Kk - 1) * dil || pdim % 32) return -1;
  if (pout) for (int r = 0; r < 2; r++) for (int s = 0; s < hc; s++) {
    float w = pinj[r * hc + s]; const float* o = pout + (size_t)r * hk; float* x = hyper + (size_t)r * nd + (size_t)s * hk;
    for (int i = 0; i < hk; i++) { float pr = w * o[i]; x[i] = x[i] + pr; }
  }
  float* e = scr; float* kr = e + 2 * ne; float* qr = kr + 2 * nd; float* gv = qr + 2 * nd; float* vr = gv + 2 * nd; float* sq = vr + 2 * hk;
  for (int r = 0; r < 2; r++) for (int j = 0; j < nrow; j++) {
    const uint8_t* b = tab + rows[r * nrow + j] * rb; float* y = e + (size_t)r * ne + (size_t)j * pdim;
    for (int k = 0; k < pdim / 32; k++) {
      __fp16 h; memcpy(&h, b + k * 18, 2); float sc = (float)h; const uint8_t* q = b + k * 18 + 2;
      for (int i = 0; i < 16; i++) { y[k * 32 + i] = sc * LX_IQ4NL[q[i] & 15]; y[k * 32 + 16 + i] = sc * LX_IQ4NL[q[i] >> 4]; }
    }
  }
  pool_gemv16_2(wk, e, e + ne, kr, kr + nd, nd, ne);
  lx_rms_ctx ck = {kr, nk, kr, sq, hk, hc}; par_for(2 * hc, lx_rms_job, &ck);        // key = grms(kr) in place
  pool_gemv16_2(wv, e, e + ne, vr, vr + hk, hk, ne);
  lx_rms_ctx cq = {hyper, nq, qr, sq, hk, hc}; par_for(2 * hc, lx_rms_job, &cq);     // qry = grms(hyper)
  float sg[2 * LX_MAXN];
  for (int u = 0; u < 2 * hc; u++) {
    float* pk = kr + (size_t)u * hk; const float* pq = qr + (size_t)u * hk; float* pp = sq + (size_t)u * hk;
    for (int i = 0; i < hk; i++) pp[i] = pk[i] * pq[i];
    float g = 0.0f; g += qs_pw(pp, hk); g = g * hs;
    float a = fabsf(g), mx = (a != a) ? a : (a > (float)1e-6 ? a : (float)1e-6), sgn = g > 0 ? 1.0f : (g < 0 ? -1.0f : (g == 0 ? 0.0f : g));
    float gt = sqrtf(mx) * sgn; sg[u] = lx_sig(gt);
  }
  for (int r = 0; r < 2; r++) for (int s = 0; s < hc; s++) { float w = sg[r * hc + s]; float* y = gv + (size_t)r * nd + (size_t)s * hk; const float* v = vr + (size_t)r * hk; for (int i = 0; i < hk; i++) y[i] = w * v[i]; }
  memcpy(ext, past, sizeof(float) * (size_t)P * nd);
  lx_rms_ctx cg = {gv, nc, ext + (size_t)P * nd, sq, hk, hc}; par_for(2 * hc, lx_rms_job, &cg);   // gvn -> ext rows P, P + 1
  lx_conv_ctx cc = {gv, ext, cw, hyper, P, Kk, dil, nd, 16}; par_for(2 * 16, lx_conv_job, &cc);  // out = gv + silu(conv); hyper += out
  return 0;
}

// ---- the epilogue
// hyper [2][D] in place (+ the pending block); xf [2][H] out: each row = pool.hc_pre(hyper[r], nw, wdi, wup)[0]; scr >= 2 D + 2 (ndi + LR) + 2 D
int lpx_epi(float* hyper, const float* pout, const float* pinj, const float* nw, const __fp16* wdi, const __fp16* wup, int ndi, float* xf, float* scr) {
  if (ndi < LR || ndi > LR + HC) return -1;
  if (pout) for (int r = 0; r < 2; r++) for (int s = 0; s < HC; s++) {
    float w = pinj[r * HC + s]; const float* o = pout + (size_t)r * H; float* x = hyper + (size_t)r * D + (size_t)s * H;
    for (int i = 0; i < H; i++) { float pr = w * o[i]; x[i] = x[i] + pr; }
  }
  float* hn = scr; float* di = hn + 2 * D; float* lo = di + 2 * (ndi + LR); float* g = lo + 2 * LR;
  for (int r = 0; r < 2; r++) { hc1_ctx c = {hyper + (size_t)r * D, nw, xf + (size_t)r * H}; par_for(HC, hc1_norm, &c); memcpy(hn + (size_t)r * D, hc_hn, sizeof(float) * D); }
  pool_gemv16_2(wdi, hn, hn + D, di, di + ndi, ndi, D);
  for (int r = 0; r < 2; r++) for (int i = 0; i < LR; i++) { float v = di[r * ndi + i] / HC; lo[r * LR + i] = v / (1.0f + expf(-v)); }
  pool_gemv16_2(wup, lo, lo + LR, g, g + D, D, LR);
  for (int r = 0; r < 2; r++) {
    hc1_ctx c = {hyper + (size_t)r * D, nw, xf + (size_t)r * H};
    memcpy(hc_hn, hn + (size_t)r * D, sizeof(float) * D); memcpy(hc_g, g + (size_t)r * D, sizeof(float) * D); par_for(H / 128, hc1_mix, &c);
  }
  return 0;
}
#pragma GCC pop_options

// ======== d4 (q4d.c)
// Decode cycle 16 (scratch): the split 4-bit draft head's pool side, for the A/B's pool library (#included after the runtime's
// q4_pool.c by d4/q4_pool.c). Copied from spec/hsel.c (cycles 10-15) with a d4_ prefix (no clash with the other scratch files):
// d4_q4_top2: the fused exact top-2 (value desc, row asc) of a q4m shard's rows -- prep_act4m + q4m_group (the runtime's own) + per-unit
// top-k + quickselect; d4_rescore: candidate rows' Q8_0 values from the row-major GGUF head (head_q8's arithmetic: pack4 + dot8q8).
typedef struct { float v; int i; } d4_kv;
static inline int d4_before(d4_kv a, d4_kv b) { return a.v > b.v || (a.v == b.v && a.i < b.i); }
static void d4_select(d4_kv* a, int n, int k) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    d4_kv piv = a[lo + (hi - lo) / 2]; int i = lo, j = hi;
    while (i <= j) { while (d4_before(a[i], piv)) i++; while (d4_before(piv, a[j])) j--; if (i <= j) { d4_kv t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
    if (k - 1 <= j) hi = j; else if (k - 1 >= i) lo = i; else break;
  }
}
static int d4_icmp(const void* a, const void* b) { int x = *(const int*)a, y = *(const int*)b; return (x > y) - (x < y); }
#define D4U 8
static a4m_t d4_x[H / 32];
typedef struct { const uint8_t* s; int ng, nsl, V, k; d4_kv* top; } d4_ctx;
static void d4_job(int c, void* p) {
  d4_ctx* x = p; float y[48 * D4U];
  for (int gi = c * D4U, j = 0; gi < c * D4U + D4U && gi < x->ng; gi++, j++) {
    const int nc = x->V - 48 * gi < 48 ? x->V - 48 * gi : 48; q4m_group(x->s + (size_t)gi * x->nsl * Q4MSL, x->nsl, d4_x, y + 48 * j, nc);
  }
  const int r0 = 48 * D4U * c, n = (x->V - r0) < 48 * D4U ? x->V - r0 : 48 * D4U; d4_kv* t = x->top + (size_t)x->k * c; int m = 0;
  for (int i = 0; i < n; i++) {
    d4_kv e = {y[i], r0 + i};
    if (m < x->k) { int j = m++; while (j > 0 && d4_before(e, t[j - 1])) { t[j] = t[j - 1]; j--; } t[j] = e; }
    else if (d4_before(e, t[m - 1])) { int j = m - 1; while (j > 0 && d4_before(e, t[j - 1])) { t[j] = t[j - 1]; j--; } t[j] = e; }
  }
  for (; m < x->k; m++) { t[m].v = -INFINITY; t[m].i = 0x7fffffff; }
}
static d4_kv* d4_topbuf; static int d4_cap;
int d4_q4_top(const uint8_t* s, int V, int K, const float* x, int k, int* cand) {   // rows local to s; cand ascending [k]
  const int ng = (V + 47) / 48, nu = (ng + D4U - 1) / D4U; if (k < 1 || k > 48 * D4U || K % 128 || K > H) return -1;
  if (d4_cap < nu * k) { free(d4_topbuf); d4_topbuf = malloc(sizeof(d4_kv) * nu * k); d4_cap = nu * k; }
  prep_act4m(x, K, d4_x); d4_ctx c = {s, ng, K / 128, V, k, d4_topbuf}; par_for(nu, d4_job, &c);
  d4_select(d4_topbuf, nu * k, k); for (int j = 0; j < k; j++) cand[j] = d4_topbuf[j].i; qsort(cand, k, sizeof(int), d4_icmp); return 0;
}
typedef struct { const uint8_t* W; size_t rs; int nb; const int* cand; int k; float* val; } d4_rs;
static ablk_t d4_hx[H / 32] __attribute__((aligned(64)));
static void d4_pack4(const uint8_t* const r[4], int nb, uint8_t* dst) {
  for (int b = 0; b < nb; b++) {
    uint8_t* o = dst + (size_t)b * Q8REC;
    for (int i = 0; i < 4; i++) { const uint8_t* blk = r[i] + (size_t)b * 34; memcpy(o + 2 * i, blk, 2); const int p = i / 2, half = i % 2;
      for (int t = 0; t < 4; t++) memcpy(o + 8 + 64 * p + 16 * t + 8 * half, blk + 2 + 8 * t, 8); }
  }
}
static void d4_rs_job(int c, void* p) {
  d4_rs* x = p; uint8_t rec[2 * (H / 32) * Q8REC] __attribute__((aligned(64)));
  for (int u = c * 8; u < c * 8 + 8 && 8 * u < x->k; u++) {
    const int* ci = x->cand + 8 * u; const uint8_t* r0[4] = {x->W + x->rs * ci[0], x->W + x->rs * ci[1], x->W + x->rs * ci[2], x->W + x->rs * ci[3]};
    const uint8_t* r1[4] = {x->W + x->rs * ci[4], x->W + x->rs * ci[5], x->W + x->rs * ci[6], x->W + x->rs * ci[7]};
    d4_pack4(r0, x->nb, rec); d4_pack4(r1, x->nb, rec + (size_t)x->nb * Q8REC); dot8q8(rec, rec + (size_t)x->nb * Q8REC, x->nb, d4_hx, x->val + 8 * u);
  }
}
int d4_rescore(const uint8_t* W, int K, const float* xf, const int* cand, int k, float* val) {   // k % 8 == 0
  if (k % 8 || K != H) return -1;
  prep_act(xf, K, d4_hx); d4_rs c = {W, (size_t)K / 32 * 34, K / 32, cand, k, val}; par_for((k / 8 + 7) / 8, d4_rs_job, &c); return 0;
}
// d4_gather (smoke 3: a RAM copy of the GGUF head rows does not fit the decode's ~2.3 GB headroom; read through the GGUF mmap they cost
// 8.5 ms a draft): candidate rows from the runtime's own NPU head stream m.head_all (q8f, NS 3, KS 32: 48-row groups, 16 K-slices of
// [codes u = q + 128: [s 3][c 32][a 4][b 4][e 4] B | fp16 d: [s 3][blk 4][col 16]], row = 16 s + 4 a + b, k = 128 sl + 4 c + e) back to
// GGUF Q8_0 rows (34 B blocks: d, q[32]) -- the same int8 codes and fp16 scales, so d4_rescore's values are unchanged. No extra memory.
#define D4F_PAN (3 * 32 * 64)
#define D4F_SL (D4F_PAN + 3 * 4 * 32)
typedef struct { const uint8_t* hs; const int* rows; int nsl; uint8_t* out; const uint8_t* rec; int hn0; } d4g_ctx;   // (rec: cycle 16b)
static void d4_gather_job(int c, void* p) {
  const d4g_ctx* x = p; const int r = x->rows[c], g = r / 48, rr = r % 48, s = rr / 16, col = rr % 16, a = col / 4, b = col % 4;
  uint8_t* o = x->out + (size_t)c * x->nsl * 4 * 34;
  if (x->rec && r >= x->hn0) {                     // (16b) rows [hn0, V): the pool's verify-head records (q8_pack_raw's layout, inverted)
    const int nb = x->nsl * 4, lr = r - x->hn0, i = lr % 4, pp = i / 2, half = i % 2;
    for (int bb = 0; bb < nb; bb++) { const uint8_t* R = x->rec + ((size_t)(lr / 4) * nb + bb) * Q8REC; uint8_t* ob = o + (size_t)bb * 34;
      memcpy(ob, R + 2 * i, 2); for (int t = 0; t < 4; t++) memcpy(ob + 2 + 8 * t, R + 8 + 64 * pp + 16 * t + 8 * half, 8); }
    return;
  }
  const uint8_t* G = x->hs + (size_t)g * x->nsl * D4F_SL;
  for (int sl = 0; sl < x->nsl; sl++) {
    const uint8_t *P = G + (size_t)sl * D4F_SL, *S = P + D4F_PAN;
    for (int blk = 0; blk < 4; blk++) {
      uint8_t* ob = o + (size_t)(sl * 4 + blk) * 34; memcpy(ob, S + ((s * 4 + blk) * 16 + col) * 2, 2);
      for (int cc = 0; cc < 8; cc++) { uint32_t w = *(const volatile uint32_t*)(P + (((s * 32 + blk * 8 + cc) * 4 + a) * 4 + b) * 4) ^ 0x80808080u; memcpy(ob + 2 + 4 * cc, &w, 4); }   // (one 4 B load: the buffer may map uncached)
    }
  }
}
int d4_gather(const uint8_t* hs, int K, const int* rows, int n, uint8_t* out) {   // out [n][K / 32 * 34]
  if (K % 128 || K > H) return -1;
  d4g_ctx c = {hs, rows, K / 128, out, NULL, 0}; par_for(n, d4_gather_job, &c); return 0;
}
// (16b, D4_TRIM) the NPU head stream trimmed to rows [0, hn0) (its rows [hn0, V) are never read in split mode): rows < hn0 from hs,
// rows >= hn0 from the pool's verify-head records m.hrec ([n8 / 4][K / 32][Q8REC], local row r - hn0) -- the same GGUF bytes either way
int d4_gather2(const uint8_t* hs, int hn0, const uint8_t* rec, int K, const int* rows, int n, uint8_t* out) {
  if (K % 128 || K > H || hn0 % 48) return -1;
  d4g_ctx c = {hs, rows, K / 128, out, rec, hn0}; par_for(n, d4_gather_job, &c); return 0;
}

// ======== q8f2 (q8f2.c)
// Decode cycle 16d (scratch, the harness ported to the dedup runtime, QWEN4_Q8F): the verify pass's 2-row kernels on the NPU's own q8f
// streams in place -- #included after spec2.c (the record versions, unchanged). Each takes the SAME arguments as its record twin, with a
// pointer to a q8f descriptor (int64 [p0, n0, p1, n, k, g0]: the runtime's q4_pool.Q8F) where the twin takes Q8_0 records, so the harness's
// pointer tables (glue4, lpk's trunk2) only swap addresses. Exact per row by construction: every unit runs the runtime's own q8f_rows
// (q8f_gemv's / head_q8f's inner kernel) once per row on the same group, the stream read once from DRAM for both rows; the jobs around
// them (gdn's conv / rule / norm, the routing, the experts) are spec2.c's 2-row code verbatim.
typedef struct { int64_t p0, n0, p1, n, k, g0; } q8fd_t;
typedef struct { qg_ctx c; const a4m_t* A[R2]; float* y[R2]; } qf2_ctx;
static void qf2_job(int u, void* p) {                    // qf_job's geometry, q8f_rows once per row
  qf2_ctx* x = p; const qg_ctx* c = &x->c;
  const int nsl = c->k / 128, g0n = (c->n0 + 47) / 48; const size_t gs = (size_t)nsl * Q8FSL;
  int ga = c->strips ? u / 3 : u * c->upu, gb = c->strips ? ga + 1 : ga + c->upu;
  for (int g = ga; g < gb && g < c->ng; g++) {
    const uint8_t* w; int r0, rows;
    if (g < g0n) { w = c->w + (size_t)g * gs; r0 = 48 * g; rows = c->n0 - r0; }
    else { const int h = g - g0n; w = c->w1 + (size_t)h * gs; r0 = c->n0 + 48 * h; rows = c->n - r0; }
    if (rows > 48) rows = 48;
    int s0 = 0, s1 = (rows + 15) / 16;
    if (c->strips) { s0 = u % 3; if (s0 >= s1) continue; s1 = s0 + 1; }
    const int nr = (rows < 16 * s1 ? rows : 16 * s1) - 16 * s0;
    for (int r = 0; r < R2; r++) q8f_rows(w, nsl, x->A[r], x->y[r] + r0 + 16 * s0, s0, s1, nr);
  }
}
static int qf2_ctx_(qf2_ctx* x, const uint8_t* w, int n0, const uint8_t* w1, int n, int k, const a4m_t* A0, const a4m_t* A1, float* y0, float* y1) {
  const int nu = qf_ctx(&x->c, w, n0, w1, n, k, A0, y0); x->A[0] = A0; x->A[1] = A1; x->y[0] = y0; x->y[1] = y1; return nu;
}
#define QFD(P) ((const q8fd_t*)(P))
#define QP0(D) ((const uint8_t*)(intptr_t)(D)->p0)
#define QP1(D) ((const uint8_t*)(intptr_t)(D)->p1)

// y_r = W x_r: q8_gemv2's arguments, rec -> a descriptor (n, k checked against it)
static a4m_t f2q_A[R2][16384 / 32];
int q8_gemv2f(const uint8_t* rec, const float* x0, const float* x1, float* y0, float* y1, int n, int k) {
  const q8fd_t* d = QFD(rec); if (k > 16384 || k % 128 || d->n != n || d->k != k || n < d->n0 || (n > d->n0 && !d->p1)) return -1;
  prep_act4m(x0, k, f2q_A[0]); prep_act4m(x1, k, f2q_A[1]);
  qf2_ctx c; const int nu = qf2_ctx_(&c, QP0(d), d->n0, QP1(d), n, k, f2q_A[0], f2q_A[1], y0, y1); par_for(nu, qf2_job, &c); return 0;
}

// gdn_dec2's arguments, win / wout -> descriptors (the in projection: qkv stream n0 rows + z stream; out: H rows over NV 128)
static a4m_t g2_A4[R2][H / 32], g2_B4[R2][16384 / 32];
int gdn_dec2f(const uint8_t* win, int nin, const float* wab, const float* cw, const float* A, const float* dt, const float* nw, const int* kh,
              float* ring, float* ring1, float* S, float* S1, const uint8_t* wout, int NK, int NV, const float* m, float* out) {
  const int VD = NV * 128, C = nin - VD; const q8fd_t *di = QFD(win), *dq = QFD(wout);
  if (nin > 16384 || C < 2 * NK * 128 || NK > 64 || NV > 128 || 2 * NV > 256 || di->n != nin || di->k != H || dq->n != H || dq->k != VD) return -1;
  prep_act4m(m, H, g2_A4[0]); prep_act4m(m + H, H, g2_A4[1]);
  qf2_ctx in; const int nu = qf2_ctx_(&in, QP0(di), di->n0, QP1(di), nin, H, g2_A4[0], g2_A4[1], g2_y[0], g2_y[1]); gm32_ctx abc = {wab, m, g2_ab, 2, 2 * NV, H};
  par_for2(nu, qf2_job, &in, (2 * NV + 7) / 8, gm32_job, &abc);
  memcpy(g2_ext, ring, sizeof(float) * 3 * C); memcpy(g2_ext + 3 * C, g2_y[0], sizeof(float) * C); memcpy(g2_ext + 4 * C, g2_y[1], sizeof(float) * C);
  memcpy(ring1, g2_ext + C, sizeof(float) * 3 * C); memcpy(ring, g2_ext + 2 * C, sizeof(float) * 3 * C);
  gp_ctx gp = {g2_ext, cw, g2_ab, A, dt, g2_q, g2_k, g2_v, g2_beta, g2_dec, C, NK, NV}; par_for(2, gp_job, &gp);
  gdn2_ctx gc = {{g2_q, g2_k, g2_v, g2_beta, g2_dec, kh, S, g2_o, 1, NV, NK},
                 {g2_q + NK * 128, g2_k + NK * 128, g2_v + NV * 128, g2_beta + NV, g2_dec + NV, kh, S, g2_o + VD, 1, NV, NK}, S1};
  par_for(NV, gdn2_job, &gc);
  memcpy(g2_z, g2_y[0] + C, sizeof(float) * VD); memcpy(g2_z + VD, g2_y[1] + C, sizeof(float) * VD);
  gn_ctx gn = {g2_o, g2_z, nw, NV}; par_for(2 * NV, gn_job, &gn);
  prep_act4m(g2_o, VD, g2_B4[0]); prep_act4m(g2_o + VD, VD, g2_B4[1]);
  qf2_ctx oc; const int no = qf2_ctx_(&oc, QP0(dq), dq->n0, QP1(dq), H, VD, g2_B4[0], g2_B4[1], out, out + H); par_for(no, qf2_job, &oc);
  return 0;
}

// ffn_q4m2's arguments, sgu / sdn -> descriptors (gate stream ff rows + up stream: 2 ff rows over H; down: H rows over ff)
static a4m_t f2_sxB4[R2][MFF / 32];
int ffn_q4m2f(const float* rw, int ne_all, int topk, const uint8_t* base, const int64_t* off, const int64_t* st, const uint8_t* sgu, const uint8_t* sdn,
              int ff, const float* x, float* out, int* top, float* w, int* nunion) {
  const q8fd_t *dg = QFD(sgu), *dd = QFD(sdn);
  if (ne_all > 512 || topk < 1 || topk > MXE - 1 || ff > MFF || ff % 128 || dg->n != 2 * ff || dg->n0 != ff || dg->k != H || dd->n != H || dd->k != ff) return -1;
  for (int r = 0; r < R2; r++) prep_act4m(x + (size_t)r * H, H, f2_A[r]);   // (the experts' and, as ffn_q4m_'s f8 path, the shared expert's)
  rt2_ctx rc = {{{rw, x, f2_logit[0], ne_all + 1}, {rw, x + H, f2_logit[1], ne_all + 1}}, (ne_all + 1 + 7) / 8};
  qf2_ctx sg; const int nus = qf2_ctx_(&sg, QP0(dg), ff, QP1(dg), 2 * ff, H, f2_A[0], f2_A[1], f2_sxgu[0], f2_sxgu[1]);
  par_for2(R2 * rc.nu, rt2_job, &rc, nus, qf2_job, &sg);
  u_n = 0;
  for (int r = 0; r < R2; r++) {           // ffn_q4m's routing, verbatim, a row at a time (spec2.c's)
    const float* lg = f2_logit[r]; float mx = lg[0]; for (int i = 1; i < ne_all; i++) if (lg[i] > mx) mx = lg[i];
    static float pr[512]; float s = 0; for (int i = 0; i < ne_all; i++) { pr[i] = expf(lg[i] - mx); s += pr[i]; }
    for (int i = 0; i < ne_all; i++) pr[i] /= s;
    float sw = 0; int* tp = f2_top[r];
    for (int t = 0; t < topk; t++) { int b = -1; for (int i = 0; i < ne_all; i++) { int used = 0; for (int q = 0; q < t; q++) used |= tp[q] == i; if (!used && (b < 0 || pr[i] > pr[b])) b = i; } tp[t] = b; sw += pr[b]; }
    for (int t = 0; t < topk; t++) {
      f2_w[r][t] = pr[tp[t]] / sw; int e = 0; while (e < u_n && u_g[e] != base + off[0] + (int64_t)tp[t] * st[0]) e++;
      if (e == u_n) { u_g[e] = base + off[0] + (int64_t)tp[t] * st[0]; u_u[e] = base + off[1] + (int64_t)tp[t] * st[1]; u_d[e] = base + off[2] + (int64_t)tp[t] * st[2]; u_slot[e][0] = u_slot[e][1] = -1; u_n++; }
      u_slot[e][r] = t;
    }
    f2_sg[r] = 1.0f / (1.0f + expf(-lg[ne_all]));
  }
  f2_ctx c = {ff, (ff + 47) / 48, (H + 47) / 48, topk};
  par_for(u_n * 2 * c.ngu, f2_gu_job, &c);
  for (int r = 0; r < R2; r++) {
    for (int i = 0; i < ff; i++) { const float g = f2_sxgu[r][i]; f2_sxh[r][i] = g / (1.0f + expf(-g)) * f2_sxgu[r][ff + i]; }
    prep_act4m(f2_sxh[r], ff, f2_sxB4[r]);
  }
  par_for(R2 * topk, f2_act, &c);
  qf2_ctx sd; const int nud = qf2_ctx_(&sd, QP0(dd), H, 0, H, ff, f2_sxB4[0], f2_sxB4[1], f2_shd[0], f2_shd[1]);
  par_for2(u_n * ((c.ngd + 1) / 2), f2_dn_job, &c, nud, qf2_job, &sd);
  f2_out = out; f2_k = topk; par_for(R2 * (H / 128), f2_comb, 0);
  if (top) for (int r = 0; r < R2; r++) memcpy(top + r * topk, f2_top[r], sizeof(int) * topk);
  if (w) for (int r = 0; r < R2; r++) memcpy(w + r * topk, f2_w[r], sizeof(float) * topk);
  if (nunion) *nunion = u_n;
  return 0;
}

// head_q8_2's arguments, rec -> a descriptor (the head stream, its pool share from group g0; nrows unused): head_q8f's chunks, tie order
// and reduction a row at a time -> each row's (index from group g0's first row, value) = head_q8f's on that row
static a4m_t hf2_A[R2][H / 32]; static float hf2_v[R2][HQMAX]; static int hf2_i[R2][HQMAX];
static void hf2_job(int c_, void* p) {
  hf_ctx* x = p; const size_t gs = (size_t)x->nsl * Q8FSL; const int a = c_ * HFCH, e = a + HFCH < x->ng ? a + HFCH : x->ng; float o[48];
  float bv[R2]; int bi[R2]; for (int r = 0; r < R2; r++) { bv[r] = -INFINITY; bi[r] = -1; }
  for (int g = a; g < e; g++)
    for (int r = 0; r < R2; r++) { q8f_rows(x->w + (size_t)g * gs, x->nsl, hf2_A[r], o, 0, 3, 48);
      for (int j = 0; j < 48; j++) if (o[j] > bv[r] && 48 * g + j < x->nreal) { bv[r] = o[j]; bi[r] = 48 * g + j; } }
  for (int r = 0; r < R2; r++) { hf2_v[r][c_] = bv[r]; hf2_i[r][c_] = bi[r]; }
}
int head_q8_2f(const uint8_t* rec, int nrows, int nreal, int K, const float* x, int* idx, float* val) {
  (void)nrows; const q8fd_t* d = QFD(rec); const int ng = (int)((d->n + 47) / 48 - d->g0), nch = (ng + HFCH - 1) / HFCH;
  if (nch > HQMAX || K > H || K % 128 || d->k != K) return -1;
  prep_act4m(x, K, hf2_A[0]); prep_act4m(x + K, K, hf2_A[1]);
  hf_ctx c = {QP0(d) + (size_t)d->g0 * (K / 128) * Q8FSL, ng, nreal, K / 128}; par_for(nch, hf2_job, &c);
  for (int r = 0; r < R2; r++) { float bv = -INFINITY; int bi = -1; for (int i = 0; i < nch; i++) if (hf2_v[r][i] > bv) { bv = hf2_v[r][i]; bi = hf2_i[r][i]; } val[r] = bv; idx[r] = bi; }
  return 0;
}
