// Qwen4's hyper-connection modules on the CPU pool (the A720s, CPUs 6-11 by default): fp16 weights, fp32 NEON sums.
//   hc_pre(x, nw, Wdi, Wup, ndi, m, inj): hn = per-stream RMSNorm(x) * nw (4 streams of 2048); di = Wdi hn (ndi rows: 256 down, then
//   the 4 inject rows when ndi = 260); g = sigmoid(Wup silu(di[:256] / 4)); m = the stream mean of g * hn; inj = 2 sigmoid(di[256:] / 4)
//   (ndi = 256: the final mixer, no inject). As qwen4_ref.hc_pre / hc_final.
// A persistent pool: the caller and NT-1 workers share each GEMV's rows (chunks of 16 through an atomic counter); idle workers spin
// briefly, then sleep 20 us at a time (no core held while the NPU runs).
#define _GNU_SOURCE
#include <arm_neon.h>
#include <stdlib.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <time.h>

#define HC 4
// The pool's work units (ACCEPT 2026-12-11: 128 KB Q8 units, 4 / 8 q4m groups a gate|up / down unit, was 32 KB / 1 / 2): each core's
// prefetcher overshoots ~6 KB past a unit's end, refilled by the next core -- bigger units, fewer overshoots. Plain decode 12/12 pairs
// faster, mean +1.89 % (gate2 / explain, 6 ABBA pairs each), ids equal in all 24 runs (prior development §5).
// The same rows, the same sums: only how the rows are split into jobs.
#define QG_UNIT 131072
#define QGG 4
#define QGD 8
#define H 2048
#define D (HC * H)
#define LR 256
#define MAXT 12

static int NT = 1; static pthread_t th[MAXT]; static int cpus_[MAXT];
static atomic_int gen_, done_, next_; static volatile int stop_; static volatile int spin_max_ = 20000;   // yields before an idle worker naps
static const float* job_x; static const __fp16* job_w; static float* job_y; static int job_n, job_k;

static inline float dot16(const __fp16* w, const float* x, int k) {
  float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
  for (int i = 0; i < k; i += 16) {
    float16x8_t w0 = vld1q_f16(w + i), w1 = vld1q_f16(w + i + 8);
    a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(w0)), vld1q_f32(x + i));
    a1 = vfmaq_f32(a1, vcvt_high_f32_f16(w0), vld1q_f32(x + i + 4));
    a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(w1)), vld1q_f32(x + i + 8));
    a3 = vfmaq_f32(a3, vcvt_high_f32_f16(w1), vld1q_f32(x + i + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}

static void pf_rows(void); static volatile int job_is_pf;
typedef void (*job_fn)(int i, void* ctx);
static void par_for(int n, job_fn fn, void* ctx);
static void rows(void) {
  int r;
  while ((r = atomic_fetch_add(&next_, 16)) < job_n) { int e = r + 16 < job_n ? r + 16 : job_n; for (int i = r; i < e; i++) job_y[i] = dot16(job_w + (size_t)i * job_k, job_x, job_k); }
}

static void* worker(void* a) {
  int id = (int)(long)a;
#ifdef __linux__
  cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus_[id], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s);
#endif
  int seen = atomic_load(&gen_); struct timespec nap = {0, 20000};
  for (;;) {
    int spins = 0;
    while (atomic_load(&gen_) == seen) { if (stop_) return 0; if (++spins < spin_max_) __asm__ volatile("yield"); else nanosleep(&nap, 0); }
    seen = atomic_load(&gen_); if (job_is_pf) pf_rows(); else rows(); atomic_fetch_add(&done_, 1);
  }
}

static void gemv(const __fp16* w, const float* x, float* y, int n, int k) {   // y [n] = W [n][k] x [k]; k a multiple of 16
  job_w = w; job_x = x; job_y = y; job_n = n; job_k = k; atomic_store(&next_, 0); atomic_store(&done_, 0); atomic_fetch_add(&gen_, 1);
  rows(); while (atomic_load(&done_) < NT - 1) __asm__ volatile("yield");
}

int pool_init(int nt, const int* cpus) {
  if (nt < 1 || nt > MAXT) return -1; NT = nt; stop_ = 0;
  for (int i = 1; i < nt; i++) { cpus_[i] = cpus[i]; if (pthread_create(&th[i], 0, worker, (void*)(long)i)) return -2; }
  return 0;
}

void pool_spin(int n) { spin_max_ = n; }   // (QWEN4_POOL_SPIN)
void pool_stop(void) { stop_ = 1; for (int i = 1; i < NT; i++) pthread_join(th[i], 0); NT = 1; }

static inline float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }

// (the elementwise parts on the pool too: a stream's norm a unit, the mixing in units of 128 columns -- serial they were a third of a block)
static float hc_hn[D] __attribute__((aligned(64))), hc_g[D] __attribute__((aligned(64)));
typedef struct { const float* x; const float* nw; float* m; } hc1_ctx;
static void hc1_norm(int s, void* p) {
  hc1_ctx* c = p; const float* xs = c->x + s * H; float32x4_t a = vdupq_n_f32(0);
  for (int i = 0; i < H; i += 4) { float32x4_t v = vld1q_f32(xs + i); a = vfmaq_f32(a, v, v); }
  float iv = 1.0f / sqrtf(vaddvq_f32(a) / H + 1e-6f); for (int i = 0; i < H; i++) hc_hn[s * H + i] = xs[i] * iv * c->nw[s * H + i];
}
static void hc1_mix(int u, void* p) {
  hc1_ctx* c = p;
  for (int i = u * 128; i < u * 128 + 128; i++) { float a = 0; for (int s = 0; s < HC; s++) a += sigm(hc_g[s * H + i]) * hc_hn[s * H + i]; c->m[i] = a / HC; }
}
void hc_pre(const float* x, const float* nw, const __fp16* wdi, const __fp16* wup, int ndi, float* m, float* inj) {
  static float di[LR + HC] __attribute__((aligned(64))), lo[LR] __attribute__((aligned(64)));
  hc1_ctx c = {x, nw, m};
  par_for(HC, hc1_norm, &c);
  gemv(wdi, hc_hn, di, ndi, D);
  for (int i = 0; i < LR; i++) { float v = di[i] / HC; lo[i] = v / (1.0f + expf(-v)); }
  gemv(wup, lo, hc_g, D, LR);
  par_for(H / 128, hc1_mix, &c);
  if (inj) for (int s = 0; s < ndi - LR; s++) inj[s] = 2.0f * sigm(di[LR + s] / HC);
}

// y [n] = W [n][k] x (fp16 weights, k a multiple of 16) on the pool: the MTP's eh_proj
void pool_gemv16(const __fp16* w, const float* x, float* y, int n, int k) { gemv(w, x, y, n, k); }

// ---- QSA (sparse attention) on the pool: a generic parallel-for, the indexer's scores + top-k, the attention over selected rows
static job_fn pf_fn; static void* pf_ctx; static int pf_n; static atomic_int pf_next;
static void pf_rows(void) { int i; while ((i = atomic_fetch_add(&pf_next, 1)) < pf_n) pf_fn(i, pf_ctx); }
static void par_for(int n, job_fn fn, void* ctx) {
  pf_fn = fn; pf_ctx = ctx; pf_n = n; atomic_store(&pf_next, 0); job_is_pf = 1;
  job_n = 0; atomic_store(&next_, 0); atomic_store(&done_, 0); atomic_fetch_add(&gen_, 1);
  pf_rows(); while (atomic_load(&done_) < NT - 1) __asm__ volatile("yield");
  job_is_pf = 0;
}

// the indexer: sc[g] = sum_h relu(q_h . kg[g]) / sqrt(128) over ng pooled keys (fp32 [ng][128]), q [4][128]
typedef struct { const float* q; const float* kg; float* sc; int ng; } idx_ctx;
static void idx_job(int c, void* p) {
  idx_ctx* x = p; int g0 = c * 256, g1 = g0 + 256 < x->ng ? g0 + 256 : x->ng;
  for (int g = g0; g < g1; g++) {
    const float* k = x->kg + (size_t)g * 128; float s = 0;
    for (int h = 0; h < 4; h++) {
      const float* q = x->q + h * 128; float32x4_t a = vdupq_n_f32(0);
      for (int i = 0; i < 128; i += 4) a = vfmaq_f32(a, vld1q_f32(q + i), vld1q_f32(k + i));
      float d = vaddvq_f32(a); s += d > 0 ? d : 0;
    }
    x->sc[g] = s * 0.08838834764831845f;
  }
}
void qsa_scores(const float* q, const float* kg, float* sc, int ng) { idx_ctx x = {q, kg, sc, ng}; par_for((ng + 255) / 256, idx_job, &x); }

// the attention of 16 q heads (GQA: head h reads kv head h / 8) over the rows `sel` [nsel] of a fp16 cache K / V [T][2][256]:
// o [16][256] = softmax(q_h . K_r / 16) V_r. q already normed and rotated.
typedef struct { const float* q; const __fp16* K; const __fp16* V; const int* sel; int nsel; float* o; float* scr; } att_ctx;
static void att_job(int h, void* p) {
  att_ctx* x = p; const float* q = x->q + h * 256; int kh = h / 8; float* s = x->scr + (size_t)h * x->nsel; float mx = -1e30f;
  for (int j = 0; j < x->nsel; j++) {
    const __fp16* k = x->K + ((size_t)x->sel[j] * 2 + kh) * 256; float32x4_t a = vdupq_n_f32(0);
    for (int i = 0; i < 256; i += 8) { float16x8_t kv = vld1q_f16(k + i); a = vfmaq_f32(a, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kv))); a = vfmaq_f32(a, vld1q_f32(q + i + 4), vcvt_high_f32_f16(kv)); }
    s[j] = vaddvq_f32(a) * 0.0625f; if (s[j] > mx) mx = s[j];
  }
  float z = 0; for (int j = 0; j < x->nsel; j++) { s[j] = expf(s[j] - mx); z += s[j]; }
  float32x4_t acc[64]; for (int i = 0; i < 64; i++) acc[i] = vdupq_n_f32(0);
  for (int j = 0; j < x->nsel; j++) {
    const __fp16* v = x->V + ((size_t)x->sel[j] * 2 + kh) * 256; float32x4_t w = vdupq_n_f32(s[j] / z);
    for (int i = 0; i < 64; i += 2) { float16x8_t vv = vld1q_f16(v + i * 4); acc[i] = vfmaq_f32(acc[i], w, vcvt_f32_f16(vget_low_f16(vv))); acc[i + 1] = vfmaq_f32(acc[i + 1], w, vcvt_high_f32_f16(vv)); }
  }
  for (int i = 0; i < 64; i++) vst1q_f32(x->o + h * 256 + i * 4, acc[i]);
}
void qsa_attend1(const float* q, const __fp16* K, const __fp16* V, const int* sel, int nsel, float* o, float* scr) {
  att_ctx x = {q, K, V, sel, nsel, o, scr}; par_for(16, att_job, &x);
}

// the same attention split over the rows (flash-decoding): a job = one kv head x ATT_CH rows, its 8 q heads at once (each K / V row
// read once, 8 independent accumulators); a job leaves its max / sum / unnormalised V sum, a second pass merges the chunks.
#define ATT_CH 64
typedef struct { const float* q; const __fp16* K; const __fp16* V; const int* sel; int nsel, nch; float* part; float* o; } att2_ctx;
#define ATT_PART (8 * 256 + 16)   /* a job's [8][256] V sums, then 8 maxima and 8 sums */
static void att2_job(int c, void* p) {
  att2_ctx* x = p; int kh = c / x->nch, ch = c % x->nch, j0 = ch * ATT_CH, j1 = j0 + ATT_CH < x->nsel ? j0 + ATT_CH : x->nsel, n = j1 - j0;
  const float* q = x->q + kh * 8 * 256; float* P = x->part + (size_t)c * ATT_PART; float s[8][ATT_CH], mx[8], z[8];
  for (int j = 0; j < n; j++) {
    const __fp16* k = x->K + ((size_t)x->sel[j0 + j] * 2 + kh) * 256; float32x4_t a[8];
    for (int h = 0; h < 8; h++) a[h] = vdupq_n_f32(0);
    for (int i = 0; i < 256; i += 8) {
      float16x8_t kv = vld1q_f16(k + i); float32x4_t k0 = vcvt_f32_f16(vget_low_f16(kv)), k1 = vcvt_high_f32_f16(kv);
      for (int h = 0; h < 8; h++) { a[h] = vfmaq_f32(a[h], vld1q_f32(q + h * 256 + i), k0); a[h] = vfmaq_f32(a[h], vld1q_f32(q + h * 256 + i + 4), k1); }
    }
    for (int h = 0; h < 8; h++) s[h][j] = vaddvq_f32(a[h]) * 0.0625f;
  }
  for (int h = 0; h < 8; h++) {
    float m = -1e30f; for (int j = 0; j < n; j++) if (s[h][j] > m) m = s[h][j];
    float t = 0; for (int j = 0; j < n; j++) { s[h][j] = expf(s[h][j] - m); t += s[h][j]; } mx[h] = m; z[h] = t;
  }
  for (int i = 0; i < 256; i += 8) {
    float32x4_t a0[8], a1[8]; for (int h = 0; h < 8; h++) a0[h] = a1[h] = vdupq_n_f32(0);
    for (int j = 0; j < n; j++) {
      float16x8_t vv = vld1q_f16(x->V + ((size_t)x->sel[j0 + j] * 2 + kh) * 256 + i); float32x4_t v0 = vcvt_f32_f16(vget_low_f16(vv)), v1 = vcvt_high_f32_f16(vv);
      for (int h = 0; h < 8; h++) { a0[h] = vfmaq_n_f32(a0[h], v0, s[h][j]); a1[h] = vfmaq_n_f32(a1[h], v1, s[h][j]); }
    }
    for (int h = 0; h < 8; h++) { vst1q_f32(P + h * 256 + i, a0[h]); vst1q_f32(P + h * 256 + i + 4, a1[h]); }
  }
  for (int h = 0; h < 8; h++) { P[8 * 256 + h] = mx[h]; P[8 * 256 + 8 + h] = z[h]; }
}
static void att2_comb(int h, void* p) {
  att2_ctx* x = p; int kh = h / 8, hh = h % 8; float M = -1e30f, Z = 0, w[4096];
  for (int c = 0; c < x->nch; c++) { float m = x->part[(size_t)(kh * x->nch + c) * ATT_PART + 8 * 256 + hh]; if (m > M) M = m; }
  for (int c = 0; c < x->nch; c++) { const float* P = x->part + (size_t)(kh * x->nch + c) * ATT_PART; w[c] = expf(P[8 * 256 + hh] - M); Z += w[c] * P[8 * 256 + 8 + hh]; }
  for (int i = 0; i < 256; i += 4) {
    float32x4_t a = vdupq_n_f32(0);
    for (int c = 0; c < x->nch; c++) a = vfmaq_n_f32(a, vld1q_f32(x->part + (size_t)(kh * x->nch + c) * ATT_PART + hh * 256 + i), w[c]);
    vst1q_f32(x->o + h * 256 + i, vmulq_n_f32(a, 1.0f / Z));
  }
}
static float* att2_part; static size_t att2_cap;
void qsa_attend(const float* q, const __fp16* K, const __fp16* V, const int* sel, int nsel, float* o, float* scr) {
  int nch = (nsel + ATT_CH - 1) / ATT_CH; size_t need = (size_t)2 * nch * ATT_PART;
  if (nch > 4096) { qsa_attend1(q, K, V, sel, nsel, o, scr); return; }
  if (need > att2_cap) { free(att2_part); att2_part = malloc(need * sizeof(float)); att2_cap = need; }
  att2_ctx x = {q, K, V, sel, nsel, nch, att2_part, o}; par_for(2 * nch, att2_job, &x); par_for(16, att2_comb, &x);
}

// ---- the chunked prefill: many rows at once
// y [r][n] = x [r][k] W [n][k]^T (fp16 W, k a multiple of 8): a unit = 8 weight rows over all r rows, 2 weight rows x 4 data rows a
// register block (rows past r compute on the last row and are not stored)
typedef struct { const __fp16* w; const float* x; float* y; int r, n, k; } gm_ctx;
static void gm_job(int u, void* p) {
  gm_ctx* c = p; int j0 = u * 8, j1 = j0 + 8 < c->n ? j0 + 8 : c->n, k = c->k;
  for (int r0 = 0; r0 < c->r; r0 += 4) {
    const float* xr[4]; for (int q = 0; q < 4; q++) xr[q] = c->x + (size_t)(r0 + q < c->r ? r0 + q : c->r - 1) * k;
    for (int j = j0; j < j1; j += 2) {
      int j2 = j + 1 < j1 ? j + 1 : j; const __fp16* w0 = c->w + (size_t)j * k; const __fp16* w1 = c->w + (size_t)j2 * k;
      float32x4_t a[2][4][2]; for (int b = 0; b < 2; b++) for (int q = 0; q < 4; q++) a[b][q][0] = a[b][q][1] = vdupq_n_f32(0);
      for (int i = 0; i < k; i += 8) {
        float16x8_t h0 = vld1q_f16(w0 + i), h1 = vld1q_f16(w1 + i);
        float32x4_t w0l = vcvt_f32_f16(vget_low_f16(h0)), w0h = vcvt_high_f32_f16(h0), w1l = vcvt_f32_f16(vget_low_f16(h1)), w1h = vcvt_high_f32_f16(h1);
        for (int q = 0; q < 4; q++) {
          float32x4_t xl = vld1q_f32(xr[q] + i), xh = vld1q_f32(xr[q] + i + 4);
          a[0][q][0] = vfmaq_f32(a[0][q][0], w0l, xl); a[0][q][1] = vfmaq_f32(a[0][q][1], w0h, xh);
          a[1][q][0] = vfmaq_f32(a[1][q][0], w1l, xl); a[1][q][1] = vfmaq_f32(a[1][q][1], w1h, xh);
        }
      }
      for (int q = 0; q < 4 && r0 + q < c->r; q++) {
        c->y[(size_t)(r0 + q) * c->n + j] = vaddvq_f32(vaddq_f32(a[0][q][0], a[0][q][1]));
        if (j2 != j) c->y[(size_t)(r0 + q) * c->n + j2] = vaddvq_f32(vaddq_f32(a[1][q][0], a[1][q][1]));
      }
    }
  }
}
// the K-blocked variant: per k block (GB columns: the unit's 8 weight rows and 4 data rows in L1) the partial sums into y
#define GB 1024
static void gmb_job(int u, void* p) {
  gm_ctx* c = p; int j0 = u * 8, j1 = j0 + 8 < c->n ? j0 + 8 : c->n, k = c->k;
  for (int k0 = 0; k0 < k; k0 += GB) {
    int k1 = k0 + GB < k ? k0 + GB : k;
    for (int r0 = 0; r0 < c->r; r0 += 4) {
      const float* xr[4]; for (int q = 0; q < 4; q++) xr[q] = c->x + (size_t)(r0 + q < c->r ? r0 + q : c->r - 1) * k;
      for (int j = j0; j < j1; j += 2) {
        int j2 = j + 1 < j1 ? j + 1 : j; const __fp16* w0 = c->w + (size_t)j * k; const __fp16* w1 = c->w + (size_t)j2 * k;
        float32x4_t a[2][4][2]; for (int b = 0; b < 2; b++) for (int q = 0; q < 4; q++) a[b][q][0] = a[b][q][1] = vdupq_n_f32(0);
        for (int i = k0; i < k1; i += 8) {
          float16x8_t h0 = vld1q_f16(w0 + i), h1 = vld1q_f16(w1 + i);
          float32x4_t w0l = vcvt_f32_f16(vget_low_f16(h0)), w0h = vcvt_high_f32_f16(h0), w1l = vcvt_f32_f16(vget_low_f16(h1)), w1h = vcvt_high_f32_f16(h1);
          for (int q = 0; q < 4; q++) {
            float32x4_t xl = vld1q_f32(xr[q] + i), xh = vld1q_f32(xr[q] + i + 4);
            a[0][q][0] = vfmaq_f32(a[0][q][0], w0l, xl); a[0][q][1] = vfmaq_f32(a[0][q][1], w0h, xh);
            a[1][q][0] = vfmaq_f32(a[1][q][0], w1l, xl); a[1][q][1] = vfmaq_f32(a[1][q][1], w1h, xh);
          }
        }
        for (int q = 0; q < 4 && r0 + q < c->r; q++) {
          float* y0 = c->y + (size_t)(r0 + q) * c->n; float s0 = vaddvq_f32(vaddq_f32(a[0][q][0], a[0][q][1])), s1 = vaddvq_f32(vaddq_f32(a[1][q][0], a[1][q][1]));
          if (k0 == 0) { y0[j] = s0; if (j2 != j) y0[j2] = s1; } else { y0[j] += s0; if (j2 != j) y0[j2] += s1; }
        }
      }
    }
  }
}
static int gm_blocked = 1;
void pool_gemm16_mode(int b) { gm_blocked = b; }
void pool_gemm16(const float* w_, const float* x, float* y, int r, int n, int k);
void pool_gemm16(const float* w_, const float* x, float* y, int r, int n, int k) {
  gm_ctx c = {(const __fp16*)w_, x, y, r, n, k}; par_for((n + 7) / 8, gm_blocked && k > GB ? gmb_job : gm_job, &c);
}

// hc_pre for r rows: x [r][D] -> m [r][H], inj [r][HC] (ndi = 260) -- hc_pre's arithmetic, the GEMVs as pool_gemm16
typedef struct { const float* x; const float* nw; float* hn; float* di; float* lo; float* g; float* m; float* inj; int ndi; } hcr_ctx;
static void hcr_norm(int t, void* p) {
  hcr_ctx* c = p; const float* x = c->x + (size_t)t * D; float* hn = c->hn + (size_t)t * D;
  for (int s = 0; s < HC; s++) {
    const float* xs = x + s * H; float ss = 0; for (int i = 0; i < H; i++) ss += xs[i] * xs[i];
    float iv = 1.0f / sqrtf(ss / H + 1e-6f); for (int i = 0; i < H; i++) hn[s * H + i] = xs[i] * iv * c->nw[s * H + i];
  }
}
static void hcr_lo(int t, void* p) {
  hcr_ctx* c = p; const float* di = c->di + (size_t)t * c->ndi; float* lo = c->lo + (size_t)t * LR;
  for (int i = 0; i < LR; i++) { float v = di[i] / HC; lo[i] = v / (1.0f + expf(-v)); }
  if (c->inj) for (int s = 0; s < c->ndi - LR; s++) c->inj[t * HC + s] = 2.0f * sigm(di[LR + s] / HC);
}
static void hcr_mix(int t, void* p) {
  hcr_ctx* c = p; const float* g = c->g + (size_t)t * D; const float* hn = c->hn + (size_t)t * D; float* m = c->m + (size_t)t * H;
  for (int i = 0; i < H; i++) { float a = 0; for (int s = 0; s < HC; s++) a += sigm(g[s * H + i]) * hn[s * H + i]; m[i] = a / HC; }
}
#include <time.h>
static double hc_ph[6];
static double hc_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
void hc_pre_rows(const float* x, const float* nw, const __fp16* wdi, const __fp16* wup, int ndi, float* m, float* inj, int r, float* scr) {
  // scr: r (2 D + ndi + LR) floats
  hcr_ctx c = {x, nw, scr, scr + (size_t)r * D, scr + (size_t)r * (D + ndi), scr + (size_t)r * (D + ndi + LR), m, inj, ndi};
  double t0 = hc_now(); par_for(r, hcr_norm, &c); double t1 = hc_now(); pool_gemm16((const float*)wdi, c.hn, c.di, r, ndi, D); double t2 = hc_now();
  par_for(r, hcr_lo, &c); double t3 = hc_now(); pool_gemm16((const float*)wup, c.lo, c.g, r, D, LR); double t4 = hc_now(); par_for(r, hcr_mix, &c); double t5 = hc_now();
  hc_ph[0] += t1 - t0; hc_ph[1] += t2 - t1; hc_ph[2] += t3 - t2; hc_ph[3] += t4 - t3; hc_ph[4] += t5 - t4; hc_ph[5] += 1;
}
void hc_phases(double* out) { for (int i = 0; i < 6; i++) { out[i] = hc_ph[i]; hc_ph[i] = 0; } }   // s: norm, down, silu, up, mix; calls (then cleared)

// the gated delta rule over n tokens, a head a unit: S [NV][128][128] (row i = key dim) in / out; q, k [n][NK][128] (q scaled, both
// l2-normed); v [n][NV][128]; beta, dec [n][NV] (dec = exp(g)); value head h reads key head kh[h]; o [n][NV][128]
typedef struct { const float* q; const float* k; const float* v; const float* beta; const float* dec; const int* kh; float* S; float* o; int n, NV, NK; } gdn_ctx;
static void gdn_job(int h, void* p) {
  gdn_ctx* c = p; float* S = c->S + (size_t)h * 128 * 128; float kv[128] __attribute__((aligned(16))), dl[128] __attribute__((aligned(16)));
  for (int t = 0; t < c->n; t++) {
    const float* k = c->k + ((size_t)t * c->NK + c->kh[h]) * 128; const float* q = c->q + ((size_t)t * c->NK + c->kh[h]) * 128;
    const float* v = c->v + ((size_t)t * c->NV + h) * 128; float d = c->dec[t * c->NV + h], b = c->beta[t * c->NV + h]; float* o = c->o + ((size_t)t * c->NV + h) * 128;
    for (int j = 0; j < 128; j += 4) vst1q_f32(kv + j, vdupq_n_f32(0));
    for (int i = 0; i < 128; i++) { float32x4_t ki = vdupq_n_f32(k[i]); const float* Si = S + i * 128; for (int j = 0; j < 128; j += 4) vst1q_f32(kv + j, vfmaq_f32(vld1q_f32(kv + j), ki, vld1q_f32(Si + j))); }
    for (int j = 0; j < 128; j++) { dl[j] = (v[j] - d * kv[j]) * b; kv[j] = 0; }
    float32x4_t dd = vdupq_n_f32(d);
    for (int i = 0; i < 128; i++) {
      float32x4_t ki = vdupq_n_f32(k[i]), qi = vdupq_n_f32(q[i]); float* Si = S + i * 128;
      for (int j = 0; j < 128; j += 4) { float32x4_t s = vfmaq_f32(vmulq_f32(dd, vld1q_f32(Si + j)), ki, vld1q_f32(dl + j)); vst1q_f32(Si + j, s); vst1q_f32(kv + j, vfmaq_f32(vld1q_f32(kv + j), qi, s)); }
    }
    for (int j = 0; j < 128; j++) o[j] = kv[j];
  }
}
void gdn_chunk(const float* q, const float* k, const float* v, const float* beta, const float* dec, const int* kh, float* S, float* o, int n, int NV, int NK) {
  gdn_ctx c = {q, k, v, beta, dec, kh, S, o, n, NV, NK}; par_for(NV, gdn_job, &c);
}

// ---- QSA for the chunk's rows: each row's selection (within the budget every position <= its own; beyond it the indexer's top kb
// groups of `group` + its unfinished group's tail) and its attention (16 heads over the selected rows), a row a unit
static void att_head(const float* q, const __fp16* K, const __fp16* V, const int* sel, int nsel, int kh, float* o, float* s) {
  float mx = -1e30f;
  for (int j = 0; j < nsel; j++) {
    const __fp16* k = K + ((size_t)sel[j] * 2 + kh) * 256; float32x4_t a = vdupq_n_f32(0);
    for (int i = 0; i < 256; i += 8) { float16x8_t kv = vld1q_f16(k + i); a = vfmaq_f32(a, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kv))); a = vfmaq_f32(a, vld1q_f32(q + i + 4), vcvt_high_f32_f16(kv)); }
    s[j] = vaddvq_f32(a) * 0.0625f; if (s[j] > mx) mx = s[j];
  }
  float z = 0; for (int j = 0; j < nsel; j++) { s[j] = expf(s[j] - mx); z += s[j]; }
  float32x4_t acc[64]; for (int i = 0; i < 64; i++) acc[i] = vdupq_n_f32(0);
  for (int j = 0; j < nsel; j++) {
    const __fp16* v = V + ((size_t)sel[j] * 2 + kh) * 256; float32x4_t w = vdupq_n_f32(s[j] / z);
    for (int i = 0; i < 64; i += 2) { float16x8_t vv = vld1q_f16(v + i * 4); acc[i] = vfmaq_f32(acc[i], w, vcvt_f32_f16(vget_low_f16(vv))); acc[i + 1] = vfmaq_f32(acc[i + 1], w, vcvt_high_f32_f16(vv)); }
  }
  for (int i = 0; i < 64; i++) vst1q_f32(o + i * 4, acc[i]);
}
static int qs_part(float* v, int* ix, int lo, int hi) {        // descending partition around v[hi]
  float pv = v[hi]; int i = lo;
  for (int j = lo; j < hi; j++) if (v[j] > pv) { float t = v[i]; v[i] = v[j]; v[j] = t; int u = ix[i]; ix[i] = ix[j]; ix[j] = u; i++; }
  float t = v[i]; v[i] = v[hi]; v[hi] = t; int u = ix[i]; ix[i] = ix[hi]; ix[hi] = u; return i;
}
static void top_k(float* v, int* ix, int n, int k) {           // the k largest of v first (ix their indices), unordered
  int lo = 0, hi = n - 1;
  while (lo < hi) { int mid = lo + (hi - lo) / 2; float t = v[mid]; v[mid] = v[hi]; v[hi] = t; int u = ix[mid]; ix[mid] = ix[hi]; ix[hi] = u;
    int p = qs_part(v, ix, lo, hi); if (p == k - 1) return; if (p < k - 1) lo = p + 1; else hi = p - 1; }
}
typedef struct { const float* q; const float* iq; const float* kg; const __fp16* K; const __fp16* V; float* o; int* sel; float* scr; int pos0, budget, group, stride; } qr_ctx;
static void qr_job(int r, void* p) {
  qr_ctx* c = p; int pos = c->pos0 + r, g = (pos + 1) / c->group, nsel = 0; int* sel = c->sel + (size_t)r * c->stride; float* scr = c->scr + (size_t)r * c->stride;
  if (g * c->group <= c->budget) { for (int j = 0; j <= pos; j++) sel[j] = j; nsel = pos + 1; }
  else {
    int kb = c->budget / c->group; float* sc = scr; int* ix = sel + c->stride - g;   // (the scores in scr, the group ids at sel's end)
    const float* iq = c->iq + (size_t)r * 4 * 128;
    for (int gg = 0; gg < g; gg++) {
      const float* k = c->kg + (size_t)gg * 128; float s = 0;
      for (int h = 0; h < 4; h++) { float32x4_t a = vdupq_n_f32(0); for (int i = 0; i < 128; i += 4) a = vfmaq_f32(a, vld1q_f32(iq + h * 128 + i), vld1q_f32(k + i)); float d = vaddvq_f32(a); s += d > 0 ? d : 0; }
      sc[gg] = s * 0.08838834764831845f; ix[gg] = gg;
    }
    top_k(sc, ix, g, kb);
    int top[4096]; for (int j = 0; j < kb; j++) top[j] = ix[j];
    for (int j = 0; j < kb; j++) for (int m = 0; m < c->group; m++) sel[nsel++] = top[j] * c->group + m;
    for (int j = g * c->group; j <= pos; j++) sel[nsel++] = j;
  }
  for (int h = 0; h < 16; h++) att_head(c->q + ((size_t)r * 16 + h) * 256, c->K, c->V, sel, nsel, h / 8, c->o + ((size_t)r * 16 + h) * 256, scr);
}
// q [n][16][256] (normed, rotated); iq [n][4][128] (the indexer's, normed, rotated; read beyond the budget only); kg [groups][128];
// K / V fp16 [T][2][256] holding rows 0 .. pos0 + n - 1; sel int [n][stride], scr float [n][stride] (stride >= max(budget + group, groups)); o [n][16][256]
void qsa_rows(const float* q, const float* iq, const float* kg, const __fp16* K, const __fp16* V, float* o, int* sel, float* scr, int pos0, int n, int budget, int group, int stride) {
  qr_ctx c = {q, iq, kg, K, V, o, sel, scr, pos0, budget, group, stride}; par_for(n, qr_job, &c);
}

// y [r][n] = x [r][k] W [n][k]^T with fp32 W (the router: its logits as the reference computes them), the units as pool_gemm16's
typedef struct { const float* w; const float* x; float* y; int r, n, k; } gm32_ctx;
static void gm32_job(int u, void* p) {
  gm32_ctx* c = p; int j0 = u * 8, j1 = j0 + 8 < c->n ? j0 + 8 : c->n, k = c->k;
  for (int r0 = 0; r0 < c->r; r0 += 4) {
    const float* xr[4]; for (int q = 0; q < 4; q++) xr[q] = c->x + (size_t)(r0 + q < c->r ? r0 + q : c->r - 1) * k;
    for (int j = j0; j < j1; j += 2) {
      int j2 = j + 1 < j1 ? j + 1 : j; const float* w0 = c->w + (size_t)j * k; const float* w1 = c->w + (size_t)j2 * k;
      float32x4_t a[2][4]; for (int b = 0; b < 2; b++) for (int q = 0; q < 4; q++) a[b][q] = vdupq_n_f32(0);
      for (int i = 0; i < k; i += 4) {
        float32x4_t v0 = vld1q_f32(w0 + i), v1 = vld1q_f32(w1 + i);
        for (int q = 0; q < 4; q++) { float32x4_t xv = vld1q_f32(xr[q] + i); a[0][q] = vfmaq_f32(a[0][q], v0, xv); a[1][q] = vfmaq_f32(a[1][q], v1, xv); }
      }
      for (int q = 0; q < 4 && r0 + q < c->r; q++) { c->y[(size_t)(r0 + q) * c->n + j] = vaddvq_f32(a[0][q]); if (j2 != j) c->y[(size_t)(r0 + q) * c->n + j2] = vaddvq_f32(a[1][q]); }
    }
  }
}
void pool_gemm32(const float* w, const float* x, float* y, int r, int n, int k) { gm32_ctx c = {w, x, y, r, n, k}; par_for((n + 7) / 8, gm32_job, &c); }

// the GDN chunk's preparation, a token a unit: the causal conv over [3 ring rows | the n raw rows] (cw [4][C]), silu, q / k l2-normed
// (q also / sqrt(128)), v; beta = sigmoid(b), dec = exp(A softplus(a + dt)) from ab [n][2 NV] (a then b)
typedef struct { const float* ext; const float* cw; const float* ab; const float* A; const float* dt; float* q; float* k; float* v; float* beta; float* dec; int C, NK, NV; } gp_ctx;
static void gp_job(int t, void* p) {
  gp_ctx* c = p; int C = c->C, NKD = c->NK * 128; float x[16384];
  for (int ch = 0; ch < C; ch += 4) {
    float32x4_t a = vdupq_n_f32(0);
    for (int j = 0; j < 4; j++) a = vfmaq_f32(a, vld1q_f32(c->ext + (size_t)(t + j) * C + ch), vld1q_f32(c->cw + (size_t)j * C + ch));
    vst1q_f32(x + ch, a);
  }
  for (int ch = 0; ch < C; ch++) x[ch] = x[ch] / (1.0f + expf(-x[ch]));
  for (int h = 0; h < c->NK; h++) for (int w = 0; w < 2; w++) {
    const float* s = x + w * NKD + h * 128; float ss = 0; for (int i = 0; i < 128; i++) ss += s[i] * s[i];
    float iv = 1.0f / sqrtf(ss + 1e-6f) * (w == 0 ? 0.08838834764831845f : 1.0f); float* d = (w == 0 ? c->q : c->k) + ((size_t)t * c->NK + h) * 128;
    for (int i = 0; i < 128; i++) d[i] = s[i] * iv;
  }
  for (int i = 0; i < c->NV * 128; i++) c->v[(size_t)t * c->NV * 128 + i] = x[2 * NKD + i];
  for (int h = 0; h < c->NV; h++) {
    float a = c->ab[(size_t)t * 2 * c->NV + h] + c->dt[h], b = c->ab[(size_t)t * 2 * c->NV + c->NV + h];
    float sp = a > 20.0f ? a : log1pf(expf(a)); c->beta[t * c->NV + h] = 1.0f / (1.0f + expf(-b)); c->dec[t * c->NV + h] = expf(c->A[h] * sp);
  }
}
void gdn_prep(const float* ext, const float* cw, const float* ab, const float* A, const float* dt, float* q, float* k, float* v, float* beta, float* dec, int n, int C, int NK, int NV) {
  gp_ctx c = {ext, cw, ab, A, dt, q, k, v, beta, dec, C, NK, NV}; par_for(n, gp_job, &c);
}
// the gated RMSNorm of the chunk's GDN outputs, in place: o [n][NV][128] -> o / rms(o) * nw * sigmoid(z)
typedef struct { float* o; const float* z; const float* nw; int NV; } gn_ctx;
static void gn_job(int u, void* p) {
  gn_ctx* c = p; float* o = c->o + (size_t)u * 128; const float* z = c->z + (size_t)u * 128; float ss = 0;
  for (int i = 0; i < 128; i++) ss += o[i] * o[i];
  float iv = 1.0f / sqrtf(ss / 128 + 1e-6f); for (int i = 0; i < 128; i++) o[i] = o[i] * iv * c->nw[i] / (1.0f + expf(-z[i]));
}
void gdn_onorm(float* o, const float* z, const float* nw, int n, int NV) { gn_ctx c = {o, z, nw, NV}; par_for(n * NV, gn_job, &c); }

// ---- Q8_0 GEMVs on the pool (gemma26/g26_split.c's kernels): the GGUF's own Q8_0 blocks as 4-row records, the activation as 16-bit
// integers a 32-block (a power-of-two scale) in two int8 limbs, 8 rows a step by smmla (i8mm; scalar on the Mac for tests)
#include <stdint.h>
#include <string.h>
typedef struct { int8_t t[4][16]; int32_t sq; float invs, sx, pad_; } ablk_t;   // 80 B a 32-block: tiles [4 k-octets][hi 8 | lo 8], sum q, 1 / sc, sum x
static void prep_act(const float *x, int n, ablk_t *A) {
  for (int b = 0; b < n / 32; b++) {
    const float *xb = x + 32 * b; float32x4_t v[8], am = vdupq_n_f32(0), sm = am;
    for (int i = 0; i < 8; i++) { v[i] = vld1q_f32(xb + 4 * i); am = vmaxq_f32(am, vabsq_f32(v[i])); sm = vaddq_f32(sm, v[i]); }
    const float mx = vmaxvq_f32(am); int e = 0; if (mx > 0.0f) frexpf(32639.0f / mx, &e); const float sc = mx > 0.0f ? ldexpf(1.0f, e - 1) : 1.0f;
    int32x4_t sq = vdupq_n_s32(0);
    for (int k = 0; k < 4; k++) {
      const int32x4_t q0 = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k], sc)), q1 = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k + 1], sc));
      sq = vaddq_s32(sq, vaddq_s32(q0, q1));
      const int16x8_t q = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1)), hi = vshrq_n_s16(vaddq_s16(q, vdupq_n_s16(128)), 8), lo = vsubq_s16(q, vshlq_n_s16(hi, 8));
      vst1q_s8(A[b].t[k], vcombine_s8(vmovn_s16(hi), vmovn_s16(lo)));
    }
    A[b].sq = vaddvq_s32(sq); A[b].invs = 1.0f / sc; A[b].sx = vaddvq_f32(sm);
  }
}
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define SMMLA(acc, w, a) vmmlaq_s32(acc, w, a)
#else
static inline int32x4_t SMMLA(int32x4_t acc, int8x16_t w, int8x16_t a) {
  int8_t W[16], Av[16]; int32_t C[4]; vst1q_s8(W, w); vst1q_s8(Av, a); vst1q_s32(C, acc);
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) { int s = 0; for (int k = 0; k < 8; k++) s += (int)W[8 * i + k] * (int)Av[8 * j + k]; C[2 * i + j] += s; }
  return vld1q_s32(C);
}
#endif
#define Q8REC 136   // a (4-row group, 32-block) record: fp16 d[4]; per row pair 4 tiles of 16 B: row 2p's k 8t..8t+7 | row 2p+1's
// src: Q8_0 rows (34 B blocks, rs bytes a row), nrows % 4 == 0 -> dst [nrows / 4][nb][Q8REC]
void q8_pack_raw(const uint8_t *src, int nrows, int nb, size_t rs, uint8_t *dst) {
  for (int g = 0; g < nrows / 4; g++) for (int b = 0; b < nb; b++) {
    uint8_t *o = dst + ((size_t)g * nb + b) * Q8REC;
    for (int i = 0; i < 4; i++) { const uint8_t *blk = src + (size_t)(4 * g + i) * rs + (size_t)b * 34; memcpy(o + 2 * i, blk, 2); const int p = i / 2, half = i % 2;
      for (int t = 0; t < 4; t++) memcpy(o + 8 + 64 * p + 16 * t + 8 * half, blk + 2 + 8 * t, 8); }
  }
}
static inline void dot8q8(const uint8_t *g0, const uint8_t *g1, int nb, const ablk_t *A, float *out) {
  const int32x4_t k256 = {256, 1, 256, 1}, z = vdupq_n_s32(0); float32x4_t f0 = vdupq_n_f32(0), f1 = f0;
  for (int b = 0; b < nb; b++) {
    const int8x16_t a0 = vld1q_s8(A[b].t[0]), a1 = vld1q_s8(A[b].t[1]), a2 = vld1q_s8(A[b].t[2]), a3 = vld1q_s8(A[b].t[3]); const float invs = A[b].invs;
#define G8(G, F) { const uint8_t *r = (G) + (size_t)Q8REC * b; const int8_t *q = (const int8_t *)r + 8; \
      int32x4_t c01 = SMMLA(SMMLA(SMMLA(SMMLA(z, vld1q_s8(q), a0), vld1q_s8(q + 16), a1), vld1q_s8(q + 32), a2), vld1q_s8(q + 48), a3); \
      int32x4_t c23 = SMMLA(SMMLA(SMMLA(SMMLA(z, vld1q_s8(q + 64), a0), vld1q_s8(q + 80), a1), vld1q_s8(q + 96), a2), vld1q_s8(q + 112), a3); \
      const int32x4_t t = vpaddq_s32(vmulq_s32(c01, k256), vmulq_s32(c23, k256)); \
      F = vfmaq_f32(F, vcvtq_f32_s32(t), vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(r))), invs)); }
    G8(g0, f0) G8(g1, f1)
#undef G8
  }
  vst1q_f32(out, f0); vst1q_f32(out + 4, f1);
}
// the head's argmax over Q8_0 records (8-row pairs of groups; rows >= nreal left out), chunks of HQCH groups a unit; the first row on ties
#define HQCH 64
#define HQMAX 4096
static ablk_t hx_[H / 32] __attribute__((aligned(64))); static float hq_v[HQMAX]; static int hq_i[HQMAX];
typedef struct { const uint8_t* rec; int ng, nb, nreal; } hq_ctx;
static void hq_job(int c, void* p) {
  hq_ctx* x = p; const size_t gs = (size_t)x->nb * Q8REC; const int a = c * HQCH, e = a + HQCH < x->ng ? a + HQCH : x->ng; float bv = -INFINITY; int bi = -1; float o[8];
  for (int g = a; g < e; g += 2) { dot8q8(x->rec + (size_t)g * gs, x->rec + (size_t)(g + 1) * gs, x->nb, hx_, o); for (int j = 0; j < 8; j++) if (o[j] > bv && 4 * g + j < x->nreal) { bv = o[j]; bi = 4 * g + j; } }
  hq_v[c] = bv; hq_i[c] = bi;
}
// rec: [nrows / 4][K / 32][Q8REC] (nrows % 8 == 0), x [K] -> the best row (its logit at *val)
int head_q8(const uint8_t* rec, int nrows, int nreal, int K, const float* x, float* val) {
  const int ng = nrows / 4, nch = (ng + HQCH - 1) / HQCH; if (nrows % 8 || nch > HQMAX || K > H) return -1;
  prep_act(x, K, hx_); hq_ctx c = {rec, ng, K / 32, nreal}; par_for(nch, hq_job, &c);
  float bv = -INFINITY; int bi = -1; for (int i = 0; i < nch; i++) if (hq_v[i] > bv) { bv = hq_v[i]; bi = hq_i[i]; }
  *val = bv; return bi;
}

// ---- the hyper-connections from the GGUF's own weights (QWEN4_HC_Q): hc_attn_* Q8_0 (records, dot8q8: half the fp16 copies' bytes, no
// rounding of d q), hc_ffn_* BF16 (widened exactly to fp32). kind 0: Q8_0 records [n8 / 4][k / 32][Q8REC]; kind 1: bf16 rows [n][k]
static inline void dot4bf(const uint16_t* w, size_t ks, const float* x, int k, float* out) {   // rows w, w + ks, w + 2 ks, w + 3 ks
  float32x4_t a[4][2]; for (int r = 0; r < 4; r++) a[r][0] = a[r][1] = vdupq_n_f32(0);
  for (int i = 0; i < k; i += 8) {
    const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
    for (int r = 0; r < 4; r++) { const uint16x8_t v = vld1q_u16(w + r * ks + i);
      a[r][0] = vfmaq_f32(a[r][0], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), x0);
      a[r][1] = vfmaq_f32(a[r][1], vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(v), 16)), x1); }
  }
  for (int r = 0; r < 4; r++) out[r] = vaddvq_f32(vaddq_f32(a[r][0], a[r][1]));
}
typedef struct { const uint8_t* w; int kind, n, k, upu; const ablk_t* A; const float* x; float* y; const uint8_t* w1; int n0, ng, strips; const void* A4; } qg_ctx;
static void qf_job(qg_ctx* c, int u);                                      // (kind 2: the NPU's q8f streams in place, below)
static void qg_job(int u, void* p) {
  qg_ctx* c = p;
  if (c->kind == 2) { qf_job(c, u); return; }
  if (c->kind == 0) {                                                       // a unit: upu pairs of 4-row groups (8 rows each)
    const size_t gs = (size_t)(c->k / 32) * Q8REC; float o[8];
    for (int q = u * c->upu; q < (u + 1) * c->upu && 8 * q < c->n; q++) {
      dot8q8(c->w + (size_t)(2 * q) * gs, c->w + (size_t)(2 * q + 1) * gs, c->k / 32, c->A, o);
      for (int j = 0; j < 8 && 8 * q + j < c->n; j++) c->y[8 * q + j] = o[j];
    }
  } else {                                                                  // a unit: upu quads of rows (n % 4 == 0)
    const uint16_t* w = (const uint16_t*)c->w; float o[4];
    for (int q = u * c->upu; q < (u + 1) * c->upu && 4 * q < c->n; q++) { dot4bf(w + (size_t)(4 * q) * c->k, c->k, c->x, c->k, o); memcpy(c->y + 4 * q, o, 16); }
  }
}
static void qgemv_any(const uint8_t* w, int kind, const float* x, const ablk_t* A, float* y, int n, int k) {
  const int per = kind == 0 ? 8 : 4, nq = (n + per - 1) / per, bytes = kind == 0 ? k * 34 / 32 : 2 * k;   // (a row's bytes)
  int upu = QG_UNIT / (per * bytes); if (upu < 1) upu = 1;                  // (~QG_UNIT bytes a unit)
  qg_ctx c = {w, kind, n, k, upu, A, x, y}; par_for((nq + upu - 1) / upu, qg_job, &c);
}
void hc_pre_q(const float* x, const float* nw, const uint8_t* wdi, int kdi, const uint8_t* wup, int kup, int ndi, float* m, float* inj) {
  static float di[LR + 8] __attribute__((aligned(64))), lo[LR] __attribute__((aligned(64))); static ablk_t A1[D / 32], A2[LR / 32];
  hc1_ctx c = {x, nw, m};
  par_for(HC, hc1_norm, &c);
  if (kdi == 0) prep_act(hc_hn, D, A1);
  qgemv_any(wdi, kdi, hc_hn, A1, di, ndi, D);
  for (int i = 0; i < LR; i++) { float v = di[i] / HC; lo[i] = v / (1.0f + expf(-v)); }
  if (kup == 0) prep_act(lo, LR, A2);
  qgemv_any(wup, kup, lo, A2, hc_g, D, LR);
  par_for(H / 128, hc1_mix, &c);
  if (inj) for (int s = 0; s < ndi - LR; s++) inj[s] = 2.0f * sigm(di[LR + s] / HC);
}

// ---- the routed experts on the pool (a probe first): gemma26's Q4_K records (4-row group x super-block, 592 B), usmmla on the nibbles
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define USMMLA(acc, w, a) vusmmlaq_s32(acc, w, a)
#else
static inline int32x4_t USMMLA(int32x4_t acc, uint8x16_t w, int8x16_t a) {
  uint8_t W[16]; int8_t Av[16]; int32_t C[4]; vst1q_u8(W, w); vst1q_s8(Av, a); vst1q_s32(C, acc);
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) { int s = 0; for (int k = 0; k < 8; k++) s += (int)W[8 * i + k] * (int)Av[8 * j + k]; C[2 * i + j] += s; }
  return vld1q_s32(C);
}
#endif
static inline void tiles4(uint8_t u[4][32], uint8_t *o) {
  for (int v = 0; v < 4; v++) { const int r0 = 2 * (v / 2), k0 = 8 * (v % 2); uint8_t *ov = o + 16 * v;
    for (int j = 0; j < 8; j++) { ov[j] = (uint8_t)((u[r0][k0 + j] & 15) | (u[r0][k0 + 16 + j] << 4)); ov[8 + j] = (uint8_t)((u[r0 + 1][k0 + j] & 15) | (u[r0 + 1][k0 + 16 + j] << 4)); } }
}
#define Q4KREC 592
// src: GGUF Q4_K rows [nrows][nsb][144] at stride rs -> dst [nrows / 4][nsb][Q4KREC]
void q4k_pack(const uint8_t *src, int nrows, int nsb, size_t rs, uint8_t *dst) {
  for (int g = 0; g < nrows / 4; g++) for (int s = 0; s < nsb; s++) {
    uint8_t *o = dst + ((size_t)g * nsb + s) * Q4KREC; const uint8_t *blk[4]; for (int i = 0; i < 4; i++) { blk[i] = src + (size_t)(4 * g + i) * rs + (size_t)s * 144; memcpy(o + 2 * i, blk[i], 2); memcpy(o + 8 + 2 * i, blk[i] + 2, 2); }
    for (int j = 0; j < 8; j++) {
      uint8_t *ob = o + 16 + 72 * j; uint8_t u[4][32];
      for (int i = 0; i < 4; i++) {
        const uint8_t *sc = blk[i] + 4, *qs = blk[i] + 16 + 32 * (j / 2);
        ob[i] = j < 4 ? (sc[j] & 63) : (uint8_t)((sc[4 + j] & 0xF) | ((sc[j - 4] >> 6) << 4)); ob[4 + i] = j < 4 ? (sc[4 + j] & 63) : (uint8_t)((sc[4 + j] >> 4) | ((sc[j] >> 6) << 4));
        for (int k = 0; k < 32; k++) u[i][k] = (j & 1) ? qs[k] >> 4 : qs[k] & 15;
      }
      tiles4(u, ob + 8);
    }
  }
}
static inline void dot8q4k(const uint8_t *g0, const uint8_t *g1, int nsb, const ablk_t *A, float *out) {
  const uint8x16_t m4 = vdupq_n_u8(15); const int32x4_t k256 = {256, 1, 256, 1}; float32x4_t f0 = vdupq_n_f32(0), f1 = f0;
  for (int s = 0; s < nsb; s++) {
#define SB4(G, F) { const uint8_t *R = (G) + (size_t)Q4KREC * s; const float32x4_t d = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(R))), dm = vcvt_f32_f16(vreinterpret_f16_u8(vld1_u8(R + 8))); \
      for (int j = 0; j < 8; j++) { const ablk_t *B = A + 8 * s + j; const uint8_t *r = R + 16 + 72 * j; \
        const int8x16_t a0 = vld1q_s8(B->t[0]), a1 = vld1q_s8(B->t[1]), a2 = vld1q_s8(B->t[2]), a3 = vld1q_s8(B->t[3]); \
        const uint8x16_t v0 = vld1q_u8(r + 8), v1 = vld1q_u8(r + 24), v2 = vld1q_u8(r + 40), v3 = vld1q_u8(r + 56); int32x4_t c01 = vdupq_n_s32(0), c23 = c01; \
        c01 = USMMLA(c01, vandq_u8(v0, m4), a0); c01 = USMMLA(c01, vandq_u8(v1, m4), a1); c01 = USMMLA(c01, vshrq_n_u8(v0, 4), a2); c01 = USMMLA(c01, vshrq_n_u8(v1, 4), a3); \
        c23 = USMMLA(c23, vandq_u8(v2, m4), a0); c23 = USMMLA(c23, vandq_u8(v3, m4), a1); c23 = USMMLA(c23, vshrq_n_u8(v2, 4), a2); c23 = USMMLA(c23, vshrq_n_u8(v3, 4), a3); \
        const int32x4_t t = vpaddq_s32(vmulq_s32(c01, k256), vmulq_s32(c23, k256)); const uint16x8_t sm = vmovl_u8(vld1_u8(r)); \
        const float32x4_t sc = vcvtq_f32_u32(vmovl_u16(vget_low_u16(sm))), mn = vcvtq_f32_u32(vmovl_u16(vget_high_u16(sm))); \
        F = vfmaq_f32(F, vcvtq_f32_s32(t), vmulq_n_f32(vmulq_f32(d, sc), B->invs)); F = vfmsq_f32(F, vmulq_f32(dm, mn), vdupq_n_f32(B->sx)); } }
    SB4(g0, f0) SB4(g1, f1)
#undef SB4
  }
  vst1q_f32(out, f0); vst1q_f32(out + 4, f1);
}
// ne experts for one row: gu[e] -> records of [gate (FF rows) | up (FF rows)] x H, dn[e] -> records of H rows x FF; out [H] = sum_e w[e] down_e(silu(gate_e x) up_e x)
#define MXE 9
#define MFF 512
static ablk_t mx_A[H / 32], mh_A[MXE][MFF / 32]; static float mgu[MXE][2 * MFF], mh[MXE][MFF], mdn[MXE][H];
typedef struct { const uint8_t* const* gu; const uint8_t* const* dn; int ne, ff; } moe_ctx;
static void moe_gu(int u, void* p) {   // unit: (expert, 64 rows of gate | up)
  moe_ctx* c = p; const int per = 2 * c->ff / 64, e = u / per, r0 = (u % per) * 64; const size_t gs = (size_t)(H / 256) * Q4KREC;
  for (int r = r0; r < r0 + 64; r += 8) dot8q4k(c->gu[e] + (size_t)(r / 4) * gs, c->gu[e] + (size_t)(r / 4 + 1) * gs, H / 256, mx_A, mgu[e] + r);
}
static void moe_dn(int u, void* p) {   // unit: (expert, 64 rows of down)
  moe_ctx* c = p; const int per = H / 64, e = u / per, r0 = (u % per) * 64; const int nsb = c->ff / 256; const size_t gs = (size_t)nsb * Q4KREC;
  for (int r = r0; r < r0 + 64; r += 8) dot8q4k(c->dn[e] + (size_t)(r / 4) * gs, c->dn[e] + (size_t)(r / 4 + 1) * gs, nsb, mh_A[e], mdn[e] + r);
}
static void moe_sum(int u, void* p) { moe_ctx* c = p; (void)c; }
static const float* moe_w; static float* moe_out; static int moe_ne;
static void moe_comb(int u, void* p) { (void)p; for (int i = u * 128; i < u * 128 + 128; i++) { float a = 0; for (int e = 0; e < moe_ne; e++) a += moe_w[e] * mdn[e][i]; moe_out[i] = a; } }
int moe_q4k(const uint8_t* const* gu, const uint8_t* const* dn, const float* w, int ne, int ff, const float* x, float* out) {
  if (ne > MXE || ff > MFF || ff % 256) return -1;
  moe_ctx c = {gu, dn, ne, ff}; (void)moe_sum;
  prep_act(x, H, mx_A); par_for(ne * (2 * ff / 64), moe_gu, &c);
  for (int e = 0; e < ne; e++) { for (int i = 0; i < ff; i++) { const float g = mgu[e][i]; mh[e][i] = g / (1.0f + expf(-g)) * mgu[e][ff + i]; } prep_act(mh[e], ff, mh_A[e]); }
  par_for(ne * (H / 64), moe_dn, &c);
  moe_w = w; moe_out = out; moe_ne = ne; par_for(H / 128, moe_comb, 0);
  return 0;
}

// ---- the shared expert on the pool (QWEN4_SHX_POOL): Q8_0 records of gate | up (2 FF rows) and down (H rows x FF) -> out [H]
// (beside the NPU's routed experts; the host adds sigmoid(gate) out)
static float sx_gu[2 * MFF], sx_h[MFF]; static ablk_t sx_A[H / 32], sx_B[MFF / 32];
int shexp_q8(const uint8_t* gu, const uint8_t* dn, int ff, const float* x, float* out) {
  if (ff > MFF || ff % 32) return -1;
  prep_act(x, H, sx_A); qgemv_any(gu, 0, x, sx_A, sx_gu, 2 * ff, H);
  for (int i = 0; i < ff; i++) { const float g = sx_gu[i]; sx_h[i] = g / (1.0f + expf(-g)) * sx_gu[ff + i]; }
  prep_act(sx_h, ff, sx_B); qgemv_any(dn, 0, sx_h, sx_B, out, H, ff); return 0;
}

// ---- a Q8_0 GEMV from the records (QWEN4_MIX_POOL: the mixers' projections on the pool): y [n] = W x [k]
static ablk_t gv_A[16384 / 32];
int q8_gemv(const uint8_t* rec, const float* x, float* y, int n, int k) {
  if (k > 16384 || k % 32) return -1;
  prep_act(x, k, gv_A); qgemv_any(rec, 0, x, gv_A, y, n, k); return 0;
}

// ---- the routed experts on the pool IN PLACE: the NPU's own q4m streams (qwen4_pack: gemm_gs q8=5, pack_b_group_q4m), read through the
// weight buffers' cached CPU view (the KMD's AIPU_WBUF_MMAP_CACHED) -- no copy of the experts. A (48-column group, 128-k slice) is 3840 B:
// codes [s 3][p 16][jj 4][n 4][t 4] (the byte of column 16 s + 4 jj + n holds k = 8 p + t in its low nibble and 8 p + 4 + t in its high),
// then a [s][sb 4][16 cols] fp16, then b [s][16 cols][sb 4] fp16; w[c, k] = a u + b per 32 along k. An expert's stream is [group][slice].
// The activation as prep_act's 16-bit integers (a power-of-two scale a 32-block) in two int8 limbs, here in k order: sdot by lane.
#define Q4MSL 3840
typedef struct { int8_t hi[32], lo[32]; float invs, sx, pad_[2]; } a4m_t;
static void prep_act4m(const float *x, int n, a4m_t *A) {
  for (int b = 0; b < n / 32; b++) {
    const float *xb = x + 32 * b; float32x4_t v[8], am = vdupq_n_f32(0), sm = am;
    for (int i = 0; i < 8; i++) { v[i] = vld1q_f32(xb + 4 * i); am = vmaxq_f32(am, vabsq_f32(v[i])); sm = vaddq_f32(sm, v[i]); }
    const float mx = vmaxvq_f32(am); int e = 0; if (mx > 0.0f) frexpf(32639.0f / mx, &e); const float sc = mx > 0.0f ? ldexpf(1.0f, e - 1) : 1.0f;
    for (int k = 0; k < 4; k++) {
      const int32x4_t q0 = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k], sc)), q1 = vcvtnq_s32_f32(vmulq_n_f32(v[2 * k + 1], sc));
      const int16x8_t q = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1)), hi = vshrq_n_s16(vaddq_s16(q, vdupq_n_s16(128)), 8), lo = vsubq_s16(q, vshlq_n_s16(hi, 8));
      vst1_s8(A[b].hi + 8 * k, vmovn_s16(hi)); vst1_s8(A[b].lo + 8 * k, vmovn_s16(lo));
    }
    A[b].invs = 1.0f / sc; A[b].sx = vaddvq_f32(sm);
  }
}
#if defined(__ARM_FEATURE_DOTPROD)
#define SDOTL(acc, w, x, l) vdotq_laneq_s32(acc, w, x, l)
#else
#define SDOTL(acc, w, x, l) sdotl_(acc, w, x, l)
static inline int32x4_t sdotl_(int32x4_t acc, int8x16_t w, int8x16_t x, int l) {
  int8_t W[16], X[16]; int32_t C[4]; vst1q_s8(W, w); vst1q_s8(X, x); vst1q_s32(C, acc);
  for (int i = 0; i < 4; i++) for (int k = 0; k < 4; k++) C[i] += (int)W[4 * i + k] * (int)X[4 * l + k];
  return vld1q_s32(C);
}
#endif
// one strip (16 columns) of one slice: f[jj] += the 4 columns 4 jj..4 jj + 3 over the slice's 128 k
static inline void q4m_strip(const uint8_t *cd, const __fp16 *at, const __fp16 *bt, const a4m_t *A, float32x4_t f[4]) {
  const uint8x16_t m4 = vdupq_n_u8(15);
  for (int sb = 0; sb < 4; sb++) {
    const a4m_t *B = A + sb; const int8x16_t h0 = vld1q_s8(B->hi), h1 = vld1q_s8(B->hi + 16), l0 = vld1q_s8(B->lo), l1 = vld1q_s8(B->lo + 16);
    int32x4_t ch[4], cl[4]; for (int j = 0; j < 4; j++) ch[j] = cl[j] = vdupq_n_s32(0);
    const uint8_t *c = cd + 256 * sb;                                    // p = 4 sb .. 4 sb + 3: k quads 0..7 of the sub-block
#define P4(PP, XH, XL, LA) for (int j = 0; j < 4; j++) { const uint8x16_t v = vld1q_u8(c + 64 * (PP) + 16 * j); \
      const int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(v, m4)), hn = vreinterpretq_s8_u8(vshrq_n_u8(v, 4)); \
      ch[j] = SDOTL(ch[j], lo, XH, LA); cl[j] = SDOTL(cl[j], lo, XL, LA); ch[j] = SDOTL(ch[j], hn, XH, LA + 1); cl[j] = SDOTL(cl[j], hn, XL, LA + 1); }
    P4(0, h0, l0, 0) P4(1, h0, l0, 2) P4(2, h1, l1, 0) P4(3, h1, l1, 2)
#undef P4
    const float16x8_t a01 = vld1q_f16(at + 16 * sb), a23 = vld1q_f16(at + 16 * sb + 8);
    const float32x4_t av[4] = {vcvt_f32_f16(vget_low_f16(a01)), vcvt_high_f32_f16(a01), vcvt_f32_f16(vget_low_f16(a23)), vcvt_high_f32_f16(a23)};
    for (int j = 0; j < 4; j++) f[j] = vfmaq_f32(f[j], vcvtq_f32_s32(vmlaq_n_s32(cl[j], ch[j], 256)), vmulq_n_f32(av[j], B->invs));
  }
  const float32x4_t sx = {A[0].sx, A[1].sx, A[2].sx, A[3].sx};
  for (int j = 0; j < 4; j++) {                                          // b: columns 4 j..4 j + 3, the 4 sub-blocks de-interleaved
    const float16x4x4_t b = vld4_f16(bt + 16 * j);
    f[j] = vfmaq_laneq_f32(f[j], vcvt_f32_f16(b.val[0]), sx, 0); f[j] = vfmaq_laneq_f32(f[j], vcvt_f32_f16(b.val[1]), sx, 1);
    f[j] = vfmaq_laneq_f32(f[j], vcvt_f32_f16(b.val[2]), sx, 2); f[j] = vfmaq_laneq_f32(f[j], vcvt_f32_f16(b.val[3]), sx, 3);
  }
}
// y [the group's real columns] = one group (48 columns, nsl slices) of a q4m stream times the activation
static inline void q4m_group(const uint8_t *g, int nsl, const a4m_t *A, float *y, int ncols) {
  float32x4_t f[12]; for (int i = 0; i < 12; i++) f[i] = vdupq_n_f32(0);
  const int ns = (ncols + 15) / 16;
  for (int sl = 0; sl < nsl; sl++) {
    const uint8_t *r = g + (size_t)Q4MSL * sl; const __fp16 *at = (const __fp16 *)(r + 3072), *bt = at + 192;
    for (int s = 0; s < ns; s++) q4m_strip(r + 1024 * s, at + 64 * s, bt + 64 * s, A + 4 * sl, f + 4 * s);
  }
  float t[48]; for (int i = 0; i < 12; i++) vst1q_f32(t + 4 * i, f[i]);
  memcpy(y, t, sizeof(float) * ncols);
}
// ne experts for one row, each from its gate / up / down q4m streams (any addresses: the NPU's weight buffers' cached view, or copies):
// out [H] = sum_e w[e] down_e(silu(gate_e x) * up_e x); FF columns of gate / up over K = H, H columns of down over K = FF
typedef struct { const uint8_t* const* g; const uint8_t* const* u; const uint8_t* const* d; int ne, ff, ngu, ngd; } m4_ctx;
static float m4_gu[MXE][2 * MFF], m4_h[MXE][MFF], m4_dn[MXE][H]; static a4m_t m4_A[H / 32], m4_B[MXE][MFF / 32];
static void m4_gu_job(int u, void* p) {   // unit: (expert, gate | up, QGG groups)
  m4_ctx* c = p; const int nb = (c->ngu + QGG - 1) / QGG, e = u / (2 * nb), w = (u / nb) & 1, b = u % nb, nsl = H / 128;
  for (int gi = b * QGG; gi < b * QGG + QGG && gi < c->ngu; gi++) { const int nc = c->ff - 48 * gi < 48 ? c->ff - 48 * gi : 48;
    q4m_group((w ? c->u[e] : c->g[e]) + (size_t)gi * nsl * Q4MSL, nsl, m4_A, m4_gu[e] + w * c->ff + 48 * gi, nc); }
}
static void m4_dn_job(int u, void* p) {   // unit: (expert, two groups of down)
  m4_ctx* c = p; const int per = (c->ngd + QGD - 1) / QGD, e = u / per, nsl = c->ff / 128;
  for (int gi = QGD * (u % per); gi < QGD * (u % per) + QGD && gi < c->ngd; gi++) {
    const int nc = H - 48 * gi < 48 ? H - 48 * gi : 48; q4m_group(c->d[e] + (size_t)gi * nsl * Q4MSL, nsl, m4_B[e], m4_dn[e] + 48 * gi, nc);
  }
}
static void m4_act(int e, void* p) { m4_ctx* c = p; const int ff = c->ff; for (int i = 0; i < ff; i++) { const float g = m4_gu[e][i]; m4_h[e][i] = g / (1.0f + expf(-g)) * m4_gu[e][ff + i]; } prep_act4m(m4_h[e], ff, m4_B[e]); }
static const float* m4_w; static float* m4_out; static int m4_ne;
static void m4_comb(int u, void* p) { (void)p; for (int i = u * 128; i < u * 128 + 128; i++) { float a = 0; for (int e = 0; e < m4_ne; e++) a += m4_w[e] * m4_dn[e][i]; m4_out[i] = a; } }
int moe_q4m(const uint8_t* const* g, const uint8_t* const* u, const uint8_t* const* d, const float* w, int ne, int ff, const float* x, float* out) {
  if (ne < 0 || ne > MXE || ff > MFF || ff % 128) return -1;
  if (ne == 0) { memset(out, 0, sizeof(float) * H); return 0; }
  m4_ctx c = {g, u, d, ne, ff, (ff + 47) / 48, (H + 47) / 48};
  prep_act4m(x, H, m4_A); par_for(ne * 2 * ((c.ngu + QGG - 1) / QGG), m4_gu_job, &c);
  par_for(ne, m4_act, &c);
  par_for(ne * ((c.ngd + QGD - 1) / QGD), m4_dn_job, &c);
  m4_w = w; m4_out = out; m4_ne = ne; par_for(H / 128, m4_comb, 0);
  return 0;
}
// one q4m GEMV (tests): y [n] = W x [k], W a q4m stream of n columns over k
int q4m_gemv(const uint8_t* wq, const float* x, float* y, int n, int k) {
  static a4m_t A[H / 32 * 8];
  if (k % 128 || k > H * 8) return -1;
  prep_act4m(x, k, A); for (int gi = 0; gi < (n + 47) / 48; gi++) q4m_group(wq + (size_t)gi * (k / 128) * Q4MSL, k / 128, A, y + 48 * gi, n - 48 * gi < 48 ? n - 48 * gi : 48);
  return 0;
}


// ---- Q8_0 GEMVs from the NPU's own q8f streams IN PLACE (QWEN4_Q8F, the default: no host copy of the mixers, the shared expert, the
// head's pool rows -- tinygrad extra/zhouyi/gemm_fp16.pack_b_group_q8f, ns 3, ks 32): a (48-row group, 128-k slice) is 6528 B: codes
// u = q + 128 [s 3][kk 32][a 4][b 4][k 4] (row 16 s + 4 a + b, k = 4 kk + k), then the GGUF's fp16 scales d [s][block 4][16 rows].
// The activation as prep_act4m's limbs (k order). Each row's arithmetic is dot8q8's to the bit: per 32-block the exact integer
// sum lo + 256 hi, then F = fma(F, (float) t, (float) d * invs) in block order -- the same outputs as the Q8_0 records' kernels.
#define Q8FSL 6528
static inline void q8f_rows(const uint8_t *g, int nsl, const a4m_t *A, float *y, int s0, int s1, int nr) {   // strips [s0, s1) -> y [nr]
  float32x4_t f[12]; for (int i = 0; i < 12; i++) f[i] = vdupq_n_f32(0);
  const uint8x16_t x80 = vdupq_n_u8(0x80);
  for (int sl = 0; sl < nsl; sl++) {
    const uint8_t *r = g + (size_t)Q8FSL * sl; const __fp16 *sc = (const __fp16 *)(r + 6144);
    for (int s = s0; s < s1; s++) {
      float32x4_t *F = f + 4 * (s - s0);
      for (int bl = 0; bl < 4; bl++) {
        const a4m_t *B = A + 4 * sl + bl; const int8x16_t h0 = vld1q_s8(B->hi), h1 = vld1q_s8(B->hi + 16), l0 = vld1q_s8(B->lo), l1 = vld1q_s8(B->lo + 16);
        int32x4_t ch[4], cl[4]; for (int a = 0; a < 4; a++) ch[a] = cl[a] = vdupq_n_s32(0);
        const uint8_t *c = r + 2048 * s + 512 * bl;                          // kk = 8 bl .. 8 bl + 7, 64 B each
#define KK(J, XH, XL, LA) for (int a = 0; a < 4; a++) { const int8x16_t w = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(c + 64 * (J) + 16 * a), x80)); \
          ch[a] = SDOTL(ch[a], w, XH, LA); cl[a] = SDOTL(cl[a], w, XL, LA); }
        KK(0, h0, l0, 0) KK(1, h0, l0, 1) KK(2, h0, l0, 2) KK(3, h0, l0, 3) KK(4, h1, l1, 0) KK(5, h1, l1, 1) KK(6, h1, l1, 2) KK(7, h1, l1, 3)
#undef KK
        const __fp16 *d = sc + 64 * s + 16 * bl;
        for (int a = 0; a < 4; a++) F[a] = vfmaq_f32(F[a], vcvtq_f32_s32(vmlaq_n_s32(cl[a], ch[a], 256)), vmulq_n_f32(vcvt_f32_f16(vld1_f16(d + 4 * a)), B->invs));
      }
    }
  }
  float t[48]; for (int i = 0; i < 4 * (s1 - s0); i++) vst1q_f32(t + 4 * i, f[i]);
  memcpy(y, t, sizeof(float) * nr);
}
// kind 2: stream w (rows [0, n0)) then w1 (rows [n0, n)); a unit = upu groups, or one strip of a group (strips: too few groups to share)
static void qf_job(qg_ctx* c, int u) {
  const int nsl = c->k / 128, g0n = (c->n0 + 47) / 48; const size_t gs = (size_t)nsl * Q8FSL; const a4m_t* A = c->A4;
  int ga = c->strips ? u / 3 : u * c->upu, gb = c->strips ? ga + 1 : ga + c->upu;
  for (int g = ga; g < gb && g < c->ng; g++) {
    const uint8_t* w; int r0, rows;
    if (g < g0n) { w = c->w + (size_t)g * gs; r0 = 48 * g; rows = c->n0 - r0; }
    else { const int h = g - g0n; w = c->w1 + (size_t)h * gs; r0 = c->n0 + 48 * h; rows = c->n - r0; }
    if (rows > 48) rows = 48;
    int s0 = 0, s1 = (rows + 15) / 16;
    if (c->strips) { s0 = u % 3; if (s0 >= s1) continue; s1 = s0 + 1; }
    const int nr = (rows < 16 * s1 ? rows : 16 * s1) - 16 * s0;
    q8f_rows(w, nsl, A, c->y + r0 + 16 * s0, s0, s1, nr);
  }
}
static int qf_ctx(qg_ctx* c, const uint8_t* w, int n0, const uint8_t* w1, int n, int k, const a4m_t* A, float* y) {   // -> its units
  memset(c, 0, sizeof *c); c->w = w; c->w1 = w1; c->n0 = n0; c->n = n; c->k = k; c->kind = 2; c->A4 = A; c->y = y;
  c->ng = (n0 + 47) / 48 + (n > n0 ? (n - n0 + 47) / 48 : 0); int upu = QG_UNIT / (int)((k / 128) * Q8FSL); if (upu < 1) upu = 1; c->upu = upu;
  const int nu = (c->ng + upu - 1) / upu; c->strips = nu < 2 * NT; return c->strips ? 3 * c->ng : nu;
}
static a4m_t qf_A[16384 / 32];
// y [n] = W x [k]: W = the q8f stream w (n0 rows) then w1 (n - n0 rows; w1 may be 0 when n == n0)
int q8f_gemv(const uint8_t* w, int n0, const uint8_t* w1, int n, const float* x, float* y, int k) {
  if (k > 16384 || k % 128 || n < n0 || (n > n0 && !w1)) return -1;
  prep_act4m(x, k, qf_A); qg_ctx c; const int nu = qf_ctx(&c, w, n0, w1, n, k, qf_A, y); par_for(nu, qg_job, &c); return 0;
}
// the shared expert from its q8f streams: gate (ff rows), up (ff rows), down (H rows over ff) -> out [H] (shexp_q8's arithmetic)
static a4m_t sx_A4[H / 32], sx_B4[MFF / 32];
int shexp_q8f(const uint8_t* sg, const uint8_t* su, const uint8_t* sd, int ff, const float* x, float* out) {
  if (ff > MFF || ff % 128) return -1;
  prep_act4m(x, H, sx_A4); qg_ctx c; int nu = qf_ctx(&c, sg, ff, su, 2 * ff, H, sx_A4, sx_gu); par_for(nu, qg_job, &c);
  for (int i = 0; i < ff; i++) { const float g = sx_gu[i]; sx_h[i] = g / (1.0f + expf(-g)) * sx_gu[ff + i]; }
  prep_act4m(sx_h, ff, sx_B4); nu = qf_ctx(&c, sd, H, 0, H, ff, sx_B4, out); par_for(nu, qg_job, &c); return 0;
}
// the head's argmax over a q8f stream's groups [g0, g0 + ng) (rows counted from group g0's first; rows >= nreal left out; the first row on
// ties) -> that row (its logit at *val): head_q8's values and choice
#define HFCH 4
static a4m_t hf_A[H / 32];
typedef struct { const uint8_t* w; int ng, nreal, nsl; } hf_ctx;
static void hf_job(int c_, void* p) {
  hf_ctx* x = p; const size_t gs = (size_t)x->nsl * Q8FSL; const int a = c_ * HFCH, e = a + HFCH < x->ng ? a + HFCH : x->ng; float bv = -INFINITY; int bi = -1; float o[48];
  for (int g = a; g < e; g++) { q8f_rows(x->w + (size_t)g * gs, x->nsl, hf_A, o, 0, 3, 48); for (int j = 0; j < 48; j++) if (o[j] > bv && 48 * g + j < x->nreal) { bv = o[j]; bi = 48 * g + j; } }
  hq_v[c_] = bv; hq_i[c_] = bi;
}
int head_q8f(const uint8_t* w, int g0, int ng, int nreal, int K, const float* x, float* val) {
  const int nch = (ng + HFCH - 1) / HFCH; if (nch > HQMAX || K > H || K % 128) return -1;
  prep_act4m(x, K, hf_A); hf_ctx c = {w + (size_t)g0 * (K / 128) * Q8FSL, ng, nreal, K / 128}; par_for(nch, hf_job, &c);
  float bv = -INFINITY; int bi = -1; for (int i = 0; i < nch; i++) if (hq_v[i] > bv) { bv = hq_v[i]; bi = hq_i[i]; }
  *val = bv; return bi;
}
// a hyper-connection matrix as prefill's fp16 rows from the decode's copy (hc_weight: kind 0 Q8_0 records, kind 1 BF16 rows) -> out [n][k]:
// fp16(float(q) float(d)) / fp16(bf16) -- the exact float32 value rounded once to nearest even, as numpy's M.f32(...).astype(float16)
typedef struct { const uint8_t* w; int kind, n, k; __fp16* out; } h16_ctx;
static void h16_job(int r4, void* p) {
  h16_ctx* c = p;
  for (int i = 4 * r4; i < 4 * r4 + 4 && i < c->n; i++) {
    __fp16* o = c->out + (size_t)i * c->k;
    if (c->kind == 1) { const uint16_t* b = (const uint16_t*)c->w + (size_t)i * c->k;
      for (int j = 0; j < c->k; j += 4) vst1_f16(o + j, vcvt_f16_f32(vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + j), 16)))); }
    else {
      const int nb = c->k / 32, p_ = (i % 4) / 2, half = i % 2;
      for (int b = 0; b < nb; b++) {
        const uint8_t* r = c->w + ((size_t)(i / 4) * nb + b) * Q8REC; const float d = (float)((const __fp16*)r)[i % 4];
        for (int t = 0; t < 4; t++) { const int8_t* q = (const int8_t*)(r + 8 + 64 * p_ + 16 * t + 8 * half);
          const int16x8_t q16 = vmovl_s8(vld1_s8(q));
          vst1_f16(o + 32 * b + 8 * t, vcvt_f16_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))), d)));
          vst1_f16(o + 32 * b + 8 * t + 4, vcvt_f16_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), d))); }
      }
    }
  }
}
void hc_f16(const uint8_t* w, int kind, int n, int k, __fp16* out) { h16_ctx c = {w, kind, n, k, out}; par_for((n + 3) / 4, h16_job, &c); }

// ---- the whole decode FFN in one call (QWEN4_EXP_POOL): the router (fp32 rows + the shared expert's gate row) -> softmax, the top k (the
// first index on ties), renormalised -> the k experts in place (q4m, above) + the shared expert (Q8_0 records) -> out [H] = sum_e w_e
// expert_e(x) + sigmoid(gate) shared(x). Five pool phases back to back, no host round trip between them (each is a par_for of two jobs).
typedef struct { int n1; job_fn f1; void* c1; job_fn f2; void* c2; } cat_ctx;
static void cat_job(int u, void* p) { cat_ctx* c = p; if (u < c->n1) c->f1(u, c->c1); else c->f2(u - c->n1, c->c2); }
static void par_for2(int n1, job_fn f1, void* c1, int n2, job_fn f2, void* c2) { cat_ctx c = {n1, f1, c1, f2, c2}; par_for(n1 + n2, cat_job, &c); }
static inline float dot32(const float* w, const float* x, int k) {
  float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
  for (int i = 0; i < k; i += 16) {
    a0 = vfmaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i)); a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    a2 = vfmaq_f32(a2, vld1q_f32(w + i + 8), vld1q_f32(x + i + 8)); a3 = vfmaq_f32(a3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}
typedef struct { const float* w; const float* x; float* y; int n; } rt_ctx;
static void rt_job(int u, void* p) { rt_ctx* c = p; for (int j = 8 * u; j < 8 * u + 8 && j < c->n; j++) c->y[j] = dot32(c->w + (size_t)j * H, c->x, H); }
static float fq_logit[512 + 1], fq_shd[H]; static int fq_top[MXE]; static float fq_w[MXE], fq_sg;
static const uint8_t* fq_g[MXE]; static const uint8_t* fq_u[MXE]; static const uint8_t* fq_d[MXE];
static void fq_comb(int u, void* p) { (void)p; for (int i = u * 128; i < u * 128 + 128; i++) { float a = fq_sg * fq_shd[i]; for (int e = 0; e < m4_ne; e++) a += fq_w[e] * m4_dn[e][i]; m4_out[i] = a; } }
// rw: [ne_all + 1][H] fp32 (the router's rows, then the shared gate's); base + off[t] + e * st[t]: expert e's gate / up / down q4m stream;
// sgu / sdn: the shared expert's records (2 ff rows over H / H rows over ff). top / w (may be 0): the routing, out.
static int ffn_q4m_(int f8, const float* rw, int ne_all, int topk, const uint8_t* base, const int64_t* off, const int64_t* st, const uint8_t* sgu, const uint8_t* sup,
            const uint8_t* sdn, int ff, const float* x, float* out, int* top, float* w) {
  if (ne_all > 512 || topk < 1 || topk > MXE - 1 || ff > MFF || ff % 128) return -1;
  // 1. the router's logits and the shared expert's gate | up (both from x alone)
  prep_act4m(x, H, m4_A); prep_act(x, H, sx_A);
  rt_ctx rc = {rw, x, fq_logit, ne_all + 1};
  const int per = 8, nq = (2 * ff + per - 1) / per; int upu = QG_UNIT / (per * (H * 34 / 32)); if (upu < 1) upu = 1;
  qg_ctx sg = {sgu, 0, 2 * ff, H, upu, sx_A, x, sx_gu}; int nsg = (nq + upu - 1) / upu;
  if (f8) nsg = qf_ctx(&sg, sgu, ff, sup, 2 * ff, H, m4_A, sx_gu);   // (m4_A: prep_act4m of the same x)
  par_for2((ne_all + 1 + 7) / 8, rt_job, &rc, nsg, qg_job, &sg);
  // 2. the routing (as the host's: softmax in fp32, the top k by probability, the first index on ties, renormalised), then the experts' gate | up
  float mx = fq_logit[0]; for (int i = 1; i < ne_all; i++) if (fq_logit[i] > mx) mx = fq_logit[i];
  static float pr[512]; float s = 0; for (int i = 0; i < ne_all; i++) { pr[i] = expf(fq_logit[i] - mx); s += pr[i]; }
  for (int i = 0; i < ne_all; i++) pr[i] /= s;
  float sw = 0;
  for (int t = 0; t < topk; t++) { int b = -1; for (int i = 0; i < ne_all; i++) { int used = 0; for (int q = 0; q < t; q++) used |= fq_top[q] == i; if (!used && (b < 0 || pr[i] > pr[b])) b = i; } fq_top[t] = b; sw += pr[b]; }
  for (int t = 0; t < topk; t++) { fq_w[t] = pr[fq_top[t]] / sw; fq_g[t] = base + off[0] + (int64_t)fq_top[t] * st[0]; fq_u[t] = base + off[1] + (int64_t)fq_top[t] * st[1]; fq_d[t] = base + off[2] + (int64_t)fq_top[t] * st[2]; }
  fq_sg = 1.0f / (1.0f + expf(-fq_logit[ne_all]));
  m4_ctx c = {fq_g, fq_u, fq_d, topk, ff, (ff + 47) / 48, (H + 47) / 48};
  par_for(topk * 2 * ((c.ngu + QGG - 1) / QGG), m4_gu_job, &c);
  // 3. the activations: the experts' (a job each) and the shared expert's (here)
  for (int i = 0; i < ff; i++) { const float g = sx_gu[i]; sx_h[i] = g / (1.0f + expf(-g)) * sx_gu[ff + i]; }
  if (f8) prep_act4m(sx_h, ff, sx_B4); else prep_act(sx_h, ff, sx_B); par_for(topk, m4_act, &c);
  // 4. the downs: the experts' and the shared expert's
  const int nqd = (H + per - 1) / per; int upd = QG_UNIT / (per * (ff * 34 / 32)); if (upd < 1) upd = 1;
  qg_ctx sd = {sdn, 0, H, ff, upd, sx_B, sx_h, fq_shd}; int nsd = (nqd + upd - 1) / upd;
  if (f8) nsd = qf_ctx(&sd, sdn, H, 0, H, ff, sx_B4, fq_shd);
  par_for2(topk * ((c.ngd + QGD - 1) / QGD), m4_dn_job, &c, nsd, qg_job, &sd);
  // 5. the sum
  m4_out = out; m4_ne = topk; par_for(H / 128, fq_comb, 0);
  if (top) memcpy(top, fq_top, sizeof(int) * topk);
  if (w) memcpy(w, fq_w, sizeof(float) * topk);
  return 0;
}

int ffn_q4m(const float* rw, int ne_all, int topk, const uint8_t* base, const int64_t* off, const int64_t* st, const uint8_t* sgu, const uint8_t* sdn,
            int ff, const float* x, float* out, int* top, float* w) { return ffn_q4m_(0, rw, ne_all, topk, base, off, st, sgu, 0, sdn, ff, x, out, top, w); }
// (QWEN4_Q8F) the shared expert from its q8f streams in place: sg / su / sd the gate / up / down streams
int ffn_q4mf(const float* rw, int ne_all, int topk, const uint8_t* base, const int64_t* off, const int64_t* st, const uint8_t* sg, const uint8_t* su,
             const uint8_t* sd, int ff, const float* x, float* out, int* top, float* w) { return ffn_q4m_(1, rw, ne_all, topk, base, off, st, sg, su, sd, ff, x, out, top, w); }

// ---- a DeltaNet mixer for one decode row in one call (QWEN4_GDN_FUSED): the in projection (Q8_0 records: q | k | v, then z) with the
// a / b rows (fp32) -> the conv over the ring + this row, the rule, the gated norm -> the out projection. The same jobs, in the same
// order, as q8_gemv + gemm32 + gdn_prep + gdn_chunk + gdn_onorm + q8_gemv: the same bytes out, without a host round trip between them.
static float gd_y[16384], gd_ab[256], gd_ext[4 * 16384], gd_q[64 * 128], gd_k[64 * 128], gd_v[128 * 128], gd_beta[128], gd_dec[128], gd_o[128 * 128];
static ablk_t gd_A[H / 32], gd_B[16384 / 32];
// win: nin rows over H (the first nin - NV 128 the conv's channels C, then z); wab [2 NV][H]; ring [3][C] (updated); S [NV][128][128]
// (updated); wout: H rows over NV 128 -> out [H]
static a4m_t gd_A4[H / 32], gd_B4[16384 / 32];
static int gdn_dec_(int f8, const uint8_t* win, int nin0, const uint8_t* win1, int nin, const float* wab, const float* cw, const float* A, const float* dt, const float* nw,
            const int* kh, float* ring, float* S, const uint8_t* wout, int NK, int NV, const float* m, float* out) {
  const int VD = NV * 128, C = nin - VD;
  if (nin > 16384 || C < 2 * NK * 128 || NK > 64 || NV > 128 || 2 * NV > 256) return -1;
  const int per = 8; int upu = QG_UNIT / (per * (H * 34 / 32)); if (upu < 1) upu = 1;
  if (f8) prep_act4m(m, H, gd_A4); else prep_act(m, H, gd_A);
  qg_ctx in = {win, 0, nin, H, upu, gd_A, m, gd_y}; gm32_ctx abc = {wab, m, gd_ab, 1, 2 * NV, H};
  int nin_u = (((nin + per - 1) / per) + upu - 1) / upu; if (f8) nin_u = qf_ctx(&in, win, nin0, win1, nin, H, gd_A4, gd_y);
  par_for2(nin_u, qg_job, &in, (2 * NV + 7) / 8, gm32_job, &abc);
  memcpy(gd_ext, ring, sizeof(float) * 3 * C); memcpy(gd_ext + 3 * C, gd_y, sizeof(float) * C); memcpy(ring, gd_ext + C, sizeof(float) * 3 * C);
  gp_ctx gp = {gd_ext, cw, gd_ab, A, dt, gd_q, gd_k, gd_v, gd_beta, gd_dec, C, NK, NV}; par_for(1, gp_job, &gp);
  gdn_ctx gc = {gd_q, gd_k, gd_v, gd_beta, gd_dec, kh, S, gd_o, 1, NV, NK}; par_for(NV, gdn_job, &gc);
  gn_ctx gn = {gd_o, gd_y + C, nw, NV}; par_for(NV, gn_job, &gn);
  if (f8) prep_act4m(gd_o, VD, gd_B4); else prep_act(gd_o, VD, gd_B); int upo = QG_UNIT / (per * (VD * 34 / 32)); if (upo < 1) upo = 1;
  qg_ctx oc = {wout, 0, H, VD, upo, gd_B, gd_o, out}; int no_u = (((H + per - 1) / per) + upo - 1) / upo; if (f8) no_u = qf_ctx(&oc, wout, H, 0, H, VD, gd_B4, out);
  par_for(no_u, qg_job, &oc);
  return 0;
}
int gdn_dec(const uint8_t* win, int nin, const float* wab, const float* cw, const float* A, const float* dt, const float* nw, const int* kh,
            float* ring, float* S, const uint8_t* wout, int NK, int NV, const float* m, float* out) { return gdn_dec_(0, win, nin, 0, nin, wab, cw, A, dt, nw, kh, ring, S, wout, NK, NV, m, out); }
// (QWEN4_Q8F) from the NPU's q8f streams in place: wq the qkv stream (nq rows), wz the z stream (the rest of nin), wout the o stream
int gdn_decf(const uint8_t* wq, int nq, const uint8_t* wz, int nin, const float* wab, const float* cw, const float* A, const float* dt, const float* nw, const int* kh,
            float* ring, float* S, const uint8_t* wout, int NK, int NV, const float* m, float* out) { return gdn_dec_(1, wq, nq, wz, nin, wab, cw, A, dt, nw, kh, ring, S, wout, NK, NV, m, out); }

// ---- the hyper-connections' post folded into the next pre (QWEN4_HC_FOLD): x += w[s] y per stream (as qwen4_ref.hc_post: the product
// rounded, then the sum -- no fused multiply-add, so the residual is numpy's to the bit), then hc_pre_q on it
#if defined(__clang__)
static void hc_post_(float* x, const float* y, const float* w) {
#pragma clang fp contract(off)
  for (int s = 0; s < HC; s++) for (int i = 0; i < H; i++) { const float t = w[s] * y[i]; x[s * H + i] = x[s * H + i] + t; }
}
#else
__attribute__((optimize("fp-contract=off"))) static void hc_post_(float* x, const float* y, const float* w) {
  for (int s = 0; s < HC; s++) for (int i = 0; i < H; i++) { const float t = w[s] * y[i]; x[s * H + i] = x[s * H + i] + t; }
}
#endif
void hc_post_pre_q(float* x, const float* y, const float* w, const float* nw, const uint8_t* wdi, int kdi, const uint8_t* wup, int kup, int ndi, float* m, float* inj) {
  hc_post_(x, y, w); hc_pre_q(x, nw, wdi, kdi, wup, kup, ndi, m, inj);
}

// ---- the device's layouts on the pool (the prefill: the conversions the NPU did at 0.3-0.6 GB/s, QWEN4_PF_POOLCONV) ----------------------
// The GEMM's C tiles [group][rb][s 3][i 3][cq 4][r 4][j 4] fp32 (group = 48 columns, a row block = 12 rows: row 4 i + r, column
// 48 g + 16 s + 4 cq + j) -> out [n][c] (rows32_src's copies). A unit = a row.
typedef struct { const float* ct; float* out; int nrb, c; } ctr_ctx;
static void ctr_job(int row, void* p) {
  ctr_ctx* c = p; int rb = row / 12, rr = row % 12, i = rr / 4, r = rr % 4; float* o = c->out + (size_t)row * c->c;
  for (int col = 0; col < c->c; col += 4) {
    const float* t = c->ct + ((size_t)((col / 48) * c->nrb + rb) * 3 + (col % 48) / 16) * 192 + (i * 4 + (col % 16) / 4) * 16 + 4 * r;
    vst1q_f32(o + col, vld1q_f32(t));
  }
}
void ct_rows(const float* ct, float* out, int nrb, int n, int c);
void ct_rows(const float* ct, float* out, int nrb, int n, int c) { ctr_ctx x = {ct, out, nrb, c}; par_for(n, ctr_job, &x); }

// x [n][c] fp32 -> the GEMM's A layout [c / (4 ks) slices][nrb][ks][i 3][r 4][k 4] fp16 (pack_a_slices; rows >= n are zeros): the
// conversion rounds to nearest even, as the device's CVT16. A unit = (slice, row block): 96 ks bytes, the device's one DMA.
typedef struct { const float* x; __fp16* a; int nrb, n, c, ks; } at_ctx;
static void at_job(int u, void* p) {
  at_ctx* c = p; int sl = u / c->nrb, rb = u % c->nrb, ks = c->ks; __fp16* a = c->a + (size_t)u * ks * 48;
  for (int kk = 0; kk < ks; kk++) for (int i = 0; i < 3; i++) for (int r = 0; r < 4; r++) {
    int row = rb * 12 + i * 4 + r; __fp16* d = a + kk * 48 + i * 16 + r * 4;
    if (row < c->n) vst1_f16(d, vcvt_f16_f32(vld1q_f32(c->x + (size_t)row * c->c + sl * 4 * ks + kk * 4))); else vst1_f16(d, vdup_n_f16(0));
  }
}
void a_tiles(const float* x, void* a, int nrb, int n, int c, int ks);
void a_tiles(const float* x, void* a, int nrb, int n, int c, int ks) { at_ctx t = {x, a, nrb, n, c, ks}; par_for(c / (4 * ks) * nrb, at_job, &t); }

// The expert slots' A (rms_gather_src at rb 1, inv = w = 1): slot s [c / 128 slices][32][i 3][r 4][k 4] fp16, its row 4 i + r the token
// row tok[12 s + 4 i + r] (-1: zeros). Slots >= nused are left as they are. A unit = (slot, slice).
typedef struct { const float* x; __fp16* a; const int* tok; int c; } ag_ctx;
static void ag_job(int u, void* p) {
  ag_ctx* c = p; int nsl = c->c / 128, s = u / nsl, sl = u % nsl; __fp16* a = c->a + (size_t)u * 32 * 48;
  for (int i = 0; i < 3; i++) for (int r = 0; r < 4; r++) {
    int t = c->tok[12 * s + 4 * i + r]; const float* x = t >= 0 ? c->x + (size_t)t * c->c + sl * 128 : 0;
    for (int kk = 0; kk < 32; kk++) { __fp16* d = a + kk * 48 + i * 16 + r * 4; if (x) vst1_f16(d, vcvt_f16_f32(vld1q_f32(x + 4 * kk))); else vst1_f16(d, vdup_n_f16(0)); }
  }
}
void a_gather(const float* x, void* a, const int* tok, int nused, int c);
void a_gather(const float* x, void* a, const int* tok, int nused, int c) { ag_ctx g = {x, a, tok, c}; par_for(nused * (c / 128), ag_job, &g); }

// The routed experts' weighted sum back to token rows (moe_scatter_src, x = 0): out [m][c] = sum_k w[t, k] C[ent[t, k]] in k order,
// ent = slot x er + row, the slot's C tiles hstride floats apart in the slots' nrb-row-block layout. fma: the device's contraction
// (s = fma(w, c, s)) or a product then a sum -- decided on the board against the device's bytes. A unit = a token row.
typedef struct { const float* ct; const float* w; const int* ent; float* out; int c, nrb, hstride, topk, er, fma; } ms_ctx;
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))                               // (gcc contracts vaddq(vmulq) into an fma: the fma = 0 arm must not)
#endif
static void ms_job(int t, void* p) {
  ms_ctx* c = p; const float* hb[16]; float32x4_t wk[16]; int K = c->topk;
  for (int k = 0; k < K; k++) { int e = c->ent[t * K + k], h = e / c->er, r = e % c->er, rr = r % 12;
    hb[k] = c->ct + (size_t)h * c->hstride + (r / 12) * 576 + ((rr / 4) * 4) * 16 + (rr % 4) * 4; wk[k] = vdupq_n_f32(c->w[t * K + k]); }
  float* o = c->out + (size_t)t * c->c;
  for (int col = 0; col < c->c; col += 4) {
    size_t co = ((size_t)(col / 48 * c->nrb) * 3 + (col % 48) / 16) * 192 + ((col % 16) / 4) * 16; float32x4_t s = vdupq_n_f32(0);
    if (c->fma) for (int k = 0; k < K; k++) s = vfmaq_f32(s, wk[k], vld1q_f32(hb[k] + co));
    else for (int k = 0; k < K; k++) s = vaddq_f32(s, vmulq_f32(wk[k], vld1q_f32(hb[k] + co)));
    vst1q_f32(o + col, vaddq_f32(vdupq_n_f32(0), s));
  }
}
void moe_scatter_rows(const float* ct, const float* w, const int* ent, float* out, int m, int c, int nrb, int hstride, int topk, int er, int fma);
void moe_scatter_rows(const float* ct, const float* w, const int* ent, float* out, int m, int c, int nrb, int hstride, int topk, int er, int fma) {
  ms_ctx s = {ct, w, ent, out, c, nrb, hstride, topk, er, fma}; par_for(m, ms_job, &s);
}

#include "q4_spec.c"   // the fast speculative decode's functions (qwen4_spec.py, QWEN4_SPEC_FAST=1): additions only
