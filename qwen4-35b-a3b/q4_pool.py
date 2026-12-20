"""ctypes binding of q4_pool.c (built on first use, rebuilt when the source is newer): Qwen4's hyper-connection modules on the CPU pool."""
import ctypes, os, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
F32P, F16P = ctypes.POINTER(ctypes.c_float), ctypes.c_void_p
ATT_SPLIT = os.environ.get("QWEN4_ATT_SPLIT", "1") == "1"   # the QSA attention split over rows (flash-decoding; 0: a job a q head)


class Q8F:
  """A Q8_0 matrix as the NPU's own q8f stream(s), read in place (a weight buffer's cached view): stream p0 for rows [0, n0), stream p1
  for rows [n0, n) (p1 0 when n == n0), K = k; g0: the first group used (the head's pool share). No host bytes (nbytes 0, for the logs)."""
  __slots__ = ("p0", "n0", "p1", "n", "k", "g0")
  nbytes = 0
  def __init__(self, p0, n0, p1, n, k, g0=0): self.p0, self.n0, self.p1, self.n, self.k, self.g0 = int(p0), int(n0), int(p1 or 0), int(n), int(k), int(g0)
  def desc(self):
    """The int64 descriptor [p0, n0, p1, n, k, g0] q4_spec.c's q8f kernels take (q8fd_t) -- the caller keeps the array alive."""
    return np.array([self.p0, self.n0, self.p1, self.n, self.k, self.g0], np.int64)


class Pool:
  def __init__(self, workers=(6, 7, 8, 9, 10, 11)):
    so, src = os.path.join(HERE, "libq4_pool.so" if os.uname().sysname == "Linux" else "libq4_pool.dylib"), os.path.join(HERE, "q4_pool.c")   # (a Mac build never named as the board's)
    if not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(src), os.path.getmtime(os.path.join(HERE, "q4_spec.c"))):   # (q4_pool.c #includes q4_spec.c)
      subprocess.check_call(["gcc", "-O3", "-march=armv8.2-a+fp16+dotprod+i8mm", "-shared", "-fPIC", "-pthread", "-o", so, src, "-lm"] if os.uname().sysname == "Linux" else
                            ["cc", "-O3", "-shared", "-fPIC", "-o", so, src])
    L = self.L = ctypes.CDLL(so); L.hc_pre.restype = None; L.pool_stop.restype = None
    L.hc_pre.argtypes = [F32P, F32P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, F32P, F32P]   # (the fp16 pointers: never as C ints)
    L.pool_init.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    L.pool_gemv16.restype = None; L.pool_gemv16.argtypes = [ctypes.c_void_p, F32P, F32P, ctypes.c_int, ctypes.c_int]
    L.qsa_scores.restype = None; L.qsa_scores.argtypes = [F32P, F32P, F32P, ctypes.c_int]
    L.qsa_attend.restype = None; L.qsa_attend.argtypes = [F32P, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, F32P, F32P]
    L.qsa_attend1.restype = None; L.qsa_attend1.argtypes = L.qsa_attend.argtypes
    IP = ctypes.POINTER(ctypes.c_int)
    L.pool_gemm16.restype = None; L.pool_gemm16.argtypes = [ctypes.c_void_p, F32P, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.hc_pre_rows.restype = None; L.hc_pre_rows.argtypes = [F32P, F32P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, F32P, F32P, ctypes.c_int, F32P]
    L.gdn_chunk.restype = None; L.gdn_chunk.argtypes = [F32P] * 5 + [IP, F32P, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.qsa_rows.restype = None; L.qsa_rows.argtypes = [F32P, F32P, F32P, ctypes.c_void_p, ctypes.c_void_p, F32P, IP, F32P] + [ctypes.c_int] * 5
    L.pool_gemm16_mode.restype = None; L.pool_gemm16_mode.argtypes = [ctypes.c_int]; L.pool_gemm16_mode(int(os.environ.get("QWEN4_GEMM16_BLOCK", "0")))
    L.pool_gemm32.restype = None; L.pool_gemm32.argtypes = [F32P, F32P, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.gdn_prep.restype = None; L.gdn_prep.argtypes = [F32P] * 10 + [ctypes.c_int] * 4
    L.gdn_onorm.restype = None; L.gdn_onorm.argtypes = [F32P, F32P, F32P, ctypes.c_int, ctypes.c_int]
    L.q8_pack_raw.restype = None; L.q8_pack_raw.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    L.head_q8.restype = ctypes.c_int; L.head_q8.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, F32P, F32P]
    L.hc_pre_q.restype = None; L.hc_pre_q.argtypes = [F32P, F32P, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, F32P, F32P]
    L.shexp_q8.restype = ctypes.c_int; L.shexp_q8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, F32P, F32P]
    L.q8_gemv.restype = ctypes.c_int; L.q8_gemv.argtypes = [ctypes.c_void_p, F32P, F32P, ctypes.c_int, ctypes.c_int]
    PP = ctypes.POINTER(ctypes.c_void_p)
    L.moe_q4m.restype = ctypes.c_int; L.moe_q4m.argtypes = [PP, PP, PP, F32P, ctypes.c_int, ctypes.c_int, F32P, F32P]
    L.q4m_gemv.restype = ctypes.c_int; L.q4m_gemv.argtypes = [ctypes.c_void_p, F32P, F32P, ctypes.c_int, ctypes.c_int]
    L.ct_rows.restype = None; L.ct_rows.argtypes = [ctypes.c_void_p, F32P, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.a_tiles.restype = None; L.a_tiles.argtypes = [F32P, ctypes.c_void_p] + [ctypes.c_int] * 4
    L.a_gather.restype = None; L.a_gather.argtypes = [F32P, ctypes.c_void_p, IP, ctypes.c_int, ctypes.c_int]
    L.moe_scatter_rows.restype = None; L.moe_scatter_rows.argtypes = [ctypes.c_void_p, F32P, IP, F32P] + [ctypes.c_int] * 7
    self._m4 = np.empty(2048, np.float32)
    I64P = ctypes.POINTER(ctypes.c_int64)
    L.ffn_q4m.restype = ctypes.c_int; L.ffn_q4m.argtypes = [F32P, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, I64P, I64P, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, F32P, F32P,
                                                          ctypes.POINTER(ctypes.c_int), F32P]
    self._ftop, self._fw = np.zeros(16, np.int32), np.zeros(16, np.float32)
    L.hc_post_pre_q.restype = None; L.hc_post_pre_q.argtypes = [F32P, F32P, F32P, F32P, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, F32P, F32P]
    L.gdn_dec.restype = ctypes.c_int; L.gdn_dec.argtypes = [ctypes.c_void_p, ctypes.c_int] + [F32P] * 5 + [ctypes.POINTER(ctypes.c_int), F32P, F32P, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, F32P, F32P]
    VP, CI = ctypes.c_void_p, ctypes.c_int
    L.q8f_gemv.restype = CI; L.q8f_gemv.argtypes = [VP, CI, VP, CI, F32P, F32P, CI]
    L.shexp_q8f.restype = CI; L.shexp_q8f.argtypes = [VP, VP, VP, CI, F32P, F32P]
    L.head_q8f.restype = CI; L.head_q8f.argtypes = [VP, CI, CI, CI, CI, F32P, F32P]
    L.gdn_decf.restype = CI; L.gdn_decf.argtypes = [VP, CI, VP, CI] + [F32P] * 5 + [ctypes.POINTER(CI), F32P, F32P, VP, CI, CI, F32P, F32P]
    L.ffn_q4mf.restype = CI; L.ffn_q4mf.argtypes = [F32P, CI, CI, VP, I64P, I64P, VP, VP, VP, CI, F32P, F32P, ctypes.POINTER(CI), F32P]
    L.hc_f16.restype = None; L.hc_f16.argtypes = [VP, CI, CI, CI, VP]
    self._h16 = {}
    L.pool_spin.restype = None; L.pool_spin.argtypes = [ctypes.c_int]; L.pool_spin(int(os.environ.get("QWEN4_POOL_SPIN", "2000000")))   # idle workers' yields before they nap (ACCEPT 2000000: decode 9.1 vs 8.2 tok/s; 20000 the old)
    cpus = [0] + list(workers); assert L.pool_init(len(cpus), (ctypes.c_int * len(cpus))(*cpus)) == 0
    self.m, self.inj = np.zeros(2048, np.float32), np.zeros(4, np.float32)
  def hc_pre(self, x, nw, wdi, wup):
    """x [8192] f32, nw [8192] f32, wdi fp16 [ndi][8192] (contiguous), wup fp16 [8192][256] -> (m [2048], inj [4] or None)."""
    x = np.ascontiguousarray(x, np.float32); ndi = wdi.shape[0]
    self.L.hc_pre(x.ctypes.data_as(F32P), nw.ctypes.data_as(F32P), wdi.ctypes.data, wup.ctypes.data, ndi, self.m.ctypes.data_as(F32P),
                  self.inj.ctypes.data_as(F32P) if ndi > 256 else None)
    return self.m.copy(), (self.inj.copy() if ndi > 256 else None)
  def gemv16(self, w, x):
    """fp16 W [n][k] (contiguous) times x [k] -> y [n] float32."""
    x = np.ascontiguousarray(x, np.float32); y = np.empty(w.shape[0], np.float32)
    self.L.pool_gemv16(w.ctypes.data, x.ctypes.data_as(F32P), y.ctypes.data_as(F32P), w.shape[0], w.shape[1]); return y
  def qsa_scores(self, q, kg):
    """The indexer's scores of the pooled keys kg [ng, 128] (contiguous f32) for q [4, 128] -> [ng]."""
    q = np.ascontiguousarray(q, np.float32); sc = np.empty(kg.shape[0], np.float32)
    self.L.qsa_scores(q.ctypes.data_as(F32P), kg.ctypes.data_as(F32P), sc.ctypes.data_as(F32P), kg.shape[0]); return sc
  def qsa_attend(self, q, K, V, sel):
    """q [16, 256] f32 (normed, rotated); K / V fp16 caches [T][2][256] (contiguous); sel int32 rows -> o [16, 256]."""
    q = np.ascontiguousarray(q, np.float32); sel = np.ascontiguousarray(sel, np.int32); o = np.empty((16, 256), np.float32); scr = np.empty(16 * len(sel), np.float32)
    (self.L.qsa_attend if ATT_SPLIT else self.L.qsa_attend1)(q.ctypes.data_as(F32P), K.ctypes.data, V.ctypes.data, sel.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(sel), o.ctypes.data_as(F32P), scr.ctypes.data_as(F32P))
    return o
  def gemm16(self, w, x):
    """fp16 W [n][k] (contiguous) times the rows x [r][k] -> y [r][n] float32."""
    x = np.ascontiguousarray(x, np.float32); y = np.empty((x.shape[0], w.shape[0]), np.float32)
    self.L.pool_gemm16(w.ctypes.data, x.ctypes.data_as(F32P), y.ctypes.data_as(F32P), x.shape[0], w.shape[0], w.shape[1]); return y
  def hc_pre_rows(self, x, nw, wdi, wup):
    """hc_pre for the rows x [r][8192] -> (m [r][2048], inj [r][4] or None)."""
    x = np.ascontiguousarray(x, np.float32); r, ndi = x.shape[0], wdi.shape[0]; m = np.empty((r, 2048), np.float32); inj = np.empty((r, 4), np.float32)
    scr = np.empty(r * (2 * 8192 + ndi + 256), np.float32)
    self.L.hc_pre_rows(x.ctypes.data_as(F32P), nw.ctypes.data_as(F32P), wdi.ctypes.data, wup.ctypes.data, ndi, m.ctypes.data_as(F32P),
                       inj.ctypes.data_as(F32P) if ndi > 256 else None, r, scr.ctypes.data_as(F32P))
    return m, (inj if ndi > 256 else None)
  # ---- the device's layouts (the prefill's conversions on the pool; `ct` / `a` may be addresses of the device buffers' CPU mapping)
  @staticmethod
  def _adr(a): return a if isinstance(a, int) else a.ctypes.data
  def ct_rows(self, ct, nrb, n, c, out=None):
    """The GEMM's C tiles (groups of 48 columns, nrb row blocks) -> fp32 rows [n][c]."""
    out = np.empty((n, c), np.float32) if out is None else out; self.L.ct_rows(self._adr(ct), out.ctypes.data_as(F32P), nrb, n, c); return out
  def a_tiles(self, x, a, nrb, ks=32):
    """x fp32 [n][c] -> the GEMM's A layout (fp16, c / (4 ks) slices x nrb row blocks; rows past n zeros) at `a`."""
    x = np.ascontiguousarray(x, np.float32); self.L.a_tiles(x.ctypes.data_as(F32P), self._adr(a), nrb, x.shape[0], x.shape[1], ks)
  def a_gather(self, x, a, tok, nused):
    """The expert slots' A (12 rows a slot: token rows tok[12 s + r], -1 a zero row) for the first nused slots at `a`."""
    x = np.ascontiguousarray(x, np.float32); tok = np.ascontiguousarray(tok, np.int32)
    self.L.a_gather(x.ctypes.data_as(F32P), self._adr(a), tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nused, x.shape[1])
  def moe_scatter_rows(self, ct, w, ent, m, c, nrb, hstride, topk=8, er=12, fma=0):
    """out [m][c] = sum_k w[t, k] x the slots' C row ent[t, k] (moe_scatter's sum, k ascending)."""
    w = np.ascontiguousarray(w, np.float32); ent = np.ascontiguousarray(ent, np.int32); out = np.empty((m, c), np.float32)
    self.L.moe_scatter_rows(self._adr(ct), w.ctypes.data_as(F32P), ent.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), out.ctypes.data_as(F32P), m, c, nrb, hstride, topk, er, fma); return out
  def gdn_chunk(self, q, k, v, beta, dec, kh, S):
    """The gated delta rule over n tokens: q, k [n][NK][128] (q scaled; l2-normed), v [n][NV][128], beta / dec [n][NV], kh [NV]
    (a value head's key head), S [NV][128][128] float32 (updated in place) -> o [n][NV][128]."""
    c = lambda a: np.ascontiguousarray(a, np.float32); q, k, v, beta, dec = c(q), c(k), c(v), c(beta), c(dec); kh = np.ascontiguousarray(kh, np.int32)
    assert S.dtype == np.float32 and S.flags.c_contiguous; n, NK = q.shape[:2]; NV = v.shape[1]; o = np.empty((n, NV, 128), np.float32)
    self.L.gdn_chunk(*(a.ctypes.data_as(F32P) for a in (q, k, v, beta, dec)), kh.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), S.ctypes.data_as(F32P), o.ctypes.data_as(F32P), n, NV, NK)
    return o
  def qsa_rows(self, q, iq, kg, K, V, pos0, budget, group):
    """The chunk's QSA rows at pos0 ..: q [n, 16, 256] (normed, rotated), iq [n, 4, 128] or None (the indexer's queries: needed when a
    row is beyond the budget), kg [groups, 128] (every group a row may pick, complete), K / V fp16 [T][2][256] (rows <= pos0 + n - 1
    written) -> o [n, 16, 256]."""
    q = np.ascontiguousarray(q, np.float32); n = q.shape[0]; kg = np.ascontiguousarray(kg, np.float32)
    iq = np.zeros((n, 4, 128), np.float32) if iq is None else np.ascontiguousarray(iq, np.float32)
    stride = max(budget + group, pos0 + n + 1) + kg.shape[0] + 1   # (sel's tail holds the group ids while the selection is built)
    sel = np.empty((n, stride), np.int32); scr = np.empty((n, stride), np.float32); o = np.empty((n, 16, 256), np.float32)
    self.L.qsa_rows(q.ctypes.data_as(F32P), iq.ctypes.data_as(F32P), kg.ctypes.data_as(F32P), K.ctypes.data, V.ctypes.data, o.ctypes.data_as(F32P),
                    sel.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), scr.ctypes.data_as(F32P), pos0, n, budget, group, stride)
    return o
  def gemm32(self, w, x):
    """fp32 W [n][k] (contiguous) times the rows x [r][k] -> y [r][n]."""
    x = np.ascontiguousarray(x, np.float32); y = np.empty((x.shape[0], w.shape[0]), np.float32)
    self.L.pool_gemm32(w.ctypes.data_as(F32P), x.ctypes.data_as(F32P), y.ctypes.data_as(F32P), x.shape[0], w.shape[0], w.shape[1]); return y
  def gdn_prep(self, ext, cw, ab, A, dt, NK, NV):
    """ext [n + 3, C] (the ring's 3 rows, then the raw rows), cw [4, C], ab [n, 2 NV], A / dt [NV] -> q, k [n, NK, 128] (normed, q
    scaled), v [n, NV, 128], beta, dec [n, NV]."""
    c = lambda a: np.ascontiguousarray(a, np.float32); ext, ab = c(ext), c(ab); n, C = ext.shape[0] - 3, ext.shape[1]; assert C <= 16384
    q, k, v = np.empty((n, NK, 128), np.float32), np.empty((n, NK, 128), np.float32), np.empty((n, NV, 128), np.float32); beta, dec = np.empty((n, NV), np.float32), np.empty((n, NV), np.float32)
    self.L.gdn_prep(*(a.ctypes.data_as(F32P) for a in (ext, cw, ab, A, dt, q, k, v, beta, dec)), n, C, NK, NV); return q, k, v, beta, dec
  def gdn_onorm(self, o, z, nw):
    """o [n, NV, 128] (float32, contiguous: normed in place) * nw * sigmoid(z) -> o."""
    z = np.ascontiguousarray(z, np.float32); self.L.gdn_onorm(o.ctypes.data_as(F32P), z.ctypes.data_as(F32P), nw.ctypes.data_as(F32P), o.shape[0], o.shape[1]); return o
  def __del__(self):
    try: self.L.pool_stop()
    except Exception: pass

  def q8_records(self, rows, K):
    """Q8_0 rows (uint8 [n, K / 32 * 34], the GGUF's blocks) -> the pool's 4-row records (n padded to 8 rows with zeros)."""
    rows = np.ascontiguousarray(rows, np.uint8); n = rows.shape[0]; n8 = -(-n // 8) * 8
    if n8 != n: rows = np.concatenate([rows, np.zeros((n8 - n, rows.shape[1]), np.uint8)])
    out = np.empty(n8 // 4 * (K // 32) * 136, np.uint8); self.L.q8_pack_raw(rows.ctypes.data, n8, K // 32, rows.shape[1], out.ctypes.data); return out, n8
  def head_q8(self, rec, nrows, nreal, K, x):
    """The argmax over the records' first nreal rows of W x (Q8_0 W, x [K] float32) -> (row, its value)."""
    x = np.ascontiguousarray(x, np.float32); v = ctypes.c_float()
    if isinstance(rec, Q8F): i = self.L.head_q8f(rec.p0, rec.g0, (rec.n + 47) // 48 - rec.g0, nreal, K, x.ctypes.data_as(F32P), ctypes.byref(v))   # (rows from group g0's)
    else: i = self.L.head_q8(rec.ctypes.data, nrows, nreal, K, x.ctypes.data_as(F32P), ctypes.byref(v))
    assert i >= 0; return i, v.value
  def hc_f16(self, w, n, k, slot):
    """A hyper-connection matrix from hc_weight's (bytes, kind) as prefill's fp16 rows [n, k] (numpy's M.f32(...).astype(float16), bit for
    bit) in scratch `slot` (the last conversion's kept: a second ask for the same matrix costs nothing; the next conversion overwrites)."""
    hit = self._h16.get(slot)
    if hit is not None and hit[0] is w[0]: return hit[1]
    out = hit[1] if hit is not None and hit[1].shape == (n, k) else np.empty((n, k), np.float16)
    self.L.hc_f16(w[0].ctypes.data, w[1], n, k, out.ctypes.data); self._h16[slot] = (w[0], out); return out

  def hc_weight(self, M, name):
    """A hyper-connection matrix as the GGUF holds it -> (bytes, kind): Q8_0 -> the 4-row records (kind 0), BF16 -> its rows (kind 1)."""
    kd, dims, raw = M.raw(name); K, N = dims[0], dims[1]
    if kd == "Q8_0": return self.q8_records(np.asarray(raw).reshape(N, K // 32 * 34), K)[0], 0
    assert kd == "BF16" and N % 4 == 0, (name, kd, dims); return np.array(np.asarray(raw).view(np.uint8).reshape(N, 2 * K)), 1
  def hc_pre_q(self, x, nw, di, up):
    """hc_pre with the GGUF's own weights (di / up: hc_weight's (bytes, kind)) -> (m [H], the injection weights [HC])."""
    x = np.ascontiguousarray(x, np.float32)
    self.L.hc_pre_q(x.ctypes.data_as(F32P), nw.ctypes.data_as(F32P), di[0].ctypes.data, di[1], up[0].ctypes.data, up[1], 260, self.m.ctypes.data_as(F32P), self.inj.ctypes.data_as(F32P))
    return self.m.copy(), self.inj.copy()

  def hc_post_pre_q(self, x, y, w, nw, di, up):
    """x += w[s] y per stream (in place: x float32 [HC H], contiguous -- qwen4_ref.hc_post's arithmetic), then hc_pre_q(x) -> (m, inj)."""
    assert x.dtype == np.float32 and x.flags.c_contiguous; y = np.ascontiguousarray(y, np.float32); w = np.ascontiguousarray(w, np.float32)
    self.L.hc_post_pre_q(x.ctypes.data_as(F32P), y.ctypes.data_as(F32P), w.ctypes.data_as(F32P), nw.ctypes.data_as(F32P), di[0].ctypes.data, di[1], up[0].ctypes.data, up[1], 260,
                         self.m.ctypes.data_as(F32P), self.inj.ctypes.data_as(F32P))
    return self.m.copy(), self.inj.copy()

  def shexp_records(self, M, l):
    """The shared expert's Q8_0 matrices (the GGUF's) -> (gate | up records [2 FF rows], down records [H rows], FF)."""
    rows = lambda n: (lambda kd, dims, raw: (kd, dims, np.asarray(raw).reshape(dims[1], dims[0] // 32 * 34)))(*M.raw(n))
    kg, dg, g = rows(f"blk.{l}.ffn_gate_shexp.weight"); ku, du, u = rows(f"blk.{l}.ffn_up_shexp.weight"); kd, dd, d = rows(f"blk.{l}.ffn_down_shexp.weight")
    assert kg == ku == kd == "Q8_0", (kg, ku, kd); FF = dg[1]
    return self.q8_records(np.concatenate([g, u]), dg[0])[0], self.q8_records(d, dd[0])[0], FF
  def shexp_q8(self, gu, dn, FF, x):
    x = np.ascontiguousarray(x, np.float32); out = np.empty(2048, np.float32)
    if isinstance(gu, Q8F): assert self.L.shexp_q8f(gu.p0, gu.p1, dn.p0, FF, x.ctypes.data_as(F32P), out.ctypes.data_as(F32P)) == 0; return out
    assert self.L.shexp_q8(gu.ctypes.data, dn.ctypes.data, FF, x.ctypes.data_as(F32P), out.ctypes.data_as(F32P)) == 0; return out

  def q8_rows(self, M, name, rows=None, kperm=None):
    """A Q8_0 matrix's rows (the GGUF's bytes), optionally reordered (rows) and with K reordered in whole 32-blocks (kperm: the new
    order of the K columns, block-aligned) -> uint8 [n, K / 32 * 34]."""
    kd, dims, raw = M.raw(name); assert kd == "Q8_0", (name, kd); K, N = dims[0], dims[1]; r = np.asarray(raw).reshape(N, K // 32, 34)
    if rows is not None: r = r[rows]
    if kperm is not None: b = np.asarray(kperm).reshape(-1, 32); assert (b[:, 0] % 32 == 0).all() and (b == b[:, :1] + np.arange(32)).all(); r = r[:, b[:, 0] // 32]
    return np.ascontiguousarray(r).reshape(r.shape[0], -1)
  def q8_gemv(self, rec, n, k, x):
    """y [n] = W x (rec: q8_records of W [n, k], x [k] float32)."""
    x = np.ascontiguousarray(x, np.float32); y = np.empty(n, np.float32)
    if isinstance(rec, Q8F): assert (rec.n, rec.k) == (n, k) and self.L.q8f_gemv(rec.p0, rec.n0, rec.p1 or None, n, x.ctypes.data_as(F32P), y.ctypes.data_as(F32P), k) == 0; return y
    assert self.L.q8_gemv(rec.ctypes.data, x.ctypes.data_as(F32P), y.ctypes.data_as(F32P), n, k) == 0; return y
  def moe_q4m(self, g, u, d, w, x, ff=512):
    """The routed experts from the NPU's own q4m streams, in place: g / u / d the addresses of each expert's gate / up / down stream
    (the weight buffers' cached view), w [ne] their weights, x [H] float32 -> sum_e w[e] down_e(silu(gate_e x) up_e x) [H] (a view of a
    buffer the next call overwrites)."""
    ne = len(g); P = ctypes.c_void_p * max(ne, 1); w = np.ascontiguousarray(w, np.float32); x = np.ascontiguousarray(x, np.float32)
    assert self.L.moe_q4m(P(*g), P(*u), P(*d), w.ctypes.data_as(F32P), ne, ff, x.ctypes.data_as(F32P), self._m4.ctypes.data_as(F32P)) == 0
    return self._m4
  def q4m_gemv(self, wq, n, k, x):
    """y [n] = W x, W a q4m stream (an address) of n columns over k (tests)."""
    x = np.ascontiguousarray(x, np.float32); y = np.empty(n, np.float32)
    assert self.L.q4m_gemv(wq, x.ctypes.data_as(F32P), y.ctypes.data_as(F32P), n, k) == 0; return y
  def ffn_q4m(self, rw, base, off, st, sgu, sdn, x, topk=8, ff=512):
    """The decode FFN in one call: rw [NE + 1, H] fp32 (the router's rows, the shared gate's last); expert e's gate / up / down q4m
    streams at base + off[t] + e st[t] (int64 [3] each); sgu / sdn the shared expert's Q8_0 records -> (out [H], top [topk], w [topk])
    (views the next call overwrites)."""
    x = np.ascontiguousarray(x, np.float32)
    if isinstance(sgu, Q8F):
      assert self.L.ffn_q4mf(rw.ctypes.data_as(F32P), rw.shape[0] - 1, topk, base, off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                             sgu.p0, sgu.p1, sdn.p0, ff, x.ctypes.data_as(F32P), self._m4.ctypes.data_as(F32P),
                             self._ftop.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), self._fw.ctypes.data_as(F32P)) == 0
      return self._m4, self._ftop[:topk], self._fw[:topk]
    assert self.L.ffn_q4m(rw.ctypes.data_as(F32P), rw.shape[0] - 1, topk, base, off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), st.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                          sgu.ctypes.data, sdn.ctypes.data, ff, x.ctypes.data_as(F32P), self._m4.ctypes.data_as(F32P),
                          self._ftop.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), self._fw.ctypes.data_as(F32P)) == 0
    return self._m4, self._ftop[:topk], self._fw[:topk]
  def gdn_dec(self, win, nin, wab, cw, A, dt, nw, kh, ring, S, wout, NK, NV, m):
    """A DeltaNet mixer for one decode row in one call: win (q8_records, nin rows over H: the conv's channels, then z), wab [2 NV, H],
    cw [4, C], A / dt [NV], nw [128], kh [NV] int32, ring [3, C] and S [NV, 128, 128] (float32, contiguous, updated in place), wout
    (q8_records: H rows over NV 128), m [H] -> the mixer's output [H]."""
    m = np.ascontiguousarray(m, np.float32); out = np.empty(2048, np.float32)
    for a in (ring, S): assert a.dtype == np.float32 and a.flags.c_contiguous
    f = lambda a: a.ctypes.data_as(F32P)
    if isinstance(win, Q8F):
      assert win.n == nin and self.L.gdn_decf(win.p0, win.n0, win.p1, nin, f(wab), f(cw), f(A), f(dt), f(nw), kh.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), f(ring), f(S), wout.p0, NK, NV, f(m), f(out)) == 0
      return out
    assert self.L.gdn_dec(win.ctypes.data, nin, f(wab), f(cw), f(A), f(dt), f(nw), kh.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), f(ring), f(S), wout.ctypes.data, NK, NV, f(m), f(out)) == 0
    return out
