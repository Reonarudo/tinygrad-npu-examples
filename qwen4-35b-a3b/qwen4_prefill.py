#!/usr/bin/env python3
"""Chunked prefill for Qwen4-35B-A3B: a chunk of up to M prompt tokens through every layer at once (qwen3moe_prefill's scheme on
qwen4_generate's Model; the device does every large product, the CPU pool the per-row and sequential parts).

  hyper-connections  the pool, all the chunk's rows at once (q4_pool hc_pre_rows: the fp16 matrices read once a chunk)
  GDN mixer          device: the q|k|v and z GEMMs of the chunk's rows (full GEMM layout) -> rows read back; host / pool: the a|b
                     projection, the causal conv over the ring, silu, the l2 norms, beta / decay, the delta rule over the chunk's
                     tokens (q4_pool gdn_chunk, a head a unit), the gated RMSNorm; device: the o GEMM
  QSA mixer          device: the q|gate and k|v GEMMs; host / pool: qwen4_generate.qsa_row per row (the host K / V cache, the
                     indexer); device: the o GEMM
  MoE                host: the router (fp32), softmax top 8 renormalised, the slots (an expert's tokens in slots of 12 rows) and
                     the shared expert's sigmoid gate; device: rms_gather (no norm) -> the slots' gate / up GEMMs (gemm_gs bsel over
                     the q4m streams: an expert's weights read once a slot) -> swiglu_slots -> down -> moe_scatter (each token's 8
                     results weighted); the shared expert's gate / up / down GEMMs over all rows
The DeltaNet states live on the host during the prompt and go to the device's state stacks / conv rings at the end (the decode's
layout: S [layer][head][k][v], the ring's raw q|k|v rows at slot position % 4). The prompt's last token goes through the decode step.

    python3 qwen4_prefill.py --ids 1,2,3,... [--chunk 96] [--max-new 8]     (prefill, then greedy decode, timed)
"""
import argparse, functools, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qwen4_generate as QGEN                                              # noqa: E402
import qwen4_npu as QN                                                     # noqa: E402
from qwen4_npu import R, OA, dtypes, dev, poke, peek, KS, NS, NE, TOPK, FF, H, HC, C_QKV   # noqa: E402
import qwen4_ref as R4                                                     # noqa: E402
import layer_kernels as MK                                              # noqa: E402
from qwen38_kernels import TILE, EXP, V, NT                               # noqa: E402
from tinygrad import Tensor                                                # noqa: E402
from tinygrad.engine.jit import TinyJit                                    # noqa: E402

CHUNK = int(os.environ.get("QWEN4_CHUNK", "0"))                           # rows a piece; 0: by the prompt's length (chunk_size)
def chunk_size(T):
  """A prompt of T tokens before its last: pieces of 95 rows (8 row blocks) up to 400 tokens, else 527 (44: the experts' weights read
  once a 527-row piece; the 3378-token needle 183 s at 192, 171 at 335, 158.5 at 527 without the overlap)."""
  return CHUNK or (95 if T <= 400 else 527)
JIT = os.environ.get("QWEN4_JIT", "1") != "0"
PROF = os.environ.get("QWEN4_PROF") == "1"
ER = 12                                                                    # an expert slot's rows (one row block, the GEMM's rows mode)
NGF, NGH = -(-FF // 48), -(-H // 48)                                       # groups of 48 columns: an expert's 512 (528 padded) rows, the 2048 hidden
OVERLAP = os.environ.get("QWEN4_OVERLAP", "1") == "1"                    # layer-major over the prompt, the device's graphs overlapping the pool's work (prompt_overlap)
QSA_ROWS = os.environ.get("QWEN4_QSA_ROWS", "1") != "0"                   # the chunk's QSA rows batched (q4_pool qsa_rows); 0: qwen4_generate.qsa_row a row at a time
POOLCONV = os.environ.get("QWEN4_PF_POOLCONV", "1") == "1"              # the graphs' layout conversions (rms_a, unpack, rms_gather, moe_scatter) on the CPU pool, inside the host's own copies
SCAT_FMA = int(os.environ.get("QWEN4_PF_SCATTER_FMA", "0"))               # (POOLCONV) the scatter's sum as fma(w, c, s): the device kernel's bytes decide
S_STEP = 32                                                                # the slot count a graph is built for, rounded up to this
# long prompts in bounded memory (each the same rows / sums as one pass over the whole prompt -- the outputs identical):
WIN = int(os.environ.get("QWEN4_PF_WIN", "16"))                           # the overlap's window, in pieces of M rows (all 40 layers a window, the states carried); 0: the whole prompt at once
PLE_ROWS = int(os.environ.get("QWEN4_PF_PLE_ROWS", "1024"))               # the n-gram branch in blocks of this many rows (its state carried); 0: the whole window at once
QSA_MB = int(os.environ.get("QWEN4_PF_QSA_MB", "64"))                    # qsa_rows in blocks of rows whose selection buffers (rows x the context, 8 B) stay under this many MB; 0: the piece at once


def swiglu_g_src(m_, nrb, real, compact, heads, hgroups, up_off):
  """swiglu_a32 for `heads` GEMM heads whose C tiles are `hgroups` groups of 48 apart (m_ = 512 columns used of hgroups * 48), the up
  half `up_off` columns after the gate's (in the same group indexing): head s's A (K = m_, the down GEMM's a_stride apart) =
  fp16(silu(g) u). A unit = (head, row block, slice part)."""
  assert m_ % 128 == 0; nsl = m_ // 128; rbr = -(-real // 12); iqr = min(3, -(-real // 4)) if rbr == 1 else 3; P = max(1, min(nsl, NT // max(1, rbr)))
  hsz = nsl * 32 * 16 * iqr if compact else nsl * nrb * 32 * 48
  obase, oel = ((f"s * {hsz} + sl * {32 * 16 * iqr}", f"(kq * {iqr} + i) * 16") if compact else (f"s * {hsz} + ((sl * {nrb} + rb) * 32) * 48", "(kq * 3 + i) * 16"))
  tile = lambda col: f"ct + ((({col}) / 48 * {nrb} + rb) * 3 + (({col}) % 48) / 16) * 192 + (i * 4 + (({col}) % 16) / 4) * 16"
  return V.FULL_H + TILE + EXP + f"""
__kernel void swiglu_g(__global half* restrict out, __global float* restrict ct, __global int* restrict nused, const int core_id) {{
  int nh = nused[0] < {heads} ? nused[0] : {heads};
  for (int u = core_id; u < nh * {rbr * P}; u += {NT}) {{
    int s = u / {rbr * P}, rb = (u / {P}) % {rbr}, part = u % {P};
    for (int sl = part; sl < {nsl}; sl += {P}) {{
      __global half* o = out + {obase};
      for (int i = 0; i < {iqr}; i++) for (int kq = 0; kq < 32; kq++) {{
        int col = s * {hgroups * 48} + sl * 128 + 4 * kq;
        __global float* g = {tile("col")}; __global float* p = {tile("col + %d" % up_off)};
        float8 t01 = sw(*(__global float8*)(g), *(__global float8*)(p)), t23 = sw(*(__global float8*)(g + 8), *(__global float8*)(p + 8));
        *(__global half16*)(o + {oel}) = CVT16(t01, t23);
      }}
    }}
  }}
}}"""


def poke_ns(t, a):
  """qwen4_npu.poke without the device-idle wait: for a buffer no queued or running graph reads or writes."""
  import ctypes
  a = np.ascontiguousarray(a); b = t.uop.base.buffer; b.ensure_allocated(); raw = b._buf
  assert a.nbytes <= b.nbytes and raw.va, (a.nbytes, b.nbytes); ctypes.memmove(raw.va, a.ctypes.data, a.nbytes)


def hc_post(hyper, out, w):
  """qwen4_ref.hc_post in place: hyper [n, HC H] += w [n, HC] (x) out [n, H]."""
  h = hyper.reshape(hyper.shape[0], HC, H)
  for s in range(HC): h[:, s] += w[:, s:s + 1] * out


def chunk_for(m, T):
  """The model's Chunk for a T-token prompt (made on first use, kept on the model: one per size)."""
  M = chunk_size(T); cs = m.__dict__.setdefault("_chunks", {})
  if M not in cs: cs[M] = Chunk(m, M)
  return cs[M]


class Chunk:
  def __init__(self, m, M=527):
    self.m, self.M = m, M; self.NRB = -(-(M + 1) // 24) * 2
    if self.NRB > 20: self.NRB = -(-self.NRB // 4) * 4                    # (the full layout's GEMM splits nrb > 20 into two even halves)
    self.ROWS = 12 * self.NRB
    self.KP = QN.Kernels4(self.NRB, self.ROWS, R.EPS, real=M); self.KE = QN.Kernels4(2, 24, R.EPS, real=ER)
    self.SMAX = NE + -(-TOPK * M // ER); KP, KE = self.KP, self.KE; csp, cse = QN.CS(KP), QN.CS(KE); S = self.SMAX
    z = lambda n_, dt=dtypes.float32: Tensor.zeros(n_, device=QN.DEV, dtype=dt).contiguous().realize()
    self.mP, self.oP, self.mF = KP.rows_buf("pm_in", H), KP.rows_buf("po_in", R.NV * R.DV), KP.rows_buf("pf_in", H)
    for k, n in (("qkv", C_QKV), ("z", R.NV * R.DV), ("o", H), ("q", R.NH * 2 * R.HD), ("kv", 2 * R.NKV * R.HD), ("sdn", H)): KP.buf(f"pct_{k}", -(-n // 48) * csp, dtypes.float32)
    KP.buf("pct_sgu", 2 * NGF * csp, dtypes.float32)
    inv = np.zeros(16 * self.ROWS, np.float32); inv[::16] = 1.0; self.inv = dev(inv); self.wones = dev(np.ones(H, np.float32))
    self.a_sl = z(S * KE.a_size(H), dtypes.uint16); self.a_sw = z(S * KE.a_size(FF), dtypes.uint16)
    self.ct_gu = z(2 * S * NGF * cse); self.ct_dn = z(S * NGH * cse)
    self.tok, self.sel_gu, self.sel_dn = z(ER * S, dtypes.int32), z(S, dtypes.int32), z(S, dtypes.int32)
    self.ent, self.wt, self.nused = z(self.ROWS * TOPK, dtypes.int32), z(self.ROWS * TOPK), z(16, dtypes.int32)
    self.one16 = dev(np.array([1] + [0] * 15, np.int32))
    self.d_gat = dev(MK.rms_gather_desc(H)); self.pmoe = KP.rows_buf("p_moe", H); self.pzero = KP.rows_buf("p_zero", H)
    poke(self.pzero, np.zeros((self.ROWS, H), np.float32))
    self.jits, self.jd = {}, Tensor.zeros(16, device=QN.DEV).contiguous().realize(); self.prof = {}
    m.gdn_host_init(); self.gl = m.gl                                      # (the DeltaNet's small weights, shared with the decode's host rule)
    self.router = {l: np.ascontiguousarray(m.sms[l]["router"], np.float32) for l in range(m.NL)}; self.shg = {l: np.ascontiguousarray(m.sms[l]["shexp_gate"], np.float32) for l in range(m.NL)}
    self.kh = m.kh                                                         # the packed (grouped) value heads: head h reads key head h / 2
    if POOLCONV:                                                           # the A layouts the pool writes (rms_a's outputs, here plain persistent buffers)
      assert not KP.compact, "QWEN4_PF_POOLCONV: the full layout (pieces of more than 12 rows)"
      self.aP, self.aO, self.aF = (KP.buf(t, KP.a_size(c), dtypes.uint16) for t, c in (("pa_h", H), ("pa_o", R.NV * R.DV), ("pa_hf", H)))
      for t in (self.aP, self.aO, self.aF): poke(t, np.zeros(t.shape[0], np.uint16))
    self.CT = dict(p_qkv=("pct_qkv", C_QKV), p_z=("pct_z", R.NV * R.DV), p_q=("pct_q", R.NH * 2 * R.HD), p_kv=("pct_kv", 2 * R.NKV * R.HD), p_mix=("pct_o", H), p_shx=("pct_sdn", H))

  # ---- the device graphs (keyed by the layer's slot parity and stream kinds: the views are the slot's, the weights mapped per layer)
  def gemm(self, K, W, k, a, out, heads=1, a_stride=0, c_stride=0, c_off=0, bsel=None, rows=None):
    q8, _, npad, Kd, _ = W.meta[k][:5]
    return OA.gemm_gs(a, W.st[k], ks=KS, ns=NS, nrb=K.nrb, nslices=Kd // (4 * KS), ngroups=npad // (16 * NS), heads=heads, a_stride=a_stride, c_stride=c_stride,
                      c_off=c_off, b8=True, bscale=True, q8=q8, piece=K.nrb if K.compact or K.nrb <= 20 else 0, rows=(K.real if K.compact else 0) if rows is None else rows,
                      bsel=bsel, out=out).realize()
  def f_in(self, l, _):
    KP = self.KP; Wl = self.m.Wl(l); a_h = self.aP if POOLCONV else KP.rms_a(self.mP, None, H, "pa_h", norm=False)
    if self.m.recur(l):
      self.gemm(KP, Wl, "qkv", a_h, KP.bufs["pct_qkv"]); g = self.gemm(KP, Wl, "z", a_h, KP.bufs["pct_z"])
      if POOLCONV: return g
      KP.unpack(KP.bufs["pct_qkv"], C_QKV, "p_qkv"); return KP.unpack(KP.bufs["pct_z"], R.NV * R.DV, "p_z")
    self.gemm(KP, Wl, "q", a_h, KP.bufs["pct_q"]); g = self.gemm(KP, Wl, "kv", a_h, KP.bufs["pct_kv"])
    if POOLCONV: return g
    KP.unpack(KP.bufs["pct_q"], R.NH * 2 * R.HD, "p_q"); return KP.unpack(KP.bufs["pct_kv"], 2 * R.NKV * R.HD, "p_kv")
  def f_out(self, l, _):
    KP = self.KP; Wl = self.m.Wl(l); a_o = self.aO if POOLCONV else KP.rms_a(self.oP, None, R.NV * R.DV, "pa_o", norm=False)
    g = self.gemm(KP, Wl, "o", a_o, KP.bufs["pct_o"]); return g if POOLCONV else KP.unpack(KP.bufs["pct_o"], H, "p_mix")
  def f_ffn(self, l, S, _):
    KP, KE = self.KP, self.KE; Wl = self.m.Wl(l); cse, csp = QN.CS(KE), QN.CS(KP)
    a_h = self.aF if POOLCONV else KP.rms_a(self.mF, None, H, "pa_hf", norm=False)   # the shared expert over all rows
    self.gemm(KP, Wl, "sgate", a_h, KP.bufs["pct_sgu"]); self.gemm(KP, Wl, "sup", a_h, KP.bufs["pct_sgu"], c_off=NGF * csp)
    k = KP.key(f"swiglu_g|{self.NRB}|{self.M}|1|{KP.compact}", swiglu_g_src(FF, self.NRB, self.M, KP.compact, 1, NGF, NGF * 48))   # (M <= 12: KP is compact, its A too)
    a_ss = KP.run(k, "pa_ss", KP.a_size(FF), dtypes.uint16, KP.bufs["pct_sgu"], self.one16)
    self.gemm(KP, Wl, "sdn", a_ss, KP.bufs["pct_sdn"])
    if not POOLCONV: KP.unpack(KP.bufs["pct_sdn"], H, "p_shx")
    # the routed experts: the slots' A, gate / up (bsel), swiglu, down, the weighted scatter
    if not POOLCONV: KP.call(f"rms_gather|{H}|{S}|1|True", MK.rms_gather_src(H, S, 1, nused=True), self.a_sl, self.mF, self.inv, self.wones, self.tok, self.d_gat, self.nused)
    self.gemm(KE, Wl, "gate", self.a_sl, self.ct_gu, heads=S, a_stride=KE.a_size(H), c_stride=NGF * cse, bsel=self.sel_gu, rows=12)
    self.gemm(KE, Wl, "up", self.a_sl, self.ct_gu, heads=S, a_stride=KE.a_size(H), c_stride=NGF * cse, c_off=S * NGF * cse, bsel=self.sel_gu, rows=12)
    k = KE.key(f"swiglu_g|2|{ER}|{S}", swiglu_g_src(FF, 2, ER, True, S, NGF, S * NGF * 48))
    OA.csrc_call(k, self.a_sw, self.ct_gu, self.nused).realize()
    g = self.gemm(KE, Wl, "down", self.a_sw, self.ct_dn, heads=S, a_stride=KE.a_size(FF), c_stride=NGH * cse, bsel=self.sel_dn, rows=12)
    if POOLCONV: return g
    return KP.call(f"moe_scatter|{H}|{self.M}", MK.moe_scatter_src(H, self.M, KE.nrb, NGH * cse, TOPK, ER), self.pmoe, self.pzero, self.ct_dn, self.wt, self.ent)
  def run(self, key, fn):
    t = time.perf_counter()
    if JIT:
      if key not in self.jits: self.jits[key] = TinyJit(fn)
      out = self.jits[key](self.jd)
    else: out = fn(None)
    if PROF: QN.Device[QN.DEV].synchronize(); self.prof[key[0]] = self.prof.get(key[0], 0.0) + time.perf_counter() - t
    return out

  # ---- the host / pool parts
  def tick(self, k, t):
    if PROF: self.prof[k] = self.prof.get(k, 0.0) + time.perf_counter() - t
  def rows(self, buf, n, c):
    return peek(buf).reshape(-1, c)[:n].copy()
  def poke_rows(self, buf, x, c, sync=True):
    y = np.zeros((self.ROWS, c), np.float32); y[:len(x)] = x; (poke if sync else poke_ns)(buf, y)
  # ---- the device's inputs and results (POOLCONV: the pool converts straight into / out of the device buffers' mappings)
  def put(self, which, x, sync=True):
    """The rows x as a graph's input: "m" the mixer's, "o" the o projection's, "f" the FFN's."""
    if not POOLCONV: return self.poke_rows(dict(m=self.mP, o=self.oP, f=self.mF)[which], x, x.shape[1], sync=sync)
    if sync: QN.Device[QN.DEV].synchronize()
    self.m.pool.a_tiles(x, QN._raw(dict(m=self.aP, o=self.aO, f=self.aF)[which]).va, self.NRB)
  def take(self, name, n):
    """The first n rows of a graph's result (the unpacked buffer's name: p_qkv, p_z, p_q, p_kv, p_mix, p_shx)."""
    ct, c = self.CT[name]
    if not POOLCONV: return self.rows(self.KP.bufs[name], n, c)
    b = QN._raw(self.KP.bufs[ct]); QN.Device[QN.DEV].raw.cache_invalidate(b); return self.m.pool.ct_rows(b.va, self.NRB, n, c)
  def take_moe(self, n):
    """The routed experts' weighted sum for the first n rows."""
    if not POOLCONV: return self.rows(self.pmoe, n, H)
    b = QN._raw(self.ct_dn); QN.Device[QN.DEV].raw.cache_invalidate(b)
    return self.m.pool.moe_scatter_rows(b.va, self._w[:n], self._ent[:n], n, H, self.KE.nrb, NGH * QN.CS(self.KE), TOPK, ER, SCAT_FMA)
  def gdn(self, l, m, qkv, z):
    """The chunk's DeltaNet on the host / pool (qwen4_ref.gdn in the packed head order) -> the o projection's input rows [n, NV DV]."""
    n = m.shape[0]; g = self.gl[l]; st = self.st[l]; t = time.perf_counter()
    P = self.m.pool; ab = P.gemm32(g["ab"], m)
    ext = np.concatenate([st["conv"], qkv]); st["conv"] = ext[-(R.CONV - 1):].copy()
    q, k, v, beta, dec = P.gdn_prep(ext, g["cw"], ab, g["A"], g["dt"], R.NK, R.NV)
    self.tick("gdn_prep", t); t = time.perf_counter()
    o = P.gdn_chunk(q, k, v, beta, dec, self.kh, st["S"]); self.tick("gdn_rule", t); t = time.perf_counter()
    o = P.gdn_onorm(o, z, g["nw"]); self.tick("gdn_prep", t)
    return o.reshape(n, -1)
  def qsa(self, l, qg, kv, x, p0):
    """qwen4_generate.qsa_row for the chunk's rows at once: the norms / RoPE / the K / V rows / the indexer's raw and pooled keys
    vectorised, then each row's selection and attention on the pool (q4_pool qsa_rows) -> the gated outputs [n, NH HD]."""
    c = self.m.qc[l]; n = qg.shape[0]; P = np.arange(p0, p0 + n); qg = qg.reshape(n, R.NH, 2 * R.HD); q, gate = qg[:, :, :R.HD], qg[:, :, R.HD:]
    q = R4.rope(R4.rms(q, c["qn"]), P); k = R4.rope(R4.rms(kv[:, :R.NKV * R.HD].reshape(n, R.NKV, R.HD), c["kn"]), P)
    c["K"][p0:p0 + n] = k; c["V"][p0:p0 + n] = kv[:, R.NKV * R.HD:].reshape(n, R.NKV, R.HD)
    G = R4.GROUP; g0, g1 = p0 // G, (p0 + n) // G                         # the groups completed by these rows: g0 .. g1 - 1 (re-pooled when partly earlier)
    RR = QGEN.RAW_ROWS if QGEN.RAW_RING else 0
    if RR:                                                                  # (QWEN4_RAW_RING: the last RR positions' rows, row p at p % RR)
      xr = self.m.pool.gemm16(c["ik"], x); a0 = (g0 * G) % RR
      rows = np.concatenate([c["raw"][a0:a0 + p0 - g0 * G], xr[:max(g1 * G - p0, 0)]]) if g1 > g0 else None
      for p in range(max(p0, p0 + n - RR), p0 + n): c["raw"][p % RR] = xr[p - p0]
    else: c["raw"][p0:p0 + n] = self.m.pool.gemm16(c["ik"], x); rows = c["raw"][g0 * G:g1 * G]
    if g1 > g0:
      gi = np.arange(g0, g1); pooled = rows.reshape(-1, G, R4.IDXD).mean(1)
      c["kg"][g0:g1] = R4.rope(R4.rms(pooled, c["ikn"])[:, None], gi * G)[:, 0]
    iq = None
    if (p0 + n) // G * G > R4.BUDGET: iq = R4.rope(R4.rms(self.m.pool.gemm16(c["iq"], x).reshape(n, R4.IDXH, R4.IDXD), c["iqn"]), P)
    kg = c["kg"][:max(g1, 1)]; stride = max(R4.BUDGET + G, p0 + n + 1) + kg.shape[0] + 1   # (a row reads only its own position's groups and keys: blocks of rows are exact)
    B = n if QSA_MB <= 0 else max(16, min(n, (QSA_MB << 20) // (8 * stride)))   # (the whole piece below ~50k tokens)
    o = np.concatenate([self.m.pool.qsa_rows(q[i:i + B], None if iq is None else iq[i:i + B], kg, c["K"], c["V"], p0 + i, R4.BUDGET, G) for i in range(0, n, B)])
    return (o * R4.sigmoid(gate)).reshape(n, -1).astype(np.float32)
  def route(self, l, m, sync=True):
    """The router (fp32, the reference's arithmetic) -> the slot tables poked; the shared expert's gate -> sg [n]."""
    n = m.shape[0]; r = self.m.pool.gemm32(self.router[l], m); pr = np.exp(r - r.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
    top = np.argsort(-pr, -1, kind="stable")[:, :TOPK]; wt = np.take_along_axis(pr, top, -1); wt /= wt.sum(-1, keepdims=True)
    S = self.SMAX; tok = np.full(ER * S, -1, np.int32); sg = np.full(S, -1, np.int32); sd = np.full(S, -1, np.int32)   # (unused slots: -1, no weights read)
    ent = np.zeros(self.ROWS * TOPK, np.int32); w = np.zeros(self.ROWS * TOPK, np.float32)
    meta = self.m.metas[l]; Sg, Sd = meta["gate"][4], meta["down"][4]
    flat = top.ravel(); order = np.argsort(flat, kind="stable"); es = flat[order]   # (token-major within an expert, as a loop over np.unique would)
    cnt = np.bincount(flat, minlength=NE); ns = -(-cnt // ER); base = np.concatenate([[0], np.cumsum(ns)[:-1]]); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rank = np.arange(len(flat)) - start[es]; slot = base[es] + rank // ER; row = rank % ER; s = int(ns.sum()); assert s <= S, (s, S)
    tok[ER * slot + row] = order // TOPK; ent[order] = ER * slot + row; w[order] = wt.ravel()[order]
    ex = np.repeat(np.arange(NE), ns); sg[:s], sd[:s] = ex * Sg, ex * Sd
    if POOLCONV:                                                          # the slots' A and the scatter's tables stay on the host
      if sync: QN.Device[QN.DEV].synchronize()
      self.m.pool.a_gather(m, QN._raw(self.a_sl).va, tok, s); self._ent, self._w = ent.reshape(-1, TOPK), w.reshape(-1, TOPK)
      for b_, a_ in ((self.sel_gu, sg), (self.sel_dn, sd), (self.nused, np.array([s] + [0] * 15, np.int32))): (poke if sync else poke_ns)(b_, a_)
    else:
      for b_, a_ in ((self.tok, tok), (self.sel_gu, sg), (self.sel_dn, sd), (self.ent, ent), (self.wt, w), (self.nused, np.array([s] + [0] * 15, np.int32))): (poke if sync else poke_ns)(b_, a_)
    return min(S, -(-s // S_STEP) * S_STEP), R4.sigmoid(self.m.pool.gemm32(self.shg[l][None], m)[:, 0])

  # ---- a chunk through the layers
  def begin(self):
    """A prompt's start: the host DeltaNet states from zero (the decode's stacks are written at the end)."""
    self.st = {l: dict(S=np.zeros((R.NV, R.DK, R.DV), np.float32), conv=np.zeros((R.CONV - 1, C_QKV), np.float32)) for l in self.gl}
  def chunk(self, toks, p0):
    """Tokens toks (n <= M) at positions p0 .. through the 40 layers (the host GDN states, the host K / V caches, the n-gram state
    advance) -> the 4-stream residual rows [n, HC H] before the final mixer."""
    m, n = self.m, len(toks); assert n <= self.M; m.cur_pos = p0
    hyper = np.tile(m.M.embed(toks), (1, HC)).astype(np.float32)
    for l in range(m.NL):
      sm = m.hc[l]; h16 = m.hc16[l]; par = (l % m.NSLOT, m.kind[l])
      if l in m.M.PLE_LAYERS: t = time.perf_counter(); hyper = hyper + m.ple(l, hyper, toks); self.tick("ple", t)
      t = time.perf_counter(); x, w = m.pool.hc_pre_rows(hyper, sm["hc_attn_norm"], h16["hc_attn_down_inject"], h16["hc_attn_up"]); self.tick("hc", t)
      t = time.perf_counter(); m.layer_w(l); self.put("m", x); self.tick("poke", t)
      self.run(("in", *par), functools.partial(self.f_in, l))
      if m.recur(l):
        t = time.perf_counter(); qkv, z = self.take("p_qkv", n), self.take("p_z", n); self.tick("peek", t)
        o = self.gdn(l, x, qkv, z)
      else:
        t = time.perf_counter(); qg, kv = self.take("p_q", n), self.take("p_kv", n); self.tick("peek", t)
        t = time.perf_counter(); o = self.qsa(l, qg, kv, x, p0) if QSA_ROWS else np.stack([m.qsa_row(l, qg[r], kv[r], x[r], p0 + r) for r in range(n)]); self.tick("qsa", t)
      t = time.perf_counter(); self.put("o", o); self.tick("poke", t)
      self.run(("out", *par), functools.partial(self.f_out, l)); t = time.perf_counter(); out = self.take("p_mix", n); self.tick("peek", t)
      t = time.perf_counter(); hc_post(hyper, out, w); self.tick("post", t)
      t = time.perf_counter(); x, w = m.pool.hc_pre_rows(hyper, sm["hc_ffn_norm"], h16["hc_ffn_down_inject"], h16["hc_ffn_up"]); self.tick("hc", t)
      t = time.perf_counter(); S, sgate = self.route(l, x); self.put("f", x); self.tick("route", t)
      self.run(("ffn", S, *par), functools.partial(self.f_ffn, l, S))
      t = time.perf_counter(); out = self.take_moe(n) + sgate[:, None] * self.take("p_shx", n); self.tick("peek", t)
      t = time.perf_counter(); hc_post(hyper, out, w); self.tick("post", t)
    return hyper
  def finish(self, P):
    """The host DeltaNet states -> the decode's state stacks and conv rings (positions P - 3 .. P - 1 in their ring slots)."""
    m = self.m
    if QGEN.GDN_HOST or m.mixq: m.gst = {l: dict(S=st["S"].copy(), conv=st["conv"].copy()) for l, st in self.st.items()}; return   # (the decode's rule on the host: the states stay there)
    SZ = R.NV * R.DK * R.DV; S_all = peek(m.Sall).copy(); C_all = peek(m.Call).copy()
    for l, i in m.gidx.items():
      if l >= m.NL: continue
      st = self.st[l]; S_all[i * SZ:(i + 1) * SZ] = st["S"].ravel()
      ring = C_all[i * R.CONV * m.CP:(i + 1) * R.CONV * m.CP].reshape(R.CONV, m.CP)
      for j in range(R.CONV - 1):
        p = P - (R.CONV - 1) + j
        if p >= 0: ring[p % R.CONV, :C_QKV] = st["conv"][j]
    poke(m.Sall, S_all); poke(m.Call, C_all)


def launch(ck, key, fn):
  """A graph replay (asynchronous: the jit's replay queues the job); the first two calls capture and run as before."""
  if JIT:
    if key not in ck.jits: ck.jits[key] = TinyJit(fn)
    return ck.jits[key](ck.jd)
  return fn(None)


def ple_blocks(n):
  """The n-gram branch's row blocks for n rows: PLE_ROWS each, no block of one row (Model.ple takes its fp16 decode path at n == 1)."""
  B = PLE_ROWS if PLE_ROWS > 0 else n; e = list(range(B, n, B)) + [n]
  if len(e) > 1 and e[-1] - e[-2] == 1: e.pop(-2)
  return list(zip([0] + e[:-1], e))


def prompt_overlap(m, ck, ids, a0=0, a1=None):
  """All but the prompt's last token, layer-major: a layer's pieces of ck.M rows through a pipeline of three ticks a piece. In a tick
  the main thread launches one device graph and waits for it while a worker thread does the host / pool work of another piece (the
  pool's calls and numpy's large operations release the GIL; the device wait polls an ioctl):
    T1: in(p)      || out(p-1)'s rows -> hc_post, the FFN's hc_pre, the routing (pokes: the FFN's input and tables)
    T2: ffn(p-1)   || in(p)'s rows -> the GDN / QSA rows of piece p (sequential in p: the states) -> the o input poked
    T3: out(p)     || ffn(p-1)'s rows -> the MoE combine, hc_post; the mixer's hc_pre of piece p+1 (its input poked)
  The device results are read on the main thread between ticks (nothing in flight); a worker's poke never touches the running graph's
  buffers. The prompt's positions a0 .. a1 - 1 (default all but its last token; the states from a0's predecessors carried) -> the residual
  rows [a1 - a0, HC H]."""
  from concurrent.futures import ThreadPoolExecutor
  ex = getattr(ck, "_ex", None) or ThreadPoolExecutor(1); ck._ex = ex
  sync = lambda: QN.Device[QN.DEV].synchronize()
  a1 = len(ids) - 1 if a1 is None else a1; T = a1 - a0; M = ck.M; P = -(-T // M); toks = list(ids[a0:a1]); m.cur_pos = a0
  if T == 0: return None
  hyper = np.tile(m.M.embed(toks), (1, HC)).astype(np.float32, copy=False); pr = [(p * M, min(T, (p + 1) * M)) for p in range(P)]
  tw = {}; tick = lambda k, t: tw.__setitem__(k, tw.get(k, 0.0) + time.perf_counter() - t)
  def run_tick(name, launch_fn, host_fn):
    t = time.perf_counter(); fut = ex.submit(host_fn) if host_fn is not None else None
    if launch_fn is not None: launch_fn()
    sync(); t1 = time.perf_counter()
    if fut is not None: fut.result()
    tick(name + "_dev", t); tw[name + "_hostwait"] = tw.get(name + "_hostwait", 0.0) + time.perf_counter() - t1
  for l in range(m.NL):
    sm = m.hc[l]; h16 = m.hc16[l]; par = (l % m.NSLOT, m.kind[l]); sync(); m.layer_w(l)
    if l in m.M.PLE_LAYERS:
      t = time.perf_counter()
      for b0, b1 in ple_blocks(T): hyper[b0:b1] += m.ple(l, hyper[b0:b1], toks[b0:b1])
      tick("ple", t)
    xa, wa, wf, sg, Sx = {}, {}, {}, {}, {}
    def hc_attn(p):
      a, b = pr[p]; xa[p], wa[p] = m.pool.hc_pre_rows(hyper[a:b], sm["hc_attn_norm"], h16["hc_attn_down_inject"], h16["hc_attn_up"])
      ck.put("m", xa[p], sync=False)
    def post_out(p, out):
      a, b = pr[p]; hc_post(hyper[a:b], out, wa.pop(p))
      x, wf[p] = m.pool.hc_pre_rows(hyper[a:b], sm["hc_ffn_norm"], h16["hc_ffn_down_inject"], h16["hc_ffn_up"])
      Sx[p], sg[p] = ck.route(l, x, sync=False); ck.put("f", x, sync=False)
    def mixpool(p, r1, r2):
      a, b = pr[p]; x = xa.pop(p)
      o = ck.gdn(l, x, r1, r2) if m.recur(l) else ck.qsa(l, r1, r2, x, a0 + a)
      ck.put("o", o, sync=False)
    def post_ffn(p, moe, shx, nxt):
      a, b = pr[p]; hc_post(hyper[a:b], moe + sg.pop(p)[:, None] * shx, wf.pop(p))
      if nxt is not None: hc_attn(nxt)
    hc_attn(0)
    for p in range(P + 1):
      n1 = pr[p - 1][1] - pr[p - 1][0] if p >= 1 else 0
      out = ck.take("p_mix", n1) if p >= 1 else None
      run_tick("T1", functools.partial(launch, ck, ("in", *par), functools.partial(ck.f_in, l)) if p < P else None,
               functools.partial(post_out, p - 1, out) if p >= 1 else None)
      if p < P:
        n = pr[p][1] - pr[p][0]
        r1, r2 = (ck.take("p_qkv", n), ck.take("p_z", n)) if m.recur(l) else (ck.take("p_q", n), ck.take("p_kv", n))
      S = Sx.pop(p - 1) if p >= 1 else None
      run_tick("T2", functools.partial(launch, ck, ("ffn", S, *par), functools.partial(ck.f_ffn, l, S)) if p >= 1 else None,
               functools.partial(mixpool, p, r1, r2) if p < P else None)
      moe, shx = (ck.take_moe(n1), ck.take("p_shx", n1)) if p >= 1 else (None, None)
      run_tick("T3", functools.partial(launch, ck, ("out", *par), functools.partial(ck.f_out, l)) if p < P else None,
               functools.partial(post_ffn, p - 1, moe, shx, p + 1 if p + 1 < P else None) if p >= 1 else (functools.partial(hc_attn, p + 1) if p + 1 < P else None))
  for k, v in tw.items(): ck.prof[k] = ck.prof.get(k, 0.0) + v
  return hyper


def prefill(m, ck, ids):
  if OVERLAP:
    ck.begin(); T = len(ids) - 1; W = WIN * ck.M if WIN > 0 else max(T, 1); a0 = 0
    while a0 < T:                                                          # (windows of whole pieces: the pieces are the one pass's; never a window of one row)
      a1 = min(T, a0 + W); a1 = T if T - a1 == 1 else a1; prompt_overlap(m, ck, ids, a0, a1); a0 = a1
    ck.finish(T); return m.step(ids[-1], T)
  return prefill_chunks(m, ck, ids)


def prefill_chunks(m, ck, ids):
  """The prompt through chunks of ck.M (all but its last token), the states handed to the decode, the last token by the step -> the
  first new token."""
  ck.begin(); p, n = 0, len(ids)
  while p < n - 1:
    k = min(ck.M, n - 1 - p); ck.chunk(ids[p:p + k], p); p += k
  ck.finish(n - 1)
  return m.step(ids[-1], n - 1)


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("--ids", required=True); ap.add_argument("--max-new", type=int, default=8)
  ap.add_argument("--tmax", type=int, default=512); ap.add_argument("--chunk", type=int, default=CHUNK); ap.add_argument("--repeat", type=int, default=1); a = ap.parse_args()
  ids = [int(t) for t in a.ids.split(",")]; m = QGEN.Model(tmax=max(a.tmax, len(ids) + a.max_new + 8)); ck = Chunk(m, a.chunk) if a.chunk else chunk_for(m, len(ids) - 1)
  for _ in range(a.repeat):
    m.reset(); ck.prof.clear(); t0 = time.perf_counter(); nxt = prefill(m, ck, ids); tp = time.perf_counter() - t0; out = [nxt]; pos = len(ids); t1 = time.perf_counter()
    while len(out) < a.max_new and out[-1] != QGEN.IM_END: out.append(m.step(out[-1], pos)); pos += 1
    td = time.perf_counter() - t1
    print("ids:", ",".join(map(str, out)), flush=True)
    if PROF: ck.prof["(unprofiled)"] = tp - sum(ck.prof.values())
    print(f"prefill {len(ids)} tokens in {tp:.1f} s ({len(ids) / tp:.2f} tok/s, chunks of {ck.M}); decode {len(out) - 1} tokens in {td:.1f} s ({(len(out) - 1) / max(td, 1e-9):.2f} tok/s)", flush=True)
    if PROF: print("prof:", " ".join(f"{k}={v:.2f}" for k, v in sorted(ck.prof.items(), key=lambda kv: -kv[1])), flush=True); ck.prof.clear()


if __name__ == "__main__": main()
