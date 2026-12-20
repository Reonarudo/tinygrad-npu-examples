#!/usr/bin/env python3
"""One Qwen4-35B-A3B layer on the NPU (decode: one row), from qwen4_pack.py's cache, gated against the numpy reference.

A layer's two blocks run on the device; the hyper-connections around them on the host (numpy, as qwen4_ref):
  mixer(m)  GDN: m's A package (no norm) -> the qkv and z GEMMs (q8f) -> gdn_tok3_q4 (the a | b projection on m as is, the sigmoid
            gate) -> the o GEMM -> the output row;  QSA: the q (q | gate per head) and k|v GEMMs -> attn_dec2 (q / k norms, partial
            RoPE, the cache, the sigmoid gate) -> the o GEMM (exact while the context fits QSA's 2048-token budget)
  ffn(m)    the router's GEMV on m -> the host's softmax / top 8 / renormalisation and the shared expert's gate -> gate and up of the
            8 experts (q4m, gemm_gs bsel) and the shared expert's (q8f) -> the qdot down GEMVs (kind "q4" / "q8", swiglu folded) ->
            moe_comb2 (sum_h w_h C_h, on a zero residual)

    python3 qwen4_npu.py --ids 1,2,3 --gate 0,1,3 [--tmax 512]   (the last id through those layers; the prefix states from the reference)
"""
import argparse, ctypes, copy, os, sys, time
import numpy as np
os.environ["QWEN_MODEL"] = "qwen3.5-35b-a3b"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser(os.environ.get("TG", os.path.join(HERE, "..", "tinygrad"))))
sys.path[:0] = [HERE, os.path.join(HERE, "_runtime")]
from tinygrad import Tensor, Device, dtypes                              # noqa: E402
from zy import OA                                                         # noqa: E402
import qwen38_ref as R                                                    # noqa: E402
from qwen38_kernels import ring_pitch, ATT_BT                             # noqa: E402
from qwen38_npu import Layers                                             # noqa: E402  (ab3 / adt: gdn_tok3's small-weight layouts)
import qdot_gemv as QG                                               # noqa: E402
from qwen4_kernels import Kernels4                                        # noqa: E402
import qwen4_ref as R4, qwen4_weights as QW                               # noqa: E402
from qwen4_pack import PERM, QK, _rows, OUT as CACHE                      # noqa: E402

DEV, NS, KS = "ZHOUYI", 3, 32
CS = lambda K: K.nrb * NS * 192
NE, TOPK, FF, H, HC, LR = 256, 8, 512, 2048, 4, 256
C_QKV = 2 * R.NK * R.DK + R.NV * R.DV


def dev(a, dt=None): return Tensor(np.ascontiguousarray(a), device=DEV, **({} if dt is None else {"dtype": dt})).realize()
def poke(t, a):
  Device[DEV].synchronize(); a = np.ascontiguousarray(a); b = t.uop.base.buffer; b.ensure_allocated(); raw = b._buf
  assert a.nbytes <= b.nbytes and raw.va, (a.nbytes, b.nbytes); ctypes.memmove(raw.va, a.ctypes.data, a.nbytes)
def peek(t): return OA.host_invalidate(t).numpy()
def _raw(t):
  b = t.uop.base.buffer; b.ensure_allocated(); return b._buf
def peek_head(t, n, dt=np.float32):
  """The first n elements of t's buffer: the device drained, only their pages invalidated and copied (peek reads the whole buffer
  through the non-cacheable mapping: 196 KB for a decode row)."""
  raw = Device[DEV].raw; raw.drain(); b = _raw(t); nb = n * np.dtype(dt).itemsize; nbp = min(b.map_bytes, -(-nb // 4096) * 4096)
  from tinygrad.runtime.autogen import aipu
  aipu.AIPU_IOCTL_BUF_CACHE_INVALID(raw.fd, pa=b.pa, dev_offset=b.dev_offset, bytes=nbp)
  out = np.empty(n, dt); ctypes.memmove(out.ctypes.data, b.va, nb); return out
def poke_head(t, a):
  """poke of the buffer's first a.nbytes (the rest left as is), after draining a job left in flight."""
  Device[DEV].raw.drain(); a = np.ascontiguousarray(a); raw = _raw(t)
  assert a.nbytes <= raw.map_bytes and raw.va, (a.nbytes, raw.map_bytes); ctypes.memmove(raw.va, a.ctypes.data, a.nbytes)


class LayerW:
  """Layer l's packed weights: `st` name -> device stream, `meta` name -> (q8, N, npad, K, S), `sm` the small tensors (numpy)."""
  def __init__(self, l, cache=CACHE):
    z = np.load(os.path.join(cache, f"L{l}_small.npz")); self.l = l
    self.meta = {str(k): tuple(int(v) for v in m) for k, m in zip(z["meta_names"], z["meta"])}
    self.sm = {k: z[k] for k in z.files if not k.startswith("meta")}
    self.st = {k: dev(np.fromfile(os.path.join(cache, f"L{l}_{k}.bin"), np.uint8)) for k in self.meta}


def gemm(K, W, k, a, n, out, heads=1, a_stride=0, c_stride=0, c_off=0, bsel=None):
  q8, _, npad, Kd, _ = W.meta[k]; ng = npad // (16 * NS)
  return OA.gemm_gs(a, W.st[k], ks=KS, ns=NS, nrb=K.nrb, nslices=Kd // (4 * KS), ngroups=ng, heads=heads, a_stride=a_stride, c_stride=c_stride,
                    c_off=c_off, b8=True, bscale=True, q8=q8, piece=K.nrb, rows=n, bsel=bsel, out=out).realize()


# ---- the hyper-connections on the host (qwen4_ref's math on the packed small tensors)

def hc_pre(sm, kind, hyper):
  hn = R4.grms(hyper, sm[f"hc_{kind}_norm"]); di = hn @ sm[f"hc_{kind}_down_inject"].astype(np.float32, copy=False).T
  g = R4.sigmoid(R4.silu(di[:, :LR] / HC) @ sm[f"hc_{kind}_up"].astype(np.float32, copy=False).T)
  return (g * hn).reshape(-1, HC, H).mean(1), 2.0 * R4.sigmoid(di[:, LR:] / HC)


class Layer:
  """Layer l's two device blocks with their own buffers and a one-layer state stack / cache."""
  def __init__(self, l, tmax, cache=CACHE):
    self.l, self.tmax = l, tmax; self.kind = "full" if (l + 1) % 4 == 0 else "linear"
    K = self.K = Kernels4(2, 24, R.EPS, real=1); self.R = 24; W = self.W = LayerW(l, cache); cs = CS(K); sm = W.sm
    self.ng_gu, self.ng_dn = W.meta["gate"][2] // 48, W.meta["down"][2] // 48
    self.sel_gu, self.sel_dn, self.wt = K.buf("sel_gu", 16, dtypes.int32), K.buf("sel_dn", 16, dtypes.int32), K.buf("moe_w", 12 * (TOPK + 1), dtypes.float32)
    self.router = dev(sm["router"]); self.shg = sm["shexp_gate"].astype(np.float64)
    self.min_, self.fin, self.zero, self.fout = K.rows_buf("m_in", H), K.rows_buf("f_in", H), K.rows_buf("zrow", H), K.rows_buf("f_out", H)
    poke(self.zero, np.zeros((self.R, H), np.float32))
    if self.kind == "linear":
      CP = self.CP = ring_pitch(C_QKV)
      self.Sall = K.buf("S_all", R.NV * R.DK * R.DV, dtypes.float32); self.Call = K.buf("C_all", R.CONV * CP, dtypes.float32)
      self.idx = K.buf("sidx0", 1, dtypes.int32); self.posb = K.buf("posb", 1, dtypes.int32)
      wab = np.concatenate([sm["linear_attn_in_proj_a_weight"], sm["linear_attn_in_proj_b_weight"]])      # no norm to fold: m is the input
      self.Wab = K.hold("Wab_all", dev(Layers.ab3(wab.astype(np.float32)))); self.Adt = K.hold("Adt_all", dev(Layers.adt(sm)))
      cw = sm["linear_attn_conv1d_weight"][:, 0, :].T.astype(np.float32)
      self.Cwt = K.hold("Cwt_all", dev(np.pad(cw, ((0, 0), (0, CP - C_QKV))))); self.Nw = K.hold("Nw_all", dev(sm["linear_attn_norm_weight"]))
      for k in ("qkv", "z", "o"): K.buf(f"ct_{k}", W.meta[k][2] // 48 * cs, dtypes.float32)
    else:
      ksz = (tmax + ATT_BT) * R.NKV * R.HD
      self.Kall, self.Vall = K.buf("K_all", ksz, dtypes.float32), K.buf("V_all", ksz, dtypes.float32); self.aix = K.buf("aidx0", 2, dtypes.int32)
      self.QN = K.hold("qn_all", dev(sm["q_norm"])); self.KN = K.hold("kn_all", dev(sm["k_norm"]))          # the GGUF's (+1 folded)
      inv = 1.0 / (R.THETA ** (np.arange(0, R.ROT, 2, dtype=np.float64) / R.ROT)); f = np.arange(tmax, dtype=np.float64)[:, None] * inv[None]; emb = np.concatenate([f, f], -1)
      self.ROPE = K.hold("rope_tab", dev(np.concatenate([np.cos(emb), np.sin(emb)], -1).astype(np.float32).ravel()))
      for k in ("q", "kv", "o"): K.buf(f"ct_{k}", W.meta[k][2] // 48 * cs, dtypes.float32)

  def set_state(self, st, p0):
    """The reference's prefix state for this layer (qwen4_ref's tiled V order -> the kernels' grouped order)."""
    if self.kind == "linear":
      poke(self.Sall, st["S"][PERM].astype(np.float32).reshape(-1))
      conv = np.concatenate([st["conv"][:, :QK], st["conv"][:, QK:][:, _rows(R.DV)]], 1); ring = np.zeros((R.CONV, self.CP), np.float32)
      for j in range(R.CONV - 1): ring[(p0 - (R.CONV - 1) + j) % R.CONV, :C_QKV] = conv[j]
      poke(self.Call, ring.reshape(-1)); poke(self.idx, np.array([0], np.int32))
    else:
      Kc, Vc = st["kv"]; kk = np.zeros((self.tmax + ATT_BT, R.NKV, R.HD), np.float32); vv = np.zeros_like(kk); kk[:p0], vv[:p0] = Kc[:p0], Vc[:p0]
      poke(self.Kall, kk.reshape(-1)); poke(self.Vall, vv.reshape(-1))

  def mixer(self, m, pos):
    """m [H] (the block input) at position pos -> the mixer's output row [H]."""
    K, W = self.K, self.W; x = np.zeros((self.R, H), np.float32); x[0] = m; poke(self.min_, x)
    a_h = K.rms_a(self.min_, None, H, "a_h", norm=False)
    if self.kind == "linear":
      poke(self.posb, np.array([pos], np.int32))
      ct_qkv = gemm(K, W, "qkv", a_h, 1, K.bufs["ct_qkv"]); ct_z = gemm(K, W, "z", a_h, 1, K.bufs["ct_z"])
      a_o = K.gdn_tok3_q4(self.Sall, self.Call, self.idx, self.posb, ct_qkv, ct_z, self.min_, self.Wab, self.Adt, self.Cwt, self.Nw, R.NV, R.NK, R.DK, R.DV, C_QKV, R.CONV, H)
    else:
      poke(self.aix, np.array([0, pos], np.int32))
      ct_q = gemm(K, W, "q", a_h, 1, K.bufs["ct_q"]); ct_kv = gemm(K, W, "kv", a_h, 1, K.bufs["ct_kv"])
      q_rows = K.unpack(ct_q, R.NH * 2 * R.HD, "q_rows"); kv_rows = K.unpack(ct_kv, 2 * R.NKV * R.HD, "kv_rows")
      oc = K.attn_dec2(q_rows, kv_rows, self.QN, self.KN, self.ROPE, self.Kall, self.Vall, self.aix, R.NH, R.NKV, R.HD, self.tmax, R.ROT)
      a_o = K.rms_a(oc, None, R.NH * R.HD, "a_o", norm=False)
    return peek(K.unpack(gemm(K, W, "o", a_o, 1, K.bufs["ct_o"]), H, "mix_out")).reshape(-1, H)[0].copy()

  KIND = {5: "q4", 2: "q8"}

  def route(self, m):
    """The router on the device; the softmax / top 8 / renormalisation and the shared expert's sigmoid gate on the host."""
    lg = peek(self.K.gemv(self.fin, self.router, H, NE, "rlog", norm=False)).reshape(self.R, NE)[0].astype(np.float64)
    p = np.exp(lg - lg.max()); p /= p.sum(); top = np.argsort(-p, kind="stable")[:TOPK]; w = p[top]; w /= w.sum()
    return top, w, 1.0 / (1.0 + np.exp(-(m.astype(np.float64) @ self.shg)))

  def ffn(self, m):
    """m [H] -> the MoE block's output row [H] (the routed experts and the gated shared expert; no residual)."""
    K, W = self.K, self.W; cs = CS(K); gs = self.ng_gu * cs; NP = QG.qgemvk_np(H)
    x = np.zeros((self.R, H), np.float32); x[0] = m; poke(self.fin, x)
    top, w, sg = self.route(m); self.last_route = (top, w, sg)
    poke(self.sel_gu, np.array(list(top * W.meta["gate"][4]) + [0] * (16 - TOPK), np.int32))
    poke(self.sel_dn, np.array(list(top * W.meta["down"][4]) + [-1] * (16 - TOPK), np.int32))
    wt = np.zeros(12 * (TOPK + 1), np.float32); wt[0] = sg; wt[1:TOPK + 1] = w; poke(self.wt, wt)
    a_f = K.rms_a(self.fin, None, H, "a_f", norm=False)
    ct_g = K.buf("ct_g8", TOPK * gs, dtypes.float32); ct_u = K.buf("ct_u8", TOPK * gs, dtypes.float32); ct_sg = K.buf("ct_sg", gs, dtypes.float32); ct_su = K.buf("ct_su", gs, dtypes.float32)
    gemm(K, W, "gate", a_f, 1, ct_g, heads=TOPK, c_stride=gs, bsel=self.sel_gu); gemm(K, W, "up", a_f, 1, ct_u, heads=TOPK, c_stride=gs, bsel=self.sel_gu)
    gemm(K, W, "sgate", a_f, 1, ct_sg); gemm(K, W, "sup", a_f, 1, ct_su)
    rows = [K.unpack(ct_g, FF, f"g{h}", goff=h * self.ng_gu)[0] for h in range(TOPK)] + [K.unpack(ct_u, FF, f"u{h}", goff=h * self.ng_gu)[0] for h in range(TOPK)]
    xs8 = K.buf("xs8", 2 * TOPK * FF, dtypes.float32).assign(Tensor.cat(*rows)).realize()
    xs1 = K.buf("xs1", 2 * FF, dtypes.float32).assign(Tensor.cat(K.unpack(ct_sg, FF, "g_sh")[0], K.unpack(ct_su, FF, "u_sh")[0])).realize()
    y_dn = K.buf("y_dn", (TOPK + 1) * NP, dtypes.float32); kd = self.KIND[W.meta["down"][0]]
    K.call(f"qgemv|down|{kd}|{H}|{FF}|{TOPK}", QG.qgemvk_src(kd, H, FF, heads=TOPK, act="swiglu", gu_np=FF, yoff=NP), y_dn, y_dn, W.st["down"], self.sel_dn,
           K.desc(f"q_desc|{kd}|{FF}", lambda: QG.qgemvk_desc(kd, FF)), y_dn, xs8, self.fin)
    sel1 = K.buf("sel1", 16, dtypes.int32); poke(sel1, np.array([0] + [-1] * 15, np.int32))
    K.call(f"qgemv|sdn|q8|{H}|{FF}", QG.qgemvk_src("q8", H, FF, heads=1, act="swiglu", gu_np=FF), y_dn, y_dn, W.st["sdn"], sel1,
           K.desc(f"q_desc|q8|{FF}", lambda: QG.qgemvk_desc("q8", FF)), y_dn, xs1, self.fin)
    out = K.call(f"moe_comb2|{H}|{NP}|{TOPK + 1}", QG.moe_comb2_src(H, NP, TOPK + 1, nt=4), self.fout, self.zero, y_dn, self.wt,
                 K.desc(f"moe_comb2_desc|{H}|{NP}|{TOPK + 1}", lambda: QG.moe_comb2_desc(H, NP, TOPK + 1)))
    return peek(out).reshape(self.R, H)[0].copy()


def rel(a, b): return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("--gguf", default=QW.DEFAULT); ap.add_argument("--cache", default=CACHE)
  ap.add_argument("--ids", required=True); ap.add_argument("--gate", default="0,1,3", help="layers: a list (0,3) or a range (0-39)")
  ap.add_argument("--tmax", type=int, default=512); ap.add_argument("--tol", type=float, default=5e-3); a = ap.parse_args()
  ids = [int(v) for v in a.ids.split(",")]; p0 = len(ids) - 1
  layers = list(range(int(a.gate.split("-")[0]), int(a.gate.split("-")[1]) + 1)) if "-" in a.gate else [int(v) for v in a.gate.split(",")]
  t0 = time.perf_counter(); M = QW.Model(a.gguf); states = {}; R4.forward(M, ids[:p0], 0, states)
  st2 = copy.deepcopy(states); R4.TRACE = {}; R4.forward(M, ids[p0:], p0, st2); T = R4.TRACE; R4.TRACE = None
  print(f"numpy reference, {len(ids)} tokens: {time.perf_counter() - t0:.0f} s", flush=True); worst = 0.0
  for l in layers:
    t0 = time.perf_counter(); L = Layer(l, a.tmax, a.cache); tl = time.perf_counter() - t0; L.set_state(states[l], p0)
    m = T[f"hc_mixed-{l}a"][0]; want = T[f"{'linear_attn_out' if L.kind == 'linear' else 'attn_output'}-{l}"][0]
    t0 = time.perf_counter(); o = L.mixer(m, p0); t1 = time.perf_counter(); ra = rel(o, want)
    m2 = T[f"hc_mixed-{l}f"][0]; want2 = T[f"ffn_out-{l}"][0]; f = L.ffn(m2); t2 = time.perf_counter(); rf = rel(f, want2)
    rr = m2 @ L.W.sm["router"].T; pr = np.exp(rr - rr.max()); top_ref = np.sort(np.argsort(-pr, kind="stable")[:TOPK]); same = bool((np.sort(L.last_route[0]) == top_ref).all())
    print(f"layer {l:2d} ({L.kind}): mixer rel err {ra:.3g} ({(t1 - t0) * 1e3:.0f} ms) | ffn rel err {rf:.3g} ({(t2 - t1) * 1e3:.0f} ms), experts "
          f"{'= the reference' if same else f'{sorted(L.last_route[0].tolist())} vs {top_ref.tolist()}'} | load {tl:.1f} s | finite {bool(np.isfinite(o).all() and np.isfinite(f).all())}", flush=True)
    worst = max(worst, ra if np.isfinite(ra) else np.inf, rf if np.isfinite(rf) else np.inf); del L
  print(f"GATE {'PASS' if worst < a.tol else 'FAIL'}: worst rel err {worst:.3g} over layers {layers}", flush=True)


if __name__ == "__main__": main()
