"""Fast speculative decoding (QWEN4_SPEC_FAST, the default): one MTP draft a pass, verified by a 2-row pass on the CPU pool -- exact greedy
(the outputs are plain decoding's, token for token; only the drafts' arithmetic differs, and a draft is only ever compared).

    python3 qwen4_generate.py "a prompt" --max-new 256          # QWEN4_SPEC_FAST=0: plain decoding; QWEN4_D4=0: the Q8 draft head

The path (ported from the decode cycles 1-16d, prior development, where each piece was gated bit for bit against
the 1-row calls and A/B'd on the board; its arm there: cache+hcs+ehf+rpc+mtpp+h2k+hcg+bkg+qsc+lpk+lpx[+d4]):

  prefill    the default chunked prefill (qwen4_prefill.prompt_overlap, its residual rows kept), the last token by Model.step
  warmup     the MTP layer's QSA cache over the prompt as batched cache-only writers (the eh projection factored: W_e en + W_h hn), the
             prefill's own q|kv graph for layer NL -- the drafts' state only
  pass       rows [t at pos, d at pos + 1] through the 40 layers: the layer loop in C (q4_spec.c trunk2: the HC calls, the 2-row block
             calls -- DeltaNet / QSA / experts, each weight tile read once for both rows -- and the QSA host work, qsc2), the prologue /
             PLE layer / epilogue in C (lpx_*), the head for both rows at once (the NPU's rows by a 2-row top kernel, the pool's by
             head_q8_2); row 1 kept only if row 0's token = d, else the DeltaNet states / conv rings / n-gram state back to row 0's
  MTP        the draft: the MTP layer on the pool (its QSA projections as Q8_0 records, its experts from the weight buffer's cached view),
             the eh projection factored; on an accepted pass the discarded catch-up row reduced to its QSA cache lines
  draft head the runtime's split Q8 head (head_top), or (QWEN4_D4=auto, when its pack is present) the split 4-bit head: the NPU's q4 GEMV with a per-task top-2
             over rows [0, 48 gs), the pool's exact top-2 over the rest, the candidates rescored on their Q8_0 rows (gathered from the
             head's own q8f stream) -> the lowest-row argmax. Its pack: `qwen4_pack.py --head4` (head_q4m.bin, ~318 MB, a weight buffer)

Board (decode cycle 16d, 128 KB units + dedup runtime, 127-token replies): plain 103-111 ms a token; this path 65-73 ms (Q8 draft head)
and 63-72 ms (4-bit draft head), 2.4-2.6 tokens a pass, ids equal plain on every run. Needs the default decoder's flags (MIX_POOL,
GDN_FUSED, EXP_POOL, HC_Q, HC_FOLD, PLE16, QSA_POOL), the MTP layer, the chunked overlapped prefill, and every position's raw indexer
keys (QWEN4_RAW_RING=0: the default with QWEN4_SPEC_FAST; +5 KB a token)."""
import ctypes, functools, glob, hashlib, inspect, json, os, time, types
import numpy as np
import qwen4_generate as G, qwen4_prefill as QP, qwen4_ref as R4, q4_pool
from qwen4_npu import R

HC, H, D, TOPK, EOS = G.HC, G.H, G.HC * G.H, G.TOPK, G.IM_END
vp, ci, i64, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_float
F32P, IP = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int)
CF = ctypes.CFUNCTYPE
D4 = os.environ.get("QWEN4_D4", "auto")                        # the 4-bit draft head (its pack in QWEN4_D4_DIR, default the NPU cache): "auto" when the pack is there, 1 required, 0 the Q8 head
D4_DIR = os.environ.get("QWEN4_D4_DIR", "")
D4_GS = int(os.environ.get("QWEN4_D4_GS", "2018"))            # its NPU share: 48-row groups (2018: rows [0, 96864), the pool the other 61 %)
def fptr(a): return a.ctypes.data_as(F32P)
def addr(f): return ctypes.cast(f, vp).value


# ---- the NPU kernels' sources (npu-common's qdot_gemv unedited: its source patched as text, each edit asserted to hit exactly once)
_H2_EDITS = [
  # rows > 1: also the top head (q8, act plain, in-kernel packages)
  ('assert rows == 1 or (kind in ("q40", "q4", "q8", "q6n") and act == "pkg" and (kind != "q6n" or Q6N_MODE == "shift") and not top and not split',
   'assert rows == 1 or (kind in ("q40", "q4", "q8", "q6n") and ((act == "pkg" and not top) or (top and kind == "q8" and act == "plain")) and (kind != "q6n" or Q6N_MODE == "shift") and not split'),
  # LSRAM: the fp32 rows staged in the weight buffers instead of a K x 4 scratch
  ('assert SCR + {"pkg": 0, "norm": K * 4, "swiglu": 2 * K * 4, "situ": 2 * K * 4}[act] <= 32768 and (act != "norm" or plain or nbuf * CB >= 4 * K), "LSRAM"',
   'X2 = plain and rows > 1\n  assert SCR + (0 if X2 else {"pkg": 0, "norm": K * 4, "swiglu": 2 * K * 4, "situ": 2 * K * 4}[act]) <= 32768 and (act != "norm" or (plain and not X2) or nbuf * CB >= 4 * K), "LSRAM"'),
  # the producer: both rows' packages, row r's records at r AB
  ('    load_act = ""\n  elif act in ("swiglu", "situ"):',
   '    if X2: produce0 = "".join(f"""\n  {{ DMA_FILL(0, DESC(desc, 2), {BUF}, (int)(xs + {r * K})); DMA_WAIT(0); __global float* X = (__global float*)LSB({BUF});\n'
   '    {rec(lambda i: F8(\'X\', i)).replace(f"LSB(sl * {SL_REC})", f"LSB({r * AB} + sl * {SL_REC})")}\n  }}""" for r in range(rows)) + prefetch\n'
   '    load_act = ""\n  elif act in ("swiglu", "situ"):'),
  # the top store a row (its own tm / am / ts, its accumulators), each in its own block
  ('      ts += __builtin_aipu_rpadd_tfp32_pw(e, e, ALL)[0];"""\n  elif split:',
   '      ts += __builtin_aipu_rpadd_tfp32_pw(e, e, ALL)[0];"""\n'
   '    if rows > 1: store = "".join("\\n      {" + (store if r == 0 else re.sub(r"\\b(accL|tm|am|ts)\\b", lambda mm: mm.group(1) + f"_r{r}", store)) + "\\n      }" for r in range(rows))\n'
   '  elif split:'),
  # row r's top-1 state and its partials at y + r ys
  ('  tail = "\\n  y[4 * core_id] = tm; y[4 * core_id + 1] = (float)am; y[4 * core_id + 2] = ts; y[4 * core_id + 3] = 0.0f;" if top else ""',
   '  tail = "\\n  y[4 * core_id] = tm; y[4 * core_id + 1] = (float)am; y[4 * core_id + 2] = ts; y[4 * core_id + 3] = 0.0f;" if top else ""\n'
   '  if top and rows > 1: tail += "".join(f"\\n  y[{r * ys} + 4 * core_id] = tm_r{r}; y[{r * ys} + 4 * core_id + 1] = (float)am_r{r}; y[{r * ys} + 4 * core_id + 2] = ts_r{r}; y[{r * ys} + 4 * core_id + 3] = 0.0f;" for r in range(1, rows))\n'
   '  TOPD = "".join(f" float tm_r{r} = -3.0e38f, ts_r{r} = 0.0f; int am_r{r} = 0;" for r in range(1, rows)) if top else ""'),
  ('float tm = -3.0e38f, ts = 0.0f; int am = 0;{" int RMk = 0;" if rm else ""}',
   'float tm = -3.0e38f, ts = 0.0f; int am = 0;{TOPD}{" int RMk = 0;" if rm else ""}'),
]


def head2_src(N, K, eps):
  """The verify head's NPU share for both rows in ONE weight read: qgemvk q8 `top` with rows = 2 (each row's per-task partials -- max, its
  column, the exp sum -- the 1-row head kernel's on that row, bit for bit; simulator-gated) -> row r's 12 partials at y + 48 r."""
  QG = G.QG; src = inspect.getsource(QG.qgemvk_src)
  for old, new in _H2_EDITS:
    assert src.count(old) == 1, ("head2_src: an edit no longer matches qdot_gemv.qgemvk_src exactly once", old[:100])
    src = src.replace(old, new)
  ns = dict(vars(QG)); exec(compile(src, "<qwen4_spec:qgemvk_src>", "exec"), ns)
  return ns["qgemvk_src"]("q8", N, K, act="plain", eps=eps, nbuf=2, top=True, rows=2, pks=K // 128 * QG.SL_REC, ys=48)


def top2_src(N, K, nbuf=3):
  """The q4 GEMV's top=True source with its top-1 + exp-sum store replaced by an online top-2 a task (value descending, the lowest column
  on ties) at y + 4 core_id: (m1, a1, m2, a2). Simulator-gated."""
  QG = G.QG; s = QG.qgemvk_src("q4", N, K, heads=1, act="plain", nbuf=nbuf, top=True)
  e = "ts += __builtin_aipu_rpadd_tfp32_pw(e, e, ALL)[0];"; a0 = s.index("float8 m8 = v[0];"); a1 = s.index(e) + len(e)
  assert s.count("float8 m8 = v[0];") == 1 and a1 > a0
  nv = 2 * (QG.CU["q4"] // 16)
  new = f"""float8 m8 = v[0]; for (int i = 1; i < {nv}; i++) m8 = VMAX(m8, v[i]); float b1 = __builtin_aipu_rpmax_tfp32_pw(m8, m8, ALL)[0];
      if (b1 > m2) {{
        int c1 = -1; float b2 = -3.0e38f; int c2 = 0;
        for (int i = 0; i < {nv}; i++) for (int j = 0; j < 8; j++) {{ float e = v[i][j]; int col = g * {QG.CU["q4"]} + 8 * i + j;
          if (c1 < 0 && e == b1) c1 = col; else if (e > b2) {{ b2 = e; c2 = col; }} }}
        if (b1 > tm) {{ if (b2 > tm) {{ m2 = b2; a2 = c2; }} else {{ m2 = tm; a2 = am; }} tm = b1; am = c1; }}
        else {{ m2 = b1; a2 = c1; }}
      }}"""
  s = s[:a0] + new + s[a1:]
  d0 = "float tm = -3.0e38f, ts = 0.0f; int am = 0;"; assert s.count(d0) == 1; s = s.replace(d0, d0 + " float m2 = -3.0e38f; int a2 = 0;")
  t0 = "y[4 * core_id] = tm; y[4 * core_id + 1] = (float)am; y[4 * core_id + 2] = ts; y[4 * core_id + 3] = 0.0f;"; assert s.count(t0) == 1
  return s.replace(t0, "y[4 * core_id] = tm; y[4 * core_id + 1] = (float)am; y[4 * core_id + 2] = m2; y[4 * core_id + 3] = (float)a2;")


_RC = {}
def rope_cached(x, pos):
  """qwen4_ref.rope with its cos / sin tables kept by position (a pass's rows x the QSA layers share them): the same float64 -> float32
  computation of the same positions, then rope's own expression -> bit-equal. Installed for the decode loop only."""
  key = pos.tobytes()
  if key not in _RC:
    if len(_RC) > 64: _RC.clear()
    inv = 1.0 / (R4.THETA ** (np.arange(0, R4.ROT, 2, dtype=np.float64) / R4.ROT)); f_ = pos[:, None].astype(np.float64) * inv[None]
    emb = np.concatenate([f_, f_], -1); _RC[key] = (np.cos(emb).astype(np.float32)[:, None], np.sin(emb).astype(np.float32)[:, None])
  cos, sin = _RC[key]; ROT = R4.ROT
  xr = x[..., :ROT]; rot = np.concatenate([-xr[..., ROT // 2:], xr[..., :ROT // 2]], -1)
  return np.concatenate([xr * cos + rot * sin, x[..., ROT:]], -1)


# trunk2's global table (q4_spec.c lpk section): indices
LS = 32
G_H, G_NK, G_NV, G_TOPK, G_FF, G_POS, G_BUDGET, G_SPLIT, G_NQKV, G_Y, G_OQ, G_OB, G_SCR, G_TAB, G_TOP2, G_W2, G_NU, \
  G_OUT0, G_OUT1, G_HM0, G_HM1, G_HI0, G_HI1, G_NDI, G_NHHD, G_REC, G_N = range(27)


def unavailable(m):
  """Why the fast path cannot run on this model / these flags (None: it can) -- qwen4_generate's default falls back to plain decoding."""
  if not (G.MIX_POOL and G.GDN_FUSED and G.EXP_POOL and G.HC_Q and G.HC_FOLD and G.PLE16 and G.QSA_POOL): return "it needs the default decoder's flags"
  if not (m.MTP and len(m.hc) > m.NL): return "no MTP layer: qwen4_pack --mtp"
  if not glob.glob(os.path.join(os.path.expanduser(G.QW.DEFAULT), "mtp-*.gguf")): return "no mtp-*.gguf beside the GGUF"
  if G.RAW_RING: return "QWEN4_RAW_RING=1: it reads every position's raw indexer keys"
  if not (G.PREFILL == "chunk" and QP.OVERLAP): return "it needs the chunked, overlapped prefill"
  return None


class FastSpec:
  def __init__(self, m, d4=D4, d4_dir=D4_DIR, d4_gs=D4_GS):
    assert G.MIX_POOL and G.GDN_FUSED and G.EXP_POOL and G.HC_Q and G.HC_FOLD and G.PLE16 and G.QSA_POOL, "the fast spec path mirrors the default decoder's flags"
    assert m.MTP and len(m.hc) > m.NL, "the fast spec path drafts with the MTP layer (qwen4_pack --mtp)"
    assert not G.RAW_RING, "the fast spec path reads every position's raw indexer keys (QWEN4_RAW_RING=0)"
    assert G.PREFILL == "chunk" and QP.OVERLAP, "the fast spec path keeps the chunked, overlapped prefill's residual rows (QWEN4_PREFILL=chunk, QWEN4_OVERLAP=1)"
    assert (R.NH, R.HD, R.NKV) == (R4.NH, R4.HD, R4.NKV) and len(m.M.PLE_LAYERS) == 1
    t0 = time.perf_counter(); self.m = m; L = self.L = m.pool.L; NL = m.NL
    self.q8f = isinstance(m.mixq[0][0], q4_pool.Q8F); sfx = "f" if self.q8f else ""
    if self.q8f:
      assert all(isinstance(m.mixq[l][0], q4_pool.Q8F) and isinstance(m.mixq[l][2], q4_pool.Q8F) and isinstance(m.shq[l][0], q4_pool.Q8F) for l in range(NL))
      assert isinstance(m.hrec, q4_pool.Q8F) and m.hn0 % 48 == 0 and m.hrec.g0 == m.hn0 // 48, "the head's pool share: a Q8F from group hn0 / 48"
    self._keep = []                                                          # (the q8f descriptors the C tables point at)
    def wp(a):                                                               # a pool weight -> the pointer the 2-row kernels take
      if isinstance(a, q4_pool.Q8F): d_ = a.desc(); self._keep.append(d_); return d_.ctypes.data
      return a.ctypes.data
    self.wp = wp
    self.top2, self.w2, self.nu = np.zeros(2 * TOPK, np.int32), np.zeros(2 * TOPK, np.float32), ctypes.c_int(0)
    self.S1, self.ring1 = {}, {}
    self.hq2 = getattr(L, "head_q8_2" + sfx); self.hq2.restype = ci; self.hq2.argtypes = [vp, ci, ci, ci, F32P, IP, F32P]
    self.hrp = wp(m.hrec) if m.hn0 else None; self.hv, self.hi = np.zeros(2, np.float32), np.zeros(2, np.int32)
    # the HC calls' tables (a layer and kind: the norm's, down_inject's, up's pointers), outputs alternating in two (m, inj) pairs
    self._hcw = {}
    for l in range(NL):
      for kind in ("attn", "ffn"):
        nw = m.hc[l][f"hc_{kind}_norm"]; (di, kdi), (up, kup) = m.hcq[l][kind]
        assert nw.dtype == np.float32 and nw.flags.c_contiguous and nw.size == D
        self._hcw[(l, kind)] = (nw.ctypes.data, di.ctypes.data, kdi, up.ctypes.data, kup)
    # the 2-row blocks' tables (the weights' pointers a layer), the QSA host work's buffers
    m.gdn_host_init(); self.W, self.F_ = {}, {}; nqkv = 0
    for l in range(NL):
      a, n, o = m.mixq[l]
      if m.recur(l):
        g = m.gl[l]; self.W[l] = (wp(a), n, g["ab"].ctypes.data, g["cw"].ctypes.data, g["A"].ctypes.data, g["dt"].ctypes.data, g["nw"].ctypes.data, m.kh.ctypes.data, wp(o))
        for k_ in ("ab", "cw", "A", "dt", "nw"): assert g[k_].dtype == np.float32 and g[k_].flags.c_contiguous
      else: self.W[l] = (wp(a), n, wp(o)); nqkv = max(nqkv, n)
      if l not in m._fq:
        o_ = m.packs[l][1]; mt = m.metas[l]
        m._fq[l] = (np.array([o_["gate"], o_["up"], o_["down"]], np.int64), np.array([mt["gate"][4], mt["up"][4], mt["down"][4]], np.int64))
      off, st = m._fq[l]; gu, dn, _ = m.shq[l]; rs = m.rsg[l]; assert rs.dtype == np.float32 and rs.flags.c_contiguous
      self.F_[l] = (rs.ctypes.data, rs.shape[0] - 1, m.wcv[l][1], off.ctypes.data, st.ctypes.data, wp(gu), wp(dn))
    for c in m.qc.values():                                                  # (qsc2's raw pointers assume the runtime's layouts)
      assert c["K"].dtype == c["V"].dtype == np.float16 and c["K"].flags.c_contiguous and c["V"].flags.c_contiguous and c["K"].shape[1:] == (R.NKV, R.HD)
      assert c["raw"].dtype == c["kg"].dtype == np.float32 and c["raw"].flags.c_contiguous and c["kg"].flags.c_contiguous and c["raw"].shape == (c["K"].shape[0], R4.IDXD)
      assert c["ik"].dtype == c["iq"].dtype == np.float16 and c["ik"].shape == (R4.IDXD, H) and c["iq"].shape == (R4.IDXH * R4.IDXD, H)
      assert c["ik"].flags.c_contiguous and c["iq"].flags.c_contiguous
    tm = max(c["K"].shape[0] for c in m.qc.values())
    self.y = np.zeros((2, max(nqkv, 1)), np.float32); self.ob = np.zeros((2, R.NH, R.HD), np.float32); self.scr = np.zeros(16 * (tm + 8), np.float32)
    self.oq = np.zeros((2, R.NH * R.HD), np.float32); self.tab = np.zeros((4, 2, 64), np.float32); self.tpos = None; self.tabs = {}
    # trunk2: the pass's layer loop (the functions a table, the per-layer pointers a row of T, the globals G)
    self.t2 = ctypes.cast(L.trunk2, CF(ci, vp, vp, vp, ci, ci, vp, vp, vp))
    self.fns = np.array([addr(getattr(L, n)) for n in ("hc_pre_q2s", "hc_post_pre_q2s", "gdn_dec2" + sfx, "q8_gemv2" + sfx, "qsc2", "ffn_q4m2" + sfx)], np.int64)
    self.out = [np.zeros((2, H), np.float32) for _ in range(2)]; self.hm = [np.zeros((2, H), np.float32) for _ in range(2)]
    self.hin = [np.zeros((2, HC), np.float32) for _ in range(2)]
    Gt = self.G = np.zeros(G_N, np.int64)
    Gt[G_H], Gt[G_NK], Gt[G_NV], Gt[G_TOPK], Gt[G_FF], Gt[G_BUDGET], Gt[G_SPLIT] = H, R.NK, R.NV, TOPK, G.FF, R4.BUDGET, 1 if q4_pool.ATT_SPLIT else 0
    Gt[G_NQKV], Gt[G_Y], Gt[G_OQ], Gt[G_OB], Gt[G_SCR], Gt[G_TAB] = nqkv, self.y.ctypes.data, self.oq.ctypes.data, self.ob.ctypes.data, self.scr.ctypes.data, self.tab.ctypes.data
    Gt[G_TOP2], Gt[G_W2], Gt[G_NU] = self.top2.ctypes.data, self.w2.ctypes.data, ctypes.addressof(self.nu)
    Gt[G_OUT0], Gt[G_OUT1], Gt[G_HM0], Gt[G_HM1], Gt[G_HI0], Gt[G_HI1] = (a.ctypes.data for a in self.out + self.hm + self.hin)
    Gt[G_NDI], Gt[G_NHHD] = 260, R.NH * R.HD
    self.T = np.zeros((NL, LS), np.int64); self.st = np.zeros(3, np.int32); self.un = np.zeros(NL, np.int32); self.gl = None
    self._lpx_init()
    self._h2 = None
    # the MTP layer on the pool: its QSA projections as Q8_0 records, its experts from the weight buffer's cached view
    P_ = m.pool; p_ = f"blk.{NL}."
    MM = G.QW.Model(sorted(glob.glob(os.path.join(os.path.expanduser(G.QW.DEFAULT), "mtp-*.gguf")))[0])
    rw_ = np.concatenate([P_.q8_rows(MM, p_ + t) for t in ("attn_q.weight", "attn_k.weight", "attn_v.weight")])
    mix = (P_.q8_records(rw_, H)[0], rw_.shape[0], P_.q8_records(P_.q8_rows(MM, p_ + "attn_output.weight"), R.NH * R.HD)[0])
    shq = P_.shexp_records(MM, NL); v_ = m.raw.wbuf_map_cached(m.wbufs[NL][0], m.packs[NL][2]); assert v_ is not None and len(m.rsg) > NL
    m.mixq[NL], m.shq[NL], m.wcv[NL] = mix, shq, (v_, np.frombuffer(v_, np.uint8).ctypes.data)
    W_ = m.hc16[NL]["nextn_eh_proj"]; assert W_.shape == (H, 2 * H) and W_.flags.c_contiguous
    self.We, self.Wh = np.ascontiguousarray(W_[:, :H]), np.ascontiguousarray(W_[:, H:])   # eh_proj = [W_e | W_h]: W_e en once, W_h the 4 streams
    d4 = {True: "1", False: "0"}.get(d4, str(d4)); hd = d4_dir or G.QN.CACHE; has = os.path.exists(os.path.join(hd, "head_q4m.json"))
    if d4 == "1" and not has: raise FileNotFoundError(f"QWEN4_D4=1: no 4-bit draft head pack in {hd} (qwen4_pack.py --head4)")
    if d4 == "auto" and not has: print(f"fast spec: no 4-bit draft head pack in {hd} (qwen4_pack.py --head4): the Q8 draft head", flush=True)
    self.D4 = D4Head(m, L, hd, d4_gs) if d4 == "1" or (d4 == "auto" and has) else None
    self.t_warm = 0.0
    print(f"fast spec: ready ({'q8f streams' if self.q8f else 'Q8_0 records'}; MTP layer on the pool, {(mix[0].nbytes + mix[2].nbytes + shq[0].nbytes + shq[1].nbytes) / 1e6:.0f} MB records; "
          f"draft head {'4-bit split' if self.D4 is not None else 'Q8 split'}; {time.perf_counter() - t0:.1f} s)", flush=True)

  # ---- the per-sequence tables (m.reset / the prefill replace the DeltaNet state arrays)
  def reset(self):
    m, T = self.m, self.T; self.tpos = None; gl = []
    for l in range(m.NL):
      r = T[l]; r[:] = 0
      for j, kind in enumerate(("attn", "ffn")): r[1 + 5 * j:6 + 5 * j] = self._hcw[(l, kind)]
      w = self.W[l]
      if m.recur(l):
        st = m.gst[l]
        if not st["conv"].flags.c_contiguous or st["conv"].dtype != np.float32: st["conv"] = np.ascontiguousarray(st["conv"], np.float32)
        if l not in self.S1: self.S1[l] = np.empty_like(st["S"]); self.ring1[l] = np.empty_like(st["conv"])
        r[0] = 0; r[11:20] = w; r[20:24] = (st["conv"].ctypes.data, self.ring1[l].ctypes.data, st["S"].ctypes.data, self.S1[l].ctypes.data)
        gl.append(l)
      else:
        c = m.qc[l]
        for k_ in ("qn", "kn", "ikn", "iqn"): assert c[k_].dtype == np.float32 and c[k_].flags.c_contiguous
        r[0] = 1; r[11:14] = w; r[14:24] = [c[k_].ctypes.data for k_ in ("qn", "kn", "ikn", "iqn", "ik", "iq", "K", "V", "raw", "kg")]
      r[24:31] = self.F_[l]
    self.gl = np.array(gl, np.int64)

  def _cs(self, p):
    """cos / sin [2][64] at position p: qwen4_ref.rope's own table expression for a 1-position array (as qsa_row's P = [pos])."""
    e = self.tabs.get(p)
    if e is None:
      pos = np.array([p]); inv = 1.0 / (R4.THETA ** (np.arange(0, R4.ROT, 2, dtype=np.float64) / R4.ROT)); f = pos[:, None].astype(np.float64) * inv[None]
      emb = np.concatenate([f, f], -1); e = np.stack([np.cos(emb).astype(np.float32)[0], np.sin(emb).astype(np.float32)[0]])
      if len(self.tabs) > 256: self.tabs.clear()
      self.tabs[p] = e
    return e

  def begin(self, pos):
    self.st[:] = 0; self.G[G_POS] = pos
    if pos != self.tpos:
      for i, p_ in enumerate((pos, pos + 1, pos - 3, pos - 2)): self.tab[i] = self._cs(p_)
      self.tpos = pos

  def trunk(self, l0, l1, hyper):
    """Layers [l0, l1) of the pass on hyper (2, D) in place -> the pending (block output, inj) or None."""
    if l1 > l0:
      r = self.t2(self.fns.ctypes.data, self.G.ctypes.data, self.T.ctypes.data, l0, l1, hyper.ctypes.data, self.st.ctypes.data, self.un.ctypes.data)
      if r: raise RuntimeError(f"trunk2 {r}")
    k, fl, p = self.st
    return (self.out[k ^ 1], self.hin[fl ^ 1]) if p else None

  def rollback_swap(self):
    T, gl = self.T, self.gl
    T[gl, 20], T[gl, 21] = T[gl, 21].copy(), T[gl, 20].copy(); T[gl, 22], T[gl, 23] = T[gl, 23].copy(), T[gl, 22].copy()

  # ---- the pass's prologue / PLE layer / epilogue in C
  def _lpx_init(self):
    m = self.m; M = m.M; L = self.L
    self.pro_ = ctypes.cast(L.lpx_pro, CF(ci, vp, ci, i64, i64, vp, vp, vp, ci, ci, i64, vp, ci, i64, i64, vp, ci, i64, vp, ci))
    self.ple_ = ctypes.cast(L.lpx_ple, CF(ci, vp, vp, vp, vp, ci, vp, ci, i64, vp, vp, vp, vp, vp, vp, ci, ci, vp, ci, vp, vp, ci, ci, cf))
    self.epi_ = ctypes.cast(L.lpx_epi, CF(ci, vp, vp, vp, vp, vp, vp, ci, vp, vp))
    self.pN, self.hpn, self.eos, self.ctx = M.PLE_N, M.PLE_HPN, M.PLE_EOS, M.PLE_N - 1; self.nrow = (self.pN - 1) * self.hpn
    self.mult, self.voc, self.off = (np.ascontiguousarray(np.array(v, np.int64)) for v in (M.PLE_MULT, M.PLE_VOC, M.PLE_OFF))
    kind, dims, raw = M.raw("per_layer_token_embd.weight"); assert kind == "IQ4_NL", kind
    self.ptab = np.asarray(raw); self.pdim = dims[0]; self.rb = dims[0] // 32 * 18
    g = M.where["token_embd.weight"]; kind, dims, raw = g.raw("token_embd.weight"); assert kind == "Q8_0", kind
    self.emb = np.asarray(raw); self.eK = dims[0]; self.erb = self.eK // 32 * 34; assert self.eK == H
    self.fd, self.fbase, self.frb = -1, 0, 0
    if os.environ.get("QWEN4_PLE_PREFETCH", "1") == "1" and hasattr(os, "posix_fadvise"):
      M.ple_prefetch(np.zeros(0, np.int64)); self.fd, self.fbase, self.frb = M._ple_fd, M._ple_base, M._ple_rb
    E = self.nrow * self.pdim; self.pE = E
    self.rows = np.zeros(2 * self.nrow, np.int64); self.hist = np.zeros(self.ctx, np.int64)
    self.lscr = np.empty(2 * E + 8 * D + 2 * H + 64, np.float32); self.hyper = np.empty((2, D), np.float32); self.xf = np.empty((2, H), np.float32)
    self.hs = float(np.float32(H ** -0.5)); self.cw = {}; self.epis = None

  def pro(self, t, d):
    hist = self.m.ple_st.get("ids", [self.eos] * self.ctx); assert len(hist) == self.ctx, len(hist)
    self.hist[:] = hist
    r = self.pro_(self.hist.ctypes.data, self.ctx, t, d, self.mult.ctypes.data, self.voc.ctypes.data, self.off.ctypes.data, self.pN, self.hpn,
                  self.eos, self.rows.ctypes.data, self.fd, self.fbase, self.frb, self.emb.ctypes.data, self.eK, self.erb, self.hyper.ctypes.data, HC)
    if r: raise RuntimeError(f"lpx_pro {r}")
    ids0 = (list(hist) + [t])[-self.ctx:]; return self.hyper, ids0, (ids0 + [d])[-self.ctx:]

  def ple(self, l, hyper, pend, ids0, ids1):
    m = self.m; st = m.ple_st; sm = m.hc[l]; s16 = m.sms[l]; M = m.M
    cw = self.cw.get(l)
    if cw is None:
      for k_ in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"): assert sm[k_].dtype == np.float32 and sm[k_].flags.c_contiguous and sm[k_].size == D, k_
      for k_ in ("ple_key", "ple_value"): assert s16[k_].dtype == np.float16 and s16[k_].flags.c_contiguous and s16[k_].shape[1] == self.pE, k_
      cw = self.cw[l] = np.ascontiguousarray(sm["ple_conv1d"], np.float32)
    Kk = cw.shape[1]; dil = M.PLE_N; n0 = (Kk - 1) * dil
    past = st.get("conv", None)
    if past is None: past = np.zeros((n0, D), np.float32)
    assert past.shape == (n0, D) and past.dtype == np.float32 and past.flags.c_contiguous, past.shape
    ext = np.empty((n0 + 2, D), np.float32)
    po, pi = (None, None) if pend is None else pend
    P = lambda a: None if a is None else a.ctypes.data
    r = self.ple_(hyper.ctypes.data, P(po), P(pi), self.rows.ctypes.data, self.nrow, self.ptab.ctypes.data, self.pdim, self.rb,
                  s16["ple_key"].ctypes.data, s16["ple_value"].ctypes.data, sm["ple_norm_key"].ctypes.data, sm["ple_norm_query"].ctypes.data,
                  sm["ple_norm_conv"].ctypes.data, cw.ctypes.data, Kk, dil, past.ctypes.data, n0, ext.ctypes.data, self.lscr.ctypes.data, HC, H, self.hs)
    if r: raise RuntimeError(f"lpx_ple {r}")
    c0 = ext[1:n0 + 1]; s0 = dict(st); s0["ids"] = ids0; s0["conv"] = c0; rows0 = (past, ext[n0:n0 + 1])
    st["ids"] = ids1; st["conv"] = ext[-n0:]; m._ple_rows = (c0, ext[n0 + 1:n0 + 2])
    return s0, rows0

  def epi(self, hyper, pend):
    m = self.m; o = m.out_hc; dn, up = m.out16["output_hc_down"], m.out16["output_hc_up"]
    if self.epis is None:
      assert dn.dtype == np.float16 and up.dtype == np.float16 and dn.flags.c_contiguous and up.flags.c_contiguous
      self.nw = np.ascontiguousarray(o["output_hc_norm"], np.float32); self.epis = np.empty(4 * D + 2 * dn.shape[0] + 8 * 256, np.float32)
    po, pi = (None, None) if pend is None else pend
    r = self.epi_(hyper.ctypes.data, None if po is None else po.ctypes.data, None if pi is None else pi.ctypes.data, self.nw.ctypes.data, dn.ctypes.data,
                  up.ctypes.data, dn.shape[0], self.xf.ctypes.data, self.epis.ctypes.data)
    if r: raise RuntimeError(f"lpx_epi {r}")
    return self.xf

  # ---- the verify head for both rows: the NPU's rows [0, hn0) in one weight read, the pool's rows [hn0, V) beside it
  def head_pair(self, xf0, xf1):
    m = self.m
    if not m.hn0 or m.want_logits: return m.head_top(xf0), m.head_top(xf1)
    if self._h2 is None:
      K = m.K; self.tops2 = K.buf("top_head2r", 96, G.dtypes.float32); src = head2_src(m.hn0, H, eps=R.EPS)
      desc = K.desc(f"q_desc|q8|{H}", lambda: G.QG.qgemvk_desc("q8", H))
      def g2(_):                                                             # (two launches, as head_split's graph: its call returns async)
        K.rms_a(m.hrow, None, H, "a_hsplit", norm=False)
        return K.call(f"qgemv2top|q8|{m.hn0}|{H}", src, self.tops2, m.pk_head, m.head_all, m.sel0, desc, self.tops2, m.hrow, m.hrow)
      self._h2 = G.TinyJit(g2) if G.JIT else g2
    x = np.zeros((m.Rr, H), np.float32); x[0] = xf0; x[1] = xf1; G.poke(m.hrow, x)
    self._h2(m.jd)
    X = np.ascontiguousarray(np.stack([xf0, xf1]), np.float32)
    assert self.hq2(self.hrp, m.hn8, m.Vn - m.hn0, H, fptr(X), self.hi.ctypes.data_as(IP), fptr(self.hv)) == 0
    G.QN.Device[G.QN.DEV].synchronize(); T2 = G.OA.host_invalidate(self.tops2).numpy()[:96]; out = []
    for r in range(2):
      T = T2[48 * r:48 * r + 48].reshape(12, 4); j = int(np.argmax(T[:, 0]))
      out.append(int(T[j, 1]) if T[j, 0] >= self.hv[r] else m.hn0 + int(self.hi[r]))
    return out[0], out[1]

  # ---- the verify pass
  def pass2(self, t, d, pos):
    """rows [t at pos, d at pos + 1] -> (z0, z1 or None, h0, h1, accepted); the state committed for 2 rows, or rolled back to row 0's."""
    m = self.m; M = m.M; m.cur_pos = pos
    hyper, ids0, ids1 = self.pro(t, d); ple0 = None
    self.begin(pos); l0 = 0
    for lq in M.PLE_LAYERS:
      pend = self.trunk(l0, lq, hyper)
      ple0 = self.ple(lq, hyper, pend, ids0, ids1); self.st[2] = 0; l0 = lq
    pend = self.trunk(l0, m.NL, hyper)
    xf = self.epi(hyper, pend)
    z0, z1c = self.head_pair(xf[0], xf[1]); acc = z0 == d; z1 = z1c if acc else None
    if not acc:                                                              # rollback to row 0's state
      for l in self.S1:
        st = m.gst[l]; st["S"], self.S1[l] = self.S1[l], st["S"]; st["conv"], self.ring1[l] = self.ring1[l], st["conv"]
      self.rollback_swap()
      if ple0 is not None: m.ple_st, m._ple_rows = ple0
    return z0, z1, hyper[0].copy(), hyper[1].copy(), acc

  # ---- the MTP layer (drafts only)
  def eh(self, en, hn):
    ye = self.m.pool.gemv16(self.We, en); yh = self.m.pool.gemm16(self.Wh, np.ascontiguousarray(hn, np.float32))
    return (yh + ye[None]).reshape(1, HC * H).astype(np.float32)

  def mtp_layer(self, h, tok, pos):
    m = self.m; l = m.NL; sm = m.hc[l]; h16 = m.hc16[l]
    en = R4.rms(m.M.embed([tok])[0], sm["nextn_enorm"]); hn = R4.grms(h[None], sm["nextn_hnorm"])[0].reshape(HC, H)
    res = self.eh(en, hn)
    G.poke(m.aix[m.aidx[l]], np.array([m.aidx[l], pos], np.int32))
    for kind, blk in (("attn", "mixer"), ("ffn", "ffn")):
      mm, w = m.pool.hc_pre(res[0], sm[f"hc_{kind}_norm"], h16[f"hc_{kind}_down_inject"], h16[f"hc_{kind}_up"])
      res = R4.hc_post(res, m.block(blk, l, mm, pos=pos)[None], w[None])
    return m.pool.hc_pre(res[0], sm["nextn_hc_head_norm"], h16["nextn_hc_head_down"], np.ascontiguousarray(m.sms[l]["nextn_hc_head_up"]))[0]

  def mtp_cache_row(self, h, tok, pos):
    """The accepted pass's discarded catch-up mtp_layer(h, tok, pos) reduced to what persists: the MTP layer's QSA cache rows at pos."""
    m = self.m; l = m.NL; sm = m.hc[l]; h16 = m.hc16[l]; c = m.qc[l]
    en = R4.rms(m.M.embed([tok])[0], sm["nextn_enorm"]); hn = R4.grms(h[None], sm["nextn_hnorm"])[0].reshape(HC, H)
    res = self.eh(en, hn)
    x, _ = m.pool.hc_pre(res[0], sm["hc_attn_norm"], h16["hc_attn_down_inject"], h16["hc_attn_up"])
    a, n, o = m.mixq[l]; y = m.pool.q8_gemv(a, n, H, x); kv = y[R.NH * 2 * R.HD:]
    P = np.array([pos]); k = R4.rope(R4.rms(kv[:R.NKV * R.HD].reshape(R.NKV, R.HD), c["kn"])[None], P)[0]
    c["K"][pos] = k; c["V"][pos] = kv[R.NKV * R.HD:].reshape(R.NKV, R.HD); c["raw"][pos] = m.pool.gemv16(c["ik"], x); g = (pos + 1) // R4.GROUP
    if (pos + 1) % R4.GROUP == 0:
      c["kg"][g - 1] = R4.rope(R4.rms(c["raw"][pos + 1 - R4.GROUP:pos + 1].mean(0), c["ikn"])[None, None], np.array([pos + 1 - R4.GROUP]))[0, 0]

  def draft(self, h, tok, pos):
    xf = self.mtp_layer(h, tok, pos)
    return self.D4.head(xf) if self.D4 is not None else self.m.head_top(xf)

  def warm(self, ck, hyp, ids):
    """The MTP layer's QSA cache rows over the prompt's positions 0 .. n - 2 (h_j, the token after it) as batched cache-only writers:
    the eh projection factored (gemm16), hc_pre_rows, the prefill's own q|kv graph for layer NL (its slot mapped), the K / V / raw / pooled
    key lines as Chunk.qsa's. Not the serial path's arithmetic: the drafts may differ, the verifier's outputs cannot."""
    m = self.m; L = m.NL; sm = m.hc[L]; h16 = m.hc16[L]; c = m.qc[L]; P = m.pool; N = len(ids) - 1; Mr = ck.M; NKV, HD = R.NKV, R.HD
    E = np.asarray(m.M.embed(ids[1:N + 1]), np.float32)
    G.QN.Device[G.QN.DEV].synchronize(); m.layer_w(L)
    key = ("in", L % m.NSLOT, m.kind[L]); fin = functools.partial(ck.f_in, L)
    for a in range(0, N, Mr):
      b = min(N, a + Mr); r = b - a
      en = R4.rms(E[a:b], sm["nextn_enorm"]); hn = R4.grms(np.asarray(hyp[a:b], np.float32), sm["nextn_hnorm"])
      Ye = P.gemm16(self.We, en); Yh = P.gemm16(self.Wh, hn.reshape(r * HC, H)); res = (Yh.reshape(r, HC, H) + Ye[:, None, :]).reshape(r, HC * H)
      x, _ = P.hc_pre_rows(np.ascontiguousarray(res), sm["hc_attn_norm"], h16["hc_attn_down_inject"], h16["hc_attn_up"])
      ck.put("m", x); ck.run(key, fin); G.QN.Device[G.QN.DEV].synchronize(); kv = ck.take("p_kv", r)   # (either prefill layout: QWEN4_PF_POOLCONV or the device's)
      c["raw"][a:b] = P.gemm16(c["ik"], x); Pp = np.arange(a, b)
      c["K"][a:b] = R4.rope(R4.rms(kv[:, :NKV * HD].reshape(r, NKV, HD), c["kn"]), Pp); c["V"][a:b] = kv[:, NKV * HD:].reshape(r, NKV, HD)
    Gn = N // R4.GROUP
    if Gn:
      pooled = c["raw"][:Gn * R4.GROUP].reshape(Gn, R4.GROUP, R4.IDXD).mean(1)
      c["kg"][:Gn] = R4.rope(R4.rms(pooled, c["ikn"])[:, None], np.arange(Gn) * R4.GROUP)[:, 0]

  def prompt(self, ids):
    """The prompt: the chunked prefill (its residual rows kept), the last token by Model.step, the MTP warmup -> (y, h_last, s)."""
    m = self.m; n = len(ids); assert n >= 2, "the fast spec path: a prompt of 2+ tokens"
    t0 = time.perf_counter(); ck = QP.chunk_for(m, n - 1); ck.begin(); hyp = QP.prompt_overlap(m, ck, ids); ck.finish(n - 1)
    y = m.step(ids[-1], n - 1); h_last = m.last_hyper.copy(); t1 = time.perf_counter()
    self.warm(ck, hyp, ids); del hyp; self.t_warm = time.perf_counter() - t1
    return y, h_last, time.perf_counter() - t0

  def decode(self, y, h_last, pos, n_new, stop=(EOS,), on_token=None):
    """From the state after the prompt (y: its output token, for position pos; h_last: the last row's residual) -> (tokens, passes,
    drafts accepted); on_token(t) for every token from y on."""
    self.reset(); out = [y]; passes = acc = 0; t = y
    emit = on_token or (lambda _: None); emit(y)
    rope0 = R4.rope; R4.rope = rope_cached; _RC.clear()
    try:
      d = self.draft(h_last, y, pos - 1)
      while len(out) < n_new and out[-1] not in stop:
        z0, z1, h0, h1, a = self.pass2(t, d, pos); passes += 1
        out.append(z0); emit(z0)
        if a:
          acc += 1
          if z0 in stop or len(out) >= n_new: break
          out.append(z1); emit(z1); t = z1
          self.mtp_cache_row(h0, z0, pos); d = self.draft(h1, z1, pos + 1); pos += 2
        else: t = z0; d = self.draft(h0, z0, pos); pos += 1
    finally: R4.rope = rope0
    return out[:n_new], passes, acc

  def generate(self, ids, n_new, stop=(EOS,), on_token=None):
    """prompt + decode -> (tokens, prefill s incl. the MTP warmup, decode s, passes, drafts accepted). Call m.reset() between
    sequences, as for Model.generate."""
    y, h_last, t_pre = self.prompt(ids); t1 = time.perf_counter()
    out, passes, acc = self.decode(y, h_last, len(ids), n_new, stop, on_token)
    return out, t_pre, time.perf_counter() - t1, passes, acc


GB = 16 * 3840; NT = 12                                                      # (the q4m stream: a 48-row group's bytes at K 2048; the NPU's tasks)


class D4Head:
  """The split 4-bit DRAFT head: the NPU's q4 GEMV over rows [0, 48 gs) with a per-task top-2 tail launched async, the pool's fused exact
  top-2 of rows [48 gs, V), synchronize, the 24 + 2 candidates' Q8_0 rows gathered from the head's q8f stream and rescored (head_q8's
  arithmetic) -> the lowest-row argmax. The pack (head_q4m.bin, sha checked) in a driver weight buffer: the NPU reads it through a slot,
  the pool through the buffer's cached view."""
  def __init__(self, m, L, head_dir, gs):
    QN, QG = G.QN, G.QG; Device, Tensor, dtypes = G.Device, G.Tensor, G.dtypes
    self.m, self.L = m, L
    meta = json.load(open(os.path.join(head_dir, "head_q4m.json"))); NB = meta["bytes"]; V = m.Vn; NG = -(-V // 48); assert NB == NG * GB and meta["K"] == H
    raw = Device[QN.DEV].raw; nslot = -(-NB // raw.WSLOT_CHUNK) * raw.WSLOT_CHUNK; wid, mm = raw.wbuf_alloc(nslot)
    with open(os.path.join(head_dir, "head_q4m.bin"), "rb") as f: f.readinto(memoryview(mm)[:NB])
    CV = raw.wbuf_map_cached(wid, nslot); assert CV is not None, "no cached weight-buffer view"
    self.CA = np.frombuffer(CV, np.uint8)[:NB]; assert hashlib.sha256(self.CA.tobytes()).hexdigest() == meta["sha256"], "head_q4m.bin: sha256 mismatch"
    sid, spa = raw.slot_alloc(nslot); raw.slot_map(sid, wid, 0, nslot); WT = Tensor.from_blob(spa, (NB,), dtype=dtypes.uint8, device=QN.DEV)
    self.keep = (mm, CV, WT, wid, sid)
    self.gs, self.N, self.Vp = gs, 48 * gs, V - 48 * gs; self.ptr = self.CA.ctypes.data + gs * GB
    if getattr(m, "hview", None) is not None: self.hva = np.frombuffer(m.hview, np.uint8).ctypes.data
    else: hb = m.head_all.uop.base.buffer; hb.ensure_allocated(); self.hva = hb._buf.va; assert hb.nbytes >= NG * 16 * (3 * 32 * 64 + 384), hb.nbytes
    L.d4_gather.restype = ci; L.d4_gather.argtypes = [vp, ci, IP, ci, vp]
    self.G8 = np.zeros((32, H // 32 * 34), np.uint8); self.idx = np.arange(32, dtype=np.int32)
    W8 = np.asarray(m.M.where["output.weight"].raw("output.weight")[2]).reshape(V, H // 32 * 34)            # (the GGUF mmap: this check only)
    chk = np.unique(np.r_[np.arange(0, 96), np.arange(V - 60, V), np.random.default_rng(16).integers(0, V, 32)]).astype(np.int32)
    for j in range(0, len(chk), 32):
      c_ = np.ascontiguousarray(chk[j:j + 32]); assert L.d4_gather(self.hva, H, c_.ctypes.data_as(IP), len(c_), self.G8.ctypes.data) == 0
      assert np.array_equal(self.G8[:len(c_)], W8[c_]), "d4_gather != the GGUF head rows"
    del W8
    K = m.K; self.t2 = K.buf(f"t2_d4_{gs}", 64, dtypes.float32); sel = QN.dev(np.array([0] + [-1] * 15, np.int32))
    PK = Tensor.zeros(H // 128 * QG.SL_REC // 4, device=QN.DEV).contiguous().realize(); src = top2_src(self.N, H)
    def g(_):                                                                  # (two launches: a graph, its call returns async)
      K.rms_a(m.hrow, None, H, "a_d4", norm=False)
      return K.call(f"qgemv|q4top2|{self.N}|{H}", src, self.t2, PK, WT, sel, K.desc(f"q_desc|q4|{H}", lambda: QG.qgemvk_desc("q4", H)), self.t2, m.hrow, m.hrow)
    self.jit = G.TinyJit(g); self.keep += (sel, PK)
    L.d4_q4_top.restype = ci; L.d4_q4_top.argtypes = [vp, ci, ci, F32P, ci, IP]
    L.d4_rescore.restype = ci; L.d4_rescore.argtypes = [vp, ci, F32P, IP, ci, F32P]
    self.pc = np.empty(2, np.int32); self.cand = np.empty(32, np.int32); self.val = np.empty(32, np.float32)
    print(f"fast spec: the 4-bit draft head ({NB / 1e6:.0f} MB, sha ok; NPU rows [0, {self.N}), pool {self.Vp} rows; gather == the GGUF rows)", flush=True)

  def head(self, xf):
    """-> the draft token (hrow poked here, as head_top does)."""
    m, QN = self.m, G.QN; xf = np.ascontiguousarray(xf, np.float32); x = np.zeros((m.Rr, H), np.float32); x[0] = xf; QN.poke(m.hrow, x)
    self.jit(m.jd)
    assert self.L.d4_q4_top(self.ptr, self.Vp, H, xf.ctypes.data_as(F32P), 2, self.pc.ctypes.data_as(IP)) == 0
    G.Device[QN.DEV].synchronize(); T = QN.OA.host_invalidate(self.t2).numpy()[:48].reshape(NT, 4)
    c = sorted(set([int(T[t, 1]) for t in range(NT) if T[t, 0] > -1e38] + [int(T[t, 3]) for t in range(NT) if T[t, 2] > -1e38] + [int(v) + self.N for v in self.pc])); n = len(c)
    self.cand[:n] = c; self.cand[n:] = c[-1]; kp = -(-n // 8) * 8
    assert self.L.d4_gather(self.hva, H, self.cand.ctypes.data_as(IP), kp, self.G8.ctypes.data) == 0
    assert self.L.d4_rescore(self.G8.ctypes.data, H, xf.ctypes.data_as(F32P), self.idx.ctypes.data_as(IP), kp, self.val.ctypes.data_as(F32P)) == 0
    bi = 0
    for j in range(1, n):
      if self.val[j] > self.val[bi]: bi = j                                   # ascending rows, strict >: the lowest row on ties
    return c[bi]
