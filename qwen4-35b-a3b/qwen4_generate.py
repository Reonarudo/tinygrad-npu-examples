#!/usr/bin/env python3
"""Qwen4-35B-A3B text generation on the NPU (greedy), from qwen4_pack.py's cache, on qwen35moe_generate's machinery (now
npu-common/weight_slots.py): every layer's
streams in a KMD weight buffer of its own (zero-copy), two window slots mapped per layer; a layer's two blocks as two TinyJit graphs:

  mixer  m (the block input, poked) -> its A package (no norm) -> GDN (gdn_tok3_q4) or QSA (attn_dec2) -> the o GEMM -> mix_out
  ffn    m -> the router's and the shared gate's GEMVs (no norm) -> route ("softmax+sg": softmax, top 8, renormalised, the shared
         expert's sigmoid) -> the qdot GEMVs: gate / up of the 8 experts and the shared expert from m (act "plain"), down from
         silu(g) u -> moe_comb2 on a zero residual -> ffn_out
and the head (Q8_0, the top-1 on the device) on the final mixer's row. On the host (numpy, qwen4_ref's math): the embedding, the
n-gram branch (layer 1), the hyper-connections around every block and the final mixer -- each block reads back its output row.
By default the decode runs neither graph: the mixers (MIX_POOL) and the whole FFN (EXP_POOL: the router, the 8 experts read in place
from these same weight buffers through the KMD's cached CPU view, the shared expert) run on the CPU pool (q4_pool.c); the NPU keeps
the prompt (qwen4_prefill) and its share of the head.

    python3 qwen4_generate.py "prompt" [--max-new 64] [--tok DIR]      (DIR holds tokenizer.json; or --ids 1,2,3 for token ids)
"""
import argparse, functools, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qwen4_npu as QN                                                     # noqa: E402  (the paths, QWEN_MODEL, Kernels4, gemm, poke)
from qwen4_npu import R, Tensor, Device, OA, dtypes, dev, poke, peek, gemm, Layers, ring_pitch, ATT_BT, QG, NE, TOPK, FF, H, HC, LR, C_QKV   # noqa: E402
import qwen4_ref as R4, qwen4_weights as QW                                # noqa: E402
sys.path.insert(0, os.path.join(HERE, "_runtime")); import route as RT   # noqa: E402,E702
sys.path.insert(0, os.path.join(HERE, "_runtime")); from weight_slots import read_into, CHUNK, W   # noqa: E402,E702
from tinygrad.engine.jit import TinyJit                                    # noqa: E402

JIT = os.environ.get("QWEN4_JIT", "1") != "0"
PROF = os.environ.get("QWEN4_PROF") == "1"
POOL = os.environ.get("QWEN4_POOL", "1") != "0"
MTP = os.environ.get("QWEN4_MTP", "1") != "0"     # load the MTP layer (L40, qwen4_pack --mtp) when packed
QSA_POOL = os.environ.get("QWEN4_QSA_POOL", "1") != "0"   # QSA's attention on the pool (the K / V cache in host memory; the indexer beyond the budget); 0: attn_dec2 (full attention)
FAST_IO = os.environ.get("QWEN4_FAST_IO", "1") == "1"   # decode: poke / peek only the row used (QN.poke_head / peek_head); 0: whole buffers
GU16 = os.environ.get("QWEN4_GU16", "1") == "1"   # (ACCEPT: run_ffn 2.75 / 2.75 s vs 3.65 / 3.13 over 48 tokens, ids equal) decode FFN: the experts' gate | up as one 16-head launch (up's heads at D_up + e S: one slot), the shared gate | up as one 2-head launch; 0: four launches
GDN_HOST = POOL and os.environ.get("QWEN4_GDN_HOST", "0") == "1"   # decode: the DeltaNet rule on the pool (host states, the prefill's own arithmetic); the device projects in / out
HEAD_SPLIT = float(os.environ.get("QWEN4_HEAD_SPLIT", "0.37")) if POOL else 0.0   # (ACCEPT: the head 27 -> 10 ms a token) decode head: the NPU's share of the rows (gemma26's split: the pool's Q8_0 argmax over the rest, beside it); 0: the NPU alone
HC_Q = POOL and os.environ.get("QWEN4_HC_Q", "1") == "1"   # (ACCEPT: HC 40 -> 26 ms a token) decode HC: the GGUF's own weights on the pool (hc_attn Q8_0 records, hc_ffn BF16; q4_pool.hc_pre_q); 0: the fp16 copies
SHX_POOL = POOL and os.environ.get("QWEN4_SHX_POOL", "1") == "1"   # (ACCEPT: run_ffn -9..-13 ms a token, 4.82 vs 4.60 tok/s) decode FFN: the shared expert on the pool (Q8_0, the GGUF's) beside the NPU's routed experts (two launches fewer a layer)
MIX_QSA = os.environ.get("QWEN4_MIX_QSA", "1") == "1"   # (with MIX_POOL) the QSA layers' projections on the pool too (0: the NPU's, as fb87312 ran by accident)
MIX_POOL = POOL and os.environ.get("QWEN4_MIX_POOL", "1") == "1"   # ACCEPT Dec 5 (4.55 -> 5.5 tok/s, ids equal): decode mixers on the pool: the GGUF's Q8_0 projections as records (+1.3 GB host), the DeltaNet's rule / QSA's attention on the host -- no NPU round trip for a mixer
HOST_ROUTE = POOL and os.environ.get("QWEN4_HOST_ROUTE", "1") == "1"   # decode: the router / shared gate / top 8 on the pool (the host holds the FFN's input); 0: on the device (fp32 GEMV, 1.35 ms a layer on Qwen3.6)
EXP_POOL = HOST_ROUTE and SHX_POOL and os.environ.get("QWEN4_EXP_POOL", "1") == "1"   # decode FFN: the 8 routed experts on the pool too, read in place from the NPU's own q4m
# streams through the weight buffers' cached CPU view (the KMD's AIPU_WBUF_MMAP_CACHED; no copy): no NPU launch in a decode layer. 0 (or a driver
# without the view): the NPU's FFN graph
PLE16 = os.environ.get("QWEN4_PLE16", "1") == "1"   # decode: the n-gram branch's key / value products from their fp16 weights (gemv16; the fp32 copies hold the same values); 0: gemm32 on the fp32 copies
HC_FOLD = os.environ.get("QWEN4_HC_FOLD", "1") == "1"   # (with HC_Q) a block's hc_post folded into the next block's hc_pre (one pool call, numpy's arithmetic); 0: hc_post in numpy
Q8F = POOL and os.environ.get("QWEN4_Q8F", "1") == "1"   # the pool reads the mixers' / shared expert's / head's Q8_0 weights from the NPU's own q8f streams in place (q4_pool q8f kernels: the record kernels' outputs to the bit) -- no host copies (-1.8 GB); the prefill's fp16 HC matrices rebuilt per use from the decode's copy (-0.69 GB); 0: the host copies
SPEC_FAST = os.environ.get("QWEN4_SPEC_FAST", "1" if os.environ.get("QWEN4_SPEC", "0") == "0" and os.environ.get("QWEN4_PREFILL", "chunk") == "chunk" else "0") == "1"   # decode: the fast speculative path (qwen4_spec.FastSpec: one MTP draft a 2-row verify pass on the pool, exact greedy; the 4-bit draft head when its pack is present) -- the default (plain decoding, with a note, where the model or flags lack what it needs); 0: plain decoding
RAW_RING = os.environ.get("QWEN4_RAW_RING", "0" if SPEC_FAST else "1") == "1"   # QSA: the indexer's raw keys kept for the last RAW_ROWS positions only (a ring, row p at p % RAW_ROWS; the pooled keys unchanged) -- 5 KB a token less; 0: every token's
RAW_ROWS = 16                                         # (a pass re-run from a rejected row needs its group's <= 3 earlier rows: safe for passes of <= RAW_ROWS - 3 rows)
GDN_FUSED = os.environ.get("QWEN4_GDN_FUSED", "1") == "1"   # (with MIX_POOL) a DeltaNet mixer's six pool calls (in projection, a / b, conv, rule, norm, out) as one C call (q4_pool.gdn_dec); 0: from Python
PREFILL = os.environ.get("QWEN4_PREFILL", "chunk")   # the prompt: "chunk" (qwen4_prefill: chunks through every layer, the device's GEMMs overlapping the pool's work) or "rows" (the rows passes)
ROWS = int(os.environ.get("QWEN4_ROWS", "4"))   # the prefill: tokens a rows pass (<= 4: the rows MoE (qwen36_spec's kernels) loses rows 3+ non-deterministically at 6 -- check/rows_det.py); 1: a token at a time
SPEC_K = int(os.environ.get("QWEN4_SPEC", "0")); assert not RAW_RING or SPEC_K + 1 <= RAW_ROWS - 3, "QWEN4_SPEC too large for the raw-key ring (QWEN4_RAW_RING=0)"   # MTP drafts a verify pass (exact, 2.3 tokens a pass, but slower than plain today: off; 2 to try)   # the prefill: tokens a rows pass (gdn_tokm_q4, attn_decm, the rows MoE; <= gdn_tokm's wave); 0 or 1: a token at a time   # the hyper-connections on the CPU pool (q4_pool.c); 0: numpy on the host thread
IM_END = 248046


from q4_pool import Q8F as Q8F_                                      # noqa: E402


class HC16:
  """(QWEN4_Q8F) a layer's fp16 hyper-connection matrices for the prefill / the rows pass, rebuilt on use from the decode's copy (hcq:
  q4_pool.hc_f16, numpy's M.f32(...).astype(float16) to the bit) in the pool's scratch -- valid until the next rebuild of that part; the
  other entries as given. Indexed like the dict it replaces."""
  SHAPE = {"down_inject": (260, 8192), "up": (8192, 256)}
  def __init__(self, pool, q, rest): self.pool, self.q, self.rest = pool, q, rest
  def __contains__(self, k): return k in self.rest or k.split("_", 2)[-1] in self.SHAPE
  def __getitem__(self, k):
    if k in self.rest: return self.rest[k]
    _, kind, part = k.split("_", 2); n, kk = self.SHAPE[part]
    return self.pool.hc_f16(self.q[kind][0 if part == "down_inject" else 1], n, kk, part)


class Model:
  def __init__(self, cache=QN.CACHE, gguf=QW.DEFAULT, tmax=1024, log=print):
    t0 = time.perf_counter(); self.M = QW.Model(gguf); self.tmax = tmax; self.cache = cache; NL = self.NL = self.M.NL
    self.MTP = MTP and os.path.exists(os.path.join(cache, f"L{NL}_small.npz")); NLX = self.NLX = NL + 1 if self.MTP else NL   # (the MTP layer: index NL)
    K = self.K = QN.Kernels4(2, 24, R.EPS, real=1); self.Rr = 24
    self.metas, self.sms, self.kind = [], [], []
    for l in range(NLX):
      z = np.load(os.path.join(cache, f"L{l}_small.npz")); meta = {str(k): tuple(int(v) for v in m) for k, m in zip(z["meta_names"], z["meta"])}
      self.metas.append(meta); self.sms.append({k: z[k] for k in z.files if not k.startswith("meta")})
      self.kind.append(("linear" if self.recur(l) else "full", meta["down"][0]))
    # the host's small weights as float32 (the hyper-connections, the n-gram branch, the final mixer)
    # float32 host copies only where numpy reads them (with the pool: the norm vectors, the n-gram branch; the HC matrices stay fp16 for
    # the pool -- ~1.3 GB of float32 copies saved, which the board's 29 GB needs with the MTP layer pinned)
    keep = (lambda k, v: v.ndim == 1 or k.startswith("ple_")) if POOL else (lambda k, v: True)
    self.hc = [{k: np.ascontiguousarray(v, np.float32) for k, v in sm.items() if k.startswith(("hc_", "ple_", "nextn_")) and keep(k, v)} for sm in self.sms]
    zo = np.load(os.path.join(cache, "outside.npz")); self.out_hc = {k: zo[k].astype(np.float32) for k in zo.files}
    self.pool = None
    if POOL:
      import q4_pool; self.pool = q4_pool.Pool()
      self.hc16 = [{k: np.ascontiguousarray(sm[k]) for k in sm if k.endswith(("_down_inject", "_up", "_head_down", "_eh_proj"))} for sm in self.sms]
      self.out16 = {k: np.ascontiguousarray(zo[k]) for k in ("output_hc_down", "output_hc_up")}
    raw = self.raw = Device[QN.DEV].raw; self.packs = {}
    for l in range(NLX):
      sizes = {k: os.path.getsize(os.path.join(cache, f"L{l}_{k}.bin")) for k in sorted(self.metas[l])}; offs, o = {}, 0
      for k, sz in sizes.items(): offs[k] = o; o += -(-(sz + 16) // CHUNK) * CHUNK
      self.packs[l] = (sizes, offs, o)
    for l in range(NLX): assert self.packs[l][1] == self.packs[self.kind.index(self.kind[l])][1], (l, "a layer's streams differ from its kind's first layer's")
    raw.require_zero_copy("Qwen4-35B-A3B")
    big = max(p[2] for p in self.packs.values()); self.NSLOT = 2; self.slots = [raw.slot_alloc(big) for _ in range(self.NSLOT)]
    self.wbufs = {}
    for l in range(NLX):
      sizes, offs, n = self.packs[l]; wid, mm = raw.wbuf_alloc(n)
      for k, sz in sizes.items(): read_into(os.path.join(cache, f"L{l}_{k}.bin"), memoryview(mm)[offs[k]:offs[k] + sz], sz)
      self.wbufs[l] = (wid, mm)
    self.wcv, self._fq, self.wcf = {}, {}, {}                               # the cached read-only views (mapped once filled): the pool's experts' (wcv) and q8f streams' (wcf) source
    if EXP_POOL or Q8F:
      t1_ = time.perf_counter()
      for l in range(NL):
        v_ = raw.wbuf_map_cached(self.wbufs[l][0], self.packs[l][2])
        if v_ is None: self.wcf = {}; log("QWEN4_EXP_POOL / Q8F: this NPU driver has no cached weight-buffer view (AIPU_WBUF_MMAP_CACHED): the experts stay on the NPU, the pool keeps host copies", flush=True); break
        self.wcf[l] = (v_, np.frombuffer(v_, np.uint8).ctypes.data)
      if EXP_POOL: self.wcv = self.wcf
      if self.wcf: log(f"the weight buffers mapped cached for the pool: {len(self.wcf)} layers ({time.perf_counter() - t1_:.1f} s)", flush=True)
    self.views = {}
    for par in range(self.NSLOT):
      for kd in set(self.kind):
        l0 = self.kind.index(kd); sizes, offs, _ = self.packs[l0]
        self.views[(par, kd)] = {k: Tensor.from_blob(self.slots[par][1] + offs[k], (sz,), dtype=dtypes.uint8, device=QN.DEV) for k, sz in sizes.items()}
    log(f"weights: {NLX} layers in weight buffers, {sum(p[2] for p in self.packs.values()) / 1e9:.1f} GB, two {big / 1e6:.0f} MB slots ({time.perf_counter() - t0:.0f} s)", flush=True)
    # the small device weights as stacks indexed by the layer's position in its type
    self.gidx = {l: i for i, l in enumerate(l for l in range(NLX) if self.recur(l))}; self.aidx = {l: i for i, l in enumerate(l for l in range(NLX) if not self.recur(l))}
    NG, NA = len(self.gidx), len(self.aidx); CP = self.CP = ring_pitch(C_QKV)
    self.Sall = K.buf("S_all", NG * R.NV * R.DK * R.DV, dtypes.float32); self.Call = K.buf("C_all", NG * R.CONV * CP, dtypes.float32)
    self.sidx = [K.buf(f"sidx{i}", 1, dtypes.int32) for i in range(NG)]; self.aix = [K.buf(f"aidx{i}", 2, dtypes.int32) for i in range(NA)]
    for i, t in enumerate(self.sidx): poke(t, np.array([i], np.int32))
    ksz = ((NA * tmax if not QSA_POOL else NA) + ATT_BT) * R.NKV * R.HD   # (QSA on the pool: the K / V cache lives in host memory -- a token's stub here)
    self.Kall, self.Vall = K.buf("K_all", ksz, dtypes.float32), K.buf("V_all", ksz, dtypes.float32)
    wab = np.zeros((NG, Layers.ab3_size()), np.float32); adt = np.zeros((NG, 2 * R.NV), np.float32); cwt = np.zeros((NG, R.CONV, CP), np.float32); nw = np.zeros((NG, R.DV), np.float32)
    qn, kn = np.zeros((NA, R.HD), np.float32), np.zeros((NA, R.HD), np.float32); router = np.zeros((NLX, NE, H), np.float32); shg8 = np.zeros((NLX, 8, H), np.float32)
    for l in range(NLX):
      sm = self.sms[l]; router[l] = sm["router"]; shg8[l, 0] = sm["shexp_gate"]
      if self.recur(l):
        i = self.gidx[l]; wab[i] = Layers.ab3(np.concatenate([sm["linear_attn_in_proj_a_weight"], sm["linear_attn_in_proj_b_weight"]]).astype(np.float32))
        adt[i] = Layers.adt(sm); cwt[i, :, :C_QKV] = sm["linear_attn_conv1d_weight"][:, 0, :].T; nw[i] = sm["linear_attn_norm_weight"]
      else: i = self.aidx[l]; qn[i], kn[i] = sm["q_norm"], sm["k_norm"]
    hold = lambda tag, a: K.hold(tag, dev(np.ascontiguousarray(a)))
    self.Wab, self.Adt, self.Cwt, self.Nw = hold("Wab_all", wab), hold("Adt_all", adt), hold("Cwt_all", cwt), hold("Nw_all", nw)
    self.QN, self.KN = hold("qn_all", qn), hold("kn_all", kn); self.router = hold("router_all", router); self.shg8 = hold("shg_all", shg8)
    inv = 1.0 / (R.THETA ** (np.arange(0, R.ROT, 2, dtype=np.float64) / R.ROT)); f = np.arange(tmax, dtype=np.float64)[:, None] * inv[None]; emb = np.concatenate([f, f], -1)
    self.ROPE = hold("rope_tab", np.concatenate([np.cos(emb), np.sin(emb)], -1).astype(np.float32).ravel())
    self.lidx = [K.buf(f"lidx{l}", 1, dtypes.int32) for l in range(NLX)]
    for l, t in enumerate(self.lidx): poke(t, np.array([l], np.int32))
    # the head: the Q8_0 parts as one q8f stream, the top-1 kept per task (no norm: the final mixer is its input)
    z = np.load(os.path.join(cache, "head.npz")); parts = [tuple(int(v) for v in r) for r in z["parts"]]; self.Vn = sum(p[1] for p in parts)
    hf_ = [os.path.join(cache, f"head{j}.bin") for j in range(len(parts))]; self.hview = None
    if Q8F and self.wcf and HEAD_SPLIT > 0 and self.pool is not None:     # (a weight buffer in a slot of its own: the NPU reads it as before, the pool its rows in place)
      nh_ = sum(os.path.getsize(f) for f in hf_); wid_, mm_ = raw.wbuf_alloc(nh_); o_ = 0
      for f in hf_: sz_ = os.path.getsize(f); read_into(f, memoryview(mm_)[o_:o_ + sz_], sz_); o_ += sz_
      nh2_ = -(-nh_ // CHUNK) * CHUNK; sid_, pa_ = raw.slot_alloc(nh2_); raw.slot_map(sid_, wid_, 0, nh2_)
      self.hbuf = (wid_, mm_, sid_); self.head_all = Tensor.from_blob(pa_, (nh_,), dtype=dtypes.uint8, device=QN.DEV)
      self.hview = raw.wbuf_map_cached(wid_, nh2_)
    else: self.head_all = dev(np.concatenate([np.fromfile(f, np.uint8) for f in hf_]))
    self.sel0 = dev(np.array([0] + [-1] * 15, np.int32)); self.d_head = dev(QG.qgemvk_desc("q8", H)); self.tops = K.buf("top_head0", 48, dtypes.float32)
    self.pk_head = Tensor.zeros(H // 128 * QG.SL_REC // 4, device=QN.DEV).contiguous().realize()
    self.hn0 = 0; self.hcq = None; self.shq = {}; self.mixq = {}
    if MIX_POOL and self.pool is not None:
      import qwen4_pack as QPK; t0_ = time.perf_counter(); P_ = self.pool
      for l in range(NL):
        p_ = f"blk.{l}."
        if Q8F and self.wcf:                                                # the NPU's own streams in place: the same rows in the same order as the records below
          b_, of_, mt_ = self.wcf[l][1], self.packs[l][1], self.metas[l]
          if self.recur(l):
            nq_, nz_ = mt_["qkv"][1], mt_["z"][1]; assert nq_ + nz_ == QPK.QK + 2 * R.NV * R.DV and mt_["qkv"][3] == H and mt_["o"][1:4:2] == (H, R.NV * R.DV), mt_
            self.mixq[l] = (Q8F_(b_ + of_["qkv"], nq_, b_ + of_["z"], nq_ + nz_, H), nq_ + nz_, Q8F_(b_ + of_["o"], H, 0, H, R.NV * R.DV))
          elif MIX_QSA:
            nq_, nkv_ = mt_["q"][1], mt_["kv"][1]; assert mt_["q"][3] == mt_["kv"][3] == H and mt_["o"][1:4:2] == (H, R.NH * R.HD), mt_
            self.mixq[l] = (Q8F_(b_ + of_["q"], nq_, b_ + of_["kv"], nq_ + nkv_, H), nq_ + nkv_, Q8F_(b_ + of_["o"], H, 0, H, R.NH * R.HD))
          continue
        if self.recur(l):                                                   # q | k, v (grouped V order), z (grouped) -> one GEMV; o with its K in the grouped order
          C_ = QPK.QK + R.NV * R.DV; r_ = np.concatenate([np.arange(QPK.QK), QPK.QK + QPK._rows(R.DV), C_ + QPK._rows(R.DV)])
          a_ = P_.q8_records(P_.q8_rows(self.M, p_ + "attn_qkv_gate.weight", rows=r_), H)[0]
          o_ = P_.q8_records(P_.q8_rows(self.M, p_ + "ssm_out.weight", kperm=QPK._rows(R.DV)), R.NV * R.DV)[0]
          self.mixq[l] = (a_, len(r_), o_)
        elif MIX_QSA:                                                       # q (q | gate a head), k | v -> one GEMV; o
          rw_ = np.concatenate([P_.q8_rows(self.M, p_ + t) for t in ("attn_q.weight", "attn_k.weight", "attn_v.weight")])
          self.mixq[l] = (P_.q8_records(rw_, H)[0], rw_.shape[0], P_.q8_records(P_.q8_rows(self.M, p_ + "attn_output.weight"), R.NH * R.HD)[0])
      log(f"the mixers on the pool: " + ("the NPU's q8f streams in place" if Q8F and self.wcf else f"{sum(a.nbytes + o.nbytes for a, _, o in self.mixq.values()) / 1e9:.2f} GB of records") + f" ({time.perf_counter() - t0_:.0f} s)", flush=True)
    if SHX_POOL and HOST_ROUTE and GU16 and self.pool is not None:
      if Q8F and self.wcf:                                                  # the NPU's sgate / sup / sdn streams in place
        sx_ = lambda b_, of_, ff_: (Q8F_(b_ + of_["sgate"], ff_, b_ + of_["sup"], 2 * ff_, H), Q8F_(b_ + of_["sdn"], H, 0, H, ff_), ff_)
        self.shq = {l: sx_(self.wcf[l][1], self.packs[l][1], self.metas[l]["sgate"][1]) for l in range(NL)}
      else: self.shq = {l: self.pool.shexp_records(self.M, l) for l in range(NL)}
      log(f"the shared expert on the pool: {sum(a.nbytes + b.nbytes for a, b, _ in self.shq.values()) / 1e6:.0f} MB of records", flush=True)
    if HC_Q and self.pool is not None:
      t0_ = time.perf_counter(); W_ = lambda n: self.pool.hc_weight(self.M, n)
      self.hcq = {l: {k: (W_(f"blk.{l}.hc_{k}_down_inject.weight"), W_(f"blk.{l}.hc_{k}_up.weight")) for k in ("attn", "ffn")} for l in range(NL)}
      log(f"hyper-connections from the GGUF's weights: {sum(a[0].nbytes for d in self.hcq.values() for p in d.values() for a in p) / 1e6:.0f} MB ({time.perf_counter() - t0_:.0f} s)", flush=True)
      if Q8F:                                                               # (the fp16 copies -- the prefill's / the rows pass's -- rebuilt per use, bit for bit)
        for l in range(NL):
          for k_ in ("hc_attn_down_inject", "hc_attn_up", "hc_ffn_down_inject", "hc_ffn_up"): self.sms[l].pop(k_, None)
          self.hc16[l] = HC16(self.pool, self.hcq[l], {k: v for k, v in self.hc16[l].items() if not k.startswith(("hc_attn_", "hc_ffn_"))})
    if HEAD_SPLIT > 0 and self.pool is not None:                            # the pool's rows [n0, V) as Q8_0 records from the GGUF's own blocks (nothing requantised)
      kd_, dims_, raw_ = self.M.raw("output.weight"); assert kd_ == "Q8_0" and dims_[0] == H, (kd_, dims_)
      self.hn0 = int(self.Vn * HEAD_SPLIT) // 48 * 48; rows_ = np.asarray(raw_).reshape(dims_[1], H // 32 * 34)[self.hn0:self.Vn]
      if self.hview is not None: self.hrec, self.hn8 = Q8F_(np.frombuffer(self.hview, np.uint8).ctypes.data, 0, 0, self.Vn, H, g0=self.hn0 // 48), 0
      else: self.hrec, self.hn8 = self.pool.q8_records(rows_, H)
      log(f"head split: the NPU rows [0, {self.hn0}), the pool [{self.hn0}, {self.Vn}) (" + ("the NPU stream in place, its own weight buffer and slot" if self.hview is not None else f"{self.hrec.nbytes / 1e6:.0f} MB of records") + ")", flush=True)
    # the block buffers
    cs = QN.CS(K); self.sel_gu, self.sel_dn, self.sel1, self.wt = K.buf("sel_gu", 16, dtypes.int32), K.buf("sel_dn", 16, dtypes.int32), K.buf("sel1", 16, dtypes.int32), K.buf("moe_w", 12 * (TOPK + 1), dtypes.float32)
    poke(self.sel1, np.array([0] + [-1] * 15, np.int32)); self.sel2 = {}
    for l in range(NLX):                                                    # (the shared gate | up: sup's stream D bytes after sgate's, a slot)
      offs = self.packs[l][1]; d = offs["sup"] - offs["sgate"]
      if d not in self.sel2: self.sel2[d] = K.buf(f"sel2_{d}", 16, dtypes.int32); poke(self.sel2[d], np.array([0, d] + [-1] * 14, np.int32))
    self.d_up = {l: self.packs[l][1]["up"] - self.packs[l][1]["gate"] for l in range(NLX)}; self.posb = K.buf("posb", 1, dtypes.int32)
    self.mbuf, self.zero, self.fout, self.hrow = K.rows_buf("m_in", H), K.rows_buf("zrow", H), K.rows_buf("f_out", H), K.rows_buf("h_in", H)
    poke(self.zero, np.zeros((self.Rr, H), np.float32))
    self.NPF = QG.qgemvk_np(FF); self.y_gu = K.buf("y_gu", 2 * TOPK * self.NPF, dtypes.float32); self.y_sgu = K.buf("y_sgu", 2 * self.NPF, dtypes.float32)
    self.y_dn = K.buf("y_dn", (TOPK + 1) * QG.qgemvk_np(H), dtypes.float32); self.pk = Tensor.zeros(H // 128 * QG.SL_REC // 4, device=QN.DEV).contiguous().realize()
    if self.shq: poke(self.y_dn, np.zeros((TOPK + 1) * QG.qgemvk_np(H), np.float32))   # (the down GEMV's head 0, the shared expert's, is no longer written: weight 0)
    self.jits = {}; self.jd = Tensor.zeros(16, device=QN.DEV).contiguous().realize()
    for k, n in (("qkv", C_QKV), ("z", R.NV * R.DV), ("o", H), ("q", R.NH * 2 * R.HD), ("kv", 2 * R.NKV * R.HD)): K.buf(f"ct_{k}", -(-n // 48) * cs, dtypes.float32)
    self.ple_st = {}; self.want_logits = False; self.last_logits = None; self.cur_pos = 0
    if QSA_POOL: self.qsa_init()
    if HOST_ROUTE:                                                          # (one [NE + 1, H] fp32 array a layer: the router's rows, the shared gate's last -- the pool's FFN reads it whole)
      self.rsg = [np.ascontiguousarray(np.concatenate([sm["router"], sm["shexp_gate"].reshape(1, -1)]), np.float32) for sm in self.sms]
      self.router_h = [a[:NE] for a in self.rsg]; self.shg_h = [a[NE] for a in self.rsg]
      for l, sm in enumerate(self.sms): sm["router"], sm["shexp_gate"] = self.router_h[l], self.shg_h[l]   # (one copy: the small tensors' entries are views of rsg)
    log(f"ready in {time.perf_counter() - t0:.0f} s", flush=True)

  def recur(self, l): return l < self.NL and self.M.RECUR[l]

  # ---- QSA on the pool: the device projects (q | gate, k | v; o), the host / pool do the norms, RoPE, the K / V cache (fp16, host memory),
  # the indexer and its selection (beyond the budget) and the attention over the selected rows
  def qsa_init(self):
    tm = self.tmax; self.qc = {}
    for l in self.aidx:
      sm = self.sms[l]; self.qc[l] = dict(K=np.zeros((tm, R.NKV, R.HD), np.float16), V=np.zeros((tm, R.NKV, R.HD), np.float16),
        raw=np.zeros((RAW_ROWS if RAW_RING else tm, R4.IDXD), np.float32), kg=np.zeros((tm // R4.GROUP + 1, R4.IDXD), np.float32),
        qn=sm["q_norm"].astype(np.float32), kn=sm["k_norm"].astype(np.float32), iqn=sm["indexer_q_norm"].astype(np.float32), ikn=sm["indexer_k_norm"].astype(np.float32),
        iq=np.ascontiguousarray(sm["indexer_q_proj"]), ik=np.ascontiguousarray(sm["indexer_k_proj"]))

  def qsa_row(self, l, qg, kv, m, pos):
    """One row of a QSA layer at `pos`: qg [NH * 2 HD] (q | gate a head), kv [2 NKV HD], m [H] (the block input) -> the gated
    attention output [NH * HD] (the o projection's input)."""
    c = self.qc[l]; P = np.array([pos]); qg = qg.reshape(R.NH, 2 * R.HD); q, gate = qg[:, :R.HD], qg[:, R.HD:]
    q = R4.rope(R4.rms(q, c["qn"])[None], P)[0]; k = R4.rope(R4.rms(kv[:R.NKV * R.HD].reshape(R.NKV, R.HD), c["kn"])[None], P)[0]
    c["K"][pos] = k; c["V"][pos] = kv[R.NKV * R.HD:].reshape(R.NKV, R.HD)
    t = time.perf_counter(); c["raw"][pos % RAW_ROWS if RAW_RING else pos] = self.pool.gemv16(c["ik"], m); g = (pos + 1) // R4.GROUP
    if (pos + 1) % R4.GROUP == 0:                                           # a group completes: its pooled key (overwritten when re-run)
      c["kg"][g - 1] = R4.rope(R4.rms(c["raw"][(pos + 1 - R4.GROUP) % RAW_ROWS if RAW_RING else pos + 1 - R4.GROUP:][:R4.GROUP].mean(0), c["ikn"])[None, None], np.array([pos + 1 - R4.GROUP]))[0, 0]
    if g * R4.GROUP <= R4.BUDGET: sel = np.arange(pos + 1, dtype=np.int32)
    else:
      iq = R4.rope(R4.rms(self.pool.gemv16(c["iq"], m).reshape(R4.IDXH, R4.IDXD), c["iqn"])[None], P)[0]
      sc = self.pool.qsa_scores(iq, np.ascontiguousarray(c["kg"][:g])); kb = R4.BUDGET // R4.GROUP
      top = np.argpartition(-sc, kb - 1)[:kb]
      sel = np.concatenate([(top[:, None] * R4.GROUP + np.arange(R4.GROUP)[None]).ravel(), np.arange(g * R4.GROUP, pos + 1)]).astype(np.int32)
    self._pt("q_idx", t); t = time.perf_counter(); o = self.pool.qsa_attend(q, c["K"], c["V"], sel); self._pt("q_att", t)
    return (o * R4.sigmoid(gate)).reshape(-1).astype(np.float32)

  def qsa_qkv(self, K, l, _):
    Wl = self.Wl(l); x = self.mbuf if K is self.K else self.mR; n = K.real; a_h = K.rms_a(x, None, H, "a_h", norm=False)
    ct_q = gemm(K, Wl, "q", a_h, n, K.bufs["ct_q"]); ct_kv = gemm(K, Wl, "kv", a_h, n, K.bufs["ct_kv"])
    return K.unpack(ct_q, R.NH * 2 * R.HD, "q_rows"), K.unpack(ct_kv, 2 * R.NKV * R.HD, "kv_rows")

  def qsa_o(self, K, l, _):
    Wl = self.Wl(l); ob = K.rows_buf("qsa_o", R.NH * R.HD); a_o = K.rms_a(ob, None, R.NH * R.HD, "a_o", norm=False)
    return K.unpack(gemm(K, Wl, "o", a_o, K.real, K.bufs["ct_o"]), H, "mix_out")

  def qsa_block(self, l, m, pos0):
    """A QSA mixer for the rows m [n, H] at pos0 .. (n = 1: the decode Kernels; else the rows pass's) -> its output rows [n, H]."""
    n = m.shape[0]; K = self.K if n == 1 else self.KR; self.layer_w(l); fio = FAST_IO and n == 1
    if fio: QN.poke_head(self.mbuf, m[0].astype(np.float32))
    else: x = np.zeros((self.Rr, H), np.float32); x[:n] = m; poke(self.mbuf if n == 1 else self.mR, x)
    run = lambda tag, fn: (self.jits.setdefault((tag, l, n), TinyJit(functools.partial(fn, K, l))) if JIT else (lambda d: fn(K, l, d)))(self.jd)
    qr, kvr = run("qsa_qkv", self.qsa_qkv)
    if fio: qr, kvr = QN.peek_head(qr, R.NH * 2 * R.HD)[None], QN.peek_head(kvr, 2 * R.NKV * R.HD)[None]
    else: qr = peek(qr).reshape(-1, R.NH * 2 * R.HD); kvr = peek(kvr).reshape(-1, 2 * R.NKV * R.HD)
    o = np.zeros((self.Rr if not fio else 1, R.NH * R.HD), np.float32)
    for r in range(n): o[r] = self.qsa_row(l, qr[r], kvr[r], m[r], pos0 + r)
    (QN.poke_head if fio else poke)(K.rows_buf("qsa_o", R.NH * R.HD), o)
    out = run("qsa_o", self.qsa_o)
    return QN.peek_head(out, H)[None] if fio else peek(out).reshape(-1, H)[:n].copy()

  # ---- the DeltaNet on the pool (QWEN4_GDN_HOST): the device's in / out projections, the conv, the rule and the gated norm on the pool
  def gdn_host_init(self):
    """The DeltaNet's small weights as the pool reads them (qwen4_prefill.Chunk's too) -> self.gl, self.kh."""
    if getattr(self, "gl", None) is not None: return
    self.gl = {l: dict(ab=np.ascontiguousarray(np.concatenate([sm["linear_attn_in_proj_a_weight"], sm["linear_attn_in_proj_b_weight"]]).astype(np.float32)),
                       cw=np.ascontiguousarray(sm["linear_attn_conv1d_weight"][:, 0, :].T.astype(np.float32)), A=-np.exp(sm["linear_attn_A_log"].astype(np.float64)).astype(np.float32),
                       dt=sm["linear_attn_dt_bias"].astype(np.float32), nw=sm["linear_attn_norm_weight"].astype(np.float32))
               for l, sm in ((l, self.sms[l]) for l in self.gidx if l < self.NL)}
    self.kh = (np.arange(R.NV) // (R.NV // R.NK)).astype(np.int32)        # (the packed value heads: head h reads key head h / 2)

  def gdn_pull(self, P):
    """The device's DeltaNet states and conv rings (a rows prefill's) -> the host states for the token at P."""
    SZ = R.NV * R.DK * R.DV; S_all = peek(self.Sall); C_all = peek(self.Call); self.gst = {}
    for l, i in self.gidx.items():
      if l >= self.NL: continue
      ring = C_all[i * R.CONV * self.CP:(i + 1) * R.CONV * self.CP].reshape(R.CONV, self.CP)
      conv = np.stack([ring[(P - 3 + j) % R.CONV, :C_QKV] if P - 3 + j >= 0 else np.zeros(C_QKV, np.float32) for j in range(R.CONV - 1)]).astype(np.float32)
      self.gst[l] = dict(S=np.ascontiguousarray(S_all[i * SZ:(i + 1) * SZ].reshape(R.NV, R.DK, R.DV), np.float32), conv=conv)

  def gdn_in(self, l, _):
    K = self.K; Wl = self.Wl(l); a_h = K.rms_a(self.mbuf, None, H, "a_h", norm=False)
    ct_qkv = gemm(K, Wl, "qkv", a_h, 1, K.bufs["ct_qkv"]); ct_z = gemm(K, Wl, "z", a_h, 1, K.bufs["ct_z"])
    return K.unpack(ct_qkv, C_QKV, "qkv_rows"), K.unpack(ct_z, R.NV * R.DV, "z_rows")

  def gdn_out(self, l, _):
    K = self.K; Wl = self.Wl(l); ob = K.rows_buf("gdn_o", R.NV * R.DV); a_o = K.rms_a(ob, None, R.NV * R.DV, "a_og", norm=False)
    return K.unpack(gemm(K, Wl, "o", a_o, 1, K.bufs["ct_o"]), H, "mix_out")

  def gdn_rule(self, l, m, qkv, z):
    """The DeltaNet's conv / rule / gated norm on the pool for one row (the host states) -> the o projection's input [NV DV]."""
    self.gdn_host_init()
    if getattr(self, "gst", None) is None: self.gdn_pull(self.cur_pos)
    g = self.gl[l]; st = self.gst[l]; P = self.pool; ab = P.gemm32(g["ab"], m)
    ext = np.concatenate([st["conv"], qkv]); st["conv"] = ext[-(R.CONV - 1):].copy()
    q, k, v, beta, dec = P.gdn_prep(ext, g["cw"], ab, g["A"], g["dt"], R.NK, R.NV)
    return P.gdn_onorm(P.gdn_chunk(q, k, v, beta, dec, self.kh, st["S"]), z, g["nw"]).reshape(-1)

  def mix_pool_block(self, l, m, pos):
    """QWEN4_MIX_POOL: a mixer for one row m [H] wholly on the pool / host -> its output [H]."""
    a, n, o = self.mixq[l]; P = self.pool
    if GDN_FUSED and self.recur(l):
      self.gdn_host_init()
      if getattr(self, "gst", None) is None: self.gdn_pull(self.cur_pos)
      t = time.perf_counter(); g_ = self.gl[l]; st = self.gst[l]
      if not st["conv"].flags.c_contiguous or st["conv"].dtype != np.float32: st["conv"] = np.ascontiguousarray(st["conv"], np.float32)
      r = P.gdn_dec(a, n, g_["ab"], g_["cw"], g_["A"], g_["dt"], g_["nw"], self.kh, st["conv"], st["S"], o, R.NK, R.NV, m); self._pt("g_all", t); return r
    t = time.perf_counter(); y = P.q8_gemv(a, n, H, m); g = "g" if self.recur(l) else "q"; self._pt(f"{g}_in", t)
    t = time.perf_counter()
    if self.recur(l): C = n - R.NV * R.DV; oi = self.gdn_rule(l, m[None], y[None, :C], y[None, C:]); k = R.NV * R.DV
    else: nq = R.NH * 2 * R.HD; oi = self.qsa_row(l, y[:nq], y[nq:], m, pos); k = R.NH * R.HD
    self._pt(f"{g}_mid", t); t = time.perf_counter(); r = P.q8_gemv(o, H, k, oi); self._pt(f"{g}_out", t); return r

  def gdn_block(self, l, m):
    """A DeltaNet mixer for one row m [1, H] at self.cur_pos: q | k | v and z projected on the device, the conv / rule / norm on the pool
    (qwen4_prefill.Chunk.gdn's arithmetic, the host states), o projected on the device -> [1, H]."""
    self.gdn_host_init(); self.layer_w(l)
    if getattr(self, "gst", None) is None: self.gdn_pull(self.cur_pos)
    run = lambda tag, fn: (self.jits.setdefault((tag, l), TinyJit(functools.partial(fn, l))) if JIT else (lambda d: fn(l, d)))(self.jd)
    t = time.perf_counter(); QN.poke_head(self.mbuf, m[0].astype(np.float32)); qkv_r, z_r = run("gdn_in", self.gdn_in)
    if PROF: Device[QN.DEV].synchronize(); self._pt("g_in_run", t); t = time.perf_counter()
    qkv = QN.peek_head(qkv_r, C_QKV)[None]; z = QN.peek_head(z_r, R.NV * R.DV)[None]; self._pt("g_in_peek", t); t = time.perf_counter()
    g = self.gl[l]; st = self.gst[l]; P = self.pool; ab = P.gemm32(g["ab"], m)
    ext = np.concatenate([st["conv"], qkv]); st["conv"] = ext[-(R.CONV - 1):].copy()
    q, k, v, beta, dec = P.gdn_prep(ext, g["cw"], ab, g["A"], g["dt"], R.NK, R.NV); self._pt("g_prep", t); t = time.perf_counter()
    o = P.gdn_chunk(q, k, v, beta, dec, self.kh, st["S"]); self._pt("g_rule", t); t = time.perf_counter()
    o = P.gdn_onorm(o, z, g["nw"]).reshape(-1); self._pt("g_onorm", t); t = time.perf_counter()
    QN.poke_head(self.K.rows_buf("gdn_o", R.NV * R.DV), o); out = run("gdn_out", self.gdn_out)
    if PROF: Device[QN.DEV].synchronize(); self._pt("g_out_run", t); t = time.perf_counter()
    r = QN.peek_head(out, H)[None]; self._pt("g_out_peek", t); return r

  def mtp_step(self, h, tok, pos):
    """The MTP layer on one row: the trunk's (or the previous draft's) 4-stream residual h [HC*H] and the next token at `pos` ->
    (the MTP residual [HC*H], its top-1 draft). eh_proj and the HC / head mixers on the pool, the two blocks on the device."""
    l = self.NL; sm = self.hc[l]; h16 = self.hc16[l]
    en = R4.rms(self.M.embed([tok])[0], sm["nextn_enorm"]); hn = R4.grms(h[None], sm["nextn_hnorm"])[0].reshape(HC, H)
    res = np.concatenate([self.pool.gemv16(h16["nextn_eh_proj"], np.concatenate([en, hn[s]])) for s in range(HC)]).astype(np.float32)[None]
    poke(self.aix[self.aidx[l]], np.array([self.aidx[l], pos], np.int32))
    for kind, blk in (("attn", "mixer"), ("ffn", "ffn")):
      m, w = self.pool.hc_pre(res[0], sm[f"hc_{kind}_norm"], h16[f"hc_{kind}_down_inject"], h16[f"hc_{kind}_up"])
      res = R4.hc_post(res, self.block(blk, l, m, pos=pos)[None], w[None])
    xf = self.pool.hc_pre(res[0], sm["nextn_hc_head_norm"], h16["nextn_hc_head_down"], np.ascontiguousarray(self.sms[l]["nextn_hc_head_up"]))[0]
    return res[0], self.head_top(xf)

  def head_top(self, xf):
    """The head's top-1 on the final mixed row xf [H] (or every logit with want_logits)."""
    x = np.zeros((self.Rr, H), np.float32); x[0] = xf; poke(self.hrow, x)
    if self.hn0 and not self.want_logits: return self.head_split(xf)
    if self.want_logits:
      y = self.K.buf("logits", QG.qgemvk_np(self.Vn), dtypes.float32); self.qgemv("q8", self.Vn, H, y, self.head_all, self.sel0, self.hrow, self.hrow, nbuf=2)
      self.last_logits = peek(y)[:self.Vn].copy(); return int(np.argmax(self.last_logits))
    self.qgemv("q8", self.Vn, H, self.tops, self.head_all, self.sel0, self.hrow, self.hrow, nbuf=2, top=True)
    return int(OA.host_invalidate(self.K.head_reduce((0,))).numpy()[0])

  def head_split(self, xf):
    """QWEN4_HEAD_SPLIT: the NPU's top-1 GEMV over rows [0, n0) (its partials a task: max, column) while the pool's Q8_0 argmax reads
    rows [n0, V); the larger wins, the lower row on a tie (hrow poked by the caller)."""
    if getattr(self, "_hjit", None) is None:                               # (a graph: its last job runs async, the eager call would wait)
      def hgraph(_):                                                        # (two launches: a one-kernel jit is no graph, its call waits)
        self.K.rms_a(self.hrow, None, H, "a_hsplit", norm=False); return self.qgemv("q8", self.hn0, H, self.tops, self.head_all, self.sel0, self.hrow, self.hrow, nbuf=2, top=True)
      self._hjit = TinyJit(hgraph) if JIT else \
                   (lambda _: self.qgemv("q8", self.hn0, H, self.tops, self.head_all, self.sel0, self.hrow, self.hrow, nbuf=2, top=True))
    t = time.perf_counter(); self._hjit(self.jd); self._pt("h_npu_call", t)
    t = time.perf_counter(); pi, pv = self.pool.head_q8(self.hrec, self.hn8, self.Vn - self.hn0, H, xf); self._pt("h_pool", t)
    t = time.perf_counter(); Device[QN.DEV].synchronize(); T = OA.host_invalidate(self.tops).numpy()[:48].reshape(12, 4); j = int(np.argmax(T[:, 0])); self._pt("h_wait", t)   # (the first task holding the largest)
    return int(T[j, 1]) if T[j, 0] >= pv else self.hn0 + pi

  def layer_w(self, l):
    try: self.raw.slot_map(self.slots[l % self.NSLOT][0], self.wbufs[l][0], 0, self.packs[l][2], drain=False)
    except TypeError: self.raw.slot_map(self.slots[l % self.NSLOT][0], self.wbufs[l][0], 0, self.packs[l][2])

  def Wl(self, l): return W(self.views[(l % self.NSLOT, self.kind[l])], self.metas[l], self.sms[l])

  def qgemv(self, kd, N, Kd, y, w, sel, xs, nw, heads=1, act="plain", gu_np=0, yoff=0, nbuf=3, top=False):
    if kd == "q8" and Kd >= 2048: nbuf = min(nbuf, 2)                   # (q8 at K 2048 + the package: 2 buffers fit LSRAM)
    K = self.K; key = f"qgemv|{kd}|{N}|{Kd}|{heads}|{act}|{gu_np}|{yoff}|{nbuf}|{top}"
    src = QG.qgemvk_src(kd, N, Kd, heads=heads, act=act, gu_np=gu_np, yoff=yoff, eps=R.EPS, nbuf=nbuf, top=top)
    return K.call(key, src, y, self.pk if not top else self.pk_head, w, sel, K.desc(f"q_desc|{kd}|{Kd}", lambda: QG.qgemvk_desc(kd, Kd)), y, xs, nw)

  def mixer(self, l, _):
    K = self.K; Wl = self.Wl(l); a_h = K.rms_a(self.mbuf, None, H, "a_h", norm=False)
    if self.recur(l):
      i = self.gidx[l]; ct_qkv = gemm(K, Wl, "qkv", a_h, 1, K.bufs["ct_qkv"]); ct_z = gemm(K, Wl, "z", a_h, 1, K.bufs["ct_z"])
      a_o = K.gdn_tok3_q4(self.Sall, self.Call, self.sidx[i], self.posb, ct_qkv, ct_z, self.mbuf, self.Wab, self.Adt, self.Cwt, self.Nw, R.NV, R.NK, R.DK, R.DV, C_QKV, R.CONV, H)
    else:
      i = self.aidx[l]; ct_q = gemm(K, Wl, "q", a_h, 1, K.bufs["ct_q"]); ct_kv = gemm(K, Wl, "kv", a_h, 1, K.bufs["ct_kv"])
      q_rows = K.unpack(ct_q, R.NH * 2 * R.HD, "q_rows"); kv_rows = K.unpack(ct_kv, 2 * R.NKV * R.HD, "kv_rows")
      oc = K.attn_dec2(q_rows, kv_rows, self.QN, self.KN, self.ROPE, self.Kall, self.Vall, self.aix[i], R.NH, R.NKV, R.HD, self.tmax, R.ROT)
      a_o = K.rms_a(oc, None, R.NH * R.HD, "a_o", norm=False)
    return K.unpack(gemm(K, Wl, "o", a_o, 1, K.bufs["ct_o"]), H, "mix_out")

  def host_route(self, l, m):
    """The router and the shared expert's gate on the pool (fp32, the reference's arithmetic: softmax, top 8 -- the first index on ties
    --, renormalised; sigmoid of the gate) -> the tables route_src writes (sel_gu / sel_dn: expert x stream stride, -1 past 8; wt[0]
    the shared expert's weight, wt[1..8] the experts'), poked."""
    top, w, sgl = self.route(l, m); meta = self.metas[l]
    sg = np.full(16, -1, np.int32); sd = np.full(16, -1, np.int32); wt = np.zeros(16, np.float32)
    sg[:TOPK], sd[:TOPK] = top * meta["gate"][4], top * meta["down"][4]; wt[1:TOPK + 1] = w
    if GU16: sg[TOPK:2 * TOPK] = self.d_up[l] + top * meta["gate"][4]
    wt[0] = sgl
    if l in self.shq: self._sg = wt[0]; wt[0] = 0.0                         # (the pool's shared expert, added on the host)
    for b_, a_ in ((self.sel_gu, sg), (self.sel_dn, sd), (self.wt, wt)): (QN.poke_head if FAST_IO else poke)(b_, a_)

  def route(self, l, m):
    """The router on the pool: (the top 8 -- the first index on ties --, their renormalised softmax weights, the shared expert's gate)."""
    r = self.pool.gemm32(self.router_h[l], m[None])[0]; pr = np.exp(r - r.max()); pr /= pr.sum()
    top = np.argsort(-pr, kind="stable")[:TOPK]; w = pr[top] / pr[top].sum()
    return top, w, 1.0 / (1.0 + np.exp(-np.float32(self.pool.gemm32(self.shg_h[l][None], m[None])[0, 0])))

  def ffn_pool(self, l, m):
    """The decode FFN wholly on the pool, one call (q4_pool.ffn_q4m): the router and the shared gate (fp32, the host's routing math), the 8 routed
    experts from the NPU's q4m streams in place (the cached view) and the shared expert from the GGUF's Q8_0 records ->
    sum_e w_e expert_e(m) + sigmoid(gate) shared(m)."""
    if l not in self._fq:
      o = self.packs[l][1]; mt = self.metas[l]
      self._fq[l] = (np.array([o["gate"], o["up"], o["down"]], np.int64), np.array([mt["gate"][4], mt["up"][4], mt["down"][4]], np.int64))
    off, st = self._fq[l]; gu, dn, _ = self.shq[l]
    return self.pool.ffn_q4m(self.rsg[l], self.wcv[l][1], off, st, gu, dn, m, topk=TOPK, ff=FF)[0].copy()

  def ffn(self, l, _):
    K = self.K; Wl = self.Wl(l); m = self.mbuf
    S_gu, S_dn = Wl.meta["gate"][4], Wl.meta["down"][4]
    if not HOST_ROUTE:
      rl = K.gemv(m, self.router, H, NE, "rlog", norm=False, idx=self.lidx[l]); g = K.gemv(m, self.shg8, H, 8, "sgl", norm=False, idx=self.lidx[l])
      K.call(f"route|softmax+sg|{NE}|{TOPK}|{S_gu}|{S_dn}", RT.route_src("softmax+sg", NE, TOPK, S_gu, S_dn, woff=1), self.sel_gu, self.sel_dn, self.wt, rl, rl, g)
    kq = QN.Layer.KIND[Wl.meta["gate"][0]]; kd = QN.Layer.KIND[Wl.meta["down"][0]]; NP = QG.qgemvk_np(H); NPF = self.NPF
    if GU16 and HOST_ROUTE:                                                 # (NP(FF) = NPF: up's head h at y[(8 + h) NPF], as the two launches wrote it)
      self.qgemv(kq, FF, H, self.y_gu, Wl.st["gate"], self.sel_gu, m, m, heads=2 * TOPK)
      if l in self.shq:                                                     # (the shared expert on the pool: down's 8 heads, the combine)
        self.qgemv(kd, H, FF, self.y_dn, Wl.st["down"], self.sel_dn, self.y_gu, m, heads=TOPK, act="swiglu", gu_np=NPF, yoff=NP)
        return K.call(f"moe_comb2|{H}|{NP}|{TOPK + 1}", QG.moe_comb2_src(H, NP, TOPK + 1, nt=4), self.fout, self.zero, self.y_dn, self.wt,
                      K.desc(f"moe_comb2_desc|{H}|{NP}|{TOPK + 1}", lambda: QG.moe_comb2_desc(H, NP, TOPK + 1)))
      self.qgemv("q8", FF, H, self.y_sgu, Wl.st["sgate"], self.sel2[self.packs[l][1]["sup"] - self.packs[l][1]["sgate"]], m, m, heads=2, nbuf=2)
    else:
      self.qgemv(kq, FF, H, self.y_gu, Wl.st["gate"], self.sel_gu, m, m, heads=TOPK); self.qgemv(kq, FF, H, self.y_gu, Wl.st["up"], self.sel_gu, m, m, heads=TOPK, yoff=TOPK * NPF)
      self.qgemv("q8", FF, H, self.y_sgu, Wl.st["sgate"], self.sel1, m, m, nbuf=2); self.qgemv("q8", FF, H, self.y_sgu, Wl.st["sup"], self.sel1, m, m, yoff=NPF, nbuf=2)
    self.qgemv(kd, H, FF, self.y_dn, Wl.st["down"], self.sel_dn, self.y_gu, m, heads=TOPK, act="swiglu", gu_np=NPF, yoff=NP)
    self.qgemv("q8", H, FF, self.y_dn, Wl.st["sdn"], self.sel1, self.y_sgu, m, act="swiglu", gu_np=NPF)
    return K.call(f"moe_comb2|{H}|{NP}|{TOPK + 1}", QG.moe_comb2_src(H, NP, TOPK + 1, nt=4), self.fout, self.zero, self.y_dn, self.wt,
                  K.desc(f"moe_comb2_desc|{H}|{NP}|{TOPK + 1}", lambda: QG.moe_comb2_desc(H, NP, TOPK + 1)))

  PROF = {}   # QWEN4_PROF=1: seconds by part (map, poke, run, peek, host; x_*: the host's parts, inside "host" except x_qsa_block's device time)
  def _pt(self, k, t):
    if PROF: self.PROF[k] = self.PROF.get(k, 0.0) + time.perf_counter() - t

  def block(self, kind, l, m, pos=None):
    """m [H] -> the block's output row [H] (the layer's weights mapped into its slot first)."""
    if kind == "mixer" and l in self.mixq: return self.mix_pool_block(l, m, self.cur_pos if pos is None else pos)
    if kind == "ffn" and l in self.wcv and l in self.shq: t = time.perf_counter(); r = self.ffn_pool(l, m); self._pt("x_ffn_pool", t); return r
    if kind == "mixer" and not self.recur(l) and QSA_POOL: return self.qsa_block(l, m[None], self.cur_pos if pos is None else pos)[0]
    if kind == "mixer" and self.recur(l) and GDN_HOST: return self.gdn_block(l, m[None])[0]
    t0 = time.perf_counter(); self.layer_w(l); t1 = time.perf_counter()
    if kind == "ffn" and HOST_ROUTE: self.host_route(l, m)
    if FAST_IO: QN.poke_head(self.mbuf, m.astype(np.float32))        # (row 0 only: the other rows stay zero)
    else: x = np.zeros((self.Rr, H), np.float32); x[0] = m; poke(self.mbuf, x)
    fn = self.mixer if kind == "mixer" else self.ffn; t2 = time.perf_counter()
    if JIT:
      key = (kind, l)
      if key not in self.jits: self.jits[key] = TinyJit(functools.partial(fn, l))
      out = self.jits[key](self.jd)
    else: out = fn(l, None)
    shx = self.pool.shexp_q8(*self.shq[l], m) if kind == "ffn" and l in self.shq else None   # (the pool, while the graph's last job runs)
    if PROF: Device[QN.DEV].synchronize()
    t3 = time.perf_counter(); r = QN.peek_head(out, H) if FAST_IO else peek(out).reshape(-1, H)[0].copy(); t4 = time.perf_counter()
    if shx is not None: r = r + np.float32(self._sg) * shx
    if PROF:
      for k, v in (("map", t1 - t0), ("poke", t2 - t1), (f"run_{kind}", t3 - t2), ("peek", t4 - t3)): self.PROF[k] = self.PROF.get(k, 0.0) + v
    return r

  def step(self, tok, pos):
    """One token at `pos` through the 40 layers and the head -> the next token (greedy)."""
    poke(self.posb, np.array([pos], np.int32)); self.cur_pos = pos
    for l, i in self.aidx.items(): poke(self.aix[i], np.array([i, pos], np.int32))
    if self.M.PLE_LAYERS:                                                   # (the n-gram rows' pages requested now: read while layer 0 runs)
      self.M.ple_prefetch(R4.ple_ids(self.M, self.ple_st.get("ids", [self.M.PLE_EOS] * (self.M.PLE_N - 1)) + [tok], 1))
    hyper = np.tile(self.M.embed([tok]), (1, HC)); ts = time.perf_counter(); pre = sum(self.PROF.values())
    fold = HC_FOLD and self.hcq is not None; pend = None                     # (fold: the previous block's (y, w), applied by the next hc_pre's call)
    if fold: hyper = np.ascontiguousarray(hyper, np.float32)
    for l in range(self.NL):
      sm = self.hc[l]
      if l in self.M.PLE_LAYERS:
        if pend is not None: hyper = R4.hc_post(hyper, pend[0][None], pend[1]); pend = None
        t = time.perf_counter(); hyper = hyper + self.ple(l, hyper, [tok]); self._pt("x_ple", t)
        if fold: hyper = np.ascontiguousarray(hyper, np.float32)
      for kind, blk in (("attn", "mixer"), ("ffn", "ffn")):
        t = time.perf_counter()
        if fold and pend is not None: m, w = self.pool.hc_post_pre_q(hyper[0], pend[0], pend[1][0], sm[f"hc_{kind}_norm"], *self.hcq[l][kind]); m, w = m[None], w[None]; pend = None
        elif self.hcq is not None: m, w = self.pool.hc_pre_q(hyper[0], sm[f"hc_{kind}_norm"], *self.hcq[l][kind]); m, w = m[None], w[None]
        elif self.pool is not None:
          h16 = self.hc16[l]; m, w = self.pool.hc_pre(hyper[0], sm[f"hc_{kind}_norm"], h16[f"hc_{kind}_down_inject"], h16[f"hc_{kind}_up"]); m, w = m[None], w[None]
        else: m, w = QN.hc_pre(sm, kind, hyper)
        self._pt("x_hc", t); t = time.perf_counter(); y = self.block(blk, l, m[0])
        if blk == "mixer" and not self.recur(l): self._pt("x_qsa_block", t)
        elif blk == "mixer" and GDN_HOST: self._pt("x_gdn_block", t)
        if fold: pend = (y, w); continue
        t = time.perf_counter(); hyper = R4.hc_post(hyper, y[None], w); self._pt("x_post", t)
    if pend is not None: hyper = R4.hc_post(hyper, pend[0][None], pend[1])
    if PROF: self.PROF["host"] = self.PROF.get("host", 0.0) + (time.perf_counter() - ts) - (sum(self.PROF.values()) - pre)
    self.last_hyper = hyper[0].copy()                                       # (the MTP's input: the residual before the final mixer)
    t_head = time.perf_counter()
    o = self.out_hc
    if self.pool is not None: xf = self.pool.hc_pre(hyper[0], o["output_hc_norm"], self.out16["output_hc_down"], self.out16["output_hc_up"])[0][None]
    else:
      hn = R4.grms(hyper, o["output_hc_norm"]); g = R4.sigmoid(R4.silu((hn @ o["output_hc_down"].T) / HC) @ o["output_hc_up"].T); xf = (g * hn).reshape(1, HC, H).mean(1)
    x = np.zeros((self.Rr, H), np.float32); x[0] = xf[0]; poke(self.hrow, x)
    if self.hn0 and not self.want_logits: r = self.head_split(xf[0].astype(np.float32)); self._pt("x_head", t_head); return r
    if self.want_logits:                                                   # the gate's mode: every logit back (no top-1 on the device)
      y = self.K.buf("logits", QG.qgemvk_np(self.Vn), dtypes.float32); self.qgemv("q8", self.Vn, H, y, self.head_all, self.sel0, self.hrow, self.hrow, nbuf=2)
      self.last_logits = peek(y)[:self.Vn].copy(); return int(np.argmax(self.last_logits))
    self.qgemv("q8", self.Vn, H, self.tops, self.head_all, self.sel0, self.hrow, self.hrow, nbuf=2, top=True)
    ids = self.K.head_reduce((0,)); r = int(OA.host_invalidate(ids).numpy()[0]); self._pt("x_head", t_head); return r

  def ple(self, l, hyper, ids):
    """qwen4_ref.ple on the packed small tensors (the table rows from the GGUF's memory map)."""
    sm = self.hc[l]; st = self.ple_st; M = self.M; n = hyper.shape[0]; ctx = M.PLE_N - 1
    hist = st.get("ids", [M.PLE_EOS] * ctx) + list(ids); st["ids"] = hist[-ctx:]
    emb = M.ple_rows(R4.ple_ids(M, hist, n).ravel()).reshape(n, -1)
    mm = (lambda w, x: self.pool.gemm32(w, x)) if self.pool is not None else (lambda w, x: x @ w.T)   # (the pool: fp32, the two big products of a chunk)
    if n == 1 and PLE16 and self.pool is not None:                         # (a decode row: the fp16 weights the fp32 copies came from, half the bytes)
      s16 = self.sms[l]; mm = lambda w, x: self.pool.gemv16(s16[w], x[0])[None]
      key = R4.grms(mm("ple_key", emb), sm["ple_norm_key"]).reshape(n, HC, H); val = mm("ple_value", emb)
    else: key = R4.grms(mm(sm["ple_key"], emb), sm["ple_norm_key"]).reshape(n, HC, H); val = mm(sm["ple_value"], emb)
    qry = R4.grms(hyper, sm["ple_norm_query"]).reshape(n, HC, H)
    gate = (key * qry).sum(-1) * np.float32(H ** -0.5); gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
    gv = (R4.sigmoid(gate)[:, :, None] * val[:, None, :]).reshape(n, HC * H); gvn = R4.grms(gv, sm["ple_norm_conv"])
    cw = sm["ple_conv1d"]; Kk = cw.shape[1]; dil = M.PLE_N; past = st.get("conv", np.zeros(((Kk - 1) * dil, HC * H), np.float32))
    ext = np.concatenate([past, gvn]); st["conv"] = ext[-(Kk - 1) * dil:]; P = len(past); conv = np.zeros_like(gvn); self._ple_rows = (past, gvn)
    for j in range(Kk): conv += ext[P - (Kk - 1 - j) * dil:P - (Kk - 1 - j) * dil + n] * cw[:, j][None]
    return (gv + R4.silu(conv)).astype(np.float32, copy=False)   # (float32 throughout: a float64 scalar would promote the residual)

  # ---- the rows pass (the prefill): M consecutive tokens through every layer at once
  def rows_init(self, M):
    assert M <= 4, "the rows MoE is wrong past 4 rows (check/rows_det.py: rows 3+ of a 6-row pass differ run to run)"
    if getattr(self, "KR", None) is not None and self.KR.real == M: return
    import qwen4_kernels as Q4
    K = self.KR = QN.Kernels4(2, 24, R.EPS, real=M); cs = QN.CS(K); NG = len(self.gidx); SZ = R.NV * R.DK * R.DV
    for k, n in (("qkv", C_QKV), ("z", R.NV * R.DV), ("o", H), ("q", R.NH * 2 * R.HD), ("kv", 2 * R.NKV * R.HD)): K.buf(f"ct_{k}", -(-n // 48) * cs, dtypes.float32)
    if getattr(self, "banks", None) is None or self._banks_m < M:                # one bank buffer for every pass size (the largest so far)
      MB = max(M, ROWS); self.banks = self.K.buf("gdn_banks", max(1, (MB - 1) * NG * SZ), dtypes.float32); self.rawm = self.K.buf("gdn_raw", NG * MB * self.CP, dtypes.float32); self._banks_m = MB
    self.accb = K.buf("accb", 1, dtypes.int32); poke(self.accb, np.array([M], np.int32))
    self.mR, self.zR, self.oR = K.rows_buf("m_in", H), K.rows_buf("zrow", H), K.rows_buf("f_out", H); poke(self.zR, np.zeros((self.Rr, H), np.float32))
    NPF, NPH, AB = QG.qgemvk_np(FF), QG.qgemvk_np(H), H // 128 * QG.SL_REC // 4
    self.r_pk = K.buf("moe_pk", M * AB, dtypes.float32); self.r_ygu = K.buf("moe_ygu", 2 * M * TOPK * NPF, dtypes.float32); self.r_ysgu = K.buf("moe_ysgu", 2 * M * NPF, dtypes.float32)
    self.r_ydn = K.buf("moe_ydn", M * TOPK * NPH, dtypes.float32); self.r_ysdn = K.buf("moe_ysdn", M * NPH, dtypes.float32)
    self.r_selgu, self.r_seldn, self.r_wt = K.buf("moe_selgu", 16 * M, dtypes.int32), K.buf("moe_seldn", 16 * M, dtypes.int32), K.buf("moe_wt", 16 * M, dtypes.float32)
    self.r_sel0 = K.buf("moe_sel0", 16, dtypes.int32); poke(self.r_sel0, np.zeros(16, np.int32)); self.Q4 = Q4; self.rjits = {}

  def rqgemv(self, kd, N, Kd, y, w, sel, pkg, heads=1, act_heads=1, act="pkg", gu_np=0, yoff=0, xs=None, nbuf=3):
    """qwen36_spec.MoELayers.qgemv: the rows' qdot GEMVs (a row's package shared by its heads; LSRAM-fitted buffer count)."""
    K = self.KR; nbuf = min(nbuf, max(1, (32768 - Kd // 128 * QG.SL_REC - 256 - (2 * Kd * 4 if act == "swiglu" else 0)) // QG.SLB[kd]))
    key = f"moe_qgemv|{kd}|{N}|{Kd}|{heads}|{act_heads}|{act}|{gu_np}|{yoff}|{nbuf}"
    src = QG.qgemvk_src(kd, N, Kd, heads=heads, act_heads=act_heads, act=act, gu_np=gu_np, yoff=yoff, eps=R.EPS, nbuf=nbuf)
    return K.call(key, src, y, pkg, w, sel, K.desc(f"q_desc|{kd}|{Kd}", lambda: QG.qgemvk_desc(kd, Kd)), y, xs if xs is not None else pkg, pkg)

  def mixer_rows(self, l, _):
    K = self.KR; M = K.real; Wl = self.Wl(l); a_h = K.rms_a(self.mR, None, H, "a_h", norm=False)
    if self.M.RECUR[l]:
      i = self.gidx[l]; ct_qkv = gemm(K, Wl, "qkv", a_h, M, K.bufs["ct_qkv"]); ct_z = gemm(K, Wl, "z", a_h, M, K.bufs["ct_z"])
      a_o = K.gdn_tokm_q4(self.Sall, self.Call, self.sidx[i], self.posb, ct_qkv, ct_z, self.mR, self.Wab, self.Adt, self.Cwt, self.Nw, self.banks, self.rawm,
                          R.NV, R.NK, R.DK, R.DV, C_QKV, R.CONV, H, len(self.gidx))
    else:
      i = self.aidx[l]; ct_q = gemm(K, Wl, "q", a_h, M, K.bufs["ct_q"]); ct_kv = gemm(K, Wl, "kv", a_h, M, K.bufs["ct_kv"])
      q_rows = K.unpack(ct_q, R.NH * 2 * R.HD, "q_rows"); kv_rows = K.unpack(ct_kv, 2 * R.NKV * R.HD, "kv_rows")
      oc = K.attn_decm(q_rows, kv_rows, self.QN, self.KN, self.ROPE, self.Kall, self.Vall, self.aix[i], R.NH, R.NKV, R.HD, self.tmax, R.ROT)
      a_o = K.rms_a(oc, None, R.NH * R.HD, "a_o", norm=False)
    return K.unpack(gemm(K, Wl, "o", a_o, M, K.bufs["ct_o"]), H, "mix_out")

  def ffn_rows(self, l, _):
    K = self.KR; M = K.real; Wl = self.Wl(l); x = self.mR; S_gu, S_dn = Wl.meta["gate"][4], Wl.meta["down"][4]; NPF, NPH = QG.qgemvk_np(FF), QG.qgemvk_np(H)
    K.call(f"qact4m|{H}|{M}|plain", QG.qact4m_src(H, heads=M, mode="plain"), self.r_pk, x, x)
    rl = K.gemv(x, self.router, H, NE, "rlog", norm=False, idx=self.lidx[l]); g = K.gemv(x, self.shg8, H, 8, "sgl", norm=False, idx=self.lidx[l])
    K.call(f"route_rows|{NE}|{TOPK}|{M}|{S_gu}|{S_dn}", self.Q4.route_rows_src(NE, TOPK, M, S_gu, S_dn), self.r_selgu, self.r_seldn, self.r_wt, rl, g)
    kq, kd = QN.Layer.KIND[Wl.meta["gate"][0]], QN.Layer.KIND[Wl.meta["down"][0]]
    self.rqgemv(kq, FF, H, self.r_ygu, Wl.st["gate"], self.r_selgu, self.r_pk, heads=M * TOPK, act_heads=M)
    self.rqgemv(kq, FF, H, self.r_ygu, Wl.st["up"], self.r_selgu, self.r_pk, heads=M * TOPK, act_heads=M, yoff=M * TOPK * NPF)
    self.rqgemv("q8", FF, H, self.r_ysgu, Wl.st["sgate"], self.r_sel0, self.r_pk, heads=M, act_heads=M, nbuf=2)
    self.rqgemv("q8", FF, H, self.r_ysgu, Wl.st["sup"], self.r_sel0, self.r_pk, heads=M, act_heads=M, yoff=M * NPF, nbuf=2)
    self.rqgemv(kd, H, FF, self.r_ydn, Wl.st["down"], self.r_seldn, self.r_pk, heads=M * TOPK, act="swiglu", gu_np=NPF, xs=self.r_ygu)
    self.rqgemv("q8", H, FF, self.r_ysdn, Wl.st["sdn"], self.r_sel0, self.r_pk, heads=M, act="swiglu", gu_np=NPF, xs=self.r_ysgu)
    return K.call(f"comb_rows|{H}|{NPH}|{TOPK}|{M}", self.Q4.comb_rows_src(H, NPH, TOPK, M), self.oR, self.zR, self.r_ysdn, self.r_ydn, self.r_wt)

  def rows_block(self, kind, l, m):
    """m [M, H] -> the block's output rows [M, H] (the rows' Kernels; a TinyJit graph per (block, layer, M))."""
    if kind == "mixer" and not self.recur(l) and QSA_POOL: return self.qsa_block(l, m, self.cur_pos)
    M = m.shape[0]; self.layer_w(l); x = np.zeros((self.Rr, H), np.float32); x[:M] = m; poke(self.mR, x); fn = self.mixer_rows if kind == "mixer" else self.ffn_rows
    if JIT:
      key = (kind, l, M)
      if key not in self.rjits: self.rjits[key] = TinyJit(functools.partial(fn, l))
      out = self.rjits[key](self.jd)
    else: out = fn(l, None)
    return peek(out).reshape(-1, H)[:M].copy()

  def rows_pass(self, toks, pos0):
    """len(toks) consecutive prompt tokens at pos0 .. through the 40 layers (no head): the DeltaNet states / rings and the attention
    caches advance as a token-at-a-time pass would leave them (gdn_commit of all M rows at the end). -> the final residual rows."""
    hyper = self.rows_layers(toks, pos0); self.commit(len(toks)); return hyper

  def commit(self, a):
    """Keep the first a rows of the last rows pass: the DeltaNet states / rings (gdn_commit from the banks), the n-gram history and
    its conv state rebuilt from the kept rows (the attention caches' later rows are overwritten by the next pass)."""
    M = self.KR.real; poke(self.accb, np.array([a], np.int32))
    self.KR.gdn_commit(self.Sall, self.banks, self.Call, self.rawm, self.accb, self.posb, R.NV, R.DK, R.DV, C_QKV, R.CONV, M, len(self.gidx))
    if a < M and getattr(self, "_ple_snap", None) is not None:
      ids0, (past, gvn) = self._ple_snap, self._ple_rows; ctx = self.M.PLE_N - 1
      self.ple_st["ids"] = (ids0 + list(self._rows_toks[:a]))[-ctx:]; self.ple_st["conv"] = np.concatenate([past, gvn[:a]])[-len(past):]

  def rows_layers(self, toks, pos0):
    """The rows pass's layers (no commit) -> the 4-stream residual rows [M, HC*H] before the final mixer."""
    M = len(toks); self.rows_init(M); poke(self.posb, np.array([pos0], np.int32)); self._rows_toks = list(toks); self.cur_pos = pos0
    self._ple_snap = list(self.ple_st.get("ids", [self.M.PLE_EOS] * (self.M.PLE_N - 1)))
    for l, i in self.aidx.items(): poke(self.aix[i], np.array([i, pos0], np.int32))
    hyper = np.tile(self.M.embed(toks), (1, HC)).astype(np.float32)
    for l in range(self.NL):
      sm = self.hc[l]
      if l in self.M.PLE_LAYERS: hyper = hyper + self.ple(l, hyper, toks)
      for kind, blk in (("attn", "mixer"), ("ffn", "ffn")):
        if self.pool is not None:
          h16 = self.hc16[l]; mw = [self.pool.hc_pre(hyper[r], sm[f"hc_{kind}_norm"], h16[f"hc_{kind}_down_inject"], h16[f"hc_{kind}_up"]) for r in range(M)]
          m, w = np.stack([a for a, _ in mw]), np.stack([b for _, b in mw])
        else: m, w = QN.hc_pre(sm, kind, hyper)
        hyper = R4.hc_post(hyper, self.rows_block(blk, l, m), w)
    return hyper

  def prefill(self, ids):
    """The prompt: qwen4_prefill's chunked prefill (QWEN4_PREFILL=chunk, the default), or (rows) the rows passes below."""
    if PREFILL == "chunk":
      import qwen4_prefill as QP; return QP.prefill(self, QP.chunk_for(self, len(ids) - 1), ids)
    return self.prefill_rows(ids)

  def prefill_rows(self, ids):
    """The prompt: all but its last token in rows passes of ROWS (a pass that would straddle an attention slice change, and the tail,
    a token at a time), then the last token through the decode step -> the first new token."""
    from qwen38_kernels import attn_rows_exact
    p, n = 0, len(ids)
    while ROWS > 1 and n - 1 - p >= ROWS:
      if attn_rows_exact(R.NH, R.HD, self.tmax, p, ROWS) < ROWS: self.step(ids[p], p); p += 1; continue
      self.rows_pass(ids[p:p + ROWS], p); p += ROWS
    while p < n - 1: self.step(ids[p], p); p += 1
    return self.step(ids[-1], n - 1)

  # ---- speculative decoding with the MTP layer (Qwen3.5's scheme: verify [t, d1 .. dk], keep the greedy-equal prefix)
  def final_top(self, hyper_row):
    o = self.out_hc; xf = self.pool.hc_pre(hyper_row, o["output_hc_norm"], self.out16["output_hc_down"], self.out16["output_hc_up"])[0]
    return self.head_top(xf)

  def mtp_catchup(self, H_rows, nxt, pos0):
    """The MTP over true positions pos0 .. (residual rows, the tokens after them) -> the last row's (MTP residual, draft)."""
    out = None
    for j, (h, t) in enumerate(zip(H_rows, nxt)): out = self.mtp_step(h, t, pos0 + j)
    return out

  def spec_generate(self, ids, n_new, k=SPEC_K, stop=(IM_END,), on_token=None):
    """Greedy speculative decoding: the prompt through the rows prefill (each position's residual kept for the MTP's catch-up), then
    verify passes of 1 + k rows. -> (tokens, prefill s, decode s, passes, drafts accepted)."""
    from qwen38_kernels import attn_rows_exact
    assert not GDN_HOST, "speculative decoding keeps the DeltaNet states on the device (QWEN4_GDN_HOST=0)"
    t0 = time.perf_counter(); n = len(ids); Hs = []; p = 0
    while ROWS > 1 and n - 1 - p >= ROWS and attn_rows_exact(R.NH, R.HD, self.tmax, p, ROWS) == ROWS:
      Hs += list(self.rows_pass(ids[p:p + ROWS], p)); p += ROWS
    while p < n: y = self.step(ids[p], p); Hs.append(self.last_hyper); p += 1
    res, d = self.mtp_catchup(Hs, ids[1:] + [y], 0); t_pre = time.perf_counter() - t0
    out = [y]; pos = n; passes = acc = 0; t1 = time.perf_counter()
    if on_token: on_token(y)
    while len(out) < n_new and out[-1] not in stop:
      drafts = [d]
      while len(drafts) < k: res, d2 = self.mtp_step(res, drafts[-1], pos + len(drafts) - 1); drafts.append(d2)
      rows = [out[-1]] + drafts; M = len(rows)
      if attn_rows_exact(R.NH, R.HD, self.tmax, pos, M) < M:                      # (a pass would straddle a slice change: one token)
        y = self.step(out[-1], pos); Hr = [self.last_hyper]; z = [y]; a = 1
      else:
        Hr = list(self.rows_layers(rows, pos)); z = [self.final_top(h) for h in Hr]
        a = 1
        while a < M and rows[a] == z[a - 1]: a += 1
        self.commit(a); Hr, z = Hr[:a], z[:a]
      passes += 1; acc += a - 1
      for t in z:
        out.append(t)
        if on_token: on_token(t)
        if t in stop or len(out) >= n_new: break
      res, d = self.mtp_catchup(Hr, z, pos); pos += len(z)
    return out[:n_new], t_pre, time.perf_counter() - t1, passes, acc

  def reset(self):
    """A new sequence: the DeltaNet states and conv rings to zero, the n-gram history cleared (the attention caches are overwritten)."""
    poke(self.Sall, np.zeros(len(self.gidx) * R.NV * R.DK * R.DV, np.float32)); poke(self.Call, np.zeros(len(self.gidx) * R.CONV * self.CP, np.float32)); self.ple_st = {}; self.gst = None

  def generate(self, ids, n_new, stop=(IM_END,), on_token=None):
    t0 = time.perf_counter(); nxt = self.prefill(ids)
    t_pre = time.perf_counter() - t0; out = [nxt]; pos = len(ids); t1 = time.perf_counter()
    if on_token: on_token(nxt)
    while len(out) < n_new and out[-1] not in stop:
      out.append(self.step(out[-1], pos)); pos += 1
      if on_token: on_token(out[-1])
    return out, t_pre, time.perf_counter() - t1


TOK = os.environ.get("QWEN4_TOK", QW.DEFAULT)   # the directory of tokenizer.json (download.sh puts Qwen3.5-9B's there: the same vocab and merges as Qwen4)


def chat_text(prompt, system="Reasoning effort is set to off."):
  """The chat template with thinking off (an empty think block), as the gates' prompts were built."""
  return f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("prompt", nargs="?", help="a user message (the chat template, thinking off); or --ids")
  ap.add_argument("--ids", help="prompt token ids, comma-separated (the gates' form)"); ap.add_argument("--max-new", type=int, default=16)
  ap.add_argument("--tok", default=TOK, help="the directory of tokenizer.json (QWEN4_TOK)")
  ap.add_argument("--tmax", type=int, default=512); ap.add_argument("--cache", default=QN.CACHE)
  ap.add_argument("--repeat", type=int, default=1, help="generate this many times (the later runs without the graphs' first captures)")
  ap.add_argument("--force", default="", help="teacher-forced: feed these ids, print the device's top-5 log-probabilities at every step")
  ap.add_argument("--ignore-eos", action="store_true", help="decode --max-new tokens past <|im_end|> (timing)"); a = ap.parse_args()
  if (a.prompt is None) == (a.ids is None): ap.error("give a prompt or --ids")
  tk = None
  if a.prompt is not None:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(a.tok, "tokenizer.json")); ids = tk.encode(chat_text(a.prompt), add_special_tokens=False).ids
  else: ids = [int(v) for v in a.ids.split(",")]
  m = Model(a.cache, tmax=max(a.tmax, len(ids) + a.max_new + 8)); print(f"{len(ids)} prompt tokens", flush=True)
  def show():                                                              # the ids as they come, or the text (its new suffix a token)
    if tk is None: return lambda t: print(t, end=" ", flush=True)
    got, shown = [], [""]
    def f(t):
      got.append(t); txt = tk.decode([x for x in got if x != IM_END]); print(txt[len(shown[0]):], end="", flush=True); shown[0] = txt
    return f
  if a.force:
    m.want_logits = True; force = [int(v) for v in a.force.split(",")]
    m.prefill(ids); pos = len(ids)                                        # (QWEN4_ROWS: the prompt through the rows passes)
    for i, f in enumerate(force):
      lg = m.last_logits.astype(np.float64); lp = lg - lg.max() - np.log(np.exp(lg - lg.max()).sum()); top = np.argsort(-lg)[:5]
      print(f"step {i}: " + "  ".join(f"{int(j)} lp={lp[j]:.3f}" for j in top) + f"  | fed {f} lp={lp[f]:.3f}", flush=True)
      if i + 1 < len(force): m.step(f, pos); pos += 1
    return
  fs = None
  if SPEC_FAST:
    import qwen4_spec; why = qwen4_spec.unavailable(m)
    if why: print(f"fast speculative decoding off ({why}): plain decoding", flush=True)
    else: fs = qwen4_spec.FastSpec(m)
  for rep in range(a.repeat):
    if rep: m.reset(); print(f"\n(repeat {rep}: the graphs captured)", flush=True)
    if fs is not None:
      out, t_pre, t_dec, passes, acc = fs.generate(ids, a.max_new, stop=() if a.ignore_eos else (IM_END,), on_token=show())
      print(f"\nspeculative (fast{', 4-bit draft head' if fs.D4 is not None else ''}): {passes} verify passes, {acc} drafts accepted, "
            f"{(len(out) - 1) / max(passes, 1):.2f} tokens a pass; MTP prompt warmup {fs.t_warm:.2f} s (in the prefill's time)", flush=True)
    elif m.MTP and SPEC_K > 0:
      out, t_pre, t_dec, passes, acc = m.spec_generate(ids, a.max_new, on_token=show())
      print(f"\nspeculative (k {SPEC_K}): {passes} verify passes, {acc} drafts accepted, {(len(out) - 1) / max(passes, 1):.2f} tokens a pass", flush=True)
    else: out, t_pre, t_dec = m.generate(ids, a.max_new, stop=() if a.ignore_eos else (IM_END,), on_token=show())
  if PROF: print("\nprofile (s, all tokens): " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(m.PROF.items())))
  print(f"\n\nids: {','.join(map(str, out))}\nprefill {len(ids)} tokens in {t_pre:.1f} s ({len(ids) / t_pre:.2f} tok/s, {'chunked' if PREFILL == 'chunk' else f'{ROWS if ROWS > 1 else 1} rows a pass'}); "
        f"decode {len(out) - 1} tokens in {t_dec:.1f} s ({(len(out) - 1) / max(t_dec, 1e-9):.2f} tok/s)")


if __name__ == "__main__": main()
