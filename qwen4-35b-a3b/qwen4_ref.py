#!/usr/bin/env python3
"""Qwen4-35B-A3B in float32 numpy from its GGUF (llama.cpp `qwen4exp`): the reference the NPU path is gated against. Sources:
llama.cpp src/models/qwen4exp.cpp (the GGUF's layouts) and transformers models/qwen4_exp/modular_qwen4_exp.py (the math).

The residual is HC = 4 streams of H = 2048 (hyper-connections). A layer:
  [layer 1 only] hyper += ple(hyper, ids)                             the hashed n-gram embedding, gated into every stream
  m, w = hc_pre(hyper, "attn");  hyper += mixer(m) (x) w               mixer: Gated DeltaNet, or QSA on every 4th layer
  m, w = hc_pre(hyper, "ffn");   hyper += moe(m) (x) w
and the logits are head(hc_mix(hyper)) (no final norm: the last mixer carries it). hc_pre: per-stream RMSNorm, a low-rank gate
(silu(down / HC), sigmoid(up)) averaged over the streams -> m; inject weights 2 sigmoid(inject / HC) -> w.

QSA keeps a budget of 2048 tokens chosen by its indexer (pooled blocks of 4 keys + the tail): with <= 2048 positions every
position is kept, so it is exact causal attention there -- all this reference implements (longer contexts: not yet).

    python3 qwen4_ref.py --ids 1,2,3 [--max-new 8] [--gguf DIR] [--top 5]
"""
import argparse, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import qwen4_weights as QW                                                        # noqa: E402

H, HC, LR = 2048, 4, 256
NH, NKV, HD, ROT, THETA = 16, 2, 256, 64, 1e7                                     # QSA: 16 q / 2 kv heads of 256, RoPE on 64 dims
NK, DK, NV, DV, CONV = 16, 128, 32, 128, 4                                        # Gated DeltaNet
BUDGET, EPS = int(os.environ.get("QWEN4_QSA_BUDGET", "2048")), 1e-6   # (a smaller budget exercises the selection on short prompts)
GROUP, IDXH, IDXD = 4, 4, 128                                                     # the indexer: pooled blocks of 4, 4 heads of 128


def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))   # (the clip: no exp overflow; the value is unchanged in float32)
def silu(x): return x * sigmoid(x)
def softplus(x): return np.logaddexp(0.0, x)
def rms(x, w): return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)) * w
def grms(x, w):
  """RMSNorm per stream of an [n, HC * H] residual (the weights hold the +1)."""
  s = x.reshape(*x.shape[:-1], HC, H); s = s * (1.0 / np.sqrt((s * s).mean(-1, keepdims=True) + EPS)); return s.reshape(x.shape) * w
def l2norm(x, eps=1e-6): return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


def rope(x, pos):
  """x [n, heads, D]: RoPE (theta 1e7, rotate-half) on the first ROT dims. Text: the three M-RoPE axes carry one position, so the
  interleaved sections recompose to plain RoPE."""
  inv = 1.0 / (THETA ** (np.arange(0, ROT, 2, dtype=np.float64) / ROT)); f = pos[:, None].astype(np.float64) * inv[None]
  emb = np.concatenate([f, f], -1); cos, sin = np.cos(emb).astype(np.float32)[:, None], np.sin(emb).astype(np.float32)[:, None]
  xr = x[..., :ROT]; rot = np.concatenate([-xr[..., ROT // 2:], xr[..., :ROT // 2]], -1)
  return np.concatenate([xr * cos + rot * sin, x[..., ROT:]], -1)


# ---- hyper-connections

def hc_pre(M, l, kind, hyper):
  """hyper [n, HC*H] -> (m [n, H], inject weights [n, HC]) for the block before the mixer (kind "attn") or the MoE ("ffn")."""
  n = hyper.shape[0]; p = f"blk.{l}.hc_{kind}_"
  hn = grms(hyper, M.f32(p + "norm.weight"))
  di = hn @ M.linear(p + "down_inject.weight").T                                 # [n, LR + HC]: down | inject
  g = sigmoid(silu(di[:, :LR] / HC) @ M.linear(p + "up.weight").T)                # [n, HC*H]
  m = (g * hn).reshape(n, HC, H).mean(1)
  return m, 2.0 * sigmoid(di[:, LR:] / HC)


def hc_post(hyper, out, w): return hyper + (w[:, :, None] * out[:, None, :]).reshape(hyper.shape)


def hc_final(M, hyper):
  n = hyper.shape[0]; hn = grms(hyper, M.f32("output_hc_norm.weight"))
  g = sigmoid(silu((hn @ M.linear("output_hc_down.weight").T) / HC) @ M.linear("output_hc_up.weight").T)
  return (g * hn).reshape(n, HC, H).mean(1)


# ---- the n-gram ("PLE") branch

def ple_ids(M, hist, n):
  """The table rows of the last n tokens of `hist` (the token history, EOS-padded at the front): [n, ngram heads]. A token's
  k-th predecessor counts only inside its EOS-delimited segment (else EOS); n-gram j mixes tokens 0..j-1 back by multiply-xor
  with the layer multipliers (int64, wrapping), mod each head's prime, plus the head's offset."""
  hist = np.asarray(hist, np.int64); T = len(hist); pos = np.arange(T); eos = M.PLE_EOS
  ep = np.where(hist == eos, pos, -1); prev = np.concatenate([[-1], np.maximum.accumulate(ep)[:-1]]); start = prev + 1
  shifted = []
  for s in range(M.PLE_N):
    src = pos - s; v = (pos - start >= s) & (src >= 0); shifted.append(np.where(v, hist[np.maximum(src, 0)], eos))
  mult = np.array(M.PLE_MULT, np.int64); cols = []
  with np.errstate(over="ignore"):
    for ng in range(2, M.PLE_N + 1):
      mixed = shifted[0] * mult[0]
      for k in range(1, ng): mixed = np.bitwise_xor(mixed, shifted[k] * mult[k])
      for h in range((ng - 2) * M.PLE_HPN, (ng - 1) * M.PLE_HPN): cols.append(np.mod(mixed, M.PLE_VOC[h]) + M.PLE_OFF[h])
  return np.stack(cols, -1)[-n:]


def ple(M, l, hyper, ids, st):
  """The n-gram branch's addition to hyper [n, HC*H]; st carries the last NGRAM-1 ids and the conv's last (K-1)*dilation inputs."""
  n = hyper.shape[0]; p = f"blk.{l}.ple_"; ctx = M.PLE_N - 1
  hist = st.get("ids", [M.PLE_EOS] * ctx) + list(ids); st["ids"] = hist[-ctx:]
  rows = ple_ids(M, hist, n)                                                     # [n, 16]
  emb = M.ple_rows(rows.ravel()).reshape(n, -1)                                  # [n, 16 * 128]
  key = grms(emb @ M.linear(p + "key.weight").T, M.f32(p + "norm_key.weight")).reshape(n, HC, H)
  val = emb @ M.linear(p + "value.weight").T                                     # [n, H]
  qry = grms(hyper, M.f32(p + "norm_query.weight")).reshape(n, HC, H)
  gate = (key * qry).sum(-1) / math.sqrt(H); gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
  gv = (sigmoid(gate)[:, :, None] * val[:, None, :]).reshape(n, HC * H)
  gvn = grms(gv, M.f32(p + "norm_conv.weight"))
  cw = M.f32(p + "conv1d.weight"); K = cw.shape[1]; dil = M.PLE_N                 # [HC*H, K]; dilation = the n-gram size
  past = st.get("conv", np.zeros(((K - 1) * dil, HC * H), np.float32)); ext = np.concatenate([past, gvn]); st["conv"] = ext[-(K - 1) * dil:]
  conv = np.zeros_like(gvn); P = len(past)
  for j in range(K): conv += ext[P - (K - 1 - j) * dil:P - (K - 1 - j) * dil + n] * cw[:, j][None]
  return gv + silu(conv)


# ---- the mixers

def gdn(M, l, m, st):
  """Gated DeltaNet over m [n, H] in the GGUF's tiled V-head order (value head h reads key head h % NK); st carries (S, conv)."""
  n = m.shape[0]; p = f"blk.{l}."
  qkvz = m @ M.linear(p + "attn_qkv_gate.weight").T                              # [n, 2*NK*DK + NV*DV | NV*DV]
  C = 2 * NK * DK + NV * DV; qkv, z = qkvz[:, :C], qkvz[:, C:].reshape(n, NV, DV)
  ba = m @ M.linear(p + "ssm_beta_alpha.weight").T; b, a = ba[:, :NV], ba[:, NV:]
  cw = M.f32(p + "ssm_conv1d.weight")                                            # [C, CONV]
  prev = st.get("conv", np.zeros((CONV - 1, C), np.float32)); ext = np.concatenate([prev, qkv]); st["conv"] = ext[-(CONV - 1):]
  conv = np.zeros_like(qkv)
  for j in range(CONV): conv += ext[j:j + n] * cw[:, j][None]
  qkv = silu(conv)
  q = l2norm(qkv[:, :NK * DK].reshape(n, NK, DK)) * (1.0 / math.sqrt(DK)); k = l2norm(qkv[:, NK * DK:2 * NK * DK].reshape(n, NK, DK))
  v = qkv[:, 2 * NK * DK:].reshape(n, NV, DV)
  beta = sigmoid(b); g = M.f32(p + "ssm_a")[None] * softplus(a + M.f32(p + "ssm_dt.bias")[None])   # ssm_a = -exp(A_log)
  kh = np.arange(NV) % NK; S = st.get("S", np.zeros((NV, DK, DV), np.float32)).copy(); o = np.empty((n, NV, DV), np.float32)
  for t in range(n):
    kt, qt = k[t][kh], q[t][kh]
    S *= np.exp(g[t])[:, None, None]
    delta = (v[t] - np.einsum("hkv,hk->hv", S, kt)) * beta[t][:, None]
    S += kt[:, :, None] * delta[:, None, :]
    o[t] = np.einsum("hkv,hk->hv", S, qt)
  st["S"] = S
  o = o * (1.0 / np.sqrt((o * o).mean(-1, keepdims=True) + EPS)) * M.f32(p + "ssm_norm.weight") * sigmoid(z)   # sigmoid gate (Qwen3.5: silu)
  return o.reshape(n, NV * DV) @ M.linear(p + "ssm_out.weight").T


def qsa_select(M, l, m, pos, st):
  """QSA's indexer for the rows m [n, H] at positions pos -> per row the visible key positions it may attend (None: all of them).
  The indexer's raw keys (k_proj, 128) are cached per position; a complete group of 4 is pooled: mean -> k_norm -> RoPE at the group's
  first position. A row at q scores the complete groups g < (q + 1) // 4: sum over its 4 heads of relu(q_h . k_g) / sqrt(128) (q_h:
  q_proj, q_norm, RoPE at q); the top BUDGET / 4 groups' tokens, plus the unfinished group's tokens <= q, are kept."""
  p = f"blk.{l}.indexer."; n = m.shape[0]
  kr = m @ M.linear(p + "k_proj.weight").T                                       # [n, 128]
  K0 = st.get("ik", np.zeros((0, IDXD), np.float32)); Kr = np.concatenate([K0, kr]); st["ik"] = Kr
  q = rope(rms((m @ M.linear(p + "q_proj.weight").T).reshape(n, IDXH, IDXD), M.f32(p + "q_norm.weight")), pos)
  sel = []
  for i, qp in enumerate(pos):
    ng = (int(qp) + 1) // GROUP
    if ng * GROUP <= BUDGET: sel.append(None); continue                         # every complete group fits: all of [0, q]
    g = Kr[:ng * GROUP].reshape(ng, GROUP, IDXD).mean(1)
    kg = rope(rms(g, M.f32(p + "k_norm.weight"))[:, None], np.arange(ng) * GROUP)[:, 0]   # [ng, 128]
    sc = np.maximum(q[i] @ kg.T, 0.0).sum(0) / np.float32(math.sqrt(IDXD))      # [ng]
    top = np.argsort(-sc, kind="stable")[:BUDGET // GROUP]
    if os.environ.get("QWEN4_QSA_DEBUG"):
      ss = np.sort(sc)[::-1]; kk = BUDGET // GROUP
      print(f"   qsa layer {l} q {int(qp)}: groups {ng}, kept {sorted(top.tolist())}, cutoff scores {ss[kk - 1]:.4f} / {ss[kk]:.4f} (gap {ss[kk - 1] - ss[kk]:.4f})", flush=True)
    keep = (top[:, None] * GROUP + np.arange(GROUP)[None]).ravel()
    sel.append(np.sort(np.concatenate([keep, np.arange(ng * GROUP, int(qp) + 1)])))
  return sel


def qsa(M, l, m, pos, st):
  """QSA over m [n, H] at positions pos; st carries the K / V cache and the indexer's raw keys: attention over the indexer's selection
  (every position while the complete groups fit the budget)."""
  n = m.shape[0]; p = f"blk.{l}."; sel = qsa_select(M, l, m, pos, st)
  qg = (m @ M.linear(p + "attn_q.weight").T).reshape(n, NH, 2 * HD); q, gate = qg[..., :HD], qg[..., HD:]
  k = (m @ M.linear(p + "attn_k.weight").T).reshape(n, NKV, HD); v = (m @ M.linear(p + "attn_v.weight").T).reshape(n, NKV, HD)
  q = rope(rms(q, M.f32(p + "attn_q_norm.weight")), pos); k = rope(rms(k, M.f32(p + "attn_k_norm.weight")), pos)
  K0, V0 = st.get("kv", (np.zeros((0, NKV, HD), np.float32),) * 2); Kc, Vc = np.concatenate([K0, k]), np.concatenate([V0, v]); st["kv"] = (Kc, Vc)
  T = len(Kc); allowed = np.arange(T)[None] <= pos[:, None]
  for i, ks in enumerate(sel):
    if ks is not None: allowed[i] = False; allowed[i, ks] = True
  o = np.empty((n, NH, HD), np.float32); g = NH // NKV
  for hh in range(NH):
    s = (q[:, hh] @ Kc[:, hh // g].T) / np.float32(math.sqrt(HD)); s = np.where(allowed, s, -np.inf)
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True); o[:, hh] = s @ Vc[:, hh // g]
  return (o * sigmoid(gate)).reshape(n, NH * HD) @ M.linear(p + "attn_output.weight").T


def moe(M, l, m):
  """Softmax router, top 8 renormalised; plus the shared expert gated by sigmoid(m . ffn_gate_inp_shexp)."""
  p = f"blk.{l}.ffn_"; r = m @ M.f32(p + "gate_inp.weight").T
  pr = np.exp(r - r.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
  top = np.argsort(-pr, -1, kind="stable")[:, :M.TOPK]; w = np.take_along_axis(pr, top, -1); w /= w.sum(-1, keepdims=True)
  out = np.zeros_like(m)
  for i in range(len(m)):
    for e, we in zip(top[i], w[i]):
      gw, uw, dw = M.expert(l, int(e)); out[i] += we * ((silu(m[i] @ gw.T) * (m[i] @ uw.T)) @ dw.T)
  sg = sigmoid(m @ M.f32(p + "gate_inp_shexp.weight").reshape(-1))
  sh = (silu(m @ M.linear(p + "gate_shexp.weight").T) * (m @ M.linear(p + "up_shexp.weight").T)) @ M.linear(p + "down_shexp.weight").T
  return out + sg[:, None] * sh


# ---- the MTP head (its own GGUF: blk.40 = one QSA layer + nextn.*), Qwen3.5's position convention: the row for hidden position p
# (the trunk's 4-stream residual before the final mixer, or the previous draft's) and the token after it runs at position p

def mtp(MT, h, ids, pos, st):
  """h [n, HC*H], ids (the next tokens) at positions pos -> (the MTP residual [n, HC*H], the logits [n, V]); st its K / V cache."""
  n = h.shape[0]; p = "blk.40.nextn."
  en = rms(MT.embed(ids), MT.f32(p + "enorm.weight")); hn = grms(h, MT.f32(p + "hnorm.weight")).reshape(n, HC, H)
  W = MT.linear(p + "eh_proj.weight")                                                   # [H, 2H]: [e ; h_s] -> a stream
  res = np.stack([np.concatenate([en, hn[:, s]], 1) @ W.T for s in range(HC)], 1).reshape(n, HC * H).astype(np.float32)
  m, w = hc_pre(MT, 40, "attn", res); res = hc_post(res, qsa(MT, 40, m, np.asarray(pos), st), w)
  m, w = hc_pre(MT, 40, "ffn", res); res = hc_post(res, moe(MT, 40, m), w)
  hn2 = grms(res, MT.f32(p + "hc_head_norm.weight"))
  g = sigmoid(silu((hn2 @ MT.linear(p + "hc_head_down.weight").T) / HC) @ MT.linear(p + "hc_head_up.weight").T)
  return res, MT.lm_head((g * hn2).reshape(n, HC, H).mean(1))


# ---- the model

TRACE = None   # a dict to record the intermediates under llama.cpp's callback names ("hc_mixed-3a", "ffn_out-3", "l_last-3", ...)


def _rec(name, v):
  if TRACE is not None: TRACE[name] = v.copy()


def forward(M, ids, pos0, states):
  """ids (a token list) at positions pos0 .. -> the final mixed rows [n, H]; `states` (per layer dicts) advanced in place."""
  n = len(ids); pos = np.arange(pos0, pos0 + n); x = M.embed(ids); hyper = np.tile(x, (1, HC))
  for l in range(M.NL):
    st = states.setdefault(l, {})
    if l in M.PLE_LAYERS: hyper = hyper + ple(M, l, hyper, ids, states.setdefault(("ple", l), {})); _rec(f"ple_out-{l}", hyper)
    m, w = hc_pre(M, l, "attn", hyper); _rec(f"hc_mixed-{l}a", m)
    o = gdn(M, l, m, st) if M.RECUR[l] else qsa(M, l, m, pos, st); _rec(f"{'linear_attn_out' if M.RECUR[l] else 'attn_output'}-{l}", o)
    hyper = hc_post(hyper, o, w); _rec(f"hc_combine-{l}", hyper)
    m, w = hc_pre(M, l, "ffn", hyper); _rec(f"hc_mixed-{l}f", m)
    o = moe(M, l, m); _rec(f"ffn_out-{l}", o)
    hyper = hc_post(hyper, o, w); _rec(f"l_last-{l}", hyper)
  return hc_final(M, hyper)


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("--ids", required=True, help="the prompt's token ids, comma separated")
  ap.add_argument("--max-new", type=int, default=8); ap.add_argument("--gguf", default=QW.DEFAULT); ap.add_argument("--top", type=int, default=5)
  ap.add_argument("--no-ple", action="store_true", help="skip the n-gram branch (to measure what it contributes)")
  ap.add_argument("--force", default="", help="feed these ids after the prompt instead of the argmax (teacher-forced comparison)"); a = ap.parse_args()
  M = QW.Model(a.gguf)
  if a.no_ple: M.PLE_LAYERS = []
  ids = [int(v) for v in a.ids.split(",")]; print(f"{len(ids)} prompt tokens", flush=True); force = [int(v) for v in a.force.split(",") if v]
  if force: a.max_new = len(force)
  t0 = time.perf_counter(); states = {}; x = forward(M, ids, 0, states); out = []; pos = len(ids)
  for i in range(a.max_new):
    lg = M.lm_head(x[-1:])[0]; top = np.argsort(-lg)[:a.top]; t = force[i] if force else int(top[0]); out.append(t)
    pr = np.exp(lg - lg.max()); pr /= pr.sum()
    lp = np.log(np.maximum(pr, 1e-38))
    print(f"step {i}: " + "  ".join(f"{int(j)} lp={lp[j]:.3f}" for j in top) + (f"  | fed {t} lp={lp[t]:.3f}" if force else ""), flush=True)
    if i + 1 == a.max_new: break
    x = forward(M, [t], pos, states); pos += 1
  print(f"ids: {','.join(map(str, out))}\n{time.perf_counter() - t0:.1f} s")


if __name__ == "__main__": main()
