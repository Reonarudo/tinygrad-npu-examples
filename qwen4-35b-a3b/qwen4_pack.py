#!/usr/bin/env python3
"""Qwen4-35B-A3B's GGUF (Q4_K_M, llama.cpp `qwen4exp`) -> the per-layer NPU cache qwen4_npu.py streams; qwen35moe_pack's formats:

  Q8_0 linears -> gemm_gs(q8=2) q8f streams (ks 32, 3 strips a group): the linear attention's qkv / z (attn_qkv_gate split) and o
               (ssm_out), the attention's q (q | gate per head), k|v (fused along N) and o, the shared expert's gate / up / down
  Q4_K experts -> gate / up / down as q4m streams (gemm_gs q8=5; down is read by the qdot GEMV kind "q4"), expert e at e x S
  L{l}_small.npz -> the small tensors (float32 unless noted): the linear attention's in_proj_a / _b rows, A_log, dt_bias, conv taps
               [C, 1, 4], the gated norm; the attention's q / k norm multipliers (the GGUF's, the +1 folded); the router [256, H] and
               the shared expert's gate row (both on the block input m: no norm to fold); the hyper-connections' weights (fp16):
               hc_{attn,ffn}_norm [8192], _down_inject [260, 8192], _up [8192, 256]; layer 1: the n-gram branch (ple_*); `meta`: per
               stream (q8, N, npad, K, S)
  outside.npz -> the final mixer (output_hc_norm / _down / _up, fp16); head{j}.bin + head.npz the Q8_0 head in parts (q8f)

The linear-attention V heads are stored by the converter tiled (value head h' = r x 16 + g reads key head g); the kernels (gdn_tok3)
use the grouped order (head h reads key head h // 2): permuted here, as ornith_weights does for Qwen3.5.

    python3 qwen4_pack.py [--gguf DIR] [--out /mnt/ssd/qwen4-npu] [--layers 0-39] [--jobs 2] | --head | --head4
"""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser(os.environ.get("TG", os.path.join(HERE, "..", "tinygrad"))))
sys.path[:0] = [HERE, os.path.join(HERE, "_runtime")]
from zy import gemm_fp16 as G                                             # noqa: E402
import qwen4_weights as QW                                                # noqa: E402

NS, KS, HEAD_PARTS = 3, 32, 4
OUT = os.environ.get("QWEN4_NPU", "/mnt/ssd/qwen4-npu")
NK, DK, NV, DV = 16, 128, 32, 128
REP = NV // NK
PERM = np.array([(h % REP) * NK + h // REP for h in range(NV)])              # grouped head h <- tiled head PERM[h]
QK = 2 * NK * DK                                                            # q | k rows (not reordered)
def _rows(D): return (PERM[:, None] * D + np.arange(D)[None]).ravel()        # the row permutation of NV heads of D rows each


def write(path, arr):
  tmp = path + ".tmp"
  with open(tmp, "wb") as f: f.write(np.ascontiguousarray(arr).tobytes())
  os.replace(tmp, path)


def stream_q8f(q, d):
  """Q8_0 (codes int8 [N, K], scales [N, K / 32]) -> (the q8f stream of all groups, q8 mode 2, npad)."""
  ng = -(-q.shape[0] // (16 * NS)); return np.concatenate([G.pack_b_group_q8f(q, d, g, NS, KS) for g in range(ng)]), 2, 16 * NS * ng


def q8(M, name):
  g = M.where[name]; kind = QW.GR.GGML[g.tensors[name][1]][0]; assert kind == "Q8_0", (name, kind); return g.q8(name)


def pack_layer(M, l, out):
  p = f"blk.{l}."; meta = {}; small = {}
  def put(name, cq, cd):
    st, q8m, npad = stream_q8f(cq, cd); write(os.path.join(out, f"L{l}_{name}.bin"), st); meta[name] = (q8m, cq.shape[0], npad, cq.shape[1], 0)
  if M.RECUR[l]:                                                            # the linear attention, permuted to the grouped V order
    cq, cd = q8(M, p + "attn_qkv_gate.weight"); C = QK + NV * DV
    r_qkv = np.concatenate([np.arange(QK), QK + _rows(DV)]); put("qkv", cq[:C][r_qkv], cd[:C][r_qkv])
    put("z", cq[C:][_rows(DV)], cd[C:][_rows(DV)])
    oq, od = q8(M, p + "ssm_out.weight"); c = _rows(DV); put("o", oq[:, c], od[:, c.reshape(-1, 32)[:, 0] // 32])
    ba = M.f32(p + "ssm_beta_alpha.weight").astype(np.float32)                # [2 NV, H]: beta | alpha
    small["linear_attn_in_proj_b_weight"] = np.ascontiguousarray(ba[:NV][PERM]); small["linear_attn_in_proj_a_weight"] = np.ascontiguousarray(ba[NV:][PERM])
    small["linear_attn_A_log"] = np.log(-M.f32(p + "ssm_a"))[PERM].astype(np.float32); small["linear_attn_dt_bias"] = M.f32(p + "ssm_dt.bias")[PERM].astype(np.float32)
    cw = M.f32(p + "ssm_conv1d.weight").astype(np.float32)                    # [C, 4]
    small["linear_attn_conv1d_weight"] = np.concatenate([cw[:QK], cw[QK:][_rows(DV)]])[:, None, :]
    small["linear_attn_norm_weight"] = M.f32(p + "ssm_norm.weight").astype(np.float32)
  else:                                                                     # QSA's attention (q | gate per head; k | v fused)
    put("q", *q8(M, p + "attn_q.weight"))
    kq, kd = q8(M, p + "attn_k.weight"); vq, vd = q8(M, p + "attn_v.weight"); put("kv", np.concatenate([kq, vq]), np.concatenate([kd, vd]))
    put("o", *q8(M, p + "attn_output.weight"))
    small["q_norm"] = M.f32(p + "attn_q_norm.weight").astype(np.float32); small["k_norm"] = M.f32(p + "attn_k_norm.weight").astype(np.float32)
    for t in ("q_proj", "k_proj"): small[f"indexer_{t}"] = M.f32(f"{p}indexer.{t}.weight").astype(np.float16)
    for t in ("q_norm", "k_norm"): small[f"indexer_{t}"] = M.f32(f"{p}indexer.{t}.weight").astype(np.float32)
  for t in ("gate", "up", "down"):                                          # the experts: one stream file, expert e at e x S
    name = f"{p}ffn_{t}_exps.weight"; g = M.where[name]; kind = QW.GR.GGML[g.tensors[name][1]][0]; sts = []
    if kind == "Q8_0":         # (the MTP layer's) -> 4-bit q4m (min / max per 32; code 5): a drafter's weights change no output, only
      _, dims, raw = g.raw(name); K, N, E = dims; blk = np.asarray(raw).reshape(E, N, K // 32, 34); ng = -(-N // (16 * NS))   # the acceptance --
      for e in range(E):                                                    # and the layer then fits the trunk's 564 MB slots (8-bit: ~0.9 GB,
        d = blk[e, :, :, :2].copy().view(np.float16)[..., 0].astype(np.float32); q = blk[e, :, :, 2:].copy().view(np.int8)   # both slots grow)
        if os.environ.get("QWEN4_MTP_Q8") == "1": sts.append(stream_q8f(q.reshape(N, K), d)[0]); continue
        w = q.astype(np.float32) * d[..., None]; lo, hi = w.min(-1), w.max(-1); aa = (hi - lo) / 15.0; aa = np.where(aa == 0, 1.0, aa).astype(np.float32)
        u = np.clip(np.rint((w - lo[..., None]) / aa[..., None]), 0, 15).astype(np.uint8).reshape(N, K)
        sts.append(np.concatenate([G.pack_b_group_q4m(u, aa, lo.astype(np.float32), gg, NS, KS) for gg in range(ng)]))
      code, Kd = (2 if os.environ.get("QWEN4_MTP_Q8") == "1" else 5), K
    else:
      kd, b = M.blocks(name); assert kd == "Q4_K", (l, t, kd); N = b.shape[1]; ng = -(-N // (16 * NS))
      for e in range(b.shape[0]):
        u, aa, bb = G.q4k_split(b[e]); sts.append(np.concatenate([G.pack_b_group_q4m(u, aa, bb, gg, NS, KS) for gg in range(ng)]))
      code, Kd = 5, b.shape[2] * 256
    S = sts[0].size; assert all(x.size == S for x in sts)
    write(os.path.join(out, f"L{l}_{t}.bin"), np.concatenate(sts)); meta[t] = (code, N, 16 * NS * ng, Kd, S)
  for name, t in (("sgate", "gate_shexp"), ("sup", "up_shexp"), ("sdn", "down_shexp")): put(name, *q8(M, f"{p}ffn_{t}.weight"))
  small["router"] = M.f32(p + "ffn_gate_inp.weight").astype(np.float32); small["shexp_gate"] = M.f32(p + "ffn_gate_inp_shexp.weight").reshape(-1).astype(np.float32)
  for k in ("attn", "ffn"):
    small[f"hc_{k}_norm"] = M.f32(f"{p}hc_{k}_norm.weight").astype(np.float32)
    small[f"hc_{k}_down_inject"] = M.f32(f"{p}hc_{k}_down_inject.weight").astype(np.float16); small[f"hc_{k}_up"] = M.f32(f"{p}hc_{k}_up.weight").astype(np.float16)
  if M.has(p + "nextn.eh_proj.weight"):                                     # the MTP layer: its input projection, norms and head mixer (the pool's)
    small["nextn_eh_proj"] = M.f32(p + "nextn.eh_proj.weight").astype(np.float16)                 # [H, 2H]
    for t in ("enorm", "hnorm", "hc_head_norm"): small[f"nextn_{t}"] = M.f32(f"{p}nextn.{t}.weight").astype(np.float32)
    for t in ("hc_head_down", "hc_head_up"): small[f"nextn_{t}"] = M.f32(f"{p}nextn.{t}.weight").astype(np.float16)
  if l in M.PLE_LAYERS:
    for t in ("key", "value"): small[f"ple_{t}"] = M.f32(f"{p}ple_{t}.weight").astype(np.float16)
    for t in ("norm_key", "norm_query", "norm_conv"): small[f"ple_{t}"] = M.f32(f"{p}ple_{t}.weight").astype(np.float32)
    small["ple_conv1d"] = M.f32(p + "ple_conv1d.weight").astype(np.float32)
  names = sorted(meta)
  np.savez(os.path.join(out, f"L{l}_small.npz"), meta_names=np.array(names), meta=np.array([list(meta[k]) for k in names], np.int64), **small)


def pack_outside(M, out):
  q, d = q8(M, "output.weight"); N = q.shape[0]; ng = -(-N // (16 * NS)); per = -(-ng // HEAD_PARTS); parts = []
  for j in range(HEAD_PARTS):
    g0, g1 = j * per, min(ng, (j + 1) * per); r0 = g0 * 16 * NS
    write(os.path.join(out, f"head{j}.bin"), np.concatenate([G.pack_b_group_q8f(q, d, gg, NS, KS) for gg in range(g0, g1)]))
    parts.append((2, min(N, g1 * 16 * NS) - r0, (g1 - g0) * 16 * NS, q.shape[1], r0))
  np.savez(os.path.join(out, "head.npz"), parts=np.array(parts, np.int64))
  np.savez(os.path.join(out, "outside.npz"), output_hc_norm=M.f32("output_hc_norm.weight").astype(np.float32),
           output_hc_down=M.f32("output_hc_down.weight").astype(np.float16), output_hc_up=M.f32("output_hc_up.weight").astype(np.float16))


def head_q4m(q, d):
  """The Q8_0 head (codes int8 [V, K], scales [V, K / 32]) -> the 4-bit draft head's q4m stream (qwen4_spec.D4Head): per 32-block
  lo / hi of the dequantised row, a = (hi - lo) / 15 (0 -> 1), b = lo, u = clip(rint((w - lo) / a), 0, 15) -- the experts' Q8_0 -> q4m
  formula -- packed by gemm_fp16.pack_b_group_q4m (NS 3, KS 32: 48-row groups, 3840 B a 128-column slice)."""
  V, K = q.shape; ng = -(-V // (16 * NS)); parts = []
  for g0 in range(0, ng, 512):                                              # (512 groups at a time: memory)
    r0, r1 = 48 * g0, min(V, 48 * min(ng, g0 + 512))
    w = q[r0:r1].reshape(r1 - r0, K // 32, 32).astype(np.float32) * np.asarray(d[r0:r1], np.float32)[..., None]
    lo, hi = w.min(-1), w.max(-1); aa = (hi - lo) / 15.0; aa = np.where(aa == 0, 1.0, aa).astype(np.float32)
    u = np.clip(np.rint((w - lo[..., None]) / aa[..., None]), 0, 15).astype(np.uint8).reshape(r1 - r0, K)
    parts += [G.pack_b_group_q4m(u, aa, lo.astype(np.float32), gg, NS, KS) for gg in range(-(-(r1 - r0) // 48))]
  return np.concatenate(parts), ng


def pack_head4(M, out):
  import hashlib, json
  q, d = q8(M, "output.weight"); S4, ng = head_q4m(q, d); K = q.shape[1]; write(os.path.join(out, "head_q4m.bin"), S4)
  meta = dict(rows=int(q.shape[0]), K=int(K), groups=int(ng), slices=K // 128, slice_bytes=3840, bytes=int(S4.size), sha256=hashlib.sha256(S4.tobytes()).hexdigest())
  assert meta["bytes"] == ng * (K // 128) * 3840; json.dump(meta, open(os.path.join(out, "head_q4m.json"), "w"), indent=1); return meta


def _one(args):
  gguf, l, out = args; M = QW.Model(gguf); t0 = time.perf_counter(); pack_layer(M, l, out); return l, time.perf_counter() - t0


def main():
  ap = argparse.ArgumentParser(); ap.add_argument("--gguf", default=QW.DEFAULT); ap.add_argument("--out", default=OUT)
  ap.add_argument("--layers", default="0-39"); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--head", action="store_true")
  ap.add_argument("--mtp", default="", help="the MTP GGUF: pack its block (40) as L40_*")
  ap.add_argument("--head4", action="store_true", help="the 4-bit draft head (QWEN4_SPEC_FAST=1 QWEN4_D4=1): head_q4m.bin / .json")
  a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
  if a.head: M = QW.Model(a.gguf); t0 = time.perf_counter(); pack_outside(M, a.out); print(f"head / outside: {time.perf_counter() - t0:.0f} s", flush=True); return
  if a.head4: M = QW.Model(a.gguf); t0 = time.perf_counter(); mt = pack_head4(M, a.out); print(f"4-bit draft head: {mt['bytes'] / 1e6:.1f} MB, sha256 {mt['sha256'][:16]} ({time.perf_counter() - t0:.0f} s)", flush=True); return
  if a.mtp:                                                                 # the MTP GGUF's block 40 -> L40_*
    M = QW.Model(a.mtp); t0 = time.perf_counter(); pack_layer(M, M.NL - 1, a.out); print(f"MTP layer {M.NL - 1}: {time.perf_counter() - t0:.0f} s", flush=True); return
  lo, hi = (int(v) for v in a.layers.split("-")) if "-" in a.layers else (int(a.layers), int(a.layers))
  from multiprocessing import Pool
  with Pool(a.jobs) as pool:
    for l, dt in pool.imap_unordered(_one, [(a.gguf, l, a.out) for l in range(lo, hi + 1)]): print(f"layer {l}: {dt:.0f} s", flush=True)


if __name__ == "__main__": main()
