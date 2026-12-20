"""Prefix reuse for plain greedy decoding (board, opt-in experiment; nothing in the generator uses it): a prompt's shared prefix
prefilled once, its host state snapshotted, then a second prompt with the same prefix resumed from the snapshot -- its decoder
state and ids against two full recomputes.

    taskset -c 0,1 python3 -u check/prefix_resume.py [--out OUT.json]
    python3 check/prefix_resume.py --self-test [--fixtures PRIME.json TARGET.json]     (offline: no model, no device)

The prompts (prompt_ids): two synthetic 286-token id lists sharing their first 190 tokens (two whole 95-row pieces), one window of the
native chunked prefill (QWEN4_PF_WIN). Two greedy ids each by Model.generate (plain decoding, not FastSpec), the model resident:
  full x2   m.reset(); Model.generate(target, 2) -- one untimed warmup first (graph captures), then one timed before the hit, one after
  prime     the prefix (tokens 0 .. 189) of the prime prompt through prompt_overlap (timed: prefix_precompute_s)
  snapshot  the chunk's DeltaNet states, the n-gram state, the position, every QSA layer's K / V / pooled / raw keys (timed: snapshot_s)
  mutate    the prime's own suffix and one decode step, so that a restore that restored nothing cannot pass
  hit       restore + the target's suffix (190 .. 284) through prompt_overlap + finish + the last token's step (timed, restore included:
            warm_resume_prefill_s); then one more step
Exact: both ids and every decoder state (DeltaNet S / conv, n-gram state, QSA rows 0 .. T+1) equal to both full runs', bit for bit.
Runs only with the project driver it was verified on loaded (DRIVER_SRCVERSION; no driver is loaded or swapped here).
Exit status 1 if the ids or the state differ."""
import argparse, copy, json, os, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DRIVER_SRCVERSION = "FC3BDD31CEA521D05BD9546"        # the slim KMD's aipu build the result was verified on (2026-12-20)
SHARED, SUFFIX = 190, 96


def prompt_ids():
  """The two verified fixtures: a shared prefix (a stride-37 walk over 20 .. 275), then a stride-17 walk over 300 .. 395 (prime) or a
  stride-29 walk over 500 .. 595 (target)."""
  pre = [20 + (17 + 37 * i) % 256 for i in range(SHARED)]
  return pre + [300 + (5 + 17 * j) % 96 for j in range(SUFFIX)], pre + [500 + (7 + 29 * j) % 96 for j in range(SUFFIX)]


def snapshot(m, ck):
  # every QSA layer's raw keys whole (they may be a ring) and its pooled keys, groups crossing the prefix's end included
  return (copy.deepcopy(ck.st), copy.deepcopy(m.ple_st), m.cur_pos,
          {l: {k: v[k].copy() for k in ("K", "V", "kg", "raw")} for l, v in m.qc.items()})
def restore(m, ck, s):
  ck.st = copy.deepcopy(s[0]); m.ple_st = copy.deepcopy(s[1]); m.cur_pos = s[2]
  for l, a in s[3].items():
    for k, v in a.items(): m.qc[l][k][...] = v
  # (m.gst is replaced by ck.finish before the first decode step; _ple_rows is rewritten by the next n-gram call, not read by plain decode)
def nbytes(x):
  if isinstance(x, dict): return sum(map(nbytes, x.values()))
  if isinstance(x, (tuple, list)): return sum(map(nbytes, x))
  return getattr(x, "nbytes", 0)


def self_test(fixtures):
  """Python copy semantics of snapshot / restore on stand-ins, and the prompts' shape (optionally against the fixture files)."""
  from types import SimpleNamespace
  class A(list):
    def copy(self): return A(self)
    def __setitem__(self, i, v):
      if i is Ellipsis: self[:] = v
      else: super().__setitem__(i, v)
  m = SimpleNamespace(qc={1: {k: A([1, 2, 3]) for k in ("K", "V", "kg", "raw")}}, ple_st={"ids": [0, 1], "conv": [2]}, cur_pos=8)
  ck = SimpleNamespace(st={0: {"S": [1], "conv": [2]}}); s = snapshot(m, ck)
  ck.st[0]["S"][0] = 9; m.ple_st["ids"][0] = 9
  for v in m.qc[1].values(): v[0] = 9
  restore(m, ck, s)
  assert ck.st[0]["S"] == [1] and m.ple_st["ids"] == [0, 1] and all(v == [1, 2, 3] for v in m.qc[1].values()) and m.cur_pos == 8
  ck.st[0]["S"][0] = 8; m.qc[1]["K"][0] = 6; restore(m, ck, s); assert ck.st[0]["S"] == [1] and m.qc[1]["K"] == [1, 2, 3]   # twice
  x, y = prompt_ids(); T, M = len(y) - 1, 95
  assert len(x) == len(y) == 286 and x[:SHARED] == y[:SHARED] and x[SHARED] != y[SHARED] and len(set(x) | set(y)) == SHARED + 2 * SUFFIX
  assert T % M == 0 and SHARED % M == 0 and T <= 16 * M                     # whole pieces, one window of the default QWEN4_PF_WIN
  if fixtures:
    fx = [json.load(open(p)) for p in fixtures]; assert fx == [x, y], "prompt_ids differs from the fixture files"
  print("SELF_TEST_PASS (copy semantics and prompt shape only; nothing ran on the model)" + (" -- fixtures equal" if fixtures else ""))


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); ap.add_argument("--self-test", action="store_true")
  ap.add_argument("--fixtures", nargs=2, metavar=("PRIME_JSON", "TARGET_JSON"), help="with --self-test: the id lists prompt_ids must equal")
  ap.add_argument("--out", help="the result as JSON here too"); a = ap.parse_args()
  if not __debug__: sys.exit("run without -O: the checks are assertions")
  if a.self_test: return self_test(a.fixtures)
  sv = "/sys/module/aipu/srcversion"                                          # fail closed: no native run on another driver
  got = open(sv).read().strip() if os.path.exists(sv) else None
  if got != DRIVER_SRCVERSION: sys.exit(f"aipu srcversion {got}, not {DRIVER_SRCVERSION} (the verified project build): no native run")
  sys.path.insert(0, HERE); os.chdir(HERE)
  import numpy as np
  import qwen4_generate as QG
  import qwen4_prefill as QP
  from qwen4_prefill import QN, R4
  x, y = prompt_ids(); T = len(y) - 1
  assert QG.PREFILL == "chunk" and QP.OVERLAP and QG.QSA_POOL
  m = QG.Model(tmax=max(512, T + 16)); assert m.mixq or QG.GDN_HOST
  ck = QP.chunk_for(m, T); M = ck.M; assert T % M == 0 and T >= 2 * M
  p = 0
  while p < len(y) and x[p] == y[p]: p += 1
  p = p // M * M                                                              # a whole piece: the same piece shapes in both arms
  assert p >= M and T - p >= M and x[:p] == y[:p] and x[p:] != y[p:]
  assert QP.WIN == 0 or T <= QP.WIN * M, "the prompt must be one window of the native prefill"
  G = R4.GROUP; sync = lambda: QN.Device[QN.DEV].synchronize()
  def state():
    ary = []
    for l in sorted(m.gst): ary.extend((m.gst[l]["S"].copy(), m.gst[l]["conv"].copy()))
    ary.append(np.asarray(m.ple_st["ids"], np.int64).copy()); ary.append(m.ple_st["conv"].copy())
    for l in sorted(m.qc):
      c = m.qc[l]; n = T + 2                                                  # two steps: the last prompt token and the first new one
      rawrows = sorted({i % QG.RAW_ROWS for i in range(n)}) if QG.RAW_RING else slice(0, n)
      ary.extend((c["K"][:n].copy(), c["V"][:n].copy(), c["kg"][:n // G].copy(), c["raw"][rawrows].copy()))
    return ary
  def full(ids):
    m.reset(); sync(); out, pre, _ = m.generate(ids, 2, stop=()); sync(); return out, pre, state()
  full(y)                                                                     # untimed: the stock path's and the static graphs' captures
  d0, dt0, s0 = full(y)
  m.reset(); sync()
  t0 = time.perf_counter(); ck.begin(); QP.prompt_overlap(m, ck, x, 0, p); sync(); tp = time.perf_counter() - t0
  t0 = time.perf_counter(); s = snapshot(m, ck); snapshot_s = time.perf_counter() - t0
  QP.prompt_overlap(m, ck, x, p, T); ck.finish(T); m.step(x[-1], T); sync()  # mutate: the prime's suffix and a step
  t0 = time.perf_counter(); restore(m, ck, s)
  QP.prompt_overlap(m, ck, y, p, T); ck.finish(T); z = m.step(y[-1], T); sync(); warm_s = time.perf_counter() - t0
  warm = [z, m.step(z, T + 1)]; sync(); sw = state()
  d1, dt1, s1 = full(y)
  exact = all(np.array_equal(u, v) and np.array_equal(u, w) for u, v, w in zip(sw, s0, s1, strict=True))
  out = {"plain_stock_full": [d0, d1], "plain_prefix_resume": warm, "full_prefill_s": [dt0, dt1], "warm_resume_prefill_s": warm_s,
         "prefix_precompute_s": tp, "snapshot_s": snapshot_s, "snapshot_bytes": nbytes(s), "prefix_tokens": p, "prompt_tokens": len(y),
         "chunk": M, "driver_srcversion": got, "exact_state": exact, "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN4_")},
         "scope": "two plain greedy IDs; single changed-suffix warm sample, not FastSpec, not speedup representative"}
  print(json.dumps(out, indent=2), flush=True)
  if a.out: json.dump(out, open(a.out, "w"), indent=2)
  ok = exact and warm == d0 == d1
  print("EXACT" if ok else "MISMATCH", flush=True); sys.exit(0 if ok else 1)


if __name__ == "__main__": main()
