"""Qwen4's kernel differences from qwen3.8-27b's (qwen38_kernels), as source patches of those kernels:

  gdn_tok3_q4: qwen38's folded one-token Gated DeltaNet step, with
    - the a | b projection on the input row as it is (Qwen4's block input is the hyper-connection mix m, not an RMS-normalised
      residual: the in-kernel `inv` = 1 / rms(x) becomes 1, and the packed a | b rows carry no norm weight), and
    - the gated norm's gate sigmoid(z) instead of silu(z) (config output_gate_type "sigmoid"; llama.cpp: "the one numerical
      difference from Qwen3.5's GDN").
  Each patch is asserted to match exactly once, so a change in qwen38_kernels' source fails loudly here."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "_runtime"))
os.environ.setdefault("QWEN_MODEL", "qwen3.5-35b-a3b")                      # Qwen4's shapes: H 2048, 16 / 2 heads, 16 / 32 DeltaNet heads, 40 layers
from tinygrad import Tensor, dtypes                                        # noqa: E402
import qwen38_kernels as QK                                                # noqa: E402
from qwen38_kernels import Kernels, gdn_tok3_src, gdn_tok3_desc, gdn_hpt, ct_goff, DEV   # noqa: E402

LOG2E_NEG = "-1.4426950408889634f"


def gdn_tok3_q4_src(NV, NK, DK, DV, C, CONV, H, nrb, eps):
  s = gdn_tok3_src(NV, NK, DK, DV, C, CONV, H, nrb, eps)
  a = f"float inv = 1.0f / __builtin_sqrtf(hsum8(sq) * {1.0 / H!r}f + {eps!r}f);"
  assert s.count(a) == 1, "gdn_tok3: the input norm's line moved"; s = s.replace(a, "float inv = 1.0f;   /* Qwen4: the block input m as is */")
  b = f"sw(LD8(z, h * {DV} + c), BC(1.0f))"
  assert s.count(b) == 1, "gdn_tok3: the gate's expression moved"
  return s.replace(b, f"VRCP(BC(1.0f) + exp2_d4(BC({LOG2E_NEG}) * LD8(z, h * {DV} + c)))   /* Qwen4: sigmoid(z) */")


class Kernels4(Kernels):
  def gdn_tok3_q4(self, Sall, Call, idx, posb, qkv_ct, z_ct, xin, wab, adt, cwt, nw, NV, NK, DK, DV, C, CONV, H, xoff=0, zoff=0):
    """gdn_tok3 (the one-token decode step) with Qwen4's two differences -> the persistent `a_o` (o_proj's compact A, row 0)."""
    assert self.compact and self.rt == 1, "gdn_tok3 is the one-token decode step"
    kk = self.key(f"gdn_tok3q4|{xoff}|{zoff}", ct_goff(gdn_tok3_q4_src(NV, NK, DK, DV, C, CONV, H, self.nrb, self.eps), self.nrb, (xoff, zoff), ("x", "z")))
    if "gdn_tok3_desc" not in self.bufs: self.bufs["gdn_tok3_desc"] = Tensor(gdn_tok3_desc(DK, DV, H, gdn_hpt(NV)), device=DEV).realize()
    return self.run(kk, "a_o", self.a_size(NV * DV), dtypes.uint16, Sall, Call, idx, posb, qkv_ct, z_ct, xin, wab, adt, cwt, nw, self.bufs["gdn_tok3_desc"])


def gdn_tokm_q4_src(NV, NK, DK, DV, C, CONV, H, nrb, eps, M, NG):
  """qwen38's gdn_tokm (M consecutive tokens; the default "dma" preparation) with Qwen4's two patches: every input-norm site
  (1 / sqrt(sum * 1/H + eps)) -> 1, every gate site sw(LD8R(z, ...), 1) -> sigmoid(z). The counts are asserted (one norm, M gates)."""
  import re
  s = QK.gdn_tokm_src(NV, NK, DK, DV, C, CONV, H, nrb, eps, M, NG)
  pat = r"1\.0f / __builtin_sqrtf\(([^;]*?) \* " + re.escape(repr(1.0 / H)) + r"f \+ " + re.escape(repr(eps)) + r"f\)"
  s, n = re.subn(pat, "1.0f", s); assert n == 1, f"gdn_tokm: {n} input-norm sites (1 expected)"
  s, n = re.subn(r"sw\((LD8R?\(z, [^;]*?\)), BC\(1\.0f\)\)", lambda mm: f"VRCP(BC(1.0f) + exp2_d4(BC({LOG2E_NEG}) * {mm.group(1)}))", s)
  assert n == M, f"gdn_tokm: {n} gate sites ({M} expected)"
  return s


def _gdn_tokm_q4(self, Sall, Call, idx, posb, qkv_ct, z_ct, xin, wab, adt, cwt, nw, banks, rawm, NV, NK, DK, DV, C, CONV, H, NG):
  """gdn_tokm (the `real` rows as consecutive tokens; per-token state banks and the raw rows for gdn_commit) with Qwen4's patches -> a_o."""
  M = self.real; assert self.compact and 1 <= M <= QK.GDN_WAVE and QK.gdn_prep() == "dma", (M, QK.gdn_prep())
  kk = self.key(f"gdn_tokmq4|{M}", ct_goff(gdn_tokm_q4_src(NV, NK, DK, DV, C, CONV, H, self.nrb, self.eps, M, NG), self.nrb, (0, 0), ("x", "z")))
  dk = f"gdn_tokm_desc{M}dma"
  if dk not in self.bufs: self.bufs[dk] = Tensor(QK.gdn_tokm_desc(DK, DV, H, gdn_hpt(NV), M, C=C, CONV=CONV), device=DEV).realize()
  return self.run(kk, "a_o", self.a_size(NV * DV), dtypes.uint16, Sall, Call, idx, posb, qkv_ct, z_ct, xin, wab, adt, cwt, nw, self.bufs[dk], banks, rawm)


Kernels4.gdn_tokm_q4 = _gdn_tokm_q4


# ---- the rows MoE's two kernels, as qwen35moe/qwen36_spec.py has them (copied: importing it pulls in the Qwen3.8 runtime)
from zy import vec_f16 as V                                                  # noqa: E402
import sys as _s; _s.path.insert(0, os.path.join(HERE, '_runtime')); from mamba2 import HELPERS   # noqa: E402,E702
NT = 12


def route_rows_src(NE, K_, rows, S_gu, S_dn):
  """Task r < rows: softmax over row r's logits, the top K_ (first index on ties), renormalised; the shared gate sigmoid(g[r][0]).
  sel_gu[r K_ + k] = e S_gu, sel_dn the same with S_dn (compact: head r K_ + k of the GEMVs), wt[r (K_ + 1)] = the shared gate, [1 + k] = w_k."""
  return V.FULL_H + HELPERS + f"""
__kernel void route_rows(__global int* restrict sel_gu, __global int* restrict sel_dn, __global float* restrict wt, __global float* restrict L, __global float* restrict g, const int core_id) {{
  if (core_id >= {rows}) return; int r = core_id; __global float* Lr = L + r * {NE};
  float s[{NE}]; float m = Lr[0]; for (int e = 1; e < {NE}; e++) m = Lr[e] > m ? Lr[e] : m;
  float z = 0.0f; for (int e = 0; e < {NE}; e++) {{ s[e] = ex1(Lr[e] - m); z += s[e]; }}
  int id[{K_}]; float tv[{K_}]; float zz = 0.0f;
  for (int k = 0; k < {K_}; k++) {{ int bi = 0; float bv = -1.0f; for (int e = 0; e < {NE}; e++) if (s[e] > bv) {{ bv = s[e]; bi = e; }} id[k] = bi; tv[k] = bv; zz += bv; s[bi] = -1.0f; }}
  for (int k = 0; k < {K_}; k++) {{ sel_gu[r * {K_} + k] = id[k] * {S_gu}; sel_dn[r * {K_} + k] = id[k] * {S_dn}; wt[r * {K_ + 1} + 1 + k] = tv[k] / zz; }}
  wt[r * {K_ + 1}] = 1.0f / (1.0f + ex1(-g[r * 8]));
}}"""


def comb_rows_src(H, NPH, K_, rows):
  """out[r] = x[r] + wt[r (K_ + 1)] ysd[r] + sum_k wt[r (K_ + 1) + 1 + k] y[r K_ + k]  (y rows of pitch NPH)."""
  terms = " + ".join(f"BC(wt[r * {K_ + 1} + {1 + k}]) * *(__global float8*)(y + (r * {K_} + {k}) * {NPH} + i)" for k in range(K_))
  return V.FULL_H + f"""
__kernel void comb_rows(__global float* restrict out, __global float* restrict x, __global float* restrict ysd, __global float* restrict y, __global float* restrict wt, const int core_id) {{
  for (int r = 0; r < {rows}; r++) for (int i = core_id * 8; i < {H}; i += {8 * NT})
    *(__global float8*)(out + r * {H} + i) = *(__global float8*)(x + r * {H} + i) + BC(wt[r * {K_ + 1}]) * *(__global float8*)(ysd + r * {NPH} + i) + {terms};
}}"""
