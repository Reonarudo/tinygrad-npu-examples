"""The verify / draft attention in kv-head units (lab/attn): `attn_gqa_src` builds a drop-in for attn_part / attn_partt (the same
arguments, the same part records [NH][M][P][HD + 16], byte for byte) whose units share each K / V block across the g = NH / NKV
query heads and the M rows of a kv head, and `attn_comb2_src` a DMA-staged attn_comb (the same o_rows, byte for byte).

Why. attn_part's unit is (query head, position slice): each kv head's K / V rows cross the DDR port once per query head (6x on the
27B), its dots are single-accumulator fma chains (4-cycle latency: a quarter rate) with a scalar 8-lane sum per score, and its q
rows, the new rows' k / v and the cache rows it writes go through the data cache (a serial miss each). Here:
  - a unit is (kv head h_kv, position slice c, a run of the slice's records j0..j1), a record = (query head, row) of that kv head
    (g M of them a slice); the records of all units are spread evenly over NTE tasks (a task takes a contiguous range of the
    NKV P g M record-slices, cut at slice boundaries and at what LSRAM holds), so a slice's K / V rows cross the port once per
    task that holds records of it (~2x on the 27B at 4 rows, 1x on Ornith) instead of g times;
  - pass 1 takes two positions x eight records a step: sixteen independent fma chains, each record's dot accumulated in
    attn_part's order (one float8 accumulator over the HD / 8 chunks, i ascending); the eight lanes of eight accumulators are then
    transposed and summed lane 0 + 1 + ... + 7, left to right -- hsum8's order -- so every score is attn_part's bit for bit;
  - the scores are kept transposed (a float8 per position = eight records), so each record's max is a lane-wise max (exact in any
    order) and its sum is attn_part's: lane class l (positions t0 + l + 8k) accumulated over k ascending, then the classes summed
    0..7. attn_part's chunks past the slice (its CL positions, -3e38 each) add exp2_d4((-3e38 - max) log2 e) per lane; they are
    added here as that same value, the same number of times in the same order -- no exp for them;
  - pass 2 keeps 2 records x 64 dims of o in registers over a K / V block (the fma order per element is attn_part's, t ascending);
  - the q rows (per head run, one 2-D request), the new rows' k / v and the records (one 2-D drain per head run) move by DMA;
    the M new rows go into the cache by DMA (units (row, kv head) on the tasks with the least attention work).
Long contexts (attn_plan's CLC): a slice's positions in chunks of CLC with an online softmax -- the q octets resident in a region of
their own, each octet's running max / sum as float8s, the records' o and the sum rescaled by exp(m_old - m_new) per chunk; the
records then combine as before (the padding terms of the exact path are not added).
`tree`: attn_part_tree_src / attn_part_rg_src(tree=True)'s rule (row r at position pos + depth[r], attending the cache and the new
rows set in anc[r]); the 12th argument `tree` (spec_tree.table). Any M <= 12.
"""
import numpy as np


def _K():
  import qwen38_kernels as K                                              # (lazy: qwen38_kernels imports this module for its wiring)
  return K


NEG = "(-3.0e38f)"


def _norm_rope_c(HD, ROT, eps):
  """attn_part's norm_rope, character for character (the generated code, hence the rounding, must be the same)."""
  HR = ROT // 2
  return f"""
static inline __attribute__((always_inline)) void norm_rope(__global float* restrict dst, __global float* restrict src, __global float* restrict w1, __global float* restrict cs) {{
  float8 acc = BC(0.0f);
  for (int i = 0; i < {HD}; i += 8) {{ float8 v = *(__global float8*)(src + i); acc += v * v; }}
  float8 inv = BC(1.0f / __builtin_sqrtf(hsum8(acc) * {1.0 / HD!r}f + {eps!r}f));
  for (int i = 0; i < {HD}; i += 8) *(__global float8*)(dst + i) = *(__global float8*)(src + i) * inv * *(__global float8*)(w1 + i);
  float8 x[{ROT // 8}];
  for (int v = 0; v < {ROT // 8}; v++) x[v] = *(__global float8*)(dst + 8 * v);
  for (int v = 0; v < {HR // 8}; v++) {{
    *(__global float8*)(dst + 8 * v) = x[v] * *(__global float8*)(cs + 8 * v) - x[v + {HR // 8}] * *(__global float8*)(cs + {ROT} + 8 * v);
    *(__global float8*)(dst + {HR} + 8 * v) = x[v + {HR // 8}] * *(__global float8*)(cs + {HR} + 8 * v) + x[v] * *(__global float8*)(cs + {ROT} + {HR} + 8 * v);
  }}
}}
"""


# the 8 x 8 transpose of eight accumulators a0..a7 (three stages of zipl / ziph, which the compiler emits as single instructions) and
# the left-to-right sum of the transposed rows: lane l = a_l[0] + a_l[1] + ... + a_l[7], hsum8's order
_HSUMT = """
#define ZL(a, b) __builtin_shufflevector((a), (b), 0, 8, 1, 9, 2, 10, 3, 11)
#define ZH(a, b) __builtin_shufflevector((a), (b), 4, 12, 5, 13, 6, 14, 7, 15)
#define LANE(v, l) __builtin_shufflevector((v), (v), l, l, l, l, l, l, l, l)
static inline __attribute__((always_inline)) float8 hsumT(float8 a0, float8 a1, float8 a2, float8 a3, float8 a4, float8 a5, float8 a6, float8 a7) {
  float8 b0 = ZL(a0, a4), b1 = ZH(a0, a4), b2 = ZL(a1, a5), b3 = ZH(a1, a5), b4 = ZL(a2, a6), b5 = ZH(a2, a6), b6 = ZL(a3, a7), b7 = ZH(a3, a7);
  float8 c0 = ZL(b0, b4), c1 = ZH(b0, b4), c2 = ZL(b1, b5), c3 = ZH(b1, b5), c4 = ZL(b2, b6), c5 = ZH(b2, b6), c6 = ZL(b3, b7), c7 = ZH(b3, b7);
  float8 t0 = ZL(c0, c4), t1 = ZH(c0, c4), t2 = ZL(c1, c5), t3 = ZH(c1, c5), t4 = ZL(c2, c6), t5 = ZH(c2, c6), t6 = ZL(c3, c7), t7 = ZH(c3, c7);
  return ((((((t0 + t1) + t2) + t3) + t4) + t5) + t6) + t7;
}
"""

L8 = range(8)

# fp16 caches (kvh): the X2 converts fp32 -> fp16 (cvt.d, CVT16) but not back, so a cached half row is widened by shifts: the half's
# sign, exponent and mantissa moved into fp32 position and the magnitude scaled by 2^112 -- exact for normals, subnormals and signed
# zeros (sim/h2f_sim.py). Eight halves come as four words, two a word.
_H2F = """
typedef unsigned int uint8v __attribute__((__vector_size__(32)));
typedef unsigned int uint4v __attribute__((__vector_size__(16)));
static inline __attribute__((always_inline)) float8 H8F(const __global half* p) {
  uint4v w4 = *(const __global uint4v*)p; uint8v w = __builtin_shufflevector(w4, w4, 0, 0, 1, 1, 2, 2, 3, 3);
  uint8v hw = (w >> (uint8v){0, 16, 0, 16, 0, 16, 0, 16}) & 0xffffu;
  uint8v bits = ((hw & 0x8000u) << 16) | ((hw & 0x7fffu) << 13);
  union { uint8v i; float8 f; } u; u.i = bits;
  return u.f * BC(5192296858534827628530496329220096.0f);
}
"""
_F2H = lambda dst, src, HD: f"for (int i_ = 0; i_ < {HD}; i_ += 16) *(__global half16*)({dst} + i_) = CVT16(*(__global float8*)({src} + i_), *(__global float8*)({src} + i_ + 8));"
# fmae / fmao: td += ta[2i] tb[2i] / ta[2i + 1] tb[2i + 1] over 16 fp16 lanes into 8 fp32 lanes (sim/fmae_sim.py). Both into one accumulator
# give the 16 products summed pairwise by lane; a record's dot is then the lane sum, as the fp32 path's hsumT takes it.
_FMA16 = """
static inline __attribute__((always_inline)) float8 FMAE(float8 acc, half16 a, half16 b) { __asm__ volatile("{ fmae %0.fp32, %1.fp16, %2.fp16, p7.w }" : "+t"(acc) : "t"(a), "t"(b)); return acc; }
static inline __attribute__((always_inline)) float8 FMAO(float8 acc, half16 a, half16 b) { __asm__ volatile("{ fmao %0.fp32, %1.fp16, %2.fp16, p7.w }" : "+t"(acc) : "t"(a), "t"(b)); return acc; }
#define EVN(a, b) __builtin_shufflevector((a), (b), 0, 2, 4, 6, 8, 10, 12, 14)
#define ODD(a, b) __builtin_shufflevector((a), (b), 1, 3, 5, 7, 9, 11, 13, 15)
"""


# QWEN_ATTN_ILP (hillclimb-2b round 24, lever 36): the fp16 inner loops' loads into registers of their own and the FMAEs before the
# FMAOs (round 24's disassembly: one instruction a bundle, each FMAO right after the FMAE it depends on, each load used the next
# bundle). Every accumulator takes the same operations in the same order: the scores and o bit for bit. Unset: the text as before.
ILP = __import__("os").environ.get("QWEN_ATTN_ILP", "0") == "1"


def _p1h(HD, two):
  """_p1 for fp16 q octets (chunk i of 16 halves of lane l at qb + (8 i + l) 16) against fp16 k row(s): fmae then fmao into one
  accumulator a record (the lane sum is the dot)."""
  d = "; ".join(f"float8 x{l} = BC(0.0f)" + (f", y{l} = BC(0.0f)" if two else "") for l in L8) + ";"
  st = ["half16 k0 = *(__global half16*)ka;" + (" half16 k1 = *(__global half16*)kc;" if two else "")]
  if ILP:                                                                     # (QWEN_ATTN_ILP: the q chunks in registers of their own, then every
    st += ([f"half16 q{l} = *(__global half16*)(qq + {16 * l});" for l in L8] if __import__("os").environ.get("QWEN_ATTN_DIAG") != "nold1"
           else ["half16 q0 = *(__global half16*)qq;"] + [f"half16 q{l} = q0;" for l in L8 if l])  #  FMAE, then every FMAO: 16 accumulators between a pair, each one's
    st += [f"x{l} = FMAE(x{l}, q{l}, k0);" + (f" y{l} = FMAE(y{l}, q{l}, k1);" if two else "") for l in L8]   # operations in the same order)
    st += [f"x{l} = FMAO(x{l}, q{l}, k0);" + (f" y{l} = FMAO(y{l}, q{l}, k1);" if two else "") for l in L8]
  else:
    st += [f"{{ half16 q = *(__global half16*)(qq + {16 * l}); x{l} = FMAE(x{l}, q, k0); x{l} = FMAO(x{l}, q, k0);" + (f" y{l} = FMAE(y{l}, q, k1); y{l} = FMAO(y{l}, q, k1);" if two else "") + " }" for l in L8]
  return (f"{d} {{ __global half* qq = qb; __global half* ka = kr0;" + (" __global half* kc = kr1;" if two else "") +
          f" for (int i = 0; i < {HD // 16}; i++) {{ " + " ".join(st) + " qq += 128; ka += 16;" + (" kc += 16;" if two else "") + " } }")


def _p2h_pair(HD, la, lb):
  """_p2_pair for fp16 v rows with the records' o in the SPLIT layout (each 16-dim chunk: its 8 even dims, then its 8 odd dims): the
  probability broadcast as 16 halves, fmae into the even accumulator, fmao into the odd."""
  ld = " ".join(f"float8 a{k} = *(__global float8*)(oa + d + {8 * k}), b{k} = *(__global float8*)(ob + d + {8 * k});" for k in L8)
  fm = " ".join(f"{{ half16 vv = *(__global half16*)(vr + {16 * c}); a{2 * c} = FMAE(a{2 * c}, sa, vv); a{2 * c + 1} = FMAO(a{2 * c + 1}, sa, vv); b{2 * c} = FMAE(b{2 * c}, sb, vv); b{2 * c + 1} = FMAO(b{2 * c + 1}, sb, vv); }}" for c in range(4))
  if ILP:                                                                     # (QWEN_ATTN_ILP: the four v chunks loaded first, then the 16 fmas)
    fm = (" ".join(f"half16 vv{c} = *(__global half16*)(vr + {16 * c});" for c in range(4)) + " " +
          " ".join(f"a{2 * c} = FMAE(a{2 * c}, sa, vv{c}); a{2 * c + 1} = FMAO(a{2 * c + 1}, sa, vv{c}); b{2 * c} = FMAE(b{2 * c}, sb, vv{c}); b{2 * c + 1} = FMAO(b{2 * c + 1}, sb, vv{c});" for c in range(4)))
  st = " ".join(f"*(__global float8*)(ob + d + {8 * k}) = b{k}; *(__global float8*)(oa + d + {8 * k}) = a{k};" for k in L8)
  return (f"for (int d = 0; d < {HD}; d += 64) {{ {ld} for (int j = 0; j < nt; j++) {{ float8 ev = *(__global float8*)(pe + j * 8); "
          f"float8 fa = LANE(ev, {la}), fb = LANE(ev, {lb}); half16 sa = CVT16(fa, fa), sb = CVT16(fb, fb); __global half* vr = vb + j * {HD} + d; {fm} }} {st} }}")


def _p2h_pair_t(HD, la, lb):
  """_p2h_pair with the probabilities read as halves from the block's table TB (QWEN_ATTN_P2T: built once a block and octet, entry
  (j, lane) = CVT16 of the lane broadcast, 16 halves at TB + (8 j + lane) 16) instead of rebuilt by ld / replic / cvt.d each position
  and 64-dim chunk: the same halves in the same fmas in the same order."""
  ld = " ".join(f"float8 a{k} = *(__global float8*)(oa + d + {8 * k}), b{k} = *(__global float8*)(ob + d + {8 * k});" for k in L8)
  nold2 = __import__("os").environ.get("QWEN_ATTN_DIAG") == "nold2"          # (round 32's knockout: vv0 loaded once, reused; outputs garbage)
  fm = (" ".join((f"half16 vv{c} = *(__global half16*)(vr + {16 * c});" if not (nold2 and c) else f"half16 vv{c} = vv0;") for c in range(4)) + " " +
        " ".join(f"a{2 * c} = FMAE(a{2 * c}, sa, vv{c}); a{2 * c + 1} = FMAO(a{2 * c + 1}, sa, vv{c}); b{2 * c} = FMAE(b{2 * c}, sb, vv{c}); b{2 * c + 1} = FMAO(b{2 * c + 1}, sb, vv{c});" for c in range(4)))
  st = " ".join(f"*(__global float8*)(ob + d + {8 * k}) = b{k}; *(__global float8*)(oa + d + {8 * k}) = a{k};" for k in L8)
  return (f"for (int d = 0; d < {HD}; d += 64) {{ {ld} for (int j = 0; j < nt; j++) {{ "
          f"half16 sa = *(__global half16*)(TB + (j * 8 + {la}) * 16), sb = *(__global half16*)(TB + (j * 8 + {lb}) * 16); __global half* vr = vb + j * {HD} + d; {fm} }} {st} }}")


def _p2_one_split(HD):
  """_p2_one (o at oa += sa v, v an fp32 row at vr) with o in the split layout."""
  return (f"for (int d = 0; d < {HD}; d += 16) {{ float8 lo = *(__global float8*)(vr + d), hi = *(__global float8*)(vr + d + 8); "
          f"*(__global float8*)(oa + d) += sa * EVN(lo, hi); *(__global float8*)(oa + d + 8) += sa * ODD(lo, hi); }}")


def _p2h_one(HD):
  """_p2h_pair's arithmetic for one record and one position (o at oa, split layout; the probability sa a broadcast float8; v an fp16
  row at vr): the probability as halves, fmae into the even accumulators, fmao into the odd -- so a new row's v enters o exactly as
  it will from the cache in a later pass (attn_gqa_src(ab))."""
  ld = " ".join(f"float8 a{k} = *(__global float8*)(oa + d + {8 * k});" for k in L8)
  fm = " ".join(f"{{ half16 vv = *(__global half16*)(vr + d + {16 * c}); a{2 * c} = FMAE(a{2 * c}, sh, vv); a{2 * c + 1} = FMAO(a{2 * c + 1}, sh, vv); }}" for c in range(4))
  st = " ".join(f"*(__global float8*)(oa + d + {8 * k}) = a{k};" for k in L8)
  return f"{{ half16 sh = CVT16(sa, sa); for (int d = 0; d < {HD}; d += 64) {{ {ld} {fm} {st} }} }}"


def _unsplit(HD, rec):
  """C: the record's o at `rec` from the split layout back to dims in order (zipl / ziph a chunk)."""
  return (f"for (int d = 0; d < {HD}; d += 16) {{ float8 e = *(__global float8*)({rec} + d), o_ = *(__global float8*)({rec} + d + 8); "
          f"*(__global float8*)({rec} + d) = ZL(e, o_); *(__global float8*)({rec} + d + 8) = ZH(e, o_); }}")
_LD = lambda half, ptr: f"H8F({ptr})" if half else f"*(__global float8*)({ptr})"
_PT = lambda half: "__global half*" if half else "__global float*"


def _p1(HD, two, half=False):
  """C: the dots of the octet's eight records (q chunk-major at `qb`: chunk i of lane l at qb + (8 i + l) 8) with the k row(s) at
  kr0 (and kr1 when `two`), each accumulated over the chunks in order -> x0..x7 (y0..y7); i unrolled by two (immediate offsets).
  `half`: the k rows are fp16 (widened on load)."""
  d = "; ".join(f"float8 x{l} = BC(0.0f)" + (f", y{l} = BC(0.0f)" if two else "") for l in L8) + ";"
  st = []
  for h in (0, 1):
    st.append(f"float8 k{2 * h} = {_LD(half, f'ka + {8 * h}')}" + (f", k{2 * h + 1} = {_LD(half, f'kc + {8 * h}')};" if two else ";"))
    st += [f"{{ float8 q = *(__global float8*)(qq + {64 * h + 8 * l}); x{l} += q * k{2 * h};" + (f" y{l} += q * k{2 * h + 1};" if two else "") + " }" for l in L8]
  return (f"{d} {{ __global float* qq = qb; {_PT(half)} ka = kr0;" + (f" {_PT(half)} kc = kr1;" if two else "") +
          f" for (int i = 0; i < {HD // 8}; i += 2) {{ " + " ".join(st) + " qq += 128; ka += 16;" + (" kc += 16;" if two else "") + " } }")


def _p2_pair(HD, la, lb, half=False):
  """C: o (records-major at oa / ob) += e(t) v(t) for the block's nt rows at vb (pitch HD), the e of lanes la / lb of the score
  octet rows at pe (pitch 8): two records x 64 dims in registers, t in order. `half`: the v rows are fp16."""
  ld = " ".join(f"float8 a{k} = *(__global float8*)(oa + d + {8 * k}), b{k} = *(__global float8*)(ob + d + {8 * k});" for k in L8)
  fm = " ".join(f"{{ float8 vv = {_LD(half, f'vr + {8 * k}')}; a{k} += sa * vv; b{k} += sb * vv; }}" for k in L8)
  st = " ".join(f"*(__global float8*)(ob + d + {8 * k}) = b{k}; *(__global float8*)(oa + d + {8 * k}) = a{k};" for k in L8)
  return (f"for (int d = 0; d < {HD}; d += 64) {{ {ld} for (int j = 0; j < nt; j++) {{ float8 ev = *(__global float8*)(pe + j * 8); "
          f"float8 sa = LANE(ev, {la}), sb = LANE(ev, {lb}); {_PT(half)} vr = vb + j * {HD} + d; {fm} }} {st} }}")


def _p2_pair_full(HD, la, lb, BT, half=False):
  """_p2_pair for a whole block (nt == BT), the BT positions unrolled, one base pointer per position advanced 64 dims a step (every
  load at an immediate offset < 512 B)."""
  ld = " ".join(f"float8 a{k} = *(__global float8*)(pa_ + {8 * k}), b{k} = *(__global float8*)(pb_ + {8 * k});" for k in L8)
  ev = " ".join(f"float8 e{j} = *(__global float8*)(pe + {8 * j}); float8 sa{j} = LANE(e{j}, {la}), sb{j} = LANE(e{j}, {lb});" for j in range(BT))
  body = " ".join(f"{{ float8 vv = {_LD(half, f'w{j} + {8 * k}')}; a{k} += sa{j} * vv; b{k} += sb{j} * vv; }}" for j in range(BT) for k in L8)
  st = " ".join(f"*(__global float8*)(pb_ + {8 * k}) = b{k}; *(__global float8*)(pa_ + {8 * k}) = a{k};" for k in L8)
  ptr = " ".join(f"{_PT(half)} w{j} = vb + {j * HD}; __asm__ volatile(\"\" : \"+r\"(w{j}));" for j in range(BT))
  adv = " ".join(f"w{j} += 64;" for j in range(BT))
  return (f"{{ {ev} {ptr} __global float* pa_ = oa; __global float* pb_ = ob; "
          f"__asm__ volatile(\"\" : \"+r\"(pa_), \"+r\"(pb_)); for (int d = 0; d < {HD // 64}; d++) {{ {ld} {body} {st} pa_ += 64; pb_ += 64; {adv} }} }}")


def _p2_one(HD):
  """C: o (at oa) += sa v (at vr) over HD, 64 dims a step."""
  return (f"for (int d = 0; d < {HD}; d += 64) {{ " + " ".join(f"float8 a{k} = *(__global float8*)(oa + d + {8 * k});" for k in L8) + " " +
          " ".join(f"a{k} += sa * *(__global float8*)(vr + d + {8 * k});" for k in L8) + " " + " ".join(f"*(__global float8*)(oa + d + {8 * k}) = a{k};" for k in L8) + " }")


def gqa_layout(NH, NKV, HD, TMAX, M, BT):
  """LSRAM byte offsets: K / V blocks (double-buffered; also the q staging), the normed new k, a raw row, then the records."""
  KB0 = 0; KN = KB0 + 2 * BT * HD * 4; KS = KN + HD * 4; REC = KS + HD * 4; AV = 32768 - 64 - REC
  return dict(KB0=KB0, KN=KN, KS=KS, REC=REC, AV=AV, QST=2 * BT)


def attn_gqa_desc(NH, NKV, HD, TMAX, M, BT=None, qc=False):
  K = _K(); BT = K.ATT_BT if BT is None else BT; P, _ = K.attn_plan(NH, HD, TMAX); PW = HD + 16; QR = NH * (1 if qc else 2) * HD
  lay = gqa_layout(NH, NKV, HD, TMAX, M, BT)
  sl = [(BT * HD * 4, HD * 4, NKV * HD * 4, HD * 4), (HD * 4,)]
  sl += [(n * HD * 4, HD * 4, QR * 4, HD * 4) for n in range(1, lay["QST"] + 1)]           # q rows of one head (pitch QR)
  sl += [(n * PW * 4, PW * 4, P * PW * 4, PW * 4) for n in range(1, M + 1)]                 # records of one head (pitch P PW)
  sl += [(BT * HD * 2, HD * 2, NKV * HD * 2, HD * 2), (HD * 2,)]                             # fp16 caches (kvh): BT half rows of one kv head; one half row
  return K.V._desc_slots(*sl)


def attn_gqa_src(NH, NKV, HD, TMAX, ROT, eps, M, tree=False, BT=None, NTE=None, name=None, nidx=False, kvb=0, kvh=False, qc=False, ab=False):
  """See the module docstring. args: part, q_rows, kv_rows, qnw_all, knw_all, rope, Kall, Vall, idx (layer, pos), desc
  (attn_gqa_desc)[, tree]. NTE: the tasks that take attention records (default 12; the rest only write cache rows). `nidx`: idx has a
  third word: the cache index (KV slots: the user's cache in the slot), idx[0] staying the layer (the norm weights' row, as every
  other stacked kernel reads it). `kvb`: the DMA base code of the cache (kGlobal1..3: Kall / Vall live in that ASID, their pointers the
  offsets there; 0: the text as before). `kvh`: the caches are fp16 (half rows written through cvt.d, widened on load; the two
  descriptor slots after the records). `qc`: q_rows holds the heads' q alone ([M][NH HD], a --gtail cache's: no gate halves)."""
  K = _K(); BT = K.ATT_BT if BT is None else BT; NT = K.NT; NTE = NT if NTE is None else NTE
  KF = (lambda f, d, off, a: f"DMA_FILL({f}, {d}, {off}, {a})") if not kvb else (lambda f, d, off, a: f"DMA_FILLB({f}, {d}, {off}, {a}, {kvb})")
  ES = 2 if kvh else 4; CT = "__global half" if kvh else "__global float"                      # the cache's element size and pointer type
  # QWEN_ATTN_DIAG (hillclimb-2b round 24, a timing probe -- outputs garbage): "nodma" the K / V block fills and their waits dropped
  # (the arithmetic on whatever LSRAM holds), "nocomp" the blocks' pass-1 / pass-2 arithmetic dropped (the fills and waits kept); unset:
  # the text as before, byte for byte
  # (round 24's phase split: "nop1" only pass 1's block arithmetic dropped, "nop2" only pass 2's, "nosm" the online softmax dropped)
  DIAG = __import__("os").environ.get("QWEN_ATTN_DIAG", ""); assert DIAG in ("", "nodma", "nocomp", "nop1", "nop2", "nosm", "nold1", "nold2"), DIAG
  KFB = (lambda *a_: "(void)0") if DIAG == "nodma" else KF; WPRE = "if (0) " if DIAG == "nodma" else ""
  CPRE1 = "if (0) " if DIAG in ("nocomp", "nop1") else ""; CPRE2 = "if (0) " if DIAG in ("nocomp", "nop2") else ""
  # QWEN_ATTN_P2T (hillclimb-2b round 26, lever 38; fp16 caches): pass 2's probabilities as halves from a table built once a block and
  # octet in the KS scratch (free during the block loop: the new rows use it before and after), not rebuilt per position and chunk
  P2T = kvh and __import__("os").environ.get("QWEN_ATTN_P2T", "0") == "1"
  KD = (lambda f, d, off, a: f"DMA_DRAIN({f}, {d}, {off}, {a})") if not kvb else (lambda f, d, off, a: f"DMA_DRAINB({f}, {d}, {off}, {a}, {kvb})")
  g = NH // NKV; P, CLC = K.attn_plan(NH, HD, TMAX); CL = K._attn_cl(TMAX, P); NCH = CL // 8; G = g * M
  scale = 1.0 / HD ** 0.5; LOG2E = 1.4426950408889634; QH = HD if qc else 2 * HD; QR, KR = NH * QH, 2 * NKV * HD; PW = HD + 16
  assert 1 <= M <= 12 and HD % 64 == 0 and BT % 2 == 0 and CL % 8 == 0 and 1 <= NTE <= NT
  lay = gqa_layout(NH, NKV, HD, TMAX, M, BT); KB0, KN, KS, REC, AV, QST = (lay[k] for k in ("KB0", "KN", "KS", "REC", "AV", "QST"))
  TBL = ""
  if P2T:
    assert BT * 8 * 32 <= HD * 4, "QWEN_ATTN_P2T: the table (BT x 8 x 32 B) must fit the KS scratch (HD x 4 B)"
    TBL = ("        __global half* TB = LSH(" + str(KS) + "); for (int j = 0; j < nt; j++) { float8 ev = *(__global float8*)(pe + j * 8); "
           + " ".join(f"{{ float8 f_ = LANE(ev, {l}); *(__global half16*)(TB + (j * 8 + {l}) * 16) = CVT16(f_, f_); }}" for l in range(8)) + " }\n")
  QD, RD = 2, 2 + QST                                                         # desc slots: q runs (n rows: QD + n - 1), record drains (RD + n - 1)
  DB, DR = (RD + M, RD + M + 1) if kvh else (0, 1)                             # the cache's block / row descriptors (fp16: the two after the records)
  RP = (lambda r: f"(pos + tree[{r}])") if tree else (lambda r: f"(pos + ({r}))")                    # row r's position (its RoPE)
  RPN = (lambda t: f"(pos + tree[({t}) - pos])") if tree else (lambda t: f"({t})")                  # new row t's RoPE position
  VIS = (lambda r, t: f"((tree[{M} + ({r})] >> (({t}) - pos)) & 1)") if tree else (lambda r, t: f"(({t}) <= pos + ({r}))")
  kname = name or ("attn_partt" if tree else "attn_part")
  xs = ", ".join(f"x{l}" for l in L8); ys = ", ".join(f"y{l}" for l in L8)
  sm_decl = "; ".join(f"float8 S{l} = BC(0.0f)" for l in L8) + ";"
  ex = lambda l: f"float8 e = exp2_d4((*(__global float8*)(so + (8 * k + {l}) * 8) - mx) * BC({LOG2E!r}f)); *(__global float8*)(so + (8 * k + {l}) * 8) = e; S{l} += e;"
  sm_full = " ".join(f"{{ {ex(l)} }}" for l in L8)
  sm_part = " ".join(f"if (8 * k + {l} < n) {{ {ex(l)} }} else S{l} += ep;" for l in L8)
  sm_pad = " ".join(f"S{l} += ep;" for l in L8)
  sm_old = f"""
    /* each record's max and sum (attn_part's: lane classes over its CL / 8 chunks, the chunks past the slice as their constant) */
    for (int o = 0; o < NO; o++) {{
      __global float* so = SC + o * CLd * 8;
      float8 mx = BC{NEG}; for (int t = 0; t < n; t++) mx = VMAX(mx, *(__global float8*)(so + t * 8));
      float8 ep = exp2_d4((BC{NEG} - mx) * BC({LOG2E!r}f));
      {sm_decl}
      int k = 0;
      for (; 8 * k + 8 <= n; k++) {{ {sm_full} }}
      if (8 * k < n) {{ {sm_part} k++; }}
      for (; k < {NCH}; k++) {{ {sm_pad} }}
      float8 sm = ((((((S0 + S1) + S2) + S3) + S4) + S5) + S6) + S7;
      for (int l = 0; l < 8; l++) {{
        __global float* rec = QO + (o * 8 + l) * {PW};
        for (int i = 0; i < {PW}; i += 8) *(__global float8*)(rec + i) = BC(0.0f);
        rec[{HD}] = mx[l]; rec[{HD + 1}] = n > 0 ? sm[l] : 0.0f;
      }}
    }}"""
  sm_online = f"""
    /* the online softmax: each octet's running max and sum (float8s at MS: lanes = records); o and the sum rescaled by exp(m_old - m_new) */
    for (int o = 0; o < NO; o++) {{
      __global float* so = SC + o * CLd * 8; __global float* ms = MS + o * 16;
      float8 mo = *(__global float8*)ms, lo = *(__global float8*)(ms + 8);
      float8 mc = BC{NEG}; for (int t = 0; t < n; t++) mc = VMAX(mc, *(__global float8*)(so + t * 8));
      float8 mn = VMAX(mo, mc), al = exp2_d4((mo - mn) * BC({LOG2E!r}f)), sm = lo * al;
      for (int t = 0; t < n; t++) {{ float8 e = exp2_d4((*(__global float8*)(so + t * 8) - mn) * BC({LOG2E!r}f)); *(__global float8*)(so + t * 8) = e; sm += e; }}
      *(__global float8*)ms = mn; *(__global float8*)(ms + 8) = sm;
      for (int l = 0; l < 8; l++) {{ __global float* rec = QO + (o * 8 + l) * {PW}; float8 a = BC(al[l]); for (int i = 0; i < {HD}; i += 8) *(__global float8*)(rec + i) *= a; }}
    }}"""
  QS = 8 * HD if CLC else 8 * PW                                            # the q octets' stride (floats): their own region when chunked (the records hold o across chunks), else the records'
  if kvh: QS = 8 * HD                                                        # (fp16 q octets: 8 HD halves, in the same region)
  cld_decl = f"int CLd = {CLC};" if CLC else f"int smax = (T + {P - 1}) / {P}, CLd = (smax + 7) & ~7;"
  # `ab`: the slices cut at absolute positions -- c covers [c Sb, (c + 1) Sb), Sb the first step of a fixed ladder (ab, the
  # shortest slice, then + max(8, Sb / 8) each: 64, 72, .. 128, 144, .. at most CL) whose P slices hold row 0's pos + 1 positions --
  # so a position's sums group the same way whichever pass computes it (the T / P cut moved with the pass's base: its second row
  # and the next pass's first row added the same terms in another order). Sb is a function of pos alone (qwen38_kernels.attn_sb).
  # The ladder keeps the slices >= 7 / 8 full (doubling Sb left half of them empty after a change: +7 % a pass at 1.5k positions,
  # +16 % of prefill at 12k) and its changes rare (+8 every 8 P positions cost a draft each time: +1.4 % passes at P 3). A pass
  # whose rows straddle a change keeps only the rows before it (the host: attn_rows_exact).
  if ab:
    sb0 = min(64 if ab is True else int(ab), CL)
    cld_decl = (f"int Sb = {sb0}; while (Sb * {P} < pos + 1 && Sb < {CL}) {{ int st_ = (Sb >> 3) & ~7; if (st_ < 8) st_ = 8; Sb += st_; }} "
                f"if (Sb > {CL}) Sb = {CL}; int CLd = {CLC if CLC else 'Sb'};")
  tvars = "" if CLC else " int t0 = s0, t1 = s1, tc = t1 < pos ? t1 : pos, n = t1 - t0;"
  chunk_open = f"""
    for (int o = 0; o < NO; o++) {{ for (int l = 0; l < 8; l++) {{ __global float* rec = QO + (o * 8 + l) * {PW}; for (int i = 0; i < {PW}; i += 8) *(__global float8*)(rec + i) = BC(0.0f); }}
                                  *(__global float8*)(MS + o * 16) = BC{NEG}; *(__global float8*)(MS + o * 16 + 8) = BC(0.0f); }}
    for (int ca = s0; ca < s1; ca += {CLC}) {{                            /* the slice's positions a chunk at a time */
    int t0 = ca, t1 = ca + {CLC} < s1 ? ca + {CLC} : s1, tc = t1 < pos ? t1 : pos, n = t1 - t0;""" if CLC else ""
  chunk_close = f"""
    }}
    for (int o = 0; o < NO; o++) for (int l = 0; l < 8; l++) {{ __global float* rec = QO + (o * 8 + l) * {PW}; rec[{HD}] = MS[o * 16 + l]; rec[{HD + 1}] = MS[o * 16 + 8 + l]; }}""" if CLC else ""
  # (fp16 caches: fmae / fmao pairs with the records' o in the split layout, un-split before the drains)
  p2 = " ".join(f"if (o * 8 + {2 * p} < R) {{ __global float* oa = QO + (o * 8 + {2 * p}) * {PW}; __global float* ob = o * 8 + {2 * p + 1} < R ? oa + {PW} : LSF({KN}); "
                + (f"{(_p2h_pair_t if P2T else _p2h_pair)(HD, 2 * p, 2 * p + 1)} }}" if kvh else f"if (nt == {BT}) {{ {_p2_pair_full(HD, 2 * p, 2 * p + 1, BT)} }} else {{ {_p2_pair(HD, 2 * p, 2 * p + 1)} }} }}") for p in range(4))
  LSC = "LSH" if kvh else "LSF"                                                 # the cache blocks in LSRAM
  QT = "__global half" if kvh else "__global float"                            # the q octets' element type
  return K.V.FULL_H + K.EXP + (_FMA16 if kvh else "") + _norm_rope_c(HD, ROT, eps) + _HSUMT + f"""
__kernel void {kname}(__global float* restrict part, __global float* restrict q_rows, __global float* restrict kv_rows,
                        __global float* restrict qnw_all, __global float* restrict knw_all, __global float* restrict rope,
                        {CT}* restrict Kall, {CT}* restrict Vall, __global int* restrict idx, __global int* restrict desc, {"__global int* restrict tree, " if tree else ""}const int core_id) {{
  int L = idx[{2 if nidx else 0}], pos = idx[1], T = pos + {M};{" int Ln = idx[0];" if nidx else ""}
  {CT}* Kc = Kall + (L * {TMAX}) * {NKV * HD}; {CT}* Vc = Vall + (L * {TMAX}) * {NKV * HD};
  __global float* qnw = qnw_all + {"Ln" if nidx else "L"} * {HD}; __global float* knw = knw_all + {"Ln" if nidx else "L"} * {HD};
  /* phase 0: the M new k / v rows into the cache by DMA, a unit = (row, kv head), from the last task down (they hold the fewest records) */
  for (int u = {NT - 1} - core_id; u < {NKV * M}; u += {NT}) {{
    int r = u / {NKV}, kh = u % {NKV};
    DMA_FILL(2, DESC(desc, 1), {KS}, (int)(kv_rows + r * {KR} + kh * {HD}));
    DMA_FILL(3, DESC(desc, 1), {KB0}, (int)(kv_rows + r * {KR} + {NKV * HD} + kh * {HD}));
    DMA_WAIT(2); norm_rope(LSF({KN}), LSF({KS}), knw, rope + {RP("r")} * {2 * ROT});{" " + _F2H(f"LSH({KS})", f"LSF({KN})", HD) if kvh else ""}
    {KD(2, f"DESC(desc, {DR})", KS if kvh else KN, f"(int)(Kc + ((pos + r) * {NKV} + kh) * {HD})")};
    DMA_WAIT(3);{" " + _F2H(f"LSH({KS + HD * 2})", f"LSF({KB0})", HD) if kvh else ""} {KD(3, f"DESC(desc, {DR})", KS + HD * 2 if kvh else KB0, f"(int)(Vc + ((pos + r) * {NKV} + kh) * {HD})")};
    DMA_WAIT(2); DMA_WAIT(3);
  }}
  {"int lid = core_id;" if NTE == NT else f"int lid = (core_id & 3) * 3 + (core_id >> 2);                  /* tasks spread over the 3 cores (each core's DMA engine serialises its TECs' requests) */"}
  if (lid >= {NTE}) return;
  {cld_decl}                 /* a slice's positions (at most), the score octets' length */
  int Rf = {G}; while (Rf > 1 && ((Rf + 7) >> 3) * ({8 * PW * 4 + (64 + QS * 4 if CLC else 0)} + CLd * 32) > {AV}) Rf--;
  if (Rf > 8) Rf &= ~7;                                                   /* whole octets when there are several */
  int w = lid * {NKV * P * G} / {NTE}, w1 = (lid + 1) * {NKV * P * G} / {NTE};
  __global float* QO = LSF({REC});
  while (w < w1) {{
    int pr = w / {G}, j0 = w % {G}, j1 = j0 + (w1 - w); if (j1 > {G}) j1 = {G}; if (j1 - j0 > Rf) j1 = j0 + Rf;
    w += j1 - j0;
    int kvh = pr / {P}, c = pr % {P}, R = j1 - j0, NO = (R + 7) >> 3;
    {"int s0 = c * Sb, s1 = s0 + Sb; if (s0 > T) s0 = T; if (s1 > T) s1 = T;" if ab else f"int s0 = c * T / {P}, s1 = (c + 1) * T / {P};"}{tvars}
    __global float* MS = QO + NO * {8 * PW}; {QT}* QB = ({QT}*)({'MS + NO * 16' if CLC else 'QO'}); __global float* SC = {'(__global float*)(QB + NO * ' + str(QS) + ')' if CLC else 'QO + NO * ' + str(8 * PW)};   /* octet o: SC + o * CLd * 8; position t: + (t - t0) * 8 */
    DMA_WAIT(3);                                                          /* the previous unit's record drains (they read QO) */
    /* the q rows, normed and rotated, into the octets chunk-major (chunk i of lane l at + (8 i + l) 8); one request per run of a head's rows */
    if (R & 7) for (int i = 0; i < {HD // 16 if kvh else HD // 8}; i++) for (int l = R & 7; l < 8; l++) *(__global float8*)({'(__global float*)' if kvh else ''}(QB + (NO - 1) * {QS}) + (8 * i + l) * 8) = BC(0.0f);
    for (int jj = 0; jj < R; ) {{
      int j = j0 + jj, h = kvh * {g} + j / {M}, r = j % {M}, nr = {M} - r;
      if (nr > R - jj) nr = R - jj; if (nr > {QST}) nr = {QST};
      DMA_FILL(2, DESC(desc, {QD} - 1 + nr), {KB0}, (int)(q_rows + r * {QR} + h * {QH})); DMA_WAIT(2);
      for (int ii = 0; ii < nr; ii++) {{
        norm_rope(LSF({KN}), LSF({KB0}) + ii * {HD}, qnw, rope + {RP("r + ii")} * {2 * ROT});
        {QT}* qd = QB + ((jj + ii) >> 3) * {QS} + ((jj + ii) & 7) * {16 if kvh else 8};
        {f"for (int i = 0; i < {HD // 16}; i++) *(__global half16*)(qd + i * 128) = CVT16(*(__global float8*)(LSF({KN}) + i * 16), *(__global float8*)(LSF({KN}) + i * 16 + 8));" if kvh else f"for (int i = 0; i < {HD // 8}; i++) *(__global float8*)(qd + i * 64) = *(__global float8*)(LSF({KN}) + i * 8);"}
      }}
      jj += nr;
    }}{chunk_open}
    for (int o = 0; o < NO; o++) for (int t = 0; t < n; t++) *(__global float8*)(SC + o * CLd * 8 + t * 8) = BC{NEG};
    /* pass 1: the cache rows [t0, tc) in blocks of {BT} (double-buffered), two positions x eight records a step */
    int nb = tc > t0 ? (tc - t0 + {BT - 1}) / {BT} : 0;
    if (nb > 0) {KFB(0, f"DESC(desc, {DB})", KB0, f"(int)(Kc + (t0 * {NKV} + kvh) * {HD})")};
    for (int b = 0; b < nb; b++) {{
      int p = b & 1;
      if (b + 1 < nb) {{ if (p == 0) {KFB(1, f"DESC(desc, {DB})", KB0 + BT * HD * ES, f"(int)(Kc + ((t0 + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")};
                        else        {KFB(0, f"DESC(desc, {DB})", KB0, f"(int)(Kc + ((t0 + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")}; }}
      {WPRE}if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);
      {CT}* kb = {LSC}({KB0} + p * {BT * HD * ES});
      {CPRE1}for (int jt = 0; jt < {BT}; jt += 2) {{
        int t = t0 + b * {BT} + jt; if (t >= tc) break;
        {CT}* kr0 = kb + jt * {HD}; {CT}* kr1 = kr0 + {HD};
        for (int o = 0; o < NO; o++) {{
          {QT}* qb = QB + o * {QS};
          {_p1h(HD, True) if kvh else _p1(HD, True)}
          __global float* so = SC + o * CLd * 8 + (t - t0) * 8;
          *(__global float8*)so = hsumT({xs}) * BC({scale!r}f);
          if (t + 1 < tc) *(__global float8*)(so + 8) = hsumT({ys}) * BC({scale!r}f);
        }}
      }}
    }}
    /* the new rows (t >= pos): k normed and rotated locally, scored where the record's row sees it */
    for (int t = tc > t0 ? tc : t0; t < t1; t++) {{
      DMA_FILL(2, DESC(desc, 1), {KS}, (int)(kv_rows + (t - pos) * {KR} + kvh * {HD})); DMA_WAIT(2);
      norm_rope(LSF({KN}), LSF({KS}), knw, rope + {RPN("t")} * {2 * ROT});{" " + _F2H(f"LSH({KS})", f"LSF({KN})", HD) if kvh else ""}
      {CT}* kr0 = {LSC}({KS if kvh else KN});
      for (int o = 0; o < NO; o++) {{
        {QT}* qb = QB + o * {QS};
        {_p1h(HD, False) if kvh else _p1(HD, False)}
        __global float* so = SC + o * CLd * 8 + (t - t0) * 8;
        *(__global float8*)so = hsumT({xs}) * BC({scale!r}f);
        for (int l = 0; l < 8 && o * 8 + l < R; l++) {{ int r = (j0 + o * 8 + l) % {M}; if (!{VIS("r", "t")}) so[l] = {NEG}; }}
      }}
    }}
{("    if (0) {" + sm_online + "}") if (CLC and DIAG == "nosm") else (sm_online if CLC else sm_old)}
    /* pass 2: o += p V, two records x 64 dims in registers over a block */
    if (nb > 0) {KFB(0, f"DESC(desc, {DB})", KB0, f"(int)(Vc + (t0 * {NKV} + kvh) * {HD})")};
    for (int b = 0; b < nb; b++) {{
      int p = b & 1;
      if (b + 1 < nb) {{ if (p == 0) {KFB(1, f"DESC(desc, {DB})", KB0 + BT * HD * ES, f"(int)(Vc + ((t0 + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")};
                        else        {KFB(0, f"DESC(desc, {DB})", KB0, f"(int)(Vc + ((t0 + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")}; }}
      {WPRE}if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);
      {CT}* vb = {LSC}({KB0} + p * {BT * HD * ES});
      int tb = t0 + b * {BT}, nt = tc - tb < {BT} ? tc - tb : {BT};
      {CPRE2}for (int o = 0; o < NO; o++) {{
        __global float* pe = SC + o * CLd * 8 + (tb - t0) * 8;
{TBL}        {p2}
      }}
    }}
    for (int t = tc > t0 ? tc : t0; t < t1; t++) {{                     /* the new rows' v, where the record's row sees it */
      DMA_FILL(2, DESC(desc, 1), {KS}, (int)(kv_rows + (t - pos) * {KR} + {NKV * HD} + kvh * {HD})); DMA_WAIT(2);
      {(_F2H(f"LSH({KN})", f"LSF({KS})", HD) + f" __global half* vr = LSH({KN});") if ab and kvh else f"__global float* vr = LSF({KS});"}
      for (int jj = 0; jj < R; jj++) {{
        int r = (j0 + jj) % {M}; if (!{VIS("r", "t")}) continue;
        float8 sa = BC(SC[(jj >> 3) * CLd * 8 + (jj & 7) + (t - t0) * 8]); __global float* oa = QO + jj * {PW};
        {(_p2h_one(HD) if ab else _p2_one_split(HD)) if kvh else _p2_one(HD)}
      }}
    }}{chunk_close}{(chr(10) + "    for (int jj = 0; jj < R; jj++) { __global float* rec = QO + jj * " + str(PW) + "; " + _unsplit(HD, "rec") + " }") if kvh else ""}
    /* the records out: one 2-D drain per run of rows of one head */
    for (int jj = 0; jj < R; ) {{
      int j = j0 + jj, h = kvh * {g} + j / {M}, r = j % {M}, nr = {M} - r; if (nr > R - jj) nr = R - jj;
      DMA_WAIT(3); DMA_DRAIN(3, DESC(desc, {RD} - 1 + nr), {REC} + jj * {PW * 4}, (int)(part + ((h * {M} + r) * {P} + c) * {PW}));
      jj += nr;
    }}
  }}
  DMA_WAIT(3);
}}"""


def _gate_plan(NH, HD, goff, nrb):
  """attn_comb2_src(gc)'s gate reads from the C tiles: head h's gates are the HD / 16 strips (16 columns) from s0 = 3 goff + h HD / 16;
  row quad 0 of a strip is 256 B and the strips of row block 0 sit at a uniform 768 B in "virtual strip" units v(s) = 3 nrb (s / 3) +
  s % 3 (gdn_onormd's z reads). -> per head (first virtual strip, count, s0 % 3)."""
  vs = lambda s: 3 * nrb * (s // 3) + s % 3; n = HD // 16
  return [(vs(3 * goff + h * n), vs(3 * goff + h * n + n - 1) - vs(3 * goff + h * n) + 1, (3 * goff + h * n) % 3) for h in range(NH)]

def attn_comb2_desc(NH, HD, TMAX, M, gc=None):
  K = _K(); P, _ = K.attn_plan(NH, HD, TMAX); PW = HD + 16; QR, OR = NH * 2 * HD, NH * HD
  gs = [(c * 256, 256, 768, 256) for c in sorted({c for _, c, _ in _gate_plan(NH, HD, *gc)})] if gc else []   # (gc: one slot a distinct strip count, after the 3 M)
  return K.V._desc_slots(*([(n * P * PW * 4,) for n in range(1, M + 1)] + [(n * HD * 4, HD * 4, QR * 4, HD * 4) for n in range(1, M + 1)]
                           + [(n * HD * 4, HD * 4, OR * 4, HD * 4) for n in range(1, M + 1)] + gs))


def attn_comb2_src(NH, HD, TMAX, M, name="attn_comb", gc=None):
  """attn_comb with every row by DMA: a unit = (head h, a run of rows): its rows' P slice records (contiguous), their gates (pitch
  QR) in by two requests, attn_comb's arithmetic per (row, head), the outputs drained by one 2-D request (pitch OR). The units
  (NH x ceil(M / RU) of them) fill the 12 tasks. args: o_rows, part, q_rows, desc (attn_comb2_desc).
  `gc` = (goff, nrb), M <= 4: the gates read from the fused GEMM's C tiles (a --gtail cache: the heads' gates from group goff), the
  head's strips (row quad 0) by one request (_gate_plan), the same values in the same expression (the same o_rows); the third
  argument is then the C tiles."""
  K = _K(); NT = K.NT; P, _ = K.attn_plan(NH, HD, TMAX); PW = HD + 16; LOG2E = 1.4426950408889634; QR, OR = NH * 2 * HD, NH * HD
  plan = _gate_plan(NH, HD, *gc) if gc else None; counts = sorted({c for _, c, _ in plan}) if gc else []
  GS = max(counts) * 256 if gc else 0                                        # (gc: the strips, all M rows, whatever the unit's run)
  assert not gc or (M <= 4 and HD % 16 == 0), "attn_comb2(gc): <= 4 rows (row quad 0)"
  RU = M
  while RU > 1 and NH * -(-M // RU) < NT: RU -= 1                           # rows a unit: the most that still give >= NT units
  while RU * (P * PW + (HD if gc else 2 * HD)) * 4 + GS > 32768 - 64: RU -= 1
  NU = -(-M // RU); RU = -(-M // NU)                                         # equal runs (8 rows: 4 + 4, not 7 + 1)
  NU = -(-M // RU); GT = RU * P * PW * 4; OB = GT + (GS if gc else RU * HD * 4)
  if gc:
    tabs = (f"  const int V0[{NH}] = {{{', '.join(str(v) for v, _, _ in plan)}}}, SL[{NH}] = {{{', '.join(str(3 * M + counts.index(c)) for _, c, _ in plan)}}}, "
            f"SB[{NH}] = {{{', '.join(str(b) for _, _, b in plan)}}};\n")
    gfill = f"DMA_FILL(1, DESC(desc, SL[h]), {GT}, (int)(q_rows + V0[h] * 192));"
    gloop = f"""for (int t = 0; t < {HD // 16}; t++) {{
        int tt = SB[h] + t; __global float* gs = gt0 + ({3 * gc[1]} * (tt / 3) + tt % 3 - SB[h]) * 64 + (r0 + rr) * 4;
        for (int e = 0; e < 2; e++) {{
          int j = 16 * t + 8 * e; float8 o = BC(0.0f); for (int c = 0; c < {P}; c++) o += BC(w[c]) * *(__global float8*)(pp + c * {PW} + j);
          *(__global float8*)(ob + j) = o * inv * VRCP(BC(1.0f) + exp2_d4(BC({-LOG2E!r}f) * F8(*(__global float4*)(gs + 32 * e), *(__global float4*)(gs + 32 * e + 16))));
        }}
      }}"""
  else:
    tabs = ""
    gfill = f"DMA_FILL(1, DESC(desc, {M} - 1 + nr), {GT}, (int)(q_rows + r0 * {QR} + h * {2 * HD} + {HD}));"
    gloop = f"""for (int j = 0; j < {HD}; j += 8) {{
        float8 o = BC(0.0f); for (int c = 0; c < {P}; c++) o += BC(w[c]) * *(__global float8*)(pp + c * {PW} + j);
        *(__global float8*)(ob + j) = o * inv * VRCP(BC(1.0f) + exp2_d4(BC({-LOG2E!r}f) * *(__global float8*)(gt + j)));
      }}"""
  return K.V.FULL_H + K.EXP + (K.TILE if gc else "") + f"""
__kernel void {name}(__global float* restrict o_rows, __global float* restrict part, __global float* restrict q_rows, __global int* restrict desc, const int core_id) {{
{tabs}  __global float* pp0 = LSF(0); __global float* gt0 = LSF({GT}); __global float* ob0 = LSF({OB});
  for (int uu = core_id; uu < {NH * NU}; uu += {NT}) {{
    int h = uu / {NU}, r0 = (uu % {NU}) * {RU}, nr = {M} - r0 < {RU} ? {M} - r0 : {RU};
    DMA_WAIT(2);
    DMA_FILL(0, DESC(desc, nr - 1), 0, (int)(part + (h * {M} + r0) * {P * PW}));
    {gfill}
    DMA_WAIT(0); DMA_WAIT(1);
    for (int rr = 0; rr < nr; rr++) {{
      __global float* pp = pp0 + rr * {P * PW}; __global float* gt = gt0 + rr * {HD}; __global float* ob = ob0 + rr * {HD};
      float m = -3.0e38f; for (int c = 0; c < {P}; c++) if (pp[c * {PW} + {HD} + 1] > 0.0f && pp[c * {PW} + {HD}] > m) m = pp[c * {PW} + {HD}];
      float w[{P}], l = 0.0f;
      for (int c = 0; c < {P}; c++) {{ w[c] = pp[c * {PW} + {HD} + 1] > 0.0f ? exp2_d4(BC((pp[c * {PW} + {HD}] - m) * {LOG2E!r}f))[0] : 0.0f; l += w[c] * pp[c * {PW} + {HD} + 1]; }}
      float8 inv = BC(1.0f / l);
      {gloop}
    }}
    DMA_DRAIN(2, DESC(desc, {2 * M} - 1 + nr), {OB}, (int)(o_rows + r0 * {OR} + h * {HD}));
  }}
  DMA_WAIT(2);
}}"""


def bench_arm(kern, NH, NKV, HD, TMAX, ROT, eps, M, opts, I, desc, part):
  """A benchmark harness's hook (the harness is not part of this repository): (src, kernel name, output floats, input tensors) for
  kern gqa / comb2 with opts (tree, BT<n>, NTE<n>)."""
  K = _K(); from tinygrad import Tensor; DEV = "ZHOUYI"
  o = {x.rstrip("0123456789"): (int(x[len(x.rstrip("0123456789")):]) if x[-1].isdigit() else True) for x in opts}
  P, _ = K.attn_plan(NH, HD, TMAX); PW = HD + 16
  if kern == "gqa":
    BT = o.get("BT", K.ATT_BT); tree = bool(o.get("tree")); NTE = o.get("NTE")
    src = attn_gqa_src(NH, NKV, HD, TMAX, ROT, eps, M, tree=tree, BT=BT, NTE=NTE)
    ins = [I["q"], I["kv"], I["qnw"], I["knw"], I["rope"], I["K"], I["V"], I["idx"], desc(f"gqa{M}|{BT}", lambda: attn_gqa_desc(NH, NKV, HD, TMAX, M, BT))] + ([I["tree"]] if tree else [])
    return src, ("attn_partt" if tree else "attn_part"), NH * M * P * PW, ins
  if kern == "comb2":
    src = attn_comb2_src(NH, HD, TMAX, M)
    pt = part if part is not None else Tensor(np.random.default_rng(1).standard_normal(NH * M * P * PW).astype(np.float32), device=DEV).realize()
    return src, "attn_comb", 24 * NH * HD, [pt, I["q"], desc(f"comb2|{M}", lambda: attn_comb2_desc(NH, HD, TMAX, M))]
  raise SystemExit(f"kern {kern}?")


def attn_dec3_desc(NH, NKV, HD, BT=2):
  K = _K(); g = NH // NKV
  return K.V._desc_slots(*([(BT * HD * 4, HD * 4, NKV * HD * 4, HD * 4), (HD * 4,)] + [(n * HD * 4, HD * 4, 2 * HD * 4, HD * 4) for n in range(1, g + 1)]
                           + [(n * HD * 4,) for n in range(1, g + 1)] + [(BT * HD * 2, HD * 2, NKV * HD * 2, HD * 2), (HD * 2,)]))   # (the last two: fp16 caches)


DEC3_CL1 = 512                                                               # attn_dec3: the positions one chunk of scores holds when the whole context fits LSRAM
DEC3_CLC = 256                                                               # ... and a chunk's positions when it does not (the q octets and o then both stay resident)


def attn_dec3_src(NH, NKV, HD, TMAX, ROT, eps, U=1, BT=2, nidx=False, kvb=0, kvh=False):
  """attn_dec2 (the plain decode step's attention, one row) in kv-head units: a unit = (kv head, one of U runs of its g query heads);
  the unit streams the head's K / V rows [0, pos) once by DMA (blocks of BT rows, double-buffered), scores two positions x its
  heads a step (attn_gqa's transposed sum = dot256's order), and keeps attn_dec2's arithmetic per head: the max from -1e30, the
  exps summed over t = 0..pos in order (lanes = heads), o += p V in t order, 1 / sum, the gate. The new token's k / v rows go into
  the cache by DMA on the tasks without a unit. Same arguments as attn_dec2 plus desc (attn_dec3_desc).
  Scores: TMAX <= DEC3_CL1: one chunk of TMAX x 8 floats (the text as before). Longer contexts: the positions 0..pos in chunks of
  DEC3_CLC with an online softmax -- each chunk's scores in LSRAM, the running max per head, the sum and the o accumulators
  rescaled by exp(m_old - m_new) when the max grows (the q octets stay resident, o has a region of its own). `nidx`, `kvb`: as attn_gqa_src's."""
  K = _K(); NT = K.NT; g = NH // NKV; scale = 1.0 / HD ** 0.5; LOG2E = 1.4426950408889634
  KF = (lambda f, d, off, a: f"DMA_FILL({f}, {d}, {off}, {a})") if not kvb else (lambda f, d, off, a: f"DMA_FILLB({f}, {d}, {off}, {a}, {kvb})")
  KD = (lambda f, d, off, a: f"DMA_DRAIN({f}, {d}, {off}, {a})") if not kvb else (lambda f, d, off, a: f"DMA_DRAINB({f}, {d}, {off}, {a}, {kvb})")
  ES = 2 if kvh else 4; CT = "__global half" if kvh else "__global float"; LSC = "LSH" if kvh else "LSF"; DB, DR = (2 + 2 * g, 3 + 2 * g) if kvh else (0, 1)
  assert 1 <= U <= g and NKV * U < NT and BT % 2 == 0 and g <= 8
  NHU = -(-g // U)                                                            # heads a unit (the last may hold fewer)
  chunked = TMAX > DEC3_CL1; CLC = DEC3_CLC if chunked else TMAX
  KB0 = 0; KN = KB0 + 2 * BT * HD * 4; KS = KN + HD * 4; QO = KS + HD * 4; OO = QO + 8 * HD * 4 if chunked else QO; SC = OO + 8 * HD * 4; END = SC + CLC * 32
  assert END <= 32768 - 64 and CLC * 32 >= NHU * HD * 4 and 2 * BT * HD * 4 >= HD * 4 and CLC % BT == 0, (END, NHU)
  xs = ", ".join(f"x{l}" for l in L8); ys = ", ".join(f"y{l}" for l in L8)
  p2 = " ".join(f"if ({2 * p} < R) {{ __global float* oa = OOp + {2 * p * HD}; __global float* ob = {2 * p + 1} < R ? oa + {HD} : LSF({KS}); "
                + (_p2h_pair(HD, 2 * p, 2 * p + 1) if kvh else _p2_pair(HD, 2 * p, 2 * p + 1)) + " }" for p in range(4))
  QT = "__global half" if kvh else "__global float"
  return K.V.FULL_H + K.EXP + (_FMA16 if kvh else "") + _norm_rope_c(HD, ROT, eps) + _HSUMT + f"""
__kernel void attn_dec2(__global float* restrict o_rows, __global float* restrict q_rows, __global float* restrict kv_rows,
                        __global float* restrict qnw_all, __global float* restrict knw_all, __global float* restrict rope,
                        {CT}* restrict Kall, {CT}* restrict Vall, __global int* restrict idx, __global int* restrict desc, const int core_id) {{
  int L = idx[{2 if nidx else 0}], pos = idx[1];{" int Ln = idx[0];" if nidx else ""}
  {CT}* Kc = Kall + (L * {TMAX}) * {NKV * HD}; {CT}* Vc = Vall + (L * {TMAX}) * {NKV * HD};
  __global float* qnw = qnw_all + {"Ln" if nidx else "L"} * {HD}; __global float* knw = knw_all + {"Ln" if nidx else "L"} * {HD}; __global float* cs = rope + pos * {2 * ROT};
  if (core_id >= {NKV * U}) {{                                       /* the new token's k (normed, rotated) and v into the cache by DMA */
    for (int kh = core_id - {NKV * U}; kh < {NKV}; kh += {NT - NKV * U}) {{
      DMA_FILL(2, DESC(desc, 1), {KS}, (int)(kv_rows + kh * {HD})); DMA_FILL(3, DESC(desc, 1), {KB0}, (int)(kv_rows + {NKV * HD} + kh * {HD}));
      DMA_WAIT(2); norm_rope(LSF({KN}), LSF({KS}), knw, cs);{" " + _F2H(f"LSH({KS})", f"LSF({KN})", HD) if kvh else ""} {KD(2, f"DESC(desc, {DR})", KS if kvh else KN, f"(int)(Kc + (pos * {NKV} + kh) * {HD})")};
      DMA_WAIT(3);{" " + _F2H(f"LSH({KS + HD * 2})", f"LSF({KB0})", HD) if kvh else ""} {KD(3, f"DESC(desc, {DR})", KS + HD * 2 if kvh else KB0, f"(int)(Vc + (pos * {NKV} + kh) * {HD})")}; DMA_WAIT(2); DMA_WAIT(3);
    }}
    return;
  }}
  int kvh = core_id / {U}, part = core_id % {U}, h0 = kvh * {g} + part * {NHU}, R = {g} - part * {NHU}; if (R > {NHU}) R = {NHU};
  __global float* QOp = LSF({QO}); __global float* OOp = LSF({OO}); __global float* S = LSF({SC}); {QT}* qb = ({QT}*)QOp;
  DMA_FILL(2, DESC(desc, 1 + R), {SC}, (int)(q_rows + h0 * {2 * HD})); DMA_FILL(3, DESC(desc, 1), {KS}, (int)(kv_rows + kvh * {HD}));
  for (int i = 0; i < {HD // 16 if kvh else HD // 8}; i++) for (int l = R; l < 8; l++) *(__global float8*)(QOp + (8 * i + l) * 8) = BC(0.0f);
  DMA_WAIT(2);
  for (int ii = 0; ii < R; ii++) {{
    norm_rope(LSF({KN}), S + ii * {HD}, qnw, cs);
    {f"for (int i = 0; i < {HD // 16}; i++) *(__global half16*)(qb + (8 * i + ii) * 16) = CVT16(*(__global float8*)(LSF({KN}) + i * 16), *(__global float8*)(LSF({KN}) + i * 16 + 8));" if kvh else f"for (int i = 0; i < {HD // 8}; i++) *(__global float8*)(QOp + (8 * i + ii) * 8) = *(__global float8*)(LSF({KN}) + i * 8);"}
  }}
  DMA_WAIT(3); norm_rope(LSF({KN}), LSF({KS}), knw, cs);{" " + _F2H(f"LSH({KS})", f"LSF({KN})", HD) if kvh else ""}
  float8 mx = BC(-1e30f), sum = BC(0.0f); int cz = 0;
  for (int ca = 0; ca <= pos; ca += {CLC}) {{                        /* the positions [ca, cb) of 0..pos: the cache rows [ca, ce), then the new token when cb > pos */
    int cb = ca + {CLC} < pos + 1 ? ca + {CLC} : pos + 1, ce = cb < pos ? cb : pos, n = cb - ca; cz = ca;
    int nb = (ce - ca + {BT - 1}) / {BT};
    if (nb > 0) {KF(0, f"DESC(desc, {DB})", KB0, f"(int)(Kc + (ca * {NKV} + kvh) * {HD})")};
    for (int b = 0; b < nb; b++) {{
      int p = b & 1;
      if (b + 1 < nb) {{ if (p == 0) {KF(1, f"DESC(desc, {DB})", KB0 + BT * HD * ES, f"(int)(Kc + ((ca + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")};
                        else        {KF(0, f"DESC(desc, {DB})", KB0, f"(int)(Kc + ((ca + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")}; }}
      if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);
      {CT}* kb = {LSC}({KB0} + p * {BT * HD * ES});
      for (int jt = 0; jt < {BT}; jt += 2) {{
        int t = ca + b * {BT} + jt; if (t >= ce) break;
        {CT}* kr0 = kb + jt * {HD}; {CT}* kr1 = kr0 + {HD};
        {_p1h(HD, True) if kvh else _p1(HD, True)}
        *(__global float8*)(S + (t - ca) * 8) = hsumT({xs}) * BC({scale!r}f);
        if (t + 1 < ce) *(__global float8*)(S + (t - ca) * 8 + 8) = hsumT({ys}) * BC({scale!r}f);
      }}
    }}
    if (cb > pos) {{ {CT}* kr0 = {LSC}({KS if kvh else KN}); {_p1h(HD, False) if kvh else _p1(HD, False)} *(__global float8*)(S + (pos - ca) * 8) = hsumT({xs}) * BC({scale!r}f); }}
    float8 mc = BC(-1e30f); for (int t = 0; t < n; t++) mc = VMAX(mc, *(__global float8*)(S + t * 8));
    float8 mn = VMAX(mx, mc);
    if (ca > 0) {{                                                    /* the max grew: the sum and o so far rescaled */
      float8 al = exp2_d4((mx - mn) * BC({LOG2E!r}f)); sum *= al;
      for (int jj = 0; jj < R; jj++) {{ float8 a = BC(al[jj]); for (int i = 0; i < {HD}; i += 8) *(__global float8*)(OOp + jj * {HD} + i) *= a; }}
    }}
    mx = mn;
    for (int t = 0; t < n; t++) {{ float8 e = exp2_d4((*(__global float8*)(S + t * 8) - mx) * BC({LOG2E!r}f)); *(__global float8*)(S + t * 8) = e; sum += e; }}
    if (ca == 0) for (int i = 0; i < R * {HD}; i += 8) *(__global float8*)(OOp + i) = BC(0.0f);
    if (nb > 0) {KF(0, f"DESC(desc, {DB})", KB0, f"(int)(Vc + (ca * {NKV} + kvh) * {HD})")};
    for (int b = 0; b < nb; b++) {{
      int p = b & 1;
      if (b + 1 < nb) {{ if (p == 0) {KF(1, f"DESC(desc, {DB})", KB0 + BT * HD * ES, f"(int)(Vc + ((ca + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")};
                        else        {KF(0, f"DESC(desc, {DB})", KB0, f"(int)(Vc + ((ca + (b + 1) * {BT}) * {NKV} + kvh) * {HD})")}; }}
      if (p == 0) DMA_WAIT(0); else DMA_WAIT(1);
      {CT}* vb = {LSC}({KB0} + p * {BT * HD * ES});
      int tb = ca + b * {BT}, nt = ce - tb < {BT} ? ce - tb : {BT};
      __global float* pe = S + (tb - ca) * 8;
      {p2}
    }}
  }}
  DMA_FILL(2, DESC(desc, 1), {KS}, (int)(kv_rows + {NKV * HD} + kvh * {HD})); DMA_WAIT(2);{(" for (int jj = 0; jj < R; jj++) { __global float* rec = OOp + jj * " + str(HD) + "; " + _unsplit(HD, "rec") + " }") if kvh else ""}
  for (int j0 = 0; j0 < R; j0 += {2 * BT}) {{
    int ng = R - j0 < {2 * BT} ? R - j0 : {2 * BT};
    DMA_FILL(3, DESC(desc, 1 + ng), {KB0}, (int)(q_rows + (h0 + j0) * {2 * HD} + {HD})); DMA_WAIT(3);
    for (int jj = j0; jj < j0 + ng; jj++) {{
      float8 pb = BC(S[(pos - cz) * 8 + jj]); __global float* oa = OOp + jj * {HD}; __global float* vr = LSF({KS}); __global float* gp = LSF({KB0}) + (jj - j0) * {HD};
      float8 inv = BC(1.0f / sum[jj]);
      for (int j = 0; j < {HD}; j += 8) {{
        float8 o = *(__global float8*)(oa + j) + pb * *(__global float8*)(vr + j);
        float8 sg = VRCP(BC(1.0f) + exp2_d4(BC({-LOG2E!r}f) * *(__global float8*)(gp + j)));
        *(__global float8*)(oa + j) = o * inv * sg;
      }}
    }}
  }}
  DMA_DRAIN(2, DESC(desc, {1 + g} + R), {OO}, (int)(o_rows + h0 * {HD})); DMA_WAIT(2);
}}"""


def gqa_nte(NH, NKV, HD, TMAX, M, BT=None, T_est=None, port_gbs=21.6, core_gbs=7.2, cyc_oct=380.0, ghz=1.2):
  """The task count (attn_gqa_src's NTE) a cost model picks: for n = 12..1 tasks, at T_est positions (default TMAX / 4), the K / V
  bytes (each task's runs of records cut at slice boundaries and at what LSRAM holds, a run streaming its slice's K and V once)
  over the port (at most core_gbs a core: one DMA engine a core, the tasks spread over the cores), against the busiest task's
  octet-positions (a run of r records costs ceil(r / 8) octets a position, ~cyc_oct cycles: simulator bundle counts of v3);
  the n with the least max(), fewer tasks only when 2 % better. A model, not a measurement (QWEN_ATTN_NTE overrides)."""
  K = _K(); BT = K.ATT_BT if BT is None else BT; g = NH // NKV; P, CLC = K.attn_plan(NH, HD, TMAX); G = g * M; PW = HD + 16
  T = T_est or max(M + 1, TMAX // 4); AV = gqa_layout(NH, NKV, HD, TMAX, M, BT)["AV"]; CLd = CLC or (-(-T // P) + 7) & ~7
  Rf = G
  while Rf > 1 and -(-Rf // 8) * (8 * PW * 4 + CLd * 32) > AV: Rf -= 1
  if Rf > 8: Rf &= ~7
  W = NKV * P * G; best = None
  for n in range(K.NT, 0, -1):
    runs = 0; busiest = 0
    for k in range(n):
      w, w1 = k * W // n, (k + 1) * W // n; octs = 0
      while w < w1:
        j0 = w % G; j1 = min(G, j0 + (w1 - w), j0 + Rf); runs += 1; octs += -(-(j1 - j0) // 8); w += j1 - j0
      busiest = max(busiest, octs)
    bw = min(port_gbs, core_gbs * min(3, n))
    t = max(runs * (T / P) * 2 * HD * 4 / (bw * 1e3), busiest * (T / P) * cyc_oct / (ghz * 1e3))
    if best is None or t < best[0] * 0.98: best = (t, n)
  return best[1]
