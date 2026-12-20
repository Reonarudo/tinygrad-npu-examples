"""Qwen4-35B-A3B's GGUF (llama.cpp architecture `qwen4exp`, written in parts: *-0000N-of-0000M.gguf) for the numpy reference and the
packer, under the GGUF's own names and layouts (dims ne0 first: a [K, N] tensor is an [N, K] matrix):

  linears      Q8_0 / BF16 (attention, linear attention, hyper-connections, n-gram projections, shared expert, head, embedding)
  experts      ffn_{gate,up}_exps [256][512][2048], ffn_down_exps [256][2048][512]: Q4_K super-blocks, dequantised per expert
  n-gram table per_layer_token_embd [160 003 584][128]: IQ4_NL (a row = 4 blocks of 32: fp16 scale + 16 bytes of nibbles indexing
               a fixed 16-value table), read a row at a time from the memory map (11.5 GB stay on disk)
  vectors      F32; every norm weight is stored with the model's +1 folded in (multiply directly), except ssm_norm

The linear-attention V heads are in the converter's tiled order (value head h reads key head h % 16), kept as is: the reference
computes in that order, so nothing is permuted."""
import glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "_runtime"))
import gguf_read as GR                                                          # noqa: E402
from gguf_read import GGUF, dequant_q4_k, dequant_q5_k, dequant_q6_k            # noqa: E402

GR.GGML.setdefault(20, ("IQ4_NL", 32, 18))
IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
DEQ = {"Q4_K": dequant_q4_k, "Q5_K": dequant_q5_k, "Q6_K": dequant_q6_k}
DEFAULT = os.environ.get("QWEN4_GGUF", "/mnt/ssd/models/qwen4-35b-a3b")


def dequant_iq4_nl(blk):
  """IQ4_NL blocks [nb, 18] -> float32 [nb, 32]: d (fp16) times the table entry of each nibble; the 16 low nibbles are values
  0-15, the 16 high nibbles values 16-31 (ggml's dequantize_row_iq4_nl)."""
  d = blk[:, :2].copy().view(np.float16)[:, 0].astype(np.float32); q = blk[:, 2:18]
  return d[:, None] * IQ4NL[np.concatenate([q & 15, q >> 4], 1)]


class Model:
  """The parts of one GGUF as a single tensor index. `meta` is part 1's metadata (the others carry only split.* keys)."""
  def __init__(self, path=DEFAULT):
    path = os.path.expanduser(path)
    paths = sorted(p for p in glob.glob(os.path.join(path, "*-0000?-of-0000?.gguf")) if not os.path.basename(p).startswith("mtp-")) \
        if os.path.isdir(path) else [path]
    assert paths, f"no GGUF parts in {path}"
    self.parts = [GGUF(p) for p in paths]; self.meta = self.parts[0].meta; a = "qwen4exp."
    assert self.meta["general.architecture"] == "qwen4exp", self.meta["general.architecture"]
    self.where = {name: g for g in self.parts for name in g.tensors}
    m = self.meta
    self.NL, self.H, self.NE, self.TOPK = m[a + "block_count"], m[a + "embedding_length"], m[a + "expert_count"], m[a + "expert_used_count"]
    self.FF, self.HC, self.LR = m[a + "expert_feed_forward_length"], m[a + "hyper_connection.count"], m[a + "hyper_connection.low_rank"]
    self.RECUR = [bool(v) for v in m.get(a + "attention.recurrent_layers", [False] * self.NL)]
    self.PLE_LAYERS = list(m.get(a + "ple.layers", [])); self.PLE_MULT = [int(v) for v in m.get(a + "ple.layer_multipliers", [])]
    self.PLE_OFF = [int(v) for v in m.get(a + "ple.head_offsets", [])]; self.PLE_VOC = [int(v) for v in m.get(a + "ple.head_vocab_sizes", [])]
    self.PLE_N, self.PLE_HPN = m.get(a + "ple.ngram_size", 0), m.get(a + "ple.heads_per_ngram", 0)
    self.PLE_EOS, self.PLE_DIM = m.get(a + "ple.eos_token_id", 0), m.get(a + "embedding_length_per_layer_input", 0)
    self._exp = {}
  def has(self, name): return name in self.where
  def raw(self, name): return self.where[name].raw(name)
  def f32(self, name):
    """Any non-expert tensor dequantised to float32 (shape reversed from the GGUF dims: [N, K] for a matrix)."""
    g = self.where[name]; kind = GR.GGML[g.tensors[name][1]][0]
    if kind == "IQ4_NL":
      kind, dims, raw = g.raw(name); return dequant_iq4_nl(np.asarray(raw).reshape(-1, 18)).reshape(list(reversed(dims)))
    return g.f32(name)
  def linear(self, name): return self.f32(name)
  # ---- the MoE
  def blocks(self, name):
    """A K-quant tensor's super-blocks [*outer, N, K / 256, bytes] (outer: the experts of a stacked tensor)."""
    kind, dims, raw = self.raw(name); bb = GR.GGML[self.where[name].tensors[name][1]][2]
    return kind, np.asarray(raw).reshape(*reversed(dims[1:]), dims[0] // 256, bb)
  def expert(self, l, e):
    """Expert e of layer l: (gate [FF, H], up [FF, H], down [H, FF]) float32; an LRU of the last 96."""
    key = (l, e)
    if key not in self._exp:
      out = []
      for t in ("gate", "up", "down"):
        name = f"blk.{l}.ffn_{t}_exps.weight"; g = self.where[name]; kind = GR.GGML[g.tensors[name][1]][0]
        if kind == "Q8_0":                                                  # (the MTP GGUF's experts)
          _, dims, raw = g.raw(name); K, N = dims[0], dims[1]; blk = np.asarray(raw).reshape(dims[2], N, K // 32, 34)[e]
          d = blk[:, :, :2].copy().view(np.float16)[..., 0].astype(np.float32); out.append((blk[:, :, 2:].copy().view(np.int8).astype(np.float32) * d[..., None]).reshape(N, K))
        else: kind, b = self.blocks(name); out.append(DEQ[kind](b[e].reshape(-1, b.shape[-1])).reshape(b.shape[1], -1))
      if len(self._exp) > 96: self._exp.pop(next(iter(self._exp)))
      self._exp[key] = tuple(out)
    return self._exp[key]
  # ---- the n-gram table
  def ple_prefetch(self, rows):
    """Ask the kernel for the table rows' pages at once (posix_fadvise WILLNEED: the reads go out in parallel, asynchronously) --
    the 11.5 GB table stays on disk, and a row read through the memory map would fault its page alone (QWEN4_PLE_PREFETCH=0: off)."""
    if os.environ.get("QWEN4_PLE_PREFETCH", "1") != "1" or not hasattr(os, "posix_fadvise"): return
    name = "per_layer_token_embd.weight"; g = self.where[name]
    if getattr(self, "_ple_fd", None) is None:
      self._ple_fd = os.open(g.path, os.O_RDONLY); dims = g.tensors[name][0]; self._ple_rb = dims[0] // 32 * 18; self._ple_base = g.data + g.tensors[name][2]
    for r in np.unique(np.asarray(rows, np.int64).ravel()): os.posix_fadvise(self._ple_fd, self._ple_base + int(r) * self._ple_rb, self._ple_rb, os.POSIX_FADV_WILLNEED)
  def ple_rows(self, rows):
    """Rows of per_layer_token_embd, dequantised: float32 [len(rows), PLE_DIM]."""
    self.ple_prefetch(rows); kind, dims, raw = self.raw("per_layer_token_embd.weight"); assert kind == "IQ4_NL", kind
    nb = dims[0] // 32; t = np.asarray(raw).reshape(-1, nb, 18)[np.asarray(rows, np.int64)]
    return dequant_iq4_nl(t.reshape(-1, 18)).reshape(len(rows), dims[0])
  # ---- outside the layers
  def embed(self, ids): return self.where["token_embd.weight"].q8_rows("token_embd.weight", list(ids))
  def lm_head(self, x):
    """Logits [n, V] from the Q8_0 head, dequantised in 16384-row chunks."""
    q, d = self.where["output.weight"].q8("output.weight"); out = np.empty((x.shape[0], q.shape[0]), np.float32)
    for i in range(0, q.shape[0], 16384):
      w = (q[i:i + 16384].astype(np.float32).reshape(-1, q.shape[1] // 32, 32) * d[i:i + 16384, :, None]).reshape(-1, q.shape[1])
      out[:, i:i + w.shape[0]] = x @ w.T
    return out
