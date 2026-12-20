"""Weight slots read from a pack cache: the layer streams' 2 MiB alignment (CHUNK), a file read into a mapped buffer with parallel
preads (read_into), and the per-layer view holder (W: the streams, their meta, the small tensors). Built for the
Qwen3.5 / 3.6 MoE generator, now archived; qwen4-35b-a3b uses them."""
import os, threading

CHUNK = 2 << 20


def read_into(path, mv, size, nt=8):
  """The file into the memoryview with nt parallel preads (the weight buffers are 2 MiB-aligned, written once)."""
  def part(lo, hi):
    with open(path, "rb", buffering=0) as f:
      while lo < hi: lo += os.preadv(f.fileno(), [mv[lo:min(hi, lo + (64 << 20))]], lo)
  bounds = [size * i // nt for i in range(nt + 1)]; th = [threading.Thread(target=part, args=(bounds[i], bounds[i + 1])) for i in range(nt)]
  for t in th: t.start()
  for t in th: t.join()


class W:
  def __init__(self, st, meta, sm): self.st, self.meta, self.sm = st, meta, sm
