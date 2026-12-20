# Qwen4-35B-A3B on the NPU and the CPU

Qwen4-35B-A3B (ggml-org's Q4_K_M GGUF, nothing requantised) on the Radxa Orion O6N. The Zhouyi X2 NPU runs the prompt and part of
the head; a pool of six A720 cores (CPUs 6-11) runs the rest of a decode token: the 40 mixers (Gated DeltaNet and QSA), the
hyper-connections, the shared expert and most of the head from the GGUF's own Q8_0 / BF16 weights, and the routed experts from the
NPU's own packed weights, read in place through a cached CPU view of the NPU driver's weight buffers (no second copy). The output is
the reference's greedy tokens, except at near ties (see Limits). This example replaces the Qwen3.6-35B-A3B and Qwen3-30B-A3B examples
(now in [`../archive/`](../archive/)).

The model: 40 layers, 10 x (3 Gated DeltaNet + 1 QSA attention layer); 4 hyper-connection streams around every block; 256 experts,
top 8, plus a gated shared expert; QSA attends to 2048 positions picked by an indexer (blocks of 4 scored against pooled keys) plus
the recent tail; an n-gram embedding branch at layer 1 with an 11.5 GB table kept on disk.

## Speed (board o6n, 2026-12-05)

| | tok/s | how measured |
| --- | --- | --- |
| decode, short prompt | **9.6** | a code prompt, 79 new tokens, graphs warm (`--repeat 2`); 6.4-6.5 with the experts on the NPU |
| decode at 3378 tokens of context | **8.5** | 48 new tokens past the answer (`--ignore-eos`); 5.8 with the experts on the NPU |
| prefill, 3378 tokens | **38.5** | the needle prompt, chunked passes on the NPU, the graphs' layout conversions on the pool (30.9 with `QWEN4_PF_POOLCONV=0`; 6914 tokens: 29-30 before, not re-measured) |
| prefill, 46 tokens | 18.2 | 2.5 s (13.7 with `QWEN4_PF_POOLCONV=0`) |

Where a short-prompt token's ~104 ms goes (`QWEN4_PROF=1`): the DeltaNet mixers ~35 ms, the FFNs ~25 ms (40 layers: the router, 8
experts and the shared expert, ~0.64 ms a layer), the hyper-connections ~18 ms, the QSA mixers ~12 ms, the head ~11 ms, the n-gram
branch ~3 ms. The DeltaNet mixers and the FFNs run at the pool's ~34 GB/s on their bytes. Every part waits on the one before it; the
NPU works only in the head, beside the pool.

Memory: the NPU's packed layers 23 GB pinned (two window slots mapped a layer at a time; the pool reads the experts from the same
pages), the pool's records 2.35 GB (mixers 1.36, hyper-connections 0.52, head 0.34, shared experts 0.13), of the board's 30 GB.

## Running it

Requires Linux AArch64 (Orion O6N), the existing Zhouyi compiler/toolchain, GCC with `armv8.2-a+fp16+dotprod+i8mm`, Python 3.12+ with NumPy and tokenizers, and the project's driver with its matching `armchina_aipu.h` UAPI and WBUF/SLOT support. The stock boot driver is not this configuration. See the [public driver source](https://github.com/Reonarudo/sky1-zhouyi-v3-driver/tree/617f466) and the [main repository setup](../README.md).

From the repository root, initialize the public tinygrad submodule, then apply the local, reviewable cached mapping patch. It changes no kernel driver and is based on the public submodule pin (not a private commit).

```sh
git submodule update --init tinygrad
(cd tinygrad && git apply --check ../qwen4-35b-a3b/tinygrad-wbuf-cache.patch && git apply ../qwen4-35b-a3b/tinygrad-wbuf-cache.patch)
cd qwen4-35b-a3b
```

The example imports this checkout by default; set `TG` only if you have prepared an equivalent compatible checkout. Do not reapply the patch to an already patched checkout. Model and tokenizer revisions and their checksums are pinned by `download.sh`. No weights, board binaries or toolchain are bundled. On the O6N the packaged tree passed a fresh-binding smoke test on Linux 7.0.0-41-cix with the existing project driver build `FC3BDD31CEA521D05BD9546`. Plain and FastSpec CLI runs emitted the same IDs on one 36-token prompt, and the synthetic plain prefix check passed again. This used already packed weights; it does not retest the public driver build, a fresh full model pack, or the throughput measurements above. If bindings are not already generated, see the root README for `ZHOUYI_AIPU_HEADER` and `LIBCLANG_PATH`.

```sh
sh download.sh                                  # 32.9 GB of GGUF + 2.0 GB MTP head + tokenizer.json -> /mnt/ssd/models/qwen4-35b-a3b
python3 qwen4_pack.py --jobs 2                  # the NPU's per-layer streams -> /mnt/ssd/qwen4-npu (23 GB)
python3 qwen4_pack.py --head                    # the head's parts
python3 qwen4_pack.py --mtp /mnt/ssd/models/qwen4-35b-a3b/mtp-Qwen4-35B-A3B-Q8_0.gguf   # the MTP layer (only for speculative decoding)
python3 qwen4_pack.py --head4                   # the 4-bit draft head (the fast speculative path uses it when present; 318 MB, 13 s)
python3 qwen4_generate.py "Write a Python function that returns the sum of the squares of a list of numbers." --max-new 128
```

The experts on the pool need the NPU driver's cached weight-buffer view (`AIPU_WBUF_MMAP_CACHED`, the slim KMD's `slim/wbuf-cached`,
in `slim/v3-sky1` since 2026-12-05): an older driver refuses it, and the generator then logs so and runs the experts on the NPU.

The prompt goes through the chat template with thinking off. Run the generator on CPUs 0-1 (`taskset -c 0,1`): the pool takes CPUs
6-11 and stays off the A520 cores (2-5). The first start builds the pool's records from the GGUF (a few seconds) and captures the graphs; the
first generation is slower than later ones (`--repeat 2` shows both). `--tmax` sets the context (default 512, raised to fit the
prompt). `--ids 1,2,3` takes token ids instead of text, `--force` prints the top-5 log-probabilities of a teacher-forced sequence.

The tokenizer is Qwen3.5-9B's `tokenizer.json`: its vocabulary and merges equal the GGUF's (bar 243 padding entries), and it gives
llama.cpp's ids on all four gate prompts (10 373 tokens). `download.sh` puts it beside the GGUF; `QWEN4_TOK` names another directory.

| switch | default | |
| --- | --- | --- |
| `QWEN4_GGUF`, `QWEN4_NPU`, `QWEN4_TOK` | `/mnt/ssd/models/qwen4-35b-a3b`, `/mnt/ssd/qwen4-npu`, the GGUF's directory | the checkpoint, the packed cache, the tokenizer |
| `QWEN4_MIX_POOL` | 1 | the decode's mixers on the pool (the GGUF's Q8_0 projections as records; the DeltaNet rule and QSA's attention on the host). `0`: the NPU's mixer graphs |
| `QWEN4_MIX_QSA` | 1 | with `MIX_POOL`, the QSA layers' projections on the pool too (`0`: the NPU's) |
| `QWEN4_ATT_SPLIT` | 1 | QSA's decode attention split over rows (a job = a KV head x 64 positions, its 8 query heads at once); `0`: a job a query head |
| `QWEN4_PLE_PREFETCH` | 1 | the n-gram table's rows asked for all at once (`posix_fadvise`), the decode's before layer 0 runs; `0`: read as the memory map faults them |
| `QWEN4_GDN_FUSED` | 1 | a DeltaNet mixer's pool calls (in projection, a / b, conv, rule, norm, out) as one C call; `0`: from Python |
| `QWEN4_HC_FOLD` | 1 | a block's hyper-connection post folded into the next block's pre (one pool call, numpy's arithmetic) |
| `QWEN4_PLE16` | 1 | the decode's n-gram products from their fp16 weights (half the bytes of the fp32 copies, the same values) |
| `QWEN4_POOL_SPIN` | 2000000 | the pool's idle workers' yields before they nap (20 us at a time): long enough to stay awake across a token's Python gaps (20000: 8.2 tok/s) |
| `QWEN4_EXP_POOL` | 1 | the decode's whole FFN on the pool in one call: the router, the 8 experts read in place from the NPU's q4m streams (the weight buffers' cached view), the shared expert. `0`: the NPU's FFN graph |
| `QWEN4_SHX_POOL` | 1 | the shared expert on the pool (with `EXP_POOL=0`: while the NPU's FFN graph runs) |
| `QWEN4_HC_Q` | 1 | the hyper-connections from the GGUF's own Q8_0 / BF16 weights (`0`: fp16 copies) |
| `QWEN4_HEAD_SPLIT` | 0.37 | the NPU's share of the head's rows (an async graph); the pool takes the rest, the larger top-1 wins |
| `QWEN4_GU16` | 1 | the experts' gate and up as one 16-head launch |
| `QWEN4_PREFILL`, `QWEN4_ROWS`, `QWEN4_CHUNK` | `chunk`, 4, by the prompt's length | the prompt's path: chunked passes (the default), or rows passes of `ROWS` rows |
| `QWEN4_SPEC_FAST` | 1 (0 with `QWEN4_SPEC` or `QWEN4_PREFILL=rows`) | fast speculative decoding (`qwen4_spec.py`): one MTP draft a 2-row verify pass on the pool, exact greedy; ~1.5x the plain decode (see Speculative decoding). Plain decoding, with a note, without the MTP layer or the default flags; `0`: plain decoding. Its default for `QWEN4_RAW_RING` is 0 |
| `QWEN4_D4`, `QWEN4_D4_DIR`, `QWEN4_D4_GS` | `auto`, the NPU cache, 2018 | with `SPEC_FAST`, the 4-bit draft head when its pack is present (`1`: required, `0`: the Q8 draft head) (`qwen4_pack.py --head4`'s pack, sha-checked; its NPU share in 48-row groups): ~1.8 ms a token less |
| `QWEN4_SPEC` | 0 | the older speculative path: drafts a verify pass with the MTP layer (exact, but slower than plain: see Limits) |
| `QWEN4_GDN_HOST` | 0 | the DeltaNet rule on the pool with the NPU's projections (slower; kept for comparison) |
| `QWEN4_PF_POOLCONV` | `1` | the prefill graphs' layout conversions (rows -> the GEMM's A, C tiles -> rows, the expert slots' gather and weighted sum) on the CPU pool, bit-equal to the device kernels they replace; `0`: on the NPU (rms_a / unpack / rms_gather / moe_scatter) |
| `QWEN4_PROF` | unset | `1`: a per-part time profile after the run |

## Speculative decoding

The default decode (`QWEN4_SPEC_FAST=1`) drafts one token a pass with the MTP layer and verifies it with a 2-row pass on the CPU pool; the tokens
are plain greedy decoding's, token for token (a draft is only compared, never emitted). The pass's layer loop, the QSA host work and
the PLE layer run in C (`q4_spec.c`), each weight tile read once for both rows; the head scores both rows in one read; the MTP layer
runs on the pool and its prompt cache is filled in batches after the prefill. With `qwen4_pack.py --head4`'s pack present (`QWEN4_D4=auto`) the draft's head is a split 4-bit
head (the NPU's q4 GEMV with a top-2 tail, the pool's exact top-2, the candidates rescored on their Q8_0 rows).

```sh
python3 qwen4_generate.py "Explain how a hash map works." --max-new 256                     # fast + the 4-bit draft head (if packed)
QWEN4_SPEC_FAST=0 python3 qwen4_generate.py "Explain how a hash map works." --max-new 256   # plain decoding
```

Board, 2026-12-11 (historical pre-release gate, 4 rounds, median ms a token over 127 new tokens, ids equal plain in all 48 runs):

| prompt | tokens | plain | fast | fast + 4-bit draft head | tokens a pass |
| --- | --- | --- | --- | --- | --- |
| needle (code word in 3378 tokens) | 3378 | 109.5 | 72.9 | 71.2 (14.0 tok/s) | 1.81 |
| code reading | 5872 | 109.3 | 72.8 | 71.1 (14.1 tok/s) | 1.81 |
| explain | 51 | 103.5 | 70.0 | 68.2 (14.7 tok/s) | 1.76 |
| list | 44 | 103.5 | 65.1 | 63.4 (15.8 tok/s) | 1.90 |

Fast beat plain and the 4-bit head beat fast in every round (16/16 each). The MTP prompt warmup adds 1.7 s at 3378 tokens; the
4-bit head adds a 318 MB weight buffer. The path needs the default decoder's switches, the chunked prefill and the MTP layer.

## Checking it

Model-independent checks: `python3 qwen4_generate.py --help` and `python3 check/prefix_resume.py --self-test`. On the board, the layer reference gate is `python3 qwen4_npu.py`; llama.cpp is not a runtime dependency.

## Experimental shared-prefix resume (plain greedy)

This opt-in check compares a changed-suffix cache hit with two full prefills in the same resident model. The two
synthetic 286-token prompts share 190 tokens (two 95-row pieces). The check mutates the live state with the other
suffix before restoring the saved DeltaNet and n-gram state and the QSA key/value and indexer buffers. It compares
the first two emitted token IDs and the checked decoder arrays against both full runs. It is not called by the
generator and does not change any runtime defaults.

On the Orion O6N (2026-12-20, Qwen4-35B-A3B Q4_K_M, project `aipu` build `FC3BDD31CEA521D05BD9546`):

| Phase | Observed time |
| --- | ---: |
| Full recompute, before / after the hit | 7.39 / 7.44 s |
| Cache hit, including state restore | 2.98 s |
| One-time prefix prefill to create the cache entry | 4.90 s |
| Save the snapshot (77.5 MiB of arrays) | 6.8 ms |

Both paths emitted IDs `90,28`; all compared decoder arrays matched exactly. The roughly 2.5× result is time to
first token on this one warm cache hit, not a FastSpec result, a cache-miss measurement, or an end-to-end speedup on
real workloads. It excludes loading the model and creating the cache entry.

Run on the O6N with the weights packed as above, the verified project driver already loaded, and the NPU idle,
from the `qwen4-35b-a3b` directory. The script does not reload drivers or change board settings.

```sh
python3 check/prefix_resume.py --self-test       # offline; no model or device needed
flock -n "$HOME/npu.lock" taskset -c 0,1 timeout -k 8s 105s python3 -u check/prefix_resume.py
```

## Files

| file | |
| --- | --- |
| `qwen4_generate.py` | the decode: the per-layer NPU graphs, the pool's records, the head split, speculative decoding |
| `qwen4_prefill.py` | the prompt in chunked passes on the NPU (the DeltaNet states handed to the decode) |
| `q4_pool.c`, `q4_pool.py` | the CPU pool: Q8_0 / BF16 GEMVs on `smmla` records, the hyper-connections, the DeltaNet rule, QSA's indexer and attention, the head's argmax, the decode FFN (`ffn_q4m`: the NPU's q4m experts by `sdot`, in place) |
| `qwen4_npu.py`, `qwen4_kernels.py` | the NPU runtime and the model's kernels; `qwen4_npu.py` is also the layer gate |
| `qwen4_pack.py` | the GGUF -> the NPU's streams (`--head4`: the 4-bit draft head) |
| `qwen4_spec.py`, `q4_spec.c` | fast speculative decoding (`QWEN4_SPEC_FAST`): the 2-row verify pass, the MTP drafts, the 4-bit draft head; `q4_spec.c` is #included by `q4_pool.c` |
| `qwen4_ref.py`, `qwen4_weights.py` | the numpy reference and the GGUF reader |
| `download.sh` | the checkpoint, the MTP head and the tokenizer, checksummed |

Shared helper versions are isolated under [`_runtime/`](_runtime/), leaving the older examples unchanged.

## Limits

- **Greedy only.** Every path (the NPU's mixers, the pool's, a chunked prefill) sums in its own order, within ~2e-3 of the reference a
  layer; the tokens are the reference's except where its top two are within a few tenths of a logit. Prompt 1's eighth token is
  such a point (`7172` / `264` moved between paths during development); a check passes a difference only below a 0.5 margin.
- **The older speculative path is slower, and not token-exact** (`QWEN4_SPEC=2`; the default fast path replaces it. On gate2 its 64 tokens leave plain's at token 42 -- 13962 vs 1919, the same before and after the fast path's deploy, board 2026-12-13: 2.3 tokens a pass, measured 2.4 tok/s against 3.1 plain when the plain
  path was 3.1; 3.1 against 7.8 at 8.2 plain). A verify pass reads each row's 8 experts separately on the NPU (~45 ms a row plus ~120-150 ms fixed), so it does not
  pay until a multi-row MoE shares those reads.
- **Long contexts slow the decode**: QSA's attention and indexer grow with the context (9.6 tok/s short, 8.5 at 3.4k tokens, ~7.4 at
  6.9k measured over 6 tokens). The context is set by `--tmax`.
- **The n-gram table stays on disk** (11.5 GB): a cold start reads its rows from the SSD; keep it on fast storage.
- The board's memory is nearly full with the model loaded; another large process can push the pool's records or the table's pages
  out and slow the decode.
