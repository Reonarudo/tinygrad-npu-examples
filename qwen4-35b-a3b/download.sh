#!/bin/sh
# Qwen4-35B-A3B Q4_K_M (ggml-org, 3 parts, 32.9 GB) + its MTP head (Q8_0, 2.0 GB) + the tokenizer (Qwen3.5-9B's tokenizer.json: the same
# vocabulary and merges as Qwen4's GGUF, and the same ids as llama.cpp's tokenizer on the gates' prompts). Resumable; checks SHA-256.
#   sh download.sh [DIR]      (DIR: $QWEN4_GGUF, else /mnt/ssd/models/qwen4-35b-a3b)
set -e
D=${1:-${QWEN4_GGUF:-/mnt/ssd/models/qwen4-35b-a3b}}; mkdir -p "$D"; cd "$D"
G=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e
T=https://huggingface.co/Qwen/Qwen3.5-9B/resolve/c202236235762e1c871ad0ccb60c8ee5ba337b9a
get() { curl -fsSL -C - --retry 5 -o "$2" "$1/$2" && echo "ok $2"; }
for f in Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf mtp-Qwen4-35B-A3B-Q8_0.gguf; do get $G $f; done
get $T tokenizer.json
sha256sum -c <<'SUMS'
3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c  Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634  Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7  Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
665a2bdff3350c3fece326cb27c93d181ef1a24eeaf7490cc07b9127714ab0e4  mtp-Qwen4-35B-A3B-Q8_0.gguf
5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42  tokenizer.json
SUMS
