# Source provenance

First public Qwen4 sample assembled in isolation. Root LICENSE and NOTICE from the public repository are retained. The tinygrad submodule stays at public `35d779018dc7bf4f4591c0f59ca2239593e1187d`; the small cached read-only mmap patch is supplied separately under tinygrad’s MIT notice. The existing public examples are unchanged. Files below are source only, carried from the prior Qwen4 work, with paths/readme/download URLs adjusted for this release. No weights, binary artifacts, private traces or credentials are bundled.

| Release path | Prior source path |
|---|---|
| `README.md` | `qwen4-35b-a3b/README.md` |
| `download.sh` | `qwen4-35b-a3b/download.sh` |
| `q4_pool.c` | `qwen4-35b-a3b/q4_pool.c` |
| `q4_pool.py` | `qwen4-35b-a3b/q4_pool.py` |
| `q4_spec.c` | `qwen4-35b-a3b/q4_spec.c` |
| `qwen4_generate.py` | `qwen4-35b-a3b/qwen4_generate.py` |
| `qwen4_kernels.py` | `qwen4-35b-a3b/qwen4_kernels.py` |
| `qwen4_npu.py` | `qwen4-35b-a3b/qwen4_npu.py` |
| `qwen4_pack.py` | `qwen4-35b-a3b/qwen4_pack.py` |
| `qwen4_prefill.py` | `qwen4-35b-a3b/qwen4_prefill.py` |
| `qwen4_ref.py` | `qwen4-35b-a3b/qwen4_ref.py` |
| `qwen4_spec.py` | `qwen4-35b-a3b/qwen4_spec.py` |
| `qwen4_weights.py` | `qwen4-35b-a3b/qwen4_weights.py` |
| `check/prefix_resume.py` | `qwen4-35b-a3b/check/prefix_resume.py` |
| `_runtime/qwen38_ref.py` | `qwen3.8-27b/qwen38_ref.py` |
| `_runtime/qwen38_kernels.py` | `qwen3.8-27b/qwen38_kernels.py` |
| `_runtime/qwen38_npu.py` | `qwen3.8-27b/qwen38_npu.py` |
| `_runtime/gdn_asm.py` | `qwen3.8-27b/gdn_asm.py` |
| `_runtime/attn_gqa.py` | `qwen3.8-27b/attn_gqa.py` |
| `_runtime/had_fast.py` | `qwen3.8-27b/had_fast.py` |
| `_runtime/had_asm.py` | `qwen3.8-27b/had_asm.py` |
| `_runtime/zy.py` | `qwen3.8-27b/zy.py` |
| `_runtime/ornith_weights.py` | `ornith-9b/ornith_weights.py` |
| `_runtime/gguf_read.py` | `ornith-9b/gguf_read.py` |
| `_runtime/qwen35moe_weights.py` | `archive/qwen35moe/qwen35moe_weights.py` |
| `_runtime/layer_kernels.py` | `npu-common/layer_kernels.py` |
| `_runtime/qdot_gemv.py` | `npu-common/qdot_gemv.py` |
| `_runtime/weight_slots.py` | `npu-common/weight_slots.py` |
| `_runtime/route.py` | `seqmix/route.py` |
| `_runtime/mamba2.py` | `seqmix/mamba2.py` |
