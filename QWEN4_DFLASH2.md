# Qwen4-35B-A3B + DFlash2 Lossless Optimization Guide

This fork of `ggml-org/llama.cpp` adds day-0 fixes and **100% lossless** speculative decoding optimizations for running **`Qwen4-35B-A3B`** (`UD-IQ4_XS` + `f16` KV cache) with **`RadixArk/Qwen4-35B-A3B-Dflash2`** on 24 GB GPUs.

## What's Included on Top of Upstream `master`

1. **`conversion/qwen4exp.py`** — Fixes `TypeError: super(type, obj)` when converting `RadixArk/Qwen4-35B-A3B-Dflash2` via `convert_hf_to_gguf.py` (`DFlashModel` delegates `set_vocab()` to `Qwen4ExpTextModel`).
2. **`src/models/qwen4exp.cpp`** — Taps `attn_mix.cur` for `Qwen4-35B-A3B` (`LLM_TYPE_35B_A3B`) instead of `hc_stream_mean(res_hc)` (which stays intact for 48-layer `Qwen3.8-Flash-Next` DFlash1 drafters per `#30927`). This lifts DFlash2 acceptance from ~18% to **55–73%** (`AL = 4.9–5.7` on coding & math, matching RadixArk's official SGLang benchmarks).
3. **`src/models/dflash2.cpp`** — Skips unused anchor slot `0` before `lm_head`, `ggml_top_k`, and `selector_hidden` (bit-exact identical output, saving `1/(n_draft + 1)` of selector compute).
4. **`ggml/src/ggml-cuda/mmvf.cu`** — Keeps thin `F32` matrices (`rows <= 512`, e.g., MoE routers `[2048x256]` and shared-expert gates `[2048x1]`) on full-occupancy FP32 `MMVF` up to `batch = 8` on Ampere instead of 2-block TF32 `mmf` / `cuBLAS` (`~0.20 ms/round` faster + preserves true FP32 router precision).
5. **Upstream PR `#33586`** — GPU-side draft verification when backend sampling (`-bs`) is enabled.

---

## 1. Build

Adjust `CMAKE_CUDA_ARCHITECTURES` for your GPU (`86` for RTX 3090 / 3090 Ti, `89` for RTX 4090, `120` for RTX 5090):

```bash
cmake -B build -G Ninja \
  -DGGML_CUDA=ON \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_TYPE=Release

ninja -C build llama-server llama-quantize -j$(nproc)
```

> **CUDA 13 note:** Building with CUDA 13.x (CCCL ≥ 3.4.3) additionally enables `CUB DeviceTopK::MaxPairs` (`CUB_TOP_K_AVAILABLE`) in `ggml/src/ggml-cuda/top-k.cu`. CUDA 12.8 already uses the fast multi-row radix top-k kernel for `nrows > 1`.

---

## 2. Convert & Quantize `RadixArk/Qwen4-35B-A3B-Dflash2`

Download the DFlash2 draft weights plus the lightweight target tokenizer/config metadata from `Qwen/Qwen4-35B-A3B`:

```bash
mkdir -p dflash2/hf dflash2/target_meta models

hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir dflash2/hf

hf download Qwen/Qwen4-35B-A3B \
  config.json tokenizer_config.json chat_template.jinja \
  vocab.json merges.txt tokenizer.json \
  "tokenizer-compat/*" \
  --local-dir dflash2/target_meta
```

Convert to BF16 GGUF and quantize the draft model to `Q4_0` (223 MB — leaves room for full `128K` `f16` KV cache on 24 GB VRAM) or export `Q8_0` directly (412 MB):

```bash
# Option A (Recommended for 24 GB + 128K f16 KV): BF16 -> Q4_0
python convert_hf_to_gguf.py dflash2/hf \
  --draft-target dflash2/target_meta \
  --outtype bf16 \
  --outfile models/Qwen4-35B-A3B-Dflash2-BF16.gguf

./build/bin/llama-quantize \
  models/Qwen4-35B-A3B-Dflash2-BF16.gguf \
  models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf \
  Q4_0

rm models/Qwen4-35B-A3B-Dflash2-BF16.gguf

# Option B (Higher VRAM / <= 96K ctx): Direct Q8_0 export
python convert_hf_to_gguf.py dflash2/hf \
  --draft-target dflash2/target_meta \
  --outtype q8_0 \
  --outfile models/Qwen4-35B-A3B-Dflash2-Q8_0.gguf
```

Download the lossless target GGUF (e.g. `unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ4_XS`):

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ4_XS/*" \
  --local-dir models/
```

---

## 3. Serve with `llama-server`

```bash
./build/bin/llama-server \
  -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -md models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf \
  --alias qwen4-35b-a3b \
  --host 0.0.0.0 --port 8080 \
  -ngl 99 --spec-draft-ngl 99 --lazy-mode auto \
  -c 131072 -ctk f16 -ctv f16 --parallel 1 \
  -t 1 -tb 24 --poll 100 -bs \
  --spec-type draft-dflash2 --spec-draft-n-max 5 \
  --jinja -fa on --metrics \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

### Tuning Notes
- **`--spec-draft-n-max 5`**: Best overall sweet spot across mixed coding, math, and chat (`238.5 tok/s` greedy avg, `213.8 tok/s` at `T=1.0`, peaking at `300–332 tok/s`). Use `n=3` or `n=4` if your workload is mostly short JSON tool-calling; use `n=7` for maximum peak speed on long structured code/math (`331–358 tok/s`).
- **`-t 1 -tb 24 --poll 100 -bs`**: Minimizes decode spin/launch jitter (`-t 1 --poll 100`), keeps fast multi-threaded prompt prefill (`-tb 24`), and keeps draft verification on GPU (`-bs`).
- **Multi-GPU scaling**: Because `Qwen4-35B-A3B-UD-IQ4_XS` + `DFlash2-Q4_0` + `128K` `f16` KV fits in **~23.47 GB VRAM**, running one independent replica per 24 GB GPU behind a sticky load balancer avoids PCIe sync overhead and doubles aggregate throughput (`~600 tok/s` combined on 2× GPUs).

---

## 4. Verified Benchmarks & Hardware Disclosure

### Test Rig (Full Disclosure)
- **CPU / RAM**: AMD Ryzen Threadripper 3960X (24C/48T), 64 GB DDR4
- **GPUs**:
  - `gpu0`: RTX 3090 24 GB (420W stock power limit, stock clocks)
  - `gpu1`: RTX 3090 Ti 24 GB (450W stock power limit, stock clocks)
  - Both GA102 cards running [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (gives a large boost to prompt prefill throughput and a modest boost to decode)
- **Target**: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, `f16` KV cache, `-c 131072`, 100% lossless)
- **Draft**: `RadixArk/Qwen4-35B-A3B-Dflash2` quantized to `Q4_0` (`--spec-draft-n-max 5`)
- **VRAM Usage**: `23,466 / 24,576 MiB` (RTX 3090), `23,472 / 24,564 MiB` (RTX 3090 Ti)

### Results

| Workload | RTX 3090 (`gpu0`) | RTX 3090 Ti (`gpu1`) | Combined / Notes |
|---|---:|---:|---|
| **Baseline (`--spec-type none`, 1× GPU)** | ~123 tok/s | 133.4 tok/s | Reference single-token decode |
| **8-Prompt Suite (`T=0.0`, 3,726 tok, 128K ctx)** | — | **238.53 tok/s avg** | HumanEval `298`, GSM8K `332`, Math `315`, TS API `252` |
| **8-Prompt Suite (`T=1.0`, 3,730 tok, 128K ctx)** | — | **213.80 tok/s avg** | HumanEval `260`, GSM8K `311`, Math `301`, TS API `212` |
| **2× Concurrent Code (`T=0.0`, 512 tok each)** | **295.47 tok/s** (`AL=4.70`) | **300.32 tok/s** (`AL=4.45`) | **595.79 tok/s combined** (1,024 tok in 2.06s wall) |
| **OpenCode CLI Single (7.1K prompt, `T=1.0`)** | **203.92 tok/s** | idle | `3,683 tok/s` prefill, 603 tok in 2.96s decode |
| **OpenCode CLI 2× Concurrent (Tools + Rust)** | **170.29 tok/s** | **159.71 tok/s** | **330.00 tok/s decode** (`99.2%` / `66.4%` KV cache hits) |
