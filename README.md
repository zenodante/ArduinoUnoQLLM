# ArduinoUnoQLLM — Dedicated Gemma 4 E2B CPU Inference Engine for Arduino UNO Q (4 GB)

A standalone, zero-dependency C++17 / Armv8-A NEON inference engine built specifically for **Google Gemma 4 E2B IT QAT Q4_0** on **Arduino UNO Q** (Qualcomm QRB2210, 4× Cortex-A53 @ 2.016 GHz, 4 GB LPDDR4X, 64-bit Debian).

No `llama.cpp`, no `ggml`, no Python runtime, no GPU/NPU/cloud — pure C++17 + hand-tuned Armv8-A NEON reading Google's official GGUF and optional MTP Assistant safetensors directly.

## Headline Benchmarks on Arduino UNO Q (4 GB)

Measured on real UNO Q hardware (4 threads, FP16 KV cache, `C=1024`, pinned official `gemma-4-E2B_q4_0-it.gguf`):

| Workload | Decode Speed | Median Latency | Speedup vs ~1.0 tok/s Baseline |
|---|---:|---:|---:|
| Single-step decode (fixed 128+32 replay, `v3`) | **3.641 tok/s** | 265.34 ms/tok | **3.64×** |
| **Gemma 4 Assistant MTP (`k=1`) · Chinese Q&A (review / unseen)** | **4.042 / 4.280 tok/s** | 305.4–320.2 ms/round | **4.04–4.28×** |
| **Gemma 4 Assistant MTP (`k=1`) · English Q&A (review / unseen)** | **4.859 / 4.688 tok/s** | 314.6–321.0 ms/round | **4.69–4.86×** |
| **Gemma 4 Assistant MTP (`k=1`) · C Code Gen (review / unseen)** | **4.930 / 5.266 tok/s** | 309.2–332.4 ms/round | **4.93–5.27×** |
| **Assistant Dynamic `k=1/2` (`--draft-k 2 --draft-min-gap 4.0`) · ZH / EN / CODE (unseen)** | **4.449 / 4.916 / 5.650 tok/s** | 310.5–336.0 ms/round | **4.45–5.65×** |
| Prompt-lookup speculative (`k=1`, repetitive text) | **4.617 tok/s** | 346.5 ms/round (`100%` acc) | **4.62×** |
| Prefill (128 / 512 tokens, L14-pruned chunked) | **20.60 / 20.36 tok/s** | 6.21 s / 25.15 s | — |

- **Memory**: `VmRSS ≈ 1.52–1.56 GiB`, **`MemAvailable ≈ 3.17 GiB`**, `0 B` swap growth across 5-minute continuous soak (`2.96 tok/s` sustained avg, `76.1 °C` peak vs `90 °C` throttle trip, locked at `2.016 GHz`).
- **Accuracy**:
  - Scalar FP32 35-layer forward vs independent Python/NumPy reference: `last_logits rel_l2 = 3.209e-6`.
  - L14 prefill pruning vs full forward (`len = 1..513`): `0.000e+00` bit-exact diff, **5.12×** faster at 512 tokens.
  - `NeonA8 + FP16 KV` vs exact `NeonFP32 + FP32 KV` (180 mixed ZH/EN positions): **`dPPL = +0.039%`**, **99.44%** top-1 agreement.
  - Assistant MTP (`draft_k=1/2`) & prompt-lookup greedy outputs are **100% token-for-token identical** to single-step decoding.

## Key Engineering Techniques

- **Hardware-guided layout selection**: Measured UNO Q's 4-core DRAM bandwidth (**7.454 GB/s** median, **8.820 GB/s** peak) and all 12 projection layouts via `bench/e2b_probe.cpp`, locking in compact 4-bit Q4 (`4/4`) + 8-bit unpacked `Q6<8>` LM head (`+96 MiB` net).
- **Cortex-A53 in-order NEON kernels (`v3`)** (`src/kernels/neon/`):
  - **64B-aligned `Q4Super8` super-panel layout (`q4_panels_v3.bin`, 576 B = 4 rows × 256 inputs)**: separates 64 B FP16 scales from eight 64B-aligned weight lines for 2× aligned `ldp q, q` loads per block, algebraic `sum8` unsigned-nibble unpack, and 16-bit `vpaddq_s16` reduction.
  - **K-tiled Down Projection (`kDownRowStrip=64`, `kDownKTile=1024`)**: shrinks `M=2` L1D activation footprint on 12288-dim layers from 30.72 KiB to **2.56 KiB** while keeping weights 100% linear and FP32 summation bit-exact, cutting `down_L15-34` by **25–30%** (`M=1: 56.9 → 39.9 ms`, `M=2: 63.1 → 46.2 ms`).
  - **Fused `M=2/3` PLE FP16 matvec & paired `M=2` KV attention**: scans the 26.25 MiB FP16 PLE matrix and shared FP16 KV cache once per round (`ple: 15.5 → 8.4 ms`, `attn_core: 14.5 → 10.9 ms`), plus 4-row interleaved `Q6<8>` LM head (**8.85 GB/s**, `48.7 ms`).
  - Contiguous interleaved `gate_up` FFN arena with fused vectorized `GELU_tanh` + dynamic per-32-element A8 quantization, and fused greedy argmax / top-64 sampling inside the LM head thread loop.
- **15-layer physical KV cache & Layer-14 prefill pruning** (`src/e2b/session.*`, `src/e2b/forward.*`):
  - Only 12 local sliding-window ring buffers (`512 + 32` staging) + 3 global linear buffers = **12.38 MiB** at `C=1024` (FP16).
  - Non-output prefill positions stop right after Layer-14 KV writes, cutting MACs by 76.85% with zero numerical difference.
- **Google Gemma 4 E2B Assistant MTP** (`src/e2b/assistant.*`):
  - Native zero-dependency safetensors loader + 4-layer 256-dim BF16 NEON path reusing target Layer 13/14 KV caches, with explicit prefetching and `--warm` arena residency (`8.5–11.3 ms/draft` on UNO Q).
  - Lossless 2,048-cluster × 128-row reordered BF16 output table (top-32 clusters = 2 MiB/step), zero-hurt `LookupDraft` (`ng >= 3`, `margin < 3.0`) hybrid rescue, and confidence-gated dynamic `k=1/2` (`--draft-k 2 --draft-min-gap 4.0`).
- **Clean C11 static library API** (`src/e2b/c_api.h`, `build/a53/libe2b.a`) with streaming UTF-8 callbacks.

## Quick Start

### 1. Build (Host & Cross-Compile for UNO Q Cortex-A53)

Requires `clang++` (host) and `zig` 0.13.0 (for static `aarch64-linux-musl -mcpu=cortex_a53` cross-compilation; override `ZIG=/path/to/zig` if needed):

```sh
make all          # builds build/host/* and build/a53/*
# Or individually:
make a53          # build/a53/{e2b_cli,e2b_inspect,mem_bw,libe2b.a}
```

### 2. Download Official Weights

```sh
# Target model: Google Gemma 4 E2B IT QAT Q4_0 GGUF (3.12 GiB)
curl -fL -C - -o gemma-4-E2B_q4_0-it.gguf \
  "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/675cff42a74c774d6cb76f76d8eacb49b48c9b93/gemma-4-E2B_q4_0-it.gguf"

# Optional MTP Assistant drafter (150 MiB BF16 safetensors)
curl -fL -C - -o gemma-4-E2B-assistant.safetensors \
  "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant/resolve/ebc7e1a211354561464cb82ed6d886792138dcb6/model.safetensors"
```

### 3. Run on Arduino UNO Q

```sh
# Single-step mode (first run creates read-only mmap sidecar caches; subsequent startups ~0.3 ms)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin \
  --q4-cache q4_panels_v3.bin \
  --threads 4 --kv fp16 --ctx 1024 --warm \
  --prompt "用一句中文解释什么是温度传感器。" --max-tokens 64

# With Google Gemma 4 Assistant MTP speculative decoding (~4.0-5.3 tok/s, exact greedy output)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin \
  --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors \
  --assistant-cache assistant_clusters.bin \
  --draft-k 1 --threads 4 --kv fp16 --ctx 1024 --warm \
  --prompt "Explain how an Arduino reads a temperature sensor in three sentences." --max-tokens 64

# Optional dynamic k=1/2 mode (uses M=3 only when both draft margins >= 4.0, up to 5.65 tok/s on code)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin \
  --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors \
  --assistant-cache assistant_clusters.bin \
  --draft-k 2 --draft-min-gap 4.0 --threads 4 --kv fp16 --ctx 1024 --warm \
  --prompt "Write a short C function to compute a moving average over an array of floats." --max-tokens 64
```

## Project Layout

- [PLAN.md](PLAN.md) — Architecture design, exact Gemma 4 E2B math spec, memory budgets, and M0–M4 milestones
- [docs/decode-speed.md](docs/decode-speed.md) — Decode bottleneck analysis, layout trade-offs, and speculative break-even model
- [docs/optimization-review.md](docs/optimization-review.md) — Review analysis of Q4 reduction, dynamic `k=1/2`, and Assistant Top-8 headroom
- [docs/benchmark-report.md](docs/benchmark-report.md) — Full UNO Q hardware measurements, `v3` FFN split, accuracy gates, and soak logs
- `src/e2b/` — GGUF reader (`model_view.*`), BPE tokenizer (`text.*`), KV session (`session.*`), forward & verify engine (`forward.*`), MTP assistant (`assistant.*`), C API (`c_api.*`)
- `src/kernels/{scalar,neon}/` — Exact scalar dequantizers & Cortex-A53 NEON kernels
- `src/cpu/thread_pool.hpp` — Persistent zero-allocation worker pool with main-thread participation
- `app/` — `e2b_cli.cpp`, `e2b_inspect.cpp`, `e2b_eval.cpp`
- `bench/` — `mem_bw.cpp`, `e2b_probe.cpp`, `compare.py`, and UNO Q `results/`
- `tests/` — Independent Python/NumPy references (`ref_gemma4_e2b.py`, `ref_assistant.py`) and pure C11 API test (`test_c_api.c`)
