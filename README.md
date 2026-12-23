# ArduinoUnoQLLM — Dedicated CPU LLM Inference Engine for Arduino UNO Q (4 GB)

A standalone, zero-dependency C++17 / Armv8-A NEON inference suite built specifically for **Arduino UNO Q** (Qualcomm QRB2210, 4× Cortex-A53 @ 2.016 GHz, 4 GB LPDDR4X, 64-bit Debian), supporting three first-class native engines:

1. **Google Gemma 4 E2B IT QAT Q4_0** (`e2b_cli`, `libe2b.a`) — multimodal vision + MTP Assistant speculative decoding + 32K hybrid KV cache.
2. **OpenBMB MiniCPM5-2B-Q4_K_M** (`minicpm5_cli`, `libminicpm5.a`) — compact 1.45 GiB GGUF, 42-layer mixed `Q4_K`/`Q6_K` NEON engine, 130K Chinese/English BPE, optional `--thinking`, prompt-lookup speculative decode, Flash KV cache, and up to 32K `Q8_0` KV cache.
3. **Liquid AI LFM3-1.7B QAD Q4_0 / Q4_K_M** (`lfm3_cli`, `liblfm3.a`) — 1.00 GiB GGUF, 24-layer hybrid ShortConv (13) + Global GQA (6) + Sliding-256 GQA (5) engine reusing Gemma 4 `Q4_0`/`Q6_8` and MiniCPM5 `Q4_K`/`Q6_K`/`SiLU` NEON kernels with a hand-pipelined AArch64 NEON `BlockA8Pair` `Super8` decode kernel (`8.26 GB/s`) and a zero-spill Signed-W `M=8` `BlockA8x4` A53 prefill assembly kernel (`3.03 MACs/cycle/core`), reaching **7.05 tok/s** sustained 128-token decode (**7.037 tok/s** across 4 unseen chat prompts, **7.26 tok/s** median at `P=128`, **8.63 tok/s** on copy tasks with `--spec-lookup 3`), **15.84 / 15.71 tok/s** uncached prefill at `P=128/168` (`14.36 tok/s` at `P=2048` with dual-query GQA), **6.6–113.6×** multi-turn TTFT acceleration via `PrefixSnapshotCache`, `0.15 ms` mmap packed-weight reload, `LFM3KV02` persistent session cache, COW forking, and C11 API.

No `llama.cpp`, no `ggml`, no Python runtime, no GPU/NPU/cloud — pure C++17 + hand-tuned Armv8-A NEON reading official GGUF weights directly.

## Headline Benchmarks on Arduino UNO Q (4 GB)

### Google Gemma 4 E2B IT QAT Q4_0 (`e2b_cli`)

Measured on real UNO Q hardware (4 threads, FP16 KV cache, `C=1024`, pinned official `gemma-4-E2B_q4_0-it.gguf`):

| Workload | Decode Speed | Median Latency | Speedup vs ~1.0 tok/s Baseline |
|---|---:|---:|---:|
| Single-step decode (fixed 128+32 replay, `v3`) | **3.641 tok/s** | 265.34 ms/tok | **3.64×** |
| **Assistant Default (`v3` dynamic `k=1/2`, `gap=4.0`) · Chinese Q&A (review / unseen)** | **4.011 / 4.449 tok/s** | 307.6–310.5 ms/round | **4.01–4.45×** |
| **Assistant Default (`v3` dynamic `k=1/2`, `gap=4.0`) · English Q&A (review / unseen)** | **4.939 / 4.916 tok/s** | 315.5–319.5 ms/round | **4.92–4.94×** |
| **Assistant Default (`v3` dynamic `k=1/2`, `gap=4.0`) · C Code Gen (review / unseen)** | **5.053 / 5.650 tok/s** | 315.1–336.0 ms/round | **5.05–5.65×** |
| Assistant Fixed `k=1` (`--draft-k 1`, lowest P95 jitter) · ZH / EN / CODE (unseen) | **4.280 / 4.688 / 5.266 tok/s** | 315.6–332.4 ms/round | **4.28–5.27×** |
| Prompt-lookup speculative (`k=1`, repetitive text) | **4.617 tok/s** | 346.5 ms/round (`100%` acc) | **4.62×** |
| **Long-context 32K (`--ctx 32768`, default `--kv auto`, `kv_len=32,700`)** | **1.540 tok/s** | 633.35 ms/tok (`114.38 MiB` KV) | **+16–33% vs FP16 KV** |
| Prefill (128 / 512 tokens, L14-pruned chunked) | **20.60 / 20.36 tok/s** | 6.21 s / 25.15 s | — |
| **Flash KV Cache Load (`--kv-cache` / `--kv-load`, 598-tok prefix)** | **27.7 ms load** (`9.88 MiB`) | `39.4 s → 0.028 s` (**1,422×**) | **0.00 ms** prefill on exact hit |
| **Multimodal Vision (`--mmproj --image --vision-tokens 70 / 140 / 280`)** | **4.02 / 4.10 / 3.93 tok/s** decode | ViT `21.6 / 49.1 / 137.4 s` | **7.3 ms** flash KV reuse (**45×** TTFT, skips ViT) |

- **Memory**: `VmRSS ≈ 1.52–1.56 GiB` at `C=1024` (**`MemAvailable ≈ 3.17–3.27 GiB`**), and **`1.59 GiB` `VmRSS` / `3.08 GiB` `MemAvailable`** at full **32K context** (`--kv q8`, `114.38 MiB` KV vs `198.38 MiB` FP16), `0 B` swap growth across 5-minute continuous soak (`2.96 tok/s` sustained avg, `76.1 °C` peak vs `90 °C` throttle trip, locked at `2.016 GHz`).
- **Accuracy**:
  - Scalar FP32 35-layer forward vs independent Python/NumPy reference: `last_logits rel_l2 = 3.209e-6`.
  - L14 prefill pruning vs full forward (`len = 1..513`): `0.000e+00` bit-exact diff, **5.12×** faster at 512 tokens.
  - `e2b_eval` quality gate (180 mixed ZH/EN positions vs exact `NeonFP32 + FP32 KV`): `NeonFP32 + Q8_0 KV` **`dPPL = +0.438%`, `100.00%` (180/180)** top-1; `NeonA8 + FP16 KV` `dPPL = +1.429%`, `100.00%` (180/180) top-1; `NeonA8 + Q8_0 KV` **`dPPL = +1.310%`, `99.44%` (179/180)** top-1.
  - Assistant MTP (`draft_k=1/2`) & prompt-lookup greedy outputs are **100% token-for-token identical** (SHA-256 verified) to single-step decoding under both `--kv fp16` and `--kv q8`.

### OpenBMB MiniCPM5-2B-Q4_K_M (`minicpm5_cli`)

The [v6 board logs](bench/results/minicpm5/unoq_v6_final.log) use the official 1.45 GiB GGUF with `--threads 4 --warm` (default OS scheduling — omitting `--pin` avoids CPU 0 IRQ contention and outperforms `--pin` on every workload). Across the four ordinary prompts (`228` decode tokens after excluding each first token), **combined decode reached 4.939 tok/s** (`4.890 tok/s` with `--pin`), up **+4.5%** from v5 (`4.728 tok/s`), **+16.4%** from v4 (`4.244 tok/s`), and **+42.8%** from v3 (`3.458 tok/s`).

| Workload | Result (`v6`, `4T --warm`) | Measurement |
|---|---:|---|
| Chinese / English / C / JSON, thinking off | **4.990 / 4.927 / 4.941 / 4.875 tok/s** | Combined **4.939 tok/s** (`46.16 s`, `10.1–26.2 chars/s`), TTFT sum **15.13 s** (`4.890 tok/s` with `--pin`) |
| Continuous single-step decode (`128+128` sustained) | **4.788 tok/s** (`4.757` `--pin`) | Mean **208.87 ms/step**; `--trace-steps` median **200.96 ms** (113/128 steps ≤ 205 ms; 8 periodic ~3.1 s OS bursts > 240 ms) |
| Single step at a fixed position (`P=128`, 20 calls) | **5.064 tok/s** med / **4.911 tok/s** mean | Median **197.47 ms** (`197.03 ms` `--pin`), mean **203.63 ms**, P95 **214.32 ms** (`flt=+0/+0`) |
| Repeated line, lookup off / `k=2` / `k=3` | **4.938 / 6.312 / 6.488 tok/s** | `k=2`: 26/26 (100%), `k=3`: 29/30 (96.7%); **16.4–16.8 chars/s** |
| Prefill (`P=128`, `--chunk-size 16`) | **7.90 tok/s** | 128 tokens in **16.21 s** (`Q4-C` streaming layout + K-tiled Down) |
| Verification at `M=2 / 3 / 4` (`P=128`, 20 calls) | **304.1 / 441.3 / 560.7 ms/call** | Median (`1.54× / 2.23× / 2.84×` of `M=1`; max `6.58 / 6.80 / 7.13 tok/s`) |
| Flash KV reuse (`CPM5KV02`, `62-tok` sys+user) | **5.4 ms** exact / **4.5 ms** partial load | `62/62` restored (**1,438×** TTFT) / `37/59` prefix reuse for a new question |
| Long context `4K FP16 / 4K Q8 / 32K Q8` (varied KV) | **2.705 / 2.454 / 0.601 tok/s** | `4K FP16` **+15.0%**, `32K Q8` **+9.7%** vs v5 (`+29.8%` vs v4; `756 MiB` KV, reusable tile scratch) |

- **Correctness & KV cache safety (`CPM5KV02`)** — `make test-minicpm5` passes **20/20** host checks (`v4-check.cpp` 8/8, `tests/minicpm5/test_minicpm5.cpp` 11/11, `tests/minicpm5/test_c_api.c` PASS) plus **3/3** cross-version/threshold checks in [v5-cache-check.cpp](docs/experiments/v5-cache-check.cpp) (`failed=0`, `relative_L2 = 0.0000000`). `CPM5KV02` records backend, math version, KV policy, Auto threshold, and promotion position, rejecting incompatible caches cleanly before mutating session state; `verify_step` rejects unguarded cross-threshold calls.
- **Decode defaults** — Use `--threads 4 --warm` without `--pin` on UNO Q, keep `--spec-lookup 0` for ordinary chat (use `k=2` or `k=3` on repetitive text), and keep `PackedQ6K8` for speed. The packed Q4 sidecar format is `CPM5Q4K2` (`Q4-C` streaming 592 B sub-blocks + paired 80 B `BlockA8K2`, auto-rebuilt if an older `CPM5Q4K1` cache is found). Optional `--compact-q6` / `--compact-head` save ~129 MiB RAM at lower throughput; see the [MiniCPM5 benchmark report](docs/minicpm5-benchmark-report.md).

### Liquid AI LFM3-1.7B QAD Q4_0 (`lfm3_cli`)

On UNO Q, four threads (default unpinned OS scheduling avoids CPU 0 IRQ jitter, matching MiniCPM5) with the hand-pipelined `BlockA8Pair` `Super8` decode kernel (`pf=0`, K-tiled Down 1536, fused ShortConv, `q6_8` head) reach **7.05 tok/s** sustained 128-token Chinese decode (**7.037 tok/s** combined across 4 unseen chat prompts, **7.26 tok/s** median at `P=128`), while the zero-spill Signed-W `M=8` `BlockA8x4` A53 prefill assembly kernel (`B=16`, `K_sub=768`, dual-query global GQA, parallel norms) pushes uncached prefill to **15.84 / 15.71 tok/s** (`P=128 / 168`, 10-trial wall-clock ABBA=5; `16.02 / 15.99 tok/s` profiled, `max_logit_diff=0`). See the [v2 board log](bench/results/lfm3/unoq_v2_final.log), [prefill plan](docs/lfm3-prefill-plan.md), and [benchmark report](docs/lfm3-benchmark-report.md).

| Workload | Result (`4T`, `QAD-Q4_0`) | Measurement |
|---|---:|---|
| **Fixed-prefix single step (`P=128`, 10 repeats, `q6_8`)** | **7.26 tok/s** med / **7.22 tok/s** mean | **137.66 ms** med, **138.42 ms** mean, **141.75 ms** P95 (`ffn=77.9 / conv=17.2 / proj=8.1 / head=31.6 ms`, `diff=0`) |
| **Sustained Chinese decode (`P=39, D=128`, unpinned / `--pin`)** | **7.05 / 7.02 tok/s** | **141.87 / 142.43 ms/tok** (up **+11.6%** vs v1 `6.32 tok/s`) |
| **Unseen 4-prompt chat suite (ZH / EN / C / JSON, unpinned)** | **6.97 / 7.10 / 7.20 / 6.84 tok/s** | Combined **7.037 tok/s** (`238` tok in `33.82 s`, `142.11 ms/tok`) |
| Copy task (`P=88, D=63`) lookup off / `--spec-lookup 3` | **6.94 / 8.63 tok/s** | `144.01 → 115.94 ms/tok` (**+24.4%**, `45/45 = 100.0%` accepted, bit-exact) |
| Multi-position verify `M=2 / 3 / 4` (`P=128`, `q6k8`, 10 repeats) | **207.8 / 338.1 / 412.8 ms** | Median (`q6_8`: `208.8 / 342.4 / 472.6 ms`, all `diff=0`) |
| Long context decode `P=2048` (`FP16` vs `Q8_0` global / FP16 SWA) | **6.32 / 6.39 tok/s** med | `158.11 / 156.60 ms` (`M=2`: `242.8 / 241.7 ms`, `diff=0`, Q8 saves ~44% KV RAM) |
| **Uncached Prefill `P=39 / 88 / 128 / 168` (`B=16, M=8S a8x4`, wall ABBA=5)** | **14.93 / 15.78 / 15.84 / 15.71 tok/s** | **`2.61 / 5.58 / 8.08 / 10.69 s`** (**`-19.1%` to `-22.6%`** vs `B=8, M=2`; profiled `16.02 / 15.99 tok/s`, `max_logit_diff=0`) |
| **Long-context Prefill `P=2048` (`FP16 KV`, P4 dual-query GQA)** | **14.36 tok/s** (`142.65 s`) | **GQA `-29.5%`**, total **`-4.47%`** vs single-query (`-23.8%` vs P0 `187.15 s`, `max_logit_diff=0`) |
| **In-memory Multi-Boundary Prefix Cache (`PrefixSnapshotCache`)** | **6.6× / 17.9× / 113.6× TTFT** | `R=128+20`: `1.41 s`, `R=253+11`: `0.94 s`, `R=2040+16`: `1.25 s`, exact hit **`2.11 ms`** (`cont_diff=0`, `39.35 MiB` for 3 entries) |
| Mmap pack cache (`LFM3PK01`) + persistent KV (`LFM3KV02`, `P=168`) | **`pack=0.15 ms` / `kv-load=42.85 ms`** | Model load `~554–616 ms` + KV reload precede `ttft=0.01 ms`; strict policy/threshold validation |

- **Correctness & KV cache safety (`LFM3KV02`)** — All P0.1–P0.4 state issues from [docs/lfm3-v2-plan.md](docs/lfm3-v2-plan.md) are fixed and verified with **0 error** on both `QAD-Q4_0` and `Q4_K_M` on host ([host_v2_state_fixed.log](bench/results/lfm3/host_v2_state_fixed.log)) and real UNO Q hardware ([unoq_v2_final.log](bench/results/lfm3/unoq_v2_final.log)), plus permanent regressions (`6d`, `6g–6j`) in `make test-lfm3`. Keep `--spec-lookup 0` default for general chat (`V_M > 100·M` rules out external drafters for 10 tok/s today); enable `--spec-lookup 3` on copy/template tasks. See the [benchmark report](docs/lfm3-benchmark-report.md).

## Key Engineering Techniques

- **Hardware-guided layout selection**: Measured UNO Q's 4-core DRAM bandwidth (**7.454 GB/s** median, **8.820 GB/s** peak) and all 12 projection layouts via `bench/e2b_probe.cpp`, locking in compact 4-bit Q4 (`4/4`) + 8-bit unpacked `Q6<8>` LM head (`+96 MiB` net).
- **Cortex-A53 in-order NEON kernels (`v3`)** (`src/kernels/neon/`):
  - **64B-aligned `Q4Super8` super-panel layout (`q4_panels_v3.bin`, 576 B = 4 rows × 256 inputs)**: separates 64 B FP16 scales from eight 64B-aligned weight lines for 2× aligned `ldp q, q` loads per block, algebraic `sum8` unsigned-nibble unpack, and 16-bit `vpaddq_s16` reduction.
  - **K-tiled Down Projection (`kDownRowStrip=64`, `kDownKTile=1024`)**: shrinks `M=2` L1D activation footprint on 12288-dim layers from 30.72 KiB to **2.56 KiB** while keeping weights 100% linear and FP32 summation bit-exact, cutting `down_L15-34` by **25–30%** (`M=1: 56.9 → 39.9 ms`, `M=2: 63.1 → 46.2 ms`).
  - **Fused `M=2/3` PLE FP16 matvec & paired `M=2` KV attention**: scans the 26.25 MiB FP16 PLE matrix and shared FP16 KV cache once per round (`ple: 15.5 → 8.4 ms`, `attn_core: 14.5 → 10.9 ms`), plus 4-row interleaved `Q6<8>` LM head (**8.85 GB/s**, `48.7 ms`).
  - Contiguous interleaved `gate_up` FFN arena with fused vectorized `GELU_tanh` + dynamic per-32-element A8 quantization, and fused greedy argmax / top-64 sampling inside the LM head thread loop.
- **15-layer physical KV cache, GQA 8-head Flash-Decoding & `Q8_0` 8-bit KV (`--kv q8`)** (`src/e2b/session.*`, `src/e2b/forward.*`, `src/kernels/neon/`):
  - Only 12 local sliding-window ring buffers (`512 + 32` staging = constant `6.38 MiB`) + 3 global linear buffers = **12.38 MiB** at `C=1024` (FP16) or **114.38 MiB** at **`C=32,768` (`Q8_0`, `-42.3%` vs FP16 `198.38 MiB`)**.
  - **GQA 8-head fusion + Flash-Decoding**: all 8 Q heads share a single KV load per global layer (2-head register-fused path on local layers), reducing global KV traffic by **8×**; 4 threads split the sequence in deterministic 256-token online-softmax blocks using stack-only thread partials (zero heap churn, bit-exact `M=1 == M=2`).
  - **Dynamic context-length KV auto-switching (`--kv auto`, default; `--kv-q8-threshold 2048`)**: starts with FP16 global KV capped at `min(ctx, threshold)` (`18.38 MiB` total even when `--ctx 32768`, `3.080 tok/s` at 1K with exact FP16 accuracy), then seamlessly promotes global layers to `Q8_0` (`114.38 MiB`, one-time `~182 ms` at `pos=2048`, freeing the temporary 12 MiB FP16 buffers) once context crosses the threshold — with sequential boundary guarding so `k=0 / k=1 / dyn k=1/2` remain **100% SHA-256 bit-exact** across the live switch.
  - **Hybrid `Q8_0` precision**: global layers (L4, L9, L14) store symmetric per-32-element `int8_t` + FP32 scales and execute overflow-free ARMv8.0 `vmull_s8/vmlal_high_s8` `Q8 × K8` dot products, while the 12 constant-size local layers stay FP16 (`6.38 MiB`) for near-zero PPL drift. Compact RoPE tables precompute `<= 4096` positions with a 4-slot on-demand ring above `4096` (saving `42 MiB` at 32K).
  - Non-output prefill positions stop right after Layer-14 KV writes, cutting MACs by 76.85% with zero numerical difference.
- **Google Gemma 4 E2B Assistant MTP** (`src/e2b/assistant.*`):
  - Native zero-dependency safetensors loader + 4-layer 256-dim BF16 NEON path reusing target Layer 13/14 KV caches, with explicit prefetching and `--warm` arena residency (`8.5–11.3 ms/draft` on UNO Q).
  - Lossless 2,048-cluster × 128-row reordered BF16 output table (top-32 clusters = 2 MiB/step), zero-hurt `LookupDraft` (`ng >= 3`, `margin < 3.0`) hybrid rescue, and confidence-gated dynamic `k=1/2` (`--draft-k 2 --draft-min-gap 4.0`).
- **Flash KV cache & session swap (`--kv-cache`, `--kv-load`, `--kv-save`, C11 `e2b_session_{save,load}_kv`)** (`src/e2b/session.*`):
  - Checksummed atomic binary format (`E2BKV001`, 64-bit model fingerprint + fast word-level payload hash) serializing only the live `[0..pos)` global KV and logical chronological local sliding window (works across different `--ctx`/`--chunk` settings and converts seamlessly between FP16 and `Q8_0`).
  - Supports **0-token instant resume** (`last_x_norm[0]` + `last_greedy_id` restored for Assistant MTP too) on exact prompt hits (`1,786 ms → 1.8 ms`, **992× faster TTFT**) and **shared system/document prefix reuse** across different user questions (`598-tok` doc `39.4 s → 27.7 ms`, **1,422×** prefill load speedup, 100% SHA-256 bit-exact).
- **Native Gemma 4 E2B Vision Encoder (`--mmproj`, `--image`, `--vision-tokens <70|140|280|560|1120>`)** (`src/e2b/vision.*`, `third_party/stb_image.h`):
  - Zero-dependency local image decode (JPG/PNG/BMP/PPM/TGA via vendored public-domain `stb_image.h`) + separable antialiased bicubic aspect-ratio-preserving resize (`patch_size=16`, `pooling_kernel_size=3`, `48 px` alignment).
  - Read-only `mmap` of official `gemma-4-E2B-it-mmproj.gguf` touching only the ~290 MiB vision tensors (leaving the 584 MiB audio tensors unmapped, `vision_init ≈ 4.6–14 ms`, `MemAvailable ≈ 3.18 GiB`).
  - L1-tiled `4×4` NEON FP32 GEMM directly over BF16 weights (`Gemma4ClippableLinear`), 2D axial NEOX RoPE (`rope_theta=100`), memory-lean online-softmax FlashAttention (`<256 KiB` scratch even at `1120` soft tokens), `3×3` spatial average pooling, and multimodal PLE injection (`pad_token_id=0` token identity + projected visual embedding).
  - **Vision + Flash KV Cache integration**: probes image headers & content hashes (`<1 ms`) *before* running ViT, skipping the entire ViT encoder (`0 ms`) on cached multi-turn image queries (`59 s → 1.3 s` TTFT, **45×** speedup) while automatically invalidating on different images.
- **Clean C11 static library API** (`src/e2b/c_api.h`, `build/a53/libe2b.a`) with streaming UTF-8 callbacks, flash KV save/load swap, and `e2b_generate_chat_with_image`.

## Quick Start

### 1. Build (Host & Cross-Compile for UNO Q Cortex-A53)

Requires `clang++` (host) and `zig` 0.13.0 (for static `aarch64-linux-musl -mcpu=cortex_a53` cross-compilation; override `ZIG=/path/to/zig` if needed):

```sh
make all          # builds Gemma 4 E2B build/host/* and build/a53/*
make minicpm5     # builds MiniCPM5-2B build/host/* and build/a53/*
make lfm3         # builds LFM3-1.7B build/host/* and build/a53/*
make test-minicpm5 MODEL=/path/to/MiniCPM5-2B-Q4_K_M.gguf # runs v4-check, test_minicpm5, and C11 tests
make test-lfm3 MODEL=/path/to/LFM3-1.7B-QAD-Q4_0.gguf     # runs lfm3_inspect, test_lfm3, and C11 tests
# Or individually:
make a53          # build/a53/{e2b_cli,e2b_inspect,mem_bw,libe2b.a}
make minicpm5-a53 # build/a53/{minicpm5_cli,minicpm5_inspect,libminicpm5.a}
make lfm3-a53     # build/a53/{lfm3_cli,lfm3_inspect,lfm3_microbench,lfm3_prefill_bench,liblfm3.a}
```

### 2. Download Official Weights

```sh
# Target model: Google Gemma 4 E2B IT QAT Q4_0 GGUF (3.12 GiB)
curl -fL -C - -o gemma-4-E2B_q4_0-it.gguf \
  "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/675cff42a74c774d6cb76f76d8eacb49b48c9b93/gemma-4-E2B_q4_0-it.gguf"

# Optional MTP Assistant drafter (150 MiB BF16 safetensors)
curl -fL -C - -o gemma-4-E2B-assistant.safetensors \
  "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant/resolve/ebc7e1a211354561464cb82ed6d886792138dcb6/model.safetensors"

# Optional official multimodal projector (vision encoder, 941 MiB GGUF; only ~290 MiB vision pages are mmap'd)
curl -fL -C - -o gemma-4-E2B-it-mmproj.gguf \
  "https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/main/gemma-4-E2B-it-mmproj.gguf"

# OpenBMB MiniCPM5-2B Q4_K_M GGUF (1.45 GiB)
curl -fL -C - -o MiniCPM5-2B-Q4_K_M.gguf \
  "https://huggingface.co/openbmb/MiniCPM5-2B-GGUF/resolve/main/MiniCPM5-2B-Q4_K_M.gguf"

# Liquid AI LFM3-1.7B QAD Q4_0 GGUF (1.00 GiB, primary UNO Q target)
curl -fL -C - -o LFM3-1.7B-QAD-Q4_0.gguf \
  "https://huggingface.co/LiquidAI/LFM3-1.7B-QAD-GGUF/resolve/2bb0d228014796166a65d18f75f503289b8d47b4/LFM3-1.7B-QAD-Q4_0.gguf"
```

### 3. Run on Arduino UNO Q

```sh
# Single-step mode (first run creates read-only mmap sidecar caches; subsequent startups ~0.3 ms)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin \
  --q4-cache q4_panels_v3.bin \
  --threads 4 --kv fp16 --ctx 1024 --warm \
  --prompt "用一句中文解释什么是温度传感器。" --max-tokens 64

# Default fastest mode: Gemma 4 Assistant MTP with dynamic k=1/2 (gap=4.0, 4.0-5.65 tok/s, exact greedy output)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin \
  --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors \
  --assistant-cache assistant_clusters.bin \
  --threads 4 --kv fp16 --ctx 1024 --warm \
  --prompt "Explain how an Arduino reads a temperature sensor in three sentences." --max-tokens 64

# Optional fixed k=1 mode (lower P95 streaming jitter)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin \
  --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors \
  --assistant-cache assistant_clusters.bin \
  --draft-k 1 --threads 4 --kv fp16 --ctx 1024 --warm \
  --prompt "Write a short C function to compute a moving average over an array of floats." --max-tokens 64

# Long-context 32K mode with default --kv auto (18.38 MiB FP16 < 2048 tok; auto-promotes to 114.38 MiB Q8_0 >= 2048 tok, 1.540 tok/s @ 32K)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin \
  --q4-cache q4_panels_v3.bin \
  --threads 4 --ctx 32768 --warm \
  --prompt "Summarize the key architecture trade-offs of running Gemma 4 E2B at 32K context on Cortex-A53." --max-tokens 128

# Flash KV cache for repeated prompts (0-token instant resume on hit, SHA-256 bit-exact with Assistant)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors --assistant-cache assistant_clusters.bin \
  --kv-cache prompt.kv --threads 4 --ctx 4096 --warm \
  --prompt "Write a concise C function to parse an integer from a string without atoi." --max-tokens 64

# Pre-bake a long system/document KV prefix once, then query with different questions from flash (~28 ms load vs ~40 s prefill)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin --q4-cache q4_panels_v3.bin \
  --threads 4 --ctx 4096 --warm --system "<long document or system instructions>" \
  --max-tokens 0 --kv-save sys_doc.kv

./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --head-cache head_q6_8.bin --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors --assistant-cache assistant_clusters.bin \
  --threads 4 --ctx 4096 --warm --kv-load sys_doc.kv \
  --system "<long document or system instructions>" \
  --prompt "What CPU frequency does Arduino UNO Q run at?" --max-tokens 64

# Local image inference with selectable soft-token tier (70=fast edge | 140=balanced | 280=standard | 560/1120=OCR)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --mmproj gemma-4-E2B-it-mmproj.gguf \
  --head-cache head_q6_8.bin --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors --assistant-cache assistant_clusters.bin \
  --threads 4 --ctx 2048 --warm \
  --image photo.png --vision-tokens 70 \
  --prompt "What objects and text appear in this image?" --max-tokens 64

# Pre-bake an image to flash KV cache once, then ask multiple follow-up questions skipping ViT (~1.3 s TTFT)
./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --mmproj gemma-4-E2B-it-mmproj.gguf --head-cache head_q6_8.bin --q4-cache q4_panels_v3.bin \
  --threads 4 --ctx 2048 --warm --image photo.png --vision-tokens 140 --max-tokens 0 --kv-save photo.kv

./e2b_cli gemma-4-E2B_q4_0-it.gguf \
  --mmproj gemma-4-E2B-it-mmproj.gguf --head-cache head_q6_8.bin --q4-cache q4_panels_v3.bin \
  --assistant gemma-4-E2B-assistant.safetensors --assistant-cache assistant_clusters.bin \
  --threads 4 --ctx 2048 --warm --kv-load photo.kv --image photo.png --vision-tokens 140 \
  --prompt "What text is written at the bottom of the image?" --max-tokens 64

# MiniCPM5-2B on Arduino UNO Q. The first run builds packed weight caches (CPM5Q4K2 / PackedQ6K8).
# Omit --pin on UNO Q for best throughput and lower P95 latency (avoids CPU 0 IRQ contention).
./minicpm5_cli --model MiniCPM5-2B-Q4_K_M.gguf \
  --q4k-cache q4k_panels.bin --q6k-cache q6k_panels.bin --head-cache head_q6k8.bin \
  --threads 4 --warm \
  --prompt "请用中文简洁介绍一下 Arduino UNO Q 这块开发板的特点。" --max-tokens 64

# MiniCPM5-2B with Flash KV reuse (CPM5KV02). Try --spec-lookup 2 or 3 on repetitive text.
./minicpm5_cli --model MiniCPM5-2B-Q4_K_M.gguf \
  --q4k-cache q4k_panels.bin --q6k-cache q6k_panels.bin --head-cache head_q6k8.bin \
  --threads 4 --warm --kv-cache minicpm5_prompt.kv \
  --prompt "Write a concise C function to compute CRC32." --max-tokens 64

# Liquid AI LFM3-1.7B QAD Q4_0 on Arduino UNO Q (first run writes mmap LFM3PK01 sidecar; subsequent pack ~0.15 ms)
# Omit --pin on UNO Q for best sustained throughput (~7.05 tok/s) and lower IRQ jitter.
./lfm3_cli --model LFM3-1.7B-QAD-Q4_0.gguf \
  --pack-cache qad_q6_8.lfm3pk --threads 4 \
  --prompt "请用中文写一篇关于嵌入式人工智能和边缘计算的简短技术介绍，包含三个要点。" --max-tokens 128

# LFM3-1.7B with persistent LFM3KV02 prefix cache, official sampling (--sample), or copy-task lookup (--spec-lookup 3)
./lfm3_cli --model LFM3-1.7B-QAD-Q4_0.gguf \
  --pack-cache qad_q6_8.lfm3pk --threads 4 --sample --kv-save prompt.lfm3kv \
  --prompt "你好，请用一句话介绍自己。" --max-tokens 64
```

## Project Layout

- [PLAN.md](PLAN.md) — Architecture design, exact Gemma 4 E2B math spec, memory budgets, and M0–M4 milestones
- [MINICPM5_PLAN.md](MINICPM5_PLAN.md) — Architecture design, exact MiniCPM5-2B math spec, Q4_K/Q6_K layout plan, and milestones
- [LFM3_PLAN.md](LFM3_PLAN.md) — LFM3-1.7B CPU engine design, QAD-Q4_0 kernels, hybrid state management, and speculative decoding roadmap
- [docs/decode-speed.md](docs/decode-speed.md) — Decode bottleneck analysis, layout trade-offs, and speculative break-even model
- [docs/optimization-review.md](docs/optimization-review.md) — Review analysis of Q4 reduction, dynamic `k=1/2`, and Assistant Top-8 headroom
- [docs/minicpm5-v6-plan.md](docs/minicpm5-v6-plan.md) — v5 review, KV cache reproducer, Q4 experiments, and the 5 tok/s validation plan
- [docs/minicpm5-v4-review.md](docs/minicpm5-v4-review.md) — v4 performance analysis, cache and lookup regressions, patch 06 and host test instructions
- [docs/minicpm5-optimization-review.md](docs/minicpm5-optimization-review.md) — Earlier v3 kernel review and the rationale for patches 03–05 incorporated into v4
- [docs/benchmark-report.md](docs/benchmark-report.md) — Gemma 4 E2B UNO Q hardware measurements, `v3` FFN split, accuracy gates, and soak logs
- [docs/minicpm5-benchmark-report.md](docs/minicpm5-benchmark-report.md) — MiniCPM5-2B UNO Q hardware measurements, Cortex-A53 Q4_K/Q6_K tuning, 1K–32K KV sweep, and head-to-head comparison with Gemma 4 E2B
- [docs/lfm3-v2-plan.md](docs/lfm3-v2-plan.md) — LFM3 state checks, fixed-prefix verification benchmarks and next optimization steps
- [docs/lfm3-prefill-plan.md](docs/lfm3-prefill-plan.md) — LFM3-1.7B CPU Prefill optimization plan (P0–P6) and UNO Q implementation outcomes
- [docs/lfm3-benchmark-report.md](docs/lfm3-benchmark-report.md) — LFM3-1.7B host & UNO Q hardware measurements (**7.05–7.26 tok/s** single-step, **8.63 tok/s** copy-task lookup, **15.84 / 15.71 tok/s** uncached prefill, **14.36 tok/s** `P=2048` dual-query GQA, **6.6–113.6×** `PrefixSnapshotCache` TTFT), P0 state fixes, Cortex-A53 `BlockA8Pair` / `BlockA8x4` Signed-W `M=8` NEON kernels, `M=2..4` & `P=2048` benchmarks, and verification matrix
- `src/e2b/` — Gemma 4 E2B engine (`model_view.*`, `text.*`, `session.*`, `forward.*`, `assistant.*`, `vision.*`, `c_api.*`)
- `src/minicpm5/` — MiniCPM5-2B engine (`model_view.*`, `text.*`, `session.*`, `forward.*`, `c_api.*`)
- `src/lfm3/` — LFM3-1.7B hybrid engine (`model_view.*`, `text.*`, `session.*`, `forward.*`, `c_api.*`)
- `src/kernels/{scalar,neon}/` — Exact scalar dequantizers (`dequant.hpp`, `minicpm5_quant.hpp`, `lfm3_quant.hpp`), shared decoupled NEON panel headers (`q4_0_common.hpp`, `q4k_q6k_common.hpp`, `lfm3_prefill_a53.hpp`), and engine NEON kernels (`neon_kernels.*`, `minicpm5_kernels.*`, `lfm3_kernels.*`)
- `src/cpu/thread_pool.hpp` — Persistent zero-allocation worker pool with main-thread participation
- `app/` — `e2b_cli.cpp`, `e2b_inspect.cpp`, `e2b_eval.cpp`, `minicpm5_cli.cpp`, `minicpm5_inspect.cpp`, `lfm3_cli.cpp`, `lfm3_inspect.cpp`
- `bench/` — `mem_bw.cpp`, `e2b_probe.cpp`, `minicpm5_microbench.cpp`, `lfm3_microbench.cpp`, `lfm3_prefill_bench.cpp`, `compare.py`, and UNO Q `results/` (including `results/minicpm5/` and `results/lfm3/prefill/unoq/`)
- `tests/` — Independent Python/NumPy references (`ref_gemma4_e2b.py`, `ref_assistant.py`, `minicpm5/ref_minicpm5.py`, `lfm3/ref_lfm3.py`, `lfm3/test_tokenizer_ref.py`), C++ regression suites (`minicpm5/test_minicpm5.cpp`, `lfm3/test_lfm3.cpp`), and pure C11 API tests (`test_c_api.c`, `minicpm5/test_c_api.c`, `lfm3/test_c_api.c`)
