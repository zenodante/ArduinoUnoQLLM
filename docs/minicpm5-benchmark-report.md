# MiniCPM5-2B Benchmark & Engineering Report (Arduino UNO Q 4 GB)

Hardware target: **Arduino UNO Q (4 GB)** — Qualcomm QRB2210, 4× ARM Cortex-A53 @ 2.016 GHz (ARMv8.0-A NEON, no dotprod/i8mm), 4 GB LPDDR4X (~8.8–9.1 GB/s peak streaming bandwidth), 64-bit Debian Linux.

Pinned model: **OpenBMB MiniCPM5-2B-Q4_K_M** (`MiniCPM5-2B-Q4_K_M.gguf`, `1,561,318,368 B`, SHA-256 `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`), 42 layers, `hidden=2048`, `ffn=6144`, `16 Q / 2 KV` (`head_dim=128`), `vocab=130,560`, `rope_theta=5,000,000`, `rms_norm_eps=1e-6`, mixed `Q4_K` (`253` tensors) + `Q6_K` (`43` tensors: `output.weight` + 21 layers of `attn_v`/`ffn_down`) + `F32` (`85` norms).

All raw UNO Q logs are archived under `bench/results/minicpm5/` (`unoq_threads_and_fixed.log`, `unoq_v3_*.log`, `unoq_abba_p0345.log`, `unoq_v4_abba_and_kv.log`, `unoq_v4_final.log`). Detailed kernel review and three experimental patches are in [minicpm5-optimization-review.md](minicpm5-optimization-review.md).

---

## 1. Optimization Progression (Controlled A/B/B/A on Real UNO Q Hardware)

All runs use `--threads 4 --pin --warm`, identical GGUF & mmap sidecar caches (`q4k_panels.bin` `941 MiB`, `q6k_panels.bin` `284 MiB`, `head_q6k8.bin` `275 MiB`; warm startup `pack=0.6 ms`, `warm=270 ms`, `VmRSS=1,615 MiB`, `2016 MHz` locked, `0` major page faults), and produce **100% bit-exact identical outputs**:

| Metric (UNO Q, `4T --pin`, `P=128`) | Baseline (`92302a0`) | + `03+04+05` Patches | **`v4` Final (Linear/Hybrid + QKV + B16)** | Total Gain vs Baseline |
|---|---:|---:|---:|---:|
| **`M=1` Decode (Same-pos Median, 20 iters)** | ~285 ms | 264.07 ms (`3.787 tok/s`) | **`216.63 ms` (`4.616 tok/s`)** | **+31.6%** (beats `250 ms` goal by `-33.4 ms`) |
| **`M=1` Decode (Fixed 128+32 Mean)** | 291.25 ms (`3.433 tok/s`) | 281.00 ms (`3.559 tok/s`) | **`226.32 ms` (`4.419 tok/s`)** | **+28.7%** (`-64.9 ms/tok`) |
| `ffn_gu` (`582.75 MiB`) | 124.87 ms (`4.89 GB/s`) | 120.51 ms (`5.06 GB/s`) | **`83.22 ms` (`7.34 GB/s`)** | **-33.4%** (`-41.7 ms`) |
| `down_q4k` (`145.69 MiB`) | 30.45 ms (`5.02 GB/s`) | 29.03 ms (`5.26 GB/s`) | **`22.65 ms` (`6.74 GB/s`)** | **-25.6%** (`-7.8 ms`) |
| `down_q6k` (`271.69 MiB`) | 39.25 ms (`7.26 GB/s`) | 37.57 ms (`7.58 GB/s`) | **`34.50 ms` (`8.26 GB/s`)** | **-12.1%** (`-4.8 ms`) |
| `attn_proj` (Fused QKV + O, `223.78 MiB`) | 50.30 ms (`4.67 GB/s`) | 46.42 ms (`5.05 GB/s`) | **`40.51 ms` (`5.79 GB/s`)** | **-19.5%** (`-9.8 ms`) |
| `lm_head` (`274.92 MiB`) | 31.83 ms (`9.06 GB/s`) | 31.50 ms (`9.15 GB/s`) | **`31.68 ms` (`9.10 GB/s`)** | Memory-bandwidth saturated |
| **Prefill (`128` tok TTFT)** | 26.89 s (`4.76 tok/s`) | 22.25 s (`5.75 tok/s`) | **`17.89 s` (`7.16 tok/s`)** | **+50.4%** (`-9.00 s`) |
| **Verify `M=2` Median** | 469.55–522.75 ms | 395.45 ms (`1.49×`) | **`348.46 ms` (`1.61×`, `5.740 tok/s` cap)** | **-26% to -33%** |
| **Verify `M=3` Median** | 709.07–713.34 ms | 586.86 ms (`2.22×`) | **`511.28 ms` (`2.36×`, `5.868 tok/s` cap)** | **-28%** |
| **Verify `M=4` Median** | 888.20–931.57 ms | 760.08 ms (`2.87×`) | **`633.65 ms` (`2.93×`, `6.313 tok/s` cap)** | **-29% to -32%** |

### What Delivered Each Speedup
1. **Review Patches `03 + 04 + 05`** (`docs/experiments/03-minicpm5-q4.patch`, `04-minicpm5-q6.patch`, `05-minicpm5-a8-align.patch`):
   - **16-bit deferred widening** (`reduce4_q4` two-level `ADDP` + final `SADDLP`, `reduce4_q6` one-level `ADDP` + `SADDLP`), eliminating ~40M `SADDLP` ops/token on Q4_K and 32/panel on Q6_K.
   - **Full `r = 0..3` unroll on `M=2`** (`#pragma clang loop unroll(full)`), removing 2 KiB/panel of stack spill load/store traffic (`216 → 142` insns/iter, cutting `M=2` verify by `-16%` and `M=2` prefill by `-17%`).
   - **16B-aligned `BlockA8K::q[32]` at offset 0**, eliminating cross-cacheline splits and enabling `LDP`.
2. **Sequential Gate/Up Stream (`ffn_gu: 120.5 → 83.2 ms`, `-37.3 ms`!)**:
   - Scanning all 8 panels of `pg[0..7]` contiguously before `pu[0..7]` turns each 32-row FFN block into one uninterrupted 75.8 KiB linear stream (zero 4.7 KiB backward jumps), jumping effective `ffn_gu` bandwidth from `5.06 GB/s` → **`7.34 GB/s`**.
3. **Hybrid Linear (`M <= 2`) / K-Tiled (`M >= 3`) Down Projection**:
   - MiniCPM5-2B's 6144-dim `BlockA8K[192]` activation is only `9.2 KiB` per token (`18.4 KiB` at `M=2`), fitting inside Cortex-A53's 32 KiB L1D cache. Linear scanning cuts `M=1` `down_q4k + down_q6k` by **`-12.4 ms`** (`69.7 → 57.2 ms`).
   - At `M=3/4`, activations reach `27.6–36.8 KiB` and overflow L1D, where K-tiling (`kSbPerTile=4`) saves **`-55 ms`** on `M=4` (`688.4 → 633.7 ms`). Using `if constexpr (M <= 2)` captures the hardware winner at every width.
4. **Single-Dispatch Fused `Q/K/V` (`attn_proj: 46.4 → 40.5 ms`)**:
   - Dispatches `Q`, `K`, and dynamic `Q4_K`/`Q6_K` `V` in one `ThreadPool::parallel_for` call, removing 84 barrier synchronizations per token.
5. **Layer-Major `B=16` Batched Prefill (`prefill: 5.75 → 7.16 tok/s`, `22.2 s → 17.9 s`)**:
   - Reads each 4-row weight strip once from DRAM into L1/L2 and executes 8 `M=2` pairs per strip, cutting prefill DRAM weight reads by **8×** while preserving bit-exact `M=2` summation order.
6. **Shared L1 KV Dequantization for Multi-Head Attention (`4K`: `+61%`, `32K`: `+30%`)**:
   - Dequantizes each `FP16`/`Q8_0` `K[t]` and `V[t]` row once into a 512 B L1 buffer before applying across all 4–8 Q heads in the GQA group.

---

## 2. Accuracy & Correctness Verification (Host)

| Verification Gate | Result | Notes |
|---|---|---|
| `minicpm5_inspect` (381/381 tensors, Q4_K & Q6_K real-row dot) | **PASS** (`abs_err <= 1.28e-6`) | Verified on host & on UNO Q Cortex-A53 |
| 42-layer FP32 scalar vs independent Python/NumPy (`tests/minicpm5/ref_minicpm5.py`) | **PASS** (`max rel_l2 = 8.468e-6`) | `last_logits rel_l2 = 7.564e-6`, exact Top-1 (`19301`) |
| `NeonA8 + FP16 KV` vs FP32 Python/NumPy (`sum_x = scale * sum(q)` bias-cancelled) | **PASS** (`cos = 0.999173`) | `layer0_q_rope rel_l2 = 2.834e-3` (`cos = 0.999996`), exact Top-1 |
| `03+04+05` & `v4` vs baseline `92302a0` | **PASS** (100% bit-exact) | Identical outputs across all prompts & `M=1..4` |
| Auto FP16→`Q8_0` threshold + speculative rollback (`safe_spec_max_m`) | **PASS** (100% bit-exact) | Never promotes early on rejected drafts; restores exact `last_greedy_id` |
| Unified CLI & C11 API (`generate_from_prompt`, `tests/minicpm5/test_c_api.c`) | **PASS** | C API shares `spec_lookup` + matching KV prefix reuse |

---

## 3. Real-Prompt Performance, Prompt-Lookup & Flash KV Cache (`v4`, UNO Q `4T --pin`)

| Workload | Prompt / Gen | TTFT | Decode Speed | Visible Output Speed | RSS | Temp |
|---|---:|---:|---:|---:|---:|---:|
| Chinese Q&A (`thinking=off`, `M=1`) | 28 / 64 tok (123 chars) | **3.90 s** | **4.265 tok/s** | **8.3 chars/s** | 1,616 MiB | 70.4 °C |
| English Q&A (`thinking=off`, `M=1`) | 30 / 64 tok (335 chars) | **4.23 s** | **4.233 tok/s** | **22.5 chars/s** | 1,616 MiB | 70.4 °C |
| C Code Gen (`thinking=off`, `M=1`) | 23 / 64 tok (136 chars) | **3.29 s** | **4.335 tok/s** | **9.4 chars/s** | 1,615 MiB | 73.9 °C |
| Compact JSON (`thinking=off`, `M=1`) | 37 / 40 tok (97 chars) | **5.36 s** | **4.091 tok/s** | **10.2 chars/s** | 1,615 MiB | 73.3 °C |
| Prompt-Lookup `--spec-lookup 0` (repetitive) | 40 / 48 tok | 5.64 s | 4.495 tok/s | 11.7 chars/s | 1,614 MiB | 74.5 °C |
| **Prompt-Lookup `--spec-lookup 2` (100% acc)** | 40 / 48 tok | 5.68 s | **5.596 tok/s** (**+24.5%**) | **14.5 chars/s** | 1,614 MiB | 73.3 °C |
| **Prompt-Lookup `--spec-lookup 3` (96.7% acc)** | 40 / 48 tok | 5.56 s | **5.708 tok/s** (**+27.0%**) | **14.8 chars/s** | 1,614 MiB | 72.9 °C |
| **Flash KV Cold** (79-tok sys+user) | 79 / 22 tok | 11.16 s | 4.301 tok/s | 13.7 chars/s | 1,616 MiB | 73.6 °C |
| **Flash KV Exact Warm Hit** (79/79 tok) | 79 / 22 tok | **5.5 ms** (**2,030×**) | 4.041 tok/s | 12.9 chars/s | 1,614 MiB | 74.8 °C |
| **Flash KV Partial Prefix Hit** (61/77 tok, new Q) | 77 / 13 tok | **2.31 s** (**4.8×**) | 4.031 tok/s | 9.7 chars/s | 1,613 MiB | 73.3 °C |

---

## 4. `M=2/3/4` Verify Ratios & DSpark Break-Even Update (`v4`, UNO Q `4T --pin`)

Measured from identical KV start (`P=128`, 20 iterations each, median latency):

| Batch Size `M` | Median / Call | P95 / Call | Ratio vs `M=1` | Max Speed (100% accept, 0 draft cost) | Break-Even Avg New Tokens `L` (vs `4.616 tok/s`) |
|---|---:|---:|---:|---:|---:|
| `M=1` | **216.63 ms** | 337.35 ms | 1.00× | 4.616 tok/s | 1.00 |
| `M=2` | **348.46 ms** | 465.63 ms | **1.61×** | **5.740 tok/s** | `> 1.61` |
| `M=3` | **511.28 ms** | 633.78 ms | **2.36×** | **5.868 tok/s** | `> 2.36` |
| `M=4` | **633.65 ms** | 749.29 ms | **2.93×** | **6.313 tok/s** | `> 2.93` |

**DSpark (`openbmb/MiniCPM5-2B-DSpark`) Assessment**:
- Per the official OpenBMB model card, `MiniCPM5-2B-DSpark` has **323,776,001 parameters** across **5 layers** generating **7 draft tokens per forward pass** (not 600M linear per-token).
- With `v4` pushing `M=4` median down to `633.65 ms` (`6.313 tok/s` ceiling), reaching a sustained `>= 5.0 tok/s` on open-ended prompts requires measuring actual `M=5..8` verify latency and DSpark's single-block draft latency + acceptance prefix length on UNO Q before integrating it into the default path. For repetitive/structured/code tasks, zero-weight `--spec-lookup 2/3` already hits **5.60–5.71 tok/s** with zero extra RAM.

---

## 5. Long-Context KV Cache Sweep (`4K & 32K`, `v4` vs `v3` on 4 GB UNO Q)

| Context `L` | KV Mode | KV RAM | Total `VmRSS` | `v3` Decode | **`v4` Decode** | `v4` `attn_core` / tok | Gain |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | FP16 | 169.31 MiB | 1,700 MiB | 1.189 tok/s | **1.920 tok/s** (`520.9 ms`) | 242.64 ms | **+61.5%** |
| **4,096** | **`Q8_0`** | **95.24 MiB (-43.7%)** | **1,626 MiB** | 1.610 tok/s | **1.966 tok/s** (`508.8 ms`) | 243.23 ms | **+22.1%** |
| **32,768** | **`Q8_0`** | **756.74 MiB** | **2,287 MiB** | 0.357 tok/s | **0.463 tok/s** (`2162.0 ms`) | 1804.70 ms | **+29.7%** |

---

## 6. Head-to-Head on Arduino UNO Q: MiniCPM5-2B (`v4`) vs Gemma 4 E2B (`v3`)

| Metric | **MiniCPM5-2B-Q4_K_M (`v4`)** | **Gemma 4 E2B IT Q4_0 (`v3`)** |
|---|---|---|
| GGUF Disk Size | **1.45 GiB** (53% smaller) | 3.12 GiB (+150 MiB Assistant / +941 MiB mmproj) |
| Active Runtime `VmRSS` (`C=2K` / `1K`) | 1.58 GiB | 1.52–1.56 GiB |
| Single-Step Decode (`M=1`, 4T) | **4.419 tok/s mean / 4.616 tok/s med** (ZH `4.265`, CODE `4.335`) | 3.641 tok/s |
| Speculative Decode | **5.60–5.71 tok/s** (`--spec-lookup 2/3`, repetitive, 0 extra RAM) | **4.01–5.65 tok/s** (MTP Assistant `v3` dynamic `k=1/2`, open-ended) |
| Chinese Token Efficiency | **~1.92 chars/tok** (`8.3 chars/s` M=1) | ~1.5 chars/tok |
| Prefill (`128` tok) | 7.16 tok/s (`17.9 s`, 42 full layers, `B=16`) | **20.60 tok/s** (`6.21 s`, L14 prefill pruning) |
| Long Context `32K` (`Q8_0` KV) | 0.463 tok/s (`757 MiB` KV, 42 full layers) | **1.540 tok/s** (`114 MiB` KV, 12 local + 3 global layers) |
| Flash KV Warm TTFT | **5.5 ms** exact / **2.31 s** partial prefix | **1.8–27.7 ms** (`992–1,422×`) |
| Thinking Mode | Built-in (`--thinking`, off by default) | — |
| Local Vision Input | Text-only | Built-in ViT (`--mmproj`, 70–1120 soft tokens) |
