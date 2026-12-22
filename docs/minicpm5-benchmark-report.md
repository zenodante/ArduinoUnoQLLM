# MiniCPM5-2B Benchmark & Engineering Report (Arduino UNO Q 4 GB)

Hardware target: **Arduino UNO Q (4 GB)** — Qualcomm QRB2210, 4× ARM Cortex-A53 @ 2.016 GHz (ARMv8.0-A NEON, no dotprod/i8mm), 4 GB LPDDR4X (~8.8–9.1 GB/s peak streaming bandwidth), 64-bit Debian Linux.

Pinned model: **OpenBMB MiniCPM5-2B-Q4_K_M** (`MiniCPM5-2B-Q4_K_M.gguf`, `1,561,318,368 B`, SHA-256 `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`), 42 layers, `hidden=2048`, `ffn=6144`, `16 Q / 2 KV` (`head_dim=128`), `vocab=130,560`, `rope_theta=5,000,000`, `rms_norm_eps=1e-6`, mixed `Q4_K` (`253` tensors) + `Q6_K` (`43` tensors: `output.weight` + 21 layers of `attn_v`/`ffn_down`) + `F32` (`85` norms).

**v5 averaged 4.728 tok/s across the four ordinary prompts** ([raw log](../bench/results/minicpm5/unoq_v5_final.log)), up **+11.4%** from v4 (`4.244 tok/s`) and **+36.7%** from v3 (`3.458 tok/s`). Continuous 128-step decode (`128+128`) averaged **4.682 tok/s (`213.59 ms/step`)**. Same-position `M=1` reached **201.15 ms median (`4.971 tok/s`) / 207.73 ms mean (`4.814 tok/s`)**, and repetitive `--spec-lookup 2` reached **6.171 tok/s** (`16.0 chars/s`). All 8/8 host state regression checks in [v4-check.cpp](experiments/v4-check.cpp) now pass (`failed=0`, `relative_L2 = 0.0000000`).

See the [raw board logs](../bench/results/minicpm5/), [original kernel review](minicpm5-optimization-review.md), [v4 review and reproduction instructions](minicpm5-v4-review.md) and [roadmap](../MINICPM5_PLAN.md).

## 1. Performance by Workload (`v3` → `v4` → `v5`, UNO Q `4T --pin --warm`)

All runs used four threads with verified CPU affinity (`sched_setaffinity` confirmed `ok=4/4`), warm weights, and the same official GGUF. Packed mmap caches occupy `941 MiB` (`q4k_panels.bin`), `284 MiB` (`q6k_panels.bin`), and `275 MiB` (`head_q6k8.bin`). Model loading and warming (`pack=0.6 ms`, `warm=322 ms`) are timed separately from prefill and decode.

| Measurement | v3 (`92302a0`) | v4 (`27fd85a`) | **v5 (current)** | Change (`v4 → v5`) |
|---|---:|---:|---:|---:|
| Four ordinary prompts, combined decode (`228` tok) | 3.458 tok/s | 4.244 tok/s | **4.728 tok/s** | **+11.4%** (`53.72 s → 48.23 s`) |
| Sum of TTFT on those four prompts | 25.48 s | 16.79 s | **16.03 s** | **−4.5%** |
| Continuous decode (`128+32` v3/v4; `128+128` v5) | 291.25 ms (`3.433`) | 226.32 ms (`4.419`) | **213.59 ms (`4.682 tok/s`)** | **+6.0%** (sustained 4× longer) |
| Prefill (`128` tokens, `chunk=16`) | 26.89 s (`4.76`) | 17.89 s (`7.16`) | **16.97 s (`7.54 tok/s`)** | **+5.3%** |
| Same position (`P=128`, 20 calls, `M=1` med / mean) | — | 216.63 ms med (`4.616`) | **201.15 ms med (`4.971`) / 207.73 ms mean (`4.814`)** | **−15.5 ms med**, P95 `337.4 → 254.7 ms` |
| Repetitive prompt (`--spec-lookup 2 / 3`) | — | 5.596 / 5.708 tok/s | **6.171 / 6.099 tok/s** | **+10.3% / +6.9%** (`> 6 tok/s`) |

The [v3](../bench/results/minicpm5/unoq_v3_real_prompts.log), [v4](../bench/results/minicpm5/unoq_v4_final.log), and [v5](../bench/results/minicpm5/unoq_v5_final.log) ordinary prompts are identical Chinese, English, C, and JSON prompts with thinking off (`228` decode tokens after excluding each first token).

### Continuous Single-Step Breakdown (`ms/token` mean)

All columns report arithmetic stage means across continuous decode runs (`128+32` for v3/03–05/v4; `128+128` sustained for v5 in [unoq_v5_final.log](../bench/results/minicpm5/unoq_v5_final.log#L12)):

| Stage (`ms/token` mean) | v3 (`92302a0`) | 03–05 | v4 (`27fd85a`) | **v5 (`128+128`)** | **v5 (`P=128` 20-call mean)** |
|---|---:|---:|---:|---:|---:|
| Gate + Up (`Q4_K`) | 124.87 | 120.51 | 83.22 | **80.25** | **79.28** |
| Down `Q4_K` | 30.45 | 29.45 | 22.65 | **21.02** | **20.55** |
| Down `Q6_K` | 39.25 | 38.57 | 34.93 | **33.25** | **33.94** |
| Attention Q/K/V/O projections | 50.30 | 46.57 | 40.51 | **34.05** | **33.72** |
| Attention core (`GQA-8`) | 14.07 | 13.54 | 12.85 | **10.72** | **7.95** |
| Output head (`Q6_K`) | 31.83 | 31.89 | 31.68 | **31.73** | **31.77** |
| **Total (incl. embed & sync)** | **291.25** | **281.00** | **226.32** | **213.59** | **207.73** |

### v5 Implementation Changes & Hardware Ablation Findings

1. **ThreadPool intra-token spin & verified pinning (`src/cpu/thread_pool.hpp`)**: Increased worker spin window before futex sleep (`4,000 → 160,000` spins, ~0.4–0.5 ms on Cortex-A53) and verified `sched_setaffinity` return status (`ok=4/4`). Eliminated intra-token futex wakeups across the 84 short per-layer barriers (`attn_core`: `12.85 → 7.95–10.72 ms`, `attn_proj`: `40.51 → 33.72–34.05 ms`, `P95` tail: `337.4 → 254.7 ms`). Slowest individual step diagnosis (`280–340 ms`, all 6 stages stretched proportionally, `+5,200..5,800` involuntary context switches across 80 calls) confirmed the occasional slow step is OS preemption on the 4 pinned cores rather than a single operator stall.
2. **Whole-strip `M=2` Q4_K + dedicated `M=1` QKV + inlined `M=1` Q4_K (`src/kernels/neon/minicpm5_kernels.cpp`)**:
   - Controlled UNO Q A/B/B/A ([unoq_v5_abba.log](../bench/results/minicpm5/unoq_v5_abba.log)) showed that whole-strip `noinline accum_q4k4_strip_m2` amortizes `d8–d15` prologue/epilogue saves once per strip (`M=2` median `348.5 → 318.6 ms`, `attn_proj` `63.1 → 49.6 ms`), whereas for `M=1` keeping `accum_q4k4_panel_m1` inlined with **no** software `PRFM PLDL1STRM` avoids line-fill contention (`ffn_gu` `86.0 → 79.3 ms`, `down_q4k` `22.8 → 20.6 ms`), and for `M=3/4` FFN Gate+Up keeping panel-level L1D reuse prevents double-streaming 4.7 KiB strips (`M=4` median `680.7 → 575.3 ms`).
3. **K-tiled `B=16` Prefill Down + tunable `--chunk-size 2/4/8/16`**: 4 strips × 2 panels × `B` tokens keeps prefill Down inside L1D (`chunk=4`: `6.41 tok/s`, `chunk=8`: `7.01 tok/s`, `chunk=16`: **`7.54–7.60 tok/s`**, up from `7.16 tok/s` in v4; 100% token-identical across all chunk sizes).
4. **Compact 6-bit `PackedQ6K6` (`848 B`, `-23.2%` size) — Hardware Negative Result ([unoq_v5_ablation.log](../bench/results/minicpm5/unoq_v5_ablation.log))**: Implemented lossless `PackedQ6K6` (`--compact-q6` V+Down saves `64 MiB` RSS; `--compact-head` LM head saves `65 MiB` RSS; bit-exact to `PackedQ6K8`). On UNO Q Cortex-A53, however, the narrow single-issue NEON pipe makes 6-bit bit-unpack (`ql` + `qh` shift/mask/or/sub) slower than the saved DRAM bytes: `down_q6k` regressed `34.53 → 51.13 ms` (**+16.6 ms**) and `lm_head` regressed `31.98 → 47.13 ms` (**+15.1 ms**). **`PackedQ6K8` therefore remains the default**; `--compact-q6` and `--compact-head` are retained strictly as opt-in low-RAM modes (`-130 MiB` RSS).
5. **Long-context attention (`L > 512`, Section 4C)**: Transposed scores to contiguous `scores[i][...]` (`32–64 B` per token, eliminating 1 KiB-strided 4-way L1D set conflicts on Cortex-A53), added stack-resident `local_tiles[2][8]` for multi-position `M=2/4` shared-KV passes, hoisted KV-precision branches, and vectorized softmax weights with 4-wide `neon_exp_f32` (bit-exact `M=1 == M=2..4`). Cut `4K Q8` decode by **−23%** (`508.8 → 392.2 ms`, **`2.550 tok/s`**) and `32K Q8` decode by **−16%** (`2,162.0 → 1,825.2 ms`, **`0.548 tok/s`**).

## 2. Accuracy & Correctness Verification (Host)

| Verification Gate | Result | Notes |
|---|---|---|
| `minicpm5_inspect` (381/381 tensors, Q4_K & Q6_K real-row dot) | **PASS** (`abs_err <= 1.28e-6`) | Verified on host & on UNO Q Cortex-A53 |
| 42-layer FP32 scalar vs independent Python/NumPy (`tests/minicpm5/ref_minicpm5.py`) | **PASS** (`max rel_l2 = 8.468e-6`) | `last_logits rel_l2 = 7.564e-6`, exact Top-1 (`19301`) |
| `NeonA8 + FP16 KV` vs FP32 Python/NumPy (`sum_x = scale * sum(q)` bias-cancelled) | **PASS** (`cos = 0.999173`) | `layer0_q_rope rel_l2 = 2.834e-3` (`cos = 0.999996`), exact Top-1 |
| Greedy output on the four logged short prompts | Matched visible text | The logs cover these examples only |
| [C11 smoke test](../tests/minicpm5/test_c_api.c) | PASS | Generation and cache save/load completed |

### State Consistency Fixes (Merged in `v5`)

[Candidate patch 06](experiments/06-minicpm5-v4-state.patch) plus RoPE ring expansion (`4 → 32` slots above `4096` for `B=16` chunks) were merged into `src/minicpm5/{forward,session}.*`. All **8 of 8** checks in [v4-check.cpp](experiments/v4-check.cpp) now pass (`failed=0`, `relative_L2 = 0.0000000`):

| Scenario | v4 (`27fd85a`) | **v5 (merged & verified)** |
|---|---|---|
| Context limits 46, 47 and 48 with a 40-token prompt (3 checks) | Lookup emitted 7/8/9 tokens vs 6/7/8 single-step | **PASS** — emitted 6/7/8 & KV 45/46/47 exact match |
| Append one token with `compute_logits=false`, then reuse all 9 tokens | Stale prediction 31260 vs cold 4350 | **PASS** — `exact=0`, recomputed 4350 |
| Auto threshold 16, rewind from 23 to 12 positions | Q8 instead of FP16 (`relative_L2 = 1.759%`) | **PASS** — `auto:fp16`, `relative_L2 = 0.0000000` |
| Restore 8 FP16 tokens from disk and extend to 23 | Early Q8 conversion (`relative_L2 = 1.701%`) | **PASS** — `auto:q8`, `relative_L2 = 0.0000000` |
| B16 vs single-step across promotion and lookup across promotion (2 checks) | Passed | **PASS** (`relative_L2 = 0.0000000`) |

## 3. Real-Prompt Performance, Prompt-Lookup & Flash KV Cache (`v5`, UNO Q `4T --pin --warm`)

| Workload | Prompt / Gen | TTFT | Decode Speed | Visible Output Speed | RSS | Temp |
|---|---:|---:|---:|---:|---:|---:|
| Chinese Q&A (`thinking=off`, `M=1`) | 28 / 64 tok (128 chars) | **3.75 s** | **4.701 tok/s** | **9.6 chars/s** | 1,616 MiB | 72.9 °C |
| English Q&A (`thinking=off`, `M=1`) | 30 / 64 tok (335 chars) | **4.01 s** | **4.721 tok/s** | **25.1 chars/s** | 1,616 MiB | 73.6 °C |
| C Code Gen (`thinking=off`, `M=1`) | 23 / 64 tok (136 chars) | **3.14 s** | **4.791 tok/s** | **10.3 chars/s** | 1,615 MiB | 75.2 °C |
| Compact JSON (`thinking=off`, `M=1`) | 37 / 40 tok (97 chars) | **5.12 s** | **4.681 tok/s** | **11.6 chars/s** | 1,615 MiB | 75.8 °C |
| **4-Prompt Combined (`228` decode tok)** | — | **16.03 s** sum | **4.728 tok/s** (**+11.4%** vs v4) | — | 1,616 MiB | 75.8 °C |
| Prompt-Lookup `--spec-lookup 0` (repetitive) | 40 / 48 tok | 5.26 s | **4.811 tok/s** | 12.5 chars/s | 1,614 MiB | 76.4 °C |
| **Prompt-Lookup `--spec-lookup 2` (100% acc)** | 40 / 48 tok | 5.32 s | **6.171 tok/s** (**+28.3%**) | **16.0 chars/s** | 1,614 MiB | 74.8 °C |
| **Prompt-Lookup `--spec-lookup 3` (96.7% acc)** | 40 / 48 tok | 5.24 s | **6.099 tok/s** (**+26.8%**) | **15.8 chars/s** | 1,614 MiB | 73.6 °C |
| **Flash KV Cold** (73-tok sys+user) | 73 / 25 tok | 9.68 s | 4.467 tok/s | 12.8 chars/s | 1,616 MiB | 72.0 °C |
| **Flash KV Exact Warm Hit** (73/73 tok) | 73 / 25 tok | **4.9 ms** (**1,976×**) | 4.318 tok/s | 12.4 chars/s | 1,614 MiB | 72.9 °C |
| **Flash KV Partial Prefix Hit** (57/73 tok, new Q) | 73 / 10 tok | **2.23 s** | 4.272 tok/s | 9.5 chars/s | 1,614 MiB | 73.9 °C |

---

## 4. `M=2/3/4` Verify Ratios & DSpark Break-Even Update (`v5`, UNO Q `4T --pin --warm`)

[Same-position verification](../bench/results/minicpm5/unoq_v5_final.log#L2) uses a 128-token prefix and 20 measured calls per width. The CLI now reports mean, median, P95, max, slowest-step breakdown, CPU pin count (`ok=4/4`), and context switches. Maximum rates assume 100% acceptance at zero draft cost.

| Batch Size `M` | Mean / Call | Median / Call | P95 / Call | Ratio vs `M=1` (med) | Max Speed (100% accept, 0 draft cost) | Break-Even Avg New Tokens `L` (vs `4.971 tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` | **207.73 ms** | **201.15 ms** | **254.67 ms** | 1.00× | **4.971 tok/s** | 1.00 |
| `M=2` | **330.66 ms** | **318.56 ms** | **387.75 ms** | **1.58×** | **6.278 tok/s** | `> 1.58` |
| `M=3` | **479.13 ms** | **459.02 ms** | **594.43 ms** | **2.28×** | **6.536 tok/s** | `> 2.28` |
| `M=4` | **603.32 ms** | **575.29 ms** | **715.97 ms** | **2.86×** | **6.953 tok/s** | `> 2.86` |

### Lookup policy and DSpark budget

Keep lookup off by default for ordinary chat (`--spec-lookup 0`). On the repeated-line board test, `k=2` reached **6.171 tok/s** (`+28.3%`, 26/26 accepted) and `k=3` reached **6.099 tok/s** (29/30 accepted). On ordinary chat, the eight-prompt host replay in [v4 review](minicpm5-v4-review.md) confirmed low acceptance (`32/81`), so lookup remains opt-in for repetitive/template workloads.

With `v5`'s **`M=4` median down to `575.29 ms`** (`-58.4 ms` vs v4's `633.65 ms`), an `M=4` DSpark round averaging `3.5` emitted tokens now has **`3.5 × 200 − 575.29 = 124.71 ms`** of draft + feature budget to sustain `5.0 tok/s` (nearly **2× wider** than v4's `66.35 ms` budget), and **`224.71 ms`** at full `4.0`-token acceptance.

## 5. Long-Context KV Cache Sweep (`4K & 32K`, `v5` vs `v4` on 4 GB UNO Q)

Measured via `--bench-kv` in [unoq_v5_kv_fixed.log](../bench/results/minicpm5/unoq_v5_kv_fixed.log) (`4T --pin --warm`):

| Context `L` | KV Mode | KV RAM | Total `VmRSS` | `v4` Decode (`M=1`) | **`v5` Decode (`M=1`)** | `v5` `attn_core` (`M=1`) | **`v5` `M=2` / `M=4` Verify** | `M=1` Gain vs `v4` |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| 4,096 | FP16 | 168.82 MiB | 1,699 MiB | 1.920 tok/s (`520.9 ms`) | **2.352 tok/s (`425.2 ms`)** | **203.91 ms** | 864.3 ms (`2.03×`) / 1,797.1 ms (`4.23×`) | **+22.5%** |
| **4,096** | **`Q8_0`** | **94.96 MiB (-43.7%)** | **1,625 MiB** | 1.966 tok/s (`508.8 ms`) | **2.550 tok/s (`392.2 ms`)** | **196.01 ms** | **716.0 ms (`1.83×`) / 1,413.5 ms (`3.60×`)** | **+29.7%** |
| **32,768** | **`Q8_0`** | **761.35 MiB** | **2,292 MiB** | 0.463 tok/s (`2,162.0 ms`) | **0.548 tok/s (`1,825.2 ms`)** | **1,583.46 ms** | **3,489.1 ms (`1.91×`) / 7,006.7 ms (`3.84×`)** | **+18.4%** |

---

At 4K, `Q8_0` now beats FP16 in **both** memory (`-43.7%` KV RAM) and speed (`2.550` vs `2.352 tok/s`), and shared-KV `M=2/4` achieves `1.83× / 3.60×` of `M=1` at 4K and `1.91× / 3.84×` at 32K (a 33% speedup over the initial un-transposed multi-position prototype).

## 6. MiniCPM5-2B (`v5`) and Gemma 4 E2B (`v3`) on Arduino UNO Q

The speculative workloads differ. Compare the two engines on shared prompts and report visible characters per second and completion time before ranking them.

| Metric | **MiniCPM5-2B-Q4_K_M (`v5`)** | **Gemma 4 E2B IT Q4_0 (`v3`)** |
|---|---|---|
| GGUF Disk Size | **1.45 GiB** (53% smaller) | 3.12 GiB (+150 MiB Assistant / +941 MiB mmproj) |
| Active Runtime `VmRSS` (`C=2K` / `1K`) | 1.58 GiB (`1.45 GiB` with `--compact-q6/head`) | 1.52–1.56 GiB |
| Single-Step Decode (`M=1`, 4T) | **4.728 tok/s** (4-prompt) / **4.682 tok/s** (`128+128` mean) / **4.971 tok/s** (med) | 3.641 tok/s |
| Speculative Decode | **6.10–6.17 tok/s** (`--spec-lookup 2/3`, repetitive, no extra weights) | **4.01–5.65 tok/s** (MTP Assistant `v3` dynamic `k=1/2`, open-ended) |
| Chinese Token Efficiency | **~1.92–2.00 chars/tok** (`9.6 chars/s` M=1) | ~1.5 chars/tok |
| Prefill (`128` tok) | **7.54 tok/s** (`16.97 s`, 42 full layers, `chunk=16`) | **20.60 tok/s** (`6.21 s`, L14 prefill pruning) |
| Long Context `32K` (`Q8_0` KV) | **0.548 tok/s** (`761 MiB` KV, 42 full layers) | **1.540 tok/s** (`114 MiB` KV, 12 local + 3 global layers) |
| Flash KV Warm TTFT | **4.9 ms** exact / **2.23 s** partial prefix | **1.8–27.7 ms** (`992–1,422×`) |
| Thinking Mode | Built-in (`--thinking`, off by default) | — |
| Local Vision Input | Text-only | Built-in ViT (`--mmproj`, 70–1120 soft tokens) |
