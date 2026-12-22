# MiniCPM5-2B Benchmark & Engineering Report (Arduino UNO Q 4 GB)

Hardware target: **Arduino UNO Q (4 GB)** — Qualcomm QRB2210, 4× ARM Cortex-A53 @ 2.016 GHz (ARMv8.0-A NEON, no dotprod/i8mm), 4 GB LPDDR4X (~8.8–9.1 GB/s peak streaming bandwidth), 64-bit Debian Linux.

Pinned model: **OpenBMB MiniCPM5-2B-Q4_K_M** (`MiniCPM5-2B-Q4_K_M.gguf`, `1,561,318,368 B`, SHA-256 `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`), 42 layers, `hidden=2048`, `ffn=6144`, `16 Q / 2 KV` (`head_dim=128`), `vocab=130,560`, `rope_theta=5,000,000`, `rms_norm_eps=1e-6`, mixed `Q4_K` (`253` tensors) + `Q6_K` (`43` tensors: `output.weight` + 21 layers of `attn_v`/`ffn_down`) + `F32` (`85` norms).

**v6 averaged 4.939 tok/s across the four ordinary prompts** with default 4-thread OS scheduling (`4.890 tok/s` with `--pin`, [raw log](../bench/results/minicpm5/unoq_v6_final.log)), up **+4.5%** from v5 (`4.728 tok/s`), **+16.4%** from v4 (`4.244 tok/s`), and **+42.8%** from v3 (`3.458 tok/s`). Same-position `M=1` crossed the 5.0 tok/s threshold at **197.47 ms median (`5.064 tok/s`) / 203.63 ms mean (`4.911 tok/s`) / 214.32 ms P95** (`197.03 ms` median with `--pin`). Continuous 128-step decode (`128+128`) averaged **4.788 tok/s (`208.87 ms/step`)** with a **200.96 ms median** (`113/128` steps ≤ 205 ms), prefill (`P=128, chunk=16`) reached **7.90 tok/s (`16.21 s`)**, repetitive `--spec-lookup 2 / 3` reached **6.312 / 6.488 tok/s**, and 32K `Q8_0` decode reached **0.601 tok/s** (**+9.7%** vs v5, **+29.8%** vs v4). All **23/23** host regression checks pass (`make test-minicpm5`: `v4-check.cpp` 8/8, `test_minicpm5.cpp` 11/11, `test_c_api.c` PASS; plus `v5-cache-check.cpp` 3/3 against `27fd85a`, `failed=0`, `relative_L2 = 0.0000000`).

See the [raw board logs](../bench/results/minicpm5/), [original kernel review](minicpm5-optimization-review.md), [v4 review](minicpm5-v4-review.md), [v6 plan and cache reproducer](minicpm5-v6-plan.md), and [roadmap](../MINICPM5_PLAN.md).

## 1. Performance by Workload (`v3` → `v4` → `v5` → `v6`, UNO Q `4T --warm`)

All runs use the same official GGUF and read-only mmap packed caches (`941 MiB` `q4k_panels.bin` [`CPM5Q4K2` in v6], `284 MiB` `q6k_panels.bin`, `275 MiB` `head_q6k8.bin`). Model open/pack/warm (`pack=0.6 ms`, `warm=282 ms`) are timed separately from prefill and decode. In v6 we report both default OS scheduling (no `--pin`, recommended on UNO Q because hardware IRQs concentrate on CPU 0) and `--pin` (`ok=4/4`, apples-to-apples vs v5).

| Measurement | v3 (`92302a0`) | v4 (`27fd85a`) | v5 (`4445be6`, `--pin`) | **v6 (`--pin`)** | **v6 (default, no `--pin`)** | Change (`v5 → v6`) |
|---|---:|---:|---:|---:|---:|---:|
| Four ordinary prompts, combined decode (`228` tok) | 3.458 tok/s | 4.244 tok/s | 4.728 tok/s (`48.23 s`) | **4.890 tok/s** (`46.62 s`) | **4.939 tok/s** (`46.16 s`) | **+3.4% (`--pin`) / +4.5% (no `--pin`)** |
| Sum of TTFT on those four prompts | 25.48 s | 16.79 s | 16.03 s | **15.21 s** | **15.13 s** | **−5.6%** |
| Continuous decode (`128+32` v3/v4; `128+128` v5/v6) | 291.25 ms (`3.433`) | 226.32 ms (`4.419`) | 213.59 ms (`4.682`) | **210.23 ms (`4.757`)** | **208.87 ms (`4.788 tok/s`)** | **−4.72 ms/tok (+2.3%)**; med **200.96 ms** |
| Prefill (`128` tokens, `chunk=16`) | 26.89 s (`4.76`) | 17.89 s (`7.16`) | 16.97 s (`7.54`) | **16.33 s (`7.84`)** | **16.21 s (`7.90 tok/s`)** | **+4.8%** |
| Same position (`P=128`, 20 calls, `M=1` med / mean / P95) | — | 216.63 ms med (`4.616`) | 201.15 / 207.73 / 254.67 ms | **197.03 / 211.14 / 334.42 ms** | **197.47 / 203.63 / 214.32 ms** | **Med `5.064 tok/s`**, P95 **−40.4 ms** |
| Repetitive prompt (`--spec-lookup 2 / 3`) | 4.312 / — | 5.596 / 5.708 tok/s | 6.171 / 6.099 tok/s | — | **6.312 / 6.488 tok/s** | **+2.3% / +6.4%** (`16.8 chars/s`) |

The [v3](../bench/results/minicpm5/unoq_v3_real_prompts.log), [v4](../bench/results/minicpm5/unoq_v4_final.log), [v5](../bench/results/minicpm5/unoq_v5_final.log), and [v6](../bench/results/minicpm5/unoq_v6_final.log) ordinary prompts are identical Chinese, English, C, and JSON prompts with thinking off (`228` decode tokens after excluding each first token).

### Continuous Single-Step Breakdown (`ms/token` mean)

All columns report arithmetic stage means across continuous decode runs (`128+32` for v3/03–05/v4; `128+128` sustained for v5/v6 in [unoq_v6_final.log](../bench/results/minicpm5/unoq_v6_final.log#L19-L24)). In v6, Q/K/V and O projections are timed separately (`qkv_ms` vs `o_proj_ms`).

| Stage (`ms/token` mean) | v3 (`92302a0`) | v4 (`27fd85a`) | v5 (`128+128`) | **v6 (`128+128`, no `--pin`)** | **v6 (`P=128`, 20-call mean)** |
|---|---:|---:|---:|---:|---:|
| Embed lookup (warm) | — | — | 0.02 | **0.02** | **0.01** |
| Gate + Up (`Q4_K` → `Q4-C`) | 124.87 | 83.22 | 80.25 | **78.45** | **77.91** |
| Down `Q4_K` (`Q4-C`) | 30.45 | 22.65 | 21.02 | **19.84** | **19.67** |
| Down `Q6_K` (`PackedQ6K8`) | 39.25 | 34.93 | 33.25 | **33.13** | **33.00** |
| Attention Q/K/V + O (`qkv` + `o_proj`) | 50.30 | 40.51 | 34.05 | **34.05** (`19.32 + 14.73`) | **33.29** (`18.80 + 14.49`) |
| Attention core (`GQA-8`) | 14.07 | 12.85 | 10.72 | **10.60** | **7.23** |
| Output head (`Q6_K`) | 31.83 | 31.68 | 31.73 | **31.55** | **32.02** |
| **Total (incl. sync & OS spikes)** | **291.25** | **226.32** | **213.59** | **208.87** (`med 200.96`) | **203.63** (`med 197.47`) |

---

## 2. v6 Isolated Experiments, Telemetry & Root-Cause Findings

### 2.1 Isolated Real-Weight `Q4_K` Microbenchmark (`bench/minicpm5_microbench.cpp`)

To isolate layout and instruction-scheduling effects without whole-model noise, [minicpm5_microbench.cpp](../bench/minicpm5_microbench.cpp) benchmarks real Layer 0 Gate (`6144×2048`), Layer 5 Down Q4 (`2048×6144`), and Layer 0 Q-proj (`2048×2048`) rotated across 4–8 independent DRAM-cold copies (`18.5–27.8 MiB`, strictly larger than Cortex-A53 L2). Every variant had `max_diff = 0.00e+00` against production FP32/A8 reference ([unoq_v6_q4_microbench.log](../bench/results/minicpm5/unoq_v6_q4_microbench.log)):

| Variant | Layout & Schedule | L0 Gate (`4T`, med / BW) | L5 Down Q4 (`4T`, med / BW) | L0 Q-proj (`4T`, med / BW) | Decision |
|---|---|---:|---:|---:|---|
| `v5-base` | 592 B header-first `PackedQ4K4` + 48 B `BlockA8K` | `4.367 ms` (`6.66 GB/s`) | `4.216 ms` (`6.90 GB/s`) | `2.711 ms` (`7.16 GB/s`) | Baseline |
| `Q4-E` | 624 B streaming FP16 `mn` + `BlockA8K2` + compact dot | `3.932 ms` (`7.80 GB/s`, +5.4% bytes) | `4.000 ms` (`7.67 GB/s`) | `2.711 ms` (`7.54 GB/s`) | **Rejected** (more bytes, slower than `Q4-C`) |
| `Q4-F` | 2-strip (8 rows) streaming + `BlockA8K2` | `6.596 ms` (`4.41 GB/s`) | `7.371 ms` (`3.95 GB/s`) | `5.193 ms` (`3.74 GB/s`) | **Rejected** (register spills on 32-reg A53) |
| `Q4-ABC` | 592 B stream + `BlockA8K2` + single-acc `compact` dot | `10.229 ms` (unwarmed) | `4.133 ms` (`7.04 GB/s`) | `2.772 ms` (`7.00 GB/s`) | **Rejected** (single-acc stalls A53 MAC latency) |
| **`Q4-C` (v6 prod)** | **592 B streaming `[sc(8B), mn(8B), qs(128B)] × 4` + 80 B `BlockA8K2` + early `scmn`/`sum_m` overlap + dual dot** | **`3.767 ms` (`7.72 GB/s`, −13.7%, P95 `3.798 ms`)** | **`3.742 ms` (`7.78 GB/s`, −11.2%, P95 `3.769 ms`)** | **`2.563 ms` (`7.57 GB/s`, −5.5%)** | **Promoted to `CPM5Q4K2`** |
| `M=2` `v5` → `v6` | Whole-strip `M=2` streaming + `BlockA8K2` | `5.371 → 5.379 ms` | **`5.613 → 5.400 ms` (−3.8%)** | `3.613 → 3.672 ms` (P95 `6.55 → 3.82 ms`) | **Promoted to `CPM5Q4K2`** |

### 2.2 Whole-Model A/B/B/A (`v5` vs `v6`), Per-Step Telemetry (`--trace-steps`), `--pin`, and Spin Sweep

1. **A/B/B/A (`v5` vs `v6`, `--pin`, [unoq_v6_abba.log](../bench/results/minicpm5/unoq_v6_abba.log))**:
   - `M=1` median (`A1 / B1 / B2 / A2`): `200.49 / 198.21 / 196.63 / 200.65 ms` (v6 crosses **5.05–5.09 tok/s** median on both B runs while v5 stays at `4.98–4.99 tok/s`).
   - `M=2` median: `312.95 / 309.63 / 303.70 / 316.23 ms` (`-9.3` to `-12.5 ms`).
   - `M=3` median: `455.86 / 443.78 / 443.70 / 457.50 ms` (`-12.1` to `-13.8 ms`).
   - `M=4` median: `669.41 / 568.50 / 558.97 / 569.80 ms` (`-10.8 ms` warm).
   - Prefill (`P=128`): `7.50 / 7.62 / 7.87 / 7.46 tok/s`.
   - Per-width `RUSAGE_SELF` is now snapshotted **after** warmup (`flt=+0/+0` on all widths).
2. **Root Cause of `~310–340 ms` Slow Steps (`--trace-steps`)**:
   - In [unoq_v6_final.log](../bench/results/minicpm5/unoq_v6_final.log#L146-L165), `--trace-steps` over 128 continuous steps (`P=128 → 256`) shows **113 of 128 steps complete in ≤ 205 ms** (median **`200.96 ms`**, `vcsw=0, ivcsw=5..14`, `flt=0..2/0`, locked at `2016 MHz`, `67.6–73.3 °C`).
   - Exactly **8 steps exceed 240 ms** (`271.3–328.2 ms`), occurring strictly every **15–16 steps (~3.1 s wall clock)** at steps `8, 23, 39, 55, 70, 86, 101, 116`, each with a simultaneous `vcsw=68..145, ivcsw=52..138` spike across all stages. Those 8 periodic OS background daemon bursts account for **`~7.2 ms/step`** of the `8.9 ms/step` gap between the `200.96 ms` hardware median and the `208.87 ms` mean.
3. **Why Default OS Scheduling (no `--pin`) Beats `--pin` on UNO Q**:
   - All major board hardware IRQs (`glink-rpm`, `mmc0`, `dwc3`, `WLAN_CE`, `soundwire`) fire on CPU 0. With `--pin`, thread 0 stays pinned to CPU 0 during IRQ/daemon bursts; without `--pin`, Linux migrates workers cleanly across the 4 identical Cortex-A53 cores.
   - Result on identical runs ([unoq_v6_final.log](../bench/results/minicpm5/unoq_v6_final.log)): no-pin beat `--pin` on **all 4 real prompts** (`4.939` vs `4.890 tok/s`), on `P128/D128` continuous (`208.87` vs `210.23 ms`), and on `P128` 20-call mean (`203.63` vs `211.14 ms`) and P95 (`214.32` vs `334.42 ms`).
4. **Root Cause of `embed = 2.04 ms` vs `0.02 ms`**:
   - `--warm` pre-faults packed sidecars (`q4k`, `q6k`, `head`), leaving the 143.44 MiB `token_embd` table lazy-mapped from the GGUF. On a cold OS page cache run, random token lookups incur ~60 flash page faults (`embed = 2.04 ms/tok`); once resident, `embed` drops to **`0.02 ms/tok`** (`max 0.090 ms/step`).
5. **ThreadPool Spin Reduction Negative Result ([unoq_v6_polite_pool.log](../bench/results/minicpm5/unoq_v6_polite_pool.log))**:
   - Lowering `ThreadPool` spin from `160,000` to `16,000` + `32× sched_yield()` regressed `P128/D128` (`211.3 → 216.5 ms` pinned), `M=4` (`556.5 → 602.8 ms`), and increased `csw` 6× (`+77/+299 → +442/+619`) because `16k` spins (~45 µs) is shorter than the ~60–80 µs inter-barrier gap. Reverted to `160,000` spin while keeping NEON RoPE (`vld2q_f32`/`vst2q_f32`) and NEON FP16 `write_kv` (`vcvt_f16_f32`).
6. **Attention & Long-Context Upgrades**:
   - Single-tile fast path (`n_tiles == 1`, `L ≤ 256`) uses direct `scale_copy_128` instead of online-softmax tile merge (`attn_core` at `P=128` dropped to **`7.23 ms`**).
   - Short-context `M=2..4` (`max_tiles ≤ 2`) shares K/V loads with L1D-resident `scores[256][2][4]`.
   - Reusable `Session::attn_tile_scratch` eliminates 42× `1.03 MiB` per-layer heap allocations at 32K, and tile merge parallelizes across all 16 Q heads when `n_tiles ≥ 8`.
   - `--bench-kv` now populates **64 distinct position-varying K/V rows** instead of repeating one row.

---

## 3. Accuracy, State Safety & KV Cache Compatibility (`CPM5KV02`)

| Verification Gate | Result | Notes |
|---|---|---|
| `minicpm5_inspect` (381/381 tensors, Q4_K & Q6_K real-row dot) | **PASS** (`abs_err <= 1.28e-6`) | Verified on host & UNO Q Cortex-A53 |
| 42-layer FP32 scalar vs independent Python/NumPy ([ref_minicpm5.py](../tests/minicpm5/ref_minicpm5.py)) | **PASS** (`max rel_l2 = 8.468e-6`) | `last_logits rel_l2 = 7.564e-6`, exact Top-1 (`19301`) |
| `NeonA8 + FP16 KV` vs FP32 Python/NumPy (`sum_x = scale * sum(q)`) | **PASS** (`cos = 0.999173`) | `layer0_q_rope rel_l2 = 2.834e-3`, exact Top-1 |
| [v4-check.cpp](experiments/v4-check.cpp) (8 state / promotion / lookup-cap cases) | **8/8 PASS** (`failed=0`) | `relative_L2 = 0.0000000` |
| [v5-cache-check.cpp](experiments/v5-cache-check.cpp) against `git archive 27fd85a` (v4→v6, auto16→16, auto16→32) | **3/3 PASS** (`failed=0`) | `v4→v6` rejected (`legacy_kv_version`), `auto16→16` exact hit, `auto16→32` rejected (`auto_threshold_mismatch`); all `suffix_rel_L2 = 0.00000000` |
| [test_minicpm5.cpp](../tests/minicpm5/test_minicpm5.cpp) (`make test-minicpm5`) | **11/11 PASS** (`failed=0`) | Reverse `auto32→16` non-mutating reject, `fp16→auto` reject, cross-backend discard, `verify_step` cross-threshold guard, `M=1` vs `M=4` parity across `P=254→258` and `P=510→514` (`rel_L2 = 0.00000000`) |
| [C11 smoke test](../tests/minicpm5/test_c_api.c) | **PASS** | `gen=3 kv_roundtrip=22` |

The KV cache format was upgraded from `CPM5KV01` to **`CPM5KV02`** (`kCacheVersion = 2`, `kComputeMathVersion = 2`) with a 64-byte header storing `backend_id`, `math_version`, `kv_policy`, `kv_q8_threshold`, and `promoted_at_pos`. All compatibility checks execute **before** mutating or resetting the active session, and `Engine::verify_step` explicitly throws if called with `M > 1` across an Auto promotion boundary.

---

## 4. Real-Prompt Performance, Prompt-Lookup & Flash KV Cache (`v6`, UNO Q `4T --warm`)

| Workload | Prompt / Gen | TTFT | Decode Speed | Visible Output Speed | RSS | Temp |
|---|---:|---:|---:|---:|---:|---:|
| Chinese Q&A (`thinking=off`, `M=1`, default) | 28 / 64 tok (128 chars) | **3.60 s** | **4.990 tok/s** | **10.1 chars/s** | 1,616 MiB | 74.8 °C |
| English Q&A (`thinking=off`, `M=1`, default) | 30 / 64 tok (335 chars) | **3.75 s** | **4.927 tok/s** | **26.2 chars/s** | 1,616 MiB | 77.7 °C |
| C Code Gen (`thinking=off`, `M=1`, default) | 23 / 64 tok (136 chars) | **2.98 s** | **4.941 tok/s** | **10.7 chars/s** | 1,616 MiB | 77.4 °C |
| Compact JSON (`thinking=off`, `M=1`, default) | 37 / 40 tok (97 chars) | **4.80 s** | **4.875 tok/s** | **12.1 chars/s** | 1,615 MiB | 77.0 °C |
| **4-Prompt Combined (`228` decode tok, default)** | — | **15.13 s** sum | **4.939 tok/s** (`46.16 s`, **+4.5%** vs v5) | — | 1,616 MiB | 77.7 °C |
| 4-Prompt Combined (`228` decode tok, `--pin`) | — | **15.21 s** sum | **4.890 tok/s** (`46.62 s`, **+3.4%** vs v5) | — | 1,616 MiB | 79.2 °C |
| Prompt-Lookup `--spec-lookup 0` (repetitive) | 40 / 48 tok | 5.00 s | **4.938 tok/s** | 12.8 chars/s | 1,615 MiB | 79.6 °C |
| **Prompt-Lookup `--spec-lookup 2` (100% acc)** | 40 / 48 tok | 5.13 s | **6.312 tok/s** (**+27.8%**) | **16.4 chars/s** | 1,615 MiB | 76.1 °C |
| **Prompt-Lookup `--spec-lookup 3` (96.7% acc)** | 40 / 48 tok | 5.07 s | **6.488 tok/s** (**+31.4%**) | **16.8 chars/s** | 1,615 MiB | 76.7 °C |
| **Flash KV Cold (`CPM5KV02`, 62-tok sys+user)** | 62 / 19 tok | 7.77 s | 4.658 tok/s | 26.4 chars/s | 1,616 MiB | 77.4 °C |
| **Flash KV Exact Warm Hit (`62/62` tok)** | 62 / 19 tok | **5.4 ms** (**1,438×**) | 4.564 tok/s | 25.9 chars/s | 1,614 MiB | 78.3 °C |
| **Flash KV Partial Prefix Hit (`37/59` tok)** | 59 / 12 tok | **2.88 s** (`4.5 ms` load) | 4.470 tok/s | 13.8 chars/s | 1,614 MiB | 76.4 °C |

---

## 5. `M=2/3/4` Verify Ratios & DSpark Break-Even Update (`v6`, UNO Q `4T --warm`)

[Same-position verification](../bench/results/minicpm5/unoq_v6_final.log#L1-L9) uses a 128-token prefix and 20 measured calls per width (default no-pin; `--pin` medians are `197.03 / 300.89 / 439.60 / 557.25 ms`). Maximum rates assume 100% acceptance at zero draft cost.

| Batch Size `M` | Mean / Call | Median / Call | P95 / Call | Ratio vs `M=1` (med) | Max Speed (100% accept, 0 draft cost) | Break-Even Avg New Tokens `L` (vs `5.064 tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` | **203.63 ms** | **197.47 ms** | **214.32 ms** | 1.00× | **5.064 tok/s** | 1.00 |
| `M=2` | **314.88 ms** | **304.05 ms** | **407.55 ms** | **1.54×** | **6.578 tok/s** | `> 1.54` |
| `M=3` | **458.62 ms** | **441.34 ms** | **559.84 ms** | **2.23×** | **6.797 tok/s** | `> 2.23` |
| `M=4` | **581.93 ms** | **560.73 ms** | **673.98 ms** | **2.84×** | **7.134 tok/s** | `> 2.84` |

### Lookup Policy and DSpark Budget

- Keep lookup off by default for ordinary chat (`--spec-lookup 0`). On repetitive tasks, `k=2` reached **6.312 tok/s** (`26/26`, 100%) and `k=3` reached **6.488 tok/s** (`29/30`, 96.7%, `16.8 chars/s`).
- For DSpark sustained throughput, v6 reduces the `P=128` mean `M=4` verify cost from `603.32 ms` (v5) to **`581.93 ms`** (`-21.4 ms`), leaving **`118.07 ms`** for draft/Markov/commit work to hold `5.0 tok/s` at `L = 3.5` emitted tokens/round (`218.07 ms` at `L = 4.0`). At `P=256` (`bench-fixed` `M=4` mean `606.45 ms`, down from `728.91 ms` in v5), `93.55 ms` remains at `L = 3.5`.

---

## 6. Long-Context KV Cache Sweep (`4K & 32K`, Position-Varying KV, `v6` vs `v5` / `v4`)

The v6 [KV sweep](../bench/results/minicpm5/unoq_v6_final.log#L133-L145) populates 64 distinct position-varying K/V patterns (replacing the repeated-row synthetic pattern from v4/v5) and includes reusable `attn_tile_scratch` + 16-head parallel tile merge:

| Context `L` | KV Mode | KV RAM | Total `VmRSS` | `v4` (`M=1`) | `v5` (`M=1`) | **`v6` (`M=1`)** | `v6` `attn_core` (`M=1`) | **`v6` `M=2` / `M=4` Verify** | `M=1` Gain (`v5→v6` / `v4→v6`) |
|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| **4,096** | **FP16** | 168.82 MiB | 1,699 MiB | 1.920 tok/s | 2.352 tok/s | **2.705 tok/s (`369.6 ms`)** | **175.17 ms** | 824.5 ms (`2.23×`) / 1,634.2 ms (`4.42×`) | **+15.0% / +40.9%** |
| **4,096** | **`Q8_0`** | **94.96 MiB (-43.7%)** | **1,626 MiB** | 1.966 tok/s | 2.550 tok/s | **2.454 tok/s (`407.6 ms`)** | **192.58 ms** | **651.2 ms (`1.60×`, `3.07 tok/s` max) / 1,305.5 ms (`3.20×`, `3.06 tok/s` max)** | `-3.8%` (varied KV) / **+24.8%** |
| **32,768** | **`Q8_0`** | **756.46 MiB** | **2,288 MiB** | 0.463 tok/s | 0.548 tok/s | **0.601 tok/s (`1,664.6 ms`)** | **1,454.35 ms** | **3,361.7 ms (`2.02×`) / 6,719.7 ms (`4.04×`)** | **+9.7% / +29.8%** |

---

## 7. MiniCPM5-2B (`v6`) and Gemma 4 E2B (`v3`) on Arduino UNO Q

The speculative workloads differ (MiniCPM5 prompt-lookup requires repetitive text; Gemma 4 E2B Assistant MTP works on open-ended chat). Compare both on shared prompts with visible characters/second and completion time before ranking them.

| Metric | **MiniCPM5-2B-Q4_K_M (`v6`)** | **Gemma 4 E2B IT Q4_0 (`v3`)** |
|---|---|---|
| GGUF Disk Size | **1.45 GiB** (53% smaller) | 3.12 GiB (+150 MiB Assistant / +941 MiB mmproj) |
| Active Runtime `VmRSS` (`C=2K` / `1K`) | 1.58 GiB (`1.45 GiB` with `--compact-q6/head`) | 1.52–1.56 GiB |
| Single-Step Decode (`M=1`, 4T) | **4.939 tok/s** (4-prompt) / **4.788 tok/s** (`128+128` mean) / **5.064 tok/s** (`P=128` med) | 3.641 tok/s |
| Speculative Decode | **6.31–6.49 tok/s** (`--spec-lookup 2/3`, repetitive, no extra weights) | **4.01–5.65 tok/s** (MTP Assistant `v3` dynamic `k=1/2`, open-ended) |
| Chinese Token Efficiency | **~1.92–2.00 chars/tok** (`10.1 chars/s` M=1) | ~1.5 chars/tok |
| Prefill (`128` tok) | **7.90 tok/s** (`16.21 s`, 42 full layers, `chunk=16`) | **20.60 tok/s** (`6.21 s`, L14 prefill pruning) |
| Long Context `32K` (`Q8_0` KV) | **0.601 tok/s** (`756 MiB` KV, 42 full layers) | **1.540 tok/s** (`114 MiB` KV, 12 local + 3 global layers) |
| Flash KV Warm TTFT | **5.4 ms** exact / **2.88 s** partial prefix (`CPM5KV02`) | **1.8–27.7 ms** (`992–1,422×`) |
| Thinking Mode | Built-in (`--thinking`, off by default) | — |
| Local Vision Input | Text-only | Built-in ViT (`--mmproj`, 70–1120 soft tokens) |
