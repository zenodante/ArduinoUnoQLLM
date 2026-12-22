# MiniCPM5-2B Benchmark & Engineering Report (Arduino UNO Q 4 GB)

Hardware target: **Arduino UNO Q (4 GB)** — Qualcomm QRB2210, 4× ARM Cortex-A53 @ 2.016 GHz (ARMv8.0-A NEON, no dotprod/i8mm), 4 GB LPDDR4X (~8.8–9.1 GB/s peak streaming bandwidth), 64-bit Debian Linux.

Pinned model: **OpenBMB MiniCPM5-2B-Q4_K_M** (`MiniCPM5-2B-Q4_K_M.gguf`, `1,561,318,368 B`, SHA-256 `ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`), 42 layers, `hidden=2048`, `ffn=6144`, `16 Q / 2 KV` (`head_dim=128`), `vocab=130,560`, `rope_theta=5,000,000`, `rms_norm_eps=1e-6`, mixed `Q4_K` (`253` tensors) + `Q6_K` (`43` tensors: `output.weight` + 21 layers of `attn_v`/`ffn_down`) + `F32` (`85` norms).

All raw UNO Q logs are archived under `bench/results/minicpm5/`.

---

## 1. Accuracy & Invariant Verification (Host)

| Verification Gate | Result | Notes |
|---|---|---|
| `minicpm5_inspect` (381/381 tensors, Q4_K & Q6_K real-row dot) | **PASS** (`abs_err <= 1.28e-6`) | Verified on host & on UNO Q Cortex-A53 |
| 42-layer FP32 scalar vs independent Python/NumPy (`tests/minicpm5/ref_minicpm5.py`) | **PASS** (`max rel_l2 = 8.468e-6`) | `last_logits rel_l2 = 7.564e-6`, exact Top-1 (`19301`) |
| `NeonA8 + FP16 KV` vs FP32 Python/NumPy (`sum_x = scale * sum(q)` bias-cancelled) | **PASS** (`cos = 0.999173`) | `layer0_q_rope rel_l2 = 2.834e-3` (`cos = 0.999996`), exact Top-1 |
| `PackedQ6K8` vs unpacked `Q6_K × BlockA8K` | **PASS** (`rel_l2 = 1.38e-7`) | Lossless 8-bit `[-32..31]` layout |
| Prompt-lookup `M=1` vs `M=2/3/4` greedy equivalence (`--spec-lookup 0/1/2/3`) | **PASS** (100% bit-exact) | Identical output across all 4 batch sizes |
| Flash KV cache (`CPM5KV01`) cold save → warm exact hit | **PASS** (100% bit-exact) | Checksummed atomic write + fingerprint validation |
| Live `--kv auto` FP16 → `Q8_0` promotion mid-generation | **PASS** | Seamless promotion across all 42 layers |
| Pure C11 API (`tests/minicpm5/test_c_api.c` + `libminicpm5.a`) | **PASS** | Chat streaming + Flash KV round-trip |

> **Key Numerical Catch**: In `Q4_K`, each sub-block stores `w = d*sc*q - dmin*mn` where `q ∈ [0, 15]` has mean `+7.5` cancelled by `-dmin*mn`. Computing `BlockA8K::sum_x` from the *quantized* activation sum (`scale * sum(q[0..31])`, matching `ggml` `Q8_K` `bsums`) rather than the raw FP32 sum eliminated un-cancelled rounding bias and slashed `NeonA8` `layer0_q_rope` relative L2 error **11.2×** (`3.188e-2 → 2.834e-3`, `cos = 0.999996`) and cut 42-layer final logit error in half (`8.465e-2 → 4.077e-2`).

---

## 2. Thread Scaling & Kernel Breakdown on Arduino UNO Q (`--bench-fixed 128,32`)

Measured with `--warm` and mmap sidecar caches (`q4k_panels.bin` `941 MiB`, `q6k_panels.bin` `284 MiB`, `head_q6k8.bin` `275 MiB`; warm startup `pack=0.6 ms`, `warm=193 ms`, `VmRSS=1,614 MiB`):

| Threads | Sched | Prefill (128 tok) | Decode `M=1` | `attn_proj` | `attn_core` | `ffn_gu` | `down_q4k` | `down_q6k` | `lm_head` | Temp |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4T** | **`--pin`** | **4.76 tok/s** (`26.89 s`) | **3.433 tok/s** (`291.25 ms`) | `50.30 ms` | `14.07 ms` | `124.87 ms` | `30.45 ms` | `39.25 ms` | **`31.83 ms`** | `63.8 °C` |
| 4T | default | 3.90 tok/s (`32.83 s`) | 2.835–3.363 tok/s | 47.40–60.84 ms | 13.90–16.19 ms | 134.4–145.2 ms | 30.05–36.68 ms | 38.97–50.56 ms | 32.10–42.75 ms | 55.6–62.3 °C |
| 3T | default | 3.52 tok/s (`36.34 s`) | 2.636 tok/s (`379.30 ms`) | 58.95 ms | 24.32 ms | 167.22 ms | 38.62 ms | 48.97 ms | 40.69 ms | 60.7 °C |
| 2T | default | 2.52 tok/s (`50.88 s`) | 1.831 tok/s (`546.12 ms`) | 72.05 ms | 21.17 ms | 261.88 ms | 57.15 ms | 71.82 ms | 61.46 ms | 56.6 °C |
| 1T (v1) | default | 1.10 tok/s (`116.43 s`) | 0.835 tok/s (`1198.2 ms`) | 132.43 ms | 42.30 ms | 592.56 ms | 123.01 ms | 159.19 ms | 147.96 ms | 45.9 °C |

**Key Takeaways**:
- **`--threads 4 --pin` is consistently fastest** on MiniCPM5-2B on UNO Q (`+21%` vs unpinned contention run, `4.11×` over 1T).
- **`lm_head` (`PackedQ6K8`, 275 MiB) reaches `31.83 ms` = `9.06 GB/s`**, saturating UNO Q's LPDDR4X bandwidth.
- **Tight 16B-aligned panel sizing (`PackedQ4K4 = 592 B`, `PackedQ6K8 = 1104 B`)** removes 48 B/panel of unused cache-line padding (`-105 MB/tok` DRAM traffic and `-101 MiB` RAM) while keeping every 16-byte NEON load inside a single 64 B cache line.
- **Cortex-A53 `M=1` vs `M=2` specialization**: `M=1` uses dual-accumulator `dot32_u4_s8_dual` + paired 8-byte `sc`/`mn` loads with int32 scale multiply (`ffn_gu: 134.4 → 124.9 ms`), while `M=2` uses zero-spill `dot32_u4_s8_compact` and `prefill` batches in `M=2` pairs (`prefill: 3.17 → 4.76 tok/s`, **+50% faster TTFT**).

---

## 3. Real-Prompt Performance, Prompt-Lookup & Flash KV Cache (UNO Q, 4T `--pin`)

| Workload | Prompt / Gen | TTFT | Decode Speed | Visible Output Speed | RSS | Temp |
|---|---:|---:|---:|---:|---:|---:|
| Chinese Q&A (`thinking=off`) | 28 / 64 tok (123 chars) | 6.39 s | **3.466 tok/s** | **6.8 chars/s** | 1,615 MiB | 67.6 °C |
| English Q&A (`thinking=off`) | 30 / 64 tok (335 chars) | 6.46 s | **3.415 tok/s** | **18.2 chars/s** | 1,615 MiB | 69.2 °C |
| C Code Gen (`thinking=off`) | 23 / 64 tok (136 chars) | 4.88 s | **3.508 tok/s** | **7.6 chars/s** | 1,614 MiB | 71.1 °C |
| Compact JSON (`thinking=off`) | 37 / 40 tok (97 chars) | 7.76 s | **3.437 tok/s** | **8.5 chars/s** | 1,614 MiB | 71.4 °C |
| Thinking Mode (`--thinking`) | 19 / 64 tok (140 chars) | 4.23 s | **3.552 tok/s** | **7.9 chars/s** | 1,613 MiB | 73.3 °C |
| Prompt-Lookup `--spec-lookup 0` (repetitive) | 40 / 48 tok | 8.34 s | 3.559 tok/s | 9.2 chars/s | 1,613 MiB | 73.9 °C |
| **Prompt-Lookup `--spec-lookup 2` (100% acc)** | 40 / 48 tok | 8.50 s | **4.312 tok/s** (**+21.2%**) | **11.2 chars/s** | 1,613 MiB | 70.7 °C |
| **Flash KV Cache Cold → Warm** (79-tok sys+user) | 79 / 22 tok | **16,298 ms → 5.0 ms** (**3,260×**) | 3.358 tok/s | 10.7 chars/s | 1,613 MiB | 73.6 °C |

---

## 4. `M=2/3/4` Verify Ratios & DSpark Break-Even Analysis

Measured on UNO Q (`4T --pin`, `P=128`):

| Batch Size | Latency / Call | Ratio vs `M=1` | Amortized ms/tok (100% accept) | Zero-Cost Draft Break-Even Acceptance |
|---|---:|---:|---:|---:|
| `M=1` | 291.25 ms | 1.00× | 291.25 ms/tok | — |
| `M=2` | 522.75 ms | **1.79×** | 261.38 ms/tok | `τ > 79.5%` (1 draft tok) |
| `M=3` | 709.07 ms | **2.43×** | 236.36 ms/tok | `τ > 71.7%` (2 draft tok) |
| `M=4` | 888.20 ms | **3.05×** | 222.05 ms/tok | `τ > 68.3%` (3 draft tok) |

**DSpark (`MiniCPM5-2.6B-DSpark`) Decision (per `MINICPM5_PLAN.md` Section 7.3 & 8.3)**:
- Because Cortex-A53's narrow in-order NEON pipeline makes `PackedQ4K4` compute-bound at `M >= 2` (`M=2: 1.79×`, `M=3: 2.43×`, `M=4: 3.05×`), adding a ~600M-parameter DSpark draft head (`~65–80 ms` per draft token, `~210 ms` for 3 drafts) yields `~1,098 ms` per `M=4` round, requiring **`τ > 92.3%` acceptance** just to break even against single-step `291.25 ms/tok` (and `>100%` for `K=1`).
- Conversely, **zero-weight Prompt-Lookup (`--spec-lookup 2/3`)** costs `<0.02 ms` to draft and delivers a measured **`+21.2%` speedup (`4.312 tok/s`)** with 100% bit-exact greedy output on structured/repetitive generation. Therefore DSpark is intentionally not forced into the default UNO Q path.

---

## 5. Long-Context KV Cache Sweep (`1K – 32K` on 4 GB UNO Q)

All 42 layers of MiniCPM5-2B have full attention (`2 KV heads × 128 = 256` elems/pos/layer -> `42.0 MiB/1K` in FP16, `23.6 MiB/1K` in `Q8_0`):

| Context `L` | KV Mode | KV RAM | Total `VmRSS` | Decode Speed | `attn_core` / tok |
|---:|---|---:|---:|---:|---:|
| 1,024 | FP16 | 43.31 MiB | 1,571 MiB | **2.114 tok/s** | 94.06 ms |
| 4,096 | FP16 | 169.31 MiB | 1,699 MiB | 1.189 tok/s | 333.96 ms |
| **4,096** | **`Q8_0`** | **95.24 MiB (-43.7%)** | **1,625 MiB** | **1.610 tok/s (+35.4% vs FP16)** | **279.18 ms** |
| 8,192 | `Q8_0` | 189.74 MiB | 1,719 MiB | **1.099 tok/s** | 542.02 ms |
| 16,384 | `Q8_0` | 378.74 MiB | 1,908 MiB | **0.603 tok/s** | 1,082.65 ms |
| **32,768** | **`Q8_0`** | **756.74 MiB** | **2,286 MiB** | **0.357 tok/s** | 2,161.57 ms |

With default `--kv auto --kv-q8-threshold 2048`, short conversations stay in exact FP16 while long contexts seamlessly promote to `Q8_0`, running up to **32K context** inside 4 GB RAM (`2.29 GiB` RSS, `>1.5 GiB` RAM still free).

---

## 6. Head-to-Head on Arduino UNO Q: MiniCPM5-2B vs Gemma 4 E2B

| Metric | **MiniCPM5-2B-Q4_K_M** | **Gemma 4 E2B IT Q4_0** |
|---|---|---|
| GGUF Disk Size | **1.45 GiB** (53% smaller) | 3.12 GiB (+150 MiB Assistant / +941 MiB mmproj) |
| Active Runtime `VmRSS` (`C=2K` / `1K`) | 1.58 GiB | 1.52–1.56 GiB |
| Single-Step Decode (`M=1`, 4T) | **3.433 tok/s** (ZH `3.466`, CODE `3.508`) | 3.416–3.641 tok/s |
| Speculative Decode | **4.312 tok/s** (`--spec-lookup 2`, zero extra weights) | **4.01–5.65 tok/s** (MTP Assistant `v3` dynamic `k=1/2`) |
| Chinese Token Efficiency | **~1.92 chars/tok** (130K Chinese-tuned BPE) | ~1.5 chars/tok |
| Prefill (`128` tok) | 4.76 tok/s (`26.9 s`, 42 full layers) | **20.60 tok/s** (`6.21 s`, L14 prefill pruning) |
| Long Context `32K` (`Q8_0` KV) | 0.357 tok/s (`757 MiB` KV, 42 full layers) | **1.540 tok/s** (`114 MiB` KV, 12 local + 3 global layers) |
| Flash KV Warm TTFT | **5.0 ms** (`3,260×` on 79-tok prompt) | **1.8–27.7 ms** (`992–1,422×`) |
| Thinking Mode | Built-in (`--thinking`, off by default) | — |
| Local Vision Input | Text-only | Built-in ViT (`--mmproj`, 70–1120 soft tokens) |
