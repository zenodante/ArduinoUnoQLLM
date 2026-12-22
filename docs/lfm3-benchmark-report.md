# LFM3-1.7B 专用 CPU 推理引擎验证与性能报告（主机 + Arduino UNO Q 实板）

> **第二轮复核与 v2 优化已完成（主机 + UNO Q 实板验证）**　针对 [第二轮路线](lfm3-v2-plan.md) 暴露的全部 P0.1–P0.4 状态问题已完成根治并在双模型主机（[host_v2_state_fixed.log](../bench/results/lfm3/host_v2_state_fixed.log)）与 UNO Q 实板（[unoq_v2_final.log](../bench/results/lfm3/unoq_v2_final.log)）上验证**全部零误差**。随后经 P2 阶段 `BlockA8Pair` 16B 对齐与手写 AArch64 NEON 软件流水线核优化，UNO Q 实板 QAD-Q4_0 单步解码已突破 **7 tok/s** 目标：固定前缀 `P=128` 达 **7.26 tok/s 中位 / 7.22 tok/s 均值**（`137.66 / 138.42 ms`），128-token 中文生成达 **7.05 tok/s**（不绑核）/ **7.02 tok/s**（绑核），4 题未见对话合并达 **7.037 tok/s**，复制题 `--spec-lookup 3` 达 **8.63 tok/s**（100% 接受、逐 token 精确一致）。详见文末第 7 节。

> **测试平台说明**
> - **开发主机**：Apple M4（macOS 26.6.2, 10 核 arm64, 16 GiB RAM, Apple Clang `-O3 -fno-fast-math -ffp-contract=off`）。
> - **目标开发板（已实测）**：Arduino UNO Q（Linux `7.2.11-arduino1+ aarch64`, 4× Qualcomm Kryo-V2 / Cortex-A53 @ 2.016 GHz, `schedutil`, 3.6 GiB RAM + 1.8 GiB swap, 静态交叉编译 `zig 0.13.0 c++ -target aarch64-linux-musl -mcpu=cortex_a53 -O3 -fno-fast-math -ffp-contract=off`）。
> - 本报告严格区分**主机实测**与 **UNO Q 实板实测**数据，全部原始日志留档于 `bench/results/lfm3/`。

---

## 1. 核复用架构与交付清单

依据 [LFM3_PLAN.md](../LFM3_PLAN.md) 实现独立于 `e2b`（Gemma 4）与 `minicpm5`（MiniCPM5）的 LFM3-1.7B C++17 / Armv8-A NEON 引擎，核心计算核全部解耦复用：

| 复用来源 | 共享头文件 | 复用的核心结构与 NEON 核 | 在 LFM3 中的用途 |
|---|---|---|---|
| Gemma 4 E2B (`src/kernels/neon/neon_kernels.*`) | [q4_0_common.hpp](../src/kernels/neon/q4_0_common.hpp) | `BlockA8` (`sum8`)、`PackedQ4_4` (72B)、`PackedQ4Super8` (576B)、`PackedQ6_8` (1096B)、`quantize_a8_neon`、`rms_norm_f32_neon`、`apply_rope_head_neon`（半拆分 `j, j+D/2` + `rot_pairs` 原生兼容 `partial_rotary_factor=0.5`）、`residual_add_f32_neon`、`kernel_q4_super8_accum<M=1..4>`、`kernel_q6_8_4rows<M=1..4>`、`extract_row_q6_8` | **主线 `QAD-Q4_0`** 全部 153 个 Q4_0 线性层与默认 Tied LM Head (`PackedQ6_8`)、RMSNorm、双频 RoPE、残差加和 |
| MiniCPM5 v6 (`src/kernels/neon/minicpm5_kernels.*`) | [q4k_q6k_common.hpp](../src/kernels/neon/q4k_q6k_common.hpp) | `BlockA8K` / `BlockA8K2` (`sum_x`)、`PackedQ4K4` (592B)、`PackedQ6K8` (1104B)、`PackedQ6K6` (848B)、`neon_silu_mul`、`accum_q4k4_panel_*`、`accum_q6k8/q6k6_panel_m`、`extract_row_q6k8/q6k6` | **对照 `Q4_K_M`** 全部 `Q4_K`/`Q6_K` 权重、两模型共用 `SiLU` 门控激活，以及 Tied LM Head 可选布局 `--head q6k8`/`q6k6` |
| LFM3 专属扩展 | [lfm3_kernels.hpp](../src/kernels/neon/lfm3_kernels.hpp) / [lfm3_kernels.cpp](../src/kernels/neon/lfm3_kernels.cpp) | `shortconv_step_neon`、`shortconv_fused_q4_super8_m1`、`matvec_qkvg_q4_super8_*`（单次线程唤醒）、`gqa4_attention_single`（GQA-4 全局分页 FP32/FP16/Q8 + 256 槽滑窗环形 + 每头 sigmoid 输出门控）、`lm_head_generic_m1`（专用贪心分支 + 16 KiB bitset 惩罚先于 Top-K） | 混合 24 层结构（13 ShortConv + 6 Global GQA + 5 Sliding GQA） |

> 强类型隔离：`BlockA8`（`sum8`）与 `BlockA8K`/`BlockA8K2`（`sum_x`）完全独立；既有 `make host`（Gemma 4）与 `make minicpm5-host` 构建零回归。

### 原始日志与清单文件
- 张量清单：[lfm3-qad-q4_0-tensors.csv](lfm3-qad-q4_0-tensors.csv)、[lfm3-q4_k_m-tensors.csv](lfm3-q4_k_m-tensors.csv)
- 主机日志：[host_microbench_qad_4t.log](../bench/results/lfm3/host_microbench_qad_4t.log)、[host_microbench_qad_1t.log](../bench/results/lfm3/host_microbench_qad_1t.log)、[host_microbench_q4km_4t.log](../bench/results/lfm3/host_microbench_q4km_4t.log)、[host_e2e_ablation.log](../bench/results/lfm3/host_e2e_ablation.log)
- **UNO Q 实板日志**：
  - 首版（`0eabaf4`）：[unoq_microbench_qad_initial.log](../bench/results/lfm3/unoq_microbench_qad_initial.log)（优化前 + `mem_bw`）、[unoq_microbench_qad_opt1.log](../bench/results/lfm3/unoq_microbench_qad_opt1.log)（`pf=0` 调优）、[unoq_full_benchmark_qad.log](../bench/results/lfm3/unoq_full_benchmark_qad.log)（首版完整矩阵）
  - v2 审查与优化：[host_v2_state.log](../bench/results/lfm3/host_v2_state.log)（修复前复现）、[host_v2_state_fixed.log](../bench/results/lfm3/host_v2_state_fixed.log)（双模型修复后全零误差）、[p1_p128_q6_8.csv](../bench/results/lfm3/p1_p128_q6_8.csv) / [p1_p128_q6k8.csv](../bench/results/lfm3/p1_p128_q6k8.csv)（P1 基线）、[p2_p128_q6_8.csv](../bench/results/lfm3/p2_p128_q6_8.csv) / [p2_p128_q6k8.csv](../bench/results/lfm3/p2_p128_q6k8.csv)（P2 `BlockA8Pair` 流水线）、[p3_p128_q6_8.csv](../bench/results/lfm3/p3_p128_q6_8.csv) / [p3_p128_q6k8.csv](../bench/results/lfm3/p3_p128_q6k8.csv)（已回退的 `pair_m2` 负对照）、[p4_p2048_fp16.csv](../bench/results/lfm3/p4_p2048_fp16.csv) / [p4_p2048_q8.csv](../bench/results/lfm3/p4_p2048_q8.csv)（P4 `P=2048` 终版）、[unoq_v2_final.log](../bench/results/lfm3/unoq_v2_final.log)（UNO Q 终版状态核对与端到端实测）

---

## 2. 首版正确性测试结果与覆盖范围

| 验证项 | 主机结果（`QAD-Q4_0` / `Q4_K_M`） | **UNO Q 实板结果（`QAD-Q4_0`）** | 状态 |
|---|---|---|---|
| GGUF SHA-256 与 287 张量清单校验 | 双模型 287/287 通过，SHA-256 精确匹配 | `43a7d09a...7452` 精确匹配，`LFM3_INSPECT_PASS`（标量点积误差 `<=1.62e-7`） | **PASS** |
| 分词器与 GGUF Chat Template | vs 官方 HF `tokenizers` + Jinja2 **113/113 逐 ID 精确一致** | 黄金 18-ID（关思考）/ 17-ID（开思考）/ UTF-8 流式通过 | **PASS** |
| 24 层 C++ `scalar-fp32` vs 独立 NumPy 参考 | **45/45 检查点全过**，max rel_L2 = `5.753e-06`，`logits_last` = `1.943e-06` | —（同一 IEEE-754 严格参考代码） | **PASS** |
| 无损打包与查行（`Super8`/`Q6_8`/`Q6K8`/`Q6K6`） | max diff = `0.0` | `[PASS] 1 & 2` 比特级精确 | **PASS** |
| `neon-a8` + FP16 KV vs `scalar-fp32` + FP32 KV | cos = `0.999932` (QAD) / `0.999974` (Q4_K_M)，Top-1 一致 | **cos = `0.999922`，Top-1 完全一致 (`11253 = "你好"`)** | **PASS** |
| 分块预填充、尾两层剪枝与跨 256 滑窗因果性（P0.1） | 双模型 `N=256/264` 批量 vs 逐步误差 `0`，修改未来 pos=267 对 pos=264 卷积误差 `0`（`6b/6c/6g`） | `lfm3-state-check` 实板 `logits_rel=0`、`conv12_rel=0` | **PASS** |
| 同精度暂存验证、提交与回滚（P0.2） | `FP32/FP16/Q8` 暂存与单步 `top1_diff=0/64`、`max_conv12_rel=0`、中文 P=32 `0/32`、`commit_stage(0)` 保留末态（`6d/6h`） | 实板 `FP32/FP16/Q8` 与 P=32 全部 `0` 差异 | **PASS** |
| Auto 精确阈值切换、`LFM3KV02`、快照 RNG 与参数校验（P0.3/P0.4） | `auto48 == 16+32` 误差 `0`、`snapshot_rng_replay=1`、跨策略/跨阈值 `hit=0`、越界 `verify_staged` 与非法 `Down` 参数拒绝（`6e/6f/6i/6j`） | 实板 `auto48/16+32=0`、`snapshot_rng_replay=1`、`auto16->fp16/auto64 hit=0` | **PASS** |
| 纯 C11 API (`c_api.h` + `liblfm3.a`) | `LFM3_C_API_PASS` | **`LFM3_C_API_PASS`（静态 `aarch64-linux-musl`）** | **PASS** |

---

## 3. Arduino UNO Q 实板性能与 Cortex-A53 专项优化

### 3.1 UNO Q 硬件基线（`mem_bw` 实测）
实测 4 核 `mem_bw`（256 MiB）：1T 中位 `1.70 GB/s`，2T `4.55 GB/s`，3T `6.55 GB/s`，**4T 中位 `7.08 GB/s`（峰值 `8.56 GB/s`）**。

### 3.2 实板微基准与 Cortex-A53 关键调优（`lfm3_microbench`, 4T `--pin`, 15 次中位数）

| 算子 / 形状 | 布局 / 策略 | 优化前（`pf=1`） | **最终轮实板（默认 `pf=0`）** | 实板带宽 / 结论 |
|---|---|---:|---:|---|
| FFN Gate+Up+SiLU (`2048→7680×2`) | `Super8 M=1` | 3.303 ms (5.36 GB/s) | **2.784 ms** | **6.35 GB/s（+18.6%）** |
| FFN Gate+Up+SiLU (`2048→7680×2`) | `Super8 M=2` | 3.644 ms (4.86 GB/s) | **3.425 ms** | **仅比 M=1 增 23%**（2 token） |
| FFN Gate+Up+SiLU (`2048→7680×2`) | `Super8 M=4` | 9.163 ms（双对展开曾溢出至 17.04 ms） | **6.780 ms** | **两趟 L1 驻留 M=2：比原版快 1.35×，比溢出快 2.51×** |
| FFN Down (`7680→2048`) | `Raw Q4_0 A8` | 3.032 ms | 5.752 ms (低频) / 3.03 ms | 未打包基线 |
| FFN Down (`7680→2048`) | `PackedQ4_4 72B` | 1.632 ms (5.42 GB/s) | — | Gemma 4 72B 面板 |
| FFN Down (`7680→2048`) | `Super8 untiled pf=1` vs `pf=0` | 1.668 ms vs 1.337 ms | 1.764 ms vs 2.345 ms | 最终轮方向相反，1.324 ms 来自中间轮 opt1 |
| FFN Down (`7680→2048`) | **`Super8 K-tile=1536` (`pf=0`)** | 1.596 ms (`pf=1`) | **1.238 ms** (M=2: **1.608 ms**) | **7.15 GB/s**，接近顺序读中位数 |
| FFN Down (`7680→2048`) | `Super8 K-tile=512` (`pf=0`) | 1.599 ms (`pf=1`) | 1.262 ms | 7.01 GB/s |
| ShortConv (`2048→6144`) | `in_proj Super8` vs `FUSED` | 1.280 / 1.377 ms | **1.000 / 1.060 ms** | **7.07 / 6.68 GB/s**（融合含卷积+量化仅多 0.06 ms） |
| Matvec (`2048→2048` / `2048→512`) | `Super8` (`pf=0`) | 0.418 / 0.076 ms | **0.341 / 0.073 ms** | **6.92 / 8.03 GB/s** |
| Tied LM Head (`2048→128000`) | `Raw GGUF Q6_K` | 169.39 ms (1.27 GB/s) | 169.20 ms | 过慢，仅作省内存备选 |
| Tied LM Head (`2048→128000`) | **Gemma `PackedQ6_8` (1096B)** | 32.04 ms (M=2: 52.38, M=4: 98.05) | **31.53 ms** (M=2: **50.20**, M=4: **86.31**) | **8.90 GB/s**，默认主线 |
| Tied LM Head (`2048→128000`) | **MiniCPM `PackedQ6K8` (1104B)** | 32.48 ms (M=2: 48.22) | **30.53 ms** (M=2: **46.43**) | **9.26 GB/s**（M=1/M=2 均最快！） |
| Tied LM Head (`2048→128000`) | `Compact PackedQ6K6` (848B) | 44.81 ms (4.85 GB/s) | 43.80 ms (4.96 GB/s) | 比 `Q6_8` 耗时高 **39%** |

### 3.3 UNO Q 实板端到端表现（`LFM3-1.7B-QAD-Q4_0`, 4T `--pin`）

原始日志：[unoq_full_benchmark_qad.log](../bench/results/lfm3/unoq_full_benchmark_qad.log)。

| 场景 / 配置 | 加载 / 打包 | Prefill | 解码吞吐 | 单步延迟 | FFN / Conv / Attn / Head / Other (ms) |
|---|---|---:|---:|---:|---|
| 初始版本（`pf=1`，优化前） | 6.33 s（冷打包 5.57 s） | 10.38 tok/s | 5.09 tok/s | 196.52 ms | `119.70 / 26.08 / 12.80 / 33.74 / 2.68` |
| **最终默认（P=39, D=128 中文长生成）** | **658 ms (`pack=0.15 ms`)** | **11.85 tok/s** | **6.32 tok/s** | **158.12 ms** | **`92.57 / 20.16 / 10.15 / 31.45 / 3.51`** |
| **预热（P=12, D=8）** | 7193 ms（含 pack 6468 ms） | 3.52 tok/s | **6.60 tok/s** | **151.55 ms** | 仅 7 个解码输出 |
| 最终默认（P=21, D=33 中文问答） | 625 ms (`pack=0.23 ms`) | 11.06 tok/s | **6.13 tok/s** | **163.12 ms** | `96.21 / 21.05 / 10.23 / 32.91 / 2.44` |
| 同一问答重复 | 619 ms (`pack=0.15 ms`) | 11.28 tok/s | **5.91 tok/s** | **169.21 ms** | `99.31 / 21.93 / 10.86 / 34.16 / 2.63` |
| `--head q6k8`（MiniCPM5 1104B） | 2.91 s (冷) | 11.80 tok/s | 6.00 tok/s | 166.72 ms | `98.63 / 21.41 / 10.68 / 33.11 / 2.59` |
| `--head q6k6`（848B 紧缩，省 60.5 MiB） | 2.61 s (冷) | 12.11 tok/s | 5.60 tok/s | 178.71 ms | `98.69 / 21.38 / 10.70 / 44.73 / 2.90` |
| `--head raw`（零头打包，786.6 MiB） | 2.11 s (冷) | 11.24 tok/s | 3.38 tok/s | 296.02 ms | `102.23 / 23.79 / 10.62 / 156.24 / 2.73` |
| `--no-ktiled-down`（关闭 Down K-tile） | 4.23 s (冷) | 11.95 tok/s | 5.93 tok/s | 168.76 ms | `100.38`（比 K-tile=1536 慢 **4.2 ms/tok**） |
| `--down-ktile 512` | 2.80 s (冷) | 12.17 tok/s | 5.97 tok/s | 167.46 ms | `99.08`（略逊于默认 1536） |
| `--no-fuse-conv`（关闭融合卷积） | — | — | 6.13 tok/s | 163.26 ms | `conv+other = 25.35 ms` vs 融合 `23.49 ms`（分项相差 **1.86 ms**，总时差 0.14 ms） |
| `--kv q8`（全局 Q8 / 滑窗 FP16） | — | — | **6.13 tok/s** | **163.17 ms** | 状态 `4.80 MiB`（vs FP16 `6.11 MiB`），该短样例总耗时接近 |
| 官方采样 `--sample`（`temp=0.1,top_k=50,rep=1.1`） | 619 ms | 11.32 tok/s | **6.06 tok/s** | **165.06 ms** | 16 KiB bitset 惩罚仅增 ~1.9 ms，仍 **< 166 ms** |
| 单核 1T `--pin` | 616 ms | 3.10 tok/s | 1.62 tok/s | 618.66 ms | **4 核并行加速比 = 3.79×** |

### 3.4 UNO Q 实板 Prefill、持久化缓存与历史匹配推测
- **Prefill（P=168 tokens, 4T `--pin`）**：
  - `chunk=1, --no-prune-tail`：`21.01 s`（`8.00 tok/s`）
  - `chunk=8, --no-prune-tail`：`14.75 s`（`11.39 tok/s`，**1.42×**）
  - **`chunk=8` + 尾两层精确剪枝（默认）**：**`13.62 s`（`12.34 tok/s`，1.54×；该样例尾层剪枝提速 +8.3%）**
  - **`LFM3KV01` 前缀缓存命中**：重载 `5.33 MB` 耗时 **`42.85 ms`**，`prefill = 0.00 ms`（生成函数内 `ttft = 0.01 ms`，另有模型加载 `615.65 ms`，318× 仅比较预填充与 KV 重载时间）
- **原样复制题历史匹配推测（P=118, D=64, 4T `--pin`）**：
  - `M=1`（关推测）：`6.31 tok/s`（`158.56 ms/tok`）
  - **`--spec-lookup 3`（`M≤4`）**：**`6.88 tok/s`（`145.42 ms/tok`，+9.0% 提速；9 轮推测，24/27 命中 = 88.9%，该日志未逐 ID 校验）**
- **资源与热态观测**　起止温度 38.0 → 63.5°C，结束时 MemAvailable 为 3331 MiB，swap 已用量 139 → 142 MiB。两次快照不足以说明是否持续换页或降频。

---

## 4. 主机对比基准（Apple M4, `QAD-Q4_0` vs `Q4_K_M`）

原始日志：[host_e2e_ablation.log](../bench/results/lfm3/host_e2e_ablation.log)。

| 模型 / 配置（主机 4T） | 打包内存 | 解码吞吐 | 单步延迟 | 说明 |
|---|---:|---:|---:|---|
| **`QAD-Q4_0` 默认 (`q6_8`)** | **1054.15 MiB** | **62.97 tok/s** | **15.88 ms** | 比 `Q4_K_M` 快 **11.2%**、省 **116 MiB**，确立主线 |
| `QAD-Q4_0` `--head q6k6` | 993.60 MiB | 66.62 tok/s | 15.01 ms | 仅乱序大核受益；UNO Q 顺序核反慢 39% |
| `Q4_K_M` 默认 (`q6k8`) | 1170.45 MiB | 56.61 tok/s | 17.67 ms | 含 12 层 Q6_K Down 和 5 层 Q6_K V，默认头布局也不同 |
| `QAD-Q4_0` Prefill P=323 (`chunk=8` 剪枝) | 1054.15 MiB | — | `1732 ms` (186.5 tok/s) | 较 `chunk=1` 提速 **2.19×**，尾剪枝 +8.7% |
| `QAD-Q4_0` 复制题 `--spec-lookup 3` | 1054.15 MiB | **85.56 tok/s** | 11.69 ms | 较 M=1 (`64.14 tok/s`) 提速 **+33.4%** |

---

## 5. 首版调优结论的适用范围

- 保留 QAD、Super8 默认 pf=0、Down K-tile=1536、融合 ShortConv、q6_8 词表和打包缓存作为对照。首轮和中间轮的无分块 Down 微基准支持 pf=0，最终轮反向。现存板测文件缺少同条件 5.09 token/s 的端到端对照，无法把整机提升归因于某一项。
- 同一 P=21 默认问答两轮相差 6.09 ms/token。关闭 K-tile 后 FFN 比第一轮多 4.17 ms，关闭融合后卷积与 other 合计多 1.86 ms。这些差值需要交错复测。M=4 Gate/Up 专项从中间轮 17.044 ms 到最终轮 6.780 ms，生成时的实际批量入口另测。
- 默认 greedy 下重复惩罚参数仍是 1.1，专用词表快分支要求 1.0。微基准和整机走不同分支。q6k6 在板上节省内存但更慢，Q4_K_M 比较数据来自主机，未见同条件 UNO Q 实测。

---

## 6. 10 token/s 验证预算与未覆盖项

按同布局算子中位数相加，默认 q6_8 的 M=2 FFN 与词表合计 170.989 ms。若 M=4 Down 用两次 M=2 近似，M=4 两项合计 326.209 ms。卷积、注意力、归一化、起草及提交仍要另计。原先的 191 / 371 ms 估算含未测投影假设，M=2 还改用了 q6k8。后续以[固定前缀逐轮计时与完整生成](lfm3-v2-plan.md)为准。

### 尚未覆盖项（后续专项补测）
1. **UNO Q 4K / 8K / 32K 长上下文实测与长文检索准确率**（当前已完成 `P=2048` FP16/Q8 实板对照，见第 7.5 节；4K–32K 与自动阈值切换暂停仍待补测）。
2. **UNO Q 15 分钟持续热态压力测试**，分别做短会话反复重置与长会话连续追加，记录分钟级频率、温度、swap 和 P95。
3. **40 题未见自由生成质量评测**（当前已完成 4 题未见中/英/C/JSON 吞吐验证；完整 40 题质量与思考模式分表仍待补测）。
4. **外部草稿（DSpark / DFlash2）**　第 7.4 节实测表明当前 `V_M > 100·M`，暂不接入外部草稿，保持 `--spec-lookup 0` 默认。

---

## 7. 第二轮 v2 审查修复与 Cortex-A53 深度优化实测（超越 7 tok/s）

### 7.1 P0.1–P0.4 状态正确性根治与双端验证

针对 [docs/lfm3-v2-plan.md](lfm3-v2-plan.md) 第 1 节复现的全部状态缺陷完成源码级修复并加入 `tests/lfm3/test_lfm3.cpp` 永久回归（`6d` 确定触发 + 负对照、`6g`、`6h`、`6i`、`6j`）：

- **P0.1 滑窗环回防提前覆盖**（[forward.cpp](../src/lfm3/forward.cpp)）：当 `is_swa && !staged && B > 1 && abs_pos0 + B > 256` 时保留批量 QKVG 与 O 投影，仅将 5 层滑窗的 KV 写入与 `gqa4_attention_single` 改为逐行严格交替执行，消除未来 token 污染历史槽；同时将逐层堆分配 `a_chunk` 改为预分配复用成员 `ba_chunk_`。
- **P0.2 暂存 KV 同精度对齐与 `commit_stage(0)` 保护**（[session.hpp](../src/lfm3/session.hpp)、[session.cpp](../src/lfm3/session.cpp)、[lfm3_kernels.cpp](../src/kernels/neon/lfm3_kernels.cpp)）：暂存区按当前页实际精度存储（全局支持 `FP32/FP16/Q8_0` 含 `int8[512]+float[16]` 尺度，滑窗支持 `FP32/FP16`），`gqa4` 与标量读取共用与正式页完全一致的解码/点积核，`commit_stage` 直接逐字节复制已接受前缀，`commit_stage(0)` 保留原 `last_greedy_id_` 与 `has_last_state_`。
- **P0.3 Auto 阈值精确分段与越界守卫**（[forward.hpp](../src/lfm3/forward.hpp)、[forward.cpp](../src/lfm3/forward.cpp)）：`Engine::prefill` 经零拷贝 `prefill_span` 在 `pos == T` 精确切分跨阈值输入（前半段完成 24 层但不算词表头，满 `T` 晋升为 Q8 后执行后半段）；`verify_staged` 拒绝跨阈值请求；`LookupDraft` 自动截断 `max_k <= (T - pos) - 1`。
- **P0.4 `LFM3KV02` 缓存安全、快照 RNG/策略与参数校验**（[session.cpp](../src/lfm3/session.cpp)、[forward.cpp](../src/lfm3/forward.cpp)）：提升 `kComputeMathVersion = 2`，升级磁盘缓存至 `LFM3KV02`（记录 `kv_q8_threshold` 与 `sliding_always_fp16`，严格校验策略/阈值/晋升状态/页格式后再原子替换）；`SessionSnapshot` 完整保存并校验 `rng_`（`std::mt19937_64`）、模型指纹、模板散列与阈值；`verify_staged` 拒绝非贪心调用；`Engine::init` 在打包前拦截非法 `down_row_strip` / `down_k_tile`。

**验证结果**：[host_v2_state_fixed.log](../bench/results/lfm3/host_v2_state_fixed.log)（主机 `QAD-Q4_0` 与 `Q4_K_M`）和 [unoq_v2_final.log](../bench/results/lfm3/unoq_v2_final.log)（UNO Q 终版静态二进制）全部输出**精确 `0` 误差**、`snapshot_rng_replay=1`、跨策略/跨阈值 `hit=0`；`make test-lfm3` 双模型全过且既有 Gemma 4 (`e2b_cli`) 与 MiniCPM5 (`minicpm5_cli`) 零回归。

### 7.2 P1 基线与 P2 单步优化（Cortex-A53 `BlockA8Pair` 软件流水线）

**核心优化项**（全部不改变权重打包布局，零额外内存开销，与原 `Super8` 逐元素差异 `0.0`）：
1. **贪心词表头快分支修复**（[lfm3_kernels.cpp](../src/kernels/neon/lfm3_kernels.cpp)）：条件改为 `greedy && !full_logits && (!seen_bitset || rep_penalty == 1.0f)`，解决默认 `rep_penalty=1.1` 在贪心空集合下绕过专用快分支的问题。
2. **`BlockA8Pair` 16B 对齐 + 手写 AArch64 NEON 软件流水线核**（[q4_0_common.hpp](../src/kernels/neon/q4_0_common.hpp)）：原 40B `BlockA8` 使奇数块 128-bit 加载全部非对齐，且 Clang 调度器在 Cortex-A53 顺序核上将 `ldr d` / `fcvtl` / `fmul` 沉至循环末尾紧挨 `fmla` 引发 ~25 周期尾部停顿。新增 `quantize_a8_pair_neon` 与纯 caller-saved 寄存器（零栈溢出）的双块流水线汇编 `kernel_q4_super8_accum_pair_m1`，将当前块水平归约与 FP32 缩放累加完全重叠到下一块的权重/激活加载与解包周期中，微基准将 `Super8` 吞吐从 `7.03 GB/s` 提至 **`8.26 GB/s`（+17.5%，diff = `0.0`）**，覆盖全部 153 个 Q4_0 `M=1` 矩阵（FFN Gate/Up/Down、融合 ShortConv、QKVG、O 投影）。
3. **批量路径 L1 热循环重排**（[lfm3_kernels.cpp](../src/kernels/neon/lfm3_kernels.cpp)、[forward.cpp](../src/lfm3/forward.cpp)）：在 `M=2..4` 批量与 prefill 中将 `B` 维移入面板内层并复用热 L1 权重，降低 `M=3/4` 耗时 28 ms。

下表对比 UNO Q 实板同一 `P=128` 固定前缀（`FP16 KV`, 4T `--pin`, 每项轮转 10 次，`top1_diff=0`）：

| 阶段 / 词表头（原始 CSV） | `M=1` 均值 / 中位 / P95 (ms) | `M=1` 吞吐 (均值 / 中位) | `M=1` 分项 `FFN / Conv / Proj / Head / Oth` (ms) | `M=2 / M=3 / M=4` 中位 (ms) |
|---|---:|---:|---|---:|
| P1 基线 `q6_8` ([p1_p128_q6_8.csv](../bench/results/lfm3/p1_p128_q6_8.csv)) | `184.32 / 155.13 / 294.27` | `5.43 / 6.45 tok/s` | `90.4 / 19.8 / 9.5 / 31.2 / 3.6` (中位轮) | `211.28 / 374.15 / 448.53` |
| P1 基线 `q6k8` ([p1_p128_q6k8.csv](../bench/results/lfm3/p1_p128_q6k8.csv)) | `165.00 / 154.61 / 259.16` | `6.06 / 6.47 tok/s` | `96.9 / 22.6 / 10.3 / 31.4 / 3.9` | `207.49 / 366.59 / 440.78` |
| **P2 终版 `q6_8` ([p2_p128_q6_8.csv](../bench/results/lfm3/p2_p128_q6_8.csv))** | **`138.42 / 137.66 / 141.75`** | **`7.22 / 7.26 tok/s`** | **`77.87 / 17.24 / 8.14 / 31.59 / 3.58`** | `208.78 / 342.36 / 472.61` |
| **P2 终版 `q6k8` ([p2_p128_q6k8.csv](../bench/results/lfm3/p2_p128_q6k8.csv))** | **`140.86 / 139.12 / 156.08`** | **`7.10 / 7.19 tok/s`** | `78.95 / 17.24 / 8.30 / 32.84 / 3.52` | **`207.83 / 338.10 / 412.80`** |

> `q6_8` 默认路径 `M=1` 中位由 `155.13 ms` 降至 **`137.66 ms`（-17.47 ms, +12.7%）**，FFN 降至 `77.87 ms`（较首版 `92.57 ms` 节省 **14.70 ms**），全部 50 次测量 `top1_diff = 0`。

### 7.3 UNO Q 终版端到端实测（`unoq_v2_final.log`, `QAD-Q4_0`, `q6_8`）

完整原始输出留档于 [unoq_v2_final.log](../bench/results/lfm3/unoq_v2_final.log)。与 MiniCPM5 规律一致，在 UNO Q 上省略 `--pin` 由 Linux 调度器动态避开 CPU 0 中断抖动，吞吐优于 `--pin`。

| 实板工作负载（`QAD-Q4_0`, 4T） | Prefill | 解码吞吐 | 单步延迟 | 说明 |
|---|---:|---:|---:|---|
| **128-token 中文持续解码（不绑核，推荐）** | `11.29 tok/s` (`3.45 s`) | **7.05 tok/s** | **141.87 ms/tok** | `P=39, D=128`，较首版 `6.32 tok/s` 提速 **+11.6%** |
| 128-token 中文持续解码（`--pin` 绑核） | `11.75 tok/s` (`3.32 s`) | **7.02 tok/s** | **142.43 ms/tok** | 绑核与不绑核均稳定突破 **7.0 tok/s** |
| **4 题未见对话（中 / 英 / C 代码 / JSON，不绑核）** | `11.35–11.93 tok/s` | **6.97 / 7.10 / 7.20 / 6.84 tok/s** | **142.11 ms/tok** | **合并 238 tok / 33.82 s = `7.037 tok/s`** |
| 原样复制题 `M=1`（`P=88, D=63`，不绑核） | `12.19 tok/s` (`7.22 s`) | **6.94 tok/s** | **144.01 ms/tok** | 单步基准 |
| **原样复制题 `--spec-lookup 3`（不绑核）** | `12.13 tok/s` (`7.26 s`) | **8.63 tok/s** | **115.94 ms/tok** | **+24.4% 提速**，`15` 轮 `45/45 = 100.0%` 接受，逐字符完全一致 |

### 7.4 P3 多位置 `M=2/3/4` 实验、负对照回退与 10 tok/s 评估

- **负对照记录（已回退）**：在 P3 中尝试以 C++ 嵌套 `p/half` 循环构造 `BlockA8Pair` 的 `M=2` 核（[p3_p128_q6_8.csv](../bench/results/lfm3/p3_p128_q6_8.csv)、[p3_p128_q6k8.csv](../bench/results/lfm3/p3_p128_q6k8.csv)），实板 `verify_m2` 反而由 `208.78 / 207.83 ms` 退化至 `227.36 / 220.87 ms`（**+13–19 ms**，源于 Cortex-A53 双行内层循环寄存器压力增大）。按 v2 验收原则已完全回退，保留原 `M=2` 核与 `M=1` `BlockA8Pair` 流水线核。
- **10 tok/s 可行性判定**：终版 `P=128` 实板最优验证耗时（`q6k8`）为 `V_2 = 207.83 ms`、`V_3 = 338.10 ms`、`V_4 = 412.80 ms`（`q6_8` 为 `208.78 / 342.36 / 472.61 ms`），三档均略高于 `100·M` ms（`200 / 300 / 400 ms`），意味着在当前目标端验证耗时下，即使全中且草稿零成本，多位置推测在普通未见题上仍无足够预算达到 10 tok/s（仅在复制题高命中下可突破至 **8.63 tok/s**）。按 [docs/lfm3-v2-plan.md](lfm3-v2-plan.md) §4.2 准入规则，**继续保持 `--spec-lookup 0` 为默认值，暂不引入 DSpark / DFlash2 外部草稿**。

### 7.5 P4 长上下文 `P=2048` 实板对照与热态观测

终版二进制在 UNO Q 实测 `P=2048`（`q6_8`, 4T `--pin`, 5 次轮转，`top1_diff=0`）：

| `P=2048` KV 精度（原始 CSV） | `M=1` 中位 / 均值 / P95 (ms) | `M=1` 吞吐 (中位) | `other/GQA` (ms) | `verify M=2 / M=3 / M=4` 中位 (ms) | `commit_ms` |
|---|---:|---:|---:|---:|---:|
| FP16 ([p4_p2048_fp16.csv](../bench/results/lfm3/p4_p2048_fp16.csv)) | `158.11 / 158.83 / 161.40` | **6.32 tok/s** | `23.70` | `242.81 / 392.29 / 506.41` | `3.94–4.46` |
| **全局 Q8 / 滑窗 FP16 ([p4_p2048_q8.csv](../bench/results/lfm3/p4_p2048_q8.csv))** | **`156.60`** (rep1 均 `158.66`, P95 `159.45`) | **6.39 tok/s** | **`21.21`** | **`241.71 / 387.71 / 488.74`** | **`2.01–2.37`** |

> 在 `P=2048` 下，全局 `Q8_0` 不仅节省约 44% KV 内存、将 `commit_ms` 减半，而且 `M=1` 与 `M=2/3/4` 均略快于 FP16（`diff=0`）。10 分钟以上连续实板测试结束后，温度 `56.9–58.8 °C`，`MemAvailable = 3,324 MiB`，`Swap = 134 → 137 MiB`，无 OOM 或异常换页。
