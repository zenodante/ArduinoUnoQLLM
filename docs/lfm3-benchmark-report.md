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

---

## 8. Prefill 优化实板验收（P0–P6）：A53 零溢出 `M=8` Signed-W 汇编、`B=16 + K_sub=768`、P4 双查询 GQA 与 P5 多边界前缀缓存

按 [docs/lfm3-prefill-plan.md](lfm3-prefill-plan.md) 在 `main` 分支完成 **P0–P6 全阶段实施与 UNO Q 4 GB 实板验证**。所有结果均在真实 Arduino UNO Q（4 核 Cortex-A53 @ `2.016 GHz`，4 线程不绑核，官方 `LFM3-1.7B-QAD-Q4_0.gguf`，`q6_8` 词表头，`--spec-lookup 0`，开启尾层裁剪，固定 `FP16 KV` / `Auto KV`）上通过同进程零额外内存 ABBA 驱动 [bench/lfm3_prefill_bench.cpp](../bench/lfm3_prefill_bench.cpp) 实测，原始逐轮 CSV 与日志全部留档于 `bench/results/lfm3/prefill/unoq/`。

### 8.1 P0 基线剖面与算子瓶颈分解

在 `StepTiming` 中新增 `ffn_gu_ms`、`ffn_down_ms` 与 `gqa_ms` 分项计时（受 `if (timing)` 守卫，关闭详细计时时墙钟零开销），并在 `lfm3_cli` 中独立输出 `[profile prefill ms]`（即使 `max_tokens=1` 或 `N=0`）。

| 工况（`B=8, M=2`, `FP16 KV`, 4T 不绑核） | `prefill_ms` 中位 | 吞吐 | `FFN (GU / Down)` | `ShortConv` | `Attn Proj` | `GQA` | `Head` | `Other` | 原始日志 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 清洁 ABBA 基线 `P=39 / 128 / 168`（`profile=1`, `n=4`） | `3,216.5 / 10,398.3 / 13,631.6 ms` | `12.13 / 12.31 / 12.32 tok/s` | **72.4%** (`47.9% / 24.6%`) | **15.1%** | **7.7%** | `0.4–1.1%` | `0.3–1.1%` | `3.4%` | [p3_final_prof_abba2.log](../bench/results/lfm3/prefill/unoq/p3_final_prof_abba2.log) |
| 首轮长序列剖面 `P=39..512`（含热/系统抖动慢样本） | `3,410.0 .. 56,546.1 ms` | `11.44 .. 9.05 tok/s` | `72.1–71.2%` | `15.2–15.0%` | `7.8–7.6%` | `0.4–3.5%` | `1.2–0.1%` | `3.4–2.7%` | [p0_baseline_profile.log](../bench/results/lfm3/prefill/unoq/p0_baseline_profile.log) |
| 长上下文基线 `P=2048`（`FP16 KV` / `Auto KV`） | `187,154.4 / 187,023.1 ms` | `10.94 / 10.95 tok/s` | `64.5%` (`42.7% / 21.8%`) | `13.6%` | `6.9%` | **11.6%** | `0.0%` | `3.4%` | [p0_baseline_2048_fp16.log](../bench/results/lfm3/prefill/unoq/p0_baseline_2048_fp16.log) |

**关键结论**：
1. 在 `P=39..168` 常用提示下，**95.2%** 的 prefill 耗时集中在 `Q4_0 Super8` 矩阵乘（FFN **72.4%** + ShortConv **15.1%** + Attn Proj **7.7%**），且在 `B=8` 下权重复用充分，瓶颈是 **Cortex-A53 64-bit NEON 计算吞吐**而非 DRAM 带宽。
2. 在 `P=2048` 下，`GQA` 占比达到 **11.6%**（超过 P4 计划 `>= 10%` 的启动门槛），触发 P4 双查询全局 GQA 优化。
3. 首轮连续长扫 [p0_baseline_profile.log](../bench/results/lfm3/prefill/unoq/p0_baseline_profile.log) 保留慢样本以供复查；所有阶段演进判决均采用**同进程 ABBA 轮转**（每轮在同一热态下交错执行基线与候选），彻底消除跨进程抖动。

### 8.2 P1–P3 逐级消融与负对照（UNO Q 同进程 ABBA，`P=168`, `FP16 KV`）

新增独立 A53 prefill 微内核头文件 [src/kernels/neon/lfm3_prefill_a53.hpp](../src/kernels/neon/lfm3_prefill_a53.hpp)（与 Gemma 4 `q4_0_common.hpp` 完全隔离），所有开关均可由 `EngineOptions` 与 CLI 参数独立回退至 P0 基线（`--chunk-size 8 --prefill-tile 2 --no-prefill-asm --no-prefill-a8x4 --no-prefill-shared-proj --prefill-down-sub-ktile 1536 --no-prefill-gqa-dual`）。

| 阶段 / 候选配置 | 核心改动 | `P=168` 相对上步 | `P=168` 吞吐 | `P=168` FFN 变化 | `max_logit_diff` | 裁决与原始日志 |
|---|---|---:|---:|---:|---:|---|
| P0 基线 (`B=8, M=2`) | 原 `Super8` `M=2` 路径 | — | `12.21–12.32 tok/s` | — | `0` | 基线 |
| **P1 `M=4` GU-only / Down-only** | C++ 四行共享解包分拆对照 | `-3.85% / -2.23%` | `12.71 / 12.51 tok/s` | `GU -8.08% / Down -9.15%` | `0` | 两处均有显著收益 ([p1_abba_m4_gu.log](../bench/results/lfm3/prefill/unoq/p1_abba_m4_gu.log), [p1_abba_m4_dn.log](../bench/results/lfm3/prefill/unoq/p1_abba_m4_dn.log)) |
| **P1 `M=4` Both** | FFN Gate/Up + Down 均启用 C++ `M=4` | **`-6.48%`** (vs P0) | `13.05 tok/s` | **`-8.93%`** (`GU -8.88% / Dn -9.04%`) | `0` | **通过 P1 门槛**（`FFN≥5%, total≥3%`），[p1_abba_m4_both.log](../bench/results/lfm3/prefill/unoq/p1_abba_m4_both.log) |
| *负对照：C++ `M=8`* | 8 行 C++ 共享解包（Zig A53 65 spills / 78 reloads） | **`+6.15%`** (vs P0) | `11.47 tok/s` | `+8.80%` | `0` | **淘汰**（寄存器溢出），[p1_abba_m8_ctrl.log](../bench/results/lfm3/prefill/unoq/p1_abba_m8_ctrl.log) |
| P2 纯汇编 `M=4` (`BlockA8`) | 手写 A53 `M=4` 汇编（未改激活布局） | `-0.47%` (vs P1) | `12.97 tok/s` | `-0.61%` | `0` | 定位四路分散指针/标量加载瓶颈，[p2_abba_m4_asm.log](../bench/results/lfm3/prefill/unoq/p2_abba_m4_asm.log) |
| **P3.1 `BlockA8x4` + `M=4` 汇编** | 160B 连续 4-token 激活块（向量化 4-lane scale/`sum8`） | **`-4.52%`** (vs P2) | `13.47 tok/s` | **`-6.44%`** (`Dn -10.83%`) | `0` | **保留**（与 `quantize_a8_neon` 逐 bit 精确一致），[p31_abba_m4_a8x4.log](../bench/results/lfm3/prefill/unoq/p31_abba_m4_a8x4.log) |
| **P2+P3.1 零溢出 `M=8` 汇编** | 32 寄存器全覆盖、单次解包服务 8 token | **`-1.64%`** (vs `M=4 a8x4`) | `13.69 tok/s` | `-2.34%`（累计 **`-15.27%`** vs P0） | `0` | **通过 P2 门槛**（`FFN≥15%`），[p2_abba_m8_a8x4_asm.log](../bench/results/lfm3/prefill/unoq/p2_abba_m8_a8x4_asm.log) |
| **P3.4 全投影推广 (`All-Proj`)** | `M=8 a8x4` 推广至 ShortConv `in_proj`/`out_proj` 与 Attn `qkvg`/`o_proj` | **`-2.27%`** (`P=128: -3.01%`) | `14.10 tok/s` (`P=128: 14.16`) | Conv/Proj 大幅下降 | `0` | **保留**，[p34_abba_all_proj.log](../bench/results/lfm3/prefill/unoq/p34_abba_all_proj.log) |
| **Signed-W 零停顿 `M=8S` + 并行 Norm** | 权重解包一次转为 `[-8..+7]` 省去 8 路 `sum8` 减法与加载，归约全部隐藏于下一 token 的 16 条 `smull/smlal`；4 核并行 Norm/Quant | **`-19.62%`** (vs P0，`B=8`) | **`15.27 tok/s`** (`P=128: 15.34`) | **`-21.43%`** (`Dn -26.85%`) | `0` | **首次突破 15 tok/s 目标**，[p3_abba_m8s_vs_p0.log](../bench/results/lfm3/prefill/unoq/p3_abba_m8s_vs_p0.log) |
| **P3.2 `B=16`（`K=1536`）** | 外层分块由 8 增至 16（`W_gu` 复用加倍） | `-1.53%` (`P=128: -2.61%`) | `15.43 tok/s` (`P=128: 15.50`) | `GU -2.45%`，但 `Dn +3.65%`（L1D 溢出） | `0` | 暴露 `B=16` Down 激活超出 32 KiB L1D，[p32_abba_b8_vs_b16.log](../bench/results/lfm3/prefill/unoq/p32_abba_b8_vs_b16.log) |
| **P3.2 `B=16` + 逻辑 `K_sub=768` + GU L1 分组** | Down 物理 1536 条带内零重排切分为 `K_sub=768`（16×768=15 KiB 驻留 L1D，优于 `K_sub=512` `15.63 tok/s`）；GU 按 `≤8` token 分组复用热 L2 权重 | **`-2.22%`** (vs `K=1536`) | **`15.73 tok/s`** | **`Dn -6.77%`** | `0` | **终版默认**（[p32_abba_k768.log](../bench/results/lfm3/prefill/unoq/p32_abba_k768.log), [p32_abba_k512.log](../bench/results/lfm3/prefill/unoq/p32_abba_k512.log)） |
| *负对照：P3.3 `AdaptTail`* | 将 `N=33` 尾块 `8+1` 合并为 `9` | **`+1.00%`** (`P=33: 2236.7→2259.0 ms`) | `14.61 vs 14.75 tok/s` | `+0.53%` | `0` | **默认关闭**（独立 `B=1` 走 `BlockA8Pair` 融合核更快），[p33_abba_tail.log](../bench/results/lfm3/prefill/unoq/p33_abba_tail.log) |

### 8.3 终版 10-trial 墙钟 ABBA=5 与全量 128k Logit 验收

主判据使用关闭详细计时（`profile=0`）的墙钟，每配置 **10 次实测（`ABBA=5`）**；另行运行 `profile=1, check_logits=1`（`ABBA=2`）核验每个长度末位全部 128,000 个 logits 逐元素零误差。

| 提示长度 | 口径 | P0 基线 (`B=8, M=2`) 中位 / P95 | 终版默认 (`B=16, M=8S, a8x4, K_sub=768`) 中位 / P95 | 吞吐变化 | 耗时降幅 | `max_logit_diff` |
|---|---|---|---|---:|---:|---:|
| **`P=39`** | **墙钟 ABBA=5 (`n=10`)** | `3,227.55 / 3,257.06 ms` | **`2,612.72 / 2,629.51 ms`** | `12.08 →` **`14.93 tok/s`** | **`-19.05%`** | `0` (`top1_diff=0`) |
| **`P=88`** | **墙钟 ABBA=5 (`n=10`)** | `7,138.95 / 7,235.22 ms` | **`5,576.97 / 5,612.11 ms`** | `12.33 →` **`15.78 tok/s`** | **`-21.88%`** | `0` (`top1_diff=0`) |
| **`P=128`** | **墙钟 ABBA=5 (`n=10`)** | `10,446.69 / 10,522.62 ms` | **`8,082.85 / 8,133.84 ms`** | `12.25 →` **`15.84 tok/s`** | **`-22.63%`** | `0` (`top1_diff=0`) |
| **`P=168`** | **墙钟 ABBA=5 (`n=10`)** | `13,733.73 / 13,758.03 ms` | **`10,693.20 / 10,764.76 ms`** | `12.23 →` **`15.71 tok/s`** | **`-22.14%`** | `0` (`top1_diff=0`) |
| `P=128 / 168` | Profiled + 128k Logit (`n=4`) | `10,398.30 / 13,631.63 ms` | **`7,992.10 / 10,508.83 ms`** | **`16.02 / 15.99 tok/s`** | **`-23.14% / -22.91%`** | **`0` (128,000 维全零)** |

> **热态与内存观测**（[p3_final_wall_abba5.log](../bench/results/lfm3/prefill/unoq/p3_final_wall_abba5.log) / [p3_final_prof_abba2.log](../bench/results/lfm3/prefill/unoq/p3_final_prof_abba2.log)）：全程锁频 `2.016 GHz` 无降频，温度 `44.0 → 69.8 °C`，`VmRSS = 1,140 MiB`，`MemAvailable = 3,347 MiB`（`3.27 GiB`），`majflt = 0`，`SwapFree` 不变；FFN 在 `P=128/168` 累计降低 **`-24.58% / -24.39%`**（其中 Down 降低 **`-28.02% / -28.44%`**），全面达成并超越 P3 `≥ 15 tok/s` 目标。

### 8.4 P4 长上下文双查询全局 GQA（`P=2048`, `FP16 KV`）

针对 6 层全局 GQA（4 个 KV 头 × 4 路 Q 头），在 [lfm3_kernels.cpp](../src/kernels/neon/lfm3_kernels.cpp) 新增 `dot_{fp16,q8,f32}_8heads_128`、`accum_v_{fp16,q8,f32}_8heads_128` 与 `run_gqa4_group_dual_global`，使同一块内的相邻 2 个查询位置共享全部 8 个 Q 头对公共历史前缀 `t < pos0` 的一次 KV 加载，严格保留 256-token 块归约次序（零数值漂移）与滑窗回绕保护。

| `P=2048` 配置（`B=16, M=8S, FP16 KV`, ABBA） | `prefill_ms` 中位 | 吞吐 | `GQA` 占比 / 估算耗时 | 相对上步 | 相对 P0 (`187.15 s`) | `max_logit_diff` |
|---|---:|---:|---:|---:|---:|---:|
| P0 基线 (`B=8, M=2`, 单查询 GQA) | `187,154.42 ms` | `10.94 tok/s` | `11.6%` (`~21.7 s`) | — | — | `0` |
| P3 终版 + 单查询 GQA (`GQA_single`) | `149,322.21 ms` | `13.72 tok/s` | `14.5%` (`~21.6 s`) | — | `-20.21%` | `0` |
| **P4 终版 + 双查询 GQA (`GQA_dual`)** | **`142,654.72 ms`** | **`14.36 tok/s`** | **`10.7%` (`~15.2 s`, `-29.5%`)** | **`-4.47%`** | **`-23.78%`** | **`0`** |

> 超过 P4 保留门槛（`≥ -3%`），已默认开启（可通过 `--no-prefill-gqa-dual` 回退）。完整日志见 [p4_abba_2048_fp16.log](../bench/results/lfm3/prefill/unoq/p4_abba_2048_fp16.log)，峰值温度 `68.5 °C`，`MemAvailable = 3,321 MiB`，`majflt = 0`。

### 8.5 P5 多边界前缀快照缓存（`PrefixSnapshotCache`）

在 [session.hpp](../src/lfm3/session.hpp) / [session.cpp](../src/lfm3/session.cpp) 与 `Engine::generate_from_prompt` 中实现进程内多边界前缀快照缓存：支持按系统提示与多轮对话边界建立只读快照，最长精确前缀匹配（永不截断短卷积/滑窗状态），全局 KV 采用 COW 页级共享去重统计内存，支持 LRU 淘汰、固定钉住（pin）以及非贪心/惩罚采样下的安全冷算回退。实板测速见 [p5_prefix_cache_unoq.log](../bench/results/lfm3/prefill/unoq/p5_prefix_cache_unoq.log)：

| 场景（UNO Q 4T, `FP16 KV`） | 复用 `R` + 新增 `N` | 冷算 TTFT | 命中后 TTFT | 提速倍数 | 恢复延迟 | 缓存占用（Conv/SWA + 共享全局页） | 64 步续写差异 `cont_diff` |
|---|---:|---:|---:|---:|---:|---|---:|
| 系统提示续写 (`sys128_add20`) | `128 + 20` | `9,374.69 ms` | **`1,410.05 ms`** | **6.6×** | `1.57 ms` | `6.11 MiB` (`3.11 + 3.00`, 6 页) | **`0`** |
| 多轮分叉续写 (`turn253_add11`) | `253 + 11` | `16,777.86 ms` | **`939.30 ms`** | **17.9×** | `1.78 ms` | `12.23 MiB` (`6.23 + 6.00`, 12 页) | **`0`** |
| 长文档多问 (`long2040_add16`) | `2,040 + 16` | `141,893.52 ms` | **`1,249.37 ms`** | **113.6×** | `1.84 ms` | `39.35 MiB` (`9.35 + 30.00`, 60 页) | **`0`** |
| 完全命中 (`exact_hit_128`) | `128 + 0` | — | **`2.11 ms`**（首可见字符 **`2.12 ms`**） | — | `~2.1 ms` | 复用已有快照 | **`0`** |
| 前缀失配 (`mismatch_40`) | `0 + 40` | — | `2,471.61 ms`（干净冷算回退） | — | `0 ms` | — | **`0`** |

> 3 条跨长度快照（含 `2040` token 长前缀）总缓存仅占 `39.35 MiB`，实板结束时 `MemAvailable = 3,259 MiB`，`majflt = 0`。

### 8.6 P6 剩余瓶颈与 Cortex-A53 屋顶线评估

在终版 `15.84 / 15.71 tok/s`（`P=128 / 168`）下，各部分耗时占比与 P0 相比仍以 `Q4_0` 矩阵乘为主（FFN `71.0%` + ShortConv `15.4%` + Attn Proj `8.0%` = **94.4%**）。以实测 `Down` 投影为例（`P=168`, 24 层 × `168 × 2048 × 7680` = `5.86 × 10^10` MACs，实测 `2,389.5 ms`）：
- 四核 2.016 GHz 总周期为 `1.927 × 10^10` cycles，**实测有效吞吐已达 `3.03 MACs/cycle/core`**。
- 我们的 Signed-W 零停顿 `M=8` 汇编对每 `1,024` MACs 仅发射 `201` 条 128-bit NEON 指令（`128` MAC + `56` 归约/FMA + `17` 共享解包）；Cortex-A53 为 64-bit 宽度双发射顺序核（无 ARMv8.2 `SDOT`），128-bit `smull/smlal` 稳态发射率约为 `1.68–1.85 cycles/inst`，理论峰值上限约 `3.05–3.35 MACs/cycle/core`。
- **结论**：当前核心已跑出 Cortex-A53 ARMv8.0 硬件屋顶线的 **>90%**。在不更换量化格式（突破 Q4_0 的 32 元素块标尺粒度）的前提下，P6 的 18–20 tok/s 探索目标已超出硬件 `smull/smlal` 指令极限；工程上保持当前 `15.7–16.0 tok/s` 无缓存终版，并通过 P4（长文 `-4.47%`）与 P5（重复前缀 `6.6–113.6×`）覆盖长输入与多轮对话场景。

### 8.7 第 7 节全量零回归验证（Host + UNO Q 实板）

1. **多引擎编译与双模型主机回归**：`make host minicpm5-host lfm3-host lfm3-a53` 零错误零警告；`make test-lfm3`（含新增永久用例 `6k` 边界长度 `N=1..39`/跨 256/未来输入不变性、`6l` P5 `PrefixSnapshotCache` 多边界/COW 页去重/分叉隔离/LRU/64 步精确续写）在 `LFM3-1.7B-QAD-Q4_0.gguf` 与 `LFM3-1.7B-Q4_K_M.gguf` 上均输出 `ALL_LFM3_TESTS_PASS` + `LFM3_C_API_PASS`。
2. **UNO Q 状态一致性检查**（[section7_state_check_unoq.log](../bench/results/lfm3/prefill/unoq/section7_state_check_unoq.log)）：`batch8/steps`、`future_change`、`verify4/steps`（FP32/FP16/Q8）、`greedy P=32`、`auto48/16+32`、`snapshot_rng_replay=1`、策略拒绝测试**全部精确 `0` 误差**。
3. **UNO Q 单步与多位置验证零退化**（[section7_verify_probe_unoq.csv](../bench/results/lfm3/prefill/unoq/section7_verify_probe_unoq.csv)，`P=128, q6_8, FP16`）：`M=1` `default = 139.26–141.07 ms`（`7.09–7.18 tok/s`），`M=2/3/4 = 211.5 / 342.2 / 427.9 ms`，全部 15 轮 `top1_diff = 0`。
4. **UNO Q 真实 CLI 端到端与回退一致性**（[section7_cli_zh_unoq.log](../bench/results/lfm3/prefill/unoq/section7_cli_zh_unoq.log)、[section7_cli_fallback_unoq.log](../bench/results/lfm3/prefill/unoq/section7_cli_fallback_unoq.log)，`P=32, D=128` 中文生成）：默认与 P0 回退开关输出逐字完全一致，持续解码达 **`7.00 tok/s`（`142.76 ms/tok`）**（与 v2 `7.05 tok/s` 偏差仅 `0.7%`，远低于 `2%` 门槛）。注：冷进程单次 CLI 首次触碰 mmap 打包权重时包含缺页时间（`P=32` 冷启动约 `2.72 s` / `11.75 tok/s`），热模型实测见 §8.3（`P=39: 14.93 tok/s`，`P=128/168: 15.84 / 15.71 tok/s`）。
