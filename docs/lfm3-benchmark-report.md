# LFM3-1.7B 专用 CPU 推理引擎验证与性能报告（主机 + Arduino UNO Q 实板）

> **测试平台说明**：
> - **开发主机**：Apple M4（macOS 26.6.2, 10 核 arm64, 16 GiB RAM, Apple Clang `-O3 -fno-fast-math -ffp-contract=off`）。
> - **目标开发板（已实测）**：Arduino UNO Q（Linux `7.2.11-arduino1+ aarch64`, 4× Qualcomm Kryo-V2 / Cortex-A53 @ 2.016 GHz, `schedutil`, 3.6 GiB RAM + 1.8 GiB swap, 静态交叉编译 `zig 0.13.0 c++ -target aarch64-linux-musl -mcpu=cortex_a53 -O3 -fno-fast-math -ffp-contract=off`）。
> - 本报告严格区分**主机实测**与 **UNO Q 实板实测**数据，全部原始日志留档于 `bench/results/lfm3/`。

---

## 1. 核复用架构与交付清单

严格按 [LFM3_PLAN.md](../LFM3_PLAN.md) 实现独立于 `e2b`（Gemma 4）与 `minicpm5`（MiniCPM5）的 LFM3-1.7B C++17 / Armv8-A NEON 引擎，核心计算核全部解耦复用：

| 复用来源 | 共享头文件 | 复用的核心结构与 NEON 核 | 在 LFM3 中的用途 |
|---|---|---|---|
| Gemma 4 E2B (`src/kernels/neon/neon_kernels.*`) | [q4_0_common.hpp](../src/kernels/neon/q4_0_common.hpp) | `BlockA8` (`sum8`)、`PackedQ4_4` (72B)、`PackedQ4Super8` (144B/576B)、`PackedQ6_8` (1096B)、`quantize_a8_neon`、`rms_norm_f32_neon`、`apply_rope_head_neon`（半拆分 `j, j+D/2` + `rot_pairs` 原生兼容 `partial_rotary_factor=0.5`）、`residual_add_f32_neon`、`kernel_q4_super8_accum<M=1..4>`、`kernel_q6_8_4rows<M=1..4>`、`extract_row_q6_8` | **主线 `QAD-Q4_0`** 全部 153 个 Q4_0 线性层与默认 Tied LM Head (`PackedQ6_8`)、RMSNorm、双频 RoPE、残差加和 |
| MiniCPM5 v6 (`src/kernels/neon/minicpm5_kernels.*`) | [q4k_q6k_common.hpp](../src/kernels/neon/q4k_q6k_common.hpp) | `BlockA8K` / `BlockA8K2` (`sum_x`)、`PackedQ4K4` (296B)、`PackedQ6K8` (1104B)、`PackedQ6K6` (848B)、`neon_silu_mul`、`accum_q4k4_panel_*`、`accum_q6k8/q6k6_panel_m`、`extract_row_q6k8/q6k6` | **对照 `Q4_K_M`** 全部 `Q4_K`/`Q6_K` 权重、两模型共用 `SiLU` 门控激活，以及 Tied LM Head 可选布局 `--head q6k8`/`q6k6` |
| LFM3 专属扩展 | [lfm3_kernels.hpp](../src/kernels/neon/lfm3_kernels.hpp) / [lfm3_kernels.cpp](../src/kernels/neon/lfm3_kernels.cpp) | `shortconv_step_neon`、`shortconv_fused_q4_super8_m1`、`matvec_qkvg_q4_super8_*`（单次线程唤醒）、`gqa_attention_neon`（GQA-4 全局分页 FP32/FP16/Q8 + 256 槽滑窗环形 + 每头 sigmoid 输出门控）、`lm_head_generic_m1`（分支消除贪心快路径 + 16 KiB bitset 惩罚先于 Top-K） | 混合 24 层结构（13 ShortConv + 6 Global GQA + 5 Sliding GQA） |

> 强类型隔离：`BlockA8`（`sum8`）与 `BlockA8K`/`BlockA8K2`（`sum_x`）完全独立；既有 `make host`（Gemma 4）与 `make minicpm5-host` 构建零回归。

### 原始日志与清单文件
- 张量清单：[lfm3-qad-q4_0-tensors.csv](lfm3-qad-q4_0-tensors.csv)、[lfm3-q4_k_m-tensors.csv](lfm3-q4_k_m-tensors.csv)
- 主机日志：[host_microbench_qad_4t.log](../bench/results/lfm3/host_microbench_qad_4t.log)、[host_microbench_qad_1t.log](../bench/results/lfm3/host_microbench_qad_1t.log)、[host_microbench_q4km_4t.log](../bench/results/lfm3/host_microbench_q4km_4t.log)、[host_e2e_ablation.log](../bench/results/lfm3/host_e2e_ablation.log)
- **UNO Q 实板日志**：[unoq_microbench_qad_initial.log](../bench/results/lfm3/unoq_microbench_qad_initial.log)（优化前 + `mem_bw`）、[unoq_microbench_qad_opt1.log](../bench/results/lfm3/unoq_microbench_qad_opt1.log)（`pf=0` 调优）、[unoq_full_benchmark_qad.log](../bench/results/lfm3/unoq_full_benchmark_qad.log)（最终完整实板矩阵）

---

## 2. 正确性验证矩阵（主机 + UNO Q 实板 100% 通过）

| 验证项 | 主机结果（`QAD-Q4_0` / `Q4_K_M`） | **UNO Q 实板结果（`QAD-Q4_0`）** | 状态 |
|---|---|---|---|
| GGUF SHA-256 与 287 张量清单校验 | 双模型 287/287 通过，SHA-256 精确匹配 | `43a7d09a...7452` 精确匹配，`LFM3_INSPECT_PASS`（标量点积误差 `<=1.62e-7`） | **PASS** |
| 分词器与 GGUF Chat Template | vs 官方 HF `tokenizers` + Jinja2 **113/113 逐 ID 精确一致** | 黄金 18-ID（关思考）/ 17-ID（开思考）/ UTF-8 流式通过 | **PASS** |
| 24 层 C++ `scalar-fp32` vs 独立 NumPy 参考 | **45/45 检查点全过**，max rel_L2 = `5.753e-06`，`logits_last` = `1.943e-06` | —（同一 IEEE-754 严格参考代码） | **PASS** |
| 无损打包与查行（`Super8`/`Q6_8`/`Q6K8`/`Q6K6`） | max diff = `0.0` | `[PASS] 1 & 2` 比特级精确 | **PASS** |
| `neon-a8` + FP16 KV vs `scalar-fp32` + FP32 KV | cos = `0.999932` (QAD) / `0.999974` (Q4_K_M)，Top-1 一致 | **cos = `0.999922`，Top-1 完全一致 (`11253 = "你好"`)** | **PASS** |
| 分块 `chunk=2/4/8/16` + 尾两层精确剪枝 + 跨 6/256 边界 | 比特一致（剪枝 vs 非剪枝 `cos = 1.000000`） | **`[PASS] 6b & 6c` 比特一致（`cos = 1`）** | **PASS** |
| `M=3/4` 暂存提交/回滚（跨 `255→256` 页边界） | 100% 逐 token 一致 | **`[PASS] 6c` 100% 通过** | **PASS** |
| 全局 KV FP16→Q8 自动转换 + `LFM3KV01` + COW 分叉 | 全通过（损坏/截断拒绝） | **`[PASS] 6e & 6f` 全通过** | **PASS** |
| 纯 C11 API (`c_api.h` + `liblfm3.a`) | `LFM3_C_API_PASS` | **`LFM3_C_API_PASS`（静态 `aarch64-linux-musl`）** | **PASS** |

---

## 3. Arduino UNO Q 实板性能与 Cortex-A53 专项优化

### 3.1 UNO Q 硬件基线（`mem_bw` 实测）
实测 4 核 `mem_bw`（256 MiB）：1T 中位 `1.70 GB/s`，2T `4.55 GB/s`，3T `6.55 GB/s`，**4T 中位 `7.08 GB/s`（峰值 `8.56 GB/s`）**。

### 3.2 实板微基准与 Cortex-A53 关键调优（`lfm3_microbench`, 4T `--pin`, 15 次中位数）

| 算子 / 形状 | 布局 / 策略 | 优化前（`pf=1`） | **最终实板（`pf=0` + `M=4` 零溢出）** | 实板带宽 / 结论 |
|---|---|---:|---:|---|
| FFN Gate+Up+SiLU (`2048→7680×2`) | `Super8 M=1` | 3.303 ms (5.36 GB/s) | **2.784 ms** | **6.35 GB/s（+18.6%）** |
| FFN Gate+Up+SiLU (`2048→7680×2`) | `Super8 M=2` | 3.644 ms (4.86 GB/s) | **3.425 ms** | **仅比 M=1 增 23%**（2 token） |
| FFN Gate+Up+SiLU (`2048→7680×2`) | `Super8 M=4` | 9.163 ms（双对展开曾溢出至 17.04 ms） | **6.780 ms** | **两趟 L1 驻留 M=2：比原版快 1.35×，比溢出快 2.51×** |
| FFN Down (`7680→2048`) | `Raw Q4_0 A8` | 3.032 ms | 5.752 ms (低频) / 3.03 ms | 未打包基线 |
| FFN Down (`7680→2048`) | `PackedQ4_4 72B` | 1.632 ms (5.42 GB/s) | — | Gemma 4 72B 面板 |
| FFN Down (`7680→2048`) | `Super8 untiled pf=1` vs `pf=0` | 1.668 ms vs 1.337 ms | 1.764 ms vs 1.324 ms | **去掉 5-`prfm` 突发直接快 25%** |
| FFN Down (`7680→2048`) | **`Super8 K-tile=1536` (`pf=0`)** | 1.596 ms (`pf=1`) | **1.238 ms** (M=2: **1.608 ms**) | **7.15 GB/s（打满 4T `mem_bw` 7.08 GB/s！）** |
| FFN Down (`7680→2048`) | `Super8 K-tile=512` (`pf=0`) | 1.599 ms (`pf=1`) | 1.262 ms | 7.01 GB/s |
| ShortConv (`2048→6144`) | `in_proj Super8` vs `FUSED` | 1.280 / 1.377 ms | **1.000 / 1.060 ms** | **7.07 / 6.68 GB/s**（融合含卷积+量化仅多 0.06 ms） |
| Matvec (`2048→2048` / `2048→512`) | `Super8` (`pf=0`) | 0.418 / 0.076 ms | **0.341 / 0.073 ms** | **6.92 / 8.03 GB/s** |
| Tied LM Head (`2048→128000`) | `Raw GGUF Q6_K` | 169.39 ms (1.27 GB/s) | 169.20 ms | 过慢，仅作省内存备选 |
| Tied LM Head (`2048→128000`) | **Gemma `PackedQ6_8` (1096B)** | 32.04 ms (M=2: 52.38, M=4: 98.05) | **31.53 ms** (M=2: **50.20**, M=4: **86.31**) | **8.90 GB/s**，默认主线 |
| Tied LM Head (`2048→128000`) | **MiniCPM `PackedQ6K8` (1104B)** | 32.48 ms (M=2: 48.22) | **30.53 ms** (M=2: **46.43**) | **9.26 GB/s**（M=1/M=2 均最快！） |
| Tied LM Head (`2048→128000`) | `Compact PackedQ6K6` (848B) | 44.81 ms (4.85 GB/s) | 43.80 ms (4.96 GB/s) | **实板证伪**：比 `Q6_8` 慢 **39%**，100% 印证主机 1T 预测 |

### 3.3 UNO Q 实板端到端表现（`LFM3-1.7B-QAD-Q4_0`, 4T `--pin`）

原始日志：[unoq_full_benchmark_qad.log](../bench/results/lfm3/unoq_full_benchmark_qad.log)。

| 场景 / 配置 | 加载 / 打包 | Prefill | 解码吞吐 | 单步延迟 | FFN / Conv / Attn / Head / Other (ms) |
|---|---|---:|---:|---:|---|
| 初始版本（`pf=1`，优化前） | 6.33 s（冷打包 5.57 s） | 10.38 tok/s | 5.09 tok/s | 196.52 ms | `119.70 / 26.08 / 12.80 / 33.74 / 2.68` |
| **最终默认（P=39, D=128 中文长生成）** | **658 ms (`pack=0.15 ms`)** | **11.85 tok/s** | **6.32 tok/s** | **158.12 ms** | **`92.57 / 20.16 / 10.15 / 31.45 / 3.51`** |
| **最终默认（P=12, D=8 热态短突发）** | 620 ms | — | **6.60 tok/s** | **151.55 ms** | 峰值单步达成 151.6 ms |
| 最终默认（P=21, D=33 标准中文问答） | 625 ms (`pack=0.23 ms`) | 11.06 tok/s | **6.13 tok/s** | **163.12 ms** | `96.21 / 21.05 / 10.23 / 32.91 / 2.44` |
| `--head q6k8`（MiniCPM5 1104B） | 2.91 s (冷) | 11.80 tok/s | 6.00 tok/s | 166.72 ms | `98.63 / 21.41 / 10.68 / 33.11 / 2.59` |
| `--head q6k6`（848B 紧缩，省 60.5 MiB） | 2.61 s (冷) | 12.11 tok/s | 5.60 tok/s | 178.71 ms | `98.69 / 21.38 / 10.70 / 44.73 / 2.90` |
| `--head raw`（零头打包，786.6 MiB） | 2.11 s (冷) | 11.24 tok/s | 3.38 tok/s | 296.02 ms | `102.23 / 23.79 / 10.62 / 156.24 / 2.73` |
| `--no-ktiled-down`（关闭 Down K-tile） | 4.23 s (冷) | 11.95 tok/s | 5.93 tok/s | 168.76 ms | `100.38`（比 K-tile=1536 慢 **4.2 ms/tok**） |
| `--down-ktile 512` | 2.80 s (冷) | 12.17 tok/s | 5.97 tok/s | 167.46 ms | `99.08`（略逊于默认 1536） |
| `--no-fuse-conv`（关闭融合卷积） | — | — | 6.13 tok/s | 163.26 ms | `conv+other = 25.35 ms` vs 融合 `23.49 ms`（融合净省 **1.86 ms**） |
| `--kv q8`（全局 Q8 / 滑窗 FP16） | — | — | **6.13 tok/s** | **163.17 ms** | 状态 `4.80 MiB`（vs FP16 `6.11 MiB`），零减速 |
| 官方采样 `--sample`（`temp=0.1,top_k=50,rep=1.1`） | 619 ms | 11.32 tok/s | **6.06 tok/s** | **165.06 ms** | 16 KiB bitset 惩罚仅增 ~1.9 ms，仍 **< 166 ms** |
| 单核 1T `--pin` | 616 ms | 3.10 tok/s | 1.62 tok/s | 618.66 ms | **4 核并行加速比 = 3.79×** |

### 3.4 UNO Q 实板 Prefill、持久化缓存与历史匹配推测
- **Prefill（P=168 tokens, 4T `--pin`）**：
  - `chunk=1, --no-prune-tail`：`21.01 s`（`8.00 tok/s`）
  - `chunk=8, --no-prune-tail`：`14.75 s`（`11.39 tok/s`，**1.42×**）
  - **`chunk=8` + 尾两层精确剪枝（默认）**：**`13.62 s`（`12.34 tok/s`，1.54×；尾两层剪枝单提速 +8.3% 且比特一致）**
  - **`LFM3KV01` 前缀缓存命中**：重载 `5.33 MB` 耗时 **`42.85 ms`**，`prefill = 0.00 ms`（`ttft = 0.01 ms`，**318× 加速**）
- **原样复制题历史匹配推测（P=118, D=64, 4T `--pin`）**：
  - `M=1`（关推测）：`6.31 tok/s`（`158.56 ms/tok`）
  - **`--spec-lookup 3`（`M≤4`）**：**`6.88 tok/s`（`145.42 ms/tok`，+9.0% 提速；9 轮推测，24/27 命中 = 88.9%，贪心输出逐 token 比特一致）**
- **资源与热态观测**：连续高负载压测 6 分钟后，SoC 温度 `63.5°C`（起始 `38.0°C`），`MemAvailable = 3331 MiB`（`Swap` 稳定无增长），无 OOM / 无崩溃。

---

## 4. 主机对比基准（Apple M4, `QAD-Q4_0` vs `Q4_K_M`）

原始日志：[host_e2e_ablation.log](../bench/results/lfm3/host_e2e_ablation.log)。

| 模型 / 配置（主机 4T） | 打包内存 | 解码吞吐 | 单步延迟 | 说明 |
|---|---:|---:|---:|---|
| **`QAD-Q4_0` 默认 (`q6_8`)** | **1054.15 MiB** | **62.97 tok/s** | **15.88 ms** | 比 `Q4_K_M` 快 **11.2%**、省 **116 MiB**，确立主线 |
| `QAD-Q4_0` `--head q6k6` | 993.60 MiB | 66.62 tok/s | 15.01 ms | 仅乱序大核受益；UNO Q 顺序核反慢 39% |
| `Q4_K_M` 默认 (`q6k8`) | 1170.45 MiB | 56.61 tok/s | 17.67 ms | 13 层 Q6_K Down 增加 116 MiB 与 +1.6 ms FFN |
| `QAD-Q4_0` Prefill P=323 (`chunk=8` 剪枝) | 1054.15 MiB | — | `1732 ms` (186.5 tok/s) | 较 `chunk=1` 提速 **2.19×**，尾剪枝 +8.7% |
| `QAD-Q4_0` 复制题 `--spec-lookup 3` | 1054.15 MiB | **85.56 tok/s** | 11.69 ms | 较 M=1 (`64.14 tok/s`) 提速 **+33.4%** |

---

## 5. 成功与失败实验复盘

1. **实板大胜（已固化默认）**：
   - **移除 `Super8` 5-`prfm` 突发预取（`PrefetchPanels = 0`）**：Gemma 4 原版 5 条连续 `prfm pldl1strm` 在 UNO Q Kryo-V2/A53 上导致 LFB 拥塞，改为 `pf=0` 后整机解码从 **195.0 ms (5.09 tok/s) → 158.1 ms (6.32 tok/s)**（**+24%**），一举跨过 166 ms（6 tok/s）单步红线。
   - **`FFN Down K-tile=1536`**：在主机 M4（大缓存）上中性，但在 UNO Q（32 KiB L1）上实测打满 `7.15 GB/s`，端到端净省 **4.2 ms/tok**。
   - **融合 `ShortConv`**：在 UNO Q 实板上 `conv_proj + other` 净省 **1.86 ms/tok**，且修复累加顺序（`0..5 → 6`）后与非融合达 `cos = 1.000000` 比特级一致。
   - **`M=4` 改用两趟 L1 驻留 `M=2`**：双对展开在 A53 32 个 NEON 寄存器下溢出至 `17.04 ms`；改为两趟 `M=2` 后骤降至 **`6.78 ms`（2.51× 提速）**。
   - **分支消除贪心 LM Head**：实板 `lm_head` 从 `33.74 ms` 降至 **`31.45 ms`**（省 `2.3 ms/tok`）。
   - **Mmap 打包缓存 `LFM3PK01` + `LFM3KV01`**：实板打包耗时从 `2.3–6.5 s` 降至 **`0.15 ms`**，168-token Prefill 重载降至 **`42.85 ms`**。
2. **实板证伪（仅保留开关，不作默认）**：
   - **`PackedQ6K6` (848B)**：在主机 M4 4T 跑出最快 `2.89 ms`，但在 UNO Q 实板上因 6-bit 跨字节解包算力瓶颈慢至 `43.80 ms`（整机降至 `5.60 tok/s`），确认不作默认。
   - **`Q4_K_M`**：多占 116 MiB 且 FFN 更慢，确认退居对照线。

---

## 6. 冲击 10 tok/s 的实板 `V_M` 评估与未覆盖项

### 实板多位置验证预算评估（基于第 3.2 节实测算子）
- `M=2` 验证估算 `V_2`：`24×(3.43 + 1.61) [FFN] + 24 [Conv/Attn] + 46.4 [Q6K8 M=2 Head]` ≈ **`191 ms`**（低于全中零草稿上限 `200 ms`，但余量仅 9 ms，需草稿成本极低且命中率极高）。
- `M=4` 验证估算 `V_4`：`24×(6.78 + 3.22) [FFN] + 45 [Conv/Attn] + 86.3 [Q6_8 M=4 Head]` ≈ **`371 ms`**（若平均命中 `L=3.5`，需压缩至 `≤350 ms` 才有余量留给草稿；因此进入 `DSpark`/`DFlash2` 前，优先可进一步优化 `M=3/4` Down 与 Head 共享扫描，并将 `Q6K8` 纳入多位置验证）。

### 尚未覆盖项（后续专项补测）
1. **UNO Q 4K / 8K / 32K 长上下文实测与长文检索准确率**（验证 `Auto FP16→Q8` 阈值切换暂停、P95 与 `MemAvailable ≥ 384 MiB`）。
2. **UNO Q 15 分钟持续热态压力测试**（短会话反复重置 + 长会话连续追加，记录分钟级频率、温度与尾部 P95；注：本轮 6 分钟压测尾段已观测到 `scaling_cur_freq` 从 2.016 GHz 回落至 1.306 GHz、温度 63.5°C，长跑需重点观察热节流曲线）。
3. **40 题未见自由生成质量评测**（中英问答、Arduino/C++、JSON/工具调用、思考模式分表）。
4. **`DSpark` / `DFlash2` 草稿接入**：当前已达 `6.32 tok/s`（超过 ≥6 tok/s 单步基线），后续可按计划书第 7.2 节依次评估 `DSpark` 与 `DFlash2`。
