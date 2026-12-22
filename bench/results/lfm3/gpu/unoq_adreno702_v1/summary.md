# Arduino UNO Q (Adreno 702 / Mesa Turnip) Vulkan Compute 验证总结 (`unoq_adreno702_v1`)

> **结论（按 [docs/lfm3-gpu-validation-plan.md](../../../../docs/lfm3-gpu-validation-plan.md) §5 决策表）**：**停止向主推理引擎迁移 GPU 后端，保留本套探测与测试代码、原始数据与物理上限结论，继续聚焦 4 核 Cortex-A53 NEON CPU 引擎。**

## 1. 测试平台与软件栈

- **硬件**：Arduino UNO Q（Qualcomm QRB2210, 4× Cortex-A53 @ 2.016 GHz + Adreno 702 `0x07000200`, 3.6 GiB RAM）
- **系统与驱动**：Debian GNU/Linux 13 (trixie), Linux `7.2.11-arduino1+ aarch64`, GLIBC `2.41`, `libvulkan1 1.4.309`, **Mesa Turnip `26.1.6-1~bpo13+1`**（`apiVersion = 1.0.354`, `driverVersion = 26.1.6`, GPU devfreq `355.2 – 844.8 MHz`）
- **构建隔离**：`make lfm3-vk-probe`（`zig 0.13.0 c++ -target aarch64-linux-gnu.2.36 -mcpu=cortex_a53`，动态链接 glibc + 运行时 `dlopen("libvulkan.so.1")`），与 `make lfm3-a53` 静态 musl 构建完全隔离；所有 13 个 GLSL 着色器均经 `glslangValidator -V --target-env vulkan1.0` 编译并通过 `spirv-val --target-env vulkan1.0` 校验（SHA-256 见 [manifest.json](manifest.json)）。
- **模型**：官方 `LFM3-1.7B-QAD-Q4_0.gguf`（SHA-256 `43a7d09a...7452`，指纹 `0x96786603f1738444`）。

## 2. G0 设备能力与真实硅片性能上限（`PASS`）

详见 [test_vk.stdout](test_vk.stdout)、[caps.stdout](caps.stdout) 与 [ops.csv](ops.csv)：

- **单元测试与错误注入（`test_vk`）**：**5/5 全部通过**（缺失 `libvulkan` 平滑回退纯 CPU、Super8/BlockA8/PackedQ6_8 位布局与整数点积 0 误差、超 `128 MiB` `maxStorageBufferRange` 绑定拒绝、非法 SPIR-V 魔数拒绝、实机哨兵 RW 往返精确一致）。
- **关键设备限制**：统一内存堆 `1833.84 MiB`（`memType[0]` coherent WC，`memType[1]` cached），`maxStorageBufferRange = 128 MiB`（故 280.58 MB 词表头必须分片），`maxComputeSharedMemorySize = 16 KiB`，`maxComputeWorkGroupInvocations = 512`，48 位时间戳可用（`52.0833 ns`），支持 `VK_KHR_16bit_storage` 与 `VK_KHR_shader_float16_int8`，**无硬件加速 8-bit 整数点积**（`integerDotProduct...Accelerated = false`）。
- **极低提交往返延迟**：`100× RW+Sentinel` 全部精确（`host p50 = 0.083 ms`），空提交 `0.065 ms`，最小 dispatch `0.070 ms`，8 KiB（M=1）/ 32 KiB（M=4）往返 `0.085 / 0.115 ms`。
- **决定性硬件天花板（实测 GPU 全程锁定 `844.8 MHz` 满频）**：

| 硅片基准项 | 实测值 | 对比 4 核 Cortex-A53 CPU |
|---|---:|---|
| 64 MiB 顺序读带宽（1× `uvec4`） | **2.20 GB/s** | CPU 4T **8.49 GB/s**（GPU 为 CPU 的 0.26×） |
| 64 MiB 顺序读带宽（4× 展开 `uvec4` 峰值） | **4.53 GB/s (`mt0`) / 4.70 GB/s (`mt1`)** | 仍为 4 核 CPU 的 **0.55×** |
| CPU + GPU 并发读不同 64 MiB 数组 | CPU **7.63** + GPU **2.16** = **9.79 GB/s** | 共享总线轻微竞争，GPU 未带来额外带宽优势 |
| 纯 FP32 MAD 算力上限（4× ILP, 零访存） | **8.86 GFLOPS**（`484.80 ms / 4.295 GFLOPs`） | — |
| 纯 FP16 MAD 算力上限（4× ILP, `VK_KHR_shader_float16_int8`） | **17.47 GFLOPS**（`245.90 ms / 4.295 GFLOPs`） | 恰为 FP32 的 **1.97×** |

### Roofline 物理下界推算（单层 FFN = `26.54 MB` Q4 权重，`94.37M` FLOPs/行）

即使假设**零 Q4 解包指令、零同步、100% 达到实测硬件峰值**：
- **访存下界（4.70 GB/s）**：`26.54 MB / 4.70 GB/s = 5.65 ms/层`（已慢于 CPU NEON 的 `M=1: 3.24 ms`、`M=2: 4.79 ms`）。
- **FP16 算力下界（17.47 GFLOPS）**：
  - `M=1`：`5.40 ms`（门槛 `≤ 2.6 ms`）
  - `M=2`：`10.80 ms`（门槛 `≤ 3.3 ms`）
  - `M=4`：**`21.61 ms`**（门槛 `≤ 7.0 ms`，物理下界即超标 **3.1×**）
  - `B=8`：**`43.21 ms`**（实测 CPU NEON `20.32 ms`，物理下界即慢于 CPU **2.1×**）
- **根因**：Adreno 702 在 Mesa Turnip 中属于精简型 `a6xx_gen1_low`（减半寄存器堆 `reg_size_vec4 = 48`、无 INT8 点积硬件加速、实测仅 `8.86 / 17.47 GFLOPS` 与 `4.70 GB/s` 读带宽），而 4 核 Cortex-A53 @ 2.016 GHz 借助 8 路 `vmull_s8/vmlal_s8` INT8 NEON 与 `8.26–8.81 GB/s` 读带宽在 Q4 LLM 推理上具有数量级优势。

## 3. G1 数值正确性核验（`PASS`, `fails=0`）

详见 [check.stdout](check.stdout)：

- **第 0、12、23 层精确整数点积**（同 `BlockA8` 输入，4 行 × 64 块）：三层全部 `PASS (diffs=0)`。
- **GPU `BlockA8` 动态量化**：与 `quantize_a8_neon` 逐字节 `A8_qdiff = 0`。
- **完整 FFN 精度（`M=1, 2, 3, 4, 8`）**：`FastFMA`（纯 FP32-MAD）相对精确 FP32 参考 `rel_l2 = 3.92e-7 .. 5.77e-7`、`max_abs ≤ 6.10e-5`，全部通过 `≤ 1e-5 / ≤ 1e-4` 初筛；A8 整数核在正常输入下 `rel_l2 = 1.99e-7 .. 3.41e-7`（仅合成 `0.5` 舍入中点行因 `exp` 1 ULP 翻越单点量化边界至 `1.65e-4`）。
- **8 分片 `PackedQ6_8` 共享词表头（128,000 行 × 4 试例）**：4/4 逐行 Top-1 **精确一致**（含全零行小 ID 优先 `id=0`），全词表 logits `rel_l2 = 0.00e+00 .. 1.90e-07`、`max_abs ≤ 6.20e-06`。

## 4. G2 FFN 与 G3 词表头实板测速结果（全部未达准入门槛）

详见 [ffn_L0.stdout](ffn_L0.stdout)、[head.stdout](head.stdout)、[head_raw.stdout](head_raw.stdout) 与 [ops.csv](ops.csv)：

| 阶段 / 算子 | 宽度 | CPU 4T NEON（生产基线 / 同进程 ABBA） | GPU Adreno 702 实测（含往返） | 门槛与判定 |
|---|---:|---:|---:|---|
| **G2 FFN（单层）** | `M=1` | `3.24 ms` (`p2`) / `6.14 ms` (ABBA) | `133.7 ms` (A8) / `247.4 ms` (FP32) / `312.5 ms` (FP16) | `≤ 2.6 ms`：**FAIL（慢 22–41×）** |
| **G2 FFN（单层）** | `M=2` | `4.79 ms` (`p2`) / `8.45 ms` (ABBA) | `211.1 ms` (A8) / `456.3 ms` (FP32) / `601.7 ms` (FP16) | `≤ 3.3 ms`：**FAIL（慢 25–44×）** |
| **G2 FFN（单层）** | `M=4` | `9.84 ms` (`p2`) / `16.23 ms` (ABBA) | `376.9 ms` (A8) / `870.5 ms` (FP32) / `1189.6 ms` (FP16) | `≤ 7.0 ms`：**FAIL（慢 23–38×）** |
| **G2 FFN（单层）** | `B=8` | `20.32 ms` (ABBA) | `1760 ms` (FP32, 逼近 DRM hangcheck) / `DEVICE_LOST` (FP16) | `≥ +30%`：**FAIL（慢 86×）** |
| **G3 词表头 `q6_8`** | `M=1 / 2 / 3 / 4` | `34.2 / 59.2 / 66.8 / 93.4 ms` | `677.5 / 1139.1 / 1637.4 / 2094.1 ms`（`diffs=0`） | `降幅 ≥ 15%`：**FAIL（慢 19–24×）** |
| **G3 词表头 `raw_q6k`** | `M=1 / 2` | `33.0 / 55.1 ms` (CPU `q6_8`) | `2212.8 / 5575.7 ms`（`diffs=0`） | `降幅 ≥ 15%`：**FAIL（慢 67–101×）** |

> 注：在 G2 同进程 ABBA 中，CPU 4T NEON 单层中位（`6.14–7.05 ms`）略慢于纯 CPU 连续推理时的 `3.24 ms`，系 GPU 单次长耗时执行期间 `schedutil` 将 CPU 降频及缓存冷启动所致；即使按较慢的同进程 CPU 对照，GPU 仍落后 **20× 以上**。单次 GPU 提交超过 ~900 ms 会触发 Linux `msm` DRM `hangcheck` 复位（`VK_ERROR_DEVICE_LOST`）。测试前后板温 `35.8 → 47.1 °C`，`MemAvailable = 3,310 MiB`，`Swap = 128 MiB`（零增长）。

## 5. 最终工程决策

1. **按计划 §3 G2 早停与 §5 决策表停止 GPU 整机迁移**：不仅当前着色器落后 20× 以上，且 G0 实测硅片物理上限（`17.47 GFLOPS` FP16、`4.70 GB/s` 读带宽、无 INT8 点积加速）从物理上排除了 Adreno 702 在 `M=1/2/4` 或 `B=8` 上超越 4 核 Cortex-A53 NEON 的可能性。
2. **保持主线纯 CPU 引擎与默认配置不变**：保留 `gpu` 分支上的独立探测工具（`make lfm3-vk-probe`、`test_vk`）、13 个验证着色器与完整实板数据，供后续硬件平台（若换用更高算力/带宽 GPU）直接复用评估；UNO Q 上继续专注 CPU 多行验证核与长上下文优化。
