# LanePack-TPU

**面向 Google TPU 的 ISA 感知无损 BF16 张量压缩、融合 MLP 与 FlashDecode 研究型算子库**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![JAX](https://img.shields.io/badge/JAX-Pallas_TPU-teal.svg)](./src/lanepack)
[![English](https://img.shields.io/badge/Docs-English_README-blue.svg)](./README.md)
[![技术报告](https://img.shields.io/badge/%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-%E4%B8%AD%E6%96%87%E5%AE%8C%E6%95%B4%E7%89%88-purple.svg)](./docs/technical_report_zh.md)

**LanePack**（Python 包名 `lanepack`，仓库名 `LanePack-TPU`）是一个面向 Google TPU 向量微架构的研究原型与底层算子库，围绕 TPU 的 128-lane VPU、`8×128` 二维 VREG、非对称双发射 `va0`/`va1` VLIW 槽位、32 个物理 VREG 及双 MXU 脉动阵列，探索**无损 BF16 数据表示与执行流水线的跨层协同设计**。

---

## 核心设计思想与已有工作的本质区别

LanePack 并非将 GPU SIMT 压缩算法简单移植到 TPU，而是从 TPU v4 的物理指令与访存约束出发重新设计布局、异常值机制与计算流水线：

1. **ISA 感知纵向 2D-VREG 布局 vs. 连续 12-bit 打包（与 `NyoomFloat12` / `Unweight` 的对比）**：
   - 近期面向 GPU 的定长 12-bit 无损格式 **NyoomFloat12（`NF12`, 2026）** 将连续 8 个 BF16 线性打包进 96 bit（`3 × uint32`），并以每元素分支回查处理异常值；**Unweight（2026）** 则在 Hopper SMEM 上做哈夫曼查表。
   - TPU v4 既无 `.u16` 向量算术指令、移位仅限 `va1` 单槽，又受制于单 XLU `vperm` `8 cyc/op` 查表瓶颈和 `(2s, 2s+1)` MXU 打包格式。我们在真实 TPU v4 硅片（单 TensorCore，`tpuasm` + LCC）上对**紧凑手调的连续 96-bit `NF12` 风格解包**实测为 **39 条 VALU / 12 次移位 / 7 个常量 VREG = `5.00 cyc/VREG`**（`1,720.3 GB/s/chip`，尚不含异常值回查）。通过纵向跨 4 VREG 条带化并将偶数槽位比特对齐到 `0x807F807F`，**`LanePack-F12 v2`** 降至 **28 条 VALU / 8 次移位 / 5 个常量 VREG = `3.50 cyc/VREG`**（`2,457.6 GB/s/chip`，解码吞吐高 **`1.43×`**），在 `~5.3 cyc/VREG` HBM 预算下为融合激活与异常值修补留出充裕余量。
2. **寄存器内向量化异常值处理（`VecHash`）**：
   - 宽 128-lane SIMD 难以承受分支离散回查或高频 VMEM 读改写循环（`v3 CSR-RMW` 在 `0.15%` 离群率下性能退化 `2.37×`，在 `0.50%–1.00%` 下触发 TPU v4 `1.00 MiB` SMEM 编译溢出）。
   - **`VecHash`** 将小型 `(16, 128)` 直映哈希表随同一次 DMA 拼入 VMEM，在寄存器内用 `veq + vsel` 无分支吸收 `96%–99.94%` 异常值，仅极少数碰撞落入图着色 4 路展开 CSR。
3. **三层级正确性区分与确定性无损回退**：
   - **Codec 比特级无损**：纯 CPU 编解码器（`F12 v1/v2/Z0`、`HZ24/HZ224`）通过全部 **65,536** 种 BF16 位模式（`0x0000..0xFFFF`，含 `±0.0`、Subnormal、`±Inf`、`NaN`）穷举逐比特还原测试。
   - **Kernel 比特级一致**：在未发生未处理溢出的前提下，融合算子 `LanePack-GEMM v3/v4` 与 `LanePack-Attention v2` 相对同构分块非压缩 Pallas 基线满足 `max|diff| = 0.0e+00`。针对在线 KV 压缩，安全封装 `compress_kv_v2_safe` / `decompress_kv_v2_safe` / `flash_decode_v2_safe` 会显式检查溢出标志位，在超限时确定性执行扩容重压或回退保存原始 BF16（`fallback_to_raw=False` 时抛出 `RuntimeError`），杜绝静默数值损坏。
   - **模型级等价**：在不同矩阵累加顺序（如 `LanePack` 与 `XLA Native`）之间，即便权重完全逐比特一致，BF16 舍入仍会产生非零 `relL2`（8 层 MLP 约 `3e-3–7e-3`）；真实权重下的贪婪 token 一致率与 KL 散度均与编解码比特无损分开报告。

---

## 核心模块概览

| 模块 | 编解码器 / 算子 | 适用硬件路径 | 核心机制与特性 |
|---|---|---|---|
| [`lanepack.f12`](./src/lanepack/f12.py) | **LanePack-F12 v1/v2** | 片内 HBM 与 CMEM | 纵向 `8×128` 12-bit 打包（基础 `~75%`），28-op 比特对齐 v2（`3.50 cyc/VREG`）、无分支 `Z0` 模式与零 CPU 3 槽 `VecHash` 在线编码器 |
| [`lanepack.hz`](./src/lanepack/hz.py) | **LanePack-HZ24 / HZ224** | PCIe、ICI 与零稀疏存储 | 无查表 128-lane 列偏移分层编码（`uint8` `1 B/lane` `e0`）+ **零尾数省略（ZMO）** + Megacore 2-TC TPU Pallas 解码器（`63–97 GB/s/chip`）与 1,024 流稠密在线编码器（`44–50 GB/s/chip`） |
| [`lanepack.gemm`](./src/lanepack/gemm.py) | **LanePack-GEMM v3/v4** | 解码期融合 MLP | 持久化 Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down`，自动启用零溢出 `VMEM-Acc`（`M >= 32`）、28-op `F12 v2` 与单 DMA 寄存器内 1 槽 `VecHash` |
| [`lanepack.kv`](./src/lanepack/kv.py) | **LanePack-KV & Attention v1/v2** | 长上下文 KV（`8k–32k`） | 片上在线无损 KV 压缩（`157–192 GB/s`，`-21.1%` HBM）、双 MXU FlashDecode（`D=128/512`、动态 `bp_kv`、`return_lse=True`）及 `compress_kv_v2_safe` 确定性无损重压/回退接口 |

---

## 可复现 TPU v4-8 真机实测摘要（按硬件范围与负载口径拆分）

以下数据均由 [`benchmarks/`](./benchmarks/README.md) 中脚本在 TPU v4 上复测获得（`jax=0.11.1, jaxlib=0.11.1, libtpu=0.0.46`；裸机 VLIW 使用 `tpuasm=0.3.0`），并明确区分硬件范围与合成/真实负载口径：

- **裸机 VLIW 微架构实测（单 TensorCore，`1.05 GHz`，8 套手写内核与静态模型偏差均 `Delta = +0.00`）** — [`benchmarks/microarch/`](./benchmarks/microarch/README.md)：
  - **12-bit 布局消融**：连续 96-bit `NF12` 风格（`39 ops`，`5.00 cyc/VREG`，`1,720.3 GB/s/chip`）→ 纵向 `F12 v1`（`32 ops`，`4.00 cyc`，`2,150.4 GB/s`）→ 比特对齐 **`F12 v2`**（`28 ops`，**`3.50 cyc/VREG`**，**`2,457.6 GB/s/chip`**）。
  - 其余验证内核：`F12 v2` 在线编码（`3.75 cyc`）、`F12 Z0`（`6.00 cyc`）、`Radix-11 v2`（`9.00 cyc`）、`HZ24 v2`（`39.00 cyc`）、`HZ224 v2`（`62.00 cyc`）；精确锁定 **`vsetiar -> vld.iar` 4 周期**延迟与 **`128 -> 170.7 MiB`** 共享 `CMEM` 流式重叠（隐藏 `99.1%` VPU 解码）。
- **合成 14B / 27B / 70B 维度 MLP 堆叠（单芯片 2-TC Megacore，`0.03%` 离群对率，`P50/P95`）** — [`bench_gemm_4path.py`](./benchmarks/bench_gemm_4path.py)：
  - 权重 HBM 占用 `78.91%`（`v3`: `75.07%`），`M=16` 下 **Effective Weight Bandwidth `1,091–1,154 GB/s`**（折合估算物理 HBM 读取流约 `861–911 GB/s`），`max|v4 - Hand-Pallas| = 0.0e+00`。
  - **相对 XLA Native BF16**：**`1.16×–1.18×`**（`M=16`）、**`1.13×–1.15×`**（`M=32`）、**`1.03×`**（`M=64`）。
  - **相对手写非压缩 Pallas**：**`1.22×–1.24×`**（`M=16`，接近纯权重带宽理想模型 `1/0.7891 = 1.267×`）、**`1.20×–1.21×`**（`M=32`）、**`1.08×–1.09×`**（`M=64`）；相对真实零转置两阶段基线 **`Unpack-to-HBM + Hand-Pallas GEMM`**（`diff = 0.0e+00`）提速 **`2.84×–3.35×`**。
  - **布局与离群率消融（`--ablate-layout`, `--sweep-outliers`）**：14B 合成栈上 `F12 v2` 较 `F12 v1` 降低 `3.9%–4.8%` 耗时；在 `0.15%` 离群率下 `v4 (VecHash)` 领先 `v3 (CSR-RMW)` 达 **`2.37×`**（`M=16`）/ **`2.34×`**（`M=32`），并在 `0.50%–1.00%`（`v3` 触发 `1.00 MiB` SMEM OOM）下保持逐比特精确。
- **合成长上下文在线无损 KV 与融合注意力（单芯片 2-TC Megacore，`8k–32k`，`P50/P95` + 盈亏平衡步数）** — [`bench_kv_attention_4path.py`](./benchmarks/bench_kv_attention_4path.py)：
  - 片上在线无损 KV 压缩 **`157.4–192.4 GB/s`**（`EXACT=True`，`78.92%` HBM）。
  - **`D=128, P=32k`**：相对 XLA Native **`1.31×`**，相对手写非压缩 FlashDecode **`1.198×`**（有效带宽 `868.5 GB/s` / 估算物理流 `685.5 GB/s`），相对 `Dec+XLA` **`5.55×`**，`max|v2-Hand| = 0.0e+00`，**解码盈亏平衡步数为 23 步**（vs Hand-FD）/ **15 步**（vs XLA）。
  - **`D=512, P=32k`**：相对手写 FlashDecode **`1.170×`**（**26 步**盈亏平衡），相对 `Dec+XLA` **`7.78×`**，对照无掩码 16-Q/head XLA `einsum` 为 `0.96×`，`max|v2-Hand| = 0.0e+00`。
- **零尾数省略与 1,024 流在线编码（单芯片解码/在线编码 + 4 芯片 PCIe/ICI）** — [`bench_hz_pcie_and_ici.py`](./benchmarks/bench_hz_pcie_and_ici.py)：
  - 利用零稀疏分布下条件联合熵 `H(E,S,M) = H(E) + H(S,M|E)` 显著下降的统计结构，`HZ224` 在 Audio 风格（`39.4%` 零）、`50% 2:4` 与 `70%` 剪枝权重上将有效负载压至 **`55.3%` / `42.7%` / `37.1%`**（`SHA-256` 一致），实现 **`2.13×–2.76×`** 4 芯片 PCIe+解码（稠密 `1.87×`）与 **`1.75×–2.51×`** 4 芯片 ICI `AllGather`（稠密 `1.37×`），并同步打印理论 `1-bit Bitmap + 非零 BF16/F12` 稀疏基线对照。
  - 单芯片 1,024 流稠密在线编码（`201.3 MB`）：**`49.8 GB/s`（`HZ24`）/ `44.3 GB/s`（`HZ224`）**，`SHA-256` 严格一致。
- **4 芯片在线重分片（4 芯片）与合成 35 层 Gemma-4-E2B 维度解码栈（单芯片 2-TC）** — [`bench_e2e_decode_and_reshard.py`](./benchmarks/bench_e2e_decode_and_reshard.py)：
  - 4 芯片 `VecHash` 在线权重重分片（`1,073.7 MB`）：单芯片在线编码 `178.9 GB/s/chip`，4 芯片 `AllGather` 端到端提速 **`1.179×`**，每芯省 `22.6%` HBM。
  - 合成 35 层解码栈（`B=16`, `P=8k–32k`）：8 步贪婪解码 `128/128 (100.0%)` 逐 token 一致（`max|diff| = 0.0e+00`），相对手写非压缩提速 **`1.152×–1.184×`**（相对 XLA `0.996×–1.062×`），省 `785–1,295 MB` 活跃 HBM。真实 `google/gemma-4-E2B-it` 权重 35 层自回归解码（`P=32k` 下相对 XLA `1.44×` / 相对手写非压缩 `1.095×–1.133×`）与 4 芯片 GRPO 容量悬崖实验（`Exp 9d–9g, 13b`）详见 [`docs/technical_report_zh.md`](./docs/technical_report_zh.md)。

*Tile 尺寸建议*：`LanePack-GEMM v4` 推荐 `n_panels = 8`（`h_tile = 512, n_tile_dn = 1024`, `k_tile = 2048`），`LanePack-KV v2` 推荐 `subs_per_chunk >= 4`（`2,048` tokens/chunk），可将 `VecHash` 固定头部摊薄至 `3.9%`（总占用 `~78.9%`）。

---

## 安装

```bash
git clone https://github.com/yixiaoer/LanePack-TPU.git
cd LanePack-TPU
pip install -e .
```

依赖 Python `>= 3.10`、`numpy >= 1.24`、`jax >= 0.5`（仅 TPU Pallas 算子需要 TPU 运行环境；纯 CPU 编解码、全部 65,536 种 BF16 穷举单测与流式权重审计可在 CPU JAX 环境运行）。

---

## 快速上手与验证

### 1. 纯 CPU 比特级无损编解码示例

```python
import numpy as np
import lanepack as lp

w_f32 = (np.random.default_rng(0).standard_normal((256, 256)) * 0.04).astype(np.float32)
w_u16 = (w_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

# LanePack-F12 v2（28-op 比特对齐格式，面向 TPU HBM / CMEM 融合算子）
enc_f12 = lp.encode_f12_cpu(w_u16, bit_aligned=True)
assert np.array_equal(w_u16, lp.decode_f12_cpu(enc_f12))

# LanePack-HZ224（零查表分层编码，自动触发零尾数省略）
enc_hz = lp.encode_hz_cpu(w_u16, variant="hz224")
assert np.array_equal(w_u16, lp.decode_hz_cpu(enc_hz))

print(f"F12 v2: {100 * enc_f12.ratio:.2f}% | HZ224: {100 * enc_hz.ratio:.2f}% | Bit-Exact: True")
```

### 2. 运行自动化单测、流式 Checkpoint 审计与基准测试

```bash
# 纯 CPU 逐比特单测（含全 65,536 种 BF16 位模式穷举）与示例
JAX_PLATFORMS=cpu python tests/test_lanepack_cpu.py
JAX_PLATFORMS=cpu python examples/quickstart_cpu_and_tpu.py
JAX_PLATFORMS=cpu python examples/real_checkpoint_end2end.py --synthetic

# 流式审计任意本地 safetensors 权重目录（零 HF 依赖）
python examples/real_checkpoint_end2end.py --model-dir /path/to/checkpoint --max-tensors 16

# 全模块 TPU 真机验证套件（含 HZ 稠密/ZMO 解码器、动态 base_exp 与无损 KV 溢出回退压测）
python tests/test_lanepack_tpu.py

# 四路径基准、布局/离群率消融与端到端重分片/解码基准
python benchmarks/bench_gemm_4path.py
python benchmarks/bench_gemm_4path.py --ablate-layout
python benchmarks/bench_gemm_4path.py --sweep-outliers
python benchmarks/bench_kv_attention_4path.py
python benchmarks/bench_hz_pcie_and_ici.py
python benchmarks/bench_e2e_decode_and_reshard.py

# TPU v4 裸机 VLIW 调度校验（纯 CPU 静态分析模式，或配置 `tpuasm` 后运行真机模式）
python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py --analyze-only
```

---

## 仓库目录结构

```text
LanePack-TPU/
├── LICENSE                             # Apache-2.0 开源许可证
├── .gitignore
├── pyproject.toml                      # Python 打包配置（安装为 lanepack）
├── README.md                           # 英文核心文档
├── README_zh.md                        # 中文核心文档（本文档）
├── .github/workflows/ci.yml            # 纯 CPU 自动化 CI 配置
├── src/lanepack/
│   ├── __init__.py                     # 统一公共 API 导出
│   ├── f12.py                          # LanePack-F12 v1/v2 编解码与 VecHash 在线编码器
│   ├── hz.py                           # LanePack-HZ24/HZ224 编解码、TPU 稠密/ZMO 解码器与在线编码器
│   ├── gemm.py                         # LanePack-GEMM v3/v4 持久化融合 MLP 算子
│   └── kv.py                           # LanePack-KV & Attention v1/v2 与 `compress_kv_v2_safe` 无损回退
├── tests/
│   ├── test_lanepack_cpu.py            # 纯 CPU 逐比特与全 65,536 BF16 穷举单测
│   └── test_lanepack_tpu.py            # 全模块 TPU 真机验证与无损 KV 溢出回退压测套件
├── examples/
│   ├── quickstart_cpu_and_tpu.py       # 最小可运行 CPU / TPU 示例
│   └── real_checkpoint_end2end.py      # 流式 safetensors 真实权重审计与 TPU MLP 示例
├── docs/
│   └── technical_report_zh.md          # 完整 TPU v4 微架构与 33 项真机实验技术报告（中文）
└── benchmarks/
    ├── README.md                       # 分硬件口径 TPU v4-8 四路径、消融、盈亏平衡与端到端汇总表
    ├── bench_gemm_4path.py             # 合成 14B/27B/70B 维度四路径 MLP（含 `--ablate-layout` / `--sweep-outliers`）
    ├── bench_kv_attention_4path.py     # 合成 8k–32k D=128/D=512 四路径 KV 与 FlashDecode（含盈亏平衡步数）
    ├── bench_hz_pcie_and_ici.py        # 稠密与 ZMO TPU 解码、1,024 流在线编码、PCIe/ICI 与 Bitmap 基线
    ├── bench_e2e_decode_and_reshard.py # 4 芯片 VecHash 在线重分片与 35 层解码栈基准
    └── microarch/
        ├── README.md                   # 裸机 8 套 VLIW 内核 LCC（含 NF12 风格消融）、CMEM 重叠与溢出实测
        └── bench_tpu_v4_baremetal_codecs.py  # TPU v4 裸机 VLIW 校验（`--analyze-only` 与 `tpuasm`）
```

---

## 许可证

本项目采用 [Apache License 2.0](./LICENSE) 开源许可证。
