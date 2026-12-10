# LanePack-TPU

**面向 Google TPU 硬件架构的无损 BF16 张量压缩、融合 MLP 与 FlashDecode 算子库**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![JAX](https://img.shields.io/badge/JAX-Pallas_TPU-teal.svg)](./src/lanepack)
[![English](https://img.shields.io/badge/Docs-English_README-blue.svg)](./README.md)
[![技术报告](https://img.shields.io/badge/%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A-%E4%B8%AD%E6%96%87%E5%AE%8C%E6%95%B4%E7%89%88-purple.svg)](./docs/technical_report_zh.md)

**LanePack**（Python 包名 `lanepack`，仓库名 `LanePack-TPU`）是一套面向 Google TPU 向量微架构的 **100% 比特级无损（0 ULP、SHA-256 严格一致、全部 65,536 种 BF16 位模式穷举通过）BFloat16 压缩与计算融合库**，围绕 TPU 的 128-lane VPU、`8×128` 二维向量寄存器（VREG）、VLIW 双发射 ALU 与双 MXU 脉动阵列协同设计。

---

## 核心模块概览

| 模块 | 编解码器 / 算子 | 适用硬件路径 | 核心机制与特性 |
|---|---|---|---|
| [`lanepack.f12`](./src/lanepack/f12.py) | **LanePack-F12 v1/v2** | 片内 HBM 与 CMEM | 固定 12-bit 纵向 `8×128` VREG 打包（约 `75%` 体积），无查表 28-op 比特对齐 v2 解码（`3.50 cyc/VREG`）、无分支 `Z0` 零值模式与零 CPU `VecHash` 在线编码器 |
| [`lanepack.hz`](./src/lanepack/hz.py) | **LanePack-HZ24 / HZ224** | PCIe、ICI 与稀疏存储 | 无查表 128-lane 列偏移分层编码（`1 B/lane` `uint8` `e0`）+ **零尾数省略（ZMO）**（零稀疏权重 `37%–54%`，低于仅压指数香农下界）+ Megacore 2-TC TPU Pallas **解码器**（稠密 & ZMO，`67–98 GB/s/chip`）及 1,024 流稠密在线编码器 |
| [`lanepack.gemm`](./src/lanepack/gemm.py) | **LanePack-GEMM v3/v4** | 解码期融合 MLP | 持久化 Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down` 单核融合算子，自动启用零溢出连续 `VMEM-Acc`（`M >= 32`）、28-op `F12 v2` 解包与单 DMA 寄存器内 1 槽 `VecHash`（`vechash=True`，`max\|diff\| = 0.0e+00`） |
| [`lanepack.kv`](./src/lanepack/kv.py) | **LanePack-KV & Attention v1/v2** | 长上下文 KV Cache（`8k–32k`） | 100% 片上零 CPU 在线无损 KV 压缩（`190–192 GB/s`，`-21.1%` HBM）+ 双 MXU FlashDecode（`D=128` 与 `D=512`，支持动态 HBM `bp_kv` 跨层 0 重编译、SMEM 溢出安全截断与 `return_lse=True`） |

---

## 可复现真机实测摘要（4 芯片 TPU v4-8）

以下全部数据均由 [`benchmarks/`](./benchmarks/README.md) 中三组四路径公平基准脚本（同台对比 **XLA Native BF16**、**手写非压缩 Pallas**、**解压回 HBM + XLA** 与 **LanePack 融合算子**）直接复现：

- **融合解码 MLP（`LanePack-GEMM v4`，14B / 27B / 70B @ `0.03%` 离群率）** — [`bench_gemm_4path.py`](./benchmarks/bench_gemm_4path.py)：
  - 与手写非压缩 Pallas 严格逐比特等价（`max|v4 - Hand-Pallas| = 0.0e+00`），权重 HBM 占用 **`78.91%`**（`v3`: `75.07%`），有效带宽 **`1,011–1,193 GB/s`**。
  - **相对 XLA Native BF16**：**`1.18×–1.22×`**（`M=16`）、**`1.15×–1.19×`**（`M=32`）、**`1.03×–1.16×`**（`M=64`）。
  - **相对手写非压缩 Pallas**：**`1.23×–1.25×`**（`M=16`）、**`1.20×–1.21×`**（`M=32`）、**`1.08×–1.10×`**（`M=64`），相对解压回 HBM + XLA 提速 **`4.4×–5.1×`**。
- **长上下文在线无损 KV 与融合注意力（`LanePack-KV/Attention v2`，`32k` 上下文）** — [`bench_kv_attention_4path.py`](./benchmarks/bench_kv_attention_4path.py)：
  - 片上零 CPU 在线无损压缩 **`190.4–192.1 GB/s`**（`EXACT=True`，**`78.92%` HBM**）。
  - **`D=128, P=32k`**：相对 XLA Native 提速 **`1.31×`**（`1.622 -> 1.242 ms`），相对手写非压缩 FlashDecode 提速 **`1.196×`**（`1.486 ms`），相对解压 + XLA 提速 **`5.51×`**，`diff = 0.0e+00`。
  - **`D=512, P=32k`**：相对手写非压缩 FlashDecode 提速 **`1.178×`**（`1.490 -> 1.265 ms`），相对解压 + XLA 提速 **`7.80×`**，对照无掩码 16-Q/head XLA `einsum` 为 `0.97×`，`diff = 0.0e+00`。
- **零尾数省略（`LanePack-HZ224`，4 芯片 TPU v4-8）** — [`bench_hz_pcie_and_ici.py`](./benchmarks/bench_hz_pcie_and_ici.py)：
  - 50% `2:4` 与 70% 剪枝权重有效负载压至 **`42.7%` / `37.1%`**（远破 `DFloat11` 仅压指数香农下界 `61.7% / 60.3%`，`SHA-256` 严格一致）。
  - 真实 4 芯片端到端挂钟加速：**`2.53×–3.21×`** PCIe+TPU 解码（Pallas 解码 `87–67 GB/s/chip`），**`2.21×–2.51×`** 4 芯片 ICI `AllGather`（稠密权重上为 `1.84×` PCIe+解码 / `1.38×` ICI）。
- **TPU v4 裸机 VLIW 微架构反演与 CMEM 流式重叠** — [`benchmarks/microarch/`](./benchmarks/microarch/README.md)：
  - 全部 5 套手写 VLIW 解码内核硅片实测与静态周期模型偏差严格 **`+0.00 cyc`**：**`3.50 cyc/VREG`**（`2,457.6 GB/s/chip`，`F12 v2`）、`9.00 cyc`（`Radix-11 v2`）、`39.00 cyc`（`HZ24 v2`）、`62.00 cyc`（`HZ224 v2`）；精确锁定 **`vsetiar -> vld.iar` 4 周期**延迟与 **`128 -> 170.7 MiB`** 共享 `CMEM` 流式重叠（隐藏 `99.1%` VPU 解码）。
  - 离群率交叉（`--sweep-outliers`）：`0.15%` 离群率下 `LanePack-GEMM v4` 反超 `v3` 达 **`~2.45×`**，并在 `0.50%–1.00%`（`v3` 触发 `1.00 MiB` SMEM OOM）下保持 `max|v4-Hand| = 0.0e+00` 逐比特精确。
- **完整中文技术报告**：详见 [`docs/technical_report_zh.md`](./docs/technical_report_zh.md)，完整记录 33 项 TPU v4-8 硅片实验、微架构反演、编解码推导、GRPO 容量悬崖与生产级安全加固。

*Tile 尺寸建议*：`LanePack-GEMM v4` 推荐 `n_panels = 8`（`h_tile = 512, n_tile_dn = 1024`）与 `k_tile = 2048`，`LanePack-KV v2` 推荐 `subs_per_chunk >= 4`（`2,048` tokens/chunk），以将 `VecHash` 固定头部摊薄至 `3.9%`（总占用 `78.9%`）并打满 HBM 带宽；过小 Tile（如 `n_panels = 4`）会使固定头部占比升至约 `83%`。

---

## 安装

```bash
git clone https://github.com/yixiaoer/LanePack-TPU.git
cd LanePack-TPU
pip install -e .
```

依赖 Python `>= 3.10`、`numpy >= 1.24`、`jax >= 0.5`（仅 TPU Pallas 算子需要 TPU 运行环境；纯 CPU 编解码、全部 65,536 种 BF16 穷举单测与流式权重审计可在任意环境运行）。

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

### 2. 运行单测、流式真实 Checkpoint 审计与四路径基准

```bash
# 零 TPU 纯 CPU 逐比特单测（含全 65,536 种 BF16 位模式穷举）与示例
JAX_PLATFORMS=cpu python tests/test_lanepack_cpu.py
JAX_PLATFORMS=cpu python examples/quickstart_cpu_and_tpu.py
JAX_PLATFORMS=cpu python examples/real_checkpoint_end2end.py --synthetic

# 流式审计任意本地 HuggingFace safetensors 权重目录（零 HF 依赖）
python examples/real_checkpoint_end2end.py --model-dir /path/to/checkpoint --max-tensors 16

# 全模块 TPU 真机验证套件（含 HZ 稠密/ZMO TPU 解码器、动态 base_exp 与 SMEM 溢出截断压测）
python tests/test_lanepack_tpu.py

# 三组四路径公平基准与离群率交叉扫描
python benchmarks/bench_gemm_4path.py
python benchmarks/bench_gemm_4path.py --sweep-outliers
python benchmarks/bench_kv_attention_4path.py
python benchmarks/bench_hz_pcie_and_ici.py

# TPU v4 裸机 VLIW 解码调度校验（纯 CPU 静态分析模式，或配置 `tpuasm` 后跑硅片模式）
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
│   └── kv.py                           # LanePack-KV & Attention v1/v2 FlashDecode（动态 bp_kv 与安全截断）
├── tests/
│   ├── test_lanepack_cpu.py            # 纯 CPU 逐比特与全 65,536 BF16 穷举单测
│   └── test_lanepack_tpu.py            # 全模块 TPU 真机验证与溢出安全压测套件
├── examples/
│   ├── quickstart_cpu_and_tpu.py       # 最小可运行 CPU / TPU 示例
│   └── real_checkpoint_end2end.py      # 流式 safetensors 真实权重审计与 TPU MLP 示例
├── docs/
│   └── technical_report_zh.md          # 完整 TPU v4 微架构与 33 项真机实验技术报告（中文）
└── benchmarks/
    ├── README.md                       # 4 芯片 TPU v4-8 四路径实测与离群率交叉汇总表
    ├── bench_gemm_4path.py             # 14B/27B/70B 四路径融合 MLP 基准（含 `--sweep-outliers`）
    ├── bench_kv_attention_4path.py     # 8k–32k D=128/D=512 四路径 KV 与 FlashDecode 基准
    ├── bench_hz_pcie_and_ici.py        # 稠密与 ZMO TPU 解码、PCIe 及 4 芯片 ICI 基准
    └── microarch/
        ├── README.md                   # 裸机 VLIW LCC、CMEM 重叠与 32-VREG 溢出实测表
        └── bench_tpu_v4_baremetal_codecs.py  # TPU v4 裸机 VLIW 解码校验（`--analyze-only` 与 `tpuasm`）
```

---

## 许可证

本项目采用 [Apache License 2.0](./LICENSE) 开源许可证。
