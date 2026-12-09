# LanePack-TPU

**面向 Google TPU 硬件架构的无损 BF16 张量压缩、融合 MLP 与 FlashDecode 算子库**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![JAX](https://img.shields.io/badge/JAX-Pallas_TPU-teal.svg)](./src/lanepack)
[![English](https://img.shields.io/badge/Docs-English_README-blue.svg)](./README.md)

**LanePack**（Python 包名 `lanepack`，仓库名 `LanePack-TPU`）是一套面向 Google TPU 向量微架构的 **100% 比特级无损（0 ULP、SHA-256 严格一致）BFloat16 压缩与计算融合库**，围绕 TPU 的 128-lane VPU、`8×128` 二维向量寄存器（VREG）、VLIW 双发射 ALU 与双 MXU 脉动阵列协同设计。

---

## 核心模块概览

| 模块 | 编解码器 / 算子 | 适用硬件路径 | 核心机制与特性 |
|---|---|---|---|
| [`lanepack.f12`](./src/lanepack/f12.py) | **LanePack-F12 v1/v2** | 片内 HBM 与 CMEM | 固定 12-bit 纵向 `8×128` VREG 打包（约 `75%` 体积），无查表 28-op 比特对齐 v2 解码（`3.50 cyc/VREG`，`2,457.6 GB/s/chip`）、无分支 `Z0` 零值模式与零 CPU `VecHash` 在线编码器 |
| [`lanepack.hz`](./src/lanepack/hz.py) | **LanePack-HZ24 / HZ224** | PCIe、ICI 与稀疏存储 | 无查表 128-lane 每列基址偏移分层编码（稠密 LLM `67.5%–69.5%`）+ **零尾数省略（Zero-Mantissa Omission）**（零稀疏权重 `44.8%–54.0%`，低于仅压指数香农下界）+ Megacore 1,024 流片上在线编码器（`37–41 GB/s`） |
| [`lanepack.gemm`](./src/lanepack/gemm.py) | **LanePack-GEMM v3/v4** | 解码期融合 MLP | 持久化 Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down` 单核融合算子，自动启用零溢出连续 `VMEM-Acc`（`M >= 32`）、28-op `F12 v2` 解包与单 DMA 寄存器内 1 槽 `VecHash`（`vechash=True`，`max|diff| = 0.0e+00`） |
| [`lanepack.kv`](./src/lanepack/kv.py) | **LanePack-KV & Attention v1/v2** | 长上下文 KV Cache（`8k–32k`） | 100% 片上零 CPU 在线无损 KV 压缩（最高 `191.9 GB/s`，`-21.1%` HBM）+ 双 MXU FlashDecode（支持 `D=128` 与 `D=512`，相对手写非压缩 BF16 FlashDecode 提速 `1.17×–1.20×`，输出差值 `0.0e+00`，支持 `return_lse=True` 精确尾部归并） |

---

## 核心真机实测摘要（4 芯片 TPU v4-8）

- **裸机 `F12 v2` 解包**：`3.50 cyc/VREG/TC`（`2,457.6 GB/s/chip`），可完整隐藏在 HBM 与 `128 MiB` 共享 CMEM DMA 流水之后。
- **融合解码 MLP（`LanePack-GEMM v4`，14B/27B/70B）**：与手写非压缩 Pallas 严格逐比特等价（`max|diff| = 0.0e+00`）；在真实 `0.03%` 离群率下实现 `1.18×–1.22×`（`M=16`）、`1.15×–1.19×`（`M=32`）与 `1.03×–1.16×`（`M=64`），同时节省 `21%–25%` 权重 HBM。
- **长上下文在线无损 KV 与融合注意力（`LanePack-KV/Attention v2`）**：片上在线压缩达 `191.9 GB/s`（`EXACT=True`）；`32k` 上下文下相对手写非压缩 BF16 FlashDecode 达 `1.200×`（`D=128`）与 `1.174×`（`D=512`），输出差值严格 `0.0e+00`。
- **零尾数省略（`LanePack-HZ224`）**：在多模态与剪枝零稀疏张量上实现 `0` 异常值与 `SHA-256` 严格一致，实测 PCIe+解码提速 `1.77×–2.34×`、4 芯片 ICI `AllGather` 提速 `1.82×–2.17×`。

---

## 安装

```bash
git clone https://github.com/yixiaoer/LanePack-TPU.git
cd LanePack-TPU
pip install -e .
```

依赖 Python `>= 3.10`、`numpy >= 1.24`、`jax >= 0.5`（仅 TPU Pallas 算子需要 TPU 运行环境；纯 CPU 编解码与单测可在任意环境运行）。

---

## 快速上手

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

### 2. 运行示例与验证套件

```bash
# 零 TPU 纯 CPU 逐比特单测与示例
JAX_PLATFORMS=cpu python tests/test_lanepack_cpu.py
JAX_PLATFORMS=cpu python examples/quickstart_cpu_and_tpu.py

# 全模块 TPU 真机验证套件（覆盖 f12、hz、gemm v3/v4、kv/attention v1/v2 + LSE）
python tests/test_lanepack_tpu.py
```

`LanePack-GEMM v4` 与 `LanePack-KV/Attention v2` 的端到端调用方式请直接参考 [`examples/quickstart_cpu_and_tpu.py`](./examples/quickstart_cpu_and_tpu.py) 与 [`tests/test_lanepack_tpu.py`](./tests/test_lanepack_tpu.py)。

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
│   ├── hz.py                           # LanePack-HZ24/HZ224 编解码与 1,024 流 TPU 编码器
│   ├── gemm.py                         # LanePack-GEMM v3/v4 持久化融合 MLP 算子
│   └── kv.py                           # LanePack-KV & Attention v1/v2 FlashDecode 算子
├── tests/
│   ├── test_lanepack_cpu.py            # 纯 CPU 逐比特校验单测
│   └── test_lanepack_tpu.py            # 全模块 TPU 真机验证套件
└── examples/
    └── quickstart_cpu_and_tpu.py       # 最小可运行 CPU / TPU 示例
```

---

## 许可证

本项目采用 [Apache License 2.0](./LICENSE) 开源许可证。
