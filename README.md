# LanePack-TPU

**Hardware-Aware Lossless BF16 Tensor Compression, Fused MLP, and FlashDecode Kernels for Google TPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![JAX](https://img.shields.io/badge/JAX-Pallas_TPU-teal.svg)](./src/lanepack)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E4%B8%AD%E6%96%87_README-green.svg)](./README_zh.md)

**LanePack** (Python package `lanepack`, repository `LanePack-TPU`) provides **100% bit-exact lossless (0 ULP, SHA-256 verified) BFloat16 codecs** and fused Megacore Pallas kernels co-designed for the Google TPU vector architecture: 128-lane VPU, `8x128` 2D vector registers (VREGs), VLIW dual-issue ALU slots, and dual-MXU systolic arrays.

---

## Core Modules

| Module | Codec / Kernel | Target Hardware Tier | Summary |
|---|---|---|---|
| [`lanepack.f12`](./src/lanepack/f12.py) | **LanePack-F12 v1/v2** | On-chip HBM & CMEM | Fixed 12-bit vertical `8x128` packing (`~75%` footprint), LUT-free 28-op bit-aligned v2 decode (`3.50 cyc/VREG`, `2,457.6 GB/s/chip`), branchless `Z0` zero mode, and zero-CPU `VecHash` online encoder |
| [`lanepack.hz`](./src/lanepack/hz.py) | **LanePack-HZ24 / HZ224** | PCIe, ICI & Sparse Storage | LUT-free 128-lane column-shifted hierarchical codec (`67.5%–69.5%` dense LLM weights) + **Zero-Mantissa Omission** (`44.8%–54.0%` zero-sparse weights, below exponent-only entropy bounds) + Megacore 1,024-stream online TPU encoder (`37–41 GB/s`) |
| [`lanepack.gemm`](./src/lanepack/gemm.py) | **LanePack-GEMM v3/v4** | Fused Decode MLP | Persistent Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down` kernel with automatic zero-spill contiguous `VMEM-Acc` (`M >= 32`), 28-op `F12 v2` unpack, and single-DMA in-register 1-slot `VecHash` (`vechash=True`, `max|diff| = 0.0e+00`) |
| [`lanepack.kv`](./src/lanepack/kv.py) | **LanePack-KV & Attention v1/v2** | Long-Context KV Cache (`8k–32k`) | 100% on-TPU zero-CPU online lossless KV compressor (up to `191.9 GB/s`, `-21.1%` HBM) + dual-MXU FlashDecode (`D=128` and `D=512`, `1.17x–1.20x` vs. hand-written uncompressed BF16 FlashDecode, `diff = 0.0e+00`, optional `return_lse=True`) |

---

## Measured Highlights (4-Chip TPU v4-8)

- **Bare-Metal `F12 v2` Unpack**: `3.50 cyc/VREG/TC` (`2,457.6 GB/s/chip`), overlapping with HBM and `128 MiB` CMEM DMA.
- **Fused Decode MLP (`LanePack-GEMM v4`, 14B/27B/70B)**: `max|diff| = 0.0e+00` vs. uncompressed hand-written Pallas; `1.18x–1.22x` (`M=16`), `1.15x–1.19x` (`M=32`), and `1.03x–1.16x` (`M=64`) at real `0.03%` outlier rate while cutting weight HBM by `21%–25%`.
- **Online Lossless KV & FlashDecode (`LanePack-KV/Attention v2`)**: `191.9 GB/s` on-TPU compression (`EXACT=True`); `1.200x` (`D=128`) and `1.174x` (`D=512`) at `32k` context vs. hand-written uncompressed BF16 FlashDecode with `0.0e+00` output diff.
- **Zero-Mantissa Omission (`LanePack-HZ224`)**: `1.77x–2.34x` PCIe+decode and `1.82x–2.17x` 4-chip ICI `AllGather` wall-clock speedup on zero-sparse weights (`SHA-256` exact, `0` outliers).

---

## Installation

```bash
git clone https://github.com/yixiaoer/LanePack-TPU.git
cd LanePack-TPU
pip install -e .
```

Requires Python `>= 3.10`, `numpy >= 1.24`, and `jax >= 0.5` (TPU runtime required only for Pallas TPU kernels; CPU codecs and unit tests run anywhere with CPU JAX).

---

## Quickstart

### 1. Bit-Exact BF16 Compression on CPU

```python
import numpy as np
import lanepack as lp

w_f32 = (np.random.default_rng(0).standard_normal((256, 256)) * 0.04).astype(np.float32)
w_u16 = (w_f32.view(np.uint32) >> np.uint32(16)).astype(np.uint16)

# LanePack-F12 v2 (28-op bit-aligned format for TPU HBM / CMEM kernels)
enc_f12 = lp.encode_f12_cpu(w_u16, bit_aligned=True)
assert np.array_equal(w_u16, lp.decode_f12_cpu(enc_f12))

# LanePack-HZ224 (LUT-free hierarchical codec with automatic Zero-Mantissa Omission)
enc_hz = lp.encode_hz_cpu(w_u16, variant="hz224")
assert np.array_equal(w_u16, lp.decode_hz_cpu(enc_hz))

print(f"F12 v2: {100 * enc_f12.ratio:.2f}% | HZ224: {100 * enc_hz.ratio:.2f}% | Bit-Exact: True")
```

### 2. Run Examples & Verification Suites

```bash
# Pure-CPU bit-exact unit tests and example (no TPU required)
JAX_PLATFORMS=cpu python tests/test_lanepack_cpu.py
JAX_PLATFORMS=cpu python examples/quickstart_cpu_and_tpu.py

# Full TPU verification suite (all 4 modules: f12, hz, gemm v3/v4, kv/attention v1/v2 + LSE)
python tests/test_lanepack_tpu.py
```

See [`examples/quickstart_cpu_and_tpu.py`](./examples/quickstart_cpu_and_tpu.py) and [`tests/test_lanepack_tpu.py`](./tests/test_lanepack_tpu.py) for end-to-end usage of `encode_fused_mlp_layer`, `build_fused_mlp_kernel`, `build_vechash_kv_v2_compressor`, and `build_lanepack_flash_decode_v2` / `build_lanepack_flash_decode_v2_d512`.

---

## Repository Structure

```text
LanePack-TPU/
├── LICENSE                             # Apache-2.0
├── .gitignore
├── pyproject.toml                      # Package config (installs `lanepack`)
├── README.md                           # English documentation
├── README_zh.md                        # Chinese documentation
├── .github/workflows/ci.yml            # Pure-CPU CI workflow
├── src/lanepack/
│   ├── __init__.py                     # Public API exports
│   ├── f12.py                          # LanePack-F12 v1/v2 codecs & VecHash online encoder
│   ├── hz.py                           # LanePack-HZ24/HZ224 codecs & 1,024-stream TPU encoder
│   ├── gemm.py                         # LanePack-GEMM v3/v4 persistent fused MLP kernels
│   └── kv.py                           # LanePack-KV & Attention v1/v2 FlashDecode kernels
├── tests/
│   ├── test_lanepack_cpu.py            # Pure-CPU bit-exact codec verification
│   └── test_lanepack_tpu.py            # End-to-end TPU silicon verification suite
└── examples/
    └── quickstart_cpu_and_tpu.py       # Minimal runnable CPU & TPU example
```

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
