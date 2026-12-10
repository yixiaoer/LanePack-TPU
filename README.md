# LanePack-TPU

**Hardware-Aware Lossless BF16 Tensor Compression, Fused MLP, and FlashDecode Kernels for Google TPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![JAX](https://img.shields.io/badge/JAX-Pallas_TPU-teal.svg)](./src/lanepack)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E4%B8%AD%E6%96%87_README-green.svg)](./README_zh.md)
[![Technical Report (ZH)](https://img.shields.io/badge/Report-Technical_Report_ZH-purple.svg)](./docs/technical_report_zh.md)

**LanePack** (Python package `lanepack`, repository `LanePack-TPU`) provides **100% bit-exact lossless (0 ULP, SHA-256 verified, exhaustive over all 65,536 BF16 bit patterns) BFloat16 codecs** and fused Megacore Pallas kernels co-designed for the Google TPU vector architecture: 128-lane VPU, `8x128` 2D vector registers (VREGs), VLIW dual-issue ALU slots, and dual-MXU systolic arrays.

---

## Core Modules

| Module | Codec / Kernel | Target Hardware Tier | Summary |
|---|---|---|---|
| [`lanepack.f12`](./src/lanepack/f12.py) | **LanePack-F12 v1/v2** | On-chip HBM & CMEM | Fixed 12-bit vertical `8x128` packing (`~75%` footprint), LUT-free 28-op bit-aligned v2 decode (`3.50 cyc/VREG`), branchless `Z0` zero mode, and zero-CPU `VecHash` online encoder |
| [`lanepack.hz`](./src/lanepack/hz.py) | **LanePack-HZ24 / HZ224** | PCIe, ICI & Sparse Storage | LUT-free 128-lane column-shifted hierarchical codec (`1 B/lane` `uint8` `e0`) + **Zero-Mantissa Omission** (`37%–54%` zero-sparse weights, below exponent-only entropy bounds) + Megacore 2-TC TPU Pallas **decoder** (Dense & ZMO, `67–98 GB/s/chip`) & 1,024-stream dense online encoder |
| [`lanepack.gemm`](./src/lanepack/gemm.py) | **LanePack-GEMM v3/v4** | Fused Decode MLP | Persistent Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down` kernel with automatic zero-spill contiguous `VMEM-Acc` (`M >= 32`), 28-op `F12 v2` unpack, and single-DMA in-register 1-slot `VecHash` (`vechash=True`, `max\|diff\| = 0.0e+00`) |
| [`lanepack.kv`](./src/lanepack/kv.py) | **LanePack-KV & Attention v1/v2** | Long-Context KV Cache (`8k–32k`) | 100% on-TPU zero-CPU online lossless KV compressor (`190–192 GB/s`, `-21.1%` HBM) + dual-MXU FlashDecode (`D=128` & `D=512`, dynamic HBM `bp_kv` with 0 JIT recompiles across layers, clamped SMEM overflow safety, optional `return_lse=True`) |

---

## Reproducible Silicon Highlights (4-Chip TPU v4-8)

All numbers below are reproduced directly by the four-path benchmarks in [`benchmarks/`](./benchmarks/README.md) (comparing **XLA Native BF16**, **Hand-Written Uncompressed Pallas**, **Decompress-to-HBM + XLA**, and **LanePack Fused**):

- **Fused Decode MLP (`LanePack-GEMM v4`, 14B / 27B / 70B @ `0.03%` outliers)** — [`bench_gemm_4path.py`](./benchmarks/bench_gemm_4path.py):
  - `max|v4 - Hand-Pallas| = 0.0e+00` (bit-exact parity), **`78.91%` HBM** (`v3`: `75.07%`), **`1,011–1,193 GB/s`** effective weight bandwidth.
  - **vs. XLA Native BF16**: **`1.18x–1.22x`** (`M=16`), **`1.15x–1.19x`** (`M=32`), **`1.03x–1.16x`** (`M=64`).
  - **vs. Hand-Written Uncompressed Pallas**: **`1.23x–1.25x`** (`M=16`), **`1.20x–1.21x`** (`M=32`), **`1.08x–1.10x`** (`M=64`), and **`4.4x–5.1x`** vs. Decompress-to-HBM + XLA.
- **Online Lossless KV & FlashDecode (`LanePack-KV/Attention v2`, `32k` context)** — [`bench_kv_attention_4path.py`](./benchmarks/bench_kv_attention_4path.py):
  - On-TPU online KV compression **`190.4–192.1 GB/s`** (`EXACT=True`, **`78.92%` HBM**).
  - **`D=128, P=32k`**: **`1.31x`** vs. XLA Native (`1.622 -> 1.242 ms`), **`1.196x`** vs. Hand-Written FlashDecode (`1.486 ms`), **`5.51x`** vs. Decompress+XLA (`6.843 ms`), `diff = 0.0e+00`.
  - **`D=512, P=32k`**: **`1.178x`** vs. Hand-Written FlashDecode (`1.490 -> 1.265 ms`), **`7.80x`** vs. Decompress+XLA (`9.867 ms`), `0.97x` vs. unmasked 16-Q/head XLA `einsum`, `diff = 0.0e+00`.
- **Zero-Mantissa Omission (`LanePack-HZ224`, 4-Chip TPU v4-8)** — [`bench_hz_pcie_and_ici.py`](./benchmarks/bench_hz_pcie_and_ici.py):
  - 50% `2:4` & 70% pruned weights compress to **`42.7%` / `37.1%`** payload (well below `DFloat11`'s exponent-only Shannon LB of `61.7% / 60.3%`, `SHA-256` exact).
  - Real 4-chip wall-clock speedups: **`2.53x–3.21x`** PCIe+TPU-decode (`87–67 GB/s/chip` Pallas decode) and **`2.21x–2.51x`** 4-chip ICI `AllGather` (`1.84x` PCIe+decode / `1.38x` ICI on dense weights).
- **TPU v4 Bare-Metal VLIW Microarchitecture & CMEM Overlap** — [`benchmarks/microarch/`](./benchmarks/microarch/README.md):
  - Hand-scheduled silicon LCC matches static cycle modeling with **`+0.00 cyc`** delta: **`3.50 cyc/VREG`** (`2,457.6 GB/s/chip`, `F12 v2`), `9.00 cyc` (`Radix-11 v2`), `39.00 cyc` (`HZ24 v2`), `62.00 cyc` (`HZ224 v2`), exact **4-cycle** `vsetiar -> vld.iar` latency, and **`128 -> 170.7 MiB`** shared `CMEM` streaming (`99.1%` VPU hidden).
  - Outlier crossover (`--sweep-outliers`): `LanePack-GEMM v4` beats `v3` by **`~2.45x`** at `0.15%` pair outliers and stays bit-exact (`max|v4-Hand| = 0.0e+00`) at `0.50%–1.00%` where `v3` hits TPU v4's `1.00 MiB` SMEM limit.
- **Full Technical Report (Chinese)**: See [`docs/technical_report_zh.md`](./docs/technical_report_zh.md) for the complete 33-experiment TPU v4-8 microarchitecture analysis, codec derivations, GRPO capacity-cliff study, and production hardening notes.

*Tile sizing guide*: For optimal `~78.9%` `VecHash` footprint and full HBM saturation, use `n_panels = 8` (`h_tile = 512, n_tile_dn = 1024`), `k_tile = 2048` in `LanePack-GEMM v4`, and `subs_per_chunk >= 4` (`2,048` tokens/chunk) in `LanePack-KV v2`. Smaller tiles amortize the fixed `VecHash` header over fewer elements (e.g. `~83%` at `n_panels = 4`).

---

## Installation

```bash
git clone https://github.com/yixiaoer/LanePack-TPU.git
cd LanePack-TPU
pip install -e .
```

Requires Python `>= 3.10`, `numpy >= 1.24`, and `jax >= 0.5` (TPU runtime required only for Pallas TPU kernels; CPU codecs, exhaustive 65,536-pattern BF16 tests, and checkpoint auditing run anywhere with CPU JAX).

---

## Quickstart & Verification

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

### 2. Run Automated Tests, Streaming Checkpoint Audit & 4-Path Benchmarks

```bash
# Pure-CPU bit-exact tests (includes exhaustive all-65,536 BF16 bit patterns) & examples
JAX_PLATFORMS=cpu python tests/test_lanepack_cpu.py
JAX_PLATFORMS=cpu python examples/quickstart_cpu_and_tpu.py
JAX_PLATFORMS=cpu python examples/real_checkpoint_end2end.py --synthetic

# Stream-audit any local HuggingFace safetensors checkpoint (zero HF dependencies)
python examples/real_checkpoint_end2end.py --model-dir /path/to/checkpoint --max-tensors 16

# Full TPU verification suite (F12, HZ Dense/ZMO TPU decoder, GEMM v3/v4, KV/Attn v1/v2 + dynamic base_exp + overflow clamping)
python tests/test_lanepack_tpu.py

# Four-path TPU benchmarks & outlier crossover sweep
python benchmarks/bench_gemm_4path.py
python benchmarks/bench_gemm_4path.py --sweep-outliers
python benchmarks/bench_kv_attention_4path.py
python benchmarks/bench_hz_pcie_and_ici.py

# Bare-metal TPU v4 VLIW codec schedule verification (CPU analytical mode, or silicon with `tpuasm`)
python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py --analyze-only
```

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
│   ├── hz.py                           # LanePack-HZ24/HZ224 codecs, TPU Dense/ZMO decoder & 1,024-stream encoder
│   ├── gemm.py                         # LanePack-GEMM v3/v4 persistent fused MLP kernels
│   └── kv.py                           # LanePack-KV & Attention v1/v2 FlashDecode kernels (dynamic bp_kv, safe clamping)
├── tests/
│   ├── test_lanepack_cpu.py            # Pure-CPU bit-exact & exhaustive 65,536 BF16 test suite
│   └── test_lanepack_tpu.py            # End-to-end TPU silicon verification & overflow stress suite
├── examples/
│   ├── quickstart_cpu_and_tpu.py       # Minimal runnable CPU & TPU example
│   └── real_checkpoint_end2end.py      # Streaming safetensors real-checkpoint audit & TPU MLP showcase
├── docs/
│   └── technical_report_zh.md          # Complete TPU v4 microarchitecture & 33-experiment technical report (ZH)
└── benchmarks/
    ├── README.md                       # Verified 4-path TPU v4-8 benchmark & outlier crossover tables
    ├── bench_gemm_4path.py             # 14B/27B/70B 4-path fused MLP benchmark + `--sweep-outliers`
    ├── bench_kv_attention_4path.py     # 8k–32k D=128/D=512 4-path KV & FlashDecode benchmark
    ├── bench_hz_pcie_and_ici.py        # Dense & ZMO TPU decode, PCIe & 4-chip ICI AllGather benchmark
    └── microarch/
        ├── README.md                   # Bare-metal VLIW LCC, CMEM overlap & 32-VREG spill tables
        └── bench_tpu_v4_baremetal_codecs.py  # TPU v4 VLIW codec verification (`--analyze-only` & `tpuasm`)
```

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
