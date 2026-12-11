# LanePack-TPU

**ISA-Aware Lossless BF16 Tensor Compression, Fused MLP, and FlashDecode Research Library for Google TPUs**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](./pyproject.toml)
[![JAX](https://img.shields.io/badge/JAX-Pallas_TPU-teal.svg)](./src/lanepack)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E4%B8%AD%E6%96%87_README-green.svg)](./README_zh.md)
[![Technical Report (ZH)](https://img.shields.io/badge/Report-Technical_Report_ZH-purple.svg)](./docs/technical_report_zh.md)

**LanePack** (Python package `lanepack`, repository `LanePack-TPU`) is a research prototype and kernel library exploring **ISA-aware lossless BFloat16 compression and fused execution co-design** for the Google TPU vector architecture (128-lane VPU, `8x128` 2D VREGs, asymmetric dual-issue `va0`/`va1` VLIW slots, 32-VREG register file, and dual-MXU systolic arrays).

---

## Core Design Principles & Differentiation

Rather than porting GPU SIMT compression formats directly to TPUs, LanePack co-designs data layout, outlier handling, and execution pipelines around TPU v4 physical hardware constraints:

1. **ISA-Aware Vertical 2D-VREG Layout vs. Contiguous 12-Bit Packing (`NyoomFloat12` / `NF12` Comparison)**:
   - Recent fixed-length 12-bit GPU formats such as **NyoomFloat12 (`NF12`, 2026)** pack 8 consecutive BF16 values linearly into 96 bits (3 × `uint32`) and handle out-of-window values via divergent per-element verbatim lookups, while **Unweight (2026)** uses Hopper SMEM Huffman tables.
   - TPU v4 lacks `.u16` VALU arithmetic, restricts shifts to `va1`-only, has an `8 cyc/op` single-XLU `vperm` bottleneck, and requires `(2s, 2s+1)` MXU packing. On real TPU v4 silicon (`Single TC`, `tpuasm` + LCC), a tightly hand-scheduled **contiguous 96-bit `NF12`-style** unpack requires **39 VALU ops / 12 shifts / 7 constant VREGs = `5.00 cyc/VREG`** (`1,720.3 GB/s/chip`, before outlier lookup). By striping vertically across 4 VREGs and bit-aligning even slots to `0x807F807F`, **`LanePack-F12 v2`** reduces this to **28 VALU ops / 8 shifts / 5 constant VREGs = `3.50 cyc/VREG`** (`2,457.6 GB/s/chip`, **`1.43x`** higher VPU unpack throughput, leaving headroom under the `~5.3 cyc/VREG` HBM budget).
2. **In-Register Vectorized Outlier Handling (`VecHash`)**:
   - Wide 128-lane SIMD cannot efficiently execute divergent verbatim-buffer reads or frequent VMEM read-modify-write loops (`v3 CSR-RMW` degrades `2.37x` at `0.15%` pair outliers and hits TPU v4's `1.00 MiB` SMEM ceiling at `0.50%–1.00%`).
   - **`VecHash`** piggybacks a small `(16, 128)` direct-mapped hash table inside the same DMA transfer to resolve `96%–99.94%` of outliers branchlessly in registers via `veq + vsel`, relegating rare collisions to graph-colored 4-way unrolled CSR.
3. **Three-Level Correctness & Lossless Guarantees**:
   - **Codec Bit-Exact**: CPU codecs (`F12 v1/v2/Z0`, `HZ24/HZ224`) are exhaustively verified over all **65,536** BF16 bit patterns (`0x0000..0xFFFF`, including `±0.0`, subnormals, `±Inf`, `NaN`).
   - **Kernel Bit-Exact**: Under all non-overflowing outlier counts, fused `LanePack-GEMM v3/v4` and `LanePack-Attention v2` match their identical-tiling uncompressed Pallas counterparts with `max|diff| = 0.0e+00`. For online KV compression, the safe wrapper `compress_kv_v2_safe` / `decompress_kv_v2_safe` / `flash_decode_v2_safe` inspects the kernel overflow flag and deterministically retries with an enlarged SMEM buffer or falls back to verbatim BF16 (or raises `RuntimeError` if `fallback_to_raw=False`), preventing silent numerical corruption.
   - **Model Equivalence**: Across different contraction orders (`LanePack` vs. `XLA Native`), BF16 rounding produces non-zero `relL2` (`~3e-3–7e-3` across 8 MLP layers) even when weights are bit-identical; real-checkpoint greedy token parity and KL divergence are reported separately from codec bit-exactness.

---

## Core Modules

| Module | Codec / Kernel | Target Data Path | Summary |
|---|---|---|---|
| [`lanepack.f12`](./src/lanepack/f12.py) | **LanePack-F12 v1/v2** | On-chip HBM & CMEM | Vertical `8x128` 12-bit packing (`~75%` base), 28-op bit-aligned v2 (`3.50 cyc/VREG`), branchless `Z0` mode, and zero-CPU 3-slot `VecHash` online encoder |
| [`lanepack.hz`](./src/lanepack/hz.py) | **LanePack-HZ24 / HZ224** | PCIe, ICI & Zero-Sparse Storage | LUT-free 128-lane column-shifted hierarchical codec (`uint8` `1 B/lane` `e0`) + **Zero-Mantissa Omission (ZMO)** + Megacore 2-TC TPU Pallas decoder (`63–97 GB/s/chip`) & 1,024-stream dense online encoder (`44–50 GB/s/chip`) |
| [`lanepack.gemm`](./src/lanepack/gemm.py) | **LanePack-GEMM v3/v4** | Fused Decode MLP | Persistent Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down` with automatic zero-spill `VMEM-Acc` (`M >= 32`), 28-op `F12 v2`, and single-DMA in-register 1-slot `VecHash` |
| [`lanepack.kv`](./src/lanepack/kv.py) | **LanePack-KV & Attention v1/v2** | Long-Context KV (`8k–32k`) | On-TPU online lossless KV compressor (`157–192 GB/s`, `-21.1%` HBM), dual-MXU FlashDecode (`D=128/512`, dynamic `bp_kv`, optional `return_lse=True`), and `compress_kv_v2_safe` deterministic lossless retry/fallback API |

---

## Reproducible TPU v4-8 Measurements (Scoped by Hardware & Workload)

All metrics below are reproduced by the scripts in [`benchmarks/`](./benchmarks/README.md) on TPU v4 (`jax=0.11.1, jaxlib=0.11.1, libtpu=0.0.46`; bare-metal VLIW on `tpuasm=0.3.0`). Hardware scope and synthetic vs. real-checkpoint workloads are explicitly separated:

- **Bare-Metal VLIW Microarchitecture (`Single TC`, `1.05 GHz`, 8 silicon-verified kernels, `Delta = +0.00` vs. static cycle model)** — [`benchmarks/microarch/`](./benchmarks/microarch/README.md):
  - **12-bit layout ablation**: Contiguous 96-bit `NF12`-style (`39 ops`, `5.00 cyc/VREG`, `1,720.3 GB/s/chip`) vs. vertical `F12 v1` (`32 ops`, `4.00 cyc`, `2,150.4 GB/s`) vs. bit-aligned **`F12 v2`** (`28 ops`, **`3.50 cyc/VREG`**, **`2,457.6 GB/s/chip`**).
  - Other verified kernels: `F12 v2` online encode (`3.75 cyc`), `F12 Z0` (`6.00 cyc`), `Radix-11 v2` (`9.00 cyc`), `HZ24 v2` (`39.00 cyc`), `HZ224 v2` (`62.00 cyc`), exact **4-cycle** `vsetiar -> vld.iar` latency, and **`128 -> 170.7 MiB`** shared `CMEM` DMA overlap (`99.1%` VPU hidden).
- **Synthetic 14B / 27B / 70B-Class MLP Stacks (`Single-Chip 2-TC Megacore`, `0.03%` pair outliers, `P50/P95`)** — [`bench_gemm_4path.py`](./benchmarks/bench_gemm_4path.py):
  - `78.91%` weight HBM (`v3`: `75.07%`), **`1,091–1,154 GB/s` Effective Weight Bandwidth** (`~861–911 GB/s` est. physical compressed read traffic) at `M=16`, `max|v4 - Hand-Pallas| = 0.0e+00`.
  - **vs. XLA Native BF16**: **`1.16x–1.18x`** (`M=16`), **`1.13x–1.15x`** (`M=32`), **`1.03x`** (`M=64`).
  - **vs. Hand-Written Uncompressed Pallas**: **`1.22x–1.24x`** (`M=16`, near the `1/0.7891 = 1.267x` ideal weight-bandwidth ceiling), **`1.20x–1.21x`** (`M=32`), **`1.08x–1.09x`** (`M=64`), and **`2.84x–3.35x`** vs. genuine zero-transpose `Unpack-to-HBM + Hand-Pallas GEMM` (`diff = 0.0e+00`).
  - **Layout & Outlier Ablations (`--ablate-layout`, `--sweep-outliers`)**: On synthetic 14B, `F12 v2` cuts `3.9%–4.8%` off `F12 v1`; at `0.15%` outliers `v4 (VecHash)` beats `v3 (CSR-RMW)` by **`2.37x`** (`M=16`) / **`2.34x`** (`M=32`) and remains bit-exact at `0.50%–1.00%` where `v3` hits TPU v4's `1.00 MiB` SMEM limit.
- **Synthetic Long-Context Online KV & FlashDecode (`Single-Chip 2-TC Megacore`, `8k–32k`, `P50/P95` + Break-Even)** — [`bench_kv_attention_4path.py`](./benchmarks/bench_kv_attention_4path.py):
  - Online KV compression: **`157.4–192.4 GB/s`** (`EXACT=True`, `78.92%` HBM).
  - **`D=128, P=32k`**: **`1.31x`** vs. XLA Native, **`1.198x`** vs. Hand-Written FlashDecode (`868.5 GB/s` EffBW / `~685.5 GB/s` est. phys), **`5.55x`** vs. `Dec+XLA`, `max|v2-Hand| = 0.0e+00`, amortizing online encode cost in **23 decode steps** (vs. Hand-FD) / **15 steps** (vs. XLA).
  - **`D=512, P=32k`**: **`1.170x`** vs. Hand-Written FlashDecode (**26-step** break-even), **`7.78x`** vs. `Dec+XLA`, `0.96x` vs. unmasked 16-Q/head XLA `einsum`, `max|v2-Hand| = 0.0e+00`.
- **Zero-Mantissa Omission & 1,024-Stream Online Encoding (`Single-Chip Decode/Encode` + `4-Chip PCIe/ICI`)** — [`bench_hz_pcie_and_ici.py`](./benchmarks/bench_hz_pcie_and_ici.py):
  - Exploiting the joint conditional entropy drop `H(E,S,M) = H(E) + H(S,M|E)` on zero-sparse weights (`39.4%` Audio-like, `50% 2:4`, `70%` pruned), `HZ224` achieves **`55.3%` / `42.7%` / `37.1%`** payload (`SHA-256` exact), **`2.13x–2.76x`** 4-chip PCIe+decode (`1.87x` dense), and **`1.75x–2.51x`** 4-chip ICI `AllGather` (`1.37x` dense). Analytical `1-bit Bitmap + Non-Zero BF16/F12` baselines are printed alongside every workload.
  - Single-chip 1,024-stream dense online encoder (`201.3 MB`): **`49.8 GB/s` (`HZ24`) / `44.3 GB/s` (`HZ224`)**, `SHA-256` exact.
- **End-to-End 4-Chip Reshard (`4-Chip`) & Synthetic 35-Layer Gemma-4-E2B Geometry Stack (`Single-Chip 2-TC`)** — [`bench_e2e_decode_and_reshard.py`](./benchmarks/bench_e2e_decode_and_reshard.py):
  - Zero-CPU 4-chip `VecHash` reshard (`1,073.7 MB`): `178.9 GB/s/chip` encode, **`1.179x`** 4-chip `AllGather` wall-clock speedup, `-22.6%` HBM/chip.
  - Synthetic 35-layer decode stack (`B=16`, `P=8k–32k`): `128/128 (100.0%)` 8-step greedy match (`max|diff| = 0.0e+00`), **`1.152x–1.184x`** vs. Hand-Uncomp (`0.996x–1.062x` vs. XLA), `-785` to `-1,295 MB` active HBM. Real `google/gemma-4-E2B-it` 35-layer decode (`1.44x` vs. XLA / `1.095x–1.133x` vs. Hand-Uncomp at `P=32k`) and 4-chip GRPO capacity-cliff studies (`Exp 9d–9g, 13b`) are documented in [`docs/technical_report_zh.md`](./docs/technical_report_zh.md).

*Tile sizing note*: Use `n_panels = 8` (`h_tile = 512, n_tile_dn = 1024`, `k_tile = 2048`) in `LanePack-GEMM v4` and `subs_per_chunk >= 4` (`2,048` tokens/chunk) in `LanePack-KV v2` so the fixed `VecHash` header amortizes to `3.9%` (`~78.9%` total footprint).

---

## Installation

```bash
git clone https://github.com/yixiaoer/LanePack-TPU.git
cd LanePack-TPU
pip install -e .
```

Requires Python `>= 3.10`, `numpy >= 1.24`, and `jax >= 0.5` (TPU runtime required only for Pallas TPU kernels; CPU codecs, exhaustive 65,536-pattern BF16 tests, and checkpoint auditing run on CPU JAX).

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

### 2. Run Automated Tests, Streaming Checkpoint Audit & Benchmarks

```bash
# Pure-CPU bit-exact tests (all 65,536 BF16 bit patterns) & examples
JAX_PLATFORMS=cpu python tests/test_lanepack_cpu.py
JAX_PLATFORMS=cpu python examples/quickstart_cpu_and_tpu.py
JAX_PLATFORMS=cpu python examples/real_checkpoint_end2end.py --synthetic

# Stream-audit any local safetensors checkpoint (zero HF dependencies)
python examples/real_checkpoint_end2end.py --model-dir /path/to/checkpoint --max-tensors 16

# Full TPU verification suite (F12, HZ Dense/ZMO decoder, GEMM v3/v4, KV/Attn v1/v2 + lossless overflow fallback)
python tests/test_lanepack_tpu.py

# Four-path TPU benchmarks, layout/outlier ablations & end-to-end reshard/decode
python benchmarks/bench_gemm_4path.py
python benchmarks/bench_gemm_4path.py --ablate-layout
python benchmarks/bench_gemm_4path.py --sweep-outliers
python benchmarks/bench_kv_attention_4path.py
python benchmarks/bench_hz_pcie_and_ici.py
python benchmarks/bench_e2e_decode_and_reshard.py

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
│   └── kv.py                           # LanePack-KV & Attention v1/v2 + `compress_kv_v2_safe` lossless fallback
├── tests/
│   ├── test_lanepack_cpu.py            # Pure-CPU bit-exact & exhaustive 65,536 BF16 test suite
│   └── test_lanepack_tpu.py            # End-to-end TPU silicon verification & lossless overflow fallback suite
├── examples/
│   ├── quickstart_cpu_and_tpu.py       # Minimal runnable CPU & TPU example
│   └── real_checkpoint_end2end.py      # Streaming safetensors real-checkpoint audit & TPU MLP showcase
├── docs/
│   └── technical_report_zh.md          # Complete TPU v4 microarchitecture & 33-experiment technical report (ZH)
└── benchmarks/
    ├── README.md                       # Scoped TPU v4-8 benchmark, ablation, break-even & E2E tables
    ├── bench_gemm_4path.py             # Synthetic 14B/27B/70B-class 4-path MLP + `--ablate-layout` / `--sweep-outliers`
    ├── bench_kv_attention_4path.py     # Synthetic 8k–32k D=128/D=512 4-path KV & FlashDecode + break-even
    ├── bench_hz_pcie_and_ici.py        # Dense & ZMO TPU decode, 1,024-stream online encode, PCIe, ICI & Bitmap baselines
    ├── bench_e2e_decode_and_reshard.py # 4-chip VecHash online reshard & 35-layer decode stack
    └── microarch/
        ├── README.md                   # Bare-metal 8-kernel VLIW LCC (incl. NF12-style), CMEM overlap & VREG spills
        └── bench_tpu_v4_baremetal_codecs.py  # TPU v4 VLIW verification (`--analyze-only` & `tpuasm`)
```

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
