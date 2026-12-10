# Benchmarks & Reproducibility (4-Chip TPU v4-8)

Every headline metric in [`README.md`](../README.md) is directly reproducible with the three self-contained four-path benchmark scripts below. All results were measured on a 4-chip TPU v4-8 (`JAX`, `bfloat16`, `0.03%` real-model-matched pair outlier rate for GEMM, `0.042%` for KV).

---

## 1. Fused Decode MLP (`benchmarks/bench_gemm_4path.py`)

```bash
python benchmarks/bench_gemm_4path.py --models 14B 27B 70B --batch-sizes 16 32 64
```

Compares four paths on identical BF16 weights (`max|LanePack-v4 - Hand-Pallas| == 0.0e+00`, bit-exact parity):
1. **XLA Native BF16**: `jax.jit` multi-layer RMSNorm + Gate/Up + GeGLU + Down.
2. **Hand-Pallas BF16**: Identical persistent Megacore 2-TC tiling and VMEM-Acc reading raw BF16.
3. **Unpack+XLA**: Standalone TPU F12 v2 decompress-to-HBM followed by XLA Native GEMM (shows why in-register fusion is essential).
4. **LanePack-GEMM v3 (CSR-RMW) & v4 (InReg 1-Slot VecHash)**: `75.07%` / `78.91%` weight HBM footprint (`-24.9%` / `-21.1%` HBM).

| Model (Layers, Raw GB) | Batch `M` | XLA Native | Hand-Pallas | Unpack+XLA | LanePack v3 | **LanePack v4** | **v4 Eff. BW** | **v4 vs XLA** | **v4 vs Hand** | `max\|v4-Hand\|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **14B** (`8L`, `3.22 GB`) | `16` | `3.400 ms` | `3.438 ms` | `13.845 ms` | `2.723 ms` | **`2.787 ms`** | **`1,155.9 GB/s`** | **`1.220x`** | **`1.234x`** | `0.0e+00` |
| **14B** (`8L`, `3.22 GB`) | `32` | `3.388 ms` | `3.453 ms` | `13.869 ms` | `3.254 ms` | **`2.853 ms`** | **`1,129.1 GB/s`** | **`1.188x`** | **`1.210x`** | `0.0e+00` |
| **14B** (`8L`, `3.22 GB`) | `64` | `3.704 ms` | `3.477 ms` | `13.996 ms` | `3.608 ms` | **`3.188 ms`** | **`1,010.5 GB/s`** | **`1.162x`** | **`1.091x`** | `0.0e+00` |
| **27B** (`8L`, `6.04 GB`) | `16` | `6.021 ms` | `6.304 ms` | `25.935 ms` | `5.013 ms` | **`5.094 ms`** | **`1,185.7 GB/s`** | **`1.182x`** | **`1.238x`** | `0.0e+00` |
| **27B** (`8L`, `6.04 GB`) | `32` | `6.019 ms` | `6.315 ms` | `25.933 ms` | `6.011 ms` | **`5.252 ms`** | **`1,149.9 GB/s`** | **`1.146x`** | **`1.202x`** | `0.0e+00` |
| **27B** (`8L`, `6.04 GB`) | `64` | `6.052 ms` | `6.338 ms` | `25.947 ms` | `6.663 ms` | **`5.872 ms`** | **`1,028.6 GB/s`** | **`1.031x`** | **`1.079x`** | `0.0e+00` |
| **70B** (`4L`, `5.64 GB`) | `16` | `5.592 ms` | `5.887 ms` | `24.207 ms` | `4.653 ms` | **`4.725 ms`** | **`1,192.9 GB/s`** | **`1.183x`** | **`1.246x`** | `0.0e+00` |
| **70B** (`4L`, `5.64 GB`) | `32` | `5.595 ms` | `5.894 ms` | `24.210 ms` | `5.572 ms` | **`4.860 ms`** | **`1,159.9 GB/s`** | **`1.151x`** | **`1.213x`** | `0.0e+00` |
| **70B** (`4L`, `5.64 GB`) | `64` | `5.603 ms` | `5.932 ms` | `24.219 ms` | `6.162 ms` | **`5.415 ms`** | **`1,041.0 GB/s`** | **`1.035x`** | **`1.095x`** | `0.0e+00` |

*Tile sizing note*: `k_tile = 2048`/`2560` and `h_tile = 512, n_tile_dn = 1024` (`n_panels = 8`) amortize `VecHash`'s 20-row header to `3.9%` (`78.91%` total footprint) and saturate TPU v4 HBM DMA.

### 1.1 Outlier-Rate Crossover (`LanePack-GEMM v3` vs `v4`)

```bash
python benchmarks/bench_gemm_4path.py --sweep-outliers
```

Sweeps 14B (`8L`, `3.22 GB`) across pair outlier rates `0.03% -> 0.15% -> 0.50% -> 1.00%` (`max|v4 - Hand-Pallas| == 0.0e+00` everywhere):

| Pair Outlier Rate | `VecHash` In-Reg Hit | `v3` / `v4` HBM | `M=16` `v3` vs **`v4`** (`v4/v3`) | `M=32` `v3` vs **`v4`** (`v4/v3`) | `v4` vs XLA / Hand (`M=16`) |
|---|---:|---:|---|---|---|
| `0.03%` (real Gemma-4 regime) | `99.47%` | `75.07%` / `78.91%` | `2.723` vs **`2.780 ms`** (`0.979x`) | `3.253` vs **`2.852 ms`** (**`1.141x`**) | **`1.221x`** / **`1.238x`** |
| `0.15%` (5x outlier regime) | `96.04%` | `75.31%` / `78.92%` | `6.818` vs **`2.786 ms`** (**`2.447x`**) | `7.362` vs **`3.056 ms`** (**`2.409x`**) | **`1.218x`** / **`1.234x`** |
| `0.50%` (17x heavy-tail) | `86.49%` | `76.01%` / `79.05%` | `SMEM_OOM` vs **`4.279 ms`** | `SMEM_OOM` vs **`4.886 ms`** | `0.794x` / `0.803x` |
| `1.00%` (33x extreme tail) | `74.93%` | `77.00%` / `79.41%` | `SMEM_OOM` vs **`41.951 ms`** | `SMEM_OOM` vs **`42.511 ms`** | `0.081x` / `0.082x` |

*Takeaway*: `v4` (`InReg VecHash`) beats `v3` (`CSR-RMW`) by **`2.45x`** at `0.15%` pair outliers and stays bit-exact at `0.50%–1.00%` where `v3` exceeds TPU v4's `1.00 MiB` SMEM limit; above `~0.5%` heavy-tail / zero-sparse rates, switch to `Z0` mode or `LanePack-HZ224`.

---

## 2. Online Lossless KV Cache & FlashDecode (`benchmarks/bench_kv_attention_4path.py`)

```bash
python benchmarks/bench_kv_attention_4path.py --contexts 8192 16384 32768
```

Uses dynamic HBM-resident `bp_kv = pack_kv_base_exps(...)` (zero JIT recompilation across layers) with `subs_per_chunk = 4` (`78.92%` KV HBM, `-21.1%` savings).

| Head Dim & Context | Raw KV | Online KV v2 Enc | XLA Native (Unmasked) | Hand-FD | Dec+XLA | **LanePack-Attn v2** | **vs XLA** | **vs Hand-FD** | `max\|v2-Hand\|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D=128`, `P=8,192` | `268.4 MB` | `1.70 ms` (`157.8 GB/s`) | `0.590 ms` | `0.479 ms` | `1.746 ms` | **`0.438 ms`** (`612.9 GB/s`) | **`1.35x`** | **`1.094x`** | `0.0e+00` |
| `D=128`, `P=16,384` | `536.9 MB` | `2.95 ms` (`181.8 GB/s`) | `0.705 ms` | `0.819 ms` | `3.326 ms` | **`0.711 ms`** (`755.6 GB/s`) | `0.99x` | **`1.152x`** | `0.0e+00` |
| `D=128`, `P=32,768` | `1,073.7 MB` | `5.64 ms` (`190.4 GB/s`) | `1.622 ms` | `1.486 ms` | `6.843 ms` | **`1.242 ms`** (`864.7 GB/s`) | **`1.31x`** | **`1.196x`** | `0.0e+00` |
| `D=512`, `P=32,768` | `1,073.7 MB` | `5.59 ms` (`192.1 GB/s`) | `1.224 ms` | `1.490 ms` | `9.867 ms` | **`1.265 ms`** (`848.9 GB/s`) | `0.97x` | **`1.178x`** | `0.0e+00` |

*Note*: `XLA Native` above runs an unmasked contiguous `einsum` with 16 queries/head; in masked/paged autoregressive serving, XLA latency is significantly higher.

---

## 3. `LanePack-HZ224` + Zero-Mantissa Omission: TPU Decode, PCIe & 4-Chip ICI (`benchmarks/bench_hz_pcie_and_ici.py`)

```bash
python benchmarks/bench_hz_pcie_and_ici.py
```

Exercises `lanepack.hz.encode_hz224_tpu_shard` and `lanepack.hz.build_hz224_decoder_tpu` across all 4 TPU v4-8 chips (`536.9 MB` total, 100% SHA-256 bit-exact):

| Workload | Exact `+0.0` | DFloat11 LB (SoL) | **HZ224 Payload / HBM** | TPU Pallas Decode | **4-Chip PCIe+Decode** | **4-Chip ICI AllGather (Wire)** |
|---|---:|---:|---:|---:|---:|---:|
| Dense LLM | `0.0%` | `65.91%` (`1.52x`) | `71.39%` / `71.96%` | `97.5 GB/s/chip` | **`1.84x`** (`48.17 -> 26.13 ms`) | **`1.38x`** (`6.81 -> 4.95 ms`) |
| 50% `2:4` Pruned (ZMO) | `50.0%` | `61.65%` (`1.62x`) | **`42.66%`** / `43.33%` (`0` out) | `86.9 GB/s/chip` | **`2.53x`** (`48.52 -> 19.21 ms`) | **`2.21x`** (`6.80 -> 3.07 ms`) |
| 70% Unstruct Pruned (ZMO) | `70.0%` | `60.28%` (`1.66x`) | **`37.11%`** / `37.76%` | `66.5 GB/s/chip` | **`3.21x`** (`55.67 -> 17.34 ms`) | **`2.51x`** (`6.80 -> 2.71 ms`) |

---

## 4. TPU v4 Bare-Metal VLIW Microarchitecture & Technical Report

- **Bare-metal VLIW codec LCC, `vsetiar` latency, `CMEM` overlap & 32-VREG spill forensics**: See [`benchmarks/microarch/README.md`](./microarch/README.md) and [`benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py`](./microarch/bench_tpu_v4_baremetal_codecs.py) (supports pure-CPU `--analyze-only` mode as well as silicon `tpuasm` mode).
- **Complete Chinese Technical Report (33 TPU v4-8 experiments)**: See [`docs/technical_report_zh.md`](../docs/technical_report_zh.md).
