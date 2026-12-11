# Benchmarks & Reproducibility (TPU v4-8)

Every metric in [`README.md`](../README.md) is reproducible with the standalone scripts in this directory. All Pallas/JAX results below were collected on TPU v4-8 (`jax=0.11.1`, `jaxlib=0.11.1`, `libtpu=0.0.46`, `bfloat16`); bare-metal VLIW results in [`microarch/`](./microarch/README.md) used `tpuasm=0.3.0`, `jaxlib=0.11.2`, `libtpu=0.0.49`.

**Hardware & workload scope**:

| Benchmark | Active Hardware Scope | Workload Type |
|---|---|---|
| `microarch/bench_tpu_v4_baremetal_codecs.py` | Single TensorCore (`device=0`, `1.05 GHz`) | Synthetic bit-exact 8,192-BF16 tiles |
| `bench_gemm_4path.py` | Single-Chip 2-TC Megacore (`jax.devices()[0]`) | Synthetic MLP stacks with 14B/27B/70B-class shapes (`0.03%` pair outliers) |
| `bench_kv_attention_4path.py` | Single-Chip 2-TC Megacore (`jax.devices()[0]`) | Synthetic `8k–32k` KV tensors (`0.042%` outliers) |
| `bench_hz_pcie_and_ici.py` | Single-Chip 2-TC (Decode/Online Enc) + 4-Chip (PCIe/ICI) | Synthetic Dense / Multimodal / Pruned (optional `--model-dir` real safetensors) |
| `bench_e2e_decode_and_reshard.py` | 4-Chip (Part 1 Reshard) + Single-Chip 2-TC (Part 2 Decode) | Synthetic 35-layer Gemma-4-E2B geometry (optional `--model-dir` real MLP) |

---

## 1. Synthetic 14B / 27B / 70B-Class MLP Stacks (`benchmarks/bench_gemm_4path.py`)

```bash
python benchmarks/bench_gemm_4path.py --models 14B 27B 70B --batch-sizes 16 32 64
```

Hardware scope: **Single-Chip 2-TC Megacore**. Correctness is checked directly on the **exact timed multi-layer stacked functions** (`max|LanePack-v4 - Hand-Pallas| == 0.0e+00`, `max|Unpack+GEMM - Hand-Pallas| == 0.0e+00`):
1. **XLA Native BF16**: `jax.jit` multi-layer `lax.fori_loop` FP32 RMSNorm + Gate/Up + FP32 GeGLU + Down.
2. **Hand-Pallas BF16**: Identical persistent Megacore 2-TC tiling, VMEM-Acc, and FP32 GeGLU reading raw BF16.
3. **Unpack-to-HBM + GEMM**: Genuine bit-exact `F12 v2 + VecHash + CSR` decompression to HBM (`optimization_barrier`-materialized, zero artificial transpose penalty, zero duplicate raw weights), feeding only unpacked HBM tiles into Hand-Pallas GEMM.
4. **LanePack-GEMM v3 (CSR-RMW) & v4 (InReg 1-Slot VecHash)**: `75.07%` / `78.91%` weight HBM footprint (`-24.9%` / `-21.1%` HBM).

*Note on bandwidth*: **Eff. Weight BW** is `raw_weight_bytes / latency`; **Est. Phys. Read** is `Eff. Weight BW × 0.7891` (estimated compressed weight HBM read traffic, excluding activations/metadata).

| Synthetic Shape (Layers, Raw GB) | Batch `M` | XLA P50 (P95) | Hand-Pallas P50 (P95) | Unpack+GEMM P50 (`vs v4`) | v3 P50 | **v4 P50 (P95)** | **v4 Eff. BW (Est. Phys.)** | **v4 vs XLA** | **v4 vs Hand** | `max\|v4-Hand\|` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **14B-class** (`8L`, `3.22 GB`) | `16` | `3.416` (`3.426`) | `3.599` (`3.622`) | `9.491 ms` (`3.21x`) | `2.882 ms` | **`2.953 ms`** (`2.964`) | **`1,090.7 GB/s`** (`~861`) | **`1.157x`** | **`1.219x`** | `0.0e+00` |
| **14B-class** (`8L`, `3.22 GB`) | `32` | `3.424` (`3.438`) | `3.612` (`3.625`) | `9.505 ms` (`3.15x`) | `3.419 ms` | **`3.018 ms`** (`3.032`) | **`1,067.2 GB/s`** (`~842`) | **`1.134x`** | **`1.197x`** | `0.0e+00` |
| **14B-class** (`8L`, `3.22 GB`) | `64` | `3.433` (`3.445`) | `3.626` (`3.642`) | `9.526 ms` (`2.84x`) | `3.770 ms` | **`3.351 ms`** (`3.361`) | **`961.4 GB/s`** (`~759`) | **`1.025x`** | **`1.082x`** | `0.0e+00` |
| **27B-class** (`8L`, `6.04 GB`) | `16` | `6.183` (`6.189`) | `6.472` (`6.502`) | `17.492 ms` (`3.33x`) | `5.177 ms` | **`5.260 ms`** (`5.279`) | **`1,148.2 GB/s`** (`~906`) | **`1.176x`** | **`1.230x`** | `0.0e+00` |
| **27B-class** (`8L`, `6.04 GB`) | `32` | `6.186` (`6.193`) | `6.480` (`6.516`) | `17.515 ms` (`3.24x`) | `6.175 ms` | **`5.414 ms`** (`5.430`) | **`1,115.6 GB/s`** (`~880`) | **`1.143x`** | **`1.197x`** | `0.0e+00` |
| **27B-class** (`8L`, `6.04 GB`) | `64` | `6.192` (`6.203`) | `6.501` (`6.532`) | `17.543 ms` (`2.91x`) | `6.831 ms` | **`6.036 ms`** (`6.053`) | **`1,000.7 GB/s`** (`~790`) | **`1.026x`** | **`1.077x`** | `0.0e+00` |
| **70B-class** (`4L`, `5.64 GB`) | `16` | `5.751` (`5.761`) | `6.066` (`6.125`) | `16.357 ms` (`3.35x`) | `4.821 ms` | **`4.884 ms`** (`4.955`) | **`1,154.1 GB/s`** (`~911`) | **`1.177x`** | **`1.242x`** | `0.0e+00` |
| **70B-class** (`4L`, `5.64 GB`) | `32` | `5.751` (`5.762`) | `6.076` (`6.108`) | `16.363 ms` (`3.26x`) | `5.736 ms` | **`5.022 ms`** (`5.036`) | **`1,122.6 GB/s`** (`~886`) | **`1.145x`** | **`1.210x`** | `0.0e+00` |
| **70B-class** (`4L`, `5.64 GB`) | `64` | `5.758` (`5.768`) | `6.064` (`6.138`) | `16.350 ms` (`2.93x`) | `6.332 ms` | **`5.584 ms`** (`5.598`) | **`1,009.6 GB/s`** (`~797`) | **`1.031x`** | **`1.086x`** | `0.0e+00` |

*Physics check*: Unpack-to-HBM + GEMM transfers `78.9%` read + `100%` write + `100%` read = `278.9%` HBM weight traffic (`3.53x` that of fused `v4`), closely matching the measured `3.21x–3.35x` latency ratio at `M=16`.

### 1.1 Layout & VecHash Ablation (`--ablate-layout`, Synthetic 14B-Class, Single-Chip 2-TC)

```bash
python benchmarks/bench_gemm_4path.py --ablate-layout
```

Isolates `F12 v1` (32-op byte-interleaved + CSR) -> `v3` (`F12 v2` 28-op bit-aligned + CSR) -> `v4` (`F12 v2` 28-op + `InReg VecHash`):

| Batch `M` | `v1` (`32op+CSR`) | `v3` (`28op+CSR`) | `v4` (`28op+VecHash`) | Bit-Aligned Layout Gain (`v1->v3`) | `VecHash` Gain (`v3->v4`) |
|---:|---:|---:|---:|---:|---:|
| `16` | `3.006 ms` | `2.888 ms` | `2.940 ms` | `-3.9%` (`1.041x`) | `-1.8%` (`0.982x`, `+3.8%` header) |
| `32` | `3.595 ms` | `3.422 ms` | **`3.020 ms`** | `-4.8%` (`1.051x`) | **`-11.7%` (`1.133x`)** |
| `64` | `3.937 ms` | `3.775 ms` | **`3.349 ms`** | `-4.1%` (`1.043x`) | **`-11.3%` (`1.127x`)** |

### 1.2 Outlier-Rate Crossover (`--sweep-outliers`, Synthetic 14B-Class, Single-Chip 2-TC)

```bash
python benchmarks/bench_gemm_4path.py --sweep-outliers
```

| Pair Outlier Rate | `VecHash` In-Reg Hit | `v3` / `v4` HBM | `M=16` `v3` vs **`v4`** (`v4/v3`) | `M=32` `v3` vs **`v4`** (`v4/v3`) | `v4` vs XLA / Hand (`M=16`) |
|---|---:|---:|---|---|---|
| `0.03%` (dense LLM regime) | `99.47%` | `75.07%` / `78.91%` | `2.877` vs **`2.942 ms`** (`0.978x`) | `3.412` vs **`3.013 ms`** (**`1.132x`**) | **`1.157x`** / **`1.220x`** |
| `0.15%` (5x outlier regime) | `96.04%` | `75.31%` / `78.92%` | `6.982` vs **`2.950 ms`** (**`2.367x`**) | `7.526` vs **`3.214 ms`** (**`2.342x`**) | **`1.155x`** / **`1.215x`** |
| `0.50%` (17x heavy-tail) | `86.49%` | `76.01%` / `79.05%` | `SMEM_OOM` vs **`4.438 ms`** | `SMEM_OOM` vs **`5.048 ms`** | `0.767x` / `0.809x` |
| `1.00%` (33x extreme tail) | `74.93%` | `77.00%` / `79.41%` | `SMEM_OOM` vs **`42.139 ms`** | `SMEM_OOM` vs **`42.709 ms`** | `0.081x` / `0.085x` |

---

## 2. Synthetic Online Lossless KV & FlashDecode + Break-Even (`benchmarks/bench_kv_attention_4path.py`)

```bash
python benchmarks/bench_kv_attention_4path.py --contexts 8192 16384 32768
```

Hardware scope: **Single-Chip 2-TC Megacore**, dynamic HBM `bp_kv = pack_kv_base_exps(...)` (0 JIT recompiles across layers), `subs_per_chunk = 4` (`78.92%` HBM). All 4 paths compute on identical KV values (`max|v2 - Hand-FD| == 0.0`, `max|Dec+XLA - XLA| == 0.0`, `relL2(v2, XLA) <= 1.6e-3`).

**Break-even decode steps**: `N_be = ceil(T_encode / (T_baseline - T_lanepack))`, measuring how many decode steps reading the compressed prefix KV cache are required to amortize its one-time online compression cost.

| Head Dim & Context | Raw KV | Online KV Enc P50 (P95) | XLA P50 | Hand-FD P50 | Dec+XLA P50 | **LanePack-v2 P50 (P95)** | **vs XLA** | **vs Hand-FD** | **Break-Even (vs Hand / XLA)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D=128`, `P=8,192` | `268.4 MB` | `1.71 ms` (`1.74`, `157.4 GB/s`) | `0.588 ms` | `0.475 ms` | `1.742 ms` | **`0.432 ms`** (`0.455`) | **`1.36x`** | **`1.101x`** | **`39`** / **`11`** steps |
| `D=128`, `P=16,384` | `536.9 MB` | `3.05 ms` (`3.06`, `176.3 GB/s`) | `0.701 ms` | `0.786 ms` | `3.321 ms` | **`0.707 ms`** (`0.722`) | `0.99x` | **`1.111x`** | **`39`** / `N/A` steps |
| `D=128`, `P=32,768` | `1,073.7 MB` | `5.58 ms` (`5.64`, `192.3 GB/s`) | `1.621 ms` | `1.481 ms` | `6.857 ms` | **`1.236 ms`** (`1.253`) | **`1.31x`** | **`1.198x`** | **`23`** / **`15`** steps |
| `D=512`, `P=32,768` | `1,073.7 MB` | `5.58 ms` (`5.60`, `192.4 GB/s`) | `1.220 ms` | `1.483 ms` | `9.862 ms` | **`1.267 ms`** (`1.282`) | `0.96x` | **`1.170x`** | **`26`** / `N/A` steps |

*Interpretation*: Online KV compression becomes latency-positive after **23–39 decode steps** vs. Hand-Written FlashDecode (and **11–15 steps** vs. XLA where XLA is slower), while immediately reducing KV HBM capacity by `21.1%` from step 0. Short-output requests (`< 25` generated tokens) with ample HBM should keep KV uncompressed unless HBM capacity is the bottleneck.

---

## 3. `LanePack-HZ224/HZ24` Decode, Online Encode, PCIe, ICI & Sparse Baselines (`benchmarks/bench_hz_pcie_and_ici.py`)

```bash
python benchmarks/bench_hz_pcie_and_ici.py
# Or stream real weights from any local safetensors directory:
python benchmarks/bench_hz_pcie_and_ici.py --model-dir /path/to/checkpoint
```

Hardware scope: **Single-Chip 2-TC** for TPU Pallas Decode & Part 2 Online Encode; **4-Chip TPU v4-8** (`536.9 MB` total, 100% SHA-256 bit-exact) for PCIe+Decode and ICI `AllGather`.

Analytical baselines shown alongside `HZ224`:
- `ExpOnly_LB = (8 + H(E)) / 16` (assumes dense 8-bit sign+mantissa even for exact `+0.0`);
- `CondJoint_LB = (H(E) + 8*(1 - p0)) / 16` (via joint conditional entropy `H(E,S,M) = H(E) + H(S,M|E)`);
- `Ideal_Bitmap+BF16 = (1 + 16*(1 - p0)) / 16` and `Ideal_Bitmap+F12 = (1 + 12*(1 - p0)) / 16` (ideal zero-metadata / zero-alignment sparse footprints).

| Workload (`536.9 MB` / 4 chips) | `+0.0` | ExpOnly LB | CondJoint LB | Ideal Bitmap+BF16 / +F12 | **HZ224 Payload / HBM** | Single-Chip Decode | **4-Chip PCIe+Dec** | **4-Chip ICI Wire** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense (`0%` zero) | `0.0%` | `65.91%` | `65.91%` | `106.25%` / `81.25%` | `71.39%` / `71.96%` | `97.2 GB/s` | **`1.87x`** (`50.17->26.87ms`) | **`1.37x`** (`6.82->4.96ms`) |
| Audio-Like FFN (ZMO) | `39.4%` | `65.69%` | `45.99%` | `66.86%` / `51.71%` | **`55.26%`** / `56.22%` | `63.2 GB/s` | **`2.13x`** (`49.91->23.40ms`) | **`1.75x`** (`6.81->3.90ms`) |
| `50%` `2:4` Pruned (ZMO) | `50.0%` | `61.65%` | `36.65%` | `56.25%` / `43.75%` | **`42.66%`** / `43.33%` | `85.7 GB/s` | **`2.62x`** (`47.25->18.02ms`) | **`2.21x`** (`6.82->3.08ms`) |
| `70%` Unstruct (ZMO) | `70.0%` | `60.28%` | `25.28%` | `36.25%` / `28.75%` | **`37.13%`** / `37.79%` | `66.3 GB/s` | **`2.76x`** (`45.51->16.50ms`) | **`2.51x`** (`6.82->2.72ms`) |

*Sparse-baseline observation*: At `0%–50%` sparsity, `HZ224` beats `Ideal_Bitmap+BF16` and matches/edges `Ideal_Bitmap+F12` (`42.66%` vs `43.75%` at `50% 2:4`) while keeping a unified LUT-free SIMD decoder (`63–97 GB/s/chip`). At `70%` unstructured sparsity, an ideal `Bitmap+F12` (`28.75%`) would have smaller raw footprint; `HZ224` remains competitive here primarily when a single unified codec must handle both dense and sparse tensors without separate sparse-index decoders.

**Part 2 — Single-Chip 2-TC 1,024-Stream TPU Online Encoder** (`201.3 MB` `[1536, 65536]` BF16, vectorized full `[0..255]` exponent search, `EXACT=True`):
- **`HZ24`**: `Realized = 74.09%`, **`P50 = 4.05 ms` (`P95 = 4.07 ms`, `49.8 GB/s/chip`)**, `0` overflows, SHA-256 exact.
- **`HZ224`**: `Realized = 73.05%`, **`P50 = 4.55 ms` (`P95 = 4.57 ms`, `44.3 GB/s/chip`)**, `0` overflows, SHA-256 exact.

---

## 4. End-to-End 4-Chip Reshard & 35-Layer Decode Stack (`benchmarks/bench_e2e_decode_and_reshard.py`)

```bash
python benchmarks/bench_e2e_decode_and_reshard.py
# Or stream real 35-layer Gemma-4-E2B MLP weights from disk:
python benchmarks/bench_e2e_decode_and_reshard.py --model-dir /path/to/gemma-4-E2B-it
```

- **Part 1 — 4-Chip Zero-CPU `VecHash` Online Weight Reshard (`1,073.7 MB` = `268.4 MB/chip`)**:
  - Single-chip online encode: `268.4 -> 207.7 MB (77.37%)`, `0` 4-way overflows, SHA-256 exact, `P50 = 1.500 ms` (`P95 = 1.533 ms`, `178.9 GB/s/chip`).
  - 4-chip `AllGather` wall-clock: Raw BF16 `13.301 ms` (`P95 = 13.349`) -> Zero-CPU `VecHash` Encode + Compressed `AllGather` **`11.278 ms`** (`P95 = 11.596`, **`1.179x`**), `-22.6%` HBM/chip.
- **Part 2 — Single-Chip 2-TC Synthetic 35-Layer Gemma-4-E2B Geometry Decode Stack** (`B=16`, 15×6144 + 20×12288 `GEMM v4` MLPs + 7 global `D=512` `Attention v2` passes with `return_lse=True`):
  - **8-Step Autoregressive Parity (`P=8,192`)**: **`128/128 (100.0%)`** exact greedy match vs. Hand-Uncompressed, `max|hidden diff| = 0.0e+00`.

| Context `P` (`B=16`, Synthetic) | Active HBM (Raw -> LanePack) | XLA P50 (P95) | Hand-Uncomp P50 (P95) | **LanePack P50 (P95)** | **vs XLA** | **vs Hand** | `max\|diff\|` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `3,919.6 -> 3,134.1 MB` (`-785 MB`) | `6.21 ms` (`6.22`) | `6.73 ms` (`6.75`) | **`5.84 ms`** (`5.86`, `2,739 tok/s`) | **`1.062x`** | **`1.152x`** | `0.0e+00` |
| `16,384` | `4,724.9 -> 3,769.6 MB` (`-955 MB`) | `7.88 ms` (`7.90`) | `9.09 ms` (`9.12`) | **`7.77 ms`** (`7.80`, `2,060 tok/s`) | **`1.015x`** | **`1.170x`** | `0.0e+00` |
| `32,768` | `6,335.5 -> 5,040.6 MB` (`-1,295 MB`) | `11.58 ms` (`11.60`) | `13.76 ms` (`13.78`) | **`11.62 ms`** (`11.66`, `1,377 tok/s`) | `0.996x` | **`1.184x`** | `0.0e+00` |

---

## 5. Bare-Metal VLIW Microarchitecture & Technical Report

- **Bare-metal 8-kernel VLIW LCC (incl. Contiguous 96-bit `NF12`-style ablation), `vsetiar` latency, `CMEM` overlap & 32-VREG spill forensics**: [`benchmarks/microarch/README.md`](./microarch/README.md) & [`bench_tpu_v4_baremetal_codecs.py`](./microarch/bench_tpu_v4_baremetal_codecs.py).
- **Complete Chinese Technical Report (33 TPU v4-8 experiments incl. real Gemma-4-E2B checkpoint & 4-chip GRPO)**: [`docs/technical_report_zh.md`](../docs/technical_report_zh.md).
