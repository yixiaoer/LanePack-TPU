# TPU v4 Microarchitecture & Bare-Metal VLIW Codec Benchmarks

This directory contains bare-metal TPU v4 VLIW microarchitecture benchmarks that measure the cycle-accurate throughput of eight hand-scheduled codecs and validate TPU v4 vector/memory hardware behavior (`va0`/`va1` asymmetric ALU slots, `vcvt.f32.s32(T=0xffffffff)` truncate-toward-zero floor, `vsetiar -> vld.iar` pipeline latency, 128 MiB Megacore shared `CMEM` overlap, and 32-VREG spill thresholds).

**Hardware scope**: Single TensorCore (`LccProbe(num_cores=1, device=0)` at `1.05 GHz`). Equivalent dual-TC chip VPU throughput is reported as `2 * 4096 * 1.05 / cyc_per_vreg` GB/s.

---

## Running

### 1. Pure-CPU Analytical & Bit-Exact Schedule Verification (No TPU Required)

```bash
python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py --analyze-only
```

Verifies all eight VLIW bundle schedules (`va0`/`va1`/`vld`/`vst` slot counts and dual-issue bounds) plus pure-NumPy bit-exact identities for `LanePack-F12 v2` unpack/encode, contiguous 96-bit `NF12`-style unpack, `LanePack-F12 Z0` branchless zero unpack, `Radix-11 v2` (`c in 0..120`), and unified 16-row single-refill `L1` extraction (`16x128` codes).

### 2. TPU v4 Silicon Cycle-Counter Execution (`tpuasm`)

Requires a TPU v4 host with `tpuasm` installed (`tpuasm==0.3.0`, `jaxlib==0.11.2`, `libtpu==0.0.49`) and an external `tpuasm_tools` harness (`LccProbe`, `bundle`, `read_lcc`, and optional `issue_model`):

```bash
TPUASM_TOOLS_DIR=/path/to/tpuasm_tools \
  python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py
```

---

## Verified TPU v4 Silicon Measurements (`Single TC`, `1.05 GHz`)

### 1. Hand-Scheduled VLIW Codec Comparison (`HW LCC` vs. Static Cycle Model)

All eight kernels verified `EXACT=True` on real TPU v4 silicon and matched the static issue model with `Delta = +0.00` cycles on every tested kernel:

| Codec Kernel | VALU Ops (`va1` Shifts) | Const VREGs | Bundles / 4 VREGs | Silicon LCC (`cyc/VREG/TC`) | Static Model (`cyc`) | Delta | Dual-TC VPU Throughput (`GB/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Contiguous 96-bit `NF12`-style** (39 ops + ping-pong, excl. outlier lookup) | `39` (`12`) | `7` | `20` | `5.00` | `5.00` | `+0.00` | `1,720.3 GB/s` |
| **LanePack-F12 v1** (vertical 32 ops + `vld`/`vst` ping-pong) | `32` (`8`) | `4` | `16` | `4.00` | `4.00` | `+0.00` | `2,150.4 GB/s` |
| **LanePack-F12 v2** (vertical 28 ops bit-aligned + ping-pong) | `28` (`8`) | `5` | `14` | **`3.50`** | **`3.50`** | **`+0.00`** | **`2,457.6 GB/s`** |
| **LanePack-F12 v2 Online Encode** (29 ops + ping-pong) | `29` (`8`) | `8` | `15` | **`3.75`** | **`3.75`** | **`+0.00`** | **`2,293.8 GB/s`** |
| **LanePack-F12 Z0** (12-op `0x70` branchless zero) | `48` (`12`) | `4` | `24` | **`6.00`** | **`6.00`** | **`+0.00`** | **`1,433.6 GB/s`** |
| **Radix-11 v2** (`vcvt T=0xffffffff` + bit-aligned SM) | `71` (`24`) | `8` | `36` | `9.00` | `9.00` | `+0.00` | `955.7 GB/s` |
| **LanePack-HZ24 v2** (zero-stall IAR + unified L0) | `70/VREG` | — | `156` (`39/VREG`) | `39.00` | `39.00` | `+0.00` | `220.6 GB/s` |
| **LanePack-HZ224 v2** (16-row unified L1 + zero-stall) | `119/VREG` | — | `248` (`62/VREG`) | `62.00` | `62.00` | `+0.00` | `138.7 GB/s` |

*Design-space takeaways*:
- **Why vertical 2D-VREG bit-alignment beats contiguous 96-bit (`NF12`-style) packing on TPU v4**: Linearly packing 8 × 12-bit values across 3 × 32-bit words splits elements `x2` and `x5` across word boundaries, requiring `39` VALU ops, `12` `va1`-only shifts, and `7` pinned mask VREGs (`5.00 cyc/VREG`, leaving minimal headroom under the `~5.3 cyc/VREG` HBM budget before accounting for outlier patching or fused activations). Vertical 4-VREG striping (`F12 v1`, `4.00 cyc`) eliminates cross-word splits, and bit-aligning even slots to `0x807F807F` (`F12 v2`, `3.50 cyc`) delivers **`1.43x`** higher unpack throughput than contiguous `NF12`-style packing while freeing 2 VREGs.
- **Why `<12-bit` division-based codecs exceed the HBM budget**: Within the explored codec family, `Radix-11 v2` (`9.00 cyc/VREG`) exceeds the `~5.3 cyc/VREG` single-chip HBM decode budget due to lacking a 32-bit integer multiplier (`vcvt -> vmul.f32 -> vcvt` chains).

### 2. TPU v4 `vsetiar` Indirect Gather & `CMEM` Overlap Findings

- **`vsetiar.raw -> d*vnop -> vld.iar0 -> vadd` latency sweep**: `d=0..3` all measure `19 cyc`, then climb monotonically by `+1 cyc` (`d=4:20`, `d=5:21`, ..., `d=8:24`), identifying a **4-cycle** settle latency for `vsetiar -> vld.iar`. Hoisting `vsetiar` by `>= 6` bundles hides IAR pipeline stalls.
- **`vsetiar.lane(ptr[l]) + vld.iar0`**: Verified bit-exact 8-row per-lane vector gather without `ptr - s` vector subtraction.
- **128 MiB Megacore Shared `CMEM` + `LanePack-F12 v2`**:
  - `CMEM -> VMEM DMA` steady-state slope is `0.500 cyc/KiB` (`2,150 GB/s/TC = 4,301 GB/s/chip`), and is **`1.36x` faster** than direct pipelined `cld.8x128 crf, [cmem]` (`409` vs `557` cycles for `192 KiB`).
  - Storing weights in `LanePack-F12 v2` expands `128 MiB` on-chip `CMEM` to **`170.7 MiB` lossless BF16**.
  - Overlapping `192 KiB` `CMEM -> VMEM DMA` (`409 cyc`) with `64-VREG` (`256 KiB` BF16) `LanePack-F12 v2` VPU decode (`237 cyc`) completes in **`411 cyc`** vs `633 cyc` sequential (**`222 / 224 = 99.1%` of VPU unpack latency hidden**).

### 3. 32-VREG Compiler Spill Cliff (`VMEM-Acc` Trigger in `lanepack.gemm`)

Disassembling compiled Pallas `LanePack-GEMM` kernels on TPU v4 (synthetic `14B`-class 8-layer MLP, `n_panels = 8`) shows why `lanepack.gemm.build_fused_mlp_kernel` enables contiguous `VMEM-Acc` whenever `(M_kern // 8) * max_panels >= 32`:

| Batch `M` | `RegAcc` Bundles / `vld` / `vst` | `VMEM-Acc` Bundles / `vld` / `vst` | Spill Reduction |
|---:|---|---|---|
| `M = 16` (`16` acc VREGs) | `4,547` / `1,256` / `781` | `4,923` / `1,377` / `887` | `RegAcc` fits in 32 VREGs |
| `M = 32` (`32` acc VREGs) | `6,118` / `1,907` / `1,186` | `5,930` / `1,744` / `1,128` | `-188` bundles, `-163` `vld`, `-58` `vst` |
| `M = 64` (`64` acc VREGs) | `8,598` / `2,969` / `1,973` | `7,829` / `2,489` / `1,600` | `-769` bundles, `-480` `vld`, `-373` `vst` (`-10.3%` latency) |
