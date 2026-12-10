# TPU v4 Microarchitecture & Bare-Metal VLIW Codec Benchmarks

This directory contains bare-metal TPU v4 VLIW microarchitecture benchmarks that establish the cycle-accurate throughput roof of each LanePack codec and validate TPU v4 vector/memory hardware behavior (`va0`/`va1` asymmetric ALU slots, `vcvt.f32.s32(T=0xffffffff)` truncate-toward-zero floor, `vsetiar -> vld.iar` pipeline latency, 128 MiB Megacore shared `CMEM` overlap, and 32-VREG spill thresholds).

---

## Running

### 1. Pure-CPU Analytical & Bit-Exact Schedule Verification (No TPU Required)

```bash
python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py --analyze-only
```

Verifies all five VLIW bundle schedules (`va0`/`va1`/`vld`/`vst` slot counts and dual-issue lower bounds) plus pure-NumPy bit-exact identities for `LanePack-F12 v2` (8,192 BF16), `Radix-11 v2` (`c in 0..120`), and unified 16-row single-refill `L1` extraction (`16x128` codes).

### 2. TPU v4 Silicon Cycle-Counter Execution (`tpuasm`)

Requires a TPU v4 host with `tpuasm` installed and an external `tpuasm_tools` harness (`LccProbe`, `bundle`, `read_lcc`, and optional `issue_model`):

```bash
TPUASM_TOOLS_DIR=/path/to/tpuasm_tools \
  python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py
```

---

## Verified TPU v4-8 Silicon Measurements (`1.05 GHz`, 2 TensorCores/chip)

### 1. Hand-Scheduled VLIW Codec Floor (`HW LCC` vs Static Cycle Model)

| Codec Kernel | Bundles / 4 VREGs | Silicon LCC (`cyc/VREG/TC`) | Static Model (`cyc`) | Delta | Chip VPU Throughput (`GB/s`) |
|---|---:|---:|---:|---:|---:|
| **LanePack-F12 v1** (32 ops + `vld`/`vst` ping-pong) | `16` | `4.00` | `4.00` | `+0.00` | `2,150.4 GB/s` |
| **LanePack-F12 v2** (28 ops bit-aligned + ping-pong) | `14` | **`3.50`** | **`3.50`** | **`+0.00`** | **`2,457.6 GB/s`** |
| **Radix-11 v2** (`vcvt T=0xffffffff` + bit-aligned SM) | `36` | `9.00` | `9.00` | `+0.00` | `955.7 GB/s` |
| **LanePack-HZ24 v2** (zero-stall IAR + unified L0) | `156` (`39/VREG`) | `39.00` | `39.00` | `+0.00` | `220.6 GB/s` |
| **LanePack-HZ224 v2** (16-row unified L1 + zero-stall) | `248` (`62/VREG`) | `62.00` | `62.00` | `+0.00` | `138.7 GB/s` |

*Key takeaway*: On a `~1,000 GB/s` single-chip TPU v4 HBM roof (budget `<= 5.3 cyc/VREG/TC` after MXU/control overhead), `LanePack-F12 v2` (`3.50 cyc/VREG`) stays strictly below the VPU compute wall, whereas the ISA-optimal sub-12-bit non-power-of-2 codec (`Radix-11 v2`, `9.00 cyc/VREG`) already exceeds the single-chip HBM ceiling.

### 2. TPU v4 `vsetiar` Indirect Gather & `CMEM` Overlap Findings

- **`vsetiar.raw -> d*vnop -> vld.iar0 -> vadd` latency sweep**: `d=0..3` all measure `19 cyc`, then climb monotonically by `+1 cyc` (`d=4:20`, `d=5:21`, ..., `d=8:24`), pinpointing an exact **4-cycle** settle latency for `vsetiar -> vld.iar`. Hoisting `vsetiar` by `>= 6` bundles eliminates all IAR pipeline stalls.
- **`vsetiar.lane(ptr[l]) + vld.iar0`**: Verified bit-exact 8-row per-lane vector gather with zero `ptr - s` vector subtraction.
- **128 MiB Megacore Shared `CMEM` + `LanePack-F12 v2`**:
  - `CMEM -> VMEM DMA` steady-state slope is `0.500 cyc/KiB` (`2,150 GB/s/TC = 4,301 GB/s/chip`), and is **`1.36x` faster** than direct pipelined `cld.8x128 crf, [cmem]` (`409` vs `557` cycles for `192 KiB`).
  - Storing weights in `LanePack-F12 v2` expands `128 MiB` on-chip `CMEM` to **`170.7 MiB` lossless BF16**.
  - Overlapping `192 KiB` `CMEM -> VMEM DMA` (`409 cyc`) with `64-VREG` (`256 KiB` BF16) `LanePack-F12 v2` VPU decode (`237 cyc`) completes in **`411 cyc`** vs `633 cyc` sequential (**`222 / 224 = 99.1%` of VPU unpack latency completely hidden**).

### 3. 32-VREG Compiler Spill Cliff (`VMEM-Acc` Trigger in `lanepack.gemm`)

Disassembling compiled Pallas `LanePack-GEMM` kernels on TPU v4 (`14B` 8-layer MLP, `n_panels = 8`) directly exposes why `lanepack.gemm.build_fused_mlp_kernel` enables contiguous `VMEM-Acc` whenever `(M_kern // 8) * max_panels >= 32`:

| Batch `M` | `RegAcc` Bundles / `vld` / `vst` | `VMEM-Acc` Bundles / `vld` / `vst` | Spill Reduction |
|---:|---|---|---|
| `M = 16` (`16` acc VREGs) | `4,547` / `1,256` / `781` | `4,923` / `1,377` / `887` | `RegAcc` fits cleanly in 32 VREGs |
| `M = 32` (`32` acc VREGs) | `6,118` / `1,907` / `1,186` | `5,930` / `1,744` / `1,128` | `-188` bundles, `-163` `vld`, `-58` `vst` |
| `M = 64` (`64` acc VREGs) | `8,598` / `2,969` / `1,973` | `7,829` / `2,489` / `1,600` | `-769` bundles, `-480` `vld`, `-373` `vst` (`-10.3%` latency) |
