"""Bare-Metal TPU v4 VLIW Microarchitecture & Pipelined Codec Benchmarks.

Hardware scope: Single TensorCore (`LccProbe(num_cores=1, device=0)`), with dual-TC chip
equivalent bandwidth computed as `2 * 4096 * 1.05 / cyc_per_vreg` GB/s at 1.05 GHz.

Evaluates eight hand-scheduled TPU v4 VLIW compression/decompression kernels and
hardware microarchitecture primitives using `tpuasm` + hardware cycle counters (`LCC`):
  - Part 1: Contiguous 96-bit `NF12`-style 12-bit unpack (39 ops / 20 bundles = `5.00 cyc/VREG/TC`,
    `1,720.3 GB/s/chip`) vs vertical 2D-VREG `LanePack-F12 v1` (`4.00 cyc/VREG/TC`),
    bit-aligned `LanePack-F12 v2` (28 ops / 14 bundles = `3.50 cyc/VREG/TC`, `2,457.6 GB/s/chip`),
    bit-aligned `LanePack-F12 v2` online encode (29 ops / 15 bundles = `3.75 cyc/VREG/TC`,
    `2,293.8 GB/s/chip`), and branchless `LanePack-F12 Z0` (`12-op 0x70`,
    24 bundles = `6.00 cyc/VREG/TC`, `1,433.6 GB/s/chip`).
  - Part 2: Exact `vcvt.8x128.f32.s32(T=0xffffffff)` `Radix-11 v2` unpack
    (`9.00 cyc/VREG/TC`, `955.7 GB/s/chip`), illustrating why `<12-bit` non-power-of-2
    division-based codecs exceed the `~5.3 cyc/VREG` HBM decode budget on TPU v4.
  - Part 3: `vsetiar.raw -> vld.iar0` pipeline latency sweep (`d = 0..8` bundles,
    pinpointing exact 4-cycle settle latency), `vsetiar.lane` 8-row gather verification,
    and zero-stall software-pipelined `LanePack-HZ24 v2` (`39.00 cyc/VREG`) & unified
    16-row single-refill `LanePack-HZ224 v2` (`62.00 cyc/VREG`).
  - Part 4: 128 MiB Megacore shared `CMEM` (`170.7 MiB` effective lossless BF16 via
    `LanePack-F12 v2`) DMA streaming + overlapped VPU unpack (`99.1%` VPU hidden)
    vs direct `cld.8x128 crf, [cmem]` (`D=4`).
  - Part 5: Static bundle / `issue_model` vs silicon LCC validation table.

Modes:
  - Pure-CPU analytical & bit-exact verification (no TPU or `tpuasm` required):
      python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py --analyze-only
  - TPU v4 silicon measurement (requires `tpuasm` and an external `tpuasm_tools` harness):
      TPUASM_TOOLS_DIR=/path/to/tpuasm_tools python benchmarks/microarch/bench_tpu_v4_baremetal_codecs.py
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import numpy as np


def _fallback_bundle(text: str) -> str:
    return f"  {{ {text} }}\n"


bundle = _fallback_bundle


# ==================================================================================================
# Hand-Scheduled TPU v4 VLIW Codec Blocks
# ==================================================================================================

def nf12_contiguous_block(ping: int, with_mem: bool = True) -> str:
    """Contiguous 96-bit (`NF12`-style: 8 x 12-bit elements packed linearly across 3 x u32 -> 4 x u32 BF16 pairs).

    Tightly hand-scheduled for TPU v4 (39 VALU ops, 12 `va1`-only shifts, 7 constant VREGs ->
    20 bundles / 4 VREGs = 5.00 cyc/VREG/TC, 97.5% VALU utilization), excluding divergent verbatim-outlier
    lookup overhead. Constants: v22=0x000007FF, v23=0x07FF8000, v24=0x80000000, v25=0x00000700,
    v26=0x000F8000, v27=0x07F00000, v28=bp.
    """
    c0, c1, c2 = (0, 1, 2) if ping == 0 else (3, 4, 5)
    n0, n1, n2 = (3, 4, 5) if ping == 0 else (0, 1, 2)
    ld0 = f"vld: vld.8x128 v{n0}, [vmem:0x50] ; vst: vst.8x128 [vmem:0xa0], v12 ; " if with_mem else ""
    ld1 = f"vld: vld.8x128 v{n1}, [vmem:0x58] ; vst: vst.8x128 [vmem:0xa8], v13 ; " if with_mem else ""
    ld2 = f"vld: vld.8x128 v{n2}, [vmem:0x60] ; " if with_mem else ""
    st0 = "vst: vst.8x128 [vmem:0x90], v10 ; " if with_mem else ""
    st1 = "vst: vst.8x128 [vmem:0x98], v11 ; " if with_mem else ""
    return (
        bundle(f"{ld0}va0: vand.8x128.u32 v14, v22, v{c0} ; va1: vshll.8x128.s32 v15, v{c0}, 0x4")
        + bundle(f"{ld1}va0: vand.8x128.u32 v15, v23, v15 ; va1: vshll.8x128.s32 v16, v{c0}, 0x8")
        + bundle(f"{ld2}va0: vor.8x128.u32 v14, v14, v15 ; va1: vshrl.8x128.s32 v17, v{c0}, 0x18")
        + bundle(f"va0: vadd.8x128.s32 v14, v14, v28 ; va1: vshll.8x128.s32 v18, v{c1}, 0x8")
        + bundle(f"va0: vand.8x128.u32 v16, v24, v16 ; va1: vshll.8x128.s32 v19, v{c1}, 0xc")
        + bundle(f"va0: vor.8x128.u32 v10, v14, v16 ; va1: vshll.8x128.s32 v20, v{c1}, 0x10")
        + bundle(f"{st0}va0: vand.8x128.u32 v18, v25, v18 ; va1: vshrl.8x128.s32 v21, v{c1}, 0x10")
        + bundle(f"va0: vor.8x128.u32 v17, v17, v18 ; va1: vshrl.8x128.s32 v29, v{c1}, 0xc")
        + bundle(f"va0: vand.8x128.u32 v19, v23, v19 ; va1: vshll.8x128.s32 v30, v{c2}, 0x14")
        + bundle(f"va0: vor.8x128.u32 v17, v17, v19 ; va1: vshll.8x128.s32 v31, v{c2}, 0x18")
        + bundle(f"va0: vadd.8x128.s32 v17, v17, v28 ; va1: vshrl.8x128.s32 v15, v{c2}, 0x4")
        + bundle(f"va0: vand.8x128.u32 v20, v24, v20 ; va1: vshrl.8x128.s32 v16, v{c2}, 0x8")
        + bundle("va0: vor.8x128.u32 v11, v17, v20 ; va1: vand.8x128.u32 v21, v22, v21")
        + bundle(f"{st1}va0: vand.8x128.u32 v29, v26, v29 ; va1: vand.8x128.u32 v30, v27, v30")
        + bundle("va0: vor.8x128.u32 v21, v21, v29 ; va1: vand.8x128.u32 v31, v24, v31")
        + bundle("va0: vor.8x128.u32 v21, v21, v30 ; va1: vand.8x128.u32 v16, v22, v16")
        + bundle("va0: vadd.8x128.s32 v21, v21, v28 ; va1: vand.8x128.u32 v15, v23, v15")
        + bundle("va0: vor.8x128.u32 v12, v21, v31 ; va1: vor.8x128.u32 v16, v16, v15")
        + bundle(f"va0: vadd.8x128.s32 v16, v16, v28 ; va1: vand.8x128.u32 v14, v24, v{c2}")
        + bundle("va0: vor.8x128.u32 v13, v16, v14")
    )


def pack_nf12_contiguous(w0: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray, base: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack 4 packed-BF16 uint32 VREGs (8 BF16s/lane) contiguously into 3 uint32 VREGs (96 bits/lane)."""
    b_u32 = np.uint32(base)

    def _to12(bf: np.ndarray) -> np.ndarray:
        s = (bf >> np.uint32(15)) & np.uint32(1)
        de = ((bf >> np.uint32(7)) & np.uint32(0xFF)) - b_u32
        m = bf & np.uint32(0x7F)
        return (s << np.uint32(11)) | (de << np.uint32(7)) | m

    x0, x1 = _to12(w0 & np.uint32(0xFFFF)), _to12(w0 >> np.uint32(16))
    x2, x3 = _to12(w1 & np.uint32(0xFFFF)), _to12(w1 >> np.uint32(16))
    x4, x5 = _to12(w2 & np.uint32(0xFFFF)), _to12(w2 >> np.uint32(16))
    x6, x7 = _to12(w3 & np.uint32(0xFFFF)), _to12(w3 >> np.uint32(16))
    p0 = x0 | (x1 << np.uint32(12)) | ((x2 & np.uint32(0xFF)) << np.uint32(24))
    p1 = (x2 >> np.uint32(8)) | (x3 << np.uint32(4)) | (x4 << np.uint32(16)) | ((x5 & np.uint32(0xF)) << np.uint32(28))
    p2 = (x5 >> np.uint32(4)) | (x6 << np.uint32(8)) | (x7 << np.uint32(20))
    return p0.astype(np.uint32), p1.astype(np.uint32), p2.astype(np.uint32)


def f12_v1_block(ping: int, with_mem: bool = True) -> str:
    """Original 32-VALU-op `LanePack-F12 v1` (16 bundles / 4 VREGs = 4.00 cyc/VREG)."""
    c0, c1, c2 = (0, 1, 2) if ping == 0 else (3, 4, 5)
    n0, n1, n2 = (3, 4, 5) if ping == 0 else (0, 1, 2)
    ld0 = f"vld: vld.8x128 v{n0}, [vmem:0x50] ; vst: vst.8x128 [vmem:0xa0], v12 ; " if with_mem else ""
    ld1 = f"vld: vld.8x128 v{n1}, [vmem:0x58] ; vst: vst.8x128 [vmem:0xa8], v13 ; " if with_mem else ""
    ld2 = f"vld: vld.8x128 v{n2}, [vmem:0x60] ; " if with_mem else ""
    st0 = "vst: vst.8x128 [vmem:0x90], v10 ; " if with_mem else ""
    st1 = "vst: vst.8x128 [vmem:0x98], v11 ; " if with_mem else ""
    return (
        bundle(f"{ld0}va0: vand.8x128.u32 v14, v27, v{c0} ; va1: vshll.8x128.s32 v15, v{c0}, 0x8")
        + bundle(f"{ld1}va0: vand.8x128.u32 v15, v26, v15 ; va1: vshll.8x128.s32 v16, v{c2}, 0x7")
        + bundle(f"{ld2}va0: vor.8x128.u32 v14, v14, v15 ; va1: vshrl.8x128.s32 v17, v{c0}, 0x8")
        + bundle(f"va0: vand.8x128.u32 v16, v25, v16 ; va1: vshll.8x128.s32 v18, v{c2}, 0x3")
        + bundle(f"va0: vadd.8x128.s32 v16, v16, v28 ; va1: vshll.8x128.s32 v19, v{c1}, 0x8")
        + bundle(f"va0: vor.8x128.u32 v10, v14, v16 ; va1: vshrl.8x128.s32 v20, v{c2}, 0x1")
        + bundle(f"{st0}va0: vand.8x128.u32 v17, v27, v17 ; va1: vshrl.8x128.s32 v21, v{c1}, 0x8")
        + bundle(f"va0: vand.8x128.u32 v15, v26, v{c0} ; va1: vshrl.8x128.s32 v22, v{c2}, 0x5")
        + bundle(f"va0: vand.8x128.u32 v18, v25, v18 ; va1: vor.8x128.u32 v17, v17, v15")
        + bundle(f"va0: vadd.8x128.s32 v18, v18, v28 ; va1: vand.8x128.u32 v19, v26, v19")
        + bundle(f"va0: vor.8x128.u32 v11, v17, v18 ; va1: vand.8x128.u32 v23, v27, v{c1}")
        + bundle(f"{st1}va0: vand.8x128.u32 v20, v25, v20 ; va1: vor.8x128.u32 v23, v23, v19")
        + bundle(f"va0: vadd.8x128.s32 v20, v20, v28 ; va1: vand.8x128.u32 v22, v25, v22")
        + bundle(f"va0: vand.8x128.u32 v21, v27, v21 ; va1: vadd.8x128.s32 v22, v22, v28")
        + bundle(f"va0: vand.8x128.u32 v15, v26, v{c1} ; va1: vor.8x128.u32 v12, v23, v20")
        + bundle(f"va0: vor.8x128.u32 v21, v21, v15 ; va1: vor.8x128.u32 v13, v21, v22")
    )


def f12_v2_block(ping: int, with_mem: bool = True) -> str:
    """Bit-Aligned 28-VALU-op `LanePack-F12 v2` (14 bundles / 4 VREGs = 3.50 cyc/VREG)."""
    c0, c1, c2 = (0, 1, 2) if ping == 0 else (3, 4, 5)
    n0, n1, n2 = (3, 4, 5) if ping == 0 else (0, 1, 2)
    ld0 = f"vld: vld.8x128 v{n0}, [vmem:0x50] ; vst: vst.8x128 [vmem:0xa0], v12 ; " if with_mem else ""
    ld1 = f"vld: vld.8x128 v{n1}, [vmem:0x58] ; vst: vst.8x128 [vmem:0xa8], v13 ; " if with_mem else ""
    ld2 = f"vld: vld.8x128 v{n2}, [vmem:0x60] ; " if with_mem else ""
    st0 = "vst: vst.8x128 [vmem:0x90], v10 ; " if with_mem else ""
    st1 = "vst: vst.8x128 [vmem:0x98], v11 ; " if with_mem else ""
    return (
        bundle(f"{ld0}va0: vand.8x128.u32 v14, v24, v{c0} ; va1: vshll.8x128.s32 v15, v{c2}, 0x7")
        + bundle(f"{ld1}va0: vand.8x128.u32 v15, v25, v15 ; va1: vshll.8x128.s32 v16, v{c0}, 0x1")
        + bundle(f"{ld2}va0: vadd.8x128.s32 v15, v15, v28 ; va1: vshrl.8x128.s32 v17, v{c0}, 0x7")
        + bundle(f"va0: vor.8x128.u32 v10, v14, v15 ; va1: vshll.8x128.s32 v18, v{c2}, 0x3")
        + bundle(f"{st0}va0: vand.8x128.u32 v16, v26, v16 ; va1: vshrl.8x128.s32 v19, v{c2}, 0x1")
        + bundle(f"va0: vand.8x128.u32 v17, v27, v17 ; va1: vshll.8x128.s32 v21, v{c1}, 0x1")
        + bundle(f"va0: vand.8x128.u32 v18, v25, v18 ; va1: vshrl.8x128.s32 v22, v{c1}, 0x7")
        + bundle(f"va0: vor.8x128.u32 v16, v16, v17 ; va1: vshrl.8x128.s32 v23, v{c2}, 0x5")
        + bundle(f"va0: vadd.8x128.s32 v18, v18, v28 ; va1: vand.8x128.u32 v23, v25, v23")
        + bundle(f"va0: vor.8x128.u32 v11, v16, v18 ; va1: vadd.8x128.s32 v23, v23, v28")
        + bundle(f"{st1}va0: vand.8x128.u32 v21, v26, v21 ; va1: vand.8x128.u32 v19, v25, v19")
        + bundle(f"va0: vand.8x128.u32 v22, v27, v22 ; va1: vadd.8x128.s32 v19, v19, v28")
        + bundle(f"va0: vor.8x128.u32 v21, v21, v22 ; va1: vand.8x128.u32 v20, v24, v{c1}")
        + bundle(f"va0: vor.8x128.u32 v13, v21, v23 ; va1: vor.8x128.u32 v12, v20, v19")
    )


def f12_v2_encode_block(ping: int, with_mem: bool = True) -> str:
    """Bit-Aligned 29-VALU-op `LanePack-F12 v2` online encoder (15 bundles / 4 VREGs = 3.75 cyc/VREG).
    Inputs: v0..v3 (ping=0) or v4..v7 (ping=1); outputs: v10=a0, v11=a1, v12=bb.
    Constants: v24=0x807F807F, v25=0x80008000, v26=0x007F007F, v27=bp_val,
    v28=0x000F000F, v29=0x00F000F0, v30=0x0F000F00, v31=0xF000F000.
    """
    c0, c1, c2, c3 = (0, 1, 2, 3) if ping == 0 else (4, 5, 6, 7)
    n0, n1, n2, n3 = (4, 5, 6, 7) if ping == 0 else (0, 1, 2, 3)
    m0 = f"vld: vld.8x128 v{n0}, [vmem:0x50] ; vst: vst.8x128 [vmem:0xb0], v10 ; " if with_mem else ""
    m1 = f"vld: vld.8x128 v{n1}, [vmem:0x58] ; vst: vst.8x128 [vmem:0xb8], v11 ; " if with_mem else ""
    m2 = f"vld: vld.8x128 v{n2}, [vmem:0x60] ; vst: vst.8x128 [vmem:0xc0], v12 ; " if with_mem else ""
    m3 = f"vld: vld.8x128 v{n3}, [vmem:0x68] ; " if with_mem else ""
    return (
        bundle(f"{m0}va0: vand.8x128.u32 v13, v24, v{c0} ; va1: vand.8x128.u32 v14, v25, v{c1}")
        + bundle(f"{m1}va0: vand.8x128.u32 v15, v26, v{c1} ; va1: vshrl.8x128.s32 v14, v14, 0x1")
        + bundle(f"{m2}va0: vor.8x128.u32 v13, v13, v14 ; va1: vshll.8x128.s32 v15, v15, 0x7")
        + bundle(f"{m3}va0: vor.8x128.u32 v10, v13, v15 ; va1: vand.8x128.u32 v16, v25, v{c3}")
        + bundle(f"va0: vand.8x128.u32 v17, v24, v{c2} ; va1: vshrl.8x128.s32 v16, v16, 0x1")
        + bundle(f"va0: vand.8x128.u32 v18, v26, v{c3} ; va1: vsub.8x128.s32 v19, v{c0}, v27")
        + bundle("va0: vor.8x128.u32 v17, v17, v16 ; va1: vshll.8x128.s32 v18, v18, 0x7")
        + bundle("va0: vor.8x128.u32 v11, v17, v18 ; va1: vshrl.8x128.s32 v19, v19, 0x7")
        + bundle(f"va0: vsub.8x128.s32 v20, v{c1}, v27 ; va1: vsub.8x128.s32 v21, v{c2}, v27")
        + bundle("va0: vand.8x128.u32 v19, v28, v19 ; va1: vshrl.8x128.s32 v20, v20, 0x3")
        + bundle(f"va0: vsub.8x128.s32 v22, v{c3}, v27 ; va1: vshll.8x128.s32 v21, v21, 0x1")
        + bundle("va0: vand.8x128.u32 v20, v29, v20 ; va1: vshll.8x128.s32 v22, v22, 0x5")
        + bundle("va0: vand.8x128.u32 v21, v30, v21 ; va1: vor.8x128.u32 v19, v19, v20")
        + bundle("va0: vand.8x128.u32 v22, v31, v22 ; va1: vor.8x128.u32 v21, v21, v19")
        + bundle("va0: vor.8x128.u32 v12, v21, v22")
    )


def f12_z0_12op_block(ping: int, with_mem: bool = True) -> str:
    """Branchless 12-op `0x70 Z0` zero-preserving unpacker (48 VALU ops = 24 bundles / 4 VREGs = 6.00 cyc/VREG).
    Constants: v25=0x07800780 (e_mask), v26=0x80008000 (s_mask), v27=0x007F007F (m_mask), v28=0x08000800 (nz_mask).
    """
    c0, c1, c2 = (0, 1, 2) if ping == 0 else (3, 4, 5)
    n0, n1, n2 = (3, 4, 5) if ping == 0 else (0, 1, 2)
    ld0 = f"vld: vld.8x128 v{n0}, [vmem:0x50] ; vst: vst.8x128 [vmem:0xa0], v12 ; " if with_mem else ""
    ld1 = f"vld: vld.8x128 v{n1}, [vmem:0x58] ; vst: vst.8x128 [vmem:0xa8], v13 ; " if with_mem else ""
    ld2 = f"vld: vld.8x128 v{n2}, [vmem:0x60] ; " if with_mem else ""
    st0 = "vst: vst.8x128 [vmem:0x90], v10 ; " if with_mem else ""
    st1 = "vst: vst.8x128 [vmem:0x98], v11 ; " if with_mem else ""
    return (
        bundle(f"{ld0}va0: vand.8x128.u32 v14, v27, v{c0} ; va1: vshll.8x128.s32 v15, v{c0}, 0x8")
        + bundle(f"{ld1}va0: vand.8x128.u32 v15, v26, v15 ; va1: vshll.8x128.s32 v16, v{c2}, 0x7")
        + bundle(f"{ld2}va0: vor.8x128.u32 v14, v14, v15 ; va1: vshrl.8x128.s32 v17, v{c0}, 0x8")
        + bundle(f"va0: vand.8x128.u32 v16, v25, v16 ; va1: vshll.8x128.s32 v18, v{c2}, 0x3")
        + bundle(f"va0: vadd.8x128.s32 v19, v16, v25 ; va1: vshll.8x128.s32 v20, v{c1}, 0x8")
        + bundle(f"va0: vand.8x128.u32 v19, v28, v19 ; va1: vshrl.8x128.s32 v21, v{c2}, 0x1")
        + bundle("va0: vand.8x128.u32 v17, v27, v17 ; va1: vshll.8x128.s32 v22, v19, 0x3")
        + bundle(f"va0: vsub.8x128.s32 v22, v22, v19 ; va1: vshrl.8x128.s32 v23, v{c1}, 0x8")
        + bundle(f"va0: vadd.8x128.s32 v16, v16, v22 ; va1: vshrl.8x128.s32 v24, v{c2}, 0x5")
        + bundle("va0: vor.8x128.u32 v10, v14, v16 ; va1: vand.8x128.u32 v18, v25, v18")
        + bundle(f"{st0}va0: vand.8x128.u32 v15, v26, v{c0} ; va1: vadd.8x128.s32 v19, v18, v25")
        + bundle("va0: vor.8x128.u32 v17, v17, v15 ; va1: vand.8x128.u32 v19, v28, v19")
        + bundle("va0: vand.8x128.u32 v20, v26, v20 ; va1: vshll.8x128.s32 v22, v19, 0x3")
        + bundle(f"va0: vsub.8x128.s32 v22, v22, v19 ; va1: vand.8x128.u32 v14, v27, v{c1}")
        + bundle("va0: vadd.8x128.s32 v18, v18, v22 ; va1: vand.8x128.u32 v21, v25, v21")
        + bundle("va0: vor.8x128.u32 v11, v17, v18 ; va1: vand.8x128.u32 v24, v25, v24")
        + bundle(f"{st1}va0: vadd.8x128.s32 v19, v21, v25 ; va1: vadd.8x128.s32 v16, v24, v25")
        + bundle("va0: vand.8x128.u32 v19, v28, v19 ; va1: vand.8x128.u32 v16, v28, v16")
        + bundle("va0: vand.8x128.u32 v23, v27, v23 ; va1: vshll.8x128.s32 v22, v19, 0x3")
        + bundle(f"va0: vand.8x128.u32 v15, v26, v{c1} ; va1: vshll.8x128.s32 v29, v16, 0x3")
        + bundle("va0: vsub.8x128.s32 v22, v22, v19 ; va1: vor.8x128.u32 v23, v23, v15")
        + bundle("va0: vsub.8x128.s32 v29, v29, v16 ; va1: vor.8x128.u32 v14, v14, v20")
        + bundle("va0: vadd.8x128.s32 v21, v21, v22 ; va1: vadd.8x128.s32 v24, v24, v29")
        + bundle("va0: vor.8x128.u32 v12, v14, v21 ; va1: vor.8x128.u32 v13, v23, v24")
    )


def radix11_v2_4vreg_block() -> str:
    """Optimal `Radix-11 v2` (T=0xffffffff exact floor, zero vadd.f32, zero -1, bit-aligned SM; 36 bundles / 4 VREGs = 9.00 cyc/VREG)."""
    return (
        bundle("va0: vand.8x128.u32 v10, v5, v2 ; va1: vshrl.8x128.s32 v11, v2, 0x7")
        + bundle("va0: vand.8x128.u32 v11, v5, v11 ; va1: vshrl.8x128.s32 v12, v2, 0xe")
        + bundle("va0: vand.8x128.u32 v12, v5, v12 ; va1: vshrl.8x128.s32 v13, v2, 0x15")
        + bundle("va0: vand.8x128.u32 v13, v5, v13 ; va1: vcvt.8x128.s32.f32 v14, v10")
        + bundle("va0: vcvt.8x128.s32.f32 v15, v11 ; va1: vcvt.8x128.s32.f32 v16, v12")
        + bundle("va0: vcvt.8x128.s32.f32 v17, v13 ; va1: vshll.8x128.s32 v20, v0, 0x1")
        + bundle("va0: vmul.8x128.f32 v14, v14, v3 ; va1: vshrl.8x128.s32 v21, v0, 0x7")
        + bundle("va0: vmul.8x128.f32 v15, v15, v3 ; va1: vshll.8x128.s32 v22, v1, 0x1")
        + bundle("va0: vmul.8x128.f32 v16, v16, v3 ; va1: vshrl.8x128.s32 v23, v1, 0x7")
        + bundle("va0: vmul.8x128.f32 v17, v17, v3 ; va1: vcvt.8x128.f32.s32 v14, v14, v6")
        + bundle("va0: vcvt.8x128.f32.s32 v15, v15, v6 ; va1: vcvt.8x128.f32.s32 v16, v16, v6")
        + bundle("va0: vcvt.8x128.f32.s32 v17, v17, v6 ; va1: vand.8x128.u32 v20, v26, v20")
        + bundle("va0: vand.8x128.u32 v21, v27, v21 ; va1: vshll.8x128.s32 v25, v14, 0x3")
        + bundle("va0: vor.8x128.u32 v20, v20, v21 ; va1: vshll.8x128.s32 v28, v14, 0x1")
        + bundle("va0: vadd.8x128.s32 v25, v25, v28 ; va1: vshll.8x128.s32 v29, v15, 0x3")
        + bundle("va0: vadd.8x128.s32 v25, v25, v14 ; va1: vshll.8x128.s32 v30, v15, 0x1")
        + bundle("va0: vsub.8x128.s32 v10, v10, v25 ; va1: vshll.8x128.s32 v31, v16, 0x3")
        + bundle("va0: vadd.8x128.s32 v29, v29, v30 ; va1: vshll.8x128.s32 v25, v16, 0x1")
        + bundle("va0: vadd.8x128.s32 v29, v29, v15 ; va1: vshll.8x128.s32 v28, v17, 0x3")
        + bundle("va0: vsub.8x128.s32 v11, v11, v29 ; va1: vshll.8x128.s32 v30, v17, 0x1")
        + bundle("va0: vadd.8x128.s32 v31, v31, v25 ; va1: vshll.8x128.s32 v14, v14, 0x17")
        + bundle("va0: vadd.8x128.s32 v31, v31, v16 ; va1: vshll.8x128.s32 v10, v10, 0x7")
        + bundle("va0: vsub.8x128.s32 v12, v12, v31 ; va1: vshll.8x128.s32 v15, v15, 0x17")
        + bundle("va0: vadd.8x128.s32 v28, v28, v30 ; va1: vshll.8x128.s32 v11, v11, 0x7")
        + bundle("va0: vadd.8x128.s32 v28, v28, v17 ; va1: vshll.8x128.s32 v16, v16, 0x17")
        + bundle("va0: vsub.8x128.s32 v13, v13, v28 ; va1: vshll.8x128.s32 v12, v12, 0x7")
        + bundle("va0: vor.8x128.u32 v14, v14, v10 ; va1: vshll.8x128.s32 v17, v17, 0x17")
        + bundle("va0: vor.8x128.u32 v15, v15, v11 ; va1: vshll.8x128.s32 v13, v13, 0x7")
        + bundle("va0: vadd.8x128.s32 v14, v14, v4 ; va1: vor.8x128.u32 v16, v16, v12")
        + bundle("va0: vadd.8x128.s32 v15, v15, v4 ; va1: vor.8x128.u32 v17, v17, v13")
        + bundle("va0: vadd.8x128.s32 v16, v16, v4 ; va1: vadd.8x128.s32 v17, v17, v4")
        + bundle("va0: vand.8x128.u32 v22, v26, v22 ; va1: vand.8x128.u32 v23, v27, v23")
        + bundle("va0: vand.8x128.u32 v25, v24, v0 ; va1: vor.8x128.u32 v22, v22, v23")
        + bundle("va0: vand.8x128.u32 v28, v24, v1 ; va1: vor.8x128.u32 v25, v25, v14")
        + bundle("va0: vor.8x128.u32 v20, v20, v15 ; va1: vor.8x128.u32 v28, v28, v16")
        + bundle("va0: vor.8x128.u32 v22, v22, v17")
    )


def hz24_v2_one_vreg_clean() -> str:
    """Zero-stall software-pipelined `LanePack-HZ24 v2` (39 bundles / 1 packed BF16 VREG = 16 rows)."""
    return (
        bundle("va1: vshrl.8x128.s32 v19, v0, 0x1 ; va0: vand.8x128.u32 v18, v14, v3")
        + bundle("va0: vor.8x128.u32 v19, v0, v19 ; va1: vshrl.8x128.s32 v20, v0, v1")
        + bundle("va0: vand.8x128.u32 v19, v9, v19 ; va1: vshrl.8x128.s32 v21, v10, v13")
        + bundle("va0: vxor.8x128.u32 v19, v9, v19 ; va1: vsub.8x128.s32 v22, v16, v13")
        + bundle("va0: vand.8x128.u32 v23, v19, v2 ; va1: vshll.8x128.s32 v24, v11, 0x1")
        + bundle("va0: vand.8x128.u32 v25, v19, v15 ; va1: vshll.8x128.s32 v24, v24, v22")
        + bundle("va0: vpcnt v26, v23 ; va1: vpcnt v27, v25")
        + bundle("va0: vor.8x128.u32 v21, v21, v24 ; va1: vshll.8x128.s32 v26, v26, 0x2")
        + bundle("va0: vand.8x128.u32 v20, 0x3, v20 ; va1: vshrl.8x128.s32 v21, v21, v26")
        + bundle("va0: veq.8x128.s32 vm0, v20, 0x0 ; va1: vshll.8x128.s32 v27, v27, 0x2")
        + bundle("va0: vand.8x128.u32 v21, 0xf, v21 ; va1: vadd.8x128.s32 v13, v13, v27")
        + bundle("va0: vge.8x128.s32 vm1, v13, 0x20 ; va1: vand.8x128.u32 v13, 0x1f, v13")
        + bundle("va0: vadd.8x128.s32 v28, 0x1, v12 ; va1: vadd.8x128.s32 v26, v4, v20")
        + bundle("va0: vsel.8x128 v12, vm1, v28, v12 ; va1: vadd.8x128.s32 v27, v5, v21")
        + bundle("va0: vsub.8x128.s32 v28, v12, v6 ; va1: vsel.8x128 v26, vm0, v27, v26")
        + bundle("vst: vsetiar.raw iar0, v28 ; va0: vsel.8x128 v10, vm1, v11, v10 ; va1: vshll.8x128.s32 v26, v26, 0x7")
        + bundle("va0: vor.8x128.u32 v29, v18, v26 ; va1: vshrl.8x128.s32 v20, v0, v8")
        + bundle("va0: vand.8x128.u32 v23, v19, v7 ; va1: vshrl.8x128.s32 v25, v19, 0x10")
        + bundle("va0: vpcnt v26, v23 ; va1: vpcnt v27, v25")
        + bundle("va0: vand.8x128.u32 v20, 0x3, v20 ; va1: vshll.8x128.s32 v27, v27, 0x2")
        + bundle("va0: veq.8x128.s32 vm2, v20, 0x0 ; va1: vsub.8x128.s32 v22, v16, v13")
        + bundle("vld: vld.iar0.8x128 v31, [vmem:0x80] ; va0: vadd.8x128.s32 v28, v13, v27 ; va1: vshll.8x128.s32 v26, v26, 0x2")
        + bundle("va0: vge.8x128.s32 vm3, v28, 0x20 ; va1: vshrl.8x128.s32 v21, v10, v13")
        + bundle("va0: vand.8x128.u32 v13, 0x1f, v28 ; va1: vshll.8x128.s32 v18, v3, 0x1")
        + bundle("va0: vadd.8x128.s32 v28, 0x1, v12 ; va1: vshrl.8x128.s32 v30, v3, 0x7")
        + bundle("va0: vsel.8x128 v12, vm3, v28, v12 ; va1: vand.8x128.u32 v18, v18, v14")
        + bundle("va0: vsub.8x128.s32 v28, v12, v6 ; va1: vand.8x128.u32 v30, v30, v15")
        + bundle("vst: vsetiar.raw iar1, v28 ; va0: vsel.8x128 v11, vm1, v31, v11 ; va1: vor.8x128.u32 v18, v18, v30")
        + bundle("va0: vadd.8x128.s32 v30, v4, v20 ; va1: vshll.8x128.s32 v24, v11, 0x1")
        + bundle("va0: vsel.8x128 v10, vm3, v11, v10 ; va1: vshll.8x128.s32 v24, v24, v22")
        + bundle("va0: vor.8x128.u32 v21, v21, v24")
        + bundle("va1: vshrl.8x128.s32 v21, v21, v26")
        + bundle("va0: vand.8x128.u32 v21, 0xf, v21")
        + bundle("vld: vld.iar1.8x128 v31, [vmem:0x80] ; va0: vadd.8x128.s32 v27, v5, v21")
        + bundle("va0: vsel.8x128 v30, vm2, v27, v30")
        + bundle("va1: vshll.8x128.s32 v30, v30, 0x7")
        + bundle("va0: vor.8x128.u32 v30, v18, v30")
        + bundle("va1: vshll.8x128.s32 v30, v30, 0x10")
        + bundle("va0: vor.8x128.u32 v29, v29, v30 ; va1: vsel.8x128 v11, vm3, v31, v11")
    )


def hz224_v2_one_vreg_clean() -> str:
    """Unified 16-row `L0 + L1` single-refill `LanePack-HZ224 v2` (62 bundles / 1 packed BF16 VREG = 16 rows)."""
    return (
        bundle("va1: vshrl.8x128.s32 v20, v0, 0x1 ; va0: vsub.8x128.s32 v21, v18, v13")
        + bundle("va0: vor.8x128.u32 v20, v0, v20 ; va1: vshrl.8x128.s32 v22, v10, v13")
        + bundle("va0: vand.8x128.u32 v20, v9, v20 ; va1: vshll.8x128.s32 v23, v11, 0x1")
        + bundle("va0: vxor.8x128.u32 v20, v9, v20 ; va1: vshll.8x128.s32 v23, v23, v21")
        + bundle("va0: vor.8x128.u32 v22, v22, v23 ; va1: vand.8x128.u32 v24, v20, v2")
        + bundle("va0: vand.8x128.u32 v25, v20, v19 ; va1: vand.8x128.u32 v26, v20, v7")
        + bundle("va0: vpcnt v24, v24 ; va1: vpcnt v27, v20")
        + bundle("va0: vpcnt v25, v25 ; va1: vpcnt v26, v26")
        + bundle("va1: vshll.8x128.s32 v27, v27, 0x1 ; va0: vmov.8x128 v28, v22")
        + bundle("va0: vadd.8x128.s32 v13, v13, v27 ; va1: vshrl.8x128.s32 v28, v22, 0x1")
        + bundle("va0: vge.8x128.s32 vm1, v13, 0x20 ; va1: vor.8x128.u32 v28, v22, v28")
        + bundle("va0: vand.8x128.u32 v13, 0x1f, v13 ; va1: vand.8x128.u32 v28, v9, v28")
        + bundle("va0: vadd.8x128.s32 v29, 0x1, v12 ; va1: vxor.8x128.u32 v28, v9, v28")
        + bundle("va0: vsel.8x128 v12, vm1, v29, v12 ; va1: vshll.8x128.s32 v24, v24, 0x1")
        + bundle("va0: vsub.8x128.s32 v29, v12, v6 ; va1: vshll.8x128.s32 v25, v25, 0x1")
        + bundle("vst: vsetiar.raw iar0, v29 ; va0: vsel.8x128 v10, vm1, v11, v10 ; va1: vshll.8x128.s32 v26, v26, 0x1")
        + bundle("va0: vimm.8x128.s32 v29, 1 ; va1: vshrl.8x128.s32 v23, v22, v24")
        + bundle("va0: vand.8x128.u32 v23, 0x3, v23 ; va1: vshll.8x128.s32 v30, v29, v24")
        + bundle("va0: vadd.8x128.s32 v30, -1, v30 ; va1: vshll.8x128.s32 v31, v29, v25")
        + bundle("va0: vand.8x128.u32 v30, v28, v30 ; va1: vadd.8x128.s32 v31, -1, v31")
        + bundle("va0: vand.8x128.u32 v31, v28, v31 ; va1: vshrl.8x128.s32 v24, v14, v17")
        + bundle("vld: vld.iar0.8x128 v29, [vmem:0x80] ; va0: vpcnt v30, v30 ; va1: vpcnt v31, v31")
        + bundle("va0: vsub.8x128.s32 v25, v18, v17 ; va1: vshll.8x128.s32 v21, v15, 0x1")
        + bundle("va1: vshll.8x128.s32 v21, v21, v25 ; va0: veq.8x128.s32 vm3, v23, 0x0")
        + bundle("va0: vor.8x128.u32 v24, v24, v21 ; va1: vshll.8x128.s32 v30, v30, 0x2")
        + bundle("va1: vshrl.8x128.s32 v24, v24, v30 ; va0: vadd.8x128.s32 v23, v4, v23")
        + bundle("va0: vand.8x128.u32 v24, 0xf, v24 ; va1: vshll.8x128.s32 v31, v31, 0x2")
        + bundle("va0: vadd.8x128.s32 v17, v17, v31 ; va1: vadd.8x128.s32 v24, v5, v24")
        + bundle("va0: vsel.8x128 v11, vm1, v29, v11 ; va1: vshrl.8x128.s32 v20, v0, v1")
        + bundle("va0: vge.8x128.s32 vm2, v17, 0x20 ; va1: vand.8x128.u32 v17, 0x1f, v17")
        + bundle("va0: vadd.8x128.s32 v29, 0x1, v16 ; va1: vand.8x128.u32 v20, 0x3, v20")
        + bundle("va0: vsel.8x128 v16, vm2, v29, v16 ; va1: veq.8x128.s32 vm0, v20, 0x0")
        + bundle("va0: vsub.8x128.s32 v29, v16, v6 ; va1: vadd.8x128.s32 v20, v4, v20")
        + bundle("vst: vsetiar.raw iar1, v29 ; va0: vsel.8x128 v23, vm3, v24, v23 ; va1: vsel.8x128 v14, vm2, v15, v14")
        + bundle("va0: vsel.8x128 v20, vm0, v23, v20 ; va1: vshrl.8x128.s32 v23, v22, v26")
        + bundle("va0: vimm.8x128.s32 v29, 1 ; va1: vshll.8x128.s32 v20, v20, 0x7")
        + bundle("va0: vand.8x128.u32 v21, v19, v3 ; va1: vshll.8x128.s32 v30, v29, v26")
        + bundle("va0: vor.8x128.u32 v21, v21, v20 ; va1: vshll.8x128.s32 v31, v29, v27")
        + bundle("va0: vadd.8x128.s32 v30, -1, v30 ; va1: vadd.8x128.s32 v31, -1, v31")
        + bundle("vld: vld.iar1.8x128 v29, [vmem:0x80] ; va0: vand.8x128.u32 v30, v28, v30 ; va1: vand.8x128.u32 v31, v28, v31")
        + bundle("va0: vpcnt v30, v30 ; va1: vpcnt v31, v31")
        + bundle("va0: vsub.8x128.s32 v25, v18, v17 ; va1: vshrl.8x128.s32 v24, v14, v17")
        + bundle("va0: vand.8x128.u32 v23, 0x3, v23 ; va1: vshll.8x128.s32 v30, v30, 0x2")
        + bundle("va0: veq.8x128.s32 vm3, v23, 0x0 ; va1: vshll.8x128.s32 v31, v31, 0x2")
        + bundle("va0: vadd.8x128.s32 v17, v17, v31 ; va1: vshrl.8x128.s32 v20, v0, v8")
        + bundle("va0: vsel.8x128 v15, vm2, v29, v15 ; va1: vge.8x128.s32 vm2, v17, 0x20")
        + bundle("va0: vand.8x128.u32 v17, 0x1f, v17 ; va1: vshll.8x128.s32 v27, v15, 0x1")
        + bundle("va0: vadd.8x128.s32 v29, 0x1, v16 ; va1: vshll.8x128.s32 v27, v27, v25")
        + bundle("va0: vsel.8x128 v16, vm2, v29, v16 ; va1: vand.8x128.u32 v20, 0x3, v20")
        + bundle("va0: vsub.8x128.s32 v29, v16, v6 ; va1: vor.8x128.u32 v24, v24, v27")
        + bundle("vst: vsetiar.raw iar1, v29 ; va0: veq.8x128.s32 vm0, v20, 0x0 ; va1: vshrl.8x128.s32 v24, v24, v30")
        + bundle("va0: vand.8x128.u32 v24, 0xf, v24 ; va1: vshll.8x128.s32 v26, v3, 0x1")
        + bundle("va0: vadd.8x128.s32 v24, v5, v24 ; va1: vshrl.8x128.s32 v27, v3, 0x7")
        + bundle("va0: vadd.8x128.s32 v23, v4, v23 ; va1: vadd.8x128.s32 v20, v4, v20")
        + bundle("va0: vsel.8x128 v23, vm3, v24, v23 ; va1: vand.8x128.u32 v26, v26, v19")
        + bundle("va0: vsel.8x128 v20, vm0, v23, v20 ; va1: vsel.8x128 v14, vm2, v15, v14")
        + bundle("vld: vld.iar1.8x128 v29, [vmem:0x80] ; va0: vand.8x128.u32 v27, v27, v19 ; va1: vshll.8x128.s32 v20, v20, 0x7")
        + bundle("va0: vor.8x128.u32 v20, v20, v26")
        + bundle("va0: vor.8x128.u32 v20, v20, v27")
        + bundle("va1: vshll.8x128.s32 v20, v20, 0x10")
        + bundle("va0: vor.8x128.u32 v21, v21, v20")
        + bundle("va0: vsel.8x128 v15, vm2, v29, v15")
    )


# ==================================================================================================
# Pure-CPU Analytical Schedule & Mathematical Verification (--analyze-only)
# ==================================================================================================

def analyze_vliw_schedule(asm: str, vregs_per_block: int) -> dict[str, float]:
    lines = [ln.strip() for ln in asm.splitlines() if ln.strip()]
    n_bundles = len(lines)
    va0 = sum(1 for ln in lines if re.search(r"\bva0:", ln))
    va1 = sum(1 for ln in lines if re.search(r"\bva1:", ln))
    vld = sum(1 for ln in lines if re.search(r"\bvld:", ln))
    vst = sum(1 for ln in lines if re.search(r"\bvst:", ln))
    cyc_per_vreg = n_bundles / float(vregs_per_block)
    chip_bw = (2.0 * 4096.0 * 1.05) / cyc_per_vreg
    valu_util = 100.0 * (va0 + va1) / (2.0 * n_bundles)
    return {
        "bundles": n_bundles,
        "valu_ops": va0 + va1,
        "vld": vld,
        "vst": vst,
        "cyc_per_vreg": cyc_per_vreg,
        "chip_bw_gbps": chip_bw,
        "valu_util_pct": valu_util,
    }


def run_analyze_only() -> None:
    """Verify all VLIW schedules and codec identities on pure CPU (no TPU or `tpuasm` required)."""
    print("=" * 108)
    print("TPU v4 VLIW Codec Analytical Schedule & Pure-CPU Bit-Exact Verification (--analyze-only)")
    print("=" * 108)

    # 1. Verify LanePack-F12 v2 28-op bit-aligned identity on 8,192 random BF16s
    rng = np.random.default_rng(1201)
    base = 116
    bp = np.uint32((base << 7) | (base << 23))
    base_pair = np.uint32(base | (base << 16))
    ws = []
    for _ in range(4):
        s_lo = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(15)
        e_lo = (base + rng.integers(0, 16, (8, 128), dtype=np.uint32)) << np.uint32(7)
        m_lo = rng.integers(0, 128, (8, 128), dtype=np.uint32)
        s_hi = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(31)
        e_hi = (base + rng.integers(0, 16, (8, 128), dtype=np.uint32)) << np.uint32(23)
        m_hi = rng.integers(0, 128, (8, 128), dtype=np.uint32) << np.uint32(16)
        ws.append(s_lo | e_lo | m_lo | s_hi | e_hi | m_hi)
    w0, w1, w2, w3 = ws
    sm_m, e_m, s_m, m_m = np.uint32(0x807F807F), np.uint32(0x07800780), np.uint32(0x80008000), np.uint32(0x007F007F)
    a0 = (w0 & sm_m) | ((w1 & s_m) >> np.uint32(1)) | ((w1 & m_m) << np.uint32(7))
    a1 = (w2 & sm_m) | ((w3 & s_m) >> np.uint32(1)) | ((w3 & m_m) << np.uint32(7))
    bb = (
        ((((w0 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F))
        | (((((w1 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F)) << np.uint32(4))
        | (((((w2 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F)) << np.uint32(8))
        | (((((w3 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F)) << np.uint32(12))
    )
    r0 = (a0 & sm_m) | (((bb << np.uint32(7)) & e_m) + bp)
    r1 = ((a0 << np.uint32(1)) & s_m) | ((a0 >> np.uint32(7)) & m_m) | (((bb << np.uint32(3)) & e_m) + bp)
    r2 = (a1 & sm_m) | (((bb >> np.uint32(1)) & e_m) + bp)
    r3 = ((a1 << np.uint32(1)) & s_m) | ((a1 >> np.uint32(7)) & m_m) | (((bb >> np.uint32(5)) & e_m) + bp)
    assert all(np.array_equal(a, b) for a, b in zip((r0, r1, r2, r3), ws))
    # Also verify 29-op online encode identity matches exact bb
    bb_fast = (
        (((w0 - bp) >> np.uint32(7)) & np.uint32(0x000F000F))
        | (((w1 - bp) >> np.uint32(3)) & np.uint32(0x00F000F0))
        | (((w2 - bp) << np.uint32(1)) & np.uint32(0x0F000F00))
        | (((w3 - bp) << np.uint32(5)) & np.uint32(0xF000F000))
    )
    assert np.array_equal(bb_fast, bb)
    print("  [Verify] LanePack-F12 v2 28-op unpack & 29-op online encode (8,192 BF16): EXACT=True")

    # 1a. Verify contiguous 96-bit NF12-style 39-op unpack identity on the same 8,192 random BF16s
    p0, p1, p2 = pack_nf12_contiguous(w0, w1, w2, w3, base)
    nr0 = (((p0 & np.uint32(0x000007FF)) | ((p0 << np.uint32(4)) & np.uint32(0x07FF8000))) + bp) | ((p0 << np.uint32(8)) & np.uint32(0x80000000))
    nr1 = ((((p0 >> np.uint32(24)) | ((p1 << np.uint32(8)) & np.uint32(0x00000700))) | ((p1 << np.uint32(12)) & np.uint32(0x07FF8000))) + bp) | ((p1 << np.uint32(16)) & np.uint32(0x80000000))
    nr2 = (((((p1 >> np.uint32(16)) & np.uint32(0x000007FF)) | ((p1 >> np.uint32(12)) & np.uint32(0x000F8000))) | ((p2 << np.uint32(20)) & np.uint32(0x07F00000))) + bp) | ((p2 << np.uint32(24)) & np.uint32(0x80000000))
    nr3 = ((((p2 >> np.uint32(8)) & np.uint32(0x000007FF)) | ((p2 >> np.uint32(4)) & np.uint32(0x07FF8000))) + bp) | (p2 & np.uint32(0x80000000))
    assert all(np.array_equal(a, b) for a, b in zip((nr0, nr1, nr2, nr3), ws))
    print("  [Verify] Contiguous 96-bit NF12-style 39-op unpack (8,192 BF16): EXACT=True")

    # 1b. Verify 12-op 0x70 Z0 branchless zero-preserving unpack on 8,192 BF16s (25% exact ±0.0)
    nz_m = np.uint32(0x08000800)
    z_ws = []
    for _ in range(4):
        s_lo = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(15)
        e_lo = rng.integers(113, 128, (8, 128), dtype=np.uint32) << np.uint32(7)
        m_lo = rng.integers(0, 128, (8, 128), dtype=np.uint32)
        z_lo = rng.random((8, 128)) < 0.25
        lo = np.where(z_lo, s_lo, s_lo | e_lo | m_lo)
        s_hi = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(31)
        e_hi = rng.integers(113, 128, (8, 128), dtype=np.uint32) << np.uint32(23)
        m_hi = rng.integers(0, 128, (8, 128), dtype=np.uint32) << np.uint32(16)
        z_hi = rng.random((8, 128)) < 0.25
        hi = np.where(z_hi, s_hi, s_hi | e_hi | m_hi)
        z_ws.append((lo | hi).astype(np.uint32))

    def _sm_v1(w):
        return ((w >> np.uint32(8)) & np.uint32(0x00800080)) | (w & m_m)

    def _ec_z0(w):
        elo = (w >> np.uint32(7)) & np.uint32(0xFF)
        ehi = (w >> np.uint32(23)) & np.uint32(0xFF)
        clo = np.where((w & np.uint32(0x7FFF)) == 0, np.uint32(0), elo - np.uint32(112))
        chi = np.where((w & np.uint32(0x7FFF0000)) == 0, np.uint32(0), ehi - np.uint32(112))
        return clo | (chi << np.uint32(16))

    za0 = _sm_v1(z_ws[0]) | (_sm_v1(z_ws[1]) << np.uint32(8))
    za1 = _sm_v1(z_ws[2]) | (_sm_v1(z_ws[3]) << np.uint32(8))
    zbb = _ec_z0(z_ws[0]) | (_ec_z0(z_ws[1]) << np.uint32(4)) | (_ec_z0(z_ws[2]) << np.uint32(8)) | (_ec_z0(z_ws[3]) << np.uint32(12))

    def _exp_z0(ef):
        nz = (ef + e_m) & nz_m
        return ef + ((nz << np.uint32(3)) - nz)

    zr0 = (za0 & m_m) | ((za0 << np.uint32(8)) & s_m) | _exp_z0((zbb << np.uint32(7)) & e_m)
    zr1 = ((za0 >> np.uint32(8)) & m_m) | (za0 & s_m) | _exp_z0((zbb << np.uint32(3)) & e_m)
    zr2 = (za1 & m_m) | ((za1 << np.uint32(8)) & s_m) | _exp_z0((zbb >> np.uint32(1)) & e_m)
    zr3 = ((za1 >> np.uint32(8)) & m_m) | (za1 & s_m) | _exp_z0((zbb >> np.uint32(5)) & e_m)
    assert all(np.array_equal(a, b) for a, b in zip((zr0, zr1, zr2, zr3), z_ws))
    print("  [Verify] LanePack-F12 Z0 12-op 0x70 branchless zero unpack (25% ±0.0): EXACT=True")

    # 2. Verify Radix-11 v2 exact floor(c / 11) via FP32 multiply + truncate toward zero
    c = np.arange(121, dtype=np.int32)
    q = np.trunc(c.astype(np.float32) * np.float32(1.0 / 11.0 + 1e-6)).astype(np.int32)
    r = c - ((q << 3) + (q << 1) + q)
    assert np.array_equal(q, c // 11) and np.array_equal(r, c % 11)
    print("  [Verify] Radix-11 v2 truncate-toward-zero divmod-11 (c in 0..120): EXACT=True")

    # 3. Verify Unified 16-Row single-refill w1_32 extraction across all 16x128 codes
    rng3 = np.random.default_rng(1203)
    l0_16 = rng3.integers(0, 4, (16, 128), dtype=np.uint32)
    l0_word = np.zeros((128,), dtype=np.uint32)
    for row in range(16):
        l0_word |= l0_16[row] << np.uint32(2 * row)
    bpos1 = rng3.integers(0, 16, (128,), dtype=np.uint32) * np.uint32(2)
    w1_cur = rng3.integers(0, 1 << 32, (128,), dtype=np.uint32)
    w1_nxt = rng3.integers(0, 1 << 32, (128,), dtype=np.uint32)
    w1_32 = (w1_cur >> bpos1) | ((w1_nxt << np.uint32(1)) << (np.uint32(31) - bpos1))
    stream64 = w1_cur.astype(np.uint64) | (w1_nxt.astype(np.uint64) << np.uint64(32))
    ref_w1_32 = ((stream64 >> bpos1.astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    assert np.array_equal(w1_32, ref_w1_32)
    print("  [Verify] Unified 16-Row single-refill w1_32 L1 extraction (bpos1 even in 0..30): EXACT=True\n")

    specs = [
        ("Contiguous 96-bit NF12-style (39 ops + ping-pong)", nf12_contiguous_block(0, True), 4),
        ("LanePack-F12 v1 (32 ops + vld/vst ping-pong)", f12_v1_block(0, True), 4),
        ("LanePack-F12 v2 (28 ops + vld/vst ping-pong)", f12_v2_block(0, True), 4),
        ("LanePack-F12 v2 Online Encode (29 ops + ping-pong)", f12_v2_encode_block(0, True), 4),
        ("LanePack-F12 Z0 (12-op 0x70 branchless zero)", f12_z0_12op_block(0, True), 4),
        ("Radix-11 v2 (T=0xffffffff + BitAligned SM)", radix11_v2_4vreg_block(), 4),
        ("LanePack-HZ24  v2 (Zero-Stall IAR + Unified L0)", hz24_v2_one_vreg_clean(), 1),
        ("LanePack-HZ224 v2 (16-Row Unified L1 + Zero-Stall)", hz224_v2_one_vreg_clean(), 1),
    ]
    print(f"  {'Codec Kernel':50s} | {'Bundles':>7s} | {'VALU':>5s} | {'Util':>6s} | {'cyc/VREG':>8s} | {'Chip BW (GB/s)':>14s}")
    print("  " + "-" * 104)
    for lbl, asm, n_vregs in specs:
        st = analyze_vliw_schedule(asm, n_vregs)
        print(
            f"  {lbl:50s} | {st['bundles']:7d} | {st['valu_ops']:5d} | {st['valu_util_pct']:5.1f}% | "
            f"{st['cyc_per_vreg']:8.2f} | {st['chip_bw_gbps']:14.1f}"
        )


# ==================================================================================================
# TPU v4 Silicon Harness (`tpuasm` + `LccProbe` + optional `issue_model`)
# ==================================================================================================

def run_silicon() -> None:
    global bundle
    tools_dir = os.environ.get("TPUASM_TOOLS_DIR") or os.environ.get("LANEPACK_TPUASM_TOOLS_DIR")
    if tools_dir and os.path.isdir(tools_dir):
        sys.path.insert(0, tools_dir)

    try:
        import tpu_init
        from tpuasm_tools import LccProbe, bundle as harness_bundle, read_lcc
    except ImportError as exc:
        print(
            "Bare-metal TPU v4 silicon mode requires `tpuasm` plus a `tpuasm_tools` harness "
            "(set TPUASM_TOOLS_DIR=/path/to/tpuasm_tools).\n"
            f"Import error: {exc}\n"
            "Run with `--analyze-only` to verify all VLIW schedules and codec identities on CPU.",
            file=sys.stderr,
        )
        sys.exit(2)

    try:
        import issue_model
    except ImportError:
        issue_model = None

    bundle = harness_bundle
    tpu_init.initialize_one_chip()
    import jax

    end_seq = read_lcc(21) + bundle("s0: sfence") + read_lcc(22)

    def measure_with_model(probe, body_builder, n_lo: int, n_hi: int, setup: str, label: str, unit_div: float):
        drains_hw, drains_mod = {}, {}
        for n in (n_lo, n_hi):
            inner = body_builder(n)
            prog = read_lcc(20) + inner + end_seq
            r = probe.run_raw(prog, reads=3, repeats=7, setup=setup)
            drains_hw[n] = int(np.median(r[:, 0, 2] - r[:, 0, 0]))
            if issue_model is not None:
                try:
                    reads = issue_model.replay(issue_model.parse(prog))
                    drains_mod[n] = int(reads[22] - reads[20])
                except Exception:
                    drains_mod[n] = -1
            else:
                drains_mod[n] = -1

        hw_cyc = (drains_hw[n_hi] - drains_hw[n_lo]) / unit_div
        mod_cyc = (drains_mod[n_hi] - drains_mod[n_lo]) / unit_div if drains_mod[n_lo] >= 0 and drains_mod[n_hi] >= 0 else -1.0
        gbps_chip = (2.0 * 4096.0 * 1.05) / hw_cyc
        mod_s = f"{mod_cyc:5.2f}" if mod_cyc >= 0 else "  N/A"
        diff_s = f"{hw_cyc - mod_cyc:+5.2f}" if mod_cyc >= 0 else "  N/A"
        print(
            f"  [{label:48s}] HW={hw_cyc:5.2f} cyc/VREG ({gbps_chip:6.1f} GB/s/chip) | "
            f"Model={mod_s} (diff={diff_s}) | N={n_lo}:{drains_hw[n_lo]:4d} N={n_hi}:{drains_hw[n_hi]:4d}",
            flush=True,
        )
        return hw_cyc, mod_cyc

    print("=" * 112, flush=True)
    print("TPU v4 Bare-Metal Microarchitecture & Pipelined Codec Verification (`tpuasm` + LCC)", flush=True)
    print("=" * 112, flush=True)
    probe = LccProbe(num_cores=1, device=0)
    summary: list[tuple[str, float, float]] = []

    # --- Part 1: LanePack-F12 v1 vs v2 ---
    print("\nPART 1: `LanePack-F12 v2` (28-op Bit-Aligned) vs `F12 v1` (32-op)", flush=True)
    rng = np.random.default_rng(1201)
    base = 116
    bp = np.uint32((base << 7) | (base << 23))
    base_pair = np.uint32(base | (base << 16))
    ws = []
    for _ in range(4):
        s_lo = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(15)
        e_lo = (base + rng.integers(0, 16, (8, 128), dtype=np.uint32)) << np.uint32(7)
        m_lo = rng.integers(0, 128, (8, 128), dtype=np.uint32)
        s_hi = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(31)
        e_hi = (base + rng.integers(0, 16, (8, 128), dtype=np.uint32)) << np.uint32(23)
        m_hi = rng.integers(0, 128, (8, 128), dtype=np.uint32) << np.uint32(16)
        ws.append(s_lo | e_lo | m_lo | s_hi | e_hi | m_hi)
    w0, w1, w2, w3 = ws
    a0 = (w0 & np.uint32(0x807F807F)) | ((w1 & np.uint32(0x80008000)) >> np.uint32(1)) | ((w1 & np.uint32(0x007F007F)) << np.uint32(7))
    a1 = (w2 & np.uint32(0x807F807F)) | ((w3 & np.uint32(0x80008000)) >> np.uint32(1)) | ((w3 & np.uint32(0x007F007F)) << np.uint32(7))
    e0 = (((w0 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F)
    e1 = (((w1 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F)
    e2 = (((w2 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F)
    e3 = (((w3 >> np.uint32(7)) & np.uint32(0x00FF00FF)) - base_pair) & np.uint32(0x000F000F)
    bb = e0 | (e1 << np.uint32(4)) | (e2 << np.uint32(8)) | (e3 << np.uint32(12))

    host = np.zeros((256, 128), dtype=np.uint32)
    host[80:88], host[88:96], host[96:104] = a0, a1, bb
    host[104:112] = np.uint32(0x807F807F)
    host[112:120] = np.uint32(0x07800780)
    host[120:128] = np.uint32(0x80008000)
    host[128:136] = np.uint32(0x007F007F)
    host[136:144] = bp
    probe.x = jax.device_put(host, jax.local_devices()[0])

    setup = (
        bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("vld: vld.8x128 v1, [vmem:0x58]")
        + bundle("vld: vld.8x128 v2, [vmem:0x60]")
        + bundle("vld: vld.8x128 v24, [vmem:0x68]")
        + bundle("vld: vld.8x128 v25, [vmem:0x70]")
        + bundle("vld: vld.8x128 v26, [vmem:0x78]")
        + bundle("vld: vld.8x128 v27, [vmem:0x80]")
        + bundle("vld: vld.8x128 v28, [vmem:0x88]")
        + bundle("misc: vnop") * 12
    )
    ver_body = (
        setup
        + f12_v2_block(0, with_mem=False)
        + bundle("misc: vnop") * 4
        + bundle("vst: vst.8x128 [vmem:0x8], v10")
        + bundle("vst: vst.8x128 [vmem:0x10], v11")
        + bundle("vst: vst.8x128 [vmem:0x18], v12")
        + bundle("vst: vst.8x128 [vmem:0x20], v13")
        + bundle("misc: vnop") * 12
    )
    tiles = probe.run_tiles(ver_body, repeats=1)[0, 0]
    exact = all(np.array_equal(tiles[i], ws[i]) for i in range(4))
    print(f"  [Verify] LanePack-F12 v2 (14-bundle bit-aligned unpack, 8,192 BF16): EXACT={exact}", flush=True)
    assert exact
    for lbl, fn in [
        ("LanePack-F12 v1 (32 ops + vld/vst ping-pong)", lambda n: "".join(f12_v1_block(i % 2, True) for i in range(n // 4))),
        ("LanePack-F12 v2 (28 ops + vld/vst ping-pong)", lambda n: "".join(f12_v2_block(i % 2, True) for i in range(n // 4))),
    ]:
        hw, mod = measure_with_model(probe, fn, 32, 64, setup, lbl, 32.0)
        summary.append((lbl, hw, mod))

    # --- Part 1a: Contiguous 96-bit NF12-style Ablation (39 ops / 20 bundles = 5.00 cyc/VREG) ---
    p0_nf, p1_nf, p2_nf = pack_nf12_contiguous(w0, w1, w2, w3, base)
    host_nf = np.zeros((256, 128), dtype=np.uint32)
    host_nf[80:88], host_nf[88:96], host_nf[96:104] = p0_nf, p1_nf, p2_nf
    host_nf[104:112] = np.uint32(0x000007FF)
    host_nf[112:120] = np.uint32(0x07FF8000)
    host_nf[120:128] = np.uint32(0x80000000)
    host_nf[128:136] = np.uint32(0x00000700)
    host_nf[136:144] = np.uint32(0x000F8000)
    host_nf[144:152] = np.uint32(0x07F00000)
    host_nf[152:160] = bp
    probe.x = jax.device_put(host_nf, jax.local_devices()[0])
    setup_nf = (
        bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("vld: vld.8x128 v1, [vmem:0x58]")
        + bundle("vld: vld.8x128 v2, [vmem:0x60]")
        + bundle("vld: vld.8x128 v22, [vmem:0x68]")
        + bundle("vld: vld.8x128 v23, [vmem:0x70]")
        + bundle("vld: vld.8x128 v24, [vmem:0x78]")
        + bundle("vld: vld.8x128 v25, [vmem:0x80]")
        + bundle("vld: vld.8x128 v26, [vmem:0x88]")
        + bundle("vld: vld.8x128 v27, [vmem:0x90]")
        + bundle("vld: vld.8x128 v28, [vmem:0x98]")
        + bundle("misc: vnop") * 12
    )
    ver_nf = (
        setup_nf
        + nf12_contiguous_block(0, with_mem=False)
        + bundle("misc: vnop") * 4
        + bundle("vst: vst.8x128 [vmem:0x8], v10")
        + bundle("vst: vst.8x128 [vmem:0x10], v11")
        + bundle("vst: vst.8x128 [vmem:0x18], v12")
        + bundle("vst: vst.8x128 [vmem:0x20], v13")
        + bundle("misc: vnop") * 12
    )
    tiles_nf = probe.run_tiles(ver_nf, repeats=1)[0, 0]
    exact_nf = all(np.array_equal(tiles_nf[i], ws[i]) for i in range(4))
    print(f"  [Verify] Contiguous 96-bit NF12-style (20-bundle 39-op unpack, 8,192 BF16): EXACT={exact_nf}", flush=True)
    assert exact_nf
    hw, mod = measure_with_model(
        probe, lambda n: "".join(nf12_contiguous_block(i % 2, True) for i in range(n // 4)),
        32, 64, setup_nf, "Contiguous 96-bit NF12-style (39 ops + ping-pong)", 32.0,
    )
    summary.insert(0, ("Contiguous 96-bit NF12-style (39 ops + ping-pong)", hw, mod))

    # --- Part 1b: Bit-Aligned F12 v2 Online Encode (29 ops = 3.75 cyc/VREG) & 12-op 0x70 Z0 (6.00 cyc/VREG) ---
    host_e = np.zeros((256, 128), dtype=np.uint32)
    host_e[80:88], host_e[88:96], host_e[96:104], host_e[104:112] = w0, w1, w2, w3
    host_e[112:120] = np.uint32(0x807F807F)
    host_e[120:128] = np.uint32(0x80008000)
    host_e[128:136] = np.uint32(0x007F007F)
    host_e[136:144] = bp
    host_e[144:152] = np.uint32(0x000F000F)
    host_e[152:160] = np.uint32(0x00F000F0)
    host_e[160:168] = np.uint32(0x0F000F00)
    host_e[168:176] = np.uint32(0xF000F000)
    probe.x = jax.device_put(host_e, jax.local_devices()[0])
    setup_e = (
        bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("vld: vld.8x128 v1, [vmem:0x58]")
        + bundle("vld: vld.8x128 v2, [vmem:0x60]")
        + bundle("vld: vld.8x128 v3, [vmem:0x68]")
        + bundle("vld: vld.8x128 v24, [vmem:0x70]")
        + bundle("vld: vld.8x128 v25, [vmem:0x78]")
        + bundle("vld: vld.8x128 v26, [vmem:0x80]")
        + bundle("vld: vld.8x128 v27, [vmem:0x88]")
        + bundle("vld: vld.8x128 v28, [vmem:0x90]")
        + bundle("vld: vld.8x128 v29, [vmem:0x98]")
        + bundle("vld: vld.8x128 v30, [vmem:0xa0]")
        + bundle("vld: vld.8x128 v31, [vmem:0xa8]")
        + bundle("misc: vnop") * 12
    )
    ver_e = (
        setup_e
        + f12_v2_encode_block(0, with_mem=False)
        + bundle("misc: vnop") * 4
        + bundle("vst: vst.8x128 [vmem:0x8], v10")
        + bundle("vst: vst.8x128 [vmem:0x10], v11")
        + bundle("vst: vst.8x128 [vmem:0x18], v12")
        + bundle("misc: vnop") * 12
    )
    tiles_e = probe.run_tiles(ver_e, repeats=1)[0, 0]
    exact_e = bool(np.array_equal(tiles_e[0], a0) and np.array_equal(tiles_e[1], a1) and np.array_equal(tiles_e[2], bb))
    print(f"  [Verify] LanePack-F12 v2 Online Encode (15-bundle bit-aligned, 8,192 BF16): EXACT={exact_e}", flush=True)
    assert exact_e
    hw, mod = measure_with_model(
        probe, lambda n: "".join(f12_v2_encode_block(i % 2, True) for i in range(n // 4)),
        32, 64, setup_e, "LanePack-F12 v2 Online Encode (29 ops + ping-pong)", 32.0,
    )
    summary.append(("LanePack-F12 v2 Online Encode (29 ops + ping-pong)", hw, mod))

    # Branchless 12-op 0x70 Z0 verification + LCC
    z_ws = []
    for _ in range(4):
        s_lo = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(15)
        e_lo = rng.integers(113, 128, (8, 128), dtype=np.uint32) << np.uint32(7)
        m_lo = rng.integers(0, 128, (8, 128), dtype=np.uint32)
        lo = np.where(rng.random((8, 128)) < 0.25, s_lo, s_lo | e_lo | m_lo)
        s_hi = rng.integers(0, 2, (8, 128), dtype=np.uint32) << np.uint32(31)
        e_hi = rng.integers(113, 128, (8, 128), dtype=np.uint32) << np.uint32(23)
        m_hi = rng.integers(0, 128, (8, 128), dtype=np.uint32) << np.uint32(16)
        hi = np.where(rng.random((8, 128)) < 0.25, s_hi, s_hi | e_hi | m_hi)
        z_ws.append((lo | hi).astype(np.uint32))
    sm_v1 = lambda w: ((w >> np.uint32(8)) & np.uint32(0x00800080)) | (w & np.uint32(0x007F007F))
    ec_z0 = lambda w: (
        np.where((w & np.uint32(0x7FFF)) == 0, np.uint32(0), ((w >> np.uint32(7)) & np.uint32(0xFF)) - np.uint32(112))
        | (np.where((w & np.uint32(0x7FFF0000)) == 0, np.uint32(0), ((w >> np.uint32(23)) & np.uint32(0xFF)) - np.uint32(112)) << np.uint32(16))
    )
    za0 = sm_v1(z_ws[0]) | (sm_v1(z_ws[1]) << np.uint32(8))
    za1 = sm_v1(z_ws[2]) | (sm_v1(z_ws[3]) << np.uint32(8))
    zbb = ec_z0(z_ws[0]) | (ec_z0(z_ws[1]) << np.uint32(4)) | (ec_z0(z_ws[2]) << np.uint32(8)) | (ec_z0(z_ws[3]) << np.uint32(12))
    host_z = np.zeros((256, 128), dtype=np.uint32)
    host_z[80:88], host_z[88:96], host_z[96:104] = za0, za1, zbb
    host_z[112:120] = np.uint32(0x07800780)
    host_z[120:128] = np.uint32(0x80008000)
    host_z[128:136] = np.uint32(0x007F007F)
    host_z[136:144] = np.uint32(0x08000800)
    probe.x = jax.device_put(host_z, jax.local_devices()[0])
    setup_z = (
        bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("vld: vld.8x128 v1, [vmem:0x58]")
        + bundle("vld: vld.8x128 v2, [vmem:0x60]")
        + bundle("vld: vld.8x128 v25, [vmem:0x70]")
        + bundle("vld: vld.8x128 v26, [vmem:0x78]")
        + bundle("vld: vld.8x128 v27, [vmem:0x80]")
        + bundle("vld: vld.8x128 v28, [vmem:0x88]")
        + bundle("misc: vnop") * 12
    )
    ver_z = (
        setup_z
        + f12_z0_12op_block(0, with_mem=False)
        + bundle("misc: vnop") * 4
        + bundle("vst: vst.8x128 [vmem:0x8], v10")
        + bundle("vst: vst.8x128 [vmem:0x10], v11")
        + bundle("vst: vst.8x128 [vmem:0x18], v12")
        + bundle("vst: vst.8x128 [vmem:0x20], v13")
        + bundle("misc: vnop") * 12
    )
    tiles_z = probe.run_tiles(ver_z, repeats=1)[0, 0]
    exact_z = all(np.array_equal(tiles_z[i], z_ws[i]) for i in range(4))
    print(f"  [Verify] LanePack-F12 Z0 (24-bundle 12-op 0x70 branchless zero, 25% ±0.0): EXACT={exact_z}", flush=True)
    assert exact_z
    hw, mod = measure_with_model(
        probe, lambda n: "".join(f12_z0_12op_block(i % 2, True) for i in range(n // 4)),
        32, 64, setup_z, "LanePack-F12 Z0 (12-op 0x70 branchless zero)", 32.0,
    )
    summary.append(("LanePack-F12 Z0 (12-op 0x70 branchless zero)", hw, mod))

    # --- Part 2: Optimal Radix-11 v2 ---
    print("\nPART 2: Exact `vcvt.8x128.f32.s32(T=0xffffffff)` Optimal `Radix-11 v2` Floor", flush=True)
    host_r = np.zeros((256, 128), dtype=np.uint32)
    c_vals = np.arange(128, dtype=np.uint32)[None, :] % 121
    host_r[80:88] = np.broadcast_to(c_vals, (8, 128))
    host_r[88:96] = np.float32(1.0 / 11.0 + 1e-6).view(np.uint32)
    host_r[96:104] = np.uint32(0xFFFFFFFF)
    host_r[104:112] = np.uint32(0x7F)
    probe.x = jax.device_put(host_r, jax.local_devices()[0])
    body_ver = (
        bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("vld: vld.8x128 v1, [vmem:0x58]")
        + bundle("vld: vld.8x128 v6, [vmem:0x60]")
        + bundle("misc: vnop") * 12
        + bundle("va0: vcvt.8x128.s32.f32 v2, v0")
        + bundle("misc: vnop") * 4
        + bundle("va0: vmul.8x128.f32 v3, v2, v1")
        + bundle("misc: vnop") * 4
        + bundle("va0: vcvt.8x128.f32.s32 v4, v3, v6")
        + bundle("misc: vnop") * 4
        + bundle("va1: vshll.8x128.s32 v5, v4, 0x3")
        + bundle("va1: vshll.8x128.s32 v7, v4, 0x1")
        + bundle("misc: vnop") * 4
        + bundle("va0: vadd.8x128.s32 v5, v5, v7")
        + bundle("misc: vnop") * 4
        + bundle("va0: vadd.8x128.s32 v5, v5, v4")
        + bundle("misc: vnop") * 4
        + bundle("va0: vsub.8x128.s32 v7, v0, v5")
        + bundle("misc: vnop") * 4
        + bundle("vst: vst.8x128 [vmem:0x8], v4")
        + bundle("vst: vst.8x128 [vmem:0x10], v7")
        + bundle("misc: vnop") * 12
    )
    tiles_r = probe.run_tiles(body_ver, repeats=1)[0, 0]
    exact_r = bool(np.array_equal(tiles_r[0, 0, :121], np.arange(121) // 11) and np.array_equal(tiles_r[1, 0, :121], np.arange(121) % 11))
    print(f"  [Verify] `vcvt.f32.s32(T=0xffffffff)` divmod-11 exact for ALL c in 0..120: EXACT={exact_r}", flush=True)
    assert exact_r
    setup_r = (
        bundle("vld: vld.8x128 v2, [vmem:0x50]")
        + bundle("vld: vld.8x128 v3, [vmem:0x58]")
        + bundle("vld: vld.8x128 v6, [vmem:0x60]")
        + bundle("vld: vld.8x128 v5, [vmem:0x68]")
        + bundle("misc: vnop") * 12
    )
    hw, mod = measure_with_model(probe, lambda n: radix11_v2_4vreg_block() * (n // 4), 32, 64, setup_r, "Radix-11 v2 (T=0xffffffff + BitAligned SM)", 32.0)
    summary.append(("Radix-11 v2 (T=0xffffffff + BitAligned SM)", hw, mod))

    # --- Part 3: vsetiar latency sweep & pipelined HZ24 v2 / HZ224 v2 ---
    print("\nPART 3: `vsetiar` Latency Sweep & Zero-Stall Pipelined `HZ24 v2` / Unified-L1 `HZ224 v2`", flush=True)
    host_i = np.zeros((256, 128), dtype=np.uint32)
    rows = np.arange(128, dtype=np.uint32)[:, None]
    cols = np.arange(128, dtype=np.uint32)[None, :]
    host_i[128:256, :] = (rows << np.uint32(16)) | cols
    s_idx = np.arange(8, dtype=np.uint32)[:, None]
    ptr_l = (np.arange(128, dtype=np.uint32)[None, :] * 7 + 3) % 64
    host_i[80:88, :] = (ptr_l - s_idx).astype(np.uint32)
    host_i[88:96, :] = np.broadcast_to(ptr_l, (8, 128))
    probe.x = jax.device_put(host_i, jax.local_devices()[0])

    body_lane = (
        bundle("vld: vld.8x128 v0, [vmem:0x58]")
        + bundle("misc: vnop") * 12
        + bundle("vst: vsetiar.lane iar0, v0")
        + bundle("misc: vnop") * 12
        + bundle("vld: vld.iar0.8x128 v1, [vmem:0x80]")
        + bundle("misc: vnop") * 12
        + bundle("vst: vst.8x128 [vmem:0x8], v1")
        + bundle("misc: vnop") * 12
    )
    out_lane = probe.run_tiles(body_lane, repeats=1)[0, 0, 0]
    exact_lane = bool(np.array_equal(out_lane, (((ptr_l + s_idx) << np.uint32(16)) | cols).astype(np.uint32)))
    print(f"  [Verify] `vsetiar.lane(ptr[l]) + vld.iar0` 8-row per-lane gather (0 vsub): EXACT={exact_lane}", flush=True)
    assert exact_lane

    setup_iar = bundle("vld: vld.8x128 v0, [vmem:0x50]") + bundle("misc: vnop") * 12
    sweep_str = []
    for d in range(9):
        prog = (
            read_lcc(20)
            + bundle("vst: vsetiar.raw iar0, v0")
            + bundle("misc: vnop") * d
            + bundle("vld: vld.iar0.8x128 v1, [vmem:0x80]")
            + bundle("va0: vadd.8x128.s32 v2, 1, v1")
            + end_seq
        )
        r = probe.run_raw(prog, reads=3, repeats=5, setup=setup_iar)
        sweep_str.append(f"d={d}:{int(np.median(r[:, 0, 2] - r[:, 0, 0]))}")
    print("  [Reverse-Eng] `vsetiar.raw -> d*vnop -> vld.iar0 -> vadd` R2-R0: " + " | ".join(sweep_str), flush=True)

    rng3 = np.random.default_rng(1203)
    l0_16 = rng3.integers(0, 4, (16, 128), dtype=np.uint32)
    l0_word = np.zeros((128,), dtype=np.uint32)
    for row in range(16):
        l0_word |= l0_16[row] << np.uint32(2 * row)
    bpos1 = rng3.integers(0, 16, (128,), dtype=np.uint32) * np.uint32(2)
    w1_cur = rng3.integers(0, 1 << 32, (128,), dtype=np.uint32)
    w1_nxt = rng3.integers(0, 1 << 32, (128,), dtype=np.uint32)
    stream64 = w1_cur.astype(np.uint64) | (w1_nxt.astype(np.uint64) << np.uint64(32))
    ref_w1_32 = ((stream64 >> bpos1.astype(np.uint64)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    ref_l1_lo = np.zeros((8, 128), dtype=np.uint32)
    ref_l1_hi = np.zeros((8, 128), dtype=np.uint32)
    for l in range(128):
        esc_cnt = 0
        for row in range(16):
            code = (int(ref_w1_32[l]) >> (2 * esc_cnt)) & 3
            if row < 8:
                ref_l1_lo[row, l] = code
            else:
                ref_l1_hi[row - 8, l] = code
            if l0_16[row, l] == 0:
                esc_cnt += 1
    pmask_lo = np.array([(1 << (2 * s)) - 1 for s in range(8)], dtype=np.uint32)[:, None]
    pmask_hi = np.array([(1 << (16 + 2 * s)) - 1 for s in range(8)], dtype=np.uint32)[:, None]
    host2 = np.zeros((256, 128), dtype=np.uint32)
    host2[80:88] = np.broadcast_to(l0_word[None, :], (8, 128))
    host2[88:96] = np.broadcast_to(w1_cur[None, :], (8, 128))
    host2[96:104] = np.broadcast_to(w1_nxt[None, :], (8, 128))
    host2[104:112] = np.broadcast_to(bpos1[None, :], (8, 128))
    host2[112:120] = np.broadcast_to(pmask_lo, (8, 128))
    host2[120:128] = np.broadcast_to(pmask_hi, (8, 128))
    host2[128:136] = np.uint32(0x55555555)
    host2[136:144] = np.uint32(31)
    probe.x = jax.device_put(host2, jax.local_devices()[0])
    body_u16 = (
        bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("vld: vld.8x128 v10, [vmem:0x58]")
        + bundle("vld: vld.8x128 v11, [vmem:0x60]")
        + bundle("vld: vld.8x128 v13, [vmem:0x68]")
        + bundle("vld: vld.8x128 v2, [vmem:0x70]")
        + bundle("vld: vld.8x128 v7, [vmem:0x78]")
        + bundle("vld: vld.8x128 v9, [vmem:0x80]")
        + bundle("vld: vld.8x128 v18, [vmem:0x88]")
        + bundle("misc: vnop") * 12
        + bundle("va1: vshrl.8x128.s32 v20, v0, 0x1 ; va0: vsub.8x128.s32 v21, v18, v13")
        + bundle("va0: vor.8x128.u32 v20, v0, v20 ; va1: vshrl.8x128.s32 v22, v10, v13")
        + bundle("va0: vand.8x128.u32 v20, v9, v20 ; va1: vshll.8x128.s32 v23, v11, 0x1")
        + bundle("va0: vxor.8x128.u32 v20, v9, v20 ; va1: vshll.8x128.s32 v23, v23, v21")
        + bundle("va0: vor.8x128.u32 v22, v22, v23 ; va1: vand.8x128.u32 v24, v20, v2")
        + bundle("va0: vand.8x128.u32 v26, v20, v7")
        + bundle("va0: vpcnt v24, v24 ; va1: vpcnt v26, v26")
        + bundle("va1: vshll.8x128.s32 v24, v24, 0x1")
        + bundle("va1: vshll.8x128.s32 v26, v26, 0x1")
        + bundle("va1: vshrl.8x128.s32 v24, v22, v24")
        + bundle("va1: vshrl.8x128.s32 v26, v22, v26")
        + bundle("va0: vand.8x128.u32 v24, 0x3, v24 ; va1: vand.8x128.u32 v26, 0x3, v26")
        + bundle("misc: vnop") * 4
        + bundle("vst: vst.8x128 [vmem:0x8], v24")
        + bundle("vst: vst.8x128 [vmem:0x10], v26")
        + bundle("misc: vnop") * 12
    )
    tiles_u16 = probe.run_tiles(body_u16, repeats=1)[0, 0]
    exact_u16 = bool(np.array_equal(tiles_u16[0], ref_l1_lo) and np.array_equal(tiles_u16[1], ref_l1_hi))
    print(f"  [Verify] Unified 16-Row single-refill w1_32 L1 extraction (16x128 codes): EXACT={exact_u16}", flush=True)
    assert exact_u16

    setup_hz = (
        bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("va0: vmov.8x128 v1, s24 ; va1: vmov.8x128 v2, s24")
        + bundle("va0: vmov.8x128 v6, s24 ; va1: vmov.8x128 v9, s24")
        + bundle("va0: vmov.8x128 v12, s24 ; va1: vmov.8x128 v13, s24")
        + bundle("va0: vmov.8x128 v16, s24 ; va1: vmov.8x128 v17, s24")
        + bundle("va0: vmov.8x128 v18, s24 ; va1: vmov.8x128 v19, s24")
        + bundle("misc: vnop") * 12
    )
    for lbl, fn in [
        ("LanePack-HZ24  v2 (Zero-Stall IAR + Unified L0)", lambda n: hz24_v2_one_vreg_clean() * n),
        ("LanePack-HZ224 v2 (16-Row Unified L1 + Zero-Stall)", lambda n: hz224_v2_one_vreg_clean() * n),
    ]:
        hw, mod = measure_with_model(probe, fn, 16, 32, setup_hz, lbl, 16.0)
        summary.append((lbl, hw, mod))

    # --- Part 4: 128 MiB Shared CMEM Streaming + F12 v2 Overlap ---
    print("\nPART 4: 128 MiB Megacore Shared `CMEM` (170.7 MiB Lossless BF16) + Overlapped `F12 v2`", flush=True)
    setup_cmem = (
        bundle("s0: simm.s32 s23, 0")
        + bundle("s0: dma.simple [cmem:s23], [vmem:s23], length=512, dst_flag=[sflag:52]")
        + bundle("misc: vwait.ge [sflag:52], 512")
        + bundle("misc: vsyncadd.s32 [sflag:52], -512")
        + bundle("s0: simm.s32 s24, 0x200")
        + bundle("vld: vld.8x128 v0, [vmem:0x50]")
        + bundle("vld: vld.8x128 v1, [vmem:0x58]")
        + bundle("vld: vld.8x128 v2, [vmem:0x60]")
        + bundle("misc: vnop") * 12
    )

    def run_cycles(body: str) -> int:
        r = probe.run_raw(read_lcc(20) + body + end_seq, reads=3, repeats=7, setup=setup_cmem)
        return int(np.median(r[:, 0, 2] - r[:, 0, 0]))

    def cmem_dma(length: int) -> str:
        return (
            bundle(f"s0: dma.simple [vmem:s24], [cmem:s23], length={length}, dst_flag=[sflag:52]")
            + bundle(f"misc: vwait.ge [sflag:52], {length}")
            + bundle(f"misc: vsyncadd.s32 [sflag:52], -{length}")
        )

    t_raw32, t_f12_32 = run_cycles(cmem_dma(256)), run_cycles(cmem_dma(192))
    t_raw64, t_f12_64 = run_cycles(cmem_dma(512)), run_cycles(cmem_dma(384))
    slope = (t_raw64 - t_raw32) / 128.0
    bw_tc = (128.0 * 1024.0 * 1.05) / (t_raw64 - t_raw32)
    print(
        f"  [CMEM->VMEM DMA] 128 KiB Raw={t_raw32:4d} cyc vs 96 KiB F12={t_f12_32:4d} cyc | "
        f"256 KiB Raw={t_raw64:4d} cyc vs 192 KiB F12={t_f12_64:4d} cyc | "
        f"slope={slope:.3f} cyc/KiB ({bw_tc:.0f} GB/s/TC = {2*bw_tc:.0f} GB/s/chip)",
        flush=True,
    )
    unpack64 = "".join(f12_v2_block(i % 2, True) for i in range(16))
    t_vpu64 = run_cycles(unpack64)
    t_ovlp = run_cycles(
        bundle("s0: dma.simple [vmem:s24], [cmem:s23], length=384, dst_flag=[sflag:52]")
        + unpack64
        + bundle("misc: vwait.ge [sflag:52], 384")
        + bundle("misc: vsyncadd.s32 [sflag:52], -384")
    )
    eff_bw = (256.0 * 1024.0 * 1.05) / (t_ovlp - 13.0)
    print(
        f"  [CMEM+F12 v2 Overlap (256 KiB BF16)] DMA_only={t_f12_64:4d} cyc | VPU_only={t_vpu64:4d} cyc | "
        f"Overlapped={t_ovlp:4d} cyc (vs Seq={t_f12_64+t_vpu64-13:4d} cyc, saved={t_f12_64+t_vpu64-13-t_ovlp:3d} cyc) | "
        f"Eff={eff_bw:.0f} GB/s/TC (128 MiB CMEM -> 170.7 MiB lossless BF16)",
        flush=True,
    )
    cld_d4 = (
        bundle("cld: cld.8x128 crf, [cmem:0x0]") * 4
        + (bundle("cld: cld.8x128 crf, [cmem:0x0]") + bundle("vr0: vpop.8x128 v10, crf")) * 44
        + bundle("vr0: vpop.8x128 v10, crf") * 4
    )
    t_cld48 = run_cycles(cld_d4)
    print(
        f"  [Direct `cld/crf` D=4 (192 KiB = 48 VREGs)] cld_D4={t_cld48:4d} cyc ({(t_cld48-13)/48:.2f} cyc/load) vs "
        f"CMEM->VMEM DMA={t_f12_64:4d} cyc (DMA staging is {t_cld48/t_f12_64:.2f}x faster)",
        flush=True,
    )

    print("\nPART 5: Static-vs-Silicon Summary", flush=True)
    print(f"  {'Codec Kernel':50s} | {'HW (cyc/VREG)':>13s} | {'Model (cyc)':>11s} | {'Delta':>7s} | {'Chip BW (GB/s)':>14s}", flush=True)
    print("  " + "-" * 106, flush=True)
    for lbl, hw, mod in summary:
        ms = f"{mod:11.2f}" if mod >= 0 else "        N/A"
        ds = f"{hw - mod:+7.2f}" if mod >= 0 else "    N/A"
        bw = (2.0 * 4096.0 * 1.05) / hw
        print(f"  {lbl:50s} | {hw:13.2f} | {ms} | {ds} | {bw:14.1f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="TPU v4 bare-metal VLIW codec & microarchitecture benchmark.")
    ap.add_argument(
        "--analyze-only",
        action="store_true",
        help="Verify all VLIW schedules and codec identities on pure CPU without `tpuasm` or a TPU.",
    )
    args = ap.parse_args()
    if args.analyze_only:
        run_analyze_only()
    else:
        run_silicon()


if __name__ == "__main__":
    main()
