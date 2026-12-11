"""Fair 4-Path Benchmark for `LanePack-GEMM` on Single-Chip TPU (2-TC Megacore).

Evaluates synthetic MLP stacks matching 14B / 27B / 70B-class dimensions (`0.03%` pair outliers)
across four execution paths on identical BF16 weights:
  1. XLA Native BF16          (`jax.jit` multi-layer FP32 RMSNorm + Gate/Up + FP32 GeGLU + Down)
  2. Hand-Written Pallas BF16 (identical Megacore 2-TC tiling, VMEM-Acc & FP32 GeGLU, raw BF16)
  3. Unpack-to-HBM + GEMM     (genuine bit-exact F12 v2 + VecHash decompress to HBM, barrier-materialized,
                               followed by uncompressed Pallas GEMM consuming ONLY the unpacked HBM tiles;
                               zero transpose penalty, verified `max|diff vs Hand-Pallas| == 0.0`)
  4. LanePack-GEMM v3 & v4    (fused Megacore Pallas: v3 CSR-RMW and v4 InReg 1-Slot VecHash)

Correctness parity is verified directly on the EXACT timed multi-layer stacked functions.
Reports P50, P95, and min-max latency across iterations, effective weight bandwidth (GB/s),
estimated physical HBM read throughput, HBM footprint, and speedups relative to BOTH XLA Native
and Hand-Written Uncompressed Pallas.

Usage:
  python benchmarks/bench_gemm_4path.py
  python benchmarks/bench_gemm_4path.py --models 14B 27B 70B --batch-sizes 16 32 64
  python benchmarks/bench_gemm_4path.py --sweep-outliers
  python benchmarks/bench_gemm_4path.py --ablate-layout
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

import lanepack as lp

MODEL_SPECS = {
    # (d_model, d_ff, n_layers, k_tile_gu, h_tile, k_tile_dn, n_tile_dn)
    "14B": (4096, 16384, 8, 2048, 512, 2048, 1024),
    "27B": (5120, 24576, 8, 2560, 512, 2048, 1024),
    "70B": (8192, 28672, 4, 2048, 512, 2048, 1024),
}


def env_summary() -> str:
    pkgs = []
    for pkg in ("jax", "jaxlib", "libtpu"):
        try:
            pkgs.append(f"{pkg}={importlib.metadata.version(pkg)}")
        except Exception:
            pass
    return " ".join(pkgs)


def bench_stats_ms(fn, args, warmup: int = 3, iters: int = 20) -> tuple[float, float, float, float]:
    """Return `(p50_ms, p95_ms, min_ms, max_ms)` from synced per-iteration timings."""
    for _ in range(warmup):
        y = fn(*args)
        jax.block_until_ready(y)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = fn(*args)
        jax.block_until_ready(y)
        ts.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(ts, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95)), float(arr.min()), float(arr.max())


def inject_pair_outliers_u16(w_u16: np.ndarray, target_pair_rate: float, rng: np.random.Generator) -> np.ndarray:
    out = w_u16.copy()
    flat = out.reshape(-1)
    exps = (flat >> np.uint16(7)) & np.uint16(0xFF)
    h = np.bincount(exps, minlength=256)
    cs = np.concatenate([[0], np.cumsum(h)])
    base_exp = int(np.argmax(cs[16:] - cs[:-16]))
    cur_o = (exps < base_exp) | (exps > base_exp + 15)
    cur_pair = cur_o[0::2] | cur_o[1::2]
    cur_rate = float(np.mean(cur_pair))
    if target_pair_rate <= cur_rate + 1e-6:
        return out
    need = int(round((target_pair_rate - cur_rate) * cur_pair.size))
    in_pairs = np.nonzero(~cur_pair)[0]
    chosen = rng.choice(in_pairs, size=min(need, in_pairs.size), replace=False)
    low_exp = max(1, base_exp - 4)
    rand_sm = rng.integers(0, 128, size=chosen.size, dtype=np.uint16) | (
        rng.integers(0, 2, size=chosen.size, dtype=np.uint16) << np.uint16(15)
    )
    flat[chosen * 2] = (np.uint16(low_exp) << np.uint16(7)) | rand_sm
    return out


def pack_raw_for_pallas(gate_u16, up_u16, down_u16, kt_gu, h_t, kt_dn, n_dn):
    d_model, d_ff = gate_u16.shape
    d_ff_tc = d_ff // 2
    n_tiles = d_ff_tc // h_t
    g_tc = gate_u16.reshape(d_model, 2, n_tiles, h_t).transpose(1, 0, 2, 3)
    u_tc = up_u16.reshape(d_model, 2, n_tiles, h_t).transpose(1, 0, 2, 3)
    gu = np.concatenate([g_tc, u_tc], axis=-1).reshape(2, d_model, 2 * d_ff_tc)
    dn = down_u16.reshape(2, d_ff_tc, d_model)

    def to_u32_tiled(w, kt, nt):
        c, k, n = w.shape
        nk, nn, nks, npn = k // kt, n // nt, kt // 128, nt // 128
        wt = w.reshape(c, nk, nks, 64, 2, nn, npn, 128)
        u32 = wt[..., 0, :, :, :].astype(np.uint32) | (wt[..., 1, :, :, :].astype(np.uint32) << np.uint32(16))
        return np.ascontiguousarray(u32.transpose(0, 4, 1, 2, 5, 3, 6).reshape(c, nn, nk, nks * npn * 64, 128))

    return to_u32_tiled(gu, kt_gu, 2 * h_t), to_u32_tiled(dn, kt_dn, n_dn)


def build_uncompressed_pallas_mlp_kernel(
    M_local: int, d_model: int, d_ff: int,
    k_tile_gu: int, h_tile: int, k_tile_dn: int, n_tile_dn: int,
    eps: float = 1e-6, name: str = "uncomp_pallas_mlp",
):
    """Exact same 2-TC persistent Megacore MLP architecture as `LanePack-GEMM`, reading raw BF16."""
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    M_kern = max(16, ((M_local + 15) // 16) * 16)
    d_ff_tc = d_ff // 2
    n_tile_gu = 2 * h_tile
    n_n_gu, n_k_gu = d_ff_tc // h_tile, d_model // k_tile_gu
    n_ksub_gu, n_panels_gu, n_half_gu = k_tile_gu // 128, n_tile_gu // 128, h_tile // 128
    n_n_dn, n_k_dn = d_model // n_tile_dn, d_ff_tc // k_tile_dn
    n_ksub_dn, n_panels_dn = k_tile_dn // 128, n_tile_dn // 128
    raw_rows_gu = n_ksub_gu * n_panels_gu * 64
    raw_rows_dn = n_ksub_dn * n_panels_dn * 64
    raw_rows_max = max(raw_rows_gu, raw_rows_dn)
    max_panels = max(n_panels_gu, n_panels_dn)
    use_vmem_acc = (M_kern // 8) * max_panels >= 32
    total_gu_steps, total_dn_steps = n_n_gu * n_k_gu, n_n_dn * n_k_dn
    inv_d_model, eps_f32 = jnp.float32(1.0 / d_model), jnp.float32(eps)

    def _run(x_hbm, pre_w_all, gu_raw_u32, dn_raw_u32, li_hbm):
        @pl.kernel(
            out_type=pltpu.HBM((2, M_kern, d_model), jnp.float32),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((M_kern, d_model), jnp.bfloat16),
                pltpu.VMEM((8, d_model), jnp.float32),
                pltpu.VMEM((M_kern, d_ff_tc), jnp.bfloat16),
                pltpu.VMEM((2, raw_rows_max, 128), jnp.uint32),
                pltpu.VMEM((max_panels if use_vmem_acc else 1, M_kern, 128), jnp.float32),
                pltpu.VMEM((2, M_kern, n_tile_dn), jnp.float32),
                pltpu.SMEM((128,), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ),
            name=name,
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            x_ref, pw_ref, gur_ref, dnr_ref, li_ref, out_ref,
            x_v, pw_v, act_v, w_buf, acc_v, out_buf, li_s, sems_w, sems_o, sems_io,
        ):
            core = jax.lax.axis_index("tc")
            cx = pltpu.make_async_copy(x_ref, x_v, sems_io.at[0]); cx.start()
            cli = pltpu.make_async_copy(li_ref, li_s, sems_io.at[1]); cli.start(); cli.wait()
            li = li_s[0]
            cpw = pltpu.make_async_copy(pw_ref.at[li], pw_v, sems_io.at[2]); cpw.start()

            def dma_gu(step, sl):
                return pltpu.make_async_copy(gur_ref.at[li, core, step // n_k_gu, step % n_k_gu], w_buf.at[sl, pl.ds(0, raw_rows_gu), :], sems_w.at[sl])
            def dma_dn(step, sl):
                return pltpu.make_async_copy(dnr_ref.at[li, core, step // n_k_dn, step % n_k_dn], w_buf.at[sl, pl.ds(0, raw_rows_dn), :], sems_w.at[sl])
            def dma_o(ni, osl):
                return pltpu.make_async_copy(out_buf.at[osl], out_ref.at[core, :, pl.ds(ni * n_tile_dn, n_tile_dn)], sems_o.at[osl])

            dma_gu(0, 0).start()
            cx.wait(); cpw.wait()

            n_rn = d_model // 512
            sq_sum = jnp.zeros((M_kern, 128), dtype=jnp.float32)
            for c_rn in range(n_rn):
                xc = x_v[:, pl.ds(c_rn * 512, 512)].astype(jnp.float32)
                sq_sum = sq_sum + jnp.broadcast_to(jnp.sum(xc * xc, axis=-1, keepdims=True), (M_kern, 128))
            inv_rms_128 = jax.lax.rsqrt(sq_sum * inv_d_model + eps_f32)
            inv_rms_512 = jnp.concatenate([inv_rms_128] * 4, axis=1)
            for c_rn in range(n_rn):
                xc = x_v[:, pl.ds(c_rn * 512, 512)].astype(jnp.float32)
                wc_full = jnp.concatenate([pw_v[:, pl.ds(c_rn * 512, 512)]] * (M_kern // 8), axis=0)
                x_v[:, pl.ds(c_rn * 512, 512)] = (xc * inv_rms_512 * wc_full).astype(jnp.bfloat16)

            z_panel = jnp.zeros((M_kern, 128), dtype=jnp.float32)

            @pl.loop(0, n_n_gu)
            def _(ni):
                if use_vmem_acc:
                    for p in range(n_panels_gu): acc_v[p] = z_panel
                    init_acc = ()
                else:
                    init_acc = tuple(z_panel for _ in range(n_panels_gu))

                def k_body(ki, accs):
                    step = ni * n_k_gu + ki
                    sl = step % 2
                    dma_gu(step, sl).wait()
                    @pl.when(step + 1 < total_gu_steps)
                    def _(): dma_gu(step + 1, 1 - sl).start()
                    @pl.when(step + 1 == total_gu_steps)
                    def _(): dma_dn(0, 1 - sl).start()
                    k0 = ki * k_tile_gu
                    def ks_body(ks, a_in):
                        xs = x_v[:, pl.ds(k0 + ks * 128, 128)]
                        r0 = ks * n_panels_gu * 64
                        if use_vmem_acc:
                            for p in range(n_panels_gu):
                                acc_v[p] = acc_v[p] + jnp.dot(
                                    xs, pltpu.bitcast(w_buf[sl, pl.ds(r0 + p * 64, 64), :], jnp.bfloat16),
                                    preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                                )
                            return a_in
                        return tuple(
                            a_in[p] + jnp.dot(
                                xs, pltpu.bitcast(w_buf[sl, pl.ds(r0 + p * 64, 64), :], jnp.bfloat16),
                                preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                            ) for p in range(n_panels_gu)
                        )
                    return jax.lax.fori_loop(0, n_ksub_gu, ks_body, accs)

                accs = jax.lax.fori_loop(0, n_k_gu, k_body, init_acc)
                c_half, c_one = jnp.float32(0.5), jnp.float32(1.0)
                c_k0, c_k1 = jnp.float32(0.7978845608028654), jnp.float32(0.044715)
                for p in range(n_half_gu):
                    g = (acc_v[p] if use_vmem_acc else accs[p]).astype(jnp.bfloat16).astype(jnp.float32)
                    u = (acc_v[p + n_half_gu] if use_vmem_acc else accs[p + n_half_gu]).astype(jnp.bfloat16).astype(jnp.float32)
                    act_v[:, pl.ds(ni * h_tile + p * 128, 128)] = (c_half * g * (c_one + jnp.tanh(c_k0 * (g + c_k1 * g * g * g))) * u).astype(jnp.bfloat16)

            @pl.loop(0, n_n_dn)
            def _(ni):
                if use_vmem_acc:
                    for p in range(n_panels_dn): acc_v[p] = z_panel
                    init_acc = ()
                else:
                    init_acc = tuple(z_panel for _ in range(n_panels_dn))
                def k_body(ki, accs):
                    step = ni * n_k_dn + ki
                    sl = (total_gu_steps + step) % 2
                    dma_dn(step, sl).wait()
                    @pl.when(step + 1 < total_dn_steps)
                    def _(): dma_dn(step + 1, 1 - sl).start()
                    k0 = ki * k_tile_dn
                    def ks_body(ks, a_in):
                        xs = act_v[:, pl.ds(k0 + ks * 128, 128)]
                        r0 = ks * n_panels_dn * 64
                        if use_vmem_acc:
                            for p in range(n_panels_dn):
                                acc_v[p] = acc_v[p] + jnp.dot(
                                    xs, pltpu.bitcast(w_buf[sl, pl.ds(r0 + p * 64, 64), :], jnp.bfloat16),
                                    preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                                )
                            return a_in
                        return tuple(
                            a_in[p] + jnp.dot(
                                xs, pltpu.bitcast(w_buf[sl, pl.ds(r0 + p * 64, 64), :], jnp.bfloat16),
                                preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                            ) for p in range(n_panels_dn)
                        )
                    return jax.lax.fori_loop(0, n_ksub_dn, ks_body, accs)
                accs = jax.lax.fori_loop(0, n_k_dn, k_body, init_acc)
                osl = ni % 2
                @pl.when(ni >= 2)
                def _(): dma_o(ni - 2, osl).wait()
                for p in range(n_panels_dn):
                    out_buf[osl, :, pl.ds(p * 128, 128)] = acc_v[p] if use_vmem_acc else accs[p]
                dma_o(ni, osl).start()
            @pl.when(n_n_dn >= 2)
            def _(): dma_o(n_n_dn - 2, (n_n_dn - 2) % 2).wait()
            dma_o(n_n_dn - 1, (n_n_dn - 1) % 2).wait()

        partials = kernel(x_hbm, pre_w_all, gu_raw_u32, dn_raw_u32, li_hbm)
        return (partials[0] + partials[1]).astype(jnp.bfloat16)

    return _run


def build_f12v2_vechash_unpack_to_hbm(
    n_n: int, n_k: int, n_ksub: int, n_panels: int, n_slices_pad: int, max_p_pad: int
):
    """Genuine bit-exact Megacore F12 v2 + VecHash + CSR decompress-to-HBM kernel (Path 3).

    Restores EVERY weight bit-exactly (including in-register VecHash outliers and rare CSR collisions)
    into HBM `[2, n_n, n_k, n_ksub * n_panels * 64, 128]` uint32 so downstream XLA consumes ONLY
    the unpacked weights (zero duplicate raw weights).
    """
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    assert n_ksub % 4 == 0
    f12_rows = n_ksub * n_panels * 48
    hv_rows = n_ksub * 16
    hl_rows = (n_ksub // 4) * 16
    comp_rows = f12_rows + hv_rows + hl_rows
    stage_rows = n_panels * 64
    raw_rows = n_ksub * stage_rows
    total_tiles = n_n * n_k
    total_ks = total_tiles * n_ksub

    def _run(comp_all, bp_all, meta_all, loc_all, val_all, li_hbm):
        @pl.kernel(
            out_type=pltpu.HBM((2, n_n, n_k, raw_rows, 128), jnp.uint32),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((2, stage_rows, 128), jnp.uint32),
                pltpu.SMEM((128,), jnp.int32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((3, n_slices_pad), jnp.int32),
                pltpu.SMEM((max_p_pad,), jnp.int32),
                pltpu.SMEM((max_p_pad,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((5,)),
            ),
            name=f"f12v2_vh_unpack_hbm_{n_n}_{n_k}_{n_ksub}_{n_panels}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            c_ref, bp_ref, meta_ref, loc_ref, val_ref, li_ref, out_ref,
            in_b, out_stage, li_s, bp_s, meta_s, loc_s, val_s, s_in, s_out, s_meta,
        ):
            core = jax.lax.axis_index("tc")
            cli = pltpu.make_async_copy(li_ref, li_s, s_meta.at[0]); cli.start(); cli.wait()
            li = li_s[0]
            c_bp = pltpu.make_async_copy(bp_ref.at[li], bp_s, s_meta.at[1]); c_bp.start()
            c_mt = pltpu.make_async_copy(meta_ref.at[li, core], meta_s, s_meta.at[2]); c_mt.start()
            c_lc = pltpu.make_async_copy(loc_ref.at[li, core], loc_s, s_meta.at[3]); c_lc.start()
            c_vl = pltpu.make_async_copy(val_ref.at[li, core], val_s, s_meta.at[4]); c_vl.start()

            def din(step, sl):
                return pltpu.make_async_copy(c_ref.at[li, core, step // n_k, step % n_k], in_b.at[sl], s_in.at[sl])

            def dout(gks, osl):
                tile = gks // n_ksub
                ks = gks % n_ksub
                return pltpu.make_async_copy(
                    out_stage.at[osl],
                    out_ref.at[core, tile // n_k, tile % n_k, pl.ds(ks * stage_rows, stage_rows), :],
                    s_out.at[osl],
                )

            din(0, 0).start()
            c_bp.wait(); c_mt.wait(); c_lc.wait(); c_vl.wait()
            bp_val = bp_s[0]
            sm_m, m_m, s_m, e_m = jnp.uint32(0x807F807F), jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            u1, u3, u5, u7, u8_m = jnp.uint32(1), jnp.uint32(3), jnp.uint32(5), jnp.uint32(7), jnp.uint32(0xFF)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)

            @pl.loop(0, total_tiles)
            def _(step):
                sl = step % 2
                din(step, sl).wait()
                @pl.when(step + 1 < total_tiles)
                def _(): din(step + 1, 1 - sl).start()

                @pl.loop(0, n_ksub)
                def _(ks):
                    gks = step * n_ksub + ks
                    osl = gks % 2
                    @pl.when(gks >= 2)
                    def _(): dout(gks - 2, osl).wait()

                    hv = in_b[sl, pl.ds(f12_rows + ks * 16, 16), :]
                    hl_w = in_b[sl, pl.ds(f12_rows + hv_rows + (ks >> 2) * 16, 16), :]
                    hl = (hl_w >> jnp.asarray((ks & 3) << 3, dtype=jnp.uint32)) & u8_m

                    for p in range(n_panels):
                        r_in = (ks * n_panels + p) * 48
                        r_out = p * 64
                        a0 = in_b[sl, pl.ds(r_in + 0, 16), :]
                        a1 = in_b[sl, pl.ds(r_in + 16, 16), :]
                        bb = in_b[sl, pl.ds(r_in + 32, 16), :]
                        w0 = (a0 & sm_m) | (((bb << u7) & e_m) + bp_val)
                        w1 = ((a0 << u1) & s_m) | ((a0 >> u7) & m_m) | (((bb << u3) & e_m) + bp_val)
                        w2 = (a1 & sm_m) | (((bb >> u1) & e_m) + bp_val)
                        w3 = ((a1 << u1) & s_m) | ((a1 >> u7) & m_m) | (((bb >> u5) & e_m) + bp_val)
                        out_stage[osl, pl.ds(r_out + 0, 16), :] = jnp.where(hl == jnp.uint32(p * 4 + 0), hv, w0)
                        out_stage[osl, pl.ds(r_out + 16, 16), :] = jnp.where(hl == jnp.uint32(p * 4 + 1), hv, w1)
                        out_stage[osl, pl.ds(r_out + 32, 16), :] = jnp.where(hl == jnp.uint32(p * 4 + 2), hv, w2)
                        out_stage[osl, pl.ds(r_out + 48, 16), :] = jnp.where(hl == jnp.uint32(p * 4 + 3), hv, w3)

                    p0 = meta_s[0, gks]
                    pe = meta_s[2, gks]
                    @pl.when(p0 < pe)
                    def _():
                        @pl.loop(p0, pe)
                        def _(idx):
                            loc = loc_s[idx]
                            val = val_s[idx]
                            vr = (loc >> jnp.int32(10)) << jnp.int32(3)
                            sv = loc & jnp.int32(1023)
                            cur = out_stage[osl, pl.ds(vr, 8), :]
                            out_stage[osl, pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val, cur)

                    dout(gks, osl).start()

            @pl.when(total_ks >= 2)
            def _(): dout(total_ks - 2, (total_ks - 2) % 2).wait()
            dout(total_ks - 1, (total_ks - 1) % 2).wait()

        return kernel(comp_all, bp_all, meta_all, loc_all, val_all, li_hbm)

    return _run


def _xla_mlp_layer_fp32_geglu(h: jax.Array, pw: jax.Array, gw: jax.Array, uw: jax.Array, dw: jax.Array) -> jax.Array:
    """Exact single-layer FP32 RMSNorm + FP32 GeGLU MLP for XLA Native baseline."""
    hf = h.astype(jnp.float32)
    hn = (hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + jnp.float32(1e-6)) * pw.astype(jnp.float32)).astype(jnp.bfloat16)
    g = jnp.dot(hn, gw, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
    u = jnp.dot(hn, uw, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
    act = (
        jnp.float32(0.5)
        * g
        * (jnp.float32(1.0) + jnp.tanh(jnp.float32(0.7978845608028654) * (g + jnp.float32(0.044715) * g * g * g)))
        * u
    ).astype(jnp.bfloat16)
    return h + jnp.dot(act, dw, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def run_model(
    tag: str,
    batch_sizes: list[int],
    outlier_rate: float,
    *,
    include_unpack: bool = True,
    ablate_layout: bool = False,
) -> None:
    d_model, d_ff, n_layers, kt_gu, h_t, kt_dn, n_dn = MODEL_SPECS[tag]
    dev0 = jax.devices()[0]
    rng = np.random.default_rng(1300 + d_model)
    raw_bytes_total = n_layers * (2 * d_model * d_ff + d_ff * d_model) * 2
    print(
        f"\n=== Synthetic {tag}-class MLP Stack ({n_layers}L, d={d_model}, d_ff={d_ff}, "
        f"raw={raw_bytes_total/1e9:.2f} GB, pair_outlier={100*outlier_rate:.2f}%, Single-Chip 2-TC Megacore) ===",
        flush=True,
    )

    pre_ws, g_list, u_list, d_list = [], [], [], []
    gu_raw_l, dn_raw_l = [], []
    enc_gu_v1, enc_dn_v1 = [], []
    enc_gu_v3, enc_dn_v3, enc_gu_v4, enc_dn_v4 = [], [], [], []

    for _ in range(n_layers):
        pw = rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32)
        g_bf = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) * (1.0 / np.sqrt(d_model)), dtype=jnp.bfloat16)
        u_bf = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) * (1.0 / np.sqrt(d_model)), dtype=jnp.bfloat16)
        d_bf = jnp.asarray(rng.standard_normal((d_ff, d_model), dtype=np.float32) * (1.0 / np.sqrt(d_ff)), dtype=jnp.bfloat16)
        g_u16 = inject_pair_outliers_u16(np.asarray(jax.lax.bitcast_convert_type(g_bf, jnp.uint16)), outlier_rate, rng)
        u_u16 = inject_pair_outliers_u16(np.asarray(jax.lax.bitcast_convert_type(u_bf, jnp.uint16)), outlier_rate, rng)
        d_u16 = inject_pair_outliers_u16(np.asarray(jax.lax.bitcast_convert_type(d_bf, jnp.uint16)), outlier_rate, rng)
        pre_ws.append(pw)
        g_list.append(jax.lax.bitcast_convert_type(jnp.asarray(g_u16), jnp.bfloat16))
        u_list.append(jax.lax.bitcast_convert_type(jnp.asarray(u_u16), jnp.bfloat16))
        d_list.append(jax.lax.bitcast_convert_type(jnp.asarray(d_u16), jnp.bfloat16))
        gr, dr = pack_raw_for_pallas(g_u16, u_u16, d_u16, kt_gu, h_t, kt_dn, n_dn)
        gu_raw_l.append(gr); dn_raw_l.append(dr)
        if ablate_layout:
            eg1, ed1 = lp.encode_fused_mlp_layer(g_u16, u_u16, d_u16, kt_gu, h_t, kt_dn, n_dn, bit_aligned=False, vechash=False)
            enc_gu_v1.append(eg1); enc_dn_v1.append(ed1)
        eg3, ed3 = lp.encode_fused_mlp_layer(g_u16, u_u16, d_u16, kt_gu, h_t, kt_dn, n_dn, bit_aligned=True, vechash=False)
        eg4, ed4 = lp.encode_fused_mlp_layer(g_u16, u_u16, d_u16, kt_gu, h_t, kt_dn, n_dn, bit_aligned=True, vechash=True)
        enc_gu_v3.append(eg3); enc_dn_v3.append(ed3)
        enc_gu_v4.append(eg4); enc_dn_v4.append(ed4)

    tot_out = sum(e["tot_outliers"] for e in enc_gu_v4) + sum(e["tot_outliers"] for e in enc_dn_v4)
    tot_inreg = sum(e["tot_inreg"] for e in enc_gu_v4) + sum(e["tot_inreg"] for e in enc_dn_v4)
    tot_coll = sum(e["tot_coll"] for e in enc_gu_v4) + sum(e["tot_coll"] for e in enc_dn_v4)
    inreg_pct = 100.0 * tot_inreg / max(1, tot_out)

    pw_xla = jax.device_put(jnp.asarray(np.stack(pre_ws, axis=0), dtype=jnp.float32), dev0)
    g_xla = jax.device_put(jnp.stack(g_list, axis=0), dev0)
    u_xla = jax.device_put(jnp.stack(u_list, axis=0), dev0)
    d_xla = jax.device_put(jnp.stack(d_list, axis=0), dev0)
    pw_tile = jax.device_put(np.stack([np.broadcast_to(p[None, :], (8, d_model)) for p in pre_ws], axis=0), dev0)
    gu_raw = jax.device_put(np.stack(gu_raw_l, axis=0), dev0)
    dn_raw = jax.device_put(np.stack(dn_raw_l, axis=0), dev0)
    li_vecs = jax.device_put(np.stack([np.full((128,), i, dtype=np.int32) for i in range(n_layers)], axis=0), dev0)

    gu_w1 = dn_w1 = None
    if ablate_layout:
        gu_w1, gns1, gmp1, _ = lp.stack_f12_weights(enc_gu_v1, sharding=dev0)
        dn_w1, dns1, dmp1, _ = lp.stack_f12_weights(enc_dn_v1, sharding=dev0)
    gu_w3, gns3, gmp3, b_gu3 = lp.stack_f12_weights(enc_gu_v3, sharding=dev0)
    dn_w3, dns3, dmp3, b_dn3 = lp.stack_f12_weights(enc_dn_v3, sharding=dev0)
    gu_w4, gns4, gmp4, b_gu4 = lp.stack_f12_weights(enc_gu_v4, sharding=dev0)
    dn_w4, dns4, dmp4, b_dn4 = lp.stack_f12_weights(enc_dn_v4, sharding=dev0)

    pct_v3 = 100.0 * (b_gu3 + b_dn3) / raw_bytes_total
    pct_v4 = 100.0 * (b_gu4 + b_dn4) / raw_bytes_total
    print(
        f"  HBM Weight Footprint: Raw=100.0% | LanePack-v3={pct_v3:.2f}% | LanePack-v4={pct_v4:.2f}% | "
        f"VecHash in-reg={inreg_pct:.2f}% (coll={tot_coll:,}/{tot_out:,})",
        flush=True,
    )

    # Genuine Path 3: bit-exact F12 v2 + VecHash decompress to HBM, then uncompressed GEMM on unpacked tiles ONLY
    upk_gu = build_f12v2_vechash_unpack_to_hbm((d_ff // 2) // h_t, d_model // kt_gu, kt_gu // 128, (2 * h_t) // 128, gns4, gmp4)
    upk_dn = build_f12v2_vechash_unpack_to_hbm(d_model // n_dn, (d_ff // 2) // kt_dn, kt_dn // 128, n_dn // 128, dns4, dmp4)

    @jax.jit
    def xla_stack(x, pws, gws, uws, dws):
        return jax.lax.fori_loop(0, n_layers, lambda i, h: _xla_mlp_layer_fp32_geglu(h, pws[i], gws[i], uws[i], dws[i]), x)

    for M in batch_sizes:
        x_in = jax.device_put(jnp.asarray(rng.standard_normal((M, d_model), dtype=np.float32) * 0.5, dtype=jnp.bfloat16), dev0)
        rate_tag = int(round(outlier_rate * 1e4))

        k_hand = build_uncompressed_pallas_mlp_kernel(M, d_model, d_ff, kt_gu, h_t, kt_dn, n_dn, name=f"hand_{tag}_M{M}_r{rate_tag}")
        k_v3 = lp.build_fused_mlp_kernel(M, d_model, d_ff, kt_gu, h_t, kt_dn, n_dn, gns3, gmp3, dns3, dmp3, name=f"v3_{tag}_M{M}_r{rate_tag}", bit_aligned=True, vechash=False)
        k_v4 = lp.build_fused_mlp_kernel(M, d_model, d_ff, kt_gu, h_t, kt_dn, n_dn, gns4, gmp4, dns4, dmp4, name=f"v4_{tag}_M{M}_r{rate_tag}", bit_aligned=True, vechash=True)

        @jax.jit
        def run_hand(x, pwt, gr, dr, itbl):
            return jax.lax.fori_loop(0, n_layers, lambda i, h: h + k_hand(h, pwt, gr, dr, itbl[i]), x)

        @jax.jit
        def unpack_hbm_plus_gemm(x, pwt, gu_s, dn_s, itbl):
            def _layer(i, h):
                u_gu = upk_gu(*gu_s, itbl[i])
                u_dn = upk_dn(*dn_s, itbl[i])
                u_gu, u_dn = jax.lax.optimization_barrier((u_gu, u_dn))
                pw_i = jax.lax.dynamic_slice(pwt, (i, 0, 0), (1, 8, d_model))
                return h + k_hand(h, pw_i, u_gu[None, ...], u_dn[None, ...], itbl[0])
            return jax.lax.fori_loop(0, n_layers, _layer, x)

        @jax.jit
        def run_v3(x, pwt, gu_s, dn_s, itbl):
            return jax.lax.fori_loop(0, n_layers, lambda i, h: h + k_v3(h, pwt, *gu_s, *dn_s, itbl[i]), x)

        @jax.jit
        def run_v4(x, pwt, gu_s, dn_s, itbl):
            return jax.lax.fori_loop(0, n_layers, lambda i, h: h + k_v4(h, pwt, *gu_s, *dn_s, itbl[i]), x)

        # Verify correctness directly on the EXACT timed multi-layer functions
        y_xla = np.asarray(xla_stack(x_in, pw_xla, g_xla, u_xla, d_xla), dtype=np.float32)
        y_hand = np.asarray(run_hand(x_in, pw_tile, gu_raw, dn_raw, li_vecs), dtype=np.float32)
        y_v4 = np.asarray(run_v4(x_in, pw_tile, gu_w4, dn_w4, li_vecs), dtype=np.float32)

        diff_v4_hand = float(np.max(np.abs(y_v4 - y_hand)))
        rel_v4_xla = float(np.linalg.norm(y_v4 - y_xla) / (np.linalg.norm(y_xla) + 1e-12))
        assert diff_v4_hand == 0.0, f"Full-stack bit-exact parity failed for v4: {diff_v4_hand}"

        s_xla = bench_stats_ms(xla_stack, (x_in, pw_xla, g_xla, u_xla, d_xla))
        s_hand = bench_stats_ms(run_hand, (x_in, pw_tile, gu_raw, dn_raw, li_vecs))
        s_upk = None
        diff_upk_hand = None
        if include_unpack:
            y_upk = np.asarray(unpack_hbm_plus_gemm(x_in, pw_tile, gu_w4, dn_w4, li_vecs), dtype=np.float32)
            diff_upk_hand = float(np.max(np.abs(y_upk - y_hand)))
            assert diff_upk_hand == 0.0, f"Genuine Unpack-to-HBM + GEMM mismatch vs Hand-Pallas: {diff_upk_hand}"
            s_upk = bench_stats_ms(unpack_hbm_plus_gemm, (x_in, pw_tile, gu_w4, dn_w4, li_vecs))

        s_v1 = None
        if ablate_layout:
            k_v1 = lp.build_fused_mlp_kernel(M, d_model, d_ff, kt_gu, h_t, kt_dn, n_dn, gns1, gmp1, dns1, dmp1, name=f"v1_{tag}_M{M}_r{rate_tag}", bit_aligned=False, vechash=False)
            @jax.jit
            def run_v1(x, pwt, gu_s, dn_s, itbl):
                return jax.lax.fori_loop(0, n_layers, lambda i, h: h + k_v1(h, pwt, *gu_s, *dn_s, itbl[i]), x)
            y_v1 = np.asarray(run_v1(x_in, pw_tile, gu_w1, dn_w1, li_vecs), dtype=np.float32)
            assert float(np.max(np.abs(y_v1 - y_hand))) == 0.0
            s_v1 = bench_stats_ms(run_v1, (x_in, pw_tile, gu_w1, dn_w1, li_vecs))

        s_v3 = None
        v3_status = None
        try:
            y_v3 = np.asarray(run_v3(x_in, pw_tile, gu_w3, dn_w3, li_vecs), dtype=np.float32)
            diff_v3_hand = float(np.max(np.abs(y_v3 - y_hand)))
            assert diff_v3_hand == 0.0, f"Full-stack bit-exact parity failed for v3: {diff_v3_hand}"
            s_v3 = bench_stats_ms(run_v3, (x_in, pw_tile, gu_w3, dn_w3, li_vecs))
        except Exception as exc:
            msg = str(exc).lower()
            if any(k in msg for k in ("smem", "scalar memory", "out of memory", "resource", "allocated")):
                v3_status = "SMEM_OOM (>1.00 MiB)"
            else:
                v3_status = f"ERR ({type(exc).__name__})"

        s_v4 = bench_stats_ms(run_v4, (x_in, pw_tile, gu_w4, dn_w4, li_vecs))
        eff_bw_v4 = (raw_bytes_total / 1e9) / (s_v4[0] / 1e3)
        phys_bw_v4 = eff_bw_v4 * (pct_v4 / 100.0)

        upk_s = f" | Unpack+GEMM={s_upk[0]:6.3f}ms (diff={diff_upk_hand:.1e}, {s_upk[0]/s_v4[0]:.2f}x)" if s_upk is not None else ""
        v1_s = f" | v1(32op+CSR)={s_v1[0]:6.3f}ms" if s_v1 is not None else ""
        if s_v3 is not None:
            v3_s = f"v3(28op+CSR)={s_v3[0]:6.3f}ms"
            v4v3_s = f" | v4/v3={s_v3[0]/s_v4[0]:.3f}x"
        else:
            v3_s = f"v3={v3_status}"
            v4v3_s = ""
        print(
            f"  M={M:2d} | XLA={s_xla[0]:6.3f}ms (P95={s_xla[1]:.3f}) | Hand={s_hand[0]:6.3f}ms (P95={s_hand[1]:.3f}){upk_s}{v1_s} | "
            f"{v3_s} | v4={s_v4[0]:6.3f}ms (P95={s_v4[1]:.3f}, [{s_v4[2]:.3f}-{s_v4[3]:.3f}]) | "
            f"EffBW={eff_bw_v4:6.1f} GB/s (~{phys_bw_v4:.0f} GB/s phys) | "
            f"vs XLA={s_xla[0]/s_v4[0]:.3f}x | vs Hand={s_hand[0]/s_v4[0]:.3f}x{v4v3_s} | "
            f"max|v4-Hand|={diff_v4_hand:.1e} | relL2(XLA)={rel_v4_xla:.2e}",
            flush=True,
        )
    del pw_xla, g_xla, u_xla, d_xla, pw_tile, gu_raw, dn_raw, gu_w3, dn_w3, gu_w4, dn_w4
    if gu_w1 is not None:
        del gu_w1, dn_w1
    gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, choices=list(MODEL_SPECS))
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=None)
    ap.add_argument("--outlier-rate", type=float, default=0.0003)
    ap.add_argument(
        "--sweep-outliers",
        action="store_true",
        help="Run v3 (CSR-RMW) vs v4 (InReg VecHash) outlier crossover across 0.03%%, 0.15%%, 0.50%%, 1.00%%.",
    )
    ap.add_argument(
        "--ablate-layout",
        action="store_true",
        help="Isolate F12 v1 (32-op byte-interleaved) + CSR vs F12 v2 (28-op bit-aligned) + CSR vs F12 v2 + VecHash.",
    )
    ap.add_argument(
        "--outlier-rates",
        nargs="+",
        type=float,
        default=[0.0003, 0.0015, 0.0050, 0.0100],
        help="Pair outlier rates used when --sweep-outliers is set.",
    )
    args = ap.parse_args()
    print(f"LanePack-GEMM 4-Path Benchmark (Single-Chip 2-TC Megacore) | {env_summary()} | device0={jax.devices()[0]}", flush=True)
    if args.sweep_outliers:
        models = args.models if args.models is not None else ["14B"]
        batch_sizes = args.batch_sizes if args.batch_sizes is not None else [16, 32]
        for m in models:
            for rate in args.outlier_rates:
                run_model(m, batch_sizes, rate, include_unpack=False, ablate_layout=False)
    elif args.ablate_layout:
        models = args.models if args.models is not None else ["14B"]
        batch_sizes = args.batch_sizes if args.batch_sizes is not None else [16, 32, 64]
        for m in models:
            run_model(m, batch_sizes, args.outlier_rate, include_unpack=False, ablate_layout=True)
    else:
        models = args.models if args.models is not None else ["14B", "27B", "70B"]
        batch_sizes = args.batch_sizes if args.batch_sizes is not None else [16, 32, 64]
        for m in models:
            run_model(m, batch_sizes, args.outlier_rate, include_unpack=True, ablate_layout=False)


if __name__ == "__main__":
    main()
