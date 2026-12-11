"""Fair 4-Path Benchmark for `LanePack-KV v2` & `LanePack-Attention v2` on TPU (`D=128` & `D=512`).

Hardware scope: Single-Chip 2-TC Megacore (`jax.devices()[0]`).
Workload scope: Synthetic KV tensors with controlled outlier injection (~0.042% outliers).

Compares four execution paths at long contexts (`P = 8k, 16k, 32k`, `subs_per_chunk = 4`):
  1. XLA Native Attention        (`jax.jit` FP32 Q@K^T + softmax + P@V on exact unpacked K/V)
  2. Hand-Written FlashDecode    (identical dual-MXU online softmax tiling on raw BF16 KV)
  3. Decompress-to-HBM + XLA     (`build_vechash_kv_v2_decompressor` followed by XLA Attention)
  4. LanePack-Attention v2       (fused 28-op F12 v2 + 2-slot InReg VecHash FlashDecode)

Also reports:
  - P50 / P95 / min-max latency statistics and JAX / jaxlib / libtpu versions
  - 100% on-TPU online lossless KV compression throughput (GB/s) and HBM footprint
  - Online KV Break-even decode steps `N_be = ceil(T_encode / (T_hand - T_lp))`
  - Effective KV Bandwidth (`raw_bytes / t`) and estimated physical compressed HBM traffic BW
  - 100% SHA-256 KV roundtrip and exact `max|v2 - Hand-Written FlashDecode| == 0.0`

Usage:
  python benchmarks/bench_kv_attention_4path.py
"""

from __future__ import annotations

import argparse
from importlib import metadata as importlib_metadata
import math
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


def env_summary() -> str:
    def _ver(pkg: str) -> str:
        try:
            return importlib_metadata.version(pkg)
        except Exception:
            return "unknown"
    return f"jax={jax.__version__}, jaxlib={_ver('jaxlib')}, libtpu={_ver('libtpu')}"


def bench_stats_ms(fn, args, warmup: int = 3, iters: int = 20) -> tuple[float, float, float, float]:
    o = fn(*args); jax.tree.map(lambda x: x.block_until_ready(), o); del o
    for _ in range(warmup - 1):
        o = fn(*args); jax.tree.map(lambda x: x.block_until_ready(), o); del o
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        o = fn(*args); jax.tree.map(lambda x: x.block_until_ready(), o)
        ts.append((time.perf_counter() - t0) * 1e3)
        del o
    arr = np.asarray(ts, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95)), float(arr.min()), float(arr.max())


def build_native_flash_decode_d128(n_tasks_tc: int, n_chunks: int, subs_per_chunk: int, scale: float):
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    raw_rows = subs_per_chunk * 2 * 512
    scale_log2e = jnp.float32(scale * 1.4426950408889634)

    def run(q_hbm, kv_raw):
        @pl.kernel(
            out_type=pltpu.HBM((2, n_tasks_tc, 16, 128), jnp.bfloat16),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, 16, 128), jnp.bfloat16),
                pltpu.VMEM((2, raw_rows, 128), jnp.bfloat16),
                pltpu.VMEM((2, 16, 128), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
            name=f"nat_flash_d128_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(q_ref, kv_ref, out_ref, q_buf, kv_buf, o_buf, s_kv, s_q, s_o):
            core = jax.lax.axis_index("tc")
            total_steps = n_tasks_tc * n_chunks
            def dma_kv(step, sl): return pltpu.make_async_copy(kv_ref.at[core, step // n_chunks, step % n_chunks], kv_buf.at[sl], s_kv.at[sl])
            def dma_q(ti, qsl): return pltpu.make_async_copy(q_ref.at[core, ti], q_buf.at[qsl], s_q.at[qsl])
            def dma_o(ti, osl): return pltpu.make_async_copy(o_buf.at[osl], out_ref.at[core, ti], s_o.at[osl])
            dma_q(0, 0).start(); dma_kv(0, 0).start()
            @pl.loop(0, n_tasks_tc)
            def _(ti):
                qsl = ti % 2
                dma_q(ti, qsl).wait()
                @pl.when(ti + 1 < n_tasks_tc)
                def _(): dma_q(ti + 1, 1 - qsl).start()
                q_reg = q_buf[qsl]
                init_st = (jnp.full((16, 128), -1e30, jnp.float32), jnp.zeros((16, 128), jnp.float32), jnp.zeros((16, 128), jnp.float32))
                def cbody(ci, st):
                    m_i, l_i, acc_i = st
                    step = ti * n_chunks + ci; sl = step % 2
                    dma_kv(step, sl).wait()
                    @pl.when(step + 1 < total_steps)
                    def _(): dma_kv(step + 1, 1 - sl).start()
                    for sb in range(subs_per_chunk):
                        rk0, rv0 = (2 * sb) * 512, (2 * sb + 1) * 512
                        s0 = jnp.dot(q_reg, kv_buf[sl, pl.ds(rk0 + 0, 128), :], preferred_element_type=jnp.float32) * scale_log2e
                        s1 = jnp.dot(q_reg, kv_buf[sl, pl.ds(rk0 + 128, 128), :], preferred_element_type=jnp.float32) * scale_log2e
                        s2 = jnp.dot(q_reg, kv_buf[sl, pl.ds(rk0 + 256, 128), :], preferred_element_type=jnp.float32) * scale_log2e
                        s3 = jnp.dot(q_reg, kv_buf[sl, pl.ds(rk0 + 384, 128), :], preferred_element_type=jnp.float32) * scale_log2e
                        m_blk = jnp.maximum(jnp.maximum(s0, s1), jnp.maximum(s2, s3))
                        m_row = jnp.broadcast_to(jnp.max(m_blk, axis=-1, keepdims=True), (16, 128))
                        m_new = jnp.maximum(m_i, m_row); alpha = jnp.exp2(m_i - m_new)
                        p0, p1 = jnp.exp2(s0 - m_new), jnp.exp2(s1 - m_new)
                        p2, p3 = jnp.exp2(s2 - m_new), jnp.exp2(s3 - m_new)
                        l_i = l_i * alpha + jnp.broadcast_to(jnp.sum((p0 + p1) + (p2 + p3), axis=-1, keepdims=True), (16, 128))
                        pv = (
                            jnp.dot(p0.astype(jnp.bfloat16), kv_buf[sl, pl.ds(rv0 + 0, 128), :], preferred_element_type=jnp.float32)
                            + jnp.dot(p1.astype(jnp.bfloat16), kv_buf[sl, pl.ds(rv0 + 128, 128), :], preferred_element_type=jnp.float32)
                            + jnp.dot(p2.astype(jnp.bfloat16), kv_buf[sl, pl.ds(rv0 + 256, 128), :], preferred_element_type=jnp.float32)
                            + jnp.dot(p3.astype(jnp.bfloat16), kv_buf[sl, pl.ds(rv0 + 384, 128), :], preferred_element_type=jnp.float32)
                        )
                        acc_i = acc_i * alpha + pv
                        m_i = m_new
                    return (m_i, l_i, acc_i)
                _, l_f, acc_f = jax.lax.fori_loop(0, n_chunks, cbody, init_st)
                osl = ti % 2
                @pl.when(ti >= 2)
                def _(): dma_o(ti - 2, osl).wait()
                o_buf[osl] = (acc_f / l_f).astype(jnp.bfloat16)
                dma_o(ti, osl).start()
            @pl.when(n_tasks_tc >= 2)
            def _(): dma_o(n_tasks_tc - 2, (n_tasks_tc - 2) % 2).wait()
            dma_o(n_tasks_tc - 1, (n_tasks_tc - 1) % 2).wait()
        return kernel(q_hbm, kv_raw)
    return run


def build_native_flash_decode_d512(n_tasks_tc: int, n_chunks: int, subs_per_chunk: int, scale: float):
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    raw_rows = subs_per_chunk * 2 * 512
    scale_log2e = jnp.float32(scale * 1.4426950408889634)

    def run(q_hbm, kv_raw):
        @pl.kernel(
            out_type=pltpu.HBM((2, n_tasks_tc, 16, 512), jnp.bfloat16),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, 16, 512), jnp.bfloat16),
                pltpu.VMEM((2, raw_rows, 128), jnp.bfloat16),
                pltpu.VMEM((2, 16, 512), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
            name=f"nat_flash_d512_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(q_ref, kv_ref, out_ref, q_buf, kv_buf, o_buf, s_kv, s_q, s_o):
            core = jax.lax.axis_index("tc")
            total_steps = n_tasks_tc * n_chunks
            def dma_kv(step, sl): return pltpu.make_async_copy(kv_ref.at[core, step // n_chunks, step % n_chunks], kv_buf.at[sl], s_kv.at[sl])
            def dma_q(ti, qsl): return pltpu.make_async_copy(q_ref.at[core, ti], q_buf.at[qsl], s_q.at[qsl])
            def dma_o(ti, osl): return pltpu.make_async_copy(o_buf.at[osl], out_ref.at[core, ti], s_o.at[osl])
            dma_q(0, 0).start(); dma_kv(0, 0).start()
            @pl.loop(0, n_tasks_tc)
            def _(ti):
                qsl = ti % 2; dma_q(ti, qsl).wait()
                @pl.when(ti + 1 < n_tasks_tc)
                def _(): dma_q(ti + 1, 1 - qsl).start()
                qs = (q_buf[qsl, :, pl.ds(0, 128)], q_buf[qsl, :, pl.ds(128, 128)],
                      q_buf[qsl, :, pl.ds(256, 128)], q_buf[qsl, :, pl.ds(384, 128)])
                m_init = jnp.full((16, 128), -1e30, jnp.float32)
                l_init = jnp.zeros((16, 128), jnp.float32)
                z = jnp.zeros((16, 128), jnp.float32)
                def cbody(ci, st):
                    m_i, l_i, a0, a1, a2, a3 = st
                    step = ti * n_chunks + ci; sl = step % 2
                    dma_kv(step, sl).wait()
                    @pl.when(step + 1 < total_steps)
                    def _(): dma_kv(step + 1, 1 - sl).start()
                    accs = (a0, a1, a2, a3)
                    for sb in range(subs_per_chunk):
                        rk0, rv0 = (2 * sb) * 512, (2 * sb + 1) * 512
                        s = (
                            jnp.dot(qs[0], kv_buf[sl, pl.ds(rk0 + 0, 128), :], preferred_element_type=jnp.float32)
                            + jnp.dot(qs[1], kv_buf[sl, pl.ds(rk0 + 128, 128), :], preferred_element_type=jnp.float32)
                            + jnp.dot(qs[2], kv_buf[sl, pl.ds(rk0 + 256, 128), :], preferred_element_type=jnp.float32)
                            + jnp.dot(qs[3], kv_buf[sl, pl.ds(rk0 + 384, 128), :], preferred_element_type=jnp.float32)
                        ) * scale_log2e
                        m_row = jnp.broadcast_to(jnp.max(s, axis=-1, keepdims=True), (16, 128))
                        m_new = jnp.maximum(m_i, m_row); p = jnp.exp2(s - m_new); alpha = jnp.exp2(m_i - m_new)
                        l_i = l_i * alpha + jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (16, 128))
                        p_bf = p.astype(jnp.bfloat16)
                        accs = tuple(
                            accs[pi] * alpha + jnp.dot(p_bf, kv_buf[sl, pl.ds(rv0 + pi * 128, 128), :], preferred_element_type=jnp.float32)
                            for pi in range(4)
                        )
                        m_i = m_new
                    return (m_i, l_i, accs[0], accs[1], accs[2], accs[3])
                _, l_f, a0, a1, a2, a3 = jax.lax.fori_loop(0, n_chunks, cbody, (m_init, l_init, z, z, z, z))
                osl = ti % 2
                @pl.when(ti >= 2)
                def _(): dma_o(ti - 2, osl).wait()
                o_buf[osl, :, pl.ds(0, 128)] = (a0 / l_f).astype(jnp.bfloat16)
                o_buf[osl, :, pl.ds(128, 128)] = (a1 / l_f).astype(jnp.bfloat16)
                o_buf[osl, :, pl.ds(256, 128)] = (a2 / l_f).astype(jnp.bfloat16)
                o_buf[osl, :, pl.ds(384, 128)] = (a3 / l_f).astype(jnp.bfloat16)
                dma_o(ti, osl).start()
            @pl.when(n_tasks_tc >= 2)
            def _(): dma_o(n_tasks_tc - 2, (n_tasks_tc - 2) % 2).wait()
            dma_o(n_tasks_tc - 1, (n_tasks_tc - 1) % 2).wait()
        return kernel(q_hbm, kv_raw)
    return run


def make_kv_pair(rng, shape_kv, outlier_rate=0.00042, device=None):
    kv_f32 = rng.standard_normal(shape_kv, dtype=np.float32) * 0.4
    n_tot = kv_f32.size
    out_pos = rng.choice(n_tot, size=int(n_tot * outlier_rate), replace=False)
    kv_f32.ravel()[out_pos] = rng.choice(np.array([1e-8, -1e-8, 512.0, -512.0], dtype=np.float32), size=out_pos.size)
    kv_bf = jax.device_put(jnp.asarray(kv_f32, dtype=jnp.bfloat16), device)
    u16_s = np.asarray(jax.lax.bitcast_convert_type(kv_bf[0, 0, 0], jnp.uint16))
    h = np.bincount(((u16_s >> np.uint16(7)) & np.uint16(0xFF)).ravel(), minlength=256)
    cs = np.concatenate([[0], np.cumsum(h)])
    b_exp = int(np.argmax(cs[16:] - cs[:-16]))
    return kv_bf, b_exp


def run_d128(dev0, rng, contexts: list[int]) -> None:
    n_tasks_tc, subs_per_chunk = 32, 4
    scale = 1.0 / math.sqrt(128.0)

    for P_ctx in contexts:
        n_chunks = P_ctx // (subs_per_chunk * 512)
        raw_mb = 2 * n_tasks_tc * n_chunks * (subs_per_chunk * 2 * 512) * 128 * 2 / 1e6
        print(f"\n=== Synthetic D=128 (Single-Chip 2-TC | 64 KV heads, 16 Q/head, subs_per_chunk=4) | P={P_ctx:,} | Raw KV={raw_mb:.1f} MB ===", flush=True)

        kv_raw, b_exp = make_kv_pair(rng, (2, n_tasks_tc, n_chunks, subs_per_chunk * 2 * 512, 128), device=dev0)
        q_raw = jax.device_put(jnp.asarray(rng.standard_normal((2, n_tasks_tc, 16, 128), dtype=np.float32) * 0.5, dtype=jnp.bfloat16), dev0)
        # Exact [2, T, P, 128] K/V views derived from kv_raw so all 4 paths compute on identical KV values
        kv_5d = kv_raw.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 2, 512, 128)
        k_std = jax.device_put(
            kv_5d[:, :, :, :, 0].reshape(2, n_tasks_tc, n_chunks * subs_per_chunk * 4, 128, 128).transpose(0, 1, 2, 4, 3).reshape(2, n_tasks_tc, P_ctx, 128),
            dev0,
        )
        v_std = jax.device_put(kv_5d[:, :, :, :, 1].reshape(2, n_tasks_tc, P_ctx, 128), dev0)
        del kv_5d

        max_ovf = max(256, n_chunks * 16)
        bp_kv = jax.device_put(lp.pack_kv_base_exps(b_exp, b_exp), dev0)
        enc_v2 = jax.jit(lambda x, bp: lp.build_vechash_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf)(x, bp_kv=bp))
        dec_v2 = jax.jit(lambda c, vh, off, loc, val, bp: lp.build_vechash_kv_v2_decompressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf)(c, vh, off, loc, val, bp_kv=bp))
        att_v2 = jax.jit(lambda q, c, vh, off, loc, val, bp: lp.build_lanepack_flash_decode_v2(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf, scale=scale)(q, c, vh, off, loc, val, bp_kv=bp))
        nat_fd = jax.jit(build_native_flash_decode_d128(n_tasks_tc, n_chunks, subs_per_chunk, scale))

        @jax.jit
        def xla_attn(q, k, v):
            s = jnp.einsum("ctqd,ctpd->ctqp", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
            p = jax.nn.softmax(s, axis=-1).astype(jnp.bfloat16)
            return jnp.einsum("ctqp,ctpd->ctqd", p.astype(jnp.float32), v.astype(jnp.float32)).astype(jnp.bfloat16)

        @jax.jit
        def dec_plus_xla(q, c, vh, off, loc, val, bp):
            kv_d = dec_v2(c, vh, off, loc, val, bp)
            kv5 = kv_d.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 2, 512, 128)
            k_d = kv5[:, :, :, :, 0].reshape(2, n_tasks_tc, n_chunks * subs_per_chunk * 4, 128, 128).transpose(0, 1, 2, 4, 3).reshape(2, n_tasks_tc, P_ctx, 128)
            v_d = kv5[:, :, :, :, 1].reshape(2, n_tasks_tc, P_ctx, 128)
            return xla_attn(q, k_d, v_d)

        t_enc, t_enc_p95, _, _ = bench_stats_ms(enc_v2, (kv_raw, bp_kv), warmup=2, iters=12)
        c2, vh2, off2, loc2, val2, cnt2 = enc_v2(kv_raw, bp_kv)
        assert int(np.asarray(cnt2)[..., 1].max()) == 0, "KV v2 overflow flag set!"
        hbm_mb = (c2.nbytes + vh2.nbytes + off2.nbytes + loc2.nbytes + val2.nbytes) / 1e6

        kv_rec = dec_v2(c2, vh2, off2, loc2, val2, bp_kv)
        assert np.array_equal(
            np.asarray(jax.lax.bitcast_convert_type(kv_raw, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(kv_rec, jnp.uint16)),
        ), "KV v2 bit-exact roundtrip failed!"
        del kv_rec

        o_xla = np.asarray(xla_attn(q_raw, k_std, v_std), dtype=np.float32)
        o_dec_xla = np.asarray(dec_plus_xla(q_raw, c2, vh2, off2, loc2, val2, bp_kv), dtype=np.float32)
        o_v2 = np.asarray(att_v2(q_raw, c2, vh2, off2, loc2, val2, bp_kv), dtype=np.float32)
        o_nat = np.asarray(nat_fd(q_raw, kv_raw), dtype=np.float32)
        diff_hand = float(np.max(np.abs(o_v2 - o_nat)))
        diff_dec_xla = float(np.max(np.abs(o_dec_xla - o_xla)))
        rel_v2_xla = float(np.linalg.norm(o_v2 - o_xla) / (np.linalg.norm(o_xla) + 1e-12))
        assert diff_hand == 0.0, f"Attention v2 vs Hand-FlashDecode diff={diff_hand}"
        assert diff_dec_xla == 0.0, f"Dec+XLA vs XLA diff={diff_dec_xla}"
        assert rel_v2_xla < 1e-2, f"Attention v2 vs XLA relL2={rel_v2_xla}"

        t_xla, t_xla_p95, _, _ = bench_stats_ms(xla_attn, (q_raw, k_std, v_std))
        t_nat, t_nat_p95, _, _ = bench_stats_ms(nat_fd, (q_raw, kv_raw))
        t_dec_xla, t_dec_p95, _, _ = bench_stats_ms(dec_plus_xla, (q_raw, c2, vh2, off2, loc2, val2, bp_kv), warmup=2, iters=10)
        t_v2, t_v2_p95, t_v2_min, t_v2_max = bench_stats_ms(att_v2, (q_raw, c2, vh2, off2, loc2, val2, bp_kv))

        eff_bw = raw_mb / t_v2
        est_phys_bw = hbm_mb / t_v2
        be_hand = math.ceil(t_enc / (t_nat - t_v2)) if t_nat > t_v2 else None
        be_xla = math.ceil(t_enc / (t_xla - t_v2)) if t_xla > t_v2 else None
        be_hand_s = f"{be_hand}" if be_hand is not None else "N/A"
        be_xla_s = f"{be_xla}" if be_xla is not None else "N/A"

        print(
            f"  Online KV v2 Encode : P50={t_enc:6.2f}ms (P95={t_enc_p95:6.2f}ms) | {raw_mb/t_enc:5.1f} GB/s | "
            f"HBM={hbm_mb:.1f} MB ({100*hbm_mb/raw_mb:.2f}%) | EXACT=True",
            flush=True,
        )
        print(
            f"  4-Path Attention P50: XLA={t_xla:6.3f}ms(P95={t_xla_p95:6.3f}) | Hand-FD={t_nat:6.3f}ms(P95={t_nat_p95:6.3f}) | "
            f"Dec+XLA={t_dec_xla:6.3f}ms(P95={t_dec_p95:6.3f}) | LanePack-v2={t_v2:6.3f}ms(P95={t_v2_p95:6.3f}, [{t_v2_min:.3f},{t_v2_max:.3f}])",
            flush=True,
        )
        print(
            f"  Speedup & Break-even: vs XLA={t_xla/t_v2:.2f}x | vs Hand-FD={t_nat/t_v2:.3f}x | vs Dec+XLA={t_dec_xla/t_v2:.2f}x | "
            f"EffBW={eff_bw:5.1f} GB/s (Est.Phys={est_phys_bw:5.1f} GB/s) | "
            f"Break-even steps: vs Hand-FD={be_hand_s}, vs XLA={be_xla_s} | "
            f"max|v2-Hand|={diff_hand:.1e}, max|DecXLA-XLA|={diff_dec_xla:.1e}, relL2(v2,XLA)={rel_v2_xla:.2e}",
            flush=True,
        )
        del kv_raw, q_raw, k_std, v_std, c2, vh2, off2, loc2, val2, cnt2


def run_d512(dev0, rng) -> None:
    n_tasks_tc, subs_per_chunk, n_chunks = 8, 4, 64  # P = 32,768
    P_ctx = n_chunks * subs_per_chunk * 128
    raw_mb = 2 * n_tasks_tc * n_chunks * (subs_per_chunk * 2 * 512) * 128 * 2 / 1e6
    scale = 1.0 / math.sqrt(512.0)
    print(f"\n=== Synthetic Global D=512 (Single-Chip 2-TC | 16 KV heads, 16 Q/head, subs_per_chunk=4) | P={P_ctx:,} | Raw KV={raw_mb:.1f} MB ===", flush=True)

    kv_raw, b_exp = make_kv_pair(rng, (2, n_tasks_tc, n_chunks, subs_per_chunk * 2 * 512, 128), device=dev0)
    q_raw = jax.device_put(jnp.asarray(rng.standard_normal((2, n_tasks_tc, 16, 512), dtype=np.float32) * 0.5, dtype=jnp.bfloat16), dev0)
    kv_5d = kv_raw.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 2, 4, 128, 128)
    k_std = jax.device_put(kv_5d[:, :, :, :, 0].transpose(0, 1, 2, 3, 6, 4, 5).reshape(2, n_tasks_tc, P_ctx, 512), dev0)
    v_std = jax.device_put(kv_5d[:, :, :, :, 1].transpose(0, 1, 2, 3, 5, 4, 6).reshape(2, n_tasks_tc, P_ctx, 512), dev0)
    del kv_5d

    max_ovf = 1024
    bp_kv = jax.device_put(lp.pack_kv_base_exps(b_exp, b_exp), dev0)
    enc_v2 = jax.jit(lambda x, bp: lp.build_vechash_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf)(x, bp_kv=bp))
    dec_v2 = jax.jit(lambda c, vh, off, loc, val, bp: lp.build_vechash_kv_v2_decompressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf)(c, vh, off, loc, val, bp_kv=bp))
    att_v2 = jax.jit(lambda q, c, vh, off, loc, val, bp: lp.build_lanepack_flash_decode_v2_d512(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf, scale=scale)(q, c, vh, off, loc, val, bp_kv=bp))
    nat_fd = jax.jit(build_native_flash_decode_d512(n_tasks_tc, n_chunks, subs_per_chunk, scale))

    @jax.jit
    def xla_attn(q, k, v):
        s = jnp.einsum("ctqd,ctpd->ctqp", q.astype(jnp.float32), k.astype(jnp.float32)) * scale
        p = jax.nn.softmax(s, axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("ctqp,ctpd->ctqd", p.astype(jnp.float32), v.astype(jnp.float32)).astype(jnp.bfloat16)

    @jax.jit
    def dec_plus_xla(q, c, vh, off, loc, val, bp):
        kv_d = dec_v2(c, vh, off, loc, val, bp)
        kv5 = kv_d.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 2, 4, 128, 128)
        k_d = kv5[:, :, :, :, 0].transpose(0, 1, 2, 3, 6, 4, 5).reshape(2, n_tasks_tc, P_ctx, 512)
        v_d = kv5[:, :, :, :, 1].transpose(0, 1, 2, 3, 5, 4, 6).reshape(2, n_tasks_tc, P_ctx, 512)
        return xla_attn(q, k_d, v_d)

    t_enc, t_enc_p95, _, _ = bench_stats_ms(enc_v2, (kv_raw, bp_kv), warmup=2, iters=10)
    c2, vh2, off2, loc2, val2, cnt2 = enc_v2(kv_raw, bp_kv)
    assert int(np.asarray(cnt2)[..., 1].max()) == 0
    hbm_mb = (c2.nbytes + vh2.nbytes + off2.nbytes + loc2.nbytes + val2.nbytes) / 1e6

    o_xla = np.asarray(xla_attn(q_raw, k_std, v_std), dtype=np.float32)
    o_dec_xla = np.asarray(dec_plus_xla(q_raw, c2, vh2, off2, loc2, val2, bp_kv), dtype=np.float32)
    o_v2 = np.asarray(att_v2(q_raw, c2, vh2, off2, loc2, val2, bp_kv), dtype=np.float32)
    o_nat = np.asarray(nat_fd(q_raw, kv_raw), dtype=np.float32)
    diff_hand = float(np.max(np.abs(o_v2 - o_nat)))
    diff_dec_xla = float(np.max(np.abs(o_dec_xla - o_xla)))
    rel_v2_xla = float(np.linalg.norm(o_v2 - o_xla) / (np.linalg.norm(o_xla) + 1e-12))
    assert diff_hand == 0.0, f"D=512 v2 diff={diff_hand}"
    assert diff_dec_xla == 0.0, f"D=512 Dec+XLA vs XLA diff={diff_dec_xla}"
    assert rel_v2_xla < 1e-2, f"D=512 v2 vs XLA relL2={rel_v2_xla}"

    t_xla, t_xla_p95, _, _ = bench_stats_ms(xla_attn, (q_raw, k_std, v_std))
    t_nat, t_nat_p95, _, _ = bench_stats_ms(nat_fd, (q_raw, kv_raw))
    t_dec_xla, t_dec_p95, _, _ = bench_stats_ms(dec_plus_xla, (q_raw, c2, vh2, off2, loc2, val2, bp_kv), warmup=2, iters=10)
    t_v2, t_v2_p95, t_v2_min, t_v2_max = bench_stats_ms(att_v2, (q_raw, c2, vh2, off2, loc2, val2, bp_kv))

    eff_bw = raw_mb / t_v2
    est_phys_bw = hbm_mb / t_v2
    be_hand = math.ceil(t_enc / (t_nat - t_v2)) if t_nat > t_v2 else None
    be_xla = math.ceil(t_enc / (t_xla - t_v2)) if t_xla > t_v2 else None
    be_hand_s = f"{be_hand}" if be_hand is not None else "N/A"
    be_xla_s = f"{be_xla}" if be_xla is not None else "N/A"

    print(
        f"  Online KV v2 Encode : P50={t_enc:6.2f}ms (P95={t_enc_p95:6.2f}ms) | {raw_mb/t_enc:5.1f} GB/s | "
        f"HBM={hbm_mb:.1f} MB ({100*hbm_mb/raw_mb:.2f}%)",
        flush=True,
    )
    print(
        f"  4-Path Attention P50: XLA={t_xla:6.3f}ms(P95={t_xla_p95:6.3f}) | Hand-FD={t_nat:6.3f}ms(P95={t_nat_p95:6.3f}) | "
        f"Dec+XLA={t_dec_xla:6.3f}ms(P95={t_dec_p95:6.3f}) | LanePack-v2={t_v2:6.3f}ms(P95={t_v2_p95:6.3f}, [{t_v2_min:.3f},{t_v2_max:.3f}])",
        flush=True,
    )
    print(
        f"  Speedup & Break-even: vs XLA={t_xla/t_v2:.2f}x | vs Hand-FD={t_nat/t_v2:.3f}x | vs Dec+XLA={t_dec_xla/t_v2:.2f}x | "
        f"EffBW={eff_bw:5.1f} GB/s (Est.Phys={est_phys_bw:5.1f} GB/s) | "
        f"Break-even steps: vs Hand-FD={be_hand_s}, vs XLA={be_xla_s} | "
        f"max|v2-Hand|={diff_hand:.1e}, max|DecXLA-XLA|={diff_dec_xla:.1e}, relL2(v2,XLA)={rel_v2_xla:.2e}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", nargs="+", type=int, default=[8192, 16384, 32768])
    args = ap.parse_args()
    print(
        f"LanePack-KV & Attention v2 4-Path Benchmark (Single-Chip 2-TC Megacore | Synthetic KV) | "
        f"{env_summary()} | active_device={jax.devices()[0]} (visible={len(jax.devices())})",
        flush=True,
    )
    dev0 = jax.devices()[0]
    run_d128(dev0, np.random.default_rng(1204), args.contexts)
    run_d512(dev0, np.random.default_rng(12512))


if __name__ == "__main__":
    main()
