"""LanePack-KV & LanePack-Attention: 100% On-TPU Online Lossless BF16 KV Cache & Dual-MXU FlashDecode.

Provides:
  - `pack_kv_base_exps`:              Packs dynamic K/V base exponents into a `(128,)` `uint32` SMEM vector (zero JIT recompilation across layers).
  - `build_online_kv_compressor`:     Zero-CPU ascending-VREG 4x-unrolled `LanePack-F12` v1 online KV compressor.
  - `build_online_kv_decompressor`:   Bit-exact streaming v1 KV decompressor.
  - `build_lanepack_flash_decode`:    Dual-MXU 512-token ping-pong `LanePack-Attention` v1 for `D = 128`.
  - `build_lanepack_flash_decode_d512`: Dual-MXU 128-token ping-pong `LanePack-Attention` v1 for `D = 512`.
  - `build_vechash_kv_v2_compressor`: Zero-scalar-stall 2-slot `VecHash` + 28-op `F12 v2` online KV compressor (`~192 GB/s`).
  - `build_vechash_kv_v2_decompressor`: Bit-exact streaming v2 KV decompressor.
  - `build_lanepack_flash_decode_v2`: Dual-MXU `LanePack-Attention` v2 (`D = 128`, in-register `VecHash` + `F12 v2`).
  - `build_lanepack_flash_decode_v2_d512`: Dual-MXU `LanePack-Attention` v2 (`D = 512`, optional `return_lse=True`).
  - `SafeCompressedKVv2`, `compress_kv_v2_safe`, `decompress_kv_v2_safe`, `flash_decode_v2_safe`:
    Deterministic lossless wrappers with automatic enlarged-buffer retry and raw BF16 fallback on overflow.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp


def pack_kv_base_exps(base_exp_k, base_exp_v) -> jax.Array:
    """Pack scalar K and V base exponents (Python `int` or traced JAX scalar) into a `(128,)` `uint32` vector."""
    ek = jnp.asarray(base_exp_k, dtype=jnp.uint32)
    ev = jnp.asarray(base_exp_v, dtype=jnp.uint32)
    bp_k = (ek << jnp.uint32(23)) | (ek << jnp.uint32(7))
    bp_v = (ev << jnp.uint32(23)) | (ev << jnp.uint32(7))
    return jnp.zeros((128,), dtype=jnp.uint32).at[0].set(bp_k).at[1].set(bp_v)


def _resolve_bp_kv(default_bk, default_bv, base_exp_k, base_exp_v, bp_kv) -> jax.Array:
    if bp_kv is not None:
        return jnp.asarray(bp_kv, dtype=jnp.uint32)
    ek = default_bk if base_exp_k is None else base_exp_k
    ev = default_bv if base_exp_v is None else base_exp_v
    if ek is None or ev is None:
        raise ValueError("Provide `(base_exp_k, base_exp_v)` either at build time, at call time, or via `bp_kv`.")
    return pack_kv_base_exps(ek, ev)


def build_online_kv_compressor(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_out_task: int = 2048,
):
    """Build a 100% on-TPU zero-CPU Megacore 2-TC online `LanePack-KV` compressor.

    Input shape: `[2, n_tasks_tc, n_chunks, subs_per_chunk * 2 * 512, 128]` bfloat16,
    where each sub-block stores alternating K (pre-transposed panels) and V `[512, 128]` slices.
    Emits ascending-VREG 4x-unrolled hazard-free outlier metadata `(off_s, loc_s, val_s, cnt_s)`.
    `cnt_s[..., 0]` holds the true uncapped outlier count; `cnt_s[..., 4]` is `1` if any overflow occurred.
    `base_exp_k`/`base_exp_v` may be omitted here and passed dynamically at call time with zero JIT recompilation.
    """
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    raw_rows = n_kv_subs * 512
    comp_rows = n_kv_subs * 192
    total_subs = n_chunks * n_kv_subs
    total_subs_pad = ((total_subs + 127) // 128) * 128
    max_out_pad = ((max_out_task + 127) // 128) * 128

    def run(kv_raw, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=(
                pltpu.HBM((2, n_tasks_tc, n_chunks, comp_rows, 128), jnp.uint32),
                pltpu.HBM((2, n_tasks_tc, 3, total_subs_pad), jnp.int32),
                pltpu.HBM((2, n_tasks_tc, 1, max_out_pad), jnp.int32),
                pltpu.HBM((2, n_tasks_tc, 1, max_out_pad), jnp.uint32),
                pltpu.HBM((2, n_tasks_tc, 1, 128), jnp.int32),
            ),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, raw_rows, 128), jnp.bfloat16),
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((3, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.uint32),
                pltpu.SMEM((128,), jnp.int32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((256,), jnp.int32),
                pltpu.SMEM((256,), jnp.uint32),
                pltpu.SMEM((128,), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((4,)),
            ),
            name=f"lanepack_kv_enc_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            raw_ref, bp_ref, comp_ref, off_ref, loc_ref, val_ref, cnt_ref,
            in_buf, out_buf, bp_s, off_s, loc_s, val_s, ul_s, uv_s, dl_s, dv_s, cnt_s,
            s_in, s_out, s_m,
        ):
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            m_lo, s_lo = jnp.uint32(0x007F007F), jnp.uint32(0x00800080)
            m_hi, s_hi = jnp.uint32(0x7F007F00), jnp.uint32(0x80008000)
            n0, n1 = jnp.uint32(0x000F000F), jnp.uint32(0x00F000F0)
            n2, n3 = jnp.uint32(0x0F000F00), jnp.uint32(0xF000F000)
            u8, u7, u3, u1, u5 = jnp.uint32(8), jnp.uint32(7), jnp.uint32(3), jnp.uint32(1), jnp.uint32(5)
            e_mask, guard, bad_mask = jnp.uint32(0x7F807F80), jnp.uint32(0x80008000), jnp.uint32(0xF800F800)
            zero_u32, zero_i32 = jnp.uint32(0), jnp.int32(0)
            max_out_i32 = jnp.int32(max_out_pad)
            idx_8192 = (jax.lax.broadcasted_iota(jnp.int32, (64, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (64, 128), 1)
            c_8192 = jnp.int32(8192)

            def encode_512_sub(sl, sub_local, sub_global, bp_val):
                r_in_base = sub_local * 512
                r_out_base = sub_local * 192
                cnt_s[1] = zero_i32
                cnt_s[2] = zero_i32
                cnt_s[3] = jnp.int32(-1)

                for p in range(4):
                    w_p = pltpu.bitcast(in_buf[sl, pl.ds(r_in_base + p * 128, 128), :], jnp.uint32)
                    w0, w1, w2, w3 = w_p[0:16, :], w_p[16:32, :], w_p[32:48, :], w_p[48:64, :]
                    a0 = ((w0 & m_lo) | ((w0 >> u8) & s_lo)) | (((w1 << u8) & m_hi) | (w1 & s_hi))
                    a1 = ((w2 & m_lo) | ((w2 >> u8) & s_lo)) | (((w3 << u8) & m_hi) | (w3 & s_hi))
                    d0, d1, d2, d3 = w0 - bp_val, w1 - bp_val, w2 - bp_val, w3 - bp_val
                    bb = (((d0 >> u7) & n0) | ((d1 >> u3) & n1)) | (((d2 << u1) & n2) | ((d3 << u5) & n3))
                    out_buf[sl, pl.ds(r_out_base + p * 48 + 0, 16), :] = a0
                    out_buf[sl, pl.ds(r_out_base + p * 48 + 16, 16), :] = a1
                    out_buf[sl, pl.ds(r_out_base + p * 48 + 32, 16), :] = bb

                    bad = ((((w_p & e_mask) | guard) - bp_val) ^ guard) & bad_mask
                    first = jnp.min(jnp.where(bad != zero_u32, idx_8192, c_8192))
                    @pl.when(first < c_8192)
                    def _():
                        w_i32 = w_p.astype(jnp.int32)
                        p_vr_base = jnp.int32(p * 8)
                        def cond_fn(st): return st[1] < c_8192
                        def body_fn(st):
                            b_cur, ll = st
                            val = jnp.sum(jnp.where(idx_8192 == ll, w_i32, zero_i32)).astype(jnp.uint32)
                            vr = p_vr_base + (ll >> jnp.int32(10))
                            full_loc = (vr << jnp.int32(10)) | (ll & jnp.int32(1023))
                            is_new_vr = vr != cnt_s[3]
                            @pl.when(is_new_vr)
                            def _():
                                nu = cnt_s[1]
                                @pl.when(nu < jnp.int32(128))
                                def _():
                                    ul_s[nu] = full_loc
                                    uv_s[nu] = val
                                    cnt_s[1] = nu + jnp.int32(1)
                                @pl.when(nu >= jnp.int32(128))
                                def _():
                                    cnt_s[4] = jnp.int32(1)
                                cnt_s[3] = vr
                            @pl.when(~is_new_vr)
                            def _():
                                nd = cnt_s[2]
                                @pl.when(nd < jnp.int32(256))
                                def _():
                                    dl_s[nd] = full_loc
                                    dv_s[nd] = val
                                    cnt_s[2] = nd + jnp.int32(1)
                                @pl.when(nd >= jnp.int32(256))
                                def _():
                                    cnt_s[4] = jnp.int32(1)
                            b_nxt = jnp.where(idx_8192 == ll, zero_u32, b_cur)
                            return (b_nxt, jnp.min(jnp.where(b_nxt != zero_u32, idx_8192, c_8192)))
                        jax.lax.while_loop(cond_fn, body_fn, (bad, first))

                cur, nu, nd = cnt_s[0], cnt_s[1], cnt_s[2]
                p0_c = jnp.minimum(cur, max_out_i32)
                u_end_c = jnp.minimum(cur + nu, max_out_i32)
                nu4_c = ((u_end_c - p0_c) >> jnp.int32(2)) << jnp.int32(2)
                off_s[0, sub_global] = p0_c
                off_s[1, sub_global] = p0_c + nu4_c
                @pl.loop(0, nu)
                def _(k):
                    idx_o = cur + k
                    @pl.when(idx_o < max_out_i32)
                    def _():
                        loc_s[idx_o] = ul_s[k]; val_s[idx_o] = uv_s[k]
                cur2 = cur + nu
                @pl.loop(0, nd)
                def _(k):
                    idx_o = cur2 + k
                    @pl.when(idx_o < max_out_i32)
                    def _():
                        loc_s[idx_o] = dl_s[k]; val_s[idx_o] = dv_s[k]
                end_p = cur2 + nd
                off_s[2, sub_global] = jnp.minimum(end_p, max_out_i32)
                @pl.when(end_p > max_out_i32)
                def _():
                    cnt_s[4] = jnp.int32(1)
                cnt_s[0] = end_p

            @pl.loop(0, n_tasks_tc)
            def _(ti):
                cnt_s[0] = zero_i32
                cnt_s[4] = zero_i32
                def dma_in(ci, sl): return pltpu.make_async_copy(raw_ref.at[core, ti, ci], in_buf.at[sl], s_in.at[sl])
                def dma_out(ci, sl): return pltpu.make_async_copy(out_buf.at[sl], comp_ref.at[core, ti, ci], s_out.at[sl])
                dma_in(0, 0).start()
                @pl.loop(0, n_chunks)
                def _(ci):
                    sl = ci % 2
                    dma_in(ci, sl).wait()
                    @pl.when(ci + 1 < n_chunks)
                    def _(): dma_in(ci + 1, 1 - sl).start()
                    @pl.when(ci >= 2)
                    def _(): dma_out(ci - 2, sl).wait()
                    for sb in range(subs_per_chunk):
                        encode_512_sub(sl, 2 * sb + 0, ci * n_kv_subs + 2 * sb + 0, bp_k)
                        encode_512_sub(sl, 2 * sb + 1, ci * n_kv_subs + 2 * sb + 1, bp_v)
                    dma_out(ci, sl).start()
                @pl.when(n_chunks >= 2)
                def _(): dma_out(n_chunks - 2, (n_chunks - 2) % 2).wait()
                dma_out(n_chunks - 1, (n_chunks - 1) % 2).wait()

                dm0 = pltpu.make_async_copy(off_s, off_ref.at[core, ti], s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_s, loc_ref.at[core, ti, 0], s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_s, val_ref.at[core, ti, 0], s_m.at[2]); dm2.start()
                dm3 = pltpu.make_async_copy(cnt_s, cnt_ref.at[core, ti, 0], s_m.at[3]); dm3.start()
                dm0.wait(); dm1.wait(); dm2.wait(); dm3.wait()

        return kernel(kv_raw, bp_vec)
    return run


def build_online_kv_decompressor(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_out_task: int = 2048,
):
    """Build a bit-exact Megacore 2-TC streaming `LanePack-KV` decompressor."""
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    raw_rows = n_kv_subs * 512
    comp_rows = n_kv_subs * 192
    total_subs_pad = ((n_chunks * n_kv_subs + 127) // 128) * 128
    max_out_pad = ((max_out_task + 127) // 128) * 128

    def run(kv_comp, off_meta, out_loc, out_val, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=pltpu.HBM((2, n_tasks_tc, n_chunks, raw_rows, 128), jnp.bfloat16),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((2, raw_rows // 2, 128), jnp.uint32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((3, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ),
            name=f"lanepack_kv_dec_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(c_ref, off_ref, loc_ref, val_ref, bp_ref, w_ref, in_buf, out_buf, bp_s, off_s, loc_s, val_s, s_in, s_out, s_m):
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            m_mask, s_mask, e_mask = jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            u8, u7, u3, u1, u5 = jnp.uint32(8), jnp.uint32(7), jnp.uint32(3), jnp.uint32(1), jnp.uint32(5)
            max_out_i32 = jnp.int32(max_out_pad)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)

            def unpack_and_patch(sl, sub_local, sub_global, bp_val):
                ri0, ro0 = sub_local * 192, sub_local * 256
                for p in range(4):
                    a0 = in_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = in_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = in_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    out_buf[sl, pl.ds(ro0 + p * 64 + 0, 16), :] = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_val)
                    out_buf[sl, pl.ds(ro0 + p * 64 + 16, 16), :] = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_val)
                    out_buf[sl, pl.ds(ro0 + p * 64 + 32, 16), :] = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_val)
                    out_buf[sl, pl.ds(ro0 + p * 64 + 48, 16), :] = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_val)
                p0 = jnp.minimum(off_s[0, sub_global], max_out_i32)
                p_end = jnp.minimum(off_s[2, sub_global], max_out_i32)
                @pl.loop(p0, p_end)
                def _(p):
                    loc = loc_s[p]
                    vr = ro0 + ((loc >> jnp.int32(10)) << jnp.int32(3))
                    sv = loc & jnp.int32(1023)
                    out_buf[sl, pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val_s[p], out_buf[sl, pl.ds(vr, 8), :])

            @pl.loop(0, n_tasks_tc)
            def _(ti):
                dm0 = pltpu.make_async_copy(off_ref.at[core, ti], off_s, s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_ref.at[core, ti, 0], loc_s, s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_ref.at[core, ti, 0], val_s, s_m.at[2]); dm2.start()
                def dma_in(ci, sl): return pltpu.make_async_copy(c_ref.at[core, ti, ci], in_buf.at[sl], s_in.at[sl])
                def dma_out(ci, sl): return pltpu.make_async_copy(out_buf.at[sl].bitcast(jnp.bfloat16), w_ref.at[core, ti, ci], s_out.at[sl])
                dma_in(0, 0).start()
                dm0.wait(); dm1.wait(); dm2.wait()
                @pl.loop(0, n_chunks)
                def _(ci):
                    sl = ci % 2
                    dma_in(ci, sl).wait()
                    @pl.when(ci + 1 < n_chunks)
                    def _(): dma_in(ci + 1, 1 - sl).start()
                    @pl.when(ci >= 2)
                    def _(): dma_out(ci - 2, sl).wait()
                    for sb in range(subs_per_chunk):
                        unpack_and_patch(sl, 2 * sb + 0, ci * n_kv_subs + 2 * sb + 0, bp_k)
                        unpack_and_patch(sl, 2 * sb + 1, ci * n_kv_subs + 2 * sb + 1, bp_v)
                    dma_out(ci, sl).start()
                @pl.when(n_chunks >= 2)
                def _(): dma_out(n_chunks - 2, (n_chunks - 2) % 2).wait()
                dma_out(n_chunks - 1, (n_chunks - 1) % 2).wait()

        return kernel(kv_comp, off_meta, out_loc, out_val, bp_vec)
    return run


def build_lanepack_flash_decode(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_out_task: int = 2048,
    scale: float = 1.0,
):
    """Megacore 2-TC Dual-MXU 512-Token Ping-Pong `LanePack-Attention` (`D = 128`)."""
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    comp_rows = n_kv_subs * 192
    total_subs_pad = ((n_chunks * n_kv_subs + 127) // 128) * 128
    max_out_pad = ((max_out_task + 127) // 128) * 128
    scale_log2e = jnp.float32(scale * 1.4426950408889634)

    def run(q_hbm, kv_comp, off_meta, out_loc, out_val, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=pltpu.HBM((2, n_tasks_tc, 16, 128), jnp.bfloat16),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, 16, 128), jnp.bfloat16),
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((2, 16, 128), jnp.bfloat16),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((3, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ),
            name=f"lanepack_flash_d128_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            q_ref, c_ref, off_ref, loc_ref, val_ref, bp_ref, out_ref,
            q_buf, c_buf, stage_k, stage_v, o_buf, bp_s, off_s, loc_s, val_s,
            s_kv, s_q, s_o, s_m,
        ):
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            m_mask, s_mask, e_mask = jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            u8, u7, u3, u1, u5 = jnp.uint32(8), jnp.uint32(7), jnp.uint32(3), jnp.uint32(1), jnp.uint32(5)
            zero_i32, max_out_i32 = jnp.int32(0), jnp.int32(max_out_pad)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
            total_steps = n_tasks_tc * n_chunks

            def dma_c(step, sl): return pltpu.make_async_copy(c_ref.at[core, step // n_chunks, step % n_chunks], c_buf.at[sl], s_kv.at[sl])
            def dma_q(ti, qsl): return pltpu.make_async_copy(q_ref.at[core, ti], q_buf.at[qsl], s_q.at[qsl])
            def dma_o(ti, osl): return pltpu.make_async_copy(o_buf.at[osl], out_ref.at[core, ti], s_o.at[osl])

            def unpack_sub(sl, sub_local, bp_val, dst_ref):
                ri0 = sub_local * 192
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    dst_ref[pl.ds(p * 64 + 0, 16), :] = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_val)
                    dst_ref[pl.ds(p * 64 + 16, 16), :] = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_val)
                    dst_ref[pl.ds(p * 64 + 32, 16), :] = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_val)
                    dst_ref[pl.ds(p * 64 + 48, 16), :] = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_val)

            def patch_sub_u4(sub_global, dst_ref):
                p0 = jnp.minimum(off_s[0, sub_global], max_out_i32)
                p_u4_raw = jnp.minimum(off_s[1, sub_global], max_out_i32)
                p_u4 = p0 + ((jnp.maximum(p_u4_raw - p0, zero_i32) >> jnp.int32(2)) << jnp.int32(2))
                p_end = jnp.minimum(off_s[2, sub_global], max_out_i32)
                @pl.loop(p0, p_u4, step=4)
                def _(p):
                    l0, l1, l2, l3 = loc_s[p], loc_s[p + 1], loc_s[p + 2], loc_s[p + 3]
                    v0, v1, v2, v3 = (l0 >> 10) << 3, (l1 >> 10) << 3, (l2 >> 10) << 3, (l3 >> 10) << 3
                    s0, s1, s2, s3 = l0 & 1023, l1 & 1023, l2 & 1023, l3 & 1023
                    e0, e1, e2, e3 = val_s[p], val_s[p + 1], val_s[p + 2], val_s[p + 3]
                    c0, c1 = dst_ref[pl.ds(v0, 8), :], dst_ref[pl.ds(v1, 8), :]
                    c2, c3 = dst_ref[pl.ds(v2, 8), :], dst_ref[pl.ds(v3, 8), :]
                    dst_ref[pl.ds(v0, 8), :] = jnp.where(idx_iota == s0, e0, c0)
                    dst_ref[pl.ds(v1, 8), :] = jnp.where(idx_iota == s1, e1, c1)
                    dst_ref[pl.ds(v2, 8), :] = jnp.where(idx_iota == s2, e2, c2)
                    dst_ref[pl.ds(v3, 8), :] = jnp.where(idx_iota == s3, e3, c3)
                @pl.loop(p_u4, p_end)
                def _(p):
                    loc = loc_s[p]; vr = (loc >> jnp.int32(10)) << jnp.int32(3); sv = loc & jnp.int32(1023)
                    dst_ref[pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val_s[p], dst_ref[pl.ds(vr, 8), :])

            def overlap_qk_and_unpack_v(sl, v_local, q_reg):
                ri0, s_out = v_local * 192, []
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    w0 = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_v)
                    w1 = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_v)
                    s_out.append(
                        jnp.dot(q_reg, pltpu.bitcast(stage_k[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT) * scale_log2e
                    )
                    w2 = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_v)
                    w3 = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_v)
                    stage_v[pl.ds(p * 64 + 0, 16), :] = w0; stage_v[pl.ds(p * 64 + 16, 16), :] = w1
                    stage_v[pl.ds(p * 64 + 32, 16), :] = w2; stage_v[pl.ds(p * 64 + 48, 16), :] = w3
                return s_out[0], s_out[1], s_out[2], s_out[3]

            def overlap_pv_and_unpack_k(sl, k_local, ps):
                ri0 = k_local * 192
                pv_acc = jnp.zeros((16, 128), dtype=jnp.float32)
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    w0 = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_k)
                    w1 = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_k)
                    pv_acc = pv_acc + jnp.dot(
                        ps[p], pltpu.bitcast(stage_v[pl.ds(p * 64, 64), :], jnp.bfloat16),
                        preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                    )
                    w2 = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_k)
                    w3 = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_k)
                    stage_k[pl.ds(p * 64 + 0, 16), :] = w0; stage_k[pl.ds(p * 64 + 16, 16), :] = w1
                    stage_k[pl.ds(p * 64 + 32, 16), :] = w2; stage_k[pl.ds(p * 64 + 48, 16), :] = w3
                return pv_acc

            dma_c(0, 0).start(); dma_q(0, 0).start()
            @pl.loop(0, n_tasks_tc)
            def _(ti):
                qsl = ti % 2
                dm0 = pltpu.make_async_copy(off_ref.at[core, ti], off_s, s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_ref.at[core, ti, 0], loc_s, s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_ref.at[core, ti, 0], val_s, s_m.at[2]); dm2.start()
                dma_q(ti, qsl).wait()
                @pl.when(ti + 1 < n_tasks_tc)
                def _(): dma_q(ti + 1, 1 - qsl).start()
                q_reg = q_buf[qsl]
                dm0.wait(); dm1.wait(); dm2.wait()

                m_init = jnp.full((16, 128), -1e30, dtype=jnp.float32)
                l_init = jnp.zeros((16, 128), dtype=jnp.float32)
                a_init = jnp.zeros((16, 128), dtype=jnp.float32)

                def chunk_body(ci, state):
                    m_i, l_i, acc = state
                    step = ti * n_chunks + ci
                    sl = step % 2
                    dma_c(step, sl).wait()
                    @pl.when(step + 1 < total_steps)
                    def _(): dma_c(step + 1, 1 - sl).start()

                    sg_base = ci * n_kv_subs
                    unpack_sub(sl, 0, bp_k, stage_k)
                    patch_sub_u4(sg_base + 0, stage_k)

                    for sb in range(subs_per_chunk):
                        s0, s1, s2, s3 = overlap_qk_and_unpack_v(sl, 2 * sb + 1, q_reg)
                        patch_sub_u4(sg_base + 2 * sb + 1, stage_v)
                        m_blk = jnp.maximum(jnp.maximum(s0, s1), jnp.maximum(s2, s3))
                        m_row = jnp.broadcast_to(jnp.max(m_blk, axis=-1, keepdims=True), (16, 128))
                        m_new = jnp.maximum(m_i, m_row)
                        p0, p1 = jnp.exp2(s0 - m_new), jnp.exp2(s1 - m_new)
                        p2, p3 = jnp.exp2(s2 - m_new), jnp.exp2(s3 - m_new)
                        alpha = jnp.exp2(m_i - m_new)
                        l_i = l_i * alpha + jnp.broadcast_to(jnp.sum((p0 + p1) + (p2 + p3), axis=-1, keepdims=True), (16, 128))
                        ps = (p0.astype(jnp.bfloat16), p1.astype(jnp.bfloat16), p2.astype(jnp.bfloat16), p3.astype(jnp.bfloat16))
                        if sb + 1 < subs_per_chunk:
                            pv = overlap_pv_and_unpack_k(sl, 2 * (sb + 1) + 0, ps)
                            patch_sub_u4(sg_base + 2 * (sb + 1) + 0, stage_k)
                        else:
                            pv = (
                                jnp.dot(ps[0], pltpu.bitcast(stage_v[pl.ds(0, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                                + jnp.dot(ps[1], pltpu.bitcast(stage_v[pl.ds(64, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                                + jnp.dot(ps[2], pltpu.bitcast(stage_v[pl.ds(128, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                                + jnp.dot(ps[3], pltpu.bitcast(stage_v[pl.ds(192, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                            )
                        acc = acc * alpha + pv
                        m_i = m_new
                    return (m_i, l_i, acc)

                _, l_f, acc_f = jax.lax.fori_loop(0, n_chunks, chunk_body, (m_init, l_init, a_init))
                osl = ti % 2
                @pl.when(ti >= 2)
                def _(): dma_o(ti - 2, osl).wait()
                o_buf[osl] = (acc_f / l_f).astype(jnp.bfloat16)
                dma_o(ti, osl).start()

            @pl.when(n_tasks_tc >= 2)
            def _(): dma_o(n_tasks_tc - 2, (n_tasks_tc - 2) % 2).wait()
            dma_o(n_tasks_tc - 1, (n_tasks_tc - 1) % 2).wait()

        return kernel(q_hbm, kv_comp, off_meta, out_loc, out_val, bp_vec)
    return run


def build_lanepack_flash_decode_d512(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_out_task: int = 2048,
    scale: float = 1.0,
):
    """Megacore 2-TC Dual-MXU 128-Token Ping-Pong `LanePack-Attention` for Global `D = 512`."""
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    comp_rows = n_kv_subs * 192
    total_subs_pad = ((n_chunks * n_kv_subs + 127) // 128) * 128
    max_out_pad = ((max_out_task + 127) // 128) * 128
    scale_log2e = jnp.float32(scale * 1.4426950408889634)

    def run(q_hbm, kv_comp, off_meta, out_loc, out_val, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=pltpu.HBM((2, n_tasks_tc, 16, 512), jnp.bfloat16),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, 16, 512), jnp.bfloat16),
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((2, 16, 512), jnp.bfloat16),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((3, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.int32),
                pltpu.SMEM((max_out_pad,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ),
            name=f"lanepack_flash_d512_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            q_ref, c_ref, off_ref, loc_ref, val_ref, bp_ref, out_ref,
            q_buf, c_buf, stage_k, stage_v, o_buf, bp_s, off_s, loc_s, val_s,
            s_kv, s_q, s_o, s_m,
        ):
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            m_mask, s_mask, e_mask = jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            u8, u7, u3, u1, u5 = jnp.uint32(8), jnp.uint32(7), jnp.uint32(3), jnp.uint32(1), jnp.uint32(5)
            zero_i32, max_out_i32 = jnp.int32(0), jnp.int32(max_out_pad)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
            total_steps = n_tasks_tc * n_chunks

            def dma_c(step, sl): return pltpu.make_async_copy(c_ref.at[core, step // n_chunks, step % n_chunks], c_buf.at[sl], s_kv.at[sl])
            def dma_q(ti, qsl): return pltpu.make_async_copy(q_ref.at[core, ti], q_buf.at[qsl], s_q.at[qsl])
            def dma_o(ti, osl): return pltpu.make_async_copy(o_buf.at[osl], out_ref.at[core, ti], s_o.at[osl])

            def unpack_sub(sl, sub_local, bp_val, dst_ref):
                ri0 = sub_local * 192
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    dst_ref[pl.ds(p * 64 + 0, 16), :] = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_val)
                    dst_ref[pl.ds(p * 64 + 16, 16), :] = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_val)
                    dst_ref[pl.ds(p * 64 + 32, 16), :] = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_val)
                    dst_ref[pl.ds(p * 64 + 48, 16), :] = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_val)

            def patch_sub_u4(sub_global, dst_ref):
                p0 = jnp.minimum(off_s[0, sub_global], max_out_i32)
                p_u4_raw = jnp.minimum(off_s[1, sub_global], max_out_i32)
                p_u4 = p0 + ((jnp.maximum(p_u4_raw - p0, zero_i32) >> jnp.int32(2)) << jnp.int32(2))
                p_end = jnp.minimum(off_s[2, sub_global], max_out_i32)
                @pl.loop(p0, p_u4, step=4)
                def _(p):
                    l0, l1, l2, l3 = loc_s[p], loc_s[p + 1], loc_s[p + 2], loc_s[p + 3]
                    v0, v1, v2, v3 = (l0 >> 10) << 3, (l1 >> 10) << 3, (l2 >> 10) << 3, (l3 >> 10) << 3
                    s0, s1, s2, s3 = l0 & 1023, l1 & 1023, l2 & 1023, l3 & 1023
                    e0, e1, e2, e3 = val_s[p], val_s[p + 1], val_s[p + 2], val_s[p + 3]
                    c0, c1 = dst_ref[pl.ds(v0, 8), :], dst_ref[pl.ds(v1, 8), :]
                    c2, c3 = dst_ref[pl.ds(v2, 8), :], dst_ref[pl.ds(v3, 8), :]
                    dst_ref[pl.ds(v0, 8), :] = jnp.where(idx_iota == s0, e0, c0)
                    dst_ref[pl.ds(v1, 8), :] = jnp.where(idx_iota == s1, e1, c1)
                    dst_ref[pl.ds(v2, 8), :] = jnp.where(idx_iota == s2, e2, c2)
                    dst_ref[pl.ds(v3, 8), :] = jnp.where(idx_iota == s3, e3, c3)
                @pl.loop(p_u4, p_end)
                def _(p):
                    loc = loc_s[p]; vr = (loc >> jnp.int32(10)) << jnp.int32(3); sv = loc & jnp.int32(1023)
                    dst_ref[pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val_s[p], dst_ref[pl.ds(vr, 8), :])

            def overlap_qk_and_unpack_v(sl, v_local, qs):
                ri0 = v_local * 192
                s_acc = jnp.zeros((16, 128), dtype=jnp.float32)
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    w0 = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_v)
                    w1 = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_v)
                    s_acc = s_acc + jnp.dot(qs[p], pltpu.bitcast(stage_k[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                            preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                    w2 = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_v)
                    w3 = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_v)
                    stage_v[pl.ds(p * 64 + 0, 16), :] = w0; stage_v[pl.ds(p * 64 + 16, 16), :] = w1
                    stage_v[pl.ds(p * 64 + 32, 16), :] = w2; stage_v[pl.ds(p * 64 + 48, 16), :] = w3
                return s_acc * scale_log2e

            def overlap_pv_and_unpack_k(sl, k_local, p_bf, alpha, accs):
                ri0, out_a = k_local * 192, []
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    w0 = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_k)
                    w1 = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_k)
                    out_a.append(
                        accs[p] * alpha + jnp.dot(p_bf, pltpu.bitcast(stage_v[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                                  preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                    )
                    w2 = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_k)
                    w3 = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_k)
                    stage_k[pl.ds(p * 64 + 0, 16), :] = w0; stage_k[pl.ds(p * 64 + 16, 16), :] = w1
                    stage_k[pl.ds(p * 64 + 32, 16), :] = w2; stage_k[pl.ds(p * 64 + 48, 16), :] = w3
                return tuple(out_a)

            dma_c(0, 0).start(); dma_q(0, 0).start()
            @pl.loop(0, n_tasks_tc)
            def _(ti):
                qsl = ti % 2
                dm0 = pltpu.make_async_copy(off_ref.at[core, ti], off_s, s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_ref.at[core, ti, 0], loc_s, s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_ref.at[core, ti, 0], val_s, s_m.at[2]); dm2.start()
                dma_q(ti, qsl).wait()
                @pl.when(ti + 1 < n_tasks_tc)
                def _(): dma_q(ti + 1, 1 - qsl).start()
                qs = (q_buf[qsl, :, pl.ds(0, 128)], q_buf[qsl, :, pl.ds(128, 128)],
                      q_buf[qsl, :, pl.ds(256, 128)], q_buf[qsl, :, pl.ds(384, 128)])
                dm0.wait(); dm1.wait(); dm2.wait()

                m_init = jnp.full((16, 128), -1e30, dtype=jnp.float32)
                l_init = jnp.zeros((16, 128), dtype=jnp.float32)
                z = jnp.zeros((16, 128), dtype=jnp.float32)

                def chunk_body(ci, state):
                    m_i, l_i, a0, a1, a2, a3 = state
                    step = ti * n_chunks + ci
                    sl = step % 2
                    dma_c(step, sl).wait()
                    @pl.when(step + 1 < total_steps)
                    def _(): dma_c(step + 1, 1 - sl).start()

                    sg_base = ci * n_kv_subs
                    unpack_sub(sl, 0, bp_k, stage_k)
                    patch_sub_u4(sg_base + 0, stage_k)
                    accs = (a0, a1, a2, a3)

                    for sb in range(subs_per_chunk):
                        s = overlap_qk_and_unpack_v(sl, 2 * sb + 1, qs)
                        patch_sub_u4(sg_base + 2 * sb + 1, stage_v)
                        m_row = jnp.broadcast_to(jnp.max(s, axis=-1, keepdims=True), (16, 128))
                        m_new = jnp.maximum(m_i, m_row)
                        p = jnp.exp2(s - m_new)
                        alpha = jnp.exp2(m_i - m_new)
                        l_i = l_i * alpha + jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (16, 128))
                        p_bf = p.astype(jnp.bfloat16)
                        if sb + 1 < subs_per_chunk:
                            accs = overlap_pv_and_unpack_k(sl, 2 * (sb + 1) + 0, p_bf, alpha, accs)
                            patch_sub_u4(sg_base + 2 * (sb + 1) + 0, stage_k)
                        else:
                            accs = tuple(
                                accs[p_i] * alpha + jnp.dot(p_bf, pltpu.bitcast(stage_v[pl.ds(p_i * 64, 64), :], jnp.bfloat16),
                                                            preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                                for p_i in range(4)
                            )
                        m_i = m_new
                    return (m_i, l_i, accs[0], accs[1], accs[2], accs[3])

                _, l_f, a0, a1, a2, a3 = jax.lax.fori_loop(0, n_chunks, chunk_body, (m_init, l_init, z, z, z, z))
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

        return kernel(q_hbm, kv_comp, off_meta, out_loc, out_val, bp_vec)
    return run


def build_vechash_kv_v2_compressor(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_ovf_task: int = 256,
):
    """100% on-TPU zero-CPU Megacore 2-TC `LanePack-KV v2` online compressor:
    Bit-Aligned `LanePack-F12 v2` (7-op `a0/a1`) + 2-slot `(16, 128)` `VecHash` + exact triple-collision fallback CSR.

    `cnt_ref[..., 0]` stores the true uncapped triple-collision count; `cnt_ref[..., 1]` is `1` if overflow exceeded
    `max_ovf_pad` (in which case `off_meta` is clamped to `max_ovf_pad` so downstream kernels never read OOB SMEM).
    `base_exp_k`/`base_exp_v` may be omitted at build time and passed dynamically at call time with zero JIT recompilation.
    """
    assert subs_per_chunk <= 15, "t_id = sb*16 + p*4 + q must fit in 8-bit [0..239] (0xFF = empty)"
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    raw_rows = n_kv_subs * 512
    comp_rows = n_kv_subs * 192
    total_subs_pad = ((n_chunks * n_kv_subs + 127) // 128) * 128
    max_ovf_pad = ((max_ovf_task + 127) // 128) * 128

    def run(kv_raw, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=(
                pltpu.HBM((2, n_tasks_tc, n_chunks, comp_rows, 128), jnp.uint32),  # F12 v2 bit-aligned
                pltpu.HBM((2, n_tasks_tc, n_chunks, 80, 128), jnp.uint32),         # [loc_pk(16), vk0(16), vk1(16), vv0(16), vv1(16)]
                pltpu.HBM((2, n_tasks_tc, 2, total_subs_pad), jnp.int32),          # [off_start, off_end] rare CSR (clamped)
                pltpu.HBM((2, n_tasks_tc, 1, max_ovf_pad), jnp.int32),             # rare triple-collision loc
                pltpu.HBM((2, n_tasks_tc, 1, max_ovf_pad), jnp.uint32),            # rare triple-collision val
                pltpu.HBM((2, n_tasks_tc, 1, 128), jnp.int32),                     # [0]=true overflow count, [1]=overflow_flag
            ),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, raw_rows, 128), jnp.bfloat16),
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((2, 80, 128), jnp.uint32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((2, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.uint32),
                pltpu.SMEM((128,), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((4,)),
            ),
            name=f"lanepack_kv_v2_enc_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            raw_ref, bp_ref, comp_ref, vh_ref, off_ref, loc_ref, val_ref, cnt_ref,
            in_buf, out_buf, vh_buf, bp_s, off_s, loc_s, val_s, cnt_s,
            s_in, s_out, s_vh, s_m,
        ):
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            sm_mask = jnp.uint32(0x807F807F)
            s_mask, m_mask = jnp.uint32(0x80008000), jnp.uint32(0x007F007F)
            n0, n1 = jnp.uint32(0x000F000F), jnp.uint32(0x00F000F0)
            n2, n3 = jnp.uint32(0x0F000F00), jnp.uint32(0xF000F000)
            u1, u3, u5, u7, u8, u16, u24 = (
                jnp.uint32(1), jnp.uint32(3), jnp.uint32(5), jnp.uint32(7),
                jnp.uint32(8), jnp.uint32(16), jnp.uint32(24),
            )
            e_mask, guard, bad_mask = jnp.uint32(0x7F807F80), jnp.uint32(0x80008000), jnp.uint32(0xF800F800)
            zero_u32, one_u32, ff_u32 = jnp.uint32(0), jnp.uint32(1), jnp.uint32(0xFF)
            zero_i32, max_ovf_i32 = jnp.int32(0), jnp.int32(max_ovf_pad)
            idx_2048 = (jax.lax.broadcasted_iota(jnp.int32, (16, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (16, 128), 1)
            c_2048 = jnp.int32(2048)

            def encode_chunk_stream(sl, ci, is_v: int, bp_val):
                hl0 = jnp.full((16, 128), ff_u32, dtype=jnp.uint32)
                hv0 = jnp.zeros((16, 128), dtype=jnp.uint32)
                hl1 = jnp.full((16, 128), ff_u32, dtype=jnp.uint32)
                hv1 = jnp.zeros((16, 128), dtype=jnp.uint32)
                ovf_acc = jnp.zeros((16, 128), dtype=jnp.uint32)

                # Pass 1: 100% pure VPU bit-aligned F12 v2 pack + 2-slot VecHash insert (ZERO scalar sync!)
                for sb in range(subs_per_chunk):
                    sub_loc = 2 * sb + is_v
                    r_in_base = sub_loc * 512
                    r_out_base = sub_loc * 192
                    for p in range(4):
                        w_p = pltpu.bitcast(in_buf[sl, pl.ds(r_in_base + p * 128, 128), :], jnp.uint32)
                        w0, w1, w2, w3 = w_p[0:16, :], w_p[16:32, :], w_p[32:48, :], w_p[48:64, :]
                        # Bit-Aligned LanePack-F12 v2 (7 ops per a0/a1 instead of 9!)
                        a0 = (w0 & sm_mask) | ((w1 & s_mask) >> u1) | ((w1 & m_mask) << u7)
                        a1 = (w2 & sm_mask) | ((w3 & s_mask) >> u1) | ((w3 & m_mask) << u7)
                        d0, d1, d2, d3 = w0 - bp_val, w1 - bp_val, w2 - bp_val, w3 - bp_val
                        bb = (((d0 >> u7) & n0) | ((d1 >> u3) & n1)) | (((d2 << u1) & n2) | ((d3 << u5) & n3))
                        out_buf[sl, pl.ds(r_out_base + p * 48 + 0, 16), :] = a0
                        out_buf[sl, pl.ds(r_out_base + p * 48 + 16, 16), :] = a1
                        out_buf[sl, pl.ds(r_out_base + p * 48 + 32, 16), :] = bb

                        for q, wq in enumerate((w0, w1, w2, w3)):
                            tid = jnp.uint32(sb * 16 + p * 4 + q)
                            bad = ((((wq & e_mask) | guard) - bp_val) ^ guard) & bad_mask
                            is_bad = bad != zero_u32
                            f0 = hl0 == ff_u32
                            t0 = is_bad & f0
                            hl0 = jnp.where(t0, tid, hl0)
                            hv0 = jnp.where(t0, wq, hv0)
                            rem1 = is_bad & (~f0)
                            f1 = hl1 == ff_u32
                            t1 = rem1 & f1
                            hl1 = jnp.where(t1, tid, hl1)
                            hv1 = jnp.where(t1, wq, hv1)
                            ovf_acc = jnp.where(rem1 & (~f1), one_u32, ovf_acc)

                # Single scalar check for the ENTIRE 512 KiB chunk (~90% ZERO overflow -> 0 scalar stalls!)
                has_ovf = jnp.max(ovf_acc.astype(jnp.int32))
                cur_base = jnp.minimum(cnt_s[0], max_ovf_i32)
                for sb in range(subs_per_chunk):
                    sg = ci * n_kv_subs + 2 * sb + is_v
                    off_s[0, sg] = cur_base
                    off_s[1, sg] = cur_base

                @pl.when(has_ovf > zero_i32)
                def _():
                    # Rare (~10% of chunks, ~1 entry): rescan only colliding lanes into exact CSR!
                    for sb in range(subs_per_chunk):
                        sub_loc = 2 * sb + is_v
                        sg = ci * n_kv_subs + sub_loc
                        off_s[0, sg] = jnp.minimum(cnt_s[0], max_ovf_i32)
                        r_in_base = sub_loc * 512
                        for p in range(4):
                            w_p = pltpu.bitcast(in_buf[sl, pl.ds(r_in_base + p * 128, 128), :], jnp.uint32)
                            for q in range(4):
                                wq = w_p[q * 16 : (q + 1) * 16, :]
                                tid = jnp.uint32(sb * 16 + p * 4 + q)
                                bad = ((((wq & e_mask) | guard) - bp_val) ^ guard) & bad_mask
                                miss = (bad != zero_u32) & (hl0 != tid) & (hl1 != tid)
                                first = jnp.min(jnp.where(miss, idx_2048, c_2048))
                                @pl.when(first < c_2048)
                                def _():
                                    wq_i32 = wq.astype(jnp.int32)
                                    vr_q0 = jnp.int32(p * 8 + q * 2)
                                    def cfn(st): return st[1] < c_2048
                                    def bfn(st):
                                        m_cur, ll = st
                                        val = jnp.sum(jnp.where(idx_2048 == ll, wq_i32, zero_i32)).astype(jnp.uint32)
                                        vr = vr_q0 + (ll >> jnp.int32(10))
                                        floc = (vr << jnp.int32(10)) | (ll & jnp.int32(1023))
                                        ci_p = cnt_s[0]
                                        @pl.when(ci_p < max_ovf_i32)
                                        def _():
                                            loc_s[ci_p] = floc
                                            val_s[ci_p] = val
                                        @pl.when(ci_p >= max_ovf_i32)
                                        def _():
                                            cnt_s[1] = jnp.int32(1)
                                        cnt_s[0] = ci_p + jnp.int32(1)
                                        m_nxt = jnp.where(idx_2048 == ll, zero_i32, m_cur)
                                        return (m_nxt, jnp.min(jnp.where(m_nxt != zero_i32, idx_2048, c_2048)))
                                    jax.lax.while_loop(cfn, bfn, (miss.astype(jnp.int32), first))
                        off_s[1, sg] = jnp.minimum(cnt_s[0], max_ovf_i32)

                return hl0, hv0, hl1, hv1

            @pl.loop(0, n_tasks_tc)
            def _(ti):
                cnt_s[0] = zero_i32
                cnt_s[1] = zero_i32
                def dma_in(ci, sl): return pltpu.make_async_copy(raw_ref.at[core, ti, ci], in_buf.at[sl], s_in.at[sl])
                def dma_out(ci, sl): return pltpu.make_async_copy(out_buf.at[sl], comp_ref.at[core, ti, ci], s_out.at[sl])
                def dma_vh(ci, sl): return pltpu.make_async_copy(vh_buf.at[sl], vh_ref.at[core, ti, ci], s_vh.at[sl])
                dma_in(0, 0).start()
                @pl.loop(0, n_chunks)
                def _(ci):
                    sl = ci % 2
                    dma_in(ci, sl).wait()
                    @pl.when(ci + 1 < n_chunks)
                    def _(): dma_in(ci + 1, 1 - sl).start()
                    @pl.when(ci >= 2)
                    def _():
                        dma_out(ci - 2, sl).wait()
                        dma_vh(ci - 2, sl).wait()
                    hk0, vk0, hk1, vk1 = encode_chunk_stream(sl, ci, 0, bp_k)
                    hv_l0, vv0, hv_l1, vv1 = encode_chunk_stream(sl, ci, 1, bp_v)
                    # Pack ALL 4 8-bit h_loc tables into ONE (16, 128) uint32 VREG pair!
                    vh_buf[sl, pl.ds(0, 16), :] = hk0 | (hk1 << u8) | (hv_l0 << u16) | (hv_l1 << u24)
                    vh_buf[sl, pl.ds(16, 16), :] = vk0
                    vh_buf[sl, pl.ds(32, 16), :] = vk1
                    vh_buf[sl, pl.ds(48, 16), :] = vv0
                    vh_buf[sl, pl.ds(64, 16), :] = vv1
                    dma_out(ci, sl).start()
                    dma_vh(ci, sl).start()
                @pl.when(n_chunks >= 2)
                def _():
                    dma_out(n_chunks - 2, (n_chunks - 2) % 2).wait()
                    dma_vh(n_chunks - 2, (n_chunks - 2) % 2).wait()
                dma_out(n_chunks - 1, (n_chunks - 1) % 2).wait()
                dma_vh(n_chunks - 1, (n_chunks - 1) % 2).wait()

                dm0 = pltpu.make_async_copy(off_s, off_ref.at[core, ti], s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_s, loc_ref.at[core, ti, 0], s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_s, val_ref.at[core, ti, 0], s_m.at[2]); dm2.start()
                dm3 = pltpu.make_async_copy(cnt_s, cnt_ref.at[core, ti, 0], s_m.at[3]); dm3.start()
                dm0.wait(); dm1.wait(); dm2.wait(); dm3.wait()

        return kernel(kv_raw, bp_vec)
    return run


def build_vechash_kv_v2_decompressor(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_ovf_task: int = 256,
):
    """Bit-exact streaming `LanePack-KV v2` decompressor (28-op F12 v2 + In-Register 2-Slot VecHash patch)."""
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    raw_rows = n_kv_subs * 512
    comp_rows = n_kv_subs * 192
    total_subs_pad = ((n_chunks * n_kv_subs + 127) // 128) * 128
    max_ovf_pad = ((max_ovf_task + 127) // 128) * 128

    def run(kv_comp, vh_hbm, off_meta, out_loc, out_val, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=pltpu.HBM((2, n_tasks_tc, n_chunks, raw_rows, 128), jnp.bfloat16),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((2, 80, 128), jnp.uint32),
                pltpu.VMEM((2, raw_rows // 2, 128), jnp.uint32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((2, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ),
            name=f"lanepack_kv_v2_dec_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(c_ref, vh_ref, off_ref, loc_ref, val_ref, bp_ref, w_ref, in_buf, vh_buf, out_buf, bp_s, off_s, loc_s, val_s, s_in, s_vh, s_out, s_m):
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            sm_mask = jnp.uint32(0x807F807F)
            m_mask, s_mask, e_mask = jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            ff_u32 = jnp.uint32(0xFF)
            u1, u3, u5, u7, u8, u16, u24 = (
                jnp.uint32(1), jnp.uint32(3), jnp.uint32(5), jnp.uint32(7),
                jnp.uint32(8), jnp.uint32(16), jnp.uint32(24),
            )
            max_ovf_i32 = jnp.int32(max_ovf_pad)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)

            def unpack_stream(sl, ci, is_v: int, bp_val, hl0, hv0, hl1, hv1):
                for sb in range(subs_per_chunk):
                    sub_loc = 2 * sb + is_v
                    ri0, ro0 = sub_loc * 192, sub_loc * 256
                    for p in range(4):
                        a0 = in_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                        a1 = in_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                        bb = in_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                        w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_val)
                        w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_val)
                        w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_val)
                        w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_val)
                        for q, wq in enumerate((w0, w1, w2, w3)):
                            tid = jnp.uint32(sb * 16 + p * 4 + q)
                            wq = jnp.where(hl0 == tid, hv0, wq)
                            wq = jnp.where(hl1 == tid, hv1, wq)
                            out_buf[sl, pl.ds(ro0 + p * 64 + q * 16, 16), :] = wq
                    sg = ci * n_kv_subs + sub_loc
                    p0 = jnp.minimum(off_s[0, sg], max_ovf_i32)
                    pe = jnp.minimum(off_s[1, sg], max_ovf_i32)
                    @pl.loop(p0, pe)
                    def _(p):
                        loc = loc_s[p]
                        vr = ro0 + ((loc >> jnp.int32(10)) << jnp.int32(3))
                        sv = loc & jnp.int32(1023)
                        out_buf[sl, pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val_s[p], out_buf[sl, pl.ds(vr, 8), :])

            @pl.loop(0, n_tasks_tc)
            def _(ti):
                dm0 = pltpu.make_async_copy(off_ref.at[core, ti], off_s, s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_ref.at[core, ti, 0], loc_s, s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_ref.at[core, ti, 0], val_s, s_m.at[2]); dm2.start()
                def dma_in(ci, sl): return pltpu.make_async_copy(c_ref.at[core, ti, ci], in_buf.at[sl], s_in.at[sl])
                def dma_vh(ci, sl): return pltpu.make_async_copy(vh_ref.at[core, ti, ci], vh_buf.at[sl], s_vh.at[sl])
                def dma_out(ci, sl): return pltpu.make_async_copy(out_buf.at[sl].bitcast(jnp.bfloat16), w_ref.at[core, ti, ci], s_out.at[sl])
                dma_in(0, 0).start(); dma_vh(0, 0).start()
                dm0.wait(); dm1.wait(); dm2.wait()
                @pl.loop(0, n_chunks)
                def _(ci):
                    sl = ci % 2
                    dma_in(ci, sl).wait(); dma_vh(ci, sl).wait()
                    @pl.when(ci + 1 < n_chunks)
                    def _(): dma_in(ci + 1, 1 - sl).start(); dma_vh(ci + 1, 1 - sl).start()
                    @pl.when(ci >= 2)
                    def _(): dma_out(ci - 2, sl).wait()
                    lpk = vh_buf[sl, pl.ds(0, 16), :]
                    hk0, hk1 = lpk & ff_u32, (lpk >> u8) & ff_u32
                    hv_l0, hv_l1 = (lpk >> u16) & ff_u32, (lpk >> u24) & ff_u32
                    vk0, vk1 = vh_buf[sl, pl.ds(16, 16), :], vh_buf[sl, pl.ds(32, 16), :]
                    vv0, vv1 = vh_buf[sl, pl.ds(48, 16), :], vh_buf[sl, pl.ds(64, 16), :]
                    unpack_stream(sl, ci, 0, bp_k, hk0, vk0, hk1, vk1)
                    unpack_stream(sl, ci, 1, bp_v, hv_l0, vv0, hv_l1, vv1)
                    dma_out(ci, sl).start()
                @pl.when(n_chunks >= 2)
                def _(): dma_out(n_chunks - 2, (n_chunks - 2) % 2).wait()
                dma_out(n_chunks - 1, (n_chunks - 1) % 2).wait()

        return kernel(kv_comp, vh_hbm, off_meta, out_loc, out_val, bp_vec)
    return run


def build_lanepack_flash_decode_v2(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_ovf_task: int = 256,
    scale: float = 1.0,
):
    """`LanePack-Attention v2` (D=128): 28-op Bit-Aligned `LanePack-F12 v2` + In-Register 2-Slot `VecHash` Patching.
    Eliminates the 35-iteration VMEM RMW `patch_sub_u4` loop on >90% of chunks.
    """
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    comp_rows = n_kv_subs * 192
    total_subs_pad = ((n_chunks * n_kv_subs + 127) // 128) * 128
    max_ovf_pad = ((max_ovf_task + 127) // 128) * 128
    scale_log2e = jnp.float32(scale * 1.4426950408889634)

    def run(q_hbm, kv_comp, vh_hbm, off_meta, out_loc, out_val, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=pltpu.HBM((2, n_tasks_tc, 16, 128), jnp.bfloat16),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, 16, 128), jnp.bfloat16),
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((2, 80, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((2, 16, 128), jnp.bfloat16),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((2, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ),
            name=f"lanepack_flash_v2_d128_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            q_ref, c_ref, vh_ref, off_ref, loc_ref, val_ref, bp_ref, out_ref,
            q_buf, c_buf, vh_buf, stage_k, stage_v, o_buf, bp_s, off_s, loc_s, val_s,
            s_kv, s_vh, s_q, s_o, s_m,
        ):
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            sm_mask = jnp.uint32(0x807F807F)
            m_mask, s_mask, e_mask = jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            ff_u32 = jnp.uint32(0xFF)
            u1, u3, u5, u7, u8, u16, u24 = (
                jnp.uint32(1), jnp.uint32(3), jnp.uint32(5), jnp.uint32(7),
                jnp.uint32(8), jnp.uint32(16), jnp.uint32(24),
            )
            max_ovf_i32 = jnp.int32(max_ovf_pad)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
            total_steps = n_tasks_tc * n_chunks

            def dma_c(step, sl): return pltpu.make_async_copy(c_ref.at[core, step // n_chunks, step % n_chunks], c_buf.at[sl], s_kv.at[sl])
            def dma_vh(step, sl): return pltpu.make_async_copy(vh_ref.at[core, step // n_chunks, step % n_chunks], vh_buf.at[sl], s_vh.at[sl])
            def dma_q(ti, qsl): return pltpu.make_async_copy(q_ref.at[core, ti], q_buf.at[qsl], s_q.at[qsl])
            def dma_o(ti, osl): return pltpu.make_async_copy(o_buf.at[osl], out_ref.at[core, ti], s_o.at[osl])

            def patch_rare_csr(sg, dst_ref):
                p0 = jnp.minimum(off_s[0, sg], max_ovf_i32)
                pe = jnp.minimum(off_s[1, sg], max_ovf_i32)
                @pl.loop(p0, pe)
                def _(p):
                    loc = loc_s[p]; vr = (loc >> jnp.int32(10)) << jnp.int32(3); sv = loc & jnp.int32(1023)
                    dst_ref[pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val_s[p], dst_ref[pl.ds(vr, 8), :])

            def unpack_k_inreg(sl, sb, bp_val, hl0, hv0, hl1, hv1):
                ri0 = (2 * sb) * 192
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_val)
                    w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_val)
                    w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_val)
                    w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_val)
                    t0, t1, t2, t3 = (
                        jnp.uint32(sb * 16 + p * 4 + 0), jnp.uint32(sb * 16 + p * 4 + 1),
                        jnp.uint32(sb * 16 + p * 4 + 2), jnp.uint32(sb * 16 + p * 4 + 3),
                    )
                    w0 = jnp.where(hl1 == t0, hv1, jnp.where(hl0 == t0, hv0, w0))
                    w1 = jnp.where(hl1 == t1, hv1, jnp.where(hl0 == t1, hv0, w1))
                    w2 = jnp.where(hl1 == t2, hv1, jnp.where(hl0 == t2, hv0, w2))
                    w3 = jnp.where(hl1 == t3, hv1, jnp.where(hl0 == t3, hv0, w3))
                    stage_k[pl.ds(p * 64 + 0, 16), :] = w0
                    stage_k[pl.ds(p * 64 + 16, 16), :] = w1
                    stage_k[pl.ds(p * 64 + 32, 16), :] = w2
                    stage_k[pl.ds(p * 64 + 48, 16), :] = w3

            def overlap_qk_and_unpack_v_inreg(sl, sb, q_reg, hl0, hv0, hl1, hv1):
                ri0, s_out = (2 * sb + 1) * 192, []
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    t0, t1, t2, t3 = (
                        jnp.uint32(sb * 16 + p * 4 + 0), jnp.uint32(sb * 16 + p * 4 + 1),
                        jnp.uint32(sb * 16 + p * 4 + 2), jnp.uint32(sb * 16 + p * 4 + 3),
                    )
                    w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_v)
                    w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_v)
                    s_out.append(
                        jnp.dot(q_reg, pltpu.bitcast(stage_k[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT) * scale_log2e
                    )
                    w0 = jnp.where(hl1 == t0, hv1, jnp.where(hl0 == t0, hv0, w0))
                    w1 = jnp.where(hl1 == t1, hv1, jnp.where(hl0 == t1, hv0, w1))
                    w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_v)
                    w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_v)
                    w2 = jnp.where(hl1 == t2, hv1, jnp.where(hl0 == t2, hv0, w2))
                    w3 = jnp.where(hl1 == t3, hv1, jnp.where(hl0 == t3, hv0, w3))
                    stage_v[pl.ds(p * 64 + 0, 16), :] = w0
                    stage_v[pl.ds(p * 64 + 16, 16), :] = w1
                    stage_v[pl.ds(p * 64 + 32, 16), :] = w2
                    stage_v[pl.ds(p * 64 + 48, 16), :] = w3
                return s_out[0], s_out[1], s_out[2], s_out[3]

            def overlap_pv_and_unpack_k_inreg(sl, next_sb, p0, p1, p2, p3, hl0, hv0, hl1, hv1):
                ri0, acc = (2 * next_sb) * 192, jnp.zeros((16, 128), dtype=jnp.float32)
                ps = (p0, p1, p2, p3)
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    t0, t1, t2, t3 = (
                        jnp.uint32(next_sb * 16 + p * 4 + 0), jnp.uint32(next_sb * 16 + p * 4 + 1),
                        jnp.uint32(next_sb * 16 + p * 4 + 2), jnp.uint32(next_sb * 16 + p * 4 + 3),
                    )
                    w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_k)
                    w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_k)
                    acc = acc + jnp.dot(ps[p], pltpu.bitcast(stage_v[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                        preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                    w0 = jnp.where(hl1 == t0, hv1, jnp.where(hl0 == t0, hv0, w0))
                    w1 = jnp.where(hl1 == t1, hv1, jnp.where(hl0 == t1, hv0, w1))
                    w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_k)
                    w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_k)
                    w2 = jnp.where(hl1 == t2, hv1, jnp.where(hl0 == t2, hv0, w2))
                    w3 = jnp.where(hl1 == t3, hv1, jnp.where(hl0 == t3, hv0, w3))
                    stage_k[pl.ds(p * 64 + 0, 16), :] = w0
                    stage_k[pl.ds(p * 64 + 16, 16), :] = w1
                    stage_k[pl.ds(p * 64 + 32, 16), :] = w2
                    stage_k[pl.ds(p * 64 + 48, 16), :] = w3
                return acc

            def pv_only(p0, p1, p2, p3):
                acc = jnp.zeros((16, 128), dtype=jnp.float32)
                for p, pp in enumerate((p0, p1, p2, p3)):
                    acc = acc + jnp.dot(pp, pltpu.bitcast(stage_v[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                        preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                return acc

            def softmax_step(s0, s1, s2, s3, m_i, l_i, acc_i):
                m_blk = jnp.maximum(jnp.maximum(s0, s1), jnp.maximum(s2, s3))
                m_row = jnp.broadcast_to(jnp.max(m_blk, axis=-1, keepdims=True), (16, 128))
                m_new = jnp.maximum(m_i, m_row)
                alpha = jnp.exp2(m_i - m_new)
                p0, p1 = jnp.exp2(s0 - m_new), jnp.exp2(s1 - m_new)
                p2, p3 = jnp.exp2(s2 - m_new), jnp.exp2(s3 - m_new)
                l_new = l_i * alpha + jnp.broadcast_to(jnp.sum((p0 + p1) + (p2 + p3), axis=-1, keepdims=True), (16, 128))
                return (p0.astype(jnp.bfloat16), p1.astype(jnp.bfloat16),
                        p2.astype(jnp.bfloat16), p3.astype(jnp.bfloat16),
                        m_new, l_new, acc_i * alpha)

            dma_q(0, 0).start()
            dma_c(0, 0).start(); dma_vh(0, 0).start()
            @pl.loop(0, n_tasks_tc)
            def _(ti):
                qsl = ti % 2
                dm0 = pltpu.make_async_copy(off_ref.at[core, ti], off_s, s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_ref.at[core, ti, 0], loc_s, s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_ref.at[core, ti, 0], val_s, s_m.at[2]); dm2.start()
                dma_q(ti, qsl).wait()
                @pl.when(ti + 1 < n_tasks_tc)
                def _(): dma_q(ti + 1, 1 - qsl).start()
                q_reg = q_buf[qsl]
                dm0.wait(); dm1.wait(); dm2.wait()

                init_st = (jnp.full((16, 128), -1e30, jnp.float32), jnp.zeros((16, 128), jnp.float32), jnp.zeros((16, 128), jnp.float32))
                def chunk_body(ci, st):
                    m_i, l_i, acc_i = st
                    step = ti * n_chunks + ci
                    sl = step % 2
                    dma_c(step, sl).wait(); dma_vh(step, sl).wait()
                    @pl.when(step + 1 < total_steps)
                    def _(): dma_c(step + 1, 1 - sl).start(); dma_vh(step + 1, 1 - sl).start()

                    lpk = vh_buf[sl, pl.ds(0, 16), :]
                    hk0, hk1 = lpk & ff_u32, (lpk >> u8) & ff_u32
                    hv_l0, hv_l1 = (lpk >> u16) & ff_u32, (lpk >> u24) & ff_u32
                    vk0, vk1 = vh_buf[sl, pl.ds(16, 16), :], vh_buf[sl, pl.ds(32, 16), :]
                    vv0, vv1 = vh_buf[sl, pl.ds(48, 16), :], vh_buf[sl, pl.ds(64, 16), :]

                    unpack_k_inreg(sl, 0, bp_k, hk0, vk0, hk1, vk1)
                    patch_rare_csr(ci * n_kv_subs + 0, stage_k)
                    for sb in range(subs_per_chunk):
                        s0, s1, s2, s3 = overlap_qk_and_unpack_v_inreg(sl, sb, q_reg, hv_l0, vv0, hv_l1, vv1)
                        patch_rare_csr(ci * n_kv_subs + 2 * sb + 1, stage_v)
                        p0, p1, p2, p3, m_i, l_i, acc_i = softmax_step(s0, s1, s2, s3, m_i, l_i, acc_i)
                        if sb + 1 < subs_per_chunk:
                            acc_i = acc_i + overlap_pv_and_unpack_k_inreg(sl, sb + 1, p0, p1, p2, p3, hk0, vk0, hk1, vk1)
                            patch_rare_csr(ci * n_kv_subs + 2 * (sb + 1), stage_k)
                        else:
                            acc_i = acc_i + pv_only(p0, p1, p2, p3)
                    return (m_i, l_i, acc_i)

                _, l_f, acc_f = jax.lax.fori_loop(0, n_chunks, chunk_body, init_st)
                osl = ti % 2
                @pl.when(ti >= 2)
                def _(): dma_o(ti - 2, osl).wait()
                o_buf[osl] = (acc_f / l_f).astype(jnp.bfloat16)
                dma_o(ti, osl).start()

            @pl.when(n_tasks_tc >= 2)
            def _(): dma_o(n_tasks_tc - 2, (n_tasks_tc - 2) % 2).wait()
            dma_o(n_tasks_tc - 1, (n_tasks_tc - 1) % 2).wait()

        return kernel(q_hbm, kv_comp, vh_hbm, off_meta, out_loc, out_val, bp_vec)
    return run


def build_lanepack_flash_decode_v2_d512(
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    max_ovf_task: int = 256,
    scale: float = 1.0,
    *,
    return_lse: bool = False,
):
    """`LanePack-Attention v2` for Global `D = 512` (28-op F12 v2 + In-Reg 2-Slot VecHash).

    When `return_lse=True`, returns `(out_f32 [2, n_tasks_tc, 16, 512], lse_f32 [2, n_tasks_tc, 16, 128])`
    for exact online softmax prefix+tail merging in autoregressive LLM decoding.
    """
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    n_kv_subs = subs_per_chunk * 2
    comp_rows = n_kv_subs * 192
    total_subs_pad = ((n_chunks * n_kv_subs + 127) // 128) * 128
    max_ovf_pad = ((max_ovf_task + 127) // 128) * 128
    scale_log2e = jnp.float32(scale * 1.4426950408889634)
    ln2 = jnp.float32(0.6931471805599453)

    out_dtype = jnp.float32 if return_lse else jnp.bfloat16
    out_spec = (
        (pltpu.HBM((2, n_tasks_tc, 16, 512), jnp.float32), pltpu.HBM((2, n_tasks_tc, 16, 128), jnp.float32))
        if return_lse else pltpu.HBM((2, n_tasks_tc, 16, 512), jnp.bfloat16)
    )
    extra_scratch = (
        (pltpu.VMEM((2, 16, 128), jnp.float32), pltpu.SemaphoreType.DMA((2,)))
        if return_lse else ()
    )

    def run(q_hbm, kv_comp, vh_hbm, off_meta, out_loc, out_val, base_exp_k_dyn=None, base_exp_v_dyn=None, *, bp_kv=None):
        bp_vec = _resolve_bp_kv(base_exp_k, base_exp_v, base_exp_k_dyn, base_exp_v_dyn, bp_kv)

        @pl.kernel(
            out_type=out_spec,
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, 16, 512), jnp.bfloat16),
                pltpu.VMEM((2, comp_rows, 128), jnp.uint32),
                pltpu.VMEM((2, 80, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((256, 128), jnp.uint32),
                pltpu.VMEM((2, 16, 512), out_dtype),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((2, total_subs_pad), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.int32),
                pltpu.SMEM((max_ovf_pad,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((3,)),
            ) + extra_scratch,
            name=f"lanepack_flash_v2_d512_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}_lse{int(return_lse)}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(*args):
            if return_lse:
                (
                    q_ref, c_ref, vh_ref, off_ref, loc_ref, val_ref, bp_ref, out_ref, lse_ref,
                    q_buf, c_buf, vh_buf, stage_k, stage_v, o_buf, bp_s, off_s, loc_s, val_s,
                    s_kv, s_vh, s_q, s_o, s_m, lse_buf, s_l,
                ) = args
            else:
                (
                    q_ref, c_ref, vh_ref, off_ref, loc_ref, val_ref, bp_ref, out_ref,
                    q_buf, c_buf, vh_buf, stage_k, stage_v, o_buf, bp_s, off_s, loc_s, val_s,
                    s_kv, s_vh, s_q, s_o, s_m,
                ) = args
                lse_ref = lse_buf = s_l = None
            core = jax.lax.axis_index("tc")
            d_bp = pltpu.make_async_copy(bp_ref, bp_s, s_m.at[0]); d_bp.start(); d_bp.wait()
            bp_k, bp_v = bp_s[0], bp_s[1]
            sm_mask = jnp.uint32(0x807F807F)
            m_mask, s_mask, e_mask = jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            ff_u32 = jnp.uint32(0xFF)
            u1, u3, u5, u7, u8, u16, u24 = (
                jnp.uint32(1), jnp.uint32(3), jnp.uint32(5), jnp.uint32(7),
                jnp.uint32(8), jnp.uint32(16), jnp.uint32(24),
            )
            max_ovf_i32 = jnp.int32(max_ovf_pad)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
            total_steps = n_tasks_tc * n_chunks

            def dma_c(step, sl): return pltpu.make_async_copy(c_ref.at[core, step // n_chunks, step % n_chunks], c_buf.at[sl], s_kv.at[sl])
            def dma_vh(step, sl): return pltpu.make_async_copy(vh_ref.at[core, step // n_chunks, step % n_chunks], vh_buf.at[sl], s_vh.at[sl])
            def dma_q(ti, qsl): return pltpu.make_async_copy(q_ref.at[core, ti], q_buf.at[qsl], s_q.at[qsl])
            def dma_o(ti, osl): return pltpu.make_async_copy(o_buf.at[osl], out_ref.at[core, ti], s_o.at[osl])
            def dma_l(ti, osl): return pltpu.make_async_copy(lse_buf.at[osl], lse_ref.at[core, ti], s_l.at[osl])

            def patch_rare_csr(sg, dst_ref):
                p0 = jnp.minimum(off_s[0, sg], max_ovf_i32)
                pe = jnp.minimum(off_s[1, sg], max_ovf_i32)
                @pl.loop(p0, pe)
                def _(p):
                    loc = loc_s[p]; vr = (loc >> jnp.int32(10)) << jnp.int32(3); sv = loc & jnp.int32(1023)
                    dst_ref[pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val_s[p], dst_ref[pl.ds(vr, 8), :])

            def unpack_k_inreg(sl, sb, hl0, hv0, hl1, hv1):
                ri0 = (2 * sb) * 192
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    t0, t1, t2, t3 = (
                        jnp.uint32(sb * 16 + p * 4 + 0), jnp.uint32(sb * 16 + p * 4 + 1),
                        jnp.uint32(sb * 16 + p * 4 + 2), jnp.uint32(sb * 16 + p * 4 + 3),
                    )
                    w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_k)
                    w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_k)
                    w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_k)
                    w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_k)
                    stage_k[pl.ds(p * 64 + 0, 16), :] = jnp.where(hl1 == t0, hv1, jnp.where(hl0 == t0, hv0, w0))
                    stage_k[pl.ds(p * 64 + 16, 16), :] = jnp.where(hl1 == t1, hv1, jnp.where(hl0 == t1, hv0, w1))
                    stage_k[pl.ds(p * 64 + 32, 16), :] = jnp.where(hl1 == t2, hv1, jnp.where(hl0 == t2, hv0, w2))
                    stage_k[pl.ds(p * 64 + 48, 16), :] = jnp.where(hl1 == t3, hv1, jnp.where(hl0 == t3, hv0, w3))

            def overlap_qk_and_unpack_v_inreg(sl, sb, qs, hl0, hv0, hl1, hv1):
                ri0 = (2 * sb + 1) * 192
                s_acc = jnp.zeros((16, 128), dtype=jnp.float32)
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    t0, t1, t2, t3 = (
                        jnp.uint32(sb * 16 + p * 4 + 0), jnp.uint32(sb * 16 + p * 4 + 1),
                        jnp.uint32(sb * 16 + p * 4 + 2), jnp.uint32(sb * 16 + p * 4 + 3),
                    )
                    w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_v)
                    w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_v)
                    s_acc = s_acc + jnp.dot(qs[p], pltpu.bitcast(stage_k[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                            preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                    w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_v)
                    w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_v)
                    stage_v[pl.ds(p * 64 + 0, 16), :] = jnp.where(hl1 == t0, hv1, jnp.where(hl0 == t0, hv0, w0))
                    stage_v[pl.ds(p * 64 + 16, 16), :] = jnp.where(hl1 == t1, hv1, jnp.where(hl0 == t1, hv0, w1))
                    stage_v[pl.ds(p * 64 + 32, 16), :] = jnp.where(hl1 == t2, hv1, jnp.where(hl0 == t2, hv0, w2))
                    stage_v[pl.ds(p * 64 + 48, 16), :] = jnp.where(hl1 == t3, hv1, jnp.where(hl0 == t3, hv0, w3))
                return s_acc * scale_log2e

            def overlap_pv_and_unpack_k_inreg(sl, next_sb, p_bf, alpha, accs, hl0, hv0, hl1, hv1):
                ri0, out_a = (2 * next_sb) * 192, []
                for p in range(4):
                    a0 = c_buf[sl, pl.ds(ri0 + p * 48 + 0, 16), :]
                    a1 = c_buf[sl, pl.ds(ri0 + p * 48 + 16, 16), :]
                    bb = c_buf[sl, pl.ds(ri0 + p * 48 + 32, 16), :]
                    t0, t1, t2, t3 = (
                        jnp.uint32(next_sb * 16 + p * 4 + 0), jnp.uint32(next_sb * 16 + p * 4 + 1),
                        jnp.uint32(next_sb * 16 + p * 4 + 2), jnp.uint32(next_sb * 16 + p * 4 + 3),
                    )
                    w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_k)
                    w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_k)
                    out_a.append(
                        accs[p] * alpha + jnp.dot(p_bf, pltpu.bitcast(stage_v[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                                  preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                    )
                    w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_k)
                    w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_k)
                    stage_k[pl.ds(p * 64 + 0, 16), :] = jnp.where(hl1 == t0, hv1, jnp.where(hl0 == t0, hv0, w0))
                    stage_k[pl.ds(p * 64 + 16, 16), :] = jnp.where(hl1 == t1, hv1, jnp.where(hl0 == t1, hv0, w1))
                    stage_k[pl.ds(p * 64 + 32, 16), :] = jnp.where(hl1 == t2, hv1, jnp.where(hl0 == t2, hv0, w2))
                    stage_k[pl.ds(p * 64 + 48, 16), :] = jnp.where(hl1 == t3, hv1, jnp.where(hl0 == t3, hv0, w3))
                return tuple(out_a)

            dma_q(0, 0).start(); dma_c(0, 0).start(); dma_vh(0, 0).start()
            @pl.loop(0, n_tasks_tc)
            def _(ti):
                qsl = ti % 2
                dm0 = pltpu.make_async_copy(off_ref.at[core, ti], off_s, s_m.at[0]); dm0.start()
                dm1 = pltpu.make_async_copy(loc_ref.at[core, ti, 0], loc_s, s_m.at[1]); dm1.start()
                dm2 = pltpu.make_async_copy(val_ref.at[core, ti, 0], val_s, s_m.at[2]); dm2.start()
                dma_q(ti, qsl).wait()
                @pl.when(ti + 1 < n_tasks_tc)
                def _(): dma_q(ti + 1, 1 - qsl).start()
                qs = (q_buf[qsl, :, pl.ds(0, 128)], q_buf[qsl, :, pl.ds(128, 128)],
                      q_buf[qsl, :, pl.ds(256, 128)], q_buf[qsl, :, pl.ds(384, 128)])
                dm0.wait(); dm1.wait(); dm2.wait()

                m_init = jnp.full((16, 128), -1e30, jnp.float32)
                l_init = jnp.zeros((16, 128), jnp.float32)
                z = jnp.zeros((16, 128), jnp.float32)

                def chunk_body(ci, state):
                    m_i, l_i, a0, a1, a2, a3 = state
                    step = ti * n_chunks + ci; sl = step % 2
                    dma_c(step, sl).wait(); dma_vh(step, sl).wait()
                    @pl.when(step + 1 < total_steps)
                    def _(): dma_c(step + 1, 1 - sl).start(); dma_vh(step + 1, 1 - sl).start()

                    lpk = vh_buf[sl, pl.ds(0, 16), :]
                    hk0, hk1 = lpk & ff_u32, (lpk >> u8) & ff_u32
                    hv_l0, hv_l1 = (lpk >> u16) & ff_u32, (lpk >> u24) & ff_u32
                    vk0, vk1 = vh_buf[sl, pl.ds(16, 16), :], vh_buf[sl, pl.ds(32, 16), :]
                    vv0, vv1 = vh_buf[sl, pl.ds(48, 16), :], vh_buf[sl, pl.ds(64, 16), :]

                    unpack_k_inreg(sl, 0, hk0, vk0, hk1, vk1)
                    patch_rare_csr(ci * n_kv_subs + 0, stage_k)
                    accs = (a0, a1, a2, a3)
                    for sb in range(subs_per_chunk):
                        s = overlap_qk_and_unpack_v_inreg(sl, sb, qs, hv_l0, vv0, hv_l1, vv1)
                        patch_rare_csr(ci * n_kv_subs + 2 * sb + 1, stage_v)
                        m_row = jnp.broadcast_to(jnp.max(s, axis=-1, keepdims=True), (16, 128))
                        m_new = jnp.maximum(m_i, m_row)
                        p = jnp.exp2(s - m_new); alpha = jnp.exp2(m_i - m_new)
                        l_i = l_i * alpha + jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (16, 128))
                        p_bf = p.astype(jnp.bfloat16)
                        if sb + 1 < subs_per_chunk:
                            accs = overlap_pv_and_unpack_k_inreg(sl, sb + 1, p_bf, alpha, accs, hk0, vk0, hk1, vk1)
                            patch_rare_csr(ci * n_kv_subs + 2 * (sb + 1), stage_k)
                        else:
                            accs = tuple(
                                accs[pi] * alpha + jnp.dot(p_bf, pltpu.bitcast(stage_v[pl.ds(pi * 64, 64), :], jnp.bfloat16),
                                                           preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                                for pi in range(4)
                            )
                        m_i = m_new
                    return (m_i, l_i, accs[0], accs[1], accs[2], accs[3])

                m_f, l_f, a0, a1, a2, a3 = jax.lax.fori_loop(0, n_chunks, chunk_body, (m_init, l_init, z, z, z, z))
                osl = ti % 2
                @pl.when(ti >= 2)
                def _():
                    dma_o(ti - 2, osl).wait()
                    if return_lse:
                        dma_l(ti - 2, osl).wait()
                if return_lse:
                    o_buf[osl, :, pl.ds(0, 128)] = a0 / l_f
                    o_buf[osl, :, pl.ds(128, 128)] = a1 / l_f
                    o_buf[osl, :, pl.ds(256, 128)] = a2 / l_f
                    o_buf[osl, :, pl.ds(384, 128)] = a3 / l_f
                    lse_buf[osl] = m_f * ln2 + jnp.log(l_f)
                    dma_o(ti, osl).start(); dma_l(ti, osl).start()
                else:
                    o_buf[osl, :, pl.ds(0, 128)] = (a0 / l_f).astype(jnp.bfloat16)
                    o_buf[osl, :, pl.ds(128, 128)] = (a1 / l_f).astype(jnp.bfloat16)
                    o_buf[osl, :, pl.ds(256, 128)] = (a2 / l_f).astype(jnp.bfloat16)
                    o_buf[osl, :, pl.ds(384, 128)] = (a3 / l_f).astype(jnp.bfloat16)
                    dma_o(ti, osl).start()
            @pl.when(n_tasks_tc >= 2)
            def _():
                p = (n_tasks_tc - 2) % 2
                dma_o(n_tasks_tc - 2, p).wait()
                if return_lse:
                    dma_l(n_tasks_tc - 2, p).wait()
            p_last = (n_tasks_tc - 1) % 2
            dma_o(n_tasks_tc - 1, p_last).wait()
            if return_lse:
                dma_l(n_tasks_tc - 1, p_last).wait()

        return kernel(q_hbm, kv_comp, vh_hbm, off_meta, out_loc, out_val, bp_vec)
    return run


@dataclass
class SafeCompressedKVv2:
    """Lossless container returned by `compress_kv_v2_safe`.

    Guarantees zero silent data corruption under arbitrary outlier distributions:
    either all triple-collision outliers fit within `max_ovf_task` (`is_fallback=False`,
    100% bit-exact compressed stream), or the uncompressed BF16 tensor is retained
    verbatim (`is_fallback=True`, 100% bit-exact fallback).
    """

    n_tasks_tc: int
    n_chunks: int
    subs_per_chunk: int
    max_ovf_task: int
    is_fallback: bool
    overflow_detected: bool
    retries_used: int
    max_true_overflow: int
    bp_kv: jax.Array
    kv_comp: jax.Array | None = None
    vh_hbm: jax.Array | None = None
    off_meta: jax.Array | None = None
    out_loc: jax.Array | None = None
    out_val: jax.Array | None = None
    raw_kv_bf16: jax.Array | None = None

    @property
    def nbytes(self) -> int:
        if self.is_fallback:
            assert self.raw_kv_bf16 is not None
            return int(self.raw_kv_bf16.nbytes)
        assert (
            self.kv_comp is not None
            and self.vh_hbm is not None
            and self.off_meta is not None
            and self.out_loc is not None
            and self.out_val is not None
        )
        return int(
            self.kv_comp.nbytes
            + self.vh_hbm.nbytes
            + self.off_meta.nbytes
            + self.out_loc.nbytes
            + self.out_val.nbytes
        )


_KV_SAFE_KERNEL_CACHE: dict[tuple, object] = {}


def _get_cached_kv_v2_compressor(n_tasks_tc: int, n_chunks: int, subs_per_chunk: int, max_ovf_task: int):
    key = ("enc", n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task)
    fn = _KV_SAFE_KERNEL_CACHE.get(key)
    if fn is None:
        raw_fn = build_vechash_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf_task)
        fn = jax.jit(lambda x, bp: raw_fn(x, bp_kv=bp))
        _KV_SAFE_KERNEL_CACHE[key] = fn
    return fn


def _get_cached_kv_v2_decompressor(n_tasks_tc: int, n_chunks: int, subs_per_chunk: int, max_ovf_task: int):
    key = ("dec", n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task)
    fn = _KV_SAFE_KERNEL_CACHE.get(key)
    if fn is None:
        raw_fn = build_vechash_kv_v2_decompressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf_task)
        fn = jax.jit(lambda c, vh, off, loc, val, bp: raw_fn(c, vh, off, loc, val, bp_kv=bp))
        _KV_SAFE_KERNEL_CACHE[key] = fn
    return fn


def _get_cached_kv_v2_flash_decode(
    d_head: int,
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    max_ovf_task: int,
    scale: float,
    return_lse: bool,
):
    key = ("attn", d_head, n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task, float(scale), bool(return_lse))
    fn = _KV_SAFE_KERNEL_CACHE.get(key)
    if fn is None:
        if d_head == 128:
            if return_lse:
                raise ValueError("return_lse=True is currently supported for d_head=512.")
            raw_fn = build_lanepack_flash_decode_v2(
                n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf_task, scale=scale
            )
        elif d_head == 512:
            raw_fn = build_lanepack_flash_decode_v2_d512(
                n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=max_ovf_task, scale=scale, return_lse=return_lse
            )
        else:
            raise ValueError(f"Unsupported head dimension d_head={d_head} (expected 128 or 512).")
        fn = jax.jit(lambda q, c, vh, off, loc, val, bp: raw_fn(q, c, vh, off, loc, val, bp_kv=bp))
        _KV_SAFE_KERNEL_CACHE[key] = fn
    return fn


def _get_cached_raw_fallback_attention(
    d_head: int,
    n_tasks_tc: int,
    n_chunks: int,
    subs_per_chunk: int,
    scale: float,
    return_lse: bool,
):
    """Exact chunked online-softmax attention over raw BF16 KV chunks when overflow fallback is active."""
    key = ("raw_attn", d_head, n_tasks_tc, n_chunks, subs_per_chunk, float(scale), bool(return_lse))
    fn = _KV_SAFE_KERNEL_CACHE.get(key)
    if fn is not None:
        return fn

    scale_f32 = jnp.float32(scale)

    @jax.jit
    def run_raw(q_hbm: jax.Array, kv_raw: jax.Array):
        q_f32 = q_hbm.astype(jnp.float32)
        m_init = jnp.full((2, n_tasks_tc, 16, 1), -1e30, dtype=jnp.float32)
        l_init = jnp.zeros((2, n_tasks_tc, 16, 1), dtype=jnp.float32)
        a_init = jnp.zeros((2, n_tasks_tc, 16, d_head), dtype=jnp.float32)

        def chunk_step(ci, state):
            m_i, l_i, a_i = state
            kv_c = kv_raw[:, :, ci].reshape(2, n_tasks_tc, subs_per_chunk, 2, 4, 128, 128)
            if d_head == 128:
                k_c = kv_c[:, :, :, 0].transpose(0, 1, 2, 3, 5, 4).reshape(2, n_tasks_tc, subs_per_chunk * 512, 128)
                v_c = kv_c[:, :, :, 1].reshape(2, n_tasks_tc, subs_per_chunk * 512, 128)
            else:
                k_c = kv_c[:, :, :, 0].transpose(0, 1, 2, 5, 3, 4).reshape(2, n_tasks_tc, subs_per_chunk * 128, 512)
                v_c = kv_c[:, :, :, 1].transpose(0, 1, 2, 4, 3, 5).reshape(2, n_tasks_tc, subs_per_chunk * 128, 512)
            s = jnp.einsum("ctqd,ctpd->ctqp", q_f32, k_c.astype(jnp.float32)) * scale_f32
            m_blk = jnp.max(s, axis=-1, keepdims=True)
            m_new = jnp.maximum(m_i, m_blk)
            alpha = jnp.exp(m_i - m_new)
            p = jnp.exp(s - m_new)
            l_new = l_i * alpha + jnp.sum(p, axis=-1, keepdims=True)
            p_bf = p.astype(jnp.bfloat16)
            pv = jnp.einsum("ctqp,ctpd->ctqd", p_bf.astype(jnp.float32), v_c.astype(jnp.float32))
            return (m_new, l_new, a_i * alpha + pv)

        m_f, l_f, a_f = jax.lax.fori_loop(0, n_chunks, chunk_step, (m_init, l_init, a_init))
        out_f32 = a_f / l_f
        if return_lse:
            lse = jnp.broadcast_to(m_f + jnp.log(l_f), (2, n_tasks_tc, 16, 128))
            return out_f32, lse
        return out_f32.astype(jnp.bfloat16)

    _KV_SAFE_KERNEL_CACHE[key] = run_raw
    return run_raw


def compress_kv_v2_safe(
    kv_raw: jax.Array,
    base_exp_k: int | None = None,
    base_exp_v: int | None = None,
    *,
    bp_kv: jax.Array | None = None,
    max_ovf_task: int = 256,
    max_retries: int = 2,
    max_smem_ovf: int = 4096,
    fallback_to_raw: bool = True,
) -> SafeCompressedKVv2:
    """Lossless online KV v2 compression with deterministic overflow retry and raw BF16 fallback.

    Checks the kernel's `overflow_flag` after compression. If triple-collision overflow exceeds
    `max_ovf_task`:
      1. Retries up to `max_retries` times with an enlarged overflow buffer sized from the exact
         observed `true_overflow_count`, provided it fits within `max_smem_ovf`.
      2. If overflow still exceeds `max_smem_ovf` (or `max_retries` is exhausted):
         - When `fallback_to_raw=True` (default): retains uncompressed `kv_raw` verbatim
           (`is_fallback=True`), preserving 100% bit-exact lossless recovery.
         - When `fallback_to_raw=False`: raises `RuntimeError` so truncated data is never consumed.
    """
    if kv_raw.ndim != 5 or kv_raw.shape[0] != 2 or kv_raw.shape[4] != 128 or kv_raw.shape[3] % 1024 != 0:
        raise ValueError(
            f"Expected kv_raw shape (2, n_tasks_tc, n_chunks, subs_per_chunk * 1024, 128), got {kv_raw.shape}"
        )
    _, n_tasks_tc, n_chunks, raw_rows, _ = kv_raw.shape
    subs_per_chunk = raw_rows // 1024
    bp_vec = _resolve_bp_kv(None, None, base_exp_k, base_exp_v, bp_kv)
    if hasattr(kv_raw, "devices"):
        devs = list(kv_raw.devices())
        if len(devs) == 1:
            bp_vec = jax.device_put(bp_vec, devs[0])

    cur_ovf = ((int(max_ovf_task) + 127) // 128) * 128
    max_smem_pad = ((int(max_smem_ovf) + 127) // 128) * 128
    last_true_ovf = 0
    retries_used = 0
    overflow_detected = False

    for attempt in range(max_retries + 1):
        enc_fn = _get_cached_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, cur_ovf)
        c2, vh2, off2, loc2, val2, cnt2 = enc_fn(kv_raw, bp_vec)
        cnt_np = np.asarray(cnt2)
        last_true_ovf = int(cnt_np[..., 0].max())
        ovf_flag = int(cnt_np[..., 1].max())
        if ovf_flag == 0:
            return SafeCompressedKVv2(
                n_tasks_tc=n_tasks_tc,
                n_chunks=n_chunks,
                subs_per_chunk=subs_per_chunk,
                max_ovf_task=cur_ovf,
                is_fallback=False,
                overflow_detected=overflow_detected,
                retries_used=retries_used,
                max_true_overflow=last_true_ovf,
                bp_kv=bp_vec,
                kv_comp=c2,
                vh_hbm=vh2,
                off_meta=off2,
                out_loc=loc2,
                out_val=val2,
                raw_kv_bf16=None,
            )

        overflow_detected = True
        del c2, vh2, off2, loc2, val2, cnt2
        needed_ovf = max(cur_ovf * 2, ((last_true_ovf + 127) // 128) * 128)
        if attempt < max_retries and needed_ovf <= max_smem_pad:
            cur_ovf = needed_ovf
            retries_used += 1
            continue
        break

    if not fallback_to_raw:
        raise RuntimeError(
            f"LanePack-KV v2 triple-collision overflow ({last_true_ovf} entries > max_smem_ovf={max_smem_pad}); "
            "refusing to return truncated KV because fallback_to_raw=False."
        )
    return SafeCompressedKVv2(
        n_tasks_tc=n_tasks_tc,
        n_chunks=n_chunks,
        subs_per_chunk=subs_per_chunk,
        max_ovf_task=cur_ovf,
        is_fallback=True,
        overflow_detected=True,
        retries_used=retries_used,
        max_true_overflow=last_true_ovf,
        bp_kv=bp_vec,
        raw_kv_bf16=kv_raw,
    )


def decompress_kv_v2_safe(safe_kv: SafeCompressedKVv2) -> jax.Array:
    """Bit-exact decompression for `SafeCompressedKVv2` (returns verbatim BF16 on fallback)."""
    if safe_kv.is_fallback:
        assert safe_kv.raw_kv_bf16 is not None
        return safe_kv.raw_kv_bf16
    dec_fn = _get_cached_kv_v2_decompressor(
        safe_kv.n_tasks_tc, safe_kv.n_chunks, safe_kv.subs_per_chunk, safe_kv.max_ovf_task
    )
    return dec_fn(
        safe_kv.kv_comp,
        safe_kv.vh_hbm,
        safe_kv.off_meta,
        safe_kv.out_loc,
        safe_kv.out_val,
        safe_kv.bp_kv,
    )


def flash_decode_v2_safe(
    q_hbm: jax.Array,
    safe_kv: SafeCompressedKVv2,
    *,
    scale: float,
    return_lse: bool = False,
):
    """Lossless FlashDecode over `SafeCompressedKVv2` (routes fallback caches to exact raw attention)."""
    d_head = int(q_hbm.shape[-1])
    if safe_kv.is_fallback:
        assert safe_kv.raw_kv_bf16 is not None
        raw_fn = _get_cached_raw_fallback_attention(
            d_head, safe_kv.n_tasks_tc, safe_kv.n_chunks, safe_kv.subs_per_chunk, scale, return_lse
        )
        return raw_fn(q_hbm, safe_kv.raw_kv_bf16)
    att_fn = _get_cached_kv_v2_flash_decode(
        d_head,
        safe_kv.n_tasks_tc,
        safe_kv.n_chunks,
        safe_kv.subs_per_chunk,
        safe_kv.max_ovf_task,
        scale,
        return_lse,
    )
    return att_fn(
        q_hbm,
        safe_kv.kv_comp,
        safe_kv.vh_hbm,
        safe_kv.off_meta,
        safe_kv.out_loc,
        safe_kv.out_val,
        safe_kv.bp_kv,
    )
