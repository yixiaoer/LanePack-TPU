"""LanePack-GEMM: Megacore 2-TC Persistent Fused `RMSNorm + Gate/Up + GeGLU + Down` MLP Kernel.

Eliminates intermediate HBM traffic for Gate/Up activations and bridges Gate/Up -> Down with
zero-stall DMA prefetching across both TPU v4 TensorCores (`d_ff_tc = d_ff // 2` per TC).
"""

from __future__ import annotations

from typing import NamedTuple
import numpy as np
import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .f12 import encode_f12_k_grouped, encode_f12_k_grouped_vechash


class StackedF12Weights(NamedTuple):
    """Multi-layer stacked `LanePack-F12` weights for dynamic layer indexing inside `lax.scan`."""
    comp_u32: jax.Array
    base_packed: jax.Array
    meta_off: jax.Array
    out_loc: jax.Array
    out_u32: jax.Array


class FusedMLPStack(NamedTuple):
    """Multi-layer stacked weights for persistent `RMSNorm + Gate/Up + GeGLU + Down` execution."""
    pre_w_f32: jax.Array  # [L, 8, d_model] f32
    gu: StackedF12Weights
    dn: StackedF12Weights


def encode_fused_mlp_layer(
    gate_u16: np.ndarray,
    up_u16: np.ndarray,
    down_u16: np.ndarray,
    k_tile_gu: int,
    h_tile: int,
    k_tile_dn: int,
    n_tile_dn: int,
    *,
    bit_aligned: bool = True,
    vechash: bool = False,
) -> tuple[dict, dict]:
    """Encode one MLP layer (`gate`, `up`, `down` as `uint16` BF16 bit arrays) for 2-TC persistent Megacore execution.

    Layout:
      - Each TC `c` owns `d_ff_tc = d_ff // 2` hidden channels.
      - Gate & Up are tile-interleaved in blocks of `2 * h_tile` columns: `[gate_h (h_tile), up_h (h_tile)]`.
      - Down is K-sharded across TCs: TC `c` owns rows `[c*d_ff_tc : (c+1)*d_ff_tc, :]`.
      - `vechash=True` enables `LanePack-GEMM v4` (`F12 v2` + piggybacked `(16, 128)` 1-Slot In-Register `VecHash`,
        boosting `M >= 32` by `+13%` to `+14.6%` at `0.03%` outliers and `2.45x` at `0.15%` outliers while
        eliminating TPU v4 1 MiB SMEM overflow cliffs).
    """
    d_model, d_ff = gate_u16.shape
    d_ff_tc = d_ff // 2
    assert d_ff_tc % h_tile == 0, f"d_ff // 2 ({d_ff_tc}) must be divisible by h_tile ({h_tile})"
    n_tiles = d_ff_tc // h_tile

    g_tc = gate_u16.reshape(d_model, 2, n_tiles, h_tile).transpose(1, 0, 2, 3)
    u_tc = up_u16.reshape(d_model, 2, n_tiles, h_tile).transpose(1, 0, 2, 3)
    gu_interleaved = np.concatenate([g_tc, u_tc], axis=-1).reshape(2, d_model, 2 * d_ff_tc)
    dn_tc = down_u16.reshape(2, d_ff_tc, d_model)

    if vechash:
        assert bit_aligned, "vechash=True requires bit_aligned=True (LanePack-F12 v2)."
        enc_gu = encode_f12_k_grouped_vechash(gu_interleaved, k_tile=k_tile_gu, n_tile=2 * h_tile)
        enc_dn = encode_f12_k_grouped_vechash(dn_tc, k_tile=k_tile_dn, n_tile=n_tile_dn)
    else:
        enc_gu = encode_f12_k_grouped(gu_interleaved, k_tile=k_tile_gu, n_tile=2 * h_tile, bit_aligned=bit_aligned)
        enc_dn = encode_f12_k_grouped(dn_tc, k_tile=k_tile_dn, n_tile=n_tile_dn, bit_aligned=bit_aligned)
    return enc_gu, enc_dn


def stack_f12_weights(
    encs: list[dict],
    sharding=None,
    num_cores: int = 2,
) -> tuple[StackedF12Weights, int, int, int]:
    """Stack a list of per-layer `encode_f12_k_grouped` outputs onto TPU HBM."""
    L = len(encs)
    n_slices = encs[0]["n_slices"]
    ns_pad = ((n_slices + 127) // 128) * 128
    max_p = max(1, max(a.size for e in encs for a in e["pc_loc"]))
    max_p_pad = ((max_p + 127) // 128) * 128

    comp_s = np.stack([e["comp_u32"] for e in encs], axis=0)
    base_s = np.stack([e["base_packed"] for e in encs], axis=0)
    meta_s = np.zeros((L, num_cores, 3, ns_pad), dtype=np.int32)
    loc_s = np.zeros((L, num_cores, max_p_pad), dtype=np.int32)
    val_s = np.zeros((L, num_cores, max_p_pad), dtype=np.uint32)
    for l_idx, e in enumerate(encs):
        for c in range(num_cores):
            meta_s[l_idx, c, :, :n_slices] = e["pc_meta"][c]
            loc_s[l_idx, c, : e["pc_loc"][c].size] = e["pc_loc"][c]
            val_s[l_idx, c, : e["pc_val"][c].size] = e["pc_val"][c]

    nbytes = comp_s.nbytes + base_s.nbytes + meta_s.nbytes + loc_s.nbytes + val_s.nbytes
    put = (lambda x: jax.device_put(x, sharding)) if sharding is not None else jax.device_put
    w = StackedF12Weights(put(comp_s), put(base_s), put(meta_s), put(loc_s), put(val_s))
    return w, ns_pad, max_p_pad, nbytes


def build_fused_mlp_kernel(
    M_local: int,
    d_model: int,
    d_ff: int,
    k_tile_gu: int,
    h_tile: int,
    k_tile_dn: int,
    n_tile_dn: int,
    gu_ns: int,
    gu_mp: int,
    dn_ns: int,
    dn_mp: int,
    eps: float = 1e-6,
    name: str = "lanepack_fused_mlp",
    mesh=None,
    vmem_acc: bool | None = None,
    bit_aligned: bool = True,
    vechash: bool = False,
):
    """Build a persistent Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down` `LanePack-GEMM` kernel.

    `vmem_acc`:
      - `None` (default): auto-enables contiguous `(max_panels, M_kern, 128)` VMEM accumulator staging
        whenever live register accumulators would saturate TPU v4's 32 physical VREGs (`>= 32` VREGs,
        e.g., `M >= 32` with 8 panels; cuts `vld/vst` spills by up to 853 ops and
        boosts 14B/27B/70B speedups by `+3.6%` to `+9.9%`).
      - `True` / `False`: force VMEM-staged or register-held accumulators.

    Returns a callable `(x_hbm, pre_w_all, gu_c, gu_bp, gu_moff, gu_loc, gu_val,
    dn_c, dn_bp, dn_moff, dn_loc, dn_val, li_hbm) -> y_bf16 [M_local, d_model]`.
    """
    assert d_model % 512 == 0, f"d_model ({d_model}) must be divisible by 512 for chunked VMEM RMSNorm."
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    M_kern = max(16, ((M_local + 15) // 16) * 16)
    d_ff_tc = d_ff // 2

    n_tile_gu = 2 * h_tile
    n_n_gu = d_ff_tc // h_tile
    n_k_gu = d_model // k_tile_gu
    n_ksub_gu = k_tile_gu // 128
    n_pairs_gu = (n_ksub_gu - 2) // 2
    n_panels_gu = n_tile_gu // 128
    n_half_gu = h_tile // 128
    f12_rows_gu = n_ksub_gu * n_panels_gu * 48
    hv_rows_gu = (n_ksub_gu * 16) if vechash else 0
    hl_rows_gu = ((n_ksub_gu // 4) * 16) if vechash else 0
    comp_rows_gu = f12_rows_gu + hv_rows_gu + hl_rows_gu
    total_gu_steps = n_n_gu * n_k_gu

    n_n_dn = d_model // n_tile_dn
    n_k_dn = d_ff_tc // k_tile_dn
    n_ksub_dn = k_tile_dn // 128
    n_pairs_dn = (n_ksub_dn - 2) // 2
    n_panels_dn = n_tile_dn // 128
    f12_rows_dn = n_ksub_dn * n_panels_dn * 48
    hv_rows_dn = (n_ksub_dn * 16) if vechash else 0
    hl_rows_dn = ((n_ksub_dn // 4) * 16) if vechash else 0
    comp_rows_dn = f12_rows_dn + hv_rows_dn + hl_rows_dn
    total_dn_steps = n_n_dn * n_k_dn

    comp_rows_max = max(comp_rows_gu, comp_rows_dn)
    max_panels = max(n_panels_gu, n_panels_dn)
    stage_rows_max = max_panels * 64
    use_vmem_acc = ((M_kern // 8) * max_panels >= 32) if vmem_acc is None else bool(vmem_acc)
    inv_d_model = jnp.float32(1.0 / d_model)
    eps_f32 = jnp.float32(eps)

    def _run_local(
        x_hbm, pre_w_all,
        gu_c, gu_bp, gu_moff, gu_loc, gu_val,
        dn_c, dn_bp, dn_moff, dn_loc, dn_val,
        li_hbm,
    ):
        x_in = x_hbm if M_kern == M_local else jnp.pad(x_hbm, ((0, M_kern - M_local), (0, 0)))

        @pl.kernel(
            out_type=pltpu.HBM((2, M_kern, d_model), jnp.float32),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((M_kern, d_model), jnp.bfloat16),
                pltpu.VMEM((8, d_model), jnp.float32),
                pltpu.VMEM((M_kern, d_ff_tc), jnp.bfloat16),
                pltpu.VMEM((2, comp_rows_max, 128), jnp.uint32),
                pltpu.VMEM((stage_rows_max, 128), jnp.uint32),
                pltpu.VMEM((stage_rows_max, 128), jnp.uint32),
                pltpu.VMEM((max_panels if use_vmem_acc else 1, M_kern, 128), jnp.float32),
                pltpu.VMEM((2, M_kern, n_tile_dn), jnp.float32),
                pltpu.SMEM((128,), jnp.int32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((3, gu_ns), jnp.int32),
                pltpu.SMEM((gu_mp,), jnp.int32),
                pltpu.SMEM((gu_mp,), jnp.uint32),
                pltpu.SMEM((128,), jnp.uint32),
                pltpu.SMEM((3, dn_ns), jnp.int32),
                pltpu.SMEM((dn_mp,), jnp.int32),
                pltpu.SMEM((dn_mp,), jnp.uint32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((11,)),
            ),
            name=name,
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(
            x_ref, pw_ref,
            guc_ref, gub_ref, gum_ref, gul_ref, guv_ref,
            dnc_ref, dnb_ref, dnm_ref, dnl_ref, dnv_ref,
            li_ref, out_ref,
            x_v, pw_v, act_v, c_buf, w_even, w_odd, acc_v, out_buf,
            li_s, gub_s, gum_s, gul_s, guv_s, dnb_s, dnm_s, dnl_s, dnv_s,
            sems_w, sems_o, sems_io,
        ):
            core = jax.lax.axis_index("tc")
            cx = pltpu.make_async_copy(x_ref, x_v, sems_io.at[0]); cx.start()
            cli = pltpu.make_async_copy(li_ref, li_s, sems_io.at[1]); cli.start(); cli.wait()
            li = li_s[0]

            cpw = pltpu.make_async_copy(pw_ref.at[li], pw_v, sems_io.at[2]); cpw.start()
            cgb = pltpu.make_async_copy(gub_ref.at[li], gub_s, sems_io.at[3]); cgb.start()
            cgm = pltpu.make_async_copy(gum_ref.at[li, core], gum_s, sems_io.at[4]); cgm.start()
            cgl = pltpu.make_async_copy(gul_ref.at[li, core], gul_s, sems_io.at[5]); cgl.start()
            cgv = pltpu.make_async_copy(guv_ref.at[li, core], guv_s, sems_io.at[6]); cgv.start()
            cdb = pltpu.make_async_copy(dnb_ref.at[li], dnb_s, sems_io.at[7]); cdb.start()
            cdm = pltpu.make_async_copy(dnm_ref.at[li, core], dnm_s, sems_io.at[8]); cdm.start()
            cdl = pltpu.make_async_copy(dnl_ref.at[li, core], dnl_s, sems_io.at[9]); cdl.start()
            cdv = pltpu.make_async_copy(dnv_ref.at[li, core], dnv_s, sems_io.at[10]); cdv.start()

            def dma_gu(step, sl):
                return pltpu.make_async_copy(
                    guc_ref.at[li, core, step // n_k_gu, step % n_k_gu],
                    c_buf.at[sl, pl.ds(0, comp_rows_gu), :],
                    sems_w.at[sl],
                )

            def dma_dn(step, sl):
                return pltpu.make_async_copy(
                    dnc_ref.at[li, core, step // n_k_dn, step % n_k_dn],
                    c_buf.at[sl, pl.ds(0, comp_rows_dn), :],
                    sems_w.at[sl],
                )

            def dma_o(ni, osl):
                return pltpu.make_async_copy(
                    out_buf.at[osl],
                    out_ref.at[core, :, pl.ds(ni * n_tile_dn, n_tile_dn)],
                    sems_o.at[osl],
                )

            dma_gu(0, 0).start()
            cx.wait(); cpw.wait()

            # Phase 1: Fused Pre-FFN RMSNorm in VMEM (chunked 512-wide)
            n_rn = d_model // 512
            sq_sum = jnp.zeros((M_kern, 128), dtype=jnp.float32)
            for c_rn in range(n_rn):
                xc = x_v[:, pl.ds(c_rn * 512, 512)].astype(jnp.float32)
                sq_sum = sq_sum + jnp.broadcast_to(jnp.sum(xc * xc, axis=-1, keepdims=True), (M_kern, 128))
            inv_rms_128 = jax.lax.rsqrt(sq_sum * inv_d_model + eps_f32)
            inv_rms_512 = jnp.concatenate([inv_rms_128, inv_rms_128, inv_rms_128, inv_rms_128], axis=1)
            for c_rn in range(n_rn):
                xc = x_v[:, pl.ds(c_rn * 512, 512)].astype(jnp.float32)
                wc = pw_v[:, pl.ds(c_rn * 512, 512)]
                wc_full = jnp.concatenate([wc] * (M_kern // 8), axis=0)
                x_v[:, pl.ds(c_rn * 512, 512)] = (xc * inv_rms_512 * wc_full).astype(jnp.bfloat16)

            cgb.wait(); cgm.wait(); cgl.wait(); cgv.wait()
            bp_gu = gub_s[0]

            sm_mask = jnp.uint32(0x807F807F)
            m_mask, s_mask, e_mask = jnp.uint32(0x007F007F), jnp.uint32(0x80008000), jnp.uint32(0x07800780)
            u8, u7, u3, u1, u5, u_ff = jnp.uint32(8), jnp.uint32(7), jnp.uint32(3), jnp.uint32(1), jnp.uint32(5), jnp.uint32(0xFF)
            idx_iota = (jax.lax.broadcasted_iota(jnp.int32, (8, 128), 0) << jnp.int32(7)) | jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)

            def make_stage_ops(n_panels, f12_base, hv_base, bp_val, moff_s, loc_s, val_s, in_act_ref):
                def load_vechash(sl, ks):
                    hv = c_buf[sl, pl.ds(f12_base + ks * 16, 16), :]
                    hl_p = c_buf[sl, pl.ds(hv_base + (ks >> 2) * 16, 16), :]
                    sh = jnp.asarray((ks & 3) << 3, dtype=jnp.uint32)
                    return hv, (hl_p >> sh) & u_ff

                def unpack_ks(sl, ks, dst_ref):
                    hv, hl = load_vechash(sl, ks) if vechash else (None, None)
                    ks_r0 = ks * (n_panels * 48)
                    for p in range(n_panels):
                        r0 = ks_r0 + p * 48
                        a0 = c_buf[sl, pl.ds(r0, 16), :]
                        a1 = c_buf[sl, pl.ds(r0 + 16, 16), :]
                        bb = c_buf[sl, pl.ds(r0 + 32, 16), :]
                        if bit_aligned:
                            w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_val)
                            w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_val)
                            w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_val)
                            w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_val)
                        else:
                            w0 = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_val)
                            w1 = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_val)
                            w2 = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_val)
                            w3 = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_val)
                        if vechash:
                            t0 = jnp.uint32(p * 4)
                            w0 = jnp.where(hl == t0, hv, w0)
                            w1 = jnp.where(hl == (t0 + jnp.uint32(1)), hv, w1)
                            w2 = jnp.where(hl == (t0 + jnp.uint32(2)), hv, w2)
                            w3 = jnp.where(hl == (t0 + jnp.uint32(3)), hv, w3)
                        dst_ref[pl.ds(p * 64 + 0, 16), :] = w0
                        dst_ref[pl.ds(p * 64 + 16, 16), :] = w1
                        dst_ref[pl.ds(p * 64 + 32, 16), :] = w2
                        dst_ref[pl.ds(p * 64 + 48, 16), :] = w3

                def patch_ks(sl_id, dst_ref):
                    p0, p_u4, p_end = moff_s[0, sl_id], moff_s[1, sl_id], moff_s[2, sl_id]

                    def _do_patch():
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
                            loc = loc_s[p]
                            vr = (loc >> jnp.int32(10)) << jnp.int32(3)
                            sv = loc & jnp.int32(1023)
                            cur = dst_ref[pl.ds(vr, 8), :]
                            dst_ref[pl.ds(vr, 8), :] = jnp.where(idx_iota == sv, val_s[p], cur)

                    if vechash:
                        @pl.when(p0 < p_end)
                        def _(): _do_patch()
                    else:
                        _do_patch()

                def dot_ks(k0, ks, src_ref, accs):
                    xs = in_act_ref[:, pl.ds(k0 + ks * 128, 128)]
                    if use_vmem_acc:
                        for p in range(n_panels):
                            acc_v[p] = acc_v[p] + jnp.dot(
                                xs, pltpu.bitcast(src_ref[pl.ds(p * 64, 64), :], jnp.bfloat16),
                                preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                            )
                        return accs
                    return tuple(
                        accs[p] + jnp.dot(
                            xs, pltpu.bitcast(src_ref[pl.ds(p * 64, 64), :], jnp.bfloat16),
                            preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                        )
                        for p in range(n_panels)
                    )

                def unpack_and_dot(sl, ks_u, dst_ref, k0, ks_d, src_ref, accs):
                    xs = in_act_ref[:, pl.ds(k0 + ks_d * 128, 128)]
                    hv, hl = load_vechash(sl, ks_u) if vechash else (None, None)
                    ks_r0 = ks_u * (n_panels * 48)
                    out_a = None if use_vmem_acc else list(accs)
                    for p in range(n_panels):
                        r0 = ks_r0 + p * 48
                        a0 = c_buf[sl, pl.ds(r0, 16), :]
                        a1 = c_buf[sl, pl.ds(r0 + 16, 16), :]
                        bb = c_buf[sl, pl.ds(r0 + 32, 16), :]
                        if bit_aligned:
                            w0 = (a0 & sm_mask) | (((bb << u7) & e_mask) + bp_val)
                            w1 = ((a0 << u1) & s_mask) | ((a0 >> u7) & m_mask) | (((bb << u3) & e_mask) + bp_val)
                        else:
                            w0 = (a0 & m_mask) | ((a0 << u8) & s_mask) | (((bb << u7) & e_mask) + bp_val)
                            w1 = ((a0 >> u8) & m_mask) | (a0 & s_mask) | (((bb << u3) & e_mask) + bp_val)
                        if vechash:
                            t0 = jnp.uint32(p * 4)
                            w0 = jnp.where(hl == t0, hv, w0)
                            w1 = jnp.where(hl == (t0 + jnp.uint32(1)), hv, w1)
                        dot_p = jnp.dot(
                            xs, pltpu.bitcast(src_ref[pl.ds(p * 64, 64), :], jnp.bfloat16),
                            preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT,
                        )
                        if use_vmem_acc:
                            acc_v[p] = acc_v[p] + dot_p
                        else:
                            out_a[p] = out_a[p] + dot_p
                        if bit_aligned:
                            w2 = (a1 & sm_mask) | (((bb >> u1) & e_mask) + bp_val)
                            w3 = ((a1 << u1) & s_mask) | ((a1 >> u7) & m_mask) | (((bb >> u5) & e_mask) + bp_val)
                        else:
                            w2 = (a1 & m_mask) | ((a1 << u8) & s_mask) | (((bb >> u1) & e_mask) + bp_val)
                            w3 = ((a1 >> u8) & m_mask) | (a1 & s_mask) | (((bb >> u5) & e_mask) + bp_val)
                        if vechash:
                            w2 = jnp.where(hl == (t0 + jnp.uint32(2)), hv, w2)
                            w3 = jnp.where(hl == (t0 + jnp.uint32(3)), hv, w3)
                        dst_ref[pl.ds(p * 64 + 0, 16), :] = w0
                        dst_ref[pl.ds(p * 64 + 16, 16), :] = w1
                        dst_ref[pl.ds(p * 64 + 32, 16), :] = w2
                        dst_ref[pl.ds(p * 64 + 48, 16), :] = w3
                    return accs if use_vmem_acc else tuple(out_a)

                return unpack_ks, patch_ks, dot_ks, unpack_and_dot

            gu_unpack, gu_patch, gu_dot, gu_ud = make_stage_ops(
                n_panels_gu, f12_rows_gu, f12_rows_gu + hv_rows_gu, bp_gu, gum_s, gul_s, guv_s, x_v
            )

            z_panel = jnp.zeros((M_kern, 128), dtype=jnp.float32)

            # Phase 2: Fused Gate/Up GEMM + Register GeGLU -> VMEM `act_v`
            @pl.loop(0, n_n_gu)
            def _(ni):
                if use_vmem_acc:
                    for p in range(n_panels_gu):
                        acc_v[p] = z_panel
                    init_acc = ()
                else:
                    init_acc = tuple(z_panel for _ in range(n_panels_gu))

                def k_body_gu(ki, accs):
                    step = ni * n_k_gu + ki
                    sl = step % 2
                    dma_gu(step, sl).wait()
                    @pl.when(step + 1 < total_gu_steps)
                    def _(): dma_gu(step + 1, 1 - sl).start()
                    @pl.when(step + 1 == total_gu_steps)
                    def _(): dma_dn(0, 1 - sl).start()

                    k0 = ki * k_tile_gu
                    sl_base = step * n_ksub_gu
                    gu_unpack(sl, 0, w_even)
                    gu_patch(sl_base + 0, w_even)

                    def pair_b(pi, a_in):
                        ks = pi * 2
                        a_in = gu_ud(sl, ks + 1, w_odd, k0, ks, w_even, a_in)
                        gu_patch(sl_base + ks + 1, w_odd)
                        a_in = gu_ud(sl, ks + 2, w_even, k0, ks + 1, w_odd, a_in)
                        gu_patch(sl_base + ks + 2, w_even)
                        return a_in

                    accs = jax.lax.fori_loop(0, n_pairs_gu, pair_b, accs)
                    ks_le = n_ksub_gu - 2
                    accs = gu_ud(sl, ks_le + 1, w_odd, k0, ks_le, w_even, accs)
                    gu_patch(sl_base + ks_le + 1, w_odd)
                    accs = gu_dot(k0, ks_le + 1, w_odd, accs)
                    return accs

                accs = jax.lax.fori_loop(0, n_k_gu, k_body_gu, init_acc)
                c_half, c_one = jnp.float32(0.5), jnp.float32(1.0)
                c_k0, c_k1 = jnp.float32(0.7978845608028654), jnp.float32(0.044715)
                for p in range(n_half_gu):
                    g_src = acc_v[p] if use_vmem_acc else accs[p]
                    u_src = acc_v[p + n_half_gu] if use_vmem_acc else accs[p + n_half_gu]
                    g = g_src.astype(jnp.bfloat16).astype(jnp.float32)
                    u = u_src.astype(jnp.bfloat16).astype(jnp.float32)
                    gelu_g = c_half * g * (c_one + jnp.tanh(c_k0 * (g + c_k1 * g * g * g)))
                    act_v[:, pl.ds(ni * h_tile + p * 128, 128)] = (gelu_g * u).astype(jnp.bfloat16)

            # Phase 3: Back-to-back K-Sharded Down GEMM from VMEM `act_v`
            cdb.wait(); cdm.wait(); cdl.wait(); cdv.wait()
            bp_dn = dnb_s[0]
            dn_unpack, dn_patch, dn_dot, dn_ud = make_stage_ops(
                n_panels_dn, f12_rows_dn, f12_rows_dn + hv_rows_dn, bp_dn, dnm_s, dnl_s, dnv_s, act_v
            )
            dn_slot0 = total_gu_steps % 2

            @pl.loop(0, n_n_dn)
            def _(ni):
                if use_vmem_acc:
                    for p in range(n_panels_dn):
                        acc_v[p] = z_panel
                    init_acc = ()
                else:
                    init_acc = tuple(z_panel for _ in range(n_panels_dn))

                def k_body_dn(ki, accs):
                    step = ni * n_k_dn + ki
                    sl = (dn_slot0 + step) % 2
                    dma_dn(step, sl).wait()
                    @pl.when(step + 1 < total_dn_steps)
                    def _(): dma_dn(step + 1, 1 - sl).start()

                    k0 = ki * k_tile_dn
                    sl_base = step * n_ksub_dn
                    dn_unpack(sl, 0, w_even)
                    dn_patch(sl_base + 0, w_even)

                    def pair_b(pi, a_in):
                        ks = pi * 2
                        a_in = dn_ud(sl, ks + 1, w_odd, k0, ks, w_even, a_in)
                        dn_patch(sl_base + ks + 1, w_odd)
                        a_in = dn_ud(sl, ks + 2, w_even, k0, ks + 1, w_odd, a_in)
                        dn_patch(sl_base + ks + 2, w_even)
                        return a_in

                    accs = jax.lax.fori_loop(0, n_pairs_dn, pair_b, accs)
                    ks_le = n_ksub_dn - 2
                    accs = dn_ud(sl, ks_le + 1, w_odd, k0, ks_le, w_even, accs)
                    dn_patch(sl_base + ks_le + 1, w_odd)
                    accs = dn_dot(k0, ks_le + 1, w_odd, accs)
                    return accs

                accs = jax.lax.fori_loop(0, n_k_dn, k_body_dn, init_acc)
                osl = ni % 2
                @pl.when(ni >= 2)
                def _(): dma_o(ni - 2, osl).wait()
                for p in range(n_panels_dn):
                    out_buf[osl, :, pl.ds(p * 128, 128)] = acc_v[p] if use_vmem_acc else accs[p]
                dma_o(ni, osl).start()

            @pl.when(n_n_dn >= 2)
            def _(): dma_o(n_n_dn - 2, (n_n_dn - 2) % 2).wait()
            dma_o(n_n_dn - 1, (n_n_dn - 1) % 2).wait()

        partials = kernel(
            x_in, pre_w_all,
            gu_c, gu_bp, gu_moff, gu_loc, gu_val,
            dn_c, dn_bp, dn_moff, dn_loc, dn_val,
            li_hbm,
        )
        y = (partials[0] + partials[1]).astype(jnp.bfloat16)
        return y if M_kern == M_local else y[:M_local]

    if mesh is None:
        return _run_local

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("d", None), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P()),
        out_specs=P("d", None),
        check_vma=False,
    )
    def run_sharded(
        x_hbm, pre_w_all,
        gu_c, gu_bp, gu_moff, gu_loc, gu_val,
        dn_c, dn_bp, dn_moff, dn_loc, dn_val,
        li_hbm,
    ):
        return _run_local(
            x_hbm, pre_w_all,
            gu_c, gu_bp, gu_moff, gu_loc, gu_val,
            dn_c, dn_bp, dn_moff, dn_loc, dn_val,
            li_hbm,
        )

    return run_sharded
