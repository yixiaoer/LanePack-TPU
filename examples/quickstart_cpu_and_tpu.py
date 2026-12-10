"""Minimal runnable quickstart for `lanepack` (works on CPU; automatically exercises TPU Pallas kernels if a TPU is present)."""

from __future__ import annotations

import math
import numpy as np
import jax
import jax.numpy as jnp

import lanepack as lp


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def demo_cpu_codecs() -> None:
    print("[1/2] CPU Bit-Exact Codecs (LanePack-F12 v2 & LanePack-HZ224 + ZMO)")
    rng = np.random.default_rng(42)
    w_dense = f32_to_bf16_u16(rng.standard_normal((256, 256)).astype(np.float32) * 0.04)
    w_sparse = w_dense.copy()
    w_sparse[rng.random(w_sparse.shape) < 0.50] = np.uint16(0)

    enc_f12 = lp.encode_f12_cpu(w_dense, bit_aligned=True)
    assert np.array_equal(w_dense, lp.decode_f12_cpu(enc_f12))

    enc_hz_d = lp.encode_hz_cpu(w_dense, variant="hz224")
    assert np.array_equal(w_dense, lp.decode_hz_cpu(enc_hz_d))

    enc_hz_s = lp.encode_hz_cpu(w_sparse, variant="hz224")
    assert np.array_equal(w_sparse, lp.decode_hz_cpu(enc_hz_s))
    aud = lp.audit_hz_compression(w_sparse)

    print(f"      Dense  F12 v2 : {100 * enc_f12.ratio:.2f}% | bit-exact=True")
    print(f"      Dense  HZ224  : {100 * enc_hz_d.ratio:.2f}% | bit-exact=True")
    print(
        f"      50% Zero HZ224: {100 * enc_hz_s.ratio:.2f}% "
        f"(vs DFloat11 exp-only LB {100 * aud['df11_lb']:.2f}%) | bit-exact=True"
    )


def demo_tpu_kernels() -> None:
    backend = jax.default_backend()
    if backend != "tpu":
        print(f"[2/2] Skipping TPU Pallas kernel demo (current JAX backend: {backend}).")
        return

    print(f"[2/2] TPU Megacore Pallas Demo on {jax.devices()[0]} (LanePack-GEMM v4 InReg-VecHash)")
    rng = np.random.default_rng(7)
    # Use n_panels=8 (h_tile=512 -> 1024-wide Gate+Up tile, n_tile_dn=1024) so VecHash's 20-row header
    # amortizes to 3.9% (total weight footprint ~78.9%, -21.1% HBM). Smaller tiles (e.g. n_panels=4)
    # increase the fixed header share to ~83%.
    M, d_model, d_ff = 16, 2048, 4096
    x = jnp.asarray(rng.standard_normal((M, d_model), dtype=np.float32) * 0.5, dtype=jnp.bfloat16)
    pre_w = rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32)
    g = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) / math.sqrt(d_model), dtype=jnp.bfloat16)
    u = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) / math.sqrt(d_model), dtype=jnp.bfloat16)
    d = jnp.asarray(rng.standard_normal((d_ff, d_model), dtype=np.float32) / math.sqrt(d_ff), dtype=jnp.bfloat16)

    g_u16 = np.asarray(jax.lax.bitcast_convert_type(g, jnp.uint16))
    u_u16 = np.asarray(jax.lax.bitcast_convert_type(u, jnp.uint16))
    d_u16 = np.asarray(jax.lax.bitcast_convert_type(d, jnp.uint16))
    eg, ed = lp.encode_fused_mlp_layer(g_u16, u_u16, d_u16, 512, 512, 512, 1024, vechash=True)
    gu_w, gns, gmp, b_gu = lp.stack_f12_weights([eg])
    dn_w, dns, dmp, b_dn = lp.stack_f12_weights([ed])
    pw_tile = jax.device_put(np.broadcast_to(pre_w[None, None, :], (1, 8, d_model)).copy())
    li_hbm = jax.device_put(np.zeros((128,), dtype=np.int32))

    kern = jax.jit(lp.build_fused_mlp_kernel(M, d_model, d_ff, 512, 512, 512, 1024, gns, gmp, dns, dmp, vechash=True))
    y_lp = kern(x, pw_tile, *gu_w, *dn_w, li_hbm)
    jax.block_until_ready(y_lp)
    raw_b = (g_u16.nbytes + u_u16.nbytes + d_u16.nbytes)
    print(f"      LanePack-GEMM v4 executed cleanly | Weight footprint: {100*(b_gu+b_dn)/raw_b:.2f}% | out shape={y_lp.shape}")


if __name__ == "__main__":
    demo_cpu_codecs()
    demo_tpu_kernels()
