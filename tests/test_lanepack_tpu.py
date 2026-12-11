"""End-to-End Automated Verification Suite for `src/lanepack/` on Real TPU v4 Silicon.

Verifies bit-exactness (SHA-256 / `np.array_equal`) and strict numerical parity across all 4 modules:
  1. `lanepack.f12`:  CPU FAST & Z0 codecs + Megacore 2-TC VecHash zero-CPU online TPU encoder
  2. `lanepack.hz`:   CPU Dense & Zero-Sparse (Zero-Mantissa Omission) `HZ224/HZ24` + Megacore 1,024-stream online TPU encoder
  3. `lanepack.gemm`: Persistent Megacore 2-TC `RMSNorm + Gate/Up + GeGLU + Down` MLP parity vs JAX reference
  4. `lanepack.kv`:   100% on-TPU online lossless KV compressor/decompressor (SHA-256) + `LanePack-Attention` (`D=128`, `D=512`)
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import jax
import jax.numpy as jnp

import lanepack as lp


def _f32_to_bf16_u16(x_f32: np.ndarray) -> np.ndarray:
    x_bf = jnp.asarray(x_f32, dtype=jnp.bfloat16)
    return np.asarray(jax.lax.bitcast_convert_type(x_bf, jnp.uint16))


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def test_f12_cpu_and_vechash_tpu():
    print("[1/4] Testing lanepack.f12 (CPU FAST/Z0 + TPU Megacore VecHash Online Encoder)...")
    rng = np.random.default_rng(101)
    # Mix normal weights + deliberate extreme outliers + exact ±0.0
    w_f32 = rng.standard_normal((1024, 256), dtype=np.float32) * 0.05
    w_f32.ravel()[::13] = 0.0
    w_f32.ravel()[::211] = -0.0
    w_f32.ravel()[::197] = 1e-12
    w_f32.ravel()[::389] = 4096.0
    w_u16 = _f32_to_bf16_u16(w_f32)

    for z0 in (False, True):
        enc = lp.encode_f12_cpu(w_u16, z0_mode=z0)
        rec = lp.decode_f12_cpu(enc)
        assert np.array_equal(rec, w_u16), f"F12 CPU roundtrip mismatch (z0_mode={z0})"
        assert _sha256(rec) == _sha256(w_u16)
        print(f"      CPU F12 z0_mode={str(z0):<5}: ratio={enc.ratio*100:.2f}% | outliers={enc.out_idx.size} | SHA256={_sha256(rec)} PASS")

    # TPU Megacore 2-TC VecHash online encoder test: [2, num_chunks=2, 8*chunk_blocks*64, 128]
    num_chunks, chunk_blocks = 2, 2
    raw_rows = 8 * chunk_blocks * 64
    w_tpu_f32 = rng.standard_normal((2, num_chunks, raw_rows, 128), dtype=np.float32) * 0.04
    # Inject >3 outliers in a few lanes to exercise both VecHash slots AND overflow fallback!
    w_tpu_f32[0, 0, ::64, 7] = 2048.0
    w_tpu_bf = jnp.asarray(w_tpu_f32, dtype=jnp.bfloat16)
    w_tpu_u16 = np.asarray(jax.lax.bitcast_convert_type(w_tpu_bf, jnp.uint16))
    exps = (w_tpu_u16 >> np.uint16(7)) & np.uint16(0xFF)
    h = np.bincount(exps.ravel(), minlength=256)
    cs = np.concatenate([[0], np.cumsum(h)])
    base_exp = int(np.argmax(cs[16:] - cs[:-16]))

    enc_fn = jax.jit(lp.build_vechash_online_encoder(num_chunks, chunk_blocks, base_exp, max_ovf_per_tc=2048))
    comp_c, hloc, hval, oloc, oval, ocnt = [np.asarray(x) for x in enc_fn(w_tpu_bf)]

    # Bit-exact reconstruct on CPU from Megacore VecHash output
    u32_rows_per_chunk = 4 * chunk_blocks * 64
    bp = np.uint32((base_exp << 23) | (base_exp << 7))
    m_m, s_m, e_m = np.uint32(0x007F007F), np.uint32(0x80008000), np.uint32(0x07800780)
    u8, u7, u3, u1, u5 = np.uint32(8), np.uint32(7), np.uint32(3), np.uint32(1), np.uint32(5)
    rec_u32 = np.zeros((2, num_chunks, u32_rows_per_chunk, 128), dtype=np.uint32)
    for b in range(chunk_blocks):
        a0 = comp_c[:, :, (3 * b + 0) * 64 : (3 * b + 1) * 64, :]
        a1 = comp_c[:, :, (3 * b + 1) * 64 : (3 * b + 2) * 64, :]
        bb = comp_c[:, :, (3 * b + 2) * 64 : (3 * b + 3) * 64, :]
        rec_u32[:, :, (4 * b + 0) * 64 : (4 * b + 1) * 64, :] = (a0 & m_m) | ((a0 << u8) & s_m) | (((bb << u7) & e_m) + bp)
        rec_u32[:, :, (4 * b + 1) * 64 : (4 * b + 2) * 64, :] = ((a0 >> u8) & m_m) | (a0 & s_m) | (((bb << u3) & e_m) + bp)
        rec_u32[:, :, (4 * b + 2) * 64 : (4 * b + 3) * 64, :] = (a1 & m_m) | ((a1 << u8) & s_m) | (((bb >> u1) & e_m) + bp)
        rec_u32[:, :, (4 * b + 3) * 64 : (4 * b + 4) * 64, :] = ((a1 >> u8) & m_m) | (a1 & s_m) | (((bb >> u5) & e_m) + bp)

    flat_rec = rec_u32.reshape(-1)
    for c in range(2):
        for ci in range(num_chunks):
            hl, hv = hloc[c, ci].ravel(), hval[c, ci].ravel()
            valid = hl >= 0
            flat_rec[hl[valid]] = hv[valid]
        n_ov = int(ocnt[c, 0, 0])
        if n_ov > 0:
            flat_rec[oloc[c, 0, :n_ov]] = oval[c, 0, :n_ov]

    w_ref_u32 = (
        w_tpu_u16[:, :, 0::2, :].astype(np.uint32)
        | (w_tpu_u16[:, :, 1::2, :].astype(np.uint32) << np.uint32(16))
    ).reshape(-1)
    assert np.array_equal(flat_rec, w_ref_u32), "TPU VecHash online F12 roundtrip mismatch!"
    print(f"      TPU VecHash F12: ovf_cnt={[int(ocnt[0,0,0]), int(ocnt[1,0,0])]} | SHA256={_sha256(flat_rec)} PASS")


def test_hz_cpu_and_tpu_online():
    print("[2/4] Testing lanepack.hz (CPU Dense & Zero-Sparse HZ224/HZ24 + TPU 1,024-Stream Online Encoder)...")
    rng = np.random.default_rng(202)
    # Dense Gaussian + deliberate outliers
    w_dense = rng.standard_normal((512, 256), dtype=np.float32) * 0.04
    w_dense.ravel()[::257] = 1e-10
    w_dense.ravel()[::521] = 1024.0
    w_dense_u16 = _f32_to_bf16_u16(w_dense)

    # 50% Zero-sparse tensor (activates Zero-Mantissa Omission!)
    w_sparse = w_dense.copy()
    w_sparse[rng.random(w_sparse.shape) < 0.50] = 0.0
    w_sparse_u16 = _f32_to_bf16_u16(w_sparse)

    for tag, arr in [("Dense", w_dense_u16), ("ZeroSparse50%", w_sparse_u16)]:
        for var in ("hz24", "hz224"):
            enc = lp.encode_hz_cpu(arr, variant=var)
            rec = lp.decode_hz_cpu(enc)
            assert np.array_equal(rec, arr), f"{tag} {var} CPU roundtrip mismatch!"
            print(f"      CPU {tag:<13} {var:<5}: zero_sparse={str(enc.zero_sparse):<5} ratio={enc.ratio*100:.2f}% | SHA256={_sha256(rec)} PASS")

    # Verify audit helper beats DFloat11 LB on 50% sparse tensor
    aud = lp.audit_hz_compression(w_sparse_u16)
    assert aud["zero_sparse"] and aud["hz224_ratio"] < aud["df11_lb"], f"Expected ZeroZ < DFloat11 LB, got {aud}"
    print(f"      Zero-Mantissa Omission Audit: HZ224={aud['hz224_ratio']*100:.2f}% < DFloat11_LB={aud['df11_lb']*100:.2f}% PASS")

    # TPU Megacore 1,024-stream parallel online encoder: [2, n_blk_tc=2, 1536, 128]
    n_blk_tc = 2
    w_tpu_f32 = rng.standard_normal((2, n_blk_tc, 1536, 128), dtype=np.float32) * 0.04
    w_tpu_f32[0, 0, ::128, 3] = 2048.0  # trigger overflow path too
    w_tpu_bf = jnp.asarray(w_tpu_f32, dtype=jnp.bfloat16)
    w_tpu_u16 = np.asarray(jax.lax.bitcast_convert_type(w_tpu_bf, jnp.uint16))
    for var in ("hz24", "hz224"):
        enc_fn = lp.build_hz_online_encoder_tpu(n_blk_tc, variant=var)
        out = enc_fn(w_tpu_bf)
        ok = lp.verify_hz_online_roundtrip(w_tpu_u16, out, variant=var)
        assert ok, f"TPU online {var} roundtrip mismatch!"
        print(f"      TPU 1,024-Stream Online {var:<5}: b16={int(np.asarray(out[0]))} | bit-exact=True PASS")

    # Verify full [0..255] exponent histogram search on extreme shifted scale (exp ~ 190)
    w_hi_bf = jnp.asarray(rng.standard_normal((2, n_blk_tc, 1536, 128), dtype=np.float32) * (2.0 ** 60), dtype=jnp.bfloat16)
    w_hi_u16 = np.asarray(jax.lax.bitcast_convert_type(w_hi_bf, jnp.uint16))
    out_hi = lp.build_hz_online_encoder_tpu(n_blk_tc, variant="hz224")(w_hi_bf)
    assert lp.verify_hz_online_roundtrip(w_hi_u16, out_hi, variant="hz224"), "TPU online HZ224 shifted-scale mismatch!"
    print(f"      TPU Online HZ224 Shifted-Scale (2^60): b16={int(np.asarray(out_hi[0]))} | bit-exact=True PASS")

    # Verify Megacore 2-TC TPU Pallas HZ224 Decoder (BOTH Dense AND 50% Zero-Mantissa Omission)
    w_dec_dense = _f32_to_bf16_u16(rng.standard_normal((256, 4096), dtype=np.float32) * 0.04)
    w_dec_sparse = w_dec_dense.copy()
    w_dec_sparse[rng.random(w_dec_sparse.shape) < 0.50] = np.uint16(0)
    for lbl, arr in (("Dense", w_dec_dense), ("ZeroSparse50%-ZMO", w_dec_sparse)):
        cfg = lp.encode_hz224_tpu_shard(arr)
        dec_fn = jax.jit(lp.build_hz224_decoder_tpu(cfg))
        dec_args = [jax.device_put(a) for a in lp.hz224_decoder_args(cfg)]
        dec_u32 = np.asarray(dec_fn(*dec_args))
        rec_u16 = lp.unpack_hz224_tpu_output(dec_u32, arr.shape[0], arr.shape[1])
        assert np.array_equal(rec_u16, arr), f"TPU HZ224 Pallas decoder mismatch ({lbl})!"
        print(
            f"      TPU Pallas HZ224 Decoder ({lbl:<17}): zmo={str(cfg['zero_sparse']):<5} "
            f"payload={100*cfg['payload_bytes']/cfg['raw_bytes']:.2f}% | SHA256={_sha256(rec_u16)} PASS"
        )


def test_gemm_fused_mlp_tpu():
    print("[3/4] Testing lanepack.gemm (Persistent Megacore 2-TC RMSNorm + Gate/Up + GeGLU + Down)...")
    rng = np.random.default_rng(303)
    M, d_model, d_ff = 16, 1024, 2048
    k_tile_gu, h_tile, k_tile_dn, n_tile_dn = 512, 256, 512, 512
    eps = 1e-6

    x_bf = jnp.asarray(rng.standard_normal((M, d_model), dtype=np.float32) * 0.5, dtype=jnp.bfloat16)
    pre_w = rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32)
    gate_bf = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) * (1.0 / math.sqrt(d_model)), dtype=jnp.bfloat16)
    up_bf = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) * (1.0 / math.sqrt(d_model)), dtype=jnp.bfloat16)
    down_bf = jnp.asarray(rng.standard_normal((d_ff, d_model), dtype=np.float32) * (1.0 / math.sqrt(d_ff)), dtype=jnp.bfloat16)

    # JAX reference
    x_f32 = x_bf.astype(jnp.float32)
    h_ref = (x_f32 * jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps) * jnp.asarray(pre_w)).astype(jnp.bfloat16)
    g_ref = jnp.dot(h_ref, gate_bf, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
    u_ref = jnp.dot(h_ref, up_bf, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
    act_ref = (0.5 * g_ref * (1.0 + jnp.tanh(0.7978845608028654 * (g_ref + 0.044715 * g_ref**3))) * u_ref).astype(jnp.bfloat16)
    y_ref = jnp.dot(act_ref, down_bf, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    # Encode & run persistent LanePack-GEMM v3 (CSR-RMW) and v4 (In-Register VecHash)
    g_u16 = np.asarray(jax.lax.bitcast_convert_type(gate_bf, jnp.uint16))
    u_u16 = np.asarray(jax.lax.bitcast_convert_type(up_bf, jnp.uint16))
    d_u16 = np.asarray(jax.lax.bitcast_convert_type(down_bf, jnp.uint16))
    enc_gu_v3, enc_dn_v3 = lp.encode_fused_mlp_layer(g_u16, u_u16, d_u16, k_tile_gu, h_tile, k_tile_dn, n_tile_dn, vechash=False)
    enc_gu_v4, enc_dn_v4 = lp.encode_fused_mlp_layer(g_u16, u_u16, d_u16, k_tile_gu, h_tile, k_tile_dn, n_tile_dn, vechash=True)
    gu_w3, gu_ns3, gu_mp3, _ = lp.stack_f12_weights([enc_gu_v3])
    dn_w3, dn_ns3, dn_mp3, _ = lp.stack_f12_weights([enc_dn_v3])
    gu_w4, gu_ns4, gu_mp4, _ = lp.stack_f12_weights([enc_gu_v4])
    dn_w4, dn_ns4, dn_mp4, _ = lp.stack_f12_weights([enc_dn_v4])
    pre_w_tile = jax.device_put(np.broadcast_to(pre_w[None, None, :], (1, 8, d_model)).copy())
    li_hbm = jax.device_put(np.zeros((128,), dtype=np.int32))

    y_ref_np = np.asarray(y_ref, dtype=np.float32)
    for vmem_acc in (False, True):
        k_v3 = jax.jit(lp.build_fused_mlp_kernel(
            M, d_model, d_ff, k_tile_gu, h_tile, k_tile_dn, n_tile_dn,
            gu_ns3, gu_mp3, dn_ns3, dn_mp3, eps=eps,
            name=f"test_lp_fused_mlp_v3_va{int(vmem_acc)}", vmem_acc=vmem_acc, vechash=False,
        ))
        k_v4 = jax.jit(lp.build_fused_mlp_kernel(
            M, d_model, d_ff, k_tile_gu, h_tile, k_tile_dn, n_tile_dn,
            gu_ns4, gu_mp4, dn_ns4, dn_mp4, eps=eps,
            name=f"test_lp_fused_mlp_v4_va{int(vmem_acc)}", vmem_acc=vmem_acc, vechash=True,
        ))
        y_v3_np = np.asarray(k_v3(x_bf, pre_w_tile, *gu_w3, *dn_w3, li_hbm), dtype=np.float32)
        y_v4_np = np.asarray(k_v4(x_bf, pre_w_tile, *gu_w4, *dn_w4, li_hbm), dtype=np.float32)
        rel_l2 = float(np.linalg.norm(y_v3_np - y_ref_np) / (np.linalg.norm(y_ref_np) + 1e-12))
        diff_34 = float(np.max(np.abs(y_v4_np - y_v3_np)))
        assert rel_l2 < 1e-2, f"Fused MLP (vmem_acc={vmem_acc}) parity failure: relL2={rel_l2:.3e}"
        assert diff_34 == 0.0, f"Fused MLP v4 VecHash vs v3 bit-exact mismatch: {diff_34:.3e}"
        print(f"      Fused MLP [M={M}, d={d_model}, ff={d_ff}, vmem_acc={str(vmem_acc):<5}]: relL2={rel_l2:.3e}, max|v4-v3|={diff_34:.1e} (BIT-EXACT) PASS")


def test_kv_and_attention_tpu():
    print("[4/4] Testing lanepack.kv (Online Lossless KV Compressor/Decompressor + LanePack-Attention D=128 & D=512)...")
    rng = np.random.default_rng(404)

    # --- D=128 (P = 2048 = 2 chunks x 2 sub-blocks x 512 tokens) ---
    n_tasks_tc, n_chunks, subs_per_chunk = 2, 2, 2
    P_ctx = n_chunks * subs_per_chunk * 512
    K_raw = jnp.asarray(rng.standard_normal((2, n_tasks_tc, P_ctx, 128), dtype=np.float32) * 0.4, dtype=jnp.bfloat16)
    V_raw = jnp.asarray(rng.standard_normal((2, n_tasks_tc, P_ctx, 128), dtype=np.float32) * 0.4, dtype=jnp.bfloat16)
    Q_raw = jnp.asarray(rng.standard_normal((2, n_tasks_tc, 16, 128), dtype=np.float32) * 0.5, dtype=jnp.bfloat16)

    # Pack alternating [K_T (4 panels of 128x128), V (4 panels of 128x128)]
    K_blk = K_raw.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 4, 128, 128).transpose(0, 1, 2, 3, 4, 6, 5).reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 512, 128)
    V_blk = V_raw.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 512, 128)
    kv_raw = jnp.stack([K_blk, V_blk], axis=4).reshape(2, n_tasks_tc, n_chunks, subs_per_chunk * 2 * 512, 128)

    def best_base(arr):
        u16 = np.asarray(jax.lax.bitcast_convert_type(arr, jnp.uint16))
        h = np.bincount(((u16 >> np.uint16(7)) & np.uint16(0xFF)).ravel(), minlength=256)
        cs = np.concatenate([[0], np.cumsum(h)])
        return int(np.argmax(cs[16:] - cs[:-16]))

    bk, bv = best_base(K_raw), best_base(V_raw)
    max_out = max(2048, P_ctx // 4)
    comp_fn = jax.jit(lp.build_online_kv_compressor(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, max_out))
    dec_fn = jax.jit(lp.build_online_kv_decompressor(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, max_out))
    kv_c, off_m, out_l, out_v, cnt = comp_fn(kv_raw)
    kv_rec = dec_fn(kv_c, off_m, out_l, out_v)
    raw_u16 = np.asarray(jax.lax.bitcast_convert_type(kv_raw, jnp.uint16))
    rec_u16 = np.asarray(jax.lax.bitcast_convert_type(kv_rec, jnp.uint16))
    assert np.array_equal(raw_u16, rec_u16), "KV online compressor/decompressor roundtrip mismatch!"
    print(f"      KV Online Roundtrip (D=128, P={P_ctx}): max_out={int(np.asarray(cnt).max())} | SHA256={_sha256(rec_u16)} PASS")

    scale128 = 1.0 / math.sqrt(128.0)
    att_fn = jax.jit(lp.build_lanepack_flash_decode(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, max_out, scale128))
    o_lp = np.asarray(att_fn(Q_raw, kv_c, off_m, out_l, out_v), dtype=np.float32)
    s_ref = jnp.einsum("ctqd,ctpd->ctqp", Q_raw.astype(jnp.float32), K_raw.astype(jnp.float32)) * scale128
    p_ref = jax.nn.softmax(s_ref, axis=-1).astype(jnp.bfloat16)
    o_ref = np.asarray(jnp.einsum("ctqp,ctpd->ctqd", p_ref.astype(jnp.float32), V_raw.astype(jnp.float32)).astype(jnp.bfloat16), dtype=np.float32)
    max_d128 = float(np.max(np.abs(o_lp - o_ref)))
    assert max_d128 < 2e-2, f"LanePack-Attention D=128 mismatch: max|diff|={max_d128}"
    print(f"      LanePack-Attention D=128 (P={P_ctx}): max|diff vs XLA|={max_d128:.3e} PASS")

    # --- D=512 (P = 512 = 2 chunks x 2 sub-blocks x 128 tokens) ---
    P512 = n_chunks * subs_per_chunk * 128
    K5 = jnp.asarray(rng.standard_normal((2, n_tasks_tc, P512, 512), dtype=np.float32) * 0.4, dtype=jnp.bfloat16)
    V5 = jnp.asarray(rng.standard_normal((2, n_tasks_tc, P512, 512), dtype=np.float32) * 0.4, dtype=jnp.bfloat16)
    Q5 = jnp.asarray(rng.standard_normal((2, n_tasks_tc, 16, 512), dtype=np.float32) * 0.5, dtype=jnp.bfloat16)
    K5_blk = K5.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 128, 4, 128).transpose(0, 1, 2, 3, 5, 6, 4).reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 512, 128)
    V5_blk = V5.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 128, 4, 128).transpose(0, 1, 2, 3, 5, 4, 6).reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 512, 128)
    kv5_raw = jnp.stack([K5_blk, V5_blk], axis=4).reshape(2, n_tasks_tc, n_chunks, subs_per_chunk * 2 * 512, 128)
    bk5, bv5 = best_base(K5), best_base(V5)
    comp5 = jax.jit(lp.build_online_kv_compressor(n_tasks_tc, n_chunks, subs_per_chunk, bk5, bv5, max_out))
    kv5_c, off5, loc5, val5, _ = comp5(kv5_raw)
    scale512 = 1.0 / math.sqrt(512.0)
    att5 = jax.jit(lp.build_lanepack_flash_decode_d512(n_tasks_tc, n_chunks, subs_per_chunk, bk5, bv5, max_out, scale512))
    o5_lp = np.asarray(att5(Q5, kv5_c, off5, loc5, val5), dtype=np.float32)
    s5_ref = jnp.einsum("ctqd,ctpd->ctqp", Q5.astype(jnp.float32), K5.astype(jnp.float32)) * scale512
    p5_ref = jax.nn.softmax(s5_ref, axis=-1).astype(jnp.bfloat16)
    o5_ref = np.asarray(jnp.einsum("ctqp,ctpd->ctqd", p5_ref.astype(jnp.float32), V5.astype(jnp.float32)).astype(jnp.bfloat16), dtype=np.float32)
    max_d512 = float(np.max(np.abs(o5_lp - o5_ref)))
    assert max_d512 < 2e-2, f"LanePack-Attention D=512 mismatch: max|diff|={max_d512}"
    print(f"      LanePack-Attention D=512 (P={P512}): max|diff vs XLA|={max_d512:.3e} PASS")

    # --- LanePack-KV v2 & LanePack-Attention v2 (2-Slot In-Reg VecHash + 28-op F12 v2) ---
    comp_v2 = jax.jit(lp.build_vechash_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, 256))
    dec_v2 = jax.jit(lp.build_vechash_kv_v2_decompressor(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, 256))
    c2, vh2, off2, loc2, val2, cnt2 = comp_v2(kv_raw)
    kv_rec2 = dec_v2(c2, vh2, off2, loc2, val2)
    rec2_u16 = np.asarray(jax.lax.bitcast_convert_type(kv_rec2, jnp.uint16))
    assert np.array_equal(raw_u16, rec2_u16), "KV v2 VecHash roundtrip mismatch!"
    att_v2 = jax.jit(lp.build_lanepack_flash_decode_v2(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, 256, scale128))
    o_v2 = np.asarray(att_v2(Q_raw, c2, vh2, off2, loc2, val2), dtype=np.float32)
    assert float(np.max(np.abs(o_v2 - o_lp))) == 0.0, "Attention v2 vs v1 D=128 diff != 0"
    print(f"      KV v2 (VecHash+F12v2) D=128: ovf={int(np.asarray(cnt2)[...,0].sum())} | SHA256={_sha256(rec2_u16)} | Attn v2 vs v1 diff=0.0e+00 PASS")

    comp5_v2 = jax.jit(lp.build_vechash_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, bk5, bv5, 256))
    c5_2, vh5_2, off5_2, loc5_2, val5_2, cnt5_2 = comp5_v2(kv5_raw)
    att5_v2 = jax.jit(lp.build_lanepack_flash_decode_v2_d512(n_tasks_tc, n_chunks, subs_per_chunk, bk5, bv5, 256, scale512))
    o5_v2 = np.asarray(att5_v2(Q5, c5_2, vh5_2, off5_2, loc5_2, val5_2), dtype=np.float32)
    assert float(np.max(np.abs(o5_v2 - o5_lp))) == 0.0, "Attention v2 vs v1 D=512 diff != 0"
    att5_v2_lse = jax.jit(lp.build_lanepack_flash_decode_v2_d512(n_tasks_tc, n_chunks, subs_per_chunk, bk5, bv5, 256, scale512, return_lse=True))
    o5_f32, lse5 = att5_v2_lse(Q5, c5_2, vh5_2, off5_2, loc5_2, val5_2)
    assert float(np.max(np.abs(np.asarray(o5_f32.astype(jnp.bfloat16), dtype=np.float32) - o5_v2))) == 0.0
    lse5_ref = np.asarray(jax.scipy.special.logsumexp(s5_ref, axis=-1), dtype=np.float32)
    lse_err = float(np.max(np.abs(np.asarray(lse5, dtype=np.float32)[..., 0] - lse5_ref)))
    assert lse_err < 1e-2, f"LSE mismatch: {lse_err}"
    print(f"      KV v2 (VecHash+F12v2) D=512: ovf={int(np.asarray(cnt5_2)[...,0].sum())} | Attn v2 vs v1 diff=0.0e+00 | LSE err={lse_err:.2e} PASS")

    # --- Dynamic base_exp (single compiled kernel serves multiple exponent scales with 0 recompiles) ---
    comp_dyn = jax.jit(lp.build_vechash_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=256))
    dec_dyn = jax.jit(lp.build_vechash_kv_v2_decompressor(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=256))
    att_dyn = jax.jit(lp.build_lanepack_flash_decode_v2(n_tasks_tc, n_chunks, subs_per_chunk, max_ovf_task=256, scale=scale128))
    kv_scaled = (kv_raw.astype(jnp.float32) * 256.0).astype(jnp.bfloat16)
    bk_s, bv_s = bk + 8, bv + 8
    c_d1, vh_d1, off_d1, loc_d1, val_d1, _ = comp_dyn(kv_raw, bk, bv)
    c_d2, vh_d2, off_d2, loc_d2, val_d2, _ = comp_dyn(kv_scaled, bk_s, bv_s)
    rec_d2 = np.asarray(jax.lax.bitcast_convert_type(dec_dyn(c_d2, vh_d2, off_d2, loc_d2, val_d2, bk_s, bv_s), jnp.uint16))
    ref_d2 = np.asarray(jax.lax.bitcast_convert_type(kv_scaled, jnp.uint16))
    assert np.array_equal(rec_d2, ref_d2), "KV v2 dynamic base_exp roundtrip mismatch!"
    o_d1 = np.asarray(att_dyn(Q_raw, c_d1, vh_d1, off_d1, loc_d1, val_d1, bk, bv), dtype=jnp.float32)
    assert float(np.max(np.abs(o_d1 - o_v2))) == 0.0, "Dynamic base_exp Attention v2 mismatch!"
    print("      KV/Attn v2 Dynamic base_exp (0 recompiles across scales): bit-exact=True PASS")

    # --- SMEM Overflow Safety + Deterministic Lossless Fallback Stress Test ---
    # 1. Low-level kernel clamping & overflow_flag=1 under forced >max_ovf_task triple collisions
    kv_ovf_u16 = np.asarray(jax.lax.bitcast_convert_type(kv_raw, jnp.uint16)).copy()
    kv_ovf_u16[:, :, :, ::4, :16] = np.uint16(0x0281)
    kv_ovf_bf = jax.lax.bitcast_convert_type(jnp.asarray(kv_ovf_u16), jnp.bfloat16)
    comp_sm = jax.jit(lp.build_vechash_kv_v2_compressor(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, max_ovf_task=128))
    dec_sm = jax.jit(lp.build_vechash_kv_v2_decompressor(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, max_ovf_task=128))
    att_sm = jax.jit(lp.build_lanepack_flash_decode_v2(n_tasks_tc, n_chunks, subs_per_chunk, bk, bv, max_ovf_task=128, scale=scale128))
    cs_o, vhs_o, offs_o, locs_o, vals_o, cnts_o = comp_sm(kv_ovf_bf)
    cnts_np = np.asarray(cnts_o)
    assert int(cnts_np[..., 0].max()) > 128 and int(cnts_np[..., 1].max()) == 1, f"Expected overflow flag=1, got {cnts_np[..., :2]}"
    n_subs = n_chunks * subs_per_chunk * 2
    offs_valid = np.asarray(offs_o)[..., :n_subs]
    assert int(offs_valid.max()) <= 128 and int(offs_valid.min()) >= 0, f"Expected clamped off_meta in [0, 128], got [{offs_valid.min()}, {offs_valid.max()}]"
    jax.block_until_ready(dec_sm(cs_o, vhs_o, offs_o, locs_o, vals_o))
    jax.block_until_ready(att_sm(Q_raw, cs_o, vhs_o, offs_o, locs_o, vals_o))

    # 2. Safe lossless retry path: moderate overflow (~480 collisions) retries with enlarged buffer -> still compressed & bit-exact!
    kv_mod_u16 = np.asarray(jax.lax.bitcast_convert_type(kv_raw, jnp.uint16)).copy()
    kv_mod_u16[:, :, 0, ::32, :8] = np.uint16(0x0281)
    kv_mod_bf = jax.lax.bitcast_convert_type(jnp.asarray(kv_mod_u16), jnp.bfloat16)
    safe_retry = lp.compress_kv_v2_safe(kv_mod_bf, bk, bv, max_ovf_task=128, max_retries=2, max_smem_ovf=2048)
    rec_retry_u16 = np.asarray(jax.lax.bitcast_convert_type(lp.decompress_kv_v2_safe(safe_retry), jnp.uint16))
    assert np.array_equal(rec_retry_u16, kv_mod_u16), "Safe retry path was not bit-exact!"
    assert safe_retry.overflow_detected and safe_retry.retries_used >= 1 and not safe_retry.is_fallback, (
        f"Expected retry to absorb moderate overflow without fallback, got {safe_retry}"
    )

    # 3. Safe lossless raw fallback path: extreme overflow (>max_smem_ovf) retains raw BF16 -> 0 bit errors & exact attention!
    safe_fb = lp.compress_kv_v2_safe(kv_ovf_bf, bk, bv, max_ovf_task=128, max_retries=1, max_smem_ovf=1024, fallback_to_raw=True)
    assert safe_fb.is_fallback and safe_fb.overflow_detected
    rec_fb_u16 = np.asarray(jax.lax.bitcast_convert_type(lp.decompress_kv_v2_safe(safe_fb), jnp.uint16))
    assert np.array_equal(rec_fb_u16, kv_ovf_u16), "Safe fallback decompression was not bit-exact!"
    o_fb = np.asarray(lp.flash_decode_v2_safe(Q_raw, safe_fb, scale=scale128), dtype=np.float32)
    kv_ovf_5 = kv_ovf_bf.reshape(2, n_tasks_tc, n_chunks, subs_per_chunk, 2, 4, 128, 128)
    k_ovf_ref = kv_ovf_5[:, :, :, :, 0].transpose(0, 1, 2, 3, 4, 6, 5).reshape(2, n_tasks_tc, P_ctx, 128)
    v_ovf_ref = kv_ovf_5[:, :, :, :, 1].reshape(2, n_tasks_tc, P_ctx, 128)
    s_ovf_ref = jnp.einsum("ctqd,ctpd->ctqp", Q_raw.astype(jnp.float32), k_ovf_ref.astype(jnp.float32)) * scale128
    p_ovf_ref = jax.nn.softmax(s_ovf_ref, axis=-1).astype(jnp.bfloat16)
    o_ovf_ref = np.asarray(jnp.einsum("ctqp,ctpd->ctqd", p_ovf_ref.astype(jnp.float32), v_ovf_ref.astype(jnp.float32)).astype(jnp.bfloat16), dtype=np.float32)
    fb_attn_err = float(np.max(np.abs(o_fb - o_ovf_ref)))
    assert fb_attn_err < 1e-2, f"Safe fallback attention error too large: {fb_attn_err}"

    # 4. Strict fail-closed mode: fallback_to_raw=False must raise RuntimeError rather than silently returning truncated KV
    raised = False
    try:
        lp.compress_kv_v2_safe(kv_ovf_bf, bk, bv, max_ovf_task=128, max_retries=0, max_smem_ovf=128, fallback_to_raw=False)
    except RuntimeError:
        raised = True
    assert raised, "Expected RuntimeError when overflow occurs with fallback_to_raw=False"
    print(
        f"      KV/Attn v2 Overflow Safety + Lossless Fallback: true_ovf={int(cnts_np[...,0].max())}, "
        f"retry_ovf={safe_retry.max_true_overflow}(retries={safe_retry.retries_used}), "
        f"fb_bit_errs=0, fb_attn_err={fb_attn_err:.2e}, fail_closed=True PASS"
    )


def main():
    print("=" * 92)
    print(f"LanePack Automated Silicon Verification Suite | devices={jax.devices()}")
    print("=" * 92)
    test_f12_cpu_and_vechash_tpu()
    test_hz_cpu_and_tpu_online()
    test_gemm_fused_mlp_tpu()
    test_kv_and_attention_tpu()
    print("=" * 92)
    print("ALL 4 LANEPACK MODULES PASSED 100% BIT-EXACT / NUMERICAL PARITY VERIFICATION ON TPU v4.")
    print("=" * 92)


if __name__ == "__main__":
    main()
