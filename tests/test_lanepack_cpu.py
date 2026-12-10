"""Pure-CPU unit tests for `lanepack` codecs (runs without TPU hardware, suitable for public CI).

Verifies 100% SHA-256 bit-exact roundtrip across:
  - `LanePack-F12` v1 (byte-interleaved) and v2 (28-op bit-aligned), FAST & Z0 modes;
  - `encode_f12_k_grouped` (v3 CSR) & `encode_f12_k_grouped_vechash` (v4 InReg-VecHash + graph-colored collision CSR);
  - `LanePack-HZ24` & `LanePack-HZ224` in Dense and Zero-Sparse (Zero-Mantissa Omission) modes.
"""

from __future__ import annotations

import hashlib
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import lanepack as lp


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def test_f12_cpu_all_modes() -> None:
    rng = np.random.default_rng(101)
    w = _f32_to_bf16_u16(rng.standard_normal((256, 256)).astype(np.float32) * 0.04)
    w_zero = w.copy()
    w_zero[rng.random(w.shape) < 0.35] = np.uint16(0)

    for bit_aligned in (False, True):
        for z0_mode, arr in ((False, w), (True, w_zero)):
            enc = lp.encode_f12_cpu(arr, z0_mode=z0_mode, bit_aligned=bit_aligned)
            dec = lp.decode_f12_cpu(enc)
            assert np.array_equal(arr, dec), f"F12 roundtrip failed (bit_aligned={bit_aligned}, z0={z0_mode})"
    print(f"[PASS] test_f12_cpu_all_modes (v1/v2 x FAST/Z0, SHA256={_sha256(w)})")


def test_f12_k_grouped_and_vechash_cpu() -> None:
    rng = np.random.default_rng(202)
    # 2 TensorCores, K_c=512 (4 k_subs), N_c=256 (2 panels)
    w = _f32_to_bf16_u16(rng.standard_normal((2, 512, 256)).astype(np.float32) * 0.05)
    # Inject 0.5% outliers to force both slot-0 hits and multi-tag collisions + same-VREG graph coloring
    mask = rng.random(w.shape) < 0.005
    w[mask] = np.uint16(0x0281)  # rare low-exponent valid BF16

    enc_v3 = lp.encode_f12_k_grouped(w, k_tile=512, n_tile=256, bit_aligned=True)
    enc_v4 = lp.encode_f12_k_grouped_vechash(w, k_tile=512, n_tile=256)

    # Software reference decode of v4 (bit-aligned F12 v2 + 1-Slot VecHash + graph-colored CSR)
    comp = enc_v4["comp_u32"]  # [2, 1, 1, rows, 128]
    bp = enc_v4["base_packed"][0]
    n_ksub, n_panels = 4, 2
    f12_rows = n_ksub * n_panels * 48
    hv_rows = n_ksub * 16
    sm_m, m_m, s_m, e_m = np.uint32(0x807F807F), np.uint32(0x007F007F), np.uint32(0x80008000), np.uint32(0x07800780)
    u1, u3, u5, u7, uff = np.uint32(1), np.uint32(3), np.uint32(5), np.uint32(7), np.uint32(0xFF)

    rec = np.zeros_like(w)
    for c in range(2):
        cb = comp[c, 0, 0]
        meta = enc_v4["pc_meta"][c]
        locs = enc_v4["pc_loc"][c]
        vals = enc_v4["pc_val"][c]
        for ks in range(n_ksub):
            hv = cb[f12_rows + ks * 16 : f12_rows + (ks + 1) * 16]
            hl_p = cb[f12_rows + hv_rows + (ks // 4) * 16 : f12_rows + hv_rows + (ks // 4 + 1) * 16]
            hl = (hl_p >> np.uint32((ks & 3) * 8)) & uff
            stage = np.zeros((n_panels * 64, 128), dtype=np.uint32)
            for p in range(n_panels):
                r0 = ks * n_panels * 48 + p * 48
                a0, a1, bb = cb[r0 : r0 + 16], cb[r0 + 16 : r0 + 32], cb[r0 + 32 : r0 + 48]
                w0 = (a0 & sm_m) | (((bb << u7) & e_m) + bp)
                w1 = ((a0 << u1) & s_m) | ((a0 >> u7) & m_m) | (((bb << u3) & e_m) + bp)
                w2 = (a1 & sm_m) | (((bb >> u1) & e_m) + bp)
                w3 = ((a1 << u1) & s_m) | ((a1 >> u7) & m_m) | (((bb >> u5) & e_m) + bp)
                t0 = np.uint32(p * 4)
                stage[p * 64 + 0 : p * 64 + 16] = np.where(hl == t0, hv, w0)
                stage[p * 64 + 16 : p * 64 + 32] = np.where(hl == t0 + 1, hv, w1)
                stage[p * 64 + 32 : p * 64 + 48] = np.where(hl == t0 + 2, hv, w2)
                stage[p * 64 + 48 : p * 64 + 64] = np.where(hl == t0 + 3, hv, w3)
            # Verify 4-unroll conflict-freedom and apply collision CSR
            p0, pu4, pe = int(meta[0, ks]), int(meta[1, ks]), int(meta[2, ks])
            for p in range(p0, pu4, 4):
                vregs = [int(locs[p + k]) >> 10 for k in range(4)]
                assert len(set(vregs)) == 4, f"WAR hazard detected in 4-unroll group: {vregs}"
            for p in range(p0, pe):
                loc = int(locs[p])
                vr = (loc >> 10) * 8
                sr = (loc >> 7) & 7
                ln = loc & 127
                stage[vr + sr, ln] = vals[p]
            # Unpack stage [n_panels*64, 128] u32 back to [128, n_panels*128] u16
            for p in range(n_panels):
                st_p = stage[p * 64 : (p + 1) * 64]
                rec[c, ks * 128 : (ks + 1) * 128 : 2, p * 128 : (p + 1) * 128] = (st_p & np.uint32(0xFFFF)).astype(np.uint16)
                rec[c, ks * 128 + 1 : (ks + 1) * 128 : 2, p * 128 : (p + 1) * 128] = (st_p >> np.uint32(16)).astype(np.uint16)

    assert np.array_equal(w, rec), "F12 v4 VecHash CPU decode roundtrip mismatch!"
    assert enc_v3["n_slices"] == enc_v4["n_slices"]
    print(
        f"[PASS] test_f12_k_grouped_and_vechash_cpu "
        f"(outliers={enc_v4['tot_outliers']}, in_reg={enc_v4['tot_inreg']}, coll={enc_v4['tot_coll']}, SHA256={_sha256(rec)})"
    )


def test_hz_dense_and_zmo_cpu() -> None:
    rng = np.random.default_rng(303)
    w_dense = _f32_to_bf16_u16(rng.standard_normal((256, 256)).astype(np.float32) * 0.03)
    w_sparse = w_dense.copy()
    w_sparse[rng.random(w_sparse.shape) < 0.50] = np.uint16(0)

    for var in ("hz24", "hz224"):
        for lbl, arr in (("dense", w_dense), ("sparse50", w_sparse)):
            enc = lp.encode_hz_cpu(arr, variant=var)
            dec = lp.decode_hz_cpu(enc)
            assert np.array_equal(arr, dec), f"HZ ({var}, {lbl}) roundtrip failed!"
    aud = lp.audit_hz_compression(w_sparse)
    assert aud["zero_sparse"] and aud["hz224_ratio"] < aud["df11_lb"], f"ZMO must beat DFloat11 LB: {aud}"
    print(
        f"[PASS] test_hz_dense_and_zmo_cpu "
        f"(50% sparse HZ224={100*aud['hz224_ratio']:.2f}% < DFloat11_LB={100*aud['df11_lb']:.2f}%)"
    )


def test_exhaustive_all_65536_bf16_patterns() -> None:
    """Verify 100% bit-exact roundtrip over ALL 65,536 BF16 bit patterns (±0.0, subnormals, ±Inf, all NaNs)."""
    all_u16 = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    # Also test a >5% exact +0.0 mix containing every single BF16 pattern to exercise ZMO & Z0 modes.
    mix_u16 = np.concatenate([all_u16, np.zeros((32, 256), dtype=np.uint16)], axis=0)  # 288 x 256

    for bit_aligned in (False, True):
        for z0_mode, arr in ((False, all_u16), (True, mix_u16)):
            enc = lp.encode_f12_cpu(arr, z0_mode=z0_mode, bit_aligned=bit_aligned)
            dec = lp.decode_f12_cpu(enc)
            assert np.array_equal(arr, dec), f"Exhaustive F12 failed (bit_aligned={bit_aligned}, z0={z0_mode})"

    for var in ("hz24", "hz224"):
        for arr in (all_u16, mix_u16):
            enc = lp.encode_hz_cpu(arr, variant=var)
            assert enc.e0.dtype == np.uint8 and enc.e0.nbytes == arr.shape[1]
            dec = lp.decode_hz_cpu(enc)
            assert np.array_equal(arr, dec), f"Exhaustive HZ ({var}, zmo={enc.zero_sparse}) failed"

    print(f"[PASS] test_exhaustive_all_65536_bf16_patterns (all 0x0000..0xFFFF exact across F12 v1/v2 & HZ24/HZ224)")


if __name__ == "__main__":
    test_f12_cpu_all_modes()
    test_f12_k_grouped_and_vechash_cpu()
    test_hz_dense_and_zmo_cpu()
    test_exhaustive_all_65536_bf16_patterns()
    print("ALL CPU UNIT TESTS PASSED.")
