"""Streaming Real-Checkpoint End-to-End Audit & TPU Decode Showcase for `lanepack`.

Streams BF16 2D weight tensors one-by-one from any local HuggingFace safetensors checkpoint directory
(single `model.safetensors` or sharded `model.safetensors.index.json`, zero external HF dependencies)
without exceeding host RAM:
  1. Computes true exponent entropy (`H_exp`), DFloat11 Shannon LB, exact `+0.0` rate, and `F12` outlier rate;
  2. Verifies 100% SHA-256 bit-exact roundtrip for `LanePack-F12 v2` and `LanePack-HZ224` (with automatic ZMO);
  3. On TPU, if compatible MLP triplets (`gate_proj`, `up_proj`, `down_proj`) are present, encodes a real layer
     with `LanePack-GEMM v4` (`InReg-VecHash`) and benchmarks it against `XLA Native BF16`.

Also supports `--synthetic` so the script runs cleanly on CPU/CI without downloading a checkpoint.

Usage:
  python examples/real_checkpoint_end2end.py --synthetic
  python examples/real_checkpoint_end2end.py --model-dir /path/to/huggingface/checkpoint --max-tensors 24
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import jax
import jax.numpy as jnp

import lanepack as lp


def sha256_u16(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def iter_safetensors_bf16(model_dir: str):
    """Yield `(name, u16_array)` for all 2D BF16 tensors in a safetensors directory, streaming one tensor at a time."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shard_files = sorted(set(os.path.join(model_dir, fn) for fn in weight_map.values()))
    else:
        shard_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in: {model_dir}")

    for sf in shard_files:
        with open(sf, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
            base_off = 8 + hdr_len
            for key, info in hdr.items():
                if key == "__metadata__":
                    continue
                if info.get("dtype") != "BF16":
                    continue
                shape = tuple(info["shape"])
                if len(shape) != 2:
                    continue
                s, e = info["data_offsets"]
                f.seek(base_off + s)
                arr = np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(shape).copy()
                yield key, arr


def iter_synthetic_bf16():
    rng = np.random.default_rng(2026)

    def mk(shape, scale, zero_frac=0.0):
        x = (rng.standard_normal(shape) * scale).astype(np.float32)
        u32 = np.ascontiguousarray(x).view(np.uint32)
        u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        if zero_frac > 0.0:
            u16[rng.random(shape) < zero_frac] = np.uint16(0)
        return u16

    yield "layers.0.mlp.gate_proj.weight", mk((4096, 2048), 1.0 / np.sqrt(2048))
    yield "layers.0.mlp.up_proj.weight", mk((4096, 2048), 1.0 / np.sqrt(2048))
    yield "layers.0.mlp.down_proj.weight", mk((2048, 4096), 1.0 / np.sqrt(4096))
    yield "audio_tower.layers.0.ffn.weight", mk((1024, 1024), 0.04, zero_frac=0.40)


def audit_tensor(name: str, w_u16: np.ndarray) -> dict:
    # Crop to largest multiple of (16, 128) if needed for codec evaluation
    k_crop = (w_u16.shape[0] // 16) * 16
    n_crop = (w_u16.shape[1] // 128) * 128
    if k_crop < 16 or n_crop < 128:
        return {}
    w = np.ascontiguousarray(w_u16[:k_crop, :n_crop])
    exps = ((w >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
    h = np.bincount(exps.ravel(), minlength=256)
    p = h[h > 0] / w.size
    H_exp = float(-(p * np.log2(p)).sum())
    df11_lb = (8.0 + H_exp) / 16.0
    z0_rate = float((w == np.uint16(0)).mean())

    enc_f12 = lp.encode_f12_cpu(w, z0_mode=(z0_rate >= 0.05), bit_aligned=True)
    rec_f12 = lp.decode_f12_cpu(enc_f12)
    assert np.array_equal(w, rec_f12), f"F12 bit-exact failure on {name}"

    enc_hz = lp.encode_hz_cpu(w, variant="hz224")
    rec_hz = lp.decode_hz_cpu(enc_hz)
    assert np.array_equal(w, rec_hz), f"HZ224 bit-exact failure on {name}"

    out_rate = enc_f12.out_idx.size / w.size
    print(
        f"  {name:<46} {str(w.shape):<14} | H_exp={H_exp:4.2f}b | Z0={100*z0_rate:4.1f}% | "
        f"out={100*out_rate:5.3f}% | F12={100*enc_f12.ratio:5.2f}% | HZ224={100*enc_hz.ratio:5.2f}% "
        f"(DF11_LB={100*df11_lb:5.2f}%) | EXACT",
        flush=True,
    )
    return {
        "raw": w.nbytes,
        "f12": enc_f12.compressed_bytes,
        "hz": enc_hz.compressed_bytes,
        "df11": int(w.nbytes * df11_lb),
    }


def benchmark_mlp_triplet_on_tpu(gate_u16: np.ndarray, up_u16: np.ndarray, down_u16: np.ndarray) -> None:
    """Benchmark a real checkpoint MLP layer on TPU (`LanePack-GEMM v4` vs `XLA Native BF16`)."""
    # Standard HF stores Linear weights as [out_features, in_features] -> transpose to [in, out]
    if gate_u16.shape[0] > gate_u16.shape[1]:
        g_io, u_io, d_io = gate_u16.T.copy(), up_u16.T.copy(), down_u16.T.copy()
    else:
        g_io, u_io, d_io = gate_u16, up_u16, down_u16
    d_model, d_ff = g_io.shape
    if d_model % 512 != 0 or d_ff % 1024 != 0:
        print(f"  [TPU MLP Skip] Shape {(d_model, d_ff)} not divisible by (512, 1024).", flush=True)
        return

    h_tile = 512 if (d_ff // 2) % 512 == 0 else 256
    n_tile_dn = 1024 if d_model % 1024 == 0 else 512
    kt = 512
    M = 16
    rng = np.random.default_rng(7)
    x_bf = jnp.asarray(rng.standard_normal((M, d_model), dtype=np.float32) * 0.5, dtype=jnp.bfloat16)
    pre_w = np.ones((d_model,), dtype=np.float32)

    eg, ed = lp.encode_fused_mlp_layer(g_io, u_io, d_io, kt, h_tile, kt, n_tile_dn, vechash=True)
    gu_w, gns, gmp, b_gu = lp.stack_f12_weights([eg])
    dn_w, dns, dmp, b_dn = lp.stack_f12_weights([ed])
    pw_tile = jax.device_put(np.broadcast_to(pre_w[None, None, :], (1, 8, d_model)).copy())
    li_hbm = jax.device_put(np.zeros((128,), dtype=np.int32))
    kern = jax.jit(lp.build_fused_mlp_kernel(M, d_model, d_ff, kt, h_tile, kt, n_tile_dn, gns, gmp, dns, dmp, vechash=True))

    g_bf = jax.lax.bitcast_convert_type(jnp.asarray(g_io), jnp.bfloat16)
    u_bf = jax.lax.bitcast_convert_type(jnp.asarray(u_io), jnp.bfloat16)
    d_bf = jax.lax.bitcast_convert_type(jnp.asarray(d_io), jnp.bfloat16)
    pw_j = jnp.asarray(pre_w)

    @jax.jit
    def xla_mlp(x):
        xf = x.astype(jnp.float32)
        h = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6) * pw_j).astype(jnp.bfloat16)
        g = jnp.dot(h, g_bf, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
        u = jnp.dot(h, u_bf, preferred_element_type=jnp.float32).astype(jnp.bfloat16).astype(jnp.float32)
        act = (0.5 * g * (1.0 + jnp.tanh(0.7978845608028654 * (g + 0.044715 * g**3))) * u).astype(jnp.bfloat16)
        return jnp.dot(act, d_bf, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    y_xla = np.asarray(xla_mlp(x_bf), dtype=np.float32)
    y_lp = np.asarray(kern(x_bf, pw_tile, *gu_w, *dn_w, li_hbm), dtype=np.float32)
    rel_l2 = float(np.linalg.norm(y_lp - y_xla) / (np.linalg.norm(y_xla) + 1e-12))

    for _ in range(3):
        jax.block_until_ready(xla_mlp(x_bf))
        jax.block_until_ready(kern(x_bf, pw_tile, *gu_w, *dn_w, li_hbm))
    t0 = time.perf_counter()
    for _ in range(30):
        jax.block_until_ready(xla_mlp(x_bf))
    t_xla = (time.perf_counter() - t0) * 1e3 / 30
    t0 = time.perf_counter()
    for _ in range(30):
        jax.block_until_ready(kern(x_bf, pw_tile, *gu_w, *dn_w, li_hbm))
    t_lp = (time.perf_counter() - t0) * 1e3 / 30

    raw_b = g_io.nbytes + u_io.nbytes + d_io.nbytes
    print(
        f"\n[TPU Real-Layer Fused MLP] d={d_model}, d_ff={d_ff}, M={M} | "
        f"Weight HBM={100*(b_gu+b_dn)/raw_b:.2f}% | relL2 vs XLA={rel_l2:.2e} | "
        f"XLA={t_xla:.3f}ms vs LanePack-v4={t_lp:.3f}ms ({t_xla/t_lp:.2f}x)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=None, help="Path to local HuggingFace safetensors directory")
    ap.add_argument("--synthetic", action="store_true", help="Run on synthetic weights (no checkpoint needed)")
    ap.add_argument("--max-tensors", type=int, default=16, help="Max 2D BF16 tensors to stream-audit")
    ap.add_argument("--filter", type=str, default="", help="Optional substring filter on tensor names")
    args = ap.parse_args()

    if not args.model_dir and not args.synthetic:
        args.synthetic = True

    src = iter_synthetic_bf16() if args.synthetic else iter_safetensors_bf16(args.model_dir)
    mode = "synthetic" if args.synthetic else args.model_dir
    print(f"LanePack Streaming Checkpoint Audit | source={mode} | backend={jax.default_backend()}", flush=True)

    tot = {"raw": 0, "f12": 0, "hz": 0, "df11": 0}
    mlp_buf: dict[str, np.ndarray] = {}
    mlp_triplet = None
    n_seen = 0

    for name, w_u16 in src:
        if args.filter and args.filter not in name:
            continue
        res = audit_tensor(name, w_u16)
        if res:
            for k in tot:
                tot[k] += res[k]
            n_seen += 1
        # Capture first complete (gate_proj, up_proj, down_proj) triplet for optional TPU decode benchmark
        if mlp_triplet is None and any(tag in name for tag in ("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
            prefix, proj = name.rsplit(".", 2)[0], name.rsplit(".", 2)[1]
            mlp_buf[f"{prefix}:{proj}"] = w_u16
            if all(f"{prefix}:{p}" in mlp_buf for p in ("gate_proj", "up_proj", "down_proj")):
                mlp_triplet = (mlp_buf[f"{prefix}:gate_proj"], mlp_buf[f"{prefix}:up_proj"], mlp_buf[f"{prefix}:down_proj"])
                mlp_buf.clear()
        if n_seen >= args.max_tensors:
            break

    assert n_seen > 0, "No 2D BF16 tensors audited!"
    print(
        f"\n[Summary] {n_seen} tensors ({tot['raw']/1e6:.1f} MB) | "
        f"F12={100*tot['f12']/tot['raw']:.2f}% | HZ224={100*tot['hz']/tot['raw']:.2f}% | "
        f"DFloat11_LB={100*tot['df11']/tot['raw']:.2f}% | ALL BIT-EXACT",
        flush=True,
    )

    if jax.default_backend() == "tpu" and mlp_triplet is not None:
        benchmark_mlp_triplet_on_tpu(*mlp_triplet)


if __name__ == "__main__":
    main()
