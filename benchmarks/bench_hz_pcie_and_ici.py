"""TPU Benchmark for `LanePack-HZ224` & `LanePack-HZ24` (Dense & Zero-Mantissa Omission):
Single-Chip TPU Pallas Decode, Single-Chip 1,024-Stream TPU Online Encoding,
Multi-Chip Host PCIe+Decode, and Multi-Chip ICI `AllGather`.

Exercises `lanepack.hz` across:
  Part 1 — TPU Pallas Decode (Single-Chip 2-TC), PCIe+Decode & ICI `AllGather` (Multi-Chip):
    1. Dense Synthetic Weights (`0%` exact zeros)
    2. Multimodal Audio-Like FFN (`39.4%` exact `+0.0`, ZMO)
    3. 50% `2:4` Structured-Pruned Weights (zero SM skew, ZMO)
    4. 70% Unstructured-Pruned Weights (full skew, ZMO)
    (Optional `--model-dir` streams real `safetensors` weights directly with zero HF dependencies.)
    Reports analytical baselines alongside `HZ224`:
      - Exponent-only bound `(8 + H(E)) / 16` (assumes dense 8-bit S+M for all elements)
      - Joint conditional entropy bound `(H(E) + 8*(1 - p0)) / 16` via `H(E,S,M) = H(E) + H(S,M|E)`
      - Ideal `1-bit Bitmap + Non-Zero BF16` `(1 + 16*(1 - p0)) / 16` (excludes metadata/alignment)
      - Ideal `1-bit Bitmap + Non-Zero F12` `(1 + 12*(1 - p0)) / 16` (excludes outliers/metadata/alignment)
  Part 2 — Megacore 2-TC 1,024-Stream TPU Online Encoder (`HZ24` & `HZ224`, Single-Chip 2-TC):
    Measures on-TPU online encoding throughput (`GB/s`, P50/P95) on a `201.3 MB` `[1536, 65536]` BF16 tensor
    and verifies 100.000% SHA-256 bit-exact roundtrip via `lanepack.verify_hz_online_roundtrip`.

Usage:
  python benchmarks/bench_hz_pcie_and_ici.py
  python benchmarks/bench_hz_pcie_and_ici.py --model-dir /path/to/safetensors_dir
"""

from __future__ import annotations

import argparse
import glob
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import lanepack as lp


def env_summary() -> str:
    def _ver(pkg: str) -> str:
        try:
            return importlib_metadata.version(pkg)
        except Exception:
            return "unknown"
    return f"jax={jax.__version__}, jaxlib={_ver('jaxlib')}, libtpu={_ver('libtpu')}"


def sha256_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def compute_sparse_baselines(w_u16: np.ndarray) -> dict[str, float]:
    """Compute exact zero rate and analytical compression baselines for BF16 tensors."""
    exps = ((w_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
    h = np.bincount(exps.ravel(), minlength=256)
    p = h[h > 0] / w_u16.size
    H_exp = float(-(p * np.log2(p)).sum())
    p0 = float((w_u16 == np.uint16(0)).mean())
    return {
        "z0_rate": p0,
        "exp_only_lb": (8.0 + H_exp) / 16.0,
        "cond_entropy_lb": (H_exp + 8.0 * (1.0 - p0)) / 16.0,
        "bitmap_bf16": (1.0 + 16.0 * (1.0 - p0)) / 16.0,
        "bitmap_f12": (1.0 + 12.0 * (1.0 - p0)) / 16.0,
    }


def bench_stats_ms(fn, args, warmup: int = 2, iters: int = 12) -> tuple[float, float, float, float]:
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


def make_workloads(n_dev: int, K: int = 512, N_per_dev: int = 131072):
    """Build `[n_dev, K, N_per_dev]` uint16 BF16 workloads (~134 MB/chip -> ~537 MB on 4-chip TPU v4-8)."""
    rng = np.random.default_rng(107)
    base = f32_to_bf16_u16(rng.standard_normal((n_dev, K, N_per_dev)).astype(np.float32) * 0.04)

    # Multimodal Audio Conformer FFN distribution (~39.4% exact +0.0)
    w_audio = base.copy()
    w_audio[rng.random(w_audio.shape) < 0.394] = np.uint16(0)

    # 50% 2:4 structured pruning along K (every 4 consecutive rows has 2 exact zeros)
    w_24 = base.copy().reshape(n_dev, K // 4, 4, N_per_dev)
    mag = np.abs(base.astype(np.int32) & 0x7FFF).reshape(n_dev, K // 4, 4, N_per_dev)
    order = np.argsort(mag, axis=2)
    mask_zero = np.zeros_like(w_24, dtype=bool)
    i0, i1, i3 = np.meshgrid(np.arange(n_dev), np.arange(K // 4), np.arange(N_per_dev), indexing="ij")
    mask_zero[i0, i1, order[:, :, 0, :], i3] = True
    mask_zero[i0, i1, order[:, :, 1, :], i3] = True
    w_24[mask_zero] = np.uint16(0)
    w_24 = w_24.reshape(n_dev, K, N_per_dev)

    # 70% unstructured magnitude pruning
    w_70 = base.copy()
    w_70[rng.random(w_70.shape) < 0.70] = np.uint16(0)

    return [
        ("Dense LLM (0% zero)", base, False),
        ("Audio-Like Multimodal FFN (39.4% zero, ZMO)", w_audio, True),
        ("50% 2:4 Pruned (ZMO)", w_24, True),
        ("70% Unstruct Pruned (ZMO)", w_70, True),
    ]


def load_real_checkpoint_workloads(model_dir: str, n_dev: int, K: int = 512, N_per_dev: int = 131072):
    """Stream real BF16 tensors from a local safetensors directory (zero HF dependencies) and tile to `[n_dev, K, N_per_dev]`."""
    paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not paths:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    dense_pool, sparse_pool = [], []
    need = n_dev * K * N_per_dev
    dense_acc, sparse_acc = 0, 0
    for path in paths:
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            base_off = 8 + hdr_len
            for name, meta in hdr.items():
                if name == "__metadata__" or meta.get("dtype") != "BF16":
                    continue
                shape = meta.get("shape", [])
                if len(shape) != 2 or min(shape) < 256:
                    continue
                lo, hi = meta["data_offsets"]
                f.seek(base_off + lo)
                arr = np.frombuffer(f.read(hi - lo), dtype=np.uint16)
                z0 = float((arr == np.uint16(0)).mean())
                if z0 >= 0.25 and sparse_acc < need:
                    sparse_pool.append(arr); sparse_acc += arr.size
                elif z0 < 0.01 and dense_acc < need:
                    dense_pool.append(arr); dense_acc += arr.size
                if dense_acc >= need and sparse_acc >= need:
                    break
        if dense_acc >= need and sparse_acc >= need:
            break

    workloads = []
    for label, pool, zmo in [
        ("Real Checkpoint Dense Weights", dense_pool, False),
        ("Real Checkpoint Zero-Sparse Multimodal Weights (ZMO)", sparse_pool, True),
    ]:
        if not pool:
            continue
        flat = np.concatenate(pool)
        if flat.size < need:
            reps = (need + flat.size - 1) // flat.size
            flat = np.tile(flat, reps)
        w = np.ascontiguousarray(flat[:need].reshape(n_dev, K, N_per_dev))
        workloads.append((label, w, zmo))
    return workloads


def bench_online_encoder_tpu(dev0) -> None:
    """Part 2: Megacore 2-TC 1,024-stream TPU online `HZ24` & `HZ224` encoder vs CPU (`201.3 MB` `[1536, 65536]`)."""
    print("\n=== Part 2: Single-Chip 2-TC 1,024-Stream TPU Online HZ24 / HZ224 Encoder (`201.3 MB` [1536, 65536]) ===", flush=True)
    rng = np.random.default_rng(106)
    n_blk_tc = 256  # 2 * 256 * 1536 * 128 * 2 B = 201.33 MB
    w_u16 = f32_to_bf16_u16(rng.standard_normal((2, n_blk_tc, 1536, 128)).astype(np.float32) * 0.04)
    w_2d = np.ascontiguousarray(w_u16.transpose(2, 0, 1, 3).reshape(1536, -1))
    raw_mb = w_u16.nbytes / 1e6
    w_bf16 = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(w_u16), jnp.bfloat16), dev0)

    for variant, mw1, mw2 in [("hz24", 16, 1), ("hz224", 8, 10)]:
        enc_fn = jax.jit(lp.build_hz_online_encoder_tpu(n_blk_tc, variant=variant, max_w1=mw1, max_w2=mw2))
        enc_out = enc_fn(w_bf16)
        jax.tree.map(lambda x: x.block_until_ready(), enc_out)
        ok = lp.verify_hz_online_roundtrip(w_u16, enc_out, variant=variant)
        assert ok, f"TPU online {variant} roundtrip verification FAILED!"

        st = np.asarray(enc_out[10])
        w1_used, w2_used, n_ovf = int(st[:, 0, 1].max()), int(st[:, 0, 2].max()), int(st[:, 0, 0].sum())
        realized_bytes = (
            enc_out[1].nbytes + enc_out[2].nbytes + enc_out[3].nbytes
            + 2 * n_blk_tc * w1_used * 8 * 128 * 4
            + (0 if variant == "hz24" else 2 * n_blk_tc * w2_used * 8 * 128 * 4)
            + n_ovf * 8
        )
        t_tpu, t_tpu_p95, t_tpu_min, t_tpu_max = bench_stats_ms(enc_fn, (w_bf16,), warmup=2, iters=12)

        # Single-process NumPy CPU reference on a 1/16 slice (scaled 16x) to keep runtime fast
        t0 = time.perf_counter()
        _ = lp.encode_hz_cpu(w_2d[:, :4096], variant=variant)
        t_cpu = (time.perf_counter() - t0) * 1e3 * 16.0

        print(
            f"  {variant.upper():5s} | EXACT=True (SHA256={sha256_arr(w_u16)}) | "
            f"Realized={100.0*realized_bytes/w_u16.nbytes:.2f}% (w1={w1_used}, w2={w2_used}, ovf={n_ovf}) | "
            f"TPU Enc P50={t_tpu:5.2f}ms (P95={t_tpu_p95:5.2f}ms, [{t_tpu_min:.2f},{t_tpu_max:.2f}], {raw_mb/t_tpu:5.1f} GB/s) | "
            f"CPU-1P~{t_cpu:6.1f}ms ({t_cpu/t_tpu:5.1f}x)",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=None, help="Optional local safetensors directory for real weights.")
    ap.add_argument("--skip-online-enc", action="store_true", help="Skip Part 2 TPU online encoder benchmark.")
    args = ap.parse_args()

    devs = jax.devices()
    n_dev = len(devs)
    mesh = Mesh(np.array(devs), ("d",))
    sh_d = NamedSharding(mesh, P("d"))
    print(
        f"LanePack-HZ224/HZ24 Benchmark (Single-Chip Decode/Online-Enc + {n_dev}-Chip PCIe/ICI) | "
        f"{env_summary()} | n_dev={n_dev}",
        flush=True,
    )

    workloads = load_real_checkpoint_workloads(args.model_dir, n_dev) if args.model_dir else make_workloads(n_dev)
    for name, w_all, zmo in workloads:
        bs = compute_sparse_baselines(w_all[0])
        z0_rate = bs["z0_rate"]
        raw_mb_chip = w_all[0].nbytes / 1e6
        raw_mb_tot = w_all.nbytes / 1e6

        # Encode each chip shard with shared global constants so 1 SPMD decoder runs across all chips
        exps = ((w_all >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
        h = np.bincount(exps.ravel(), minlength=256)
        if zmo:
            h_nz = h.copy(); h_nz[0] = 0
            cs_nz = np.concatenate([[0], np.cumsum(h_nz)])
            b16 = int(np.argmax(cs_nz[16:] - cs_nz[:-16]))
            e0_s = int(np.argmax(cs_nz[2:] - cs_nz[:-2]))
            cands = [e for e in range(max(1, e0_s - 4), min(255, e0_s + 5)) if e not in (e0_s, e0_s + 1)]
            t0, t1, t2 = sorted(cands, key=lambda e: -h_nz[e])[:3]
            gconst = (b16, e0_s, t0, t1, t2)
        else:
            cs = np.concatenate([[0], np.cumsum(h)])
            b16 = int(np.argmax(cs[16:] - cs[:-16]))
            gconst = (b16, 0, 0, 0, 0)

        encs = [lp.encode_hz224_tpu_shard(w_all[i], zero_sparse=zmo, global_consts=gconst) for i in range(n_dev)]

        # Pad per-chip variable arrays to uniform shape across devices for SPMD shard_map / device_put
        max_wsm = max(e["wsm_tile"] for e in encs)
        max_w1 = max(e["w1_tile"] for e in encs)
        max_w2 = max(e["w2_tile"] for e in encs)
        max_op = max(e["max_out_pad"] for e in encs)
        max_sm_len = max(e["sm"].shape[1] for e in encs)
        max_l1_len = max(e["l1"].shape[1] for e in encs)
        max_l2_len = max(e["l2"].shape[1] for e in encs)

        cfg = dict(encs[0])
        cfg.update({"wsm_tile": max_wsm, "w1_tile": max_w1, "w2_tile": max_w2, "max_out_pad": max_op})

        def pad_axis1(arr, tgt):
            if arr.shape[1] == tgt:
                return arr
            pad = [(0, 0)] * arr.ndim
            pad[1] = (0, tgt - arr.shape[1])
            return np.pad(arr, pad)

        def pad_last(arr, tgt):
            if arr.shape[-1] == tgt:
                return arr
            pad = [(0, 0)] * arr.ndim
            pad[-1] = (0, tgt - arr.shape[-1])
            return np.pad(arr, pad)

        stacked_args_host = []
        n_args = len(lp.hz224_decoder_args(encs[0]))
        for idx in range(n_args):
            parts = [lp.hz224_decoder_args(e)[idx] for e in encs]
            if zmo and idx == 0:
                parts = [pad_axis1(a, max_sm_len) for a in parts]
            elif idx == 2:
                parts = [pad_axis1(a, max_l1_len) for a in parts]
            elif idx == 3:
                parts = [pad_axis1(a, max_l2_len) for a in parts]
            elif idx in (n_args - 2, n_args - 1):
                parts = [pad_last(a, max_op) for a in parts]
            stacked_args_host.append(np.stack(parts, axis=0))

        # 1. Single-chip TPU Pallas Decode + 100% SHA-256 verification
        dec_local = jax.jit(lp.build_hz224_decoder_tpu(cfg))
        args_dev0 = [jax.device_put(a[0], devs[0]) for a in stacked_args_host]
        dec_u32 = np.asarray(dec_local(*args_dev0))
        rec0 = lp.unpack_hz224_tpu_output(dec_u32, cfg["K"], cfg["N"])
        assert np.array_equal(rec0, w_all[0]), f"SHA-256 mismatch on {name}!"
        t_dec, t_dec_p95, _, _ = bench_stats_ms(dec_local, args_dev0, warmup=2, iters=12)

        # 2. Multi-chip Host PCIe -> TPU HBM + On-TPU Decode wall-clock
        hz_local = lp.build_hz224_decoder_tpu(cfg)
        dec_spmd = jax.jit(jax.shard_map(
            lambda *xs: hz_local(*(x[0] for x in xs))[None, ...],
            mesh=mesh,
            in_specs=tuple(P("d") for _ in stacked_args_host),
            out_specs=P("d"),
            check_vma=False,
        ))
        # Warmup SPMD decoder
        dev_args = [jax.device_put(a, sh_d) for a in stacked_args_host]
        jax.block_until_ready(dec_spmd(*dev_args))

        def pcie_raw():
            x = jax.device_put(w_all, sh_d)
            jax.block_until_ready(x)
            return x

        def pcie_hz():
            xs = [jax.device_put(a, sh_d) for a in stacked_args_host]
            y = dec_spmd(*xs)
            jax.block_until_ready(y)
            return y

        t_pcie_raw, t_pcie_raw_p95, _, _ = bench_stats_ms(pcie_raw, (), warmup=2, iters=8)
        t_pcie_hz, t_pcie_hz_p95, _, _ = bench_stats_ms(pcie_hz, (), warmup=2, iters=8)

        # 3. Multi-chip ICI AllGather (when n_dev >= 2)
        ici_str = "N/A (single chip)"
        if n_dev >= 2:
            def run_ag(n_u32_per_chip: int) -> tuple[float, float]:
                n_pad = ((n_u32_per_chip + 127) // 128) * 128
                x_h = jax.device_put(np.zeros((n_dev, n_pad), dtype=np.uint32), sh_d)
                @jax.jit
                def ag_fn(x):
                    return jax.shard_map(
                        lambda a: jax.lax.all_gather(a, axis_name="d", tiled=True),
                        mesh=mesh, in_specs=P("d"), out_specs=P(), check_vma=False,
                    )(x)
                med, p95, _, _ = bench_stats_ms(ag_fn, (x_h,), warmup=3, iters=15)
                del x_h
                return med, p95

            hz_pay_bytes = sum(e["payload_bytes"] for e in encs)
            hz_hbm_bytes = sum(a.nbytes for a in stacked_args_host)
            t_ici_raw, t_ici_raw_p95 = run_ag(w_all[0].nbytes // 4)
            t_ici_pay, t_ici_pay_p95 = run_ag(hz_pay_bytes // (n_dev * 4))
            t_ici_hbm, t_ici_hbm_p95 = run_ag(hz_hbm_bytes // (n_dev * 4))
            ici_str = (
                f"raw={t_ici_raw:.2f}ms(P95={t_ici_raw_p95:.2f}) | "
                f"HZ wire(payload)={t_ici_pay:.2f}ms(P95={t_ici_pay_p95:.2f}, {t_ici_raw/t_ici_pay:.2f}x) | "
                f"HZ wire(HBM)={t_ici_hbm:.2f}ms(P95={t_ici_hbm_p95:.2f}, {t_ici_raw/t_ici_hbm:.2f}x)"
            )

        payload_pct = 100.0 * sum(e["payload_bytes"] for e in encs) / w_all.nbytes
        hbm_pct = 100.0 * sum(a.nbytes for a in stacked_args_host) / w_all.nbytes
        print(f"\n=== {name} (total={raw_mb_tot:.1f} MB across {n_dev} chip(s)) ===", flush=True)
        print(
            f"  Compression : HZ224_payload={payload_pct:.2f}% | HZ224_HBM={hbm_pct:.2f}% | zeros={100*z0_rate:.1f}% | "
            f"outliers={sum(e['n_out'] for e in encs)} | SHA256={sha256_arr(rec0)} EXACT",
            flush=True,
        )
        print(
            f"  Baselines   : ExpOnly_LB((8+H(E))/16)={100*bs['exp_only_lb']:.2f}% | "
            f"CondJoint_LB((H(E)+8(1-p0))/16)={100*bs['cond_entropy_lb']:.2f}% | "
            f"Ideal_Bitmap+BF16={100*bs['bitmap_bf16']:.2f}% | Ideal_Bitmap+F12={100*bs['bitmap_f12']:.2f}%",
            flush=True,
        )
        print(
            f"  TPU Decode  : P50={t_dec:.2f}ms (P95={t_dec_p95:.2f}ms, {raw_mb_chip/t_dec:.1f} GB/s/chip, Single-Chip 2-TC)",
            flush=True,
        )
        print(
            f"  PCIe+Decode : raw={t_pcie_raw:.2f}ms(P95={t_pcie_raw_p95:.2f}) | "
            f"HZ224+dec={t_pcie_hz:.2f}ms(P95={t_pcie_hz_p95:.2f}, {t_pcie_raw/t_pcie_hz:.2f}x, {n_dev}-Chip)",
            flush=True,
        )
        print(f"  ICI AllGath : {ici_str} ({n_dev}-Chip)", flush=True)

    if not args.skip_online_enc:
        bench_online_encoder_tpu(devs[0])


if __name__ == "__main__":
    main()
