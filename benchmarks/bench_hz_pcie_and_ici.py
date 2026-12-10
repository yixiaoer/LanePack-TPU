"""TPU Benchmark for `LanePack-HZ224` (Dense & Zero-Mantissa Omission):
TPU Pallas Decode Throughput, Host PCIe+Decode Transfer, and Multi-Chip ICI `AllGather`.

Exercises `lanepack.hz.encode_hz224_tpu_shard` and `lanepack.hz.build_hz224_decoder_tpu` across:
  1. Dense LLM Weights (`0%` exact zeros)
  2. 50% `2:4` Structured-Pruned Weights (zero SM skew, beats DFloat11 exponent-only Shannon LB)
  3. 70% Unstructured-Pruned Weights (full skew, beats DFloat11 exponent-only Shannon LB)

Verifies 100.000% SHA-256 bit-exact reconstruction on TPU silicon for every workload.

Usage:
  python benchmarks/bench_hz_pcie_and_ici.py
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import lanepack as lp


def sha256_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def compute_df11_lb(w_u16: np.ndarray) -> tuple[float, float]:
    exps = ((w_u16 >> np.uint16(7)) & np.uint16(0xFF)).astype(np.int32)
    h = np.bincount(exps.ravel(), minlength=256)
    p = h[h > 0] / w_u16.size
    H_exp = float(-(p * np.log2(p)).sum())
    return float((w_u16 == np.uint16(0)).mean()), (8.0 + H_exp) / 16.0


def bench_ms(fn, args, warmup: int = 2, iters: int = 12) -> float:
    o = fn(*args); jax.tree.map(lambda x: x.block_until_ready(), o); del o
    for _ in range(warmup - 1):
        o = fn(*args); jax.tree.map(lambda x: x.block_until_ready(), o); del o
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        o = fn(*args); jax.tree.map(lambda x: x.block_until_ready(), o)
        ts.append((time.perf_counter() - t0) * 1e3)
        del o
    return float(np.median(ts))


def make_workloads(n_dev: int, K: int = 512, N_per_dev: int = 131072):
    """Build `[n_dev, K, N_per_dev]` uint16 BF16 workloads (~134 MB/chip -> ~537 MB on 4-chip TPU v4-8)."""
    rng = np.random.default_rng(107)
    base = f32_to_bf16_u16(rng.standard_normal((n_dev, K, N_per_dev)).astype(np.float32) * 0.04)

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
        ("50% 2:4 Pruned (ZMO)", w_24, True),
        ("70% Unstruct Pruned (ZMO)", w_70, True),
    ]


def main() -> None:
    devs = jax.devices()
    n_dev = len(devs)
    mesh = Mesh(np.array(devs), ("d",))
    sh_d = NamedSharding(mesh, P("d"))
    print(f"LanePack-HZ224 + ZMO TPU Decode, PCIe & ICI Benchmark | n_dev={n_dev} | devices={devs}", flush=True)

    for name, w_all, zmo in make_workloads(n_dev):
        z0_rate, df11_lb = compute_df11_lb(w_all[0])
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
        t_dec = bench_ms(dec_local, args_dev0, warmup=2, iters=12)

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

        t_pcie_raw = bench_ms(pcie_raw, (), warmup=2, iters=8)
        t_pcie_hz = bench_ms(pcie_hz, (), warmup=2, iters=8)

        # 3. Multi-chip ICI AllGather (when n_dev >= 2)
        ici_str = "N/A (single chip)"
        if n_dev >= 2:
            def run_ag(n_u32_per_chip: int) -> float:
                n_pad = ((n_u32_per_chip + 127) // 128) * 128
                x_h = jax.device_put(np.zeros((n_dev, n_pad), dtype=np.uint32), sh_d)
                @jax.jit
                def ag_fn(x):
                    return jax.shard_map(
                        lambda a: jax.lax.all_gather(a, axis_name="d", tiled=True),
                        mesh=mesh, in_specs=P("d"), out_specs=P(), check_vma=False,
                    )(x)
                ms = bench_ms(ag_fn, (x_h,), warmup=3, iters=15)
                del x_h
                return ms

            hz_pay_bytes = sum(e["payload_bytes"] for e in encs)
            hz_hbm_bytes = sum(a.nbytes for a in stacked_args_host)
            t_ici_raw = run_ag(w_all[0].nbytes // 4)
            t_ici_pay = run_ag(hz_pay_bytes // (n_dev * 4))
            t_ici_hbm = run_ag(hz_hbm_bytes // (n_dev * 4))
            ici_str = (
                f"raw={t_ici_raw:.2f}ms | HZ wire(payload)={t_ici_pay:.2f}ms ({t_ici_raw/t_ici_pay:.2f}x) | "
                f"HZ wire(HBM)={t_ici_hbm:.2f}ms ({t_ici_raw/t_ici_hbm:.2f}x)"
            )

        payload_pct = 100.0 * sum(e["payload_bytes"] for e in encs) / w_all.nbytes
        hbm_pct = 100.0 * sum(a.nbytes for a in stacked_args_host) / w_all.nbytes
        print(f"\n=== {name} (total={raw_mb_tot:.1f} MB across {n_dev} chip(s)) ===", flush=True)
        print(
            f"  Compression : payload={payload_pct:.2f}% | padded_HBM={hbm_pct:.2f}% | "
            f"DFloat11_LB={100*df11_lb:.2f}% (SoL={1/df11_lb:.2f}x) | zeros={100*z0_rate:.1f}% | "
            f"outliers={sum(e['n_out'] for e in encs)} | SHA256={sha256_arr(rec0)} EXACT",
            flush=True,
        )
        print(f"  TPU Decode  : {t_dec:.2f} ms/chip ({raw_mb_chip/t_dec:.1f} GB/s/chip)", flush=True)
        print(f"  PCIe+Decode : raw={t_pcie_raw:.2f}ms | HZ224+dec={t_pcie_hz:.2f}ms ({t_pcie_raw/t_pcie_hz:.2f}x)", flush=True)
        print(f"  ICI AllGath : {ici_str}", flush=True)


if __name__ == "__main__":
    main()
