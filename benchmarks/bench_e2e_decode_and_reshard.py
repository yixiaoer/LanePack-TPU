"""End-to-End Systems Benchmark:
  Part 1 — Zero-CPU 4-Chip `VecHash` Online Weight Reshard (`Exp 9e`)
  Part 2 — Full 35-Layer Autoregressive Decode Stack (`LanePack-GEMM v4` + Global `D=512`
           `LanePack-KV/Attention v2` with `return_lse=True` Online Softmax Tail Merge, `Exp 13b`)

Self-contained benchmark with zero external repository or HuggingFace dependencies.
Runs out-of-the-box with realistic synthetic weights (`0.03%` pair outliers) or optionally
streams real 35-layer MLP weights from any local Gemma-4 safetensors checkpoint (`--model-dir`).

Usage:
  python benchmarks/bench_e2e_decode_and_reshard.py
  python benchmarks/bench_e2e_decode_and_reshard.py --contexts 8192 16384 32768
  python benchmarks/bench_e2e_decode_and_reshard.py --model-dir /path/to/gemma-4-E2B-it
"""

from __future__ import annotations

import argparse
import gc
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
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import lanepack as lp
from bench_gemm_4path import (
    build_uncompressed_pallas_mlp_kernel,
    inject_pair_outliers_u16,
    pack_raw_for_pallas,
)


def env_summary() -> str:
    def _ver(pkg: str) -> str:
        try:
            return importlib_metadata.version(pkg)
        except Exception:
            return "unknown"
    return f"jax={jax.__version__}, jaxlib={_ver('jaxlib')}, libtpu={_ver('libtpu')}"


def bench_stats_ms(fn, args, warmup: int = 3, iters: int = 15) -> tuple[float, float, float, float]:
    for _ in range(warmup):
        y = fn(*args)
        jax.tree.map(lambda x: x.block_until_ready(), y)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        y = fn(*args)
        jax.tree.map(lambda x: x.block_until_ready(), y)
        ts.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(ts, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95)), float(arr.min()), float(arr.max())


def sha256_arr(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def find_optimal_base_exp(w_u16: np.ndarray) -> int:
    exps = (w_u16.ravel() >> np.uint16(7)) & np.uint16(0xFF)
    h = np.bincount(exps, minlength=256)
    cs = np.concatenate([[0], np.cumsum(h)])
    return int(np.argmax(cs[16:] - cs[:-16]))


def decode_vechash_online_cpu(comp, hloc, hval, oloc, oval, ocnt, base_exp: int, chunk_blocks: int) -> np.ndarray:
    """Bit-exact CPU verifier for `lanepack.build_vechash_online_encoder` outputs."""
    c_np = np.asarray(comp, dtype=np.uint32)
    hl_np = np.asarray(hloc, dtype=np.int32)
    hv_np = np.asarray(hval, dtype=np.uint32)
    ol_np = np.asarray(oloc, dtype=np.int32)
    ov_np = np.asarray(oval, dtype=np.uint32)
    oc_np = np.asarray(ocnt, dtype=np.int32)

    n_cores, n_chunks, _, _ = c_np.shape
    bp = np.uint32((base_exp << 23) | (base_exp << 7))
    m_m, s_m, e_m = np.uint32(0x007F007F), np.uint32(0x80008000), np.uint32(0x07800780)
    u8, u7, u3, u1, u5 = np.uint32(8), np.uint32(7), np.uint32(3), np.uint32(1), np.uint32(5)
    u32_rows = 4 * chunk_blocks * 64
    out_u32 = np.empty((n_cores, n_chunks, u32_rows, 128), dtype=np.uint32)

    for b in range(chunk_blocks):
        a0 = c_np[:, :, (3 * b + 0) * 64 : (3 * b + 1) * 64, :]
        a1 = c_np[:, :, (3 * b + 1) * 64 : (3 * b + 2) * 64, :]
        bb = c_np[:, :, (3 * b + 2) * 64 : (3 * b + 3) * 64, :]
        out_u32[:, :, (4 * b + 0) * 64 : (4 * b + 1) * 64, :] = (a0 & m_m) | ((a0 << u8) & s_m) | (((bb << u7) & e_m) + bp)
        out_u32[:, :, (4 * b + 1) * 64 : (4 * b + 2) * 64, :] = ((a0 >> u8) & m_m) | (a0 & s_m) | (((bb << u3) & e_m) + bp)
        out_u32[:, :, (4 * b + 2) * 64 : (4 * b + 3) * 64, :] = (a1 & m_m) | ((a1 << u8) & s_m) | (((bb >> u1) & e_m) + bp)
        out_u32[:, :, (4 * b + 3) * 64 : (4 * b + 4) * 64, :] = ((a1 >> u8) & m_m) | (a1 & s_m) | (((bb >> u5) & e_m) + bp)

    flat_all = out_u32.reshape(-1)
    for c in range(n_cores):
        for ch in range(n_chunks):
            ls, vs = hl_np[c, ch].ravel(), hv_np[c, ch].ravel()
            m = ls >= 0
            flat_all[ls[m]] = vs[m]
        n_ov = int(oc_np[c, 0, 0])
        if n_ov > 0:
            flat_all[ol_np[c, 0, :n_ov]] = ov_np[c, 0, :n_ov]

    lo = (out_u32 & np.uint32(0xFFFF)).astype(np.uint16)
    hi = (out_u32 >> np.uint32(16)).astype(np.uint16)
    return np.ascontiguousarray(np.stack([lo, hi], axis=-2).reshape(n_cores, n_chunks, 2 * u32_rows, 128))


# ==================================================================================================
# PART 1: Zero-CPU 4-Chip `VecHash` Online Weight Reshard (`Exp 9e`)
# ==================================================================================================

def part1_vechash_online_reshard() -> None:
    devs = jax.devices()
    n_dev = len(devs)
    mesh = Mesh(np.array(devs), ("d",))
    sh_d = NamedSharding(mesh, P("d"))
    print("\n" + "=" * 108, flush=True)
    print(f"PART 1: Zero-CPU 3-Slot `VecHash` Online Weight Reshard (n_dev={n_dev}, 268.4 MB/chip)", flush=True)
    print("=" * 108, flush=True)

    # 2 TC x 128 chunks x 8 blocks x 512 BF16 rows x 128 cols x 2 B = 268.44 MB/chip (1,073.7 MB across 4 chips)
    num_chunks, chunk_blocks = 128, 8
    raw_rows = 8 * chunk_blocks * 64  # 4096 bf16 rows/chunk = 1.05 MB/chunk/TC (2.10 MB/chunk/chip)
    rng = np.random.default_rng(905)
    w_f32 = (rng.standard_normal((2, num_chunks, raw_rows, 128)).astype(np.float32) * 0.04)
    w_u16_chip = ((w_f32.view(np.uint32) + np.uint32(0x7FFF)) >> np.uint32(16)).astype(np.uint16)
    w_u16_chip = inject_pair_outliers_u16(w_u16_chip, 0.0003, rng)
    base_exp = find_optimal_base_exp(w_u16_chip)

    # Verify 100% SHA-256 bit-exact on-TPU VecHash encode on chip 0
    enc_local = lp.build_vechash_online_encoder(num_chunks, chunk_blocks, base_exp, max_ovf_per_tc=4096)
    enc_jit = jax.jit(enc_local)
    w_bf16_0 = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(w_u16_chip), jnp.bfloat16), devs[0])
    out0 = enc_jit(w_bf16_0)
    jax.tree.map(lambda x: x.block_until_ready(), out0)
    rec0 = decode_vechash_online_cpu(*out0, base_exp=base_exp, chunk_blocks=chunk_blocks)
    assert np.array_equal(rec0, w_u16_chip), "VecHash online encoder roundtrip NOT bit-exact!"
    n_ovf = int(np.asarray(out0[5])[:, 0, 0].sum())
    t_enc, t_enc_p95, _, _ = bench_stats_ms(enc_jit, (w_bf16_0,), warmup=3, iters=15)
    raw_mb_chip = w_u16_chip.nbytes / 1e6
    comp_bytes_chip = out0[0].nbytes + out0[1].nbytes + out0[2].nbytes + out0[3].nbytes + out0[4].nbytes + out0[5].nbytes
    print(
        f"  [Single-Chip 2-TC VecHash Online Encode] {raw_mb_chip:.1f} MB -> {comp_bytes_chip/1e6:.1f} MB "
        f"({100.0*comp_bytes_chip/w_u16_chip.nbytes:.2f}%) | 4-way ovf={n_ovf} (across {2*num_chunks} chunks) | "
        f"SHA256={sha256_arr(rec0)} EXACT | P50={t_enc:.3f}ms (P95={t_enc_p95:.3f}ms, {raw_mb_chip/t_enc:.1f} GB/s/chip)",
        flush=True,
    )
    del out0, w_bf16_0

    if n_dev >= 2:
        w_sharded = jax.device_put(
            jax.lax.bitcast_convert_type(
                jnp.broadcast_to(jnp.asarray(w_u16_chip)[None, ...], (n_dev,) + w_u16_chip.shape), jnp.bfloat16
            ),
            sh_d,
        )

        @jax.jit
        def raw_allgather(w):
            return jax.shard_map(
                lambda a: jax.lax.all_gather(a, axis_name="d", tiled=True),
                mesh=mesh, in_specs=P("d"), out_specs=P(), check_vma=False,
            )(w)

        @jax.jit
        def vechash_encode_and_allgather(w):
            def _step(a):
                c, hl, hv, ol, ov, oc = enc_local(a[0])
                return (
                    jax.lax.all_gather(c[None, ...], axis_name="d", tiled=True),
                    jax.lax.all_gather(hl[None, ...], axis_name="d", tiled=True),
                    jax.lax.all_gather(hv[None, ...], axis_name="d", tiled=True),
                    jax.lax.all_gather(ol[None, ...], axis_name="d", tiled=True),
                    jax.lax.all_gather(ov[None, ...], axis_name="d", tiled=True),
                    jax.lax.all_gather(oc[None, ...], axis_name="d", tiled=True),
                )
            return jax.shard_map(_step, mesh=mesh, in_specs=P("d"), out_specs=P(), check_vma=False)(w)

        t_raw_ag, t_raw_p95, _, _ = bench_stats_ms(raw_allgather, (w_sharded,), warmup=3, iters=15)
        t_vh_ag, t_vh_p95, _, _ = bench_stats_ms(vechash_encode_and_allgather, (w_sharded,), warmup=3, iters=15)
        saved_mb = (w_u16_chip.nbytes - comp_bytes_chip) * n_dev / 1e6
        print(
            f"  [{n_dev}-Chip Reshard AllGather ({n_dev*raw_mb_chip:.1f} MB total)] "
            f"Raw BF16 P50={t_raw_ag:.3f}ms(P95={t_raw_p95:.3f}) | Zero-CPU VecHash Enc + 76% AllGather P50={t_vh_ag:.3f}ms(P95={t_vh_p95:.3f}) "
            f"({t_raw_ag/t_vh_ag:.3f}x wall-clock) | HBM saved/chip={saved_mb/n_dev:.1f} MB (-{100.0*(1.0 - comp_bytes_chip/w_u16_chip.nbytes):.1f}%)",
            flush=True,
        )
        del w_sharded
    gc.collect()


# ==================================================================================================
# PART 2: Full 35-Layer Transformer Decode Stack (`GEMM v4` + Global `D=512` `KV/Attn v2` + LSE)
# ==================================================================================================

def build_hand_flash_decode_d512_lse(n_tasks_tc: int, n_chunks: int, subs_per_chunk: int, scale: float):
    """Hand-written uncompressed BF16 FlashDecode (`D=512`) returning `(out_f32, lse_f32)`."""
    tc_mesh = pltpu.TensorCoreMesh(axis_name="tc", num_cores=2)
    raw_rows = subs_per_chunk * 2 * 256
    scale_log2e = jnp.float32(scale * 1.4426950408889634)
    ln2 = jnp.float32(0.6931471805599453)

    def run(q_hbm, kv_raw_u32):
        @pl.kernel(
            out_type=(
                pltpu.HBM((2, n_tasks_tc, 16, 512), jnp.float32),
                pltpu.HBM((2, n_tasks_tc, 16, 128), jnp.float32),
            ),
            mesh=tc_mesh,
            scratch_types=(
                pltpu.VMEM((2, 16, 512), jnp.bfloat16),
                pltpu.VMEM((2, raw_rows, 128), jnp.uint32),
                pltpu.VMEM((2, 16, 512), jnp.float32),
                pltpu.VMEM((2, 16, 128), jnp.float32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ),
            name=f"e2e_hand_d512_t{n_tasks_tc}_c{n_chunks}_s{subs_per_chunk}",
            compiler_params=pltpu.CompilerParams(disable_bounds_checks=True, disable_semaphore_checks=True),
        )
        def kernel(q_ref, kv_ref, out_ref, lse_ref, q_buf, kv_buf, o_buf, lse_buf, s_kv, s_q, s_o, s_l):
            core = jax.lax.axis_index("tc")
            total_steps = n_tasks_tc * n_chunks
            def dma_kv(step, sl): return pltpu.make_async_copy(kv_ref.at[core, step // n_chunks, step % n_chunks], kv_buf.at[sl], s_kv.at[sl])
            def dma_q(ti, qsl): return pltpu.make_async_copy(q_ref.at[core, ti], q_buf.at[qsl], s_q.at[qsl])
            def dma_o(ti, osl): return pltpu.make_async_copy(o_buf.at[osl], out_ref.at[core, ti], s_o.at[osl])
            def dma_l(ti, osl): return pltpu.make_async_copy(lse_buf.at[osl], lse_ref.at[core, ti], s_l.at[osl])

            dma_q(0, 0).start(); dma_kv(0, 0).start()
            @pl.loop(0, n_tasks_tc)
            def _(ti):
                qsl = ti % 2
                dma_q(ti, qsl).wait()
                @pl.when(ti + 1 < n_tasks_tc)
                def _(): dma_q(ti + 1, 1 - qsl).start()
                q0, q1 = q_buf[qsl, :, pl.ds(0, 128)], q_buf[qsl, :, pl.ds(128, 128)]
                q2, q3 = q_buf[qsl, :, pl.ds(256, 128)], q_buf[qsl, :, pl.ds(384, 128)]
                init_st = (
                    jnp.full((16, 128), -1e30, jnp.float32), jnp.zeros((16, 128), jnp.float32),
                    jnp.zeros((16, 128), jnp.float32), jnp.zeros((16, 128), jnp.float32),
                    jnp.zeros((16, 128), jnp.float32), jnp.zeros((16, 128), jnp.float32),
                )
                def chunk_body(ci, st):
                    m_i, l_i, a0, a1, a2, a3 = st
                    step = ti * n_chunks + ci; sl = step % 2
                    dma_kv(step, sl).wait()
                    @pl.when(step + 1 < total_steps)
                    def _(): dma_kv(step + 1, 1 - sl).start()
                    for sb in range(subs_per_chunk):
                        kr = (2 * sb) * 256
                        s = (
                            jnp.dot(q0, pltpu.bitcast(kv_buf[sl, pl.ds(kr + 0, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                            + jnp.dot(q1, pltpu.bitcast(kv_buf[sl, pl.ds(kr + 64, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                            + jnp.dot(q2, pltpu.bitcast(kv_buf[sl, pl.ds(kr + 128, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                            + jnp.dot(q3, pltpu.bitcast(kv_buf[sl, pl.ds(kr + 192, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                        ) * scale_log2e
                        m_blk = jnp.broadcast_to(jnp.max(s, axis=-1, keepdims=True), (16, 128))
                        m_new = jnp.maximum(m_i, m_blk)
                        alpha = jnp.exp2(m_i - m_new)
                        p = jnp.exp2(s - m_new)
                        l_new = l_i * alpha + jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (16, 128))
                        p_bf = p.astype(jnp.bfloat16)
                        vr = (2 * sb + 1) * 256
                        a0 = a0 * alpha + jnp.dot(p_bf, pltpu.bitcast(kv_buf[sl, pl.ds(vr + 0, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                        a1 = a1 * alpha + jnp.dot(p_bf, pltpu.bitcast(kv_buf[sl, pl.ds(vr + 64, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                        a2 = a2 * alpha + jnp.dot(p_bf, pltpu.bitcast(kv_buf[sl, pl.ds(vr + 128, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                        a3 = a3 * alpha + jnp.dot(p_bf, pltpu.bitcast(kv_buf[sl, pl.ds(vr + 192, 64), :], jnp.bfloat16), preferred_element_type=jnp.float32, precision=jax.lax.Precision.DEFAULT)
                        m_i, l_i = m_new, l_new
                    return (m_i, l_i, a0, a1, a2, a3)
                m_f, l_f, a0, a1, a2, a3 = jax.lax.fori_loop(0, n_chunks, chunk_body, init_st)
                osl = ti % 2
                @pl.when(ti >= 2)
                def _(): dma_o(ti - 2, osl).wait(); dma_l(ti - 2, osl).wait()
                inv_l = jnp.float32(1.0) / l_f
                o_buf[osl, :, pl.ds(0, 128)] = a0 * inv_l
                o_buf[osl, :, pl.ds(128, 128)] = a1 * inv_l
                o_buf[osl, :, pl.ds(256, 128)] = a2 * inv_l
                o_buf[osl, :, pl.ds(384, 128)] = a3 * inv_l
                lse_buf[osl] = m_f * ln2 + jnp.log(l_f)
                dma_o(ti, osl).start(); dma_l(ti, osl).start()
            @pl.when(n_tasks_tc >= 2)
            def _():
                p = (n_tasks_tc - 2) % 2; dma_o(n_tasks_tc - 2, p).wait(); dma_l(n_tasks_tc - 2, p).wait()
            p = (n_tasks_tc - 1) % 2; dma_o(n_tasks_tc - 1, p).wait(); dma_l(n_tasks_tc - 1, p).wait()
        return kernel(q_hbm, kv_raw_u32)
    return run


def _try_load_gemma4_mlp_weights(model_dir: str) -> tuple[list, list] | None:
    """Optionally stream real Gemma-4-E2B 35-layer MLP weights from a local safetensors directory."""
    paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not paths:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    idx_map = {}
    for path in paths:
        with open(path, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hl).decode("utf-8"))
            for k, v in hdr.items():
                if k != "__metadata__":
                    idx_map[k] = (path, 8 + hl, v)

    def read_u16(key: str) -> np.ndarray:
        path, base, meta = idx_map[key]
        lo, hi = meta["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + lo)
            return np.frombuffer(f.read(hi - lo), dtype=np.uint16).reshape(meta["shape"]).copy()

    nar, wid = [], []
    for li in range(35):
        pfx = f"model.language_model.layers.{li}"
        if f"{pfx}.mlp.gate_proj.weight" not in idx_map:
            return None
        g = np.ascontiguousarray(read_u16(f"{pfx}.mlp.gate_proj.weight").T)
        u = np.ascontiguousarray(read_u16(f"{pfx}.mlp.up_proj.weight").T)
        d = np.ascontiguousarray(read_u16(f"{pfx}.mlp.down_proj.weight").T)
        pw_u16 = read_u16(f"{pfx}.pre_feedforward_layernorm.weight")
        pw = (pw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        if g.shape == (1536, 6144):
            nar.append((pw, g, u, d))
        elif g.shape == (1536, 12288):
            wid.append((pw, g, u, d))
        else:
            return None
    return (nar, wid) if (len(nar) == 15 and len(wid) == 20) else None


def pack_kv_chunks_d512(k_bf16: np.ndarray, v_bf16: np.ndarray, n_chunks: int, subs_per_chunk: int):
    """Pack `[B, P, 512]` K and V into `[2, B//2, n_chunks, subs_per_chunk*2*512, 128]` for `LanePack-KV v2`."""
    B, P_len, D = k_bf16.shape
    assert D == 512 and P_len == n_chunks * subs_per_chunk * 128
    # [2, B//2, n_chunks, subs_per_chunk, 128, 4, 128]
    k_t = k_bf16.reshape(2, B // 2, n_chunks, subs_per_chunk, 128, 4, 128).transpose(0, 1, 2, 3, 5, 6, 4)
    v_t = v_bf16.reshape(2, B // 2, n_chunks, subs_per_chunk, 128, 4, 128).transpose(0, 1, 2, 3, 5, 4, 6)
    k_rows = k_t.reshape(2, B // 2, n_chunks, subs_per_chunk, 512, 128)
    v_rows = v_t.reshape(2, B // 2, n_chunks, subs_per_chunk, 512, 128)
    kv_bf16 = np.ascontiguousarray(np.stack([k_rows, v_rows], axis=4).reshape(2, B // 2, n_chunks, subs_per_chunk * 2 * 512, 128))
    u16 = kv_bf16.view(np.uint16).reshape(2, B // 2, n_chunks, subs_per_chunk * 2 * 256, 2, 128)
    kv_u32 = np.ascontiguousarray(u16[..., 0, :].astype(np.uint32) | (u16[..., 1, :].astype(np.uint32) << np.uint32(16)))
    return kv_bf16, kv_u32


def part2_e2e_35layer_decode(batch_size: int, contexts: list[int], model_dir: str | None) -> None:
    dev0 = jax.devices()[0]
    B = batch_size
    d_model = 1536
    rng = np.random.default_rng(1302)
    print("\n" + "=" * 108, flush=True)
    print(f"PART 2: Single-Chip 2-TC Megacore 35-Layer Gemma-4-E2B Geometry Decode Stack (`B={B}`, 15x6144 + 20x12288 MLPs + 7 Global D=512 Attn)", flush=True)
    print("=" * 108, flush=True)

    real_mlp = _try_load_gemma4_mlp_weights(model_dir) if model_dir else None
    src_label = f"real checkpoint ({model_dir})" if real_mlp is not None else "synthetic (0.03% pair outliers)"
    print(f"  MLP weight source: {src_label}", flush=True)

    # Build 15 compact + 20 wide MLP layers (exact Gemma-4-E2B 35-layer footprint = 3.11 GB raw)
    nar_pw, wid_pw = [], []
    nar_xla, wid_xla = [], []
    nar_raw_gu, nar_raw_dn, wid_raw_gu, wid_raw_dn = [], [], [], []
    nar_v4_gu, nar_v4_dn, wid_v4_gu, wid_v4_dn = [], [], [], []
    raw_mlp_bytes = 0

    for group_idx, (n_l, d_ff) in enumerate([(15, 6144), (20, 12288)]):
        for li in range(n_l):
            if real_mlp is not None:
                pw, g_u16, u_u16, d_u16 = real_mlp[group_idx][li]
            else:
                pw = rng.uniform(0.8, 1.2, size=(d_model,)).astype(np.float32)
                g_bf = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) * (1.0 / np.sqrt(d_model)), dtype=jnp.bfloat16)
                u_bf = jnp.asarray(rng.standard_normal((d_model, d_ff), dtype=np.float32) * (1.0 / np.sqrt(d_model)), dtype=jnp.bfloat16)
                d_bf = jnp.asarray(rng.standard_normal((d_ff, d_model), dtype=np.float32) * (1.0 / np.sqrt(d_ff)), dtype=jnp.bfloat16)
                g_u16 = inject_pair_outliers_u16(np.asarray(jax.lax.bitcast_convert_type(g_bf, jnp.uint16)), 0.0003, rng)
                u_u16 = inject_pair_outliers_u16(np.asarray(jax.lax.bitcast_convert_type(u_bf, jnp.uint16)), 0.0003, rng)
                d_u16 = inject_pair_outliers_u16(np.asarray(jax.lax.bitcast_convert_type(d_bf, jnp.uint16)), 0.0003, rng)
            raw_mlp_bytes += g_u16.nbytes + u_u16.nbytes + d_u16.nbytes
            gr, dr = pack_raw_for_pallas(g_u16, u_u16, d_u16, 1536, 512, 1536, 512)
            eg4, ed4 = lp.encode_fused_mlp_layer(g_u16, u_u16, d_u16, 1536, 512, 1536, 512, vechash=True)
            pw_tile = np.broadcast_to(pw[None, :], (8, d_model)).copy()
            if group_idx == 0:
                nar_pw.append(pw_tile); nar_raw_gu.append(gr); nar_raw_dn.append(dr)
                nar_v4_gu.append(eg4); nar_v4_dn.append(ed4)
                nar_xla.append((pw, g_u16, u_u16, d_u16))
            else:
                wid_pw.append(pw_tile); wid_raw_gu.append(gr); wid_raw_dn.append(dr)
                wid_v4_gu.append(eg4); wid_v4_dn.append(ed4)
                wid_xla.append((pw, g_u16, u_u16, d_u16))

    # Stack compressed & raw weights on dev0
    n_gu, n_gns, n_gmp, bn_g = lp.stack_f12_weights(nar_v4_gu, sharding=dev0)
    n_dn, n_dns, n_dmp, bn_d = lp.stack_f12_weights(nar_v4_dn, sharding=dev0)
    w_gu, w_gns, w_gmp, bw_g = lp.stack_f12_weights(wid_v4_gu, sharding=dev0)
    w_dn, w_dns, w_dmp, bw_d = lp.stack_f12_weights(wid_v4_dn, sharding=dev0)
    lp_mlp_bytes = bn_g + bn_d + bw_g + bw_d

    n_pw_dev = jax.device_put(np.stack(nar_pw, axis=0), dev0)
    w_pw_dev = jax.device_put(np.stack(wid_pw, axis=0), dev0)
    n_rgu_dev = jax.device_put(np.stack(nar_raw_gu, axis=0), dev0)
    n_rdn_dev = jax.device_put(np.stack(nar_raw_dn, axis=0), dev0)
    w_rgu_dev = jax.device_put(np.stack(wid_raw_gu, axis=0), dev0)
    w_rdn_dev = jax.device_put(np.stack(wid_raw_dn, axis=0), dev0)
    n_li = jax.device_put(np.stack([np.full((128,), i, dtype=np.int32) for i in range(15)], axis=0), dev0)
    w_li = jax.device_put(np.stack([np.full((128,), i, dtype=np.int32) for i in range(20)], axis=0), dev0)

    # XLA MLP tuples (stack along layer axis for lax.fori_loop so compile stays fast!)
    xla_npw = jax.device_put(jnp.asarray(np.stack([t[0] for t in nar_xla], axis=0), dtype=jnp.bfloat16), dev0)
    xla_ng = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(np.stack([t[1] for t in nar_xla], axis=0)), jnp.bfloat16), dev0)
    xla_nu = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(np.stack([t[2] for t in nar_xla], axis=0)), jnp.bfloat16), dev0)
    xla_nd = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(np.stack([t[3] for t in nar_xla], axis=0)), jnp.bfloat16), dev0)
    xla_wpw = jax.device_put(jnp.asarray(np.stack([t[0] for t in wid_xla], axis=0), dtype=jnp.bfloat16), dev0)
    xla_wg = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(np.stack([t[1] for t in wid_xla], axis=0)), jnp.bfloat16), dev0)
    xla_wu = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(np.stack([t[2] for t in wid_xla], axis=0)), jnp.bfloat16), dev0)
    xla_wd = jax.device_put(jax.lax.bitcast_convert_type(jnp.asarray(np.stack([t[3] for t in wid_xla], axis=0)), jnp.bfloat16), dev0)
    del nar_raw_gu, nar_raw_dn, wid_raw_gu, wid_raw_dn, nar_v4_gu, nar_v4_dn, wid_v4_gu, wid_v4_dn, nar_xla, wid_xla
    gc.collect()

    print(f"  35-Layer MLP HBM: Raw={raw_mlp_bytes/1e6:.1f} MB -> LanePack-v4={lp_mlp_bytes/1e6:.1f} MB ({100.0*lp_mlp_bytes/raw_mlp_bytes:.2f}%)", flush=True)

    # Projection matrices for 7 global D=512 attention layers (8 Q heads x 512 = 4096) & tiny 4096-vocab LM head for parity loop
    w_q = jax.device_put(jnp.asarray(rng.standard_normal((7, d_model, 8 * 512), dtype=np.float32) * (1.0 / np.sqrt(d_model)), dtype=jnp.bfloat16), dev0)
    w_o = jax.device_put(jnp.asarray(rng.standard_normal((7, 8 * 512, d_model), dtype=np.float32) * (1.0 / np.sqrt(8 * 512)), dtype=jnp.bfloat16), dev0)
    w_kv_step = jax.device_put(jnp.asarray(rng.standard_normal((3, d_model, 2 * 512), dtype=np.float32) * (1.0 / np.sqrt(d_model)), dtype=jnp.bfloat16), dev0)
    w_lm = jax.device_put(jnp.asarray(rng.standard_normal((d_model, 4096), dtype=np.float32) * (1.0 / np.sqrt(d_model)), dtype=jnp.bfloat16), dev0)

    k_mlp_nar_hand = build_uncompressed_pallas_mlp_kernel(B, d_model, 6144, 1536, 512, 1536, 512, name=f"e2e_hand_nar_b{B}")
    k_mlp_wid_hand = build_uncompressed_pallas_mlp_kernel(B, d_model, 12288, 1536, 512, 1536, 512, name=f"e2e_hand_wid_b{B}")
    k_mlp_nar_v4 = lp.build_fused_mlp_kernel(B, d_model, 6144, 1536, 512, 1536, 512, n_gns, n_gmp, n_dns, n_dmp, name=f"e2e_v4_nar_b{B}", vechash=True)
    k_mlp_wid_v4 = lp.build_fused_mlp_kernel(B, d_model, 12288, 1536, 512, 1536, 512, w_gns, w_gmp, w_dns, w_dmp, name=f"e2e_v4_wid_b{B}", vechash=True)

    # 3 non-shared global KV caches (layers 4, 9, 14) shared across 7 global attention passes (matching Gemma-4-E2B)
    global_src = (0, 1, 2, 2, 2, 2, 2)
    scale = 1.0 / np.sqrt(512.0)

    def _merge_lse_tail(q_8, o_p, lse_p, k_tail, v_tail, tail_mask):
        # q_8: [B, 8, 512], o_p: [B, 8, 512], lse_p: [B, 8], k_tail/v_tail: [B, T_t, 512], tail_mask: [1, 1, T_t]
        s_t = jnp.einsum("bhd,btd->bht", q_8.astype(jnp.float32), k_tail.astype(jnp.float32)) * jnp.float32(scale)
        s_t = jnp.where(tail_mask, s_t, jnp.float32(-1e30))
        m_t = jnp.max(s_t, axis=-1)
        p_t = jnp.where(tail_mask, jnp.exp(s_t - m_t[..., None]), jnp.float32(0.0))
        l_t = jnp.sum(p_t, axis=-1)
        lse_t = m_t + jnp.log(l_t)
        o_t = jnp.einsum("bht,btd->bhd", p_t.astype(jnp.bfloat16), v_tail, preferred_element_type=jnp.float32) / l_t[..., None]
        lse_max = jnp.maximum(lse_p, lse_t)
        wp, wt = jnp.exp(lse_p - lse_max), jnp.exp(lse_t - lse_max)
        return ((o_p * wp[..., None] + o_t * wt[..., None]) / (wp + wt)[..., None]).astype(jnp.bfloat16)

    for P_ctx in contexts:
        subs_per_chunk = 4 if P_ctx >= 4096 else 2
        n_chunks = P_ctx // (subs_per_chunk * 128)
        T_tail = 16
        # Build 3 global D=512 KV caches (each [B, P_ctx, 512] K and V)
        raw_kv_bytes, lp_kv_bytes = 0, 0
        xla_k_list, xla_v_list, hand_kv_list, lp_kv_list = [], [], [], []
        comp_fn = jax.jit(lp.build_vechash_kv_v2_compressor(B // 2, n_chunks, subs_per_chunk, max_ovf_task=512))
        hand_attn_fn = build_hand_flash_decode_d512_lse(B // 2, n_chunks, subs_per_chunk, scale=scale)
        lp_attn_fn = lp.build_lanepack_flash_decode_v2_d512(B // 2, n_chunks, subs_per_chunk, max_ovf_task=512, scale=scale, return_lse=True)

        for gi in range(3):
            k_np = (rng.standard_normal((B, P_ctx, 512)).astype(np.float32) * 0.08).astype(jnp.bfloat16)
            v_np = (rng.standard_normal((B, P_ctx, 512)).astype(np.float32) * 0.08).astype(jnp.bfloat16)
            k_host, v_host = np.asarray(k_np), np.asarray(v_np)
            bk = find_optimal_base_exp(k_host.view(np.uint16))
            bv = find_optimal_base_exp(v_host.view(np.uint16))
            kv_bf16, kv_u32 = pack_kv_chunks_d512(k_host, v_host, n_chunks, subs_per_chunk)
            kv_bf_dev = jax.device_put(jnp.asarray(kv_bf16), dev0)
            bp_kv = jax.device_put(lp.pack_kv_base_exps(bk, bv), dev0)
            kv_c, vh, off_m, oloc, oval, ocnt = comp_fn(kv_bf_dev, bp_kv=bp_kv)
            jax.block_until_ready(kv_c)
            assert int(np.asarray(ocnt)[..., 1].max()) == 0, "Unexpected KV SMEM overflow!"
            raw_kv_bytes += k_host.nbytes + v_host.nbytes
            lp_kv_bytes += kv_c.nbytes + vh.nbytes + off_m.nbytes + oloc.nbytes + oval.nbytes + bp_kv.nbytes
            xla_k_list.append(jax.device_put(jnp.asarray(k_host), dev0))
            xla_v_list.append(jax.device_put(jnp.asarray(v_host), dev0))
            hand_kv_list.append(jax.device_put(jnp.asarray(kv_u32), dev0))
            lp_kv_list.append((kv_c, vh, off_m, oloc, oval, bp_kv))
            del kv_bf_dev, kv_bf16, kv_u32

        xla_k_t, xla_v_t = tuple(xla_k_list), tuple(xla_v_list)
        hand_kv_t, lp_kv_t = tuple(hand_kv_list), tuple(lp_kv_list)
        k_tail_init = tuple(jax.device_put(jnp.zeros((B, T_tail, 512), jnp.bfloat16), dev0) for _ in range(3))
        v_tail_init = tuple(jax.device_put(jnp.zeros((B, T_tail, 512), jnp.bfloat16), dev0) for _ in range(3))
        x_init = jax.device_put(jnp.asarray(rng.standard_normal((B, d_model), dtype=np.float32) * 0.5, dtype=jnp.bfloat16), dev0)

        xla_mlp_args = (xla_npw, xla_ng, xla_nu, xla_nd, xla_wpw, xla_wg, xla_wu, xla_wd, w_q, w_o, w_kv_step)
        hand_mlp_args = (n_pw_dev, n_rgu_dev, n_rdn_dev, n_li, w_pw_dev, w_rgu_dev, w_rdn_dev, w_li, w_q, w_o, w_kv_step)
        lp_mlp_args = (n_pw_dev, n_gu, n_dn, n_li, w_pw_dev, w_gu, w_dn, w_li, w_q, w_o, w_kv_step)

        @jax.jit
        def step_xla(x, mlp_w, ks, vs, kts, vts, tpos):
            npw, ng, nu, nd, wpw, wg, wu, wd, wq, wo, wkvs = mlp_w
            def _nar(i, h):
                hf = h.astype(jnp.float32)
                hn = (hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + 1e-6) * npw[i].astype(jnp.float32)).astype(jnp.bfloat16)
                return h + ((jax.nn.gelu(hn @ ng[i], approximate=True) * (hn @ nu[i])) @ nd[i])
            def _wid(i, h):
                hf = h.astype(jnp.float32)
                hn = (hf * jax.lax.rsqrt(jnp.mean(hf * hf, axis=-1, keepdims=True) + 1e-6) * wpw[i].astype(jnp.float32)).astype(jnp.bfloat16)
                return h + ((jax.nn.gelu(hn @ wg[i], approximate=True) * (hn @ wu[i])) @ wd[i])
            x = jax.lax.fori_loop(0, 15, _nar, x)
            x = jax.lax.fori_loop(0, 20, _wid, x)
            mask_p = jnp.ones((1, 1, P_ctx), dtype=jnp.bool_)
            mask_t = (jnp.arange(T_tail, dtype=jnp.int32) <= tpos)[None, None, :]
            full_mask = jnp.concatenate([mask_p, mask_t], axis=-1)
            new_kts, new_vts = [], []
            for gi in range(3):
                kv_new = x @ wkvs[gi]
                kt_u = jax.lax.dynamic_update_slice(kts[gi], kv_new[:, None, :512], (0, tpos, 0))
                vt_u = jax.lax.dynamic_update_slice(vts[gi], kv_new[:, None, 512:], (0, tpos, 0))
                new_kts.append(kt_u); new_vts.append(vt_u)
            for gl, src in enumerate(global_src):
                q_8 = (x @ wq[gl]).reshape(B, 8, 512)
                k_all = jnp.concatenate([ks[src], new_kts[src]], axis=1)
                v_all = jnp.concatenate([vs[src], new_vts[src]], axis=1)
                sc = jnp.einsum("bhd,btd->bht", q_8.astype(jnp.float32), k_all.astype(jnp.float32)) * jnp.float32(scale)
                sc = jnp.where(full_mask, sc, jnp.float32(-1e30))
                pr = jax.nn.softmax(sc, axis=-1).astype(jnp.bfloat16)
                ao = jnp.einsum("bht,btd->bhd", pr, v_all, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
                x = x + (ao.reshape(B, 8 * 512) @ wo[gl])
            return x, tuple(new_kts), tuple(new_vts)

        @jax.jit
        def step_hand(x, mlp_w, hkvs, kts, vts, tpos):
            npw, nrgu, nrdn, nli, wpw, wrgu, wrdn, wli, wq, wo, wkvs = mlp_w
            x = jax.lax.fori_loop(0, 15, lambda i, h: h + k_mlp_nar_hand(h, npw, nrgu, nrdn, nli[i]), x)
            x = jax.lax.fori_loop(0, 20, lambda i, h: h + k_mlp_wid_hand(h, wpw, wrgu, wrdn, wli[i]), x)
            t_mask = (jnp.arange(T_tail, dtype=jnp.int32) <= tpos)[None, None, :]
            new_kts, new_vts = [], []
            for gi in range(3):
                kv_new = x @ wkvs[gi]
                new_kts.append(jax.lax.dynamic_update_slice(kts[gi], kv_new[:, None, :512], (0, tpos, 0)))
                new_vts.append(jax.lax.dynamic_update_slice(vts[gi], kv_new[:, None, 512:], (0, tpos, 0)))
            for gl, src in enumerate(global_src):
                q_8 = (x @ wq[gl]).reshape(B, 8, 512)
                q_pad = jnp.pad(q_8, ((0, 0), (0, 8), (0, 0))).reshape(2, B // 2, 16, 512)
                o_p, lse_p = hand_attn_fn(q_pad, hkvs[src])
                ao = _merge_lse_tail(q_8, o_p.reshape(B, 16, 512)[:, :8, :], lse_p.reshape(B, 16, 128)[:, :8, 0], new_kts[src], new_vts[src], t_mask)
                x = x + (ao.reshape(B, 8 * 512) @ wo[gl])
            return x, tuple(new_kts), tuple(new_vts)

        @jax.jit
        def step_lanepack(x, mlp_w, lpkvs, kts, vts, tpos):
            npw, ngu, ndn, nli, wpw, wgu, wdn, wli, wq, wo, wkvs = mlp_w
            x = jax.lax.fori_loop(0, 15, lambda i, h: h + k_mlp_nar_v4(h, npw, *ngu, *ndn, nli[i]), x)
            x = jax.lax.fori_loop(0, 20, lambda i, h: h + k_mlp_wid_v4(h, wpw, *wgu, *wdn, wli[i]), x)
            t_mask = (jnp.arange(T_tail, dtype=jnp.int32) <= tpos)[None, None, :]
            new_kts, new_vts = [], []
            for gi in range(3):
                kv_new = x @ wkvs[gi]
                new_kts.append(jax.lax.dynamic_update_slice(kts[gi], kv_new[:, None, :512], (0, tpos, 0)))
                new_vts.append(jax.lax.dynamic_update_slice(vts[gi], kv_new[:, None, 512:], (0, tpos, 0)))
            for gl, src in enumerate(global_src):
                q_8 = (x @ wq[gl]).reshape(B, 8, 512)
                q_pad = jnp.pad(q_8, ((0, 0), (0, 8), (0, 0))).reshape(2, B // 2, 16, 512)
                kv_c_s, vh_s, off_s, ol_s, ov_s, bp_s = lpkvs[src]
                o_p, lse_p = lp_attn_fn(q_pad, kv_c_s, vh_s, off_s, ol_s, ov_s, bp_kv=bp_s)
                ao = _merge_lse_tail(q_8, o_p.reshape(B, 16, 512)[:, :8, :], lse_p.reshape(B, 16, 128)[:, :8, 0], new_kts[src], new_vts[src], t_mask)
                x = x + (ao.reshape(B, 8 * 512) @ wo[gl])
            return x, tuple(new_kts), tuple(new_vts)

        # Verify 8-step autoregressive greedy decode parity (`LanePack` vs `Hand-Uncompressed`) on shortest context
        tpos0 = jax.device_put(jnp.asarray(0, dtype=jnp.int32), dev0)
        if P_ctx == contexts[0]:
            xh, kth, vth = x_init, k_tail_init, v_tail_init
            xl, ktl, vtl = x_init, k_tail_init, v_tail_init
            matches, total_tok, max_diff_8 = 0, 0, 0.0
            for s in range(8):
                tp = jax.device_put(jnp.asarray(s, dtype=jnp.int32), dev0)
                xh, kth, vth = step_hand(xh, hand_mlp_args, hand_kv_t, kth, vth, tp)
                xl, ktl, vtl = step_lanepack(xl, lp_mlp_args, lp_kv_t, ktl, vtl, tp)
                max_diff_8 = max(max_diff_8, float(np.max(np.abs(np.asarray(xh, np.float32) - np.asarray(xl, np.float32)))))
                tok_h = np.asarray(jnp.argmax(xh @ w_lm, axis=-1))
                tok_l = np.asarray(jnp.argmax(xl @ w_lm, axis=-1))
                matches += int(np.sum(tok_h == tok_l))
                total_tok += B
            print(
                f"  [8-Step Autoregressive Parity @ P={P_ctx}] Greedy match vs Hand-Uncomp={matches}/{total_tok} "
                f"({100.0*matches/total_tok:.1f}%) | max|hidden diff|={max_diff_8:.1e}",
                flush=True,
            )
            assert max_diff_8 == 0.0 and matches == total_tok, f"Autoregressive parity failed: diff={max_diff_8}"

        # Single-step bit-exact check + timing
        yh, _, _ = step_hand(x_init, hand_mlp_args, hand_kv_t, k_tail_init, v_tail_init, tpos0)
        yl, _, _ = step_lanepack(x_init, lp_mlp_args, lp_kv_t, k_tail_init, v_tail_init, tpos0)
        step_diff = float(np.max(np.abs(np.asarray(yh, np.float32) - np.asarray(yl, np.float32))))
        assert step_diff == 0.0, f"Full 35-layer bit-exact mismatch: {step_diff}"

        t_xla, t_xla_p95, _, _ = bench_stats_ms(step_xla, (x_init, xla_mlp_args, xla_k_t, xla_v_t, k_tail_init, v_tail_init, tpos0))
        t_hand, t_hand_p95, _, _ = bench_stats_ms(step_hand, (x_init, hand_mlp_args, hand_kv_t, k_tail_init, v_tail_init, tpos0))
        t_lp, t_lp_p95, t_lp_min, t_lp_max = bench_stats_ms(step_lanepack, (x_init, lp_mlp_args, lp_kv_t, k_tail_init, v_tail_init, tpos0))

        tot_raw = raw_mlp_bytes + raw_kv_bytes
        tot_lp = lp_mlp_bytes + lp_kv_bytes
        print(
            f"  P={P_ctx:5d} | Active HBM={tot_raw/1e6:6.1f}->{tot_lp/1e6:6.1f} MB ({100.0*tot_lp/tot_raw:.2f}%, -{(tot_raw-tot_lp)/1e6:.0f} MB) | "
            f"XLA={t_xla:6.2f}ms(P95={t_xla_p95:5.2f}) | Hand={t_hand:6.2f}ms(P95={t_hand_p95:5.2f}) | "
            f"LanePack={t_lp:6.2f}ms(P95={t_lp_p95:5.2f}, [{t_lp_min:.2f},{t_lp_max:.2f}], {1000.0*B/t_lp:5.0f} tok/s) | "
            f"vs XLA={t_xla/t_lp:.3f}x | vs Hand={t_hand/t_lp:.3f}x | max|diff|={step_diff:.1e}",
            flush=True,
        )
        del xla_k_list, xla_v_list, hand_kv_list, lp_kv_list, xla_k_t, xla_v_t, hand_kv_t, lp_kv_t
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--contexts", nargs="+", type=int, default=[8192, 16384, 32768])
    ap.add_argument("--model-dir", type=str, default=None, help="Optional local Gemma-4 safetensors checkpoint directory.")
    ap.add_argument("--skip-reshard", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    args = ap.parse_args()
    print(
        f"LanePack End-to-End Reshard (4-Chip) & 35-Layer Decode Benchmark (Single-Chip 2-TC) | "
        f"{env_summary()} | devices={len(jax.devices())}",
        flush=True,
    )
    if not args.skip_reshard:
        part1_vechash_online_reshard()
    if not args.skip_decode:
        part2_e2e_35layer_decode(args.batch_size, args.contexts, args.model_dir)


if __name__ == "__main__":
    main()
