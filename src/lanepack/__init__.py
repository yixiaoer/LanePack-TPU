"""LanePack: Hardware-Aware Lossless Tensor Compression for TPUs.

Unified package exposing the verified TPU v4-8 silicon codecs and Megacore Pallas kernels:
  - `f12`:   LanePack-F12 fixed 12-bit interleaved VREG codec (`3.50 cyc/VREG` v2 bit-aligned, `4.00/4.14 cyc/VREG` v1)
             + VecHash zero-CPU online encoder
  - `hz`:    LanePack-HZ224 / LanePack-HZ24 zero-LUT channel-shifted hierarchical codec + Zero-Mantissa Omission
             + Megacore 1,024-stream parallel on-TPU online encoder (`44-50 GB/s`) & TPU Dense/ZMO decoder
  - `gemm`:  LanePack-GEMM Megacore 2-TC persistent fused `RMSNorm + Gate/Up + GeGLU + Down` MLP
             (auto zero-spill `vmem_acc`, 28-op bit-aligned `LanePack-F12 v2`, and `v4` In-Register `VecHash`)
  - `kv`:    LanePack-KV v1/v2 on-TPU online lossless BF16 KV cache (`157-192 GB/s` via 2-slot VecHash,
             with `compress_kv_v2_safe` deterministic retry/fallback) + LanePack-Attention v1/v2 FlashDecode (`D=128/512`, optional `return_lse`)
"""

from .f12 import (
    F12EncodedMatrix,
    build_vechash_online_encoder,
    decode_f12_cpu,
    encode_f12_cpu,
    encode_f12_k_grouped,
    encode_f12_k_grouped_vechash,
)
from .hz import (
    HZEncodedTensor,
    audit_hz_compression,
    build_hz224_decoder_tpu,
    build_hz_online_encoder_tpu,
    decode_hz_cpu,
    encode_hz224_tpu_shard,
    encode_hz_cpu,
    hz224_decoder_args,
    unpack_hz224_tpu_output,
    verify_hz_online_roundtrip,
)
from .gemm import (
    FusedMLPStack,
    StackedF12Weights,
    build_fused_mlp_kernel,
    encode_fused_mlp_layer,
    stack_f12_weights,
)
from .kv import (
    SafeCompressedKVv2,
    build_lanepack_flash_decode,
    build_lanepack_flash_decode_d512,
    build_lanepack_flash_decode_v2,
    build_lanepack_flash_decode_v2_d512,
    build_online_kv_compressor,
    build_online_kv_decompressor,
    build_vechash_kv_v2_compressor,
    build_vechash_kv_v2_decompressor,
    compress_kv_v2_safe,
    decompress_kv_v2_safe,
    flash_decode_v2_safe,
    pack_kv_base_exps,
)

__all__ = [
    "F12EncodedMatrix",
    "build_vechash_online_encoder",
    "decode_f12_cpu",
    "encode_f12_cpu",
    "encode_f12_k_grouped",
    "encode_f12_k_grouped_vechash",
    "HZEncodedTensor",
    "audit_hz_compression",
    "build_hz224_decoder_tpu",
    "build_hz_online_encoder_tpu",
    "decode_hz_cpu",
    "encode_hz224_tpu_shard",
    "encode_hz_cpu",
    "hz224_decoder_args",
    "unpack_hz224_tpu_output",
    "verify_hz_online_roundtrip",
    "FusedMLPStack",
    "StackedF12Weights",
    "build_fused_mlp_kernel",
    "encode_fused_mlp_layer",
    "stack_f12_weights",
    "SafeCompressedKVv2",
    "build_lanepack_flash_decode",
    "build_lanepack_flash_decode_d512",
    "build_lanepack_flash_decode_v2",
    "build_lanepack_flash_decode_v2_d512",
    "build_online_kv_compressor",
    "build_online_kv_decompressor",
    "build_vechash_kv_v2_compressor",
    "build_vechash_kv_v2_decompressor",
    "compress_kv_v2_safe",
    "decompress_kv_v2_safe",
    "flash_decode_v2_safe",
    "pack_kv_base_exps",
]
