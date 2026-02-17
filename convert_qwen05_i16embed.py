#!/usr/bin/env python3
"""
Generate i16 embedding file for higher-precision embedding lookup.

Current i8 embedding (scale=512) has ~4.5% RMS error vs float.
i16 embedding (scale=65536=ACT_SCALE) has ~0.1% RMS error.

The i16 values are already at ACT_SCALE, so the host loads them
directly as i32 with no multiplication needed.

Outputs:
  model-qwen05/weights/embed16.bin  — [i16; 151936 * 896]
"""

import struct
import json
import numpy as np
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "model-qwen05")
OUT_DIR = os.path.join(MODEL_DIR, "weights")

VOCAB_SIZE = 151936
HIDDEN_SIZE = 896
EMBED_SCALE = 65536  # = ACT_SCALE, so embed_i16 values are directly at activation scale


def read_safetensors(path):
    with open(path, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header_json = f.read(header_size).decode("utf-8")
        data_start = 8 + header_size
        meta = json.loads(header_json)
        tensors = {}
        raw_data = None
        for key, info in meta.items():
            if key == "__metadata__":
                continue
            shape = info["shape"]
            offsets = info["data_offsets"]
            start, end = offsets
            if raw_data is None:
                f.seek(data_start)
                raw_data = f.read()
            raw = raw_data[start:end]
            dtype_str = info.get("dtype", "BF16")
            if dtype_str == "BF16":
                bf16_ints = np.frombuffer(raw, dtype=np.uint16)
                f32_ints = bf16_ints.astype(np.uint32) << 16
                arr = np.frombuffer(f32_ints.tobytes(), dtype=np.float32).reshape(shape)
            elif dtype_str == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            else:
                bf16_ints = np.frombuffer(raw, dtype=np.uint16)
                f32_ints = bf16_ints.astype(np.uint32) << 16
                arr = np.frombuffer(f32_ints.tobytes(), dtype=np.float32).reshape(shape)
            tensors[key] = arr
        return tensors


def main():
    safetensors_path = os.path.join(MODEL_DIR, "model.safetensors")
    if not os.path.exists(safetensors_path):
        print(f"ERROR: {safetensors_path} not found")
        sys.exit(1)

    print("Reading safetensors...")
    tensors = read_safetensors(safetensors_path)

    embed_float = tensors["model.embed_tokens.weight"]
    assert embed_float.shape == (VOCAB_SIZE, HIDDEN_SIZE), f"Unexpected shape: {embed_float.shape}"

    max_abs = np.max(np.abs(embed_float))
    print(f"Embedding shape: {embed_float.shape}")
    print(f"Float max_abs: {max_abs:.6f}")
    print(f"Scale: {EMBED_SCALE}")
    print(f"Max scaled value: {max_abs * EMBED_SCALE:.1f} (i16 max: 32767)")

    # Convert to i16
    scaled = np.round(embed_float.astype(np.float64) * EMBED_SCALE)
    n_clip = np.sum(np.abs(scaled) > 32767)
    if n_clip > 0:
        pct = 100.0 * n_clip / scaled.size
        print(f"WARNING: {n_clip} values clipped ({pct:.4f}%)")
    else:
        print("No clipping (all values fit in i16)")

    embed_i16 = np.clip(scaled, -32768, 32767).astype(np.int16)

    # Compare precision vs i8
    embed_i8 = np.clip(np.round(embed_float * 512), -128, 127).astype(np.int8)
    # Reconstruct at ACT_SCALE
    recon_i8 = embed_i8.astype(np.float64) * 128.0  # i8 * (65536/512)
    recon_i16 = embed_i16.astype(np.float64)  # already at scale 65536
    ref = embed_float.astype(np.float64) * EMBED_SCALE

    rms_i8 = np.sqrt(np.mean((recon_i8 - ref) ** 2))
    rms_i16 = np.sqrt(np.mean((recon_i16 - ref) ** 2))
    ref_rms = np.sqrt(np.mean(ref ** 2))
    print(f"\nPrecision comparison (at ACT_SCALE):")
    print(f"  i8  RMS error: {rms_i8:.1f} ({100*rms_i8/ref_rms:.3f}% of signal)")
    print(f"  i16 RMS error: {rms_i16:.1f} ({100*rms_i16/ref_rms:.3f}% of signal)")
    print(f"  Improvement:   {rms_i8/rms_i16:.1f}x")

    # Cosine similarity on a sample row
    sample_idx = 791  # common token
    ref_row = ref[sample_idx]
    i8_row = recon_i8[sample_idx]
    i16_row = recon_i16[sample_idx]
    cos_i8 = np.dot(ref_row, i8_row) / (np.linalg.norm(ref_row) * np.linalg.norm(i8_row))
    cos_i16 = np.dot(ref_row, i16_row) / (np.linalg.norm(ref_row) * np.linalg.norm(i16_row))
    print(f"\nSample token {sample_idx} cosine similarity:")
    print(f"  i8  vs float: {cos_i8:.8f}")
    print(f"  i16 vs float: {cos_i16:.8f}")

    # Save
    out_path = os.path.join(OUT_DIR, "embed16.bin")
    embed_i16.tofile(out_path)
    size_mb = os.path.getsize(out_path) / 1024 / 1024
    print(f"\nSaved: {out_path}")
    print(f"Size: {size_mb:.1f} MB (vs {VOCAB_SIZE * HIDDEN_SIZE / 1024 / 1024:.1f} MB for i8)")


if __name__ == "__main__":
    main()
