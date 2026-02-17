#!/usr/bin/env python3
"""
Generate i32 weight files for V-proj and O-proj (higher precision than i16).

Uses fixed scale = 2^24, giving ~24 bits of effective weight precision
vs ~15 bits for the current i16 per-row quantization.

Outputs:
  model-qwen05/weights/layer{0-23}_v32.bin  — V-proj [KV_DIM x HIDDEN_SIZE] as i32
  model-qwen05/weights/layer{0-23}_o32.bin  — O-proj [HIDDEN_SIZE x HIDDEN_SIZE] as i32
"""

import struct
import json
import numpy as np
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "model-qwen05")
OUT_DIR = os.path.join(MODEL_DIR, "weights")

NUM_LAYERS = 24
HIDDEN_SIZE = 896
KV_DIM = 128
W32_SCALE = 1 << 24  # 16,777,216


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


def to_i32_fixed(arr, scale=W32_SCALE):
    """Convert float weight matrix to i32 with fixed scale."""
    scaled = np.round(arr.astype(np.float64) * scale)
    max_val = np.max(np.abs(scaled))
    if max_val > 2**31 - 1:
        print(f"  WARNING: overflow at scale {scale}, max_val={max_val:.0f}, reducing scale")
        scale = int((2**31 - 1) / np.max(np.abs(arr)))
        scaled = np.round(arr.astype(np.float64) * scale)
        print(f"  Reduced scale to {scale}")
    return np.clip(scaled, -(2**31), 2**31 - 1).astype(np.int32), scale


def main():
    safetensors_path = os.path.join(MODEL_DIR, "model.safetensors")
    if not os.path.exists(safetensors_path):
        print(f"ERROR: {safetensors_path} not found")
        sys.exit(1)

    print("Reading safetensors...")
    tensors = read_safetensors(safetensors_path)
    print(f"Loaded {len(tensors)} tensors")

    total_bytes = 0
    for layer_idx in range(NUM_LAYERS):
        prefix = f"model.layers.{layer_idx}"

        # V-proj: [KV_DIM, HIDDEN_SIZE] = [128, 896]
        v_float = tensors[f"{prefix}.self_attn.v_proj.weight"]
        v_i32, v_scale = to_i32_fixed(v_float)
        v_path = os.path.join(OUT_DIR, f"layer{layer_idx}_v32.bin")
        v_i32.tofile(v_path)

        # O-proj: [HIDDEN_SIZE, HIDDEN_SIZE] = [896, 896]
        o_float = tensors[f"{prefix}.self_attn.o_proj.weight"]
        o_i32, o_scale = to_i32_fixed(o_float)
        o_path = os.path.join(OUT_DIR, f"layer{layer_idx}_o32.bin")
        o_i32.tofile(o_path)

        v_size = os.path.getsize(v_path)
        o_size = os.path.getsize(o_path)
        total_bytes += v_size + o_size

        if layer_idx < 2 or layer_idx == NUM_LAYERS - 1:
            v_max = np.max(np.abs(v_float))
            o_max = np.max(np.abs(o_float))
            print(f"  L{layer_idx}: v32={v_size/1024:.0f}KB (max_w={v_max:.4f}, scale={v_scale})"
                  f"  o32={o_size/1024:.0f}KB (max_w={o_max:.4f}, scale={o_scale})")
        elif layer_idx == 2:
            print(f"  ... (layers 2-{NUM_LAYERS-2} similar)")

    print(f"\nTotal i32 weight files: {total_bytes/1024/1024:.1f} MB")
    print(f"Scale: {W32_SCALE} (2^24 = {W32_SCALE})")
    print(f"Precision improvement: ~{W32_SCALE/32767:.0f}x over i16 per-row")


if __name__ == "__main__":
    main()
