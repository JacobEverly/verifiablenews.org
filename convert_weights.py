#!/usr/bin/env python3
"""
Convert TinyStories-656K safetensors (BF16) to i32 fixed-point Rust arrays.
Scale factor: 256 (power of 2 for efficient bit-shift division in the guest).

Weight value w_float is stored as: w_i32 = round(w_float * 256)
To recover: w_float ≈ w_i32 / 256 = w_i32 >> 8
"""

import struct
import json
import numpy as np
import os

SCALE = 256
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.safetensors")
OUT_DIR = os.path.join(os.path.dirname(__file__), "methods", "guest", "src", "weights")


def read_safetensors(path):
    """Read safetensors file, converting BF16 to float32."""
    with open(path, "rb") as f:
        header_size = struct.unpack("<Q", f.read(8))[0]
        header_json = f.read(header_size).decode("utf-8")
        data_start = 8 + header_size
        meta = json.loads(header_json)

        tensors = {}
        for key, info in meta.items():
            if key == "__metadata__":
                continue
            shape = info["shape"]
            dtype = info["dtype"]
            offsets = info["data_offsets"]
            start, end = offsets

            f.seek(data_start + start)
            raw = f.read(end - start)

            if dtype == "BF16":
                # BF16: 2 bytes per element, convert to float32
                n_elements = 1
                for s in shape:
                    n_elements *= s
                bf16_ints = np.frombuffer(raw, dtype=np.uint16)
                # BF16 to F32: shift left by 16 bits
                f32_ints = bf16_ints.astype(np.uint32) << 16
                arr = np.frombuffer(f32_ints.tobytes(), dtype=np.float32).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
            else:
                raise ValueError(f"Unsupported dtype: {dtype}")

            tensors[key] = arr
        return tensors


def to_fixed(arr, scale=SCALE):
    """Convert float array to i32 fixed-point."""
    return np.clip(np.round(arr * scale), -2**30, 2**30).astype(np.int32)


def write_rust_1d(f, name, arr):
    """Write a 1D array as a Rust const."""
    fixed = to_fixed(arr)
    f.write(f"pub const {name}: [i32; {len(fixed)}] = [\n")
    for i, v in enumerate(fixed):
        f.write(f"    {v},\n")
    f.write("];\n\n")


def write_rust_2d(f, name, arr):
    """Write a 2D array as a flat Rust const with dimensions."""
    rows, cols = arr.shape
    fixed = to_fixed(arr)
    f.write(f"// Shape: [{rows}, {cols}], row-major\n")
    f.write(f"pub const {name}_ROWS: usize = {rows};\n")
    f.write(f"pub const {name}_COLS: usize = {cols};\n")
    f.write(f"pub const {name}: [i32; {rows * cols}] = [\n")
    flat = fixed.flatten()
    # Write in chunks for readability
    for i in range(0, len(flat), 16):
        chunk = flat[i : i + 16]
        f.write("    " + ", ".join(str(v) for v in chunk) + ",\n")
    f.write("];\n\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Reading model from {MODEL_PATH}...")
    tensors = read_safetensors(MODEL_PATH)

    print("Weight statistics:")
    for key, arr in sorted(tensors.items()):
        print(f"  {key}: shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}, std={arr.std():.4f}")

    # Write embedding weights
    with open(os.path.join(OUT_DIR, "embed.rs"), "w") as f:
        f.write("// Token embeddings: [vocab_size=2048, hidden_size=128]\n")
        f.write(f"pub const SCALE: i32 = {SCALE};\n\n")
        write_rust_2d(f, "EMBED_TOKENS", tensors["model.embed_tokens.weight"])
    print("Wrote embed.rs")

    # Write per-layer weights
    for layer_idx in range(2):
        prefix = f"model.layers.{layer_idx}"
        with open(os.path.join(OUT_DIR, f"layer{layer_idx}.rs"), "w") as f:
            f.write(f"// Layer {layer_idx} weights\n\n")

            # Attention weights
            write_rust_2d(f, "Q_PROJ", tensors[f"{prefix}.self_attn.q_proj.weight"])
            write_rust_2d(f, "K_PROJ", tensors[f"{prefix}.self_attn.k_proj.weight"])
            write_rust_2d(f, "V_PROJ", tensors[f"{prefix}.self_attn.v_proj.weight"])
            write_rust_2d(f, "O_PROJ", tensors[f"{prefix}.self_attn.o_proj.weight"])

            # MLP weights
            write_rust_2d(f, "GATE_PROJ", tensors[f"{prefix}.mlp.gate_proj.weight"])
            write_rust_2d(f, "UP_PROJ", tensors[f"{prefix}.mlp.up_proj.weight"])
            write_rust_2d(f, "DOWN_PROJ", tensors[f"{prefix}.mlp.down_proj.weight"])

            # Layer norms
            write_rust_1d(f, "INPUT_LAYERNORM", tensors[f"{prefix}.input_layernorm.weight"])
            write_rust_1d(f, "POST_ATTN_LAYERNORM", tensors[f"{prefix}.post_attention_layernorm.weight"])

        print(f"Wrote layer{layer_idx}.rs")

    # Write final norm
    with open(os.path.join(OUT_DIR, "norm.rs"), "w") as f:
        f.write("// Final RMS norm weights\n")
        write_rust_1d(f, "FINAL_NORM", tensors["model.norm.weight"])
    print("Wrote norm.rs")

    # Note: lm_head is tied to embed_tokens, so we reuse EMBED_TOKENS

    # Write a mod.rs to include all weight files
    with open(os.path.join(OUT_DIR, "mod.rs"), "w") as f:
        f.write("// Auto-generated weight files for TinyStories-656K\n")
        f.write(f"pub const SCALE: i32 = {SCALE};\n")
        f.write(f"pub const HIDDEN_SIZE: usize = 128;\n")
        f.write(f"pub const INTERMEDIATE_SIZE: usize = 384;\n")
        f.write(f"pub const NUM_HEADS: usize = 8;\n")
        f.write(f"pub const NUM_KV_HEADS: usize = 4;\n")
        f.write(f"pub const HEAD_DIM: usize = 16;\n")  # 128 / 8
        f.write(f"pub const VOCAB_SIZE: usize = 2048;\n")
        f.write(f"pub const NUM_LAYERS: usize = 2;\n")
        f.write(f"pub const MAX_SEQ_LEN: usize = 512;\n\n")
        f.write("pub mod embed;\n")
        f.write("pub mod layer0;\n")
        f.write("pub mod layer1;\n")
        f.write("pub mod norm;\n")
    print("Wrote mod.rs")

    # Print total size
    total_params = sum(arr.size for arr in tensors.values())
    total_bytes = total_params * 4  # i32 = 4 bytes
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Total weight size (i32): {total_bytes:,} bytes ({total_bytes/1024:.1f} KB)")


if __name__ == "__main__":
    main()
