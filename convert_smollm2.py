#!/usr/bin/env python3
"""
Convert SmolLM2-135M safetensors (BF16) to i8 fixed-point Rust arrays.

Weight quantization scheme (W8A32):
- Large weight matrices (attention projections, MLP): stored as i8, scale=64
- Small vectors (RMSNorm gamma): stored as i32, scale=256 (need precision)
- Embedding table: stored as i8, scale=64

At runtime: matmul accumulates (i8_weight * i32_activation) in i64,
then rescales. Activations stay at i32 scale=256 throughout.
"""

import struct
import json
import numpy as np
import os

WEIGHT_SCALE = 64   # i8 weight scale (fits range [-2.0, 1.98] in i8)
ACT_SCALE = 256     # i32 activation scale (same as TinyStories version)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model-smollm2", "model.safetensors")
OUT_DIR = os.path.join(os.path.dirname(__file__), "methods", "guest", "src", "weights")

NUM_LAYERS = 30
HIDDEN_SIZE = 576
INTERMEDIATE_SIZE = 1536
NUM_HEADS = 9
NUM_KV_HEADS = 3
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS  # 64
VOCAB_SIZE = 49152


def read_safetensors(path):
    """Read safetensors file, converting BF16 to float32."""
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
            n_elements = 1
            for s in shape:
                n_elements *= s
            bf16_ints = np.frombuffer(raw, dtype=np.uint16)
            f32_ints = bf16_ints.astype(np.uint32) << 16
            arr = np.frombuffer(f32_ints.tobytes(), dtype=np.float32).reshape(shape)
            tensors[key] = arr
        return tensors


def to_i8(arr, scale=WEIGHT_SCALE):
    """Convert float array to i8 fixed-point."""
    return np.clip(np.round(arr * scale), -128, 127).astype(np.int8)


def to_i32(arr, scale=ACT_SCALE):
    """Convert float array to i32 fixed-point (for norms)."""
    return np.clip(np.round(arr * scale), -2**30, 2**30).astype(np.int32)


def write_i8_2d(f, name, arr):
    """Write a 2D array as flat i8 Rust const."""
    rows, cols = arr.shape
    fixed = to_i8(arr)
    f.write(f"// Shape: [{rows}, {cols}], row-major\n")
    f.write(f"pub const {name}_ROWS: usize = {rows};\n")
    f.write(f"pub const {name}_COLS: usize = {cols};\n")
    f.write(f"pub const {name}: [i8; {rows * cols}] = [\n")
    flat = fixed.flatten()
    for i in range(0, len(flat), 32):
        chunk = flat[i:i+32]
        f.write("    " + ", ".join(str(v) for v in chunk) + ",\n")
    f.write("];\n\n")


def write_i32_1d(f, name, arr):
    """Write a 1D array as i32 Rust const (for norm weights)."""
    fixed = to_i32(arr)
    f.write(f"pub const {name}: [i32; {len(fixed)}] = [\n")
    for i in range(0, len(fixed), 16):
        chunk = fixed[i:i+16]
        f.write("    " + ", ".join(str(v) for v in chunk) + ",\n")
    f.write("];\n\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Reading model from {MODEL_PATH}...")
    tensors = read_safetensors(MODEL_PATH)

    print("Weight statistics:")
    for key in sorted(tensors.keys()):
        arr = tensors[key]
        print(f"  {key}: shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}, std={arr.std():.4f}")

    # Check i8 quantization clipping
    clip_count = 0
    total_count = 0
    for key, arr in tensors.items():
        if len(arr.shape) == 2:  # weight matrices
            clipped = np.sum(np.abs(arr * WEIGHT_SCALE) > 127)
            clip_count += clipped
            total_count += arr.size
    print(f"\ni8 clipping: {clip_count:,} / {total_count:,} values ({100*clip_count/total_count:.2f}%)")

    # Write embedding weights (i8)
    print("\nWriting embedding weights...")
    with open(os.path.join(OUT_DIR, "embed.rs"), "w") as f:
        f.write("// Token embeddings: [vocab_size=49152, hidden_size=576] as i8\n")
        f.write(f"pub const WEIGHT_SCALE: i32 = {WEIGHT_SCALE};\n")
        f.write(f"pub const ACT_SCALE: i32 = {ACT_SCALE};\n\n")
        write_i8_2d(f, "EMBED_TOKENS", tensors["model.embed_tokens.weight"])
    print(f"  embed.rs: {os.path.getsize(os.path.join(OUT_DIR, 'embed.rs'))/1024/1024:.1f} MB")

    # Write per-layer weights
    for layer_idx in range(NUM_LAYERS):
        prefix = f"model.layers.{layer_idx}"
        fname = f"layer{layer_idx}.rs"
        with open(os.path.join(OUT_DIR, fname), "w") as f:
            f.write(f"// Layer {layer_idx} weights (i8 for matrices, i32 for norms)\n\n")

            # Attention projections (i8)
            write_i8_2d(f, "Q_PROJ", tensors[f"{prefix}.self_attn.q_proj.weight"])
            write_i8_2d(f, "K_PROJ", tensors[f"{prefix}.self_attn.k_proj.weight"])
            write_i8_2d(f, "V_PROJ", tensors[f"{prefix}.self_attn.v_proj.weight"])
            write_i8_2d(f, "O_PROJ", tensors[f"{prefix}.self_attn.o_proj.weight"])

            # MLP projections (i8)
            write_i8_2d(f, "GATE_PROJ", tensors[f"{prefix}.mlp.gate_proj.weight"])
            write_i8_2d(f, "UP_PROJ", tensors[f"{prefix}.mlp.up_proj.weight"])
            write_i8_2d(f, "DOWN_PROJ", tensors[f"{prefix}.mlp.down_proj.weight"])

            # RMSNorm weights (i32 for precision)
            write_i32_1d(f, "INPUT_LAYERNORM", tensors[f"{prefix}.input_layernorm.weight"])
            write_i32_1d(f, "POST_ATTN_LAYERNORM", tensors[f"{prefix}.post_attention_layernorm.weight"])

        size_mb = os.path.getsize(os.path.join(OUT_DIR, fname)) / 1024 / 1024
        if layer_idx < 3 or layer_idx >= NUM_LAYERS - 1:
            print(f"  {fname}: {size_mb:.1f} MB")
        elif layer_idx == 3:
            print(f"  ... (layers 3-{NUM_LAYERS-2} similar)")

    # Final norm (i32)
    with open(os.path.join(OUT_DIR, "norm.rs"), "w") as f:
        f.write("// Final RMS norm weights (i32 for precision)\n")
        write_i32_1d(f, "FINAL_NORM", tensors["model.norm.weight"])
    print(f"  norm.rs written")

    # Write mod.rs
    with open(os.path.join(OUT_DIR, "mod.rs"), "w") as f:
        f.write("// Auto-generated weight files for SmolLM2-135M\n")
        f.write(f"pub const WEIGHT_SCALE: i32 = {WEIGHT_SCALE};\n")
        f.write(f"pub const ACT_SCALE: i32 = {ACT_SCALE};\n")
        f.write(f"// Combined scale shift: weight_scale * act_scale = {WEIGHT_SCALE * ACT_SCALE}\n")
        f.write(f"// To get back to act_scale: >> log2({WEIGHT_SCALE}) = >> {int(np.log2(WEIGHT_SCALE))}\n")
        f.write(f"pub const WEIGHT_SHIFT: i32 = {int(np.log2(WEIGHT_SCALE))};\n\n")
        f.write(f"pub const HIDDEN_SIZE: usize = {HIDDEN_SIZE};\n")
        f.write(f"pub const INTERMEDIATE_SIZE: usize = {INTERMEDIATE_SIZE};\n")
        f.write(f"pub const NUM_HEADS: usize = {NUM_HEADS};\n")
        f.write(f"pub const NUM_KV_HEADS: usize = {NUM_KV_HEADS};\n")
        f.write(f"pub const HEAD_DIM: usize = {HEAD_DIM};\n")
        f.write(f"pub const VOCAB_SIZE: usize = {VOCAB_SIZE};\n")
        f.write(f"pub const NUM_LAYERS: usize = {NUM_LAYERS};\n")
        f.write(f"pub const MAX_SEQ_LEN: usize = 8192;\n\n")
        f.write("pub mod embed;\n")
        for i in range(NUM_LAYERS):
            f.write(f"pub mod layer{i};\n")
        f.write("pub mod norm;\n")
    print(f"  mod.rs written")

    # Print totals
    total_size = sum(
        os.path.getsize(os.path.join(OUT_DIR, fname))
        for fname in os.listdir(OUT_DIR) if fname.endswith('.rs')
    )
    total_params = sum(arr.size for arr in tensors.values())
    i8_size = sum(arr.size for key, arr in tensors.items() if len(arr.shape) == 2)
    i32_size = sum(arr.size for key, arr in tensors.items() if len(arr.shape) == 1)

    print(f"\nTotal Rust source: {total_size/1024/1024:.1f} MB")
    print(f"Total params: {total_params:,}")
    print(f"  i8 matrices: {i8_size:,} params ({i8_size/1024/1024:.1f} MB binary)")
    print(f"  i32 vectors: {i32_size:,} params ({i32_size*4/1024/1024:.3f} MB binary)")
    print(f"  Estimated ELF size: {(i8_size + i32_size*4)/1024/1024:.1f} MB")

    # --- Binary .bin weight files (for host-freivalds native forward pass) ---
    BIN_DIR = os.path.join(os.path.dirname(__file__), "model-smollm2", "weights-bin")
    os.makedirs(BIN_DIR, exist_ok=True)
    print(f"\nWriting binary weight files to {BIN_DIR}...")

    # embed.bin: raw i8 bytes [VOCAB_SIZE × HIDDEN_SIZE]
    embed_i8 = to_i8(tensors["model.embed_tokens.weight"])
    embed_i8.flatten().tofile(os.path.join(BIN_DIR, "embed.bin"))
    print(f"  embed.bin: {os.path.getsize(os.path.join(BIN_DIR, 'embed.bin'))/1024/1024:.1f} MB")

    # Per-layer .bin files
    for layer_idx in range(NUM_LAYERS):
        prefix = f"model.layers.{layer_idx}"
        fname = f"layer{layer_idx}.bin"
        fpath = os.path.join(BIN_DIR, fname)
        with open(fpath, "wb") as f:
            # i8 weight matrices (row-major, raw bytes)
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                to_i8(tensors[f"{prefix}.self_attn.{proj}.weight"]).flatten().tofile(f)
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                to_i8(tensors[f"{prefix}.mlp.{proj}.weight"]).flatten().tofile(f)
            # i32 norm vectors (little-endian)
            to_i32(tensors[f"{prefix}.input_layernorm.weight"]).tofile(f)
            to_i32(tensors[f"{prefix}.post_attention_layernorm.weight"]).tofile(f)
        size_mb = os.path.getsize(fpath) / 1024 / 1024
        if layer_idx < 2 or layer_idx >= NUM_LAYERS - 1:
            print(f"  {fname}: {size_mb:.2f} MB")
        elif layer_idx == 2:
            print(f"  ... (layers 2-{NUM_LAYERS-2} similar)")

    # norm.bin: final RMS norm [HIDDEN_SIZE] i32
    to_i32(tensors["model.norm.weight"]).tofile(os.path.join(BIN_DIR, "norm.bin"))
    print(f"  norm.bin: {os.path.getsize(os.path.join(BIN_DIR, 'norm.bin'))} bytes")

    total_bin = sum(
        os.path.getsize(os.path.join(BIN_DIR, f))
        for f in os.listdir(BIN_DIR) if f.endswith('.bin')
    )
    print(f"  Total binary: {total_bin/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
