#!/usr/bin/env python3
"""
Convert Qwen2.5-1.5B safetensors (BF16) to binary .bin files for weight streaming.

Weight quantization scheme (W8A32):
- Large weight matrices (attention projections, MLP): stored as i8, scale=64
- Small vectors (RMSNorm gamma, biases): stored as i32, scale=256
- Embedding table: stored as i8, scale=64

Outputs binary files (NOT Rust source):
  model-qwen25/weights/embed.bin     — [i8; 151936*1536]
  model-qwen25/weights/layer{0-27}.bin — per-layer weights
  model-qwen25/weights/norm.bin      — final RMS norm [i32; 1536]
"""

import struct
import json
import numpy as np
import os
import sys

WEIGHT_SCALE = 64   # i8 weight scale
ACT_SCALE = 256     # i32 activation / norm scale
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "model-qwen25")
OUT_DIR = os.path.join(MODEL_DIR, "weights")

NUM_LAYERS = 28
HIDDEN_SIZE = 1536
INTERMEDIATE_SIZE = 8960
NUM_HEADS = 12
NUM_KV_HEADS = 2
HEAD_DIM = 128  # HIDDEN_SIZE // NUM_HEADS
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 256
VOCAB_SIZE = 151936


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


def to_i8(arr, scale=WEIGHT_SCALE):
    """Convert float array to i8 fixed-point."""
    scaled = np.round(arr * scale)
    clipped = np.clip(scaled, -128, 127).astype(np.int8)
    return clipped


def to_i32(arr, scale=ACT_SCALE):
    """Convert float array to i32 fixed-point (for norms/biases)."""
    return np.clip(np.round(arr * scale), -2**30, 2**30).astype(np.int32)


def clipping_stats(arr, scale, name):
    """Print clipping statistics for a tensor."""
    scaled = np.abs(arr * scale)
    over = np.sum(scaled > 127)
    total = arr.size
    pct = 100.0 * over / total if total > 0 else 0
    if over > 0:
        print(f"  CLIP {name}: {over:,}/{total:,} ({pct:.3f}%) max_abs={np.max(np.abs(arr)):.4f}")
    return over, total


def download_model():
    """Download Qwen2.5-1.5B model files."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    os.makedirs(MODEL_DIR, exist_ok=True)
    repo = "Qwen/Qwen2.5-1.5B"

    # The model may be split across multiple safetensors files
    files_to_download = ["model.safetensors"]

    # Also try index file for sharded models
    try:
        idx_path = hf_hub_download(repo, "model.safetensors.index.json", local_dir=MODEL_DIR)
        with open(idx_path) as f:
            index = json.load(f)
        files_to_download = list(set(index["weight_map"].values()))
        print(f"Model is sharded across {len(files_to_download)} files: {files_to_download}")
    except Exception:
        print("Model is a single file (model.safetensors)")

    for fname in files_to_download:
        local_path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(local_path):
            print(f"  {fname} already downloaded")
        else:
            print(f"  Downloading {fname}...")
            hf_hub_download(repo, fname, local_dir=MODEL_DIR)

    # Also download config and tokenizer
    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json"]:
        local_path = os.path.join(MODEL_DIR, fname)
        if not os.path.exists(local_path):
            try:
                hf_hub_download(repo, fname, local_dir=MODEL_DIR)
            except Exception:
                pass

    return files_to_download


def load_all_tensors(safetensor_files):
    """Load all tensors from potentially multiple safetensors files."""
    all_tensors = {}
    for fname in safetensor_files:
        path = os.path.join(MODEL_DIR, fname)
        print(f"Reading {fname}...")
        tensors = read_safetensors(path)
        all_tensors.update(tensors)
    return all_tensors


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Step 1: Download model
    print("=== Step 1: Download Qwen2.5-1.5B ===")
    safetensor_files = download_model()

    # Step 2: Load all tensors
    print("\n=== Step 2: Load tensors ===")
    tensors = load_all_tensors(safetensor_files)

    print(f"\nLoaded {len(tensors)} tensors:")
    for key in sorted(tensors.keys()):
        arr = tensors[key]
        print(f"  {key}: shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}, std={arr.std():.4f}")

    # Step 3: Check clipping
    print("\n=== Step 3: Quantization clipping statistics ===")
    total_clip = 0
    total_count = 0
    for key in sorted(tensors.keys()):
        arr = tensors[key]
        if len(arr.shape) == 2:  # weight matrices → i8
            c, t = clipping_stats(arr, WEIGHT_SCALE, key)
            total_clip += c
            total_count += t
    print(f"\nTotal i8 clipping: {total_clip:,} / {total_count:,} ({100*total_clip/total_count:.3f}%)")

    # Step 4: Write binary files
    print("\n=== Step 4: Write binary weight files ===")

    # Embedding
    embed_key = "model.embed_tokens.weight"
    embed = tensors[embed_key]
    assert embed.shape == (VOCAB_SIZE, HIDDEN_SIZE), f"Expected ({VOCAB_SIZE}, {HIDDEN_SIZE}), got {embed.shape}"
    embed_i8 = to_i8(embed)
    embed_path = os.path.join(OUT_DIR, "embed.bin")
    embed_i8.tofile(embed_path)
    print(f"  embed.bin: {os.path.getsize(embed_path)/1024/1024:.1f} MB ({embed.shape})")

    # Per-layer weights
    for layer_idx in range(NUM_LAYERS):
        prefix = f"model.layers.{layer_idx}"

        # Weight matrices (i8)
        q_proj = to_i8(tensors[f"{prefix}.self_attn.q_proj.weight"])
        k_proj = to_i8(tensors[f"{prefix}.self_attn.k_proj.weight"])
        v_proj = to_i8(tensors[f"{prefix}.self_attn.v_proj.weight"])
        o_proj = to_i8(tensors[f"{prefix}.self_attn.o_proj.weight"])
        gate_proj = to_i8(tensors[f"{prefix}.mlp.gate_proj.weight"])
        up_proj = to_i8(tensors[f"{prefix}.mlp.up_proj.weight"])
        down_proj = to_i8(tensors[f"{prefix}.mlp.down_proj.weight"])

        # Biases (i32) — Qwen2.5 has QKV biases
        q_bias = to_i32(tensors[f"{prefix}.self_attn.q_proj.bias"])
        k_bias = to_i32(tensors[f"{prefix}.self_attn.k_proj.bias"])
        v_bias = to_i32(tensors[f"{prefix}.self_attn.v_proj.bias"])

        # Norm weights (i32)
        input_ln = to_i32(tensors[f"{prefix}.input_layernorm.weight"])
        post_attn_ln = to_i32(tensors[f"{prefix}.post_attention_layernorm.weight"])

        # Sanity checks
        assert q_proj.shape == (HIDDEN_SIZE, HIDDEN_SIZE), f"q_proj L{layer_idx}: {q_proj.shape}"
        assert k_proj.shape == (KV_DIM, HIDDEN_SIZE), f"k_proj L{layer_idx}: {k_proj.shape}"
        assert v_proj.shape == (KV_DIM, HIDDEN_SIZE), f"v_proj L{layer_idx}: {v_proj.shape}"
        assert o_proj.shape == (HIDDEN_SIZE, HIDDEN_SIZE), f"o_proj L{layer_idx}: {o_proj.shape}"
        assert gate_proj.shape == (INTERMEDIATE_SIZE, HIDDEN_SIZE), f"gate L{layer_idx}: {gate_proj.shape}"
        assert up_proj.shape == (INTERMEDIATE_SIZE, HIDDEN_SIZE), f"up L{layer_idx}: {up_proj.shape}"
        assert down_proj.shape == (HIDDEN_SIZE, INTERMEDIATE_SIZE), f"down L{layer_idx}: {down_proj.shape}"
        assert q_bias.shape == (HIDDEN_SIZE,), f"q_bias L{layer_idx}: {q_bias.shape}"
        assert k_bias.shape == (KV_DIM,), f"k_bias L{layer_idx}: {k_bias.shape}"
        assert v_bias.shape == (KV_DIM,), f"v_bias L{layer_idx}: {v_bias.shape}"
        assert input_ln.shape == (HIDDEN_SIZE,), f"input_ln L{layer_idx}: {input_ln.shape}"
        assert post_attn_ln.shape == (HIDDEN_SIZE,), f"post_attn_ln L{layer_idx}: {post_attn_ln.shape}"

        # Write sequential binary: 7 i8 matrices, then 3 i32 biases, then 2 i32 norms
        layer_path = os.path.join(OUT_DIR, f"layer{layer_idx}.bin")
        with open(layer_path, "wb") as f:
            q_proj.tofile(f)
            k_proj.tofile(f)
            v_proj.tofile(f)
            o_proj.tofile(f)
            gate_proj.tofile(f)
            up_proj.tofile(f)
            down_proj.tofile(f)
            q_bias.tofile(f)
            k_bias.tofile(f)
            v_bias.tofile(f)
            input_ln.tofile(f)
            post_attn_ln.tofile(f)

        size_mb = os.path.getsize(layer_path) / 1024 / 1024
        if layer_idx < 2 or layer_idx >= NUM_LAYERS - 1:
            print(f"  layer{layer_idx}.bin: {size_mb:.2f} MB")
        elif layer_idx == 2:
            print(f"  ... (layers 2-{NUM_LAYERS-2} similar)")

    # Final norm
    final_norm = to_i32(tensors["model.norm.weight"])
    assert final_norm.shape == (HIDDEN_SIZE,)
    norm_path = os.path.join(OUT_DIR, "norm.bin")
    final_norm.tofile(norm_path)
    print(f"  norm.bin: {os.path.getsize(norm_path)} bytes")

    # Print summary
    total_size = sum(
        os.path.getsize(os.path.join(OUT_DIR, f))
        for f in os.listdir(OUT_DIR) if f.endswith('.bin')
    )
    print(f"\n=== Summary ===")
    print(f"Total binary size: {total_size/1024/1024:.1f} MB")
    print(f"Files: {len([f for f in os.listdir(OUT_DIR) if f.endswith('.bin')])} .bin files")
    print(f"Model: Qwen2.5-1.5B ({NUM_LAYERS} layers, {HIDDEN_SIZE} hidden, {VOCAB_SIZE} vocab)")
    print(f"Quantization: W8A32 (i8 weights scale={WEIGHT_SCALE}, i32 norms/biases scale={ACT_SCALE})")

    # Expected sizes
    embed_expected = VOCAB_SIZE * HIDDEN_SIZE  # 233 MB
    layer_i8 = (HIDDEN_SIZE*HIDDEN_SIZE + KV_DIM*HIDDEN_SIZE + KV_DIM*HIDDEN_SIZE +
                HIDDEN_SIZE*HIDDEN_SIZE + INTERMEDIATE_SIZE*HIDDEN_SIZE*2 + HIDDEN_SIZE*INTERMEDIATE_SIZE)
    layer_i32 = (HIDDEN_SIZE + KV_DIM + KV_DIM + HIDDEN_SIZE + HIDDEN_SIZE) * 4
    layer_expected = layer_i8 + layer_i32
    total_expected = embed_expected + NUM_LAYERS * layer_expected + HIDDEN_SIZE * 4
    print(f"Expected total: {total_expected/1024/1024:.1f} MB")
    print(f"Actual total:   {total_size/1024/1024:.1f} MB")


if __name__ == "__main__":
    main()
