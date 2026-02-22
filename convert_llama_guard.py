#!/usr/bin/env python3
"""
Convert Llama-Guard-3-1B safetensors (BF16) to binary .bin files for weight streaming.

Architecture: LlamaForCausalLM (16 layers, 2048 hidden, 32 Q/8 KV heads, head_dim=64)
Quantization: W8A32 per-channel (i8 layer weights, per-row scales, i32 norms; i16 embed/lm_head)
No biases (attention_bias=false, mlp_bias=false)
Separate lm_head (tie_word_embeddings=false)

Outputs:
  model-llama-guard/weights/embed.bin       — [i16; 128256*2048] at ACT_SCALE
  model-llama-guard/weights/layer{0-15}.bin — per-layer i8 weights with per-row scales
  model-llama-guard/weights/norm.bin        — final RMS norm [i32; 2048]
  model-llama-guard/weights/lm_head.bin     — [i16; 128256*2048] at ACT_SCALE
  model-llama-guard/weights/rope_freqs.bin  — [i64; 32] pre-computed RoPE frequencies
"""

import struct
import json
import math
import numpy as np
import os
import sys

ACT_SCALE = 65536   # i32 activation / norm scale
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "model-llama-guard")
OUT_DIR = os.path.join(MODEL_DIR, "weights")

# Llama-Guard-3-1B architecture constants
NUM_LAYERS = 16
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 8192
NUM_HEADS = 32
NUM_KV_HEADS = 8
HEAD_DIM = 64
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 512
VOCAB_SIZE = 128256

# RoPE config
ROPE_THETA = 500000.0
ROPE_FACTOR = 8.0
ROPE_LOW_FREQ_FACTOR = 1.0
ROPE_HIGH_FREQ_FACTOR = 4.0
ROPE_ORIGINAL_MAX_POS = 8192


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


def to_i16_global(arr, name=""):
    """Convert float array to i16 with global absmax scale. Returns (i16_array, scale)."""
    max_abs = float(np.max(np.abs(arr)))
    if max_abs < 1e-8:
        max_abs = 1e-8
    scale = int(32767.0 / max_abs)
    if scale < 1:
        scale = 1
    scaled = np.round(arr * scale)
    clipped = np.clip(scaled, -32768, 32767).astype(np.int16)
    n_clip = int(np.sum(np.abs(scaled) > 32767))
    if n_clip > 0:
        print(f"  WARNING: {name} clipped {n_clip}/{arr.size} values ({100*n_clip/arr.size:.4f}%)")
    return clipped, scale


def to_i16_per_channel(arr):
    """Per-row absmax quantization for 2D weight matrices to i16."""
    assert arr.ndim == 2, f"Expected 2D array, got shape {arr.shape}"
    max_per_row = np.max(np.abs(arr), axis=1)
    max_per_row = np.maximum(max_per_row, 1e-8)
    scales = np.floor(32767.0 / max_per_row).astype(np.int32)
    scales = np.maximum(scales, 1)
    w_scaled = arr * scales.reshape(-1, 1).astype(np.float64)
    w_i16 = np.clip(np.round(w_scaled), -32768, 32767).astype(np.int16)
    return w_i16, scales


def to_i8_per_channel(arr):
    """Per-row absmax quantization for 2D weight matrices to i8."""
    assert arr.ndim == 2, f"Expected 2D array, got shape {arr.shape}"
    max_per_row = np.max(np.abs(arr), axis=1)
    max_per_row = np.maximum(max_per_row, 1e-8)
    scales = np.floor(127.0 / max_per_row).astype(np.int32)
    scales = np.maximum(scales, 1)
    w_scaled = arr * scales.reshape(-1, 1).astype(np.float64)
    w_i8 = np.clip(np.round(w_scaled), -128, 127).astype(np.int8)
    return w_i8, scales


def to_i32(arr, scale=ACT_SCALE):
    """Convert float array to i32 fixed-point (for norms)."""
    return np.clip(np.round(arr * scale), -2**30, 2**30).astype(np.int32)


def compute_rope_freqs():
    """Compute RoPE frequency table with Llama3-style scaling."""
    half_dim = HEAD_DIM // 2  # 32
    freqs = []

    low_freq_wavelen = ROPE_ORIGINAL_MAX_POS / ROPE_LOW_FREQ_FACTOR
    high_freq_wavelen = ROPE_ORIGINAL_MAX_POS / ROPE_HIGH_FREQ_FACTOR

    for i in range(half_dim):
        base_freq = 1.0 / (ROPE_THETA ** (2 * i / HEAD_DIM))
        wavelen = 2 * math.pi / base_freq

        if wavelen < high_freq_wavelen:
            new_freq = base_freq  # no scaling
        elif wavelen > low_freq_wavelen:
            new_freq = base_freq / ROPE_FACTOR  # full scaling
        else:
            smooth = (ROPE_ORIGINAL_MAX_POS / wavelen - ROPE_LOW_FREQ_FACTOR) / \
                     (ROPE_HIGH_FREQ_FACTOR - ROPE_LOW_FREQ_FACTOR)
            new_freq = (1 - smooth) * base_freq / ROPE_FACTOR + smooth * base_freq

        freq_scaled = round(new_freq * ACT_SCALE)
        freqs.append(freq_scaled)

    return freqs


def download_model():
    """Download Llama-Guard-3-1B model files from ungated mirror."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    os.makedirs(MODEL_DIR, exist_ok=True)
    repo = "alpindale/Llama-Guard-3-1B"

    files_to_download = ["model.safetensors"]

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

    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json",
                   "special_tokens_map.json", "generation_config.json"]:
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
    print("=== Step 1: Download Llama-Guard-3-1B ===")
    safetensor_files = download_model()

    # Step 2: Load all tensors
    print("\n=== Step 2: Load tensors ===")
    tensors = load_all_tensors(safetensor_files)

    print(f"\nLoaded {len(tensors)} tensors:")
    for key in sorted(tensors.keys()):
        arr = tensors[key]
        print(f"  {key}: shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f}")

    # Step 3: Compute RoPE frequencies
    print("\n=== Step 3: Compute RoPE frequencies ===")
    rope_freqs = compute_rope_freqs()
    print(f"  RoPE freqs (Llama3 scaling, theta={ROPE_THETA}):")
    for i, f in enumerate(rope_freqs):
        if i < 5 or i >= len(rope_freqs) - 3:
            print(f"    [{i}] = {f}")
        elif i == 5:
            print(f"    ...")

    # Write RoPE freqs
    rope_path = os.path.join(OUT_DIR, "rope_freqs.bin")
    np.array(rope_freqs, dtype=np.int64).tofile(rope_path)
    print(f"  rope_freqs.bin: {os.path.getsize(rope_path)} bytes")

    # Also print as Rust array for embedding in code
    print(f"\n  // Rust const array:")
    chunks = [rope_freqs[i:i+8] for i in range(0, len(rope_freqs), 8)]
    print(f"  const ROPE_FREQS: [i64; {len(rope_freqs)}] = [")
    for chunk in chunks:
        print(f"      {', '.join(str(v) for v in chunk)},")
    print(f"  ];")

    # Step 4: Write binary files
    print("\n=== Step 4: Write binary weight files ===")

    # Embedding (i16 at ACT_SCALE)
    embed_key = "model.embed_tokens.weight"
    embed = tensors[embed_key]
    assert embed.shape == (VOCAB_SIZE, HIDDEN_SIZE), f"Expected ({VOCAB_SIZE}, {HIDDEN_SIZE}), got {embed.shape}"
    embed_i16, embed_scale = to_i16_global(embed, "embed_tokens")
    embed_path = os.path.join(OUT_DIR, "embed.bin")
    embed_i16.tofile(embed_path)
    print(f"  embed.bin: {os.path.getsize(embed_path)/1024/1024:.1f} MB ({embed.shape}, scale={embed_scale})")

    # lm_head (i16 at ACT_SCALE, separate from embed)
    lm_head_key = "lm_head.weight"
    lm_head = tensors[lm_head_key]
    assert lm_head.shape == (VOCAB_SIZE, HIDDEN_SIZE), f"lm_head: expected ({VOCAB_SIZE}, {HIDDEN_SIZE}), got {lm_head.shape}"
    lm_head_i16, lm_head_scale = to_i16_global(lm_head, "lm_head")
    lm_head_path = os.path.join(OUT_DIR, "lm_head.bin")
    lm_head_i16.tofile(lm_head_path)
    print(f"  lm_head.bin: {os.path.getsize(lm_head_path)/1024/1024:.1f} MB ({lm_head.shape}, scale={lm_head_scale})")

    # Write scales metadata
    scales_path = os.path.join(OUT_DIR, "scales.json")
    with open(scales_path, "w") as f:
        json.dump({"embed_scale": int(embed_scale), "lm_head_scale": int(lm_head_scale)}, f)
    print(f"  scales.json: embed_scale={embed_scale}, lm_head_scale={lm_head_scale}")

    # Per-layer weights
    for layer_idx in range(NUM_LAYERS):
        prefix = f"model.layers.{layer_idx}"

        # Weight matrices (i8 per-channel quantization)
        q_proj, q_scales = to_i8_per_channel(tensors[f"{prefix}.self_attn.q_proj.weight"])
        k_proj, k_scales = to_i8_per_channel(tensors[f"{prefix}.self_attn.k_proj.weight"])
        v_proj, v_scales = to_i8_per_channel(tensors[f"{prefix}.self_attn.v_proj.weight"])
        o_proj, o_scales = to_i8_per_channel(tensors[f"{prefix}.self_attn.o_proj.weight"])
        gate_proj, gate_scales = to_i8_per_channel(tensors[f"{prefix}.mlp.gate_proj.weight"])
        up_proj, up_scales = to_i8_per_channel(tensors[f"{prefix}.mlp.up_proj.weight"])
        down_proj, down_scales = to_i8_per_channel(tensors[f"{prefix}.mlp.down_proj.weight"])

        # Norm weights (i32)
        input_ln = to_i32(tensors[f"{prefix}.input_layernorm.weight"])
        post_attn_ln = to_i32(tensors[f"{prefix}.post_attention_layernorm.weight"])

        # Shape assertions
        assert q_proj.shape == (HIDDEN_SIZE, HIDDEN_SIZE), f"q_proj L{layer_idx}: {q_proj.shape}"
        assert k_proj.shape == (KV_DIM, HIDDEN_SIZE), f"k_proj L{layer_idx}: {k_proj.shape}"
        assert v_proj.shape == (KV_DIM, HIDDEN_SIZE), f"v_proj L{layer_idx}: {v_proj.shape}"
        assert o_proj.shape == (HIDDEN_SIZE, HIDDEN_SIZE), f"o_proj L{layer_idx}: {o_proj.shape}"
        assert gate_proj.shape == (INTERMEDIATE_SIZE, HIDDEN_SIZE), f"gate L{layer_idx}: {gate_proj.shape}"
        assert up_proj.shape == (INTERMEDIATE_SIZE, HIDDEN_SIZE), f"up L{layer_idx}: {up_proj.shape}"
        assert down_proj.shape == (HIDDEN_SIZE, INTERMEDIATE_SIZE), f"down L{layer_idx}: {down_proj.shape}"

        # Write binary: 7 (scale + i8 matrix) pairs, then 2 i32 norms
        # NO biases (Llama has attention_bias=false, mlp_bias=false)
        layer_path = os.path.join(OUT_DIR, f"layer{layer_idx}.bin")
        with open(layer_path, "wb") as f:
            q_scales.tofile(f); q_proj.tofile(f)
            k_scales.tofile(f); k_proj.tofile(f)
            v_scales.tofile(f); v_proj.tofile(f)
            o_scales.tofile(f); o_proj.tofile(f)
            gate_scales.tofile(f); gate_proj.tofile(f)
            up_scales.tofile(f); up_proj.tofile(f)
            down_scales.tofile(f); down_proj.tofile(f)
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

    # Summary
    total_size = sum(
        os.path.getsize(os.path.join(OUT_DIR, f))
        for f in os.listdir(OUT_DIR) if f.endswith('.bin')
    )
    print(f"\n=== Summary ===")
    print(f"Total binary size: {total_size/1024/1024:.1f} MB")
    print(f"Files: {len([f for f in os.listdir(OUT_DIR) if f.endswith('.bin')])} .bin files")
    print(f"Model: Llama-Guard-3-1B ({NUM_LAYERS} layers, {HIDDEN_SIZE} hidden, {VOCAB_SIZE} vocab)")
    print(f"Quantization: W8A32 per-channel (i8 layer weights, per-row scales, i32 norms scale={ACT_SCALE})")
    print(f"Embedding: i16 global scale={embed_scale}")
    print(f"LM Head: i16 global scale={lm_head_scale} (separate from embed)")


if __name__ == "__main__":
    main()
