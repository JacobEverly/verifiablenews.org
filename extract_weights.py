#!/usr/bin/env python3
"""
Download TinyStories-656K and convert weights to Rust const arrays.
Uses scale factor 256 (Q8.8 fixed-point, matching SCALE_SHIFT=8 in guest).
"""

import os
import struct
from pathlib import Path
from huggingface_hub import hf_hub_download
from safetensors import safe_open

REPO = "raincandy-u/TinyStories-656K"
SCALE = 256  # Q8.8 fixed-point

# TinyStories-656K config
HIDDEN_SIZE = 128
NUM_HEADS = 8
NUM_KV_HEADS = 4
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS  # 16
INTERMEDIATE_SIZE = 352
VOCAB_SIZE = 2048
NUM_LAYERS = 2

def download_model():
    """Download model files from HuggingFace."""
    print("Downloading TinyStories-656K from HuggingFace...")
    model_file = hf_hub_download(repo_id=REPO, filename="model.safetensors")
    print(f"Downloaded to: {model_file}")
    return model_file

def load_tensors(model_file):
    """Load all tensors from safetensors file."""
    tensors = {}
    with safe_open(model_file, framework="pt", device="cpu") as f:
        for name in f.keys():
            tensors[name] = f.get_tensor(name)
    return tensors

def to_fixed_point(tensor):
    """Convert float tensor to list of i32 fixed-point values (scale=256)."""
    flat = tensor.flatten().tolist()
    result = []
    for v in flat:
        fixed = int(round(v * SCALE))
        # Clamp to i32 range (though values should be small)
        fixed = max(-2147483648, min(2147483647, fixed))
        result.append(fixed)
    return result

def format_rust_array(name, values, type_str="i32"):
    """Format values as a Rust const array."""
    lines = [f"pub const {name}: [{type_str}; {len(values)}] = ["]
    # Write values in chunks of 16
    chunk_size = 16
    for i in range(0, len(values), chunk_size):
        chunk = values[i:i+chunk_size]
        line = "    " + ", ".join(str(v) for v in chunk) + ","
        lines.append(line)
    lines.append("];")
    return "\n".join(lines)

def write_weights_module(tensors, output_dir):
    """Generate the weights Rust module."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Print tensor names and shapes for debugging
    print("\nModel tensors:")
    for name, tensor in sorted(tensors.items()):
        print(f"  {name}: {tensor.shape}")

    # --- mod.rs ---
    mod_rs = f"""// Auto-generated from TinyStories-656K ({REPO})
// Fixed-point scale: {SCALE} (Q8.8, SCALE_SHIFT=8)

pub const HIDDEN_SIZE: usize = {HIDDEN_SIZE};
pub const NUM_HEADS: usize = {NUM_HEADS};
pub const NUM_KV_HEADS: usize = {NUM_KV_HEADS};
pub const HEAD_DIM: usize = {HEAD_DIM};
pub const INTERMEDIATE_SIZE: usize = {INTERMEDIATE_SIZE};
pub const VOCAB_SIZE: usize = {VOCAB_SIZE};
pub const SCALE: i32 = {SCALE};

pub mod embed;
pub mod layer0;
pub mod layer1;
pub mod norm;
"""
    with open(output_dir / "mod.rs", "w") as f:
        f.write(mod_rs)
    print(f"Wrote {output_dir / 'mod.rs'}")

    # --- embed.rs ---
    embed_tokens = to_fixed_point(tensors["model.embed_tokens.weight"])
    assert len(embed_tokens) == VOCAB_SIZE * HIDDEN_SIZE, \
        f"Expected {VOCAB_SIZE * HIDDEN_SIZE} embed values, got {len(embed_tokens)}"

    embed_rs = f"""// Token embeddings: [{VOCAB_SIZE} x {HIDDEN_SIZE}]
// Also used as lm_head (tied embeddings)
pub const EMBED_TOKENS_COLS: usize = {HIDDEN_SIZE};

{format_rust_array("EMBED_TOKENS", embed_tokens)}
"""
    with open(output_dir / "embed.rs", "w") as f:
        f.write(embed_rs)
    print(f"Wrote {output_dir / 'embed.rs'} ({len(embed_tokens)} values)")

    # --- layer0.rs and layer1.rs ---
    for layer_idx in range(NUM_LAYERS):
        prefix = f"model.layers.{layer_idx}"
        layer_name = f"layer{layer_idx}"

        # Q, K, V, O projections
        q_proj = to_fixed_point(tensors[f"{prefix}.self_attn.q_proj.weight"])
        k_proj = to_fixed_point(tensors[f"{prefix}.self_attn.k_proj.weight"])
        v_proj = to_fixed_point(tensors[f"{prefix}.self_attn.v_proj.weight"])
        o_proj = to_fixed_point(tensors[f"{prefix}.self_attn.o_proj.weight"])

        # MLP projections
        gate_proj = to_fixed_point(tensors[f"{prefix}.mlp.gate_proj.weight"])
        up_proj = to_fixed_point(tensors[f"{prefix}.mlp.up_proj.weight"])
        down_proj = to_fixed_point(tensors[f"{prefix}.mlp.down_proj.weight"])

        # Layer norms
        input_ln = to_fixed_point(tensors[f"{prefix}.input_layernorm.weight"])
        post_attn_ln = to_fixed_point(tensors[f"{prefix}.post_attention_layernorm.weight"])

        # Expected sizes
        q_size = HIDDEN_SIZE * HIDDEN_SIZE  # 128*128 = 16384
        k_size = NUM_KV_HEADS * HEAD_DIM * HIDDEN_SIZE  # 4*16*128 = 8192
        v_size = k_size
        o_size = HIDDEN_SIZE * HIDDEN_SIZE  # 16384
        gate_size = INTERMEDIATE_SIZE * HIDDEN_SIZE  # 352*128 = 45056
        up_size = gate_size
        down_size = HIDDEN_SIZE * INTERMEDIATE_SIZE  # 128*352 = 45056

        print(f"\nLayer {layer_idx} sizes:")
        print(f"  Q: {len(q_proj)} (expected {q_size})")
        print(f"  K: {len(k_proj)} (expected {k_size})")
        print(f"  V: {len(v_proj)} (expected {v_size})")
        print(f"  O: {len(o_proj)} (expected {o_size})")
        print(f"  gate: {len(gate_proj)} (expected {gate_size})")
        print(f"  up: {len(up_proj)} (expected {up_size})")
        print(f"  down: {len(down_proj)} (expected {down_size})")
        print(f"  input_ln: {len(input_ln)}")
        print(f"  post_attn_ln: {len(post_attn_ln)}")

        layer_rs = f"""// Layer {layer_idx} weights
// Q projection: [{HIDDEN_SIZE} x {HIDDEN_SIZE}]
{format_rust_array("Q_PROJ", q_proj)}

// K projection: [{NUM_KV_HEADS * HEAD_DIM} x {HIDDEN_SIZE}]
{format_rust_array("K_PROJ", k_proj)}

// V projection: [{NUM_KV_HEADS * HEAD_DIM} x {HIDDEN_SIZE}]
{format_rust_array("V_PROJ", v_proj)}

// O projection: [{HIDDEN_SIZE} x {HIDDEN_SIZE}]
{format_rust_array("O_PROJ", o_proj)}

// Gate projection: [{INTERMEDIATE_SIZE} x {HIDDEN_SIZE}]
{format_rust_array("GATE_PROJ", gate_proj)}

// Up projection: [{INTERMEDIATE_SIZE} x {HIDDEN_SIZE}]
{format_rust_array("UP_PROJ", up_proj)}

// Down projection: [{HIDDEN_SIZE} x {INTERMEDIATE_SIZE}]
{format_rust_array("DOWN_PROJ", down_proj)}

// Input layer norm: [{HIDDEN_SIZE}]
{format_rust_array("INPUT_LAYERNORM", input_ln)}

// Post-attention layer norm: [{HIDDEN_SIZE}]
{format_rust_array("POST_ATTN_LAYERNORM", post_attn_ln)}
"""
        with open(output_dir / f"{layer_name}.rs", "w") as f:
            f.write(layer_rs)
        total_vals = len(q_proj) + len(k_proj) + len(v_proj) + len(o_proj) + \
                     len(gate_proj) + len(up_proj) + len(down_proj) + \
                     len(input_ln) + len(post_attn_ln)
        print(f"Wrote {output_dir / f'{layer_name}.rs'} ({total_vals} values)")

    # --- norm.rs ---
    final_norm = to_fixed_point(tensors["model.norm.weight"])
    norm_rs = f"""// Final RMS norm: [{HIDDEN_SIZE}]
{format_rust_array("FINAL_NORM", final_norm)}
"""
    with open(output_dir / "norm.rs", "w") as f:
        f.write(norm_rs)
    print(f"Wrote {output_dir / 'norm.rs'} ({len(final_norm)} values)")

    # Summary
    total_params = VOCAB_SIZE * HIDDEN_SIZE  # embed
    for layer_idx in range(NUM_LAYERS):
        total_params += HIDDEN_SIZE * HIDDEN_SIZE  # q
        total_params += NUM_KV_HEADS * HEAD_DIM * HIDDEN_SIZE  # k
        total_params += NUM_KV_HEADS * HEAD_DIM * HIDDEN_SIZE  # v
        total_params += HIDDEN_SIZE * HIDDEN_SIZE  # o
        total_params += INTERMEDIATE_SIZE * HIDDEN_SIZE  # gate
        total_params += INTERMEDIATE_SIZE * HIDDEN_SIZE  # up
        total_params += HIDDEN_SIZE * INTERMEDIATE_SIZE  # down
        total_params += HIDDEN_SIZE  # input_ln
        total_params += HIDDEN_SIZE  # post_attn_ln
    total_params += HIDDEN_SIZE  # final norm
    print(f"\nTotal parameters as const arrays: {total_params:,}")
    print(f"Total bytes (i32): {total_params * 4:,}")

def main():
    model_file = download_model()
    tensors = load_tensors(model_file)
    output_dir = "/Users/jacobeverly/Projects/verifiable-inference/methods/guest/src/weights"
    write_weights_module(tensors, output_dir)
    print("\nDone! Weights module written successfully.")

if __name__ == "__main__":
    main()
