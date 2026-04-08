#!/usr/bin/env python3
"""
Generate an explicit Qwen3.5-27B / Qwen3-Next layer inventory for OpenVM planning.

This script turns the vague "one hybrid layer is ~X MB" claim into a concrete inventory:
- exact per-tensor shapes for full-attention and linear-attention layers
- fp16/bf16 vs row-wise i8+i32-scale sizes
- verdict-head extraction footprint
- prompt-length-dependent working-buffer estimates
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="Qwen/Qwen3.5-27B",
        help="Config path, config.json file, model directory, or Hugging Face repo id.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=300,
        help="Prompt length used for working-buffer estimates.",
    )
    parser.add_argument(
        "--verdict-count",
        type=int,
        default=3,
        help="Number of restricted verdict labels in the output head.",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Require config.json to exist locally or in the local Hugging Face cache.",
    )
    parser.add_argument("--output-json", help="Write the inventory as JSON.")
    return parser.parse_args()


def load_config(config_ref: str, local_only: bool) -> dict[str, Any]:
    path = Path(config_ref)
    if path.is_dir():
        config_path = path / "config.json"
    elif path.is_file():
        config_path = path
    else:
        kwargs: dict[str, Any] = {}
        if local_only:
            kwargs["local_files_only"] = True
        config_path = Path(hf_hub_download(config_ref, "config.json", **kwargs))
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    return raw.get("text_config", raw)


def numel(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def mib(byte_count: int) -> float:
    return byte_count / (1024 * 1024)


def tensor_entry(name: str, shape: tuple[int, ...], dtype_bytes: int) -> dict[str, Any]:
    return {
        "name": name,
        "shape": list(shape),
        "elements": numel(shape),
        "bytes": numel(shape) * dtype_bytes,
        "mib": round(mib(numel(shape) * dtype_bytes), 3),
    }


def rowwise_i8_entry(name: str, shape: tuple[int, int]) -> dict[str, Any]:
    rows, cols = shape
    weight_bytes = rows * cols
    scale_bytes = rows * 4
    total = weight_bytes + scale_bytes
    return {
        "name": name,
        "shape": [rows, cols],
        "elements": rows * cols,
        "weight_bytes": weight_bytes,
        "scale_bytes": scale_bytes,
        "bytes": total,
        "mib": round(mib(total), 3),
    }


def sum_bytes(entries: list[dict[str, Any]]) -> int:
    return sum(int(entry["bytes"]) for entry in entries)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.local_only)

    hidden = int(cfg["hidden_size"])
    intermediate = int(cfg["intermediate_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab_size = int(cfg["vocab_size"])
    layer_types = list(cfg["layer_types"])

    linear_num_key_heads = int(cfg["linear_num_key_heads"])
    linear_num_value_heads = int(cfg["linear_num_value_heads"])
    linear_key_head_dim = int(cfg["linear_key_head_dim"])
    linear_value_head_dim = int(cfg["linear_value_head_dim"])
    linear_conv_kernel_dim = int(cfg["linear_conv_kernel_dim"])

    q_out = num_heads * head_dim * 2
    k_out = num_kv_heads * head_dim
    v_out = num_kv_heads * head_dim
    o_in = num_heads * head_dim

    key_dim = linear_num_key_heads * linear_key_head_dim
    value_dim = linear_num_value_heads * linear_value_head_dim
    conv_dim = key_dim * 2 + value_dim
    projection_size_qkvz = key_dim * 2 + value_dim * 2
    projection_size_ba = linear_num_value_heads * 2

    full_tensors = [
        rowwise_i8_entry("self_attn.q_proj", (q_out, hidden)),
        rowwise_i8_entry("self_attn.k_proj", (k_out, hidden)),
        rowwise_i8_entry("self_attn.v_proj", (v_out, hidden)),
        rowwise_i8_entry("self_attn.o_proj", (hidden, o_in)),
        tensor_entry("self_attn.q_norm", (head_dim,), 4),
        tensor_entry("self_attn.k_norm", (head_dim,), 4),
        rowwise_i8_entry("mlp.gate_proj", (intermediate, hidden)),
        rowwise_i8_entry("mlp.up_proj", (intermediate, hidden)),
        rowwise_i8_entry("mlp.down_proj", (hidden, intermediate)),
        tensor_entry("input_layernorm", (hidden,), 4),
        tensor_entry("post_attention_layernorm", (hidden,), 4),
    ]
    linear_tensors = [
        rowwise_i8_entry("linear_attn.in_proj_qkvz", (projection_size_qkvz, hidden)),
        rowwise_i8_entry("linear_attn.in_proj_ba", (projection_size_ba, hidden)),
        rowwise_i8_entry("linear_attn.conv1d", (conv_dim, linear_conv_kernel_dim)),
        tensor_entry("linear_attn.dt_bias", (linear_num_value_heads,), 4),
        tensor_entry("linear_attn.A_log", (linear_num_value_heads,), 4),
        tensor_entry("linear_attn.norm", (linear_value_head_dim,), 4),
        rowwise_i8_entry("linear_attn.out_proj", (hidden, value_dim)),
        rowwise_i8_entry("mlp.gate_proj", (intermediate, hidden)),
        rowwise_i8_entry("mlp.up_proj", (intermediate, hidden)),
        rowwise_i8_entry("mlp.down_proj", (hidden, intermediate)),
        tensor_entry("input_layernorm", (hidden,), 4),
        tensor_entry("post_attention_layernorm", (hidden,), 4),
    ]

    hidden_bytes = args.sequence_length * hidden * 4
    intermediate_bytes = args.sequence_length * intermediate * 4
    q_bytes = args.sequence_length * q_out * 4
    k_bytes = args.sequence_length * k_out * 4
    v_bytes = args.sequence_length * v_out * 4
    o_bytes = args.sequence_length * o_in * 4
    linear_qkv_bytes = args.sequence_length * conv_dim * 4
    linear_value_bytes = args.sequence_length * value_dim * 4
    linear_gate_bytes = args.sequence_length * projection_size_ba * 4
    recurrent_state_bytes = linear_num_value_heads * linear_key_head_dim * linear_value_head_dim * 4
    conv_state_bytes = conv_dim * linear_conv_kernel_dim * 4

    full_working_buffers = [
        {"name": "hidden", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "residual", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "normed", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "normed2", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "q_proj_out", "bytes": q_bytes, "mib": round(mib(q_bytes), 3)},
        {"name": "k_proj_out", "bytes": k_bytes, "mib": round(mib(k_bytes), 3)},
        {"name": "v_proj_out", "bytes": v_bytes, "mib": round(mib(v_bytes), 3)},
        {"name": "attn_out", "bytes": o_bytes, "mib": round(mib(o_bytes), 3)},
        {"name": "mlp_intermediate", "bytes": intermediate_bytes, "mib": round(mib(intermediate_bytes), 3)},
    ]
    linear_working_buffers = [
        {"name": "hidden", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "residual", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "normed", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "normed2", "bytes": hidden_bytes, "mib": round(mib(hidden_bytes), 3)},
        {"name": "mixed_qkv", "bytes": linear_qkv_bytes, "mib": round(mib(linear_qkv_bytes), 3)},
        {"name": "linear_value", "bytes": linear_value_bytes, "mib": round(mib(linear_value_bytes), 3)},
        {"name": "beta_and_a", "bytes": linear_gate_bytes, "mib": round(mib(linear_gate_bytes), 3)},
        {"name": "recurrent_state", "bytes": recurrent_state_bytes, "mib": round(mib(recurrent_state_bytes), 3)},
        {"name": "conv_state", "bytes": conv_state_bytes, "mib": round(mib(conv_state_bytes), 3)},
        {"name": "mlp_intermediate", "bytes": intermediate_bytes, "mib": round(mib(intermediate_bytes), 3)},
    ]

    verdict_head_bytes = args.verdict_count * hidden * 2

    inventory = {
        "config_source": args.config,
        "sequence_length": args.sequence_length,
        "verdict_count": args.verdict_count,
        "model": {
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab_size,
            "layer_types": layer_types,
            "full_attention_layers": sum(1 for layer_type in layer_types if layer_type == "full_attention"),
            "linear_attention_layers": sum(1 for layer_type in layer_types if layer_type == "linear_attention"),
            "linear_key_dim": key_dim,
            "linear_value_dim": value_dim,
            "linear_conv_dim": conv_dim,
        },
        "tensor_layouts": {
            "full_attention_layer": {
                "tensors": full_tensors,
                "total_bytes": sum_bytes(full_tensors),
                "total_mib": round(mib(sum_bytes(full_tensors)), 3),
            },
            "linear_attention_layer": {
                "tensors": linear_tensors,
                "total_bytes": sum_bytes(linear_tensors),
                "total_mib": round(mib(sum_bytes(linear_tensors)), 3),
            },
        },
        "working_buffers": {
            "full_attention_prefill": {
                "buffers": full_working_buffers,
                "total_bytes": sum(int(item["bytes"]) for item in full_working_buffers),
                "total_mib": round(mib(sum(int(item["bytes"]) for item in full_working_buffers)), 3),
            },
            "linear_attention_prefill": {
                "buffers": linear_working_buffers,
                "total_bytes": sum(int(item["bytes"]) for item in linear_working_buffers),
                "total_mib": round(mib(sum(int(item["bytes"]) for item in linear_working_buffers)), 3),
            },
        },
        "output_head": {
            "restricted_lm_head_rows_bytes": verdict_head_bytes,
            "restricted_lm_head_rows_mib": round(mib(verdict_head_bytes), 3),
            "full_lm_head_fp16_mib": round(mib(vocab_size * hidden * 2), 3),
        },
    }

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    full_layer = inventory["tensor_layouts"]["full_attention_layer"]
    linear_layer = inventory["tensor_layouts"]["linear_attention_layer"]
    full_buffers = inventory["working_buffers"]["full_attention_prefill"]
    linear_buffers = inventory["working_buffers"]["linear_attention_prefill"]

    print("=== Qwen3.5-27B / Qwen3-Next Inventory ===")
    print(f"Config source:                 {args.config}")
    print(f"Sequence length:              {args.sequence_length}")
    print(f"Layers:                       {num_layers} ({inventory['model']['full_attention_layers']} full / {inventory['model']['linear_attention_layers']} linear)")
    print(f"Full-attention layer size:    {full_layer['total_mib']:.1f} MiB (row-wise i8 + i32 scales)")
    print(f"Linear-attention layer size:  {linear_layer['total_mib']:.1f} MiB (row-wise i8 + i32 scales)")
    print(f"Full-attn working buffers:    {full_buffers['total_mib']:.1f} MiB @ seq={args.sequence_length}")
    print(f"Linear-attn working buffers:  {linear_buffers['total_mib']:.1f} MiB @ seq={args.sequence_length}")
    print(f"Restricted head ({args.verdict_count} rows): {inventory['output_head']['restricted_lm_head_rows_mib']:.3f} MiB")
    print(f"Full lm_head fp16:            {inventory['output_head']['full_lm_head_fp16_mib']:.1f} MiB")
    if args.output_json:
        print(f"Inventory JSON:               {args.output_json}")


if __name__ == "__main__":
    main()
