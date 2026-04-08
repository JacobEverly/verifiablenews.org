#!/usr/bin/env python3
"""
Convert a local Qwen3.5-27B checkpoint into streamed OpenVM layer binaries.

This script does not try to solve the guest kernel. Its job is narrower:
- verify the exact tensor layout against the local checkpoint
- write per-layer streamed binaries for full-attention and linear-attention layers
- write final norm, restricted verdict-head rows, and a manifest that locks the file format

Expected checkpoint source: a local Hugging Face model directory with config + safetensors shards.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open


ACT_SCALE = 65536


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Local Hugging Face model directory.")
    parser.add_argument("--output-dir", required=True, help="Output directory for streamed weights.")
    parser.add_argument(
        "--verdict-labels",
        nargs="+",
        default=["YES", "NO", "UNKNOWN"],
        help="Restricted verdict labels to extract from lm_head.",
    )
    parser.add_argument(
        "--layers",
        help="Optional comma-separated subset of layers to convert, for example '0,1,2,63'.",
    )
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Skip embedding-table export. Useful because the full table is very large.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        help="Optional tokenizer directory. Defaults to --model-dir.",
    )
    return parser.parse_args()


def parse_layer_subset(raw: str | None, num_layers: int) -> list[int]:
    if not raw:
        return list(range(num_layers))
    values = sorted({int(part.strip()) for part in raw.split(",") if part.strip()})
    for value in values:
        if value < 0 or value >= num_layers:
            raise ValueError(f"Layer index out of range: {value}")
    return values


def load_config(model_dir: Path) -> dict[str, Any]:
    raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    return raw.get("text_config", raw)


class TensorStore:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map = index["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No safetensors found under {model_dir}")
            with safe_open(str(single), framework="np", device="cpu") as handle:
                self.weight_map = {key: single.name for key in handle.keys()}
        self._handles: dict[str, Any] = {}

    def _handle(self, filename: str):
        if filename not in self._handles:
            self._handles[filename] = safe_open(
                str(self.model_dir / filename),
                framework="np",
                device="cpu",
            )
        return self._handles[filename]

    def get(self, tensor_name: str) -> np.ndarray:
        filename = self.weight_map[tensor_name]
        return self._handle(filename).get_tensor(tensor_name).astype(np.float32)


def to_i32_fixed(arr: np.ndarray, add_one: bool = False, scale: int = ACT_SCALE) -> np.ndarray:
    values = arr + 1.0 if add_one else arr
    return np.clip(np.round(values * scale), -2**30, 2**30).astype(np.int32)


def to_i8_per_channel(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D tensor for row-wise i8 quantization, got {arr.shape}")
    max_per_row = np.max(np.abs(arr), axis=1)
    max_per_row = np.maximum(max_per_row, 1e-8)
    scales = np.floor(127.0 / max_per_row).astype(np.int32)
    scales = np.maximum(scales, 1)
    quantized = np.clip(np.round(arr * scales[:, None]), -128, 127).astype(np.int8)
    return quantized, scales


def to_i16_global(arr: np.ndarray) -> tuple[np.ndarray, int]:
    max_abs = float(np.max(np.abs(arr)))
    max_abs = max(max_abs, 1e-8)
    scale = max(1, int(np.floor(32767.0 / max_abs)))
    quantized = np.clip(np.round(arr * scale), -32768, 32767).astype(np.int16)
    return quantized, scale


def write_array(f, arr: np.ndarray) -> None:
    arr.tofile(f)


def export_embedding(store: TensorStore, output_dir: Path, manifest: dict[str, Any]) -> None:
    embed = store.get("model.embed_tokens.weight")
    embed_i16, embed_scale = to_i16_global(embed)
    embed_path = output_dir / "embed.bin"
    embed_i16.tofile(embed_path)
    manifest["embed"] = {
        "path": embed_path.name,
        "shape": list(embed.shape),
        "dtype": "i16",
        "scale": embed_scale,
        "bytes": embed_path.stat().st_size,
    }


def export_verdict_head(store: TensorStore, output_dir: Path, tokenizer_dir: Path, labels: list[str], manifest: dict[str, Any]) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True, local_files_only=True)
    lm_head = store.get("lm_head.weight")

    token_ids: list[int] = []
    for label in labels:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Verdict label {label!r} is not single-token under tokenizer: {ids}")
        token_ids.append(ids[0])

    rows = lm_head[np.array(token_ids)]
    rows_i16, scale = to_i16_global(rows)
    token_file = output_dir / "verdict_tokens.bin"
    with token_file.open("wb") as f:
        np.array([len(token_ids)], dtype=np.uint32).tofile(f)
        np.array(token_ids, dtype=np.uint32).tofile(f)
    head_file = output_dir / "lm_head_restricted.bin"
    rows_i16.tofile(head_file)
    mapping_file = output_dir / "verdict_labels.json"
    mapping_file.write_text(
        json.dumps(
            {
                "labels": labels,
                "token_ids": token_ids,
                "lm_head_scale": scale,
                "lm_head_shape": list(rows.shape),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest["restricted_head"] = {
        "labels": labels,
        "token_ids": token_ids,
        "tokens_path": token_file.name,
        "rows_path": head_file.name,
        "rows_dtype": "i16",
        "rows_scale": scale,
        "rows_shape": list(rows.shape),
        "mapping_path": mapping_file.name,
    }


def export_final_norm(store: TensorStore, output_dir: Path, manifest: dict[str, Any]) -> None:
    final_norm = to_i32_fixed(store.get("model.norm.weight"), add_one=True)
    norm_path = output_dir / "norm.bin"
    final_norm.tofile(norm_path)
    manifest["final_norm"] = {
        "path": norm_path.name,
        "shape": list(final_norm.shape),
        "dtype": "i32",
        "scale": ACT_SCALE,
        "zero_centered_rmsnorm": True,
    }


def write_full_attention_layer(store: TensorStore, output_dir: Path, layer_idx: int) -> dict[str, Any]:
    prefix = f"model.layers.{layer_idx}"
    file_path = output_dir / f"layer{layer_idx}.bin"

    q_proj, q_scale = to_i8_per_channel(store.get(f"{prefix}.self_attn.q_proj.weight"))
    k_proj, k_scale = to_i8_per_channel(store.get(f"{prefix}.self_attn.k_proj.weight"))
    v_proj, v_scale = to_i8_per_channel(store.get(f"{prefix}.self_attn.v_proj.weight"))
    o_proj, o_scale = to_i8_per_channel(store.get(f"{prefix}.self_attn.o_proj.weight"))
    gate_proj, gate_scale = to_i8_per_channel(store.get(f"{prefix}.mlp.gate_proj.weight"))
    up_proj, up_scale = to_i8_per_channel(store.get(f"{prefix}.mlp.up_proj.weight"))
    down_proj, down_scale = to_i8_per_channel(store.get(f"{prefix}.mlp.down_proj.weight"))

    q_norm = to_i32_fixed(store.get(f"{prefix}.self_attn.q_norm.weight"), add_one=True)
    k_norm = to_i32_fixed(store.get(f"{prefix}.self_attn.k_norm.weight"), add_one=True)
    input_ln = to_i32_fixed(store.get(f"{prefix}.input_layernorm.weight"), add_one=True)
    post_ln = to_i32_fixed(store.get(f"{prefix}.post_attention_layernorm.weight"), add_one=True)

    with file_path.open("wb") as f:
        np.array([1], dtype=np.uint8).tofile(f)
        write_array(f, q_scale)
        write_array(f, q_proj)
        write_array(f, k_scale)
        write_array(f, k_proj)
        write_array(f, v_scale)
        write_array(f, v_proj)
        write_array(f, o_scale)
        write_array(f, o_proj)
        write_array(f, q_norm)
        write_array(f, k_norm)
        write_array(f, gate_scale)
        write_array(f, gate_proj)
        write_array(f, up_scale)
        write_array(f, up_proj)
        write_array(f, down_scale)
        write_array(f, down_proj)
        write_array(f, input_ln)
        write_array(f, post_ln)

    return {
        "layer_index": layer_idx,
        "layer_type": "full_attention",
        "path": file_path.name,
        "bytes": file_path.stat().st_size,
        "fields": [
            "layer_type_u8",
            "q_scale_i32",
            "q_proj_i8",
            "k_scale_i32",
            "k_proj_i8",
            "v_scale_i32",
            "v_proj_i8",
            "o_scale_i32",
            "o_proj_i8",
            "q_norm_i32",
            "k_norm_i32",
            "gate_scale_i32",
            "gate_proj_i8",
            "up_scale_i32",
            "up_proj_i8",
            "down_scale_i32",
            "down_proj_i8",
            "input_ln_i32",
            "post_attn_ln_i32",
        ],
    }


def write_linear_attention_layer(store: TensorStore, output_dir: Path, layer_idx: int) -> dict[str, Any]:
    prefix = f"model.layers.{layer_idx}"
    file_path = output_dir / f"layer{layer_idx}.bin"

    in_proj_qkvz, in_proj_qkvz_scale = to_i8_per_channel(store.get(f"{prefix}.linear_attn.in_proj_qkvz.weight"))
    in_proj_ba, in_proj_ba_scale = to_i8_per_channel(store.get(f"{prefix}.linear_attn.in_proj_ba.weight"))

    conv_weight = store.get(f"{prefix}.linear_attn.conv1d.weight").reshape(store.get(f"{prefix}.linear_attn.conv1d.weight").shape[0], -1)
    conv_proj, conv_scale = to_i8_per_channel(conv_weight)
    dt_bias = to_i32_fixed(store.get(f"{prefix}.linear_attn.dt_bias"))
    a_log = to_i32_fixed(store.get(f"{prefix}.linear_attn.A_log"))
    gated_norm = to_i32_fixed(store.get(f"{prefix}.linear_attn.norm.weight"), add_one=False)
    out_proj, out_scale = to_i8_per_channel(store.get(f"{prefix}.linear_attn.out_proj.weight"))

    gate_proj, gate_scale = to_i8_per_channel(store.get(f"{prefix}.mlp.gate_proj.weight"))
    up_proj, up_scale = to_i8_per_channel(store.get(f"{prefix}.mlp.up_proj.weight"))
    down_proj, down_scale = to_i8_per_channel(store.get(f"{prefix}.mlp.down_proj.weight"))

    input_ln = to_i32_fixed(store.get(f"{prefix}.input_layernorm.weight"), add_one=True)
    post_ln = to_i32_fixed(store.get(f"{prefix}.post_attention_layernorm.weight"), add_one=True)

    with file_path.open("wb") as f:
        np.array([0], dtype=np.uint8).tofile(f)
        write_array(f, in_proj_qkvz_scale)
        write_array(f, in_proj_qkvz)
        write_array(f, in_proj_ba_scale)
        write_array(f, in_proj_ba)
        write_array(f, conv_scale)
        write_array(f, conv_proj)
        write_array(f, dt_bias)
        write_array(f, a_log)
        write_array(f, gated_norm)
        write_array(f, out_scale)
        write_array(f, out_proj)
        write_array(f, gate_scale)
        write_array(f, gate_proj)
        write_array(f, up_scale)
        write_array(f, up_proj)
        write_array(f, down_scale)
        write_array(f, down_proj)
        write_array(f, input_ln)
        write_array(f, post_ln)

    return {
        "layer_index": layer_idx,
        "layer_type": "linear_attention",
        "path": file_path.name,
        "bytes": file_path.stat().st_size,
        "fields": [
            "layer_type_u8",
            "in_proj_qkvz_scale_i32",
            "in_proj_qkvz_i8",
            "in_proj_ba_scale_i32",
            "in_proj_ba_i8",
            "conv_scale_i32",
            "conv_i8",
            "dt_bias_i32",
            "A_log_i32",
            "gated_norm_i32",
            "out_scale_i32",
            "out_proj_i8",
            "gate_scale_i32",
            "gate_proj_i8",
            "up_scale_i32",
            "up_proj_i8",
            "down_scale_i32",
            "down_proj_i8",
            "input_ln_i32",
            "post_attn_ln_i32",
        ],
    }


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(model_dir)
    num_layers = int(cfg["num_hidden_layers"])
    layer_types = list(cfg["layer_types"])
    layers_to_convert = parse_layer_subset(args.layers, num_layers)
    tokenizer_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else model_dir

    store = TensorStore(model_dir)

    manifest: dict[str, Any] = {
        "model_dir": str(model_dir),
        "output_dir": str(output_dir),
        "config": {
            "hidden_size": int(cfg["hidden_size"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "num_layers": num_layers,
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
            "linear_num_key_heads": int(cfg["linear_num_key_heads"]),
            "linear_num_value_heads": int(cfg["linear_num_value_heads"]),
            "linear_key_head_dim": int(cfg["linear_key_head_dim"]),
            "linear_value_head_dim": int(cfg["linear_value_head_dim"]),
            "linear_conv_kernel_dim": int(cfg["linear_conv_kernel_dim"]),
            "vocab_size": int(cfg["vocab_size"]),
            "layer_types": layer_types,
        },
        "quantization": {
            "matrix_format": "rowwise_i8_with_i32_scale",
            "vector_format": "i32_fixed",
            "activation_scale": ACT_SCALE,
            "notes": [
                "Standard Qwen3-Next RMSNorm weights are zero-centered and exported as (1 + weight) * ACT_SCALE.",
                "Linear-attention gated norm weights are exported directly as weight * ACT_SCALE.",
            ],
        },
        "layers": [],
    }

    if not args.skip_embed:
        export_embedding(store, output_dir, manifest)
    export_final_norm(store, output_dir, manifest)
    export_verdict_head(store, output_dir, tokenizer_dir, args.verdict_labels, manifest)

    for layer_idx in layers_to_convert:
        layer_type = layer_types[layer_idx]
        if layer_type == "full_attention":
            layer_manifest = write_full_attention_layer(store, output_dir, layer_idx)
        elif layer_type == "linear_attention":
            layer_manifest = write_linear_attention_layer(store, output_dir, layer_idx)
        else:
            raise ValueError(f"Unsupported layer type at {layer_idx}: {layer_type}")
        manifest["layers"].append(layer_manifest)
        print(
            f"Converted layer {layer_idx:02d} ({layer_manifest['layer_type']}): "
            f"{layer_manifest['bytes'] / (1024 * 1024):.1f} MiB"
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== Conversion Complete ===")
    print(f"Model dir:      {model_dir}")
    print(f"Output dir:     {output_dir}")
    print(f"Layers written: {len(manifest['layers'])}")
    print(f"Manifest:       {manifest_path}")


if __name__ == "__main__":
    main()
