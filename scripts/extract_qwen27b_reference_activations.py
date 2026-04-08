#!/usr/bin/env python3
"""
Extract exact Hugging Face reference activations for Qwen3.5-27B.

This is the artifact generator for the host-only parity milestone:
- tokenize the rendered prompt
- run the model with hidden-state capture
- save the input and output activations for a chosen layer
- save restricted verdict logits at the final prompt position
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-27B", help="Model path or Hugging Face repo id.")
    parser.add_argument("--prompt-file", required=True, help="Rendered prompt text file.")
    parser.add_argument("--output-dir", required=True, help="Directory for activation artifacts.")
    parser.add_argument(
        "--layer-index",
        type=int,
        help="Exact layer index to capture. If omitted, the first matching layer-kind is used.",
    )
    parser.add_argument(
        "--layer-kind",
        choices=["any", "full_attention", "linear_attention"],
        default="any",
        help="Filter used when --layer-index is not provided.",
    )
    parser.add_argument(
        "--verdict-labels",
        nargs="+",
        default=["YES", "NO", "UNKNOWN"],
        help="Single-token verdict labels for restricted logits.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device.")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model load dtype.",
    )
    return parser.parse_args()


def torch_dtype(name: str):
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping.get(name)


def choose_layer(layer_types: list[str], layer_index: int | None, layer_kind: str) -> int:
    if layer_index is not None:
        return layer_index
    if layer_kind == "any":
        return 0
    for idx, value in enumerate(layer_types):
        if value == layer_kind:
            return idx
    raise ValueError(f"No layer of type {layer_kind!r} found in layer_types")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch_dtype(args.dtype),
    )
    model.to(args.device)
    model.eval()

    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    encoded = {key: value.to(args.device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded, output_hidden_states=True)

    config = model.config.text_config if hasattr(model.config, "text_config") else model.config
    layer_types = list(getattr(config, "layer_types"))
    layer_idx = choose_layer(layer_types, args.layer_index, args.layer_kind)

    hidden_in = outputs.hidden_states[layer_idx][0].detach().cpu().float().numpy()
    hidden_out = outputs.hidden_states[layer_idx + 1][0].detach().cpu().float().numpy()

    label_to_token: dict[str, int] = {}
    for label in args.verdict_labels:
        token_ids = tokenizer.encode(label, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Label {label!r} is not single-token under tokenizer: {token_ids}")
        label_to_token[label] = token_ids[0]

    final_logits = outputs.logits[0, -1].detach().cpu()
    restricted_logits = {label: float(final_logits[token_id].item()) for label, token_id in label_to_token.items()}

    np.save(output_dir / "input_ids.npy", encoded["input_ids"][0].detach().cpu().numpy())
    np.save(output_dir / "hidden_in.npy", hidden_in)
    np.save(output_dir / "hidden_out.npy", hidden_out)

    metadata = {
        "model": args.model,
        "prompt_file": args.prompt_file,
        "token_count": int(encoded["input_ids"].shape[-1]),
        "layer_index": layer_idx,
        "layer_type": layer_types[layer_idx],
        "verdict_labels": args.verdict_labels,
        "label_to_token": label_to_token,
        "restricted_logits": restricted_logits,
        "predicted_label": max(restricted_logits.items(), key=lambda item: item[1])[0],
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== Qwen3.5-27B Reference Activations ===")
    print(f"Model:         {args.model}")
    print(f"Prompt file:   {args.prompt_file}")
    print(f"Token count:   {metadata['token_count']}")
    print(f"Layer index:   {layer_idx}")
    print(f"Layer type:    {metadata['layer_type']}")
    print(f"Output dir:    {output_dir}")


if __name__ == "__main__":
    main()
