#!/usr/bin/env python3
"""
Estimate Qwen3.5-27B OpenVM trace cost from measured local anchors.

This is intentionally an estimator, not a fake benchmark.
It scales from the measured OpenVM Llama-Guard-3-1B baseline in this repo:

- baseline instructions: 37.58B
- baseline task: 211-token classifier
- backend: OpenVM v1.5.0 baseline, no APCs
- plus a fresh local rerun: 23.14B instructions at 14 tokens

The estimator reports two scales:
- matrix-dominant ratio: assumes W*xr work over verified matrices is the main driver
- streamed-byte ratio: scales by total streamed weights plus estimated Freivalds hints

The true Qwen27B trace should land somewhere in this band unless the eventual guest
materially changes the verification mix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


LLAMA_GUARD_BASELINE = {
    "name": "Llama-Guard-3-1B OpenVM baseline",
    "instructions": 37.58e9,
    "input_tokens": 211,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "q_dim": 2048,
    "kv_dim": 512,
    "num_layers": 16,
}

LLAMA_GUARD_SHORT_RUN = {
    "name": "Llama-Guard-3-1B OpenVM baseline (14-token rerun)",
    "instructions": 23_143_021_884.0,
    "input_tokens": 14,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-json", required=True, help="Output from qwen27b_inventory.py")
    parser.add_argument(
        "--prompt-metadata-json",
        help="Optional tokenization metadata JSON. If omitted, uses inventory sequence length.",
    )
    parser.add_argument(
        "--price-per-billion",
        type=float,
        default=0.005,
        help="Projected OpenVM price per 1B instructions.",
    )
    parser.add_argument("--output-json", help="Write structured estimate JSON.")
    return parser.parse_args()


def load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mib_to_bytes(value: float) -> float:
    return value * 1024 * 1024


def llama_guard_weight_bytes_per_layer() -> int:
    h = LLAMA_GUARD_BASELINE["hidden_size"]
    i = LLAMA_GUARD_BASELINE["intermediate_size"]
    q = LLAMA_GUARD_BASELINE["q_dim"]
    kv = LLAMA_GUARD_BASELINE["kv_dim"]
    return (
        q * h
        + kv * h
        + kv * h
        + h * q
        + i * h
        + i * h
        + h * i
        + (q + kv + kv + h + i + i + h + h + h) * 4
    )


def llama_guard_hint_bytes_per_layer(batch: int) -> int:
    h = LLAMA_GUARD_BASELINE["hidden_size"]
    i = LLAMA_GUARD_BASELINE["intermediate_size"]
    q = LLAMA_GUARD_BASELINE["q_dim"]
    kv = LLAMA_GUARD_BASELINE["kv_dim"]
    rows = q + kv + kv + h + i + i + h
    return batch * rows * 8


def qwen_hint_model(inventory: dict[str, Any], batch: int) -> dict[str, Any]:
    model = inventory["model"]
    hidden = int(model["hidden_size"])
    intermediate = int(model["intermediate_size"])
    head_dim = int(model["head_dim"])
    num_heads = int(model["num_attention_heads"])
    num_kv_heads = int(model["num_key_value_heads"])
    linear_key_dim = int(model["linear_key_dim"])
    linear_value_dim = int(model["linear_value_dim"])

    full_q_dim = num_heads * head_dim * 2
    full_k_dim = num_kv_heads * head_dim
    full_v_dim = num_kv_heads * head_dim

    # Current estimator assumption for linear attention:
    # verify in_proj_qkvz, in_proj_ba, out_proj, gate_proj, up_proj, down_proj.
    linear_qkvz_dim = linear_key_dim * 2 + linear_value_dim * 2
    linear_num_value_heads = linear_value_dim // 128
    linear_ba_dim = linear_num_value_heads * 2

    full_hint_rows = full_q_dim + full_k_dim + full_v_dim + hidden + intermediate + intermediate + hidden
    linear_hint_rows = linear_qkvz_dim + linear_ba_dim + hidden + intermediate + intermediate + hidden

    return {
        "full_hint_bytes_per_layer": batch * full_hint_rows * 8,
        "linear_hint_bytes_per_layer": batch * linear_hint_rows * 8,
        "full_hint_rows": full_hint_rows,
        "linear_hint_rows": linear_hint_rows,
    }


def main() -> None:
    args = parse_args()
    inventory = load_json(args.inventory_json)
    if args.prompt_metadata_json:
        prompt_meta = load_json(args.prompt_metadata_json)
        batch = int(prompt_meta["token_count"])
    else:
        prompt_meta = None
        batch = int(inventory["sequence_length"])

    qwen_full_weight = int(round(mib_to_bytes(inventory["tensor_layouts"]["full_attention_layer"]["total_mib"])))
    qwen_linear_weight = int(round(mib_to_bytes(inventory["tensor_layouts"]["linear_attention_layer"]["total_mib"])))
    qwen_full_layers = int(inventory["model"]["full_attention_layers"])
    qwen_linear_layers = int(inventory["model"]["linear_attention_layers"])

    llama_weight_total = llama_guard_weight_bytes_per_layer() * LLAMA_GUARD_BASELINE["num_layers"]
    llama_hint_total = llama_guard_hint_bytes_per_layer(LLAMA_GUARD_BASELINE["input_tokens"]) * LLAMA_GUARD_BASELINE["num_layers"]

    hint_model = qwen_hint_model(inventory, batch)
    qwen_weight_total = qwen_full_weight * qwen_full_layers + qwen_linear_weight * qwen_linear_layers
    qwen_hint_total = (
        hint_model["full_hint_bytes_per_layer"] * qwen_full_layers
        + hint_model["linear_hint_bytes_per_layer"] * qwen_linear_layers
    )

    weight_ratio = qwen_weight_total / llama_weight_total
    streamed_ratio = (qwen_weight_total + qwen_hint_total) / (llama_weight_total + llama_hint_total)

    weight_scaled_insns = LLAMA_GUARD_BASELINE["instructions"] * weight_ratio
    streamed_scaled_insns = LLAMA_GUARD_BASELINE["instructions"] * streamed_ratio

    # Two-point decomposition:
    # total = fixed_matrix_work + token_linear_work * tokens
    token_linear_llama = (
        LLAMA_GUARD_BASELINE["instructions"] - LLAMA_GUARD_SHORT_RUN["instructions"]
    ) / (
        LLAMA_GUARD_BASELINE["input_tokens"] - LLAMA_GUARD_SHORT_RUN["input_tokens"]
    )
    fixed_matrix_llama = LLAMA_GUARD_SHORT_RUN["instructions"] - token_linear_llama * LLAMA_GUARD_SHORT_RUN["input_tokens"]

    llama_hint_per_token = llama_hint_total / LLAMA_GUARD_BASELINE["input_tokens"]
    qwen_hint_per_token = qwen_hint_total / batch
    hint_ratio = qwen_hint_per_token / llama_hint_per_token

    decomposed_insns = fixed_matrix_llama * weight_ratio + (token_linear_llama * hint_ratio * batch)

    result = {
        "baseline": LLAMA_GUARD_BASELINE,
        "baseline_short_run": LLAMA_GUARD_SHORT_RUN,
        "prompt_token_count": batch,
        "price_per_billion": args.price_per_billion,
        "qwen": {
            "weight_total_bytes": qwen_weight_total,
            "hint_total_bytes_estimated": qwen_hint_total,
            "weight_total_gib": qwen_weight_total / (1024**3),
            "hint_total_gib_estimated": qwen_hint_total / (1024**3),
            "full_layers": qwen_full_layers,
            "linear_layers": qwen_linear_layers,
        },
        "estimates": {
            "matrix_dominant_ratio": weight_ratio,
            "streamed_ratio": streamed_ratio,
            "matrix_dominant_instructions": weight_scaled_insns,
            "streamed_instructions": streamed_scaled_insns,
            "decomposed_instructions": decomposed_insns,
            "matrix_dominant_cost": weight_scaled_insns / 1e9 * args.price_per_billion,
            "streamed_cost": streamed_scaled_insns / 1e9 * args.price_per_billion,
            "decomposed_cost": decomposed_insns / 1e9 * args.price_per_billion,
            "matrix_dominant_cost_at_0_04": weight_scaled_insns / 1e9 * 0.04,
            "streamed_cost_at_0_04": streamed_scaled_insns / 1e9 * 0.04,
            "decomposed_cost_at_0_04": decomposed_insns / 1e9 * 0.04,
            "llama_fixed_matrix_instructions": fixed_matrix_llama,
            "llama_token_linear_instructions": token_linear_llama,
            "hint_ratio": hint_ratio,
        },
        "assumptions": [
            "Anchor is the measured OpenVM baseline for Llama-Guard-3-1B in this repo: 37.58B instructions.",
            "Second anchor is a fresh local rerun of the same stack at 14 tokens: 23.14B instructions.",
            "Matrix-dominant scaling assumes W*xr over verified matrix weights dominates the guest instruction count.",
            "Streamed scaling includes estimated Freivalds hint volume as well as streamed weights.",
            "Decomposed scaling uses the two Llama-Guard points to split fixed matrix work from token-linear work, then scales fixed work by weight ratio and token-linear work by hint ratio.",
            "This is still an estimate, not a substitute for a real execute_metered run on Qwen3.5-27B.",
        ],
    }

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(result, indent=2), encoding="utf-8")

    est = result["estimates"]
    print("=== Qwen3.5-27B OpenVM Cost Estimate ===")
    print(f"Anchor:                    {LLAMA_GUARD_BASELINE['name']}")
    print(f"Prompt tokens:             {batch}")
    print(f"Qwen streamed weights:     {result['qwen']['weight_total_gib']:.2f} GiB")
    print(f"Qwen hint volume (est.):   {result['qwen']['hint_total_gib_estimated']:.2f} GiB")
    print(f"Matrix-dominant estimate:  {est['matrix_dominant_instructions'] / 1e9:.1f}B insns  (${est['matrix_dominant_cost']:.2f} @ ${args.price_per_billion}/B)")
    print(f"Streamed estimate:         {est['streamed_instructions'] / 1e9:.1f}B insns  (${est['streamed_cost']:.2f} @ ${args.price_per_billion}/B)")
    print(f"Decomposed estimate:       {est['decomposed_instructions'] / 1e9:.1f}B insns  (${est['decomposed_cost']:.2f} @ ${args.price_per_billion}/B)")
    print(f"Historical $0.04/B band:   ${est['streamed_cost_at_0_04']:.2f} - ${est['matrix_dominant_cost_at_0_04']:.2f}")
    if args.output_json:
        print(f"Estimate JSON:             {args.output_json}")


if __name__ == "__main__":
    main()
