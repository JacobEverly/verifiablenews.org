#!/usr/bin/env python3
"""Inspect Qwen model metadata for the OpenVM classification demo.

This script is the first correctness gate for the Qwen3.5-27B OpenVM plan.
It does two things:

1. Loads the real model config and reports the architecture values the guest
   implementation must match.
2. Loads the real tokenizer and checks which verdict label sets are cheap
   enough to use in a restricted-logit classifier.

Usage:
    python3 scripts/qwen_truth_pass.py
    python3 scripts/qwen_truth_pass.py --model-id Qwen/Qwen3.5-27B
    python3 scripts/qwen_truth_pass.py --config-path path/to/config.json \
        --tokenizer-path path/to/model_dir --output-json report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-27B"


def load_config(args: argparse.Namespace) -> Dict:
    if args.config_path:
        with open(args.config_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required to fetch remote config.json. "
            "Install it or pass --config-path."
        ) from exc

    cfg_path = hf_hub_download(repo_id=args.model_id, filename="config.json")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_tokenizer(args: argparse.Namespace):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required for tokenizer inspection. Install it first."
        ) from exc

    source = args.tokenizer_path or args.model_id
    return AutoTokenizer.from_pretrained(source, trust_remote_code=True)


def bytes_to_mib(n_bytes: int) -> float:
    return n_bytes / (1024.0 * 1024.0)


def compute_memory_report(cfg: Dict) -> Dict[str, Optional[float]]:
    hidden = cfg.get("hidden_size")
    intermediate = cfg.get("intermediate_size")
    head_dim = cfg.get("head_dim")
    vocab = cfg.get("vocab_size")
    num_heads = cfg.get("num_attention_heads")
    num_kv_heads = cfg.get("num_key_value_heads")
    lin_k_heads = cfg.get("linear_num_key_heads")
    lin_v_heads = cfg.get("linear_num_value_heads")
    lin_k_head_dim = cfg.get("linear_key_head_dim")
    lin_v_head_dim = cfg.get("linear_value_head_dim")

    if not all(
        x is not None
        for x in [
            hidden,
            intermediate,
            head_dim,
            vocab,
            num_heads,
            num_kv_heads,
            lin_k_heads,
            lin_v_heads,
            lin_k_head_dim,
            lin_v_head_dim,
        ]
    ):
        return {}

    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    lin_k_dim = lin_k_heads * lin_k_head_dim
    lin_v_dim = lin_v_heads * lin_v_head_dim

    full_attn_layer_bytes = (
        q_dim * hidden
        + kv_dim * hidden
        + kv_dim * hidden
        + hidden * q_dim
        + intermediate * hidden
        + intermediate * hidden
        + hidden * intermediate
    )

    linear_attn_layer_bytes = (
        q_dim * hidden
        + lin_k_dim * hidden
        + lin_v_dim * hidden
        + hidden * lin_v_dim
        + intermediate * hidden
        + intermediate * hidden
        + hidden * intermediate
    )

    embed_bytes = vocab * hidden * 2

    return {
        "q_dim": q_dim,
        "kv_dim": kv_dim,
        "linear_k_dim": lin_k_dim,
        "linear_v_dim": lin_v_dim,
        "full_attention_layer_i8_mib": round(bytes_to_mib(full_attn_layer_bytes), 2),
        "linear_attention_layer_i8_mib": round(bytes_to_mib(linear_attn_layer_bytes), 2),
        "embedding_bf16_mib": round(bytes_to_mib(embed_bytes), 2),
    }


def label_report(tokenizer, labels: List[str]) -> Dict:
    encodings = []
    single_token = True
    total_tokens = 0
    for label in labels:
        token_ids = tokenizer.encode(label, add_special_tokens=False)
        encodings.append({"label": label, "token_ids": token_ids})
        total_tokens += len(token_ids)
        if len(token_ids) != 1:
            single_token = False
    return {
        "labels": labels,
        "encodings": encodings,
        "all_single_token": single_token,
        "total_output_tokens": total_tokens,
    }


def choose_recommendation(candidate_reports: Dict[str, Dict]) -> str:
    preferred_order = [
        "yes_no_unknown",
        "true_false_unknown",
        "abc_aliases",
        "literal_yes_no_ambiguous",
    ]
    for key in preferred_order:
        report = candidate_reports[key]
        if report["all_single_token"]:
            return key
    return "none"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--config-path")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--output-json")
    args = parser.parse_args()

    cfg_raw = load_config(args)
    cfg = cfg_raw.get("text_config", cfg_raw)
    tokenizer = load_tokenizer(args)

    candidate_reports = {
        "literal_yes_no_ambiguous": label_report(
            tokenizer, ["YES", "NO", "AMBIGUOUS"]
        ),
        "yes_no_unknown": label_report(tokenizer, ["YES", "NO", "UNKNOWN"]),
        "true_false_unknown": label_report(tokenizer, ["TRUE", "FALSE", "UNKNOWN"]),
        "abc_aliases": label_report(tokenizer, ["A", "B", "C"]),
    }
    recommended = choose_recommendation(candidate_reports)

    layer_keys = {
        key: cfg[key]
        for key in sorted(cfg)
        if "layer" in key or key.startswith("linear_")
    }

    layer_types = cfg.get("layer_types") or []
    full_layers = sum(1 for layer in layer_types if "full" in str(layer))
    linear_layers = sum(1 for layer in layer_types if "linear" in str(layer))

    report = {
        "model_id": args.model_id,
        "config_source": args.config_path or args.model_id,
        "model_type": cfg.get("model_type") or cfg_raw.get("model_type"),
        "architecture": {
            "hidden_size": cfg.get("hidden_size"),
            "intermediate_size": cfg.get("intermediate_size"),
            "num_hidden_layers": cfg.get("num_hidden_layers"),
            "num_attention_heads": cfg.get("num_attention_heads"),
            "num_key_value_heads": cfg.get("num_key_value_heads"),
            "head_dim": cfg.get("head_dim"),
            "vocab_size": cfg.get("vocab_size"),
            "tie_word_embeddings": cfg.get("tie_word_embeddings"),
            "attention_bias": cfg.get("attention_bias"),
            "rope_theta": (cfg.get("rope_parameters") or {}).get("rope_theta"),
            "partial_rotary_factor": (cfg.get("rope_parameters") or {}).get(
                "partial_rotary_factor"
            ),
            "full_attention_interval": cfg.get("full_attention_interval"),
            "full_attention_layers": full_layers,
            "linear_attention_layers": linear_layers,
            "layer_related_fields": layer_keys,
        },
        "derived": compute_memory_report(cfg),
        "verdict_label_candidates": candidate_reports,
        "recommended_label_set": recommended,
    }

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("Qwen truth pass")
    print(f"  model_type:       {report['model_type']}")
    print(
        f"  hidden/inter:     {cfg.get('hidden_size')} / {cfg.get('intermediate_size')}"
    )
    print(
        f"  layers/heads:     {cfg.get('num_hidden_layers')} / "
        f"{cfg.get('num_attention_heads')}Q / {cfg.get('num_key_value_heads')}KV"
    )
    if layer_types:
        print(
            f"  layer split:      {full_layers} full-attn / {linear_layers} linear-attn"
        )
    if report["derived"]:
        print(
            f"  full layer i8:    {report['derived']['full_attention_layer_i8_mib']} MiB"
        )
        print(
            f"  linear layer i8:  {report['derived']['linear_attention_layer_i8_mib']} MiB"
        )
        print(
            f"  embed bf16:       {report['derived']['embedding_bf16_mib']} MiB"
        )

    print("\nVerdict label candidates:")
    for name, candidate in candidate_reports.items():
        encoded = ", ".join(
            f"{item['label']}={item['token_ids']}" for item in candidate["encodings"]
        )
        verdict = "OK" if candidate["all_single_token"] else "MULTI"
        print(f"  {name:26} {verdict:5} {encoded}")

    if recommended == "none":
        print("\nNo all-single-token label set found.")
    else:
        print(f"\nRecommended label set: {recommended}")

    if args.output_json:
        print(f"JSON report written to {args.output_json}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
