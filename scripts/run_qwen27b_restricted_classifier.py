#!/usr/bin/env python3
"""
Run the Qwen3.5-27B restricted-logit classification path in plain Hugging Face inference.

This is the host-reference classifier for the prediction-market prompt:
- tokenize the rendered prompt
- run a forward pass
- read logits at the last input position only
- restrict to single-token verdict labels
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-27B", help="Model path or Hugging Face repo id.")
    parser.add_argument("--prompt-file", required=True, help="Rendered prompt text file.")
    parser.add_argument(
        "--verdict-labels",
        nargs="+",
        default=["YES", "NO", "UNKNOWN"],
        help="Single-token labels used for restricted classification.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device. Example: cpu, cuda, cuda:0, mps.",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Model load dtype.",
    )
    parser.add_argument("--output-json", help="Write full result JSON.")
    return parser.parse_args()


def torch_dtype(name: str):
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping.get(name)


def main() -> None:
    args = parse_args()
    prompt = Path(args.prompt_file).read_text(encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    label_to_token: dict[str, int] = {}
    for label in args.verdict_labels:
        token_ids = tokenizer.encode(label, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(f"Label {label!r} is not a single token under tokenizer: {token_ids}")
        label_to_token[label] = token_ids[0]

    dtype = torch_dtype(args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=dtype,
    )
    model.to(args.device)
    model.eval()

    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    encoded = {key: value.to(args.device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)

    final_logits = outputs.logits[0, -1]
    restricted = {
        label: float(final_logits[token_id].item())
        for label, token_id in label_to_token.items()
    }
    verdict = max(restricted.items(), key=lambda item: item[1])[0]

    result = {
        "model": args.model,
        "prompt_file": args.prompt_file,
        "device": args.device,
        "dtype": args.dtype,
        "token_count": int(encoded["input_ids"].shape[-1]),
        "verdict_labels": args.verdict_labels,
        "label_to_token": label_to_token,
        "restricted_logits": restricted,
        "predicted_label": verdict,
        "predicted_token_id": label_to_token[verdict],
    }

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("=== Qwen3.5-27B Restricted Classification ===")
    print(f"Model:         {args.model}")
    print(f"Prompt file:   {args.prompt_file}")
    print(f"Token count:   {result['token_count']}")
    print(f"Verdict:       {verdict} (token {label_to_token[verdict]})")
    print("Restricted logits:")
    for label, value in restricted.items():
        print(f"  {label:<8} {value:>12.4f}")
    if args.output_json:
        print(f"Result JSON:   {args.output_json}")


if __name__ == "__main__":
    main()
