#!/usr/bin/env python3
"""Generate a restricted verdict-token binary for the Qwen27B classifier.

Binary format:
    [count: u32][token_id_0: u32]...[token_id_n: u32]

This is the same basic format used by the restricted-vocab classifiers already
in the repo, but specialized for the low-token verdict sets used by the
prediction-market classification demo.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-27B"


def load_tokenizer(model_id: str, tokenizer_path: str | None):
    from transformers import AutoTokenizer

    source = tokenizer_path or model_id
    return AutoTokenizer.from_pretrained(source, trust_remote_code=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--tokenizer-path")
    parser.add_argument(
        "--labels",
        nargs="+",
        default=["YES", "NO", "UNKNOWN"],
        help="Single-token verdict labels to allow in the restricted argmax.",
    )
    parser.add_argument(
        "--output",
        default="model-qwen35-27b/weights/verdict_tokens.bin",
    )
    parser.add_argument(
        "--mapping-output",
        default="model-qwen35-27b/verdict_labels.json",
    )
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.model_id, args.tokenizer_path)

    encoded = {}
    token_ids = []
    for label in args.labels:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(
                f"Label {label!r} is not a single token under this tokenizer: {ids}"
            )
        encoded[label] = ids[0]
        token_ids.append(ids[0])

    token_ids = sorted(set(token_ids))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as fh:
        fh.write(struct.pack("<I", len(token_ids)))
        for token_id in token_ids:
            fh.write(struct.pack("<I", token_id))

    mapping_output = Path(args.mapping_output)
    mapping_output.parent.mkdir(parents=True, exist_ok=True)
    mapping_output.write_text(
        json.dumps(
            {
                "model_id": args.model_id,
                "labels": args.labels,
                "mapping": encoded,
                "token_ids_sorted": token_ids,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {len(token_ids)} verdict tokens to {output_path}")
    print(json.dumps(encoded, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
