#!/usr/bin/env python3
"""
Tokenize a rendered Qwen prompt and emit token ids for downstream host or trace tooling.

Outputs:
  - JSON token-id list
  - raw little-endian u32 token-id binary
  - metadata JSON with token count and a short preview
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-file", required=True, help="Rendered prompt text file.")
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen3.5-27B",
        help="Tokenizer path or Hugging Face repo id.",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Require tokenizer files to exist locally.",
    )
    parser.add_argument(
        "--add-special-tokens",
        action="store_true",
        help="Add tokenizer special tokens. Default is raw prompt tokenization.",
    )
    parser.add_argument("--output-json", help="Write token ids as JSON.")
    parser.add_argument("--output-bin", help="Write token ids as little-endian u32.")
    parser.add_argument("--metadata-output", help="Write tokenization metadata JSON.")
    return parser.parse_args()


def write_u32_bin(path: Path, token_ids: list[int]) -> None:
    with path.open("wb") as f:
        for token_id in token_ids:
            f.write(struct.pack("<I", int(token_id)))


def resolve_tokenizer_source(tokenizer_ref: str, local_only: bool) -> str:
    path = Path(tokenizer_ref)
    if path.exists():
        return str(path)
    if not local_only:
        return tokenizer_ref
    try:
        cached = snapshot_download(
            tokenizer_ref,
            local_files_only=True,
            allow_patterns=[
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "config.json",
            ],
        )
    except Exception as exc:  # pragma: no cover - defensive offline path
        raise SystemExit(
            f"Tokenizer {tokenizer_ref!r} is not available in the local Hugging Face cache. "
            "Pass a local tokenizer directory or rerun without --local-only."
        ) from exc
    return cached


def main() -> None:
    args = parse_args()

    prompt_path = Path(args.prompt_file)
    prompt = prompt_path.read_text(encoding="utf-8")

    tokenizer_source = resolve_tokenizer_source(args.tokenizer, args.local_only)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=True,
        local_files_only=args.local_only,
    )
    token_ids = tokenizer.encode(prompt, add_special_tokens=args.add_special_tokens)

    metadata = {
        "prompt_file": str(prompt_path),
        "tokenizer": args.tokenizer,
        "tokenizer_source": tokenizer_source,
        "local_only": args.local_only,
        "add_special_tokens": args.add_special_tokens,
        "token_count": len(token_ids),
        "first_32_tokens": token_ids[:32],
        "last_32_tokens": token_ids[-32:],
    }

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(token_ids, indent=2), encoding="utf-8")
    if args.output_bin:
        write_u32_bin(Path(args.output_bin), token_ids)
    if args.metadata_output:
        Path(args.metadata_output).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Prompt:        {prompt_path}")
    print(f"Tokenizer:     {args.tokenizer}")
    print(f"Resolved from: {tokenizer_source}")
    print(f"Token count:   {len(token_ids)}")
    print(f"First 16 ids:  {token_ids[:16]}")
    if args.output_json:
        print(f"JSON ids:      {args.output_json}")
    if args.output_bin:
        print(f"Binary ids:    {args.output_bin}")
    if args.metadata_output:
        print(f"Metadata JSON: {args.metadata_output}")


if __name__ == "__main__":
    main()
