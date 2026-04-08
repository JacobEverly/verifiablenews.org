#!/usr/bin/env python3
"""Build a deterministic prediction-market article classification prompt.

This script packages one article and one market question into the exact style
of prompt the Qwen27B classification demo should consume. It keeps v1 narrow:
single article, model/prover demo only, low-token verdict labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


DEFAULT_MODEL_ID = "Qwen/Qwen3.5-27B"
DEFAULT_SYSTEM_PROMPT = (
    "You are a prediction market settlement oracle. Your task is to determine "
    "whether the stated resolution criteria have been met based on the provided "
    "evidence source.\n\n"
    "You must output EXACTLY one of:\n"
    "- YES\n"
    "- NO\n"
    "- UNKNOWN\n\n"
    "UNKNOWN means the evidence is insufficient or contradictory. "
    "Do not explain your answer."
)


def load_input(args: argparse.Namespace) -> dict:
    if args.input_json:
        with open(args.input_json, "r", encoding="utf-8") as fh:
            return json.load(fh)

    if not args.article_file or not args.question:
        raise SystemExit(
            "Either --input-json or both --article-file and --question are required."
        )

    article_text = Path(args.article_file).read_text(encoding="utf-8")
    return {
        "question": args.question,
        "resolution_criteria": args.question,
        "structured_criteria": args.structured_criteria,
        "source": {
            "url": args.source_url or "about:source",
            "timestamp": args.source_timestamp or "unknown",
            "content_hash": args.source_hash or "unknown",
            "content": article_text,
        },
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
    }


def build_prompt(payload: dict) -> str:
    system_prompt = payload.get("system_prompt", DEFAULT_SYSTEM_PROMPT).strip()
    resolution_criteria = payload["resolution_criteria"].strip()
    structured_criteria = payload.get("structured_criteria")
    source = payload["source"]

    parts = [
        "[SYSTEM PROMPT]",
        system_prompt,
        "",
        "[RESOLUTION CRITERIA]",
        resolution_criteria,
    ]

    if structured_criteria:
        parts.extend(["", "[STRUCTURED CRITERIA]", structured_criteria.strip()])

    parts.extend(
        [
            "",
            f"[EVIDENCE SOURCE — fetched at {source.get('timestamp', 'unknown')}, "
            f"from {source.get('url', 'about:source')}]",
            f"[SOURCE CONTENT HASH] {source.get('content_hash', 'unknown')}",
            source["content"].strip(),
        ]
    )
    return "\n".join(parts).strip() + "\n"


def maybe_count_tokens(prompt: str, args: argparse.Namespace) -> int | None:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None

    try:
        if args.tokenizer_path:
            tokenizer = AutoTokenizer.from_pretrained(
                args.tokenizer_path, trust_remote_code=True
            )
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                args.model_id, trust_remote_code=True, local_files_only=True
            )
    except Exception:
        return None
    return len(tokenizer.encode(prompt, add_special_tokens=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json")
    parser.add_argument("--article-file")
    parser.add_argument("--question")
    parser.add_argument("--structured-criteria")
    parser.add_argument("--source-url")
    parser.add_argument("--source-timestamp")
    parser.add_argument("--source-hash")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output")
    parser.add_argument("--metadata-output")
    args = parser.parse_args()

    payload = load_input(args)
    prompt = build_prompt(payload)
    token_count = maybe_count_tokens(prompt, args)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(prompt, encoding="utf-8")
    else:
        sys.stdout.write(prompt)

    if args.metadata_output:
        metadata_path = Path(args.metadata_output)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(
            json.dumps(
                {
                    "question": payload.get("question"),
                    "resolution_criteria": payload.get("resolution_criteria"),
                    "source": {
                        "url": payload["source"].get("url"),
                        "timestamp": payload["source"].get("timestamp"),
                        "content_hash": payload["source"].get("content_hash"),
                    },
                    "token_count": token_count,
                    "recommended_verdict_labels": ["YES", "NO", "UNKNOWN"],
                    "unknown_maps_to": "AMBIGUOUS",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    if token_count is not None:
        print(f"\n[build_prediction_market_prompt] token_count={token_count}", file=sys.stderr)
    else:
        print(
            "\n[build_prediction_market_prompt] token_count unavailable "
            "(tokenizer not loaded)",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
