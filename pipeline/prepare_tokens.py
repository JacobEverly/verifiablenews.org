#!/usr/bin/env python3
"""
Prepare tokenized input for the Qwen2.5 host binary.

Formats article text as a chat template, tokenizes, and saves as JSON
array of token IDs for the host binary to read via --input-file.

Usage:
    python pipeline/prepare_tokens.py pipeline/articles/FILENAME.json
    python pipeline/prepare_tokens.py --text "Some article text here"
    python pipeline/prepare_tokens.py --help
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Summarize this news article. "
    "State what happened, who is involved, and why it matters. "
    "Use the names and facts from the article exactly as written."
)

MAX_ARTICLE_TOKENS = 300


def clean_article_text(text: str) -> str:
    """Remove boilerplate, navigation, and sidebar junk from extracted article text."""
    import re as _re

    lines = text.split("\n")
    cleaned = []

    skip_patterns = [
        r"^Recommended Stories",
        r"^Related (Stories|Articles|Coverage)",
        r"^list of \d+ items",
        r"^- list \d+ of \d+",
        r"^More (on|from|stories)",
        r"^Also (read|watch|see)",
        r"^Share (this|on|via)",
        r"^(Follow|Subscribe|Sign up)",
        r"^(Advertisement|Sponsored|Promoted)",
        r"^(Tags|Topics|Categories):",
        r"^(Photo|Image|Video) (credit|courtesy|caption)",
        r"^Getty Images",
        r"^(AP|Reuters|AFP) (Photo|file)",
    ]
    skip_re = _re.compile("|".join(skip_patterns), _re.IGNORECASE)

    in_sidebar = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            in_sidebar = False
            continue
        if skip_re.match(stripped):
            in_sidebar = True
            continue
        if in_sidebar and (stripped.startswith("-") or stripped.startswith("•")):
            continue
        in_sidebar = False
        cleaned.append(stripped)

    result = "\n".join(cleaned).strip()
    return result if len(result) >= 50 else text.strip()


# Lazy-loaded tokenizer
_tokenizer = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer

    from transformers import AutoTokenizer

    model_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "model-qwen25"
    )

    if os.path.exists(os.path.join(model_dir, "tokenizer.json")):
        log.info("Loading tokenizer from %s", model_dir)
        _tokenizer = AutoTokenizer.from_pretrained(model_dir)
    else:
        log.info("Downloading Qwen2.5 tokenizer from HuggingFace")
        _tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")

    return _tokenizer


def format_chat_prompt(article_text: str) -> str:
    """Format article text as Qwen chat template."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{article_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def prepare_tokens(article_text: str) -> list[int]:
    """Tokenize article text with chat template, truncating article to fit."""
    tokenizer = get_tokenizer()

    # Clean boilerplate before tokenizing
    article_text = clean_article_text(article_text)

    # Tokenize just the article to check length
    article_tokens = tokenizer.encode(article_text)
    if len(article_tokens) > MAX_ARTICLE_TOKENS:
        log.info("Truncating article from %d to %d tokens", len(article_tokens), MAX_ARTICLE_TOKENS)
        # Decode truncated tokens back to text for clean truncation
        article_text = tokenizer.decode(article_tokens[:MAX_ARTICLE_TOKENS], skip_special_tokens=True)

    # Build full chat prompt and tokenize
    prompt = format_chat_prompt(article_text)
    tokens = tokenizer.encode(prompt)
    log.info("Total input tokens: %d (system+user+assistant prefix)", len(tokens))
    return tokens


def main():
    parser = argparse.ArgumentParser(
        description="Prepare tokenized input for Qwen2.5 host binary."
    )
    parser.add_argument("file", nargs="?", help="Article JSON file to process")
    parser.add_argument("--text", type=str, help="Direct text input instead of file")
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output JSON file path (default: same dir as input, .tokens.json suffix)",
    )
    args = parser.parse_args()

    if not args.file and not args.text:
        parser.print_help()
        sys.exit(1)

    if args.text:
        article_text = args.text
        default_output = "tokens.json"
    else:
        with open(args.file) as f:
            article = json.load(f)
        article_text = article.get("body_text", "")
        if not article_text:
            log.error("No body_text in %s", args.file)
            sys.exit(1)
        default_output = args.file.replace(".json", ".tokens.json")

    tokens = prepare_tokens(article_text)

    output_path = args.output or default_output
    with open(output_path, "w") as f:
        json.dump(tokens, f)

    log.info("Saved %d tokens to %s", len(tokens), output_path)
    print(json.dumps({"tokenCount": len(tokens), "outputFile": output_path}))


if __name__ == "__main__":
    main()
