#!/usr/bin/env python3
"""
Tokenize article body text for Qwen2.5-1.5B model input.

Takes an article JSON file with body_text, tokenizes it using the Qwen2.5
tokenizer, truncates to max 500 tokens, and saves token_ids back into the
article JSON. Also saves a Rust Vec literal to a .tokens file.

Usage:
    python pipeline/tokenize_article.py pipeline/articles/FILENAME.json
    python pipeline/tokenize_article.py --all    # Process all extracted articles
    python pipeline/tokenize_article.py --help
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from glob import glob

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

ARTICLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "articles")
MAX_TOKENS = 500

# Lazy-loaded tokenizer
_tokenizer = None


def get_tokenizer():
    """Load Qwen2.5 tokenizer (cached)."""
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
        _tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

    return _tokenizer


def format_rust_vec(tokens: list[int]) -> str:
    """Format token list as a Rust Vec<u32> literal."""
    lines = []
    lines.append(f"// {len(tokens)}-token input for Qwen2.5-1.5B")
    lines.append("let input_tokens: Vec<u32> = vec![")
    for i in range(0, len(tokens), 10):
        chunk = tokens[i : i + 10]
        line = "    " + ", ".join(str(t) for t in chunk) + ","
        lines.append(line)
    lines.append("];")
    return "\n".join(lines)


def tokenize_article(article_path: str) -> bool:
    """
    Tokenize a single article JSON file.
    Returns True if tokenization succeeded, False otherwise.
    """
    with open(article_path) as f:
        article = json.load(f)

    if article.get("token_ids"):
        log.info("  Already tokenized: %s", article.get("title", "")[:60])
        return True

    body_text = article.get("body_text", "")
    if not body_text:
        log.warning("  No body_text in %s (run extract_article.py first)", article_path)
        return False

    log.info("  Tokenizing: %s", article.get("title", "")[:60])

    tokenizer = get_tokenizer()
    tokens = tokenizer.encode(body_text)

    if len(tokens) > MAX_TOKENS:
        tokens = tokens[:MAX_TOKENS]
        log.info("  Truncated from %d to %d tokens", len(tokenizer.encode(body_text)), MAX_TOKENS)

    article["token_ids"] = tokens
    article["token_count"] = len(tokens)

    with open(article_path, "w") as f:
        json.dump(article, f, indent=2)

    # Save Rust Vec literal to a .tokens file alongside the JSON
    tokens_path = article_path.replace(".json", ".tokens")
    rust_vec = format_rust_vec(tokens)
    with open(tokens_path, "w") as f:
        f.write(rust_vec + "\n")

    log.info("  %d tokens saved (Rust literal at %s)", len(tokens), os.path.basename(tokens_path))
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Tokenize article body text for Qwen2.5-1.5B model input."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Article JSON file(s) to process",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all extracted (but untokenized) articles in articles/",
    )
    args = parser.parse_args()

    if not args.files and not args.all:
        parser.print_help()
        sys.exit(1)

    if args.all:
        files = sorted(glob(os.path.join(ARTICLES_DIR, "*.json")))
        log.info("Processing %d article files", len(files))
    else:
        files = args.files

    success = 0
    failed = 0
    for path in files:
        if not os.path.exists(path):
            log.error("File not found: %s", path)
            failed += 1
            continue
        if tokenize_article(path):
            success += 1
        else:
            failed += 1

    log.info("Done. %d tokenized, %d failed.", success, failed)
    print(json.dumps({"tokenized": success, "failed": failed}))


if __name__ == "__main__":
    main()
