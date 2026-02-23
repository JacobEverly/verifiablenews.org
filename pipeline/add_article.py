#!/usr/bin/env python3
"""
Add a new article to the Verifiable News website.

End-to-end CLI: URL → extract → tokenize → host-predict → decode → append to website data.

Usage:
    python pipeline/add_article.py https://www.aljazeera.com/news/...
    python pipeline/add_article.py https://www.bbc.com/news/... --output-tokens 50
    python pipeline/add_article.py --help

This runs inference in dev-mode (native, ~10s) and appends the result
directly to website/data/articles.json. No backend server needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("add_article")

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
WEBSITE_DATA = os.path.join(PROJECT_ROOT, "website", "data", "articles.json")
HOST_PACKAGE = "host-qwen05"
MODEL_NAME = "Qwen2.5-0.5B-Instruct"

# Source name guessing from domain
SOURCE_MAP = {
    "aljazeera.com": "Al Jazeera",
    "bbc.com": "BBC",
    "bbc.co.uk": "BBC",
    "theguardian.com": "The Guardian",
    "apnews.com": "AP News",
    "reuters.com": "Reuters",
    "nytimes.com": "The New York Times",
    "washingtonpost.com": "The Washington Post",
    "cnn.com": "CNN",
    "npr.org": "NPR",
}


def guess_source(url: str) -> str:
    from urllib.parse import urlparse
    domain = urlparse(url).netloc.replace("www.", "")
    for pattern, name in SOURCE_MAP.items():
        if pattern in domain:
            return name
    return domain


# ── Step 1: Extract article ──────────────────────────────────────────

def extract_article(url: str) -> tuple[str, str]:
    """Extract title and body text from URL. Returns (title, body_text)."""
    log.info("Step 1: Extracting article from %s", url)

    title = ""
    body = ""

    # Try trafilatura
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            body = trafilatura.extract(downloaded, include_comments=False, include_tables=False) or ""
            # Extract title from HTML
            import re as _re
            m = _re.search(r'<title[^>]*>([^<]+)</title>', downloaded, _re.IGNORECASE)
            if m:
                title = m.group(1).strip()
            # Also try og:title
            m = _re.search(r'property=["\']og:title["\'][^>]*content=["\']([^"\']+)', downloaded, _re.IGNORECASE)
            if m:
                title = m.group(1).strip()
    except ImportError:
        log.warning("trafilatura not installed, trying newspaper3k")
    except Exception as e:
        log.warning("trafilatura failed: %s", e)

    # Fallback to newspaper3k
    if not body:
        try:
            from newspaper import Article
            a = Article(url)
            a.download()
            a.parse()
            body = a.text or ""
            title = title or a.title or ""
        except Exception as e:
            log.error("newspaper3k also failed: %s", e)

    if not body or len(body.strip()) < 50:
        log.error("Could not extract article text from %s", url)
        sys.exit(1)

    body = clean_article_text(body.strip(), title)
    log.info("  Extracted %d chars, title: %s", len(body), title[:80])
    return title, body


def clean_article_text(text: str, title: str = "") -> str:
    """Remove boilerplate, navigation, and sidebar junk from extracted article text."""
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
        r"^\[[\d/]+\]$",  # pagination like [1/3]
    ]
    skip_re = re.compile("|".join(skip_patterns), re.IGNORECASE)

    in_sidebar = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            in_sidebar = False
            continue

        # Skip sidebar/recommendation blocks
        if skip_re.match(stripped):
            in_sidebar = True
            continue
        if in_sidebar and (stripped.startswith("-") or stripped.startswith("•")):
            continue
        in_sidebar = False

        # Skip duplicate title at start of body
        if title and stripped == title and len(cleaned) == 0:
            continue

        # Skip very short lines that look like UI elements
        if len(stripped) < 15 and any(
            w in stripped.lower()
            for w in ["share", "copy link", "save", "bookmark", "print", "email"]
        ):
            continue

        cleaned.append(stripped)

    result = "\n".join(cleaned).strip()
    if len(result) < 50:
        # Fallback to original if cleaning was too aggressive
        return text.strip()
    return result


# ── Step 2: Tokenize ─────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "Summarize this news article. "
    "State what happened, who is involved, and why it matters. "
    "Use the names and facts from the article exactly as written."
)
MAX_ARTICLE_TOKENS = 300

_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer
    from transformers import AutoTokenizer
    for name in ("model-qwen05", "model-qwen25"):
        model_dir = os.path.join(PROJECT_ROOT, name)
        if os.path.exists(os.path.join(model_dir, "tokenizer.json")):
            log.info("  Loading tokenizer from %s", model_dir)
            _tokenizer = AutoTokenizer.from_pretrained(model_dir)
            return _tokenizer
    log.info("  Downloading Qwen2.5 tokenizer from HuggingFace")
    _tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    return _tokenizer


def tokenize(body_text: str) -> list[int]:
    """Tokenize article text with chat template."""
    log.info("Step 2: Tokenizing article")
    tokenizer = get_tokenizer()

    article_tokens = tokenizer.encode(body_text)
    if len(article_tokens) > MAX_ARTICLE_TOKENS:
        log.info("  Truncating article from %d to %d tokens", len(article_tokens), MAX_ARTICLE_TOKENS)
        body_text = tokenizer.decode(article_tokens[:MAX_ARTICLE_TOKENS], skip_special_tokens=True)

    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{body_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    tokens = tokenizer.encode(prompt)
    log.info("  Total input tokens: %d", len(tokens))
    return tokens


# ── Step 3: Run host-predict ──────────────────────────────────────────

def run_host_predict(input_tokens: list[int], output_tokens: int) -> dict:
    """Run host binary in predict mode (native, no zkVM). Returns parsed output."""
    log.info("Step 3: Running host-predict (%d output tokens)", output_tokens)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, prefix="tokens_") as tf:
        json.dump(input_tokens, tf)
        tokens_file = tf.name

    try:
        cmd = [
            "cargo", "run", "--release",
            "--package", HOST_PACKAGE,
            "--", "--input-file", tokens_file,
            "--output-tokens", str(output_tokens),
            "--host-predict",
        ]
        log.info("  %s", " ".join(cmd))

        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=600,  # 10 min max for compilation + inference
        )
    finally:
        os.unlink(tokens_file)

    if proc.returncode != 0:
        error = proc.stderr[-1000:] if proc.stderr else "Unknown error"
        log.error("Host binary failed (exit %d):\n%s", proc.returncode, error)
        sys.exit(1)

    # Parse output
    result = {}
    stdout = proc.stdout

    # Token IDs
    m = re.search(r"Token IDs:\s+\[([^\]]+)\]", stdout)
    if m:
        result["outputTokens"] = [int(t.strip()) for t in m.group(1).split(",") if t.strip()]

    # Execution time
    m = re.search(r"Total time:\s+([\d.]+)s", stdout)
    if m:
        result["executionTimeSeconds"] = float(m.group(1))

    if not result.get("outputTokens"):
        log.error("No output tokens found in host output:\n%s", stdout[-500:])
        sys.exit(1)

    log.info("  Generated %d tokens in %.1fs",
             len(result["outputTokens"]),
             result.get("executionTimeSeconds", 0))
    return result


# ── Step 4: Decode tokens ────────────────────────────────────────────

def decode_tokens(token_ids: list[int]) -> str:
    """Decode token IDs back to text."""
    log.info("Step 4: Decoding %d tokens", len(token_ids))
    tokenizer = get_tokenizer()
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    log.info("  Summary: %s", text[:200])
    return text


# ── Step 5: Build article JSON and append ────────────────────────────

def build_article_json(
    url: str,
    title: str,
    body_text: str,
    summary_text: str,
    token_count: int,
    output_token_ids: list[int],
    execution_time: float,
) -> dict:
    """Build an ArticleWithSummary object matching the website schema."""
    now = datetime.now(timezone.utc).isoformat()
    article_id = str(uuid.uuid4())
    summary_id = str(uuid.uuid4())
    input_hash = hashlib.sha256(body_text.encode("utf-8")).hexdigest()
    journal_hash = hashlib.sha256(json.dumps(output_token_ids).encode()).hexdigest()[:16]

    return {
        "article": {
            "id": article_id,
            "title": title,
            "sourceName": guess_source(url),
            "sourceUrl": url,
            "publishDate": now,
            "bodyText": None,  # Keep file small
            "tokenCount": token_count,
            "createdAt": now,
        },
        "summary": {
            "id": summary_id,
            "articleId": article_id,
            "summaryText": summary_text,
            "modelName": MODEL_NAME,
            "status": "completed",
            "proof": {
                "cycleCount": 0,
                "executionTimeSeconds": execution_time,
                "segments": 0,
                "receiptHash": "0xdev",
                "inputHash": f"sha256:{input_hash}",
                "imageId": "qwen05-inference",
                "journalHash": f"0x{journal_hash}",
                "devMode": True,
            },
            "createdAt": now,
            "completedAt": now,
        },
    }


def append_to_website(article_data: dict):
    """Append article to website/data/articles.json."""
    log.info("Step 5: Appending to %s", WEBSITE_DATA)

    if os.path.exists(WEBSITE_DATA):
        with open(WEBSITE_DATA) as f:
            articles = json.load(f)
    else:
        articles = []

    articles.append(article_data)

    with open(WEBSITE_DATA, "w") as f:
        json.dump(articles, f, indent=2)

    log.info("  Now %d articles in website data", len(articles))


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Add a news article to the Verifiable News website.",
        epilog="Example: python pipeline/add_article.py https://www.bbc.com/news/article-123",
    )
    parser.add_argument("url", help="Article URL to process")
    parser.add_argument(
        "--output-tokens", type=int, default=100,
        help="Number of summary tokens to generate (default: 100)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the JSON but don't append to articles.json",
    )
    parser.add_argument(
        "--skip-inference", action="store_true",
        help="Skip inference (extract and tokenize only, for testing)",
    )
    args = parser.parse_args()

    # Step 1: Extract
    title, body_text = extract_article(args.url)

    # Step 2: Tokenize
    input_tokens = tokenize(body_text)

    if args.skip_inference:
        log.info("Skipping inference (--skip-inference)")
        print(json.dumps({
            "title": title,
            "source": guess_source(args.url),
            "bodyLength": len(body_text),
            "tokenCount": len(input_tokens),
        }, indent=2))
        return

    # Step 3: Run inference
    result = run_host_predict(input_tokens, args.output_tokens)

    # Step 4: Decode
    summary_text = decode_tokens(result["outputTokens"])

    # Step 5: Build and append
    article_data = build_article_json(
        url=args.url,
        title=title,
        body_text=body_text,
        summary_text=summary_text,
        token_count=len(input_tokens),
        output_token_ids=result["outputTokens"],
        execution_time=result.get("executionTimeSeconds", 0),
    )

    if args.dry_run:
        print(json.dumps(article_data, indent=2))
        log.info("Dry run — not appending to website data")
    else:
        append_to_website(article_data)
        print(json.dumps({
            "title": title,
            "source": guess_source(args.url),
            "summaryPreview": summary_text[:200],
            "articleId": article_data["article"]["id"],
            "dataFile": WEBSITE_DATA,
        }, indent=2))
        log.info("Done! Refresh the website to see the new article.")


if __name__ == "__main__":
    main()
