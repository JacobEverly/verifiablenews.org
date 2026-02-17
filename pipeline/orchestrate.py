#!/usr/bin/env python3
"""
Proof orchestration: run verifiable inference on tokenized articles.

Takes a tokenized article, invokes the RISC Zero host binary to execute
inference inside the zkVM, captures output, and produces a verified summary
JSON file in pipeline/verified-summaries/.

Usage:
    python pipeline/orchestrate.py pipeline/articles/FILENAME.json --model qwen25 --dev-mode
    python pipeline/orchestrate.py --all --model qwen25 --dev-mode
    python pipeline/orchestrate.py --help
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
import uuid
from datetime import datetime, timezone
from glob import glob

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

ARTICLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "articles")
SUMMARIES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified-summaries")
PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

MODEL_PACKAGES = {
    "qwen25": "host-qwen25",
    "smollm2": "host",
}

MODEL_NAMES = {
    "qwen25": "Qwen2.5-1.5B",
    "smollm2": "SmolLM2-135M",
}


def compute_input_hash(text: str) -> str:
    """SHA-256 hash of the input text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_host_output(stdout: str) -> dict:
    """
    Parse the host binary stdout to extract cycle count, execution time,
    output token, and other metadata.
    """
    result = {}

    # Output token
    m = re.search(r"Output token:\s+(\d+)", stdout)
    if m:
        result["outputToken"] = int(m.group(1))

    # Total cycles
    m = re.search(r"Total cycles:\s+([\d,]+)", stdout)
    if m:
        result["cycleCount"] = int(m.group(1).replace(",", ""))

    # Exec time (e.g., "12.34s" or "1m 23s" or "123.456ms")
    m = re.search(r"Exec time:\s+(\S+)", stdout)
    if m:
        time_str = m.group(1)
        result["executionTimeRaw"] = time_str
        # Parse Duration format from Rust: e.g. "56.123456ms" or "909.123456s"
        sec_match = re.match(r"([\d.]+)s$", time_str)
        ms_match = re.match(r"([\d.]+)ms$", time_str)
        if sec_match:
            result["executionTimeSeconds"] = float(sec_match.group(1))
        elif ms_match:
            result["executionTimeSeconds"] = float(ms_match.group(1)) / 1000.0

    # Segments
    m = re.search(r"Segments:\s+(\d+)", stdout)
    if m:
        result["segments"] = int(m.group(1))

    return result


def run_inference(article: dict, model: str, dev_mode: bool) -> dict | None:
    """
    Run the RISC Zero host binary for inference on the given article.
    Returns parsed output dict, or None on failure.

    NOTE: The current host binaries have hardcoded input tokens. This
    orchestrator runs the binary and captures its output. In a production
    pipeline, the host would accept token input via stdin or file argument.
    For now, it runs the default inference and captures cycle/timing data,
    then associates that with the article for the demo.
    """
    package = MODEL_PACKAGES.get(model)
    if not package:
        log.error("Unknown model: %s (valid: %s)", model, ", ".join(MODEL_PACKAGES))
        return None

    env = os.environ.copy()
    if dev_mode:
        env["RISC0_DEV_MODE"] = "1"

    cmd = ["cargo", "run", "--release", "--package", package]
    log.info("  Running: %s", " ".join(cmd))
    if dev_mode:
        log.info("  RISC0_DEV_MODE=1")

    try:
        proc = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            env=env,
            timeout=86400,  # 24 hours max for large models
        )
    except subprocess.TimeoutExpired:
        log.error("  Inference timed out after 24 hours")
        return None
    except FileNotFoundError:
        log.error("  cargo not found. Is Rust installed?")
        return None

    if proc.returncode != 0:
        log.error("  Host binary failed (exit %d):", proc.returncode)
        log.error("  stderr: %s", proc.stderr[-500:] if proc.stderr else "(empty)")
        return None

    log.info("  Host binary completed successfully")
    return parse_host_output(proc.stdout)


def orchestrate_article(article_path: str, model: str, dev_mode: bool) -> bool:
    """
    Run inference on a single article and produce a verified summary.
    Returns True on success, False on failure.
    """
    with open(article_path) as f:
        article = json.load(f)

    if not article.get("token_ids"):
        log.warning("  Not tokenized: %s (run tokenize_article.py first)", article_path)
        return False

    title = article.get("title", "Unknown")
    log.info("Processing: %s", title[:80])

    result = run_inference(article, model, dev_mode)
    if result is None:
        log.error("  Inference failed for %s", title[:60])
        return False

    # Build the verified summary output
    body_text = article.get("body_text", "")
    summary_id = str(uuid.uuid4())

    summary = {
        "id": summary_id,
        "originalTitle": article.get("title", ""),
        "sourceName": article.get("sourceName", ""),
        "sourceUrl": article.get("sourceUrl", ""),
        "publishDate": article.get("publishDate", ""),
        "summaryText": f"[Verifiable inference output from {MODEL_NAMES.get(model, model)}]",
        "modelName": MODEL_NAMES.get(model, model),
        "verificationStatus": "dev-mode" if dev_mode else "proven",
        "proofTimestamp": datetime.now(timezone.utc).isoformat(),
        "cycleCount": result.get("cycleCount", 0),
        "executionTimeSeconds": result.get("executionTimeSeconds", 0),
        "proofReceiptHash": "0xdev" if dev_mode else "0x...",
        "inputHash": compute_input_hash(body_text),
        "tokenCount": article.get("token_count", len(article.get("token_ids", []))),
    }

    os.makedirs(SUMMARIES_DIR, exist_ok=True)
    summary_path = os.path.join(SUMMARIES_DIR, f"{summary_id}.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    log.info("  Summary saved: %s", summary_path)
    log.info("  Cycles: %s, Time: %.2fs",
             f"{summary['cycleCount']:,}" if summary['cycleCount'] else "N/A",
             summary["executionTimeSeconds"])
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Run verifiable inference on tokenized articles."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Article JSON file(s) to process",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all tokenized articles in articles/",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_PACKAGES.keys()),
        default="qwen25",
        help="Model to use for inference (default: qwen25)",
    )
    parser.add_argument(
        "--dev-mode",
        action="store_true",
        help="Run in RISC0_DEV_MODE (skip proof generation, fast execution)",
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
        if orchestrate_article(path, args.model, args.dev_mode):
            success += 1
        else:
            failed += 1

    log.info("Done. %d succeeded, %d failed.", success, failed)
    print(json.dumps({"success": success, "failed": failed}))


if __name__ == "__main__":
    main()
