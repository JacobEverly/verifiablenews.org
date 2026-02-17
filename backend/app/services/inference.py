"""Background inference runner using threading."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
from datetime import datetime, timezone

from ..config import MODELS, PROJECT_ROOT
from ..storage import summaries_store

log = logging.getLogger(__name__)


def parse_host_output(stdout: str) -> dict:
    """Parse the host binary stdout for metrics."""
    result = {}

    # Output tokens — host-predict mode prints "Token IDs: [...]"
    m = re.search(r"Token IDs:\s+\[([^\]]+)\]", stdout)
    if m:
        result["outputTokens"] = [int(t.strip()) for t in m.group(1).split(",") if t.strip()]

    # Fallback: "Output tokens: [...]" (zkVM mode)
    if "outputTokens" not in result:
        m = re.search(r"Output tokens:\s+\[([^\]]+)\]", stdout)
        if m:
            result["outputTokens"] = [int(t.strip()) for t in m.group(1).split(",") if t.strip()]

    # Total time (host-predict mode): "Total time: 4.922219333s"
    m = re.search(r"Total time:\s+([\d.]+)s", stdout)
    if m:
        result["executionTimeSeconds"] = float(m.group(1))

    # Total cycles (zkVM mode)
    m = re.search(r"Total cycles:\s+([\d,]+)", stdout)
    if m:
        result["cycleCount"] = int(m.group(1).replace(",", ""))

    # Exec time (zkVM mode)
    m = re.search(r"Exec time:\s+(\S+)", stdout)
    if m:
        time_str = m.group(1)
        sec_match = re.match(r"([\d.]+)s$", time_str)
        ms_match = re.match(r"([\d.]+)ms$", time_str)
        if sec_match:
            result["executionTimeSeconds"] = float(sec_match.group(1))
        elif ms_match:
            result["executionTimeSeconds"] = float(ms_match.group(1)) / 1000.0

    # Segments (zkVM mode)
    m = re.search(r"Segments:\s+(\d+)", stdout)
    if m:
        result["segments"] = int(m.group(1))

    return result


def decode_tokens(token_ids: list[int]) -> str:
    """Decode token IDs back to text using Qwen tokenizer."""
    try:
        from transformers import AutoTokenizer

        # Try local model dirs first (qwen05 then qwen25)
        for name in ("model-qwen05", "model-qwen25"):
            model_dir = os.path.join(PROJECT_ROOT, name)
            if os.path.exists(os.path.join(model_dir, "tokenizer.json")):
                tokenizer = AutoTokenizer.from_pretrained(model_dir)
                return tokenizer.decode(token_ids, skip_special_tokens=True)

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    except Exception as e:
        log.error("Failed to decode tokens: %s", e)
        return f"[{len(token_ids)} tokens generated but decoding failed]"


def run_inference_background(
    summary_id: str,
    article_id: str,
    input_tokens: list[int],
    body_text: str,
    model_key: str,
    dev_mode: bool,
    output_tokens: int = 100,
):
    """Run inference in a background thread. Updates summary status in storage."""
    thread = threading.Thread(
        target=_inference_worker,
        args=(summary_id, article_id, input_tokens, body_text, model_key, dev_mode, output_tokens),
        daemon=True,
    )
    thread.start()


def _inference_worker(
    summary_id: str,
    article_id: str,
    input_tokens: list[int],
    body_text: str,
    model_key: str,
    dev_mode: bool,
    output_tokens: int,
):
    """Worker function that runs in a background thread."""
    try:
        # Mark as running
        summaries_store.update(summary_id, {"status": "running"})

        model_info = MODELS.get(model_key)
        if not model_info:
            raise ValueError(f"Unknown model: {model_key}")

        # Write input tokens to a temp JSON file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, prefix="tokens_"
        ) as tf:
            json.dump(input_tokens, tf)
            tokens_file = tf.name

        try:
            env = os.environ.copy()
            if dev_mode:
                env["RISC0_DEV_MODE"] = "1"

            cmd = [
                "cargo", "run", "--release",
                "--package", model_info["package"],
                "--", "--input-file", tokens_file,
                "--output-tokens", str(output_tokens),
            ]

            # In dev mode, use --host-predict for fast native inference (~5s)
            # instead of full zkVM execution (hours)
            if dev_mode:
                cmd.append("--host-predict")

            log.info("Running inference: %s (dev_mode=%s)", " ".join(cmd), dev_mode)

            proc = subprocess.run(
                cmd,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                env=env,
                timeout=86400,
            )
        finally:
            os.unlink(tokens_file)

        if proc.returncode != 0:
            error_msg = proc.stderr[-500:] if proc.stderr else "Unknown error"
            log.error("Inference failed (exit %d): %s", proc.returncode, error_msg)
            summaries_store.update(summary_id, {
                "status": "failed",
                "error": error_msg,
                "completedAt": datetime.now(timezone.utc).isoformat(),
            })
            return

        parsed = parse_host_output(proc.stdout)
        log.info("Inference completed: %s", parsed)

        # Decode output tokens to text
        output_token_ids = parsed.get("outputTokens", [])
        summary_text = decode_tokens(output_token_ids) if output_token_ids else "[No output generated]"

        input_hash = hashlib.sha256(body_text.encode("utf-8")).hexdigest()

        proof = {
            "cycleCount": parsed.get("cycleCount", 0),
            "executionTimeSeconds": parsed.get("executionTimeSeconds", 0),
            "segments": parsed.get("segments", 0),
            "receiptHash": "0xdev" if dev_mode else f"0x{hashlib.sha256(proc.stdout.encode()).hexdigest()[:16]}",
            "inputHash": input_hash,
            "imageId": "qwen05-inference",
            "journalHash": f"0x{hashlib.sha256(json.dumps(output_token_ids).encode()).hexdigest()[:16]}",
            "devMode": dev_mode,
        }

        summaries_store.update(summary_id, {
            "status": "completed",
            "summaryText": summary_text,
            "proof": proof,
            "completedAt": datetime.now(timezone.utc).isoformat(),
        })

    except Exception as e:
        log.exception("Inference worker error for summary %s", summary_id)
        summaries_store.update(summary_id, {
            "status": "failed",
            "error": str(e),
            "completedAt": datetime.now(timezone.utc).isoformat(),
        })
