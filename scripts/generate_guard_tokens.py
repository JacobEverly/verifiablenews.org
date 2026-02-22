#!/usr/bin/env python3
"""Generate restricted vocabulary token list for Llama-Guard-3-1B.

Llama-Guard outputs are extremely constrained:
- "safe" or "unsafe"
- Newline character
- "S" followed by digits (category numbers like S1, S2, ..., S14)
- Comma separator
- EOS tokens

Writes binary file: [count: u32][token_ids: u32 * count]
"""
import struct
import json
import os
import sys


def tokenize_with_local(tokenizer_path, text):
    """Tokenize text using local tokenizer.json (tiktoken BPE format)."""
    with open(tokenizer_path) as f:
        tok_data = json.load(f)

    # Build vocab from tokenizer.json
    vocab = {}
    if "model" in tok_data and "vocab" in tok_data["model"]:
        vocab = tok_data["model"]["vocab"]
    elif "vocab" in tok_data:
        vocab = tok_data["vocab"]

    # For single-token lookups, check the vocab directly
    # Return token ID if the text is a single vocab entry
    if text in vocab:
        return [vocab[text]]

    # Try with BPE encoding prefix (Llama3 uses byte-level BPE)
    # For single characters and short strings, they're usually single tokens
    return None


def main():
    token_set = set()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    tokenizer_path = os.path.join(project_dir, "model-llama-guard", "tokenizer.json")

    # Try loading local tokenizer.json for accurate token IDs
    if os.path.exists(tokenizer_path):
        print(f"Using local tokenizer: {tokenizer_path}")
        with open(tokenizer_path) as f:
            tok_data = json.load(f)

        vocab = {}
        if "model" in tok_data and "vocab" in tok_data["model"]:
            vocab = tok_data["model"]["vocab"]

        # Also try using transformers with local path
        try:
            from transformers import PreTrainedTokenizerFast
            tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)

            for word in ["safe", "unsafe"]:
                ids = tokenizer.encode(word, add_special_tokens=False)
                token_set.update(ids)

            for s in ["\n", "S", ","]:
                ids = tokenizer.encode(s, add_special_tokens=False)
                token_set.update(ids)

            for d in range(15):
                ids = tokenizer.encode(str(d), add_special_tokens=False)
                token_set.update(ids)
                ids = tokenizer.encode(f"S{d}", add_special_tokens=False)
                token_set.update(ids)

            # EOS tokens
            token_set.add(128009)  # <|eot_id|>
            token_set.add(128001)  # <|end_of_text|>

            print(f"Using transformers with local tokenizer: found {len(token_set)} tokens")
            for tid in sorted(token_set):
                decoded = tokenizer.decode([tid])
                print(f"  {tid}: {repr(decoded)}")

        except (ImportError, Exception) as e:
            print(f"Transformers not available ({e}), scanning vocab directly")

            # Direct vocab lookup for known output strings
            search_strings = [
                "safe", "unsafe", "un",
                "\n", "S", ",",
                "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            ]
            for s in search_strings:
                if s in vocab:
                    token_set.add(vocab[s])
                    print(f"  Found '{repr(s)}' -> {vocab[s]}")

            # Also search for byte-encoded versions (Llama3 BPE uses byte fallback)
            # In Llama3 tokenizer, single bytes are encoded as special tokens
            for s in search_strings:
                # Try with leading space (BPE convention)
                spaced = f" {s}" if len(s) == 1 else s
                if spaced in vocab:
                    token_set.add(vocab[spaced])

            # EOS tokens
            token_set.add(128009)  # <|eot_id|>
            token_set.add(128001)  # <|end_of_text|>

            print(f"Found {len(token_set)} tokens via vocab scan")

    else:
        print(f"No local tokenizer found at {tokenizer_path}")
        print("Using hardcoded token IDs (may be inaccurate)")

        # Hardcoded token IDs for Llama-3.1 tokenizer
        token_set.add(19193)   # "safe"
        token_set.add(39257)   # "unsafe"
        token_set.add(198)     # "\n"
        token_set.add(50)      # "S"
        for d in range(10):
            token_set.add(15 + d)  # digits 0-9 (approximate)
        token_set.add(11)      # ","
        token_set.add(128009)  # <|eot_id|>
        token_set.add(128001)  # <|end_of_text|>

    # Write binary file
    output_dir = os.path.join(project_dir, "model-llama-guard", "weights")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "guard_tokens.bin")

    tokens = sorted(token_set)
    with open(output_path, "wb") as f:
        f.write(struct.pack("<I", len(tokens)))
        for tid in tokens:
            f.write(struct.pack("<I", tid))

    print(f"\nWrote {len(tokens)} tokens to {output_path}")
    print(f"File size: {os.path.getsize(output_path)} bytes")
    print(f"Token IDs: {tokens}")


if __name__ == "__main__":
    main()
