#!/usr/bin/env python3
"""
Tokenize text using the Qwen2.5 tokenizer and output token IDs for use in the host.

Usage:
    python3 tokenize_qwen25.py
    python3 tokenize_qwen25.py "Your custom text here"
    python3 tokenize_qwen25.py --file input.txt
"""

import sys
import os

def main():
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("ERROR: transformers not installed. Run: pip install transformers")
        sys.exit(1)

    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model-qwen25")

    # Try local tokenizer first, then download
    if os.path.exists(os.path.join(model_dir, "tokenizer.json")):
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
    else:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

    # Default text: ~500 tokens about computing history
    default_text = """The history of computing has deeply influenced the modern landscape of human civilization. From the earliest days, humans used mechanical computing devices to perform basic arithmetic. The abacus, an ancient counting tool, was used in the 2nd century BC to perform simple operations in commerce. Its widespread adoption was a major step in the development of practical computing. In 1837, Charles Babbage designed his Analytical Engine, a general purpose mechanical computer that could perform any calculation a human could do. The computer was programmable and occupied about 30 meters of floor space.

Of course, the 2nd century BC also saw a step to analog computing, as another major computer was the Antikythera mechanism found on the floor of the 1940s. The Antikythera mechanism used a series of 37 interlocking bronze gears, known as the bronze gear train, to model 109 cycles in four years of solar eclipses. The computer was enormous, about the size of a box the size of a book.

The Antikythera mechanism was followed by the early electronic computers in the 1940s and 1960s. These important developments contributed to the development of computing, but the groundbreaking Antikythera mechanism was a major breakthrough. In 1946, a team of engineers at the University of Pennsylvania, led by J. Presper Eckert and J. William Mauchly Brainerd, led a computer called the ENIAC that was much more powerful.

The ENIAC was followed by the first electronic computer to come in service, the UNIVAC. The UNIVAC was the first commercially available computer and the first computer that was marketable and commercially successful.

In the 1960s and 1970s, personal computers in particular became popular. Among the most notable was the development of the minicomputer and the modern personal computers.

The minicomputer was developed by J. Craig Barrett at the University of Pennsylvania and first became available in 1943. It was a general purpose computer that also used vacuum tubes. The minicomputer was also a commercially available computer but rather a special purpose computer that also used transistors in service.

The modern personal computers, developed by J. William Mauchly Brainerd and John Mauchly engineers, was one of the first computers in particular became popular. It was a commercially available general purpose computer that also used transistors in service. The modern personal computers was followed by the Antikythera mechanism again in"""

    if len(sys.argv) > 1:
        if sys.argv[1] == "--file":
            with open(sys.argv[2]) as f:
                text = f.read()
        else:
            text = " ".join(sys.argv[1:])
    else:
        text = default_text

    tokens = tokenizer.encode(text)
    print(f"Text length: {len(text)} chars")
    print(f"Token count: {len(tokens)}")

    # Truncate or pad to exactly 500
    target = 500
    if len(tokens) > target:
        tokens = tokens[:target]
        print(f"Truncated to {target} tokens")
    elif len(tokens) < target:
        print(f"Warning: only {len(tokens)} tokens, need {target}")

    # Output as Rust Vec literal
    print(f"\n// {len(tokens)}-token input for Qwen2.5-1.5B")
    print(f"let input_tokens: Vec<u32> = vec![")
    for i in range(0, len(tokens), 10):
        chunk = tokens[i:i+10]
        line = "    " + ", ".join(str(t) for t in chunk) + ","
        print(line)
    print("];")

    # Also decode first/last few tokens for verification
    print(f"\nFirst 10 tokens decoded: {tokenizer.decode(tokens[:10])!r}")
    print(f"Last 10 tokens decoded: {tokenizer.decode(tokens[-10:])!r}")


if __name__ == "__main__":
    main()
