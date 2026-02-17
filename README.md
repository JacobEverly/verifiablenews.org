# Verifiable Inference

Zero-knowledge provable LLM inference using [RISC Zero](https://risczero.com). Run real language models inside the RISC Zero zkVM and generate cryptographic proofs that the inference was executed correctly -- no trust required.

This project demonstrates running **SmolLM2-135M** and **Qwen2.5-1.5B** inside the zkVM with full transformer forward passes, producing STARK proofs that attest to correct execution. All arithmetic uses integer fixed-point (no floating point), and all computation happens inside the zkVM's riscv32im guest environment.

## Results

| Model | Params | Tokens | Cycles | Exec Time | Est. Cost |
|-------|--------|--------|--------|-----------|-----------|
| TinyStories-656K | 656K | 1 | 6.8M | 56ms | $0.0005-0.0009 |
| SmolLM2-135M | 135M | 100 | 121B | ~909s | $8.50-15.70 |
| SmolLM2-135M (Freivalds) | 135M | 100 | 26.9B | ~277s | $1.89-3.49 |
| Qwen2.5-1.5B | 1.54B | 500 | ~7-8T | ~14-17h | $487-904 |

Cost estimates assume Boundless proving at $0.07-0.13 per billion cycles.

## How It Works

```
┌──────────────────────────────────────────────────────────┐
│                       HOST (x86/ARM)                      │
│  1. Load model weights from .bin files                    │
│  2. Serialize tokens + weights into zkVM environment      │
│  3. Execute guest program inside R0VM                     │
│  4. (Optional) Generate STARK proof via prover            │
└────────────────────────┬─────────────────────────────────┘
                         │ env::read()
┌────────────────────────▼─────────────────────────────────┐
│                     GUEST (riscv32im)                      │
│  1. Read input tokens and model weights                   │
│  2. Run full transformer forward pass (all layers)        │
│  3. Predict next token via argmax over logits             │
│  4. Commit (input_tokens, output_token) to journal        │
└──────────────────────────────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│                     VERIFIER (anyone)                      │
│  Receipt proves: "SmolLM2-135M on these inputs produced   │
│  this output token, and no computation was tampered with" │
└──────────────────────────────────────────────────────────┘
```

The guest program runs inside the zkVM -- a RISC-V virtual machine that records every instruction into a cryptographic execution trace. The host can then generate a STARK proof from this trace. Anyone with the proof (receipt) can verify that the computation was done correctly without re-executing it.

## Architecture

All models use **W8A32 quantization**: i8 weights (scale=64) with i32 activations (scale=256). Matmul accumulates in i64, then right-shifts by 6 (the weight scale). No floating-point operations exist anywhere in the guest code -- the riscv32im ISA has no FPU.

Key components:
- **RMS Norm**: Integer square root via Newton's method, normalized at ACT_SCALE=256
- **RoPE**: Integer cos/sin via Taylor series with quadrant reduction, precomputed frequency denominators
- **Attention**: Causal self-attention with GQA, integer softmax via lookup-table exp approximation
- **MLP**: SiLU activation with piecewise linear sigmoid approximation
- **Logits**: Tied embeddings, argmax over full vocab

### Freivalds Optimization (4.5x speedup)

For SmolLM2-135M, we implemented **batched Freivalds verification** that replaces direct matmul computation with probabilistic verification:

1. The **host** runs a native forward pass (~773ms) and produces pre-truncation i64 matmul results as "hints"
2. The **guest** verifies each hint using Freivalds' algorithm: instead of computing `Y = W * X`, it checks `W * (X * r) == Y * r (mod p)` for random vector `r`
3. Uses Mersenne prime `p = 2^31 - 1` for fast modular reduction
4. Fiat-Shamir: random vectors derived from FNV-1a hash of all hint data (host commits before execution)
5. 2 repetitions per matmul give ~2^-62 soundness (probability of accepting a wrong result)

This reduces cycles from 121B to 26.9B for 100 tokens -- a **4.5x overall speedup**. The verification itself accounts for 64% of remaining cycles; non-matmul operations (attention, norms, etc.) are now 36%.

### Weight Streaming (for large models)

Models under ~200MB can compile weights directly into the guest binary via `include!()` (used by SmolLM2-135M). For larger models like Qwen2.5-1.5B (1.47GB weights), we stream weights from host to guest via `env::read()`:

- Host loads binary `.bin` weight files and writes them into the executor environment
- Guest reads weights layer-by-layer as needed
- Build time drops from minutes (for compiled-in) to ~47 seconds
- Weight loading adds ~328ms overhead

## Directory Structure

```
verifiable-inference/
├── host/                      # SmolLM2-135M baseline host
│   └── src/main.rs            #   Loads tokens, runs executor, optional proving
├── host-freivalds/            # SmolLM2-135M Freivalds-optimized host
│   └── src/main.rs            #   Runs native forward pass for hints, then executor
├── host-qwen25/               # Qwen2.5-1.5B host with weight streaming
│   └── src/main.rs            #   Loads .bin weight files, streams to guest
├── methods/
│   ├── guest/                 # SmolLM2-135M baseline guest
│   │   └── src/
│   │       ├── main.rs        #   Full 30-layer Llama forward pass in guest
│   │       └── weights/       #   Generated .rs files with compiled-in weights (gitignored)
│   │           └── mod.rs     #   Weight constants and module declarations
│   ├── guest-freivalds/       # SmolLM2-135M Freivalds-optimized guest
│   │   └── src/
│   │       ├── main.rs        #   Freivalds verification + forward pass
│   │       └── weights/       #   Same compiled-in weights as baseline
│   ├── guest-qwen25/          # Qwen2.5-1.5B guest with weight streaming
│   │   └── src/main.rs        #   28-layer Qwen2 forward pass, reads weights via env::read()
│   ├── build.rs               #   risc0_build::embed_methods()
│   └── Cargo.toml             #   Declares all three guest methods
├── convert_weights.py         # TinyStories: safetensors → .rs constants
├── convert_smollm2.py         # SmolLM2: safetensors → .rs + .bin files
├── convert_qwen25.py          # Qwen2.5: safetensors → .bin files
├── extract_weights.py         # Weight extraction utilities
├── tokenize_qwen25.py         # Tokenize input text for Qwen2.5
├── pipeline/                  # News verification demo pipeline
│   ├── fetch_news.py          #   Fetch articles from news APIs
│   ├── extract_article.py     #   Extract article text
│   ├── tokenize_article.py    #   Tokenize for model input
│   └── orchestrate.py         #   End-to-end pipeline orchestration
├── website/                   # Next.js frontend for verified summaries
├── model/                     # TinyStories model config + safetensors
├── model-smollm2/             # SmolLM2 config + safetensors + weights-bin/
├── model-qwen25/              # Qwen2.5 config + safetensors + weights/
├── Cargo.toml                 # Workspace: host, host-qwen25, host-freivalds, methods
├── WRITEUP.md                 # Detailed technical writeup (SmolLM2)
└── WRITEUP-QWEN25.md          # Technical writeup (Qwen2.5)
```

## Prerequisites

- [Rust](https://rustup.rs/) (stable toolchain, installed automatically via `rust-toolchain.toml`)
- [RISC Zero toolchain](https://dev.risczero.com/api/zkvm/install) (`cargo install cargo-risczero` then `cargo risczero install`)
- Python 3.8+ with `torch` and `safetensors` (for weight conversion only)

## Quick Start

### SmolLM2-135M (Baseline)

First, convert weights from safetensors to compiled-in Rust constants:

```bash
# Install Python deps
pip install torch safetensors

# Convert SmolLM2 weights → .rs files (compiled into guest binary)
python convert_smollm2.py

# Run inference in dev mode (skips proof generation)
RISC0_DEV_MODE=1 cargo run --release --bin host -- --tokens 100

# Run with fewer tokens for faster iteration
RISC0_DEV_MODE=1 cargo run --release --bin host -- --tokens 3
```

### SmolLM2-135M (Freivalds-Optimized)

The Freivalds variant also needs binary `.bin` weight files for the host's native forward pass:

```bash
# Convert weights (generates both .rs and .bin files)
python convert_smollm2.py

# Run Freivalds-optimized inference
RISC0_DEV_MODE=1 cargo run --release --bin host-freivalds -- --tokens 100

# The host will:
# 1. Load .bin weights for native forward pass
# 2. Generate pre-truncation i64 hints (~773ms)
# 3. Run Freivalds-verified inference in R0VM (~277s for 100 tokens)
```

### Qwen2.5-1.5B (Weight Streaming)

```bash
# Convert Qwen2.5 weights → .bin files (1.47 GB total)
python convert_qwen25.py

# Run (500 tokens, ~14-17 hours execution)
RISC0_DEV_MODE=1 cargo run --release --bin host-qwen25
```

### Generating a ZK Proof

Add `--prove` to any host binary to generate and verify a STARK proof:

```bash
# Generate proof for SmolLM2-135M (3 tokens, manageable proof time)
cargo run --release --bin host -- --tokens 3 --prove

# Generate proof for Freivalds-optimized
cargo run --release --bin host-freivalds -- --tokens 3 --prove
```

The proof (receipt) cryptographically attests that the specified model was executed correctly on the given inputs and produced the committed output token.

### Profiling

```bash
# Generate pprof flame graph
RISC0_PPROF_OUT=./profile.pb RISC0_DEV_MODE=1 cargo run --release --bin host -- --tokens 3

# View in browser
go tool pprof -http=:8080 profile.pb
```

Both host binaries print detailed cycle-count breakdowns (embedding, per-layer, final norm, logits, and Freivalds verification time).

## Weight Conversion

The weight conversion scripts transform HuggingFace safetensors into integer-quantized formats:

| Script | Input | Output | Quantization |
|--------|-------|--------|-------------|
| `convert_weights.py` | TinyStories safetensors | `.rs` constants | i8 (scale=64) |
| `convert_smollm2.py` | SmolLM2 safetensors | `.rs` constants + `.bin` files | i8 weights, i32 norms (scale=64/256) |
| `convert_qwen25.py` | Qwen2.5 safetensors | `.bin` files only | i8 weights, i32 norms/biases (scale=64/256) |

Binary `.bin` file layout per layer: `[q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|norms|biases]` packed sequentially.

## Key Design Decisions

**Why integer arithmetic?** The R0VM target is `riscv32im` -- integer and multiply instructions only, no hardware floating point. All values are encoded at fixed-point scales (weights at 64, activations at 256). This means every operation (matmul, norm, RoPE, softmax, SiLU) is reimplemented in integer math.

**Why W8A32?** 8-bit weights minimize memory footprint (critical in the zkVM's 3GB guest memory). 32-bit activations preserve enough precision across 28-30 transformer layers. Accumulation uses i64 to prevent overflow in large matmuls.

**Why Freivalds instead of direct computation?** Matrix multiplication dominates zkVM cycle counts. Freivalds replaces `O(T * rows * cols)` direct computation with `O(rows * cols + T * (rows + cols))` verification. For 100 tokens through SmolLM2's 30 layers with 7 matmuls each, this is a massive reduction.

**Why weight streaming?** Qwen2.5-1.5B has 1.47GB of quantized weights -- too large to compile into a guest binary. Weight streaming via `env::read()` lets the host feed weights to the guest on demand without exceeding memory or binary size limits.

## License

Apache-2.0. See [LICENSE](LICENSE).
