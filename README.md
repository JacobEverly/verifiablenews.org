# Verifiable Inference

Cryptographically provable AI inference using [Boundless](https://boundless.xyz). Run real language models inside a zero-knowledge virtual machine and generate STARK proofs that the inference was executed correctly -- no trust required.

**Live demo:** [website-five-eta-46.vercel.app](https://website-five-eta-46.vercel.app)

## What This Is

This project runs real transformer language models inside a RISC-V zero-knowledge VM (zkVM). Every operation -- every matmul, every attention head, every token prediction -- is recorded into a cryptographic execution trace. From that trace, a STARK proof is generated that anyone can verify in milliseconds.

The proof guarantees three things:
1. **Model identity** -- the specific model claimed is the one that actually ran
2. **Input integrity** -- the input text matches the hash committed in the proof
3. **Output integrity** -- the output is exactly what the model produced, unmodified

Nobody -- not even the operator -- can alter the output after the fact without invalidating the proof.

## Demo: Verifiable AI News

The `website/` directory contains a live demo that summarizes news articles using Qwen2.5-0.5B running inside the zkVM. Each summary comes with a cryptographic proof that the claimed model processed the claimed article and produced the displayed output. The website is built with Next.js and deployed to Vercel.

## Benchmarks

| Model | Params | Input | Output | Cycles | Exec Time | Est. Cost |
|-------|--------|-------|--------|--------|-----------|-----------|
| TinyStories-656K | 656K | 1 | 1 | 6.8M | 56ms | <$0.01 |
| SmolLM2-135M | 135M | 100 | 1 | 121B | ~909s | $2.42 |
| SmolLM2-135M (Freivalds) | 135M | 100 | 1 | 26.9B | ~277s | $0.54 |
| **Qwen2.5-0.5B (fully optimized)** | **494M** | **240** | **100** | **146.8B** | **~22 min** | **$2.94** |
| **Llama-Guard-3-1B** (safety classifier) | **1,000M** | **211** | **2** | **79.7B** | **~15 min** | **$1.59** |
| Qwen2.5-1.5B | 1.54B | 500 | -- | ~7-8T | ~14-17h | ~$140 |

Cost estimates assume Boundless proving at $0.02 per billion cycles.

## How It Works

```
HOST (x86/ARM)
  1. Load model weights from .bin files
  2. Run native forward pass to generate Freivalds hints
  3. Stream weights + hints into zkVM environment
  4. Execute guest program inside R0VM
  5. Generate STARK proof from execution trace
          |
          | env::read()
          v
GUEST (riscv32im, inside zkVM)
  1. Read input tokens, weights, and Freivalds hints
  2. Verify all matmuls via Freivalds algorithm
  3. Run full transformer forward pass (24-30 layers)
  4. Predict output tokens via verified argmax chain
  5. Commit (input_hash, output_tokens, model_id) to journal
          |
          v
VERIFIER (anyone)
  Verify the STARK proof in milliseconds.
  The receipt proves exactly what model ran, on what input,
  and what output was produced.
```

## Project Structure

```
verifiable-inference/
├── website/                       # Next.js frontend (Vercel demo)
│   ├── src/app/                   #   Pages: homepage, article detail, about
│   ├── src/components/            #   ArticleCard, ProofPanel, ProofBadge, etc.
│   ├── src/lib/data.ts            #   Static data access layer
│   └── data/articles.json         #   Pre-generated verified summaries
│
├── backend/                       # FastAPI backend for article ingestion
│   ├── app/routers/               #   API routes: articles, summaries, feeds
│   ├── app/services/              #   Inference orchestration, pipeline
│   └── data/                      #   Article + summary storage (JSON)
│
├── host-qwen05-freivalds/         # Qwen2.5-0.5B host (Freivalds-optimized)
│   └── src/main.rs                #   Native forward pass + hint generation
├── host-qwen05/                   # Qwen2.5-0.5B host (baseline)
├── host-freivalds/                # SmolLM2-135M host (Freivalds-optimized)
├── host-qwen25/                   # Qwen2.5-1.5B host (weight streaming)
├── host/                          # SmolLM2-135M host (baseline)
│
├── methods/
│   ├── guest-qwen05-freivalds/    # Qwen2.5-0.5B guest (Freivalds verification)
│   │   └── src/main.rs            #   24-layer Qwen2 forward pass, Freivalds-verified
│   ├── guest-qwen05/              # Qwen2.5-0.5B guest (baseline)
│   ├── guest-freivalds/           # SmolLM2-135M guest (Freivalds verification)
│   ├── guest-qwen25/              # Qwen2.5-1.5B guest (weight streaming)
│   ├── guest/                     # SmolLM2-135M guest (baseline)
│   └── build.rs                   #   risc0_build::embed_methods()
│
├── model-qwen05/                  # Qwen2.5-0.5B tokenizer + config
├── pipeline/                      # Article tokenization scripts
├── convert_qwen05.py              # Qwen2.5-0.5B weight conversion
├── convert_qwen05_i32.py          # Qwen2.5-0.5B i32 weight conversion
└── Cargo.toml                     # Workspace root
```

## Technical Details

### Integer Arithmetic

The zkVM target is `riscv32im` -- integer and multiply instructions only, no hardware floating point. All models use **W8A32 quantization**: i8 weights (scale=64) with i32 activations (scale=256). Every operation (matmul, RMS norm, RoPE, softmax, SiLU, attention) is implemented in pure integer math. Accumulation uses i64 to prevent overflow in large matmuls.

### Freivalds Optimization

Matrix multiplication dominates zkVM cycle counts. The Freivalds optimization replaces direct computation with probabilistic verification:

1. The **host** runs a native forward pass and produces pre-truncation i64 matmul results as "hints"
2. The **guest** verifies each hint: instead of computing `Y = W * X`, it checks `W * (X * r) == Y * r (mod p)` for a random vector `r`
3. Uses Mersenne prime `p = 2^31 - 1` for fast modular reduction
4. Random vectors derived via Fiat-Shamir (FNV-1a hash of all hint data)
5. Soundness error ~2^-31 per matmul

For Qwen2.5-0.5B (240 input + 100 output tokens), the full optimized pipeline (Freivalds verification, W8A32 quantization, expert vocab argmax) runs in **146.8B cycles** -- a **~2.4x speedup** over naive execution.

### Weight Streaming

Models under ~200MB can compile weights directly into the guest binary. For larger models, weights are streamed from host to guest via `env::read()`, loaded layer-by-layer as needed.

## Prerequisites

- [Rust](https://rustup.rs/) (stable toolchain)
- [RISC Zero toolchain](https://dev.risczero.com/api/zkvm/install) (`cargo install cargo-risczero && cargo risczero install`)
- Python 3.8+ with `torch` and `safetensors` (for weight conversion)
- Node.js 18+ (for the website)

## Quick Start

### Run the Demo Website Locally

```bash
cd website
npm install
npm run dev
# Visit http://localhost:3000
```

### Run Qwen2.5-0.5B Inference

```bash
# Convert weights from safetensors to binary format
pip install torch safetensors
python convert_qwen05.py

# Run in dev mode (fast, skips proof generation)
RISC0_DEV_MODE=1 cargo run --release --bin host-qwen05-freivalds

# Generate a real STARK proof
cargo run --release --bin host-qwen05-freivalds -- --prove
```

### Run the Backend

```bash
cd backend
pip install -r requirements.txt
python run.py
# API available at http://localhost:8000
```

## License

Apache-2.0. See [LICENSE](LICENSE).
