# Running Qwen2.5-1.5B Inside a zkVM: Verifiable Inference at Scale

## Overview

We are running a full forward pass of **Qwen2.5-1.5B** — a 1.54 billion parameter language model — inside RISC Zero's R0VM on a 500-token input. If successful, this will be the largest model ever executed inside a zkVM, producing a cryptographic proof that inference was performed correctly.

**Projected results**: ~7 trillion cycles, ~14.5 hours execution, ~$140 at Boundless proving rates ($0.02/B cycles).

This follows our prior work scaling from TinyStories-656K (6.8M cycles) through SmolLM2-135M (121B cycles), representing a 57x increase in compute over the previous run.

## Why Qwen2.5-1.5B

We chose this model specifically for zkVM feasibility:

| Property | Why it matters |
|---|---|
| **Only 2 KV heads** | KV cache is tiny (27 MB for 500 tokens) vs. models with 8+ KV heads |
| **Tied embeddings** | No separate LM head — saves ~233 MB of weight memory |
| **Standard Llama-style architecture** | Our existing fixed-point Llama code ports directly |
| **1.54B parameters at i8** | Fits in ~1.5 GB, well under R0VM's 3 GB memory limit |
| **MMLU 60.9** | Strong benchmark performance — this is a real, capable model |

The critical constraint is R0VM's 3 GB guest memory. At i8 quantization, 1.5B parameters consume ~1.5 GB. The KV cache for 500 tokens across 28 layers adds only 27 MB thanks to the 2-head KV design. Total memory usage: ~1.5 GB (49% of capacity).

## Weight Streaming Architecture

Our SmolLM2-135M implementation compiled all weights as Rust `const` arrays directly into the guest binary. That worked for 135M parameters (~82 MB), but Qwen2.5's 1.47 GB of weights would take hours to compile as Rust source and produce an enormous ELF binary.

Instead, we use **weight streaming**: the host loads binary weight files from disk and writes them into the guest's input stream via `env::write()`. The guest reads them with `env::read()` at startup, before beginning inference.

```
Host (native)                          Guest (R0VM)
─────────────                          ────────────
Load embed.bin (223 MB)  ──write──>    let embed: Vec<i8> = env::read()
Load layer0.bin (45 MB)  ──write──>    for each layer:
Load layer1.bin (45 MB)  ──write──>      let q_proj: Vec<i8> = env::read()
...                                      let k_proj: Vec<i8> = env::read()
Load layer27.bin (45 MB) ──write──>      ... (12 tensors per layer)
Load norm.bin (6 KB)     ──write──>    let final_norm: Vec<i32> = env::read()
```

This approach has major advantages:
- **Build time**: 47 seconds (vs. potentially hours compiling 1.5 GB of const arrays)
- **Weight loading**: 328ms to stream all weights into the guest
- **Flexibility**: Swap models by changing the weight directory, no recompilation needed

The binary weight format packs each layer as sequential raw bytes: 7 i8 weight matrices, 3 i32 bias vectors, and 2 i32 norm vectors. The Python conversion script (`convert_qwen25.py`) handles the full pipeline from HuggingFace safetensors to binary files.

## Adaptations for Qwen2.5

Qwen2.5 uses a standard Llama-style architecture with a few differences we had to handle:

### Q/K/V Biases

Unlike SmolLM2 (no biases), Qwen2.5 adds bias terms to the Q, K, and V projections (but not O). After each QKV matmul, we add the corresponding bias vector:

```rust
matmul_w8(q_proj, HIDDEN_SIZE, &normed, &mut q, HIDDEN_SIZE);
for i in 0..HIDDEN_SIZE { q[i] += q_bias[i]; }
```

The K projection biases are notably large (values up to 316 in float, or ~81,000 at scale=256), but still well within i32 range.

### Attention Scaling for Head Dim 128

SmolLM2 uses head_dim=64, where dividing by sqrt(64)=8 is a simple `>> 3`. Qwen2.5 uses head_dim=128, where sqrt(128) ~ 11.31. We approximate this with integer arithmetic:

```rust
// SmolLM2: score = dot >> 11  (divides by 256*8)
// Qwen2.5: score = (dot >> 11) * 181 >> 8  (divides by 256*11.31)
scores[t] = (((dot >> 11) * 181) >> 8) as i32;
```

The factor 181/256 ~ 0.707 ~ 8/11.31, correcting from sqrt(64) to sqrt(128).

### RoPE with theta=1,000,000

Qwen2.5 uses a much larger RoPE base frequency (1M vs. SmolLM2's 100K), which extends the model's effective context length. With head_dim=128, we need a 64-entry frequency table instead of SmolLM2's 32 entries. The denominators span from 1 to 805,842:

```rust
let freq_denom: [i64; 64] = [
    1, 1, 2, 2, 2, 3, 4, 5,          // low frequencies rotate fast
    ...
    177828, 220673, 273842, 339821,    // high frequencies barely rotate
    421697, 523299, 649382, 805842,    // at pos=500, angle < 0.16 radians
];
```

### 6:1 GQA Ratio

Qwen2.5 uses an aggressive 6:1 grouping — 12 query heads share only 2 KV heads. This is what makes the KV cache so small and is a key reason the model fits comfortably in R0VM's memory.

## Scaling Trajectory

| Model | Params | Tokens | Cycles | Time | Cost* | MMLU |
|---|---|---|---|---|---|---|
| TinyStories-656K | 656K | 1 | 6.8M | 56ms | <$0.01 | N/A |
| SmolLM2-135M | 135M | 100 | 121B | 909s | $2.42 | 27.5 |
| **Qwen2.5-1.5B** | **1,540M** | **500** | **~7T** | **~14.5h** | **~$140** | **60.9** |

*Cost at Boundless rates ($0.02 per billion cycles)

Each step represents a ~50-60x increase in compute. The cost scaling is steep but the capability jump is dramatic — from a toy model (TinyStories) to a legitimately capable LLM that scores 60.9 on MMLU.

## What This Proves

A successful run demonstrates that **verifiable inference is feasible for real, capable language models**. The key insight is that R0VM's 3 GB memory limit is the binding constraint, not compute. With i8 quantization and weight streaming, models up to ~1.5B parameters fit with room to spare. The compute cost is high (~$140) but finite and will decrease as:

1. **Hardware acceleration**: RISC Zero's GPU provers and specialized hardware are actively improving
2. **Proving optimizations**: Better proof composition, folding, and recursion reduce overhead
3. **Model efficiency**: Smaller, more capable models (e.g., through distillation) reduce cycle counts

The path from here is clear: proving costs need to drop roughly 100x for verifiable inference to be economically practical for production use. That's aggressive but within the range of historical improvement curves for ZK proving systems.

## Technical Details

### Quantization

- **Weight matrices**: i8, scale=64 (range [-2.0, 1.98])
- **Activations**: i32, scale=256 (throughout pipeline)
- **Norms and biases**: i32, scale=256
- **Clipping**: 4 values out of 1.54B (0.000%) — the model quantizes extremely cleanly

### Memory Layout

| Component | Size | Notes |
|---|---|---|
| Embedding table | 223 MB | 151,936 x 1,536 i8 |
| 28 transformer layers | 1,250 MB | 44.6 MB each |
| KV cache | 27 MB | 500 pos x 28 layers x 256 dims x 4 bytes |
| Hidden state scratch | ~1 MB | Reused per token |
| **Total** | **~1,500 MB** | **49% of 3,072 MB capacity** |

### Compute Breakdown (per token, per layer)

| Operation | Multiplies | % of Layer |
|---|---|---|
| Q projection | 1536 x 1536 = 2.4M | 5.0% |
| K projection | 256 x 1536 = 393K | 0.8% |
| V projection | 256 x 1536 = 393K | 0.8% |
| O projection | 1536 x 1536 = 2.4M | 5.0% |
| Gate projection | 8960 x 1536 = 13.8M | 29.4% |
| Up projection | 8960 x 1536 = 13.8M | 29.4% |
| Down projection | 1536 x 8960 = 13.8M | 29.4% |
| Attention (avg) | ~153.6K | 0.3% |
| **Total** | **~46.8M** | |

The MLP dominates at ~88% of compute per layer — a consequence of the large intermediate dimension (8960 = 5.83x hidden).

## Running It

```bash
# Convert weights (downloads Qwen2.5-1.5B from HuggingFace)
python3 convert_qwen25.py

# Build (fast, ~47s — no weights compiled in)
RISC0_DEV_MODE=1 cargo build --release --bin host-qwen25

# Execute (slow — ~14.5 hours projected)
RISC0_DEV_MODE=1 cargo run --release --bin host-qwen25

# With ZK proof generation (even slower)
RISC0_DEV_MODE=1 cargo run --release --bin host-qwen25 -- --prove
```
