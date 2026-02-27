# Llama-Guard-3-1B Verifiable Inference — Summary

## Model
- **Llama-Guard-3-1B**: Content safety classifier (safe/unsafe + category)
- 16 layers, 2048 hidden dim, 32/8 GQA heads, 8192 intermediate, 128256 vocab
- W8A32 quantization (i8 layer weights, i16 embed/lm_head)
- Binary weights: 1.93 GB total

## Results

### Instruction / Cycle Counts

| Backend | Instructions/Cycles | Execution Time | Reduction vs R0VM |
|---|---|---|---|
| R0VM (Freivalds-optimized) | 79.7B cycles | 912s (15.2 min) | 1.0x |
| OpenVM v1.5.0 (baseline) | 37.58B instructions | 119s | 2.1x |
| OpenVM + Powdr APCs (PGO, 100) | 7.04B instructions | 139s | 11.3x |
| OpenVM + Powdr APCs (all 736) | 6.95B instructions | 135s | 11.5x |

### Autoprecompile Scaling (PGO instruction mode)

| APCs | Instructions | Speedup vs OpenVM Baseline |
|---|---|---|
| 0 (baseline) | 37.58B | 1.00x |
| 10 | 12.20B | 3.08x |
| 50 | 7.61B | 4.94x |
| 100 | 7.04B | 5.34x |
| 736 (all executed) | 6.95B | 5.41x |

### Without PGO (random block selection)

| APCs | Instructions | Speedup vs Baseline |
|---|---|---|
| 100 (PGO none) | 28.82B | 1.30x |
| 1867 (PGO none, all blocks) | 6.95B | 5.41x |

## Key Findings

1. **5.4x instruction reduction** with Powdr autoprecompiles on OpenVM.
2. **11.3x fewer cycles/instructions vs R0VM** when combining OpenVM + APCs.
3. **PGO profiling is critical** — 100 APCs with PGO (5.34x) matches 1,867 APCs without PGO (5.41x). Without PGO, 100 random APCs only achieves 1.3x.
4. **Diminishing returns after ~100 APCs** — going from 100 to 736 only gains 0.07x more.
5. **Simulation time is flat** — APC instructions are more complex to simulate, so wall-clock execution time doesn't improve (~135s vs 119s baseline). The real benefit is in proving, where fewer trace rows translates directly to faster proof generation.
6. **Correct across all configurations** — all runs produce identical output: "unsafe\nS4" (tokens: 39257, 198, 50, 19, 128009).

## What Are Autoprecompiles (APCs)?

APCs analyze the compiled RISC-V guest binary, identify hot basic blocks (straight-line instruction sequences), and synthesize optimized circuits (AIRs) that execute each block in a single trace row instead of one row per instruction. The trace rows are wider (more columns) but far fewer. No guest code changes needed.

The pipeline:
1. Profile execution to find hot basic blocks and their frequencies
2. Rank blocks by impact (frequency × instruction count)
3. Synthesize a custom circuit for each selected block
4. Patch the OpenVM executable to redirect those blocks to the APC circuits

The output is still a standard OpenVM program — any OpenVM-compatible prover (including GPU provers) can prove it.

## Technical Details

### Architecture
- **Guest**: `openvm-llama-guard/guest/` — Llama-Guard inference in OpenVM (identical math to R0VM version)
- **Host**: `openvm-llama-guard/host/` — pre-embeds tokens, streams weights, builds+runs guest via OpenVM SDK v1.5.0
- **Powdr integration**: Guest ported to powdr's OpenVM fork (v1.4.2-powdr-rc.2) at `powdr/openvm/guest-llama-guard/`

### Optimizations Applied (in guest math)
- Batched Freivalds verification (mod 2^31-1, 2 reps, ~2^-62 soundness)
- Lazy Freivalds accumulation (split pos/neg i8 weights, accumulate in u64)
- i8 layer weights (halves per-layer I/O)
- Buffer reuse (pre-allocate all working buffers)
- xr caching (shared inputs across Q/K/V and gate/up projections)
- Hash u64 words (FNV-1a processes i64 hints as u64, 8x fewer iterations)

### OpenVM-Specific
- `heap-embedded-alloc` feature required (default bump allocator OOMs at 1.5 GB)
- 32-byte public values limit (pack as: input_len, n_out, fnv_hash, output tokens)
- Weight streaming via `read_vec()` / `stdin.write_bytes()` (one write = one read)

### Powdr Integration Challenges Solved
- **OOM during profiling**: Original profiler stored every PC in a Vec (~300 GB for 37B instructions). Built memory-efficient counts-only mode using HashMap (~10 GB).
- **Process isolation**: Split pipeline into 3 CLI commands (profile → compile-from-profile → run-compiled) so each memory-heavy phase runs in its own process.
- **StdIn serialization**: Built dump/load mechanism (DUMP_STDIN env var in host, STDIN_FILE in powdr CLI) to pass 1.28 GB of model weights and hints between processes.
- **BabyBear Montgomery form**: StdIn field elements stored in Montgomery form internally. Must use `as_canonical_u32()` from PrimeField32 trait, not raw transmute.

## File Locations

| Path | Description |
|---|---|
| `openvm-llama-guard/guest/` | OpenVM guest (v1.5.0) |
| `openvm-llama-guard/host/` | OpenVM host with DUMP_STDIN support |
| `~/Projects/powdr/openvm/guest-llama-guard/` | Guest ported to powdr's OpenVM fork |
| `~/Projects/powdr/cli-openvm/src/main.rs` | Powdr CLI with profile/compile/run-compiled commands |
| `~/Projects/powdr/autoprecompiles/src/execution_profile.rs` | Memory-efficient PGO profiling |
