# Qwen3.5-27B OpenVM Plan Snapshot

This file is the repo-local snapshot of the current Qwen3.5-27B execution plan.

The canonical planning document is:

- [qwen27b-openvm-plan.md](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/projects/verifiable-inference/qwen27b-openvm-plan.md)

That file is outside this git repo, so it cannot be committed here directly.

## Goal

Run a realistic Qwen3.5-27B classification workload in OpenVM and record a metered execution trace.

For v1, the target workload is:

- single article prompt
- prediction-market style classification
- prefill-only restricted-logit output
- `YES / NO / UNKNOWN` verdict set
- trace-only benchmarking, not proof generation

## Current Status

Implemented in this repo:

- architecture and tokenizer truth pass
- deterministic prompt builder
- prompt tokenization
- exact tensor and memory inventory
- local checkpoint conversion script
- restricted-logit reference classifier
- reference-activation extractor
- grounded cost estimator
- fresh measured OpenVM Llama-Guard anchor run

Not implemented yet:

- full Qwen3.5 host parity path
- Qwen3.5 DeltaNet guest path
- full-model Qwen3.5 OpenVM metered execution trace

## Fastest Honest Path

1. Finish obtaining the required Qwen3.5 checkpoint shards.
2. Convert streamed layer weights with `scripts/convert_qwen27b_openvm.py`.
3. Validate parity against extracted reference activations.
4. Run a real Qwen OpenVM metered trace.
5. Replace the current cost estimate with real trace numbers.

## Current Cost Estimate

For the current sample article prompt (`204` tokens):

- preferred estimate: `~707.8B` instructions, about `$3.54` at `$0.005 / B`
- broader band: `~717.2B` to `~939.6B` instructions

The current estimate details live in:

- [COST_ESTIMATE.md](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/openvm-qwen27b/COST_ESTIMATE.md)

## Accomplishments Snapshot

The running summary of completed work lives in:

- [SUMMARY.md](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/openvm-qwen27b/SUMMARY.md)
