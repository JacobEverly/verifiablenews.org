# Qwen3.5-27B OpenVM Trace Work Summary

## Completed

- Added a real architecture truth pass:
  - `scripts/qwen_truth_pass.py`
  - validates the shipped config and tokenizer behavior
  - confirms the 64-layer split is `16 full_attention / 48 linear_attention`
- Added verdict-label tooling:
  - `scripts/generate_qwen_verdict_tokens.py`
  - default verdict set is `YES / NO / UNKNOWN`
- Added deterministic prompt construction for the prediction-market demo:
  - `scripts/build_prediction_market_prompt.py`
  - example input lives in `openvm-qwen27b/examples/prediction-market-input.json`
- Added prompt tokenization for downstream host / OpenVM tooling:
  - `scripts/tokenize_qwen_prompt.py`
- Added an explicit Qwen27B layer inventory:
  - `scripts/qwen27b_inventory.py`
  - computes exact per-tensor shapes and i8-streaming footprints for both layer types
- Added a cost estimator anchored to the measured OpenVM Llama-Guard baseline:
  - `scripts/qwen27b_cost_estimate.py`
  - reports both optimistic weight-only and preferred streamed-byte estimates
- Added the local-checkpoint conversion path:
  - `scripts/convert_qwen27b_openvm.py`
  - writes streamed per-layer binaries, `norm.bin`, restricted `lm_head` rows, and a manifest
- Added the plain Hugging Face restricted-logit reference runner:
  - `scripts/run_qwen27b_restricted_classifier.py`
  - this is the baseline classifier for the article prompt before the zkVM path
- Added reference-activation extraction for the parity milestone:
  - `scripts/extract_qwen27b_reference_activations.py`
  - writes exact layer input/output tensors for one chosen layer

## What Is Now Concrete

- The model format is no longer vague. The repo now has:
  - exact full-attention tensor inventory
  - exact linear-attention / DeltaNet tensor inventory
  - exact restricted-output-head extraction path
  - exact prompt-tokenization path
  - exact streamed file manifest emitted by the converter
- The v1 classification semantics are locked:
  - prefill-only
  - last-position logits
  - restricted single-token verdict labels
  - no decode loop

## Still Blocked

- The actual OpenVM guest kernel for `Qwen3.5-27B` is not done.
- The critical missing implementation is the guest-side DeltaNet / linear-attention path.
- The host-side parity milestone is also still outstanding:
  - exact layer-by-layer parity for one `full_attention` layer
  - exact layer-by-layer parity for one `linear_attention` layer
- Because of that, there is still no truthful end-to-end OpenVM execution trace for Qwen27B yet.

## Why This Still Matters

The repo is now in a materially better state than the original plan:

- the architecture assumptions are verified against real code
- the output contract is fixed
- the file formats are defined
- the checkpoint conversion work is started in the right place
- the baseline non-zk classifier path exists for the target prompt shape
- the current prompt token count is measured (`204` tokens)
- the current projected no-APC OpenVM cost range is estimated at roughly:
  - `~717B instructions / ~$3.59` streamed-byte scaling
  - `~704B instructions / ~$3.52` decomposed scaling from two measured Llama-Guard anchors
  - `~940B instructions / ~$4.70` matrix-dominant scaling

## Fresh Measured Anchor

- Re-ran the local OpenVM Llama-Guard classifier on a small `14`-token prompt.
- Result:
  - `23.14B` instructions
  - `91.37s` execution time
  - `safe` verdict
- Combined with the existing documented `37.58B`-instruction `211`-token baseline, this gives a better two-point anchor for Qwen27B cost estimation.

That means the remaining work is now narrow and honest:

1. run host-only parity against local Qwen3.5-27B weights
2. implement the guest kernels for full attention and DeltaNet
3. wire the streamed manifest into an OpenVM host
4. run `execute_metered(...)` and record the trace numbers
