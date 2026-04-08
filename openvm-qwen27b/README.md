# Qwen3.5-27B OpenVM Classification

This directory is the staging area for the Qwen3.5-27B OpenVM classification demo.

Current scope:

- **Execution trace only**, not proof generation
- **Single-article classification** for a prediction-market style question
- **Prefill-only restricted logits** on the last hidden state
- **Low-token verdict labels** to keep output cost small
- **No committed Rust guest yet** until the DeltaNet parity path is real

## V1 Target

Demonstrate that a frontier-scale model can classify a realistic article-sized context in OpenVM and produce measured execution-trace numbers:

- instruction count
- segment count
- wall-clock time
- projected cost from instructions

## Preflight Utilities

- [qwen_truth_pass.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/qwen_truth_pass.py)
  verifies real config values and verdict-token options.
- [generate_qwen_verdict_tokens.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/generate_qwen_verdict_tokens.py)
  writes the restricted verdict-token binary.
- [build_prediction_market_prompt.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/build_prediction_market_prompt.py)
  builds the deterministic single-article classification prompt.
- [tokenize_qwen_prompt.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/tokenize_qwen_prompt.py)
  tokenizes a rendered prompt into OpenVM-friendly token-id outputs.
- [qwen27b_inventory.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/qwen27b_inventory.py)
  emits the exact tensor and memory inventory for both Qwen layer types.
- [convert_qwen27b_openvm.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/convert_qwen27b_openvm.py)
  converts a local Qwen3.5-27B checkpoint into streamed OpenVM layer binaries plus a manifest.
- [run_qwen27b_restricted_classifier.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/run_qwen27b_restricted_classifier.py)
  runs the plain Hugging Face restricted-logit reference classifier for the target prompt.
- [extract_qwen27b_reference_activations.py](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/scripts/extract_qwen27b_reference_activations.py)
  writes exact layer input/output activations and restricted logits for the parity milestone.

## Notes

- Under the real Qwen3.5-27B tokenizer, `YES` and `NO` are single tokens, but `AMBIGUOUS` is not.
- The default low-cost verdict set is therefore `YES`, `NO`, `UNKNOWN`, where `UNKNOWN` maps to the product-level semantic `AMBIGUOUS`.
- The hard engineering milestone remains host-only parity for one full-attention layer and one DeltaNet layer before guest integration.
- A written status summary lives at [SUMMARY.md](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/openvm-qwen27b/SUMMARY.md).
- The current grounded cost estimate lives at [COST_ESTIMATE.md](/Users/jacobeverly/Documents/boundlessproduct/boundless-sideprojects/repos/verifiable-inference/openvm-qwen27b/COST_ESTIMATE.md).
- The repo intentionally does not yet contain an `openvm-qwen27b/host` or `openvm-qwen27b/guest` implementation, because that would overstate the current state of the DeltaNet guest work.

## Example Commands

```bash
python3 scripts/qwen_truth_pass.py --output-json /tmp/qwen27b_truth.json
python3 scripts/generate_qwen_verdict_tokens.py \
  --output /tmp/qwen27b-verdict_tokens.bin \
  --mapping-output /tmp/qwen27b-verdict_labels.json
python3 scripts/build_prediction_market_prompt.py \
  --input-json openvm-qwen27b/examples/prediction-market-input.json \
  --output /tmp/qwen27b-prompt.txt \
  --metadata-output /tmp/qwen27b-prompt.json
python3 scripts/tokenize_qwen_prompt.py \
  --prompt-file /tmp/qwen27b-prompt.txt \
  --local-only \
  --output-json /tmp/qwen27b-token_ids.json \
  --metadata-output /tmp/qwen27b-token_ids.meta.json
python3 scripts/qwen27b_inventory.py \
  --sequence-length 300 \
  --output-json /tmp/qwen27b-inventory.json
```
