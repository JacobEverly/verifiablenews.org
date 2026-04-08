# Qwen3.5-27B Cost Estimate

## Current Prompt

- Source: `openvm-qwen27b/examples/prediction-market-input.json`
- Rendered with `scripts/build_prediction_market_prompt.py`
- Tokenized with `scripts/tokenize_qwen_prompt.py`
- Current prompt length: **204 tokens**

## Measured Anchors

The current estimate is anchored to measured OpenVM runs of the existing Llama-Guard classifier in this repo:

- `37.58B` instructions at `211` input tokens
- `23.14B` instructions at `14` input tokens

These are the right anchors because they use the same general guest strategy:

- OpenVM v1.5.0 baseline
- W8A32 layer weights
- Freivalds-verified streamed inference
- classification-style output path

## Qwen3.5-27B Inventory

From `scripts/qwen27b_inventory.py`:

- `16` full-attention layers
- `48` linear-attention layers
- streamed layer weights:
  - full-attention layer: `355.3 MiB`
  - linear-attention layer: `365.8 MiB`
- total streamed layer weights: **22.70 GiB**
- estimated Freivalds hint volume for the `204`-token prompt: **5.93 GiB**

## Estimated No-APC Cost

From `scripts/qwen27b_cost_estimate.py`:

- **Preferred estimate:** `707.8B` instructions, **$3.54** at `$0.005 / B instructions`
- Streamed-byte estimate: `717.2B` instructions, **$3.59**
- Matrix-dominant estimate: `939.6B` instructions, **$4.70**

Historical comparison at `$0.04 / B instructions`:

- `~$28.69` to `~$37.58`

## Interpretation

The current working estimate for the sample article prompt is that a no-APC OpenVM trace for Qwen3.5-27B classification should land around **$3.5 to $4.7** under the projected `$0.005 / B` pricing basis.

This is still an estimate. The truthful next step is:

1. finish downloading the Qwen3.5-27B checkpoint
2. convert the checkpoint with `scripts/convert_qwen27b_openvm.py`
3. implement host-only parity for one full-attention and one linear-attention layer
4. run the real OpenVM `execute_metered(...)` path and replace this estimate with trace numbers
