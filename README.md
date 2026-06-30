# Verifiable Prediction Market Settlement

This repository is a technical prototype for a more stable and efficient settlement mechanism for bounded prediction markets.

The core claim is narrow: for operator-authored binary markets with explicit rules and approved settlement evidence, a committed model can produce a resolution recommendation, and a zero-knowledge proof can make that computation independently verifiable. The system is not an oracle for arbitrary real-world truth. It is a constrained settlement layer for markets where the platform can define the question, the evidence set, and the escalation policy before trading begins.

**Live demo:** [verifiable-settlement-demo.vercel.app](https://verifiable-settlement-demo.vercel.app)

## Problem

Prediction markets rely on a final settlement step: deciding whether an event occurred and paying the correct side. This step is operationally expensive and adversarially sensitive.

Two common settlement models have different failure modes:

- **Optimistic oracle and bond games** can be manipulated when the value at stake exceeds the economic cost of influencing or challenging the oracle process.
- **Centralized market operations teams** can resolve clean cases quickly, but their decisions are hard to audit, costly to scale, and brittle under public disputes.

Both mechanisms force operators to choose between speed, auditability, and manual judgment. A practical settlement system should make routine cases cheap and reproducible while preserving escalation for ambiguous cases.

## Proposed Mechanism

The prototype implements a bounded settlement workflow:

1. **Market definition.** The operator authors the market rules, source policy, deadline, and edge-case handling before trading begins.
2. **Evidence packet.** At settlement time, the operator assembles an evidence packet from approved sources.
3. **Committed inference.** A fixed model and fixed prompt classify the market as `YES` or `NO` using the market rules and evidence packet.
4. **Proof of execution.** Boundless proves that the committed model executed over the committed input and produced the displayed output.
5. **Settlement or escalation.** High-confidence, source-bounded cases can be settled or reviewed with a reproducible proof. Low-confidence, contradictory, or ambiguous cases escalate to the existing challenge or human review process.

The stability gain comes from making the resolution computation replayable and externally verifiable. The efficiency gain comes from narrowing human review to hard cases instead of asking a market operations team to re-litigate every routine outcome.

## What the Proof Guarantees

The proof binds three facts:

- **Model identity:** the claimed model and configuration were used.
- **Input integrity:** the model processed the committed market rules and evidence packet.
- **Output integrity:** the displayed verdict is the exact output produced by that execution.

This is a computation-integrity guarantee. It does not, by itself, prove that the evidence packet is complete, that the approved sources are correct, or that the market was well written. Those are product and protocol constraints that must be handled through source policy, market authoring, challenge periods, and escalation.

## Evaluation

The current retrospective benchmark tests whether small, proof-friendly models can classify real resolved markets when given market rules and settlement evidence.

| Metric | Result | Interpretation |
|---|---:|---|
| Evidence-backed accuracy | 82.6% | 19 of 23 evaluated markets matched the recorded outcome |
| Balanced accuracy | 84.6% | Performance remained strong across `YES` and `NO` cases in the small gold set |
| False-YES rate | 0.0% | No `NO` market was incorrectly classified as `YES` in Track B |
| Estimated proof cost | ~$0.05 | Projected V1 proving cost for the current Qwen3-1.7B candidate |

The evidence-backed task is materially different from asking a model to infer the answer from the market question alone. In the current benchmark, Track A uses only question and rule text, while Track B includes the recorded settlement evidence. The model improves substantially once it reads the evidence packet, which supports the product thesis: V1 should be evidence-driven, not world-knowledge-driven.

These results are not sufficient for production deployment. The gold set is small, the evidence packets are still curated, and the benchmark is intended to identify a credible pilot shape rather than certify a final oracle.

## Appropriate V1 Scope

The mechanism is designed for markets with bounded evidence and explicit resolution criteria:

- elections with named reporting sources
- sports outcomes with official league or data-provider sources
- central-bank and macroeconomic data releases
- official event confirmations
- corporate or regulatory disclosures with named primary sources

It is a poor fit for open-ended markets whose resolution depends on vague wording, informal social consensus, incomplete evidence, or subjective interpretation. Those markets should remain in reviewer or escalation mode.

## Why This Is More Stable

A stable settlement mechanism should not depend on opaque judgment or economically weak dispute games for every market. This design improves stability by:

- committing the model, prompt, rules, and evidence input before or during settlement
- making each recommendation reproducible by third parties
- separating routine binary classification from ambiguous-case escalation
- preserving a challenge path when the evidence is incomplete or the model output is disputed
- allowing operators to audit settlement decisions after the fact

The system does not remove governance or human judgment. It confines judgment to the parts of the process where judgment is actually required.

## Why This Is More Efficient

Manual settlement cost grows with market count, dispute volume, and public scrutiny. A proof-backed reviewer can reduce that load by giving operators a deterministic recommendation path for clear cases.

Efficiency comes from three constraints:

- **Binary-only settlement:** V1 produces `YES` or `NO`; uncertain cases escalate rather than becoming a third automated outcome.
- **Approved evidence packets:** the model reads a bounded input prepared under platform policy instead of searching the open web.
- **Proof-friendly models:** model selection is constrained by quality, proof cost, input size, and deterministic execution.

The goal is not to replace all market operations. The goal is to make the common path cheaper, faster, and easier to defend.

## Architecture

```text
Market rules and source policy
        |
        v
Approved settlement evidence packet
        |
        v
Committed model + deterministic prompt
        |
        v
ZK-proved inference execution
        |
        v
Binary recommendation
        |
        +--> settle or reviewer-confirm clear cases
        |
        +--> escalate low-confidence or disputed cases
```

Future versions can strengthen the evidence layer with cryptographic data provenance, such as web proofs or zkTLS attestations for source fetches. The current prototype should be read as a computation-integrity and operator-workflow artifact, not as a complete trustless data-provenance system.

## Repository Structure

```text
verifiable-inference/
├── website/                  # Next.js demo for prediction-market settlement
│   ├── data/                 # Demo data and retrospective market examples
│   └── src/app/              # Demo pages, including /prediction-markets
├── backend/                  # FastAPI service for ingestion and inference workflows
├── scripts/                  # Benchmark, dataset, and model-evaluation utilities
├── host-*                    # zkVM host programs for model execution
├── methods/                  # zkVM guest programs
├── model-*                   # Model tokenizer/config artifacts
└── writeups/                 # Technical notes and use-case analysis
```

## Running the Demo

```bash
cd website
npm install
npm run dev
```

Then open `http://localhost:3000`.

## Status

This is a research prototype. It demonstrates a plausible settlement architecture and an initial retrospective evaluation. The remaining work before production use includes larger benchmark coverage, stricter evidence-packet construction, cryptographic source provenance, adversarial market-writing analysis, and operator integration design.

## License

Apache-2.0. See [LICENSE](LICENSE).
