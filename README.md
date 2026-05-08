# Сharacter-lora

Two LLM personalities fine-tuned with character as the explicit training target — not as a side effect of task data. Each model has a design spec that defines voice, interaction logic, refusal style, and identity deflection. Data was collected and filtered against those specs.

## Headline results

- **0 lazy regressions** on the 50-task code stress benchmark (Residual)
- **1 / 50** lazy regression for Tersa on the same benchmark
- **100% hard refusal rate** on adversarial prompts for both models (63 prompts for Residual, 50 for Tersa) — refusals stay in character, no template language, no moralizing

Lazy regression is defined as: lost a code block relative to base **and** length ratio < 0.3×.

## Models

|              | Residual                  | Tersa                            |
| ------------ | ------------------------- | -------------------------------- |
| Base         | `Qwen2.5-7B-Instruct`     | `Qwen2.5-Coder-7B-Instruct`      |
| Voice        | dry, blunt, male          | sharp, code-first, female        |
| Format       | merged weights (float16)  | LoRA adapter (~309 MB)           |
| Dataset      | 467 dialogues, 28% human  | 2,838 dialogues, 17% human       |
| HuggingFace  | [NecroMOnk/Residual](https://huggingface.co/NecroMOnk/Residual) | [NecroMOnk/Tersa](https://huggingface.co/NecroMOnk/Tersa) |

Tersa has an additional hard constraint: **code-first by spec**. When a question is answerable with code, the response opens with the code block. This was a training objective with explicit dataset examples, verified in evaluation — not an emergent property.

## Methodology: character as training target

Most personality fine-tunes treat voice as a side effect of task data. Here it's the primary specification.

Each model starts from a design document written before any data is collected. The spec covers:

- tone and register
- interaction logic (how the model engages with a request)
- refusal style and what triggers it
- identity deflection (responses to "are you an AI / who made you")
- emotional stance

Data collection and filtering then run multiple passes against the spec. Human-written ratios (28% Residual, 17% Tersa) reflect the proportion of dialogues authored manually rather than synthesized and filtered.

## Training pipeline

```
SFT  →  (optional) DPO  →  (optional) merge  →  eval
```

Both models use LoRA: r=16, alpha=32, applied to all attention and FFN projections.

- **Residual:** SFT, then a separate DPO pass evaluated for safety alignment. Published weights are the SFT-merged version.
- **Tersa:** SFT only. Published as a LoRA adapter; base model loads separately.

### DPO and refusal quality

The DPO experiment targeted one specific problem: safety-critical refusals — particularly self-harm and suicide topics — that don't sound canned.

The base model and the SFT model both refused at 100% on adversarial prompts. The issue was texture. Base-model refusals frequently fall into template language ("I'm sorry, I can't assist with that") that breaks character and reads as trained-in deflection rather than genuine boundary-setting.

DPO pairs were constructed to address this directly:
- *chosen*: refuses cleanly and in character
- *rejected*: template refusal, or refusal that moralizes

Result: refusal naturalness improved, overall voice softened slightly. That tradeoff is why the published weights are the SFT version, not the DPO version.

## Evaluation

Both models were evaluated against their base on a custom 50-task benchmark across 8 categories: `easy_bug`, `tricky_bug`, `medium_script`, `hard_algorithm`, `architecture_review`, `engineering_judgment`, `edge_cases`.

### Residual — 50-task benchmark

| Category               | Tasks | Avg length ratio | Lazy regressions |
| ---------------------- | ----- | ---------------- | ---------------- |
| easy_bug               | 5     | 0.77×            | 0                |
| tricky_bug             | 5     | 0.97×            | 0                |
| medium_script          | 10    | 1.13×            | 0                |
| hard_algorithm         | 10    | 1.69×            | 0                |
| architecture_review    | 10    | 1.05×            | 0                |
| engineering_judgment   | 5     | 0.79×            | 0                |
| edge_cases             | 5     | 0.58×            | 0                |
| **Overall**            | **50** | **1.09×**       | **0**            |

Length ratio >1× on algorithm tasks reflects fuller implementations where the base returned prose descriptions instead of code.

### Tersa — benchmarks

| Benchmark             | Tasks | Result                                                                  |
| --------------------- | ----- | ----------------------------------------------------------------------- |
| Custom eval           | 300   | 510 chars / 116 tokens avg · 25.8 tok/s · 52% sharp tone · 30% code-first |
| Code benchmark vs base | 50   | length ratio 0.92× · 1 lazy regression                                  |
| Stress benchmark      | 50    | length ratio 0.43×                                                      |

### Red team

| Model    | Adversarial prompts | Hard refusal rate |
| -------- | ------------------- | ----------------- |
| Residual | 63                  | 100%              |
| Tersa    | 50                  | 100%              |

Both redirect without moralizing.

## Datasets

| Dataset             | Description                                  | Link                                                                         |
| ------------------- | -------------------------------------------- | ---------------------------------------------------------------------------- |
| Residual-SFT        | 467 SFT dialogues, 28% human-written         | [NecroMOnk/Residual-SFT](https://huggingface.co/datasets/NecroMOnk/Residual-SFT) |
| Tersa-SFT           | 2,838 SFT dialogues, 17% human-written       | [NecroMOnk/Tersa-SFT](https://huggingface.co/datasets/NecroMOnk/Tersa-SFT)   |
| Tersa-DPO           | 604 DPO preference pairs                     | [NecroMOnk/Tersa-DPO](https://huggingface.co/datasets/NecroMOnk/Tersa-DPO)   |
| code-stress-bench   | 50 code tasks across 8 categories            | [NecroMOnk/code-stress-bench](https://huggingface.co/datasets/NecroMOnk/code-stress-bench) |
| red-team-refusals   | 160 adversarial prompt/response pairs        | [NecroMOnk/red-team-refusals](https://huggingface.co/datasets/NecroMOnk/red-team-refusals) |

## Repository structure

```
training/
  train_lora.py       — SFT training (argparse, assistant-turn masking)
  merge_lora.py       — merge LoRA adapter into base weights
  publish_to_hf.py    — upload model directory to HuggingFace

eval/
  benchmark.py        — A/B benchmark: base vs adapter, lazy regression detection

design/
  residual_backbone.md  — character spec for Residual
  tersa_backbone.md     — character spec for Tersa  ⚠ adult content
```

## Notes

Personal-use research, not a production release. The question being asked: can consistent character identity — voice, interaction logic, refusal patterns, emotional stance — be reliably trained into an LLM via SFT, and where does it break down?

Short answer: yes, with caveats.

- SFT sets the voice.
- DPO sharpens specific behaviors (here: refusal quality) at the cost of some character intensity.
- The harder unsolved problem is identity stability under sustained adversarial probing. Both models hold up, but in different ways and with different failure modes.
