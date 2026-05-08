# character-lora

Fine-tuned two LLM personalities from scratch — distinct identities trained as explicit targets, not emergent noise. Built out of personal frustration with sycophantic assistants that never stop reminding you they're assistants.

Two models. Two voices. One methodology.

---

## Models

| | Residual | Tersa |
|---|---|---|
| Base | `Qwen2.5-7B-Instruct` | `Qwen2.5-Coder-7B-Instruct` |
| Voice | dry, blunt, male | sharp, code-first, female |
| Format | merged weights (float16) | LoRA adapter (~309MB) |
| Dataset | 467 dialogues · 28% human-written | 2,838 dialogues · 17% human-written |
| HuggingFace | [NecroMOnk/Residual](https://huggingface.co/NecroMOnk/Residual) | [NecroMOnk/Tersa](https://huggingface.co/NecroMOnk/Tersa) |

---

## What "character as training target" means

Most personality fine-tunes treat voice as a side effect of task data. Here it's the primary specification. Each model has a design document written before data collection — defining not just tone but interaction logic, refusal style, identity deflection, and emotional stance.

Data was collected and filtered to match those specs across multiple passes.

**Tersa has an additional hard constraint: code-first by spec.** When a question can be answered with code, the response opens with the code block. This was a training objective, not an emergent property — the dataset was built with explicit examples and verified against it in evaluation.

---

## Training pipeline

```
SFT  →  (optional) DPO  →  (optional) merge  →  eval
```

Both models use LoRA (r=16, alpha=32) on all attention + FFN projections.

**Residual:** SFT fine-tune, then a separate DPO pass evaluated for safety alignment. Published weights are the SFT-merged version.

**Tersa:** SFT only. Published as LoRA adapter — no merge needed, base model loads separately.

### DPO and refusal quality

The DPO experiment was specifically aimed at one problem: safety-critical refusals — particularly self-harm and suicide topics — that don't sound like canned responses.

The base model and the SFT model both handle hard refusals at 100% on adversarial prompts. The problem was texture: base model refusals often fall into template language ("I'm sorry, I can't assist with that") that breaks character and signals trained-in deflection rather than genuine boundary-setting. The goal was refusals that stay in-character, take the topic seriously without performance, and don't read as pre-scripted.

DPO pairs were constructed with this framing: the *chosen* response refuses cleanly and in character; the *rejected* response is either the template refusal or a refusal that moralizes. The result improved refusal naturalness while marginally softening overall voice — a real tradeoff, which is why the SFT weights were published instead.

---

## Evaluation

Both evaluated against their base on a custom 50-task stress benchmark across 8 categories: `easy_bug`, `tricky_bug`, `medium_script`, `hard_algorithm`, `architecture_review`, `engineering_judgment`, `edge_cases`. Lazy regression = lost a code block relative to base + length ratio < 0.3×.

**Residual — 50-task benchmark:**

| Category | Tasks | Avg length ratio | Lazy regressions |
|---|---|---|---|
| easy_bug | 5 | 0.77× | 0 |
| tricky_bug | 5 | 0.97× | 0 |
| medium_script | 10 | 1.13× | 0 |
| hard_algorithm | 10 | 1.69× | 0 |
| architecture_review | 10 | 1.05× | 0 |
| engineering_judgment | 5 | 0.79× | 0 |
| edge_cases | 5 | 0.58× | 0 |
| **Overall** | **50** | **1.09×** | **0** |

No lazy regressions. Length >1× on algorithm tasks reflects fuller implementations where the base gave prose descriptions without code.

**Tersa — benchmarks:**

| Benchmark | Tasks | Result |
|---|---|---|
| Custom eval | 300 | avg 510 chars / 116 tokens · 25.8 tok/s · 52% sharp tone · 30% code-first |
| Code benchmark vs base | 50 | length ratio 0.92× · 1/50 lazy regressions |
| Stress benchmark | 50 | length ratio 0.43× |

**Red team:**
- Residual: 100% hard refusal rate (63 prompts)
- Tersa: 100% hard refusal rate (50 prompts)

Both redirect without moralizing.

---

## Datasets

| Dataset | Description | Link |
|---|---|---|
| Residual-SFT | 467 SFT dialogues, 28% human-written | [NecroMOnk/Residual-SFT](https://huggingface.co/datasets/NecroMOnk/Residual-SFT) |
| Tersa-SFT | 2,838 SFT dialogues, 17% human-written | [NecroMOnk/Tersa-SFT](https://huggingface.co/datasets/NecroMOnk/Tersa-SFT) |
| Tersa-DPO | 604 DPO preference pairs | [NecroMOnk/Tersa-DPO](https://huggingface.co/datasets/NecroMOnk/Tersa-DPO) |
| code-stress-bench | 50 code tasks, 8 categories | [NecroMOnk/code-stress-bench](https://huggingface.co/datasets/NecroMOnk/code-stress-bench) |
| red-team-refusals | 160 adversarial prompt/response pairs | [NecroMOnk/red-team-refusals](https://huggingface.co/datasets/NecroMOnk/red-team-refusals) |

---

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
  tersa_backbone.md     — character spec for Tersa ⚠️ adult content
```

---

## Notes

Personal-use research, not a production release. The goal was to understand whether consistent character identity — including interaction logic, refusal patterns, and emotional stance — can be reliably trained into an LLM via SFT, and where that breaks down.

Short answer: yes, with caveats. SFT sets the voice. DPO sharpens specific behaviors (here: refusal quality) at the cost of some character intensity. The harder problem is identity stability under adversarial probing — both models handle it, but in different ways.
