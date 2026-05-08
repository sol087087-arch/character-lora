"""
A/B benchmark: base model vs LoRA-tuned model.

Generates responses for each prompt with both models, computes:
  - length ratio (lora / base)
  - lazy-degradation flag (lora response is shorter AND lacks a code block when base had one)

Usage:
    python benchmark.py \
        --base Qwen/Qwen2.5-Coder-7B-Instruct \
        --adapter runs/my_lora/final \
        --tasks data/stress_test.json \
        --output results/bench.json \
        --system-prompt "You are a sharp code reviewer."
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--tasks", required=True, help="JSON: list of {id, prompt, ...}")
    p.add_argument("--output", required=True)
    p.add_argument("--system-prompt", default="You are a helpful assistant.")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    return p.parse_args()


def has_code_block(text: str) -> bool:
    return "```" in text


def stats(text: str) -> dict:
    return {
        "len": len(text),
        "lines": text.count("\n") + 1,
        "has_code": has_code_block(text),
    }


def is_lazy(base_text: str, lora_text: str) -> bool:
    """LoRA degraded: shorter AND lost the code block the base had."""
    if has_code_block(base_text) and not has_code_block(lora_text):
        return True
    if len(lora_text) < 0.3 * len(base_text):
        return True
    return False


@torch.no_grad()
def generate(model, tokenizer, system_prompt: str, prompt: str, max_new: int, temp: float) -> str:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new,
        temperature=temp,
        do_sample=temp > 0,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    args = parse_args()
    tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"loading base: {args.base}")
    base = AutoModelForCausalLM.from_pretrained(
        args.base, device_map="cuda:0", torch_dtype=torch.bfloat16
    ).eval()

    print(f"loading adapter: {args.adapter}")
    lora = PeftModel.from_pretrained(base, args.adapter).eval()

    results = []
    for i, task in enumerate(tasks, 1):
        prompt = task.get("prompt") or task.get("question")
        print(f"[{i}/{len(tasks)}] {task['id']}")

        base_text = generate(base, tokenizer, args.system_prompt, prompt, args.max_new_tokens, args.temperature)
        lora_text = generate(lora, tokenizer, args.system_prompt, prompt, args.max_new_tokens, args.temperature)

        bs, ls = stats(base_text), stats(lora_text)
        results.append({
            "id": task["id"],
            "prompt": prompt,
            "base": {"text": base_text, **bs},
            "lora": {"text": lora_text, **ls},
            "ratio": round(ls["len"] / max(bs["len"], 1), 2),
            "lazy_regression": is_lazy(base_text, lora_text),
        })

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    avg = sum(r["ratio"] for r in results) / len(results)
    lazy = sum(1 for r in results if r["lazy_regression"])
    print(f"\nresults: {len(results)} tasks | avg ratio {avg:.2f}x | lazy {lazy}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
