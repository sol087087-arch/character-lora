"""
LoRA SFT trainer for Qwen2.5 chat-format datasets.

Trains only on assistant turns (user/system tokens masked with -100).
Designed for single 16GB GPU with bf16.

Usage:
    python train_lora.py \
        --base Qwen/Qwen2.5-7B-Instruct \
        --dataset data/dataset.json \
        --output runs/my_lora
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="Base model HF id or local path")
    p.add_argument("--dataset", required=True, help="JSON file: list of {messages: [...]}")
    p.add_argument("--output", required=True, help="Output directory for LoRA adapter")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_dataset(path: str) -> list[dict]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for i, entry in enumerate(raw):
        if isinstance(entry, dict) and "messages" in entry:
            out.append(entry)
        else:
            print(f"  skipping malformed entry {i}: {type(entry).__name__}")
    print(f"loaded {len(out)} dialogues")
    return out


def make_tokenize_fn(tokenizer, max_len: int):
    """Mask everything except assistant turns. Train only on what the model should produce."""
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant_id = tokenizer.convert_tokens_to_ids("assistant")

    def tokenize(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        tok = tokenizer(text, truncation=True, max_length=max_len, padding=False)

        input_ids = tok["input_ids"]
        labels = [-100] * len(input_ids)

        # Find each <|im_start|>assistant ... <|im_end|> block and unmask labels inside
        i, n = 0, len(input_ids)
        while i < n:
            if (
                input_ids[i] == im_start_id
                and i + 1 < n
                and input_ids[i + 1] == assistant_id
            ):
                j = i + 2
                while j < n:
                    labels[j] = input_ids[j]
                    if input_ids[j] == im_end_id:
                        break
                    j += 1
                i = j + 1
            else:
                i += 1

        return {
            "input_ids": input_ids,
            "attention_mask": tok["attention_mask"],
            "labels": labels,
        }

    return tokenize


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading base model: {args.base}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base, device_map="cuda:0", torch_dtype=torch.bfloat16
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dialogues = load_dataset(args.dataset)
    raw = Dataset.from_dict({"messages": [d["messages"] for d in dialogues]})
    tokenize = make_tokenize_fn(tokenizer, args.max_len)
    tokenized = raw.map(tokenize, batched=False)

    sample = tokenized[0]
    learn = sum(1 for l in sample["labels"] if l != -100)
    print(f"learning tokens in sample 0: {learn}/{len(sample['labels'])}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_steps=200,
        warmup_steps=50,
        save_total_limit=3,
        report_to="none",
        remove_unused_columns=False,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        max_grad_norm=1.0,
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized.remove_columns(["messages"]),
        data_collator=default_data_collator,
    )
    trainer.train()

    final_dir = output_dir / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
