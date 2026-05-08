"""
Merge a LoRA adapter into the base model and save full weights.

Usage:
    python merge_lora.py \
        --base Qwen/Qwen2.5-Coder-7B-Instruct \
        --adapter runs/my_lora/final \
        --output runs/my_lora_merged
"""

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="Base model HF id or local path")
    p.add_argument("--adapter", required=True, help="Path to trained LoRA adapter")
    p.add_argument("--output", required=True, help="Output directory for merged model")
    p.add_argument("--shard-size", default="5GB", help="Max safetensors shard size")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"loading base: {args.base}")
    base = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=torch.float16, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)

    print(f"loading adapter: {args.adapter}")
    model = PeftModel.from_pretrained(base, args.adapter)

    print("merging...")
    merged = model.merge_and_unload()

    print(f"saving merged model to {out}")
    merged.save_pretrained(out, safe_serialization=True, max_shard_size=args.shard_size)
    tokenizer.save_pretrained(out)
    merged.generation_config.save_pretrained(out)

    # Copy companion files if they exist next to the adapter
    src = Path(args.adapter)
    for fname in ("README.md", "chat_template.jinja"):
        if (src / fname).exists():
            shutil.copy(src / fname, out / fname)

    total = sum(f.stat().st_size for f in out.iterdir() if f.is_file())
    print(f"done. total size: {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
