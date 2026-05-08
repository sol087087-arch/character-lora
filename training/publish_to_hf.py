"""
Publish a model directory to the HuggingFace Hub.

Usage:
    python publish_to_hf.py \
        --token hf_XXXX \
        --model-dir runs/my_lora_merged \
        --repo-id NecroMOnk/MyModel
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


IGNORE_PATTERNS = [
    "*.py",
    "*.log",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "training_args.bin",
    "trainer_state.json",
    "checkpoint-*/*",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--token", required=True, help="HuggingFace write token")
    p.add_argument("--model-dir", required=True, help="Local directory to upload")
    p.add_argument("--repo-id", required=True, help="HF repo id, e.g. user/model-name")
    p.add_argument("--private", action="store_true", help="Create as private repo")
    return p.parse_args()


def main():
    args = parse_args()
    local_dir = Path(args.model_dir)
    if not local_dir.exists():
        raise SystemExit(f"directory not found: {local_dir}")

    api = HfApi(token=args.token)
    user = api.whoami()
    print(f"authenticated as: {user['name']}")

    api.create_repo(
        repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True
    )
    print(f"repo ready: https://huggingface.co/{args.repo_id}")

    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=IGNORE_PATTERNS,
        commit_message=f"Upload {local_dir.name}",
    )
    print(f"upload complete: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
