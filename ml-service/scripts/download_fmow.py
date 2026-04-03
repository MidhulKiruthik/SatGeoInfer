"""Download fMoW dataset splits to local Hugging Face datasets cache path.

Usage examples:
    python scripts/download_fmow.py --split train
    python scripts/download_fmow.py --split all --cache-dir ./data/fmow
    python scripts/download_fmow.py --split train --token <HF_TOKEN>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from datasets import load_dataset


DATASET_ID = "danielz01/fMoW"


def _resolve_token(cli_token: str | None) -> str | None:
    if cli_token:
        return cli_token
    return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")


def _download_split(split: str, cache_dir: str, token: str | None) -> None:
    print(f"Starting download for split '{split}' into {cache_dir}")
    dataset = load_dataset(DATASET_ID, split=split, cache_dir=cache_dir, token=token)
    print(f"Finished split '{split}' with {len(dataset)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download fMoW split(s) to local cache")
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val", "test", "all"],
        help="Dataset split to download",
    )
    parser.add_argument("--cache-dir", type=str, default="./data/fmow", help="Cache directory")
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Hugging Face access token (optional; can also use HF_TOKEN env var)",
    )
    args = parser.parse_args()

    cache_dir_path = Path(args.cache_dir)
    cache_dir_path.mkdir(parents=True, exist_ok=True)

    token = _resolve_token(args.token)
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]

    try:
        for split in splits:
            _download_split(split=split, cache_dir=str(cache_dir_path), token=token)
    except Exception as exc:
        message = str(exc)
        print("Download failed.")
        print(message)
        if "gated" in message.lower() or "authenticated" in message.lower() or "401" in message:
            print("\nThis dataset is gated. Fix:")
            print("1) Request/accept access on Hugging Face for danielz01/fMoW")
            print("2) Run: huggingface-cli login")
            print("   or set HF_TOKEN before running this script")
        sys.exit(1)


if __name__ == "__main__":
    main()
