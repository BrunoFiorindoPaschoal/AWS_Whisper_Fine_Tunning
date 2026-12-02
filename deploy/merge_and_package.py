"""Merge a trained LoRA adapter into openai/whisper-small and package model.tar.gz.

Produces the exact archive layout expected by the AWS SageMaker Hugging Face
Inference Toolkit:
    model.tar.gz
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    ├── preprocessor_config.json
    ├── tokenizer files...
    └── code/
        ├── inference.py
        └── requirements.txt
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

DEFAULT_BASE_MODEL = "openai/whisper-small"
DEFAULT_MERGED_DIR = Path(r"D:\Cloud_FineTuning_work\merged_model")
DEFAULT_TAR_PATH = Path(r"D:\Cloud_FineTuning_work\model.tar.gz")
DEFAULT_CODE_DIR = Path("deploy/code")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter and package model.tar.gz.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, default=DEFAULT_MERGED_DIR)
    parser.add_argument("--tar-path", type=Path, default=DEFAULT_TAR_PATH)
    parser.add_argument("--code-dir", type=Path, default=DEFAULT_CODE_DIR)
    parser.add_argument(
        "--save-dtype",
        choices=["float16", "float32"],
        default="float16",
        help="Storage dtype for merged weights (float16 halves archive size & S3 cold-start download).",
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    t0 = time.perf_counter()

    print(f"Loading base model '{args.base_model}' and merging LoRA adapter from '{args.adapter_path}'...")
    processor = WhisperProcessor.from_pretrained(args.base_model, language="german", task="transcribe")
    processor.tokenizer.set_prefix_tokens(
        language="german", task="transcribe", predict_timestamps=False
    )

    base_model = WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(base_model, str(args.adapter_path))
    merged_model = peft_model.merge_and_unload()

    merged_model.config.forced_decoder_ids = None
    merged_model.generation_config.language = "german"
    merged_model.generation_config.task = "transcribe"
    merged_model.generation_config.forced_decoder_ids = None
    merged_model.generation_config.suppress_tokens = []

    if args.save_dtype == "float16":
        merged_model = merged_model.to(torch.float16)

    if args.merged_dir.exists():
        shutil.rmtree(args.merged_dir)
    args.merged_dir.mkdir(parents=True, exist_ok=True)

    merged_model.save_pretrained(str(args.merged_dir), safe_serialization=True)
    processor.save_pretrained(str(args.merged_dir))

    # Copy custom SageMaker inference handler into merged_dir/code/
    target_code_dir = args.merged_dir / "code"
    shutil.copytree(args.code_dir, target_code_dir)

    print(f"Creating SageMaker archive -> {args.tar_path} ...")
    args.tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.tar_path, "w:gz") as tar:
        for item in sorted(args.merged_dir.rglob("*")):
            if item.is_file():
                arcname = item.relative_to(args.merged_dir).as_posix()
                tar.add(item, arcname=arcname)

    tar_mb = round(args.tar_path.stat().st_size / (1024**2), 2)
    merged_mb = round(
        sum(p.stat().st_size for p in args.merged_dir.rglob("*") if p.is_file()) / (1024**2), 2
    )
    elapsed = round(time.perf_counter() - t0, 1)

    summary = {
        "base_model": args.base_model,
        "adapter_path": str(args.adapter_path),
        "save_dtype": args.save_dtype,
        "merged_dir": str(args.merged_dir),
        "merged_dir_mb": merged_mb,
        "tar_path": str(args.tar_path),
        "tar_size_mb": tar_mb,
        "elapsed_sec": elapsed,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
