"""Measure teacher-forced NLL per word for cased+punctuated vs lowercase German text.

Compares the base Whisper model against a LoRA adapter on the same FLEURS test
utterances written in two styles:
1. `cased`: native cased and punctuated German (`transcript` / `raw_transcription`).
2. `lower`: normalized lowercase German without punctuation (`normalize_german_text`).

Scores only the text tokens (skipping `<|de|><|transcribe|><|notimestamps|>`),
normalizing total cross-entropy nats by the normalized reference word count so
both styles are directly comparable in nats/word.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Ensure repo root is importable when invoked as `python scripts/style_nll_check.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("HF_HOME", r"D:\Cloud_FineTuning_work\hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from datasets import Audio, load_from_disk
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.text_norm import normalize_german_text

DEFAULT_BASE_MODEL = "openai/whisper-small"
DEFAULT_DATASET_PATH = Path(r"D:\Cloud_FineTuning_work\data\fleurs_test")
DEFAULT_ADAPTER_PATH = Path(r"D:\Cloud_FineTuning_work\checkpoints\lora_r8_a4\best_adapter")


def score_model_style_nll(
    model: torch.nn.Module,
    processor: WhisperProcessor,
    dataset,
    batch_size: int = 16,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute teacher-forced NLL per word (nats) for cased vs lowercase German."""
    out: dict[str, float] = {}
    for style in ("cased", "lower"):
        total_nll = 0.0
        total_words = 0
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start : start + batch_size]
            feats = processor.feature_extractor(
                [a["array"] for a in batch["audio"]],
                sampling_rate=16000,
                return_tensors="pt",
            ).input_features
            feats = feats.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)

            texts = (
                batch["transcript"]
                if style == "cased"
                else [normalize_german_text(t) for t in batch["transcript"]]
            )
            labels = processor.tokenizer([" " + t for t in texts], padding=True, return_tensors="pt")
            ids = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)[:, 1:].to(device)

            with torch.no_grad():
                logits = model(input_features=feats, labels=ids).logits.float()

            # Score only text tokens (skip <|de|><|transcribe|><|notimestamps|>)
            loss_sum = torch.nn.functional.cross_entropy(
                logits[:, 3:].transpose(1, 2),
                ids[:, 3:],
                ignore_index=-100,
                reduction="sum",
            )
            total_nll += loss_sum.item()
            total_words += sum(len(normalize_german_text(t).split()) for t in texts)

        out[style] = round(total_nll / total_words, 3)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare teacher-forced NLL/word on cased vs lowercase German transcripts."
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=DEFAULT_ADAPTER_PATH,
        help="Path to the LoRA adapter directory (e.g. best_adapter).",
    )
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--num-samples", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    ds = load_from_disk(str(args.dataset_path)).cast_column("audio", Audio(sampling_rate=16000))
    if args.num_samples > 0 and args.num_samples < len(ds):
        ds = ds.select(range(args.num_samples))

    processor = WhisperProcessor.from_pretrained(args.base_model)
    processor.tokenizer.set_prefix_tokens(
        language="german", task="transcribe", predict_timestamps=False
    )

    base = (
        WhisperForConditionalGeneration.from_pretrained(args.base_model, torch_dtype=dtype)
        .to(device)
        .eval()
    )
    base_scores = score_model_style_nll(base, processor, ds, batch_size=args.batch_size, device=device)
    print(f"base    NLL/word: {base_scores}")

    lora = PeftModel.from_pretrained(base, str(args.adapter_path)).eval()
    adapter_scores = score_model_style_nll(
        lora, processor, ds, batch_size=args.batch_size, device=device
    )
    print(f"adapter NLL/word ({args.adapter_path.parent.name}): {adapter_scores}")

    if args.output_json is not None:
        payload = {
            "base_model": args.base_model,
            "adapter_path": str(args.adapter_path),
            "dataset_path": str(args.dataset_path),
            "num_samples": len(ds),
            "base_nll_per_word": base_scores,
            "adapter_nll_per_word": adapter_scores,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved NLL check -> {args.output_json}")


if __name__ == "__main__":
    main()
