"""Evaluate Whisper (baseline or LoRA-adapted) on fixed German ASR test sets.

Computes normalized WER (primary metric), Whisper BasicTextNormalizer WER
(cross-check), and raw WER (to show the impact of casing/punctuation mismatch).
Saves summary JSON and per-sample CSV predictions into results/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
from datasets import Audio, load_from_disk
from peft import PeftModel
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

from src.metrics import compute_sample_wer, compute_wer_metrics
from src.text_norm import normalize_german_text

DEFAULT_BASE_MODEL = "openai/whisper-small"


def load_whisper_model(
    base_model: str,
    adapter_path: Path | None,
    device: str,
    dtype: torch.dtype,
    merge_adapter: bool = True,
) -> tuple[WhisperForConditionalGeneration, WhisperProcessor, dict]:
    """Load base Whisper model and optionally attach/merge a LoRA adapter."""
    processor = WhisperProcessor.from_pretrained(base_model, language="german", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(base_model, torch_dtype=dtype)

    param_info: dict = {
        "base_model": base_model,
        "adapter_path": str(adapter_path) if adapter_path else None,
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": 0,
    }

    if adapter_path is not None:
        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in peft_model.parameters())
        param_info["trainable_params"] = trainable
        param_info["peft_total_params"] = total
        if merge_adapter:
            model = peft_model.merge_and_unload()
        else:
            model = peft_model

    # Clear legacy forced_decoder_ids so language/task kwargs control generation cleanly
    model.config.forced_decoder_ids = None
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.forced_decoder_ids = None
        model.generation_config.suppress_tokens = []

    model.to(device)
    model.eval()
    return model, processor, param_info


@torch.inference_mode()
def evaluate_dataset(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    dataset_path: Path,
    dataset_name: str,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    max_new_tokens: int = 225,
) -> tuple[dict, pd.DataFrame]:
    """Run batched transcription on a saved HF dataset and compute WER metrics."""
    ds = load_from_disk(str(dataset_path))
    ds = ds.cast_column("audio", Audio(sampling_rate=16000, decode=True))

    ids: list[str] = []
    durations: list[float] = []
    references: list[str] = []
    predictions: list[str] = []

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    num_examples = len(ds)
    for start in tqdm(range(0, num_examples, batch_size), desc=f"Eval {dataset_name}"):
        end = min(start + batch_size, num_examples)
        batch = [ds[i] for i in range(start, end)]

        arrays = [ex["audio"]["array"] for ex in batch]
        inputs = processor.feature_extractor(
            arrays,
            sampling_rate=16000,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(device=device, dtype=dtype)

        generated_ids = model.generate(
            input_features,
            language="german",
            task="transcribe",
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )
        decoded = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

        for ex, pred in zip(batch, decoded):
            ids.append(str(ex["id"]))
            durations.append(float(ex["duration_sec"]))
            references.append(str(ex["transcript"]))
            predictions.append(pred.strip())

    elapsed_sec = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device.startswith("cuda") else 0.0
    )

    norm_res = compute_wer_metrics(references, predictions, normalizer=normalize_german_text)
    raw_res = compute_wer_metrics(references, predictions, normalizer=None)

    whisper_norm = BasicTextNormalizer(remove_diacritics=False)
    whisper_norm_res = compute_wer_metrics(references, predictions, normalizer=whisper_norm)

    total_audio_sec = sum(durations)
    summary = {
        "dataset": dataset_name,
        "dataset_path": str(dataset_path),
        "num_samples": norm_res.num_samples,
        "skipped_empty_refs": norm_res.skipped_empty_refs,
        "total_audio_hours": round(total_audio_sec / 3600.0, 3),
        "eval_time_sec": round(elapsed_sec, 2),
        "real_time_factor": round(elapsed_sec / max(total_audio_sec, 1e-6), 4),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "norm_wer": round(norm_res.wer, 6),
        "norm_wer_pct": round(norm_res.wer_percent, 2),
        "norm_substitutions": norm_res.substitutions,
        "norm_deletions": norm_res.deletions,
        "norm_insertions": norm_res.insertions,
        "norm_ref_words": norm_res.num_reference_words,
        "whisper_basic_norm_wer_pct": round(whisper_norm_res.wer_percent, 2),
        "raw_wer": round(raw_res.wer, 6),
        "raw_wer_pct": round(raw_res.wer_percent, 2),
    }

    rows = []
    for uid, dur, ref, pred in zip(ids, durations, references, predictions):
        rows.append(
            {
                "id": uid,
                "duration_sec": round(dur, 2),
                "reference": ref,
                "prediction": pred,
                "norm_reference": normalize_german_text(ref),
                "norm_prediction": normalize_german_text(pred),
                "sample_wer": round(compute_sample_wer(ref, pred), 4),
            }
        )
    df = pd.DataFrame(rows)
    return summary, df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Whisper on German ASR test sets.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--tag", type=str, required=True, help="Prefix for saved result files")
    parser.add_argument("--datasets-dir", type=Path, default=Path(r"D:\Cloud_FineTuning_work\data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["mls_test_500", "fleurs_test"],
        help="Dataset folder names inside --datasets-dir",
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    args.results_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Evaluating tag='{args.tag}' on {device} ({dtype}), adapter={args.adapter_path}")

    model, processor, param_info = load_whisper_model(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
        device=device,
        dtype=dtype,
    )

    all_summaries = []
    for split_name in args.splits:
        ds_path = args.datasets_dir / split_name
        summary, df = evaluate_dataset(
            model=model,
            processor=processor,
            dataset_path=ds_path,
            dataset_name=split_name,
            batch_size=args.batch_size,
            device=device,
            dtype=dtype,
        )
        summary["tag"] = args.tag
        summary.update(param_info)

        json_path = args.results_dir / f"{args.tag}_{split_name}_metrics.json"
        csv_path = args.results_dir / f"{args.tag}_{split_name}_predictions.csv"
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        df.to_csv(csv_path, index=False, encoding="utf-8")
        all_summaries.append(summary)

        print(
            f"\n[{args.tag} | {split_name}] "
            f"Norm WER: {summary['norm_wer_pct']:.2f}% | "
            f"Whisper BasicNorm WER: {summary['whisper_basic_norm_wer_pct']:.2f}% | "
            f"Raw WER: {summary['raw_wer_pct']:.2f}% | "
            f"Time: {summary['eval_time_sec']}s | Peak VRAM: {summary['peak_vram_mb']} MB"
        )
        print("  Sample predictions:")
        for _, row in df.head(2).iterrows():
            print(f"    REF : {row['reference'][:120]}")
            print(f"    PRED: {row['prediction'][:120]}")

    summary_path = args.results_dir / f"{args.tag}_summary.json"
    summary_path.write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved combined summary -> {summary_path}")


if __name__ == "__main__":
    main()
