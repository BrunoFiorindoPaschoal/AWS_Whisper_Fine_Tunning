"""LoRA fine-tuning of openai/whisper-small for German speech recognition.

Designed for a single 6 GB consumer GPU (RTX 2060, Turing architecture):
- Uses FP16 mixed precision (no BF16 on Turing)
- Uses gradient checkpointing with encoder input-grad hook so encoder LoRA
  layers receive gradients properly
- Computes log-Mel features on the fly to minimize RAM/disk overhead
- Logs train loss, validation loss, validation normalized WER, peak VRAM,
  trainable parameter counts, and adapter size; saves PNG training curves.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Audio, load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from src.metrics import compute_wer_metrics
from src.text_norm import normalize_german_text

DEFAULT_BASE_MODEL = "openai/whisper-small"


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Dynamically extract log-Mel spectrograms and pad tokenized labels."""

    processor: WhisperProcessor
    decoder_start_token_id: int
    max_label_length: int = 448

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        arrays = [f["audio"]["array"] for f in features]
        batch = self.processor.feature_extractor(
            arrays,
            sampling_rate=16000,
            return_tensors="pt",
        )

        # Tokenize transcripts with German + transcribe prompt tokens.
        # Prepend a leading space so the first word uses Whisper's native 'Ġ' BPE form.
        label_features = [
            {
                "input_ids": self.processor.tokenizer(
                    " " + f["transcript"].lstrip(),
                    truncation=True,
                    max_length=self.max_label_length,
                ).input_ids
            }
            for f in features
        ]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Strip leading <|startoftranscript|> if present because Whisper shifts labels right
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024**2), 2)


def plot_training_curves(log_history: list[dict], out_path: Path, title: str) -> None:
    """Save a 2-panel PNG plot of train/eval loss and validation WER."""
    train_steps, train_loss = [], []
    eval_steps, eval_loss, eval_wer = [], [], []

    for entry in log_history:
        if "loss" in entry and "step" in entry:
            train_steps.append(entry["step"])
            train_loss.append(entry["loss"])
        if "eval_loss" in entry and "step" in entry:
            eval_steps.append(entry["step"])
            eval_loss.append(entry["eval_loss"])
            if "eval_wer" in entry:
                eval_wer.append(entry["eval_wer"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(train_steps, train_loss, label="Train loss", linewidth=1.8)
    if eval_steps:
        axes[0].plot(eval_steps, eval_loss, marker="o", label="Val loss", linewidth=1.8)
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if eval_steps and eval_wer:
        axes[1].plot(eval_steps, eval_wer, marker="s", color="tab:green", linewidth=1.8)
        axes[1].set_title(f"{title} — Validation WER (normalized)")
        axes[1].set_xlabel("Optimizer step")
        axes[1].set_ylabel("WER (%)")
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "No WER logged", ha="center", va="center")
        axes[1].set_axis_off()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Whisper-small on German MLS.")
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--train-data", type=Path, default=Path(r"D:\Cloud_FineTuning_work\data\mls_train_25h"))
    parser.add_argument("--val-data", type=Path, default=Path(r"D:\Cloud_FineTuning_work\data\mls_val_300"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        type=str,
        default="q_proj,v_proj",
        help="Comma-separated linear projection module names",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--eval-steps", type=int, default=150)
    parser.add_argument("--warmup-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--no-generate-eval", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    print(f"=== Starting LoRA run: {args.run_name} ===")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    processor = WhisperProcessor.from_pretrained(
        args.base_model, language="german", task="transcribe"
    )
    # Explicitly refresh WhisperTokenizerFast post-processor so <|de|><|transcribe|> are emitted
    processor.tokenizer.set_prefix_tokens(
        language="german", task="transcribe", predict_timestamps=False
    )
    sample_tokens = processor.tokenizer.convert_ids_to_tokens(
        processor.tokenizer("hallo welt").input_ids[:4]
    )
    assert "<|de|>" in sample_tokens and "<|transcribe|>" in sample_tokens, (
        f"Expected German transcribe prefix tokens, got {sample_tokens}"
    )
    print(f"Verified label prefix tokens: {sample_tokens}")

    model = WhisperForConditionalGeneration.from_pretrained(args.base_model)

    # Configure German transcription generation prompt explicitly
    model.config.use_cache = False
    model.config.forced_decoder_ids = None
    model.generation_config.language = "german"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.use_cache = True

    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        # Ensure gradients flow through both encoder conv1 and decoder embeddings
        def _make_outputs_require_grad(_module, _inp, out):
            out.requires_grad_(True)

        model.get_encoder().conv1.register_forward_hook(_make_outputs_require_grad)
        model.enable_input_require_grads()

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    base_params = total_params - trainable_params
    trainable_pct = 100.0 * trainable_params / total_params

    # Load prepared datasets and enable audio decoding on the fly
    train_ds = load_from_disk(str(args.train_data)).cast_column(
        "audio", Audio(sampling_rate=16000, decode=True)
    )
    val_ds = load_from_disk(str(args.val_data)).cast_column(
        "audio", Audio(sampling_rate=16000, decode=True)
    )
    print(f"Loaded train={len(train_ds)} clips, val={len(val_ds)} clips")

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    predict_with_generate = not args.no_generate_eval

    def compute_metrics(pred):
        pred_ids = pred.predictions
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        wer_res = compute_wer_metrics(label_str, pred_str, normalizer=normalize_german_text)
        return {"wer": round(wer_res.wer_percent, 2)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        max_steps=args.max_steps,
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        logging_steps=25,
        predict_with_generate=predict_with_generate,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer" if predict_with_generate else "eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=0,
        report_to=[],
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics if predict_with_generate else None,
        processing_class=processor.feature_extractor,
    )

    # Record step-0 validation metrics before any gradient update for clean curves
    step0_metrics = trainer.evaluate()
    step0_entry = {"step": 0, **step0_metrics}
    print(f"Step-0 validation metrics: {step0_entry}")

    t0 = time.perf_counter()
    train_result = trainer.train()
    train_time_sec = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    )

    best_adapter_dir = args.output_dir / "best_adapter"
    best_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(best_adapter_dir))
    processor.save_pretrained(str(best_adapter_dir))

    adapter_weights_file = best_adapter_dir / "adapter_model.safetensors"
    adapter_weights_mb = (
        round(adapter_weights_file.stat().st_size / (1024**2), 2)
        if adapter_weights_file.exists()
        else _dir_size_mb(best_adapter_dir)
    )
    # Base whisper-small in fp32 is ~4 bytes/param (~922 MB); in fp16 ~461 MB
    base_fp32_mb = round(base_params * 4 / (1024**2), 2)
    base_fp16_mb = round(base_params * 2 / (1024**2), 2)

    history = [step0_entry] + list(trainer.state.log_history)
    history_path = args.results_dir / f"{args.run_name}_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    curve_path = args.results_dir / f"{args.run_name}_curves.png"
    plot_training_curves(history, curve_path, title=args.run_name)

    run_summary = {
        "run_name": args.run_name,
        "base_model": args.base_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_scaling": round(args.lora_alpha / args.lora_r, 4),
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "learning_rate": args.lr,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "base_params": base_params,
        "trainable_params": trainable_params,
        "total_params_with_lora": total_params,
        "trainable_pct": round(trainable_pct, 4),
        "adapter_weights_mb": adapter_weights_mb,
        "base_model_fp32_mb": base_fp32_mb,
        "base_model_fp16_mb": base_fp16_mb,
        "train_time_sec": round(train_time_sec, 1),
        "train_time_min": round(train_time_sec / 60.0, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "final_train_loss": round(float(train_result.training_loss), 4),
        "best_metric": trainer.state.best_metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_adapter_dir": str(best_adapter_dir),
    }

    summary_path = args.results_dir / f"{args.run_name}_train_summary.json"
    summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print("\n=== Training Complete ===")
    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
