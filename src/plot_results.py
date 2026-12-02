"""Generate side-by-side comparison plot of Baseline vs Exp 1, Exp 2 (greedy), and Exp 2b (guarded)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_metric(results_dir: Path, tag: str, split: str) -> dict:
    return json.loads((results_dir / f"{tag}_{split}_metrics.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot WER comparison across baseline and LoRA runs.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/wer_comparison_v3.png"))
    args = parser.parse_args()

    results_dir = args.results_dir
    tags = [
        ("baseline", "Baseline\n(greedy)"),
        ("lora_r32_a16", "Exp 1 r=32\n(MLS lower,\ngreedy)"),
        ("lora_r8_a4", "Exp 1 r=8\n(MLS lower,\ngreedy)"),
        ("exp2_fleurs_r32_a16", "Exp 2 r=32\n(FLEURS cased,\ngreedy)"),
        ("baseline_guard", "Baseline\n(guarded)"),
        ("exp2_fleurs_r32_a16_guard", "Exp 2 r=32\n(FLEURS cased,\nguarded)"),
    ]

    mls_norm = [_load_metric(results_dir, t, "mls_test_500")["norm_wer_pct"] for t, _ in tags]
    mls_raw = [_load_metric(results_dir, t, "mls_test_500")["raw_wer_pct"] for t, _ in tags]
    fleurs_norm = [_load_metric(results_dir, t, "fleurs_test")["norm_wer_pct"] for t, _ in tags]
    fleurs_raw = [_load_metric(results_dir, t, "fleurs_test")["raw_wer_pct"] for t, _ in tags]

    labels = [lbl for _, lbl in tags]
    x = np.arange(len(labels))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.2), sharey=True)

    # Panel 1: Normalized WER (primary metric)
    b1 = axes[0].bar(x - width / 2, mls_norm, width, label="MLS German test (500 clips)", color="#2b6cb0")
    b2 = axes[0].bar(x + width / 2, fleurs_norm, width, label="FLEURS de_de test (841 clips)", color="#dd6b20")
    axes[0].axvline(3.5, color="#718096", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[0].set_title("Normalized WER (%) — Primary Metric (Lower is Better)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.0)
    axes[0].set_ylabel("Word Error Rate (%)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.2f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=7.5,
            xytext=(0, 3),
            textcoords="offset points",
        )

    # Panel 2: Raw WER (formatting impact)
    b3 = axes[1].bar(x - width / 2, mls_raw, width, label="MLS German test (lowercase refs)", color="#63b3ed")
    b4 = axes[1].bar(x + width / 2, fleurs_raw, width, label="FLEURS de_de test (cased refs)", color="#f6ad55")
    axes[1].axvline(3.5, color="#718096", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].set_title("Raw WER (%) — Without Normalization (Casing/Punctuation Effect)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.0)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].set_ylim(0, 58)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.1f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=7.5,
            xytext=(0, 3),
            textcoords="offset points",
        )

    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot -> {args.output}")


if __name__ == "__main__":
    main()
