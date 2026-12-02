"""Word Error Rate (WER) calculation helpers for German ASR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import jiwer

from src.text_norm import normalize_german_text


@dataclass(frozen=True)
class WerResult:
    """Summary of corpus-level WER statistics."""

    wer: float
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    num_reference_words: int
    num_samples: int
    skipped_empty_refs: int

    @property
    def wer_percent(self) -> float:
        return self.wer * 100.0


def compute_wer_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    normalizer: Callable[[str], str] | None = normalize_german_text,
) -> WerResult:
    """Compute corpus-level WER and error counts.

    Samples whose reference becomes empty after normalization are excluded so
    jiwer does not divide by zero, and the skipped count is reported explicitly.
    """
    if len(references) != len(predictions):
        raise ValueError(
            f"Length mismatch: {len(references)} references vs {len(predictions)} predictions"
        )

    proc_refs: list[str] = []
    proc_preds: list[str] = []
    skipped = 0

    for ref, pred in zip(references, predictions):
        r = normalizer(ref) if normalizer is not None else ref.strip()
        p = normalizer(pred) if normalizer is not None else pred.strip()
        if not r:
            skipped += 1
            continue
        proc_refs.append(r)
        proc_preds.append(p)

    if not proc_refs:
        raise ValueError("No non-empty reference transcripts available to compute WER.")

    output = jiwer.process_words(proc_refs, proc_preds)
    total_ref_words = output.hits + output.substitutions + output.deletions

    return WerResult(
        wer=float(output.wer),
        substitutions=int(output.substitutions),
        deletions=int(output.deletions),
        insertions=int(output.insertions),
        hits=int(output.hits),
        num_reference_words=int(total_ref_words),
        num_samples=len(proc_refs),
        skipped_empty_refs=skipped,
    )


def compute_sample_wer(
    reference: str,
    prediction: str,
    normalizer: Callable[[str], str] | None = normalize_german_text,
) -> float:
    """Compute WER for a single utterance."""
    r = normalizer(reference) if normalizer is not None else reference.strip()
    p = normalizer(prediction) if normalizer is not None else prediction.strip()
    if not r:
        return 0.0 if not p else 1.0
    return float(jiwer.wer(r, p))


def format_wer_table(rows: Iterable[dict]) -> str:
    """Render a compact Markdown summary table from metric rows."""
    header = "| Model | Test Set | Normalized WER (%) | Raw WER (%) | Samples |"
    sep = "| --- | --- | ---: | ---: | ---: |"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['dataset']} | "
            f"{row['norm_wer_pct']:.2f} | {row['raw_wer_pct']:.2f} | {row['num_samples']} |"
        )
    return "\n".join(lines)
