"""Word Error Rate (WER) calculation helpers for German ASR."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Iterable, Sequence

import jiwer

from src.text_norm import normalize_german_text

# Matches 6 or more repeated quote characters (optionally separated by whitespace),
# covering ASCII quotes, German typographic quotes („ “ ”), guillemets (» «), and single quotes.
QUOTE_LOOP_PATTERN = re.compile(r'(?:["\u201e\u201c\u201d\u00bb\u00ab\'\u2018\u2019]\s*){6,}')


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


def compare_predictions_per_sentence(
    references: Sequence[str],
    baseline_predictions: Sequence[str],
    candidate_predictions: Sequence[str],
    normalizer: Callable[[str], str] | None = normalize_german_text,
) -> dict[str, int]:
    """Count sentences where candidate WER is lower (better), higher (worse), or tied vs baseline."""
    if not (len(references) == len(baseline_predictions) == len(candidate_predictions)):
        raise ValueError(
            "Length mismatch among references, baseline_predictions, and candidate_predictions"
        )
    better = 0
    worse = 0
    tied = 0
    for ref, base_pred, cand_pred in zip(references, baseline_predictions, candidate_predictions):
        base_wer = compute_sample_wer(ref, base_pred, normalizer=normalizer)
        cand_wer = compute_sample_wer(ref, cand_pred, normalizer=normalizer)
        if cand_wer < base_wer - 1e-12:
            better += 1
        elif cand_wer > base_wer + 1e-12:
            worse += 1
        else:
            tied += 1
    return {
        "total": len(references),
        "better": better,
        "worse": worse,
        "tied": tied,
    }


def has_quote_repetition_loop(text: str) -> bool:
    """Return True if text contains 6 or more repeated quote characters."""
    return bool(QUOTE_LOOP_PATTERN.search(text or ""))


def count_quote_repetition_loops(predictions: Sequence[str]) -> int:
    """Count predictions that contain a quotation-mark repetition loop."""
    return sum(1 for pred in predictions if has_quote_repetition_loop(pred))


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
