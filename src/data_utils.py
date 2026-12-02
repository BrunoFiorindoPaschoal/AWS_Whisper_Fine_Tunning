"""Pure-Python audio/transcript filtering and split selection helpers."""

from __future__ import annotations

import random
from typing import Any, Callable, Sequence


def is_valid_utterance(
    duration_sec: float,
    transcript: str,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 30.0,
    max_label_chars: int = 1000,
) -> bool:
    """Validate whether an audio-transcript pair is suitable for Whisper.

    Whisper's encoder operates on fixed 30-second log-Mel windows, so clips
    exceeding 30 seconds would be truncated and produce mismatched targets.
    Very short clips (<0.5 s) or empty transcripts are discarded as noise.
    """
    if duration_sec < min_duration_sec or duration_sec > max_duration_sec:
        return False
    if not transcript or not transcript.strip():
        return False
    if len(transcript.strip()) > max_label_chars:
        return False
    return True


def select_fixed_indices(total_size: int, sample_size: int, seed: int = 42) -> list[int]:
    """Return a deterministic, sorted list of indices for reproducible evaluation."""
    if total_size < 0 or sample_size < 0:
        raise ValueError("total_size and sample_size must be non-negative")
    if sample_size >= total_size:
        return list(range(total_size))
    rng = random.Random(seed)
    return sorted(rng.sample(range(total_size), sample_size))


def summarize_durations(durations_sec: Sequence[float]) -> dict[str, Any]:
    """Return summary statistics (count, total hours, min/mean/max seconds)."""
    if not durations_sec:
        return {
            "count": 0,
            "total_hours": 0.0,
            "min_sec": 0.0,
            "mean_sec": 0.0,
            "max_sec": 0.0,
        }
    total_sec = sum(durations_sec)
    return {
        "count": len(durations_sec),
        "total_hours": round(total_sec / 3600.0, 3),
        "min_sec": round(min(durations_sec), 2),
        "mean_sec": round(total_sec / len(durations_sec), 2),
        "max_sec": round(max(durations_sec), 2),
    }


def find_transcript_overlap(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    normalizer: Callable[[str], str] | None = None,
) -> set[str]:
    """Return transcripts shared between two splits (exact stripped or normalized)."""
    proc = normalizer if normalizer is not None else (lambda s: s.strip())
    set_a = {proc(t) for t in texts_a if proc(t)}
    set_b = {proc(t) for t in texts_b if proc(t)}
    return set_a & set_b
