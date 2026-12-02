"""Deterministic text normalization for German ASR evaluation.

Whisper outputs cased, punctuated transcripts (e.g., "Hallo, Welt!"), whereas
datasets such as Multilingual LibriSpeech (MLS) provide lowercase, unpunctuated
reference transcripts ("hallo welt"). Comparing raw strings inflates Word Error
Rate (WER) with capitalization and punctuation mismatches rather than actual
speech recognition errors.
"""

from __future__ import annotations

import re
import unicodedata

_DASH_RE = re.compile(r"[-–—]+")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_german_text(text: str) -> str:
    """Normalize German text for fair WER evaluation.

    Steps:
    1. Unicode NFC normalization (consistent representation of ä, ö, ü, ß).
    2. Lowercase conversion (preserves German umlauts and ß).
    3. Replace hyphens and dashes with spaces so hyphenated compounds split
       consistently rather than gluing words together.
    4. Strip punctuation and symbol characters (Unicode categories P* and S*)
       while preserving all letters (including ä, ö, ü, ß), digits, and spaces.
    5. Collapse repeated whitespace and trim leading/trailing spaces.
    """
    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _DASH_RE.sub(" ", text)

    cleaned_chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S"):
            continue
        cleaned_chars.append(ch)

    cleaned = "".join(cleaned_chars)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned
