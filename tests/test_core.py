"""Unit tests for pure-Python text normalization, WER helpers, and data filtering."""

import pytest

from src.data_utils import is_valid_utterance, select_fixed_indices, summarize_durations
from src.metrics import compute_sample_wer, compute_wer_metrics, format_wer_table
from src.text_norm import normalize_german_text


class TestNormalizeGermanText:
    def test_lowercasing_and_punctuation_stripping(self):
        raw = "Guten Morgen, München! Wie geht's Ihnen heute?"
        # Apostrophe is punctuation and stripped cleanly; German umlauts preserved
        assert normalize_german_text(raw) == "guten morgen münchen wie gehts ihnen heute"

    def test_preserves_umlauts_and_eszett(self):
        raw = "Über große Straße, Öl und Äpfel."
        assert normalize_german_text(raw) == "über große straße öl und äpfel"

    def test_unicode_nfd_to_nfc_equivalence(self):
        # Decomposed 'ü' (u + combining diaeresis) should match precomposed 'ü'
        nfd = "u\u0308ber"
        nfc = "über"
        assert normalize_german_text(nfd) == normalize_german_text(nfc) == "über"

    def test_hyphens_and_whitespace(self):
        raw = "  Nord-Ostsee-Kanal  —  sehr   schön!  "
        assert normalize_german_text(raw) == "nord ostsee kanal sehr schön"

    def test_empty_and_punctuation_only(self):
        assert normalize_german_text("") == ""
        assert normalize_german_text("... !!! ---") == ""

    def test_keeps_digits(self):
        assert normalize_german_text("Im Jahr 2026 waren es 15 Personen.") == (
            "im jahr 2026 waren es 15 personen"
        )


class TestWerMetrics:
    def test_perfect_match_after_normalization(self):
        refs = ["hallo welt", "das ist ein test"]
        preds = ["Hallo, Welt!", "Das ist ein Test."]
        norm_res = compute_wer_metrics(refs, preds, normalizer=normalize_german_text)
        raw_res = compute_wer_metrics(refs, preds, normalizer=None)

        assert norm_res.wer == pytest.approx(0.0)
        assert norm_res.wer_percent == pytest.approx(0.0)
        assert norm_res.num_samples == 2
        assert norm_res.num_reference_words == 6
        # Raw WER is dramatically higher purely from casing/punctuation
        assert raw_res.wer > 0.5

    def test_known_substitution_deletion_insertion(self):
        # ref: "der hund läuft schnell" (4 words)
        # pred: "der katze läuft" -> 1 substitution (hund->katze), 1 deletion (schnell) => 2/4 = 0.5
        res = compute_wer_metrics(["der hund läuft schnell"], ["der katze läuft"])
        assert res.wer == pytest.approx(0.5)
        assert res.substitutions == 1
        assert res.deletions == 1
        assert res.insertions == 0
        assert res.hits == 2

    def test_skips_empty_references(self):
        res = compute_wer_metrics(["", "hallo welt"], ["etwas", "Hallo Welt!"])
        assert res.num_samples == 1
        assert res.skipped_empty_refs == 1
        assert res.wer == pytest.approx(0.0)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_wer_metrics(["eins"], ["eins", "zwei"])

    def test_single_sample_wer(self):
        assert compute_sample_wer("ein haus", "Ein Haus.") == pytest.approx(0.0)
        assert compute_sample_wer("ein haus", "ein baum") == pytest.approx(0.5)

    def test_format_wer_table(self):
        table = format_wer_table(
            [
                {
                    "model": "whisper-small",
                    "dataset": "MLS-de",
                    "norm_wer_pct": 12.34,
                    "raw_wer_pct": 34.56,
                    "num_samples": 500,
                }
            ]
        )
        assert "whisper-small" in table
        assert "12.34" in table
        assert "34.56" in table


class TestDataUtils:
    def test_is_valid_utterance_bounds(self):
        assert is_valid_utterance(10.0, "hallo welt") is True
        assert is_valid_utterance(0.49, "hallo") is False
        assert is_valid_utterance(30.01, "hallo") is False
        assert is_valid_utterance(5.0, "   ") is False
        assert is_valid_utterance(5.0, "a" * 1001) is False

    def test_select_fixed_indices_deterministic(self):
        idx1 = select_fixed_indices(1000, 50, seed=42)
        idx2 = select_fixed_indices(1000, 50, seed=42)
        assert idx1 == idx2
        assert len(idx1) == 50
        assert idx1 == sorted(idx1)
        assert select_fixed_indices(10, 50, seed=42) == list(range(10))

    def test_summarize_durations(self):
        stats = summarize_durations([10.0, 20.0, 30.0])
        assert stats["count"] == 3
        assert stats["min_sec"] == 10.0
        assert stats["mean_sec"] == 20.0
        assert stats["max_sec"] == 30.0
        assert stats["total_hours"] == pytest.approx(60.0 / 3600.0, abs=1e-3)
        assert summarize_durations([])["count"] == 0
