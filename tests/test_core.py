"""Unit tests for pure-Python text normalization, WER helpers, and data filtering."""

import pytest

from src.data_utils import (
    find_transcript_overlap,
    is_valid_utterance,
    select_fixed_indices,
    summarize_durations,
)
from src.metrics import (
    compare_predictions_per_sentence,
    compute_sample_wer,
    compute_wer_metrics,
    count_quote_repetition_loops,
    format_wer_table,
    has_quote_repetition_loop,
)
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

    def test_compare_predictions_per_sentence(self):
        refs = ["ein haus", "der hund läuft", "guten tag"]
        base_preds = ["ein baum", "der hund läuft", "guten morgen"]
        cand_preds = ["Ein Haus.", "der katze läuft", "Guten Morgen!"]
        res = compare_predictions_per_sentence(refs, base_preds, cand_preds)
        assert res == {"total": 3, "better": 1, "worse": 1, "tied": 1}

    def test_compare_predictions_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compare_predictions_per_sentence(["a"], ["a"], ["a", "b"])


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

    def test_find_transcript_overlap_raw_and_normalized(self):
        a = ["Hallo, Welt!", "Ein anderer Satz."]
        b = ["hallo welt", "Kein Treffer."]
        assert find_transcript_overlap(a, b, normalizer=None) == set()
        assert find_transcript_overlap(a, b, normalizer=normalize_german_text) == {"hallo welt"}
        assert find_transcript_overlap(["  eins  "], ["eins"], normalizer=None) == {"eins"}


class TestInferenceHandlerIO:
    def test_input_fn_wav_and_resampling(self):
        import base64
        import io
        import json
        import sys
        from pathlib import Path

        import numpy as np
        import soundfile as sf

        code_dir = str(Path("deploy/code").resolve())
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        import inference  # type: ignore

        # Create 0.5 s stereo 32 kHz sine wave -> should resample to 16 kHz mono (8000 samples)
        t = np.linspace(0.0, 0.5, 16000, endpoint=False, dtype=np.float32)
        stereo = np.stack([0.2 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
        buf = io.BytesIO()
        sf.write(buf, stereo, 32000, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()

        parsed = inference.input_fn(wav_bytes, content_type="audio/wav")
        assert parsed["waveform"].ndim == 1
        assert abs(len(parsed["waveform"]) - 8000) <= 2
        assert parsed["duration_sec"] == pytest.approx(0.5, abs=0.01)
        assert parsed["language"] == "german"

        # JSON base64 input
        payload = json.dumps({"audio_base64": base64.b64encode(wav_bytes).decode("ascii")}).encode("utf-8")
        parsed_json = inference.input_fn(payload, content_type="application/json")
        assert abs(len(parsed_json["waveform"]) - 8000) <= 2

        body = inference.output_fn({"text": "über grüße"})
        assert isinstance(body, str)
        assert json.loads(body)["text"] == "über grüße"

    def test_predict_fn_uses_guard_settings(self):
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        import numpy as np
        import torch

        code_dir = str(Path("deploy/code").resolve())
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        import inference  # type: ignore

        captured: dict = {}

        class DummyModel:
            def generate(self, input_features, **kwargs):
                captured["shape"] = tuple(input_features.shape)
                captured["kwargs"] = kwargs
                return torch.tensor([[1, 2, 3]])

        class DummyFeatureExtractor:
            def __call__(self, waveform, sampling_rate, return_tensors):
                return SimpleNamespace(input_features=torch.zeros((1, 80, 3000)))

        class DummyTokenizer:
            def batch_decode(self, ids, skip_special_tokens=True):
                return ["  Hallo Welt! "]

        bundle = {
            "model": DummyModel(),
            "processor": SimpleNamespace(
                feature_extractor=DummyFeatureExtractor(),
                tokenizer=DummyTokenizer(),
            ),
            "device": "cpu",
            "dtype": torch.float32,
        }
        result = inference.predict_fn(
            {
                "waveform": np.zeros(16000, dtype=np.float32),
                "duration_sec": 1.0,
                "language": "german",
                "task": "transcribe",
            },
            bundle,
        )
        assert result["text"] == "Hallo Welt!"
        kw = captured["kwargs"]
        assert kw["language"] == "german"
        assert kw["task"] == "transcribe"
        assert kw["max_new_tokens"] == 225
        assert kw["num_beams"] == 1
        assert kw["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        assert kw["compression_ratio_threshold"] == 1.35
        assert kw["logprob_threshold"] == -1.0
        assert kw["return_timestamps"] is False
        assert "do_sample" not in kw


class TestQuoteLoopAndGuardHelpers:
    def test_quote_repetition_loop_detection(self):
        assert has_quote_repetition_loop('„Hallo“, sagte er.') is False
        assert has_quote_repetition_loop('"""""') is False
        assert has_quote_repetition_loop('""""""') is True
        assert has_quote_repetition_loop('„Am Morgen „ „ „ „ „ “ “ “') is True
        assert has_quote_repetition_loop('„Ich bereue nichts““““““““') is True
        assert count_quote_repetition_loops(["normaler Satz", '""""""', '„ „ „ “ “ “']) == 2

    def test_fallback_tracker_batch_reduction(self):
        from src.evaluate_asr import FallbackTracker

        temps = (0.0, 0.2, 0.4, 0.6)
        tracker = FallbackTracker(batch_size=4, temperatures=temps)
        # Round 0 (t=0.0): items 1 and 3 need fallback
        tracker.record(0, 0.0, False)
        tracker.record(1, 0.0, True)
        tracker.record(2, 0.0, False)
        tracker.record(3, 0.0, True)
        # Round 1 (t=0.2): reduced batch [orig 1, orig 3]; orig 1 recovers, orig 3 still needs fallback
        tracker.record(0, 0.2, False)
        tracker.record(1, 0.2, True)
        # Round 2 (t=0.4): reduced batch [orig 3]; recovers
        tracker.record(0, 0.4, False)

        assert tracker.fallback_triggered == [False, True, False, True]
        assert tracker.final_temperature == [0.0, 0.2, 0.0, 0.4]
        assert tracker.num_retries == [0, 1, 0, 2]

    def test_fallback_tracker_exhausts_all_temperatures(self):
        from src.evaluate_asr import FallbackTracker

        temps = (0.0, 0.2, 0.4)
        tracker = FallbackTracker(batch_size=1, temperatures=temps)
        tracker.record(0, 0.0, True)
        tracker.record(0, 0.2, True)
        tracker.record(0, 0.4, True)

        assert tracker.fallback_triggered == [True]
        assert tracker.final_temperature == [0.4]
        assert tracker.num_retries == [2]

    def test_build_generate_kwargs_greedy_vs_guard(self):
        from src.evaluate_asr import (
            GUARD_COMPRESSION_RATIO_THRESHOLD,
            GUARD_LOGPROB_THRESHOLD,
            GUARD_TEMPERATURES,
            build_generate_kwargs,
        )

        greedy = build_generate_kwargs(repetition_guard=False)
        assert greedy["do_sample"] is False
        assert greedy["num_beams"] == 1
        assert "temperature" not in greedy
        assert "compression_ratio_threshold" not in greedy

        guarded = build_generate_kwargs(repetition_guard=True)
        assert "do_sample" not in guarded
        assert guarded["num_beams"] == 1
        assert guarded["temperature"] == GUARD_TEMPERATURES
        assert guarded["compression_ratio_threshold"] == GUARD_COMPRESSION_RATIO_THRESHOLD
        assert guarded["logprob_threshold"] == GUARD_LOGPROB_THRESHOLD
        assert guarded["return_timestamps"] is False


