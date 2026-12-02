"""Prepare fixed, deterministic German ASR datasets on D: and save split IDs to repo.

Datasets (all publicly accessible without Hugging Face login):
- Training:   facebook/multilingual_librispeech (german, train) -> ~25 h subset (6000 clips)
              sampled evenly across 20 of the 63 train parquet shards for speaker diversity
- Validation: facebook/multilingual_librispeech (german, dev)   -> 300 fixed clips
- Test 1:     facebook/multilingual_librispeech (german, test)  -> 500 fixed clips (in-domain)
- Test 2:     google/fleurs (de_de, test)                       -> full valid test split (out-of-domain)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from datasets import Audio, Dataset, Features, Value, load_dataset, load_from_disk

from src.data_utils import (
    find_transcript_overlap,
    is_valid_utterance,
    select_fixed_indices,
    summarize_durations,
)
from src.text_norm import normalize_german_text

DEFAULT_WORK_DATA_DIR = Path(r"D:\Cloud_FineTuning_work\data")
DEFAULT_SPLITS_DIR = Path("results/splits")

MLS_BASE_URL = "https://huggingface.co/datasets/facebook/multilingual_librispeech/resolve/main/german"
MLS_NUM_TRAIN_SHARDS = 63

UNIFIED_FEATURES = Features(
    {
        "id": Value("string"),
        "audio": Audio(sampling_rate=16000, decode=False),
        "transcript": Value("string"),
        "duration_sec": Value("float32"),
        "speaker_id": Value("string"),
    }
)


def _save_manifest(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def prepare_mls_train(
    out_dir: Path,
    splits_dir: Path,
    num_shards: int = 20,
    per_shard: int = 300,
    seed: int = 42,
) -> dict:
    """Stream per_shard clips from num_shards evenly spaced MLS German train shards.

    MLS train shards are grouped by audiobook/speaker (~7,500 clips per shard).
    Reading sequentially from 1 shard yields only 1 narrator; streaming a slice
    from 20 evenly spaced shards across all 63 files provides ~25 hours of audio
    with broad speaker diversity while downloading only ~400 MB over HTTP ranges.
    """
    shard_indices = [
        int(round(i * (MLS_NUM_TRAIN_SHARDS - 1) / max(num_shards - 1, 1)))
        for i in range(num_shards)
    ]
    shard_indices = sorted(set(shard_indices))
    print(
        f"[MLS train] Streaming {per_shard} clips from each of {len(shard_indices)} shards "
        f"(indices={shard_indices})..."
    )

    records: list[dict] = []
    skipped = 0
    speakers: set[str] = set()

    for shard_idx in shard_indices:
        shard_file = f"train-{shard_idx:05d}-of-{MLS_NUM_TRAIN_SHARDS:05d}.parquet"
        url = f"{MLS_BASE_URL}/{shard_file}"
        stream = load_dataset("parquet", data_files=url, split="train", streaming=True)
        stream = stream.cast_column("audio", Audio(decode=False))

        taken = 0
        for ex in stream:
            dur = float(ex["audio_duration"])
            text = ex["transcript"] or ""
            if not is_valid_utterance(dur, text):
                skipped += 1
                continue
            records.append(
                {
                    "id": str(ex["id"]),
                    "audio": ex["audio"],
                    "transcript": text.strip(),
                    "duration_sec": dur,
                    "speaker_id": str(ex["speaker_id"]),
                }
            )
            speakers.add(str(ex["speaker_id"]))
            taken += 1
            if taken >= per_shard:
                break

        hrs = sum(r["duration_sec"] for r in records) / 3600.0
        print(
            f"  shard {shard_idx:02d}: +{taken} clips | total={len(records)} "
            f"({hrs:.2f} h, {len(speakers)} unique speakers)"
        )

    # Shuffle the collected training records deterministically so batches mix speakers
    rng = random.Random(seed)
    rng.shuffle(records)

    ds = Dataset.from_list(records, features=UNIFIED_FEATURES)
    save_path = out_dir / "mls_train_25h"
    ds.save_to_disk(str(save_path))

    stats = summarize_durations([r["duration_sec"] for r in records])
    manifest = {
        "dataset": "facebook/multilingual_librispeech",
        "config": "german",
        "split": "train",
        "seed": seed,
        "shard_indices": shard_indices,
        "per_shard_target": per_shard,
        "skipped_invalid": skipped,
        "unique_speakers": len(speakers),
        "duration_stats": stats,
        "sample_ids": [r["id"] for r in records],
    }
    _save_manifest(splits_dir / "mls_train_ids.json", manifest)
    print(
        f"[MLS train] Saved {len(records)} clips ({stats['total_hours']} h, "
        f"{len(speakers)} speakers) -> {save_path}"
    )
    return manifest


def prepare_mls_eval_split(
    split_name: str,
    parquet_filename: str,
    target_samples: int,
    save_name: str,
    manifest_name: str,
    out_dir: Path,
    splits_dir: Path,
    seed: int = 42,
) -> dict:
    """Download a single MLS German dev or test parquet shard and save a fixed subset."""
    url = f"{MLS_BASE_URL}/{parquet_filename}"
    print(f"[MLS {split_name}] Downloading single shard {parquet_filename}...")
    ds_raw = load_dataset("parquet", data_files=url, split="train")
    ds_raw = ds_raw.cast_column("audio", Audio(decode=False))

    valid_indices: list[int] = []
    skipped = 0
    for idx in range(len(ds_raw)):
        dur = float(ds_raw[idx]["audio_duration"])
        text = ds_raw[idx]["transcript"] or ""
        if is_valid_utterance(dur, text):
            valid_indices.append(idx)
        else:
            skipped += 1

    chosen_positions = select_fixed_indices(len(valid_indices), target_samples, seed=seed)
    chosen_indices = [valid_indices[p] for p in chosen_positions]

    records: list[dict] = []
    speakers: set[str] = set()
    for idx in chosen_indices:
        ex = ds_raw[idx]
        records.append(
            {
                "id": str(ex["id"]),
                "audio": ex["audio"],
                "transcript": ex["transcript"].strip(),
                "duration_sec": float(ex["audio_duration"]),
                "speaker_id": str(ex["speaker_id"]),
            }
        )
        speakers.add(str(ex["speaker_id"]))

    ds_out = Dataset.from_list(records, features=UNIFIED_FEATURES)
    save_path = out_dir / save_name
    ds_out.save_to_disk(str(save_path))

    stats = summarize_durations([r["duration_sec"] for r in records])
    manifest = {
        "dataset": "facebook/multilingual_librispeech",
        "config": "german",
        "split": split_name,
        "seed": seed,
        "total_split_size": len(ds_raw),
        "valid_pool_size": len(valid_indices),
        "skipped_invalid": skipped,
        "unique_speakers": len(speakers),
        "duration_stats": stats,
        "sample_ids": [r["id"] for r in records],
    }
    _save_manifest(splits_dir / manifest_name, manifest)
    print(
        f"[MLS {split_name}] Saved {len(records)} clips ({stats['total_hours']} h, "
        f"{len(speakers)} speakers) -> {save_path}"
    )
    return manifest


def prepare_fleurs_test(
    out_dir: Path,
    splits_dir: Path,
) -> dict:
    """Prepare the out-of-domain Google FLEURS German test split."""
    print("[FLEURS de_de test] Loading cached split...")
    ds_raw = load_dataset("google/fleurs", "de_de", split="test", trust_remote_code=True)
    ds_raw = ds_raw.cast_column("audio", Audio(decode=False))

    records: list[dict] = []
    skipped = 0
    for idx in range(len(ds_raw)):
        ex = ds_raw[idx]
        dur = float(ex["num_samples"]) / 16000.0
        # Use raw_transcription (cased, punctuated) so raw vs normalized WER comparison is meaningful
        text = ex["raw_transcription"] or ex["transcription"] or ""
        if not is_valid_utterance(dur, text):
            skipped += 1
            continue
        records.append(
            {
                "id": f"fleurs_{ex['id']}_{idx}",
                "audio": ex["audio"],
                "transcript": text.strip(),
                "duration_sec": dur,
                "speaker_id": "unknown",
            }
        )

    ds_out = Dataset.from_list(records, features=UNIFIED_FEATURES)
    save_path = out_dir / "fleurs_test"
    ds_out.save_to_disk(str(save_path))

    stats = summarize_durations([r["duration_sec"] for r in records])
    manifest = {
        "dataset": "google/fleurs",
        "config": "de_de",
        "split": "test",
        "total_split_size": len(ds_raw),
        "skipped_invalid": skipped,
        "reference_field": "raw_transcription",
        "duration_stats": stats,
        "sample_ids": [r["id"] for r in records],
    }
    _save_manifest(splits_dir / "fleurs_test_ids.json", manifest)
    print(
        f"[FLEURS de_de test] Saved {len(records)} clips ({stats['total_hours']} h, "
        f"skipped={skipped}) -> {save_path}"
    )
    return manifest


def prepare_fleurs_train(
    out_dir: Path,
    splits_dir: Path,
    seed: int = 42,
) -> dict:
    """Prepare cased+punctuated Google FLEURS German train split using raw_transcription."""
    print("[FLEURS de_de train] Loading split (raw_transcription only)...")
    ds_raw = load_dataset("google/fleurs", "de_de", split="train", trust_remote_code=True)
    ds_raw = ds_raw.cast_column("audio", Audio(decode=False))

    has_speaker_col = "speaker_id" in ds_raw.column_names
    raw_ids = ds_raw["id"]
    raw_samples = ds_raw["num_samples"]
    raw_texts = ds_raw["raw_transcription"]
    raw_genders = ds_raw["gender"] if "gender" in ds_raw.column_names else ["unknown"] * len(ds_raw)
    raw_speakers = ds_raw["speaker_id"] if has_speaker_col else ["unknown"] * len(ds_raw)

    valid_indices: list[int] = []
    skipped = 0
    for idx in range(len(ds_raw)):
        dur = float(raw_samples[idx]) / 16000.0
        # Strictly use raw_transcription (cased, punctuated); never use lowercase transcription
        text = raw_texts[idx] or ""
        if is_valid_utterance(dur, text):
            valid_indices.append(idx)
        else:
            skipped += 1

    # Shuffle deterministically so training minibatches mix sentences and speakers
    rng = random.Random(seed)
    rng.shuffle(valid_indices)

    ids: list[str] = []
    transcripts: list[str] = []
    durations: list[float] = []
    speakers: list[str] = []
    sentence_ids: set[int] = set()
    gender_counts: dict[str, int] = {}

    for idx in valid_indices:
        ids.append(f"fleurs_{raw_ids[idx]}_{idx}")
        transcripts.append((raw_texts[idx] or "").strip())
        durations.append(float(raw_samples[idx]) / 16000.0)
        speakers.append(str(raw_speakers[idx]) if has_speaker_col else "unknown")
        sentence_ids.add(int(raw_ids[idx]))
        g_key = str(raw_genders[idx])
        gender_counts[g_key] = gender_counts.get(g_key, 0) + 1

    # Build disk-backed Arrow dataset without copying WAV bytes into Python lists
    drop_cols = [c for c in ds_raw.column_names if c != "audio"]
    ds_out = ds_raw.select(valid_indices).remove_columns(drop_cols)
    ds_out = ds_out.add_column("id", ids)
    ds_out = ds_out.add_column("transcript", transcripts)
    ds_out = ds_out.add_column("duration_sec", durations)
    ds_out = ds_out.add_column("speaker_id", speakers)
    ds_out = ds_out.select_columns(["id", "audio", "transcript", "duration_sec", "speaker_id"])
    ds_out = ds_out.cast(UNIFIED_FEATURES)

    save_path = out_dir / "fleurs_train"
    ds_out.save_to_disk(str(save_path))

    stats = summarize_durations(durations)
    manifest = {
        "dataset": "google/fleurs",
        "config": "de_de",
        "split": "train",
        "seed": seed,
        "total_split_size": len(ds_raw),
        "skipped_invalid": skipped,
        "reference_field": "raw_transcription",
        "speaker_info_available": has_speaker_col,
        "speaker_info_note": (
            "Dataset provides speaker_id"
            if has_speaker_col
            else "FLEURS de_de provides no speaker_id column (only binary gender metadata)"
        ),
        "unique_speakers": None,
        "unique_sentence_ids": len(sentence_ids),
        "gender_counts": gender_counts,
        "duration_stats": stats,
        "sample_ids": ids,
    }
    _save_manifest(splits_dir / "fleurs_train_ids.json", manifest)
    print(
        f"[FLEURS de_de train] Saved {len(ids)} clips ({stats['total_hours']} h, "
        f"{len(sentence_ids)} unique sentences, skipped={skipped}, "
        f"speaker_id_available={has_speaker_col}, gender_counts={gender_counts}) -> {save_path}"
    )
    return manifest


def prepare_fleurs_validation(
    out_dir: Path,
    splits_dir: Path,
    target_samples: int = 300,
    seed: int = 42,
) -> dict:
    """Prepare a fixed cased+punctuated Google FLEURS German validation subset."""
    print("[FLEURS de_de validation] Loading split (raw_transcription only)...")
    ds_raw = load_dataset("google/fleurs", "de_de", split="validation", trust_remote_code=True)
    ds_raw = ds_raw.cast_column("audio", Audio(decode=False))

    has_speaker_col = "speaker_id" in ds_raw.column_names
    raw_ids = ds_raw["id"]
    raw_samples = ds_raw["num_samples"]
    raw_texts = ds_raw["raw_transcription"]
    raw_genders = ds_raw["gender"] if "gender" in ds_raw.column_names else ["unknown"] * len(ds_raw)
    raw_speakers = ds_raw["speaker_id"] if has_speaker_col else ["unknown"] * len(ds_raw)

    valid_indices: list[int] = []
    skipped = 0
    for idx in range(len(ds_raw)):
        dur = float(raw_samples[idx]) / 16000.0
        text = raw_texts[idx] or ""
        if is_valid_utterance(dur, text):
            valid_indices.append(idx)
        else:
            skipped += 1

    chosen_positions = select_fixed_indices(len(valid_indices), target_samples, seed=seed)
    chosen_indices = [valid_indices[p] for p in chosen_positions]

    ids: list[str] = []
    transcripts: list[str] = []
    durations: list[float] = []
    speakers: list[str] = []
    sentence_ids: set[int] = set()
    gender_counts: dict[str, int] = {}

    for idx in chosen_indices:
        ids.append(f"fleurs_{raw_ids[idx]}_{idx}")
        transcripts.append((raw_texts[idx] or "").strip())
        durations.append(float(raw_samples[idx]) / 16000.0)
        speakers.append(str(raw_speakers[idx]) if has_speaker_col else "unknown")
        sentence_ids.add(int(raw_ids[idx]))
        g_key = str(raw_genders[idx])
        gender_counts[g_key] = gender_counts.get(g_key, 0) + 1

    drop_cols = [c for c in ds_raw.column_names if c != "audio"]
    ds_out = ds_raw.select(chosen_indices).remove_columns(drop_cols)
    ds_out = ds_out.add_column("id", ids)
    ds_out = ds_out.add_column("transcript", transcripts)
    ds_out = ds_out.add_column("duration_sec", durations)
    ds_out = ds_out.add_column("speaker_id", speakers)
    ds_out = ds_out.select_columns(["id", "audio", "transcript", "duration_sec", "speaker_id"])
    ds_out = ds_out.cast(UNIFIED_FEATURES)

    save_path = out_dir / "fleurs_val_300"
    ds_out.save_to_disk(str(save_path))

    stats = summarize_durations(durations)
    manifest = {
        "dataset": "google/fleurs",
        "config": "de_de",
        "split": "validation",
        "seed": seed,
        "total_split_size": len(ds_raw),
        "valid_pool_size": len(valid_indices),
        "skipped_invalid": skipped,
        "reference_field": "raw_transcription",
        "speaker_info_available": has_speaker_col,
        "speaker_info_note": (
            "Dataset provides speaker_id"
            if has_speaker_col
            else "FLEURS de_de provides no speaker_id column (only binary gender metadata)"
        ),
        "unique_speakers": None,
        "unique_sentence_ids": len(sentence_ids),
        "gender_counts": gender_counts,
        "duration_stats": stats,
        "sample_ids": ids,
    }
    _save_manifest(splits_dir / "fleurs_val_ids.json", manifest)
    print(
        f"[FLEURS de_de validation] Saved {len(ids)} clips ({stats['total_hours']} h, "
        f"{len(sentence_ids)} unique sentences, skipped={skipped}, "
        f"speaker_id_available={has_speaker_col}, gender_counts={gender_counts}) -> {save_path}"
    )
    return manifest


def verify_fleurs_disjointness(out_dir: Path) -> dict:
    """Verify transcript and sentence-ID disjointness across FLEURS train, val, and test."""
    train_ds = load_from_disk(str(out_dir / "fleurs_train"))
    val_ds = load_from_disk(str(out_dir / "fleurs_val_300"))
    test_ds = load_from_disk(str(out_dir / "fleurs_test"))

    def _sent_ids(ds) -> set[str]:
        return {str(uid).split("_")[1] for uid in ds["id"]}

    train_txt = list(train_ds["transcript"])
    val_txt = list(val_ds["transcript"])
    test_txt = list(test_ds["transcript"])

    report = {
        "train_vs_test_raw_overlap": len(find_transcript_overlap(train_txt, test_txt, normalizer=None)),
        "train_vs_test_norm_overlap": len(
            find_transcript_overlap(train_txt, test_txt, normalizer=normalize_german_text)
        ),
        "train_vs_test_sentence_id_overlap": len(_sent_ids(train_ds) & _sent_ids(test_ds)),
        "train_vs_val_raw_overlap": len(find_transcript_overlap(train_txt, val_txt, normalizer=None)),
        "train_vs_val_norm_overlap": len(
            find_transcript_overlap(train_txt, val_txt, normalizer=normalize_german_text)
        ),
        "train_vs_val_sentence_id_overlap": len(_sent_ids(train_ds) & _sent_ids(val_ds)),
        "val_vs_test_raw_overlap": len(find_transcript_overlap(val_txt, test_txt, normalizer=None)),
        "val_vs_test_norm_overlap": len(
            find_transcript_overlap(val_txt, test_txt, normalizer=normalize_german_text)
        ),
        "val_vs_test_sentence_id_overlap": len(_sent_ids(val_ds) & _sent_ids(test_ds)),
    }
    print("[FLEURS disjointness check]", json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare fixed German ASR splits.")
    parser.add_argument("--work-data-dir", type=Path, default=DEFAULT_WORK_DATA_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--num-train-shards", type=int, default=20)
    parser.add_argument("--per-shard", type=int, default=300)
    parser.add_argument("--val-samples", type=int, default=300)
    parser.add_argument("--mls-test-samples", type=int, default=500)
    parser.add_argument("--fleurs-val-samples", type=int, default=300)
    parser.add_argument(
        "--only-fleurs-exp2",
        action="store_true",
        help="Prepare only FLEURS de_de train and validation splits (without touching Exp 1 splits).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    args.work_data_dir.mkdir(parents=True, exist_ok=True)
    args.splits_dir.mkdir(parents=True, exist_ok=True)

    if args.only_fleurs_exp2:
        fleurs_summary = {
            "fleurs_train": prepare_fleurs_train(
                args.work_data_dir, args.splits_dir, seed=args.seed
            ),
            "fleurs_val": prepare_fleurs_validation(
                args.work_data_dir,
                args.splits_dir,
                target_samples=args.fleurs_val_samples,
                seed=args.seed,
            ),
        }
        disjoint = verify_fleurs_disjointness(args.work_data_dir)
        overview = {
            "splits": {
                k: {
                    "count": v["duration_stats"]["count"],
                    "total_hours": v["duration_stats"]["total_hours"],
                    "mean_sec": v["duration_stats"]["mean_sec"],
                    "max_sec": v["duration_stats"]["max_sec"],
                    "skipped_invalid": v["skipped_invalid"],
                    "unique_speakers": v.get("unique_speakers"),
                    "speaker_info_available": v.get("speaker_info_available"),
                    "unique_sentence_ids": v.get("unique_sentence_ids"),
                    "gender_counts": v.get("gender_counts"),
                }
                for k, v in fleurs_summary.items()
            },
            "disjointness": disjoint,
        }
        _save_manifest(args.splits_dir / "fleurs_exp2_summary.json", overview)
        print("\n=== Experiment 2 FLEURS Split Summary ===")
        print(json.dumps(overview, indent=2))
        return

    summary = {
        "mls_train": prepare_mls_train(
            args.work_data_dir,
            args.splits_dir,
            num_shards=args.num_train_shards,
            per_shard=args.per_shard,
            seed=args.seed,
        ),
        "mls_val": prepare_mls_eval_split(
            "dev",
            "dev-00000-of-00001.parquet",
            args.val_samples,
            "mls_val_300",
            "mls_val_ids.json",
            args.work_data_dir,
            args.splits_dir,
            seed=args.seed,
        ),
        "mls_test": prepare_mls_eval_split(
            "test",
            "test-00000-of-00001.parquet",
            args.mls_test_samples,
            "mls_test_500",
            "mls_test_ids.json",
            args.work_data_dir,
            args.splits_dir,
            seed=args.seed,
        ),
        "fleurs_test": prepare_fleurs_test(args.work_data_dir, args.splits_dir),
    }

    overview = {
        k: {
            "count": v["duration_stats"]["count"],
            "total_hours": v["duration_stats"]["total_hours"],
            "mean_sec": v["duration_stats"]["mean_sec"],
            "max_sec": v["duration_stats"]["max_sec"],
            "skipped_invalid": v["skipped_invalid"],
            "unique_speakers": v.get("unique_speakers"),
        }
        for k, v in summary.items()
    }
    _save_manifest(args.splits_dir / "splits_summary.json", overview)
    print("\n=== Split Preparation Summary ===")
    print(json.dumps(overview, indent=2))


if __name__ == "__main__":
    main()
