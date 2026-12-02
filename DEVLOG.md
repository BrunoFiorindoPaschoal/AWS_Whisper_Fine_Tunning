# Development Log

Chronological log of setup, design decisions, experiments, failures, and measured results.

## 2026-12-02 — Phase 0: Repository Initialization & Workspace Layout

### Hardware & Environment Inventory
- **OS**: Windows (PowerShell)
- **Python**: 3.12.10 (global interpreter)
- **GPU**: NVIDIA GeForce RTX 2060, 6144 MiB VRAM, driver 595.79 (Turing architecture — supports FP16, no native BF16)
- **Storage**:
  - `C:\`: 9.98 GB free — reserved strictly for this lightweight Git repository (`C:\Users\bhfpa\Desktop\Bruno\Cloud_FineTuning`).
  - `D:\`: 556.42 GB free — all heavy artifacts (`.venv`, Hugging Face cache, pip cache, downloaded datasets, training checkpoints, merged model, logs) go under `D:\Cloud_FineTuning_work`.

### Decision: Split Code Repository (C:) and Working Artifacts (D:)
- **Options considered**:
  1. Put the repository and `.venv`/caches together on `C:\`.
  2. Put the repository on `C:\` and redirect `.venv`, `HF_HOME`, `PIP_CACHE_DIR`, `TORCH_HOME`, and `TEMP`/`TMP` to `D:\Cloud_FineTuning_work`.
- **Choice**: Option 2.
- **Reason**: PyTorch with CUDA plus Whisper weights and German speech datasets easily exceed 10 GB and would fill `C:\`. Keeping only code, configs, small metrics files, and documentation in the Git repo protects disk space and prevents accidental commits of binary blobs.
- **Rejected**: Option 1 (would exhaust `C:\` immediately during PyTorch installation).

### Actions
- Initialized Git repository (`git init`) and added `.gitignore` covering virtualenvs, model weights, audio files, caches, and credentials before installing any dependencies.
- Created skeleton `README.md` and started `DEVLOG.md`.

### Virtual Environment & Package Pinning
- Created venv at `D:\Cloud_FineTuning_work\.venv` with `TMP`, `TEMP`, `PIP_CACHE_DIR`, `HF_HOME`, and `TORCH_HOME` redirected to `D:\Cloud_FineTuning_work`.
- Installed `torch==2.6.0+cu124` from the PyTorch CUDA 12.4 wheel index and verified `torch.cuda.is_available() == True` on `NVIDIA GeForce RTX 2060`.
- Installed and pinned (`requirements.txt`): `transformers==4.57.6`, `peft==0.22.0`, `datasets==3.6.0`, `accelerate==1.16.0`, `evaluate==0.4.6`, `jiwer==4.0.0`, `soundfile==0.14.0`, `librosa==1.0.1`, `boto3==1.44.17`, `sagemaker==2.257.7`, `awscli==1.46.3`.
- **Decision: Pin `datasets==3.6.0` (<4.0) and `sagemaker==2.257.7` (<3.0)**
  - *Reason for `datasets<4.0`*: `datasets` 4.x migrated audio decoding to `torchcodec`, which requires system FFmpeg shared DLLs on Windows, and dropped dataset loading scripts needed by `google/fleurs`. `datasets==3.6.0` decodes audio cleanly via `soundfile`/`librosa` on Windows and supports both Parquet datasets and loading scripts.
  - *Reason for `sagemaker<3.0`*: SageMaker Python SDK v3 introduced breaking API changes; pinning v2 (`2.257.7`) gives a stable, well-documented `HuggingFaceModel` + `ServerlessInferenceConfig` API.

### Dataset Verification & Pitfalls Caught
1. **`facebook/multilingual_librispeech` (config `german`, Parquet)**:
   - Confirmed login-free access. Contains 63 train shards (469,942 clips, 31.05 GB), 1 `dev` shard (3,469 clips, 0.22 GB), and 1 `test` shard (3,394 clips, 0.23 GB).
   - **Pitfall 1 caught (single-speaker shard ordering)**: An initial streaming test with `.shuffle(seed=42, buffer_size=500)` pulled 6,000 clips from a single Parquet shard (~7,500 clips/shard grouped by narrator) and yielded only **1 unique speaker**. Training on a single narrator would severely overfit to one voice.
   - **Pitfall 2 caught (eager multi-shard download)**: Calling non-streaming `load_dataset("facebook/multilingual_librispeech", "german", split="dev")` triggered downloading all 63 Parquet files (31 GB).
   - **Fix**: Updated `src/prepare_data.py` to stream directly from individual Parquet URLs: 300 clips from each of 20 evenly spaced `train` shards (`[0, 3, 7, ..., 62]`) shuffled deterministically (`seed=42`), and single-file downloads for `dev-00000-of-00001.parquet` and `test-00000-of-00001.parquet`.
2. **`google/fleurs` (config `de_de`, out-of-domain test set)**:
   - Confirmed login-free access. Attempting `revision="refs/convert/parquet"` failed with `ValueError: BuilderConfig 'de_de' not found. Available: ['default']`. Loading with `trust_remote_code=True` on `datasets==3.6.0` succeeded and cached all splits locally on `D:`.
   - Filtered 21 of 862 test utterances exceeding Whisper's 30.0 s window, leaving **841 valid clips (2.948 h)**.

### Final Prepared Dataset Splits (saved to `D:\Cloud_FineTuning_work\data\`, ID manifests in `results/splits/`)
- **Training (`mls_train_25h`)**: 6,000 clips, **24.79 h**, 16 unique speakers, mean 14.87 s (max 20.0 s). Chosen as ~25 h to stay well within the 20–40 h target, keep disk footprint small (~400 MB compressed Opus in Arrow), and allow 2 full epochs (~750 steps at effective batch 16) plus a rank ablation within our 2–4 hour RTX 2060 training budget.
- **Validation (`mls_val_300`)**: 300 fixed clips from MLS `dev`, **1.228 h**, 30 unique speakers (`seed=42`).
- **In-domain test (`mls_test_500`)**: 500 fixed clips from MLS `test`, **2.089 h**, 30 unique speakers (`seed=42`).
- **Out-of-domain test (`fleurs_test`)**: 841 valid clips from FLEURS `de_de` `test`, **2.948 h** (uses `raw_transcription` as reference so raw vs. normalized WER comparison is meaningful).

### Core Utilities & Unit Tests
- Implemented `src/text_norm.py` (deterministic German text normalizer preserving `ä, ö, ü, ß` and Unicode NFC), `src/metrics.py` (WER + error breakdown via `jiwer`), `src/data_utils.py` (duration/transcript filtering and fixed index sampling), `src/evaluate_asr.py`, and `src/train_lora.py`.
- Added 15 unit tests in `tests/test_core.py`; all 15 pass (`pytest -v`).

## 2026-12-02 — Phase 1: Baseline Evaluation (`openai/whisper-small`)

Evaluated unchanged `openai/whisper-small` (FP16, `language="german"`, `task="transcribe"`, greedy decoding, batch size 16) on both fixed test splits.

### Measured Baseline Results (`results/baseline_summary.json`)
| Test Set | Samples | Audio (h) | Normalized WER (%) | Whisper BasicNorm WER (%) | Raw WER (%) | Eval Time (s) | Peak VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MLS German `test` (in-domain) | 500 | 2.089 | **11.80** | 11.84 | 43.91 | 90.26 | 1470.1 |
| FLEURS `de_de` `test` (out-of-domain) | 841 | 2.948 | **9.78** | 11.74 | 14.42 | 97.60 | 1468.3 |

### Key Observations
- **Why text normalization is essential**: On MLS German, raw WER is **43.91%** while normalized WER is **11.80%** (+32.11 pp inflation). Whisper outputs cased, punctuated German (including guillemets `»...«`, commas, periods, and capitalized nouns), whereas MLS reference transcripts are lowercase without punctuation. On FLEURS (`raw_transcription` is cased and punctuated), raw WER is only +4.64 pp above normalized WER (14.42% vs. 9.78%), mainly from minor punctuation/casing differences (e.g., `Sie` vs. `sie`, `;` vs. `.`, `T-Rex` vs. `T. Rex`).
- **Normalizer difference on FLEURS**: Our `normalize_german_text` yields 9.78% vs. 11.74% for Whisper's `BasicTextNormalizer(remove_diacritics=False)` because `normalize_german_text` replaces hyphens with spaces (treating `T-Rex` and `T. Rex` consistently as `t rex` and handling German hyphenated compounds uniformly). We use `normalize_german_text` identically for every baseline and fine-tuned run.
- **Room for improvement on MLS**: Sample inspection reveals genuine acoustic/orthographic errors on older German audiobook vocabulary and 19th-century literary phrasing (e.g., `"epochemachende"` -> `"ebog machende"`, `"verrät"` -> `"freht"`, `"diener"` -> `"Däner"`). This gives LoRA clear room to improve on MLS while FLEURS serves as our out-of-domain canary for catastrophic forgetting.


