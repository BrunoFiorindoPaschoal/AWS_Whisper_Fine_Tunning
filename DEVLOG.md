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
