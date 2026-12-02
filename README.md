# German Speech Recognition: Whisper-Small LoRA Fine-Tuning & AWS Serverless Inference

An end-to-end machine learning engineering and cloud deployment portfolio project demonstrating:
1. **Parameter-Efficient Fine-Tuning (LoRA)** of `openai/whisper-small` (241.7M parameters) for German automatic speech recognition (ASR) on a single 6 GB consumer GPU (**NVIDIA RTX 2060**, FP16 + gradient checkpointing), including a controlled **alpha scaling check** and **rank ablation (`r=32` vs. `r=8`)**.
2. **AWS SageMaker Serverless Inference** deployment (`eu-north-1`, CPU 3072 MB, max concurrency 1, pay-per-request, least-privilege IAM role, S3 model artifact storage, and automated teardown), verified locally on CPU and live on AWS.
3. **Beginner-friendly technical documentation**: [`docs/LEARNING_NOTES.md`](docs/LEARNING_NOTES.md), [`docs/DEPLOY.md`](docs/DEPLOY.md), and [`DEVLOG.md`](DEVLOG.md).

---

## Results Summary (All Measured Values)

Evaluated on two fixed German test sets using identical deterministic text normalization ([`src/text_norm.py`](src/text_norm.py), preserving German `ä, ö, ü, ß`) and greedy decoding (`language="german"`, `task="transcribe"`):
- **MLS German test (`mls_test_500`)**: 500 fixed utterances (2.089 h, 30 speakers, `seed=42`) from `facebook/multilingual_librispeech` (`german`, `test`) — in-domain for Experiment 1, out-of-domain for Experiment 2.
- **FLEURS German test (`fleurs_test`)**: 841 valid utterances <= 30 s (2.948 h) from `google/fleurs` (`de_de`, `test`) — out-of-domain for Experiment 1, in-domain for Experiment 2 (verified 0 transcript/sentence overlap with `fleurs_train`).

| Experiment / Model | Training Data & Label Style | Trainable / Total Params | Adapter Size | Train Time (RTX 2060) | Peak VRAM | MLS `test` Norm WER (%) | MLS `test` Raw WER (%) | FLEURS `de_de` Norm WER (%) | FLEURS `de_de` Raw WER (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** `openai/whisper-small` | Pretrained only (cased, punctuated) | 0 / 241,734,912 (0.00%) | 922.15 MB FP32 / 461.07 MB FP16 | — | 1,470.1 MB *(eval)* | **11.80** | 43.91 | 9.78 | 14.42 |
| **Exp 1: LoRA `r=32, α=16`** (`q_proj, v_proj`) | MLS German train (24.79 h, **lowercase, no punct.**) | 3,538,944 / 245,273,856 (**1.44%**) | **13.52 MB** | 44.58 min | 2,931.8 MB | 13.73 (+1.93 pp) | 13.92 | 14.17 (+4.39 pp) | 47.60 |
| **Exp 1: LoRA `r=8, α=4`** (`q_proj, v_proj`) | MLS German train (24.79 h, **lowercase, no punct.**) | 884,736 / 242,619,648 (**0.36%**) | **3.39 MB** | 42.92 min | 2,901.4 MB | 13.79 (+1.99 pp) | 14.77 | 13.43 (+3.65 pp) | 41.39 |
| **Exp 2: LoRA `r=32, α=16`** (`q_proj, v_proj`) | FLEURS `de_de` train (9.00 h, **cased, punctuated**) | 3,538,944 / 245,273,856 (**1.44%**) | **13.52 MB** | 34.97 min | 2,931.8 MB | 13.24 (+1.44 pp) | 48.26 | **9.40** (-0.38 pp) | **13.67** |

Source files: [`results/baseline_summary.json`](results/baseline_summary.json), [`results/lora_r32_a16_summary.json`](results/lora_r32_a16_summary.json), [`results/lora_r32_a16_train_summary.json`](results/lora_r32_a16_train_summary.json), [`results/lora_r8_a4_summary.json`](results/lora_r8_a4_summary.json), [`results/lora_r8_a4_train_summary.json`](results/lora_r8_a4_train_summary.json), [`results/exp2_fleurs_r32_a16_summary.json`](results/exp2_fleurs_r32_a16_summary.json), [`results/exp2_fleurs_r32_a16_train_summary.json`](results/exp2_fleurs_r32_a16_train_summary.json), [`results/exp2_fleurs_r32_a16_error_analysis.json`](results/exp2_fleurs_r32_a16_error_analysis.json), [`results/exp1_style_nll_check.json`](results/exp1_style_nll_check.json), [`results/exp2_fleurs_r32_a16_style_nll_check.json`](results/exp2_fleurs_r32_a16_style_nll_check.json).

### Core Lesson: Target Text Style Must Match the Pretrained Model's Style

Whisper was pretrained exclusively on cased, punctuated transcripts — Radford et al. (arXiv:2212.04356, Section 2.1 *Data Processing*) explicitly filtered out all-lowercase and all-uppercase transcripts as likely machine-generated. Scoring the first 300 `fleurs_test` sentences with [`scripts/style_nll_check.py`](scripts/style_nll_check.py) confirms this directly: base `whisper-small` assigns `0.651` nats/word to cased+punctuated German vs. `1.015` nats/word to lowercase unpunctuated text. In Experiment 1, training on 100% lowercase MLS labels forced the decoder off its native style; it learned lowercase formatting (`0.691` nats/word) at the cost of forgetting cased German (`0.836`) and introducing hundreds of phonetic substitution errors (MLS `1595 -> 1909`, FLEURS `1339 -> 1877`), worsening normalized WER on both test sets despite a 48% drop in validation loss. Changing **only** the training data to cased, punctuated FLEURS `raw_transcription` in Experiment 2 (identical `r=32, α=16` LoRA configuration) reversed the failure: cased NLL improved to `0.497` nats/word, FLEURS normalized WER beat the baseline (`9.78% -> 9.40%`, `172` sentences better vs. `126` worse), and out-of-domain MLS substitutions stayed flat (`1595 -> 1602`), with the remaining `+1.44 pp` MLS regression driven solely by 15 greedy-decoding quotation-mark repetition loops (`+259` deletions) rather than spelling degradation.

### Visual Summary

![Normalized vs Raw WER Comparison (Exp 1 & Exp 2)](results/wer_comparison_v2.png)

| Exp 1: LoRA `r=32, α=16` (MLS lower) | Exp 1: LoRA `r=8, α=4` (MLS lower) | Exp 2: LoRA `r=32, α=16` (FLEURS cased) |
| :---: | :---: | :---: |
| ![LoRA r=32 Curves](results/lora_r32_a16_curves.png) | ![LoRA r=8 Curves](results/lora_r8_a4_curves.png) | ![Exp 2 FLEURS Curves](results/exp2_fleurs_r32_a16_curves.png) |

---

## Key Empirical Findings (Honest Analysis)

1. **Why text normalization is mandatory in ASR**:
   On `mls_test_500`, unchanged `openai/whisper-small` has **43.91% raw WER** vs. **11.80% normalized WER** (+32.11 pp inflation) solely because Whisper outputs cased, punctuated German (`"»Das stimmt. Aber hören Sie!«"`) while MLS transcripts are lowercase and unpunctuated (`"das stimmt aber hören sie"`).
2. **Why LoRA on 24.79 h of lowercase MLS German did not beat baseline normalized WER**:
   - **German capitalization & BPE token shift**: In German, every noun is capitalized. Pretrained Whisper learned German nouns as capitalized BPE tokens over 680,000 hours of cased speech. Fine-tuning on 100% lowercase, unpunctuated MLS transcripts caused validation cross-entropy loss to fall **48%** (`0.532 -> 0.278`) and MLS raw WER to plunge (`43.91% -> 13.92%`), primarily by teaching the decoder to suppress capitals and punctuation — pushing it off its pretrained capitalized German BPE manifold onto noisier lowercase subword splits (e.g., `"Weltalls auf"` -> `"weltals alf"`).
   - **Strong baseline vs. narrow speaker pool**: `whisper-small` already scores 9.78% WER on FLEURS and 11.80% on MLS out of the box. Our 24.79 h training subset spans 16 LibriVox audiobook narrators, whereas `mls_test_500` contains 30 disjoint speakers and `fleurs_test` contains modern multi-microphone speech.
3. **Alpha scaling check (`α = 2r` hurts encoder–decoder speech models)**:
   In a controlled 150-step check on `mls_val_300` (`r=32`, `lr=2e-4`), `α=64` (scaling = 2.0) degraded validation WER more than `α=32` (scaling = 1.0) (**12.44%** vs. **12.15%**), and reducing to `α=16` (scaling = 0.5, `q_proj, v_proj`, `lr=1e-4`) improved further to **11.97%** ([`results/alpha_check_r32_a64_train_summary.json`](results/alpha_check_r32_a64_train_summary.json), [`results/alpha_check_r32_a32_train_summary.json`](results/alpha_check_r32_a32_train_summary.json)).
4. **Catastrophic forgetting & rank regularization (`r=8` vs. `r=32`)**:
   Fine-tuning degraded out-of-domain FLEURS normalized WER by **+4.39 pp** at `r=32` (`9.78% -> 14.17%`). Cutting rank 4× to `r=8` (0.36% trainable params, **3.39 MB** adapter) matched `r=32` within 0.06 pp on in-domain MLS (`13.79%` vs. `13.73%`) while **reducing out-of-domain forgetting on FLEURS by 0.74 pp** (`13.43%` vs. `14.17%`).

---

## AWS Serverless Deployment Status & Verification

- **Status**: **Deployed, tested live and torn down** on 2026-12-02 in `eu-north-1` (Stockholm), SageMaker Serverless, 3072 MB, max concurrency 1 (`results/aws_endpoint_test.json`).
  - Endpoint creation: 274 s until `InService`.
  - 3 FLEURS German clips (17.9 s, 8.4 s, 16.0 s of audio): **13.3 s** for the first (cold-start) request, **5.6 s** mean for the warm requests (5.0-5.7 s of that is model inference on CPU inside the container).
  - `deploy/teardown.py` deleted endpoint, endpoint config, model and IAM role and verified 0 endpoints remain; only the private S3 bucket with `model.tar.gz` is kept.
  - Four problems had to be solved on the way (region lock, serverless memory quota, inference script not picked up, response format); see the DEVLOG entry "Phase 3b".
- **Local end-to-end packaging & CPU verification**:
  - Merged `lora_r8_a4` into `openai/whisper-small` in FP16 and packaged `D:\Cloud_FineTuning_work\model.tar.gz` (**426.20 MB**) with `code/inference.py` and `code/requirements.txt`.
  - Verified the exact SageMaker handler (`deploy/code/inference.py`) on CPU (`results/local_cpu_handler_test.json`): **6.48 s** model load, and **5.29 s / 2.93 s / 3.51 s** end-to-end transcription on 3 real German WAV clips (17.94 s, 8.40 s, 16.02 s).
- **SageMaker DLC (`sagemaker==2.257.7`)**, same image in every region, here for `eu-north-1`:
  `763104351884.dkr.ecr.eu-north-1.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04`
- **Estimated AWS Cost**: well under $0.01 per test run (serverless bills per ms of compute; the per-second rate scales with memory, so 3072 MB costs about half of the 6144 MB rate quoted in DEPLOY.md; $0.00/hr idle) + ~$0.011/month to store `model.tar.gz` (426 MB) in S3 Standard — fully covered by AWS Free Plan credits ($100–$200). See [`docs/DEPLOY.md`](docs/DEPLOY.md) for exact commands, pricing citations, teardown verification, and the Docker/Lambda/ECR fallback.

### Architecture Sketch

```
┌──────────────────────────────┐
│  Local Workstation (RTX 2060)│
│  MLS German (24.8h) -> LoRA  │
│  merge_and_package.py        │
└──────────────┬───────────────┘
               │  model.tar.gz (426.2 MB FP16 + code/inference.py)
               ▼
┌──────────────────────────────┐      ┌─────────────────────────────────────┐
│  Amazon S3 (eu-north-1)      │─────▶│  SageMaker Serverless Endpoint      │
│  Private bucket (~$0.01/mo)  │      │  HF PyTorch 2.6 CPU DLC, 3072 MB    │
└──────────────────────────────┘      │  max_concurrency=1 ($0.00/hr idle)  │
                                      └─────────────────┬───────────────────┘
                                                        │  InvokeEndpoint (audio/wav)
                                                        ▼
                                      ┌─────────────────────────────────────┐
                                      │  Client (test_endpoint.py)          │
                                      │  JSON transcript + latency metrics  │
                                      └─────────────────────────────────────┘
```

---

## Reproduction Guide (Windows PowerShell)

All heavy artifacts (`.venv`, caches, datasets, checkpoints, `model.tar.gz`) live on `D:\Cloud_FineTuning_work` so `C:` remains clean.

```powershell
# 1. Create working dirs & venv on D:
$work = "D:\Cloud_FineTuning_work"
New-Item -ItemType Directory -Force -Path "$work\hf_cache","$work\pip_cache","$work\tmp","$work\torch_cache","$work\checkpoints","$work\merged_model","$work\data" | Out-Null
$env:HF_HOME = "$work\hf_cache"; $env:PIP_CACHE_DIR = "$work\pip_cache"; $env:TMP = "$work\tmp"; $env:TEMP = "$work\tmp"
python -m venv "$work\.venv"
$py = "$work\.venv\Scripts\python.exe"

# 2. Install CUDA PyTorch (RTX 2060 / CUDA 12.4) and pinned packages
& $py -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -r requirements.txt

# 3. Prepare fixed datasets (multi-shard MLS train 24.8h, MLS val 300, MLS test 500, FLEURS test 841)
& $py -m src.prepare_data

# 4. Run Phase 1 baseline evaluation
& $py -m src.evaluate_asr --tag baseline --splits mls_test_500 fleurs_test --batch-size 16

# 5. Experiment 1 — LoRA fine-tuning on lowercase MLS German (r=32 main + r=8 ablation)
& $py -m src.train_lora --run-name lora_r32_a16 --output-dir "$work\checkpoints\lora_r32_a16" --lora-r 32 --lora-alpha 16 --target-modules "q_proj,v_proj" --lr 1e-4 --max-steps 750 --eval-steps 150
& $py -m src.evaluate_asr --tag lora_r32_a16 --adapter-path "$work\checkpoints\lora_r32_a16\best_adapter"

& $py -m src.train_lora --run-name lora_r8_a4 --output-dir "$work\checkpoints\lora_r8_a4" --lora-r 8 --lora-alpha 4 --target-modules "q_proj,v_proj" --lr 1e-4 --max-steps 750 --eval-steps 150
& $py -m src.evaluate_asr --tag lora_r8_a4 --adapter-path "$work\checkpoints\lora_r8_a4\best_adapter"
& $py scripts/style_nll_check.py --adapter-path "$work\checkpoints\lora_r8_a4\best_adapter" --output-json results/exp1_style_nll_check.json

# 6. Experiment 2 — LoRA fine-tuning on cased+punctuated FLEURS de_de (raw_transcription)
& $py -m src.prepare_data --only-fleurs-exp2
& $py -m src.train_lora --run-name exp2_fleurs_r32_a16 --train-data "$work\data\fleurs_train" --val-data "$work\data\fleurs_val_300" --output-dir "$work\checkpoints\exp2_fleurs_r32_a16" --lora-r 32 --lora-alpha 16 --target-modules "q_proj,v_proj" --lr 1e-4 --max-steps 500 --eval-steps 50
& $py -m src.evaluate_asr --tag exp2_fleurs_r32_a16 --adapter-path "$work\checkpoints\exp2_fleurs_r32_a16\best_adapter"
& $py scripts/style_nll_check.py --adapter-path "$work\checkpoints\exp2_fleurs_r32_a16\best_adapter" --output-json results/exp2_fleurs_r32_a16_style_nll_check.json
& $py -m src.plot_results --output results/wer_comparison_v2.png

# 7. Merge, package model.tar.gz, and verify locally on CPU (then deploy on AWS via docs/DEPLOY.md)
& $py deploy/merge_and_package.py --adapter-path "$work\checkpoints\lora_r8_a4\best_adapter"
& $py deploy/test_endpoint.py --mode local

# 8. Run unit tests
& $py -m pytest -v
```

---

## Repository Layout

- `src/` — [`prepare_data.py`](src/prepare_data.py), [`data_utils.py`](src/data_utils.py), [`text_norm.py`](src/text_norm.py), [`metrics.py`](src/metrics.py), [`evaluate_asr.py`](src/evaluate_asr.py), [`train_lora.py`](src/train_lora.py), [`plot_results.py`](src/plot_results.py)
- `scripts/` — [`style_nll_check.py`](scripts/style_nll_check.py) (teacher-forced cased vs. lowercase NLL diagnostic)
- `deploy/` — [`merge_and_package.py`](deploy/merge_and_package.py), [`deploy_serverless.py`](deploy/deploy_serverless.py), [`test_endpoint.py`](deploy/test_endpoint.py), [`teardown.py`](deploy/teardown.py), [`code/inference.py`](deploy/code/inference.py), [`code/requirements.txt`](deploy/code/requirements.txt)
- `results/` — fixed sample ID manifests (`results/splits/`), JSON metrics, CSV predictions, error & NLL diagnostics, local/AWS handler reports, and PNG charts
- `tests/` — [`test_core.py`](tests/test_core.py) (19 unit tests)
- `docs/` — [`LEARNING_NOTES.md`](docs/LEARNING_NOTES.md) and [`DEPLOY.md`](docs/DEPLOY.md)
- [`DEVLOG.md`](DEVLOG.md) — chronological log of every decision, bug caught, and experiment result

## Limits & Recommended Next Steps

1. **Lowercase MLS targets vs. German orthography**: Restore capitalization and punctuation on MLS training transcripts (e.g., via a German truecaser/punctuator) or train on cased German speech so LoRA does not fight Whisper's pretrained capitalized German BPE vocabulary.
2. **Narrow narrator coverage**: Expand from 16 narrators (24.8 h) to a broader multi-speaker / multi-domain set, or focus LoRA on a domain where Whisper-small is genuinely weak (e.g., noisy robotics commands, medical/engineering terminology, or regional dialects).
3. **Cost check**: after a few days, compare the real charges in AWS Cost Explorer with the estimate.
