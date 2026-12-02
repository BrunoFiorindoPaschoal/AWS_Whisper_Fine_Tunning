# German Speech Recognition: Whisper-Small LoRA Fine-Tuning & AWS Serverless Inference

An end-to-end machine learning engineering and cloud deployment portfolio project demonstrating:
1. **Parameter-Efficient Fine-Tuning (LoRA)** of `openai/whisper-small` (241.7M parameters) for German automatic speech recognition (ASR) on a single 6 GB consumer GPU (**NVIDIA RTX 2060**, FP16 + gradient checkpointing), including a controlled **alpha scaling check** and **rank ablation (`r=32` vs. `r=8`)**.
2. **AWS SageMaker Serverless Inference** deployment (`eu-north-1`, CPU 3072 MB, max concurrency 1, pay-per-request, least-privilege IAM role, S3 model artifact storage, and automated teardown), verified locally on CPU and live on AWS.
3. **Beginner-friendly technical documentation**: [`docs/LEARNING_NOTES.md`](docs/LEARNING_NOTES.md), [`docs/DEPLOY.md`](docs/DEPLOY.md), and [`DEVLOG.md`](DEVLOG.md).

**At a glance**
- Fine-tuning on lowercase, unpunctuated audiobook transcripts made Whisper *worse* (FLEURS WER 9.78 % → 13.4–14.2 %). A likelihood test traced it to the label style: Whisper's decoder prefers normally written German, and forcing lowercase output cost it its spelling knowledge.
- Retraining with cased, punctuated labels (FLEURS, 9 h) gave a small gain on that domain (9.78 % → 9.31 %) and roughly a tie on unseen audiobooks (11.80 % → 11.68 %), once a repetition guard was used for both models. Single training run.
- The fine-tuned model was deployed on SageMaker Serverless (cold start 20.8 s, warm ≈ 5.8 s per clip on CPU), tested, and torn down by script.

---

## Results Summary (All Measured Values)

Evaluated on two fixed German test sets using identical deterministic text normalization ([`src/text_norm.py`](src/text_norm.py), preserving German `ä, ö, ü, ß`) with `language="german"`, `task="transcribe"`. Greedy rows use `num_beams=1, do_sample=False`; guarded rows use Whisper's documented temperature-fallback repetition guard (`temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`, `compression_ratio_threshold=1.35`, `logprob_threshold=-1.0`, `seed=42`, greedy at `t=0.0` first):
- **MLS German test (`mls_test_500`)**: 500 fixed utterances (2.089 h, 30 speakers, `seed=42`) from `facebook/multilingual_librispeech` (`german`, `test`) — in-domain for Experiment 1, out-of-domain for Experiment 2.
- **FLEURS German test (`fleurs_test`)**: 841 valid utterances <= 30 s (2.948 h) from `google/fleurs` (`de_de`, `test`) — out-of-domain for Experiment 1, in-domain for Experiment 2 (verified 0 transcript/sentence overlap with `fleurs_train`).

| Experiment / Model | Decoding | Training Data & Label Style | Trainable / Total Params | Adapter Size | Train Time (RTX 2060) | Peak VRAM | MLS `test` Norm WER (%) | MLS `test` Raw WER (%) | FLEURS `de_de` Norm WER (%) | FLEURS `de_de` Raw WER (%) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** `openai/whisper-small` | Greedy | Pretrained only | 0 / 241,734,912 (0.00%) | 922.15 MB FP32 / 461.07 MB FP16 | — | 1,470.1 MB *(eval)* | **11.80** | 43.91 | 9.78 | 14.42 |
| **Exp 1: LoRA `r=32, α=16`** (`q_proj, v_proj`) | Greedy | MLS German train (24.79 h, **lowercase, no punct.**) | 3,538,944 / 245,273,856 (**1.44%**) | **13.52 MB** | 44.58 min | 2,931.8 MB | 13.73 (+1.93 pp) | 13.92 | 14.17 (+4.39 pp) | 47.60 |
| **Exp 1: LoRA `r=8, α=4`** (`q_proj, v_proj`) | Greedy | MLS German train (24.79 h, **lowercase, no punct.**) | 884,736 / 242,619,648 (**0.36%**) | **3.39 MB** | 42.92 min | 2,901.4 MB | 13.79 (+1.99 pp) | 14.77 | 13.43 (+3.65 pp) | 41.39 |
| **Exp 2: LoRA `r=32, α=16`** (`q_proj, v_proj`) | Greedy | FLEURS `de_de` train (9.00 h, **cased, punctuated**) | 3,538,944 / 245,273,856 (**1.44%**) | **13.52 MB** | 34.97 min | 2,931.8 MB | 13.24 (+1.44 pp) | 48.26 | **9.40** (-0.38 pp) | **13.67** |
| **Baseline** `openai/whisper-small` | Guarded (temp fallback) | Pretrained only | 0 / 241,734,912 (0.00%) | 922.15 MB FP32 / 461.07 MB FP16 | — | 1,813.6 MB *(eval)* | 11.80 (0/500 fb) | 43.91 | 9.78 (0/841 fb) | 14.42 |
| **Exp 2: LoRA `r=32, α=16`** (`q_proj, v_proj`) | Guarded (temp fallback) | FLEURS `de_de` train (9.00 h, **cased, punctuated**) | 3,538,944 / 245,273,856 (**1.44%**) | **13.52 MB** | 34.97 min | 2,268.8 MB *(eval)* | **11.68** (-0.12 pp; 16/500 fb) | 44.68 | **9.31** (-0.47 pp; 1/841 fb) | **13.60** |

*Note*: Experiment 2 (`exp2_fleurs_r32_a16`) reflects a single training run (`seed=42`); `fb` = clips that triggered temperature fallback.

Source files: [`results/baseline_summary.json`](results/baseline_summary.json), [`results/lora_r32_a16_summary.json`](results/lora_r32_a16_summary.json), [`results/lora_r32_a16_train_summary.json`](results/lora_r32_a16_train_summary.json), [`results/lora_r8_a4_summary.json`](results/lora_r8_a4_summary.json), [`results/lora_r8_a4_train_summary.json`](results/lora_r8_a4_train_summary.json), [`results/exp2_fleurs_r32_a16_summary.json`](results/exp2_fleurs_r32_a16_summary.json), [`results/exp2_fleurs_r32_a16_train_summary.json`](results/exp2_fleurs_r32_a16_train_summary.json), [`results/exp2_fleurs_r32_a16_error_analysis.json`](results/exp2_fleurs_r32_a16_error_analysis.json), [`results/baseline_guard_summary.json`](results/baseline_guard_summary.json), [`results/exp2_fleurs_r32_a16_guard_summary.json`](results/exp2_fleurs_r32_a16_guard_summary.json), [`results/exp2b_guard_summary.json`](results/exp2b_guard_summary.json), [`results/exp1_style_nll_check.json`](results/exp1_style_nll_check.json), [`results/exp2_fleurs_r32_a16_style_nll_check.json`](results/exp2_fleurs_r32_a16_style_nll_check.json).

### Core Lesson: Target Text Style Must Match the Pretrained Model's Style

During Whisper pretraining, Radford et al. (arXiv:2212.04356, Section 2.1 *Data Processing*) applied heuristics to remove transcripts that looked machine-generated, including all-lowercase and all-uppercase transcripts. Scoring the first 300 `fleurs_test` sentences with [`scripts/style_nll_check.py`](scripts/style_nll_check.py) reflects this directly: base `whisper-small` assigns `0.651` nats/word to cased+punctuated German vs. `1.015` nats/word to lowercase unpunctuated text. In Experiment 1, training on 100% lowercase MLS labels forced the decoder off its native style; it learned lowercase formatting (`0.691` nats/word) at the cost of forgetting cased German (`0.836`) and introducing hundreds of phonetic substitution errors (MLS `1595 -> 1909`, FLEURS `1339 -> 1877`), worsening normalized WER on both test sets despite a 48% drop in validation loss. Changing **only** the training data to cased, punctuated FLEURS `raw_transcription` in Experiment 2 (identical `r=32, α=16` LoRA configuration, single training seed `seed=42`) removed the spelling degradation (out-of-domain MLS substitutions stayed nearly flat at `1595 -> 1602`), improved cased NLL to `0.497` nats/word, and improved FLEURS normalized WER slightly (`9.78% -> 9.40%`, `172` better vs. `126` worse). Under greedy decoding, however, MLS normalized WER was still worse than the baseline (`11.80% -> 13.24%`, `+1.44 pp`, `+259` deletions). The leading hypothesis was that 15 greedy-decoding quotation-mark repetition loops on MLS (and 1 on FLEURS) accounted for the regression. Re-evaluating both models identically under Whisper's temperature-fallback guard (Experiment 2b, [`results/exp2b_guard_summary.json`](results/exp2b_guard_summary.json)) tested that hypothesis directly: `baseline_guard` triggered `0` fallbacks (`11.80%` MLS, `9.78%` FLEURS, bit-for-bit identical to greedy), while `exp2_fleurs_r32_a16_guard` triggered `16/500` fallbacks on MLS (all 15 greedy quote-loop clips plus 1 short word-repetition clip) and `1/841` on FLEURS. Under guarded decoding, Exp 2 reduced MLS deletions from `530` to `227` and improved MLS normalized WER from `13.24%` to `11.68%` (`-0.12 pp` vs. `11.80%` baseline_guard; `118` better / `131` worse / `251` tied; `2` clips still had brief non-truncating mid-sentence quote bursts) and FLEURS normalized WER from `9.40%` to `9.31%` (`-0.47 pp` vs. `9.78%` baseline_guard; `172` better / `125` worse / `544` tied; `0` quote loops). In plain terms: Experiment 2 is a small gain on the domain it was trained on (FLEURS) and roughly a tie on the unseen audiobooks (MLS: the WER is 0.12 pp lower, but more sentences got worse than better), from a single training run; a second seed would show how much of the FLEURS gain is noise.

### Visual Summary

![Normalized vs Raw WER Comparison (Exp 1, Exp 2, Exp 2b)](results/wer_comparison_v3.png)

| Exp 1: LoRA `r=32, α=16` (MLS lower) | Exp 1: LoRA `r=8, α=4` (MLS lower) | Exp 2: LoRA `r=32, α=16` (FLEURS cased) |
| :---: | :---: | :---: |
| ![LoRA r=32 Curves](results/lora_r32_a16_curves.png) | ![LoRA r=8 Curves](results/lora_r8_a4_curves.png) | ![Exp 2 FLEURS Curves](results/exp2_fleurs_r32_a16_curves.png) |

---

## Key Empirical Findings (Honest Analysis)

1. **Why text normalization is mandatory in ASR**:
   On `mls_test_500`, unchanged `openai/whisper-small` has **43.91% raw WER** vs. **11.80% normalized WER** (+32.11 pp inflation) solely because Whisper outputs cased, punctuated German (`"»Das stimmt. Aber hören Sie!«"`) while MLS transcripts are lowercase and unpunctuated (`"das stimmt aber hören sie"`).
2. **Why LoRA on 24.79 h of lowercase MLS German did not beat baseline normalized WER**:
   - **German capitalization & BPE token shift**: In German, every noun is capitalized. Pretrained Whisper learned German nouns predominantly as capitalized BPE tokens over 680,000 hours of weakly supervised speech (where heuristics filtered out likely machine-generated transcripts, including all-lowercase and all-uppercase ones). Fine-tuning on 100% lowercase, unpunctuated MLS transcripts caused validation cross-entropy loss to fall **48%** (`0.532 -> 0.278`) and MLS raw WER to plunge (`43.91% -> 13.92%`), primarily by teaching the decoder to suppress capitals and punctuation — pushing it off its pretrained capitalized German BPE manifold onto noisier lowercase subword splits (e.g., `"Weltalls auf"` -> `"weltals alf"`).
   - **Strong baseline vs. narrow speaker pool**: `whisper-small` already scores 9.78% WER on FLEURS and 11.80% on MLS out of the box. Our 24.79 h training subset spans 16 LibriVox audiobook narrators, whereas `mls_test_500` contains 30 disjoint speakers and `fleurs_test` contains modern multi-microphone speech.
3. **Alpha scaling check (`α = 2r` hurts encoder–decoder speech models)**:
   In a controlled 150-step check on `mls_val_300` (`r=32`, `lr=2e-4`), `α=64` (scaling = 2.0) degraded validation WER more than `α=32` (scaling = 1.0) (**12.44%** vs. **12.15%**), and reducing to `α=16` (scaling = 0.5, `q_proj, v_proj`, `lr=1e-4`) improved further to **11.97%** ([`results/alpha_check_r32_a64_train_summary.json`](results/alpha_check_r32_a64_train_summary.json), [`results/alpha_check_r32_a32_train_summary.json`](results/alpha_check_r32_a32_train_summary.json)).
4. **Catastrophic forgetting & rank regularization (`r=8` vs. `r=32`)**:
   Fine-tuning degraded out-of-domain FLEURS normalized WER by **+4.39 pp** at `r=32` (`9.78% -> 14.17%`). Cutting rank 4× to `r=8` (0.36% trainable params, **3.39 MB** adapter) matched `r=32` within 0.06 pp on in-domain MLS (`13.79%` vs. `13.73%`) while **reducing out-of-domain forgetting on FLEURS by 0.74 pp** (`13.43%` vs. `14.17%`).

---

## AWS Serverless Deployment Status & Verification

- **Status (Experiment 2b — `exp2_fleurs_r32_a16` + guarded decoding)**: **Deployed, tested live, and torn down** on 2026-12-02 in `eu-north-1` (Stockholm), SageMaker Serverless, 3072 MB, max concurrency 1 ([`results/exp2b_aws_endpoint_test.json`](results/exp2b_aws_endpoint_test.json)).
  - Merged `exp2_fleurs_r32_a16` into `openai/whisper-small` in FP16 (`D:\Cloud_FineTuning_work\model.tar.gz`, **426.21 MB**) with the same temperature-fallback guard in [`deploy/code/inference.py`](deploy/code/inference.py).
  - Local CPU verification ([`results/exp2b_local_cpu_handler_test.json`](results/exp2b_local_cpu_handler_test.json)): **0.74 s** model load, **4.51 s / 2.78 s / 3.57 s** end-to-end on the 3 FLEURS clips (17.94 s, 8.40 s, 16.02 s).
  - Live AWS deployment: **122.8 s** until `InService` (reusing existing private S3 bucket).
  - Live AWS inference on the same 3 FLEURS clips: **20.75 s** cold start (`12.74 s` container inference), **5.39 s** and **6.31 s** warm (**5.85 s** mean warm; `5.20 s` / `6.01 s` container inference), with transcripts identical to the local CPU test.
  - `deploy/teardown.py` + `boto3` verification in `eu-north-1`: **0** endpoints, **0** endpoint configs, **0** models, IAM role `whisper-de-lora-sagemaker-role` gone (`NoSuchEntity`); only the private S3 bucket with `model.tar.gz` is kept.
- **Earlier baseline deployment (Phase 3b — `lora_r8_a4`, greedy)**: **Deployed, tested live, and torn down** on 2026-12-02 in `eu-north-1` (`results/aws_endpoint_test.json`, `results/local_cpu_handler_test.json`): 274.3 s to `InService`, **13.28 s** cold start, **5.59 s** mean warm, 426.20 MB archive; four initial AWS issues (region lock, 3072 MB memory quota, custom script env vars, `bytearray`/response format) are documented in `DEVLOG.md` ("Phase 3b").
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

# 6b. Experiment 2b — Re-evaluate baseline and Exp 2 under Whisper's temperature-fallback guard
& $py -m src.evaluate_asr --tag baseline_guard --repetition-guard --seed 42
& $py -m src.evaluate_asr --tag exp2_fleurs_r32_a16_guard --adapter-path "$work\checkpoints\exp2_fleurs_r32_a16\best_adapter" --repetition-guard --seed 42
& $py -m src.plot_results --output results/wer_comparison_v3.png

# 7. Merge Exp 2 adapter, package model.tar.gz, and verify locally on CPU (then deploy on AWS via docs/DEPLOY.md)
& $py deploy/merge_and_package.py --adapter-path "$work\checkpoints\exp2_fleurs_r32_a16\best_adapter"
& $py deploy/test_endpoint.py --mode local --out-path results/exp2b_local_cpu_handler_test.json

# 8. Run unit tests
& $py -m pytest -v
```

---

## Repository Layout

- `src/` — [`prepare_data.py`](src/prepare_data.py), [`data_utils.py`](src/data_utils.py), [`text_norm.py`](src/text_norm.py), [`metrics.py`](src/metrics.py), [`evaluate_asr.py`](src/evaluate_asr.py), [`train_lora.py`](src/train_lora.py), [`plot_results.py`](src/plot_results.py)
- `scripts/` — [`style_nll_check.py`](scripts/style_nll_check.py) (teacher-forced cased vs. lowercase NLL diagnostic)
- `deploy/` — [`merge_and_package.py`](deploy/merge_and_package.py), [`deploy_serverless.py`](deploy/deploy_serverless.py), [`test_endpoint.py`](deploy/test_endpoint.py), [`teardown.py`](deploy/teardown.py), [`code/inference.py`](deploy/code/inference.py), [`code/requirements.txt`](deploy/code/requirements.txt)
- `results/` — fixed sample ID manifests (`results/splits/`), JSON metrics, CSV predictions, error & NLL diagnostics, local/AWS handler reports, and PNG charts
- `tests/` — [`test_core.py`](tests/test_core.py) (24 unit tests)
- `docs/` — [`LEARNING_NOTES.md`](docs/LEARNING_NOTES.md) and [`DEPLOY.md`](docs/DEPLOY.md)
- [`DEVLOG.md`](DEVLOG.md) — chronological log of every decision, bug caught, and experiment result

## Limits & Recommended Next Steps

1. **One training seed**: Experiment 2 was trained once. Repeat it with 2–3 seeds to see how much of the 0.47 pp FLEURS gain is noise, then try a larger cased German set (e.g. VoxPopuli `raw_text`).
2. **Narrow narrator coverage**: Expand from 16 narrators (24.8 h) to a broader multi-speaker / multi-domain set, or focus LoRA on a domain where Whisper-small is genuinely weak (e.g., noisy robotics commands, medical/engineering terminology, or regional dialects).
3. **Cost check**: after a few days, compare the real charges in AWS Cost Explorer with the estimate.

## Data, Model and License

- Code in this repository: MIT License (see [`LICENSE`](LICENSE)).
- Base model: [`openai/whisper-small`](https://huggingface.co/openai/whisper-small), MIT License.
- [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) (German) and [FLEURS](https://huggingface.co/datasets/google/fleurs) (`de_de`): CC BY 4.0. The prediction CSVs in `results/` contain reference transcripts from these datasets, redistributed under that license. No audio is included.
- Heavy artifacts (datasets, checkpoints, merged model) are not in the repository; the scripts recreate them. Default paths point to `D:\Cloud_FineTuning_work` and can be overridden with each script's command-line options.
