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

## 2026-12-02 — Phase 2: LoRA Fine-Tuning, Alpha Check & Rank Ablation

### Pre-Training Bugs Caught by 30-Second GPU Smoke Test
1. **Encoder gradient checkpointing hook**: With frozen base weights and `gradient_checkpointing_enable(use_reentrant=False)`, PyTorch only propagates gradients through checkpointed layers if layer inputs have `requires_grad=True`. Because Whisper's encoder takes log-Mel features via `conv1` (not `embed_tokens`), we added a forward hook on `model.get_encoder().conv1` in addition to `model.enable_input_require_grads()` and verified all encoder and decoder LoRA matrices received non-zero gradients (batch size 16 fit in 3,128 MB VRAM on the 6 GB RTX 2060).
2. **`WhisperTokenizerFast` German prefix token bug**: Calling `WhisperProcessor.from_pretrained("openai/whisper-small", language="german", task="transcribe")` set `tokenizer.prefix_tokens` in Python but did not update the Rust fast-tokenizer post-processor, causing `tokenizer("hallo welt")` to emit `[<|startoftranscript|>, <|notimestamps|>, ...]` *without* `<|de|>` or `<|transcribe|>`. Calling `processor.tokenizer.set_prefix_tokens(language="german", task="transcribe", predict_timestamps=False)` explicitly fixed it, and we added a startup assertion in `src/train_lora.py`.
3. **Leading-space BPE mismatch**: Inspecting baseline `generate()` token IDs revealed Whisper always emits a leading space token (`Ġ`) on the first word after `<|notimestamps|>` (e.g., `['ĠUnd', 'Ġals', ...]`). Prepending `" "` to training transcripts dropped step-0 validation cross-entropy loss on `mls_val_300` from `0.6582` to `0.5319`.

### Diagnostic 1: LoRA Alpha Scaling Check (`alpha=r` vs. `alpha=2r`)
Recent ASR literature reports that the common LLM heuristic `alpha = 2r` (scaling factor 2.0) can hurt encoder–decoder speech models. We ran a controlled 150-step check on `mls_train_25h` (`r=32`, `q_proj, v_proj, k_proj, out_proj`, `lr=2e-4`, effective batch size 16, `seed=42`), evaluated on `mls_val_300`:
- **`alpha_check_r32_a64`** (`alpha=64`, scaling = **2.0**): train loss `0.3965`, grad norm ~0.70, val loss `0.2847`, val normalized WER **12.44%** (9.39 min, peak VRAM 2972.3 MB).
- **`alpha_check_r32_a32`** (`alpha=32`, scaling = **1.0**): train loss `0.4205`, grad norm ~0.40, val loss `0.2863`, val normalized WER **12.15%** (9.29 min, peak VRAM 2972.3 MB).
- **Finding**: `alpha=64` (2× scaling) pushed weights harder (higher grad norms, lower training loss) and degraded validation WER by +0.29 pp relative to `alpha=32`. Both were still above step-0 validation WER (10.25%), motivating a gentler configuration (`alpha=16` -> scaling `0.5`, classic `q_proj, v_proj`, `lr=1e-4`, `warmup_ratio=0.15`, leading-space BPE fix, and full 2-epoch 750-step runs).

### Main Run (`lora_r32_a16`) & Controlled Rank Ablation (`lora_r8_a4`)
- **Decision: Single-variable rank ablation (`r=32, alpha=16` vs. `r=8, alpha=4`)**
  - *Options considered*: (a) LoRA rank 8 vs. 32 holding scaling $\alpha/r = 0.5$ constant; (b) LoRA vs. full fine-tune of the decoder.
  - *Choice*: Option (a) (`r=32, alpha=16` vs. `r=8, alpha=4`, both on `q_proj, v_proj`, `lr=1e-4`, 750 steps / 2 epochs, `seed=42`).
  - *Reason*: Isolates LoRA capacity cleanly at constant update scale and directly tests whether a 4× tighter low-rank bottleneck reduces overfitting and out-of-domain catastrophic forgetting on FLEURS.
  - *Rejected*: Full decoder fine-tune (risks OOM on 6 GB VRAM without aggressive batch reduction and confounds optimizer memory with adapter rank).

### Measured Training & Test Results (`results/*_summary.json`, `results/*_train_summary.json`)
| Model | Trainable / Total Params | Adapter vs. Full Model | Train Time | Peak VRAM | MLS `test` Norm WER (%) | MLS `test` Raw WER (%) | FLEURS `de_de` Norm WER (%) | FLEURS `de_de` Raw WER (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`openai/whisper-small`) | 0 / 241,734,912 (0%) | 922.15 MB FP32 / 461.07 MB FP16 | — | 1470.1 MB (eval) | **11.80** | 43.91 | **9.78** | 14.42 |
| `lora_r32_a16` (`r=32, a=16`, `q,v`) | 3,538,944 / 245,273,856 (**1.44%**) | **13.52 MB** | 44.58 min | 2931.8 MB | **13.73** (+1.93 pp) | 13.92 | **14.17** (+4.39 pp) | 47.60 |
| `lora_r8_a4` (`r=8, a=4`, `q,v`) | 884,736 / 242,619,648 (**0.36%**) | **3.39 MB** | 42.92 min | 2901.4 MB | **13.79** (+1.99 pp) | 14.77 | **13.43** (+3.65 pp) | 41.39 |

Total Phase 2 GPU training wall time across alpha checks (18.68 min) + main run (44.58 min) + rank ablation (42.92 min): **106.2 minutes (1.77 hours)** — inside the 2–4 hour budget.

### Honest Analysis of Findings
1. **Why validation loss fell 48% (`0.532 -> 0.278`) while normalized WER increased**:
   - **German capitalization & BPE subword shift**: In German, every noun is capitalized (`Weltall`, `Diener`, `Entdeckung`). Pretrained `whisper-small` learned German nouns predominantly as single capitalized BPE tokens over 680,000 hours of weakly supervised speech (where heuristics filtered out likely machine-generated transcripts, including all-lowercase and all-uppercase ones). MLS German reference transcripts are 100% lowercase and unpunctuated, so fine-tuning spent most of its update capacity suppressing capitals and punctuation (dropping MLS raw WER from `43.91% -> 13.92%`), pushing the decoder onto sparser lowercase German subword sequences and causing phonetic spelling slips (e.g., `"Weltalls auf"` -> `"weltals alf"`, `"verrät"` -> `"frede"`).
   - **Already-strong baseline vs. 16-narrator training subset**: `whisper-small` already achieves strong German WER out of the box (9.78% FLEURS, 11.80% MLS). Fine-tuning on 24.79 h from 16 LibriVox narrators could not surpass Whisper's broad German pretraining when evaluated on 30 disjoint MLS test speakers and diverse FLEURS speakers.
2. **Catastrophic forgetting observed and partially mitigated by lower rank**:
   - On out-of-domain FLEURS, `lora_r32_a16` degraded normalized WER by **+4.39 pp** (`9.78% -> 14.17%`) and raw WER from `14.42% -> 47.60%`.
   - Cutting LoRA rank 4× (`r=8, a=4`, 0.36% params, 3.39 MB adapter) matched in-domain MLS within 0.06 pp (`13.79%` vs. `13.73%`) while **reducing out-of-domain forgetting on FLEURS by 0.74 pp** (`13.43%` vs. `14.17%`) and preserving more capitalization (`41.39%` vs. `47.60%` raw WER).
3. **Key lesson**: Falling cross-entropy loss is misleading when target formatting differs from pretraining. To improve German Whisper WER in future iterations, train on *cased, punctuated* German transcripts (or apply a German truecaser/punctuator to MLS targets) or target a genuinely low-resource / noisy acoustic domain where Whisper's baseline is weak.

## 2026-12-02 — Phase 3: AWS SageMaker Serverless Inference (Prepared, Not Run — Invalid Credentials)

### Credential Check
- Verified via standard AWS profile mechanism (`python deploy/deploy_serverless.py --check-only`, profile `cloudft`, region `eu-central-1`; no keys printed or inspected).
- `boto3` detected profile `cloudft`, and `sts:GetCallerIdentity` returned:
  `An error occurred (InvalidClientTokenId) when calling the GetCallerIdentity operation: The security token included in the request is invalid.`
- **Status**: Marked **prepared, not run (invalid credentials for profile `cloudft`)**. Zero AWS resources were created on AWS, and zero charges were incurred.

### Verified Packaging & Local CPU Handler Test
- Verified the official Hugging Face PyTorch CPU DLC image URI in `eu-central-1` via `sagemaker==2.257.7`:
  `763104351884.dkr.ecr.eu-central-1.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04`.
- **Decision: Merge `lora_r8_a4` and store merged weights in FP16 (`model.safetensors`)**
  - *Choice*: Selected `lora_r8_a4` (best overall balance: 0.74 pp less FLEURS forgetting than `r=32` and virtually identical MLS WER), merged via `merge_and_unload()`, and saved in `float16` while `deploy/code/inference.py` loads in `float32` on CPU.
  - *Reason*: Halves `model.tar.gz` size from ~922 MB to **426.20 MB** (466.52 MB uncompressed), halving S3 storage cost (~$0.011/mo in `eu-central-1`) and serverless cold-start S3 download time, while keeping native x86 FP32 compute speed on CPU.
- **Local CPU end-to-end verification (`results/local_cpu_handler_test.json`)**:
  - Ran `deploy/test_endpoint.py --mode local` executing the exact SageMaker `deploy/code/inference.py` (`model_fn`, `input_fn`, `predict_fn`, `output_fn`) on CPU with 3 real German WAV clips from `fleurs_test`:
    - Model load (`model_fn` on CPU): **6,477.8 ms**
    - Clip 1 (`fleurs_2003_0`, 17.94 s): **5,285.3 ms** e2e
    - Clip 2 (`fleurs_1796_5`, 8.40 s): **2,934.3 ms** e2e
    - Clip 3 (`fleurs_1678_13`, 16.02 s): **3,512.3 ms** e2e
- Documented complete step-by-step AWS setup, deployment, testing, teardown, `eu-central-1` pricing estimates (with official AWS pricing URLs), Free Plan credit coverage, and the Docker/Lambda/ECR fallback in `docs/DEPLOY.md`.

### AWS Resources Created & Deleted
- **Created**: None (blocked on `InvalidClientTokenId` for profile `cloudft`).
- **Deleted**: N/A (`deploy/teardown.py` is implemented and ready to delete Endpoint, EndpointConfig, Model, and IAM Role while keeping only the S3 bucket).

## 2026-12-02 — Phase 4: Documentation, Visualization & Unit Tests
- Added `src/plot_results.py` and generated `results/wer_comparison.png`.
- Expanded `tests/test_core.py` to 16 unit tests covering `src/text_norm.py`, `src/metrics.py`, `src/data_utils.py`, and `deploy/code/inference.py` audio resampling & JSON/WAV I/O.
- Completed `README.md`, `docs/LEARNING_NOTES.md`, `docs/DEPLOY.md`, and `DEVLOG.md`.




## 2026-12-02 — Phase 3b: Live AWS deployment (four problems, four fixes)
Valid IAM access keys for profile `cloudft` were added after Phase 3 had been marked blocked, so the deployment was run live. It failed three times before it worked; each failure taught something about how AWS behaves, so all four are recorded.

1. **Region lock (service control policy).** In `eu-central-1` the very first write, `s3:CreateBucket`, failed with `AccessDenied ... with an explicit deny in a service control policy`. A new AWS Free-plan account belongs to an AWS-managed organization whose service control policy (SCP) denies everything outside one region. An SCP sits above IAM: even `AdministratorAccess` cannot override an explicit deny. Read-only probes (`list_endpoints`, `list_functions`, `describe_repositories`) in five regions showed that only `eu-north-1` (Stockholm) is open, which is also the region the console opens in.
   *Decision*: deploy in `eu-north-1`; made it the default in `deploy_serverless.py` and `teardown.py`.
   *Lesson*: the teardown of that attempt then looked in the wrong region. Teardown must read the region from the deployment state, and the state should be written before the first resource is created, not only after success.
2. **Serverless memory quota.** `CreateEndpoint` failed with `ResourceLimitExceeded: 'Memory size in MB per serverless endpoint' is 3072 MBs ... request delta of 6144 MBs`. New accounts get a lower quota than the documented 6144 MB maximum.
   *Decision*: 3072 MB instead of requesting a quota increase. The merged FP16 model is 467 MB and the local CPU test needed far less than 3 GB, so 3072 MB is enough; it also halves the per-second price.
3. **Custom inference script ignored.** The endpoint reached `InService` (183 s), but the first request returned `Content type audio/wav is not supported by this framework`. The CloudWatch log showed `No inference script implementation was found`: the SDK passed an empty program name, so the Hugging Face container fell back to its default handler (which expects JSON text input).
   *Fix*: set `SAGEMAKER_PROGRAM=inference.py` and `SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/model/code` explicitly in the model's environment.
   *Lesson*: when an endpoint misbehaves, read its CloudWatch log first; the error returned to the client hid the real cause.
4. **Input and output types inside the container.** The model server hands the request body to `input_fn` as a `bytearray`, not `bytes`, so the WAV branch tried `.encode()` on it. After that was fixed, the transcription succeeded, but `output_fn` returned a `(body, content_type)` tuple, which the toolkit serialized as a JSON list. The local CPU test had not caught either problem because it called the handler with `bytes` and unpacked the tuple itself.
   *Fix*: convert `bytearray` to `bytes` in `input_fn`; `output_fn` returns only the JSON string; local test and unit test updated (16 tests pass).
   *Lesson*: a local test of the handler checks the logic but not the contract with the real server; only the live call checks that.

### Live result (`results/aws_endpoint_test.json`)
- `eu-north-1`, SageMaker Serverless, 3072 MB, max concurrency 1, model = whisper-small + `lora_r8_a4` merged (FP16).
- Endpoint creation: 274.3 s to `InService`.
- Clip 1 (17.94 s audio), cold start: **13.28 s** end to end, 5.60 s of it inference in the container (the rest is starting the container and loading the model).
- Clips 2 and 3 (8.40 s, 16.02 s), warm: **5.22 s** and **5.96 s** end to end (mean 5.59 s).

### AWS resources created and deleted (all attempts)
- Created: private S3 bucket `whisper-de-lora-<account>-eu-north-1` with `models/whisper-small-de-lora/model.tar.gz`; IAM role `whisper-de-lora-sagemaker-role` with one inline policy; SageMaker model, endpoint config and endpoint `whisper-small-de-lora-serverless` (created three times, once per attempt that got that far).
- Deleted by `deploy/teardown.py --region eu-north-1` after every attempt: endpoint, endpoint config, model, inline policy, IAM role. Verified: 0 endpoints, 0 endpoint configs, 0 models, no `whisper` IAM roles left.
- Kept on purpose: the S3 bucket (about 0.43 GB).
- Nothing was created in `eu-central-1` (the bucket creation was denied before anything else ran).

## 2026-12-02 — Investigation: why Experiment 1 got worse

After Experiment 1 degraded normalized WER on both test sets (baseline -> `lora_r32_a16` -> `lora_r8_a4`: MLS `11.80 -> 13.73 -> 13.79%`, FLEURS `9.78 -> 14.17 -> 13.43%`), a targeted post-run investigation isolated the root cause:

1. **Error breakdown — extra errors are substitutions**:
   - Qualitative inspection showed phonetic misspellings such as `"Weltalls auf"` -> `"weltals alf"` and `"Planeten"` -> `"pleneten"`.
   - Counted with `jiwer` on normalized text (`baseline` vs. `lora_r8_a4`):
     - **MLS (`mls_test_500`)**: substitutions `1595 -> 1909`; LoRA is better on `103` sentences and worse on `272` of `500`.
     - **FLEURS (`fleurs_test`)**: substitutions `1339 -> 1877`; LoRA is better on `90` sentences and worse on `400` of `841`.

2. **Decisive test — teacher-forced NLL per word (cased+punctuated vs. lowercase/unpunctuated)**:
   - Scored on the first 300 `fleurs_test` sentences with [`scripts/style_nll_check.py`](scripts/style_nll_check.py) (re-run verified identically against the original investigation; saved to [`results/exp1_style_nll_check.json`](results/exp1_style_nll_check.json)):
     - **Base `openai/whisper-small`**: `0.651` nats/word (cased+punctuated) vs. `1.015` nats/word (lowercase, no punctuation).
     - **`lora_r8_a4` adapter**: `0.836` nats/word (cased+punctuated) vs. `0.691` nats/word (lowercase, no punctuation).
   - **Interpretation**: `whisper-small` strongly prefers normally written German. This matches the Whisper paper (Radford et al., 2022, *"Robust Speech Recognition via Large-Scale Weak Supervision"*, arXiv:2212.04356, Section 2.1 *Data Processing*), which explicitly filters out all-uppercase and all-lowercase transcripts during training data preparation because *"an all-uppercase or all-lowercase transcript is very unlikely to be human generated"* (a heuristic to discard machine-generated ASR captions).
   - Training on MLS labels (100% lowercase, no punctuation) forced the decoder into an unfamiliar output style. It learned the style (validation loss fell `0.53 -> 0.28`), yet even in the new lowercase style it finishes worse (`0.691`) than the base model in its native cased style (`0.651`), while forgetting the cased style (`0.836`). Because evaluation normalization removes case and punctuation, the higher normalized WER directly measures this lost spelling knowledge.

3. **Minor contributors**:
   - Old vs. reformed German spelling: MLS training text uses `"daß"` `1215` times vs. `"dass"` `11` times, whereas MLS test references mostly use `"dass"` (`108` vs. `16`); the fine-tuned model wrote `"daß"` `17` times vs. `7` for the baseline.
   - Number formatting: MLS writes numbers as words while FLEURS uses digits.
   - Speaker diversity: only `16` speakers appear in the 25 h MLS training subset.

4. **Ruled out**:
   - Label construction, German/transcribe prefix tokens, and evaluation adapter loading were verified correct.
   - The BPE token-count effect of lowercasing alone is small (German nouns average `2.384` tokens/word capitalized vs. `2.536` lowercased, `+6%`).

### Decision: Design Experiment 2 as a Single-Variable Test of Target Text Style
- **Options considered**:
  1. Truecase and punctuate MLS training transcripts with an external German model.
  2. Train on natively cased, punctuated German speech from `google/fleurs` (`de_de`, `train`, field `raw_transcription`) while keeping Experiment 1's main LoRA hyperparameters (`r=32, alpha=16, q_proj+v_proj, lr=1e-4, cosine, warmup 0.15, effective batch 16, fp16`) fixed.
- **Choice**: Option 2.
- **Reason**: Eliminates synthetic truecaser/punctuator noise and directly tests the single causal variable (human-written cased+punctuated German transcripts) using the exact same training pipeline and hyperparameters.
- **Rejected**: Option 1 (introduces an external model's casing/punctuation errors as a confounding variable).

## 2026-12-02 — Experiment 2: LoRA Fine-Tuning on Cased German Data (FLEURS `de_de`)

### Data Preparation & Disjointness Verification (`results/splits/fleurs_exp2_summary.json`)
- Added `prepare_fleurs_train`, `prepare_fleurs_validation`, and `verify_fleurs_disjointness` to [`src/prepare_data.py`](src/prepare_data.py) (with `--only-fleurs-exp2` so all Experiment 1 splits and manifests remain untouched), strictly using the cased, punctuated `raw_transcription` field (never the lowercase `transcription` field).
- **Bug caught & Decision: Arrow-native `.select()` / `.add_column()` vs. `Dataset.from_list()`**
  - *Problem*: Initial run of `prepare_fleurs_train` raised `MemoryError` inside `datasets.fingerprint.generate_fingerprint` because `Dataset.from_list(records)` copied all 2,987 uncompressed WAV byte blobs (~1.2 GB) into Python RAM and pickled the table via `dill`.
  - *Options considered*: (a) Increase swap or chunk `from_list`; (b) Keep disk-backed Arrow audio via `ds_raw.select(valid_indices)` + `.add_column()` + `.cast(UNIFIED_FEATURES)`.
  - *Choice*: Option (b).
  - *Reason*: Zero copy of WAV bytes in Python RAM, deterministic shuffling via `valid_indices`, and identical `UNIFIED_FEATURES` schema.
  - *Rejected*: Option (a) (fragile and slow on memory-constrained workstations).
- **Prepared FLEURS `de_de` splits** (saved on `D:\Cloud_FineTuning_work\data\`, ID manifests in `results/splits/fleurs_train_ids.json` and `results/splits/fleurs_val_ids.json`):
  - **`fleurs_train`**: **2,987 clips**, **9.001 h** (mean `10.85 s`, max `26.76 s`, `0` skipped), `1,462` unique sentence IDs. **Speaker metadata**: `google/fleurs` (`de_de`) does **not** provide a `speaker_id` column — only binary `gender` metadata (`gender=1`: 2,549 clips; `gender=0`: 438 clips).
  - **`fleurs_val_300`**: **300 fixed clips** (`seed=42`, sampled from 359 valid of 363 total; 4 clips > 30 s skipped), **1.032 h** (mean `12.39 s`, max `29.76 s`), `142` unique sentence IDs, `gender=0`: 300 clips.
  - **Verified disjointness** (`find_transcript_overlap` on raw transcripts, `normalize_german_text` transcripts, and FLEURS sentence IDs): **`0` overlap** between `fleurs_train` and `fleurs_test`, `0` between `fleurs_train` and `fleurs_val_300`, and `0` between `fleurs_val_300` and `fleurs_test`.

### Training Configuration & Decisions
- **Decision: Step budget (`max_steps=500`, `eval_steps=50`)**
  - *Options considered*: (a) 375 steps (~2.0 epochs); (b) 500 steps (~2.68 epochs at effective batch 16 on 2,987 clips = 186.7 steps/epoch); (c) 560 steps (~3.0 epochs, not divisible by 50).
  - *Choice*: Option (b) — `max_steps=500`, `eval_steps=50` (including step 0), keeping every other hyperparameter identical to Experiment 1's main run (`r=32, alpha=16, q_proj+v_proj, lr=1e-4, cosine, warmup_ratio=0.15, effective batch 16, fp16, leading-space label fix, seed=42`).
  - *Reason*: Sits cleanly inside the 2–3 epoch target, aligns the final step with the 50-step evaluation cadence, and fits comfortably inside the 3-hour GPU budget (~35 min).
  - *Rejected*: Options (a) and (c) (either under-trains relative to 2–3 epochs or leaves a non-evaluated tail).
- **Training trajectory (`exp2_fleurs_r32_a16`, `results/exp2_fleurs_r32_a16_history.json`, `results/exp2_fleurs_r32_a16_train_summary.json`)**:
  - Train time: **34.97 min** on RTX 2060, peak VRAM **2,931.8 MB**, trainable params **3,538,944 (1.44%)**, adapter size **13.52 MB**.
  - Validation on `fleurs_val_300` (step -> val loss / val norm WER):
    - Step `0` (baseline): `0.3694` / **`11.17%`**
    - Step `50`: `0.3455` / `11.15%`
    - Step `100`: `0.3048` / `10.98%`
    - Step `150`: `0.2961` / `10.85%`
    - Step `200`: `0.2931` / `10.90%`
    - Step `250`: `0.2912` / `10.90%`
    - Step `300`: `0.2878` / `10.92%`
    - Step `350`: `0.2861` / `10.77%`
    - Step `400`: `0.2853` / `10.80%`
    - Step `450`: `0.2852` / **`10.65%`** *(best checkpoint)*
    - Step `500`: `0.2852` / **`10.65%`**
- **Decision: Skip `exp2_fleurs_r32_a16_lr3e-5` follow-up run**
  - *Options considered*: (a) Run a second training job at `lr=3e-5`; (b) Keep `exp2_fleurs_r32_a16` as the sole Experiment 2 run.
  - *Choice*: Option (b).
  - *Reason*: `exp2_fleurs_r32_a16` beat the step-0 baseline on `fleurs_val_300` at every single evaluation checkpoint (`11.17% -> 10.65%`, `-0.52 pp`), with monotonic validation loss improvement (`0.3694 -> 0.2852`) and zero signs of instability. Per the experiment protocol, the lower-LR follow-up is only triggered if the main run fails to beat baseline on FLEURS validation.
  - *Rejected*: Option (a) (unnecessary per stopping criterion).

### Measured Test Results, Error Breakdown & Style NLL Check
Sources: [`results/exp2_fleurs_r32_a16_summary.json`](results/exp2_fleurs_r32_a16_summary.json), [`results/exp2_fleurs_r32_a16_error_analysis.json`](results/exp2_fleurs_r32_a16_error_analysis.json), [`results/exp2_fleurs_r32_a16_style_nll_check.json`](results/exp2_fleurs_r32_a16_style_nll_check.json).

| Test Set | Model | Norm WER (%) | Whisper BasicNorm (%) | Raw WER (%) | S / D / I (Norm) | Per-Sentence vs. Baseline (Better / Worse / Tied) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **FLEURS `de_de` test** (841, in-domain) | Baseline `whisper-small` | 9.78 | 11.74 | 14.42 | 1339 / 187 / 219 | — |
| **FLEURS `de_de` test** (841, in-domain) | **`exp2_fleurs_r32_a16`** | **9.40** (-0.38 pp) | **11.04** (-0.70 pp) | **13.67** (-0.75 pp) | **1293 / 203 / 182** (-46 / +16 / -37) | **172 better / 126 worse / 543 tied** |
| **MLS `test_500`** (500, out-of-domain) | Baseline `whisper-small` | **11.80** | **11.84** | 43.91 | 1595 / 271 / 241 | — |
| **MLS `test_500`** (500, out-of-domain) | **`exp2_fleurs_r32_a16`** | 13.24 (+1.44 pp) | 13.81 (+1.97 pp) | 48.26 | 1602 / 530 / 231 (+7 / +259 / -10) | 113 better / 139 worse / 248 tied |

- **Teacher-forced style NLL/word (`scripts/style_nll_check.py`, first 300 `fleurs_test` clips)**:
  - **Base `whisper-small`**: `0.651` (cased+punctuated) vs. `1.015` (lowercase, no punctuation).
  - **Exp 1 `lora_r8_a4` (lowercase MLS)**: `0.836` (cased) vs. `0.691` (lowercase).
  - **Exp 2 `exp2_fleurs_r32_a16` (cased FLEURS)**: **`0.497`** (cased, `-0.154` nats/word better than base) vs. **`1.721`** (lowercase).

### Analysis of Results (Including Why Out-of-Domain MLS Regressed Under Greedy Decoding)
1. **Partial confirmation of the style hypothesis**: Keeping training labels in cased+punctuated German removed the spelling degradation observed in Experiment 1 (out-of-domain MLS substitutions stayed nearly flat at `1595 -> 1602`, compared to `+314` in Exp 1) and improved FLEURS normalized WER slightly (`9.78% -> 9.40%`, `-0.38 pp`, `172` sentences better vs. `126` worse, single training run `seed=42`), reducing FLEURS substitutions by `46` (`1339 -> 1293`) and insertions by `37` (`219 -> 182`), while lowering cased teacher-forced NLL/word from `0.651` to `0.497`. Under greedy decoding, however, out-of-domain MLS normalized WER was still worse than the baseline (`13.24%` vs. `11.80%`, `+1.44 pp`), though lower than both Experiment 1 adapters (`13.73%` / `13.79%`).
2. **Leading hypothesis for the `+1.44 pp` out-of-domain regression on `mls_test_500` (greedy quote-repetition loops)**:
   - Unlike Experiment 1 (where MLS substitutions jumped `+314`: `1595 -> 1909`), Experiment 2 left MLS substitutions essentially flat (`1595 -> 1602`, `+7`) and lowered insertions (`241 -> 231`, `-10`).
   - The net error increase came from deletions (`271 -> 530`, `+259`), concentrated in **15 of 500 MLS utterances** (and **1 of 841 FLEURS utterances**, `fleurs_1982_447`, matching the `+16` FLEURS deletions) that entered greedy-decoding quotation-mark repetition loops (`""""...` or `„ „ “ “...`) until `max_new_tokens=225` truncated the output (`0` such loops occurred in the baseline).
   - `fleurs_train` mixes German typographic quotes (`„`: 180 clips, `“`: 165 clips) with ASCII quotes (`"`: 84 clips); under greedy decoding (`num_beams=1`, no repetition guard), the adapter occasionally self-looped on literary dialogue in MLS audiobooks.
   - Diagnostic cross-check (not used as an official score; tested fairly under a shared decoding guard in Experiment 2b below): excluding those 15 quote-loop utterances, the remaining 485 MLS clips scored `11.66%` vs. `11.81%` baseline (`S=1573 vs. 1549`, `D=220 vs. 265`, `I=225 vs. 229`), and excluding the 1 loop clip on FLEURS yielded `9.32%` vs. `9.79%`.

### Decision: Do Not Run AWS Deployment for Experiment 2 (Greedy Decoding)
- **Options considered**: (a) Deploy `exp2_fleurs_r32_a16` to AWS SageMaker Serverless anyway; (b) Skip AWS deployment.
- **Choice**: Option (b).
- **Reason**: The deployment gate requires beating the baseline on **both** test sets. Under greedy decoding, Experiment 2 beat the baseline on `fleurs_test` (`9.40%` vs. `9.78%`) but did not beat the baseline on `mls_test_500` (`13.24%` vs. `11.80%`). No AWS calls were made and no cloud resources were created or modified.

## 2026-12-02 — Experiment 2b: Guarded Decoding Re-Evaluation (Baseline vs. Experiment 2)

### Inspection of `transformers==4.57.6` Whisper Generation & Decisions
- Checked `WhisperForConditionalGeneration.generate` in `D:\Cloud_FineTuning_work\.venv\Lib\site-packages\transformers\models\whisper\generation_whisper.py` (lines 486–506, 669–1127, 1255–1299, 1970–1996):
  - **Documented arguments & recommended values**:
    - `temperature`: tuple of fallback temperatures, e.g. `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`.
    - `compression_ratio_threshold`: docstring recommends `1.35` (lower than OpenAI's UTF-8 text threshold of `2.4` because `_retrieve_compression_ratio` runs `zlib.compress` on little-endian 3-byte token-ID arrays, `length = int(math.log2(vocab_size) / 8) + 1`).
    - `logprob_threshold`: docstring recommends `-1.0`.
  - **Short-form support (docstring vs. implementation)**: Although the docstring labels `compression_ratio_threshold` and `logprob_threshold` as *"Only relevant for long-form transcription"*, `generate()` unconditionally enters `self.generate_with_fallback(...)` even when `is_shortform=True` (`<= 3000` mel frames) and `return_timestamps=False` (the legacy warning helper `_maybe_warn_unused_inputs` is never called). At `temperature=0.0`, `generate_with_fallback` sets `do_sample=False` (identical to greedy decoding) and only re-runs clips that violate `compression_ratio_threshold` or `logprob_threshold` at higher temperatures.
- **Decision: Guard mechanism (`Whisper temperature fallback` vs. `no_repeat_ngram_size`)**
  - *Options considered*: (a) Whisper's documented temperature fallback (`temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`, `compression_ratio_threshold=1.35`, `logprob_threshold=-1.0`, `return_timestamps=False`, `num_beams=1`, `seed=42`); (b) `no_repeat_ngram_size` hard n-gram blocking.
  - *Choice*: Option (a), exposed as an opt-in `--repetition-guard` flag in `src/evaluate_asr.py` (default remains pure greedy decoding).
  - *Reason*: Verified natively working on short-form clips in `transformers==4.57.6` on the first smoke test. Leaves every clip that passes at `temperature=0.0` bit-for-bit identical to greedy decoding, whereas `no_repeat_ngram_size` can alter valid repeated words on normal clips.
  - *Rejected*: Option (b) (unnecessary because Option (a) works natively and preserves non-loop clips unchanged).
- **Decision: Per-clip fallback logging**
  - *Options considered*: (a) Post-hoc diff against greedy CSV only; (b) `FallbackTracker` wrapping `model._need_fallback` during each batch to record exact per-clip `fallback_triggered`, `final_temperature`, and `num_fallback_retries` while restoring the original method in a `finally` block.
  - *Choice*: Option (b).
  - *Reason*: Records exact fallback triggers directly from `generate_with_fallback`'s batch-reduction order even if a fallback happened to emit similar text, and isolates pure-Python state tracking for unit testing in `tests/test_core.py`.
  - *Rejected*: Option (a) (cannot distinguish a clip whose fallback produced identical text or record final temperature/retry count).

### Measured Results Under Identical Guarded Decoding (`results/exp2b_guard_summary.json`)
Both models were evaluated on every clip of `mls_test_500` and `fleurs_test` with identical normalization and identical guard settings (`temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`, `compression_ratio_threshold=1.35`, `logprob_threshold=-1.0`, `seed=42`). Single training seed note: `exp2_fleurs_r32_a16` comes from one training run (`seed=42`).

| Test Set | Decoding | Model | Norm WER (%) | Whisper BasicNorm (%) | Raw WER (%) | S / D / I (Norm) | Per-Sentence vs. Same-Decoding Baseline (Better / Worse / Tied) | Fallbacks | Remaining Quote Loops (`6+` quotes) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| **FLEURS `de_de` test** (841) | Greedy | `baseline` | 9.78 | 11.74 | 14.42 | 1339 / 187 / 219 | — | 0 | 0 |
| **FLEURS `de_de` test** (841) | Greedy | `exp2_fleurs_r32_a16` | 9.40 (-0.38 pp) | 11.04 | 13.67 | 1293 / 203 / 182 (-46 / +16 / -37) | 172 / 126 / 543 | 0 | 1 |
| **FLEURS `de_de` test** (841) | Guarded | `baseline_guard` | 9.78 | 11.74 | 14.42 | 1339 / 187 / 219 | — | 0 / 841 (0.00%) | 0 |
| **FLEURS `de_de` test** (841) | Guarded | **`exp2_fleurs_r32_a16_guard`** | **9.31** (-0.47 pp) | **10.94** | **13.60** | **1293 / 187 / 182** (-46 / 0 / -37) | **172 / 125 / 544** | 1 / 841 (0.12%) | 0 |
| **MLS `test_500`** (500) | Greedy | `baseline` | 11.80 | 11.84 | 43.91 | 1595 / 271 / 241 | — | 0 | 0 |
| **MLS `test_500`** (500) | Greedy | `exp2_fleurs_r32_a16` | 13.24 (+1.44 pp) | 13.81 | 48.26 | 1602 / 530 / 231 (+7 / +259 / -10) | 113 / 139 / 248 | 0 | 15 |
| **MLS `test_500`** (500) | Guarded | `baseline_guard` | 11.80 | 11.84 | 43.91 | 1595 / 271 / 241 | — | 0 / 500 (0.00%) | 0 |
| **MLS `test_500`** (500) | Guarded | **`exp2_fleurs_r32_a16_guard`** | **11.68** (-0.12 pp) | 12.25 | 44.68 | **1621 / 227 / 236** (+26 / -44 / -5) | 118 / 131 / 251 | 16 / 500 (3.20%) | 2 |

Sources: [`results/baseline_guard_summary.json`](results/baseline_guard_summary.json), [`results/exp2_fleurs_r32_a16_guard_summary.json`](results/exp2_fleurs_r32_a16_guard_summary.json), [`results/exp2b_guard_summary.json`](results/exp2b_guard_summary.json).

### Key Observations from Experiment 2b
- **Exact parity on non-fallback clips**: `baseline_guard` matched greedy `baseline` on `500/500` MLS clips and `841/841` FLEURS clips (`0` fallbacks). `exp2_fleurs_r32_a16_guard` matched greedy `exp2_fleurs_r32_a16` on `484/484` non-fallback MLS clips and `840/840` non-fallback FLEURS clips.
- **Fallback behavior**: On FLEURS, the single greedy quote-loop clip (`fleurs_1982_447`, greedy WER `1.0`) recovered at `t=0.2` to WER `0.0`, removing all `+16` extra deletions (`D: 203 -> 187`, matching baseline). On MLS, all `15` greedy quote-loop clips plus `1` short word-repetition clip (`4705_6814_000059`) triggered fallback (`16/500`). Deletions dropped from `530` to `227` (`-44` vs. baseline), while substitutions rose modestly (`1602 -> 1621`, `+26` vs. baseline). Two MLS clips (`7456_6660_000080` and `1262_869_000085`) still matched the `6+` quote-character regex with brief mid-sentence quote bursts, but both recovered the rest of the sentence cleanly (sample WER fell from `0.6111 -> 0.1111` and `0.6667 -> 0.0588`).
- **Measured outcome vs. gate**: Under identical guarded decoding, `exp2_fleurs_r32_a16_guard` beats `baseline_guard` on both test sets (`9.31%` vs. `9.78%` on FLEURS, `-0.47 pp`; `11.68%` vs. `11.80%` on MLS, `-0.12 pp`, though MLS per-sentence counts remain `118 better / 131 worse / 251 tied` and Whisper BasicNorm WER is `12.25%` vs. `11.84%` due to punctuation/spacing differences). Because primary normalized WER beats the baseline on both splits, the Task 3 AWS deployment gate is met.

### Experiment 2b AWS Deployment (`exp2_fleurs_r32_a16` + Guarded Decoding)
- **Decision: Align `deploy/code/inference.py` with evaluated guard settings**
  - *Options considered*: (a) Keep greedy decoding in `deploy/code/inference.py`; (b) Apply the exact evaluated guard parameters (`temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`, `compression_ratio_threshold=1.35`, `logprob_threshold=-1.0`, `return_timestamps=False`, `num_beams=1`, `max_new_tokens=225`, `seed=42`) in `predict_fn`.
  - *Choice*: Option (b).
  - *Reason*: Ensures the deployed model decodes identically to the guarded evaluation that cleared the deployment gate, and avoids greedy quote-repetition loops in live inference.
  - *Rejected*: Option (a) (train/eval-to-serving skew; would re-introduce greedy quote loops on dialogue audio).
- **Packaging & Local CPU Verification (`results/exp2b_local_cpu_handler_test.json`)**:
  - Merged `exp2_fleurs_r32_a16` (`D:\Cloud_FineTuning_work\checkpoints\exp2_fleurs_r32_a16\best_adapter`) into `openai/whisper-small` in FP16 (`D:\Cloud_FineTuning_work\model.tar.gz`, **426.21 MB**, uncompressed `466.53 MB`, 46.2 s).
  - Verified locally on CPU (`deploy/test_endpoint.py --mode local --out-path results/exp2b_local_cpu_handler_test.json`, without overwriting prior `results/local_cpu_handler_test.json`):
    - Model load (`model_fn`): **739.0 ms**
    - Clip 1 (`fleurs_2003_0`, 17.94 s): **4,513.5 ms** e2e (`4,511.8 ms` inference)
    - Clip 2 (`fleurs_1796_5`, 8.40 s): **2,779.7 ms** e2e (`2,779.1 ms` inference)
    - Clip 3 (`fleurs_1678_13`, 16.02 s): **3,565.8 ms** e2e (`3,565.0 ms` inference)
- **Live AWS Serverless Deployment & Test (`results/exp2b_aws_endpoint_test.json`)**:
  - Deployed via `deploy/deploy_serverless.py` (profile `cloudft`, region `eu-north-1`, `memory_size_in_mb=3072`, `max_concurrency=1`, reusing existing private S3 bucket `whisper-de-lora-<account>-eu-north-1`, DLC `huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04`).
  - Endpoint creation: **122.8 s** to `InService`.
  - Live inference (`deploy/test_endpoint.py --mode aws --out-path results/exp2b_aws_endpoint_test.json`, without overwriting prior `results/aws_endpoint_test.json`):
    - Clip 1 (`fleurs_2003_0`, 17.94 s, cold start): **20,752.8 ms** e2e (`12,738.3 ms` container inference)
    - Clip 2 (`fleurs_1796_5`, 8.40 s, warm): **5,385.5 ms** e2e (`5,200.6 ms` container inference)
    - Clip 3 (`fleurs_1678_13`, 16.02 s, warm): **6,313.0 ms** e2e (`6,013.4 ms` container inference)
    - Mean warm latency: **5,849.2 ms**. All 3 transcripts matched the local CPU verification bit-for-bit.
- **Resources Created, Deleted & Verified (`eu-north-1`)**:
  - Updated `s3://whisper-de-lora-<account>-eu-north-1/models/whisper-small-de-lora/model.tar.gz` (426.21 MB; bucket kept).
  - Created and deleted via `deploy/teardown.py`: SageMaker Endpoint `whisper-small-de-lora-serverless`, EndpointConfig `whisper-small-de-lora-serverless`, Model `whisper-small-de-lora-serverless-model`, IAM inline policy `whisper-de-lora-sagemaker-minimal`, IAM Role `whisper-de-lora-sagemaker-role`.
  - Independent `boto3` verification in `eu-north-1`: **0** endpoints, **0** endpoint configs, **0** models, target IAM role gone (`NoSuchEntity`), **0** `whisper*` IAM roles remaining.
