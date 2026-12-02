# Learning Notes: Whisper LoRA Fine-Tuning & AWS Serverless Inference

These notes explain every machine-learning and AWS cloud concept used in this repository. They assume familiarity with Python, linear algebra (matrix multiplication, rank, SVD), signal processing basics (sampling rate, spectrograms), and standard neural networks, and assume **no prior experience** with fine-tuning pretrained models or AWS.

Every concept below is linked directly to the exact file in this repository where it is implemented.

---

## Part 1: Speech Recognition & Parameter-Efficient Fine-Tuning (LoRA)

### 1. Transfer Learning and Fine-Tuning
Training a modern speech recognition model from scratch requires tens of thousands of hours of labeled audio and weeks on multi-GPU clusters. **Transfer learning** avoids this by starting from a model already pretrained on massive data (`openai/whisper-small`, trained on 680,000 hours of weakly supervised multilingual speech) and adapting it to a narrower target domain (here, German audiobook speech from Multilingual LibriSpeech).

- **Full fine-tuning** updates *every* weight in the network (~241.7M parameters for `whisper-small`). On a 6 GB GPU (RTX 2060), storing FP32 weights (~0.97 GB), gradients (~0.97 GB), AdamW momentum + variance states (~1.94 GB), and activations easily exceeds 6 GB VRAM and increases the risk of overwriting general multilingual knowledge.
- **Parameter-Efficient Fine-Tuning (PEFT)** freezes the pretrained weights and trains a tiny set of newly added parameters instead.

In this repo: [`src/train_lora.py`](../src/train_lora.py) loads `openai/whisper-small` and wraps it with PEFT LoRA.

---

### 2. How Whisper Works (Signal to Text)
Whisper is an **encoder–decoder Transformer** (12 encoder layers + 12 decoder layers, hidden dimension $d = 768$, 241.7M parameters in `whisper-small`):

1. **Audio front-end (16 kHz -> 80-bin log-Mel spectrogram)**:
   - Raw audio is resampled to 16,000 Hz mono and padded or truncated to a fixed **30-second window** (480,000 samples).
   - A Short-Time Fourier Transform (STFT) with 25 ms windows and 10 ms stride converts the waveform into time–frequency frames, which are mapped onto **80 Mel frequency bins** (a logarithmic pitch scale matching human hearing) and log-compressed.
   - Result: a fixed $(80 \times 3000)$ 2D matrix — essentially an "image" of sound.
   - Because of the fixed 30-second window, clips longer than 30 s get truncated during single-pass training/evaluation; [`src/data_utils.py`](../src/data_utils.py) (`is_valid_utterance`) filters them out.
2. **Encoder**:
   - Two 1D convolution layers (`conv1`, `conv2`, stride 2) downsample 3000 frames to 1500 temporal feature vectors of dimension 768, followed by 12 Transformer self-attention blocks.
   - Outputs a dense acoustic representation of the entire 30-second clip.
3. **Decoder (autoregressive text generation)**:
   - Generates one subword token at a time, attending to previously generated tokens (causal self-attention) and to the encoder's acoustic features (cross-attention).
4. **Special prompt tokens**:
   - Whisper is multitask and multilingual, controlled by special prefix tokens fed to the decoder:
     `[<|startoftranscript|>, <|de|>, <|transcribe|>, <|notimestamps|>]`
   - These tell the decoder: *listen to German speech and transcribe it in German (not translate to English) without timestamp tokens*.
   - **Real bug we caught**: In `transformers==4.57.6`, `WhisperProcessor.from_pretrained(..., language="german", task="transcribe")` does not update `WhisperTokenizerFast`'s internal post-processor until `processor.tokenizer.set_prefix_tokens(...)` is explicitly called ([`src/train_lora.py`](../src/train_lora.py)). Without it, training labels omit `<|de|><|transcribe|>` and mismatch inference!

---

### 3. Why LoRA Works (Low-Rank Adaptation)
Instead of updating a large pretrained weight matrix $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ directly to $W_0 + \Delta W$, **LoRA** (Hu et al., 2021) hypothesizes that the task-specific weight change $\Delta W$ lies in a low-dimensional subspace (just like truncating an SVD to its top $r$ singular values).

LoRA freezes $W_0$ and factors $\Delta W$ into two thin matrices $B \in \mathbb{R}^{d_{\text{out}} \times r}$ and $A \in \mathbb{R}^{r \times d_{\text{in}}}$ with rank $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$h = W_0 x + \frac{\alpha}{r} B A x$$

- **Initialization**: $A$ is initialized with small random values (Kaiming uniform) and $B$ is initialized to **exact zeros**. Therefore, at step 0, $\Delta W = B A = 0$ and the model behaves identically to the unchanged pretrained Whisper baseline.
- **Why so few parameters?**
  - For a single Whisper-small attention projection ($768 \times 768$):
    - Full matrix: $768 \times 768 = 589,824$ parameters.
    - LoRA with $r = 32$: $(768 \times 32) + (32 \times 768) = 49,152$ parameters — **12× smaller**!
    - LoRA with $r = 8$: $(768 \times 8) + (8 \times 768) = 12,288$ parameters — **48× smaller**!
  - Across all 72 `q_proj, v_proj` attention projections in Whisper-small (12 encoder self-attention blocks + 12 decoder self-attention blocks + 12 decoder cross-attention blocks):
    - $r = 32$: **3,538,944** trainable parameters (**1.44%** of 245.3M total; **13.52 MB** adapter file vs. **922.15 MB** FP32 full model).
    - $r = 8$: **884,736** trainable parameters (**0.36%** of 242.6M total; **3.39 MB** adapter file).
  - (Adding `k_proj` and `out_proj` doubles those counts to 7,077,888 / 2.84% / 27.04 MB at $r = 32$, which we tested during our initial 150-step alpha scaling check.)
- **Which matrices to adapt?**
  - Attention projections (`q_proj`, `v_proj` — and optionally `k_proj`, `out_proj`) control *what acoustic frames the model attends to* and *how cross-attention aligns audio frames to German subwords*. Adapting `q_proj, v_proj` keeps the adapter compact and regularizes updates on modest datasets.
- **Rank $r$ and scaling $\alpha$**:
  - The effective update scale is $\frac{\alpha}{r}$.
  - A popular LLM heuristic sets $\alpha = 2r$ (scaling = 2.0), which amplifies LoRA updates relative to pretrained weights. In encoder–decoder speech models, overly aggressive scaling hurts generalization: in our 150-step check on `mls_val_300`, $\alpha = 64$ ($\alpha/r = 2.0$) yielded **12.44%** val WER vs. **12.15%** for $\alpha = 32$ ($\alpha/r = 1.0$) and **11.97%** for our gentler $r = 32, \alpha = 16$ ($\alpha/r = 0.5$) run ([`DEVLOG.md`](../DEVLOG.md)).
  - In our controlled rank ablation (holding $\alpha/r = 0.5$ constant), reducing rank 4× from $r = 32$ to $r = 8$ matched in-domain MLS WER within 0.06 pp (**13.79%** vs. **13.73%**) while cutting out-of-domain catastrophic forgetting on FLEURS by **0.74 pp** (**13.43%** vs. **14.17%**).
- **Zero inference overhead via merging**:
  - Because $W_0 x + \frac{\alpha}{r} B A x = \left(W_0 + \frac{\alpha}{r} B A\right) x$ is linear, after training we compute $W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A$ once (`peft_model.merge_and_unload()` in [`deploy/merge_and_package.py`](../deploy/merge_and_package.py)) and deploy a standard Whisper model with zero extra latency!

---

### 4. Mixed Precision (FP16), Gradient Checkpointing, and a Note on Quantization
- **FP16 vs. BF16**: Our RTX 2060 uses NVIDIA's Turing architecture (compute capability 7.5), which accelerates **FP16** on Tensor Cores but lacks hardware **BF16** support. PyTorch AMP (`fp16=True` in [`src/train_lora.py`](../src/train_lora.py)) keeps FP32 master copies of the trainable LoRA weights while running matrix multiplications in FP16 with automatic loss scaling (`GradScaler`) to prevent gradient underflow.
- **Gradient checkpointing**: Normally, backpropagation caches every layer's intermediate activations in VRAM. Gradient checkpointing discards most activations during the forward pass and recomputes them on the fly during the backward pass — trading ~25% extra compute for a huge VRAM reduction (bringing batch size 16 down to ~3.1 GB peak VRAM on our 6 GB card).
  - **Whisper gotcha**: With frozen base weights + gradient checkpointing, PyTorch skips gradient tracking through checkpointed encoder layers unless the input tensor has `requires_grad=True`. We attach a forward hook on `model.get_encoder().conv1` plus `model.enable_input_require_grads()` ([`src/train_lora.py`](../src/train_lora.py)) so both encoder and decoder LoRA layers receive gradients.
- **Quantization (QLoRA) — why we did NOT need it here**:
  - **QLoRA** quantizes the frozen base weights $W_0$ to 4-bit (NF4) so 7B–70B LLMs fit on a single GPU.
  - `whisper-small` is only 241.7M parameters (~922 MB in FP32, ~461 MB in FP16), so FP16 LoRA already fits comfortably inside 6 GB VRAM (~3.1 GB peak) without quantization noise or Windows `bitsandbytes` compatibility issues.
  - At deployment time, however, we *do* store the merged weights in **FP16** (`model.safetensors`, ~461 MB instead of ~922 MB) to cut S3 storage and serverless cold-start download time in half, then cast to FP32 on CPU for fast native x86 arithmetic ([`deploy/code/inference.py`](../deploy/code/inference.py)).

---

### 5. Word Error Rate (WER) and Why Text Normalization Is Critical
**Word Error Rate (WER)** is the standard ASR accuracy metric, defined as the word-level Levenshtein edit distance divided by the number of reference words:

$$\text{WER} = \frac{S + D + I}{N}$$

where $S$ = substitutions, $D$ = deletions, $I$ = insertions, and $N$ = reference word count. Lower is better (0% is perfect; WER can exceed 100% if a model hallucinates many extra words).

**The normalization pitfall**:
- Multilingual LibriSpeech (MLS) reference transcripts are **lowercase without punctuation**:
  `"das stimmt aber hören sie"`
- Pretrained Whisper outputs **cased, punctuated German**:
  `"»Das stimmt. Aber hören Sie!«"`
- Without normalization, almost every word mismatches (`"»Das"` $\neq$ `"das"`, `"stimmt."` $\neq$ `"stimmt"`, `"Sie!«"` $\neq$ `"sie"`). On our 500-clip MLS test set, unchanged `whisper-small` has **43.91% raw WER** vs. **11.80% normalized WER** — a **32.11 percentage-point mirage** caused purely by formatting!
- In [`src/text_norm.py`](../src/text_norm.py), `normalize_german_text()` applies Unicode NFC normalization, lowercasing (preserving `ä, ö, ü, ß`), hyphen-to-space replacement, punctuation stripping, and whitespace collapsing identically to every reference and prediction. [`src/metrics.py`](../src/metrics.py) wraps `jiwer.process_words()` and [`tests/test_core.py`](../tests/test_core.py) unit-tests every edge case.

---

### 6. Overfitting and Catastrophic Forgetting
When you fine-tune a general pretrained model on one narrow dataset (19th/20th-century LibriVox German audiobooks in MLS):
- **Overfitting** occurs if training loss keeps dropping while validation WER on unseen MLS speakers (`mls_val_300`) stops improving or rises.
- **Catastrophic forgetting** occurs if adapting to MLS degrades performance on *other* German speech domains the model already handled well.
- To detect forgetting honestly, we evaluate every checkpoint on **two** test sets:
  1. **MLS German `test` (in-domain, 500 clips)**: audiobooks, same domain as training.
  2. **Google FLEURS `de_de` `test` (out-of-domain, 841 clips)**: modern Wikipedia sentences read by diverse speakers on varied microphones, never seen during training.
- Note an extra nuance observed directly in our experiments: fine-tuning on lowercase, unpunctuated MLS German caused validation cross-entropy loss to plunge 48% (`0.532 -> 0.278`) and MLS raw WER to drop from `43.91% -> 13.92%`, yet *normalized* WER increased (`11.80% -> 13.73%` on MLS; `9.78% -> 14.17%` on FLEURS for `r=32`). Because German capitalizes every noun, forcing Whisper off its pretrained capitalized German BPE tokens onto lowercase subwords disrupts spelling accuracy — proving why **falling training/validation loss alone does not guarantee better WER**!

---

### 6b. Why the Training Text Style Matters

A sequence-to-sequence ASR model like Whisper does not only learn acoustics — its decoder is also a pretrained language model with a strong prior over **orthography and formatting**. In the Whisper paper (Radford et al., 2022, arXiv:2212.04356, Section 2.1 *Data Processing*), the authors used heuristics to filter out transcripts that looked machine-generated, including all-uppercase and all-lowercase transcripts, because *"an all-uppercase or all-lowercase transcript is very unlikely to be human generated."* As a result, `openai/whisper-small` has a strong built-in preference for normally cased, punctuated German.

We measure that preference directly in [`scripts/style_nll_check.py`](../scripts/style_nll_check.py), which computes teacher-forced negative log-likelihood per word (in nats, skipping Whisper's 3 prompt tokens) on the exact same 300 `fleurs_test` utterances written in two styles — native cased+punctuated (`raw_transcription`) vs. lowercase without punctuation (`normalize_german_text`):

| Model | Cased + Punctuated NLL/word | Lowercase, No Punct. NLL/word | FLEURS `test` Norm WER (%) |
| --- | ---: | ---: | ---: |
| **Base `openai/whisper-small`** | **0.651** | 1.015 | 9.78 |
| **Exp 1 (`lora_r8_a4`, lowercase MLS)** | 0.836 | **0.691** | 13.43 (+3.65 pp) |
| **Exp 2 (`exp2_fleurs_r32_a16`, cased FLEURS)** | **0.497** | 1.721 | **9.40** (-0.38 pp) |

The diagnostic explains both experiments cleanly:
1. **Why Experiment 1 got worse**: Training on lowercase MLS labels spent the LoRA update pushing the decoder into an unfamiliar style. Even after adapting to lowercase (`1.015 -> 0.691`), the model remained less confident than the unchanged base model in its native cased style (`0.651`), while forgetting cased German (`0.651 -> 0.836`). Once evaluation normalization strips case and punctuation, all that remains in the WER score is the damaged spelling knowledge (phonetic substitutions jumped `1339 -> 1877` on FLEURS and `1595 -> 1909` on MLS).
2. **Why Experiment 2 improved FLEURS and needed a repetition guard on MLS**: Switching only the training labels to cased, punctuated German (`google/fleurs`, `raw_transcription`) let LoRA reinforce Whisper's native style (`0.651 -> 0.497` nats/word) instead of fighting it, avoiding the spelling degradation seen in Experiment 1 and reducing FLEURS normalized WER from `9.78%` to `9.40%` under greedy decoding (single training run, `seed=42`). Under greedy decoding, out-of-domain MLS was still worse than the baseline (`13.24%` vs. `11.80%`) due to 15 quotation-mark repetition loops; applying Whisper's documented temperature-fallback guard (`temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`, `compression_ratio_threshold=1.35`, `logprob_threshold=-1.0`) identically to both models (Experiment 2b) left the baseline unchanged (`0` fallbacks) and brought Exp 2 to `9.31%` on FLEURS and `11.68%` on MLS (`11.80%` baseline).
3. **Practical rule of thumb**: Before fine-tuning Whisper (or any pretrained seq2seq model), always inspect your target transcripts and run a quick style-likelihood check like [`scripts/style_nll_check.py`](../scripts/style_nll_check.py). If your dataset is lowercased or stripped of punctuation, your fine-tuning budget will be wasted overwriting the decoder's formatting prior — hurting word accuracy even when cross-entropy loss drops rapidly.

---

## Part 2: AWS Cloud Deployment Concepts

### 7. AWS Regions (`eu-central-1`)
AWS operates physically separate geographic clusters of data centers called **Regions** (e.g., `eu-central-1` = Frankfurt, Germany; `us-east-1` = N. Virginia). Resources like S3 buckets and SageMaker endpoints live inside a specific region — choosing `eu-central-1` keeps latency low from Germany and ensures S3 buckets and SageMaker containers reside in the same region (free intra-region S3-to-SageMaker transfer).
- Used in: [`deploy/deploy_serverless.py`](../deploy/deploy_serverless.py) (`DEFAULT_REGION = "eu-central-1"`).

---

### 8. IAM: Users, Roles, Policies, and Profiles
**AWS Identity and Access Management (IAM)** controls *who* can call *which* AWS APIs on *which* resources:
- **IAM User** (for humans / CLI): An identity with long-term access keys stored locally in `C:\Users\<you>\.aws\credentials` under a named **profile** (here `cloudft`). Code never embeds keys; `boto3.Session(profile_name="cloudft")` reads them from the local profile file.
- **IAM Role** (for AWS services): A temporary identity assumed by a service like SageMaker (`sagemaker.amazonaws.com`) via a **trust policy**. Roles have no static passwords or keys.
- **IAM Policy** (least privilege): A JSON document listing allowed `Action`s and exact `Resource` ARNs. In [`deploy/deploy_serverless.py`](../deploy/deploy_serverless.py) (`create_minimal_sagemaker_role`), our role can *only*:
  1. Read (`s3:GetObject`, `s3:ListBucket`) from our single model S3 bucket,
  2. Write logs to `/aws/sagemaker/Endpoints/*` in CloudWatch Logs,
  3. Pull the public Hugging Face inference Docker image from Amazon ECR.
- [`deploy/teardown.py`](../deploy/teardown.py) deletes this inline policy and IAM role when finished.

---

### 9. Amazon S3 (Simple Storage Service)
**S3** is durable object storage organized into globally unique **buckets** containing **objects** identified by keys (like `s3://whisper-de-lora-<account>-eu-central-1/models/whisper-small-de-lora/model.tar.gz`).
- SageMaker does not receive model files directly from your laptop; instead you upload `model.tar.gz` to S3, and SageMaker downloads it from S3 when starting a container.
- In `eu-central-1`, S3 Standard costs **$0.0245 per GB/month**, so keeping a ~460 MB `model.tar.gz` costs roughly **$0.011/month (~1 cent/month)** — which is why `deploy/teardown.py` deletes all compute/IAM resources and leaves only this S3 bucket.
- Used in: [`deploy/merge_and_package.py`](../deploy/merge_and_package.py) (builds `model.tar.gz`) and [`deploy/deploy_serverless.py`](../deploy/deploy_serverless.py) (creates private bucket with public access blocked and uploads archive).

---

### 10. SageMaker Inference Architecture: Model, Endpoint Config, Endpoint
SageMaker splits deployment into three decoupled AWS resources (and [`deploy/teardown.py`](../deploy/teardown.py) deletes all three in reverse order):

1. **SageMaker Model**: Pairs a container image URI (here AWS's prebuilt Hugging Face PyTorch 2.6.0 / Transformers 4.51.3 / Python 3.12 CPU Deep Learning Container in `eu-central-1`) with your S3 `model.tar.gz` artifact and IAM execution role.
2. **Endpoint Configuration**: Defines the compute capacity and scaling behavior — here `ServerlessInferenceConfig(memory_size_in_mb=6144, max_concurrency=1)`.
3. **Endpoint**: The live HTTPS API (`whisper-small-de-lora-serverless`) that clients invoke via `sagemaker-runtime:InvokeEndpoint` ([`deploy/test_endpoint.py`](../deploy/test_endpoint.py)).

Inside the container, the **Hugging Face Inference Toolkit** automatically detects `code/inference.py` inside `model.tar.gz` and calls four hook functions ([`deploy/code/inference.py`](../deploy/code/inference.py)):
- `model_fn(model_dir)` — runs **once** on container startup to load Whisper into RAM.
- `input_fn(request_body, content_type)` — runs per request to decode WAV/FLAC/OGG or base64 JSON into a 16 kHz float32 waveform.
- `predict_fn(data, model_bundle)` — runs `model.generate(..., language="german", task="transcribe")`.
- `output_fn(prediction, accept)` — serializes the JSON transcript + latency response.

---

### 11. Serverless vs. Real-Time Inference, Cold Starts, and Billing
| Dimension | Real-Time Endpoint (Always-On) | Serverless Inference (Used Here) |
| --- | --- | --- |
| **Compute** | Dedicated EC2 instance (CPU or GPU) running 24/7 | Ephemeral CPU containers (1–6 GB RAM) spun up on demand |
| **Idle cost** | Bills every hour even with 0 requests (e.g., ~$0.14–$1.40+/hr) | **$0.00/hour** when idle |
| **Active billing** | Flat hourly rate | **$0.00012/sec** at 6144 MB in `eu-central-1` (billed per ms) + $0.016/GB payload |
| **Cold start** | None (always warm) | Yes — first request after idle downloads `model.tar.gz`, loads Whisper into RAM (typically 15–45 s) |
| **Warm latency** | Consistent low latency | Fast once container is warm (~2–6 s per clip on 6 GB CPU vCPUs) |
| **Best fit** | Steady production traffic / GPU latency SLAs | Portfolio demos, sporadic traffic, zero-waste learning projects |

**Why Serverless for this project**: Leaving an always-on instance running by accident costs tens to hundreds of dollars a month. With SageMaker Serverless Inference (`memory_size_in_mb=6144, max_concurrency=1`), running 3 test clips totaling ~30 seconds of compute costs roughly **$0.0036 (< 1 cent)** — and **$0.00** while idle — easily covered by AWS's new-account Free Plan credits ($100–$200).
