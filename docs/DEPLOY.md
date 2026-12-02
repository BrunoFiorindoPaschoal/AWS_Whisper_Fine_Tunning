# AWS Deployment Guide: SageMaker Serverless Inference (`eu-north-1`)

> **Current Status**: **run live on 2026-12-02** in `eu-north-1` (Stockholm) with 3072 MB, then torn down. Results: `results/aws_endpoint_test.json`; the problems met and their fixes are in `DEVLOG.md` ("Phase 3b").
>
> **Two account limits to know before you start (new AWS Free-plan accounts):**
> 1. The account is **locked to one region** by an AWS service control policy. Calls in any other region fail with `AccessDenied ... explicit deny in a service control policy`. Find your region in the console (top right) and pass it with `--region`.
> 2. **Serverless memory is capped at 3072 MB** per endpoint (`ResourceLimitExceeded`). Use `--memory-mb 3072` (the default now) or request a higher quota in Service Quotas.

---

## Architecture Overview

```
Local RTX 2060 (LoRA adapter, 3.39 MB for r=8 / 13.52 MB for r=32)
        │  deploy/merge_and_package.py (merge_and_unload -> FP16 safetensors + code/inference.py)
        ▼
D:\Cloud_FineTuning_work\model.tar.gz (426.20 MB verified)
        │  deploy/deploy_serverless.py (boto3 S3 upload)
        ▼
Amazon S3 Bucket (eu-central-1, private, ~$0.011/month)
        │  SageMaker Model + ServerlessInferenceConfig (6144 MB CPU, max_concurrency=1)
        ▼
Amazon SageMaker Serverless Endpoint (scales to 0 when idle -> $0.00/hr)
        │  deploy/test_endpoint.py (3 German WAV clips: 1 cold start + 2 warm)
        ▼
deploy/teardown.py (deletes Endpoint, EndpointConfig, Model, IAM Role; keeps S3 bucket only)
```

---

## Prerequisites

1. **Python environment** on `D:\Cloud_FineTuning_work\.venv` (with `boto3==1.44.17`, `sagemaker==2.257.7`, `awscli==1.46.3` already installed).
2. **AWS IAM User** with valid access keys for profile `cloudft` in `C:\Users\bhfpa\.aws\credentials` (never commit this file!):
   ```ini
   [cloudft]
   aws_access_key_id = YOUR_ACCESS_KEY_ID
   aws_secret_access_key = YOUR_SECRET_ACCESS_KEY
   ```
   And `C:\Users\bhfpa\.aws\config`:
   ```ini
   [profile cloudft]
   region = eu-north-1
   output = json
   ```
   The `cloudft` IAM user needs permissions to create/upload to an S3 bucket, create/delete the `whisper-de-lora-sagemaker-role` IAM role and inline policy, and create/invoke/delete SageMaker models, endpoint configs, and endpoints in `eu-central-1`.
3. **Verified container image** (automatically selected by `sagemaker==2.257.7` in `eu-central-1`):
   `763104351884.dkr.ecr.eu-central-1.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04`

---

## Step-by-Step Deployment Commands (PowerShell)

Always keep Hugging Face / temp paths on `D:` so `C:` stays clean:

```powershell
$work = "D:\Cloud_FineTuning_work"
$env:HF_HOME = "$work\hf_cache"
$env:TMP = "$work\tmp"
$env:TEMP = "$work\tmp"
$py = "$work\.venv\Scripts\python.exe"
```

### Step 1: Verify AWS Credentials (never prints keys)
```powershell
& $py deploy/deploy_serverless.py --check-only
```
Expected output: `Authenticated to AWS account <ACCOUNT_ID> in eu-central-1 (sagemaker SDK 2.257.7).`

### Step 2: Merge LoRA Adapter & Package `model.tar.gz`
(Already built at `D:\Cloud_FineTuning_work\model.tar.gz` — **426.20 MB** — using `lora_r8_a4`, which had lower out-of-domain forgetting on FLEURS.)
```powershell
& $py deploy/merge_and_package.py `
  --adapter-path "$work\checkpoints\lora_r8_a4\best_adapter" `
  --merged-dir "$work\merged_model" `
  --tar-path "$work\model.tar.gz" `
  --save-dtype float16
```
Optional local CPU dry-run of the exact SageMaker handler (`deploy/code/inference.py`):
```powershell
& $py deploy/test_endpoint.py --mode local
```
Already verified locally (`results/local_cpu_handler_test.json`): CPU model load took **6,477.8 ms**, and transcribing 3 real German WAV clips (17.94 s, 8.40 s, 16.02 s) took **5,285.3 ms**, **2,934.3 ms**, and **3,512.3 ms** end-to-end.

### Step 3: Upload to S3 & Deploy SageMaker Serverless Endpoint
```powershell
& $py deploy/deploy_serverless.py `
  --profile cloudft `
  --region eu-north-1 `
  --memory-mb 3072 `
  --max-concurrency 1
```
What this script creates (recorded in `D:\Cloud_FineTuning_work\aws_deployment_state.json`):
- Private S3 bucket `whisper-de-lora-<account_id>-eu-central-1` with public access blocked + object `models/whisper-small-de-lora/model.tar.gz`
- Minimal IAM execution role `whisper-de-lora-sagemaker-role` (inline policy `whisper-de-lora-sagemaker-minimal`: S3 read on that single bucket, CloudWatch Logs for `/aws/sagemaker/Endpoints/*`, ECR pull)
- SageMaker Model `whisper-small-de-lora-serverless-model`
- SageMaker EndpointConfig & Endpoint `whisper-small-de-lora-serverless` (CPU, 6144 MB RAM, max concurrency 1)

Deployment typically takes 3–5 minutes until the endpoint status reaches `InService`.

### Step 4: Invoke Endpoint on 3 German Audio Clips (Cold Start + Warm)
```powershell
& $py deploy/test_endpoint.py --mode aws
```
This exports 3 German clips from `fleurs_test` into `D:\Cloud_FineTuning_work\sample_clips\`, sends clip 1 (measuring cold-start latency) and clips 2–3 (measuring warm latency), and writes transcripts and latencies to `results/aws_endpoint_test.json`.

### Step 5: Teardown & Verification (Run Immediately After Testing!)
```powershell
& $py deploy/teardown.py
```
`deploy/teardown.py` deletes:
1. SageMaker Endpoint (`whisper-small-de-lora-serverless`)
2. SageMaker EndpointConfig (`whisper-small-de-lora-serverless`)
3. SageMaker Model (`whisper-small-de-lora-serverless-model`)
4. IAM inline policy (`whisper-de-lora-sagemaker-minimal`) and IAM Role (`whisper-de-lora-sagemaker-role`)

It intentionally leaves **only** the S3 bucket holding `model.tar.gz` (~1 cent/month) and verifies via `sagemaker:ListEndpoints` that **0 endpoints remain**.

---

## Cost Estimate (rates quoted for `eu-central-1`, Frankfurt, at 6144 MB; the live run used `eu-north-1` at 3072 MB, roughly half the per-second rate)

Sources:
- Amazon SageMaker Pricing: <https://aws.amazon.com/sagemaker/pricing/>
- Amazon S3 Pricing: <https://aws.amazon.com/s3/pricing/>
- AWS Free Tier & Free Plan Credits: <https://aws.amazon.com/free/>

| Resource | Rate (`eu-central-1`) | Expected Usage | Estimated Cost |
| --- | --- | --- | ---: |
| SageMaker Serverless Inference (6144 MB, On-Demand) | **$0.000120 / sec** (billed per ms) | 3 test clips (~30 s active compute total) | **~$0.0036** |
| SageMaker Serverless Data Processing | **$0.016 / GB** (in + out) | 3 WAV clips (~1.5 MB total) | **< $0.0001** |
| SageMaker Serverless Idle | **$0.00 / hr** | Scales to zero automatically | **$0.00** |
| Amazon S3 Standard Storage (kept after teardown) | **$0.0245 / GB-month** | ~0.46 GB (`model.tar.gz`) | **~$0.011 / month** |
| IAM Role & CloudWatch basic logs | Free / negligible | < 1 MB log stream | **$0.00** |

**What AWS Free Plan credits cover**:
- New AWS accounts on the **Free Plan** receive **$100 in credits upon sign-up** (up to **$200** after completing onboarding tasks), valid for up to 6 months with no surprise credit-card overages.
- Both S3 Standard storage and SageMaker Serverless Inference draw down from these credits — testing this endpoint dozens of times costs less than **$0.05** total, and storing `model.tar.gz` in S3 for 6 months costs ~$0.07.

---

## Fallback Alternative (If SageMaker Serverless Is Blocked by Account Quota or Plan Limits)

If `deploy_serverless.py` fails with a service quota error (e.g., `ResourceLimitExceeded` for Serverless Inference on a restricted Free Plan account), the cleanest pay-per-request alternative is **AWS Lambda Container Images via Amazon ECR**:

1. **Why it works**: AWS Lambda supports container images up to **10 GB** (plenty for PyTorch CPU + Whisper-small ~460 MB weights baked into the image) and up to **10,240 MB RAM** (6 vCPUs at 10 GB), billed per millisecond (~$0.000167/sec at 10 GB) with **1,000,000 free requests and 400,000 GB-seconds/month Always Free**.
2. **Requirement**: Requires **Docker** locally (not installed on this machine) to build a Linux `amd64` container image containing `transformers`, `torch` (CPU), `soundfile`, `merged_model/`, and a Lambda handler wrapping `deploy/code/inference.py`, then push it to a private Amazon ECR repository (`docker push <account>.dkr.ecr.eu-central-1.amazonaws.com/whisper-de-lora:latest`).
3. **Invocation**: Expose via an **AWS Lambda Function URL** (IAM-authenticated) or **API Gateway HTTP API**, keeping idle cost at **$0.00/month** (only ECR image storage ~$0.10/GB-month).
