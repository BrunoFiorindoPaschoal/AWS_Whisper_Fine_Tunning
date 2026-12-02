"""Deploy merged German Whisper model to AWS SageMaker Serverless Inference.

Uses:
- AWS profile `cloudft` (configurable) in region `eu-north-1 (Stockholm)`
- S3 bucket to host `model.tar.gz`
- Minimal-privilege IAM execution role (deleted by deploy/teardown.py)
- SageMaker Python SDK v2 (`sagemaker==2.257.7`) with Hugging Face CPU DLC
  (PyTorch 2.6.0, Transformers 4.51.3, Python 3.12)
- ServerlessInferenceConfig(memory_size_in_mb=3072, max_concurrency=1) -> pay per request only

NEVER logs or prints AWS credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("SAGEMAKER_SUPPRESS_V2_WARNING", "1")

import boto3
from botocore.exceptions import ClientError, NoCredentialsError, ProfileNotFound
import sagemaker
from sagemaker.huggingface import HuggingFaceModel
from sagemaker.serverless import ServerlessInferenceConfig

DEFAULT_PROFILE = "cloudft"
DEFAULT_REGION = "eu-north-1"  # the Free-plan account is region-locked here (see DEVLOG)
DEFAULT_TAR_PATH = Path(r"D:\Cloud_FineTuning_work\model.tar.gz")
DEFAULT_STATE_PATH = Path(r"D:\Cloud_FineTuning_work\aws_deployment_state.json")

# Verified against sagemaker==2.257.7 in eu-central-1 and used live in eu-north-1:
# 763104351884.dkr.ecr.eu-central-1.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers4.51.3-cpu-py312-ubuntu22.04
DLC_TRANSFORMERS_VERSION = "4.51.3"
DLC_PYTORCH_VERSION = "2.6.0"
DLC_PY_VERSION = "py312"


def ensure_s3_bucket(s3_client, bucket_name: str, region: str) -> None:
    """Create the S3 bucket in the target region if it does not already exist."""
    try:
        s3_client.head_bucket(Bucket=bucket_name)
        print(f"Reusing existing S3 bucket: s3://{bucket_name}")
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("404", "NoSuchBucket"):
            print(f"Creating S3 bucket: s3://{bucket_name} ({region})...")
            kwargs = {"Bucket": bucket_name}
            if region != "us-east-1":
                kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
            s3_client.create_bucket(**kwargs)
            # Block all public access
            s3_client.put_public_access_block(
                Bucket=bucket_name,
                PublicAccessBlockConfiguration={
                    "BlockPublicAcls": True,
                    "IgnorePublicAcls": True,
                    "BlockPublicPolicy": True,
                    "RestrictPublicBuckets": True,
                },
            )
        else:
            raise


def create_minimal_sagemaker_role(iam_client, role_name: str, bucket_name: str, region: str, account_id: str) -> str:
    """Create a least-privilege IAM execution role for SageMaker Serverless Inference."""
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": "sagemaker.amazonaws.com"},
                "Action": "sts:AssumeRole",
            }
        ],
    }

    try:
        resp = iam_client.get_role(RoleName=role_name)
        role_arn = resp["Role"]["Arn"]
        print(f"Reusing existing IAM role: {role_arn}")
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchEntity":
            raise
        print(f"Creating IAM execution role: {role_name}...")
        resp = iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description="Least-privilege SageMaker Serverless execution role for German Whisper LoRA",
        )
        role_arn = resp["Role"]["Arn"]

    inline_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "ReadModelArtifactFromBucket",
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:ListBucket"],
                "Resource": [
                    f"arn:aws:s3:::{bucket_name}",
                    f"arn:aws:s3:::{bucket_name}/*",
                ],
            },
            {
                "Sid": "WriteEndpointCloudWatchLogs",
                "Effect": "Allow",
                "Action": [
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                    "logs:DescribeLogStreams",
                ],
                "Resource": f"arn:aws:logs:{region}:{account_id}:log-group:/aws/sagemaker/Endpoints/*",
            },
            {
                "Sid": "PullHuggingFaceInferenceContainer",
                "Effect": "Allow",
                "Action": [
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                "Resource": "*",
            },
        ],
    }

    iam_client.put_role_policy(
        RoleName=role_name,
        PolicyName="whisper-de-lora-sagemaker-minimal",
        PolicyDocument=json.dumps(inline_policy),
    )
    print("Waiting 10 s for IAM role propagation...")
    time.sleep(10)
    return role_arn


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy German Whisper model to SageMaker Serverless.")
    parser.add_argument("--profile", type=str, default=DEFAULT_PROFILE)
    parser.add_argument("--region", type=str, default=DEFAULT_REGION)
    parser.add_argument("--tar-path", type=Path, default=DEFAULT_TAR_PATH)
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--memory-mb", type=int, default=3072, choices=[1024, 2048, 3072, 4096, 5120, 6144])
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--endpoint-name", type=str, default="whisper-small-de-lora-serverless")
    parser.add_argument("--role-name", type=str, default="whisper-de-lora-sagemaker-role")
    parser.add_argument("--check-only", action="store_true", help="Only verify AWS credentials and exit.")
    args = parser.parse_args()

    try:
        boto_session = boto3.Session(profile_name=args.profile, region_name=args.region)
        sts = boto_session.client("sts")
        identity = sts.get_caller_identity()
    except (ProfileNotFound, NoCredentialsError, ClientError) as exc:
        print(f"AWS credentials check failed for profile '{args.profile}' in '{args.region}': {exc}")
        print("See docs/DEPLOY.md for step-by-step setup instructions.")
        raise SystemExit(2)

    account_id = identity["Account"]
    print(f"Authenticated to AWS account {account_id} in {args.region} (sagemaker SDK {sagemaker.__version__}).")
    if args.check_only:
        return

    if not args.tar_path.exists():
        raise FileNotFoundError(
            f"Model archive not found: {args.tar_path}. Run deploy/merge_and_package.py first."
        )

    bucket_name = f"whisper-de-lora-{account_id}-{args.region}"
    s3_key = "models/whisper-small-de-lora/model.tar.gz"
    s3_uri = f"s3://{bucket_name}/{s3_key}"
    model_name = f"{args.endpoint_name}-model"

    s3_client = boto_session.client("s3")
    iam_client = boto_session.client("iam")

    ensure_s3_bucket(s3_client, bucket_name, args.region)
    print(f"Uploading {args.tar_path} ({args.tar_path.stat().st_size / 1024**2:.1f} MB) -> {s3_uri} ...")
    s3_client.upload_file(str(args.tar_path), bucket_name, s3_key)
    print("Upload complete.")

    role_arn = create_minimal_sagemaker_role(
        iam_client, args.role_name, bucket_name, args.region, account_id
    )

    sm_session = sagemaker.Session(boto_session=boto_session, default_bucket=bucket_name)
    hf_model = HuggingFaceModel(
        model_data=s3_uri,
        role=role_arn,
        transformers_version=DLC_TRANSFORMERS_VERSION,
        pytorch_version=DLC_PYTORCH_VERSION,
        py_version=DLC_PY_VERSION,
        sagemaker_session=sm_session,
        name=model_name,
        env={
            "HF_HUB_OFFLINE": "1",
            # Without these the SDK sends an empty script name and the container silently
            # falls back to its default handler, which rejects audio/wav.
            "SAGEMAKER_PROGRAM": "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
            "OMP_NUM_THREADS": "4",
        },
    )

    serverless_config = ServerlessInferenceConfig(
        memory_size_in_mb=args.memory_mb,
        max_concurrency=args.max_concurrency,
    )

    print(
        f"Deploying SageMaker Serverless endpoint '{args.endpoint_name}' "
        f"(memory={args.memory_mb} MB, max_concurrency={args.max_concurrency})..."
    )
    t0 = time.perf_counter()
    hf_model.deploy(
        serverless_inference_config=serverless_config,
        endpoint_name=args.endpoint_name,
        wait=True,
    )
    deploy_sec = round(time.perf_counter() - t0, 1)

    state = {
        "profile": args.profile,
        "region": args.region,
        "account_id": account_id,
        "bucket_name": bucket_name,
        "s3_key": s3_key,
        "s3_uri": s3_uri,
        "role_name": args.role_name,
        "role_arn": role_arn,
        "model_name": model_name,
        "endpoint_config_name": args.endpoint_name,
        "endpoint_name": args.endpoint_name,
        "memory_size_in_mb": args.memory_mb,
        "max_concurrency": args.max_concurrency,
        "deploy_time_sec": deploy_sec,
    }
    args.state_path.parent.mkdir(parents=True, exist_ok=True)
    args.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    print(f"Endpoint '{args.endpoint_name}' is InService ({deploy_sec} s). State saved -> {args.state_path}")


if __name__ == "__main__":
    main()
