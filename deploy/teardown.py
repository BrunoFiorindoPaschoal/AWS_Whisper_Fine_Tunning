"""Tear down all AWS SageMaker and IAM resources created by deploy_serverless.py.

Deletes:
1. SageMaker Endpoint
2. SageMaker Endpoint Configuration
3. SageMaker Model
4. IAM inline policies and IAM Role

Keeps ONLY the S3 bucket holding `model.tar.gz` (cents per month) unless
`--delete-bucket` is explicitly passed. Verifies zero endpoints remain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

DEFAULT_STATE_PATH = Path(r"D:\Cloud_FineTuning_work\aws_deployment_state.json")


def _safe_delete(label: str, fn) -> bool:
    try:
        fn()
        print(f"  [DELETED] {label}")
        return True
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        msg = exc.response.get("Error", {}).get("Message", "")
        if code in ("ValidationException", "NoSuchEntity", "ResourceNotFound") or "Could not find" in msg:
            print(f"  [SKIPPED] {label} (already deleted or not found)")
            return False
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete SageMaker endpoint, config, model, and IAM role.")
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--region", type=str, default=None)
    parser.add_argument("--endpoint-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--role-name", type=str, default=None)
    args = parser.parse_args()

    state: dict = {}
    if args.state_path.exists():
        state = json.loads(args.state_path.read_text(encoding="utf-8"))

    profile = args.profile or state.get("profile", "cloudft")
    region = args.region or state.get("region", "eu-central-1")
    endpoint_name = args.endpoint_name or state.get("endpoint_name", "whisper-small-de-lora-serverless")
    endpoint_config_name = state.get("endpoint_config_name", endpoint_name)
    model_name = args.model_name or state.get("model_name", f"{endpoint_name}-model")
    role_name = args.role_name or state.get("role_name", "whisper-de-lora-sagemaker-role")
    bucket_name = state.get("bucket_name")

    session = boto3.Session(profile_name=profile, region_name=region)
    sm = session.client("sagemaker")
    iam = session.client("iam")

    print(f"Tearing down resources in {region} (profile={profile})...")
    _safe_delete(
        f"SageMaker Endpoint '{endpoint_name}'",
        lambda: sm.delete_endpoint(EndpointName=endpoint_name),
    )
    _safe_delete(
        f"SageMaker EndpointConfig '{endpoint_config_name}'",
        lambda: sm.delete_endpoint_config(EndpointConfigName=endpoint_config_name),
    )
    _safe_delete(
        f"SageMaker Model '{model_name}'",
        lambda: sm.delete_model(ModelName=model_name),
    )

    # Remove all inline and managed policies before deleting IAM role
    try:
        inline_names = iam.list_role_policies(RoleName=role_name).get("PolicyNames", [])
        for pname in inline_names:
            _safe_delete(
                f"IAM Inline Policy '{pname}'",
                lambda p=pname: iam.delete_role_policy(RoleName=role_name, PolicyName=p),
            )
        attached = iam.list_attached_role_policies(RoleName=role_name).get("AttachedPolicies", [])
        for pol in attached:
            _safe_delete(
                f"IAM Attached Policy '{pol['PolicyName']}'",
                lambda arn=pol["PolicyArn"]: iam.detach_role_policy(RoleName=role_name, PolicyArn=arn),
            )
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "NoSuchEntity":
            raise

    _safe_delete(
        f"IAM Role '{role_name}'",
        lambda: iam.delete_role(RoleName=role_name),
    )

    if bucket_name:
        print(f"  [KEPT]    S3 Bucket 's3://{bucket_name}' (holds model.tar.gz only)")

    # Verification: list remaining SageMaker endpoints
    remaining = sm.list_endpoints().get("Endpoints", [])
    print(f"\nVerification — remaining SageMaker endpoints in {region}: {len(remaining)}")
    for ep in remaining:
        print(f"  - {ep['EndpointName']} ({ep['EndpointStatus']})")
    if remaining:
        raise SystemExit(1)
    print("Teardown verified clean.")


if __name__ == "__main__":
    main()
