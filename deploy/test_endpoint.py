"""Test German Whisper inference either locally (inference.py on CPU) or on AWS SageMaker.

Extracts 3 German audio clips from the prepared test dataset into a temporary
folder on D:, sends each clip to the endpoint, and records transcripts plus
cold-start and warm latencies into results/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import boto3
import soundfile as sf
from datasets import Audio, load_from_disk

DEFAULT_STATE_PATH = Path(r"D:\Cloud_FineTuning_work\aws_deployment_state.json")
DEFAULT_CLIPS_DIR = Path(r"D:\Cloud_FineTuning_work\sample_clips")
DEFAULT_DATASET_PATH = Path(r"D:\Cloud_FineTuning_work\data\fleurs_test")
DEFAULT_MERGED_DIR = Path(r"D:\Cloud_FineTuning_work\merged_model")


def export_sample_wavs(dataset_path: Path, clips_dir: Path, indices: list[int]) -> list[dict]:
    """Export selected German clips as 16 kHz WAV files on D:."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    ds = load_from_disk(str(dataset_path)).cast_column("audio", Audio(sampling_rate=16000, decode=True))
    exported = []
    for i, idx in enumerate(indices):
        ex = ds[idx]
        wav_path = clips_dir / f"sample_{i + 1}_{ex['id']}.wav"
        sf.write(str(wav_path), ex["audio"]["array"], 16000, subtype="PCM_16")
        exported.append(
            {
                "clip_index": i + 1,
                "sample_id": str(ex["id"]),
                "wav_path": str(wav_path),
                "duration_sec": round(float(ex["duration_sec"]), 2),
                "reference": str(ex["transcript"]),
            }
        )
    return exported


def run_local_test(clips: list[dict], merged_dir: Path) -> dict:
    """Invoke deploy/code/inference.py locally on CPU to verify packaging before AWS upload."""
    sys.path.insert(0, str(Path("deploy/code").resolve()))
    import inference  # type: ignore

    # Force CPU execution to mirror SageMaker Serverless Inference
    import torch

    orig_cuda_avail = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        t_load0 = time.perf_counter()
        bundle = inference.model_fn(str(merged_dir))
        model_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

        results = []
        for clip in clips:
            raw_bytes = Path(clip["wav_path"]).read_bytes()
            t0 = time.perf_counter()
            parsed = inference.input_fn(raw_bytes, "audio/wav")
            pred = inference.predict_fn(parsed, bundle)
            body, _ctype = inference.output_fn(pred, "application/json")
            e2e_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            payload = json.loads(body)
            results.append(
                {
                    "clip_index": clip["clip_index"],
                    "sample_id": clip["sample_id"],
                    "duration_sec": clip["duration_sec"],
                    "reference": clip["reference"],
                    "prediction": payload["text"],
                    "e2e_latency_ms": e2e_ms,
                    "model_inference_ms": payload["inference_ms"],
                }
            )
        return {
            "mode": "local_cpu",
            "merged_dir": str(merged_dir),
            "model_load_ms": model_load_ms,
            "clips": results,
        }
    finally:
        torch.cuda.is_available = orig_cuda_avail


def run_aws_test(clips: list[dict], state: dict) -> dict:
    """Invoke the live AWS SageMaker Serverless endpoint on 3 clips (cold + 2 warm)."""
    session = boto3.Session(profile_name=state["profile"], region_name=state["region"])
    runtime = session.client("sagemaker-runtime")
    endpoint_name = state["endpoint_name"]

    results = []
    for i, clip in enumerate(clips):
        raw_bytes = Path(clip["wav_path"]).read_bytes()
        call_type = "cold_start" if i == 0 else "warm"
        print(f"Invoking {endpoint_name} [{call_type}] clip {clip['clip_index']} ({clip['duration_sec']} s)...")
        t0 = time.perf_counter()
        resp = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType="audio/wav",
            Accept="application/json",
            Body=raw_bytes,
        )
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        payload = json.loads(resp["Body"].read().decode("utf-8"))
        results.append(
            {
                "clip_index": clip["clip_index"],
                "call_type": call_type,
                "sample_id": clip["sample_id"],
                "duration_sec": clip["duration_sec"],
                "reference": clip["reference"],
                "prediction": payload["text"],
                "e2e_latency_ms": e2e_ms,
                "container_inference_ms": payload.get("inference_ms"),
            }
        )

    warm_latencies = [r["e2e_latency_ms"] for r in results[1:]]
    return {
        "mode": "aws_sagemaker_serverless",
        "region": state["region"],
        "endpoint_name": endpoint_name,
        "memory_size_in_mb": state["memory_size_in_mb"],
        "cold_start_latency_ms": results[0]["e2e_latency_ms"],
        "mean_warm_latency_ms": round(sum(warm_latencies) / max(len(warm_latencies), 1), 1),
        "clips": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test German Whisper endpoint locally or on AWS.")
    parser.add_argument("--mode", choices=["local", "aws"], default="aws")
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--merged-dir", type=Path, default=DEFAULT_MERGED_DIR)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    parser.add_argument("--out-path", type=Path, default=None)
    args = parser.parse_args()

    # 3 short-to-medium German clips from FLEURS test
    clips = export_sample_wavs(args.dataset_path, args.clips_dir, indices=[0, 5, 12])

    if args.mode == "local":
        report = run_local_test(clips, args.merged_dir)
        out_path = args.out_path or Path("results/local_cpu_handler_test.json")
    else:
        if not args.state_path.exists():
            raise FileNotFoundError(f"Deployment state file not found: {args.state_path}")
        state = json.loads(args.state_path.read_text(encoding="utf-8"))
        report = run_aws_test(clips, state)
        out_path = args.out_path or Path("results/aws_endpoint_test.json")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved endpoint test report -> {out_path}")


if __name__ == "__main__":
    main()
