"""Custom SageMaker Hugging Face Inference Toolkit handler for German Whisper.

Supports:
- Raw audio bytes (Content-Type: audio/wav, audio/flac, audio/ogg, application/octet-stream)
- JSON payload with base64-encoded audio (Content-Type: application/json):
    {"audio_base64": "<base64 wav/flac/ogg>", "language": "german", "task": "transcribe"}
"""

from __future__ import annotations

import base64
import io
import json
import time
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor

TARGET_SR = 16000
GUARD_TEMPERATURES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
GUARD_COMPRESSION_RATIO_THRESHOLD: float = 1.35
GUARD_LOGPROB_THRESHOLD: float = -1.0
GUARD_SEED: int = 42


def _decode_audio_bytes(raw_bytes: bytes) -> tuple[np.ndarray, float]:
    """Decode WAV/FLAC/OGG bytes into 16 kHz mono float32 waveform."""
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != TARGET_SR:
        # Rational polyphase resampling avoids heavy librosa/numba cold-start overhead
        from math import gcd

        g = gcd(sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, sr // g).astype(np.float32)
    duration_sec = float(len(audio)) / TARGET_SR
    return audio, duration_sec


def model_fn(model_dir: str) -> dict[str, Any]:
    """Load merged Whisper model and processor onto CPU (or GPU if available)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Use float32 on CPU for native x86 AVX2 speed even when weights are stored in fp16
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir, torch_dtype=dtype)
    model.config.forced_decoder_ids = None
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.forced_decoder_ids = None
        model.generation_config.suppress_tokens = []
    model.to(device)
    model.eval()
    return {"model": model, "processor": processor, "device": device, "dtype": dtype}


def input_fn(request_body: bytes | str, content_type: str = "audio/wav") -> dict[str, Any]:
    """Parse incoming SageMaker request into a 16 kHz waveform and decode options."""
    ctype = (content_type or "audio/wav").split(";")[0].strip().lower()
    language = "german"
    task = "transcribe"

    # The SageMaker model server hands the body over as a bytearray, not bytes.
    if isinstance(request_body, bytearray):
        request_body = bytes(request_body)

    if ctype == "application/json":
        payload = json.loads(request_body.decode("utf-8") if isinstance(request_body, bytes) else request_body)
        if "audio_base64" not in payload:
            raise ValueError("JSON payload must contain 'audio_base64'.")
        raw_bytes = base64.b64decode(payload["audio_base64"])
        language = payload.get("language", language)
        task = payload.get("task", task)
    elif ctype in ("audio/wav", "audio/x-wav", "audio/flac", "audio/ogg", "application/octet-stream"):
        raw_bytes = request_body if isinstance(request_body, bytes) else request_body.encode("latin1")
    else:
        raise ValueError(f"Unsupported Content-Type: {content_type}")

    waveform, duration_sec = _decode_audio_bytes(raw_bytes)
    return {
        "waveform": waveform,
        "duration_sec": duration_sec,
        "language": language,
        "task": task,
    }


@torch.inference_mode()
def predict_fn(data: dict[str, Any], model_bundle: dict[str, Any]) -> dict[str, Any]:
    """Run Whisper transcription and return transcript plus latency metadata."""
    t0 = time.perf_counter()
    model = model_bundle["model"]
    processor = model_bundle["processor"]
    device = model_bundle["device"]
    dtype = model_bundle["dtype"]

    inputs = processor.feature_extractor(
        data["waveform"],
        sampling_rate=TARGET_SR,
        return_tensors="pt",
    )
    input_features = inputs.input_features.to(device=device, dtype=dtype)

    torch.manual_seed(GUARD_SEED)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(GUARD_SEED)

    generated_ids = model.generate(
        input_features,
        language=data["language"],
        task=data["task"],
        max_new_tokens=225,
        num_beams=1,
        temperature=GUARD_TEMPERATURES,
        compression_ratio_threshold=GUARD_COMPRESSION_RATIO_THRESHOLD,
        logprob_threshold=GUARD_LOGPROB_THRESHOLD,
        return_timestamps=False,
    )
    text = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "text": text,
        "language": data["language"],
        "task": data["task"],
        "duration_sec": round(data["duration_sec"], 2),
        "inference_ms": inference_ms,
    }


def output_fn(prediction: dict[str, Any], accept: str = "application/json") -> str:
    """Serialize prediction dictionary as UTF-8 JSON.

    Returns only the body: the Hugging Face inference toolkit sets the content type itself,
    and a (body, content_type) tuple would be sent back to the client as a JSON list.
    """
    return json.dumps(prediction, ensure_ascii=False)
