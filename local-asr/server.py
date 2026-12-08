#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "sherpa-onnx>=1.10.0",
#   "numpy>=1.26.0",
#   "fastapi>=0.115.0",
#   "uvicorn>=0.32.0",
#   "python-multipart>=0.0.12",
# ]
# ///
"""
Local OpenAI-compatible ASR HTTP server powered by sherpa-onnx (CPU INT8).

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/audio/transcriptions   (multipart/form-data: file, model, language)

Environment variables:
  LOCAL_ASR_MODEL            sense-voice-small (default) | paraformer-bilingual
  LOCAL_ASR_HOST             127.0.0.1 (default; loopback only)
  LOCAL_ASR_PORT             8787 (default)
  LOCAL_ASR_THREADS          4 (default; sweet spot for 8-core Zen 3 CPUs)
  LOCAL_ASR_CACHE_DIR        ~/.cache/pi-voice-bridge/models (default)
  LOCAL_ASR_MODEL_URL        optional mirror URL override for the .tar.bz2 archive
  LOCAL_ASR_MODEL_SHA256     optional SHA-256 hex digest to verify downloaded archive
  LOCAL_ASR_API_KEY          optional Bearer token required on /v1/audio/transcriptions
  LOCAL_ASR_MAX_UPLOAD_BYTES max WAV upload size in bytes (default: 26214400 = 25 MB)

Note: SenseVoice runs multilingual auto-detection (zh/en/ja/ko/yue) fixed at recognizer
load time; per-request `language` form values are logged and echoed in `verbose_json`
for OpenAI API compatibility.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import re
import tarfile
import threading
import time
import traceback
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np
import sherpa_onnx
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

MODEL_SPECS: dict[str, dict[str, str]] = {
    "sense-voice-small": {
        "dir_name": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2",
        "kind": "sense_voice",
        "model_file": "model.int8.onnx",
        "fallback_model_file": "model.onnx",
        "tokens_file": "tokens.txt",
    },
    "paraformer-bilingual": {
        "dir_name": "sherpa-onnx-paraformer-zh-2023-09-14",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2",
        "kind": "paraformer",
        "model_file": "model.int8.onnx",
        "fallback_model_file": "model.onnx",
        "tokens_file": "tokens.txt",
    },
}

SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+\|>")


def resolve_cache_dir() -> Path:
    custom = os.environ.get("LOCAL_ASR_CACHE_DIR", "").strip()
    if custom:
        return Path(custom).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "pi-voice-bridge" / "models"


def ensure_model_downloaded(model_key: str) -> tuple[Path, dict[str, str]]:
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unsupported LOCAL_ASR_MODEL '{model_key}'. Choose from: {', '.join(MODEL_SPECS)}")

    spec = MODEL_SPECS[model_key]
    cache_dir = resolve_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir = cache_dir / spec["dir_name"]

    model_file = model_dir / spec["model_file"]
    fallback_file = model_dir / spec["fallback_model_file"]
    tokens_file = model_dir / spec["tokens_file"]

    if (model_file.exists() or fallback_file.exists()) and tokens_file.exists():
        return model_dir, spec

    url = os.environ.get("LOCAL_ASR_MODEL_URL", "").strip() or spec["url"]
    archive_path = cache_dir / f"{spec['dir_name']}.tar.bz2"
    part_path = cache_dir / f"{spec['dir_name']}.tar.bz2.part"

    print(f"[local-asr] Downloading {model_key} from {url} ...", flush=True)
    t0 = time.perf_counter()

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0 and block_num % 200 == 0:
            pct = min(100.0, (block_num * block_size / total_size) * 100.0)
            print(f"[local-asr] Download progress: {pct:.1f}%", flush=True)

    try:
        urllib.request.urlretrieve(url, part_path, reporthook=_progress)
        part_path.replace(archive_path)
    finally:
        if part_path.exists():
            part_path.unlink(missing_ok=True)

    expected_sha256 = os.environ.get("LOCAL_ASR_MODEL_SHA256", "").strip().lower()
    if expected_sha256:
        digest = hashlib.sha256()
        with archive_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_sha256 = digest.hexdigest()
        if not hmac.compare_digest(actual_sha256, expected_sha256):
            archive_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded archive SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
            )

    print(f"[local-asr] Downloaded in {time.perf_counter() - t0:.1f}s. Extracting...", flush=True)
    _safe_extract_tar_bz2(archive_path, cache_dir)
    archive_path.unlink(missing_ok=True)
    print(f"[local-asr] Model ready at {model_dir}", flush=True)
    return model_dir, spec


def _safe_extract_tar_bz2(archive_path: Path, dest_dir: Path) -> None:
    resolved_dest = dest_dir.resolve()
    with tarfile.open(archive_path, "r:bz2") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(path=dest_dir, filter="data")
            return
        # Safe fallback for unpatched Python 3.10.0..3.10.11 / 3.11.0..3.11.3 lacking PEP 706 filter="data"
        safe_members: list[tarfile.TarInfo] = []
        for member in tar.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise RuntimeError(f"Refusing unsafe tar member: {member.name}")
            target = (resolved_dest / member.name).resolve()
            if target != resolved_dest and not target.is_relative_to(resolved_dest):
                raise RuntimeError(f"Refusing path traversal in tar archive: {member.name}")
            safe_members.append(member)
        tar.extractall(path=dest_dir, members=safe_members)


def load_recognizer(model_key: str, num_threads: int) -> sherpa_onnx.OfflineRecognizer:
    model_dir, spec = ensure_model_downloaded(model_key)
    model_path = model_dir / spec["model_file"]
    if not model_path.exists():
        model_path = model_dir / spec["fallback_model_file"]
    tokens_path = model_dir / spec["tokens_file"]

    t0 = time.perf_counter()
    if spec["kind"] == "sense_voice":
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=num_threads,
            use_itn=True,
            debug=False,
        )
    else:
        recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
            paraformer=str(model_path),
            tokens=str(tokens_path),
            num_threads=num_threads,
            debug=False,
        )
    print(
        f"[local-asr] Loaded {model_key} ({model_path.name}, threads={num_threads}) in {(time.perf_counter() - t0) * 1000:.0f}ms",
        flush=True,
    )
    return recognizer


def decode_wav_bytes(data: bytes) -> tuple[np.ndarray, int]:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except wave.Error as exc:
        raise HTTPException(status_code=400, detail=f"Invalid WAV audio: {exc}") from exc

    if sample_width != 2:
        raise HTTPException(status_code=400, detail=f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels)[:, 0]
    return samples, sample_rate


MODEL_KEY = os.environ.get("LOCAL_ASR_MODEL", "sense-voice-small").strip() or "sense-voice-small"
NUM_THREADS = max(1, int(os.environ.get("LOCAL_ASR_THREADS", "4")))
HOST = os.environ.get("LOCAL_ASR_HOST", "127.0.0.1").strip() or "127.0.0.1"
PORT = int(os.environ.get("LOCAL_ASR_PORT", "8787"))
API_KEY = os.environ.get("LOCAL_ASR_API_KEY", "").strip()
MAX_UPLOAD_BYTES = max(1024, int(os.environ.get("LOCAL_ASR_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024))))
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

RECOGNIZER: sherpa_onnx.OfflineRecognizer | None = None
DECODE_LOCK = threading.Lock()

app = FastAPI(title="pi-voice-bridge local ASR", version="0.1.0")


@app.on_event("startup")
def _startup() -> None:
    global RECOGNIZER
    if HOST.lower() not in LOOPBACK_HOSTS and not API_KEY:
        print(
            f"[local-asr] WARNING: Binding to non-loopback host {HOST} without LOCAL_ASR_API_KEY authentication!",
            flush=True,
        )
    RECOGNIZER = load_recognizer(MODEL_KEY, NUM_THREADS)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": RECOGNIZER is not None,
        "engine": "sherpa-onnx",
        "model": MODEL_KEY,
        "threads": NUM_THREADS,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL_KEY, "object": "model", "owned_by": "sherpa-onnx"}],
    }


@app.post("/v1/audio/transcriptions")
def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default=MODEL_KEY),
    language: str | None = Form(default=None),
    response_format: str = Form(default="json"),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    if API_KEY:
        expected = f"Bearer {API_KEY}"
        if not authorization or not hmac.compare_digest(authorization.strip(), expected):
            raise HTTPException(status_code=401, detail="Unauthorized")

    if RECOGNIZER is None:
        raise HTTPException(status_code=503, detail="Model not initialized yet")

    raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio upload exceeds {MAX_UPLOAD_BYTES} byte limit",
        )
    if not raw_bytes:
        return {"text": ""}

    samples, sample_rate = decode_wav_bytes(raw_bytes)
    if samples.size == 0:
        return {"text": ""}

    audio_ms = round((samples.size / sample_rate) * 1000)
    t0 = time.perf_counter()

    try:
        with DECODE_LOCK:
            stream = RECOGNIZER.create_stream()
            stream.accept_waveform(sample_rate, samples)
            RECOGNIZER.decode_stream(stream)
            raw_text = stream.result.text or ""
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"ASR decode error: {exc}") from exc

    text = SENSEVOICE_TAG_RE.sub("", raw_text).strip()
    infer_ms = round((time.perf_counter() - t0) * 1000, 1)
    print(
        f"[local-asr] model={model} lang={language or 'auto'} audio={audio_ms}ms infer={infer_ms}ms text={text[:60]!r}",
        flush=True,
    )

    if response_format == "verbose_json":
        return {
            "text": text,
            "language": language or "auto",
            "duration": audio_ms / 1000.0,
            "infer_ms": infer_ms,
        }
    return {"text": text}


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
