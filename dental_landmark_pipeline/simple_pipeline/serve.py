"""
serve.py - CPU FastAPI service for the PointNet++ baseline (Cloud Run / Docker).

  GET  /health    liveness + model load time
  POST /predict   multipart: file=<.obj>, jaw=upper|lower

Checkpoints: $CKPT_DIR/seg.pt and $CKPT_DIR/lm.pt (Cloud Run mounts a private bucket there).
Privacy: mesh contents are never logged; the upload is deleted right after inference.
"""

import os
import tempfile
import threading
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

import infer

CKPT_DIR = Path(os.environ.get("CKPT_DIR", "/ckpt"))
MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", 30)) * 1024 * 1024  # Cloud Run caps HTTP/1 bodies at 32 MiB
DEVICE = torch.device("cpu")

app = FastAPI(title="Dental segmentation + landmarks (PointNet++ baseline)",
              description=infer.DISCLAIMER)
_lock = threading.Lock()  # one scan at a time: each uses all CPU threads


@app.on_event("startup")
def _load():
    t0 = time.perf_counter()
    app.state.models = infer.load_models(CKPT_DIR / "seg.pt", CKPT_DIR / "lm.pt", DEVICE)
    app.state.model_load_seconds = round(time.perf_counter() - t0, 3)


def _run(data: bytes, jaw: str) -> dict:
    if jaw not in ("upper", "lower"):
        raise HTTPException(422, "jaw must be 'upper' or 'lower'")
    if not data:
        raise HTTPException(422, "empty file")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"file larger than {MAX_BYTES // 2**20} MB")
    with tempfile.TemporaryDirectory() as d:  # deleted on exit, even on error
        path = Path(d) / "scan.obj"
        path.write_bytes(data)
        with _lock:
            try:
                return infer.predict(path, jaw, *app.state.models, DEVICE)
            except Exception as e:  # malformed mesh etc.; type only, never contents
                raise HTTPException(400, f"inference failed: {type(e).__name__}") from None


@app.get("/health")
def health():
    return {"status": "ok", "model_load_seconds": app.state.model_load_seconds,
            "disclaimer": infer.DISCLAIMER}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...), jaw: str = Form(...)):
    data = await file.read(MAX_BYTES + 1)
    return await run_in_threadpool(_run, data, jaw)  # keep /health responsive during inference
