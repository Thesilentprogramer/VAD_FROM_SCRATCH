"""FastAPI app for VAD demo (Render Docker / local)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Allow importing monorepo `src` whether Space root is repo root or space/
ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
for candidate in (REPO_ROOT, ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from src.vad_inference import VADEngine  # noqa: E402

STATIC_DIR = ROOT / "static"
ASSETS_DIR = REPO_ROOT / "assets"
WEIGHTS_DIR = ROOT / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT = os.environ.get("VAD_CHECKPOINT", str(WEIGHTS_DIR / "best_cnn_transformer.pt"))
HF_MODEL_ID = os.environ.get("VAD_HF_MODEL_ID", "")


def _maybe_download_hub_weights() -> Optional[str]:
    """Download released weights from Hub if configured and missing locally."""
    local = Path(CHECKPOINT)
    if local.exists():
        return str(local)
    if not HF_MODEL_ID:
        return None
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=HF_MODEL_ID, filename="best_cnn_transformer.pt")
        return path
    except Exception as e:
        print(f"Hub weight download skipped: {e}")
        return None


ckpt_path = _maybe_download_hub_weights()
engine = VADEngine(model_checkpoint=ckpt_path)

app = FastAPI(title="VAD From Scratch", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "models": engine.available_models(),
        "checkpoint": ckpt_path,
        "hf_model_id": HF_MODEL_ID or None,
    }


@app.get("/api/sample")
def sample_audio():
    """Serve a bundled demo WAV for one-click testing."""
    candidates = [
        REPO_ROOT / "assets" / "samples" / "demo_speech.wav",
        ROOT / "assets" / "samples" / "demo_speech.wav",
        REPO_ROOT / "assets" / "demo_speech.wav",
    ]
    for path in candidates:
        if path.exists():
            return FileResponse(path, media_type="audio/wav", filename="demo_speech.wav")
    return JSONResponse({"error": "Sample WAV missing. Restart server after setup."}, status_code=404)


@app.get("/api/benchmark")
def benchmark():
    path = ASSETS_DIR / "benchmark_results.json"
    if not path.exists():
        # Also check space-local copy
        alt = ROOT / "assets" / "benchmark_results.json"
        path = alt if alt.exists() else path
    if not path.exists():
        return JSONResponse({"benchmark_table": [], "f1_vs_snr": {}, "note": "No results yet"})
    return json.loads(path.read_text())


def _parse_fsm(
    onset_threshold: float,
    offset_threshold: float,
    hangover_frames: int,
    onset_frames: int = 3,
) -> Dict[str, Any]:
    return {
        "onset_threshold": float(onset_threshold),
        "offset_threshold": float(offset_threshold),
        "hangover_frames": int(hangover_frames),
        "onset_frames": int(onset_frames),
    }


@app.post("/api/infer")
async def infer_upload(
    file: UploadFile = File(...),
    model: str = Form("threshold"),
    onset_threshold: float = Form(0.5),
    offset_threshold: float = Form(0.35),
    hangover_frames: int = Form(10),
    onset_frames: int = Form(3),
):
    data = await file.read()
    try:
        result = engine.infer_bytes(
            data,
            model_name=model,
            fsm_overrides=_parse_fsm(onset_threshold, offset_threshold, hangover_frames, onset_frames),
        )
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/infer_chunk")
async def infer_chunk(
    file: UploadFile = File(...),
    model: str = Form("threshold"),
    onset_threshold: float = Form(0.5),
    offset_threshold: float = Form(0.35),
    hangover_frames: int = Form(10),
    sample_rate: int = Form(16000),
):
    """Live-mic chunk endpoint: raw float32 PCM or wav bytes."""
    data = await file.read()
    try:
        # Prefer wav/bytes path; also accept raw float32 PCM
        if file.content_type and "wav" in (file.content_type or ""):
            result = engine.infer_bytes(
                data,
                model_name=model,
                fsm_overrides=_parse_fsm(onset_threshold, offset_threshold, hangover_frames),
            )
        else:
            audio = np.frombuffer(data, dtype=np.float32)
            result = engine.infer(
                audio,
                model_name=model,
                fsm_overrides=_parse_fsm(onset_threshold, offset_threshold, hangover_frames),
                sample_rate=sample_rate,
            )
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
