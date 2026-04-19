"""HTTP endpoints for audio analysis. Frontend mirrors the allow-lists below in frontend/src/config/analysisOptions.ts; keep them in sync."""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import uuid
from dataclasses import dataclass
from typing import Optional

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile

from app.core.config import PipelineConfig
from app.services.text_emotion_service import TextEmotionService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "uploads")
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"}
MAX_FILE_SIZE = 50 * 1024 * 1024


def _resolve_local_checkpoint(name: str) -> Optional[str]:
    backend_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..")
    )
    path = os.path.join(backend_dir, "training", "checkpoints", name)
    return path if os.path.isdir(path) else None


def _build_ter_registry() -> dict:
    """Prefer local checkpoint dir if present, else fall back to the HF mirror so users without local weights can still pick it."""
    registry = {
        "j-hartmann": {
            "label": "j-hartmann (pretrained baseline)",
            "id": "j-hartmann/emotion-english-distilroberta-base",
            "description": "DistilRoBERTa baseline, ~300 MB. Always available.",
        },
        "modernbert-base-balanced": {
            "label": "ModernBERT-base (in-house, balanced)",
            "id": (
                _resolve_local_checkpoint("modernbert-base-emotion-balanced-2026-04-17")
                or "maxpicy/modernbert-base-emotion-balanced"
            ),
            "description": "Faster, ~600 MB; trained on 6-dataset balanced merge.",
        },
        "modernbert-large-balanced": {
            "label": "ModernBERT-large (in-house, balanced)",
            "id": (
                _resolve_local_checkpoint("modernbert-large-emotion-balanced-2026-04-17")
                or "maxpicy/modernbert-large-emotion-balanced"
            ),
            "description": "Default. Best label diversity; ~1.5 GB.",
        },
    }
    return registry


ALLOWED_TER_MODELS: dict = _build_ter_registry()

ALLOWED_FUSION_STRATEGIES: list = [
    {
        "value": "confidence_weighted",
        "label": "Confidence-weighted (default)",
        "description": "Adaptive per-window weights from each model's certainty + soft agreement scaling.",
    },
    {
        "value": "weighted_avg",
        "label": "Weighted average (legacy)",
        "description": "Fixed 0.65 / 0.35 + binary agree/disagree boost.",
    },
    {
        "value": "geometric_mean",
        "label": "Geometric mean",
        "description": "Multiplicative - both modalities must support a class for it to win.",
    },
    {
        "value": "confidence_weighted_geometric",
        "label": "Confidence-weighted geometric",
        "description": "Geometric mean with adaptive weights and soft agreement modulation.",
    },
]
_ALLOWED_FUSION_VALUES = {s["value"] for s in ALLOWED_FUSION_STRATEGIES}


@dataclass
class JobState:
    status: str = "pending"
    result: Optional[dict] = None
    error: Optional[str] = None
    text_emotion_model: Optional[str] = None
    fusion_strategy: Optional[str] = None


@router.post("/analyze")
async def upload_and_analyze(
    request: Request,
    file: UploadFile,
    text_emotion_model: Optional[str] = Form(default=None),
    fusion_strategy: Optional[str] = Form(default=None),
):
    _, ext = os.path.splitext(file.filename or "")
    if ext.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}")

    resolved_ter_id: Optional[str] = None
    if text_emotion_model is not None:
        if text_emotion_model not in ALLOWED_TER_MODELS:
            raise HTTPException(
                400,
                f"Unknown text_emotion_model: {text_emotion_model!r}. "
                f"Allowed: {sorted(ALLOWED_TER_MODELS)}",
            )
        resolved_ter_id = ALLOWED_TER_MODELS[text_emotion_model]["id"]

    if fusion_strategy is not None and fusion_strategy not in _ALLOWED_FUSION_VALUES:
        raise HTTPException(
            400,
            f"Unknown fusion_strategy: {fusion_strategy!r}. "
            f"Allowed: {sorted(_ALLOWED_FUSION_VALUES)}",
        )

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(400, f"File too large ({len(content)} bytes). Max: {MAX_FILE_SIZE}")

    job_id = str(uuid.uuid4())
    job_dir = os.path.join(UPLOAD_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    file_path = os.path.join(job_dir, file.filename)
    with open(file_path, "wb") as f:
        f.write(content)

    request.app.state.jobs[job_id] = JobState(
        text_emotion_model=resolved_ter_id,
        fusion_strategy=fusion_strategy,
    )

    asyncio.create_task(_run_analysis(request.app, job_id, file_path))

    return {"job_id": job_id}


@router.get("/analyze/{job_id}")
async def get_job_status(request: Request, job_id: str):
    job: Optional[JobState] = request.app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, f"Job not found: {job_id}")

    return {
        "job_id": job_id,
        "status": job.status,
        "result": job.result,
        "error": job.error,
    }


async def _run_analysis(app, job_id: str, file_path: str):
    job: JobState = app.state.jobs[job_id]
    try:
        async with app.state.gpu_lock:
            job.status = "processing"
            logger.info("Job %s: starting analysis of %s", job_id, file_path)

            pipeline = app.state.pipeline

            if job.text_emotion_model is not None:
                current_id = getattr(pipeline.text_emotion, "model_id", None)
                if current_id is None:
                    current_id = getattr(pipeline.text_emotion, "_loaded_model_id", None)
                if current_id != job.text_emotion_model:
                    logger.info(
                        "Job %s: swapping TER model %r -> %r",
                        job_id, current_id, job.text_emotion_model,
                    )
                    await asyncio.to_thread(
                        _swap_text_emotion, pipeline, job.text_emotion_model,
                    )

            if job.fusion_strategy is not None:
                pipeline.fusion.strategy = job.fusion_strategy

            result = await asyncio.to_thread(pipeline.analyze, file_path)
            job.result = result.to_dict()
            job.status = "completed"
            logger.info("Job %s: completed", job_id)
    except Exception as e:
        logger.exception("Job %s: failed", job_id)
        job.status = "failed"
        job.error = str(e)
    finally:
        job_dir = os.path.dirname(file_path)
        shutil.rmtree(job_dir, ignore_errors=True)


def _swap_text_emotion(pipeline, model_id: str) -> None:
    cfg = PipelineConfig(
        text_emotion_model=model_id,
        # Inherit so window grids and batch sizes don't drift across requests
        window_size=pipeline.config.window_size,
        hop_size=pipeline.config.hop_size,
        text_clf_batch_size=getattr(pipeline.config, "text_clf_batch_size", 32),
        device=pipeline.config.device,
        use_text_emotion=True,
        use_diarization=False,
        use_vad=False,
    )
    new_service = TextEmotionService(cfg)
    new_service._loaded_model_id = model_id  # type: ignore[attr-defined]
    pipeline.text_emotion = new_service
