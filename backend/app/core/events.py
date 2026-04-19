from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import PipelineConfig
from app.services.pipeline import AnalysisPipeline

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting model loading...")
    config = PipelineConfig()
    app.state.pipeline = await asyncio.to_thread(AnalysisPipeline, config)
    app.state.jobs: dict = {}
    app.state.gpu_lock = asyncio.Lock()
    logger.info("Models loaded, server ready.")
    yield
    logger.info("Shutting down, releasing models...")
