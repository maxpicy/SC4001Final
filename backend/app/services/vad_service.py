from __future__ import annotations

import logging
from typing import List, Tuple

from funasr import AutoModel

from app.core.config import PipelineConfig

logger = logging.getLogger(__name__)


class VADService:
    def __init__(self, config: PipelineConfig):
        logger.info("Loading VAD model: %s", config.vad_model)
        self.model = AutoModel(
            model=config.vad_model,
            device=config.device,
        )
        logger.info("VAD model loaded")

    def detect(self, audio) -> List[Tuple[float, float]]:
        """Returns list of (start_seconds, end_seconds). Audio may be path or numpy array."""
        result = self.model.generate(input=audio)

        segments = []
        if result and result[0].get("value"):
            for pair in result[0]["value"]:
                start_ms, end_ms = pair
                # Streaming mode can emit incomplete segments with negative bounds
                if start_ms < 0 or end_ms < 0:
                    continue
                segments.append((start_ms / 1000.0, end_ms / 1000.0))

        logger.info("VAD detected %d speech segments", len(segments))
        return segments
