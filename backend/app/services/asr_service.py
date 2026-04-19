from __future__ import annotations

import logging
from typing import List, Tuple, Union

import numpy as np
import whisper

from app.core.config import PipelineConfig
from app.models.emotion import WordSegment

logger = logging.getLogger(__name__)


def _extract_word_segments(result: dict) -> List[WordSegment]:
    words: List[WordSegment] = []
    for segment in result.get("segments", []):
        for w in segment.get("words", []):
            words.append(WordSegment(
                word=w["word"].strip(),
                start_time=w["start"],
                end_time=w["end"],
            ))
    return words


class ASRService:
    def __init__(self, config: PipelineConfig):
        logger.info("Loading Whisper model: %s", config.whisper_model)
        self.model = whisper.load_model(
            config.whisper_model,
            device=config.device,
        )
        logger.info("Whisper model loaded")

    def transcribe(self, audio: Union[str, np.ndarray]) -> Tuple[str, List[WordSegment]]:
        """Transcribe audio; returns (text, word_segments). Audio may be path or 16kHz mono numpy array (numpy bypasses ffmpeg)."""
        result = self.model.transcribe(
            audio,
            word_timestamps=True,
            language=None,
        )

        text = (result.get("text") or "").strip()
        logger.info("Whisper transcribed %d characters, language=%s",
                     len(text), result.get("language"))

        words = _extract_word_segments(result)
        logger.info("Whisper produced %d word segments", len(words))

        return text, words
