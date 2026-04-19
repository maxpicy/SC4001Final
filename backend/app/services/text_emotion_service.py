"""Text emotion classification using a fine-tuned encoder + softmax head. Any HF AutoModelForSequenceClassification checkpoint with Ekman+neutral labels works."""
from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.core.config import PipelineConfig
from app.models.emotion import EMOTION_LABELS, TextEmotionSegment, WordSegment

logger = logging.getLogger(__name__)


# Matched case-insensitively since some checkpoints use uppercase labels
ENCODER_TO_SERVICE_LABEL: Dict[str, str] = {
    "anger":    "angry",
    "disgust":  "disgusted",
    "fear":     "fearful",
    "joy":      "happy",
    "neutral":  "neutral",
    "sadness":  "sad",
    "surprise": "surprised",
}


def build_projection_matrix(id2label: Dict[int, str]) -> np.ndarray:
    """Project `(batch, num_model_labels)` softmax outputs onto EMOTION_LABELS. Unmapped labels become zero rows, so their mass is dropped."""
    num_model_labels = len(id2label)
    P = np.zeros((num_model_labels, len(EMOTION_LABELS)), dtype=np.float64)
    for model_idx, encoder_label in id2label.items():
        service_label = ENCODER_TO_SERVICE_LABEL.get(encoder_label.lower())
        if service_label is None:
            continue
        P[int(model_idx), EMOTION_LABELS.index(service_label)] = 1.0
    return P


class TextEmotionService:
    """Rolling-window text emotion classifier. Windows match the audio SER so each text segment aligns with an audio window."""

    def __init__(self, config: PipelineConfig):
        model_id = config.text_emotion_model
        logger.info("Loading text emotion encoder: %s", model_id)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                model_id, torch_dtype=torch.float32
            )
            .to(config.device)
            .eval()
        )

        self.projection = build_projection_matrix(self.model.config.id2label)
        unmapped = [
            label for label in self.model.config.id2label.values()
            if label.lower() not in ENCODER_TO_SERVICE_LABEL
        ]
        if unmapped:
            logger.warning(
                "Encoder has %d label(s) with no service mapping (mass dropped): %s",
                len(unmapped), unmapped,
            )

        self.batch_size = config.text_clf_batch_size
        self.device = config.device

        self.window_size = config.window_size
        self.hop_size = config.hop_size

    @staticmethod
    def collect_words_for_window(
        words: List[WordSegment],
        win_start: float,
        win_end: float,
    ) -> str:
        parts: List[str] = []
        for w in words:
            if w.start_time < win_end and w.end_time > win_start:
                parts.append(w.word)
        return " ".join(parts)

    def _build_windows(
        self,
        words: List[WordSegment],
        audio_duration: float,
    ) -> List[dict]:
        windows: List[dict] = []
        t = 0.0
        while t + self.window_size <= audio_duration + 1e-6:
            win_start = t
            win_end = t + self.window_size
            text = self.collect_words_for_window(words, win_start, win_end)
            if text.strip():
                windows.append({
                    "text": text,
                    "start_time": win_start,
                    "end_time": win_end,
                })
            t += self.hop_size
        return windows

    def _infer_batch(self, texts: List[str]) -> np.ndarray:
        all_probs: List[np.ndarray] = []
        for chunk_start in range(0, len(texts), self.batch_size):
            chunk = texts[chunk_start : chunk_start + self.batch_size]
            inputs = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.model.device)

            with torch.inference_mode():
                logits = self.model(**inputs).logits
                model_probs = torch.softmax(logits, dim=-1).float().cpu().numpy()

            service_probs = model_probs @ self.projection
            all_probs.append(service_probs)

        return np.concatenate(all_probs, axis=0) if all_probs else np.zeros(
            (0, len(EMOTION_LABELS))
        )

    def classify(
        self, words: List[WordSegment], audio_duration: float
    ) -> List[TextEmotionSegment]:
        windows = self._build_windows(words, audio_duration)
        if not windows:
            return []

        texts = [w["text"] for w in windows]
        all_probs = self._infer_batch(texts)
        logger.info(
            "Text emotion: classified %d windows in %d batches of size %d",
            len(windows),
            (len(windows) + self.batch_size - 1) // self.batch_size,
            self.batch_size,
        )

        results: List[TextEmotionSegment] = []
        for win, probs in zip(windows, all_probs):
            dominant_idx = int(np.argmax(probs))
            results.append(
                TextEmotionSegment(
                    text=win["text"],
                    start_time=win["start_time"],
                    end_time=win["end_time"],
                    probabilities=probs,
                    dominant=EMOTION_LABELS[dominant_idx],
                    confidence=float(probs[dominant_idx]),
                )
            )

        return results
