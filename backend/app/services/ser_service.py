from __future__ import annotations

import logging
from typing import List, Tuple

import librosa
import numpy as np
from funasr import AutoModel

from app.core.config import PipelineConfig
from app.models.emotion import EMOTION_LABELS, EmotionWindow

logger = logging.getLogger(__name__)


class RollingWindowSER:
    def __init__(self, config: PipelineConfig):
        logger.info("Loading SER model: %s", config.ser_model)
        self.model = AutoModel(
            model=config.ser_model,
            hub="hf",
            device=config.device,
        )
        self.window_size = config.window_size
        self.hop_size = config.hop_size
        self.ema_alpha = config.ema_alpha
        self.sr = config.sample_rate
        logger.info("SER model loaded")

    def _extract_windows(
        self, audio: np.ndarray
    ) -> List[Tuple[float, float, np.ndarray]]:
        window_samples = int(self.window_size * self.sr)
        hop_samples = int(self.hop_size * self.sr)
        windows = []

        for start_sample in range(0, len(audio) - window_samples + 1, hop_samples):
            end_sample = start_sample + window_samples
            chunk = audio[start_sample:end_sample]
            start_time = start_sample / self.sr
            end_time = end_sample / self.sr
            windows.append((start_time, end_time, chunk))

        return windows

    def _infer_single(self, chunk: np.ndarray) -> np.ndarray:
        result = self.model.generate(
            chunk,
            granularity="utterance",
            extract_embedding=False,
        )

        entry = result[0]
        raw_labels = entry.get("labels", EMOTION_LABELS)
        scores = entry.get("scores", [])

        # emotion2vec emits bilingual labels like '生气/angry' and '<unk>'
        def _normalize_label(lbl: str) -> str:
            if "/" in lbl:
                return lbl.split("/")[-1]
            if lbl == "<unk>":
                return "unknown"
            return lbl

        labels = [_normalize_label(l) for l in raw_labels]

        score_map = dict(zip(labels, scores))
        probs = np.array([score_map.get(label, 0.0) for label in EMOTION_LABELS])

        total = probs.sum()
        if total > 0:
            probs = probs / total

        return probs

    def _smooth_predictions(
        self, raw_windows: List[EmotionWindow]
    ) -> List[EmotionWindow]:
        if not raw_windows:
            return []

        smoothed = [raw_windows[0]]
        for i in range(1, len(raw_windows)):
            prev_probs = smoothed[-1].probabilities
            curr_probs = raw_windows[i].probabilities
            smooth_probs = self.ema_alpha * curr_probs + (1 - self.ema_alpha) * prev_probs

            dominant_idx = int(np.argmax(smooth_probs))
            smoothed.append(EmotionWindow(
                start_time=raw_windows[i].start_time,
                end_time=raw_windows[i].end_time,
                probabilities=smooth_probs,
                dominant=EMOTION_LABELS[dominant_idx],
                confidence=float(smooth_probs[dominant_idx]),
            ))

        return smoothed

    def analyze(self, audio) -> List[EmotionWindow]:
        """Run rolling-window analysis. Audio may be a path or numpy array at self.sr Hz mono."""
        if isinstance(audio, str):
            audio, _ = librosa.load(audio, sr=self.sr, mono=True)
        logger.info("Audio loaded: %.1f seconds", len(audio) / self.sr)

        windows = self._extract_windows(audio)
        logger.info("Extracted %d windows (%.1fs window, %.1fs hop)",
                     len(windows), self.window_size, self.hop_size)

        if not windows:
            logger.warning("No windows extracted (audio too short?)")
            return []

        raw_results = []
        for i, (start_time, end_time, chunk) in enumerate(windows):
            probs = self._infer_single(chunk)
            dominant_idx = int(np.argmax(probs))
            raw_results.append(EmotionWindow(
                start_time=start_time,
                end_time=end_time,
                probabilities=probs,
                dominant=EMOTION_LABELS[dominant_idx],
                confidence=float(probs[dominant_idx]),
            ))

            if (i + 1) % 20 == 0:
                logger.info("SER progress: %d/%d windows", i + 1, len(windows))

        logger.info("SER inference complete, applying EMA smoothing (alpha=%.2f)",
                     self.ema_alpha)

        return self._smooth_predictions(raw_results)
