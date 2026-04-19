from __future__ import annotations

import logging
import os
import time

import librosa
import numpy as np

from app.core.config import PipelineConfig
from app.models.emotion import AnalysisResult
from app.services.asr_service import ASRService
from app.services.fusion_service import FusionService
from app.services.ser_service import RollingWindowSER
from app.services.text_emotion_service import TextEmotionService
from app.services.vad_service import VADService

logger = logging.getLogger(__name__)


class AnalysisPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        logger.info("Initializing pipeline (device=%s)", config.device)

        t0 = time.time()
        self.vad = VADService(config) if config.use_vad else None
        self.asr = ASRService(config)
        self.ser = RollingWindowSER(config)
        self.text_emotion = TextEmotionService(config) if config.use_text_emotion else None

        self.diarization = None
        if config.use_diarization:
            try:
                from app.services.diarization_service import DiarizationService
                self.diarization = DiarizationService(config)
            except Exception as e:
                logger.warning("Diarization disabled: %s", e)

        self.fusion = FusionService(config)
        logger.info("All models loaded in %.1fs", time.time() - t0)

    def analyze(self, audio_path: str) -> AnalysisResult:
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        pipeline_start = time.time()

        # librosa avoids torchaudio/torchcodec issues
        audio_16k, _ = librosa.load(audio_path, sr=self.config.sample_rate, mono=True)
        logger.info("Audio loaded: %.1fs at %dHz",
                     len(audio_16k) / self.config.sample_rate, self.config.sample_rate)

        if self.vad:
            t0 = time.time()
            speech_segments = self.vad.detect(audio_16k)
            logger.info("VAD completed in %.1fs (%d segments)",
                        time.time() - t0, len(speech_segments))

        # Pass numpy array to avoid ffmpeg dependency on Windows
        t0 = time.time()
        transcript, words = self.asr.transcribe(audio_16k)
        logger.info("ASR completed in %.1fs (%d words)", time.time() - t0, len(words))

        speaker_segments = []
        if self.diarization:
            t0 = time.time()
            speaker_segments = self.diarization.diarize(audio_16k)
            words = self.diarization.assign_speakers_to_words(words, speaker_segments)
            num_speakers = len(set(s.speaker for s in speaker_segments))
            logger.info("Diarization completed in %.1fs (%d speakers, %d segments)",
                        time.time() - t0, num_speakers, len(speaker_segments))

        t0 = time.time()
        emotion_timeline = self.ser.analyze(audio_16k)
        logger.info("SER completed in %.1fs (%d windows)",
                     time.time() - t0, len(emotion_timeline))

        text_emotions = []
        if self.text_emotion:
            t0 = time.time()
            audio_duration = len(audio_16k) / self.config.sample_rate
            text_emotions = self.text_emotion.classify(words, audio_duration)
            logger.info("Text emotion completed in %.1fs (%d windows)",
                         time.time() - t0, len(text_emotions))

        t0 = time.time()
        annotated_words = self.fusion.align_emotions_to_words(
            words, emotion_timeline, text_emotions or None
        )

        for aw, ws in zip(annotated_words, words):
            aw.speaker = ws.speaker

        phrases = self.fusion.aggregate_phrases(annotated_words)
        summary = self.fusion.compute_summary(annotated_words, emotion_timeline)
        logger.info("Fusion completed in %.1fs", time.time() - t0)

        processing_time = time.time() - pipeline_start

        audio_duration = 0.0
        if emotion_timeline:
            audio_duration = emotion_timeline[-1].end_time
        elif words:
            audio_duration = words[-1].end_time

        metadata = {
            "audio_file": os.path.basename(audio_path),
            "audio_duration_seconds": round(audio_duration, 2),
            "asr_model": f"whisper-{self.config.whisper_model}",
            "ser_model": self.config.ser_model,
            "config": {
                "window_size": self.config.window_size,
                "hop_size": self.config.hop_size,
                "ema_alpha": self.config.ema_alpha,
            },
            "processing_time_seconds": round(processing_time, 2),
        }

        if self.text_emotion:
            # API can hot-swap text_emotion between requests, so prefer the loaded id
            loaded_id = getattr(self.text_emotion, "_loaded_model_id", None)
            metadata["text_emotion_model"] = loaded_id or self.config.text_emotion_model
            metadata["fusion_weights"] = {
                "audio_weight": self.config.audio_weight,
                "text_weight": self.config.text_weight,
            }
            metadata["fusion_strategy"] = self.fusion.strategy

        if self.diarization and speaker_segments:
            metadata["diarization_model"] = self.config.diarization_model
            metadata["num_speakers"] = len(set(s.speaker for s in speaker_segments))

        return AnalysisResult(
            transcript=transcript,
            annotated_words=annotated_words,
            emotion_timeline=emotion_timeline,
            phrases=phrases,
            summary=summary,
            metadata=metadata,
            text_emotions=text_emotions,
            speaker_segments=speaker_segments,
        )
