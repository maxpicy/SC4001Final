from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


EMOTION_LABELS = [
    "angry", "disgusted", "fearful", "happy",
    "neutral", "other", "sad", "surprised", "unknown",
]

EMOTION_COLORS: Dict[str, str] = {
    "angry":     "#E24B4A",
    "disgusted": "#639922",
    "fearful":   "#7F77DD",
    "happy":     "#EF9F27",
    "neutral":   "#888780",
    "other":     "#5DCAA5",
    "sad":       "#378ADD",
    "surprised": "#D4537E",
    "unknown":   "#B4B2A9",
}


@dataclass
class SpeakerSegment:
    speaker: str
    start_time: float
    end_time: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker": self.speaker,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
        }


@dataclass
class WordSegment:
    word: str
    start_time: float
    end_time: float
    speaker: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "word": self.word,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
        }
        if self.speaker:
            d["speaker"] = self.speaker
        return d


@dataclass
class EmotionWindow:
    start_time: float
    end_time: float
    probabilities: np.ndarray
    dominant: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        probs = {
            label: round(float(p), 4)
            for label, p in zip(EMOTION_LABELS, self.probabilities)
        }
        return {
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "dominant": self.dominant,
            "confidence": round(self.confidence, 4),
            "probabilities": probs,
        }


@dataclass
class TextEmotionSegment:
    text: str
    start_time: float
    end_time: float
    probabilities: np.ndarray
    dominant: str
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        probs = {
            label: round(float(p), 4)
            for label, p in zip(EMOTION_LABELS, self.probabilities)
        }
        return {
            "text": self.text,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "dominant": self.dominant,
            "confidence": round(self.confidence, 4),
            "probabilities": probs,
        }


@dataclass
class AnnotatedWord:
    word: str
    start_time: float
    end_time: float
    emotion: str
    confidence: float
    emotion_probs: np.ndarray
    speaker: str = ""
    audio_emotion: str = ""
    audio_confidence: float = 0.0
    text_emotion: str = ""
    text_confidence: float = 0.0
    modality_agreement: str = "audio_only"
    # Set only on multimodal-fused words
    audio_certainty: Optional[float] = None
    text_certainty: Optional[float] = None
    agreement_strength: Optional[float] = None
    fusion_weight_audio: Optional[float] = None
    fusion_weight_text: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        probs = {
            label: round(float(p), 4)
            for label, p in zip(EMOTION_LABELS, self.emotion_probs)
        }
        d: Dict[str, Any] = {
            "word": self.word,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "emotion": self.emotion,
            "confidence": round(self.confidence, 4),
            "emotion_probabilities": probs,
            "audio_emotion": self.audio_emotion,
            "audio_confidence": round(self.audio_confidence, 4),
            "text_emotion": self.text_emotion,
            "text_confidence": round(self.text_confidence, 4),
            "modality_agreement": self.modality_agreement,
        }
        if self.speaker:
            d["speaker"] = self.speaker
        if self.audio_certainty is not None:
            d["audio_certainty"] = round(self.audio_certainty, 4)
        if self.text_certainty is not None:
            d["text_certainty"] = round(self.text_certainty, 4)
        if self.agreement_strength is not None:
            d["agreement_strength"] = round(self.agreement_strength, 4)
        if self.fusion_weight_audio is not None:
            d["fusion_weight_audio"] = round(self.fusion_weight_audio, 4)
        if self.fusion_weight_text is not None:
            d["fusion_weight_text"] = round(self.fusion_weight_text, 4)
        return d


@dataclass
class EmotionPhrase:
    text: str
    start_time: float
    end_time: float
    emotion: str
    avg_confidence: float
    speaker: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "text": self.text,
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "emotion": self.emotion,
            "avg_confidence": round(self.avg_confidence, 4),
        }
        if self.speaker:
            d["speaker"] = self.speaker
        return d


@dataclass
class AnalysisResult:
    transcript: str
    annotated_words: List[AnnotatedWord]
    emotion_timeline: List[EmotionWindow]
    phrases: List[EmotionPhrase]
    summary: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    text_emotions: List[TextEmotionSegment] = field(default_factory=list)
    speaker_segments: List[SpeakerSegment] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "metadata": self.metadata,
            "transcript": self.transcript,
            "annotated_words": [w.to_dict() for w in self.annotated_words],
            "emotion_timeline": [e.to_dict() for e in self.emotion_timeline],
            "phrases": [p.to_dict() for p in self.phrases],
            "summary": self.summary,
            "text_emotions": [t.to_dict() for t in self.text_emotions],
        }
        if self.speaker_segments:
            d["speaker_segments"] = [s.to_dict() for s in self.speaker_segments]
        return d
