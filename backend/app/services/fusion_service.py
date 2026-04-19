"""Confidence-aware multimodal fusion. See docs/plans/deep-imagining-matsumoto.md for the four strategies."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import jensenshannon

from app.core.config import PipelineConfig
from app.models.emotion import (
    EMOTION_LABELS,
    AnnotatedWord,
    EmotionPhrase,
    EmotionWindow,
    TextEmotionSegment,
    WordSegment,
)


_EPS = 1e-12
_K = len(EMOTION_LABELS)
_LOG_K = float(np.log(_K))


@dataclass
class FusionDebug:
    audio_certainty: float
    text_certainty: float
    agreement_strength: float
    fusion_weight_audio: float
    fusion_weight_text: float


class FusionService:
    def __init__(self, config: Optional[PipelineConfig] = None):
        if config:
            self.audio_weight = config.audio_weight
            self.text_weight = config.text_weight
            self.agree_boost = config.agree_boost
            self.disagree_penalty = config.disagree_penalty
            self.strategy = config.fusion_strategy
            self.entropy_alpha = config.entropy_weight_alpha
            self.use_agreement_mod = config.agreement_modulation
        else:
            self.audio_weight = 0.65
            self.text_weight = 0.35
            self.agree_boost = 0.15
            self.disagree_penalty = 0.10
            self.strategy = "weighted_avg"
            self.entropy_alpha = 1.0
            self.use_agreement_mod = True

    def align_emotions_to_words(
        self,
        words: List[WordSegment],
        emotions: List[EmotionWindow],
        text_emotions: Optional[List[TextEmotionSegment]] = None,
    ) -> List[AnnotatedWord]:
        annotated: List[AnnotatedWord] = []
        for word in words:
            overlapping = [
                ew for ew in emotions
                if ew.start_time < word.end_time and ew.end_time > word.start_time
            ]

            if not overlapping:
                annotated.append(AnnotatedWord(
                    word=word.word,
                    start_time=word.start_time,
                    end_time=word.end_time,
                    emotion="unknown",
                    confidence=0.0,
                    emotion_probs=np.zeros(_K),
                ))
                continue

            total_overlap = 0.0
            weighted_probs = np.zeros(_K)
            for ew in overlapping:
                overlap_start = max(word.start_time, ew.start_time)
                overlap_end = min(word.end_time, ew.end_time)
                overlap_duration = overlap_end - overlap_start
                weighted_probs += ew.probabilities * overlap_duration
                total_overlap += overlap_duration

            audio_probs = weighted_probs / total_overlap if total_overlap > 0 else np.zeros(_K)
            audio_dominant_idx = int(np.argmax(audio_probs))
            audio_emotion = EMOTION_LABELS[audio_dominant_idx]
            audio_confidence = float(audio_probs[audio_dominant_idx])

            text_probs = self._get_text_probs_for_word(word, text_emotions)
            if text_probs is not None:
                text_dominant_idx = int(np.argmax(text_probs))
                text_emotion_label = EMOTION_LABELS[text_dominant_idx]
                text_conf = float(text_probs[text_dominant_idx])

                fused_probs, agreement, debug = self._fuse_multimodal(
                    audio_probs, text_probs,
                )
                dominant_idx = int(np.argmax(fused_probs))
                annotated.append(AnnotatedWord(
                    word=word.word,
                    start_time=word.start_time,
                    end_time=word.end_time,
                    emotion=EMOTION_LABELS[dominant_idx],
                    confidence=float(fused_probs[dominant_idx]),
                    emotion_probs=fused_probs,
                    audio_emotion=audio_emotion,
                    audio_confidence=audio_confidence,
                    text_emotion=text_emotion_label,
                    text_confidence=text_conf,
                    modality_agreement=agreement,
                    audio_certainty=debug.audio_certainty,
                    text_certainty=debug.text_certainty,
                    agreement_strength=debug.agreement_strength,
                    fusion_weight_audio=debug.fusion_weight_audio,
                    fusion_weight_text=debug.fusion_weight_text,
                ))
            else:
                annotated.append(AnnotatedWord(
                    word=word.word,
                    start_time=word.start_time,
                    end_time=word.end_time,
                    emotion=audio_emotion,
                    confidence=audio_confidence,
                    emotion_probs=audio_probs,
                    audio_emotion=audio_emotion,
                    audio_confidence=audio_confidence,
                    modality_agreement="audio_only",
                ))

        return annotated

    def _get_text_probs_for_word(
        self,
        word: WordSegment,
        text_emotions: Optional[List[TextEmotionSegment]],
    ) -> Optional[np.ndarray]:
        if not text_emotions:
            return None

        overlapping = [
            seg for seg in text_emotions
            if seg.start_time < word.end_time and seg.end_time > word.start_time
        ]
        if not overlapping:
            return None

        total_overlap = 0.0
        weighted_probs = np.zeros(_K)
        for seg in overlapping:
            overlap_start = max(word.start_time, seg.start_time)
            overlap_end = min(word.end_time, seg.end_time)
            overlap_duration = overlap_end - overlap_start
            weighted_probs += seg.probabilities * overlap_duration
            total_overlap += overlap_duration

        if total_overlap > 0:
            return weighted_probs / total_overlap
        return None

    @staticmethod
    def _certainty(p: np.ndarray) -> float:
        """1 - H(p)/log(K), in [0,1]. 1 = one-hot, 0 = uniform."""
        mask = p > 0
        if not mask.any():
            return 0.0
        H = -float(np.sum(p[mask] * np.log(p[mask])))
        certainty = 1.0 - H / _LOG_K
        return float(np.clip(certainty, 0.0, 1.0))

    @staticmethod
    def _js_similarity(p: np.ndarray, q: np.ndarray) -> float:
        """1 - JS(p, q) with base-2 log, bounded in [0, 1]."""
        # scipy returns JS distance (sqrt of divergence); square to get divergence
        d = float(jensenshannon(p, q, base=2))
        if np.isnan(d):
            return 0.0
        div = d * d
        return float(np.clip(1.0 - div, 0.0, 1.0))

    def _adaptive_weights(
        self, c_audio: float, c_text: float
    ) -> Tuple[float, float]:
        if self.entropy_alpha == 0.0:
            total = self.audio_weight + self.text_weight
            return self.audio_weight / total, self.text_weight / total

        # epsilon floor avoids zero weight for a fully-uniform modality
        c_a = max(c_audio, 1e-6) ** self.entropy_alpha
        c_t = max(c_text,  1e-6) ** self.entropy_alpha
        w_a = self.audio_weight * c_a
        w_t = self.text_weight  * c_t
        Z = w_a + w_t
        if Z <= 0:
            return self.audio_weight, self.text_weight
        return w_a / Z, w_t / Z

    def _fuse_multimodal(
        self, audio_probs: np.ndarray, text_probs: np.ndarray
    ) -> Tuple[np.ndarray, str, FusionDebug]:
        c_audio = self._certainty(audio_probs)
        c_text  = self._certainty(text_probs)
        js_sim  = self._js_similarity(audio_probs, text_probs)

        strategy = self.strategy

        if strategy == "weighted_avg":
            combined, agreement = self._fuse_weighted_avg(audio_probs, text_probs)
            w_a, w_t = self.audio_weight, self.text_weight

        elif strategy == "confidence_weighted":
            w_a, w_t = self._adaptive_weights(c_audio, c_text)
            combined, agreement = self._fuse_additive(
                audio_probs, text_probs, w_a, w_t, js_sim,
            )

        elif strategy == "geometric_mean":
            w_a, w_t = self.audio_weight, self.text_weight
            combined = self._fuse_log_linear(audio_probs, text_probs, w_a, w_t)
            agreement = (
                "agree" if int(audio_probs.argmax()) == int(text_probs.argmax())
                else "disagree"
            )

        elif strategy == "confidence_weighted_geometric":
            w_a, w_t = self._adaptive_weights(c_audio, c_text)
            combined = self._fuse_log_linear(audio_probs, text_probs, w_a, w_t)
            combined, agreement = self._apply_agreement_modulation(
                combined, audio_probs, text_probs, js_sim,
            )

        else:
            raise ValueError(f"unknown fusion_strategy: {strategy!r}")

        debug = FusionDebug(
            audio_certainty=c_audio,
            text_certainty=c_text,
            agreement_strength=js_sim,
            fusion_weight_audio=float(w_a),
            fusion_weight_text=float(w_t),
        )
        return combined, agreement, debug

    def _fuse_weighted_avg(
        self, audio_probs: np.ndarray, text_probs: np.ndarray
    ) -> Tuple[np.ndarray, str]:
        combined = self.audio_weight * audio_probs + self.text_weight * text_probs

        audio_dominant = int(np.argmax(audio_probs))
        text_dominant = int(np.argmax(text_probs))

        if audio_dominant == text_dominant:
            agreement = "agree"
            dominant_idx = int(np.argmax(combined))
            headroom = 1.0 - combined[dominant_idx]
            combined[dominant_idx] += self.agree_boost * headroom
        else:
            agreement = "disagree"
            uniform = np.full(_K, 1.0 / _K)
            combined = (1.0 - self.disagree_penalty) * combined + self.disagree_penalty * uniform

        return _renormalize(combined), agreement

    def _fuse_additive(
        self, audio_probs: np.ndarray, text_probs: np.ndarray,
        w_a: float, w_t: float, js_sim: float,
    ) -> Tuple[np.ndarray, str]:
        combined = w_a * audio_probs + w_t * text_probs
        combined, agreement = self._apply_agreement_modulation(
            combined, audio_probs, text_probs, js_sim,
        )
        return combined, agreement

    @staticmethod
    def _fuse_log_linear(
        audio_probs: np.ndarray, text_probs: np.ndarray,
        w_a: float, w_t: float,
    ) -> np.ndarray:
        log_p = (
            w_a * np.log(audio_probs + _EPS)
            + w_t * np.log(text_probs  + _EPS)
        )
        # softmax-style shift for numerical stability
        log_p -= log_p.max()
        combined = np.exp(log_p)
        return _renormalize(combined)

    def _apply_agreement_modulation(
        self, combined: np.ndarray,
        audio_probs: np.ndarray, text_probs: np.ndarray, js_sim: float,
    ) -> Tuple[np.ndarray, str]:
        audio_dominant = int(np.argmax(audio_probs))
        text_dominant = int(np.argmax(text_probs))
        agreement_label = "agree" if audio_dominant == text_dominant else "disagree"

        scale = js_sim if self.use_agreement_mod else 1.0

        if audio_dominant == text_dominant:
            dominant_idx = int(np.argmax(combined))
            headroom = 1.0 - combined[dominant_idx]
            combined[dominant_idx] += self.agree_boost * scale * headroom
        else:
            uniform = np.full(_K, 1.0 / _K)
            # High js_sim on disagreement means the distributions are close
            # (low-confidence conflict), so the smear should be smaller.
            penalty_factor = (1.0 - scale) if self.use_agreement_mod else 1.0
            penalty = self.disagree_penalty * penalty_factor
            combined = (1.0 - penalty) * combined + penalty * uniform

        return _renormalize(combined), agreement_label

    def aggregate_phrases(
        self, annotated_words: List[AnnotatedWord]
    ) -> List[EmotionPhrase]:
        if not annotated_words:
            return []

        phrases: List[EmotionPhrase] = []
        current_words = [annotated_words[0]]
        current_emotion = annotated_words[0].emotion

        for word in annotated_words[1:]:
            if word.emotion == current_emotion:
                current_words.append(word)
            else:
                phrases.append(self._make_phrase(current_words, current_emotion))
                current_words = [word]
                current_emotion = word.emotion

        phrases.append(self._make_phrase(current_words, current_emotion))
        return phrases

    def _make_phrase(
        self, words: List[AnnotatedWord], emotion: str
    ) -> EmotionPhrase:
        text = " ".join(w.word for w in words)
        avg_conf = sum(w.confidence for w in words) / len(words)
        return EmotionPhrase(
            text=text,
            start_time=words[0].start_time,
            end_time=words[-1].end_time,
            emotion=emotion,
            avg_confidence=avg_conf,
        )

    def compute_summary(
        self,
        annotated_words: List[AnnotatedWord],
        emotion_timeline: List[EmotionWindow],
    ) -> Dict[str, Any]:
        if not emotion_timeline:
            return {
                "dominant_emotion": "unknown",
                "emotion_distribution": {},
                "transition_count": 0,
                "unique_emotions": [],
            }

        total_duration = 0.0
        distribution = np.zeros(_K)
        for ew in emotion_timeline:
            dur = ew.end_time - ew.start_time
            distribution += ew.probabilities * dur
            total_duration += dur

        if total_duration > 0:
            distribution /= total_duration

        transitions = 0
        for i in range(1, len(emotion_timeline)):
            if emotion_timeline[i].dominant != emotion_timeline[i - 1].dominant:
                transitions += 1

        dominant_idx = int(np.argmax(distribution))
        unique = sorted(set(ew.dominant for ew in emotion_timeline))

        return {
            "dominant_emotion": EMOTION_LABELS[dominant_idx],
            "emotion_distribution": {
                label: round(float(d), 4) for label, d in zip(EMOTION_LABELS, distribution)
            },
            "transition_count": transitions,
            "unique_emotions": unique,
        }


def _renormalize(p: np.ndarray) -> np.ndarray:
    total = p.sum()
    if total > 0:
        return p / total
    return np.full(_K, 1.0 / _K)
