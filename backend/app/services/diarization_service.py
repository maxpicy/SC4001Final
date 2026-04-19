from __future__ import annotations

import logging
import os
from typing import List

import numpy as np
import torch

# Compatibility patches must run before pyannote.audio is imported.

# torch>=2.6 defaults weights_only=True but pyannote/speechbrain checkpoints use pickle
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# speechbrain lazily imports k2/flair which are unavailable on Windows or break with transformers 5.x
import sys, types, importlib
for _mod in ("k2", "_k2"):
    if _mod not in sys.modules:
        m = types.ModuleType(_mod)
        m.__spec__ = importlib.machinery.ModuleSpec(_mod, None)
        sys.modules[_mod] = m
try:
    import speechbrain  # noqa: F401
    _sb_nlp = types.ModuleType("speechbrain.integrations.nlp")
    _sb_nlp.__spec__ = importlib.machinery.ModuleSpec(
        "speechbrain.integrations.nlp", None
    )
    sys.modules["speechbrain.integrations.nlp"] = _sb_nlp
except ImportError:
    pass

# huggingface_hub>=1.0 replaced `use_auth_token` with `token`
import huggingface_hub as _hfhub
for _fn_name in dir(_hfhub):
    _fn = getattr(_hfhub, _fn_name, None)
    if not callable(_fn) or _fn_name.startswith("_"):
        continue
    def _make_wrapper(orig):
        def wrapper(*args, **kwargs):
            if "use_auth_token" in kwargs:
                kwargs.setdefault("token", kwargs.pop("use_auth_token"))
            return orig(*args, **kwargs)
        return wrapper
    try:
        setattr(_hfhub, _fn_name, _make_wrapper(_fn))
    except (TypeError, AttributeError):
        pass

# pyannote submodules capture hf_hub_download at import time, so the global patch isn't enough
import pyannote.audio.core.model as _pam
import pyannote.audio.core.pipeline as _pap
for _mod in (_pam, _pap):
    for _attr in ("hf_hub_download", "hf_hub_url", "model_info"):
        _fn = getattr(_mod, _attr, None)
        if _fn is None:
            continue
        def _make_mod_wrapper(orig):
            def wrapper(*args, **kwargs):
                if "use_auth_token" in kwargs:
                    kwargs.setdefault("token", kwargs.pop("use_auth_token"))
                return orig(*args, **kwargs)
            return wrapper
        setattr(_mod, _attr, _make_mod_wrapper(_fn))

from app.core.config import PipelineConfig
from app.models.emotion import SpeakerSegment, WordSegment

logger = logging.getLogger(__name__)


class DiarizationService:
    def __init__(self, config: PipelineConfig):
        from pyannote.audio import Pipeline as PyannotePipeline

        model_id = config.diarization_model
        token = config.hf_token or os.environ.get("HF_TOKEN", "")
        if not token:
            raise ValueError(
                "HF_TOKEN is required for pyannote speaker diarization. "
                "Set it in the .env file or as an environment variable."
            )

        logger.info("Loading diarization model: %s", model_id)
        self.pipeline = PyannotePipeline.from_pretrained(
            model_id,
            #use_auth_token=token,
        )

        if config.device.startswith("cuda"):
            self.pipeline.to(torch.device(config.device))

        self.sample_rate = config.sample_rate
        logger.info("Diarization model loaded")

    def diarize(self, audio: np.ndarray | str) -> List[SpeakerSegment]:
        """Audio may be a numpy array (16kHz mono) or file path. Returns SpeakerSegments."""
        if isinstance(audio, np.ndarray):
            # In-memory waveform dict avoids pyannote's broken-on-Windows AudioDecoder path
            waveform = torch.from_numpy(audio).unsqueeze(0).float()
            input_data = {"waveform": waveform, "sample_rate": self.sample_rate}
        else:
            input_data = audio

        diarization = self.pipeline(input_data)
        # Handle both old (Annotation) and new (DiarizeOutput) return types
        if hasattr(diarization, 'itertracks'):
            annotation = diarization
        elif hasattr(diarization, 'speaker_diarization'):
            annotation = diarization.speaker_diarization
        else:
            annotation = diarization.annotation

        segments: List[SpeakerSegment] = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append(SpeakerSegment(
                speaker=speaker,
                start_time=turn.start,
                end_time=turn.end,
            ))

        logger.info(
            "Diarization complete: %d segments, %d speakers",
            len(segments),
            len(set(s.speaker for s in segments)),
        )
        return segments

    @staticmethod
    def assign_speakers_to_words(
        words: List[WordSegment],
        segments: List[SpeakerSegment],
    ) -> List[WordSegment]:
        """Tag each word with the speaker whose segment has the greatest temporal overlap."""
        if not segments:
            return words

        for word in words:
            best_speaker = ""
            best_overlap = 0.0

            for seg in segments:
                if seg.end_time <= word.start_time or seg.start_time >= word.end_time:
                    continue

                overlap_start = max(word.start_time, seg.start_time)
                overlap_end = min(word.end_time, seg.end_time)
                overlap = overlap_end - overlap_start

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_speaker = seg.speaker

            word.speaker = best_speaker

        return words
