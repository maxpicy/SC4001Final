from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from typing import Optional


def get_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested

    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass

    return "cpu"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        backend_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        env_path = os.path.join(backend_dir, ".env")
        if os.path.isfile(env_path):
            load_dotenv(env_path)
    except ImportError:
        pass


_load_dotenv()


@dataclass
class PipelineConfig:
    window_size: float = 5.0
    hop_size: float = 1
    ema_alpha: float = 0.3

    whisper_model: str = "large-v3-turbo"
    ser_model: str = "iic/emotion2vec_plus_large"
    vad_model: str = "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch"

    text_emotion_model: str = "auto"
    use_text_emotion: bool = True
    text_clf_batch_size: int = 32
    audio_weight: float = 0.65
    text_weight: float = 0.35
    agree_boost: float = 0.15
    disagree_penalty: float = 0.10

    fusion_strategy: str = "confidence_weighted"
    entropy_weight_alpha: float = 1.0
    agreement_modulation: bool = True

    use_diarization: bool = True
    diarization_model: str = "pyannote/speaker-diarization-3.1"
    hf_token: str = ""

    device: str = "auto"
    batch_size: int = 32
    sample_rate: int = 16000

    use_vad: bool = True

    def __post_init__(self):
        self.device = get_device(self.device)
        if not self.hf_token:
            self.hf_token = os.environ.get("HF_TOKEN", "")
        if self.text_emotion_model == "auto":
            backend_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..")
            )
            local_ckpt = os.path.join(
                backend_dir, "training", "checkpoints",
                "modernbert-large-emotion-balanced-2026-04-17",
            )
            if os.path.isdir(local_ckpt):
                self.text_emotion_model = local_ckpt
            else:
                self.text_emotion_model = (
                    "maxpicy/modernbert-large-emotion-balanced"
                )
