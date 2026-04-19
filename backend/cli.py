from __future__ import annotations

import json
import logging
import sys

import click

from app.core.config import PipelineConfig
from app.services.pipeline import AnalysisPipeline


@click.group()
def cli():
    """EmotiSpeech: Rolling-window ASR + SER emotion analysis."""
    pass


@cli.command()
@click.argument("audio_file", type=click.Path(exists=True))
@click.option("-o", "--output", type=click.Path(), default=None,
              help="Output JSON file path (default: stdout)")
@click.option("--window-size", type=float, default=2.0,
              help="SER window size in seconds")
@click.option("--hop-size", type=float, default=0.5,
              help="SER hop size in seconds")
@click.option("--ema-alpha", type=float, default=0.3,
              help="EMA smoothing alpha (0.1=smooth, 0.5=responsive)")
@click.option("--device", type=str, default="auto",
              help="Device: auto, cpu, cuda, cuda:0")
@click.option("--no-vad", is_flag=True, default=False,
              help="Skip VAD preprocessing")
@click.option("--whisper-model", type=str, default="large-v3-turbo",
              help="Whisper model size: tiny, base, small, medium, large-v3-turbo")
@click.option("--no-text-emotion", is_flag=True, default=False,
              help="Disable text-based LLM emotion classification")
@click.option("--text-emotion-model", type=str, default=None,
              help="Text emotion encoder model (default: j-hartmann/emotion-english-distilroberta-base; "
                   "any HF AutoModelForSequenceClassification checkpoint with Ekman+neutral labels)")
@click.option("--audio-weight", type=float, default=0.65,
              help="Audio modality weight in fusion (0-1)")
@click.option("--text-weight", type=float, default=0.35,
              help="Text modality weight in fusion (0-1)")
@click.option("--no-diarization", is_flag=True, default=False,
              help="Disable speaker diarization")
@click.option("--fusion-strategy", type=click.Choice([
    "weighted_avg", "confidence_weighted",
    "geometric_mean", "confidence_weighted_geometric",
]), default=None,
              help="SER+TER fusion strategy (default: confidence_weighted)")
@click.option("--entropy-weight-alpha", type=float, default=None,
              help="How much per-window certainty influences fusion weights "
                   "(0 = use fixed priors). Default: 1.0")
@click.option("--no-agreement-modulation", is_flag=True, default=False,
              help="Disable continuous JS-similarity-based agreement scaling")
@click.option("--hf-token", type=str, default="",
              help="HuggingFace token for gated models (default: from .env or HF_TOKEN env var)")
@click.option("--verbose", is_flag=True, default=False,
              help="Enable verbose logging")
def analyze(audio_file, output, window_size, hop_size, ema_alpha,
            device, no_vad, whisper_model, no_text_emotion, text_emotion_model,
            audio_weight, text_weight, no_diarization,
            fusion_strategy, entropy_weight_alpha, no_agreement_modulation,
            hf_token, verbose):
    """Analyze an audio file for speech and emotion."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    config = PipelineConfig(
        window_size=window_size,
        hop_size=hop_size,
        ema_alpha=ema_alpha,
        device=device,
        use_vad=not no_vad,
        whisper_model=whisper_model,
        use_text_emotion=not no_text_emotion,
        audio_weight=audio_weight,
        text_weight=text_weight,
        use_diarization=not no_diarization,
        hf_token=hf_token,
    )
    if text_emotion_model:
        config.text_emotion_model = text_emotion_model
    if fusion_strategy:
        config.fusion_strategy = fusion_strategy
    if entropy_weight_alpha is not None:
        config.entropy_weight_alpha = entropy_weight_alpha
    if no_agreement_modulation:
        config.agreement_modulation = False

    click.echo(f"Device: {config.device}", err=True)
    click.echo("Loading models...", err=True)

    pipeline = AnalysisPipeline(config)

    click.echo(f"Analyzing: {audio_file}", err=True)
    result = pipeline.analyze(audio_file)

    result_dict = result.to_dict()
    json_str = json.dumps(result_dict, indent=2, ensure_ascii=False)

    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(json_str)
        click.echo(f"Results written to: {output}", err=True)
    else:
        click.echo(json_str)

    summary = result.summary
    click.echo(f"\nSummary:", err=True)
    click.echo(f"  Dominant emotion: {summary.get('dominant_emotion', 'N/A')}", err=True)
    click.echo(f"  Transitions: {summary.get('transition_count', 0)}", err=True)
    click.echo(f"  Processing time: {result.metadata.get('processing_time_seconds', 0):.1f}s", err=True)
    if result.speaker_segments:
        num_speakers = len(set(s.speaker for s in result.speaker_segments))
        click.echo(f"  Speakers detected: {num_speakers}", err=True)


@cli.command("download-models")
@click.option("--device", type=str, default="auto",
              help="Device: auto, cpu, cuda")
@click.option("--hf-token", type=str, default="",
              help="HuggingFace token for gated models")
def download_models(device, hf_token):
    """Pre-download all required models."""
    config = PipelineConfig(device=device, hf_token=hf_token)

    click.echo("Downloading models (this may take a while on first run)...")

    click.echo(f"  Loading VAD model: {config.vad_model}")
    from app.services.vad_service import VADService
    VADService(config)
    click.echo("  VAD model ready.")

    click.echo(f"  Loading Whisper model: {config.whisper_model}")
    from app.services.asr_service import ASRService
    ASRService(config)
    click.echo("  Whisper model ready.")

    click.echo(f"  Loading SER model: {config.ser_model}")
    from app.services.ser_service import RollingWindowSER
    RollingWindowSER(config)
    click.echo("  SER model ready.")

    if config.use_text_emotion:
        click.echo(f"  Loading text emotion model: {config.text_emotion_model}")
        from app.services.text_emotion_service import TextEmotionService
        TextEmotionService(config)
        click.echo("  Text emotion model ready.")

    if config.use_diarization:
        click.echo(f"  Loading diarization model: {config.diarization_model}")
        from app.services.diarization_service import DiarizationService
        DiarizationService(config)
        click.echo("  Diarization model ready.")

    click.echo("All models downloaded and cached.")


def main():
    cli()


if __name__ == "__main__":
    main()
