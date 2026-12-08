import io
from typing import Literal

import numpy as np
import whisper
from fastapi import HTTPException
from whisper.model import Whisper
from whisper.utils import ResultWriter

from src.models import ModelManager
from src.vad import speech_clips

# Whisper's default: start greedy and raise the temperature when decoding fails
DEFAULT_TEMPERATURE = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def language_probabilities(model: Whisper, audio: np.ndarray) -> dict[str, float]:
    """Probability of every language, from the first 30 seconds of audio."""
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio), model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    return probs


def _clip_timestamps(clips: list[tuple[float, float]], audio: np.ndarray) -> list[float]:
    """Flat [start, end, start, end, ...] list for Whisper's `clip_timestamps`."""
    # Whisper loops forever when a clip ends after the last mel frame, so the
    # end of the last clip must not be rounded past it.
    frames = len(audio) // whisper.audio.HOP_LENGTH
    timestamps = []
    for start, end in clips:
        start_frame = round(start * whisper.audio.FRAMES_PER_SECOND)
        end_frame = min(round(end * whisper.audio.FRAMES_PER_SECOND), frames)
        if start_frame < end_frame:
            timestamps += [start_frame / whisper.audio.FRAMES_PER_SECOND, end_frame / whisper.audio.FRAMES_PER_SECOND]
    return timestamps


def transcribe(
    models: ModelManager,
    model_name: str,
    audio: np.ndarray,
    *,
    task: Literal["transcribe", "translate"] = "transcribe",
    language: str | None = None,
    initial_prompt: str | None = None,
    temperature: float | tuple[float, ...] = DEFAULT_TEMPERATURE,
    word_timestamps: bool = False,
    vad_filter: bool = False,
) -> dict:
    if model_name.endswith(".en") and (task == "translate" or language not in (None, "en")):
        raise HTTPException(
            status_code=400,
            detail="Model not multilingual, it only supports English transcription",
        )

    def run(model: Whisper) -> dict:
        options = {
            "task": task,
            "language": language,
            "initial_prompt": initial_prompt or None,
            "temperature": temperature,
            "word_timestamps": word_timestamps,
            "fp16": model.device.type == "cuda",
        }

        if vad_filter:
            clips = speech_clips(audio)
            if language is None:
                if model.is_multilingual:
                    # Whisper would detect the language from the first 30 seconds,
                    # which may be only silence or music, so start where speech starts.
                    start = round(clips[0][0] * whisper.audio.SAMPLE_RATE) if clips else 0
                    probs = language_probabilities(model, audio[start:])
                    options["language"] = max(probs, key=probs.get)
                else:
                    options["language"] = "en"
            timestamps = _clip_timestamps(clips, audio)
            if not timestamps:
                return {"text": "", "segments": [], "language": options["language"]}
            options["clip_timestamps"] = timestamps

        return model.transcribe(audio, **options)

    return models.run(model_name, run)


def render(writer: type[ResultWriter], result: dict) -> str:
    """Format a Whisper result with one of whisper.utils writers (srt, vtt, ...)."""
    out = io.StringIO()
    writer(".").write_result(result, file=out)
    return out.getvalue()
