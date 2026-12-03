import io
from typing import Literal

import numpy as np
from fastapi import HTTPException
from whisper.model import Whisper
from whisper.utils import ResultWriter

from src.models import ModelManager

# Whisper's default: start greedy and raise the temperature when decoding fails
DEFAULT_TEMPERATURE = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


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
) -> dict:
    if model_name.endswith(".en") and (task == "translate" or language not in (None, "en")):
        raise HTTPException(
            status_code=400,
            detail="Model not multilingual, it only supports English transcription",
        )

    def run(model: Whisper) -> dict:
        return model.transcribe(
            audio,
            task=task,
            language=language,
            initial_prompt=initial_prompt or None,
            temperature=temperature,
            word_timestamps=word_timestamps,
            fp16=model.device.type == "cuda",
        )

    return models.run(model_name, run)


def render(writer: type[ResultWriter], result: dict) -> str:
    """Format a Whisper result with one of whisper.utils writers (srt, vtt, ...)."""
    out = io.StringIO()
    writer(".").write_result(result, file=out)
    return out.getvalue()
