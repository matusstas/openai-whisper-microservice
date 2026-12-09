"""
Endpoints compatible with OpenAI's audio API, so the official OpenAI SDKs and
other OpenAI clients can use this service by changing the base URL.

https://platform.openai.com/docs/api-reference/audio
"""

from typing import Annotated, Literal

import whisper
from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BeforeValidator
from whisper.utils import WriteSRT, WriteVTT

from src.audio import load_audio
from src.dependencies import Manager
from src.routes.model import EMPTY_IN_DOCS, Detail, LanguageCode
from src.transcription import DEFAULT_TEMPERATURE, render, transcribe

router = APIRouter(prefix="/v1/audio", tags=["OpenAI compatible"])

ResponseFormat = Literal["json", "text", "srt", "verbose_json", "vtt"]
Granularity = Literal["word", "segment"]

SEGMENT_KEYS = (
    "id",
    "seek",
    "start",
    "end",
    "text",
    "tokens",
    "temperature",
    "avg_logprob",
    "compression_ratio",
    "no_speech_prob",
)

ERROR_RESPONSES = {
    200: {"content": {"application/json": {}, "text/plain": {}}},
    400: {"model": Detail},
    404: {"model": Detail},
}

ModelField = Annotated[
    str,
    Form(description="Whisper model name, for example `turbo`. `whisper-1` means the server's DEFAULT_MODEL."),
]
PromptField = Annotated[
    str | None,
    Form(max_length=1000, description="Text to guide the style or vocabulary", json_schema_extra=EMPTY_IN_DOCS),
]
FormatField = Annotated[ResponseFormat, Form()]
TemperatureField = Annotated[
    float,
    Form(ge=0, le=1, description="0 lets Whisper raise the temperature automatically when decoding fails"),
]
VadField = Annotated[
    bool | None,
    Form(
        description="Transcribe only parts with speech (Silero VAD). Not part of OpenAI's API, default is VAD_FILTER",
        json_schema_extra=EMPTY_IN_DOCS,
    ),
]


def _drop_empty(values: list[str] | None) -> list[str] | None:
    # Swagger UI sends an empty `timestamp_granularities[]` when nothing is selected
    return [value for value in values if value != ""] if values else values


def _resolve_model(request: Request, model: str) -> str:
    return request.app.state.settings.default_model if model == "whisper-1" else model


def _respond(
    result: dict,
    response_format: ResponseFormat,
    *,
    task: str,
    duration: float,
    granularities: list[Granularity],
):
    text = result["text"].strip()

    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "srt":
        return PlainTextResponse(render(WriteSRT, result))
    if response_format == "vtt":
        return PlainTextResponse(render(WriteVTT, result))
    if response_format == "json":
        return {"text": text}

    language = "en" if task == "translate" else result["language"]
    body: dict = {
        "task": task,
        "language": whisper.tokenizer.LANGUAGES.get(language, language),
        "duration": round(duration, 2),
        "text": text,
    }
    if "segment" in granularities:
        body["segments"] = [{key: segment[key] for key in SEGMENT_KEYS} for segment in result["segments"]]
    if "word" in granularities:
        body["words"] = [
            {"word": word["word"], "start": word["start"], "end": word["end"]}
            for segment in result["segments"]
            for word in segment.get("words", [])
        ]
    return body


def _run(
    request: Request,
    models: Manager,
    file: UploadFile,
    model: str,
    *,
    task: Literal["transcribe", "translate"],
    language: str | None,
    prompt: str | None,
    response_format: ResponseFormat,
    temperature: float,
    granularities: list[Granularity],
    vad_filter: bool | None,
):
    model_name = _resolve_model(request, model)
    models.ensure_ready(model_name)
    audio = load_audio(file)

    word_timestamps = response_format == "verbose_json" and "word" in granularities
    result = transcribe(
        models,
        model_name,
        audio,
        task=task,
        language=language,
        initial_prompt=prompt,
        temperature=DEFAULT_TEMPERATURE if temperature == 0 else temperature,
        word_timestamps=word_timestamps,
        vad_filter=request.app.state.settings.vad_filter if vad_filter is None else vad_filter,
    )
    return _respond(
        result,
        response_format,
        task=task,
        duration=len(audio) / whisper.audio.SAMPLE_RATE,
        granularities=granularities,
    )


@router.post("/transcriptions", responses=ERROR_RESPONSES)
def create_transcription(
    request: Request,
    models: Manager,
    file: Annotated[UploadFile, File()],
    model: ModelField,
    language: Annotated[
        LanguageCode | None,
        Form(description="ISO-639-1 code, detected when empty", json_schema_extra=EMPTY_IN_DOCS),
    ] = None,
    prompt: PromptField = None,
    response_format: FormatField = "json",
    temperature: TemperatureField = 0,
    timestamp_granularities: Annotated[
        list[Granularity] | None,
        BeforeValidator(_drop_empty),
        Form(
            alias="timestamp_granularities[]",
            description="Only used with `verbose_json`",
            json_schema_extra={"default": []},
        ),
    ] = None,
    vad_filter: VadField = None,
):
    """
    Transcribe audio into the input language. Works like OpenAI's
    `POST /v1/audio/transcriptions`.
    """
    return _run(
        request,
        models,
        file,
        model,
        task="transcribe",
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        granularities=timestamp_granularities or ["segment"],
        vad_filter=vad_filter,
    )


@router.post("/translations", responses=ERROR_RESPONSES)
def create_translation(
    request: Request,
    models: Manager,
    file: Annotated[UploadFile, File()],
    model: ModelField,
    prompt: PromptField = None,
    response_format: FormatField = "json",
    temperature: TemperatureField = 0,
    vad_filter: VadField = None,
):
    """
    Translate audio into English. Works like OpenAI's
    `POST /v1/audio/translations`.
    """
    return _run(
        request,
        models,
        file,
        model,
        task="translate",
        language=None,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        granularities=["segment"],
        vad_filter=vad_filter,
    )
