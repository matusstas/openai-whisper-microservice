import operator
from typing import Annotated, Literal

import whisper
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from whisper.utils import WriteJSON, WriteSRT, WriteTSV, WriteTXT, WriteVTT

from src.audio import load_audio, output_filename
from src.dependencies import Manager
from src.transcription import language_probabilities, render, transcribe

router = APIRouter(tags=["Model"])

WRITERS = {
    "json": WriteJSON,
    "srt": WriteSRT,
    "tsv": WriteTSV,
    "txt": WriteTXT,
    "vtt": WriteVTT,
}

LanguageCode = Literal[tuple(sorted(whisper.tokenizer.LANGUAGES))]

# Swagger UI's "Try it out" fills optional form fields that have no default with
# sample values (the first language, `true`, the text "string") and sends them.
# An empty default in the OpenAPI schema keeps those fields empty, and FastAPI
# treats an empty form value the same as a field that was not sent.
EMPTY_IN_DOCS = {"default": ""}


class Detail(BaseModel):
    detail: str


class ModelInfo(BaseModel):
    name: str
    file: str
    size_bytes: int
    multilingual: bool
    loaded: bool


@router.get("/models-available")
async def get_available_models(models: Manager) -> list[str]:
    """
    Return a list of all available Whisper ASR models.
    """
    return models.available()


@router.get("/models-downloading")
async def get_downloading_models(models: Manager) -> list[str]:
    """
    Return a list of all downloading Whisper ASR models.
    """
    return models.downloading()


@router.get("/models-downloaded")
async def get_downloaded_models(models: Manager) -> list[str]:
    """
    Return a list of all downloaded Whisper ASR models.
    """
    return models.downloaded()


@router.post(
    "/model",
    status_code=201,
    responses={400: {"model": Detail}, 409: {"model": Detail}},
)
async def download_model(model_name: str, background_tasks: BackgroundTasks, models: Manager) -> Detail:
    """
    Download a Whisper ASR model using background task.
    """
    if model_name not in models.available():
        raise HTTPException(status_code=400, detail="Invalid model")
    if models.is_downloaded(model_name):
        raise HTTPException(status_code=409, detail="Model already exist")
    if not models.claim_download(model_name):
        raise HTTPException(status_code=400, detail="Model is still downloading")

    background_tasks.add_task(models.download_in_background, model_name)
    return Detail(detail="Model is being downloaded")


@router.get(
    "/model/{model_name}",
    responses={400: {"model": Detail}, 404: {"model": Detail}},
)
async def get_model(model_name: str, models: Manager) -> ModelInfo:
    """
    Return information about a downloaded Whisper ASR model.
    """
    models.ensure_ready(model_name)
    path = models.checkpoint_path(model_name)
    return ModelInfo(
        name=model_name,
        file=path.name,
        size_bytes=path.stat().st_size,
        multilingual=not model_name.endswith(".en"),
        loaded=models.is_loaded(model_name),
    )


@router.delete(
    "/model/{model_name}",
    responses={400: {"model": Detail}, 404: {"model": Detail}},
)
def delete_model(model_name: str, models: Manager) -> Detail:
    """
    Delete a downloaded Whisper ASR model. Aliases share one file, so deleting
    `large` also deletes `large-v3` (and `turbo` / `large-v3-turbo`).
    """
    models.delete(model_name)
    return Detail(detail="Model was deleted")


@router.post(
    "/model/{model_name}/language",
    responses={400: {"model": Detail}, 404: {"model": Detail}},
)
def detect_language(model_name: str, file: Annotated[UploadFile, File()], models: Manager) -> dict[str, float]:
    """
    Return all languages sorted by their probability. Uses the first 30 seconds of audio.
    """
    if model_name.endswith(".en"):
        raise HTTPException(status_code=400, detail="Model not multilingual")
    models.ensure_ready(model_name)

    audio = whisper.pad_or_trim(load_audio(file))
    probs = models.run(model_name, lambda model: language_probabilities(model, audio))
    return dict(sorted(probs.items(), key=operator.itemgetter(1), reverse=True))


@router.post(
    "/model/{model_name}/transcript",
    responses={
        200: {"content": {"application/json": {}, "text/plain": {}}},
        400: {"model": Detail},
        404: {"model": Detail},
    },
)
def transcribe_audio(
    request: Request,
    model_name: str,
    task: Annotated[Literal["transcribe", "translate"], Form()],
    media_type: Annotated[Literal["application/json", "text/plain"], Form()],
    format: Annotated[Literal["json", "srt", "tsv", "txt", "vtt"], Form()],
    file: Annotated[UploadFile, File()],
    models: Manager,
    language_code: Annotated[
        LanguageCode | None,
        Form(description="Leave empty to detect the language", json_schema_extra=EMPTY_IN_DOCS),
    ] = None,
    initial_prompt: Annotated[str | None, Form(max_length=1000, json_schema_extra=EMPTY_IN_DOCS)] = None,
    vad_filter: Annotated[
        bool | None,
        Form(
            description="Transcribe only parts with speech (Silero VAD), the default is VAD_FILTER",
            json_schema_extra=EMPTY_IN_DOCS,
        ),
    ] = None,
):
    """
    Transcribe or translate audio with a Whisper ASR model.

    With `media_type=application/json` the full Whisper result is returned and
    `format` is ignored. With `text/plain` the result is returned as a file in
    the chosen `format`.
    """
    models.ensure_ready(model_name)
    audio = load_audio(file)

    result = transcribe(
        models,
        model_name,
        audio,
        task=task,
        language=language_code,
        initial_prompt=initial_prompt,
        vad_filter=request.app.state.settings.vad_filter if vad_filter is None else vad_filter,
    )

    if media_type == "application/json":
        return result

    return Response(
        content=render(WRITERS[format], result),
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{output_filename(file.filename, format)}"'},
    )
