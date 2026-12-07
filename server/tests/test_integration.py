"""
Runs the real `tiny` model on audio.mp3 from the repository root.
Downloads ~75 MB the first time, so it only runs with WHISPER_INTEGRATION=1.
"""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import Settings
from src.main import create_app

AUDIO = Path(__file__).parents[2] / "audio.mp3"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("WHISPER_INTEGRATION") != "1", reason="set WHISPER_INTEGRATION=1 to run"),
]


@pytest.fixture(scope="module")
def client():
    models_dir = Path(os.getenv("MODELS_DIR") or Path.home() / ".cache" / "whisper")
    settings = Settings(models_dir=models_dir, device="cpu", default_model="tiny", preload_models=["tiny"])
    with TestClient(create_app(settings)) as client:
        yield client


def test_transcript(client):
    with AUDIO.open("rb") as audio:
        response = client.post(
            "/model/tiny/transcript",
            data={"task": "transcribe", "language_code": "en", "media_type": "text/plain", "format": "srt"},
            files={"file": ("audio.mp3", audio, "audio/mpeg")},
        )
    assert response.status_code == 200
    assert "worthwhile" in response.text
    assert response.text.startswith("1\n00:00:00,000 --> ")


def test_detect_language(client):
    with AUDIO.open("rb") as audio:
        response = client.post("/model/tiny/language", files={"file": ("audio.mp3", audio)})
    assert next(iter(response.json())) == "en"


def test_openai_word_timestamps(client):
    with AUDIO.open("rb") as audio:
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "whisper-1", "response_format": "verbose_json", "timestamp_granularities[]": "word"},
            files={"file": ("audio.mp3", audio)},
        )
    body = response.json()
    assert body["language"] == "english"
    assert body["words"][0]["end"] > body["words"][0]["start"]


def test_vad_filter(client):
    with AUDIO.open("rb") as audio:
        response = client.post(
            "/model/tiny/transcript",
            data={"task": "transcribe", "media_type": "application/json", "format": "json", "vad_filter": "true"},
            files={"file": ("audio.mp3", audio, "audio/mpeg")},
        )
    body = response.json()
    assert body["language"] == "en"
    assert "worthwhile" in body["text"]
