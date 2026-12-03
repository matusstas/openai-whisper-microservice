import io
import math
import struct
import wave
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from src.config import Settings
from src.main import create_app
from src.models import ModelManager


class FakeModel:
    """Stands in for a Whisper model so tests don't need to download one."""

    def __init__(self, name: str):
        self.name = name
        self.is_multilingual = not name.endswith(".en")
        self.device = torch.device("cpu")
        self.dims = SimpleNamespace(n_mels=128 if "large-v3" in name else 80)
        self.calls: list[dict] = []

    def transcribe(self, audio, **options):
        self.calls.append(options)
        words = [
            {"word": " Hello", "start": 0.0, "end": 0.5, "probability": 0.9},
            {"word": " world.", "start": 0.5, "end": 1.0, "probability": 0.9},
        ]
        segment = {
            "id": 0,
            "seek": 0,
            "start": 0.0,
            "end": 1.0,
            "text": " Hello world.",
            "tokens": [50364, 2425, 1002, 13, 50414],
            "temperature": 0.0,
            "avg_logprob": -0.2,
            "compression_ratio": 0.8,
            "no_speech_prob": 0.01,
        }
        if options.get("word_timestamps"):
            segment["words"] = words
        return {"text": " Hello world.", "segments": [segment], "language": options.get("language") or "en"}

    def detect_language(self, mel):
        return None, {"de": 0.2, "en": 0.7, "sk": 0.1}


def make_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        frames = (int(8000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(int(seconds * rate)))
        wav.writeframes(b"".join(struct.pack("<h", f) for f in frames))
    return buffer.getvalue()


@pytest.fixture
def wav() -> bytes:
    return make_wav()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(models_dir=tmp_path / "models", device="cpu", default_model="tiny", max_upload_size_mb=2)


@pytest.fixture
def fake_models(monkeypatch) -> dict[str, FakeModel]:
    loaded: dict[str, FakeModel] = {}

    def fake_load(self, name):
        loaded[name] = FakeModel(name)
        return loaded[name]

    monkeypatch.setattr(ModelManager, "_load", fake_load)
    return loaded


@pytest.fixture
def make_client(fake_models):
    clients = []

    def factory(settings: Settings) -> TestClient:
        client = TestClient(create_app(settings))
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client, settings) -> TestClient:
    return make_client(settings)


@pytest.fixture
def install(settings):
    """Pretend a model was downloaded by creating its checkpoint file."""

    def _install(name: str) -> None:
        manager = ModelManager(settings.models_dir)
        path = manager.checkpoint_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"checkpoint")

    return _install
