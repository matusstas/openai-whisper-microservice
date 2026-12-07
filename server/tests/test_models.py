import hashlib
import io
import threading
import weakref

import pytest
import whisper

from src.config import Settings
from src.main import create_app
from src.models import ALIGNMENT_HEADS, MODEL_URLS, ModelError, ModelManager


def test_whisper_private_api_is_still_there():
    # models.py relies on these, fail loudly if an openai-whisper upgrade changes them
    assert set(MODEL_URLS) == set(whisper.available_models())
    assert set(ALIGNMENT_HEADS) == set(whisper.available_models())
    for url in MODEL_URLS.values():
        assert len(url.split("/")[-2]) == 64


def fake_url(monkeypatch, payload: bytes, sha256: str | None = None):
    sha256 = sha256 or hashlib.sha256(payload).hexdigest()
    monkeypatch.setitem(MODEL_URLS, "tiny", f"https://example.invalid/{sha256}/tiny.pt")
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: io.BytesIO(payload))


def test_download(tmp_path, monkeypatch):
    fake_url(monkeypatch, b"weights")
    manager = ModelManager(tmp_path)

    assert manager.claim_download("tiny")
    assert not manager.claim_download("tiny")
    assert manager.downloading() == ["tiny"]

    manager.download("tiny")
    assert (tmp_path / "tiny.pt").read_bytes() == b"weights"
    assert manager.downloading() == []
    assert list(tmp_path.iterdir()) == [tmp_path / "tiny.pt"]


def test_download_with_wrong_checksum_leaves_nothing_behind(tmp_path, monkeypatch):
    fake_url(monkeypatch, b"weights", sha256="0" * 64)
    manager = ModelManager(tmp_path)

    manager.claim_download("tiny")
    with pytest.raises(ModelError):
        manager.download("tiny")
    assert list(tmp_path.iterdir()) == []
    assert manager.downloading() == []


def test_cleanup_partial_downloads(tmp_path):
    (tmp_path / ".tiny.pt.abc.partial").write_bytes(b"half")
    (tmp_path / "base.pt").write_bytes(b"full")
    ModelManager(tmp_path).cleanup_partial_downloads()
    assert list(tmp_path.iterdir()) == [tmp_path / "base.pt"]


def test_unknown_model_in_config_fails_fast(tmp_path):
    with pytest.raises(ValueError, match="nope"):
        create_app(Settings(models_dir=tmp_path, default_model="nope"))
    with pytest.raises(ValueError, match="nope"):
        create_app(Settings(models_dir=tmp_path, preload_models=["tiny", "nope"]))


def test_settings_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("PRELOAD_MODELS", "tiny, base")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "25")
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example,https://b.example")
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("VAD_FILTER", "true")
    settings = Settings.from_env()
    assert settings.models_dir == tmp_path
    assert settings.preload_models == ["tiny", "base"]
    assert settings.max_upload_size == 25 * 1024 * 1024
    assert settings.cors_origins == ["https://a.example", "https://b.example"]
    assert settings.api_key is None
    assert settings.vad_filter is True

    monkeypatch.setenv("VAD_FILTER", "maybe")
    with pytest.raises(ValueError, match="VAD_FILTER"):
        Settings.from_env()
    monkeypatch.setenv("VAD_FILTER", "0")

    monkeypatch.setenv("MAX_LOADED_MODELS", "0")
    with pytest.raises(ValueError, match="MAX_LOADED_MODELS"):
        Settings.from_env()


def test_preload_on_startup(make_client, tmp_path, monkeypatch, fake_models):
    fake_url(monkeypatch, b"weights")
    make_client(Settings(models_dir=tmp_path, device="cpu", default_model="tiny", preload_models=["tiny"]))
    assert (tmp_path / "tiny.pt").is_file()
    assert list(fake_models) == ["tiny"]


class Dummy:
    pass


def test_evicted_model_is_freed(tmp_path, monkeypatch):
    refs = {}
    alive_while_loading = {}

    def fake_load(self, name):
        # the evicted model must be gone before the next one is loaded,
        # otherwise two models sit in memory at the same time
        alive_while_loading[name] = [other for other, ref in refs.items() if ref() is not None]
        model = Dummy()
        refs[name] = weakref.ref(model)
        return model

    monkeypatch.setattr(ModelManager, "_load", fake_load)
    (tmp_path / "tiny.pt").write_bytes(b"x")
    (tmp_path / "base.pt").write_bytes(b"x")
    manager = ModelManager(tmp_path, device="cpu", max_loaded=1)

    manager.run("tiny", lambda model: None)
    assert refs["tiny"]() is not None
    manager.run("base", lambda model: None)
    assert alive_while_loading["base"] == []
    assert refs["tiny"]() is None
    assert manager.is_loaded("base") and not manager.is_loaded("tiny")

    manager.unload("base")
    assert refs["base"]() is None


def test_loading_does_not_block_status_checks(tmp_path, monkeypatch):
    loading = threading.Event()
    release = threading.Event()

    def slow_load(self, name):
        loading.set()
        release.wait(5)
        return Dummy()

    monkeypatch.setattr(ModelManager, "_load", slow_load)
    (tmp_path / "tiny.pt").write_bytes(b"x")
    manager = ModelManager(tmp_path, device="cpu")

    worker = threading.Thread(target=manager.run, args=("tiny", lambda model: None))
    worker.start()
    assert loading.wait(5)

    checked = threading.Event()
    threading.Thread(target=lambda: (manager.is_loaded("tiny"), checked.set())).start()
    assert checked.wait(1), "is_loaded blocked while a model was loading"

    release.set()
    worker.join()
    assert manager.is_loaded("tiny")
