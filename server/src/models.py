import gc
import hashlib
import logging
import os
import threading
import urllib.request
import uuid
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import torch
import whisper
from whisper.model import Whisper

logger = logging.getLogger(__name__)

T = TypeVar("T")

# openai-whisper keeps the download URLs and alignment heads in private dicts.
# There is no public API for them, the package version is pinned and the tests
# check that both are still there.
MODEL_URLS: dict[str, str] = whisper._MODELS
ALIGNMENT_HEADS: dict[str, bytes] = whisper._ALIGNMENT_HEADS

PARTIAL_SUFFIX = ".partial"


class ModelError(Exception):
    pass


class UnknownModelError(ModelError):
    pass


class ModelNotDownloadedError(ModelError):
    pass


class ModelDownloadingError(ModelError):
    pass


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class ModelManager:
    """
    Keeps track of Whisper checkpoints on disk and models loaded in memory.

    The files in `models_dir` are the single source of truth: a model is
    downloaded when its checkpoint file exists. Downloads are written to a
    temporary file and moved into place only after the SHA256 checksum matches,
    so a crash or restart never leaves a broken checkpoint behind.
    """

    def __init__(self, models_dir: Path, device: str = "auto", max_loaded: int = 1, download_timeout: int = 60):
        self.models_dir = Path(models_dir)
        self.device = resolve_device(device)
        self.max_loaded = max_loaded
        self.download_timeout = download_timeout

        self._downloading: set[str] = set()  # checkpoint file names
        self._loaded: OrderedDict[str, Whisper] = OrderedDict()  # checkpoint file name -> model
        self._state_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        # Whisper inference is CPU/GPU bound and not meant to run in parallel
        # on one device, so requests take turns.
        self._inference_lock = threading.Lock()

    # Paths and state

    @staticmethod
    def available() -> list[str]:
        return whisper.available_models()

    def _check_name(self, name: str) -> None:
        if name not in MODEL_URLS:
            raise UnknownModelError(name)

    @staticmethod
    def _file_name(name: str) -> str:
        return os.path.basename(MODEL_URLS[name])

    def checkpoint_path(self, name: str) -> Path:
        self._check_name(name)
        return self.models_dir / self._file_name(name)

    def is_downloaded(self, name: str) -> bool:
        return self.checkpoint_path(name).is_file()

    def is_downloading(self, name: str) -> bool:
        self._check_name(name)
        with self._state_lock:
            return self._file_name(name) in self._downloading

    def is_loaded(self, name: str) -> bool:
        self._check_name(name)
        with self._cache_lock:
            return self._file_name(name) in self._loaded

    def downloaded(self) -> list[str]:
        return [name for name in self.available() if self.is_downloaded(name)]

    def downloading(self) -> list[str]:
        return [name for name in self.available() if self.is_downloading(name)]

    def ensure_ready(self, name: str) -> None:
        """Raise if the model can not be used right now."""
        if self.is_downloading(name):
            raise ModelDownloadingError(name)
        if not self.is_downloaded(name):
            raise ModelNotDownloadedError(name)

    def cleanup_partial_downloads(self) -> None:
        if not self.models_dir.is_dir():
            return
        for path in self.models_dir.glob(f".*{PARTIAL_SUFFIX}"):
            logger.info("Removing unfinished download %s", path.name)
            path.unlink(missing_ok=True)

    # Download and delete

    def claim_download(self, name: str) -> bool:
        """
        Mark the model as downloading. Returns False when it is already
        downloading. Call `download` afterwards.
        """
        self._check_name(name)
        file_name = self._file_name(name)
        with self._state_lock:
            if file_name in self._downloading:
                return False
            self._downloading.add(file_name)
            return True

    def download(self, name: str) -> None:
        """Download a claimed model. Blocking, meant to run in a background thread."""
        file_name = self._file_name(name)
        url = MODEL_URLS[name]
        expected_sha256 = url.split("/")[-2]
        target = self.models_dir / file_name
        tmp = self.models_dir / f".{file_name}.{uuid.uuid4().hex}{PARTIAL_SUFFIX}"

        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading model %s from %s", name, url)
            sha256 = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=self.download_timeout) as source, open(tmp, "wb") as output:
                while chunk := source.read(1024 * 1024):
                    output.write(chunk)
                    sha256.update(chunk)
            if sha256.hexdigest() != expected_sha256:
                raise ModelError(f"SHA256 checksum of model {name} does not match")
            os.replace(tmp, target)
            logger.info("Model %s downloaded to %s", name, target)
        finally:
            tmp.unlink(missing_ok=True)
            with self._state_lock:
                self._downloading.discard(file_name)

    def download_in_background(self, name: str) -> None:
        """Like `download`, but logs errors instead of raising them."""
        try:
            self.download(name)
        except Exception:
            logger.exception("Download of model %s failed", name)

    def download_now(self, name: str) -> None:
        """Download a model unless it is already on disk. Used on startup."""
        if self.is_downloaded(name):
            return
        if not self.claim_download(name):
            raise ModelDownloadingError(name)
        self.download(name)

    def delete(self, name: str) -> None:
        self.ensure_ready(name)
        self.unload(name)
        self.checkpoint_path(name).unlink(missing_ok=True)
        logger.info("Model %s deleted", name)

    # Loading and inference

    def _load(self, name: str) -> Whisper:
        path = self.checkpoint_path(name)
        logger.info("Loading model %s on %s", name, self.device)
        # load_model with a path skips openai-whisper's own download check,
        # which reads the whole file into memory just to hash it.
        model = whisper.load_model(str(path), device=self.device)
        model.set_alignment_heads(ALIGNMENT_HEADS[name])
        return model

    def _get(self, name: str) -> Whisper:
        # Only called from run(), so a single thread loads models at a time.
        # _cache_lock is held only for quick dict changes, never while loading.
        self.ensure_ready(name)
        file_name = self._file_name(name)
        evicted = False
        with self._cache_lock:
            model = self._loaded.get(file_name)
            if model is not None:
                self._loaded.move_to_end(file_name)
                return model
            while len(self._loaded) >= self.max_loaded:
                # delete by key so no local variable keeps the old model alive
                oldest = next(iter(self._loaded))
                del self._loaded[oldest]
                logger.info("Unloading %s to free memory", oldest)
                evicted = True
        if evicted:
            self._free_memory()

        model = self._load(name)
        with self._cache_lock:
            self._loaded[file_name] = model
        return model

    def unload(self, name: str) -> None:
        file_name = self._file_name(name)
        with self._cache_lock:
            unloaded = self._loaded.pop(file_name, None) is not None
        if unloaded:
            self._free_memory()

    def run(self, name: str, fn: Callable[[Whisper], T]) -> T:
        """Run `fn` with the loaded model, one call at a time."""
        with self._inference_lock:
            model = self._get(name)
            return fn(model)

    def _free_memory(self) -> None:
        gc.collect()
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
