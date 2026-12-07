import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_models_dir() -> Path:
    # Same location openai-whisper uses by default
    cache = os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(cache) / "whisper"


def _str(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name, "").strip()
    return value or default


def _list(name: str, default: list[str]) -> list[str]:
    value = os.getenv(name)
    if value is None:
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


def _int(name: str, default: int, minimum: int = 0) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if number < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {number}")
    return number


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be true or false, got {value!r}")


@dataclass(frozen=True)
class Settings:
    models_dir: Path = field(default_factory=_default_models_dir)
    device: str = "auto"
    default_model: str = "turbo"
    preload_models: list[str] = field(default_factory=list)
    max_loaded_models: int = 1
    max_upload_size_mb: int = 200
    download_timeout: int = 60
    vad_filter: bool = False
    api_key: str | None = None
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    log_level: str = "INFO"

    @property
    def max_upload_size(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            models_dir=Path(_str("MODELS_DIR") or _default_models_dir()),
            device=_str("DEVICE", "auto"),
            default_model=_str("DEFAULT_MODEL", "turbo"),
            preload_models=_list("PRELOAD_MODELS", []),
            max_loaded_models=_int("MAX_LOADED_MODELS", 1, minimum=1),
            max_upload_size_mb=_int("MAX_UPLOAD_SIZE_MB", 200, minimum=1),
            download_timeout=_int("DOWNLOAD_TIMEOUT", 60, minimum=1),
            vad_filter=_bool("VAD_FILTER", False),
            api_key=_str("API_KEY"),
            cors_origins=_list("CORS_ORIGINS", ["*"]),
            log_level=_str("LOG_LEVEL", "INFO").upper(),
        )
