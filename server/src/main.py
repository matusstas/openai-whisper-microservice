import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.config import Settings
from src.models import (
    ModelDownloadingError,
    ModelManager,
    ModelNotDownloadedError,
    UnknownModelError,
)
from src.routes.language import router as language_router
from src.routes.miscellaneous import router as miscellaneous_router
from src.routes.model import router as model_router
from src.routes.openai import router as openai_router
from src.security import require_api_key

__version__ = "2.1.0"

logger = logging.getLogger("src")


def _validate(settings: Settings) -> None:
    available = ModelManager.available()
    for name in [settings.default_model, *settings.preload_models]:
        if name not in available:
            raise ValueError(f"Unknown model {name!r} in configuration, available models: {', '.join(available)}")
    if len(settings.preload_models) > settings.max_loaded_models:
        logger.warning(
            "PRELOAD_MODELS lists %d models but MAX_LOADED_MODELS is %d, only the last ones stay in memory",
            len(settings.preload_models),
            settings.max_loaded_models,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    models: ModelManager = app.state.models

    models.models_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(models.models_dir, os.W_OK):
        logger.warning(
            "Models directory %s is not writable, downloading and deleting models will fail. "
            "If you upgraded from 1.x, see 'Upgrading from 1.x' in the README.",
            models.models_dir,
        )
    else:
        models.cleanup_partial_downloads()

    logger.info("Using device %s, models directory %s", models.device, models.models_dir)

    for name in settings.preload_models:
        await run_in_threadpool(models.download_now, name)
        await run_in_threadpool(models.run, name, lambda model: None)

    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    _validate(settings)

    app = FastAPI(
        title="Whisper API",
        description="OpenAI Whisper automatic speech recognition microservice",
        version=__version__,
        lifespan=lifespan,
        max_body_size=settings.max_upload_size,
    )
    app.state.settings = settings
    app.state.models = ModelManager(
        settings.models_dir,
        device=settings.device,
        max_loaded=settings.max_loaded_models,
        download_timeout=settings.download_timeout,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    protected = [Depends(require_api_key)]
    app.include_router(model_router, dependencies=protected)
    app.include_router(language_router, dependencies=protected)
    app.include_router(miscellaneous_router, dependencies=protected)
    app.include_router(openai_router, dependencies=protected)

    @app.exception_handler(UnknownModelError)
    async def unknown_model(request: Request, exc: UnknownModelError):
        return JSONResponse(status_code=404, content={"detail": "Model not found"})

    @app.exception_handler(ModelNotDownloadedError)
    async def not_downloaded(request: Request, exc: ModelNotDownloadedError):
        return JSONResponse(status_code=404, content={"detail": "Model not downloaded"})

    @app.exception_handler(ModelDownloadingError)
    async def downloading(request: Request, exc: ModelDownloadingError):
        return JSONResponse(status_code=400, content={"detail": "Model is still downloading"})

    @app.get("/", tags=["Root"])
    async def root() -> dict[str, str]:
        """
        Return message from container to check if it is running.
        """
        return {"detail": "Whisper API is running"}

    @app.get("/health", tags=["Root"])
    async def health() -> dict[str, str]:
        """
        Health check for Docker, Kubernetes or a load balancer. Never needs an API key.
        """
        return {"status": "ok"}

    return app


app = create_app()
