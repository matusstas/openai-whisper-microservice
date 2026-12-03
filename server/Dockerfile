FROM python:3.15-slim-trixie

# cpu for a small CPU only image, cu132 for NVIDIA GPUs (see docker-compose.gpu.yml)
ARG TORCH_VARIANT=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    MODELS_DIR=/models \
    UVICORN_HOST=0.0.0.0 \
    UVICORN_PORT=80

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /models \
    && chown app:app /models

WORKDIR /app

COPY requirements.txt ./

# PyTorch comes from its own index so we can choose the CPU or CUDA build,
# the version is taken from requirements.txt to keep a single source of truth
RUN pip install --index-url "https://download.pytorch.org/whl/${TORCH_VARIANT}" "$(grep '^torch==' requirements.txt)" \
    && pip install -r requirements.txt

COPY src ./src

USER app

VOLUME ["/models"]

# Docker lets non-root users bind ports below 1024 inside a container. Where
# that's not allowed (e.g. Kubernetes), set UVICORN_PORT to 8000 or similar.
EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=5m --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"UVICORN_PORT\"]}/health', timeout=4)"]

CMD ["uvicorn", "src.main:app", "--no-server-header"]
