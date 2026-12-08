# OpenAI Whisper API

![github clones](https://img.shields.io/badge/clones-500%2B-blueviolet)
![docker pulls](https://img.shields.io/docker/pulls/matusstas/openai-whisper-microservice)
![contributors](https://img.shields.io/github/contributors/matusstas/openai-whisper-microservice)
![license](https://img.shields.io/github/license/matusstas/openai-whisper-microservice)
![last commit](https://img.shields.io/badge/last%20commit-december%202026-green)

Self-hosted speech-to-text microservice built on [OpenAI Whisper](https://github.com/openai/whisper). It runs in Docker, on CPU or NVIDIA GPU, and gives you a REST API to download models, detect the language of a recording and transcribe or translate audio into text or subtitles (SRT, VTT).

It also provides the same audio endpoints as OpenAI's API (`/v1/audio/transcriptions` and `/v1/audio/translations`), so you can use the official OpenAI SDKs or any OpenAI-compatible tool and just point it at your own server.

The authors claim that Whisper is a general-purpose speech recognition model. It is trained on a large dataset of diverse audio and is also a multitasking model that can perform multilingual speech recognition, speech translation, and language identification.

A Transformer sequence-to-sequence model is trained on various speech processing tasks, including multilingual speech recognition, speech translation, spoken language identification, and voice activity detection. These tasks are jointly represented as a sequence of tokens to be predicted by the decoder, allowing a single model to replace many stages of a traditional speech-processing pipeline. The multitask training format uses a set of special tokens that serve as task specifiers or classification targets.


## Available models and languages

There are six model sizes, four with English-only versions, offering speed and accuracy tradeoffs. Below are the names of the available models and their approximate memory requirements and relative speed.

|  Size  | Parameters | English-only model | Multilingual model | Required VRAM | Relative speed |
|:------:|:----------:|:------------------:|:------------------:|:-------------:|:--------------:|
|  tiny  |    39 M    |     `tiny.en`      |       `tiny`       |     ~1 GB     |      ~10x      |
|  base  |    74 M    |     `base.en`      |       `base`       |     ~1 GB     |      ~7x       |
| small  |   244 M    |     `small.en`     |      `small`       |     ~2 GB     |      ~4x       |
| medium |   769 M    |    `medium.en`     |      `medium`      |     ~5 GB     |      ~2x       |
| large  |   1550 M   |        N/A         |      `large`       |    ~10 GB     |       1x       |
| turbo  |   809 M    |        N/A         |      `turbo`       |     ~6 GB     |      ~8x       |

`large` is the same model as `large-v3` and `turbo` is the same as `large-v3-turbo`. Older `large-v1` and `large-v2` are available too. `turbo` is a good default: it's almost as accurate as `large` and much faster, but it was not trained for translation, so use `medium` or `large` if you need to translate.

The `.en` models for English-only applications tend to perform better, especially for the `tiny.en` and `base.en` models. The difference becomes less significant for the `small.en` and `medium.en` models.

Whisper's performance varies widely depending on the language. More WER and BLEU scores for the different models and datasets can be found in Appendix D in [the paper](https://arxiv.org/abs/2212.04356).

## Original repository

https://github.com/openai/whisper


# Run

## CPU

```bash
git clone https://github.com/matusstas/openai-whisper-microservice.git
cd openai-whisper-microservice
docker compose up -d --build
```

The API is then available at http://localhost and the Swagger documentation at http://localhost/docs

## NVIDIA GPU

You need the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) and an NVIDIA driver that supports CUDA 13 (driver 580 or newer).

```bash
docker compose -f docker-compose.gpu.yml up -d --build
```

`GET /cuda` returns `true` when the GPU is visible inside the container.

## Without Docker Compose

```bash
docker build -t whisper-api ./server
docker run -d -p 80:80 -v whisper-models:/models whisper-api
```

For the GPU image add `--build-arg TORCH_VARIANT=cu132` to the build and `--gpus all` to the run command.


# Quick start

Download a model first. This runs in the background, `GET /models-downloaded` tells you when it's done.

```bash
curl -X POST "http://localhost/model?model_name=turbo"
```

Transcribe a file into subtitles:

```bash
curl http://localhost/model/turbo/transcript \
  -F task=transcribe \
  -F media_type=text/plain \
  -F format=srt \
  -F file=@audio.mp3
```

Or use the official OpenAI SDK. The model name `whisper-1` is mapped to `DEFAULT_MODEL` (`turbo` by default), you can also pass any model name from the table above.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost/v1", api_key="your API_KEY or anything if it's not set")

with open("audio.mp3", "rb") as audio:
    transcript = client.audio.transcriptions.create(model="whisper-1", file=audio)

print(transcript.text)
```


# Configuration

Everything is configured with environment variables. With Docker Compose you can put them into a `.env` file next to `docker-compose.yml`.

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `80` | Port on the host (Docker Compose only). |
| `UVICORN_PORT` | `80` | Port inside the container. Docker allows the non-root user to use port 80, but some platforms like Kubernetes don't. There set it to `8000` for example. |
| `API_KEY` | not set | When set, every endpoint except `/` and `/health` needs `Authorization: Bearer <key>` or `X-API-Key: <key>`. Set this whenever the API is reachable from outside your machine. |
| `DEFAULT_MODEL` | `turbo` | Model used when an OpenAI client asks for `whisper-1`. |
| `PRELOAD_MODELS` | not set | Comma separated list of models to download (if needed) and load into memory on startup, for example `turbo`. The container reports healthy only after this is done. |
| `MAX_LOADED_MODELS` | `1` | How many models are kept in memory at once. When a request needs another model, the least recently used one is unloaded. |
| `MAX_UPLOAD_SIZE_MB` | `200` | Maximum request size. Bigger uploads get `413`. |
| `VAD_FILTER` | `false` | Default for the `vad_filter` request field. When `true`, [Silero VAD](https://github.com/snakers4/silero-vad) finds the parts with speech and Whisper transcribes only those, see [Voice activity detection](#voice-activity-detection). |
| `DEVICE` | `auto` | `auto` uses CUDA when available, otherwise CPU. You can force `cpu`, `cuda` or `cuda:1`. |
| `CORS_ORIGINS` | `*` | Comma separated list of allowed origins for browsers. |
| `DOWNLOAD_TIMEOUT` | `60` | Network timeout in seconds for model downloads. |
| `MODELS_DIR` | `/models` | Where models are stored inside the container. |
| `LOG_LEVEL` | `INFO` | Python log level. |

## Voice activity detection

On long recordings with silence or music (videos, podcasts) Whisper sometimes makes up text or repeats the same sentence again and again. With `vad_filter=true` the audio first goes through [Silero VAD](https://github.com/snakers4/silero-vad), which finds the parts with speech, and Whisper transcribes only those. Pauses shorter than 2 seconds are kept, so Whisper still has enough context. Timestamps are still relative to the original file, so subtitles stay in sync. When the language is not given, it is detected from the first speech instead of the first 30 seconds of the file.

Send `vad_filter` with a request to turn it on or off, or set `VAD_FILTER=true` to turn it on for every request that doesn't send it. The VAD model is small, comes with the image and runs on CPU.

## Concurrency

Transcriptions run one at a time, other requests wait in a queue. Whisper already uses all CPU cores or the whole GPU, so running more of them in parallel would not make it faster. If you need more throughput, run more containers behind a load balancer.


# Docker Hub

https://hub.docker.com/r/matusstas/openai-whisper-microservice

| Tag | Description |
|-----|-------------|
| `latest`, `2.0.0` | CPU, runs anywhere (amd64 and arm64, so Apple Silicon too) |
| `latest-gpu`, `2.0.0-gpu` | NVIDIA GPU, amd64 only, needs NVIDIA driver 580 or newer |
| `1.0.0` | Old version, see [Upgrading from 1.x](#upgrading-from-1x) |

CPU:

```bash
docker run -d -p 80:80 -v whisper-models:/models matusstas/openai-whisper-microservice:latest
```

NVIDIA GPU:

```bash
docker run -d --gpus all -p 80:80 -v whisper-models:/models matusstas/openai-whisper-microservice:latest-gpu
```


# Endpoints

The API provides 15 endpoints, divided into 5 groups. Full request and response schemas are in the Swagger documentation at `/docs`.

## Model

<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /models-available</code></summary>

#### Description

Return a list of all available Whisper ASR models.

#### Response 200

```json
[
  "tiny.en",
  "tiny",
  "base.en",
  "base",
  "small.en",
  "small",
  "medium.en",
  "medium",
  "large-v1",
  "large-v2",
  "large-v3",
  "large",
  "large-v3-turbo",
  "turbo"
]
```
</details>


<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /models-downloading</code></summary>

#### Description

Return a list of all downloading Whisper ASR models.

#### Response 200

```json
[
  "tiny.en"
]
```
</details>


<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /models-downloaded</code></summary>

#### Description

Return a list of all downloaded Whisper ASR models. Models that share one file (`large` and `large-v3`, `turbo` and `large-v3-turbo`) are listed together.

#### Response 200

```json
[
  "tiny.en",
  "tiny"
]
```
</details>


<details>
  <summary><code><span style="color:green"><b>POST</b></span> /model</code></summary>

#### Description

Download a Whisper ASR model using background task. The file is checked against its SHA256 checksum before it is used.

#### Parameters

* `model_name`
    * required
    * string (query)
    * Name of the model

#### Response 201

```json
{
  "detail": "Model is being downloaded"
}
```

#### Response 400

```json
{
  "detail": "Invalid model"
}
```

#### Response 400

```json
{
  "detail": "Model is still downloading"
}
```

#### Response 409

```json
{
  "detail": "Model already exist"
}
```
</details>


<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /model/{model_name}</code></summary>

#### Description

Return information about a downloaded Whisper ASR model.

#### Parameters

* `model_name`
    * required
    * string (path)
    * Name of the model

#### Response 200

```json
{
  "name": "tiny",
  "file": "tiny.pt",
  "size_bytes": 75572083,
  "multilingual": true,
  "loaded": false
}
```

#### Response 400

```json
{
  "detail": "Model is still downloading"
}
```

#### Response 404

```json
{
  "detail": "Model not downloaded"
}
```

#### Response 404

```json
{
  "detail": "Model not found"
}
```
</details>


<details>
  <summary><code><span style="color:red"><b>DELETE</b></span> /model/{model_name}</code></summary>

#### Description

Delete a downloaded Whisper ASR model. Models that share one file are deleted together.

#### Parameters

* `model_name`
    * required
    * string (path)
    * Name of the model

#### Response 200

```json
{
  "detail": "Model was deleted"
}
```

#### Response 400

```json
{
  "detail": "Model is still downloading"
}
```

#### Response 404

```json
{
  "detail": "Model not downloaded"
}
```
</details>


<details>
  <summary><code><span style="color:green"><b>POST</b></span> /model/{model_name}/language</code></summary>

#### Description

Return all languages sorted by their probability. Only the first 30 seconds of the audio are used.

#### Parameters

* `model_name`
    * required
    * string (path)
    * Name of the model

#### Request body

* `file`
    * required
    * string ($binary)
    * Chosen audio file

#### Response 200

```json
{
  "en": 0.38421738147735596,
  "cy": 0.2614089846611023,
  "zh": 0.10288530588150024,
  "nn": 0.04161091521382332,
  "ko": 0.03617018833756447,
  ...
  "uz": 9.862478833611021e-9
}
```

#### Response 400

```json
{
  "detail": "Model not multilingual"
}
```

#### Response 400

```json
{
  "detail": "Could not decode audio file"
}
```

#### Response 404

```json
{
  "detail": "Model not downloaded"
}
```
</details>


<details>
  <summary><code><span style="color:green"><b>POST</b></span> /model/{model_name}/transcript</code></summary>

#### Description

Transcribe or translate audio with a Whisper ASR model. Any format that ffmpeg can read works, video files too.

#### Parameters

* `model_name`
    * required
    * string (path)
    * Name of the model

#### Request body

* `task`
    * required
    * string
    * Task: [`transcribe`, `translate`]

* `language_code`
    * optional
    * string
    * Language code: [`af`, `am`, `ar`, `as`, `az`, ..., `zh`]. When empty, the language is detected.

* `media_type`
    * required
    * string
    * Media type: [`application/json`, `text/plain`]. `application/json` returns the full Whisper result and ignores `format`.

* `format`
    * required
    * string
    * Output format: [`json`, `srt`, `tsv`, `txt`, `vtt`]

* `initial_prompt`
    * optional
    * string
    * Text that helps with spelling of names or specific vocabulary

* `vad_filter`
    * optional
    * boolean
    * Transcribe only parts with speech, see [Voice activity detection](#voice-activity-detection). Default is `VAD_FILTER`.

* `file`
    * required
    * string ($binary)
    * Chosen audio file

#### Response 200

```json
{
  "text": " I found that nothing in life is worthwhile unless you take risks. Nothing. Nelson Mandela said, there is no passion to be found playing small and settling for a life that's less than the one you're capable of living. Now I'm sure in your experiences in school and applying to college and...",
  "segments": [
    {
      "id": 0,
      "seek": 0,
      "start": 0,
      "end": 7,
      "text": " I found that nothing in life is worthwhile unless you take risks.",
      "tokens": [50363, 314, 1043, 326, 2147, 287, 1204, 318, 24769, 4556, 345, 1011, 7476, 13, 50713],
      "temperature": 0,
      "avg_logprob": -0.19224673257747166,
      "compression_ratio": 1.5508021390374331,
      "no_speech_prob": 0.013612011447548866
    },
    ...
  ],
  "language": "en"
}
```

#### Response 200 (`media_type=text/plain`, `format=srt`)

```
1
00:00:00,000 --> 00:00:07,000
I found that nothing in life is worthwhile unless you take risks.

2
00:00:07,000 --> 00:00:09,000
Nothing.
```

#### Response 400

```json
{
  "detail": "Model not multilingual, it only supports English transcription"
}
```

#### Response 400

```json
{
  "detail": "Could not decode audio file"
}
```

#### Response 404

```json
{
  "detail": "Model not downloaded"
}
```
</details>


## OpenAI compatible

These follow the [OpenAI audio API](https://platform.openai.com/docs/api-reference/audio), so existing OpenAI clients work without changes. Supported fields are `file`, `model`, `language`, `prompt`, `response_format` (`json`, `text`, `srt`, `verbose_json`, `vtt`), `temperature` and `timestamp_granularities[]` (`segment`, `word`). The model must be downloaded first.

There is one extra field, `vad_filter` (see [Voice activity detection](#voice-activity-detection)). With the OpenAI Python SDK send it as `extra_body={"vad_filter": True}`.

<details>
  <summary><code><span style="color:green"><b>POST</b></span> /v1/audio/transcriptions</code></summary>

#### Description

Transcribe audio into the input language.

```bash
curl http://localhost/v1/audio/transcriptions \
  -F model=whisper-1 \
  -F response_format=verbose_json \
  -F "timestamp_granularities[]=word" \
  -F file=@audio.mp3
```

#### Response 200 (`response_format=json`)

```json
{
  "text": "I found that nothing in life is worthwhile unless you take risks. Nothing."
}
```

#### Response 200 (`response_format=verbose_json`)

```json
{
  "task": "transcribe",
  "language": "english",
  "duration": 25.03,
  "text": "I found that nothing in life is worthwhile unless you take risks. Nothing.",
  "segments": [...],
  "words": [
    {"word": " I", "start": 0.0, "end": 0.96},
    {"word": " found", "start": 0.96, "end": 1.32},
    ...
  ]
}
```
</details>

<details>
  <summary><code><span style="color:green"><b>POST</b></span> /v1/audio/translations</code></summary>

#### Description

Translate audio into English. Same fields as transcriptions except `language` and `timestamp_granularities[]`.
</details>


## Language

<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /languages</code></summary>

#### Description

Return all available languages.

#### Response 200

```json
{
  "af": "afrikaans",
  "am": "amharic",
  "ar": "arabic",
  "as": "assamese",
  "az": "azerbaijani",
  ...
  "zh": "chinese"
}
```
</details>

<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /language/{language_code}</code></summary>

#### Description

Return an english language name.

#### Response 200

```json
"italian"
```

#### Response 404

```json
{
  "detail": "Language not found"
}
```
</details>

## Miscellaneous

<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /cuda</code></summary>

#### Description

Check whether a GPU with CUDA support is available on the current system. Return boolean value.

#### Response 200

```json
true
```
</details>

## Root

<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /</code></summary>

#### Description

Return message from container to check if it is running.

#### Response 200

```json
{
  "detail": "Whisper API is running"
}
```
</details>

<details>
  <summary><code><span style="color:blue"><b>GET</b></span> /health</code></summary>

#### Description

Health check for Docker, Kubernetes or a load balancer. It never needs an API key.

#### Response 200

```json
{
  "status": "ok"
}
```
</details>


# Data Persistence with Docker Volumes

Downloaded models are stored in the `models` volume mounted at `/models`, so they survive container restarts and rebuilds. There is no database anymore, the files in this folder are the only source of truth. A model is downloaded into a temporary file first and moved into place only after its SHA256 checksum matches, so an interrupted download never leaves a broken model behind.


# Upgrading from 1.x

Version 2.0.0 updates all dependencies and fixes the security alerts, but it has a few breaking changes:

* The container no longer runs as root. Models are stored in `/models` instead of `/root/.cache/whisper`. Docker Compose reuses the same `models` volume, so already downloaded models are kept, but the files are owned by root. Fix the permissions once:

  ```bash
  docker compose run --rm --no-deps --user root --entrypoint chown server -R 1000:1000 /models
  ```

* The `db` volume and TinyDB are gone. You can remove the old volume with `docker volume rm openai-whisper-microservice_db`.
* `GET /model/{model_name}` returns information about the model instead of trying to serialize the whole model.
* A model that is not downloaded returns `404 Model not downloaded`, a model that is still downloading returns `400 Model is still downloading`.
* `language_code` in `/model/{model_name}/transcript` is optional now. Values of `task`, `media_type`, `format` and `language_code` are validated and wrong values return `422`.
* The default image is CPU only and much smaller. Use `docker-compose.gpu.yml` for NVIDIA GPUs.


# Development

```bash
cd server
python3.13 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)"
pip install -r requirements-dev.txt

ruff check . && ruff format --check .
pytest

# run the API locally
uvicorn src.main:app --reload
```

You need `ffmpeg` installed. The default tests use a fake model and take a few seconds. `WHISPER_INTEGRATION=1 pytest` also downloads the `tiny` model and transcribes `audio.mp3`.
