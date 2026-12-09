from dataclasses import replace

import whisper

from src.config import Settings


def test_root_and_health(client):
    assert client.get("/").json() == {"detail": "Whisper API is running"}
    assert client.get("/health").json() == {"status": "ok"}


def test_languages(client):
    languages = client.get("/languages").json()
    assert list(languages) == sorted(whisper.tokenizer.LANGUAGES)
    assert client.get("/language/sk").json() == "slovak"
    assert client.get("/language/xx").status_code == 404


def test_cuda(client):
    assert client.get("/cuda").json() in (True, False)


def test_model_lists(client, install):
    assert client.get("/models-available").json() == whisper.available_models()
    assert client.get("/models-downloaded").json() == []
    assert client.get("/models-downloading").json() == []

    install("tiny")
    assert client.get("/models-downloaded").json() == ["tiny"]


def test_aliases_share_one_file(client, install):
    install("large")
    downloaded = client.get("/models-downloaded").json()
    assert "large" in downloaded and "large-v3" in downloaded

    assert client.delete("/model/large-v3").status_code == 200
    assert client.get("/models-downloaded").json() == []


def test_download_model(client, install, monkeypatch):
    started = []
    monkeypatch.setattr("src.models.ModelManager.download", lambda self, name: started.append(name))

    assert client.post("/model", params={"model_name": "nope"}).status_code == 400

    response = client.post("/model", params={"model_name": "tiny"})
    assert response.status_code == 201
    assert started == ["tiny"]
    # the fake download never finishes, so the model stays in "downloading"
    assert client.get("/models-downloading").json() == ["tiny"]
    assert client.post("/model", params={"model_name": "tiny"}).status_code == 400
    assert client.get("/model/tiny").status_code == 400

    install("base")
    assert client.post("/model", params={"model_name": "base"}).status_code == 409


def test_get_and_delete_model(client, install):
    assert client.get("/model/unknown").status_code == 404
    assert client.get("/model/tiny").status_code == 404
    assert client.delete("/model/tiny").status_code == 404

    install("tiny")
    info = client.get("/model/tiny").json()
    assert info == {"name": "tiny", "file": "tiny.pt", "size_bytes": 10, "multilingual": True, "loaded": False}

    assert client.delete("/model/tiny").json() == {"detail": "Model was deleted"}
    assert client.get("/models-downloaded").json() == []


def test_detect_language(client, install, wav):
    files = {"file": ("a.wav", wav, "audio/wav")}
    assert client.post("/model/tiny/language", files=files).status_code == 404

    install("tiny")
    response = client.post("/model/tiny/language", files=files)
    assert response.status_code == 200
    assert list(response.json()) == ["en", "de", "sk"]

    install("tiny.en")
    assert client.post("/model/tiny.en/language", files=files).status_code == 400


def transcript_form(**overrides):
    data = {"task": "transcribe", "language_code": "en", "media_type": "application/json", "format": "json"}
    data.update(overrides)
    return data


def test_transcript_json(client, install, wav, fake_models):
    install("tiny")
    response = client.post("/model/tiny/transcript", data=transcript_form(), files={"file": ("a.wav", wav)})
    assert response.status_code == 200
    assert response.json()["text"] == " Hello world."
    assert fake_models["tiny"].calls[0]["language"] == "en"
    assert fake_models["tiny"].calls[0]["fp16"] is False


def test_transcript_language_is_optional(client, install, wav, fake_models):
    install("tiny")
    data = transcript_form()
    del data["language_code"]
    response = client.post("/model/tiny/transcript", data=data, files={"file": ("a.wav", wav)})
    assert response.status_code == 200
    assert fake_models["tiny"].calls[0]["language"] is None


def test_transcript_vad_filter(client, install, wav, fake_models, monkeypatch):
    monkeypatch.setattr("src.transcription.speech_clips", lambda audio: [(0.2, 0.9)])
    install("tiny")
    files = {"file": ("a.wav", wav)}

    client.post("/model/tiny/transcript", data=transcript_form(), files=files)
    assert "clip_timestamps" not in fake_models["tiny"].calls[0]

    response = client.post("/model/tiny/transcript", data=transcript_form(vad_filter="true"), files=files)
    assert response.status_code == 200
    assert fake_models["tiny"].calls[1]["clip_timestamps"] == [0.2, 0.9]


def test_transcript_empty_fields_count_as_not_sent(make_client, settings, install, wav, fake_models, monkeypatch):
    # Swagger UI sends optional fields as empty values when the user leaves them alone
    monkeypatch.setattr("src.transcription.speech_clips", lambda audio: [(0.2, 0.9)])
    install("tiny")
    files = {"file": ("a.wav", wav)}
    data = transcript_form(language_code="", initial_prompt="", vad_filter="")

    response = make_client(settings).post("/model/tiny/transcript", data=data, files=files)
    assert response.status_code == 200
    call = fake_models["tiny"].calls[0]
    assert call["language"] is None
    assert call["initial_prompt"] is None
    assert "clip_timestamps" not in call

    # an empty vad_filter falls back to VAD_FILTER (a new client loads a new fake model)
    response = make_client(replace(settings, vad_filter=True)).post("/model/tiny/transcript", data=data, files=files)
    assert response.status_code == 200
    assert fake_models["tiny"].calls[-1]["clip_timestamps"] == [0.2, 0.9]


def test_docs_leave_optional_fields_empty(client):
    # without a default Swagger UI fills in "af", "string" and true and sends them
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    optional = {
        "Body_transcribe_audio_model__model_name__transcript_post": ["language_code", "initial_prompt", "vad_filter"],
        "Body_create_transcription_v1_audio_transcriptions_post": ["language", "prompt", "vad_filter"],
        "Body_create_translation_v1_audio_translations_post": ["prompt", "vad_filter"],
    }
    for schema, fields in optional.items():
        for field in fields:
            assert schemas[schema]["properties"][field]["default"] == "", f"{schema}.{field}"
    transcriptions = schemas["Body_create_transcription_v1_audio_transcriptions_post"]["properties"]
    assert transcriptions["timestamp_granularities[]"]["default"] == []


def test_transcript_file_formats(client, install, wav):
    install("tiny")
    expected = {
        "txt": "Hello world.\n",
        "srt": "1\n00:00:00,000 --> 00:00:01,000\nHello world.\n\n",
        "vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\nHello world.\n\n",
        "tsv": "start\tend\ttext\n0\t1000\tHello world.\n",
    }
    for fmt, body in expected.items():
        response = client.post(
            "/model/tiny/transcript",
            data=transcript_form(media_type="text/plain", format=fmt),
            files={"file": ("my talk.wav", wav)},
        )
        assert response.status_code == 200, fmt
        assert response.text == body
        assert response.headers["content-disposition"] == f'attachment; filename="my_talk.{fmt}"'


def test_transcript_rejects_unknown_values(client, install, wav):
    install("tiny")
    # format used to go into eval(), it must be one of the listed values now
    bad = [
        {"format": "TXT('.').write_result(result, file=file_out);__import__('os').system('id');whisper.utils.WriteTXT"},
        {"task": "summarize"},
        {"language_code": "xx"},
        {"media_type": "text/html"},
    ]
    for override in bad:
        response = client.post(
            "/model/tiny/transcript", data=transcript_form(**override), files={"file": ("a.wav", wav)}
        )
        assert response.status_code == 422, override


def test_english_only_model(client, install, wav):
    install("tiny.en")
    files = {"file": ("a.wav", wav)}
    assert client.post("/model/tiny.en/transcript", data=transcript_form(), files=files).status_code == 200
    for override in ({"task": "translate"}, {"language_code": "de"}):
        response = client.post("/model/tiny.en/transcript", data=transcript_form(**override), files=files)
        assert response.status_code == 400


def test_bad_audio(client, install):
    install("tiny")
    response = client.post("/model/tiny/transcript", data=transcript_form(), files={"file": ("a.wav", b"not audio")})
    assert response.status_code == 400
    assert response.json() == {"detail": "Could not decode audio file"}

    response = client.post("/model/tiny/transcript", data=transcript_form(), files={"file": ("a.wav", b"")})
    assert response.status_code == 400


def test_upload_limit(client, install):
    install("tiny")
    big = b"0" * (3 * 1024 * 1024)
    response = client.post("/model/tiny/transcript", data=transcript_form(), files={"file": ("a.wav", big)})
    assert response.status_code == 413


def test_api_key(make_client, tmp_path):
    client = make_client(Settings(models_dir=tmp_path, device="cpu", default_model="tiny", api_key="secret"))

    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/languages").status_code == 401
    assert client.get("/languages", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/languages", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/languages", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.post("/v1/audio/transcriptions").status_code == 401


def test_model_cache_evicts_least_recently_used(make_client, tmp_path, install, wav, fake_models):
    client = make_client(Settings(models_dir=tmp_path / "models", device="cpu", default_model="tiny"))
    install("tiny")
    install("base")
    files = {"file": ("a.wav", wav)}

    client.post("/model/tiny/transcript", data=transcript_form(), files=files)
    assert client.get("/model/tiny").json()["loaded"] is True

    client.post("/model/base/transcript", data=transcript_form(), files=files)
    assert client.get("/model/base").json()["loaded"] is True
    assert client.get("/model/tiny").json()["loaded"] is False
