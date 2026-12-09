from dataclasses import replace


def test_transcription_json(client, install, wav):
    install("tiny")
    response = client.post("/v1/audio/transcriptions", data={"model": "tiny"}, files={"file": ("a.wav", wav)})
    assert response.status_code == 200
    assert response.json() == {"text": "Hello world."}


def test_whisper_1_uses_default_model(client, install, wav, fake_models):
    install("tiny")
    response = client.post("/v1/audio/transcriptions", data={"model": "whisper-1"}, files={"file": ("a.wav", wav)})
    assert response.status_code == 200
    assert list(fake_models) == ["tiny"]


def test_transcription_text_formats(client, install, wav):
    install("tiny")
    for fmt, body in {
        "text": "Hello world.",
        "srt": "1\n00:00:00,000 --> 00:00:01,000\nHello world.\n\n",
        "vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\nHello world.\n\n",
    }.items():
        response = client.post(
            "/v1/audio/transcriptions",
            data={"model": "tiny", "response_format": fmt},
            files={"file": ("a.wav", wav)},
        )
        assert response.status_code == 200
        assert response.text == body
        assert response.headers["content-type"].startswith("text/plain")


def test_transcription_verbose_json(client, install, wav, fake_models):
    install("tiny")
    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "tiny",
            "response_format": "verbose_json",
            "language": "sk",
            "temperature": "0.3",
            "prompt": "Bratislava",
            "timestamp_granularities[]": ["word", "segment"],
        },
        files={"file": ("a.wav", wav)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["task"] == "transcribe"
    assert body["language"] == "slovak"
    assert body["duration"] == 1.0
    assert body["text"] == "Hello world."
    assert body["words"] == [
        {"word": " Hello", "start": 0.0, "end": 0.5},
        {"word": " world.", "start": 0.5, "end": 1.0},
    ]
    assert "words" not in body["segments"][0]

    call = fake_models["tiny"].calls[0]
    assert call["temperature"] == 0.3
    assert call["initial_prompt"] == "Bratislava"
    assert call["word_timestamps"] is True


def test_verbose_json_without_words(client, install, wav, fake_models):
    install("tiny")
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "tiny", "response_format": "verbose_json"},
        files={"file": ("a.wav", wav)},
    )
    body = response.json()
    assert "words" not in body
    assert len(body["segments"]) == 1
    assert fake_models["tiny"].calls[0]["word_timestamps"] is False
    assert fake_models["tiny"].calls[0]["temperature"] == (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def test_translation(client, install, wav, fake_models):
    install("tiny")
    response = client.post(
        "/v1/audio/translations",
        data={"model": "tiny", "response_format": "verbose_json"},
        files={"file": ("a.wav", wav)},
    )
    assert response.status_code == 200
    assert response.json()["task"] == "translate"
    assert response.json()["language"] == "english"
    assert fake_models["tiny"].calls[0]["task"] == "translate"


def test_errors(client, install, wav):
    files = {"file": ("a.wav", wav)}
    assert client.post("/v1/audio/transcriptions", data={"model": "gpt-4o"}, files=files).status_code == 404
    assert client.post("/v1/audio/transcriptions", data={"model": "tiny"}, files=files).status_code == 404

    install("tiny")
    for data in (
        {"model": "tiny", "response_format": "xml"},
        {"model": "tiny", "temperature": "2"},
        {"model": "tiny", "language": "xx"},
    ):
        assert client.post("/v1/audio/transcriptions", data=data, files=files).status_code == 422, data


def test_vad_filter(client, install, wav, fake_models, monkeypatch):
    monkeypatch.setattr("src.transcription.speech_clips", lambda audio: [(0.2, 0.5), (0.6, 0.9)])
    install("tiny")
    files = {"file": ("a.wav", wav)}

    client.post("/v1/audio/transcriptions", data={"model": "tiny"}, files=files)
    assert "clip_timestamps" not in fake_models["tiny"].calls[0]

    response = client.post("/v1/audio/transcriptions", data={"model": "tiny", "vad_filter": "true"}, files=files)
    assert response.json() == {"text": "Hello world."}
    call = fake_models["tiny"].calls[1]
    assert call["clip_timestamps"] == [0.2, 0.5, 0.6, 0.9]
    # detected from the first speech, the fake model always says "en"
    assert call["language"] == "en"

    client.post("/v1/audio/translations", data={"model": "tiny", "vad_filter": "true"}, files=files)
    assert fake_models["tiny"].calls[2]["clip_timestamps"] == [0.2, 0.5, 0.6, 0.9]


def test_vad_filter_default_from_settings(make_client, settings, install, wav, fake_models, monkeypatch):
    monkeypatch.setattr("src.transcription.speech_clips", lambda audio: [(0.2, 0.9)])
    client = make_client(replace(settings, vad_filter=True))
    install("tiny")
    files = {"file": ("a.wav", wav)}

    client.post("/v1/audio/transcriptions", data={"model": "tiny", "language": "sk"}, files=files)
    assert fake_models["tiny"].calls[0]["clip_timestamps"] == [0.2, 0.9]
    assert fake_models["tiny"].calls[0]["language"] == "sk"

    client.post("/v1/audio/transcriptions", data={"model": "tiny", "vad_filter": "false"}, files=files)
    assert "clip_timestamps" not in fake_models["tiny"].calls[1]


def test_vad_filter_without_speech(client, install, wav, fake_models, monkeypatch):
    monkeypatch.setattr("src.transcription.speech_clips", lambda audio: [])
    install("tiny")
    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "tiny", "response_format": "verbose_json", "vad_filter": "true"},
        files={"file": ("a.wav", wav)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == ""
    assert body["segments"] == []
    assert body["language"] == "english"
    assert fake_models["tiny"].calls == []


def test_vad_clips_end_inside_audio(client, install, wav, fake_models, monkeypatch):
    # Whisper never finishes when a clip ends after the last frame of audio
    monkeypatch.setattr("src.transcription.speech_clips", lambda audio: [(0.2, 0.5), (0.996, 5.0)])
    install("tiny")
    files = {"file": ("a.wav", wav)}
    client.post("/v1/audio/transcriptions", data={"model": "tiny", "vad_filter": "true"}, files=files)
    assert fake_models["tiny"].calls[0]["clip_timestamps"] == [0.2, 0.5]


def test_empty_fields_count_as_not_sent(client, install, wav, fake_models):
    # Swagger UI sends optional fields as empty values when the user leaves them alone
    install("tiny")
    data = {
        "model": "tiny",
        "language": "",
        "prompt": "",
        "vad_filter": "",
        "timestamp_granularities[]": "",
        "response_format": "verbose_json",
    }
    response = client.post("/v1/audio/transcriptions", data=data, files={"file": ("a.wav", wav)})
    assert response.status_code == 200
    body = response.json()
    assert "segments" in body
    assert "words" not in body
    call = fake_models["tiny"].calls[0]
    assert call["language"] is None
    assert call["initial_prompt"] is None
    assert "clip_timestamps" not in call
