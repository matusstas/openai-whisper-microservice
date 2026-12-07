from pathlib import Path

import numpy as np
import whisper

from src.vad import speech_clips

AUDIO = Path(__file__).parents[2] / "audio.mp3"
RATE = whisper.audio.SAMPLE_RATE


def test_silence_has_no_speech():
    assert speech_clips(np.zeros(5 * RATE, dtype=np.float32)) == []


def test_finds_speech_after_silence():
    speech = whisper.load_audio(str(AUDIO))
    audio = np.concatenate([np.zeros(10 * RATE, dtype=np.float32), speech])

    clips = speech_clips(audio)

    assert clips
    assert 9 < clips[0][0] < 11
    assert clips[-1][1] <= len(audio) / RATE
    assert all(start < end for start, end in clips)
