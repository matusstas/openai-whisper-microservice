"""
Voice activity detection with Silero VAD.

Whisper tends to hallucinate or repeat itself on long stretches of silence or
music. With VAD only the parts with speech are given to Whisper, through its
`clip_timestamps` option, so timestamps stay relative to the original audio.
"""

import threading
import warnings

import numpy as np
import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from whisper.audio import SAMPLE_RATE

# Same defaults as faster-whisper: speech separated by less than 2 seconds of
# silence stays in one clip so Whisper gets enough context, and every clip is
# padded a little so the first and last words are not cut off.
MIN_SILENCE_DURATION_MS = 2000
SPEECH_PAD_MS = 400

_lock = threading.Lock()
_model = None


def speech_clips(audio: np.ndarray) -> list[tuple[float, float]]:
    """Return (start, end) in seconds of every part of the audio with speech."""
    global _model
    # The model keeps state between calls, so it can not run in parallel
    with _lock:
        if _model is None:
            # Small model (~2 MB) included in the silero-vad package, runs on CPU.
            # silero-vad loads it with torch.jit.load, which warns that it is deprecated.
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning, module="torch.jit")
                _model = load_silero_vad()
        chunks = get_speech_timestamps(
            torch.from_numpy(audio),
            _model,
            sampling_rate=SAMPLE_RATE,
            min_silence_duration_ms=MIN_SILENCE_DURATION_MS,
            speech_pad_ms=SPEECH_PAD_MS,
        )
    return [(chunk["start"] / SAMPLE_RATE, chunk["end"] / SAMPLE_RATE) for chunk in chunks]
