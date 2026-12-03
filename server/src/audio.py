import os
import re
import shutil
import tempfile
from pathlib import PurePath

import numpy as np
import whisper
from fastapi import HTTPException, UploadFile


def load_audio(file: UploadFile) -> np.ndarray:
    """
    Decode an uploaded audio/video file to a 16 kHz mono waveform.

    ffmpeg reads from a real file instead of stdin, because some containers
    (for example m4a/mp4 with the index at the end) can not be decoded from a pipe.
    """
    suffix = PurePath(file.filename or "").suffix
    if not re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix):
        suffix = ""

    fd, path = tempfile.mkstemp(prefix="whisper-", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as tmp:
            file.file.seek(0)
            shutil.copyfileobj(file.file, tmp, 1024 * 1024)
        if os.path.getsize(path) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        try:
            return whisper.load_audio(path)
        except RuntimeError:
            raise HTTPException(status_code=400, detail="Could not decode audio file") from None
    finally:
        os.unlink(path)


def output_filename(upload_name: str | None, extension: str) -> str:
    """Safe file name for the Content-Disposition header."""
    stem = PurePath(upload_name or "").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")[:100]
    return f"{stem or 'transcript'}.{extension}"
