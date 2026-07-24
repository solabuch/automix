"""Аудіо IO: декодування у numpy, ресемпл, запис wav, енкод mp3 через ffmpeg."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"

# Формати, які soundfile (libsndfile) читає напряму. Решту декодуємо через ffmpeg.
_NATIVE_EXTS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}
AUDIO_EXTS = _NATIVE_EXTS | {".mp3", ".m4a", ".aac", ".wma", ".opus"}


def decode(path: str | Path, sr: int | None = None, mono: bool = True) -> tuple[np.ndarray, int]:
    """Декодувати аудіофайл у float32.

    Повертає (samples, sr). Для mono — 1-D масив; для stereo — (n, 2).
    mp3/m4a та інші декодуються через ffmpeg у тимчасовий wav.
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext in _NATIVE_EXTS:
        data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    else:
        data, file_sr = _decode_ffmpeg(path)

    # (n, channels) -> mono/stereo за потреби
    if mono and data.shape[1] > 1:
        data = data.mean(axis=1)
    elif mono:
        data = data[:, 0]

    if sr is not None and sr != file_sr:
        data = resample(data, file_sr, sr)
        file_sr = sr

    return data.astype(np.float32, copy=False), file_sr


def _decode_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Декодувати будь-що через ffmpeg у тимчасовий wav, зчитати soundfile."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "decoded.wav"
        cmd = [FFMPEG, "-v", "error", "-y", "-i", str(path), str(wav)]
        subprocess.run(cmd, check=True, capture_output=True)
        data, file_sr = sf.read(str(wav), dtype="float32", always_2d=True)
    return data, file_sr


def resample(data: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Ресемпл через librosa (імпорт лінивий — важкий модуль)."""
    import librosa

    if data.ndim == 1:
        return librosa.resample(data, orig_sr=sr_from, target_sr=sr_to)
    channels = [
        librosa.resample(data[:, c], orig_sr=sr_from, target_sr=sr_to)
        for c in range(data.shape[1])
    ]
    return np.stack(channels, axis=1)


def write_wav(path: str | Path, data: np.ndarray, sr: int) -> None:
    """Записати float32-буфер у wav. data: 1-D (mono) або (n, 2) stereo."""
    sf.write(str(path), data, sr, subtype="FLOAT")


def encode_mp3(wav_path: str | Path, mp3_path: str | Path, bitrate: str = "320k") -> None:
    """Перекодувати wav → mp3 через ffmpeg."""
    cmd = [
        FFMPEG, "-v", "error", "-y",
        "-i", str(wav_path),
        "-codec:a", "libmp3lame", "-b:a", bitrate,
        str(mp3_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def save_master(data: np.ndarray, sr: int, out_path: str | Path) -> Path:
    """Зберегти майстер-буфер у файл. Формат за розширенням out_path.

    Для .mp3 спершу пишемо тимчасовий wav, потім ffmpeg-енкод.
    """
    out_path = Path(out_path)
    if out_path.suffix.lower() == ".mp3":
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "master.wav"
            write_wav(wav, data, sr)
            encode_mp3(wav, out_path)
    else:
        write_wav(out_path, data, sr)
    return out_path
