"""Stem-розділення через Demucs (htdemucs) з кешем на диску.

Розділення дороге (на CPU — хвилини/трек), тому результат кешуємо у
`.automix_cache/stems/<hash>/*.wav`. Модель htdemucs качається один раз при першому виклику.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .. import audio_io

logger = logging.getLogger(__name__)

STEM_NAMES = ("drums", "bass", "other", "vocals")
_CACHE_SUBDIR = ".automix_cache/stems"

_separator = None  # ліниво створюваний singleton (модель важка)


def _get_separator():
    global _separator
    if _separator is None:
        from demucs.api import Separator
        logger.info("Ініціалізація Demucs (htdemucs)… перший раз качає модель")
        _separator = Separator(model="htdemucs")
    return _separator


def _cache_dir(source: Path, file_hash: str) -> Path:
    return source.parent / _CACHE_SUBDIR / file_hash


def _load_cached(cache_dir: Path) -> dict[str, np.ndarray] | None:
    if not cache_dir.exists():
        return None
    stems: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        wav = cache_dir / f"{name}.wav"
        if not wav.exists():
            return None
        data, _ = audio_io.decode(wav, mono=False)
        stems[name] = data
    logger.debug("Стеми з кешу: %s", cache_dir)
    return stems


def separate(source: str | Path, file_hash: str, sr: int = 44100,
             use_cache: bool = True) -> dict[str, np.ndarray]:
    """Розділити трек на стеми {drums,bass,other,vocals}.

    Кожен стем — стерео (n, 2) float32 на частоті sr. Результат кешується.
    """
    source = Path(source)
    cache_dir = _cache_dir(source, file_hash)

    if use_cache:
        cached = _load_cached(cache_dir)
        if cached is not None:
            return cached

    sep = _get_separator()
    logger.info("Demucs розділяє %s…", source.name)
    _, separated = sep.separate_audio_file(str(source))

    stems: dict[str, np.ndarray] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, tensor in separated.items():
        arr = tensor.cpu().numpy().T          # (channels, n) → (n, channels)
        model_sr = sep.samplerate
        if model_sr != sr:
            arr = audio_io.resample(arr, model_sr, sr)
        arr = arr.astype(np.float32)
        stems[name] = arr
        if use_cache:
            audio_io.write_wav(cache_dir / f"{name}.wav", arr, sr)

    return stems
