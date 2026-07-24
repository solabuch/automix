"""Бібліотека треків: скан теки, аналіз із JSON-кешем на диску."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from . import audio_io
from .analyzer import analyze
from .track import AnalysisResult, Track

logger = logging.getLogger(__name__)

CACHE_DIRNAME = ".automix_cache"
CACHE_VERSION = 1


def scan_folder(folder: str | Path) -> list[Track]:
    """Знайти всі підтримувані аудіофайли у теці (нерекурсивно + 1 рівень)."""
    folder = Path(folder)
    tracks: list[Track] = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in audio_io.AUDIO_EXTS:
            if CACHE_DIRNAME in path.parts:
                continue
            tracks.append(Track(path=path, title=path.stem))
    logger.info("Знайдено %d треків у %s", len(tracks), folder)
    return tracks


def _file_hash(path: Path) -> str:
    """Швидкий хеш: розмір + перші/останні 64 КБ (повний хеш надто повільний)."""
    h = hashlib.sha1()
    size = path.stat().st_size
    h.update(str(size).encode())
    with path.open("rb") as f:
        h.update(f.read(65536))
        if size > 131072:
            f.seek(-65536, 2)
            h.update(f.read(65536))
    return h.hexdigest()[:16]


def _cache_path(track: Track) -> Path:
    cache_dir = track.path.parent / CACHE_DIRNAME
    return cache_dir / f"{track.path.stem}.{track.file_hash}.json"


def _load_cache(track: Track) -> AnalysisResult | None:
    cache_file = _cache_path(track)
    if not cache_file.exists():
        return None
    try:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        if payload.get("_version") != CACHE_VERSION:
            return None
        return AnalysisResult.from_dict(payload["analysis"])
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.warning("Кеш пошкоджено (%s): %s", cache_file, exc)
        return None


def _save_cache(track: Track) -> None:
    if track.analysis is None:
        return
    cache_file = _cache_path(track)
    cache_file.parent.mkdir(exist_ok=True)
    payload = {"_version": CACHE_VERSION, "analysis": track.analysis.to_dict()}
    cache_file.write_text(json.dumps(payload), encoding="utf-8")


def analyze_track(track: Track, use_cache: bool = True) -> Track:
    """Проаналізувати один трек (з кешем). Мутує і повертає той самий Track."""
    if not track.file_hash:
        track.file_hash = _file_hash(track.path)

    if use_cache:
        cached = _load_cache(track)
        if cached is not None:
            track.analysis = cached
            logger.debug("Кеш-хіт: %s", track.title)
            return track

    samples, sr = audio_io.decode(track.path, mono=True)
    track.analysis = analyze(samples, sr)
    if use_cache:
        _save_cache(track)
    logger.info("Проаналізовано %s: %.1f BPM, %s", track.title, track.analysis.bpm,
                track.analysis.camelot)
    return track


def analyze_all(
    tracks: Iterable[Track],
    use_cache: bool = True,
    progress: Callable[[int, int, Track], None] | None = None,
) -> list[Track]:
    """Проаналізувати список треків із опційним колбеком прогресу."""
    tracks = list(tracks)
    for i, track in enumerate(tracks):
        analyze_track(track, use_cache=use_cache)
        if progress:
            progress(i + 1, len(tracks), track)
    return tracks
