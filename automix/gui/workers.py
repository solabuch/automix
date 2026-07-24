"""Фонові воркери (QThread): аналіз бібліотеки і рендер міксу без блокування UI."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..core import audio_io, engine, library
from ..core.presets import Preset
from ..core.track import Track

logger = logging.getLogger(__name__)


class FetchWorker(QThread):
    """Завантажує трек/плейлист з YouTube (анонімно) у теку downloads/."""

    progress = Signal(str)
    finished_ok = Signal(str)          # шлях до теки з завантаженим
    failed = Signal(str)

    def __init__(self, query: str, out_dir: Path) -> None:
        super().__init__()
        self.query = query
        self.out_dir = out_dir

    def run(self) -> None:
        try:
            from ..ingest import youtube

            files = youtube.download(self.query, self.out_dir,
                                     progress=lambda m: self.progress.emit(m))
            if not files:
                self.failed.emit("Нічого не завантажено")
                return
            self.finished_ok.emit(str(self.out_dir))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Помилка завантаження")
            self.failed.emit(str(exc))


class AnalyzeWorker(QThread):
    """Сканує теку і аналізує треки, шле прогрес у UI."""

    progress = Signal(int, int, str)   # done, total, title
    finished_ok = Signal(list)         # list[Track]
    failed = Signal(str)

    def __init__(self, folder: Path, use_cache: bool = True) -> None:
        super().__init__()
        self.folder = folder
        self.use_cache = use_cache

    def run(self) -> None:
        try:
            tracks = library.scan_folder(self.folder)
            if not tracks:
                self.failed.emit("Аудіофайли не знайдено")
                return

            def cb(done: int, total: int, track: Track) -> None:
                self.progress.emit(done, total, track.title)

            library.analyze_all(tracks, use_cache=self.use_cache, progress=cb)
            self.finished_ok.emit(tracks)
        except Exception as exc:  # noqa: BLE001 — показуємо будь-яку помилку в UI
            logger.exception("Помилка аналізу")
            self.failed.emit(str(exc))


class RenderWorker(QThread):
    """Рендерить мікс. За remix=True спершу перетворює кожен трек у хардстайл."""

    progress = Signal(str, float)      # message, frac 0..1
    finished_ok = Signal(str)          # шлях до файлу
    failed = Signal(str)

    def __init__(self, tracks: list[Track], preset: Preset, out_path: Path,
                 remix: bool = False) -> None:
        super().__init__()
        self.tracks = tracks
        self.preset = preset
        self.out_path = out_path
        self.remix = remix

    def run(self) -> None:
        try:
            tracks = self.tracks
            if self.remix:
                tracks = self._remix_tracks()

            def cb(msg: str, frac: float) -> None:
                self.progress.emit(msg, frac)

            master, sr = engine.render_mix(tracks, self.preset, progress=cb)
            out = audio_io.save_master(master, sr, self.out_path)
            self.finished_ok.emit(str(out))
        except Exception as exc:  # noqa: BLE001
            logger.exception("Помилка рендеру")
            self.failed.emit(str(exc))

    def _remix_tracks(self) -> list[Track]:
        """Реміксувати кожен трек у хардстайл-WAV і повернути нові (проаналізовані) треки."""
        from ..core.remix.hardstyle import RemixSettings, remix_to_file

        settings = RemixSettings.load()
        out_dir = self.out_path.parent / "_hardstyle"
        new_tracks: list[Track] = []
        total = len(self.tracks)
        for i, t in enumerate(self.tracks):
            base = i / max(1, total)

            def cb(msg: str, frac: float, base=base, title=t.title) -> None:
                self.progress.emit(f"Ремікс {title}: {msg}",
                                   (base + frac / total) * 0.6)

            path = remix_to_file(t, out_dir, settings, progress=cb)
            new_tracks.append(library.analyze_track(Track(path=path, title=path.stem)))
        return new_tracks
