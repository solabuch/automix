"""Пайплайн «трек → хардстайл»: stem-розділення + процедурний хардстайл-двигун."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .. import audio_io, engine, transitions
from ..track import Track
from . import stems, synth

logger = logging.getLogger(__name__)

RENDER_SR = 44100
ProgressCb = Callable[[str, float], None]
_PRESETS_DIR = Path(__file__).resolve().parents[2] / "presets"


@dataclass
class RemixSettings:
    """Параметри хардстайл-реміксу (з presets/hardstyle_remix.yaml)."""

    target_bpm: float = 150.0
    keep_stems: list[str] = field(default_factory=lambda: ["vocals", "other"])
    bed_level: float = 0.7            # гучність мелодичного ложа
    kick_level: float = 1.0
    kick_drive: float = 8.0
    kick_decay: float = 14.0
    bass_level: float = 0.6
    bass_cutoff: float = 900.0
    pump_depth: float = 0.7           # глибина sidechain-пампу
    master_drive: float = 1.5         # bus-сатурація для «стіни звуку»

    @classmethod
    def load(cls, name: str = "hardstyle_remix") -> "RemixSettings":
        path = _PRESETS_DIR / f"{name}.yaml"
        if not path.exists():
            return cls()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def _bass_octave(key: str) -> int:
    """Октава кореня, щоб фундаментал кіка лежав у зручному басовому діапазоні (~40-95 Гц)."""
    for octv in (1, 2, 0, 3):
        f = synth.key_root_hz(key, octv)
        if 40.0 <= f < 95.0:
            return octv
    return 1


def _stereo(mono: np.ndarray) -> np.ndarray:
    return np.stack([mono, mono], axis=1)


def _add_at(bus: np.ndarray, seg: np.ndarray, start: int) -> None:
    """Додати моно-сегмент seg у моно-шину bus з позиції start (з обрізанням по краю)."""
    if start >= len(bus) or start < 0:
        return
    end = min(len(bus), start + len(seg))
    bus[start:end] += seg[: end - start]


def remix_track(track: Track, settings: RemixSettings | None = None,
                sr: int = RENDER_SR, progress: ProgressCb | None = None) -> tuple[np.ndarray, int]:
    """Перетворити трек у хардстайл-версію. Повертає (стерео (n,2), sr)."""
    if track.analysis is None:
        raise ValueError(f"Трек не проаналізовано: {track.title}")
    settings = settings or RemixSettings()
    a = track.analysis

    if progress:
        progress("Stem-розділення (Demucs)", 0.1)
    if not track.file_hash:
        from ..library import _file_hash
        track.file_hash = _file_hash(track.path)
    parts = stems.separate(track.path, track.file_hash, sr=sr)

    # Мелодичне ложе = обрані стеми (за замовч. vocals+other; drums/bass викидаємо).
    bed = np.zeros_like(parts["vocals"])
    for name in settings.keep_stems:
        if name in parts:
            bed += parts[name]

    # Розтягнути ложе до цільового BPM.
    if progress:
        progress("Розтяг до цільового BPM", 0.5)
    rate = settings.target_bpm / a.bpm if a.bpm > 0 else 1.0
    bed = transitions.time_stretch(bed, rate)
    n = len(bed)

    beat_samples = int(round(60.0 / settings.target_bpm * sr))
    octave = _bass_octave(a.key)
    root_hz = synth.key_root_hz(a.key, octave)

    # Перший кік вирівнюємо на (розтягнутий) downbeat ложа.
    origin = 0.0
    if a.beat_times and a.downbeat_offset < len(a.beat_times):
        origin = a.beat_times[a.downbeat_offset] / rate
    first_kick = int(origin * sr) % beat_samples

    if progress:
        progress("Генерація кіка і reverse-bass", 0.7)
    kick = synth.hardstyle_kick(root_hz, sr, drive=settings.kick_drive,
                                decay=settings.kick_decay)
    bass = synth.reverse_bass(root_hz * 2, sr, length_s=60.0 / settings.target_bpm * 0.75,
                              cutoff_hz=settings.bass_cutoff)

    kick_bus = np.zeros(n, dtype=np.float32)
    bass_bus = np.zeros(n, dtype=np.float32)
    for kpos in range(first_kick, n, beat_samples):
        _add_at(kick_bus, kick, kpos)
        _add_at(bass_bus, bass, kpos - len(bass))   # reverse-bass наростає В кік

    # Sidechain-памп на ложе+бас (кік не чіпаємо — він «продавлює»).
    if progress:
        progress("Зведення (памп + сатурація)", 0.9)
    env = synth.sidechain_env(n, beat_samples, depth=settings.pump_depth)

    bed_m = bed * (settings.bed_level * env[:, None])
    bass_st = _stereo(bass_bus * (settings.bass_level * env))
    kick_st = _stereo(kick_bus * settings.kick_level)

    master = bed_m + bass_st + kick_st
    master = np.tanh(master * settings.master_drive)   # bus-сатурація = «хард»
    master = engine.normalize(master)

    if progress:
        progress("Готово", 1.0)
    return master.astype(np.float32), sr


def remix_to_file(track: Track, out_dir: str | Path, settings: RemixSettings | None = None,
                  progress: ProgressCb | None = None) -> Path:
    """Реміксувати трек і зберегти WAV у out_dir. Повертає шлях до файлу."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    master, sr = remix_track(track, settings, progress=progress)
    out = out_dir / f"{track.title}_hardstyle.wav"
    audio_io.write_wav(out, master, sr)
    logger.info("Хардстайл-версія: %s (%.1f с)", out, len(master) / sr)
    return out
