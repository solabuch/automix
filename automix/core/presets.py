"""Жанрові пресети: параметри зведення переходів (не нейронка — набір правил)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

PRESETS_DIR = Path(__file__).resolve().parent.parent / "presets"


@dataclass
class Preset:
    """Правила зведення для одного стилю."""

    name: str
    # Скільки бітів триває crossfade між треками.
    crossfade_beats: int = 32
    # Тип переходу: "blend" (плавний equal-power) або "cut_on_drop" (хард-кат на дропі).
    transition: str = "blend"
    # Обрізати вихідний трек по low-cut під час зведення (bass swap).
    bass_swap: bool = True
    # Частота зрізу high-pass для bass swap, Гц.
    bass_swap_hz: float = 150.0
    # Як обирати target BPM: "median" | "first" | фіксоване число.
    target_bpm: str | float = "median"
    # Максимально допустимий стретч (напр. 0.08 = ±8%), далі не тягнемо.
    max_stretch: float = 0.10
    # Форма кривої crossfade: "equal_power" | "linear".
    curve: str = "equal_power"

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "Preset":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(name=name, **filtered)


def load_preset(name: str) -> Preset:
    """Завантажити пресет за іменем (без розширення) з automix/presets/."""
    path = PRESETS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Пресет не знайдено: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    logger.debug("Завантажено пресет %s", name)
    return Preset.from_dict(name, data)


def available_presets() -> list[str]:
    """Список доступних пресетів (імена файлів без .yaml)."""
    if not PRESETS_DIR.exists():
        return []
    return sorted(p.stem for p in PRESETS_DIR.glob("*.yaml"))
