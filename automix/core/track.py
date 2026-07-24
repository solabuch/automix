"""Моделі даних: трек і результат його аналізу."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AnalysisResult:
    """Результат аудіо-аналізу одного треку.

    Час скрізь у секундах, відносно початку декодованого файлу.
    """

    duration: float                       # тривалість треку, с
    sr: int                               # частота дискретизації аналізу
    bpm: float                            # уточнений темп
    beat_times: list[float]               # позиції бітів, с
    beat_period: float                    # середній період біта, с (60 / bpm)
    downbeat_offset: int                  # індекс першого downbeat у beat_times (0..3)
    key: str                              # напр. "A minor"
    camelot: str                          # напр. "8A"
    energy_curve: list[float]             # RMS-крива, нормалізована 0..1
    energy_hop: float                     # крок між точками energy_curve, с
    energy_mean: float                    # середня енергія 0..1
    intro_end: float                      # кінець інтро (перша «повна» фраза), с
    outro_start: float                    # початок аутро, с
    drop_time: float | None               # позиція основного дропу, с (може бути None)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AnalysisResult":
        return cls(**d)


@dataclass
class Track:
    """Трек = файл + (опційно) його аналіз + користувацькі прапорці для сету."""

    path: Path
    title: str
    analysis: AnalysisResult | None = None
    include: bool = True                  # чи входить у мікс
    locked_position: int | None = None    # зафіксована позиція в сеті (для planner)

    file_hash: str = ""                   # ключ кешу

    @property
    def analyzed(self) -> bool:
        return self.analysis is not None

    @property
    def bpm(self) -> float | None:
        return self.analysis.bpm if self.analysis else None

    @property
    def camelot(self) -> str | None:
        return self.analysis.camelot if self.analysis else None
