"""Планувальник сету: авто-порядок за BPM/гармонією/енергією + ручні locks."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .track import Track
from .transitions import camelot_distance

logger = logging.getLogger(__name__)


@dataclass
class PlannerWeights:
    """Ваги вартості переходу між сусідніми треками."""

    bpm: float = 1.0        # штраф за різницю темпу (частка від BPM)
    key: float = 0.5        # штраф за гармонічну відстань (Camelot)
    energy: float = 0.7     # штраф за падіння енергії (заохочуємо підйом)


def _transition_cost(a: Track, b: Track, w: PlannerWeights) -> float:
    """Вартість переходу a→b. Менше = краще."""
    aa, ab = a.analysis, b.analysis
    if aa is None or ab is None:
        return 1e6

    bpm_pen = abs(aa.bpm - ab.bpm) / max(1.0, aa.bpm)
    key_pen = camelot_distance(aa.camelot, ab.camelot) / 6.0
    # Заохочуємо не падати в енергії (дуга вгору), падіння штрафуємо.
    energy_pen = max(0.0, aa.energy_mean - ab.energy_mean)

    return w.bpm * bpm_pen + w.key * key_pen + w.energy * energy_pen


def plan_order(tracks: list[Track], weights: PlannerWeights | None = None) -> list[Track]:
    """Побудувати порядок сету.

    Треки з `locked_position` займають свої слоти; решта заповнюють порожні
    зліва направо жадібно — мінімізуючи вартість переходу від попереднього.
    Порядок вхідного списку не мутуємо.
    """
    weights = weights or PlannerWeights()
    included = [t for t in tracks if t.include]
    n = len(included)
    if n <= 1:
        return list(included)

    slots: list[Track | None] = [None] * n
    remaining: list[Track] = []

    # Розкладаємо зафіксовані.
    for t in included:
        pos = t.locked_position
        if pos is not None and 0 <= pos < n and slots[pos] is None:
            slots[pos] = t
        else:
            remaining.append(t)

    # Стартова точка, якщо слот 0 вільний: трек із найнижчою енергією (плавний старт).
    def energy(t: Track) -> float:
        return t.analysis.energy_mean if t.analysis else 0.0

    for i in range(n):
        if slots[i] is not None:
            continue
        prev = slots[i - 1] if i > 0 else None
        if prev is None:
            pick = min(remaining, key=energy)
        else:
            pick = min(remaining, key=lambda c: _transition_cost(prev, c, weights))
        slots[i] = pick
        remaining.remove(pick)

    order = [t for t in slots if t is not None]
    logger.info("Порядок сету: %s", " → ".join(t.title for t in order))
    return order
