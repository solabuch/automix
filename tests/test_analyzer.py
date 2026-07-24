"""Тест аналізатора на синтетичному click-треку відомого BPM."""

import numpy as np

from automix.core import analyzer


def _kick(sr: int, dur: float = 0.18) -> np.ndarray:
    """Kick-подібний удар: затухаюча синусоїда з пітч-огинаючою."""
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    freq = 150 * np.exp(-t * 30) + 45
    env = np.exp(-t * 12)
    return (np.sin(2 * np.pi * np.cumsum(freq) / sr) * env).astype(np.float32)


def _click_track(bpm: float, seconds: float, sr: int = 22050) -> np.ndarray:
    """Kick на кожен біт при заданому BPM (реалістичніше за чисті клацання)."""
    n = int(seconds * sr)
    y = np.zeros(n, dtype=np.float32)
    period = 60.0 / bpm
    k = _kick(sr)
    t = 0.0
    while t < seconds:
        i = int(t * sr)
        seg = k[: min(len(k), n - i)]
        y[i:i + len(seg)] += seg
        t += period
    return y / (np.max(np.abs(y)) or 1.0) * 0.9


def test_bpm_detection_close():
    y = _click_track(150, 16)
    res = analyzer.analyze(y, 22050)
    # Детект може дати кратне; звіряємо приведений до діапазону темп.
    assert abs(res.bpm - 150) < 6, f"очікували ~150, отримали {res.bpm}"


def test_beat_grid_present():
    y = _click_track(128, 16)
    res = analyzer.analyze(y, 22050)
    assert len(res.beat_times) > 10
    assert res.beat_period > 0
    assert 0 <= res.downbeat_offset < 4


def test_energy_curve_normalized():
    y = _click_track(140, 12)
    res = analyzer.analyze(y, 22050)
    assert len(res.energy_curve) > 0
    assert max(res.energy_curve) <= 1.0 + 1e-6
    assert 0.0 <= res.energy_mean <= 1.0
