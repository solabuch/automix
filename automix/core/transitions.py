"""DSP-хелпери для переходів: стретч, криві crossfade, фільтри, phrase-математика."""

from __future__ import annotations

import logging

import numpy as np
from scipy import signal

logger = logging.getLogger(__name__)


def time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    """Змінити темп без зміни висоти. rate>1 = швидше/коротше.

    audio: (n,) mono або (n, 2) stereo. Обробляємо поканально (phase-vocoder).
    """
    import librosa

    if abs(rate - 1.0) < 1e-3:
        return audio
    if audio.ndim == 1:
        return librosa.effects.time_stretch(np.ascontiguousarray(audio), rate=rate)
    channels = [
        librosa.effects.time_stretch(np.ascontiguousarray(audio[:, c]), rate=rate)
        for c in range(audio.shape[1])
    ]
    n = min(len(c) for c in channels)
    return np.stack([c[:n] for c in channels], axis=1)


def clamp_rate(bpm: float, target_bpm: float, max_stretch: float) -> float:
    """Коефіцієнт стретчу до target_bpm, обмежений ±max_stretch."""
    if bpm <= 0:
        return 1.0
    rate = target_bpm / bpm
    lo, hi = 1.0 - max_stretch, 1.0 + max_stretch
    return float(np.clip(rate, lo, hi))


def equal_power_fades(n: int, curve: str = "equal_power") -> tuple[np.ndarray, np.ndarray]:
    """Пара кривих (fade_out, fade_in) довжини n.

    equal_power тримає сталу гучність суми (cos/sin), linear — просте лінійне.
    """
    t = np.linspace(0.0, 1.0, n, endpoint=True)
    if curve == "linear":
        fade_in = t
        fade_out = 1.0 - t
    else:  # equal_power
        fade_in = np.sin(t * np.pi / 2.0)
        fade_out = np.cos(t * np.pi / 2.0)
    return fade_out.astype(np.float32), fade_in.astype(np.float32)


def highpass(audio: np.ndarray, sr: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Butterworth high-pass (для bass swap на вихідному треку)."""
    if cutoff_hz <= 0:
        return audio
    sos = signal.butter(order, cutoff_hz, btype="highpass", fs=sr, output="sos")
    if audio.ndim == 1:
        return signal.sosfilt(sos, audio).astype(np.float32)
    out = np.empty_like(audio)
    for c in range(audio.shape[1]):
        out[:, c] = signal.sosfilt(sos, audio[:, c])
    return out


def ramp_highpass(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    """Плавно завести high-pass: суміш сухого і фільтрованого по наростаючій.

    На початку сегмента звук чистий, до кінця — повністю зрізаний низ.
    """
    if cutoff_hz <= 0 or len(audio) == 0:
        return audio
    filtered = highpass(audio, sr, cutoff_hz)
    ramp = np.linspace(0.0, 1.0, len(audio), dtype=np.float32)
    if audio.ndim == 2:
        ramp = ramp[:, None]
    return (audio * (1.0 - ramp) + filtered * ramp).astype(np.float32)


def beats_to_samples(beats: float, bpm: float, sr: int) -> int:
    """Скільки семплів триває `beats` бітів при заданому BPM."""
    if bpm <= 0:
        return 0
    return int(round(beats * (60.0 / bpm) * sr))


CAMELOT_TOTAL = 12


def camelot_distance(a: str | None, b: str | None) -> int:
    """Гармонічна відстань між Camelot-кодами. 0 = ідеально, більше = гірше.

    Сусіди по колу (±1 та зміна літери на тому ж числі) = 1. Далі — за кроками кола.
    """
    if not a or not b:
        return 3
    try:
        na, la = int(a[:-1]), a[-1].upper()
        nb, lb = int(b[:-1]), b[-1].upper()
    except (ValueError, IndexError):
        return 3

    if a == b:
        return 0
    ring = min((na - nb) % CAMELOT_TOTAL, (nb - na) % CAMELOT_TOTAL)
    if na == nb and la != lb:      # relative major/minor
        return 1
    if ring == 1 and la == lb:     # сусід по колу, та сама літера
        return 1
    if ring == 0:
        return 1
    return 1 + ring
