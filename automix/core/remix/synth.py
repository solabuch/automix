"""Процедурний синтез хардстайл-звуку (numpy), затюнений у тональність треку.

Три складові хардстайлу:
- `hardstyle_kick` — характерний кік: транзієнт + пітч-дауновий тон-хвіст із дисторшном,
  фундаментал якого = корінь тональності треку.
- `reverse_bass` — reverse-bass на офбітах (наростає в наступний кік).
- `sidechain_env` — крива пампу (усе «дихає» під кік).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

# Ноти → півтони від C. Для парсингу тональності з analyzer.
_PITCH_CLASSES = {
    "C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6,
    "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11,
}


def key_root_hz(key: str, octave: int = 1) -> float:
    """Частота кореня тональності у заданій (низькій) октаві.

    key напр. "A minor" → корінь A. octave=1 → A1 ≈ 55 Гц (бас-регістр для кіка).
    """
    root = key.split()[0] if key else "A"
    semitone = _PITCH_CLASSES.get(root, 9)  # дефолт A
    midi = 12 * (octave + 1) + semitone      # MIDI: C-1 = 0
    return 440.0 * 2 ** ((midi - 69) / 12.0)


def hardstyle_kick(root_hz: float, sr: int = 44100, length_s: float = 0.45,
                   drive: float = 8.0, decay: float = 14.0,
                   punch: float = 0.012) -> np.ndarray:
    """Синтез хардстайл-кіка, тон-хвіст затюнений на root_hz.

    drive — сила дисторшну («твердість»), decay — швидкість згасання хвоста,
    punch — довжина початкового транзієнта, с.
    """
    n = int(length_s * sr)
    t = np.arange(n) / sr

    # Пітч-огинаюча: короткий «клац» зверху, за ~6 мс швидко осідає до кореня,
    # щоб основна (гучна) частина хвоста звучала саме на корені тональності.
    pitch = root_hz * (1.0 + 3.0 * np.exp(-t / 0.006))
    phase = 2 * np.pi * np.cumsum(pitch) / sr
    tone = np.sin(phase)

    amp = np.exp(-t * decay)                 # різка атака + експон. згасання
    body = tone * amp
    body = np.tanh(body * drive)             # дисторшн додає гармонік = «хард»
    body *= amp                              # повертаємо форму згасання після сатурації

    # Початковий клік-транзієнт (шумовий сплеск).
    click_len = max(1, int(punch * sr))
    rng = np.random.default_rng(42)
    click = rng.standard_normal(click_len) * np.exp(-np.arange(click_len) / sr * 400)
    body[:click_len] += 0.5 * click

    peak = np.max(np.abs(body))
    if peak > 0:
        body /= peak
    return body.astype(np.float32)


def reverse_bass(root_hz: float, sr: int = 44100, length_s: float = 0.2,
                 drive: float = 4.0, cutoff_hz: float = 900.0) -> np.ndarray:
    """Reverse-bass на root_hz: сатурований saw із наростаючою (reverse) огинаючою."""
    n = int(length_s * sr)
    t = np.arange(n) / sr

    saw = 2.0 * ((root_hz * t) % 1.0) - 1.0   # пилка на корені
    saw = np.tanh(saw * drive)

    env = np.linspace(0.0, 1.0, n) ** 2       # наростання (swell у наступний кік)
    sig = saw * env

    sos = signal.butter(4, cutoff_hz, btype="low", fs=sr, output="sos")
    sig = signal.sosfilt(sos, sig)

    peak = np.max(np.abs(sig))
    if peak > 0:
        sig /= peak
    return sig.astype(np.float32)


def sidechain_env(n: int, beat_samples: int, depth: float = 0.7,
                  release_frac: float = 0.6) -> np.ndarray:
    """Крива пампу довжини n: провал до (1-depth) на кожному біті, реліз до 1.

    depth=0.7 → на біті гучність падає до 30%, потім відновлюється за release_frac біта.
    """
    env = np.ones(n, dtype=np.float32)
    if beat_samples <= 0:
        return env
    rel = max(1, int(beat_samples * release_frac))
    # Форма релізу: від (1-depth) експоненційно вгору до ~1.
    shape = (1.0 - depth) + depth * (1.0 - np.exp(-np.arange(rel) / (rel / 4.0)))

    for start in range(0, n, beat_samples):
        seg = shape[: min(rel, n - start)]
        env[start:start + len(seg)] = seg
    return env
