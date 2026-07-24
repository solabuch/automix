"""Аудіо-аналіз треку: BPM, beat grid, тональність (Camelot), енергія, дроп."""

from __future__ import annotations

import logging

import numpy as np

from .track import AnalysisResult

logger = logging.getLogger(__name__)

ANALYSIS_SR = 22050          # достатньо для темпо/тональності, вдвічі швидше за 44.1к
BEATS_PER_BAR = 4            # припускаємо 4/4
BEATS_PER_PHRASE = 16        # фраза = 4 такти

# Профілі Krumhansl-Schmuckler для major/minor (кореляція з chroma).
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

_PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Camelot wheel: (pitch_class, is_minor) -> код. Мінор = "A", мажор = "B".
_CAMELOT_MINOR = {  # natural minor -> Camelot A
    "A": "8A", "A#": "3A", "B": "10A", "C": "5A", "C#": "12A", "D": "7A",
    "D#": "2A", "E": "9A", "F": "4A", "F#": "11A", "G": "6A", "G#": "1A",
}
_CAMELOT_MAJOR = {  # major -> Camelot B
    "B": "1B", "C": "8B", "C#": "3B", "D": "10B", "D#": "5B", "E": "12B",
    "F": "7B", "F#": "2B", "G": "9B", "G#": "4B", "A": "11B", "A#": "6B",
}


def analyze(samples: np.ndarray, sr: int) -> AnalysisResult:
    """Проаналізувати mono-буфер. sr має дорівнювати частоті семплів.

    Виклик передбачає, що samples вже декодовано у mono float32.
    """
    import librosa

    if sr != ANALYSIS_SR:
        samples = librosa.resample(samples, orig_sr=sr, target_sr=ANALYSIS_SR)
        sr = ANALYSIS_SR

    duration = len(samples) / sr

    bpm, beat_times = _detect_tempo(samples, sr)
    beat_period = 60.0 / bpm if bpm > 0 else 0.5

    energy_curve, energy_hop = _energy_curve(samples, sr)
    energy_mean = float(np.mean(energy_curve)) if len(energy_curve) else 0.0

    downbeat_offset = _estimate_downbeat(samples, sr, beat_times)
    key, camelot = _detect_key(samples, sr)

    intro_end, outro_start = _intro_outro(
        energy_curve, energy_hop, beat_times, downbeat_offset, beat_period, duration
    )
    drop_time = _detect_drop(energy_curve, energy_hop, beat_times, downbeat_offset, beat_period)

    return AnalysisResult(
        duration=float(duration),
        sr=sr,
        bpm=float(bpm),
        beat_times=[float(t) for t in beat_times],
        beat_period=float(beat_period),
        downbeat_offset=int(downbeat_offset),
        key=key,
        camelot=camelot,
        energy_curve=[float(x) for x in energy_curve],
        energy_hop=float(energy_hop),
        energy_mean=energy_mean,
        intro_end=float(intro_end),
        outro_start=float(outro_start),
        drop_time=None if drop_time is None else float(drop_time),
    )


def _detect_tempo(samples: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    """BPM + позиції бітів. Темп уточнюємо медіаною міжбітових інтервалів."""
    import librosa

    tempo, beat_frames = librosa.beat.beat_track(y=samples, sr=sr, units="frames")
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    if len(beat_times) >= 4:
        intervals = np.diff(beat_times)
        median_period = float(np.median(intervals))
        if median_period > 0:
            refined = 60.0 / median_period
            # librosa іноді дає половину/подвоєння — тримаємось у розумному діапазоні.
            while refined < 90:
                refined *= 2
            while refined > 190:
                refined /= 2
            return refined, beat_times

    return float(np.atleast_1d(tempo)[0]), beat_times


def _energy_curve(samples: np.ndarray, sr: int, hop_s: float = 0.1) -> tuple[np.ndarray, float]:
    """RMS-енергія, згладжена і нормалізована 0..1. Крок ~0.1 с."""
    import librosa

    hop_length = max(1, int(sr * hop_s))
    frame_length = hop_length * 4
    rms = librosa.feature.rms(y=samples, frame_length=frame_length, hop_length=hop_length)[0]

    # Легке згладжування ковзним середнім (~0.5 с).
    win = max(1, int(0.5 / hop_s))
    if win > 1:
        kernel = np.ones(win) / win
        rms = np.convolve(rms, kernel, mode="same")

    peak = float(np.max(rms)) if len(rms) else 1.0
    if peak > 0:
        rms = rms / peak
    return rms.astype(np.float32), hop_s


def _estimate_downbeat(samples: np.ndarray, sr: int, beat_times: np.ndarray) -> int:
    """Оцінити, який з перших 4 бітів є downbeat (найсильніша onset-енергія)."""
    import librosa

    if len(beat_times) < BEATS_PER_BAR:
        return 0

    onset_env = librosa.onset.onset_strength(y=samples, sr=sr)
    times = librosa.times_like(onset_env, sr=sr)

    strengths = np.zeros(BEATS_PER_BAR)
    counts = np.zeros(BEATS_PER_BAR)
    for i, bt in enumerate(beat_times):
        idx = int(np.argmin(np.abs(times - bt)))
        strengths[i % BEATS_PER_BAR] += onset_env[idx]
        counts[i % BEATS_PER_BAR] += 1
    counts[counts == 0] = 1
    return int(np.argmax(strengths / counts))


def _detect_key(samples: np.ndarray, sr: int) -> tuple[str, str]:
    """Тональність через кореляцію усередненого chroma з профілями KS."""
    import librosa

    chroma = librosa.feature.chroma_cqt(y=samples, sr=sr)
    profile = chroma.mean(axis=1)
    if profile.sum() > 0:
        profile = profile / profile.sum()

    best_corr = -np.inf
    best_pitch = 0
    best_minor = False
    for shift in range(12):
        rotated = np.roll(profile, -shift)
        maj = float(np.corrcoef(rotated, _KS_MAJOR)[0, 1])
        minr = float(np.corrcoef(rotated, _KS_MINOR)[0, 1])
        if maj > best_corr:
            best_corr, best_pitch, best_minor = maj, shift, False
        if minr > best_corr:
            best_corr, best_pitch, best_minor = minr, shift, True

    pitch = _PITCHES[best_pitch]
    if best_minor:
        return f"{pitch} minor", _CAMELOT_MINOR[pitch]
    return f"{pitch} major", _CAMELOT_MAJOR[pitch]


def _snap_to_phrase(t: float, beat_times: np.ndarray, downbeat_offset: int,
                    beat_period: float) -> float:
    """Приснапити час до найближчої межі фрази (16 бітів від downbeat)."""
    if len(beat_times) == 0:
        return t
    phrase_len = BEATS_PER_PHRASE * beat_period
    origin = beat_times[downbeat_offset] if downbeat_offset < len(beat_times) else beat_times[0]
    n = round((t - origin) / phrase_len)
    return max(0.0, origin + n * phrase_len)


def _intro_outro(energy: np.ndarray, hop: float, beat_times: np.ndarray,
                 downbeat_offset: int, beat_period: float,
                 duration: float) -> tuple[float, float]:
    """Межі інтро/аутро: перший/останній перетин порогу енергії, приснаплені до фраз."""
    if len(energy) == 0:
        return 0.0, duration

    thr = 0.5 * float(np.max(energy))
    above = np.where(energy >= thr)[0]
    if len(above) == 0:
        return 0.0, duration

    intro_end = above[0] * hop
    outro_start = above[-1] * hop

    intro_end = _snap_to_phrase(intro_end, beat_times, downbeat_offset, beat_period)
    outro_start = _snap_to_phrase(outro_start, beat_times, downbeat_offset, beat_period)

    # Гарантуємо мінімум одну фразу «тіла» треку.
    phrase_len = BEATS_PER_PHRASE * beat_period
    if outro_start <= intro_end + phrase_len:
        outro_start = min(duration, intro_end + phrase_len)
    return intro_end, min(outro_start, duration)


def _detect_drop(energy: np.ndarray, hop: float, beat_times: np.ndarray,
                 downbeat_offset: int, beat_period: float) -> float | None:
    """Дроп = найбільший стійкий підйом енергії біля межі фрази.

    Дивимось приріст ковзної енергії (вікно ~2 с) і беремо максимум, приснаплений до фрази.
    """
    if len(energy) < 4:
        return None

    win = max(1, int(2.0 / hop))
    smoothed = np.convolve(energy, np.ones(win) / win, mode="same")
    delta = np.diff(smoothed)
    if len(delta) == 0:
        return None

    idx = int(np.argmax(delta))
    if delta[idx] <= 0:
        return None

    drop_t = idx * hop
    return _snap_to_phrase(drop_t, beat_times, downbeat_offset, beat_period)
