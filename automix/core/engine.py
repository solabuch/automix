"""Рушій зведення: список треків + пресет → безперервний майстер-мікс."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import audio_io, transitions
from .presets import Preset
from .track import Track

logger = logging.getLogger(__name__)

RENDER_SR = 44100
ProgressCb = Callable[[str, float], None]  # (повідомлення, прогрес 0..1)


@dataclass
class _Segment:
    """Готовий до зведення відрізок треку у стерео на цільовому BPM."""

    audio: np.ndarray          # (n, 2) float32
    overlap_in: int            # семплів crossfade на вході (0 для першого)
    overlap_out: int           # семплів crossfade на виході (0 для останнього)
    title: str


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return np.stack([audio, audio], axis=1)
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1)
    return audio[:, :2]


def resolve_target_bpm(tracks: list[Track], preset: Preset) -> float:
    """Обчислити цільовий BPM для всього міксу за правилом пресету."""
    bpms = [t.bpm for t in tracks if t.analysis and t.bpm]
    if not bpms:
        return 128.0
    spec = preset.target_bpm
    if isinstance(spec, (int, float)):
        return float(spec)
    if spec == "first":
        return float(bpms[0])
    return float(np.median(bpms))  # "median" (дефолт)


def _clip_bounds(track: Track, rate: float, is_first: bool, is_last: bool,
                 preset: Preset, cf_time: float) -> tuple[float, float]:
    """Межі використаної зони треку у стиснутому (stretched) часі, с."""
    a = track.analysis
    assert a is not None
    body_start = a.intro_end / rate
    body_end = a.outro_start / rate
    duration = a.duration / rate

    if is_first:
        start = 0.0                       # тримаємо інтро першого треку
    elif preset.transition == "cut_on_drop" and a.drop_time is not None:
        start = max(0.0, a.drop_time / rate - cf_time)  # crossfade завершується на дропі
    else:
        start = body_start

    end = duration if is_last else body_end
    if end <= start:                      # захист від вироджених зон
        end = duration
    return start, end


def build_segments(tracks: list[Track], preset: Preset, target_bpm: float,
                   sr: int, progress: ProgressCb | None = None) -> list[_Segment]:
    """Декодувати, стретчнути й обрізати кожен трек у відрізок для зведення."""
    n = len(tracks)
    cf_time = preset.crossfade_beats * 60.0 / target_bpm
    clips: list[tuple[np.ndarray, str]] = []

    for i, track in enumerate(tracks):
        if progress:
            progress(f"Обробка {track.title}", i / max(1, n))
        assert track.analysis is not None

        audio, file_sr = audio_io.decode(track.path, sr=sr, mono=False)
        audio = _ensure_stereo(audio)

        rate = transitions.clamp_rate(track.bpm, target_bpm, preset.max_stretch)
        audio = transitions.time_stretch(audio, rate)

        start_s, end_s = _clip_bounds(
            track, rate, i == 0, i == n - 1, preset, cf_time
        )
        s0 = max(0, int(start_s * sr))
        s1 = min(len(audio), int(end_s * sr))
        clip = audio[s0:s1]
        if len(clip) == 0:
            clip = audio
        clips.append((clip, track.title))

    # Єдина довжина crossfade: не більша за половину найкоротшого кліпу.
    cf = transitions.beats_to_samples(preset.crossfade_beats, target_bpm, sr)
    min_half = min(len(c) // 2 for c, _ in clips)
    cf = max(1, min(cf, min_half))

    segments: list[_Segment] = []
    for i, (clip, title) in enumerate(clips):
        segments.append(_Segment(
            audio=clip.astype(np.float32),
            overlap_in=0 if i == 0 else cf,
            overlap_out=0 if i == len(clips) - 1 else cf,
            title=title,
        ))
    return segments


def assemble(segments: list[_Segment], preset: Preset, sr: int) -> np.ndarray:
    """Звести відрізки в один майстер із crossfade та bass-swap на переходах."""
    if not segments:
        return np.zeros((0, 2), dtype=np.float32)

    # Абсолютні офсети: кожен наступний стартує на cf раніше кінця попереднього.
    offsets = [0]
    for i in range(1, len(segments)):
        cf = min(segments[i - 1].overlap_out, segments[i].overlap_in)
        offsets.append(offsets[i - 1] + len(segments[i - 1].audio) - cf)

    total = offsets[-1] + len(segments[-1].audio)
    master = np.zeros((total, 2), dtype=np.float32)

    for i, seg in enumerate(segments):
        audio = seg.audio.copy()

        # Fade-in на вході (крім першого).
        if seg.overlap_in > 0:
            _, fade_in = transitions.equal_power_fades(seg.overlap_in, preset.curve)
            audio[: seg.overlap_in] *= fade_in[:, None]

        # Fade-out + bass-swap на виході (крім останнього).
        if seg.overlap_out > 0:
            tail = audio[-seg.overlap_out:]
            if preset.bass_swap:
                tail = transitions.ramp_highpass(tail, sr, preset.bass_swap_hz)
            fade_out, _ = transitions.equal_power_fades(seg.overlap_out, preset.curve)
            tail = tail * fade_out[:, None]
            audio[-seg.overlap_out:] = tail

        off = offsets[i]
        master[off: off + len(audio)] += audio

    return master


def normalize(master: np.ndarray, peak: float = 0.97) -> np.ndarray:
    """Пік-нормалізація + м'який захист від клипу (tanh на надлишку)."""
    if len(master) == 0:
        return master
    m = float(np.max(np.abs(master)))
    if m > 0:
        master = master * (peak / m)
    # М'який ліміт на випадок локальних піків суми > peak.
    over = np.abs(master) > peak
    if np.any(over):
        master[over] = np.sign(master[over]) * (
            peak + (1.0 - peak) * np.tanh((np.abs(master[over]) - peak) / (1.0 - peak))
        )
    return master.astype(np.float32)


def render_mix(tracks: list[Track], preset: Preset, sr: int = RENDER_SR,
               progress: ProgressCb | None = None) -> tuple[np.ndarray, int]:
    """Головна точка входу: побудувати безперервний мікс.

    Приймає треки у бажаному порядку (усі мають бути проаналізовані).
    Повертає (master (n,2) float32, sr).
    """
    usable = [t for t in tracks if t.include and t.analysis is not None]
    if len(usable) < 1:
        raise ValueError("Немає проаналізованих треків для зведення")

    target_bpm = resolve_target_bpm(usable, preset)
    logger.info("Мікс: %d треків, target %.1f BPM, пресет '%s'",
                len(usable), target_bpm, preset.name)

    segments = build_segments(usable, preset, target_bpm, sr, progress)
    if progress:
        progress("Зведення переходів", 0.9)
    master = assemble(segments, preset, sr)
    master = normalize(master)
    if progress:
        progress("Готово", 1.0)
    return master, sr
