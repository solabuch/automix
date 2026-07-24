"""Тести процедурного хардстайл-синтезу."""

import numpy as np

from automix.core.remix import synth


def _fundamental(sig: np.ndarray, sr: int, fmax: float = 250.0) -> float:
    spec = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), 1 / sr)
    band = freqs < fmax
    return float(freqs[band][np.argmax(spec[band])])


def test_key_root_hz():
    assert abs(synth.key_root_hz("A minor", 1) - 55.0) < 0.5   # A1
    assert abs(synth.key_root_hz("A major", 2) - 110.0) < 0.5  # A2


def test_kick_tuned_to_root():
    sr = 44100
    for key, octv in [("A minor", 1), ("D minor", 2), ("F# minor", 2)]:
        root = synth.key_root_hz(key, octv)
        kick = synth.hardstyle_kick(root, sr)
        peak = _fundamental(kick, sr)
        assert abs(peak - root) < 4.0, f"{key}: пік {peak:.1f} != корінь {root:.1f}"


def test_kick_finite_and_normalized():
    kick = synth.hardstyle_kick(55.0, 44100)
    assert np.all(np.isfinite(kick))
    assert np.max(np.abs(kick)) <= 1.0 + 1e-6
    assert len(kick) > 1000


def test_reverse_bass_swells_up():
    rb = synth.reverse_bass(55.0, 44100, 0.2)
    half = len(rb) // 2
    rms_first = np.sqrt(np.mean(rb[:half] ** 2))
    rms_second = np.sqrt(np.mean(rb[half:] ** 2))
    assert rms_second > 2.0 * rms_first, "reverse-bass має наростати"


def test_sidechain_dips_on_beat_and_recovers():
    sr = 44100
    beat = sr // 4                     # біт кожні 0.25 с
    env = synth.sidechain_env(sr, beat, depth=0.7)
    assert abs(env[0] - 0.3) < 0.05    # провал до 1-depth на біті
    assert env[beat - 1] > 0.9         # відновлення перед наступним бітом
    assert np.all(env <= 1.0 + 1e-6)
