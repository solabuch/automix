"""Тести DSP-хелперів і Camelot-математики."""

import numpy as np

from automix.core import transitions as tr


def test_equal_power_sums_to_constant():
    fade_out, fade_in = tr.equal_power_fades(1000, "equal_power")
    power = fade_out**2 + fade_in**2
    assert np.allclose(power, 1.0, atol=1e-4)


def test_linear_fades_endpoints():
    fade_out, fade_in = tr.equal_power_fades(100, "linear")
    assert fade_in[0] == 0.0 and abs(fade_in[-1] - 1.0) < 1e-6
    assert abs(fade_out[0] - 1.0) < 1e-6 and fade_out[-1] == 0.0


def test_clamp_rate_within_limits():
    # 120 -> 150 це +25%, але ліміт 10% -> обрізаємо до 1.10
    assert abs(tr.clamp_rate(120, 150, 0.10) - 1.10) < 1e-6
    # у межах ліміту повертаємо точний коефіцієнт
    assert abs(tr.clamp_rate(148, 150, 0.10) - 150 / 148) < 1e-6


def test_beats_to_samples():
    # 4 біти при 120 BPM = 2 секунди = 2*44100 семплів
    assert tr.beats_to_samples(4, 120, 44100) == 88200


def test_highpass_removes_dc_and_low():
    sr = 44100
    t = np.linspace(0, 1, sr, endpoint=False)
    low = np.sin(2 * np.pi * 40 * t).astype(np.float32)   # 40 Гц
    filtered = tr.highpass(low, sr, 200.0)
    # 40 Гц має суттєво просісти після HPF 200 Гц
    assert np.sqrt(np.mean(filtered**2)) < 0.3 * np.sqrt(np.mean(low**2))


def test_camelot_distance():
    assert tr.camelot_distance("8A", "8A") == 0     # той самий
    assert tr.camelot_distance("8A", "8B") == 1     # relative major/minor
    assert tr.camelot_distance("8A", "9A") == 1     # сусід по колу
    assert tr.camelot_distance("8A", "2A") > 1      # далеко
    assert tr.camelot_distance(None, "8A") == 3     # невідомо
