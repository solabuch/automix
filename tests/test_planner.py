"""Тести планувальника: сортування і повага до locked-позицій."""

from pathlib import Path

from automix.core.planner import PlannerWeights, plan_order
from automix.core.track import AnalysisResult, Track


def _mk(title: str, bpm: float, camelot: str, energy: float,
        locked: int | None = None) -> Track:
    a = AnalysisResult(
        duration=180.0, sr=22050, bpm=bpm, beat_times=[0.0], beat_period=60.0 / bpm,
        downbeat_offset=0, key="A minor", camelot=camelot, energy_curve=[energy],
        energy_hop=0.1, energy_mean=energy, intro_end=8.0, outro_start=160.0,
        drop_time=16.0,
    )
    t = Track(path=Path(f"{title}.wav"), title=title, analysis=a)
    t.locked_position = locked
    return t


def test_energy_rises_from_start():
    tracks = [
        _mk("hi", 150, "8A", 0.9),
        _mk("lo", 150, "8A", 0.2),
        _mk("mid", 150, "8A", 0.5),
    ]
    order = plan_order(tracks)
    # Старт із найнижчої енергії (плавний вхід).
    assert order[0].title == "lo"


def test_locked_position_respected():
    tracks = [
        _mk("a", 150, "8A", 0.5),
        _mk("b", 150, "8A", 0.6),
        _mk("closer", 150, "8A", 0.9, locked=2),
    ]
    order = plan_order(tracks)
    assert order[2].title == "closer"


def test_all_tracks_present_once():
    tracks = [_mk(f"t{i}", 148 + i, "8A", 0.3 + i * 0.1) for i in range(5)]
    order = plan_order(tracks)
    assert len(order) == 5
    assert {t.title for t in order} == {f"t{i}" for i in range(5)}


def test_excluded_tracks_skipped():
    tracks = [_mk("a", 150, "8A", 0.5), _mk("b", 150, "8A", 0.6)]
    tracks[1].include = False
    order = plan_order(tracks)
    assert len(order) == 1 and order[0].title == "a"
