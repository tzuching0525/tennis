"""Impact sounds in the soundtrack, and how they confirm swings (sound.py, pipeline.by_sound)."""

import shutil
import subprocess
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from tennis_ai import sound
from tennis_ai.classify import StrokeClass
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import Candidate, analyze, by_sound, real_strokes
from tennis_ai.synthetic import DEMO_RALLY, SwingSpec, make_rally, make_soundtrack

RATE = sound.SAMPLE_RATE

ON = AnalysisConfig(use_sound=True)  # off by default


def soundtrack(seconds, cracks=(), thumps=(), seed=0):
    return make_soundtrack(seconds, cracks, thumps, RATE, seed)


def test_cracks_are_found_and_thumps_are_quieter():
    cracks = [(1.0, 0.5), (2.7, 0.3), (5.2, 0.6)]
    x = soundtrack(7.0, cracks, thumps=[(4.0, 0.5)])
    found = sound.impacts(x)
    times = [i.t for i in found]
    for t, _ in cracks:
        assert min(abs(f - t) for f in times) <= 2 * sound.HOP / RATE
    crack_db = min(i.db for i in found if min(abs(i.t - t) for t, _ in cracks) < 0.02)
    thump_db = [i.db for i in found if abs(i.t - 4.0) < 0.05]
    # A thump as loud on a waveform is far quieter in the treble, if heard at all.
    assert not thump_db or thump_db[0] < crack_db - 10


def test_silence_and_steady_noise_have_no_impacts():
    assert sound.impacts(np.zeros(3 * RATE, np.float32)) == []
    assert sound.impacts(soundtrack(3.0)) == []
    assert sound.impacts(np.zeros(10, np.float32)) == []


def test_delay_lines_up_swings_with_their_sounds():
    contacts = [1.0, 3.5, 6.0, 8.2]
    times = [c + 0.21 for c in contacts[:3]] + [5.0]  # one swing unheard, one stray sound
    assert sound.sound_delay(contacts, times) == pytest.approx(0.21, abs=0.011)
    assert sound.sound_delay(contacts, []) == sound.DEFAULT_DELAY_S
    found = [sound.Impact(t, -20.0) for t in times]
    assert sound.at_contact(3.5, found, 0.21) is not None
    assert sound.at_contact(8.2, found, 0.21) is None
    loud = [sound.Impact(1.2, -30.0), sound.Impact(1.25, -10.0)]
    assert sound.at_contact(1.0, loud, 0.21).db == -10.0


def _rally(seed: int = 2):
    """A synthetic rally, its contact times, and its swings from slowest to fastest."""
    seq, _ = make_rally(DEMO_RALLY, seed=seed)
    shots = analyze(seq, AnalysisConfig()).shots
    by_speed = sorted(range(len(shots)), key=lambda k: shots[k].swing_speed_ms)
    return seq, [s.time_s for s in shots], by_speed


def test_swings_without_an_impact_sound_are_dropped():
    seq, contacts, by_speed = _rally()
    heard = sorted(by_speed[2:])  # all but the two slowest swings
    impacts = [sound.Impact(contacts[k] + 0.12, -15.0) for k in heard]
    result = analyze(seq, ON, impacts)
    assert [s.time_s for s in result.shots] == [contacts[k] for k in heard]
    assert result.sound == {
        "impacts": len(heard),
        "confirmed": len(heard),
        "dropped": 2,
        "delay_s": 0.12,
        "heard": 1.0,
        "used": True,
    }


def test_sound_is_ignored_unless_it_lines_up_with_the_swings():
    seq, contacts, by_speed = _rally()
    # Music or a far-away camera: sounds that match only some of the swings.
    few = [sound.Impact(contacts[k] + 0.12, -15.0) for k in sorted(by_speed[-4:-1])]
    result = analyze(seq, ON, few)
    assert [s.time_s for s in result.shots] == contacts
    assert result.sound["used"] is False and result.sound["confirmed"] == 3
    assert result.sound["heard"] < AnalysisConfig().sound_min_heard
    stray = [sound.Impact(c + 1.5, -15.0) for c in contacts]
    result = analyze(seq, ON, stray)
    assert len(result.shots) == len(contacts) and result.sound["confirmed"] == 0
    all_heard = [sound.Impact(c + 0.12, -15.0) for c in contacts]
    result = analyze(seq, AnalysisConfig(use_sound=False), all_heard)
    assert len(result.shots) == len(contacts) and result.sound is None
    assert analyze(seq, AnalysisConfig()).sound is None


def _candidate(t: float, stroke: str, speed: float, db: float | None) -> Candidate:
    feats = SimpleNamespace(contact_time_s=t)
    return Candidate(feats, speed, StrokeClass(stroke, None, None, 0.9), None, db)


def test_a_quiet_bounce_before_a_serve_is_not_a_stroke():
    # The sound rule alone: by its speed (0.4 of the serve's) the bounce would
    # also be the serve's routine.
    cfg = AnalysisConfig(serve_routine_ratio=0.0)

    def kept(cands):
        return [c.features.contact_time_s for c in real_strokes(cands, cfg, 1.5)]

    bounce = _candidate(10.0, "groundstroke", 4.0, -32.0)
    serve = _candidate(13.0, "overhead", 10.0, -20.0)
    assert kept([bounce, serve]) == [13.0]
    # As loud as the serve: a stroke (a rally ball before a smash).
    assert kept([_candidate(10.0, "groundstroke", 4.0, -24.0), serve]) == [10.0, 13.0]
    # Too long before it, or without sound: kept.
    assert kept([_candidate(7.0, "groundstroke", 4.0, -32.0), serve]) == [7.0, 13.0]
    assert kept([_candidate(10.0, "groundstroke", 4.0, None), serve]) == [10.0, 13.0]


def test_serve_practice_keeps_only_the_serves():
    """Serves with the ball bounced (quietly) a few seconds before each."""
    specs = [SwingSpec("groundstroke", "forehand", "topspin"), SwingSpec("overhead")] * 3
    seq, times = make_rally(specs, interval_s=3.0, seed=4)
    cfg = ON
    contacts = [s.time_s for s in analyze(seq, cfg).shots]
    assert len(contacts) == 6
    impacts = [sound.Impact(t + 0.05, -20.0 if k % 2 else -33.0) for k, t in enumerate(contacts)]
    without = analyze(seq, cfg)
    assert [s.stroke for s in without.shots[1::2]] == ["overhead"] * 3
    # With the bounces gone, each serve also follows a pause, so it is a serve.
    result = analyze(seq, cfg, impacts)
    assert [s.stroke for s in result.shots] == ["serve", "serve", "serve"]
    assert [s.time_s for s in result.shots] == contacts[1::2]


def test_by_sound_marks_the_loudness():
    cands = [_candidate(1.0, "groundstroke", 5.0, None), _candidate(3.0, "volley", 3.0, None)]
    kept, check = by_sound(cands, [sound.Impact(1.03, -18.0)], ON)
    assert [c.impact_db for c in kept] == [-18.0]
    assert check["confirmed"] == 1 and check["dropped"] == 1


def _write_wav(path, x: np.ndarray, rate: int = 44100) -> None:
    pcm = np.clip(x * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_soundtrack_of_a_video_file(tmp_path):
    rate = 44100
    x16 = soundtrack(4.0, [(1.0, 0.5), (2.5, 0.5)])
    x = np.interp(np.arange(int(4.0 * rate)) / rate, np.arange(len(x16)) / RATE, x16)
    _write_wav(tmp_path / "a.wav", x, rate)
    video = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:r=30:d=4",
         "-i", str(tmp_path / "a.wav"), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(video)],
        check=True,
    )  # fmt: skip
    samples = sound.load_sound(video)
    times = [i.t for i in sound.impacts(samples)]
    assert len(times) == 2
    assert times == pytest.approx([1.0, 2.5], abs=0.02)
    assert sound.load_sound(tmp_path / "missing.mp4") is None
