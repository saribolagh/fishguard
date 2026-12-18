import threading

import numpy as np
import pytest

from fishguard.decision import DecisionConfig, DecisionEngine, Detection
from fishguard.main import Guard
from fishguard.motion import ANALYSE, DARK, STILL, MotionConfig, MotionGate

CFG = MotionConfig(hold_seconds=10, idle_check_seconds=15)


def grey(level=120):
    return np.full((360, 640, 3), level, dtype=np.uint8)


def with_square(level=120):
    f = grey(level)
    f[100:250, 200:400] = 255  # something big appears
    return f


def test_first_frame_is_analysed_then_still():
    gate = MotionGate(CFG)
    assert gate.check(grey(), 0.0) == ANALYSE
    # No change, but still inside the hold time after the "motion" of the first frame.
    assert gate.check(grey(), 5.0) == ANALYSE
    assert gate.check(grey(), 11.0) == STILL
    assert gate.next_check_in(11.0) == pytest.approx(9.0)  # last analysis at 5 s, next at 20 s


def test_idle_check_runs_without_motion():
    gate = MotionGate(CFG)
    states = [gate.check(grey(), float(t)) for t in range(0, 60)]
    analysed = [t for t, s in enumerate(states) if s == ANALYSE]
    # Hold for 10 s after the start, then once every 15 s.
    assert analysed[:11] == list(range(11))
    assert analysed[11:] == [25, 40, 55]


def test_motion_triggers_analysis_and_hold():
    gate = MotionGate(CFG)
    for t in range(0, 30):
        gate.check(grey(), float(t))
    assert gate.check(grey(), 30.0) == STILL
    assert gate.check(with_square(), 31.0) == ANALYSE  # something appeared
    assert gate.changed > 0.05
    assert gate.check(with_square(), 35.0) == ANALYSE  # it keeps differing from the background


def test_sensor_noise_is_not_motion():
    rng = np.random.default_rng(0)
    gate = MotionGate(CFG)
    for t in range(0, 20):
        noisy = np.clip(grey().astype(int) + rng.integers(-8, 9, (360, 640, 3)), 0, 255)
        state = gate.check(noisy.astype(np.uint8), float(t))
    assert state == STILL


def test_dark_frames_skip_the_model():
    gate = MotionGate(CFG)
    assert gate.check(grey(5), 0.0) == DARK
    assert gate.check(grey(120), 1.0) == ANALYSE  # light again: fresh start


class CountingDetector:
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [Detection("bird", 0.9, (100, 100, 400, 300))]


def test_guard_skips_model_when_still_and_keeps_alarm_logic():
    detector = CountingDetector()
    guard = Guard(detector, DecisionEngine(DecisionConfig()), gate=MotionGate(CFG))
    for t in range(0, 120):  # two minutes at 1 frame/s of an unchanging scene
        guard.step(grey(), float(t))
    # 11 frames while holding after start, then one check every 15 s.
    assert detector.calls == 11 + 7
    assert guard.analysed == detector.calls
    assert guard.alarms == 2  # still-standing "heron": alarm at start, again after cooldown


def test_dry_heron_photo_still_alarms():
    """File sources run fast, so every repeated frame falls within the hold time."""
    detector = CountingDetector()
    guard = Guard(detector, DecisionEngine(DecisionConfig()), gate=MotionGate(CFG))
    guard.run([grey()] * 5, live=False, fps=2, stop=threading.Event())
    assert detector.calls == 5 and guard.alarms == 1
