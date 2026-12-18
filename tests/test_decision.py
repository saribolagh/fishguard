import pytest

from fishguard.decision import Decision, DecisionConfig, DecisionEngine, Detection, point_in_polygon

W, H = 1000, 1000
HERON = Detection("bird", 0.8, (400, 400, 600, 700))  # 6% of the frame, centred at (0.5, 0.55)


def run(engine: DecisionEngine, frames, start: float = 0.0, step: float = 0.5) -> list[Decision]:
    return [engine.update(dets, W, H, start + i * step) for i, dets in enumerate(frames)]


def alarms(decisions) -> list[int]:
    return [i for i, d in enumerate(decisions) if d.alarm]


def test_single_frame_does_not_alarm():
    engine = DecisionEngine(DecisionConfig())
    assert alarms(run(engine, [[HERON], [], [], [], []])) == []


def test_three_of_five_frames_alarm():
    engine = DecisionEngine(DecisionConfig())
    assert alarms(run(engine, [[HERON], [], [HERON], [], [HERON]])) == [4]


def test_alarm_needs_a_hit_in_the_current_frame():
    engine = DecisionEngine(DecisionConfig())
    # Three hits then empty frames: no alarm on an empty frame, even with 3 of 5 in the window.
    decisions = run(engine, [[HERON], [HERON], [], [HERON], []])
    assert alarms(decisions) == [3]


def test_cooldown_blocks_repeat_alarms():
    engine = DecisionEngine(DecisionConfig(cooldown_seconds=60))
    decisions = run(engine, [[HERON]] * 20, step=1.0)  # 20 s of heron
    assert alarms(decisions) == [2]


def test_alarm_repeats_after_cooldown():
    engine = DecisionEngine(DecisionConfig(cooldown_seconds=10))
    decisions = run(engine, [[HERON]] * 30, step=1.0)
    assert alarms(decisions) == [2, 12, 22]


def test_bird_outside_zone_is_ignored():
    pond = ((0.0, 0.0), (0.4, 0.0), (0.4, 0.4), (0.0, 0.4))  # top-left corner only
    engine = DecisionEngine(DecisionConfig(zone=pond))
    assert alarms(run(engine, [[HERON]] * 5)) == []
    inside = Detection("bird", 0.8, (50, 50, 300, 300))
    assert alarms(run(engine, [[inside]] * 5, start=10)) == [2]


def test_small_bird_is_ignored():
    sparrow = Detection("bird", 0.9, (500, 500, 540, 530))  # 0.12% of the frame
    engine = DecisionEngine(DecisionConfig(min_box_area=0.01))
    assert alarms(run(engine, [[sparrow]] * 5)) == []


def test_low_confidence_and_other_classes_are_ignored():
    engine = DecisionEngine(DecisionConfig(min_confidence=0.5))
    unsure = Detection("bird", 0.3, HERON.box)
    person = Detection("person", 0.99, HERON.box)
    assert alarms(run(engine, [[unsure, person]] * 5)) == []


def test_hits_only_include_qualifying_detections():
    engine = DecisionEngine(DecisionConfig(required=1))
    person = Detection("person", 0.99, HERON.box)
    decision = engine.update([person, HERON], W, H, 0.0)
    assert decision.alarm and decision.hits == [HERON]


def test_point_in_polygon():
    triangle = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    assert point_in_polygon((0.2, 0.2), triangle)
    assert not point_in_polygon((0.8, 0.8), triangle)


@pytest.mark.parametrize("kwargs", [dict(window=3, required=4), dict(required=0),
                                    dict(zone=((0, 0), (1, 1)))])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        DecisionConfig(**kwargs)
