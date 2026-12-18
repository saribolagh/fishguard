"""Decide when detections add up to a heron alarm.

Pure logic, no camera or model: easy to test on any machine.

A detection counts as a *hit* when it is a watched class, confident enough,
large enough (a heron is a big bird) and centred inside the pond zone.
An alarm fires when hits are seen in at least `required` of the last `window`
frames, and not more often than once per `cooldown_seconds`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

Point = tuple[float, float]


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

    def centre(self) -> Point:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass(frozen=True)
class DecisionConfig:
    classes: Sequence[str] = ("bird",)
    min_confidence: float = 0.35
    min_box_area: float = 0.01  # fraction of the frame area
    # Pond zone as a polygon in normalised coordinates (0..1); default: whole frame.
    zone: Sequence[Point] = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    window: int = 5
    required: int = 3
    cooldown_seconds: float = 60.0

    def __post_init__(self) -> None:
        if not 1 <= self.required <= self.window:
            raise ValueError("need 1 <= required <= window")
        if len(self.zone) < 3:
            raise ValueError("zone needs at least 3 points")


@dataclass
class Decision:
    alarm: bool
    hits: list[Detection] = field(default_factory=list)


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Ray-casting test; points on an edge may fall either way."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


class DecisionEngine:
    def __init__(self, config: DecisionConfig):
        self.config = config
        self._recent: deque[bool] = deque(maxlen=config.window)
        self._last_alarm: float | None = None

    @property
    def recent_hits(self) -> int:
        """How many of the last `window` frames had a hit."""
        return sum(self._recent)

    def cooldown_left(self, now: float) -> float:
        """Seconds until another alarm is allowed (0 when it is allowed now)."""
        if self._last_alarm is None:
            return 0.0
        return max(0.0, self.config.cooldown_seconds - (now - self._last_alarm))

    def is_hit(self, det: Detection, frame_width: int, frame_height: int) -> bool:
        cfg = self.config
        if det.label not in cfg.classes or det.confidence < cfg.min_confidence:
            return False
        if det.area() < cfg.min_box_area * frame_width * frame_height:
            return False
        cx, cy = det.centre()
        return point_in_polygon((cx / frame_width, cy / frame_height), cfg.zone)

    def update(
        self,
        detections: Iterable[Detection],
        frame_width: int,
        frame_height: int,
        now: float,
    ) -> Decision:
        hits = [d for d in detections if self.is_hit(d, frame_width, frame_height)]
        self._recent.append(bool(hits))

        enough = sum(self._recent) >= self.config.required
        cooled = (
            self._last_alarm is None
            or now - self._last_alarm >= self.config.cooldown_seconds
        )
        if hits and enough and cooled:
            self._last_alarm = now
            return Decision(alarm=True, hits=hits)
        return Decision(alarm=False, hits=hits)
