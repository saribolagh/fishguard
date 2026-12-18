"""Cheap motion and darkness check that decides when the (expensive) model must run.

Running YOLO costs ~450 ms of CPU per frame on a Pi 4; this check costs ~0.5 ms.
The model runs while something moves (and for `hold_seconds` after), at least once
every `idle_check_seconds` when nothing moves (a heron can stand still for minutes),
and never when it is too dark for the camera to see.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

ANALYSE, STILL, DARK = "analyse", "still", "dark"
SMALL_SIZE = (160, 90)
BACKGROUND_RATE = 0.05  # how fast the background adapts: something that stops moving
                        # fades into it in roughly 1 / rate frames


@dataclass(frozen=True)
class MotionConfig:
    enabled: bool = True
    pixel_delta: float = 25.0      # brightness change (0-255) that counts as a changed pixel
    min_changed: float = 0.003     # fraction of changed pixels that counts as motion
    hold_seconds: float = 10.0     # keep running the model this long after motion
    idle_check_seconds: float = 15.0  # run the model at least this often without motion
    dark_level: float = 15.0       # mean brightness (0-255) below which the camera can't see


def shrink(frame: np.ndarray) -> np.ndarray:
    """Small blurred greyscale copy as float32: cheap to compare, ignores sensor noise."""
    import cv2

    small = cv2.resize(frame, SMALL_SIZE, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)


class MotionGate:
    def __init__(self, config: MotionConfig):
        self.config = config
        self._background: np.ndarray | None = None
        self._last_motion = float("-inf")
        self._last_analysis = float("-inf")
        self.state = ""
        self.changed = 0.0  # fraction of changed pixels in the last frame

    def next_check_in(self, now: float) -> float:
        return max(0.0, self.config.idle_check_seconds - (now - self._last_analysis))

    def check(self, frame: np.ndarray, now: float) -> str:
        """Return ANALYSE (run the model), STILL (skip) or DARK (skip)."""
        import cv2

        cfg = self.config
        small = shrink(frame)
        if small.mean() < cfg.dark_level:
            self._background = None  # start afresh when the light returns
            return self._set(DARK)

        if self._background is None:
            self._background = small
            self.changed = 1.0
        else:
            diff = cv2.absdiff(small, self._background)
            self.changed = float((diff > cfg.pixel_delta).mean())
            cv2.accumulateWeighted(small, self._background, BACKGROUND_RATE)

        if self.changed >= cfg.min_changed:
            self._last_motion = now
        if (now - self._last_motion <= cfg.hold_seconds
                or now - self._last_analysis >= cfg.idle_check_seconds):
            self._last_analysis = now
            return self._set(ANALYSE)
        return self._set(STILL)

    def _set(self, state: str) -> str:
        if (state == DARK) != (self.state == DARK):
            log.info("too dark to see: pausing detection" if state == DARK
                     else "light enough again: detection resumed")
        self.state = state
        return state
