"""Save annotated alarm photos and delete old ones.

The saved photos double as training data for a heron-specific model later.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np

from fishguard.decision import Detection

log = logging.getLogger(__name__)


def annotate(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    import cv2

    out = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(out, f"{det.label} {det.confidence:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


class SnapshotStore:
    def __init__(self, directory: Path, keep_days: int):
        self.directory = directory
        self.keep_days = keep_days
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, frame: np.ndarray, detections: Sequence[Detection]) -> tuple[Path, bytes]:
        """Save the raw frame (for training) and the annotated one (for people).
        Returns the annotated file and its JPEG bytes."""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        raw_path = self.directory / f"{stamp}_raw.jpg"
        annotated_path = self.directory / f"{stamp}.jpg"
        raw_path.write_bytes(encode_jpeg(frame, quality=95))
        jpeg = encode_jpeg(annotate(frame, detections))
        annotated_path.write_bytes(jpeg)
        return annotated_path, jpeg

    def prune(self, now: float | None = None) -> int:
        """Delete snapshots older than keep_days. Returns how many were deleted."""
        if self.keep_days <= 0:
            return 0
        cutoff = (now if now is not None else time.time()) - self.keep_days * 86400
        removed = 0
        for p in self.directory.glob("*.jpg"):
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
                removed += 1
        if removed:
            log.info("deleted %d old snapshot(s)", removed)
        return removed
