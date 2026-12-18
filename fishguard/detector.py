"""Object detection with an Ultralytics YOLO model (NCNN export on the Pi)."""

from __future__ import annotations

import logging

import numpy as np

from fishguard.decision import Detection

log = logging.getLogger(__name__)


class Detector:
    def __init__(self, model_path: str, image_size: int = 640):
        from ultralytics import YOLO

        self._model = YOLO(model_path, task="detect")
        self._image_size = image_size
        log.info("model loaded: %s", model_path)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self._model.predict(frame, imgsz=self._image_size, verbose=False)[0]
        names = result.names
        boxes = result.boxes
        return [
            Detection(label=names[int(c)], confidence=float(p), box=tuple(map(float, xyxy)))
            for c, p, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
        ]
