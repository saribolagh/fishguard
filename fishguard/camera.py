"""Frame sources. Every source yields BGR numpy arrays (OpenCV's colour order)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import numpy as np

from fishguard.config import CameraConfig

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


class PiCameraSource:
    """Raspberry Pi camera through Picamera2 (installed with apt, not pip)."""

    live = True

    def __init__(self, cfg: CameraConfig):
        from libcamera import Transform
        from picamera2 import Picamera2

        self._cam = Picamera2()
        transform = Transform(hflip=cfg.rotate_180, vflip=cfg.rotate_180)
        # "RGB888" in Picamera2 is stored as B, G, R: exactly what OpenCV expects.
        config = self._cam.create_preview_configuration(
            main={"size": (cfg.width, cfg.height), "format": "RGB888"},
            transform=transform,
        )
        self._cam.configure(config)
        self._cam.start()
        log.info("Pi camera started at %dx%d", cfg.width, cfg.height)

    def frames(self) -> Iterator[np.ndarray]:
        while True:
            yield self._cam.capture_array()

    def close(self) -> None:
        self._cam.close()


class FileSource:
    """An image (repeated), a folder of images, or a video: for tests and dry runs."""

    live = False

    def __init__(self, path: Path, image_repeat: int = 5):
        if not path.exists():
            raise FileNotFoundError(path)
        self.path = path
        self.image_repeat = image_repeat

    def frames(self) -> Iterator[np.ndarray]:
        import cv2

        if self.path.is_dir():
            images = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        elif self.path.suffix.lower() in IMAGE_SUFFIXES:
            images = [self.path]
        else:
            yield from self._video_frames(cv2)
            return
        for image_path in images:
            frame = cv2.imread(str(image_path))
            if frame is None:
                log.warning("cannot read image %s", image_path)
                continue
            for _ in range(self.image_repeat):
                yield frame

    def _video_frames(self, cv2) -> Iterator[np.ndarray]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise ValueError(f"cannot open video {self.path}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield frame
        finally:
            cap.release()

    def close(self) -> None:
        pass


def open_source(cfg: CameraConfig, base_dir: Path):
    if cfg.source == "picamera":
        return PiCameraSource(cfg)
    path = Path(cfg.source)
    if not path.is_absolute():
        path = base_dir / path
    return FileSource(path, cfg.image_repeat)
