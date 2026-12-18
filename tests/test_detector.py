"""Runs the real YOLO model on the heron photo. Skipped where the model isn't installed."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "yolov8n_ncnn_model"
HERON_JPG = ROOT / "tests" / "data" / "heron.jpg"

pytest.importorskip("ultralytics")
pytest.importorskip("ncnn")
if not MODEL.exists():
    pytest.skip("model not exported yet (run deploy/install.sh)", allow_module_level=True)


def test_heron_photo_is_detected_as_bird():
    import cv2

    from fishguard.decision import DecisionConfig, DecisionEngine
    from fishguard.detector import Detector

    frame = cv2.imread(str(HERON_JPG))
    detections = Detector(str(MODEL)).detect(frame)
    birds = [d for d in detections if d.label == "bird"]
    assert birds, f"no bird found, got {[d.label for d in detections]}"

    h, w = frame.shape[:2]
    engine = DecisionEngine(DecisionConfig())
    assert any(engine.is_hit(d, w, h) for d in birds), "bird too small or unsure for the default rules"
