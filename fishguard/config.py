"""Load config.yaml into typed settings. Missing keys fall back to defaults."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from fishguard.decision import DecisionConfig
from fishguard.motion import MotionConfig


@dataclass
class CameraConfig:
    source: str = "picamera"  # "picamera", or a path to an image, folder or video
    width: int = 1280
    height: int = 720
    rotate_180: bool = True  # camera mounted upside down (as in the prototype)
    frames_per_second: float = 2.0
    image_repeat: int = 5  # file sources: show each still image this many times


@dataclass
class DetectorConfig:
    model: str = "yolov8n_ncnn_model"
    image_size: int = 640


@dataclass
class DeterrentConfig:
    enabled: bool = True
    sounds: list[str] = field(default_factory=lambda: ["sounds"])  # files or folders
    # pw-play goes through PipeWire, so wired, USB and Bluetooth speakers all work.
    player: list[str] = field(default_factory=lambda: ["pw-play"])
    bluetooth_device: str = ""  # MAC of a Bluetooth speaker to reconnect before playing
    play_seconds: float = 10.0  # each alarm plays random sounds back to back for about this long
    volume: float | None = 1.0  # output volume 0.0-1.0 set before playing; None: leave it alone


@dataclass
class NotifyConfig:
    enabled: bool = True
    server: str = "https://ntfy.sh"
    topic: str = ""  # keep secret: anyone who knows it can read your alerts
    priority: str = "high"
    token: str = ""  # optional access token for a protected topic


@dataclass
class SnapshotConfig:
    directory: str = "snapshots"
    keep_days: int = 30


@dataclass
class PreviewConfig:
    enabled: bool = False  # live view web page; anyone on the home network can open it
    port: int = 8080


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    deterrent: DeterrentConfig = field(default_factory=DeterrentConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    snapshots: SnapshotConfig = field(default_factory=SnapshotConfig)
    preview: PreviewConfig = field(default_factory=PreviewConfig)
    base_dir: Path = Path(".")  # relative paths in the config resolve from here

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else self.base_dir / p


def _build(cls: type, data: dict[str, Any] | None, section: str):
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown key(s) in '{section}': {', '.join(sorted(unknown))}")
    if cls is DecisionConfig:
        if "zone" in data:
            data["zone"] = tuple(tuple(map(float, p)) for p in data["zone"])
        if "classes" in data:
            data["classes"] = tuple(data["classes"])
    return cls(**data)


SECTIONS = {
    "camera": CameraConfig,
    "detector": DetectorConfig,
    "motion": MotionConfig,
    "decision": DecisionConfig,
    "deterrent": DeterrentConfig,
    "notify": NotifyConfig,
    "snapshots": SnapshotConfig,
    "preview": PreviewConfig,
}


def load_config(path: str | Path | None) -> Config:
    """Read a YAML config; with no path, return the defaults."""
    if path is None:
        return Config()
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    unknown = set(raw) - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown section(s): {', '.join(sorted(unknown))}")
    parts = {name: _build(cls, raw.get(name), name) for name, cls in SECTIONS.items()}
    return Config(**parts, base_dir=path.resolve().parent)
