"""Blauwreger: watch the pond, scare herons away, alert the owner.

    python -m fishguard.main --config config.yaml
    python -m fishguard.main --source tests/data/heron.jpg --dry-run
    python -m fishguard.main --config config.yaml --snapshot zone.jpg
"""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np

from fishguard.camera import open_source
from fishguard.config import Config, load_config
from fishguard.decision import Decision, DecisionEngine
from fishguard.deterrent import Deterrent
from fishguard.notifier import NtfyNotifier
from fishguard.snapshots import SnapshotStore, encode_jpeg

log = logging.getLogger("fishguard")

HEARTBEAT_SECONDS = 600
PRUNE_SECONDS = 3600


class Guard:
    """One step per frame: detect -> decide -> act. Parts are injected so tests can swap them."""

    def __init__(self, detector, engine: DecisionEngine, deterrent: Deterrent | None = None,
                 notifier: NtfyNotifier | None = None, store: SnapshotStore | None = None):
        self.detector = detector
        self.engine = engine
        self.deterrent = deterrent
        self.notifier = notifier
        self.store = store
        self.alarms = 0

    def step(self, frame: np.ndarray, now: float) -> Decision:
        height, width = frame.shape[:2]
        detections = self.detector.detect(frame)
        decision = self.engine.update(detections, width, height, now)
        if decision.alarm:
            self.alarms += 1
            self._act(frame, decision)
        return decision

    def _act(self, frame: np.ndarray, decision: Decision) -> None:
        best = max(decision.hits, key=lambda d: d.confidence)
        log.warning("HERON ALARM: %s %.2f", best.label, best.confidence)
        if self.deterrent is None:
            sound_note = "Scare sound is off."
        elif self.deterrent.is_playing():
            sound_note = "Scare sound still playing."
        elif self.deterrent.play():
            sound_note = "Scare sound played."
        else:
            sound_note = "Scare sound FAILED: check the speaker."
        jpeg = None
        if self.store:
            path, jpeg = self.store.save(frame, decision.hits)
            log.info("snapshot saved: %s", path)
        if self.notifier:
            message = f"{best.label} seen at the pond ({best.confidence:.0%}). {sound_note}"
            # Sending can take seconds on a weak connection: don't hold up the camera loop.
            # Not a daemon thread, so a short run still finishes sending before exit.
            threading.Thread(target=self.notifier.send, args=(message, jpeg)).start()

    def run(self, frames: Iterable[np.ndarray], live: bool, fps: float,
            stop: threading.Event, max_frames: int | None = None) -> int:
        interval = 1.0 / fps if live and fps > 0 else 0.0
        count = 0
        started = last_beat = last_prune = time.monotonic()
        for frame in frames:
            t0 = time.monotonic()
            self.step(frame, t0)
            count += 1
            if t0 - last_beat >= HEARTBEAT_SECONDS:
                log.info("running: %d frames, %.1f fps, %d alarm(s)",
                         count, count / (t0 - started), self.alarms)
                last_beat = t0
            if self.store and t0 - last_prune >= PRUNE_SECONDS:
                self.store.prune()
                last_prune = t0
            if stop.is_set() or (max_frames and count >= max_frames):
                break
            if interval:
                stop.wait(max(0.0, interval - (time.monotonic() - t0)))
        return count


def take_snapshot(cfg: Config, out: Path) -> None:
    """Save one camera frame, e.g. to trace the pond zone."""
    source = open_source(cfg.camera, cfg.base_dir)
    try:
        frame = next(iter(source.frames()))
    finally:
        source.close()
    out.write_bytes(encode_jpeg(frame, quality=95))
    h, w = frame.shape[:2]
    log.info("snapshot %dx%d saved to %s", w, h, out)


def build_guard(cfg: Config, dry_run: bool) -> Guard:
    from fishguard.detector import Detector

    detector = Detector(str(cfg.path(cfg.detector.model)), cfg.detector.image_size)
    engine = DecisionEngine(cfg.decision)
    if dry_run:
        log.info("dry run: no sound, no alerts, no snapshots")
        return Guard(detector, engine)
    deterrent = None
    if cfg.deterrent.enabled:
        d = cfg.deterrent
        deterrent = Deterrent([cfg.path(s) for s in d.sounds], d.player, d.bluetooth_device)
    notifier = None
    if cfg.notify.enabled:
        n = cfg.notify
        notifier = NtfyNotifier(n.server, n.topic, n.priority, n.token)
    store = SnapshotStore(cfg.path(cfg.snapshots.directory), cfg.snapshots.keep_days)
    return Guard(detector, engine, deterrent, notifier, store)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Heron detector for the garden pond")
    parser.add_argument("--config", type=Path, help="config.yaml (defaults are used without it)")
    parser.add_argument("--source", help="override camera.source: picamera, image, folder or video")
    parser.add_argument("--dry-run", action="store_true", help="detect only: no sound, alert or snapshot")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--snapshot", type=Path, help="save one camera frame to this file and exit")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    if args.source:
        # A command-line path is relative to where you run it, not to the config file.
        source = args.source if args.source == "picamera" else str(Path(args.source).resolve())
        cfg.camera = replace(cfg.camera, source=source)

    if args.snapshot:
        take_snapshot(cfg, args.snapshot)
        return 0

    guard = build_guard(cfg, args.dry_run)
    source = open_source(cfg.camera, cfg.base_dir)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())  # systemd stop
    try:
        count = guard.run(source.frames(), source.live, cfg.camera.frames_per_second,
                          stop, args.max_frames)
    except KeyboardInterrupt:
        count = None
    finally:
        source.close()
    log.info("stopped after %s frames, %d alarm(s)", count if count is not None else "?", guard.alarms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
