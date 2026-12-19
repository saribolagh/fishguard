"""Blauwreger: watch the pond, scare herons away, alert the owner.

    python -m fishguard.main --config config.yaml
    python -m fishguard.main --source tests/data/heron.jpg --dry-run
    python -m fishguard.main --config config.yaml --snapshot zone.jpg
    python -m fishguard.main --config config.yaml --dry-run --preview   # live view, silent
"""

from __future__ import annotations

import argparse
import logging
import signal
import socket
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
from fishguard.motion import ANALYSE, DARK, STILL, MotionGate
from fishguard.notifier import NtfyNotifier
from fishguard.preview import PreviewServer, draw_overlay
from fishguard.snapshots import SnapshotStore, encode_jpeg

log = logging.getLogger("fishguard")

HEARTBEAT_SECONDS = 600
PRUNE_SECONDS = 3600


class Guard:
    """One step per frame: detect -> decide -> act. Parts are injected so tests can swap them."""

    ALARM_BANNER_SECONDS = 5
    PREVIEW_IDLE_EVERY = 20  # without viewers, still refresh /snapshot.jpg every N frames

    def __init__(self, detector, engine: DecisionEngine, deterrent: Deterrent | None = None,
                 notifier: NtfyNotifier | None = None, store: SnapshotStore | None = None,
                 preview: PreviewServer | None = None, gate: MotionGate | None = None):
        self.detector = detector
        self.engine = engine
        self.deterrent = deterrent
        self.notifier = notifier
        self.store = store
        self.preview = preview
        self.gate = gate  # None: run the model on every frame
        self.alarms = 0
        self.frames = 0
        self.analysed = 0
        self._alarm_until = float("-inf")

    def step(self, frame: np.ndarray, now: float) -> Decision:
        self.frames += 1
        state = self.gate.check(frame, now) if self.gate else ANALYSE
        if state == ANALYSE:
            height, width = frame.shape[:2]
            detections = self.detector.detect(frame)
            # Only analysed frames count towards "3 of the last 5".
            decision = self.engine.update(detections, width, height, now)
            self.analysed += 1
        else:
            detections, decision = [], Decision(alarm=False)
        if decision.alarm:
            self.alarms += 1
            self._alarm_until = now + self.ALARM_BANNER_SECONDS
            self._act(frame, decision)
        if self.preview and (self.preview.has_viewers or self.frames % self.PREVIEW_IDLE_EVERY == 1):
            try:
                self._show(frame, detections, decision, state, now)
            except Exception:  # the live view must never stop the guard
                log.exception("live view update failed")
        return decision

    def _show(self, frame: np.ndarray, detections, decision: Decision, state: str,
              now: float) -> None:
        cfg = self.engine.config
        lines = [f"{time.strftime('%H:%M:%S')}  frame {self.frames}  alarms {self.alarms}"]
        if state == DARK:
            lines.append("too dark to see: detection paused")
        elif state == STILL:
            lines.append(f"no motion: next check in {self.gate.next_check_in(now):.0f} s")
        else:
            lines.append(f"heron in {self.engine.recent_hits} of last {cfg.window} checks "
                         f"(alarm at {cfg.required})")
        wait = self.engine.cooldown_left(now)
        if wait > 0:
            lines.append(f"next alarm possible in {wait:.0f} s")
        if self.preview.note:
            lines.append(self.preview.note)
        image = draw_overlay(frame, detections, decision.hits, cfg.classes, cfg.zone, lines,
                             alarm=now < self._alarm_until)
        self.preview.publish(encode_jpeg(image, quality=75))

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
                log.info("running: %d frames (%.0f%% analysed), %.1f fps, %d alarm(s)",
                         count, 100 * self.analysed / count, count / (t0 - started), self.alarms)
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
    gate = MotionGate(cfg.motion) if cfg.motion.enabled else None
    if dry_run:
        log.info("dry run: no sound, no alerts, no snapshots")
        return Guard(detector, engine, gate=gate)
    deterrent = None
    if cfg.deterrent.enabled:
        d = cfg.deterrent
        deterrent = Deterrent([cfg.path(s) for s in d.sounds], d.player, d.bluetooth_device,
                              d.play_seconds, d.volume)
    notifier = None
    if cfg.notify.enabled:
        n = cfg.notify
        notifier = NtfyNotifier(n.server, n.topic, n.priority, n.token)
    store = SnapshotStore(cfg.path(cfg.snapshots.directory), cfg.snapshots.keep_days)
    return Guard(detector, engine, deterrent, notifier, store, gate=gate)


def start_preview(port: int, dry_run: bool) -> PreviewServer | None:
    note = "DRY RUN: no sound, alerts or snapshots" if dry_run else ""
    try:
        preview = PreviewServer(port=port, note=note)
    except OSError as exc:
        log.error("live view not started: port %d is in use (is the blauwreger service "
                  "running? stop it with: sudo systemctl stop blauwreger): %s", port, exc)
        return None
    log.info("live view: open http://%s.local:%d in a browser", socket.gethostname(), preview.port)
    return preview


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Heron detector for the garden pond")
    parser.add_argument("--config", type=Path, help="config.yaml (defaults are used without it)")
    parser.add_argument("--source", help="override camera.source: picamera, image, folder or video")
    parser.add_argument("--dry-run", action="store_true", help="detect only: no sound, alert or snapshot")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--snapshot", type=Path, help="save one camera frame to this file and exit")
    parser.add_argument("--preview", action="store_true",
                        help="serve the live view web page even if the config turns it off")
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
    if cfg.preview.enabled or args.preview:
        guard.preview = start_preview(cfg.preview.port, args.dry_run)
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
        if guard.preview:
            guard.preview.close()
        if guard.deterrent:
            if source.live:  # stopped by systemd or Ctrl+C: stop the sound too
                guard.deterrent.stop()
            else:  # a test run on files: let the scare mix finish
                guard.deterrent.wait(guard.deterrent.play_seconds + 30)
    log.info("stopped after %s frames, %d alarm(s)", count if count is not None else "?", guard.alarms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
