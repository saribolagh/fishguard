"""Scare the heron: play a mix of dog sounds on the Pi's speaker (wired, USB or Bluetooth).

Each alarm plays random sounds back to back for about `play_seconds`. Every sound
is used once (in random order) before any repeats, so the scariest one is always
in the mix, and the same sound never plays twice in a row. Variation matters:
herons get used to a single repeated noise.
"""

from __future__ import annotations

import logging
import random
import subprocess
import threading
import wave
from pathlib import Path
from typing import Sequence

log = logging.getLogger(__name__)

UNKNOWN_DURATION = 3.0  # seconds assumed for files whose length can't be read


def find_sounds(paths: Sequence[Path]) -> list[Path]:
    """Expand folders into the .wav files they hold."""
    found: list[Path] = []
    for p in paths:
        if p.is_dir():
            found.extend(sorted(p.glob("*.wav")))
        elif p.is_file():
            found.append(p)
        else:
            log.warning("sound path not found: %s", p)
    return found


def duration(path: Path) -> float:
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / w.getframerate()
    except (wave.Error, OSError, EOFError):
        return UNKNOWN_DURATION


def build_mix(sounds: Sequence[Path], lengths: dict[Path, float], seconds: float,
              rng: random.Random) -> list[Path]:
    """Random order, all sounds before repeats, no sound twice in a row, about `seconds` long."""
    mix: list[Path] = []
    total = 0.0
    while total < seconds or not mix:
        round_ = list(sounds)
        rng.shuffle(round_)
        if mix and len(round_) > 1 and round_[0] == mix[-1]:
            round_.append(round_.pop(0))
        for sound in round_:
            if total >= seconds and mix:
                break
            mix.append(sound)
            total += lengths[sound]
    return mix


class Deterrent:
    def __init__(self, sounds: Sequence[Path], player: Sequence[str], bluetooth_device: str = "",
                 play_seconds: float = 10.0, volume: float | None = None,
                 bluetoothctl: str = "bluetoothctl", wpctl: str = "wpctl",
                 rng: random.Random | None = None):
        self.sounds = find_sounds(sounds)
        self.lengths = {s: duration(s) for s in self.sounds}
        self.player = list(player)
        self.bluetooth_device = bluetooth_device
        self.play_seconds = play_seconds
        self.volume = volume
        self.bluetoothctl = bluetoothctl
        self.wpctl = wpctl
        self.rng = rng or random.Random()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        if not self.sounds:
            log.warning("no scare sounds found; deterrent will stay silent")

    def is_playing(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _bluetooth(self, *args: str, timeout: float) -> str:
        try:
            result = subprocess.run([self.bluetoothctl, *args], capture_output=True, text=True,
                                    timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.error("bluetoothctl %s failed: %s", args[0], exc)
            return ""
        return result.stdout

    def ensure_speaker(self) -> bool:
        """For a Bluetooth speaker: reconnect it if it dropped. True when ready to play."""
        if not self.bluetooth_device:
            return True
        if "Connected: yes" in self._bluetooth("info", self.bluetooth_device, timeout=5):
            return True
        log.warning("Bluetooth speaker %s not connected; reconnecting", self.bluetooth_device)
        self._bluetooth("connect", self.bluetooth_device, timeout=20)
        if "Connected: yes" in self._bluetooth("info", self.bluetooth_device, timeout=5):
            log.info("Bluetooth speaker reconnected")
            return True
        log.error("Bluetooth speaker unreachable: is it switched on and in range?")
        return False

    def set_volume(self) -> None:
        """Set the default output's volume (0.0-1.0) through PipeWire, if configured."""
        if self.volume is None:
            return
        try:
            subprocess.run([self.wpctl, "set-volume", "@DEFAULT_AUDIO_SINK@", f"{self.volume:.2f}"],
                           capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("could not set the volume: %s", exc)

    def play(self) -> list[Path]:
        """Start a mix of sounds in the background. Returns what will play; empty when
        nothing could be played (no sounds, still playing, speaker or player missing)."""
        if not self.sounds or self.is_playing():
            return []
        if not self.ensure_speaker():
            return []
        self.set_volume()
        mix = build_mix(self.sounds, self.lengths, self.play_seconds, self.rng)
        try:
            first = subprocess.Popen([*self.player, str(mix[0])])
        except OSError as exc:  # player not installed
            log.error("cannot play %s with %s: %s", mix[0].name, self.player[0], exc)
            return []
        log.info("playing %d sounds (%.0f s): %s", len(mix), sum(self.lengths[s] for s in mix),
                 ", ".join(s.stem for s in mix))
        self._stop.clear()
        self._thread = threading.Thread(target=self._play_rest, args=(first, mix[1:]), daemon=True)
        self._thread.start()
        return mix

    def _play_rest(self, current: subprocess.Popen, rest: list[Path]) -> None:
        while True:
            while current.poll() is None:
                if self._stop.wait(0.1):
                    current.terminate()
                    return
            if not rest or self._stop.is_set():
                return
            sound = rest.pop(0)
            try:
                current = subprocess.Popen([*self.player, str(sound)])
            except OSError as exc:
                log.error("cannot play %s: %s", sound.name, exc)
                return

    def wait(self, timeout: float | None = None) -> None:
        """Block until the current mix has finished (used before a short run exits)."""
        if self._thread:
            self._thread.join(timeout)

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
