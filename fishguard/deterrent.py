"""Play a random scare sound on the Pi's speaker (wired, USB or Bluetooth)."""

from __future__ import annotations

import logging
import random
import subprocess
from pathlib import Path
from typing import Sequence

log = logging.getLogger(__name__)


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


class Deterrent:
    def __init__(self, sounds: Sequence[Path], player: Sequence[str], bluetooth_device: str = "",
                 bluetoothctl: str = "bluetoothctl"):
        self.sounds = find_sounds(sounds)
        self.player = list(player)
        self.bluetooth_device = bluetooth_device
        self.bluetoothctl = bluetoothctl
        self._playing: subprocess.Popen | None = None
        if not self.sounds:
            log.warning("no scare sounds found; deterrent will stay silent")

    def is_playing(self) -> bool:
        return self._playing is not None and self._playing.poll() is None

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

    def play(self) -> Path | None:
        """Start a random sound without waiting for it to end.
        Returns the sound played, or None when nothing could be played."""
        if not self.sounds:
            return None
        if self.is_playing():
            return None
        if not self.ensure_speaker():
            return None
        sound = random.choice(self.sounds)
        try:
            self._playing = subprocess.Popen([*self.player, str(sound)])
        except OSError as exc:  # player not installed
            log.error("cannot play %s with %s: %s", sound.name, self.player[0], exc)
            return None
        log.info("playing %s", sound.name)
        return sound
