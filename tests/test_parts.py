import os
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from fishguard.camera import FileSource
from fishguard.config import load_config
from fishguard.decision import DecisionConfig, DecisionEngine, Detection
from fishguard.deterrent import Deterrent, build_mix, find_sounds
from fishguard.main import Guard
from fishguard.notifier import NtfyNotifier
from fishguard.snapshots import SnapshotStore

ROOT = Path(__file__).resolve().parents[1]
HERON_JPG = ROOT / "tests" / "data" / "heron.jpg"


# --- config -----------------------------------------------------------------

def test_example_config_loads():
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.decision.classes == ("bird",)
    assert cfg.decision.required == 3 and cfg.decision.window == 5
    assert cfg.path("sounds") == ROOT / "sounds"


def test_unknown_key_is_rejected(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("decision:\n  cooldown: 5\n")
    with pytest.raises(ValueError, match="cooldown"):
        load_config(p)


def test_missing_sections_use_defaults(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("notify:\n  topic: abc\n")
    cfg = load_config(p)
    assert cfg.notify.topic == "abc" and cfg.decision.cooldown_seconds == 60


# --- notifier ---------------------------------------------------------------

def test_ntfy_request_with_photo():
    n = NtfyNotifier("https://ntfy.sh/", "secret-topic", token="tk")
    req = n.build_request("heron!", b"\xff\xd8jpeg", "Heron")
    assert req.full_url == "https://ntfy.sh/secret-topic"
    assert req.get_method() == "PUT" and req.data == b"\xff\xd8jpeg"
    assert req.get_header("Message") == "heron!"
    assert req.get_header("Authorization") == "Bearer tk"


def test_ntfy_request_text_only():
    req = NtfyNotifier("https://ntfy.sh", "t").build_request("hello", None, "Heron")
    assert req.data == b"hello" and req.get_header("Message") is None


def test_ntfy_needs_topic():
    with pytest.raises(ValueError):
        NtfyNotifier("https://ntfy.sh", "")


def test_ntfy_send_failure_returns_false():
    # Port 9 on localhost: nothing listens, so the connection is refused at once.
    assert NtfyNotifier("http://127.0.0.1:9", "t", timeout=2).send("x") is False


# --- deterrent --------------------------------------------------------------

def test_find_sounds_expands_folder():
    sounds = find_sounds([ROOT / "sounds"])
    assert len(sounds) == 3 and all(s.suffix == ".wav" for s in sounds)


def recording_player(log_file: Path, delay: float = 0.05) -> list[str]:
    """Stand-in for pw-play: writes the sound's name to a file instead of playing it."""
    code = (f"import sys, time; time.sleep({delay}); "
            "open(sys.argv[1], 'a').write(sys.argv[2].replace(chr(92), '/').split('/')[-1] + '\\n')")
    return [sys.executable, "-c", code, str(log_file)]


LENGTHS = {Path("bark"): 1.6, Path("growl"): 5.6, Path("hellhound"): 1.4}


@pytest.mark.parametrize("seed", range(20))
def test_mix_uses_every_sound_first_and_never_repeats_back_to_back(seed):
    sounds = list(LENGTHS)
    mix = build_mix(sounds, LENGTHS, 10.0, random.Random(seed))
    assert sorted(mix[:3]) == sorted(sounds)  # the growl is always in it
    assert all(a != b for a, b in zip(mix, mix[1:]))
    total = sum(LENGTHS[s] for s in mix)
    assert total >= 10.0 and total - LENGTHS[mix[-1]] < 10.0  # just long enough


def test_mix_with_a_single_sound_repeats_it():
    mix = build_mix([Path("growl")], LENGTHS, 12.0, random.Random(0))
    assert mix == [Path("growl")] * 3


def test_deterrent_plays_whole_mix_in_order(tmp_path):
    log_file = tmp_path / "played.txt"
    d = Deterrent([ROOT / "sounds"], recording_player(log_file), play_seconds=10)
    mix = d.play()
    assert len(mix) >= 3
    assert d.play() == []  # still playing: no second mix on top
    d.wait(30)
    assert not d.is_playing()
    assert log_file.read_text().split() == [s.name for s in mix]


def test_deterrent_stop_ends_the_mix(tmp_path):
    log_file = tmp_path / "played.txt"
    d = Deterrent([ROOT / "sounds"], recording_player(log_file, delay=2), play_seconds=10)
    assert d.play()
    d.stop()
    assert not d.is_playing()
    assert not log_file.exists() or len(log_file.read_text().split()) <= 1


def test_deterrent_sets_volume_before_playing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("fishguard.deterrent.subprocess.run",
                        lambda args, **kw: calls.append(args))
    d = Deterrent([ROOT / "sounds"], recording_player(tmp_path / "p.txt"), volume=1.0)
    d.play()
    d.wait(30)
    assert calls == [["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "1.00"]]


def test_no_volume_change_when_not_configured(monkeypatch):
    calls = []
    monkeypatch.setattr("fishguard.deterrent.subprocess.run",
                        lambda args, **kw: calls.append(args))
    Deterrent([ROOT / "sounds"], ["x"], volume=None).set_volume()
    assert calls == []


def test_sound_lengths_are_read_from_the_files():
    d = Deterrent([ROOT / "sounds"], ["x"])
    lengths = {p.name: round(v, 1) for p, v in d.lengths.items()}
    assert lengths == {"mixkit-dog-barking-twice-1.wav": 1.6,
                       "mixkit-giant-dog-aggressive-growl-59.wav": 5.6,
                       "mixkit-hellhound-monster-attack-dog-wolf-creature-3015.wav": 1.4}


def test_deterrent_missing_player_does_not_crash():
    d = Deterrent([ROOT / "sounds"], ["no-such-player-xyz"])
    assert d.play() == []


class FakeBluetooth:
    """Stands in for bluetoothctl: answers 'info', counts 'connect'."""

    def __init__(self, connected: bool, connect_works: bool):
        self.connected = connected
        self.connect_works = connect_works
        self.calls = []

    def __call__(self, *args, timeout):
        self.calls.append(args[0])
        if args[0] == "connect" and self.connect_works:
            self.connected = True
        if args[0] == "info":
            return f"Name: S230\n\tConnected: {'yes' if self.connected else 'no'}\n"
        return ""


@pytest.mark.parametrize("connected, works, ready, calls", [
    (True, False, True, ["info"]),
    (False, True, True, ["info", "connect", "info"]),
    (False, False, False, ["info", "connect", "info"]),
])
def test_bluetooth_speaker_reconnect(connected, works, ready, calls):
    d = Deterrent([ROOT / "sounds"], ["x"], bluetooth_device="45:9F:99:C3:DB:59")
    d._bluetooth = FakeBluetooth(connected, works)
    assert d.ensure_speaker() is ready
    assert d._bluetooth.calls == calls


def test_unreachable_speaker_skips_playing():
    d = Deterrent([ROOT / "sounds"], ["no-such-player-xyz"], bluetooth_device="45:9F:99:C3:DB:59")
    d._bluetooth = FakeBluetooth(connected=False, connect_works=False)
    assert d.play() == []


def test_no_bluetooth_device_needs_no_bluetoothctl():
    d = Deterrent([ROOT / "sounds"], ["x"], bluetoothctl="no-such-bluetoothctl")
    assert d.ensure_speaker() is True


# --- snapshots --------------------------------------------------------------

def test_snapshot_save_and_prune(tmp_path):
    store = SnapshotStore(tmp_path / "snaps", keep_days=7)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    path, jpeg = store.save(frame, [Detection("bird", 0.9, (10, 10, 80, 80))])
    assert path.exists() and jpeg[:2] == b"\xff\xd8"
    assert len(list(store.directory.glob("*.jpg"))) == 2  # annotated + raw
    old = time.time() - 8 * 86400
    for p in store.directory.glob("*.jpg"):
        os.utime(p, (old, old))
    assert store.prune() == 2


# --- camera file source -----------------------------------------------------

def test_file_source_repeats_image():
    frames = list(FileSource(HERON_JPG, image_repeat=4).frames())
    assert len(frames) == 4 and frames[0].ndim == 3


# --- whole pipeline with a fake detector ------------------------------------

class FakeDetector:
    def __init__(self, script):
        self.script = list(script)

    def detect(self, frame):
        return self.script.pop(0) if self.script else []


class FakeNotifier:
    def __init__(self):
        self.sent = []

    def send(self, message, jpeg=None, title=""):
        self.sent.append((message, jpeg))
        return True


class FakeDeterrent:
    def __init__(self, works: bool):
        self.works = works

    def is_playing(self):
        return False

    def play(self):
        return Path("bark.wav") if self.works else None


def run_guard(tmp_path, deterrent=None):
    heron = Detection("bird", 0.9, (100, 100, 400, 400))
    notifier = FakeNotifier()
    guard = Guard(FakeDetector([[heron]] * 6), DecisionEngine(DecisionConfig()),
                  deterrent=deterrent, notifier=notifier, store=SnapshotStore(tmp_path, 7))
    frames = [np.zeros((480, 640, 3), dtype=np.uint8)] * 6
    count = guard.run(frames, live=False, fps=2, stop=threading.Event())
    for t in threading.enumerate():  # the alert is sent from a thread
        if t is not threading.current_thread():
            t.join(timeout=5)
    return guard, count, notifier.sent


def test_guard_alarms_once_and_acts(tmp_path):
    guard, count, sent = run_guard(tmp_path)
    assert count == 6 and guard.alarms == 1
    assert len(sent) == 1 and sent[0][1][:2] == b"\xff\xd8"
    assert "bird" in sent[0][0]


@pytest.mark.parametrize("deterrent, note", [
    (None, "Scare sound is off."),
    (FakeDeterrent(works=True), "Scare sound played."),
    (FakeDeterrent(works=False), "Scare sound FAILED"),
])
def test_alert_says_whether_sound_played(tmp_path, deterrent, note):
    _, _, sent = run_guard(tmp_path, deterrent)
    assert note in sent[0][0]
