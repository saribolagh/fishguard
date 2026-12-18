import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from fishguard.decision import DecisionConfig, DecisionEngine, Detection
from fishguard.main import Guard
from fishguard.preview import BOUNDARY, MAX_WIDTH, PreviewServer, draw_overlay
from fishguard.snapshots import encode_jpeg

BIRD = Detection("bird", 0.9, (100, 100, 400, 400))
PERSON = Detection("person", 0.8, (500, 100, 700, 600))
WHOLE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


@pytest.fixture
def server():
    s = PreviewServer(host="127.0.0.1", port=0)  # port 0: any free port
    yield s
    s.close()


def get(server, path, timeout=5):
    return urllib.request.urlopen(f"http://127.0.0.1:{server.port}{path}", timeout=timeout)


def test_overlay_scales_down_and_keeps_input():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = draw_overlay(frame, [BIRD, PERSON], [BIRD], ("bird",), WHOLE, ["status"], alarm=True)
    assert out.shape == (540, MAX_WIDTH, 3)
    assert frame.max() == 0  # original untouched
    assert out.max() > 0


def test_page_and_snapshot(server):
    assert b"/stream" in get(server, "/").read()
    with pytest.raises(urllib.error.HTTPError) as err:
        get(server, "/snapshot.jpg")
    assert err.value.code == 503  # nothing published yet
    server.publish(b"\xff\xd8fake")
    assert get(server, "/snapshot.jpg").read() == b"\xff\xd8fake"


def test_stream_sends_published_frames(server):
    server.publish(b"\xff\xd8one")
    response = get(server, "/stream")
    assert response.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    first = response.read1(4096)
    assert f"--{BOUNDARY}".encode() in first and b"\xff\xd8one" in first
    server.publish(b"\xff\xd8two")
    assert b"\xff\xd8two" in response.read1(4096)
    response.close()


def test_unknown_path_is_404(server):
    with pytest.raises(urllib.error.HTTPError) as err:
        get(server, "/nope")
    assert err.value.code == 404


class OneBird:
    def detect(self, frame):
        return [BIRD]


def test_guard_draws_every_frame_only_while_watched(server, monkeypatch):
    frames = [np.zeros((480, 640, 3), dtype=np.uint8)] * 4
    guard = Guard(OneBird(), DecisionEngine(DecisionConfig()), preview=server)
    guard.run(frames, live=False, fps=2, stop=threading.Event())
    assert server.latest()[:2] == b"\xff\xd8"
    assert server._frame_id == 1  # nobody watching: only the occasional refresh
    assert guard.alarms == 1

    monkeypatch.setattr(PreviewServer, "has_viewers", property(lambda self: True))
    guard.run(frames, live=False, fps=2, stop=threading.Event())
    assert server._frame_id == 1 + 4


def test_viewer_count_follows_open_streams(server):
    server.publish(b"\xff\xd8x")
    assert not server.has_viewers
    response = get(server, "/stream")
    response.read1(4096)
    assert server.has_viewers
    response.close()


def test_engine_counters():
    engine = DecisionEngine(DecisionConfig(cooldown_seconds=60))
    for t in range(3):
        engine.update([BIRD], 1000, 1000, float(t))
    assert engine.recent_hits == 3
    assert engine.cooldown_left(32.0) == pytest.approx(30.0)
    assert engine.cooldown_left(500.0) == 0.0


def test_encode_roundtrip_for_preview():
    frame = np.full((100, 100, 3), 128, dtype=np.uint8)
    assert encode_jpeg(frame, quality=75)[:2] == b"\xff\xd8"
