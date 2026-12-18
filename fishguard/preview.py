"""Live view in a web browser: http://<pi>:8080 shows what the camera and model see.

A small threaded HTTP server streams the latest annotated frame as MJPEG,
which every phone and desktop browser can show in a plain <img> tag.
"""

from __future__ import annotations

import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Sequence

import numpy as np

from fishguard.decision import Detection, Point

log = logging.getLogger(__name__)

RED, ORANGE, GREY, CYAN, WHITE, BLACK = (0, 0, 255), (0, 165, 255), (190, 190, 190), (255, 255, 0), (255, 255, 255), (0, 0, 0)
MAX_WIDTH = 960  # smaller frames stream better over Wi-Fi
BOUNDARY = "blauwregerframe"

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blauwreger live</title>
<style>
 body{margin:0;background:#111;color:#ddd;font:15px system-ui,sans-serif;text-align:center}
 img{width:100%;max-width:960px;display:block;margin:0 auto}
 p{margin:.6em 1em}
 .k{display:inline-block;width:.8em;height:.8em;margin:0 .3em 0 .8em;vertical-align:middle}
</style></head><body>
<img src="/stream" alt="live camera">
<p><span class="k" style="background:#f00"></span>heron candidate
<span class="k" style="background:#ffa500"></span>bird, too small or outside the pond
<span class="k" style="background:#bebebe"></span>other
<span class="k" style="background:#0ff"></span>pond zone</p>
<p>Picture frozen? Reload the page. Still frozen: the detector is not running.</p>
</body></html>
"""


def draw_overlay(frame: np.ndarray, detections: Sequence[Detection], hits: Sequence[Detection],
                 watched: Sequence[str], zone: Sequence[Point], lines: Sequence[str],
                 alarm: bool) -> np.ndarray:
    """Draw boxes, pond zone and status text; return a copy scaled to MAX_WIDTH at most."""
    import cv2

    out = frame.copy()
    h, w = out.shape[:2]
    pts = np.array([(int(x * w), int(y * h)) for x, y in zone], dtype=np.int32)
    cv2.polylines(out, [pts], isClosed=True, color=CYAN, thickness=2)

    hit_ids = {id(d) for d in hits}
    for det in detections:
        if id(det) in hit_ids:
            color = RED
        elif det.label in watched:
            color = ORANGE
        else:
            color = GREY
        x1, y1, x2, y2 = (int(v) for v in det.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        _text(out, f"{det.label} {det.confidence:.2f}", (x1, max(24, y1 - 8)), color)

    for i, line in enumerate(lines):
        _text(out, line, (10, 30 + i * 32), WHITE)
    if alarm:
        cv2.rectangle(out, (0, h - 70), (w, h), RED, -1)
        cv2.putText(out, "ALARM", (w // 2 - 90, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.8, WHITE, 4)

    if w > MAX_WIDTH:
        out = cv2.resize(out, (MAX_WIDTH, int(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
    return out


def _text(img: np.ndarray, text: str, origin: tuple[int, int], color) -> None:
    import cv2

    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x, y = origin
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 3, y + base + 2), BLACK, -1)
    cv2.putText(img, text, (x, y), font, scale, color, thick)


class PreviewServer:
    """Serve the newest frame. publish() is called from the camera loop."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080, note: str = ""):
        self.note = note  # extra status line, e.g. "DRY RUN"
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._frame_id = 0
        self._closed = False
        self._viewers = 0
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 (http.server naming)
                if self.path == "/":
                    preview._send(self, 200, "text/html; charset=utf-8", PAGE.encode())
                elif self.path == "/snapshot.jpg":
                    jpeg = preview.latest()
                    if jpeg is None:
                        preview._send(self, 503, "text/plain", b"no frame yet")
                    else:
                        preview._send(self, 200, "image/jpeg", jpeg)
                elif self.path == "/stream":
                    preview._stream(self)
                else:
                    preview._send(self, 404, "text/plain", b"not found")

            def log_message(self, *args):  # keep the journal quiet
                pass

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        log.info("live view on port %d", self.port)

    def publish(self, jpeg: bytes) -> None:
        with self._cond:
            self._jpeg = jpeg
            self._frame_id += 1
            self._cond.notify_all()

    @property
    def has_viewers(self) -> bool:
        """True while a live stream is open: only then is drawing every frame worth it."""
        with self._cond:
            return self._viewers > 0

    def latest(self) -> bytes | None:
        with self._cond:
            return self._jpeg

    def _next(self, last_id: int, timeout: float) -> tuple[int, bytes | None]:
        with self._cond:
            self._cond.wait_for(lambda: self._frame_id != last_id or self._closed, timeout)
            return self._frame_id, self._jpeg

    @staticmethod
    def _send(handler: BaseHTTPRequestHandler, status: int, ctype: str, body: bytes) -> None:
        handler.send_response(status)
        handler.send_header("Content-Type", ctype)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        handler.wfile.write(body)

    def _stream(self, handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(200)
        handler.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        handler.send_header("Cache-Control", "no-store")
        handler.end_headers()
        last_id = -1
        with self._cond:
            self._viewers += 1
        try:
            while not self._closed:
                frame_id, jpeg = self._next(last_id, timeout=10)
                if jpeg is None or frame_id == last_id:
                    continue
                last_id = frame_id
                handler.wfile.write(
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # viewer closed the page
        finally:
            with self._cond:
                self._viewers -= 1

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()
