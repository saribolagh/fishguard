"""Push alerts with a photo to a phone through ntfy (https://ntfy.sh)."""

from __future__ import annotations

import logging
import urllib.error
import urllib.request

log = logging.getLogger(__name__)


class NtfyNotifier:
    def __init__(self, server: str, topic: str, priority: str = "high", token: str = "",
                 timeout: float = 15.0):
        if not topic:
            raise ValueError("ntfy topic is empty; set notify.topic in config.yaml")
        self.url = f"{server.rstrip('/')}/{topic}"
        self.priority = priority
        self.token = token
        self.timeout = timeout

    def build_request(self, message: str, jpeg: bytes | None, title: str) -> urllib.request.Request:
        headers = {"Title": title, "Priority": self.priority, "Tags": "bird,warning"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if jpeg is None:
            body = message.encode("utf-8")
        else:
            # With a file as the body, ntfy takes the text from the Message header.
            body = jpeg
            headers["Message"] = message
            headers["Filename"] = "heron.jpg"
        return urllib.request.Request(self.url, data=body, headers=headers, method="PUT")

    def send(self, message: str, jpeg: bytes | None = None, title: str = "Heron at the pond") -> bool:
        request = self.build_request(message, jpeg, title)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                ok = 200 <= response.status < 300
        except (urllib.error.URLError, OSError) as exc:
            log.error("ntfy alert failed: %s", exc)
            return False
        if ok:
            log.info("ntfy alert sent")
        return ok
