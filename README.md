# Blauwreger

A Raspberry Pi that guards the garden pond against the grey heron (*blauwe reiger*).
The camera watches the pond. When a heron stays in view for a few frames, the Pi plays a
scare sound on its speaker and sends a push notification with a photo to your phone (ntfy).

## How it decides
YOLOv8n (COCO, NCNN export) looks for a `bird` in every frame (2 per second by default).
A detection counts only when it is confident enough, large enough (a heron is big; this filters
out sparrows) and centred inside the pond zone. An alarm needs hits in **3 of the last 5 frames**,
and alarms repeat at most once per minute while the heron stays. All settings are in `config.yaml`.

Each alarm saves two photos in `snapshots/`: an annotated one and a raw one. The raw photos can
later train a heron-specific model.

## Layout
| Path | What |
|---|---|
| `fishguard/main.py` | Main loop and command line |
| `fishguard/decision.py` | Alarm rules: zone, size, 3-of-5 frames, cooldown |
| `fishguard/camera.py` | Pi camera, or an image, folder or video for testing |
| `fishguard/detector.py` | YOLO model |
| `fishguard/deterrent.py` | Scare sound (`aplay`) |
| `fishguard/notifier.py` | ntfy push alert with photo |
| `fishguard/snapshots.py` | Alarm photos and cleanup |
| `deploy/` | Pi install script and systemd service |

## Install on the Pi
Raspberry Pi OS Bookworm (64-bit), with a camera and a speaker connected:

```bash
git clone https://github.com/saribolagh/fishguard.git blauwreger
cd blauwreger
bash deploy/install.sh
```

1. Install the **ntfy** app on your phone and subscribe to a long, random topic name.
   Anyone who knows the name can read the alerts, so treat it as a password.
2. Put that name in `config.yaml` under `notify.topic`.
3. Check the setup:
   ```bash
   .venv/bin/python -m pytest
   .venv/bin/python -m fishguard.main --source tests/data/heron.jpg --dry-run
   .venv/bin/python -m fishguard.main --config config.yaml --source tests/data/heron.jpg   # real sound + alert
   ```
4. Set the pond zone: save a camera frame with
   `.venv/bin/python -m fishguard.main --config config.yaml --snapshot zone.jpg`,
   open it, and write the pond outline as fractions (0–1) in `decision.zone`.
5. Start it, now and at every boot:
   ```bash
   sudo systemctl enable --now blauwreger
   journalctl -u blauwreger -f
   ```

## Develop on a PC
```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements-dev.txt     # Windows; use .venv/bin on Linux/macOS
.venv/Scripts/python -m pytest
```
The real-model test is skipped unless `ultralytics`, `ncnn` and `yolov8n_ncnn_model/` are present.

The first prototype is kept under the git tag `v0-prototype`.
