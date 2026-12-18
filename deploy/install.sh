#!/usr/bin/env bash
# Set up Blauwreger on a Raspberry Pi (Raspberry Pi OS Bookworm, 64-bit).
# Run from anywhere as your normal user:  bash deploy/install.sh
set -euo pipefail

cd "$(dirname "$0")/.."
REPO="$(pwd)"

echo "== System packages (camera, sound)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-picamera2 alsa-utils

echo "== Python environment (.venv, with access to the apt-installed picamera2)"
python3 -m venv --system-site-packages .venv
# /tmp is in RAM on Raspberry Pi OS 13: too small for the ~500 MB PyTorch download.
export TMPDIR="$REPO/.pip-tmp"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
.venv/bin/pip install --upgrade pip
# CPU-only PyTorch: the default ARM64 wheels pull in gigabytes of NVIDIA CUDA libraries.
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt pytest

echo "== Detection model"
if [ ! -d yolov8n_ncnn_model ]; then
    .venv/bin/yolo export model=yolov8n.pt format=ncnn imgsz=640
    rm -f yolov8n.pt
fi

if [ ! -f config.yaml ]; then
    cp config.example.yaml config.yaml
    echo "== Created config.yaml: set notify.topic before starting the service"
fi

echo "== Sound: keep this user's PipeWire running without a login (needed for Bluetooth/USB speakers)"
sudo loginctl enable-linger "$USER"

echo "== systemd service"
sed -e "s|@USER@|$USER|g" -e "s|@UID@|$(id -u)|g" -e "s|@REPO@|$REPO|g" deploy/blauwreger.service \
    | sudo tee /etc/systemd/system/blauwreger.service >/dev/null
sudo systemctl daemon-reload

cat <<EOF

Done. Next:
  .venv/bin/python -m pytest                       # tests, including the real model
  .venv/bin/python -m fishguard.main --source tests/data/heron.jpg --dry-run
  .venv/bin/python -m fishguard.main --config config.yaml --snapshot zone.jpg
  sudo systemctl enable --now blauwreger           # start now and at every boot
  journalctl -u blauwreger -f                      # follow the log
EOF
