#!/usr/bin/env bash
# One-time setup: writes .env for this machine, checks the hardware, builds and starts the stack.
set -euo pipefail
cd "$(dirname "$0")"

command -v docker >/dev/null || { echo "Docker is required: https://docs.docker.com/engine/install/"; exit 1; }
docker compose version >/dev/null || { echo "Docker Compose v2 is required"; exit 1; }
[ -f lerobot/pyproject.toml ] || git submodule update --init --recursive

if [ ! -f .env ]; then
  cat > .env <<ENV
RUN_USER=$(id -un)
RUN_UID=$(id -u)
RUN_GID=$(id -g)
DIALOUT_GID=$(getent group dialout | cut -d: -f3)
VIDEO_GID=$(getent group video | cut -d: -f3)
HOME_DIR=$HOME
REPO_DIR=$PWD
DASHBOARD_PORT=8800
DASHBOARD_TOKEN=
CAMERA_HUB=
ENV
  echo "wrote .env"
fi
set -a; . ./.env; set +a
mkdir -p run "$HOME_DIR/.cache/huggingface/lerobot/calibration"

echo "--- hardware check"
ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null | sed 's/^/serial: /' || echo "serial: none (plug in the reBot Arm 102 leader)"
if ip link show can0 >/dev/null 2>&1; then
  ip -details link show can0 | grep -q "state UP\|,UP" && echo "can0: up" || echo "can0: DOWN -> sudo ./scripts/setup_can.sh"
else
  echo "can0: not found (B601-RS needs a socketcan adapter, e.g. PCAN-USB)"
fi
ls /dev/video* 2>/dev/null | sed 's/^/camera: /' || echo "camera: none"
ls "$HOME_DIR/.cache/huggingface/lerobot/calibration/"*/* 2>/dev/null | sed 's/^/calibration: /' || echo "calibration: none yet (see README: Calibrate)"

docker compose up -d --build
echo "--- reBot teleop UI: http://$(hostname -I | awk '{print $1}'):${DASHBOARD_PORT}"
