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
serial=$(ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || true)
if [ -n "$serial" ]; then echo "$serial" | sed 's/^/serial: /'; else echo "serial: none (plug in the reBot Arm 102 leader)"; fi
cans=$(ls /sys/class/net 2>/dev/null | grep -E '^(v?can|slcan)[0-9]+$' || true)
if [ -z "$cans" ]; then
  echo "can: none found (B601-RS needs a socketcan adapter, e.g. PCAN-USB)"
fi
for c in $cans; do
  drv=$(basename "$(readlink -f /sys/class/net/$c/device/driver 2>/dev/null)" 2>/dev/null || true)
  if ip link show "$c" | grep -q "state UP\|,UP"; then st=up; else st="DOWN -> sudo ./scripts/setup_can.sh $c"; fi
  echo "can: $c ${drv:+($drv) }$st"
done
ls /dev/video* 2>/dev/null | sed 's/^/camera: /' || echo "camera: none"
cal=$(find "$HOME_DIR/.cache/huggingface/lerobot/calibration" -name '*.json' 2>/dev/null | sed "s|$HOME_DIR/.cache/huggingface/lerobot/calibration/||" || true)
if [ -n "$cal" ]; then echo "$cal" | sed 's/^/calibration: /'; else echo "calibration: none yet (see README: Calibrate)"; fi

docker compose up -d --build
echo "--- reBot teleop UI: http://$(hostname -I | awk '{print $1}'):${DASHBOARD_PORT}"
