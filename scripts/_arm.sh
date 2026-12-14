# Shared settings for record.sh / replay.sh / viz.sh. Values come from .env, with these defaults.
cd "$(dirname "$0")/.."
[ -f .env ] || { echo "run ./setup.sh first (writes .env)"; exit 1; }
set -a; . ./.env; set +a
FOLLOWER_TYPE=${FOLLOWER_TYPE:-seeed_b601_rs_follower}
FOLLOWER_PORT=${FOLLOWER_PORT:-can0}
FOLLOWER_ID=${FOLLOWER_ID:-follower1}
LEADER_TYPE=${LEADER_TYPE:-rebot_arm_102_leader}
LEADER_PORT=${LEADER_PORT:-/dev/ttyUSB0}
LEADER_ID=${LEADER_ID:-rebot_arm_102_leader}
MAX_STEP_DEG=${MAX_STEP_DEG:-10}
REC_CAMERAS=${REC_CAMERAS:-"{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30} }"}
REC_FPS=${REC_FPS:-30}

# The arm, the CAN bus and the cameras can only have one user: pause the UI and the motorbridge
# gateway, and put the UI back when we exit.
free_arm() {
  docker compose stop teleop >/dev/null 2>&1 || true
  docker compose --profile motorbridge stop motorbridge >/dev/null 2>&1 || true
  trap 'echo "--- restarting the teleop UI"; docker compose up -d teleop >/dev/null 2>&1' EXIT
}

check_cameras() {
  busy=$(fuser /dev/video* 2>/dev/null | tr -s ' ' || true)
  if [ -n "$busy" ]; then
    echo "!!! a camera is in use by PID(s):$busy"
    echo "    stop that program first (for example: systemctl --user stop nwaves-cams), or recording will fail"
    exit 1
  fi
}
